//! `cozy chat` (cr-445): a conversation with a model. It is kept here, in memory, and sent whole each turn as one ordinary run
//! (`cozy run` of a function with `messages`), so nothing else has to remember it. The answer goes to stdout as it is made; all else
//! that is said goes to stderr. Off a terminal each line of stdin is one turn, and `--json` prints one object a turn.
use std::{
    borrow::Cow,
    collections::BTreeSet,
    io::{self, BufRead as _, IsTerminal as _, Write as _},
    path::{Path, PathBuf},
    process::ExitCode,
    time::{Duration, Instant},
};

use api::{
    calcifer::{Event, Heard, On, Run, RunRequest},
    error::{Error, Kind},
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{
    Context,
    calcifer_client::RunAddress,
    output::{self, DIM},
    progress::Line,
    run::{handle, mint_key, said, settle, settled, submit_request},
    send::Sender,
    util::Signals,
};

const HELP: &str = "/image <path>    attach a picture to your next message
/video <path>    attach a video to your next message
/retry           ask the last question again, for another answer
/edit <text>     ask something else instead of the last question
/undo            take back the last question and its answer
/system <text>   say how the model should behave; with no text, nothing
/think on|off    let the model think before it answers
/new             start again
/save <file>     write the conversation to a JSON file
/load <file>     go on with a saved conversation
/quit            leave
End a line with \\ to go on in the next. Ctrl-C stops an answer and keeps what it said; at the prompt, it leaves.";

const EXAMPLES: &str = "Examples
  cozy chat
  cozy chat qwen3.5/ask --think --system 'Answer in one sentence.'
  printf 'My name is Ada.\\nWhat is my name?\\n' | cozy chat --json

In the chat, /help lists its commands. A chat's runs are kept in its project: run it inside one, or name one with --project.";

#[derive(clap::Args, Debug)]
#[command(after_help = EXAMPLES)]
pub(crate) struct Args {
    /// The function that answers, one that reads a conversation (`messages`).
    #[arg(value_name = "FUNCTION", default_value = "qwen3.5/ask")]
    function: String,
    /// The model's checkpoint, as `cozy model ls` names it. Default: the function's own.
    #[arg(long, value_name = "REF")]
    model: Option<String>,
    /// Run on `local`, a machine, several (`a,b`: whichever answers first), `any`, or `new[:sku]`. The chat stays on the machine that
    /// answered first, which has read the conversation already.
    #[arg(long = "on", value_name = "MACHINE[,MACHINE]")]
    on: Option<String>,
    /// The project its runs are kept in: its name, id or folder. Default: the current one.
    #[arg(long, value_name = "PROJECT")]
    project: Option<String>,
    /// How the model should behave.
    #[arg(long, value_name = "TEXT")]
    system: Option<String>,
    /// Let the model think before it answers.
    #[arg(long)]
    think: bool,
    /// The most tokens an answer takes, its thinking included. Default: the model's own.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    max_tokens: Option<u32>,
    /// How freely it picks its words: 0 always takes the likeliest. Default: the model's own.
    #[arg(long, value_name = "T")]
    temperature: Option<f64>,
    /// The same seed gives the same answer to the same conversation. Default: a fresh one each turn.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u64).range(..1 << 53))]
    seed: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Role {
    System,
    User,
    Assistant,
}

/// One turn, as a function's `messages` takes it and `/save` writes it. A file is its `sha256:<hex>`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: Role,
    #[serde(default)]
    text: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    thinking: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    images: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    videos: Vec<String>,
}

impl Message {
    fn new(role: Role, text: impl Into<String>) -> Self {
        Self { role, text: text.into(), thinking: String::new(), images: vec![], videos: vec![] }
    }
}

/// stdin's lines, each read only once asked for: what's typed meanwhile waits, and a question asked elsewhere (a rental's) reads its own
/// answer. Its thread is never waited for: a read can't be stopped.
struct Lines {
    ask: std::sync::mpsc::Sender<()>,
    told: tokio::sync::mpsc::UnboundedReceiver<io::Result<Option<String>>>,
    /// A line was asked for and hasn't come.
    asked: bool,
}

impl Lines {
    fn open() -> Self {
        let (ask, asks) = std::sync::mpsc::channel::<()>();
        let (tell, told) = tokio::sync::mpsc::unbounded_channel();
        std::thread::spawn(move || {
            while asks.recv().is_ok() {
                let mut line = String::new();
                let read = io::stdin().lock().read_line(&mut line).map(|n| (n > 0).then_some(line));
                if tell.send(read).is_err() {
                    return;
                }
            }
        });
        Self { ask, told, asked: false }
    }

    /// The next line; `None` at the end. A dropped call loses none.
    async fn next(&mut self) -> io::Result<Option<String>> {
        if !self.asked {
            self.asked = self.ask.send(()).is_ok();
        }
        let line = self.told.recv().await.unwrap_or(Ok(None));
        self.asked = false;
        line
    }
}

/// What came of one question, filled as it comes: a turn that fails keeps what was said before.
struct Reply {
    began: Instant,
    run: Option<Run>,
    /// The output that answers: the first that says anything.
    item: Option<String>,
    /// Its words and its thinking as they were heard, from the first that isn't blank.
    heard: String,
    thought: String,
    /// The whole answer: its run's result, or what was heard of one that was stopped.
    text: String,
    finish: Option<String>,
    usage: Option<Value>,
    /// Since `began`: its first token, thinking included, its first word, and its last token.
    first: Option<Duration>,
    word: Option<Duration>,
    last: Duration,
    /// Ctrl-C was pressed: its run is canceled.
    stopped: bool,
}

impl Reply {
    fn new() -> Self {
        Self {
            began: Instant::now(),
            run: None,
            item: None,
            heard: String::new(),
            thought: String::new(),
            text: String::new(),
            finish: None,
            usage: None,
            first: None,
            word: None,
            last: Duration::ZERO,
            stopped: false,
        }
    }

    /// Whether `item` is the output that answers: the first that says anything.
    fn answers(&mut self, item: &str) -> bool {
        self.item.get_or_insert_with(|| item.to_owned()).as_str() == item
    }

    fn token(&mut self, word: bool) {
        self.last = self.began.elapsed();
        self.first.get_or_insert(self.last);
        if word {
            self.word.get_or_insert(self.last);
        }
    }

    fn count(&self, names: [&str; 2]) -> Option<u64> {
        let usage = self.usage.as_ref()?;
        names.iter().find_map(|name| usage.get(name)?.as_u64())
    }

    /// How fast its tokens came, from the first to the last.
    fn rate(&self) -> Option<f64> {
        let tokens = self.count(["completion_tokens", "output_tokens"])?.checked_sub(1).filter(|tokens| *tokens > 0)?;
        let took = self.last.checked_sub(self.first?)?.as_secs_f64();
        (took > 0.0).then(|| tokens as f64 / took)
    }

    /// Its numbers in a line, and why it stopped early.
    fn tally(&self) -> String {
        let mut parts = vec![];
        if let Some(word) = self.word {
            parts.push(format!("{:.2}s to first word", word.as_secs_f64()));
        }
        if let Some(rate) = self.rate() {
            parts.push(format!("{rate:.1} tokens/s"));
        }
        if let Some(prompt) = self.count(["prompt_tokens", "input_tokens"]) {
            let cached = self.count(["cached_tokens", "cached_input_tokens"]).filter(|cached| *cached > 0);
            parts.push(format!("{prompt} prompt tokens{}", cached.map_or(String::new(), |cached| format!(" ({cached} cached)"))));
        }
        match self.finish.as_deref() {
            Some("length") => parts.push("cut off at its token limit (--max-tokens)".into()),
            Some("capacity") => parts.push("cut off: the conversation fills the model's context (/undo or /new makes room)".into()),
            Some("kv_cache") => parts.push("cut off because the model ran out of memory for this conversation. Try /retry when memory is available.".into()),
            Some("cancelled") => parts.push("stopped".into()),
            _ => {}
        }
        parts.join(" · ")
    }
}

/// One turn with `--json`.
#[derive(Serialize)]
struct Told<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    turn: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    run: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    machine: Option<&'a str>,
    seed: u64,
    text: &'a str,
    #[serde(skip_serializing_if = "str::is_empty")]
    thinking: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    finish_reason: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<&'a Value>,
    timings: Timings,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<&'a Error>,
}

/// As this computer saw them, from the question to each.
#[derive(Serialize)]
struct Timings {
    #[serde(skip_serializing_if = "Option::is_none")]
    first_token_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    first_word_ms: Option<f64>,
    total_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    tokens_per_second: Option<f64>,
}

/// A line that isn't a turn (a command) failed, with `--json`.
#[derive(Serialize)]
struct Refused<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    error: &'a Error,
}

struct Chat<'a> {
    ctx: &'a Context,
    function: String,
    /// The function's input fields.
    fields: BTreeSet<String>,
    terms: Vec<String>,
    project: String,
    on: Vec<On>,
    /// The machine that answered last: it holds what it read of the conversation.
    home: Option<String>,
    system: String,
    think: bool,
    max_tokens: Option<u32>,
    temperature: Option<f64>,
    seed: Option<u64>,
    /// Questions and their answers, oldest first.
    messages: Vec<Message>,
    /// A question that got no answer, and how many messages come before it: `/retry` asks it again.
    unsent: Option<(usize, Message)>,
    /// Files for the next message.
    images: Vec<String>,
    videos: Vec<String>,
    lines: Lines,
    signals: Signals,
    /// A person types here.
    live: bool,
    status: Option<Line>,
    turns: u32,
    /// Something asked off a terminal failed.
    failed: bool,
    /// No one reads stdout any more.
    closed: bool,
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    let project = match &args.project {
        Some(project) => crate::project::identity_of(ctx, project).await?.id,
        None => crate::project::for_run(ctx).await?,
    };
    let on = args.on.as_deref().map(api::calcifer::on_set).transpose()?.unwrap_or_default();
    let target = crate::run::target(ctx, &args.function, None, args.on.as_deref(), Some(&project)).await?;
    if target.function.is_none() {
        return Err(Error::new(Kind::Usage, "function_unnamed", format!("Name the function of {} that answers.", args.function)).next(format!("cozy chat {}/ask", args.function)));
    }
    let fields: BTreeSet<String> = (target.request.as_ref().and_then(|request| request["fields"].as_array()).into_iter().flatten())
        .filter_map(|field| field["name"].as_str().map(str::to_owned))
        .collect();
    if !fields.contains("messages") {
        return Err(Error::new(Kind::Usage, "conversation_unsupported", format!("{} reads no conversation: it has no `messages` input.", args.function)).next("cozy chat qwen3.5/ask"));
    }
    let mut chat = Chat {
        ctx,
        fields,
        terms: args.model.iter().map(|model| format!("model.model={}", model.trim())).collect(),
        project,
        on,
        home: None,
        system: args.system.unwrap_or_default().trim().to_owned(),
        think: args.think,
        max_tokens: args.max_tokens,
        temperature: args.temperature,
        seed: args.seed,
        messages: vec![],
        unsent: None,
        images: vec![],
        videos: vec![],
        lines: Lines::open(),
        signals: Signals::new()?,
        live: !ctx.json && ctx.term.stderr && io::stdin().is_terminal(),
        status: None,
        turns: 0,
        failed: false,
        closed: false,
        function: args.function,
    };
    if chat.live {
        output::aside(ctx, &format!("{} · /help lists what you can do, Ctrl-D leaves", chat.function));
    }
    while !chat.closed {
        let Some(line) = chat.input().await? else { break };
        match chat.said(&line).await {
            Ok(true) => {}
            Ok(false) => break,
            Err(error) => chat.refuse(&error)?,
        }
    }
    Ok(if chat.failed && !chat.live { ExitCode::FAILURE } else { ExitCode::SUCCESS })
}

impl Chat<'_> {
    /// What's said next: a line, or several joined where each but the last ends in `\`. `None`: they left.
    async fn input(&mut self) -> Result<Option<String>, Error> {
        let mut text = String::new();
        loop {
            if self.live {
                anstream::eprint!("{}", if text.is_empty() { "> " } else { "… " });
            }
            let line = tokio::select! {
                line = self.lines.next() => line.map_err(|e| Error::new(Kind::Usage, "stdin_unreadable", format!("Cozy couldn't read what was said: {e}")))?,
                () = self.signals.next() => {
                    if self.live {
                        anstream::eprintln!();
                    }
                    if text.is_empty() || !self.live {
                        return Ok(None);
                    }
                    text.clear();
                    continue;
                }
            };
            let Some(line) = line else {
                if self.live {
                    anstream::eprintln!();
                }
                return Ok(Some(text).filter(|text| !text.trim().is_empty()));
            };
            let line = line.trim_end_matches(['\n', '\r']);
            match line.strip_suffix('\\') {
                Some(more) => {
                    text.push_str(more);
                    text.push('\n');
                }
                None => {
                    text.push_str(line);
                    return Ok(Some(text));
                }
            }
        }
    }

    /// Does what `line` says: a command, or a message to the model. False: leave.
    async fn said(&mut self, line: &str) -> Result<bool, Error> {
        if let Some((name, rest)) = command(line) {
            return self.command(name, rest).await;
        }
        let text = line.trim();
        if text.is_empty() {
            return Ok(true);
        }
        let mut question = Message::new(Role::User, text);
        question.images = std::mem::take(&mut self.images);
        question.videos = std::mem::take(&mut self.videos);
        self.turn(self.messages.len(), question, self.seed.unwrap_or_else(fresh_seed)).await
    }

    async fn command(&mut self, name: &str, rest: &str) -> Result<bool, Error> {
        match name {
            "image" | "video" => {
                let file = self.send(&self.path(rest, name)?).await?;
                let held = if name == "image" { &mut self.images } else { &mut self.videos };
                held.push(file);
                self.note(&format!("Attached to your next message: {}, {}.", count(self.images.len(), "picture"), count(self.videos.len(), "video")));
            }
            "retry" => {
                let (kept, question) = self.last()?;
                return self.turn(kept, question, fresh_seed()).await;
            }
            "edit" => {
                if rest.is_empty() {
                    return Err(usage("Say what to ask instead: /edit <text>"));
                }
                let (kept, mut question) = self.last()?;
                question.text = rest.to_owned();
                return self.turn(kept, question, self.seed.unwrap_or_else(fresh_seed)).await;
            }
            "undo" => {
                let (kept, question) = self.last()?;
                // One that got no answer isn't in the conversation.
                if self.unsent.take().is_none() {
                    self.messages.truncate(kept);
                }
                self.note(&format!("Took back: {}", question.text.lines().next().unwrap_or_default()));
            }
            "system" => {
                self.system = rest.to_owned();
                self.note(if rest.is_empty() { "The model is told nothing about how to behave." } else { "The model is told so from now on." });
            }
            "think" => {
                self.think = match rest {
                    "on" => true,
                    "off" => false,
                    _ => return Err(usage("Say /think on or /think off")),
                };
                self.note(if self.think { "The model thinks before it answers." } else { "The model answers without thinking." });
            }
            "new" => {
                (self.messages, self.unsent, self.images, self.videos) = (vec![], None, vec![], vec![]);
                self.note("A new conversation.");
            }
            "save" => self.save(&self.path(rest, name)?)?,
            "load" => self.load(&self.path(rest, name)?).await?,
            "help" => self.note(HELP),
            "quit" | "exit" => return Ok(false),
            _ => return Err(usage(&format!("There is no /{name}: /help lists the commands. To say it to the model, start the line with a space"))),
        }
        Ok(true)
    }

    /// The last question, and how many messages come before it.
    fn last(&self) -> Result<(usize, Message), Error> {
        if let Some(unsent) = &self.unsent {
            return Ok(unsent.clone());
        }
        let at = self.messages.iter().rposition(|message| message.role == Role::User).ok_or_else(|| usage("Nothing was asked yet"))?;
        Ok((at, self.messages[at].clone()))
    }

    /// Asks `question` after the first `kept` messages, and keeps it and its answer in place of those after them. One that gets no answer
    /// leaves the conversation as it was. False: leave.
    async fn turn(&mut self, kept: usize, question: Message, seed: u64) -> Result<bool, Error> {
        self.turns += 1;
        let mut reply = Reply::new();
        let ended = self.answer(kept, &question, seed, &mut reply).await;
        let total = reply.began.elapsed();
        if (reply.stopped || ended.is_err()) && reply.text.is_empty() {
            reply.text = reply.heard.trim().to_owned();
        }
        if reply.stopped && ended.is_ok() && reply.finish.is_none() {
            reply.finish = Some("cancelled".into());
        }
        self.rest(&reply)?;
        let thinking = reply.thought.trim().to_owned();
        let error = match ended {
            Err(error) => Some(error),
            Ok(()) if reply.text.trim().is_empty() && !reply.stopped => Some(unsaid(&reply)),
            Ok(()) => None,
        };
        if error.is_some() || reply.text.trim().is_empty() {
            self.unsent = Some((kept, question));
        } else {
            self.unsent = None;
            self.messages.truncate(kept);
            self.messages.push(question);
            self.messages.push(Message { thinking: thinking.clone(), ..Message::new(Role::Assistant, reply.text.clone()) });
        }
        self.failed |= error.is_some() || (reply.stopped && !self.closed);
        if self.ctx.json {
            let ms = |took: Duration| (took.as_secs_f64() * 1e5).round() / 100.0;
            let told = Told {
                kind: "turn",
                turn: self.turns,
                run: reply.run.as_ref().map(handle),
                machine: reply.run.as_ref().and_then(|run| run.machine.as_deref()),
                seed,
                text: &reply.text,
                thinking: &thinking,
                finish_reason: reply.finish.as_deref(),
                usage: reply.usage.as_ref(),
                timings: Timings { first_token_ms: reply.first.map(ms), first_word_ms: reply.word.map(ms), total_ms: ms(total), tokens_per_second: reply.rate() },
                error: error.as_ref(),
            };
            self.closed |= output::try_ndjson(&told)? == output::StdoutState::Closed;
        } else {
            let tally = reply.tally();
            if !tally.is_empty() {
                self.note(&tally);
            }
            if let Some(error) = &error {
                output::refusal(self.ctx, error);
            }
            if self.live && self.unsent.is_some() {
                self.note("The conversation is as it was: /retry asks again, /edit <text> asks something else.");
            }
        }
        // A person who stops an answer goes on; a script that is stopped is done.
        Ok(self.live || !reply.stopped)
    }

    /// Runs the function on the conversation up to `kept` and `question`, and hears its answer into `reply`.
    async fn answer(&mut self, kept: usize, question: &Message, seed: u64, reply: &mut Reply) -> Result<(), Error> {
        let system = Some(&self.system).filter(|system| !system.is_empty()).map(|system| Message::new(Role::System, system.as_str()));
        let messages: Vec<&Message> = system.iter().chain(&self.messages[..kept]).chain([question]).collect();
        let mut input = Map::new();
        for (field, value) in [
            ("messages", Some(serde_json::to_value(messages).expect("messages serialize"))),
            ("thinking", Some(Value::from(self.think))),
            ("seed", Some(Value::from(seed))),
            ("max_tokens", self.max_tokens.map(Value::from)),
            ("temperature", self.temperature.map(Value::from)),
        ] {
            if let Some(value) = value.filter(|_| self.fields.contains(field)) {
                input.insert(field.to_owned(), value);
            }
        }
        let ask = RunRequest {
            target: self.function.clone(),
            hub: self.ctx.hub().to_string(),
            input: Some(input),
            terms: self.terms.clone(),
            project: Some(self.project.clone()),
            ..RunRequest::default()
        };
        let run = match self.home.take() {
            Some(home) => match self.submit(RunRequest { on: vec![On::Machine(home.clone())], ..ask.clone() }, reply).await {
                // A lost reply may already have started this turn. Only a definitive
                // placement refusal permits a different submission on another machine.
                Err(error) if !reply.stopped && may_retarget(&error, &home, &self.on) =>
                    self.submit(RunRequest { on: self.on.clone(), ..ask }, reply).await?,
                run => run?,
            },
            None => self.submit(RunRequest { on: self.on.clone(), ..ask }, reply).await?,
        };
        let ended = self.hear(&run, reply).await;
        self.home = reply.run.as_ref().and_then(|run| run.machine.clone());
        ended
    }

    /// Submits `ask` as `cozy run` does, its package made ready first. Ctrl-C is kept for the run it becomes: only then can it be canceled.
    async fn submit(&mut self, mut ask: RunRequest, reply: &mut Reply) -> Result<Run, Error> {
        let (ctx, key) = (self.ctx, mint_key());
        loop {
            let submitted = {
                let mut submitting = std::pin::pin!(submit_request(ctx, &mut ask, &key));
                loop {
                    tokio::select! {
                        submitted = &mut submitting => break submitted?,
                        () = self.signals.next(), if !reply.stopped => reply.stopped = true,
                    }
                }
            };
            if !submitted.preparing {
                return Ok(submitted.run);
            }
            let ready = if reply.stopped { submitted.run } else { settle(ctx, submitted.run).await? };
            if !settled(&ready) {
                reply.stopped = true;
                return Err(Error::new(Kind::Unavailable, "chat_stopped", "Stopped before the model was asked: what it needs is still being made ready."));
            }
            crate::update::after_update(ctx, &ready)?;
        }
    }

    /// Follows `run` to its end, its words said as they come. Ctrl-C cancels it, and waits for its last words unless pressed again.
    async fn hear(&mut self, run: &Run, reply: &mut Reply) -> Result<(), Error> {
        let calcifer = self.ctx.calcifer().await?;
        let address = RunAddress::of(run);
        reply.run = Some(run.clone());
        if reply.stopped {
            calcifer.cancel(&address).await?;
        }
        let mut warned = BTreeSet::new();
        let mut events = calcifer.events(&address, 0);
        loop {
            let event = {
                let mut reading = std::pin::pin!(events.next());
                loop {
                    tokio::select! {
                        event = &mut reading => break event,
                        () = self.signals.next() => {
                            if reply.stopped {
                                return Ok(());
                            }
                            reply.stopped = true;
                            calcifer.cancel(&address).await?;
                        }
                    }
                }
            };
            let event = event.ok_or_else(|| Error::new(Kind::Unavailable, "run_unfollowed", format!("Cozy lost sight of run {}.", handle(run))).next(format!("cozy run watch {}", handle(run))))??;
            if events.over() {
                self.over(reply)?;
            }
            match event {
                Event::OutputTextDelta { item_id, delta, .. } if reply.answers(&item_id) => {
                    let fresh = grow(&mut reply.heard, &delta);
                    if fresh.is_empty() {
                        continue;
                    }
                    if reply.word.is_none() && self.live && !reply.thought.is_empty() {
                        anstream::eprintln!("\n");
                    }
                    reply.token(true);
                    self.say(fresh)?;
                    if self.closed && !reply.stopped {
                        reply.stopped = true;
                        calcifer.cancel(&address).await?;
                    }
                }
                Event::ReasoningTextDelta { item_id, delta, .. } if reply.answers(&item_id) => {
                    let fresh = grow(&mut reply.thought, &delta);
                    if !fresh.is_empty() {
                        reply.token(false);
                        self.muse(fresh);
                    }
                }
                Event::Queued { run, .. } | Event::InProgress { run, .. } if reply.first.is_none() => {
                    let state = run.waiting.clone().or_else(|| run.machine_state.clone()).unwrap_or_else(|| "queued".into());
                    self.show(&match &run.machine {
                        Some(machine) => format!("{machine}: {state}"),
                        None => state,
                    });
                    reply.run = Some(run);
                }
                Event::Waiting { reason, .. } if reply.first.is_none() && !reason.is_empty() => self.show(&reason),
                Event::Progress { progress } if reply.first.is_none() => self.show(&said(&progress)),
                Event::Log { level, text, .. } if matches!(level.as_str(), "warn" | "warning" | "error") => {
                    if warned.insert(text.clone()) {
                        self.note(&format!("{level}: {text}"));
                    }
                }
                Event::Completed { run, .. } => {
                    let run = if run.result.is_some() { run } else { calcifer.run(&address).await? };
                    return self.whole(run, reply, events.heard());
                }
                Event::Canceled { run, .. } => {
                    reply.run = Some(run);
                    if reply.stopped {
                        return Ok(());
                    }
                    return Err(Error::new(Kind::Unavailable, "run_canceled", "The run was canceled before it answered."));
                }
                Event::Failed { run, .. } => {
                    let reason = run.reason.clone().unwrap_or_default();
                    let message = if reason.message.is_empty() { "The run failed.".to_owned() } else { reason.message };
                    let next = reason.next.into_iter().take(1).chain([format!("cozy run watch {} --full", handle(&run))]).collect();
                    let code = if reason.code.is_empty() { "run_failed".to_owned() } else { reason.code };
                    reply.run = Some(run);
                    return Err(Error::new(Kind::Unavailable, code, message).with_next(next));
                }
                _ => {}
            }
        }
    }

    /// The run ended with its answer whole: what wasn't heard of it is said, and its numbers are kept.
    fn whole(&mut self, run: Run, reply: &mut Reply, heard: &Heard) -> Result<(), Error> {
        let result = run.result.clone().unwrap_or_default();
        reply.text = result["texts"][0].as_str().or_else(|| result["text"].as_str()).unwrap_or_default().trim().to_owned();
        reply.finish = Some(result["finish_reason"].as_str().unwrap_or("stop").to_owned());
        if reply.finish.as_deref() == Some("capacity") && result["capacity_resource"] == "kv_cache" {
            reply.finish = Some("kv_cache".to_owned());
        }
        reply.usage = result.get("usage").filter(|usage| usage.is_object()).cloned();
        let stale = heard.stale_reasoning(&run);
        reply.run = Some(run);
        let rest = match heard.rest(reply.item.as_deref().unwrap_or_default(), &reply.text)
            .filter(|_| !stale) {
            Some(rest) => rest.to_owned(),
            None => {
                self.over(reply)?;
                reply.text.clone()
            }
        };
        if !rest.is_empty() {
            if reply.word.is_none() {
                reply.token(true);
            }
            self.say(&rest)?;
        }
        Ok(())
    }

    /// What was said is no part of the answer: another attempt at its run answers otherwise.
    fn over(&mut self, reply: &mut Reply) -> Result<(), Error> {
        if reply.word.is_some() {
            self.say(output::STARTED_OVER)?;
        } else if self.live && !reply.thought.is_empty() {
            anstream::eprint!("{DIM}{}{DIM:#}", output::STARTED_OVER);
        }
        (reply.item, reply.first, reply.word) = (None, None, None);
        reply.heard.clear();
        reply.thought.clear();
        Ok(())
    }

    /// Words of the answer, on stdout.
    fn say(&mut self, words: &str) -> Result<(), Error> {
        self.settle_status();
        if self.ctx.json || self.closed {
            return Ok(());
        }
        let words = if self.ctx.term.stdout { printable(words) } else { Cow::Borrowed(words) };
        let mut out = io::stdout().lock();
        let state = output::stdout_state(out.write_all(words.as_bytes()).and_then(|()| out.flush()))
            .map_err(|e| Error::internal("stdout_write", format!("Could not write the answer: {e}")))?;
        self.closed |= state == output::StdoutState::Closed;
        Ok(())
    }

    /// What it thinks, dim, for a person.
    fn muse(&mut self, words: &str) {
        self.settle_status();
        if self.live {
            anstream::eprint!("{DIM}{}{DIM:#}", printable(words));
        }
    }

    /// The answer's last line ended, wherever it was being written.
    fn rest(&mut self, reply: &Reply) -> Result<(), Error> {
        self.settle_status();
        if reply.word.is_some() {
            return self.say("\n");
        }
        if self.live && !reply.thought.is_empty() {
            anstream::eprintln!();
        }
        Ok(())
    }

    /// Where the run is before it says anything, in one line redrawn in place.
    fn show(&mut self, text: &str) {
        if !self.live {
            return;
        }
        let line = self.status.get_or_insert_with(|| {
            let line = Line::stderr(true, None, |s| format!("{} {} {}", s.spinner(), s.msg(), s.elapsed()));
            line.steady(Duration::from_millis(120));
            line
        });
        line.set_message(api::names::shown(text));
    }

    fn settle_status(&mut self) {
        if let Some(line) = self.status.take() {
            line.finish_and_clear();
        }
    }

    fn note(&self, text: &str) {
        match &self.status {
            Some(line) => line.println(text),
            None => output::aside(self.ctx, text),
        }
    }

    /// A command that failed: said, and the chat goes on.
    fn refuse(&mut self, error: &Error) -> Result<(), Error> {
        self.settle_status();
        self.failed = true;
        // Nothing more can be said to a stdout that can't be written.
        if error.code == "stdout_write" {
            return Err(error.clone());
        }
        if self.ctx.json {
            self.closed |= output::try_ndjson(&Refused { kind: "error", error })? == output::StdoutState::Closed;
        } else {
            output::refusal(self.ctx, error);
        }
        Ok(())
    }

    /// The path `text` spells after a command, as typed or dropped on a terminal (quoted, or its spaces escaped).
    fn path(&self, text: &str, command: &str) -> Result<PathBuf, Error> {
        let bare = ['"', '\''].iter().find_map(|quote| text.strip_prefix(*quote)?.strip_suffix(*quote));
        let text = match bare {
            Some(bare) => bare.to_owned(),
            None if cfg!(unix) => text.replace("\\ ", " "),
            None => text.to_owned(),
        };
        if text.trim().is_empty() {
            return Err(usage(&format!("Name a file: /{command} <path>")));
        }
        let here = std::env::current_dir().map_err(|e| Error::new(Kind::Unavailable, "cwd", format!("the current directory: {e}")))?;
        Ok(api::target::spelled(&text, &here, &self.ctx.user_home))
    }

    /// The file at `path`, held for the project's runs: what names it in a message. Ctrl-C stops it.
    async fn send(&mut self, path: &Path) -> Result<String, Error> {
        let (ctx, project) = (self.ctx, self.project.as_str());
        let sending = async { Sender::for_project(ctx, project).await?.quiet().file(path).await };
        tokio::select! {
            sent = sending => Ok(sent?.to_string()),
            () = self.signals.next() => Err(Error::new(Kind::Unavailable, "chat_stopped", format!("Stopped: {} wasn't sent.", path.display()))),
        }
    }

    /// Writes the conversation to `path`: a new file, or one that holds a conversation.
    fn save(&self, path: &Path) -> Result<(), Error> {
        if path.exists() && conversation(path).is_err() {
            return Err(Error::new(Kind::Conflict, "file_exists", format!("{} is there already and holds no conversation. Name another file.", path.display())));
        }
        let system = Some(&self.system).filter(|system| !system.is_empty()).map(|system| Message::new(Role::System, system.as_str()));
        let unsent = self.unsent.as_ref().filter(|(kept, _)| *kept == self.messages.len()).map(|(_, question)| question);
        let messages: Vec<&Message> = system.iter().chain(&self.messages).chain(unsent).collect();
        let mut text = serde_json::to_string_pretty(&messages).expect("messages serialize");
        text.push('\n');
        std::fs::write(path, text).map_err(|e| Error::new(Kind::Unavailable, "file_unwritable", format!("{}: {e}", path.display())))?;
        self.note(&format!("Saved {} to {}", count(messages.len(), "message"), path.display()));
        Ok(())
    }

    /// Goes on with the conversation at `path` in place of this one. A file it names by a path is sent first.
    async fn load(&mut self, path: &Path) -> Result<(), Error> {
        let mut messages = conversation(path)?;
        let dir = path.parent().unwrap_or(Path::new("."));
        for message in &mut messages {
            for file in message.images.iter_mut().chain(&mut message.videos) {
                if !file.starts_with("sha256:") {
                    *file = self.send(&api::target::spelled(file, dir, &self.ctx.user_home)).await?;
                }
            }
        }
        let (system, mut messages): (Vec<Message>, Vec<Message>) = messages.into_iter().partition(|message| message.role == Role::System);
        // A question at its end was never answered.
        self.unsent = messages.pop_if(|last| last.role == Role::User).map(|question| (messages.len(), question));
        self.system = system.into_iter().map(|message| message.text).collect::<Vec<_>>().join("\n\n");
        (self.messages, self.images, self.videos) = (messages, vec![], vec![]);
        self.note(&format!("Loaded {} from {}", count(self.messages.len() + usize::from(self.unsent.is_some()), "message"), path.display()));
        if self.unsent.is_some() {
            self.note("Its last question has no answer: /retry asks it.");
        }
        Ok(())
    }
}

fn may_retarget(error: &Error, home: &str, requested: &[On]) -> bool {
    matches!(error.code.as_str(), "machine_not_found" | "machine_unavailable")
        && !requested.iter().any(|on| matches!(on, On::New(_)))
        && !matches!(requested, [On::Machine(name)] if name == home)
}

#[test]
fn a_lost_submission_reply_never_starts_a_second_chat_run() {
    let lost = Error::new(Kind::Unavailable, "response_unreadable", "response lost");
    assert!(!may_retarget(&lost, "local", &[On::Any]));
    let gone = Error::new(Kind::Unavailable, "machine_not_found", "gone");
    assert!(may_retarget(&gone, "local", &[On::Any]));
    assert!(!may_retarget(&gone, "local", &[On::Machine("local".into())]));
    assert!(!may_retarget(&gone, "local", &[On::New(None)]));
}

/// `/name rest`. A path (`/etc/hosts`) or anything after a space is said to the model.
fn command(line: &str) -> Option<(&str, &str)> {
    let line = line.strip_prefix('/')?;
    let (name, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    (!name.is_empty() && name.bytes().all(|b| b.is_ascii_alphabetic())).then(|| (name, rest.trim()))
}

/// Adds `delta` to what was `heard`, and answers what it added past the blank space every answer may begin with.
fn grow<'a>(heard: &mut String, delta: &'a str) -> &'a str {
    let fresh = if heard.is_empty() {
        delta.trim_start()
    } else {
        delta
    };
    heard.push_str(fresh);
    fresh
}

/// `words` with nothing in them that would move a terminal's cursor or change its state.
fn printable(words: &str) -> Cow<'_, str> {
    let steers = |c: char| c.is_control() && !matches!(c, '\n' | '\t');
    match words.contains(steers) {
        true => Cow::Owned(words.replace(steers, "")),
        false => Cow::Borrowed(words),
    }
}

/// The conversation saved at `path`.
fn conversation(path: &Path) -> Result<Vec<Message>, Error> {
    let text = std::fs::read(path).map_err(|e| Error::new(Kind::Usage, "file_unreadable", format!("{}: {e}", path.display())))?;
    serde_json::from_slice(&text).map_err(|e| Error::new(Kind::Validation, "not_a_conversation", format!("{} holds no conversation: {e}", path.display())))
}

/// Why a run that ended well said nothing.
fn unsaid(reply: &Reply) -> Error {
    match reply.finish.as_deref() {
        Some("length") => Error::new(Kind::Validation, "answer_empty", "The model reached its token limit before it answered.")
            .remedy("raise --max-tokens, or turn thinking off with `/think off`"),
        Some("capacity") => Error::new(Kind::Validation, "answer_empty", "The conversation fills the model's context, so there is no room for an answer.")
            .remedy("make room with `/undo`, or start again with `/new`"),
        _ => Error::new(Kind::Unavailable, "answer_empty", "The model answered nothing."),
    }
}

fn usage(message: &str) -> Error {
    Error::new(Kind::Usage, "chat_command", format!("{message}."))
}

fn count(n: usize, what: &str) -> String {
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}

/// A seed no turn had before, small enough for any JSON reader (53 bits).
fn fresh_seed() -> u64 {
    let mut bytes = [0u8; 8];
    getrandom::fill(&mut bytes).expect("the OS has randomness");
    u64::from_le_bytes(bytes) >> 11
}
