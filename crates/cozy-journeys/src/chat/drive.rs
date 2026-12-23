//! Drives chats the way a person's programs do: `cozy run`, `cozy chat` and Calcifer's Responses API, noting when each word arrives.
use std::{
    io::{BufRead, BufReader, Read as _, Write as _},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    thread::JoinHandle,
    time::{Duration, Instant},
};

use api::calcifer::Holder;
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{content::Message, pictures};
use crate::harness::{
    CozyEnv, CozyRunner, JourneyError, ScratchProject, compact_error, parse_last_json, random_hex,
};

/// One answer, and what was measured of it from outside. Times count from when it was asked, the command's own start included.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Reply {
    pub(super) text: String,
    pub(super) thinking: String,
    /// The words as they came, one after another.
    pub(super) streamed: String,
    pub(super) pieces: usize,
    pub(super) finish: String,
    /// Why its run did not complete.
    pub(super) failure: Option<String>,
    pub(super) prompt_tokens: u64,
    pub(super) cached_tokens: u64,
    pub(super) completion_tokens: u64,
    pub(super) drafted_tokens: u64,
    pub(super) first_word_ms: Option<u64>,
    pub(super) longest_pause_ms: Option<u64>,
    pub(super) total_ms: u64,
    pub(super) tokens_per_s: Option<f64>,
    pub(super) run: String,
    pub(super) memoized: bool,
    /// Inputs its function took no notice of.
    pub(super) ignored: Vec<String>,
    /// Pieces lost, repeated or out of place in the stream.
    pub(super) stream_faults: Vec<String>,
}

impl Reply {
    /// The answer in a run's record, with nothing of how it arrived.
    pub(super) fn recorded(run: &Value) -> Self {
        let mut reply = Self::default();
        reply.settle(run);
        reply
    }

    /// Reads a run's record: its answer, why it ended, its token counts.
    fn settle(&mut self, run: &Value) {
        let result = &run["result"];
        let text = ["/texts/0", "/text"]
            .iter()
            .find_map(|at| result.pointer(at)?.as_str());
        self.text = text.map_or_else(|| self.streamed.clone(), str::to_owned);
        self.finish = result
            .pointer("/finish_reasons/0")
            .unwrap_or(&result["finish_reason"])
            .as_str()
            .unwrap_or_default()
            .to_owned();
        self.usage(&result["usage"]);
        self.run = run["id"].as_str().unwrap_or_default().to_owned();
        self.memoized = run
            .pointer("/memo/memoized")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let adjusted = run["adjustments"].as_array().into_iter().flatten();
        self.ignored = adjusted
            .filter(|row| row["kind"] == "ignored")
            .filter_map(|row| row["field"].as_str().map(str::to_owned))
            .collect();
        if run["status"] != "completed" {
            let said = |key: &str| run["reason"][key].as_str().unwrap_or_default().to_owned();
            self.failure = Some(format!(
                "{} [{}] {}",
                run["status"].as_str().unwrap_or("unknown"),
                said("code"),
                said("message")
            ));
        }
    }

    fn usage(&mut self, usage: &Value) {
        let count = |key: &str| usage[key].as_u64().unwrap_or(0);
        (self.prompt_tokens, self.cached_tokens) = (count("prompt_tokens"), count("cached_tokens"));
        (self.completion_tokens, self.drafted_tokens) =
            (count("completion_tokens"), count("drafted_tokens"));
    }

    /// Tokens its prompt had that no cache held.
    pub(super) fn new_tokens(&self) -> u64 {
        self.prompt_tokens.saturating_sub(self.cached_tokens)
    }
}

/// How a turn is asked.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct How<'a> {
    /// The most likely token each time, with no penalties: two runs can be compared. Otherwise the model's published settings.
    pub(super) greedy: bool,
    pub(super) thinking: bool,
    pub(super) max_tokens: u32,
    pub(super) seed: Option<u64>,
    pub(super) draft: Option<&'a str>,
}

impl How<'_> {
    pub(super) fn greedy(max_tokens: u32) -> Self {
        Self {
            greedy: true,
            max_tokens,
            ..Self::default()
        }
    }
}

/// What the suite runs against.
pub(super) struct Target {
    pub(super) runner: CozyRunner,
    pub(super) machine: String,
    pub(super) function: String,
    pub(super) model: Option<String>,
    pub(super) lane: Option<String>,
    pub(super) image_tool: String,
    /// Where the drawings are written.
    pub(super) pictures: PathBuf,
}

impl Target {
    /// A fresh project on this machine, removed when dropped. No conversation is kept between projects, so its cache is empty.
    pub(super) fn project(&self, tag: &str) -> Result<ScratchProject, JourneyError> {
        let scratch = ScratchProject::allocate(&format!("chat_{tag}"), self.env().clone(), false)?;
        let path = scratch.path.to_string_lossy().into_owned();
        self.runner.run_ok(
            "create a chat project",
            &["new", &path, "--unencrypted", "--no-open", "--json"],
            &scratch.support_dir,
        )?;
        self.runner.run_ok(
            "pin its machine",
            &["machine", "use", &self.machine],
            &scratch.path,
        )?;
        Ok(scratch)
    }

    fn env(&self) -> &CozyEnv {
        self.runner.env()
    }

    /// `cozy run <function>` with the whole conversation, followed to its end.
    pub(super) fn ask(
        &self,
        project: &ScratchProject,
        messages: &[Message],
        how: How<'_>,
    ) -> Result<Reply, JourneyError> {
        let mut following = self.follow(project, messages, how)?;
        while following.read()? {}
        following.end()
    }

    pub(super) fn follow(
        &self,
        project: &ScratchProject,
        messages: &[Message],
        how: How<'_>,
    ) -> Result<Following, JourneyError> {
        Following::open(
            self.env(),
            &self.asking(project, messages, how)?,
            &project.path,
        )
    }

    /// Submits the turn and leaves it running: its run's id.
    pub(super) fn submit(
        &self,
        project: &ScratchProject,
        messages: &[Message],
        how: How<'_>,
    ) -> Result<String, JourneyError> {
        let mut args = self.asking(project, messages, how)?;
        args.push("--detach".into());
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let said = self
            .runner
            .run_json("submit a detached answer", &args, &project.path)?;
        crate::journeys::run_record(&said)["id"]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| JourneyError::Assertion(format!("a detached run has no id: {said}")))
    }

    /// Follows run `id` from its start, as `cozy run watch` does for someone who comes back.
    pub(super) fn watch(
        &self,
        project: &ScratchProject,
        id: &str,
    ) -> Result<Following, JourneyError> {
        Following::open(
            self.env(),
            &["run", "watch", id, "--json"].map(str::to_owned),
            &project.path,
        )
    }

    /// The run's record, whatever became of it: `cozy run show` also exits with an error for a run that was canceled.
    pub(super) fn show(&self, project: &ScratchProject, id: &str) -> Result<Value, JourneyError> {
        let label = format!("run show {id} --full");
        let args = ["run", "show", id, "--full", "--json"];
        let shown = self.runner.run_raw(&label, &args, &project.path)?;
        match parse_last_json(&shown.stdout) {
            Ok(run) if run["status"].is_string() => Ok(run),
            _ => Err(JourneyError::CommandFailed {
                label,
                exit_code: shown.exit_code,
                summary: compact_error(&shown),
            }),
        }
    }

    fn asking(
        &self,
        project: &ScratchProject,
        messages: &[Message],
        how: How<'_>,
    ) -> Result<Vec<String>, JourneyError> {
        let wire: Vec<Value> = messages.iter().map(Message::wire).collect();
        let mut input =
            json!({"messages": wire, "thinking": how.thinking, "max_tokens": how.max_tokens});
        if how.greedy {
            input["temperature"] = json!(0.0);
            input["presence_penalty"] = json!(0.0);
        }
        if let Some(seed) = how.seed {
            input["seed"] = json!(seed);
        }
        if let Some(draft) = how.draft {
            input["draft_policy"] = json!(draft);
        }
        // A file: a long conversation is more than one argument may hold.
        let file = project
            .write_support_file(&format!("ask-{}.json", random_hex(6)), &input.to_string())?;
        let mut args = vec![
            "run".to_owned(),
            self.function.clone(),
            "--on".into(),
            self.machine.clone(),
            "--input".into(),
            file.display().to_string(),
        ];
        if let Some(model) = &self.model {
            args.extend(["--model".into(), format!("model={model}")]);
        }
        if let Some(lane) = &self.lane {
            args.extend(["--lane".into(), lane.clone()]);
        }
        for (n, message) in messages.iter().enumerate() {
            for (i, name) in message.pictures.iter().enumerate() {
                let picture = pictures::file(&self.pictures, name)?;
                args.extend([
                    "--file".into(),
                    format!("messages.{n}.images.{i}={}", picture.display()),
                ]);
            }
        }
        args.push("--json".into());
        Ok(args)
    }

    /// The project's newest run, in full; None before its first.
    pub(super) fn newest(&self, project: &ScratchProject) -> Result<Option<Value>, JourneyError> {
        let runs = self.runner.run_json(
            "find the newest run",
            &["run", "ls", "--limit", "1", "--json"],
            &project.path,
        )?;
        runs.pointer("/runs/0/id")
            .and_then(Value::as_str)
            .map(|id| self.show(project, id))
            .transpose()
    }

    /// Returns once `project`'s first run has written at least `bytes`, heard as any reader hears it.
    pub(super) fn wait_for_words(
        &self,
        project: &ScratchProject,
        bytes: usize,
    ) -> Result<(), JourneyError> {
        let run = loop {
            if let Some(run) = self.newest(project)? {
                break run;
            }
            std::thread::sleep(POLL);
        };
        let mut heard = self.watch(project, run["id"].as_str().unwrap_or_default())?;
        // A kept answer has no spaces at its ends.
        while heard.reply.streamed.trim().len() < bytes {
            if !heard.read()? {
                return Err(JourneyError::Assertion(
                    "the answer ended before it could be stopped halfway".into(),
                ));
            }
        }
        heard.leave().map(drop)
    }
}

/// How often something with no event to wait for is looked at again.
pub(super) const POLL: Duration = Duration::from_millis(50);

/// A `cozy` command that prints one JSON object per line, and its stderr.
struct Lines {
    child: Child,
    out: BufReader<ChildStdout>,
    err: Option<JoinHandle<String>>,
    label: String,
}

impl Lines {
    fn spawn(mut command: Command, label: &str) -> Result<Self, JourneyError> {
        let mut child = command.spawn()?;
        let missing = || JourneyError::Assertion(format!("{label}: its output isn't piped"));
        let out = BufReader::new(child.stdout.take().ok_or_else(missing)?);
        let mut stderr = child.stderr.take().ok_or_else(missing)?;
        // Read as it comes: a full pipe would stop the command.
        let err = std::thread::spawn(move || {
            let mut said = vec![];
            let _ = stderr.read_to_end(&mut said);
            String::from_utf8_lossy(&said).into_owned()
        });
        Ok(Self {
            child,
            out,
            err: Some(err),
            label: label.to_owned(),
        })
    }

    /// The next JSON object; None once the command has closed its output.
    fn next(&mut self) -> Result<Option<Value>, JourneyError> {
        let mut line = String::new();
        while self.out.read_line(&mut line)? > 0 {
            if let Ok(value @ Value::Object(_)) = serde_json::from_str(line.trim()) {
                return Ok(Some(value));
            }
            line.clear();
        }
        Ok(None)
    }

    /// Why the command said nothing usable.
    fn failed(&mut self, said: Option<Value>) -> JourneyError {
        let exit_code = self
            .child
            .wait()
            .ok()
            .and_then(|status| status.code())
            .unwrap_or(-1);
        let stderr = self
            .err
            .take()
            .and_then(|err| err.join().ok())
            .unwrap_or_default();
        let summary = said.map_or_else(|| stderr.trim().to_owned(), |said| said.to_string());
        JourneyError::CommandFailed {
            label: self.label.clone(),
            exit_code,
            summary,
        }
    }
}

/// A `cozy run … --json` or `cozy run watch … --json` as it goes.
pub(super) struct Following {
    lines: Lines,
    started: Instant,
    last: Option<Instant>,
    first: Option<Instant>,
    /// The output it follows: the first that says any words.
    item: Option<String>,
    said: Option<Value>,
    record: Option<Value>,
    /// The attempt at the run its words are of.
    attempt: u64,
    pub(super) reply: Reply,
}

impl Following {
    fn open(env: &CozyEnv, args: &[String], cwd: &Path) -> Result<Self, JourneyError> {
        let started = Instant::now();
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let lines = Lines::spawn(
            env.build_command(&args, cwd),
            &format!("cozy {}", args.get(..2).unwrap_or_default().join(" ")),
        )?;
        Ok(Self {
            lines,
            started,
            last: None,
            first: None,
            item: None,
            said: None,
            record: None,
            attempt: 0,
            reply: Reply::default(),
        })
    }

    /// Reads one event; false once there are no more.
    pub(super) fn read(&mut self) -> Result<bool, JourneyError> {
        let Some(event) = self.lines.next()? else {
            return Ok(false);
        };
        let delta = event["delta"].as_str().unwrap_or_default();
        match event["type"].as_str().unwrap_or_default() {
            "output_text.delta" => {
                let item = event["item_id"].as_str().unwrap_or_default();
                let mine = self.item.get_or_insert_with(|| item.to_owned()).as_str() == item;
                if mine {
                    self.attempt(event["attempt"].as_u64());
                    self.word(delta, event["byte_offset"].as_u64());
                }
            }
            "reasoning_text.delta" => self.reply.thinking.push_str(delta),
            "run.completed" | "run.failed" | "run.canceled" | "run.record" => {
                self.record = Some(event["run"].clone())
            }
            // A settled run's record, which `cozy run watch` prints alone.
            "" if event["status"].is_string() && event["target"].is_string() => {
                self.record = Some(event)
            }
            "" => self.said = Some(event),
            _ => {}
        }
        Ok(true)
    }

    /// Another attempt at the run answers from its start: its words are never put after the first's.
    fn attempt(&mut self, attempt: Option<u64>) {
        let Some(attempt) = attempt.filter(|attempt| *attempt > self.attempt) else {
            return;
        };
        self.attempt = attempt;
        if !self.reply.streamed.is_empty() {
            self.reply.streamed.clear();
            self.reply.stream_faults.push(format!(
                "the run started over: attempt {attempt} answers otherwise"
            ));
        }
    }

    fn word(&mut self, delta: &str, at: Option<u64>) {
        let now = Instant::now();
        let had = self.reply.streamed.len();
        if let Some(at) = at.filter(|at| *at != had as u64) {
            self.reply.stream_faults.push(format!(
                "a piece of the stream starts at byte {at}, after {had} bytes had come"
            ));
        }
        match self.last {
            Some(last) => {
                self.reply.longest_pause_ms = self.reply.longest_pause_ms.max(Some(ms(now - last)))
            }
            None => {
                self.first = Some(now);
                self.reply.first_word_ms = Some(ms(now - self.started));
            }
        }
        self.last = Some(now);
        self.reply.streamed.push_str(delta);
        self.reply.pieces += 1;
    }

    pub(super) fn end(mut self) -> Result<Reply, JourneyError> {
        let Some(record) = self.record.take() else {
            let said = self.said.take();
            return Err(self.lines.failed(said));
        };
        self.lines.child.wait()?;
        let mut reply = self.reply;
        reply.total_ms = ms(self.started.elapsed());
        reply.settle(&record);
        let writing = self
            .last
            .zip(self.first)
            .map(|(last, first)| (last - first).as_secs_f64());
        reply.tokens_per_s = writing
            .filter(|s| *s > 0.0 && reply.completion_tokens > 1)
            .map(|s| (reply.completion_tokens - 1) as f64 / s);
        Ok(reply)
    }

    /// Stops following, as closing the terminal does: the run goes on.
    pub(super) fn leave(mut self) -> Result<Reply, JourneyError> {
        self.lines.child.kill()?;
        self.lines.child.wait()?;
        Ok(self.reply)
    }
}

/// One `cozy chat --json`: a turn a line in, an object a turn out.
pub(super) struct Chat {
    lines: Lines,
    stdin: Option<ChildStdin>,
}

impl Chat {
    pub(super) fn open(
        target: &Target,
        project: &ScratchProject,
        system: &str,
        how: How<'_>,
    ) -> Result<Self, JourneyError> {
        let most = how.max_tokens.to_string();
        let mut args = vec![
            "chat",
            target.function.as_str(),
            "--on",
            target.machine.as_str(),
            "--max-tokens",
            most.as_str(),
            "--json",
        ];
        if !system.is_empty() {
            args.extend(["--system", system]);
        }
        if how.greedy {
            args.extend(["--temperature", "0"]);
        }
        if how.thinking {
            args.push("--think");
        }
        if let Some(model) = &target.model {
            args.extend(["--model", model.as_str()]);
        }
        let mut command = target.env().build_command(&args, &project.path);
        command.stdin(Stdio::piped());
        let mut lines = Lines::spawn(command, "cozy chat")?;
        let stdin = lines.child.stdin.take();
        Ok(Self { lines, stdin })
    }

    /// Says `line` (a message or a `/command`) and waits for the turn it makes.
    pub(super) fn say(&mut self, line: &str) -> Result<Reply, JourneyError> {
        self.send(line)?;
        self.hear()
    }

    pub(super) fn send(&mut self, line: &str) -> Result<(), JourneyError> {
        let one_line = line.split_whitespace().collect::<Vec<_>>().join(" ");
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| JourneyError::Assertion("this chat was closed".into()))?;
        if let Err(error) = writeln!(stdin, "{one_line}").and_then(|()| stdin.flush()) {
            // It has already gone: what it said tells why.
            let said = self.lines.next().ok().flatten();
            return Err(if error.kind() == std::io::ErrorKind::BrokenPipe {
                self.lines.failed(said)
            } else {
                error.into()
            });
        }
        Ok(())
    }

    /// The next turn's answer.
    pub(super) fn hear(&mut self) -> Result<Reply, JourneyError> {
        while let Some(said) = self.lines.next()? {
            if let Some(reply) = turn(&said) {
                return Ok(reply);
            }
            if said["error"].is_object() {
                return Err(JourneyError::CommandFailed {
                    label: "cozy chat".into(),
                    exit_code: 0,
                    summary: said.to_string(),
                });
            }
        }
        Err(self.lines.failed(None))
    }

    /// Ends the chat, as closing its input does.
    pub(super) fn close(mut self) -> Result<(), JourneyError> {
        drop(self.stdin.take());
        if !self.lines.child.wait()?.success() {
            return Err(self.lines.failed(None));
        }
        Ok(())
    }
}

/// A turn `cozy chat --json` printed; None for an object that is none, such as a refused command.
fn turn(said: &Value) -> Option<Reply> {
    let text = said["text"].as_str()?;
    let word = |key: &str| said[key].as_str().unwrap_or_default().to_owned();
    let time = |name: &str| said["timings"][name].as_f64();
    let mut reply = Reply {
        text: text.to_owned(),
        thinking: word("thinking"),
        finish: word("finish_reason"),
        run: word("run"),
        first_word_ms: time("first_word_ms").map(|t| t as u64),
        tokens_per_s: time("tokens_per_second"),
        total_ms: time("total_ms").unwrap_or_default() as u64,
        ..Reply::default()
    };
    reply.usage(&said["usage"]);
    if !said["error"].is_null() {
        reply.failure = Some(said["error"].to_string());
    }
    Some(reply)
}

/// `cozy chat` as a person types at it: in a terminal of its own (`script`, of util-linux), where Ctrl-C stops an answer and the
/// conversation goes on. What it holds is read back with `/save`.
pub(super) struct Typed {
    child: Child,
    keys: ChildStdin,
    /// All it wrote on its terminal.
    screen: Option<JoinHandle<String>>,
    saves: PathBuf,
    saved: usize,
}

impl Typed {
    pub(super) fn open(
        target: &Target,
        project: &ScratchProject,
        system: &str,
        how: How<'_>,
    ) -> Result<Self, JourneyError> {
        let most = how.max_tokens.to_string();
        let cozy = target.env().cozy_bin.to_string_lossy();
        let mut words: Vec<&str> = vec![
            &*cozy,
            "chat",
            target.function.as_str(),
            "--on",
            target.machine.as_str(),
            "--max-tokens",
            most.as_str(),
            "--system",
            system,
        ];
        if how.greedy {
            words.extend(["--temperature", "0"]);
        }
        if let Some(model) = &target.model {
            words.extend(["--model", model.as_str()]);
        }
        let line = words
            .iter()
            .map(|word| format!("'{}'", word.replace('\'', r"'\''")))
            .collect::<Vec<_>>()
            .join(" ");
        let mut command = Command::new("script");
        command
            .args(["-qfec", &line, "/dev/null"])
            .current_dir(&project.path)
            .env_remove("COZY_HOME")
            .env("TERM", "xterm");
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let missing =
            || JourneyError::Assertion("script: its input and output aren't piped".into());
        let keys = child.stdin.take().ok_or_else(missing)?;
        let mut out = child.stdout.take().ok_or_else(missing)?;
        let screen = std::thread::spawn(move || {
            let mut said = vec![];
            let _ = out.read_to_end(&mut said);
            String::from_utf8_lossy(&said).into_owned()
        });
        Ok(Self {
            child,
            keys,
            screen: Some(screen),
            saves: project.support_dir.clone(),
            saved: 0,
        })
    }

    pub(super) fn line(&mut self, text: &str) -> Result<(), JourneyError> {
        writeln!(self.keys, "{text}")?;
        Ok(self.keys.flush()?)
    }

    pub(super) fn ctrl_c(&mut self) -> Result<(), JourneyError> {
        self.keys.write_all(&[3])?;
        Ok(self.keys.flush()?)
    }

    /// The conversation once everything typed so far is done: `/save` waits its turn as any line does.
    pub(super) fn conversation(&mut self) -> Result<Vec<Message>, JourneyError> {
        self.saved += 1;
        let path = self.saves.join(format!("conversation-{}.json", self.saved));
        self.line(&format!("/save {}", path.display()))?;
        loop {
            // Half a file doesn't parse: it is read again.
            if let Some(messages) = std::fs::read(&path)
                .ok()
                .and_then(|text| serde_json::from_slice(&text).ok())
            {
                return Ok(messages);
            }
            if let Some(status) = self.child.try_wait()? {
                let summary = self
                    .screen
                    .take()
                    .and_then(|screen| screen.join().ok())
                    .unwrap_or_default();
                return Err(JourneyError::CommandFailed {
                    label: "cozy chat in a terminal".into(),
                    exit_code: status.code().unwrap_or(-1),
                    summary,
                });
            }
            std::thread::sleep(POLL);
        }
    }

    pub(super) fn quit(mut self) -> Result<(), JourneyError> {
        self.line("/quit")?;
        self.child.wait()?;
        Ok(())
    }
}

/// Calcifer's Responses API, as a program with its bearer calls it.
pub(super) struct Responses {
    http: reqwest::Client,
    at: Holder,
}

impl Responses {
    /// Finds Calcifer by the record it publishes beside its lock (`docs/CALCIFER-API.md`, "Clients and discovery").
    pub(super) fn find() -> Result<Self, JourneyError> {
        let dir = |key: &str, below: &str| {
            std::env::var_os(key).map(|dir| PathBuf::from(dir).join(below))
        };
        let places = [dir("XDG_RUNTIME_DIR", "cozy"), dir("HOME", ".cozy/run")];
        let found = places
            .into_iter()
            .flatten()
            .find_map(|dir| std::fs::read(dir.join("calcifer.lock.holder")).ok());
        let record = found.ok_or_else(|| {
            JourneyError::Assertion("no Calcifer has published where it listens".into())
        })?;
        // No time limit: an answer takes as long as it takes.
        Ok(Self {
            http: reqwest::Client::new(),
            at: serde_json::from_slice(&record)?,
        })
    }

    /// One streamed answer to `messages`, greedy, in `project`.
    pub(super) async fn stream(
        &self,
        target: &Target,
        project: &ScratchProject,
        messages: &[Message],
        how: How<'_>,
    ) -> Result<Sse, JourneyError> {
        let model = target.model.as_ref().map_or_else(
            || target.function.clone(),
            |model| format!("{}:{model}", target.function),
        );
        let mut input = vec![];
        for message in messages {
            let mut content = vec![];
            for name in &message.pictures {
                content.push(json!({"type": "input_image", "image_url": data_url(name)?}));
            }
            let kind = if message.role == "assistant" {
                "output_text"
            } else {
                "input_text"
            };
            content.push(json!({"type": kind, "text": message.text}));
            input.push(json!({"type": "message", "role": message.role, "content": content}));
        }
        let body = json!({
            "model": model, "input": input, "stream": true, "temperature": 0, "max_output_tokens": how.max_tokens,
            "reasoning": {"effort": if how.thinking { "medium" } else { "none" }}, "metadata": {"project": project.path},
        });
        let request = self
            .http
            .post(format!("http://{}/v1/openai/responses", self.at.address))
            .bearer_auth(&self.at.token)
            .json(&body);
        let answer = request
            .send()
            .await
            .map_err(|e| http("the Responses API", &e))?;
        let status = answer.status();
        if !status.is_success() {
            let said = answer.text().await.unwrap_or_default();
            return Err(JourneyError::Assertion(format!(
                "the Responses API answered {status}: {said}"
            )));
        }
        Ok(Sse {
            started: Instant::now(),
            answer,
            buffer: vec![],
            last: None,
            done: None,
            whole: None,
            reply: Reply::default(),
        })
    }
}

/// A drawing as a `data:` URL.
pub(super) fn data_url(name: &str) -> Result<String, JourneyError> {
    Ok(format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(pictures::png(name)?)
    ))
}

pub(super) fn http(what: &str, error: &reqwest::Error) -> JourneyError {
    JourneyError::Assertion(format!("{what}: {error}"))
}

/// A Responses API stream.
pub(super) struct Sse {
    started: Instant,
    answer: reqwest::Response,
    buffer: Vec<u8>,
    last: Option<Instant>,
    /// The text `response.output_text.done` says, and the one the finished response holds.
    pub(super) done: Option<String>,
    pub(super) whole: Option<String>,
    pub(super) reply: Reply,
}

impl Sse {
    /// Reads one event; false once the stream has ended.
    pub(super) async fn read(&mut self) -> Result<bool, JourneyError> {
        let end = loop {
            if let Some(end) = self.buffer.windows(2).position(|pair| pair == b"\n\n") {
                break end;
            }
            match self
                .answer
                .chunk()
                .await
                .map_err(|e| http("the Responses stream", &e))?
            {
                Some(bytes) => self.buffer.extend_from_slice(&bytes),
                None => return Ok(false),
            }
        };
        let block: Vec<u8> = self.buffer.drain(..end + 2).collect();
        let block = String::from_utf8_lossy(&block);
        let data: Vec<&str> = block
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(str::trim_start)
            .collect();
        let Ok(event) = serde_json::from_str::<Value>(&data.join("\n")) else {
            return Ok(true);
        };
        self.event(&event);
        Ok(true)
    }

    fn event(&mut self, event: &Value) {
        let delta = event["delta"].as_str().unwrap_or_default();
        let kind = event["type"].as_str().unwrap_or_default();
        match kind {
            "response.created" => {
                self.reply.run = event
                    .pointer("/response/id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .trim_start_matches("resp_")
                    .to_owned();
            }
            "response.output_text.delta" => {
                let now = Instant::now();
                match self.last {
                    Some(last) => {
                        self.reply.longest_pause_ms =
                            self.reply.longest_pause_ms.max(Some(ms(now - last)))
                    }
                    None => self.reply.first_word_ms = Some(ms(now - self.started)),
                }
                self.last = Some(now);
                self.reply.streamed.push_str(delta);
                self.reply.pieces += 1;
            }
            "response.output_text.done" => self.done = event["text"].as_str().map(str::to_owned),
            "response.completed" | "response.incomplete" | "response.failed" => {
                let response = &event["response"];
                self.reply.total_ms = ms(self.started.elapsed());
                self.reply.finish = response["status"].as_str().unwrap_or_default().to_owned();
                let items = response["output"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter(|item| item["type"] == "message");
                let parts = items.flat_map(|item| item["content"].as_array().into_iter().flatten());
                self.whole = Some(parts.filter_map(|part| part["text"].as_str()).collect());
                let count = |key: &str| response["usage"][key].as_u64().unwrap_or(0);
                (self.reply.prompt_tokens, self.reply.completion_tokens) =
                    (count("input_tokens"), count("output_tokens"));
                self.reply.cached_tokens = response
                    .pointer("/usage/input_tokens_details/cached_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                if kind == "response.failed" {
                    self.reply.failure = Some(response["error"].to_string());
                }
            }
            kind if kind.starts_with("response.reasoning") && kind.ends_with(".delta") => {
                self.reply.thinking.push_str(delta)
            }
            _ => {}
        }
    }
}

pub(super) fn ms(time: Duration) -> u64 {
    time.as_millis() as u64
}
