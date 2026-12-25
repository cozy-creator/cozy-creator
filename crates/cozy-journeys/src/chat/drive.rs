//! Drives chats the way a person's programs do: `cozy run` and Calcifer's Responses API, noting when each word arrives.
use std::{
    collections::BTreeSet,
    io::{BufRead, BufReader, Read as _},
    path::{Path, PathBuf},
    process::{Child, ChildStdout, Command},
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
    pub(super) first_thought_ms: Option<u64>,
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
    /// Reads a run's record: its answer, why it ended, its token counts.
    pub(super) fn settle(&mut self, run: &Value) {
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
    /// The JSON schema its answer must fit.
    pub(super) schema: Option<&'a Value>,
}

impl How<'_> {
    pub(super) fn greedy(max_tokens: u32) -> Self {
        Self {
            greedy: true,
            max_tokens,
            ..Self::default()
        }
    }

    /// The model's published settings, with a seed no turn had before.
    pub(super) fn sampled(max_tokens: u32) -> Self {
        Self {
            max_tokens,
            seed: u64::from_str_radix(&random_hex(6), 16).ok(),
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
        if let Some(schema) = how.schema {
            input["schema"] = schema.clone();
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
}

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
            "reasoning_text.delta" => {
                self.attempt(event["attempt"].as_u64());
                self.reply.first_thought_ms.get_or_insert(ms(self.started.elapsed()));
                self.reply.thinking.push_str(delta);
            }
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

    /// Another attempt at the run thinks and answers from its start: its words are never put after the first's.
    fn attempt(&mut self, attempt: Option<u64>) {
        let Some(attempt) = attempt.filter(|attempt| *attempt > self.attempt) else {
            return;
        };
        self.attempt = attempt;
        self.reply.thinking.clear();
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

    /// All it heard. A command that fails keeps its words beside why: its run did not complete, it named no run, or it failed after.
    pub(super) fn end(mut self) -> Result<Reply, JourneyError> {
        let exited = self.lines.child.wait()?;
        let mut reply = self.reply;
        reply.total_ms = ms(self.started.elapsed());
        match &self.record {
            Some(record) => reply.settle(record),
            None => reply.text.clone_from(&reply.streamed),
        }
        if reply.failure.is_none() && (self.record.is_none() || !exited.success()) {
            reply.failure = Some(self.lines.failed(self.said.take()).to_string());
        }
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

    fn route(&self, project: &ScratchProject, path: &str) -> String {
        let at = project.path.to_string_lossy();
        let id = percent_encoding::utf8_percent_encode(&at, percent_encoding::NON_ALPHANUMERIC);
        format!("http://{}/v1/projects/{id}{path}", self.at.address)
    }

    /// What Calcifer answers `project`'s page at `path`: `body` sent, or read when there is none.
    pub(super) async fn page(
        &self,
        project: &ScratchProject,
        path: &str,
        body: Option<Value>,
    ) -> Result<Value, JourneyError> {
        let at = self.route(project, path);
        let request = match body {
            Some(body) => self.http.post(at).json(&body),
            None => self.http.get(at),
        };
        let failed = |e| http("Calcifer", &e);
        let answer = request.bearer_auth(&self.at.token).send().await.map_err(failed)?;
        let status = answer.status();
        let said: Value = answer.json().await.map_err(failed)?;
        match status.is_success() {
            true => Ok(said),
            false => Err(JourneyError::Assertion(format!("Calcifer answered {status}: {said}"))),
        }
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
            "reasoning": {"effort": if how.thinking { "medium" } else { "none" }}
        });
        let request = self
            .http
            .post(self.route(project, "/openai/responses"))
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

/// A chat box on a canvas, asked as its page asks it. It keeps its own conversation.
pub(super) struct ChatBox<'a> {
    calcifer: &'a Responses,
    target: &'a Target,
    project: &'a ScratchProject,
    name: &'a str,
}

/// What came of one question to a [`ChatBox`].
#[derive(Clone, Debug, Default)]
pub(super) struct Said {
    /// Its answer's number, to go on from.
    pub(super) number: u64,
    pub(super) reply: Reply,
    /// The conversation's tokens, its answer included, the longest that's read here, and the longest it's to get before it's summed up.
    pub(super) tokens: u64,
    pub(super) limit: u64,
    pub(super) target: u64,
    /// The summary of the messages before that it's the first to go on from, and how many files that says its model no longer sees.
    pub(super) summary: Option<(String, usize)>,
    /// It waited for that.
    pub(super) waited: bool,
}

/// The runs that sum a chat up, by number.
pub(super) type Sums = BTreeSet<u64>;

impl<'a> ChatBox<'a> {
    /// A new one called `name`, with the target's model.
    pub(super) async fn new(
        calcifer: &'a Responses,
        target: &'a Target,
        project: &'a ScratchProject,
        name: &'a str,
        system: &str,
        thinking: bool,
    ) -> Result<Self, JourneyError> {
        let package = target.function.rsplit_once('/').map_or("", |(package, _)| package);
        let mut fields = json!({"system": system, "thinking": thinking});
        if let Some(model) = &target.model {
            fields["models"] = json!({"model": model});
        }
        let made = json!({"name": name, "exact": true, "kind": "text", "tool": format!("{package}/write"), "fields": fields});
        calcifer.page(project, "/assets", Some(made)).await?;
        Ok(Self { calcifer, target, project, name })
    }

    async fn row(&self) -> Result<Value, JourneyError> {
        let state = self.calcifer.page(self.project, "?assets=true", None).await?;
        let rows = state["assets"].as_array().into_iter().flatten();
        rows.into_iter()
            .find(|row| row["name"] == self.name)
            .cloned()
            .ok_or_else(|| JourneyError::Assertion(format!("the project has no box {:?}", self.name)))
    }

    /// Whether a summary is being made after one of its answers.
    pub(super) async fn summing(&self) -> Result<bool, JourneyError> {
        Ok(self.row().await?["sums"].as_array().is_some_and(|sums| !sums.is_empty()))
    }

    /// Waits for the summary being made after its last answer: its runs, and how long that took from now.
    pub(super) async fn summed(&self) -> Result<(Sums, u64), JourneyError> {
        let (started, mut runs) = (Instant::now(), Sums::new());
        loop {
            let row = self.row().await?;
            runs.extend(sums(&row));
            if row["sums"].as_array().is_none_or(Vec::is_empty) {
                return Ok((runs, ms(started.elapsed())));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// `question` after its answer `after`, or as a conversation's first, and what came of it. Its times count from when it was sent. The
    /// runs that sum it up meanwhile go into `runs`.
    pub(super) async fn ask(&self, question: &str, after: Option<u64>, runs: &mut Sums) -> Result<Said, JourneyError> {
        let newest = |row: &Value| {
            let versions = row["prefixes"].as_array().into_iter().flatten();
            versions.max_by_key(|version| version["number"].as_u64()).cloned().unwrap_or_default()
        };
        let had = newest(&self.row().await?)["number"].as_u64();
        let mut asked = json!({"names": [self.name], "on": [self.target.machine], "question": question});
        if let Some(after) = after {
            asked["pickup"] = json!({"take": format!("<{}.{after}>", self.name), "out_frame": 0});
        }
        let started = Instant::now();
        self.calcifer.page(self.project, "/runs", Some(asked)).await?;
        let (mut waited, mut heard): (bool, Option<(u64, Reply)>) = (false, None);
        let answer = loop {
            tokio::time::sleep(Duration::from_millis(50)).await;
            let row = self.row().await?;
            runs.extend(sums(&row));
            let take = &row["takes"][0];
            waited |= !take["summing"].is_null();
            // Refused as too long, it's asked again in another run.
            if let Some(run) = take["run"].as_u64().filter(|run| heard.as_ref().is_none_or(|(had, _)| had != run)) {
                let sent = ms(started.elapsed());
                let mut following = self.target.watch(self.project, &run.to_string())?;
                while following.read()? {}
                let mut reply = following.end()?;
                for at in [&mut reply.first_word_ms, &mut reply.first_thought_ms].into_iter().flatten() {
                    *at += sent;
                }
                heard = Some((run, reply));
                continue;
            }
            let answer = newest(&row);
            if answer["number"].as_u64() > had && row["takes"].as_array().is_none_or(Vec::is_empty) {
                break answer;
            }
        };
        let mut said = Said {
            number: answer["number"].as_u64().unwrap_or_default(),
            summary: answer["summary"]["text"].as_str().map(|text| (text.to_owned(), answer["summary"]["unseen"].as_array().map_or(0, Vec::len))),
            waited,
            reply: heard.map(|(_, reply)| reply).unwrap_or_default(),
            ..Said::default()
        };
        if let Some(run) = answer["run"].as_u64() {
            let run = self.target.show(self.project, &run.to_string())?;
            said.reply.settle(&run);
            let count = |key: &str| run["result"]["context"][key].as_u64().unwrap_or(0);
            (said.tokens, said.limit, said.target) = (count("tokens"), count("limit"), count("target"));
        }
        if !answer["failure"].is_null() {
            let of = |key: &str| answer["failure"][key].as_str().unwrap_or_default().to_owned();
            said.reply.failure = Some(format!("[{}] {}", of("code"), of("message")));
        }
        said.reply.total_ms = ms(started.elapsed());
        Ok(said)
    }
}

fn sums(row: &Value) -> Sums {
    let under_way = row["sums"].as_array().into_iter().flatten();
    let waited_for = row["takes"].as_array().into_iter().flatten().map(|take| &take["summing"]);
    under_way.chain(waited_for).filter_map(|sum| sum["run"].as_u64()).collect()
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

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// The reply of a command that prints `lines` and exits with `code`.
    fn ended(lines: &[&Value], code: u8) -> Reply {
        let env = CozyEnv {
            cozy_bin: "/bin/sh".into(),
            isolated_root: None,
        };
        let printed: String = lines
            .iter()
            .map(|line| format!("printf '%s\\n' '{line}'; "))
            .collect();
        let script = format!("{printed}echo 'no space left' >&2; exit {code}");
        let mut following =
            Following::open(&env, &["-c".to_owned(), script], Path::new("/")).unwrap();
        while following.read().unwrap() {}
        following.end().unwrap()
    }

    #[test]
    fn a_command_that_fails_keeps_its_words_and_says_why() {
        let word = json!({"type": "output_text.delta", "item_id": "text", "delta": "Lisbon", "byte_offset": 0});
        let done = json!({"type": "run.completed", "run": {"id": "run-1", "status": "completed", "result": {"text": "Lisbon"}}});
        for (lines, code) in [
            (vec![&word], 1),
            (vec![&word], 0),
            (vec![&word, &done], 4),
        ] {
            let reply = ended(&lines, code);
            assert_eq!(reply.text, "Lisbon");
            assert!(reply.failure.unwrap().contains("no space left"));
        }
        assert_eq!(ended(&[&word, &done], 0).failure, None);
    }

    #[test]
    fn another_attempt_starts_its_thoughts_and_words_over() {
        let said = |attempt: u64, kind: &str, delta: &str| json!({"type": kind, "attempt": attempt, "item_id": "text", "delta": delta, "byte_offset": 0});
        let lines = [
            said(1, "reasoning_text.delta", "A capital."),
            said(1, "output_text.delta", "Port"),
            said(2, "reasoning_text.delta", "On the Tagus."),
            said(2, "output_text.delta", "Lisbon"),
        ];
        let reply = ended(&lines.iter().collect::<Vec<_>>(), 1);
        assert_eq!((reply.thinking.as_str(), reply.text.as_str()), ("On the Tagus.", "Lisbon"));
        assert_eq!(reply.stream_faults.len(), 1);
    }
}
