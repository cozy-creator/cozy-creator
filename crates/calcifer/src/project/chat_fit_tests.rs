//! Chats that outgrow their model, asked over a project's routes and at its address for apps. Every run is Calcifer's own, answered by a
//! machine that stands in for a small model: it refuses what is longer than it reads, and knows only what it's sent.
use std::{collections::BTreeMap, sync::{Arc, Mutex}, time::Duration};

use api::{error::Error, machine as v1};
use axum::{body::Bytes, extract::{Path, State}, Json};
use serde_json::{Map, Value, json};
use tokio::task::JoinHandle;

use super::{Project, Read, assets, chat_tests::{deep, make}, made_new, migrate_tests::build_test_api, plain_tests::rental, state, takes_now};
use super::vault::locking_tests::{VAULT_TEST_SERIAL, open_test_vault};
use crate::{api::{Api, follow_tests}, store::{RunJournal as _, State as Sent}};

const SMALL: &str = "qwen3/write";
const LARGE: &str = "qwen3.5/write";
const SUMS_UP: &str = "Write a summary of all of it so far";
const FACTS: &str = "FACT-marigold FACT-berth-14";

/// How it writes a summary.
#[derive(Clone, Copy, Default, PartialEq)]
enum Sums {
    #[default]
    Well,
    /// No words.
    Empty,
    /// Cut short each time.
    Cut,
    /// Not until it's told otherwise.
    Later,
}

/// What a run asked, and what came of it.
#[derive(Clone)]
struct Heard {
    target: String,
    input: Map<String, Value>,
    summary: bool,
    refused: bool,
}

impl Heard {
    fn messages(&self) -> &[Value] {
        self.input.get("messages").and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default()
    }

    /// Its conversation, its question last.
    fn all(&self) -> Vec<Value> {
        self.messages().iter().cloned().chain(self.input.get("prompt").map(|prompt| json!({"role": "user", "text": prompt}))).collect()
    }
}

/// A model that counts words as tokens.
struct Model {
    /// The most it reads, by function.
    limits: Mutex<BTreeMap<&'static str, u64>>,
    sums: Mutex<Sums>,
    heard: Mutex<Vec<Heard>>,
}

fn words(said: &Value) -> &str {
    said.get("text").unwrap_or(said).as_str().unwrap_or_default()
}

fn tokens(text: &str) -> u64 {
    text.split_whitespace().count() as u64
}

/// Each `FACT-…` in what was `said`, once.
fn facts<'a>(said: impl Iterator<Item = &'a str>) -> String {
    let mut held: Vec<&str> = vec![];
    for word in said.flat_map(str::split_whitespace).map(|word| word.trim_end_matches(['.', ',', ':'])).filter(|word| word.starts_with("FACT-")) {
        if !held.contains(&word) {
            held.push(word);
        }
    }
    held.join(" ")
}

impl Model {
    fn new(limit: u64) -> Arc<Self> {
        Arc::new(Self { limits: Mutex::new([(SMALL, limit), (LARGE, limit)].into()), sums: Mutex::default(), heard: Mutex::default() })
    }

    fn reads(&self, function: &'static str, limit: u64) {
        self.limits.lock().unwrap().insert(function, limit);
    }

    fn sums(&self, how: Sums) {
        *self.sums.lock().unwrap() = how;
    }

    fn heard(&self) -> Vec<Heard> {
        self.heard.lock().unwrap().clone()
    }

    fn summaries(&self) -> usize {
        self.heard().iter().filter(|heard| heard.summary && !heard.refused).count()
    }

    /// How it ends a run of `target` that asks `input`. None: later.
    fn answers(&self, target: &str, input: Map<String, Value>) -> Option<v1::Outcome> {
        let mut heard = Heard { target: target.to_owned(), summary: false, refused: false, input };
        let (all, sums) = (heard.all(), *self.sums.lock().unwrap());
        let said = || std::iter::once(words(heard.input.get("system").unwrap_or(&Value::Null))).chain(all.iter().map(|message| words(&message["text"])));
        let asked = all.last().map(|message| words(&message["text"]).to_owned()).unwrap_or_default();
        let summary = asked.contains(SUMS_UP);
        if summary && sums == Sums::Later {
            return None;
        }
        let limit = *self.limits.lock().unwrap().iter().find(|(function, _)| target.contains(*function)).unwrap().1;
        let read: u64 = said().map(tokens).sum();
        let refused = read >= limit;
        let (text, finish) = match (summary, sums) {
            (true, Sums::Empty) => (String::new(), "stop"),
            (true, Sums::Cut) => ("The person said".into(), "length"),
            (true, _) => (format!("The person told me these: {}.", facts(said())), "stop"),
            _ if asked.contains("RECALL") => (facts(said()), "stop"),
            _ => ("noted ".repeat(300).trim_end().to_owned(), "stop"),
        };
        let outcome = if refused {
            let message = format!("the conversation is {read} tokens and this model reads at most {limit}. Start a new one.");
            v1::Outcome { status: "failed".into(), reason: Some(v1::Reason { code: "context_length_exceeded".into(), message, origin: "request".into(), ..Default::default() }), ..Default::default() }
        } else {
            let result = json!({"text": text, "finish_reason": finish, "context": {"tokens": read + tokens(&text), "limit": limit}});
            v1::Outcome { status: "succeeded".into(), result: Some(v1::Json::parse(&result.to_string()).unwrap()), ..Default::default() }
        };
        (heard.summary, heard.refused) = (summary, refused);
        self.heard.lock().unwrap().push(heard);
        Some(outcome)
    }
}

/// Answers `project`'s runs with `model` until it's closed.
fn answering(api: Arc<Api>, project: String, model: Arc<Model>) -> JoinHandle<()> {
    tokio::spawn(async move {
        while let Ok(store) = api.projects.store(&api, &project).await {
            let waiting: Vec<_> = {
                let ids = store.unsettled().unwrap_or_default();
                ids.iter().filter_map(|id| store.run(id.as_str()).ok()?).filter(|run| run.state == Sent::Queued && !run.cancel_requested && run.machine.as_deref() == Some("rental")).collect()
            };
            drop(store);
            for run in waiting {
                let input = serde_json::from_str(run.spec.payload.as_ref().unwrap().get()).unwrap();
                if let Some(outcome) = model.answers(&run.target, input) {
                    follow_tests::answer(&api.calcifer, &run.id, outcome).await;
                }
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
}

/// A project with a chat whose runs go to `model`.
struct Chat {
    root: tempfile::TempDir,
    api: Arc<Api>,
    project: Arc<Project>,
    at: String,
    http: reqwest::Client,
    model: Arc<Model>,
    answering: JoinHandle<()>,
}

impl Chat {
    async fn new(tool: &str, limit: u64) -> Self {
        let root = tempfile::tempdir().unwrap();
        let api = build_test_api(root.path());
        let dir = root.path().join("project");
        std::fs::create_dir(&dir).unwrap();
        made_new(&api, &dir, "Chats", false).unwrap();
        let project = api.projects.open(&api, &dir).unwrap();
        Self::with(root, api, project, tool, limit).await
    }

    async fn with(root: tempfile::TempDir, api: Arc<Api>, project: Arc<Project>, tool: &str, limit: u64) -> Self {
        rental(&api, root.path());
        project.folder.set_machines(&["rental".into()]).unwrap();
        make(&api, &project, json!({"name": "chat", "exact": true, "kind": "text", "tool": tool, "fields": {"system": "Be brief."}})).await;
        Self::open(root, api, project, Model::new(limit)).await
    }

    async fn open(root: tempfile::TempDir, api: Arc<Api>, project: Arc<Project>, model: Arc<Model>) -> Self {
        let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = format!("http://{}/v1/projects/{}", listen.local_addr().unwrap(), project.id);
        let routes = super::routes(&api).with_state(api.clone());
        tokio::spawn(async move { axum::serve(listen, routes).await.unwrap() });
        let answering = answering(api.clone(), project.id.clone(), model.clone());
        Self { root, api, project, at, http: reqwest::Client::new(), model, answering }
    }

    async fn post(&self, path: &str, body: Value) -> Value {
        let reply = self.http.post(format!("{}/{path}", self.at)).json(&body).send().await.unwrap();
        let (ok, said) = (reply.status().is_success(), reply.json().await.unwrap_or_default());
        assert!(ok, "{path}: {said}");
        said
    }

    async fn till(&self, what: &str, come: impl Fn(&Self) -> bool) {
        let waits = async {
            while !come(self) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(120), waits).await.unwrap_or_else(|_| {
            let heard: Vec<_> = self.model.heard().iter().map(|heard| (heard.summary, heard.refused, heard.messages().len())).collect();
            panic!("{what} didn't come\nasks: {:#?}\nended: {:?}\nheard: {heard:?}", self.project.folder.walk_now().unwrap().walk.asks, self.project.jobs.board().ended)
        });
    }

    /// `question` sent to box `name`, `n` takes, after its answer `after`.
    async fn sends(&self, name: &str, question: &str, after: Option<u32>, n: u32) {
        let mut asked = json!({"names": [name], "on": ["rental"], "question": question, "n": n});
        if let Some(after) = after {
            asked["pickup"] = json!({"take": format!("<{name}.{after}>"), "out_frame": 0});
        }
        self.post("runs", asked).await;
    }

    fn newest(&self, name: &str) -> u32 {
        self.project.folder.lock().unwrap().asset(name).map_or(0, |held| held.versions.iter().map(|version| version.number).max().unwrap_or(0))
    }

    /// `question` sent to the chat after its answer `after`, and answered, or kept with why it isn't: its number.
    async fn asks_after(&self, after: Option<u32>, question: &str) -> u32 {
        let newest = self.newest("chat");
        self.sends("chat", question, after, 1).await;
        self.till(question, |chat| chat.newest("chat") > newest && chat.rests()).await;
        newest + 1
    }

    /// The same after its newest answer.
    async fn asks(&self, question: &str) -> u32 {
        self.asks_after(Some(self.newest("chat")).filter(|newest| *newest > 0), question).await
    }

    /// Nothing is asked, or summed up, any more.
    fn rests(&self) -> bool {
        self.project.folder.walk_now().unwrap().walk.asks.is_empty() && !self.summing()
    }

    /// The first question, and `more` after it, about 900 tokens each with its answer.
    async fn talks(&self, more: u32) {
        self.asks(&filler("My boat is called FACT-marigold and is moored at FACT-berth-14.")).await;
        for n in 1..=more {
            self.asks(&filler(&format!("Point {n}."))).await;
        }
    }

    /// The same until it has been summed up `times` times.
    async fn talks_past(&self, times: usize) {
        self.talks(0).await;
        for n in 1.. {
            assert!(n < 40, "it was summed up {} times", self.model.summaries());
            self.asks(&filler(&format!("Point {n}."))).await;
            if self.model.summaries() >= times {
                break;
            }
        }
    }

    /// Box `name`'s versions as the page has them: number, question, answer, summary and why it failed.
    async fn shown(&self, name: &str) -> Vec<(u32, String, String, Option<String>, Option<Error>)> {
        let Json(read) = state(State(self.api.clone()), Path(self.project.id.clone()), axum::extract::Query(Read { assets: true })).await.unwrap();
        let row = read.assets.into_iter().find(|row| row.name == name).unwrap();
        let answer = |main: Option<api::calcifer::project::MainFile>| main.and_then(|main| main.text).unwrap_or_default();
        row.prefixes.into_iter().map(|version| (version.number, version.asked.unwrap().text, answer(version.main), version.summary, version.failure)).collect()
    }

    fn summing(&self) -> bool {
        takes_now(&self.project, &self.project.folder.walk_now().unwrap()).values().flatten().any(|take| take.summing)
    }

    /// The runs whose key begins with `prefix`.
    async fn keyed(&self, prefix: &str) -> u32 {
        let store = self.api.projects.store(&self.api, &self.project.id).await.unwrap();
        store.journal_read(|conn| Ok(conn.query_row("SELECT COUNT(*) FROM runs WHERE idempotency_key LIKE ?1 || '%'", [prefix], |row| row.get(0))?)).unwrap()
    }

    async fn down(self) -> (tempfile::TempDir, Arc<Model>) {
        self.answering.abort();
        self.api.down().await.unwrap();
        (self.root, self.model)
    }
}

/// `said` and 580 words more.
fn filler(said: &str) -> String {
    format!("{said} {}", "word ".repeat(580).trim_end())
}

/// A chat passes its model's limit twice and still knows what was said first. Each summary is asked for as the next question of the same
/// conversation, the latest messages stay as they were, no message is gone, and a question from before a summary gets the whole conversation.
#[test]
fn a_long_chat_goes_on_from_its_own_summaries() {
    deep(async {
        let chat = Chat::new(SMALL, 8_192).await;
        chat.talks_past(2).await;
        let last = chat.asks("RECALL").await;
        let shown = chat.shown("chat").await;
        assert_eq!(shown.last().unwrap().2, FACTS);
        assert_eq!(shown.len() as u32, last);
        assert!(shown.iter().all(|(_, _, _, _, failure)| failure.is_none()));
        assert!(shown[0].1.starts_with("My boat is called FACT-marigold") && shown[last as usize - 2].1.starts_with("Point"));
        let summed: Vec<u32> = shown.iter().filter_map(|(number, _, _, summary, _)| summary.as_ref().map(|_| *number)).collect();
        assert_eq!(summed.len(), 2, "{summed:?}");

        let heard = chat.model.heard();
        assert!(heard.iter().all(|heard| !heard.refused));
        assert_eq!(heard.iter().filter(|heard| heard.summary).count(), 2);
        for at in (0..heard.len()).filter(|&at| heard[at].summary) {
            let (before, sums, after) = (&heard[at - 1], &heard[at], &heard[at + 1]);
            // What was saved of the conversation is all used: everything before the request is as it was.
            let said = before.all();
            assert_eq!(&sums.messages()[..said.len()], &said[..]);
            assert_eq!((sums.messages().len(), &sums.messages()[said.len()]["role"]), (said.len() + 1, &json!("assistant")));
            assert_eq!(sums.input["system"], before.input["system"]);
            let (opening, kept) = after.messages().split_first().unwrap();
            assert!(words(&opening["text"]).contains("The person told me these: FACT-marigold FACT-berth-14."), "{opening}");
            assert!(!kept.is_empty() && kept[0]["role"] == "user" && sums.messages().ends_with(kept));
            assert!(after.messages().len() < sums.messages().len());
        }

        // From the answer before the first summary, all of it is there still.
        let before = summed[0] - 1;
        chat.asks_after(Some(before - 1), "And here?").await;
        let branch = chat.model.heard().pop().unwrap();
        assert_eq!((branch.summary, branch.messages().len() as u32), (false, 2 * (before - 1)));
        assert!(words(&branch.messages()[0]["text"]).starts_with("My boat is called FACT-marigold"));
        // The next one had to be summed up, and the summary made then serves again.
        chat.asks_after(Some(before), "Or here?").await;
        assert_eq!(chat.model.summaries(), 2);
        assert_eq!(chat.model.heard().pop().unwrap().messages(), heard[before as usize + 1].messages());
        chat.down().await;
    });
}

/// Its model reads less than it did (another card, or another checkpoint) and refuses the question: it's summed up and asked again, once,
/// and the person sees one answer.
#[test]
fn a_question_refused_as_too_long_is_asked_again() {
    deep(async {
        let chat = Chat::new(SMALL, 8_192).await;
        chat.talks(4).await;
        assert_eq!(chat.model.summaries(), 0);
        chat.model.reads(SMALL, 4_096);
        let last = chat.asks("RECALL").await;
        let shown = chat.shown("chat").await;
        assert_eq!((shown.len() as u32, shown.last().unwrap().2.as_str()), (last, FACTS));
        assert!(shown.last().unwrap().3.is_some() && shown.iter().all(|(_, _, _, _, failure)| failure.is_none()));
        let heard = chat.model.heard();
        assert_eq!(heard.iter().filter(|heard| !heard.summary && heard.refused).count(), 1);
        assert!(!heard.last().unwrap().summary && !heard.last().unwrap().refused);

        // One question longer than all it reads can't be helped: said, and kept.
        chat.asks(&"word ".repeat(5_000)).await;
        let (_, asked, _, _, failure) = chat.shown("chat").await.pop().unwrap();
        assert!(asked.starts_with("word word"));
        assert_eq!(failure.unwrap().code, "context_length_exceeded");
        chat.down().await;
    });
}

/// No summary comes. While the question may still fit, it goes with all of the conversation. Once its model has refused it, it fails, says
/// why, and is there to be asked again.
#[test]
fn a_chat_goes_on_without_a_summary_while_it_can() {
    deep(async {
        let chat = Chat::new(SMALL, 8_192).await;
        chat.model.sums(Sums::Empty);
        chat.talks_past(1).await;
        let shown = chat.shown("chat").await;
        assert!(shown.iter().all(|(_, _, _, summary, failure)| summary.is_none() && failure.is_none()));
        assert_eq!(chat.model.heard().last().unwrap().messages().len(), 2 * (shown.len() - 1));

        let answered = chat.newest("chat");
        chat.model.reads(SMALL, 5_000);
        for how in [Sums::Empty, Sums::Cut] {
            chat.model.sums(how);
            let before = chat.model.summaries();
            let last = chat.asks_after(Some(answered), "RECALL").await;
            let (number, asked, answer, summary, failure) = chat.shown("chat").await.pop().unwrap();
            assert_eq!((number, asked.as_str(), answer.as_str(), summary), (last, "RECALL", "", None));
            let failure = failure.unwrap();
            assert_eq!(failure.code, "summary_failed", "{failure}");
            assert!(failure.message.contains("longer than its model can read"), "{failure}");
            assert!(chat.model.summaries() > before);
        }
        chat.model.sums(Sums::Well);
        chat.asks_after(Some(answered), "RECALL").await;
        assert_eq!(chat.shown("chat").await.pop().unwrap().2, FACTS);
        chat.down().await;
    });
}

/// Stop, while older messages are summed up, stops that too. Asked again, it is answered.
#[test]
fn stop_reaches_a_summary() {
    deep(async {
        let chat = Chat::new(SMALL, 8_192).await;
        chat.talks(6).await;
        chat.model.sums(Sums::Later);
        let newest = chat.newest("chat");
        chat.sends("chat", "RECALL", Some(newest), 1).await;
        chat.till("the summary", Chat::summing).await;
        assert_eq!(chat.keyed("compact-").await, 1);
        chat.post("cancel", json!({"names": ["chat"]})).await;
        chat.till("its end", Chat::rests).await;
        let store = chat.api.projects.store(&chat.api, &chat.project.id).await.unwrap();
        chat.till("the summary's end", |_| store.unsettled().unwrap().is_empty()).await;
        drop(store);
        chat.model.sums(Sums::Well);
        chat.asks_after(Some(newest), "RECALL").await;
        assert_eq!(chat.shown("chat").await.pop().unwrap().2, FACTS);
        chat.down().await;
    });
}

/// Calcifer restarts while older messages are summed up: the question goes on from the summary under way, and is answered once.
#[test]
fn a_restart_goes_on_with_the_summary_under_way() {
    deep(async {
        let chat = Chat::new(SMALL, 8_192).await;
        chat.talks(6).await;
        chat.model.sums(Sums::Later);
        let newest = chat.newest("chat");
        chat.sends("chat", "RECALL", Some(newest), 1).await;
        chat.till("the summary", Chat::summing).await;
        let id = chat.project.id.clone();
        let (root, model) = chat.down().await;

        let api = build_test_api(root.path());
        drop(api.projects.store(&api, &id).await.unwrap());
        let project = api.projects.open(&api, &root.path().join("project")).unwrap();
        model.sums(Sums::Well);
        let chat = Chat::open(root, api, project, model).await;
        chat.till("the answer", |chat| chat.newest("chat") > newest && chat.rests()).await;
        let shown = chat.shown("chat").await;
        assert_eq!((shown.len() as u32, shown.last().unwrap().2.as_str()), (newest + 1, FACTS));
        assert_eq!((chat.keyed("compact-").await, chat.model.summaries()), (1, 1));
        chat.down().await;
    });
}

/// Two takes of one question go on from one summary. A copy of the box goes on from it too.
#[test]
fn takes_and_copies_share_a_summary() {
    deep(async {
        let chat = Chat::new(SMALL, 8_192).await;
        chat.talks(6).await;
        let newest = chat.newest("chat");
        chat.sends("chat", "RECALL", Some(newest), 2).await;
        chat.till("both", |chat| chat.newest("chat") == newest + 2 && chat.rests()).await;
        let shown = chat.shown("chat").await;
        assert!(shown[newest as usize..].iter().all(|(_, _, answer, summary, _)| answer == FACTS && summary.is_some()));
        assert_eq!(chat.model.summaries(), 1);

        let (_, Json(copied)) = assets::copy(State(chat.api.clone()), Path(chat.project.id.clone()), Ok(Bytes::from(json!({"boxes": [{"from": "chat"}]}).to_string()))).await.unwrap();
        let copy = copied.made[0].name.clone();
        let mut asked = vec![];
        for name in ["chat", copy.as_str()] {
            let newest = chat.newest(name);
            chat.sends(name, "And now?", Some(newest), 1).await;
            chat.till(name, |chat| chat.newest(name) > newest).await;
            asked.push(chat.model.heard().pop().unwrap().all());
        }
        assert_eq!(asked[0], asked[1]);
        assert_eq!(chat.model.summaries(), 1);
        chat.down().await;
    });
}

/// A chat given a model that reads less is summed up by the one that read all of it. When that one is gone, it says so.
#[test]
fn the_model_that_answered_last_sums_up() {
    deep(async {
        let chat = Chat::new(LARGE, 32_768).await;
        chat.model.reads(SMALL, 4_096);
        chat.talks(4).await;
        let reply = chat.http.patch(format!("{}/assets/chat", chat.at)).json(&json!({"tool": SMALL})).send().await.unwrap();
        assert!(reply.status().is_success(), "{}", reply.text().await.unwrap());
        chat.asks("RECALL").await;
        assert_eq!(chat.shown("chat").await.pop().unwrap().2, FACTS);
        let ran: Vec<_> = chat.model.heard().iter().skip(5).map(|heard| (heard.target.contains(LARGE), heard.summary, heard.refused)).collect();
        assert_eq!(ran, [(false, false, true), (true, true, false), (false, false, false)]);

        // From the fifth answer again, whose model has no such function by now.
        chat.project.folder.update_lock(|lock| {
            let held = lock.asset_mut("chat", "text").versions.iter_mut().find(|version| version.number == 5).unwrap();
            held.tool = Some(held.tool.as_ref().unwrap().replace("write", "wrote"));
        }).unwrap();
        chat.asks_after(Some(5), "RECALL again").await;
        let failure = chat.shown("chat").await.pop().unwrap().4.unwrap();
        assert!(failure.message.contains("answered last and is the one that could read all of it, but Cozy can't use it any more"), "{failure}");
        chat.down().await;
    });
}

fn holds(dir: &std::path::Path, needle: &[u8], but: &std::path::Path) -> Option<std::path::PathBuf> {
    std::fs::read_dir(dir).into_iter().flatten().flatten().map(|entry| entry.path()).filter(|path| path != but).find_map(|path| match path.is_dir() {
        true => holds(&path, needle, but),
        false => std::fs::read(&path).ok()?.windows(needle.len()).any(|window| window == needle).then_some(path),
    })
}

/// In an encrypted project a summary is kept where its messages are, and no word of either is anywhere else on the disk.
#[test]
fn an_encrypted_chats_summary_stays_in_it() {
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let root = tempfile::tempdir().unwrap();
        let api = build_test_api(root.path());
        let vault = open_test_vault(&api, root.path(), "chats", "a passphrase");
        let project = api.projects.open(&api, &vault.root).unwrap();
        let chat = Chat::with(root, api, project, SMALL, 8_192).await;
        chat.talks_past(1).await;
        chat.asks("RECALL").await;
        assert_eq!(chat.shown("chat").await.pop().unwrap().2, FACTS);
        let base = platform::durable::canonical(chat.root.path()).unwrap();
        let open = platform::durable::canonical(&chat.project.folder.dir).unwrap();
        assert!(holds(&open, b"The person told me these", &base).is_some());
        for told in ["The person told me these", "FACT-marigold", "Point 1."] {
            assert_eq!(holds(&base, told.as_bytes(), &open), None, "{told}");
        }
        chat.down().await;
    });
}

/// `chat`'s project at its address for apps.
async fn app(chat: &Chat) -> String {
    let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}/v1/projects/{}/openai", listen.local_addr().unwrap(), chat.project.id);
    let app = crate::api::router(chat.api.clone()).into_make_service_with_connect_info::<crate::loopback::Peer>();
    tokio::spawn(async move { axum::serve(listen, app).await.unwrap() });
    at
}

/// A conversation as an app keeps it, about 900 tokens to a question and its answer.
fn history(turns: usize) -> Vec<Value> {
    let turn = |n: usize| {
        let asked = if n == 0 { "My boat is called FACT-marigold and is moored at FACT-berth-14.".to_owned() } else { format!("Point {n}.") };
        [json!({"role": "user", "content": filler(&asked)}), json!({"role": "assistant", "content": "noted ".repeat(300)})]
    };
    (0..turns).flat_map(turn).collect()
}

fn kinds(response: &Value) -> Vec<&str> {
    response["output"].as_array().unwrap().iter().map(|item| item["type"].as_str().unwrap()).collect()
}

/// Over the Responses API a conversation is summed up only when a request asks for it, in OpenAI's form: past its threshold, after a refusal,
/// for a `compaction_trigger` or at `responses/compact`. The item stands for what came before it, and `previous_response_id` goes on from it.
#[test]
fn an_app_has_its_chat_summed_up_when_it_asks() {
    deep(async {
        let chat = Chat::new(SMALL, 8_192).await;
        let at = app(&chat).await;
        let sends = async |path: &str, mut body: Value| -> Value {
            body["model"] = json!(SMALL);
            chat.http.post(format!("{at}/{path}")).json(&body).send().await.unwrap().json().await.unwrap()
        };
        let managed = json!([{"type": "compaction", "compact_threshold": 2_000}]);
        let question = |said: &str| json!({"role": "user", "content": said});
        let with = |mut items: Vec<Value>, last: Value| { items.push(last); Value::from(items) };
        let heard = || chat.model.heard().pop().unwrap();

        // Not asked for: refused, as it is.
        let long = with(history(10), question("RECALL"));
        let refused = sends("responses", json!({"input": long})).await;
        assert_eq!((&refused["status"], &refused["error"]["code"]), (&json!("failed"), &json!("context_length_exceeded")));
        assert_eq!(chat.model.heard().len(), 1);
        let short = sends("responses", json!({"input": "Hi", "context_management": managed})).await;
        assert_eq!(kinds(&short), ["message"]);

        // Past its threshold.
        let first = sends("responses", json!({"input": with(history(3), question(&filler("Point 3."))), "instructions": "Be brief.", "context_management": managed})).await;
        assert_eq!((&first["status"], kinds(&first)), (&json!("completed"), vec!["message", "compaction"]), "{first}");
        assert_eq!(chat.model.summaries(), 1);
        let item = first["output"][1].clone();
        let recalled = sends("responses", json!({"input": [item, question("RECALL")], "instructions": "Be brief."})).await;
        assert_eq!(recalled["output"][0]["content"][0]["text"], FACTS);
        let from_item = heard();
        assert!(from_item.messages().len() < 8 && words(&from_item.messages()[0]["text"]).contains("The person told me these"));
        assert_eq!(from_item.input["system"], "Be brief.");
        sends("responses", json!({"input": "RECALL", "previous_response_id": first["id"]})).await;
        assert_eq!(heard().messages(), from_item.messages());

        // Refused as too long, it's summed up first.
        let second = sends("responses", json!({"input": long, "context_management": [{"type": "compaction"}]})).await;
        assert_eq!((kinds(&second), &second["output"][1]["content"][0]["text"]), (vec!["compaction", "message"], &json!(FACTS)), "{second}");
        let said = |messages: &[Value]| messages.iter().map(|message| words(&message["text"]).to_owned()).collect::<Vec<_>>();
        let answered = said(&heard().all());
        sends("responses", json!({"input": "And now?", "previous_response_id": second["id"]})).await;
        assert_eq!(said(heard().messages())[..answered.len()], answered);

        // Asked for by itself, either way. What a developer message said goes with it.
        let told = [vec![json!({"role": "developer", "content": "Say please."})], history(4)].concat();
        let triggered = sends("responses", json!({"input": with(told.clone(), json!({"type": "compaction_trigger"}))})).await;
        let compacted = sends("responses/compact", json!({"input": told})).await;
        assert_eq!((kinds(&triggered), &triggered["status"], &compacted["object"]), (vec!["compaction"], &json!("completed"), &json!("response.compaction")));
        for output in [&triggered["output"], &compacted["output"]] {
            let input = with(output.as_array().unwrap().clone(), question("RECALL"));
            let recalled = sends("responses", json!({"input": input})).await;
            assert_eq!(recalled["output"][0]["content"][0]["text"], FACTS);
            assert_eq!((&heard().input["system"], heard().messages().len() < 8), (&json!("Say please."), true));
        }
        assert_eq!(sends("responses", json!({"input": "Hm?", "previous_response_id": compacted["id"]})).await["error"]["code"], "previous_response_not_found");
        for (wrong, code) in [
            (json!({"input": [{"type": "compaction", "encrypted_content": "gAAAAB"}, question("Hm?")]}), "invalid_compaction"),
            (json!({"input": [{"type": "compaction_trigger"}, question("Hm?")]}), "unsupported_input"),
            (json!({"input": "Hi", "context_management": [{"type": "compaction", "compact_threshold": 10}]}), "invalid_context_management"),
        ] {
            assert_eq!(sends("responses", wrong).await["error"]["code"], code);
        }

        // A summary that fails takes nothing from the answer.
        chat.model.sums(Sums::Empty);
        let unsummed = sends("responses", json!({"input": with(history(3), question("And?")), "context_management": managed})).await;
        assert_eq!((&unsummed["status"], kinds(&unsummed)), (&json!("completed"), vec!["message"]));
        chat.down().await;
    });
}

/// Streamed, a summary's item comes in the same response, its words never.
#[test]
fn a_stream_says_when_its_chat_is_summed_up() {
    deep(async {
        let chat = Chat::new(SMALL, 8_192).await;
        let at = app(&chat).await;
        let input: Vec<Value> = history(3).into_iter().chain([json!({"role": "user", "content": "And?"})]).collect();
        let body = json!({"model": SMALL, "input": input, "stream": true, "context_management": [{"type": "compaction", "compact_threshold": 1_000}]});
        let streamed = chat.http.post(format!("{at}/responses")).json(&body).send().await.unwrap().text().await.unwrap();
        let events: Vec<Value> = streamed.lines().filter_map(|line| line.strip_prefix("data: ")).map(|data| serde_json::from_str(data).unwrap()).collect();
        assert!(events.iter().enumerate().all(|(at, event)| event["sequence_number"] == at));
        let said: Vec<&str> = events.iter().map(|event| event["type"].as_str().unwrap()).collect();
        assert_eq!(&said[said.len() - 4..], ["response.output_item.added", "response.compaction.compacting", "response.output_item.done", "response.completed"]);
        let done: Vec<&Value> = events.iter().filter(|event| event["type"] == "response.output_item.done").map(|event| &event["item"]).collect();
        assert_eq!(done, events.last().unwrap()["response"]["output"].as_array().unwrap().iter().collect::<Vec<_>>());
        assert!(!streamed.contains("The person told me these"));
        chat.down().await;
    });
}
