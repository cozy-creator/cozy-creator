//! Messages in line, over a project's routes, with the model of `chat_fit_tests`: it takes its time over what says HOLD.
use api::calcifer::project::{Asset, MessageNow};
use serde_json::{Value, json};

use super::{
    chat_fit_tests::{Chat, FACTS, SMALL, answering},
    chat_tests::deep,
    migrate_tests::build_test_api,
    new_key,
    vault::locking_tests::{VAULT_TEST_SERIAL, locked_and_opened, open_test_vault},
};

impl Chat {
    /// `text` in line after turn `after`: its take.
    async fn lines(&self, text: &str, after: Option<&str>) -> String {
        let take = new_key();
        self.post("assets/chat/messages", json!({"take": take, "text": text, "after": after, "on": ["rental"]})).await;
        take
    }

    async fn line(&self) -> Vec<MessageNow> {
        self.row("chat").await.messages
    }

    async fn says_send(&self, take: &str, after: Option<&str>) -> u16 {
        let sent = json!({"send": {"after": after, "on": ["rental"]}});
        self.http.patch(format!("{}/assets/chat/messages/{take}", self.at)).json(&sent).send().await.unwrap().status().as_u16()
    }

    /// The boxes that a page hears changed since this was last asked.
    async fn told(&self) -> Vec<String> {
        let ::api::calcifer::StreamEvent::ProjectChanged { assets, .. } = super::model::told(&self.api, self.project.id.clone(), &self.project.folder.dir, true).await else { unreachable!() };
        assets.unwrap_or_default()
    }

    fn lets(&self, hold: bool) {
        *self.model.holds.lock().unwrap() = hold;
    }

    /// Asks what takes its time, and its take.
    async fn begins(&self, question: &str) -> String {
        self.lets(true);
        let newest = self.newest("chat");
        self.sends("chat", &format!("HOLD {question}"), Some(newest).filter(|newest| *newest > 0), 1).await;
        self.row("chat").await.takes.pop().unwrap().id
    }

    /// How many answers there are. A stopped one without a word had a number, too.
    fn answers(&self) -> usize {
        self.project.folder.lock().unwrap().asset("chat").map_or(0, |held| held.versions.len())
    }

    async fn questions(&self) -> Vec<String> {
        self.shown("chat").await.into_iter().map(|(_, asked, ..)| asked).collect()
    }
}

fn texts(line: &[MessageNow]) -> Vec<(&str, bool)> {
    line.iter().map(|message| (&*message.text, message.held)).collect()
}

/// Each message is asked by itself once the answer before it is there, in the order written, on from that answer, and once.
#[test]
fn messages_in_line_are_asked_one_after_another() {
    deep(async {
        let chat = Chat::new(SMALL, 8_192).await;
        let first = chat.begins("My boat is called FACT-marigold.").await;
        while !chat.told().await.is_empty() {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        let second = chat.lines("It is moored at FACT-berth-14.", Some(&first)).await;
        let third = chat.lines("RECALL", Some(&second)).await;
        assert_eq!(texts(&chat.line().await), [("It is moored at FACT-berth-14.", false), ("RECALL", false)]);
        assert_eq!(chat.told().await, ["chat"]);
        // The same request again adds nothing.
        chat.post("assets/chat/messages", json!({"take": third, "text": "RECALL", "after": second, "on": ["rental"]})).await;
        assert_eq!(chat.line().await.len(), 2);
        assert_eq!(chat.newest("chat"), 0);

        chat.lets(false);
        chat.till("three answers", |chat| chat.newest("chat") == 3 && chat.idle()).await;
        let shown = chat.shown("chat").await;
        assert_eq!((chat.questions().await.last().unwrap().as_str(), shown.last().unwrap().2.as_str()), ("RECALL", FACTS));
        let row = chat.row("chat").await;
        assert_eq!((row.messages.len(), ids(&row)), (0, vec![(first.clone(), None), (second.clone(), Some(first)), (third, Some(second))]));
        assert_eq!(chat.model.heard().len(), 3);
        chat.down().await;
    });
}

fn ids(row: &Asset) -> Vec<(String, Option<String>)> {
    row.prefixes.iter().map(|version| (version.id.clone(), version.after.clone())).collect()
}

/// Stop ends the answer under way and nothing else: what waits stays until its person sends it, which puts it after what's in line by then,
/// and the ones behind it go by themselves. One taken back leaves the others in line.
#[test]
fn what_waits_for_a_stopped_answer_waits_for_its_person() {
    deep(async {
        let chat = Chat::new(SMALL, 8_192).await;
        chat.asks("My boat is called FACT-marigold.").await;
        let stopped = chat.begins("Go on.").await;
        let one = chat.lines("one", Some(&stopped)).await;
        let two = chat.lines("two", Some(&one)).await;
        let three = chat.lines("three FACT-berth-14", Some(&two)).await;
        chat.post("cancel", json!({"names": [], "takes": [two]})).await;
        chat.post("cancel", json!({"names": [], "takes": [stopped]})).await;
        chat.till("its end", Chat::idle).await;
        let line = chat.line().await;
        assert_eq!((texts(&line), line[1].after.as_deref()), (vec![("one", true), ("three FACT-berth-14", false)], Some(&*one)));
        assert_eq!(chat.newest("chat"), 1);

        let since = chat.begins("Something else.").await;
        let four = chat.lines("four", Some(&since)).await;
        // It can't wait for what waits for it.
        assert_eq!(chat.says_send(&one, Some(&three)).await, 409);
        assert_eq!(chat.says_send(&one, Some(&four)).await, 200);
        assert_eq!(texts(&chat.line().await), [("four", false), ("one", false), ("three FACT-berth-14", false)]);
        chat.lets(false);
        chat.till("all of them", |chat| chat.answers() == 5 && chat.idle()).await;
        assert_eq!(chat.questions().await, ["My boat is called FACT-marigold.", "HOLD Something else.", "four", "one", "three FACT-berth-14"]);
        assert_eq!(ids(&chat.row("chat").await).last().unwrap(), &(three.clone(), Some(one)));
        // Sent already, it can't be changed or taken back any more.
        assert_eq!(chat.says_send(&three, None).await, 409);
        chat.down().await;
    });
}

/// A failed answer sends nothing after it. A message whose chat can't be asked says why.
#[test]
fn nothing_follows_an_answer_that_failed() {
    deep(async {
        let chat = Chat::new(SMALL, 1_000).await;
        let first = chat.begins(&"word ".repeat(1_100)).await;
        chat.lines("and then", Some(&first)).await;
        chat.lets(false);
        chat.till("its failure", Chat::idle).await;
        assert!(chat.shown("chat").await.pop().unwrap().4.is_some());
        let line = chat.line().await;
        assert_eq!((texts(&line), line[0].failure.is_none()), (vec![("and then", true)], true));
        let gone = new_key();
        assert_eq!(chat.says_send(&line[0].take, Some(&gone)).await, 200);
        chat.till("a refusal", |chat| chat.project.folder.walk_now().unwrap().walk.messages.iter().any(|message| message.failure.is_some())).await;
        assert_eq!(texts(&chat.line().await), [("and then", true)]);
        // It goes on from the answer its person names, past the failure and past what was asked there before.
        chat.lets(true);
        let good = chat.asks_after(None, "Hello FACT-marigold.").await;
        chat.asks_after(Some(good), "Is it raining?").await;
        let failed = chat.asks_after(Some(good), &"word ".repeat(1_100)).await;
        assert!(chat.shown("chat").await.pop().unwrap().4.is_some() && failed > good);
        assert_eq!(chat.says_send(&line[0].take, Some(&chat.id_of(good))).await, 200);
        chat.till("its answer", |chat| chat.newest("chat") > failed && chat.idle()).await;
        assert_eq!(ids(&chat.row("chat").await).last().unwrap(), &(line[0].take.clone(), Some(chat.id_of(good))));
        chat.down().await;
    });
}

/// Two pages can each put a message after one answer before they hear of each other: they go one after the other. A Stop for an answer
/// that has just landed leaves the message asked after it alone.
#[test]
fn two_messages_after_one_answer_go_one_after_the_other() {
    deep(async {
        let chat = Chat::new(SMALL, 8_192).await;
        let first = chat.begins("Hello.").await;
        let one = chat.lines("one", Some(&first)).await;
        let two = chat.lines("two", Some(&first)).await;
        assert_eq!(chat.line().await[1].after.as_ref(), Some(&one));
        chat.lets(false);
        chat.till("three answers", |chat| chat.newest("chat") >= 3 && chat.idle()).await;
        let all = ids(&chat.row("chat").await);
        assert_eq!(all, [(first.clone(), None), (one.clone(), Some(first)), (two.clone(), Some(one))]);

        let next = chat.begins("Go on.").await;
        chat.post("cancel", json!({"names": [], "takes": [two]})).await;
        chat.lets(false);
        chat.till("its answer", |chat| chat.newest("chat") >= 4 && chat.idle()).await;
        assert_eq!(ids(&chat.row("chat").await).last().unwrap(), &(next, Some(two)));
        chat.down().await;
    });
}

/// A restart goes on with the line.
#[test]
fn a_restart_goes_on_with_the_line() {
    deep(async {
        let chat = Chat::new(SMALL, 8_192).await;
        super::bind_calcifer(chat.root.path()).unwrap();
        let first = chat.begins("My boat is called FACT-marigold.").await;
        chat.lines("RECALL", Some(&first)).await;
        let id = chat.project.id.clone();
        let (root, model) = chat.down().await;
        let api = build_test_api(root.path());
        drop(api.projects.store(&api, &id).await.unwrap());
        let project = api.projects.open(&api, &root.path().join("project")).unwrap();
        *model.holds.lock().unwrap() = false;
        let chat = Chat::open(root, api, project, model).await;
        chat.till("both answers", |chat| chat.newest("chat") == 2 && chat.idle()).await;
        assert_eq!((chat.shown("chat").await.pop().unwrap().2.as_str(), chat.line().await.len()), ("FACT-marigold", 0));
        chat.down().await;
    });
}

/// A stop waits for a run that's just being recorded, which no abort reaches. Else it's there only once the next start has found none, and
/// the question sent anew is refused as another under its key: the answer ends there, and the line behind it.
#[test]
fn a_restart_goes_on_with_a_question_that_was_being_sent() {
    deep(async {
        let chat = Chat::new(SMALL, 8_192).await;
        super::bind_calcifer(chat.root.path()).unwrap();
        let (held, is_held) = std::sync::mpsc::channel();
        let (stops, stopping) = std::sync::mpsc::channel::<()>();
        let recorded = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (calcifer, over) = (chat.api.calcifer.clone(), recorded.clone());
        let holds = std::thread::spawn(move || {
            let _staging = calcifer.staging.lock().unwrap();
            held.send(()).unwrap();
            stopping.recv().unwrap();
            std::thread::sleep(std::time::Duration::from_secs(1));
            over.store(true, std::sync::atomic::Ordering::Release);
        });
        is_held.recv().unwrap();
        let first = chat.begins("My boat is called FACT-marigold.").await;
        chat.lines("RECALL", Some(&first)).await;
        chat.till("its sending", |chat| chat.project.folder.walk_now().unwrap().pending.values().any(|pending| pending.run == 0)).await;
        // It waits for the staging lock by then.
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        let id = chat.project.id.clone();
        stops.send(()).unwrap();
        let (root, model) = chat.down().await;
        assert!(recorded.load(std::sync::atomic::Ordering::Acquire), "it stopped before the run was recorded or given up");
        holds.join().unwrap();
        let api = build_test_api(root.path());
        drop(api.projects.store(&api, &id).await.unwrap());
        let project = api.projects.open(&api, &root.path().join("project")).unwrap();
        *model.holds.lock().unwrap() = false;
        let chat = Chat::open(root, api, project, model).await;
        chat.till("both answers", |chat| chat.newest("chat") == 2 && chat.idle()).await;
        assert_eq!((chat.model.heard().len(), chat.shown("chat").await.pop().unwrap().2.as_str()), (2, "FACT-marigold"));
        chat.down().await;
    });
}

/// In a copy of the project the line stays for a person to send, and in the project itself it goes on.
#[test]
fn a_copy_keeps_the_line_for_its_person() {
    deep(async {
        let chat = Chat::new(SMALL, 8_192).await;
        super::bind_calcifer(chat.root.path()).unwrap();
        let first = chat.begins("My boat is called FACT-marigold.").await;
        chat.lines("RECALL", Some(&first)).await;
        // What a run writes for a moment may be gone by the time `cp` gets there.
        let beside = chat.root.path().join("beside");
        std::process::Command::new("cp").arg("-a").args([&chat.root.path().join("project"), &beside]).status().unwrap();
        let copy = chat.api.projects.open(&chat.api, &beside).unwrap();
        drop(chat.api.projects.store(&chat.api, &copy.id).await.unwrap());
        assert_ne!(copy.id, chat.project.id);
        let there = || super::chat_line::messages_now(&copy.folder.walk_now().unwrap()).into_values().flatten().collect::<Vec<_>>();
        assert_eq!(texts(&there()), [("RECALL", true)]);
        chat.lets(false);
        chat.till("both answers", |chat| chat.newest("chat") == 2 && chat.idle()).await;
        assert_eq!((chat.line().await.len(), texts(&there())), (0, vec![("RECALL", true)]));
        drop(copy);
        chat.down().await;
    });
}

/// A lock keeps what has no word of an answer yet, a question asked too, encrypted as the rest is, and nothing of it is asked by itself after.
#[test]
fn a_lock_keeps_what_was_not_sent() {
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let root = tempfile::tempdir().unwrap();
        let api = build_test_api(root.path());
        let vault = open_test_vault(&api, root.path(), "chats", "a passphrase");
        let project = api.projects.open(&api, &vault.root).unwrap();
        let mut chat = Chat::with(root, api, project, SMALL, 8_192).await;
        // Neither has a GPU for it, so it has no run.
        chat.post("runs", json!({"names": ["chat"], "on": ["rental", "local"], "question": "Remember FACT-marigold."})).await;
        let take = chat.row("chat").await.takes.pop().map(|take| take.id);
        chat.lines("RECALL", take.as_deref()).await;

        locked_and_opened(&chat.api, &vault);
        chat.answering.abort();
        let id = chat.project.id.clone();
        drop(chat.api.projects.store(&chat.api, &id).await.unwrap());
        chat.project = chat.api.projects.open(&chat.api, &vault.root).unwrap();
        chat.answering = answering(chat.api.clone(), id, chat.model.clone());
        let line = chat.line().await;
        assert_eq!(texts(&line), [("Remember FACT-marigold.", true), ("RECALL", false)]);
        assert_eq!((line[1].after.as_ref(), chat.model.heard().len()), (Some(&line[0].take), 0));

        assert_eq!(chat.says_send(&line[0].take, None).await, 200);
        chat.till("both answers", |chat| chat.model.heard().len() == 2 && chat.idle()).await;
        assert_eq!((texts(&chat.line().await), chat.shown("chat").await.pop().unwrap().2.as_str()), (vec![], "FACT-marigold"));

        // Asked of a model that hasn't said a word yet: a lock keeps it too, and once if it's tried again.
        let next = chat.begins("Go on.").await;
        chat.lines("and then", Some(&next)).await;
        chat.till("its run", |chat| chat.project.folder.walk_now().unwrap().pending.values().any(|pending| pending.run > 0)).await;
        for _ in 0..2 {
            super::chat_line::locked(&chat.api, &chat.project).unwrap();
        }
        assert_eq!(texts(&chat.line().await), [("HOLD Go on.", true), ("and then", false)]);
        chat.down().await;
    });
}

/// The machine its project prefers may write its memory to a disk, which an encrypted project's words never go to: no person named it, so a
/// message in line goes to one that keeps them, as the question before it did, and its render says why. A lock keeps it as it was asked.
#[test]
fn a_message_in_line_passes_over_the_projects_machine() {
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let root = tempfile::tempdir().unwrap();
        let api = build_test_api(root.path());
        let vault = open_test_vault(&api, root.path(), "chats", "a passphrase");
        let project = api.projects.open(&api, &vault.root).unwrap();
        let chat = Chat::with(root, api, project, SMALL, 8_192).await;
        super::files_room_tests::rental(&chat.api, "rental", 1, Some(1 << 40));
        super::files_room_tests::rental(&chat.api, "swaps", 2, Some(1 << 40));
        let frame = chat.api.machines.frame("swaps").unwrap();
        chat.api.machines.stream_test_frame("swaps", ::api::machine::StatusFrame { swap: Some(::api::machine::Swap::Disk), ..frame });
        chat.project.folder.set_machines(&["swaps".into()]).unwrap();

        chat.lets(true);
        chat.post("runs", json!({"names": ["chat"], "on": [], "question": "HOLD Remember FACT-marigold."})).await;
        let first = chat.row("chat").await.takes.pop().unwrap().id;
        let take = new_key();
        chat.post("assets/chat/messages", json!({"take": take, "text": "RECALL", "after": first, "on": []})).await;
        chat.lets(false);
        chat.till("both answers, or why not", |chat| chat.idle() && (chat.model.heard().len() == 2 || chat.project.folder.walk_now().unwrap().walk.messages.iter().any(|message| message.failure.is_some()))).await;
        let line = chat.line().await;
        assert!(line.is_empty(), "{line:?}");
        assert_eq!(chat.shown("chat").await.pop().unwrap().2, "FACT-marigold");
        let board = chat.project.jobs.board();
        assert!(board.said.iter().any(|said| said.message.starts_with("swaps ")), "{:?}", board.said);

        chat.lets(true);
        chat.post("runs", json!({"names": ["chat"], "on": [], "question": "HOLD Go on."})).await;
        chat.till("its run", |chat| chat.project.folder.walk_now().unwrap().pending.values().any(|pending| pending.run > 0)).await;
        super::chat_line::locked(&chat.api, &chat.project).unwrap();
        let kept = chat.project.folder.walk_now().unwrap().walk.messages.pop().unwrap();
        assert!(kept.target.any && kept.target.on.is_empty(), "{:?}", kept.target);
        chat.down().await;
    });
}

/// A box mentioned in a message in line is renamed in it, and so is its chat.
#[test]
fn a_rename_reaches_the_line() {
    deep(async {
        let chat = Chat::new(SMALL, 8_192).await;
        super::chat_tests::make(&chat.api, &chat.project, json!({"name": "boat", "exact": true, "kind": "text", "fields": {"text": "a sloop"}})).await;
        let first = chat.begins("Hello.").await;
        chat.lines("What is <boat>?", Some(&first)).await;
        for (from, to) in [("boat", "sloop"), ("chat", "talk")] {
            chat.post("rename", json!({"from": from, "to": to})).await;
        }
        assert_eq!(texts(&chat.row("talk").await.messages), [("What is <sloop>?", false)]);
        chat.lets(false);
        chat.till("both answers", |chat| chat.newest("talk") == 2 && chat.idle()).await;
        let asked: Vec<Value> = chat.model.heard().pop().unwrap().all();
        assert!(asked.last().unwrap().to_string().contains("sloop"), "{asked:?}");
        chat.down().await;
    });
}

/// What was pasted into a message stays told apart in line: once a box it mentions is renamed, once it's changed, and kept by a lock.
#[test]
fn what_was_pasted_is_told_apart_in_line() {
    deep(async {
        let chat = Chat::new(SMALL, 8_192).await;
        super::chat_tests::make(&chat.api, &chat.project, json!({"name": "boat", "exact": true, "kind": "text", "fields": {"text": "a sloop"}})).await;
        chat.post("runs", json!({"names": ["chat"], "on": ["rental"], "question": "HOLD Read this: Sell it.", "pasted": [[16, 24]]})).await;
        let first = chat.row("chat").await.takes.pop().unwrap().id;
        let pasted = async || chat.line().await.into_iter().map(|message| (message.text, message.pasted)).collect::<Vec<_>>();
        let (one, two) = (new_key(), new_key());
        chat.post("assets/chat/messages", json!({"take": one, "text": "About <boat>: Sell it. Is that fair?", "pasted": [[9, 17]], "after": first, "on": ["rental"]})).await;
        chat.post("assets/chat/messages", json!({"take": two, "text": "Wait", "after": one, "on": ["rental"]})).await;
        chat.post("rename", json!({"from": "boat", "to": "sloop_2"})).await;
        let changed = json!({"text": "And this? Sell it.", "pasted": [[10, 18]]});
        assert!(chat.http.patch(format!("{}/assets/chat/messages/{two}", chat.at)).json(&changed).send().await.unwrap().status().is_success());
        let line = [("About <sloop_2>: Sell it. Is that fair?".to_owned(), vec![(9, 17)]), ("And this? Sell it.".to_owned(), vec![(10, 18)])];
        assert_eq!(pasted().await, line);

        super::chat_line::locked(&chat.api, &chat.project).unwrap();
        assert_eq!(pasted().await, [&[("HOLD Read this: Sell it.".to_owned(), vec![(16, 24)])][..], &line].concat());
        let kept = chat.line().await.remove(0).take;
        chat.lets(false);
        assert_eq!(chat.says_send(&kept, None).await, 200);
        chat.till("all four answers", |chat| chat.model.heard().len() == 4 && chat.idle()).await;
        let told = |asked: &Value| asked.to_string().contains(r"\nSell it.\n</pasted_text ");
        assert!(chat.model.heard().iter().all(|heard| told(heard.all().last().unwrap())));
        chat.down().await;
    });
}
