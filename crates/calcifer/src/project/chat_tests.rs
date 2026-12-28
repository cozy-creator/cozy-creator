//! A chat box's turns through the real project store: what a question carries, and what lands of its answer whatever changed meanwhile.
use std::sync::Arc;

use api::{calcifer::project::Pickup, machine as v1};
use axum::{Json, body::Bytes, extract::{Path, Query, State}, response::IntoResponse as _};
use serde_json::{Map, Value, json};

use super::{
    Ask, Doc, Error, Kind, Project, Read, Run, RunStatus, Runs, Terms, Walk, assets, audit_tests::sample_run, chat, folder::{self, Pending, Version},
    made_new, migrate_tests::build_test_api, planned, state, takes_now,
};
use super::vault::locking_tests::{VAULT_TEST_SERIAL, open_test_vault};
use crate::{api::{Api, follow_tests::{accept_run, lose, say}}, store::RunJournal as _};

const TOOL: &str = "qwen3/write";

/// A project with a chat box, its composer holding `fields`' prompt.
pub(super) async fn chat_in(root: &std::path::Path, fields: Value) -> (Arc<Api>, Arc<Project>) {
    let api = build_test_api(root);
    let dir = root.join("project");
    std::fs::create_dir(&dir).unwrap();
    made_new(&api, &dir, "Chats", false).unwrap();
    let project = api.projects.open(&api, &dir).unwrap();
    make(&api, &project, json!({"name": "chat", "exact": true, "kind": "text", "tool": TOOL, "fields": fields})).await;
    (api, project)
}

pub(super) async fn make(api: &Arc<Api>, project: &Project, value: Value) {
    let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(value.to_string()))).await.unwrap();
}

pub(super) fn id_of(n: u8) -> String {
    format!("project-{}", format!("{n:02x}").repeat(16))
}

/// The turn answered as version `id`, not landed yet.
pub(super) fn turn(id: u8, number: u32, after: Option<u8>, question: &str) -> Version {
    Version {
        id: id_of(id),
        number,
        inputs: format!("inputs-{question}"),
        tool: Some(TOOL.into()),
        fields: Some(Map::from_iter([("prompt".to_owned(), json!(question))])),
        turn: Some(chat::Turn { after: after.map(id_of), prompt: json!({"text": question}), ..Default::default() }),
        ..Default::default()
    }
}

/// `version`, sent under its id as run 42.
pub(super) fn sent(project: &Project, version: Version, approve: bool) -> String {
    let key = version.id.clone();
    let pending = Pending {
        kind: "text".into(), job: String::new(), ask: String::new(), asset: "chat".into(), version, run: 42,
        take: Some(Box::new(folder::Take { approve, ..Default::default() })), words: Some("text".into()), target: folder::Target::default(), stopped: false, box_id: String::new(),
    };
    project.folder.update_walk(|walk| drop(walk.pending.insert(key.clone(), pending.clone()))).unwrap();
    key
}

pub(super) fn ended(status: RunStatus, words: Option<&str>) -> Run {
    let mut run = sample_run(status, None);
    run.result = words.map(|words| json!({"text": words}));
    run
}

fn land(walk: &Walk, project: &Project, version: Version, words: &str) {
    let key = sent(project, version, false);
    walk.land(&key, &ended(RunStatus::Completed, Some(words))).unwrap();
}

/// The box's versions: number, id and whether it failed.
pub(super) fn listed(project: &Project, name: &str) -> Vec<(u32, String, bool)> {
    let lock = project.folder.lock().unwrap();
    lock.asset(name).unwrap().versions.iter().map(|version| (version.number, version.id.clone(), version.is_failed())).collect()
}

/// What a model reads of box `name` before a question that goes on from answer `after`.
fn said(project: &Project, name: &str, after: &str) -> Vec<String> {
    let words = |message: &Value| message["text"]["text"].as_str().or(message["text"].as_str()).unwrap().to_owned();
    chat::view(&project.folder, &project.folder.lock().unwrap(), name, after, &[], None).unwrap().messages.iter().map(words).collect()
}

fn asks(question: Option<&str>, after: Option<&str>) -> Runs {
    let mut asked: Runs = serde_json::from_value(json!({"names": ["chat"], "on": ["local"]})).unwrap();
    asked.question = question.map(str::to_owned);
    asked.pickup = after.map(|take| Pickup { take: take.into(), out_frame: 0 });
    asked
}

/// `asked`, planned and kept as `begin` keeps it, for no walk to send.
async fn queued(api: &Arc<Api>, project: &Project, asked: Runs) -> Ask {
    let plan = planned(api, &project.id, asked, &Terms::default()).await.map_err(|refusal| refusal.0).unwrap();
    project.folder.keep_snapshot(&plan.ask.digest, &plan.snapshot).unwrap();
    project.folder.update_walk(|walk| walk.walk.asks.push(plan.ask.clone())).unwrap();
    plan.ask
}

/// An answer lands beside the one another computer's sync gave its number meanwhile, whether it finished or failed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_answer_never_takes_the_number_another_holds() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = chat_in(root.path(), json!({})).await;
    let walk = Walk::new(&api, &project);
    land(&walk, &project, turn(1, 1, None, "Hi"), "Hello.");
    let (fine, failing) = (sent(&project, turn(2, 2, Some(1), "Mine"), false), sent(&project, turn(3, 3, Some(1), "Failing"), false));
    project.folder.update_lock(|lock| {
        let held = lock.asset_mut("chat", "text");
        for (id, number) in [(8, 2), (9, 3)] {
            held.list(turn(id, number, Some(1), "Theirs"));
        }
    }).unwrap();
    walk.land(&fine, &ended(RunStatus::Completed, Some("My answer."))).unwrap();
    walk.land(&failing, &ended(RunStatus::Failed, None)).unwrap_err();
    let expected = [(1, 1, false), (2, 8, false), (3, 9, false), (4, 2, false), (5, 3, true)];
    assert_eq!(listed(&project, "chat"), expected.map(|(number, id, failed)| (number, id_of(id), failed)));
}

/// An answer that lands after its box was deleted leaves no row in the way of Undo.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_chat_deleted_as_it_answers_comes_back_with_undo() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = chat_in(root.path(), json!({})).await;
    let walk = Walk::new(&api, &project);
    land(&walk, &project, turn(1, 1, None, "Hi"), "Hello.");
    // Over its routes, which keep the delete to be undone.
    let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}/v1/projects/{}", listen.local_addr().unwrap(), project.id);
    let routes = super::routes(&api).with_state(api.clone());
    let server = tokio::spawn(async move { axum::serve(listen, routes).await.unwrap() });
    let http = reqwest::Client::new();
    assert!(http.delete(format!("{at}/assets/chat")).send().await.unwrap().status().is_success());
    // As `land` records it, the delete having committed since `land` first looked.
    let recorded = walk.record(None, "chat", "text", turn(2, 2, Some(1), "Late"), "version", false, |_, _, _| {}).unwrap();
    assert_eq!(recorded, None);
    assert!(project.folder.lock().unwrap().asset("chat").is_none());
    let undone = http.post(format!("{at}/history/undo")).send().await.unwrap();
    assert!(undone.status().is_success(), "{}", undone.text().await.unwrap());
    server.abort();
    assert_eq!(listed(&project, "chat"), [(1, id_of(1), false)]);
}

/// A copied chat goes on by itself: what its answers go on from is the copy's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copied_chat_keeps_its_conversation() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = chat_in(root.path(), json!({})).await;
    let walk = Walk::new(&api, &project);
    land(&walk, &project, turn(1, 1, None, "Hi"), "Hello.");
    land(&walk, &project, turn(2, 2, Some(1), "Who are you?"), "A model.");
    let (_, Json(copied)) = assets::copy(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(json!({"boxes": [{"from": "chat"}]}).to_string()))).await.unwrap();
    let copy = &copied.made[0].name;
    let versions = listed(&project, copy);
    assert!(versions.iter().all(|(_, id, _)| *id != id_of(1) && *id != id_of(2)));
    assert_eq!(said(&project, copy, &versions[1].1), ["Hi", "Hello.", "Who are you?", "A model."]);
}

/// A question is its render's, never its box's: it waits, and goes on from its answer, as it was asked.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_question_keeps_its_words_and_the_answer_it_goes_on_from() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = chat_in(root.path(), json!({"prompt": "Half a thought"})).await;
    let walk = Walk::new(&api, &project);
    land(&walk, &project, turn(1, 1, None, "Hi"), "Hello.");
    make(&api, &project, json!({"name": "other", "exact": true, "kind": "text", "tool": TOOL, "fields": {}})).await;
    make(&api, &project, json!({"name": "note", "exact": true, "kind": "text", "fields": {"text": "Words."}})).await;
    let refused = async |asked: Runs| planned(&api, &project.id, asked, &Terms::default()).await.err().expect("refused").0.code.clone();
    assert_eq!(refused(asks(Some("  \n"), None)).await, "chat_empty");
    assert_eq!(refused(Runs { names: vec!["chat".into(), "other".into()], ..asks(Some("Both?"), None) }).await, "chat_one");
    assert_eq!(refused(Runs { names: vec!["note".into()], ..asks(Some("Hm?"), None) }).await, "chat_unknown");
    // Another box's answer isn't this one's of that number.
    assert_eq!(refused(asks(Some("And then?"), Some("<other.1>"))).await, "chat_no_answer");

    let ask = queued(&api, &project, asks(Some("And then?"), Some("<chat.1>"))).await;
    let long = "é".repeat(super::WORDS_MAX);
    queued(&api, &project, asks(Some(&long), None)).await;
    queued(&api, &project, asks(None, None)).await;
    // A sync puts another conversation's answer at the number asked from.
    project.folder.update_lock(|lock| {
        lock.asset_mut("chat", "text").versions[0].number = 2;
        lock.asset_mut("chat", "text").list(turn(7, 1, None, "Another conversation"));
    }).unwrap();
    let takes = takes_now(&project, &project.folder.walk_now().unwrap()).remove("chat").unwrap();
    let shown: Vec<_> = takes.iter().map(|take| (take.asked.as_ref().unwrap().text.as_str(), take.asked.as_ref().unwrap().cut, take.after.clone())).collect();
    assert_eq!(shown[0], ("And then?", false, Some(id_of(1))));
    assert_eq!((shown[1].0.len(), shown[1].1), (super::WORDS_MAX, true));
    assert_eq!(shown[2], ("Half a thought", false, None));
    assert_eq!(said(&project, "chat", takes[0].after.as_ref().unwrap()), ["Hi", "Hello."]);
    let written = project.folder.written().unwrap();
    assert_eq!(written.get("chat").unwrap().get("prompt"), Some(&json!("Half a thought")), "the composer isn't written");
    // Only what someone asked as a message is waited for.
    let levels = project.folder.walk_now().unwrap().walk.asks.iter().map(|ask| ask.takes[0].priority()).collect::<Vec<_>>();
    assert_eq!(levels, [v1::Priority::Interactive, v1::Priority::Interactive, v1::Priority::Normal]);

    // It ends before it has a run: its question stays, to be asked again, with what of it was pasted.
    let error = Error::new(Kind::NotFound, "file_missing", "chat: answer 1 isn't on this computer.");
    let mut ask = ask;
    ask.takes[0].chat.as_mut().unwrap().pasted = vec![(4, 8)];
    walk.keep_question(&ask, &ask.takes[0].key, "chat", None, &error).unwrap();
    project.folder.update_walk(|walk| walk.walk.asks.clear()).unwrap();
    let Json(read) = state(State(api.clone()), Path(project.id.clone()), Query(Read { assets: true })).await.unwrap();
    let row = read.assets.iter().find(|row| row.name == "chat").unwrap();
    let kept = row.prefixes.last().unwrap();
    assert_eq!((kept.id.as_str(), kept.after.as_deref()), (ask.takes[0].key.as_str(), Some(id_of(1).as_str())));
    let asked = kept.asked.as_ref().unwrap();
    assert_eq!((asked.text.as_str(), &asked.pasted[..]), ("And then?", &[(4, 8)][..]));
    let lock = project.folder.lock().unwrap();
    assert_eq!(lock.asset("chat").unwrap().versions.last().unwrap().failure.as_ref().unwrap().code, "file_missing");
}

/// An answer someone stopped is one its chat goes on from, and nothing else takes for finished.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stopped_answer_is_no_finished_one() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = chat_in(root.path(), json!({})).await;
    let walk = Walk::new(&api, &project);
    let stands = || {
        let lock = project.folder.lock().unwrap();
        let doc = Doc::load(&project.folder).unwrap();
        let i = doc.find("chat").unwrap();
        (doc.stand(&lock)[i].version(), doc.assets[i].pin.clone())
    };
    let stop = |version: Version, words| {
        let key = sent(&project, version, true);
        walk.land(&key, &ended(RunStatus::Canceled, Some(words))).unwrap();
    };
    stop(turn(1, 1, None, "Hi"), "Hel");
    assert_eq!(stands(), (None, None), "what waits on it ends unread");
    land(&walk, &project, turn(2, 2, Some(1), "Go on"), "Hello.");
    stop(turn(3, 3, Some(2), "And?"), "An");
    assert_eq!(stands(), (Some(2), None));
    assert_eq!(said(&project, "chat", &id_of(3)), ["Hi", "Hel", "Go on", "Hello.", "And?", "An"]);

    // Asked again with the same seed, it isn't answered by the half it was stopped at.
    let lock = project.folder.lock().unwrap();
    let held = lock.asset("chat").unwrap();
    assert!(held.version(1).unwrap().stopped());
    assert!(lock.made_of("chat", "inputs-Hi", None, None).is_none());
    drop(lock);
    land(&walk, &project, turn(4, 4, None, "Hi"), "Hello again.");
    assert_eq!(project.folder.lock().unwrap().made_of("chat", "inputs-Hi", None, None).map(|version| version.number), Some(4));
}

/// An answer whose machine died partway keeps the words it got to beside why it ended, and its chat goes on from them. It never stands
/// for a finished one. A failure that said nothing is no answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_answer_that_failed_partway_keeps_its_words() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = chat_in(root.path(), json!({})).await;
    let walk = Walk::new(&api, &project);
    let fail = |version: Version, words| walk.land(&sent(&project, version, true), &ended(RunStatus::Failed, words)).unwrap_err();
    fail(turn(1, 1, None, "Hi"), Some("Hel"));
    fail(turn(2, 2, None, "Hi"), None);
    let lock = project.folder.lock().unwrap();
    let doc = Doc::load(&project.folder).unwrap();
    assert_eq!(doc.stand(&lock)[doc.find("chat").unwrap()].version(), None);
    let held = lock.asset("chat").unwrap();
    let shown = |number| super::main_file(&project.folder, &lock, held.version(number).unwrap()).and_then(|main| main.text);
    assert_eq!((shown(1).as_deref(), shown(2)), (Some("Hel"), None));
    assert!([1, 2].iter().all(|number| held.version(*number).unwrap().is_failed()) && !held.version(2).unwrap().answers());
    assert_eq!(said(&project, "chat", &id_of(1)), ["Hi", "Hel"]);
}

/// Words are told whatever has the project's database: another program, or an edit here. The next after it lets go writes them all down.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn words_never_wait_for_the_database() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = chat_in(root.path(), json!({})).await;
    let store = api.projects.store(&api, &project.id).await.unwrap();
    let id = accept_run(&api.calcifer, &store, Some(project.id.clone()), Default::default(), &project.root, 8, "k-held");
    let say = |text| api.calcifer.push_words_for_test(&id, 1, text);
    let kept = || store.words(id.as_str()).unwrap().1.into_values().collect::<String>();
    say("The fox");
    let other = rusqlite::Connection::open(project.folder.db()).unwrap();
    other.execute_batch("BEGIN IMMEDIATE").unwrap();
    let (mut events, began) = (api.calcifer.subscribe(), std::time::Instant::now());
    say("The fox is quick");
    assert!(began.elapsed() < std::time::Duration::from_secs(5), "it waited {:?}", began.elapsed());
    assert!(matches!(events.try_recv().unwrap().1, api::calcifer::Event::OutputTextDelta { delta, .. } if delta == " is quick"));
    assert_eq!(kept(), "The fox");
    other.execute_batch("ROLLBACK").unwrap();
    say("The fox is quick.");
    assert_eq!(kept(), "The fox is quick.");
}

/// A run that ends with no outcome of its machine's keeps every word its Calcifer heard, those not written down yet too: canceled as its
/// machine is gone or never answers, back in the queue, or in its second attempt, past where the first stopped; or lost with its last. The same in an
/// encrypted project, where no file is left of what it thought.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_keeps_its_words_without_its_machine() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let first = [(true, "Hm, a fox."), (false, "The fox is quick"), (false, ".")];
    let more = [&first[..], &[(false, " It jumps over the lazy dog"), (false, " and rests")][..]].concat();
    for encrypted in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let api = build_test_api(root.path());
        let vault = encrypted.then(|| open_test_vault(&api, root.path(), "words", "a passphrase"));
        let dir = vault.as_ref().map_or_else(|| root.path().join("project"), |vault| vault.root.clone());
        if !encrypted {
            std::fs::create_dir(&dir).unwrap();
            made_new(&api, &dir, "Words", false).unwrap();
        }
        let project = api.projects.open(&api, &dir).unwrap();
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let calcifer = &api.calcifer;
        for (n, how) in ["gone", "silent", "queued", "again", "lost"].into_iter().enumerate() {
            let id = accept_run(calcifer, &store, Some(project.id.clone()), Default::default(), &project.root, 6 + n as u8, how);
            say(calcifer, &id, &first, None).await;
            assert_eq!(store.words(id.as_str()).unwrap().1[&("text".to_owned(), 0, false)], "The fox is quick");
            let cancel = || drop(store.request_cancel(id.as_str()).unwrap());
            match how {
                "gone" => cancel(),
                "silent" => { cancel(); store.cancel_unanswered(id.as_str(), "pod-test", "internal", "no", &|id| calcifer.unkept(id)).unwrap(); }
                "queued" => { store.requeue_machine("pod-test", "it was lost", &|id| calcifer.unkept(id)).unwrap(); cancel(); }
                "again" => { lose(calcifer, &id); say(calcifer, &id, &more, None).await; cancel(); }
                _ => { lose(calcifer, &id); lose(calcifer, &id); }
            }
            calcifer.machine_ended("pod-test", "gone").unwrap();
            let run = calcifer.record(&store.run(id.as_str()).unwrap().unwrap()).unwrap();
            let status = if how == "lost" { RunStatus::Failed } else { RunStatus::Canceled };
            let text = if how == "again" { "The fox is quick. It jumps over the lazy dog and rests" } else { "The fox is quick." };
            assert_eq!((run.status, run.result), (status, Some(json!({"text": text}))), "{how}, encrypted: {encrypted}");
            assert!(store.words(id.as_str()).unwrap().1.is_empty());
        }
        let sealed = std::fs::read_dir(project.folder.dir.join(".vault-journal")).into_iter().flatten();
        let sealed: Vec<Value> = sealed.map(|file| serde_json::from_slice(&std::fs::read(file.unwrap().path()).unwrap()).unwrap()).collect();
        assert_eq!(!sealed.is_empty(), encrypted);
        assert!(sealed.iter().all(|record| !record["context"].as_str().unwrap().contains("words")), "{sealed:?}");
    }
}

/// A run cut with the Calcifer that heard it keeps what was read of it, but for the last 256 bytes or an eighth, and a long one was
/// written down in few pieces (cl-1500). Completed, it keeps its result alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_cut_with_its_calcifer_keeps_its_words() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = chat_in(root.path(), json!({})).await;
    let store = api.projects.store(&api, &project.id).await.unwrap();
    for (n, (words, most, succeeds)) in [(20, 20, false), (3000, 120, false), (20, 20, true)].into_iter().enumerate() {
        let id = accept_run(&api.calcifer, &store, Some(project.id.clone()), Default::default(), &project.root, 7 + n as u8, &format!("k-cut-{n}"));
        say(&api.calcifer, &id, &vec![(false, "a word "); words], None).await;
        api.calcifer.clear_live_for_test(&id);
        let rows = || store.journal_read(|conn| Ok(conn.query_row("SELECT COUNT(*) FROM run_words", [], |row| row.get::<_, u32>(0))?)).unwrap();
        let (said, kept) = ("a word ".repeat(words), store.words(id.as_str()).unwrap().1.into_values().collect::<String>());
        assert!(said.starts_with(&kept) && said.len() - kept.len() <= (kept.len() / 8).min(256), "{} of {}", kept.len(), said.len());
        assert!(rows() <= most, "{} pieces", rows());
        let (status, ended, text) = if succeeds { ("succeeded", RunStatus::Completed, "another word") } else { ("failed", RunStatus::Failed, kept.as_str()) };
        let result = succeeds.then(|| v1::Json::parse(r#"{"text":"another word"}"#).unwrap());
        store.settle(id.as_str(), &v1::Outcome { status: status.into(), result, ..Default::default() }, 9).unwrap();
        let run = api.calcifer.record(&store.run(id.as_str()).unwrap().unwrap()).unwrap();
        assert_eq!((run.status, run.result), (ended, Some(json!({"text": text}))));
        assert_eq!(rows(), 0);
    }
}

/// A Responses request's words are only words: `<title>` stays that in a project with a box called title.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn plain_words_name_no_box() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = chat_in(root.path(), json!({})).await;
    make(&api, &project, json!({"name": "title", "exact": true, "kind": "text", "fields": {"text": "Moby Dick"}})).await;
    let interface = api::builtins::find("qwen3").unwrap().interface();
    let write = interface.callables.iter().find(|callable| callable.name == "write").unwrap();
    let clips = crate::runs::clip::Clips { dir: root.path().join("clips"), home: api.machines.hubs.home().clone() };
    let prompt = |text: &str| json!({"text": text, "references": []});
    let asked = json!({
        "system": "Close <title>.",
        "messages": [{"role": "user", "text": prompt("Fix <title>")}, {"role": "assistant", "text": prompt("<title>Page</title>")}],
        "prompt": prompt("And <title> again"),
    });
    for (plain, sent) in [(true, "And <title> again"), (false, "And Moby Dick again")] {
        let holding = super::Holding::new(api.calcifer.clone(), project.folder.dir.clone()).plain(plain);
        let fields = asked.as_object().unwrap().clone();
        let (payload, _, warnings, _, _) = holding.bound(TOOL, "qwen3", "Qwen", write, fields, &clips, &[], &[]).await.unwrap();
        assert_eq!(payload["prompt"]["text"], sent);
        if plain {
            assert_eq!((&payload["system"], &payload["messages"], &payload["prompt"]), (&asked["system"], &asked["messages"], &asked["prompt"]));
            assert_eq!(warnings, Vec::<String>::new());
        }
    }
}

/// What a take left on a rental that's gone is done without: a run goes on from its video, as Render does. Only a pickup asks for it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_goes_on_from_a_take_whose_rental_is_gone() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = chat_in(root.path(), json!({})).await;
    make(&api, &project, json!({"name": "shot", "exact": true, "kind": "video", "fields": {}})).await;
    let film = root.path().join("film.mp4");
    std::fs::write(&film, b"\0\0\0\x18ftypmp42\0\0\0\0mp42isom").unwrap();
    let video = project.folder.keep(&film).unwrap();
    let left = format!("sha256:{}", "c".repeat(64));
    project.folder.update_lock(|lock| {
        lock.away(&left, "ended-rental", 9, "latents.safetensors", true);
        let (number, _) = lock.joined_import("shot", "video", [("video".into(), video.clone()), ("latents".into(), left.clone())].into());
        let made = lock.assets.values_mut().flat_map(|asset| &mut asset.versions).find(|version| version.number == number).unwrap();
        made.tool = Some("minimax-h3/generate@0.30.0".into());
    }).unwrap();
    let interface = api::builtins::find("minimax-h3").unwrap().interface();
    let clips = crate::runs::clip::Clips { dir: root.path().join("clips"), home: api.machines.hubs.home().clone() };
    for (function, field, asked, warned) in [
        ("generate", "/pickup/take", json!({"pickup": {"take": "<shot.1>", "out_frame": 24}}), true),
        ("retake", "/video", json!({"video": "<shot.1>", "start_s": 0.0, "end_s": 1.0}), false),
    ] {
        let callable = interface.callables.iter().find(|callable| callable.name == function).unwrap();
        let holding = super::Holding::new(api.calcifer.clone(), project.folder.dir.clone());
        let fields = asked.as_object().unwrap().clone();
        let (payload, files, warnings, _, _) = holding.bound(function, "minimax-h3", "H3", callable, fields, &clips, &[], &[]).await.unwrap();
        let take = Value::Object(payload).pointer(field).unwrap().clone();
        assert_eq!((&take["file"], &take["latents"]), (&json!(video), &Value::Null), "{function}");
        assert_eq!(files.len(), 1, "{function}");
        assert_eq!(warnings.iter().any(|said| said.contains("ended-rental")), warned, "{function}: {warnings:?}");
    }
}

/// `cozy run` inside a project passes the exact same expanded semantic prompt to Qwen-4 as a
/// project box (`Doc::worded` text-box expansion + `<first_frame:...>` / deleted-box stripping).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cozy_run_in_project_sends_exact_same_expanded_semantic_prompt_as_project_box() {
    use std::collections::{BTreeSet, HashMap};

    let root = tempfile::tempdir().unwrap();
    let (api, project) = chat_in(root.path(), json!({})).await;
    make(
        &api,
        &project,
        json!({
            "name": "style_notes",
            "exact": true,
            "kind": "text",
            "fields": { "text": "35mm Kodak Portra film, warm golden hour" }
        }),
    )
    .await;
    make(&api, &project, json!({"name": "Hero", "exact": true, "kind": "image", "fields": {}})).await;
    make(&api, &project, json!({"name": "Photo", "exact": true, "kind": "image", "fields": {}})).await;

    let hero_webp = strassen_media::encode_webp_rgba(&vec![180u8; 16 * 16 * 4], 16, 16).unwrap();
    let first_webp = strassen_media::encode_webp_rgba(&vec![90u8; 16 * 16 * 4], 16, 16).unwrap();
    let hero_file = root.path().join("hero.webp");
    let first_file = root.path().join("first.webp");
    std::fs::write(&hero_file, &hero_webp).unwrap();
    std::fs::write(&first_file, &first_webp).unwrap();
    let hero_sha = project.folder.keep(&hero_file).unwrap();
    let first_sha = project.folder.keep(&first_file).unwrap();
    project
        .folder
        .update_lock(|lock| {
            lock.joined_import("Hero", "image", [("image".into(), hero_sha.clone())].into());
            lock.joined_import("Photo", "image", [("image".into(), first_sha.clone())].into());
        })
        .unwrap();

    let prompt_str =
        "<Hero> standing by the harbor, <style_notes> <first_frame:Photo> <DeletedBox>";
    make(
        &api,
        &project,
        json!({
            "name": "Shot",
            "exact": true,
            "kind": "video",
            "fields": { "tool": "minimax-h3/generate", "prompt": prompt_str }
        }),
    )
    .await;

    let h3 = ::api::builtins::find("minimax-h3").unwrap();
    let h3_iface = h3.interface();
    let h3_call = h3_iface.callables.iter().find(|c| c.name == "generate").unwrap();
    let reserved = h3_call
        .tool
        .as_ref()
        .map(|t| t.reserved.clone())
        .unwrap_or_default();

    // 1. Project box path (`compile_project_bundle`).
    let doc = super::format::Doc::load(&project.folder).unwrap();
    let lock = project.folder.lock().unwrap();
    let stand = doc.stand(&lock);
    let shot_idx = doc.find("Shot").unwrap();
    let shot_fields = doc.inputs_of(shot_idx);
    let gone = BTreeSet::new();
    let box_call = super::binder::Call {
        name: "Shot",
        tool: "minimax-h3/generate",
        package: h3.package,
        title: h3.spec.title,
        callable: h3_call,
        fields: &shot_fields,
        reserved: &reserved,
        doc: &doc,
        own: Some(shot_idx),
        lock: &lock,
        stand: &stand,
        gone: &gone,
        pickup: None,
        inline: &[],
        enhanced: None,
    };
    let (box_bundle, _) = crate::enhance::compile_project_bundle(&box_call, &[])
        .expect("box bundle compiles")
        .expect("some box bundle");

    // 2. Direct `cozy run` in project path (`runs::bind::bind` -> `compile_bound_bundle`).
    let clips = crate::runs::clip::Clips {
        dir: root.path().join("clips"),
        home: api.machines.hubs.home().clone(),
    };
    let terms = crate::runs::bind::Terms {
        input: Some(serde_json::Map::from_iter([("prompt".into(), json!(prompt_str))])),
        inputs: vec![],
        input_text: None,
        assets: vec![],
        fidelities: vec![],
        loras: vec![],
        key: "item10-test-key".into(),
        paths: std::collections::BTreeMap::new(),
        digests: None,
        clips,
        project: Some(super::Holding::new(api.calcifer.clone(), project.folder.dir.clone())),
        artifacts: crate::runs::bind::ArtifactResolver::None,
    };
    let bound_run = crate::runs::bind::bind(
        "minimax-h3/generate",
        None,
        h3.spec.title,
        &h3_iface,
        h3_call,
        &terms,
    )
    .await
    .expect("runs::bind::bind succeeds in project");
    let run_kinds: HashMap<&str, &str> = bound_run
        .files
        .iter()
        .filter_map(|f| {
            let kind = f.media_type.split('/').next()?;
            matches!(kind, "image" | "video" | "audio").then_some((f.shown.as_str(), kind))
        })
        .collect();
    let (run_bundle, _) = crate::enhance::compile_bound_bundle(
        h3.package,
        h3_call,
        &bound_run.payload,
        bound_run.raw_prompt_text.as_deref(),
        &bound_run.explicit_fields,
        &run_kinds,
    )
    .expect("run bundle compiles");

    assert_eq!(
        box_bundle.human_prompt,
        "<Hero> standing by the harbor, 35mm Kodak Portra film, warm golden hour"
    );
    assert_eq!(
        run_bundle.human_prompt, box_bundle.human_prompt,
        "cozy run in a project must pass the exact same expanded semantic prompt to Qwen-4 as a project box"
    );
    assert!(!run_bundle.human_prompt.contains("<style_notes>"));
    assert!(!run_bundle.human_prompt.contains("<first_frame:Photo>"));
    assert!(!run_bundle.human_prompt.contains("<DeletedBox>"));
}

/// Runs `test` on Calcifer's own stack size, which submitting a run and a walk need in a debug build (`serve::runtime`, cl-1069).
pub(super) fn deep(test: impl Future<Output = ()> + Send + 'static) {
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).thread_stack_size(32 << 20).enable_all().build().unwrap();
    runtime.block_on(async { tokio::spawn(test).await.unwrap() });
}

/// An earlier response goes on in the project it was answered in, opened for the request, and in no other.
#[test]
fn an_earlier_response_is_its_own_projects() {
    deep(response_in_its_project());
}

async fn response_in_its_project() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = chat_in(root.path(), json!({})).await;
    let mine = project.id.clone();
    drop(project);
    let other = {
        let dir = root.path().join("other");
        std::fs::create_dir(&dir).unwrap();
        made_new(&api, &dir, "Other", false).unwrap();
        api.projects.open(&api, &dir).unwrap().id.clone()
    };
    let response = {
        let store = api.projects.store(&api, &mine).await.unwrap();
        let payload = v1::Json::parse(r#"{"prompt": {"text": "The sky's colour?"}}"#).unwrap();
        let spec = v1::RunSpec { payload: Some(payload), ..Default::default() };
        let id = accept_run(&api.calcifer, &store, Some(mine.clone()), spec, &root.path().join("project"), 5, "k-mine");
        let answer = v1::Json::parse(r#"{"text": "Blue."}"#).unwrap();
        store.settle(id.as_str(), &v1::Outcome { status: "succeeded".into(), result: Some(answer), ..Default::default() }, 1).unwrap();
        format!("resp_{id}")
    };
    // A plain project closes a moment after its last request, no page having it open.
    api.projects.close_lingering(std::time::Instant::now() + super::LINGER * 2);
    super::vault::start_tests::until("closed", || api.projects.open_now(&mine).is_none()).await;
    let ask = async |project: &str| {
        let body = json!({"model": TOOL, "input": "And at night?", "previous_response_id": response, "stream": true});
        let reply = crate::responses::create(State(api.clone()), Path(project.to_owned()), Ok(Bytes::from(body.to_string()))).await.into_response();
        if reply.status().is_success() {
            return Value::Null;
        }
        let said = axum::body::to_bytes(reply.into_body(), 1 << 20).await.unwrap();
        serde_json::from_slice::<Value>(&said).unwrap()["error"].take()
    };
    assert_eq!(ask(&mine).await, Value::Null);
    let store = api.projects.store(&api, &mine).await.unwrap();
    // Open, it still isn't another project's to read.
    assert!(api.projects.open_now(&mine).is_some());
    assert_eq!(ask(&other).await["code"], "previous_response_not_found");
    let asked = store.run_by_number(2).unwrap().unwrap().spec.payload.unwrap();
    let asked: Value = serde_json::from_str(asked.get()).unwrap();
    assert_eq!(asked["prompt"]["text"], "And at night?");
    let said: Vec<&str> = asked["messages"].as_array().unwrap().iter().map(|message| message["text"]["text"].as_str().or(message["text"].as_str()).unwrap()).collect();
    assert_eq!(said, ["The sky's colour?", "Blue."]);
}

/// A program of this account needs only a project's address for apps, whatever it sends as a key. Another site and another name for
/// this computer are refused there as everywhere, and the address opens nothing else.
#[test]
fn an_app_needs_only_its_projects_address() {
    deep(app_at_its_address());
}

async fn app_at_its_address() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = chat_in(root.path(), json!({})).await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let app = crate::api::router(api.clone()).into_make_service_with_connect_info::<crate::loopback::Peer>();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = tensorfs::fetch::http(&[]).unwrap().no_proxy().build().unwrap();
    let answer = async |request: reqwest::RequestBuilder| {
        let reply = request.send().await.unwrap();
        let status = reply.status().as_u16();
        let said: Value = reply.json().await.unwrap_or_default();
        (status, said["error"]["code"].as_str().unwrap_or_default().to_owned())
    };
    let own = format!("{base}/projects/{}/openai", project.id);
    let models = || client.get(format!("{own}/models"));
    let asks = || client.post(format!("{own}/responses")).header("idempotency-key", "stainless-node-retry-1").json(&json!({"input": "Hi"}));
    let ok = |status: u16| (status, String::new());
    assert_eq!(answer(models()).await, ok(200));
    assert_eq!(answer(models().bearer_auth("sk-anything")).await, ok(200));
    // Past the door: refused for what it asks.
    let (status, code) = answer(asks().bearer_auth("sk-anything")).await;
    assert_eq!((status, code.as_str()), (400, "invalid_request"));
    assert_eq!(answer(client.get(format!("{base}/projects/nothing-here/openai/models"))).await.0, 404);

    for site in ["cross-site", "same-site", "none"] {
        for request in [models(), asks()] {
            assert_eq!(answer(request.header("sec-fetch-site", site)).await, (403, "not_own_page".into()), "{site}");
        }
    }
    assert_eq!(answer(asks().header("origin", "http://localhost:3000")).await, (403, "origin_not_allowed".into()));
    assert_eq!(answer(models().header("host", "evil.example")).await, (403, "host_not_allowed".into()));

    for path in ["status".to_owned(), "runs".into(), format!("projects/{}", project.id), format!("projects/{}/assets/openai", project.id)] {
        let get = || client.get(format!("{base}/{path}"));
        assert_eq!(answer(get()).await, (401, "unauthenticated".into()), "{path}");
        assert_eq!(answer(get().bearer_auth("sk-anything")).await, (401, "unauthenticated".into()), "{path}");
    }
    api.down().await.unwrap();
}

/// What a function returned goes to the model after its call, from a response's run or as an app sends the conversation again.
#[test]
fn a_called_functions_answer_goes_on_with_the_conversation() {
    deep(called_and_returned());
}

async fn called_and_returned() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = chat_in(root.path(), json!({})).await;
    let store = api.projects.store(&api, &project.id).await.unwrap();
    let payload = v1::Json::parse(r#"{"system": "Be brief.", "prompt": {"text": "My goal?"}}"#).unwrap();
    let spec = v1::RunSpec { payload: Some(payload), ..Default::default() };
    let id = accept_run(&api.calcifer, &store, Some(project.id.clone()), spec, &root.path().join("project"), 5, "k-called");
    let result = json!({"text": "", "items": [{"calls": [{"id": "call_1", "name": "goals.get_goal", "arguments": "{}"}], "thinking": "I'll look."}]});
    let result = v1::Json::parse(&result.to_string()).unwrap();
    store.settle(id.as_str(), &v1::Outcome { status: "succeeded".into(), result: Some(result), ..Default::default() }, 1).unwrap();
    let (response, call) = (format!("resp_{id}"), format!("call_{id}_1"));

    let tools = json!([{"type": "namespace", "name": "goals", "description": "", "tools": [{"type": "function", "name": "get_goal", "parameters": {"type": "object"}, "strict": null}]}]);
    // Not sent: every test's machine would open the one store of this computer.
    let ask = async |mut body: Value| {
        body.as_object_mut().unwrap().extend([("model".into(), json!(TOOL)), ("tools".into(), tools.clone())]);
        let asked = Arc::new(crate::responses::Asked::read(body.to_string().as_bytes())?);
        crate::responses::run_of(&api, &project.id, &asked).await.map(|run| Value::Object(run.input.unwrap()))
    };
    let returned = json!({"type": "function_call_output", "call_id": call, "output": [{"type": "input_text", "text": "A nap."}]});
    let went_on = ask(json!({"previous_response_id": response, "input": [returned]})).await.unwrap();
    let again = json!([
        {"role": "developer", "content": "Be brief."}, {"role": "user", "content": "My goal?"},
        {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "I'll look."}]},
        {"type": "function_call", "call_id": call, "namespace": "goals", "name": "get_goal", "arguments": "{}"}, returned,
    ]);
    let again = ask(json!({"input": again})).await.unwrap();
    assert!(ask(json!({"input": [{"role": "user", "content": "Hi"}, returned]})).await.is_err());
    for asked in [&went_on, &again] {
        assert_eq!(asked["messages"], went_on["messages"]);
        assert_eq!((&asked["system"], &asked["tools"]["functions"][0]["name"]), (&json!("Be brief."), &json!("goals.get_goal")));
        assert!(asked.get("prompt").is_none_or(|prompt| prompt["text"].as_str().is_none_or(str::is_empty)), "{asked}");
    }
    let turns = went_on["messages"].as_array().unwrap();
    assert_eq!(turns.iter().map(|turn| turn["role"].as_str().unwrap()).collect::<Vec<_>>(), ["user", "assistant", "tool"]);
    assert_eq!((&turns[1]["calls"][0]["id"], &turns[1]["thinking"]), (&json!(call), &json!("I'll look.")));
    assert_eq!((&turns[2]["call"], &turns[2]["text"]["text"]), (&json!(call), &json!("A nap.")));
    api.down().await.unwrap();
}

/// An answer that only calls a function lands, and goes on with what it returned and nothing else.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_box_goes_on_with_what_its_answers_calls_returned() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = chat_in(root.path(), json!({"prompt": "half a thought"})).await;
    let walk = Walk::new(&api, &project);
    let key = sent(&project, turn(1, 1, None, "Weather in Oslo?"), false);
    let mut run = ended(RunStatus::Completed, Some(""));
    let call = json!({"id": "call_1", "name": "weather", "arguments": "{\"city\":\"Oslo\"}"});
    run.result.as_mut().unwrap()["items"] = json!([{"calls": [call], "thinking": "Oslo it is."}]);
    walk.land(&key, &run).unwrap();
    let Json(read) = state(State(api.clone()), Path(project.id.clone()), Query(Read { assets: true })).await.unwrap();
    let version = &read.assets.iter().find(|row| row.name == "chat").unwrap().prefixes[0];
    assert_eq!((json!(version.calls), version.main.as_ref().unwrap().text.as_deref()), (json!([call]), Some("")));

    let going_on = |calls: &[&str]| {
        let mut asked = asks(None, Some("<chat.1>"));
        asked.returned = calls.iter().map(|call| serde_json::from_value(json!({"call": call, "output": "Rain, 4 C"})).unwrap()).collect();
        asked
    };
    for wrong in [&["call_2"][..], &["call_1", "call_1"]] {
        assert_eq!(planned(&api, &project.id, going_on(wrong), &Terms::default()).await.map(drop).unwrap_err().0.code, "chat_returned");
    }
    let ask = queued(&api, &project, going_on(&["call_1"])).await;
    let next = ask.takes[0].chat.clone().unwrap();
    assert!(next.waited);
    let doc = project.read_for(&ask).unwrap();
    let payload = Map::from_iter([("prompt".to_owned(), doc.authoring_fields(doc.find("chat").unwrap())["prompt"].clone())]);
    let lock = project.folder.lock().unwrap();
    let (went, view) = chat::turn(&project.folder, &lock, "chat", "prompt", &payload, next.after.as_deref(), &next.returned).unwrap();
    assert_eq!(json!(view.messages), json!([
        {"role": "user", "text": {"text": "Weather in Oslo?"}},
        {"role": "assistant", "text": "", "calls": [call], "thinking": "Oslo it is."},
        {"role": "tool", "call": "call_1", "text": "Rain, 4 C"},
    ]));
    // The turn after sends it all again.
    land(&walk, &project, Version { turn: Some(went), ..turn(2, 2, Some(1), "") }, "Take a coat.");
    let view = chat::view(&project.folder, &project.folder.lock().unwrap(), "chat", &id_of(2), &[], None).unwrap();
    let roles: Vec<&str> = view.messages.iter().map(|said| said["role"].as_str().unwrap()).collect();
    assert_eq!(roles, ["user", "assistant", "tool", "assistant"]);

    // A person sees what they wrote, not what was sent, whatever their chat's tool calls that field.
    let payload = Map::from_iter([("question".to_owned(), json!("Hm, as it was sent"))]);
    let (went, _) = chat::turn(&project.folder, &project.folder.lock().unwrap(), "chat", "question", &payload, Some(&id_of(2)), &[]).unwrap();
    let version = Version { fields: Some(Map::from_iter([("question".to_owned(), json!("Hm"))])), turn: Some(went), ..Default::default() };
    assert_eq!(chat::asked(&version).unwrap().text, "Hm");
}

/// Calcifer stopped between noting a question as sent and recording its run: the question is owed again, under its own key and number.
/// One whose run was recorded is not.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_question_noted_as_sent_without_a_run_is_owed_again() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = chat_in(root.path(), json!({})).await;
    let store = api.projects.store(&api, &project.id).await.unwrap();
    let noted = |number: u8, question: &str, ask: &str, take: &folder::Take, stopped: bool| {
        let key = sent(&project, Version { id: take.key.clone(), ..turn(number, u32::from(number), None, question) }, false);
        project.folder.update_walk(|walk| {
            let pending = walk.pending.get_mut(&key).unwrap();
            (pending.run, pending.ask, pending.take, pending.stopped) = (0, ask.to_owned(), Some(Box::new(take.clone())), stopped);
            let mine = walk.walk.asks.iter_mut().find(|mine| mine.id == ask).unwrap();
            mine.sent.insert("chat".into());
            mine.takes.clear();
        }).unwrap();
        key
    };
    let mut keys = vec![];
    for (number, question) in [(1, "Recorded?"), (2, "Not recorded?")] {
        let ask = queued(&api, &project, asks(Some(question), None)).await;
        let take = folder::Take { number: number.into(), ..ask.takes[0].clone() };
        keys.push((noted(number, question, &ask.id, &take, false), take, ask.id));
    }
    let run = accept_run(&api.calcifer, &store, Some(project.id.clone()), v1::RunSpec::default(), &project.root, 5, &keys[0].0);
    let number = store.run(run.as_str()).unwrap().unwrap().number;
    super::owe_unsent(&store).unwrap();
    let walk = project.folder.walk_now().unwrap();
    assert_eq!(walk.pending.keys().collect::<Vec<_>>(), [&keys[0].0]);
    let owed: Vec<_> = walk.walk.asks.iter().map(|ask| (ask.takes.to_vec(), ask.sent.len())).collect();
    assert_eq!(owed, [(vec![], 1), (vec![keys[1].1.clone()], 0)]);

    // The recorded one has its number again (cl-1513), so a cancel reaches it.
    assert_eq!(walk.pending[&keys[0].0].run, number);
    assert_eq!(super::stop_jobs(&api, &project, &|name, _| name == "chat", &|_| "canceled".into()).unwrap().1, [number]);
    assert!(store.run(run.as_str()).unwrap().unwrap().cancel_requested);

    // One a person stopped isn't asked again.
    noted(2, "Not recorded?", &keys[1].2, &keys[1].1, true);
    super::owe_unsent(&store).unwrap();
    let walk = project.folder.walk_now().unwrap();
    assert!(walk.pending.len() == 1 && walk.walk.asks.iter().all(|ask| ask.takes.is_empty()));
}

/// Retry asks a failed follow-up's own question after the answer it was asked after, whatever the composer holds now.
#[test]
fn a_failed_follow_up_is_asked_again_where_it_was() {
    deep(follow_up_asked_again());
}

async fn follow_up_asked_again() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = chat_in(root.path(), json!({"prompt": "Something else"})).await;
    let walk = Walk::new(&api, &project);
    land(&walk, &project, turn(1, 1, None, "Hi"), "Hello.");
    let store = api.projects.store(&api, &project.id).await.unwrap();
    let run = accept_run(&api.calcifer, &store, Some(project.id.clone()), v1::RunSpec::default(), &project.root, 5, "k-failed");
    store.settle(run.as_str(), &v1::Outcome { status: "failed".into(), ..Default::default() }, 1).unwrap();
    let key = sent(&project, turn(2, 2, Some(1), "Who are you?"), false);
    let run = api.calcifer.record(&store.run(run.as_str()).unwrap().unwrap()).unwrap();
    walk.land(&key, &run).unwrap_err();

    let id = Path((project.id.clone(), run.number.to_string()));
    let response = super::retry(State(api.clone()), id, crate::api::IdempotencyKey("k-again".into())).await.map_err(|refusal| refusal.0).unwrap();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let asked: Value = serde_json::from_slice(&body).unwrap();
    let take = asked["board"]["jobs"][0]["id"].as_str().unwrap();
    // It waits, or it ended with nothing here to answer it: its question is there either way.
    let Json(read) = state(State(api.clone()), Path(project.id.clone()), Query(Read { assets: true })).await.unwrap();
    let row = read.assets.iter().find(|row| row.name == "chat").unwrap();
    let waiting = row.takes.iter().map(|take| (&take.id, &take.asked, &take.after));
    let ended = row.prefixes.iter().map(|version| (&version.id, &version.asked, &version.after));
    let (_, question, after) = waiting.chain(ended).find(|(id, ..)| *id == take).expect("the take asked again");
    assert_eq!((question.as_ref().unwrap().text.as_str(), after.as_deref()), ("Who are you?", Some(id_of(1).as_str())));
    api.down().await.unwrap();
}

/// What a run says it ran at is what its machine scheduled it at, whether its project is encrypted or not: here this computer's own machine
/// runs a small module.
#[test]
fn a_projects_run_says_the_priority_its_machine_gave_it() {
    use std::collections::BTreeMap;
    use api::{calcifer::{On, RunRequest}, code::LocalCode, machine::Priority, tree};
    super::plain_tests::deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let home = tempfile::tempdir().unwrap();
        let api = build_test_api(home.path());
        let vault = open_test_vault(&api, home.path(), "film", "a passphrase");
        let plain = home.path().join("plain");
        std::fs::create_dir(&plain).unwrap();
        made_new(&api, &plain, "Plain", false).unwrap();
        let plain = api.projects.open(&api, &plain).unwrap();
        let module = wat::parse_str(include_str!("../../../cozy-journeys/src/journeys/echo.wat")).unwrap();
        api.machines.local_up().await.unwrap();
        // `batch` goes to an engine that said it knows it.
        let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while api.machines.live_frame("local").is_none() {
            assert!(std::time::Instant::now() < until, "its engine says nothing");
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        for project in [&plain.id, &vault.id] {
            let hold = |bytes: &[u8]| crate::runs::files::hold_in(&api, project, bytes).unwrap();
            let member = tree::Member { length: module.len() as u64, sha256: hold(&module).to_string().replace("sha256:", ""), executable: false };
            let code = LocalCode { tree: hold(&tree::document(&BTreeMap::from([("echo.wasm".to_owned(), member)]))), at: "echo.wasm".into() };
            for asked in [Priority::Batch, Priority::Normal] {
                let ask = RunRequest {
                    target: "echo".into(), code: Some(code.clone()), on: vec![On::Machine("local".into())], project: Some(project.clone()),
                    input: json!({"prompt": "a paper boat"}).as_object().cloned(), hub: "https://hub.invalid".into(), priority: asked, ..Default::default()
                };
                let run = crate::runs::request(&api, &format!("{project}-{asked:?}"), ask).await.unwrap().run.id;
                let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
                let row = loop {
                    let row = api.projects.store(&api, project).await.unwrap().run(run.as_str()).unwrap().unwrap();
                    if row.state == crate::store::State::Settled {
                        break row;
                    }
                    assert!(std::time::Instant::now() < until, "it goes on: {row:?}");
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                };
                let outcome = row.outcome.as_ref().unwrap_or_else(|| panic!("it never ran: {:?}", row.reason));
                let said = crate::vlm::ChatExecution::of(row.machine.clone().unwrap(), outcome);
                let expected = crate::vlm::ChatExecution { executed_machine: Some("local".into()), effective_priority: Some(asked) };
                assert_eq!(said, expected, "{:?}", row.reason);
            }
        }
        api.down().await.unwrap();
    });
}
