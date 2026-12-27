//! cr-571: the power goes at any moment of a run that a real Calcifer sends to its own engine. Such a run writes three databases: the
//! project's, the project's records of what the engine does, and the engine's journal. A power loss leaves each at one of its saves since
//! its last flush. Here each goes through all of these, with both others at their first or last. A new Calcifer starts from every such
//! state, and is asked for the same run again, as a client that got no answer asks.
//!
//! What one flush makes sure only grows as it ends, so what is there as each ends covers every moment between two of them.
//!
//! A file that a run made and that was never flushed whole under its name (`durable::for_good`) is there or gone. All else is taken as it
//! stood at that flush.
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    hash::{DefaultHasher, Hash as _, Hasher as _},
    io::ErrorKind::NotFound,
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};

use api::{
    calcifer::{Event, On, Run, RunRequest, Status},
    code::LocalCode,
    tree,
};
use platform::durable::{DiskClass, Durable};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::broadcast::{Receiver, error::{RecvError, TryRecvError}};

use super::{chat_fit_tests::{Chat, SMALL}, chat_tests::deep, folder::{self, Folder}, made_new, migrate_tests::build_test_api};
use crate::{api::Api, store::RunJournal as _};

/// The test's folder, for the processes of its own that it starts.
const FOLDER: &str = "COZY_POWER_LOSS_FOLDER";
/// The home, the engine and the project as they go on. `KEPT` has a copy of it for each flush.
const LIVE: &str = "live";
const KEPT: &str = "kept";
/// Where the files that runs make are.
const MADE: [&str; 2] = ["film/files", "film/.runs"];
const DATABASES: [&str; 3] =
    ["film/project.db", "film/.vault-machine/objects.sqlite3", "engine/var/lib/cozy/engine/execution/executions.sqlite3"];
const PAINTS: &str = "it paints";

fn beside(database: &Path, end: &str) -> PathBuf {
    PathBuf::from(format!("{}{end}", database.display()))
}

/// What the run left at each flush, and how many flushes there had been as it was answered, as it began to compute, as its file was said
/// to be saved, and as it was said to be over.
#[derive(Default, Serialize, Deserialize)]
struct Watched {
    folder: PathBuf,
    /// Of each database: what names its log's present beginning, and how much of it is sure.
    sure: [(Vec<u8>, u64); 3],
    /// Of each log, how much was sure before the flush that this copy is of.
    moments: Vec<[u64; 3]>,
    flushes: [usize; 3],
    /// Each file flushed whole, below the live folder, and how many flushes there had been then.
    whole: Vec<(PathBuf, usize)>,
    asked: usize,
    answered: usize,
    painted: usize,
    saved: usize,
    ended: usize,
    /// The first run's flushes: what follows is of the one whose file is fetched.
    linked: usize,
    /// What a person was told, and how many flushes there had been then.
    told: BTreeMap<String, usize>,
}

static WATCHED: Mutex<Option<Watched>> = Mutex::new(None);
static CALCIFER: OnceLock<Arc<crate::Calcifer>> = OnceLock::new();

fn salts(log: &Path) -> Vec<u8> {
    fs::read(log).unwrap_or_default().get(16..24).unwrap_or_default().to_vec()
}

/// Keeps what is there as the flush of `log`, or of a whole file, ends.
fn flushed(log: &Path, sure: u64) {
    let mut held = WATCHED.lock().unwrap();
    let Some(watched) = held.as_mut() else { return };
    let live = watched.folder.join(LIVE);
    let copy = watched.folder.join(KEPT).join(watched.moments.len().to_string());
    copied(&live, &copy);
    for database in DATABASES {
        // A database and its log belong together: read until neither changed meanwhile.
        let read = || ["", "-wal"].map(|end| fs::read(beside(&live.join(database), end)).unwrap_or_default());
        let mut both = read();
        loop {
            let again = read();
            if again == both {
                break;
            }
            both = again;
        }
        for (end, bytes) in ["", "-wal"].into_iter().zip(both) {
            let copy = beside(&copy.join(database), end);
            if copy.exists() || !bytes.is_empty() {
                // It may have been made since the copy of all the rest.
                fs::create_dir_all(copy.parent().unwrap()).unwrap();
                fs::write(copy, bytes).unwrap();
            }
        }
    }
    // Of a log that began anew since its last flush, nothing is sure.
    watched.moments.push(std::array::from_fn(|n| {
        let (of, sure) = &watched.sure[n];
        if salts(&beside(&copy.join(DATABASES[n]), "-wal")) == *of { *sure } else { 0 }
    }));
    // Neither the file's own flush nor that of the row that says it's saved.
    assert!(CALCIFER.get().is_none_or(|calcifer| calcifer.exports.serves()), "who serves a file waits for another one's landing");
    if let Ok(file) = log.strip_prefix(&live) && sure == u64::MAX {
        watched.whole.push((file.to_owned(), watched.moments.len()));
    } else if let Some(n) = DATABASES.iter().position(|database| beside(&live.join(database), "-wal") == log) {
        let of = salts(log);
        watched.sure[n] = (of, sure);
        watched.flushes[n] += 1;
    }
}

/// All below `from` but what SQLite makes anew. What goes meanwhile is gone.
fn copied(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    let Ok(entries) = fs::read_dir(from) else { return };
    for entry in entries.map(Result::unwrap) {
        let (from, to) = (entry.path(), to.join(entry.file_name()));
        let done = entry.file_type().and_then(|kind| {
            if kind.is_dir() {
                copied(&from, &to);
            } else if kind.is_symlink() {
                std::os::unix::fs::symlink(fs::read_link(&from)?, &to)?;
            } else if kind.is_file() && !from.to_string_lossy().ends_with("-shm") {
                fs::copy(&from, &to)?;
            }
            Ok(())
        });
        assert!(done.as_ref().err().is_none_or(|why| why.kind() == NotFound), "{from:?}: {done:?}");
    }
    if let Ok(about) = fs::metadata(from) {
        fs::set_permissions(to, about.permissions()).unwrap();
    }
}

/// Where a power loss may end `log`, of which the first `sure` bytes stay: behind each save from the last sure one on.
fn ends(log: &[u8], sure: u64) -> Vec<usize> {
    let mut ends = vec![0];
    if log.len() > 32 {
        let page = u32::from_be_bytes(log[8..12].try_into().unwrap()) as usize;
        let frame = |at: usize| &log[at..at + 24 + page];
        let mut at = 32;
        while at + 24 + page <= log.len() && frame(at)[8..16] == log[16..24] {
            // The last page of a save may stand there several times.
            let again = ends.last() == Some(&at) && frame(at)[..8] == frame(at - 24 - page)[..8] && frame(at)[24..] == frame(at - 24 - page)[24..];
            let saved = frame(at)[4..8] != [0; 4];
            at += 24 + page;
            if saved {
                if again {
                    ends.pop();
                }
                ends.push(at);
            }
        }
    }
    let first = ends.iter().rposition(|end| *end as u64 <= sure).unwrap();
    ends.split_off(first)
}

/// A Calcifer on what the disk has, as `serve` starts one, all it says from then on, and its project.
async fn started(live: &Path) -> (Arc<Api>, Receiver<(crate::RunId, Event)>, String) {
    // Shown if this process fails.
    let _ = tracing_subscriber::fmt().with_max_level(tracing::Level::INFO).with_ansi(false).with_writer(std::io::stderr).try_init();
    let api = build_test_api(live);
    let events = api.calcifer.subscribe();
    let film = api.projects.open(&api, &live.join("film")).unwrap().id.clone();
    let calcifer = api.calcifer.clone();
    tokio::task::spawn_blocking(move || calcifer.resume()).await.unwrap().unwrap();
    super::resume(&api);
    api.machines.local_up().await.unwrap();
    let until = Instant::now() + Duration::from_secs(60);
    while api.machines.live_frame("local").is_none() {
        assert!(Instant::now() < until, "its engine says nothing");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    (api, events, film)
}

/// Asks for a picture of `key` under `key`. Asked again, it's the same run.
async fn asks(api: &Arc<Api>, film: &str, key: &str) -> Run {
    asks_for(api, film, key, key).await
}

/// Asks for a picture of `what`, whose bytes are the same each time.
async fn asks_for(api: &Arc<Api>, film: &str, key: &str, what: &str) -> Run {
    let module = wat::parse_str(include_str!("../../../cozy-journeys/src/journeys/paint.wat")).unwrap();
    let hold = |bytes: &[u8]| crate::runs::files::hold_in(api, film, bytes).unwrap();
    let member = tree::Member { length: module.len() as u64, sha256: hold(&module).to_string().replace("sha256:", ""), executable: false };
    let code = LocalCode { tree: hold(&tree::document(&BTreeMap::from([("paint.wasm".to_owned(), member)]))), at: "paint.wasm".into() };
    let ask = RunRequest {
        target: "paint".into(),
        code: Some(code),
        on: vec![On::Machine("local".into())],
        project: Some(film.to_owned()),
        input: json!({ "prompt": what }).as_object().cloned(),
        hub: "https://hub.invalid".into(),
        ..Default::default()
    };
    crate::runs::request(api, key, ask).await.unwrap().run
}

/// `run` once it is over and all it made is here.
async fn over(api: &Arc<Api>, film: &str, run: &Run) -> Run {
    let until = Instant::now() + Duration::from_secs(60);
    loop {
        let row = api.projects.store(api, film).await.unwrap().run(run.id.as_str()).unwrap().unwrap();
        let owed = api.projects.store(api, film).await.unwrap().outputs_to_export(run.id.as_str()).unwrap().len();
        if row.state == crate::store::State::Settled && owed == 0 {
            return api.calcifer.record(&row).unwrap();
        }
        assert!(Instant::now() < until, "it goes on, with {owed} files to save: {row:?}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// A temporary folder may be on a disk that ends with its machine, where nothing is flushed.
fn on_a_disk() -> tempfile::TempDir {
    let temp = tempfile::tempdir().unwrap();
    match DiskClass::of(temp.path()) {
        DiskClass::Ephemeral => tempfile::tempdir_in(std::env::current_exe().unwrap().parent().unwrap()).unwrap(),
        _ => temp,
    }
}

fn fixture(name: &str, folder: &Path) -> String {
    let ran = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &format!("project::power_loss_tests::{name}"), "--nocapture"])
        .env(FOLDER, folder)
        .env("HOME", folder.join(LIVE))
        .output()
        .unwrap();
    match ran.status.success() {
        true => String::new(),
        false => format!("{}{}", String::from_utf8_lossy(&ran.stdout), String::from_utf8_lossy(&ran.stderr)),
    }
}

/// In a process of its own: a run from its request to its end, watched.
#[test]
fn a_run_is_watched() {
    let Some(folder) = std::env::var_os(FOLDER).map(PathBuf::from) else { return };
    deep(async move {
        let live = folder.join(LIVE);
        *WATCHED.lock().unwrap() = Some(Watched { folder: folder.clone(), ..Default::default() });
        Durable::watch(flushed);
        fs::create_dir_all(live.join("film")).unwrap();
        made_new(&build_test_api(&live), &live.join("film"), "Film", false).unwrap();
        let (api, mut events, film) = started(&live).await;
        CALCIFER.set(api.calcifer.clone()).ok().unwrap();
        let told = |mark: fn(&mut Watched) -> &mut usize| {
            let mut held = WATCHED.lock().unwrap();
            let watched = held.as_mut().unwrap();
            let flushes = watched.moments.len();
            *mark(watched) = flushes;
        };
        tokio::spawn(async move {
            loop {
                match events.recv().await {
                    _ if crate::outputs::NO_LINKS.load(std::sync::atomic::Ordering::Relaxed) => {}
                    Ok((_, Event::Log { text, .. })) if text.contains(PAINTS) => told(|watched| &mut watched.painted),
                    Ok((_, Event::OutputLanded { .. })) => told(|watched| &mut watched.saved),
                    Ok((_, Event::Completed { .. })) => told(|watched| &mut watched.ended),
                    Ok(_) | Err(RecvError::Lagged(_)) => {}
                    Err(RecvError::Closed) => return,
                }
            }
        });
        told(|watched| &mut watched.asked);
        let run = asks(&api, &film, "asked").await;
        told(|watched| &mut watched.answered);
        let run = over(&api, &film, &run).await;
        assert_eq!(run.status, Status::Completed, "{:?}", run.reason);
        // Then its engine lets go of its copy, which nothing says: until the disk has been left alone for a while.
        let flushes = || WATCHED.lock().unwrap().as_ref().unwrap().moments.len();
        let (mut last, mut since) = (flushes(), Instant::now());
        while since.elapsed() < Duration::from_secs(1) {
            tokio::time::sleep(Duration::from_millis(20)).await;
            if flushes() != last {
                (last, since) = (flushes(), Instant::now());
            }
        }
        flushed(Path::new(""), 0);
        told(|watched| &mut watched.linked);
        crate::outputs::NO_LINKS.store(true, std::sync::atomic::Ordering::Relaxed);
        let run = asks(&api, &film, "fetched").await;
        let run = over(&api, &film, &run).await;
        assert_eq!(run.status, Status::Completed, "{:?}", run.reason);
        flushed(Path::new(""), 0);
        let watched = WATCHED.lock().unwrap().take().unwrap();
        fs::write(folder.join("watched.json"), serde_json::to_vec(&watched).unwrap()).unwrap();
        std::process::exit(0);
    });
}

/// In a process of its own: a run comes to the bytes that an earlier take has, and the disk refuses to flush them.
#[test]
fn a_flush_is_refused() {
    use std::os::unix::fs::PermissionsExt as _;
    let Some(folder) = std::env::var_os(FOLDER).map(PathBuf::from) else { return };
    deep(async move {
        let live = folder.join(LIVE);
        crate::outputs::NO_LINKS.store(true, std::sync::atomic::Ordering::Relaxed);
        fs::create_dir_all(live.join("film")).unwrap();
        made_new(&build_test_api(&live), &live.join("film"), "Film", false).unwrap();
        let (api, _events, film) = started(&live).await;
        let first = asks_for(&api, &film, "first", "the same").await;
        let file = over(&api, &film, &first).await.output[0].path.clone().unwrap();
        let opens = |mode| fs::set_permissions(&file, fs::Permissions::from_mode(mode)).unwrap();
        opens(0o000);
        // Nothing is refused to root.
        if fs::File::open(&file).is_err() {
            let second = asks_for(&api, &film, "second", "the same").await;
            let until = Instant::now() + Duration::from_secs(60);
            loop {
                let row = api.projects.store(&api, &film).await.unwrap().run(second.id.as_str()).unwrap().unwrap();
                assert!(file.exists(), "the earlier take's file went with the second run's flush");
                if row.warnings.iter().any(|said| said.code == crate::slow::UNSTORED) {
                    break;
                }
                assert!(Instant::now() < until, "nothing says that the disk refused it: {row:?}");
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            opens(0o444);
            let second = over(&api, &film, &second).await;
            assert_eq!((second.status, second.output[0].path.as_ref()), (Status::Completed, Some(&file)));
        }
        opens(0o444);
        assert!(fs::read(&file).unwrap().starts_with(b"\x89PNG"));
        std::process::exit(0);
    });
}

#[test]
fn a_refused_flush_takes_no_earlier_takes_file() {
    let temp = tempfile::tempdir().unwrap();
    let folder = platform::durable::canonical(temp.path()).unwrap();
    fs::create_dir(folder.join(LIVE)).unwrap();
    let failed = fixture("a_flush_is_refused", &folder);
    assert!(failed.is_empty(), "{failed}");
}

const QUESTION: &str = "What color is my paper boat?";
/// A picture of one pixel.
const PICTURE: &str =
    "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de0000000c49444154789c6338916204000356015fe81784520000000049454e44ae426082";

/// In a process of its own: a person drops a picture in, writes to a chat, and is answered.
#[test]
fn what_a_person_gives_is_watched() {
    let Some(folder) = std::env::var_os(FOLDER).map(PathBuf::from) else { return };
    deep(async move {
        *WATCHED.lock().unwrap() = Some(Watched { folder: folder.clone(), ..Default::default() });
        Durable::watch(flushed);
        let live = tempfile::Builder::new().prefix(LIVE).rand_bytes(0).tempdir_in(&folder).unwrap();
        let film = live.path().join("film");
        let api = build_test_api(live.path());
        fs::create_dir(&film).unwrap();
        made_new(&api, &film, "Film", false).unwrap();
        let project = api.projects.open(&api, &film).unwrap();
        let chat = Chat::with(live, api, project, SMALL, 8_192).await;
        let told = |what: &str| {
            let mut held = WATCHED.lock().unwrap();
            let watched = held.as_mut().unwrap();
            let flushes = watched.moments.len();
            watched.told.insert(what.to_owned(), flushes);
        };
        told("begins");
        let held = crate::runs::files::hold_in(&chat.api, &chat.project.id, &hex::decode(PICTURE).unwrap()).unwrap();
        chat.post("imports", json!({ "source": held.to_string(), "name": "photo" })).await;
        told("dropped in");
        chat.sends("chat", QUESTION, None, 1).await;
        told("sent");
        chat.till("its answer", |chat| chat.newest("chat") == 1 && chat.idle()).await;
        chat.project.folder.settled().unwrap();
        told("answered");
        flushed(Path::new(""), 0);
        let watched = WATCHED.lock().unwrap().take().unwrap();
        fs::write(folder.join("watched.json"), serde_json::to_vec(&watched).unwrap()).unwrap();
        std::process::exit(0);
    });
}

/// cl-1760: what a person was told is in the project outlives a power loss at any moment after: a picture they dropped in, their message
/// to a chat, and its answer. And at any moment at all, no version names a file that isn't there, whole.
#[test]
fn what_a_person_gives_outlives_a_power_loss_at_any_moment() {
    let temp = on_a_disk();
    let folder = platform::durable::canonical(temp.path()).unwrap();
    let failed = fixture("what_a_person_gives_is_watched", &folder);
    assert!(failed.is_empty(), "{failed}");
    let watched: Watched = serde_json::from_slice(&fs::read(folder.join("watched.json")).unwrap()).unwrap();
    println!("{} flushes of its database, {} of whole files, told: {:?}", watched.flushes[0], watched.whole.len(), watched.told);
    let (mut states, mut wrong) = (0, vec![]);
    for (moment, sure) in watched.moments.iter().enumerate().skip(watched.told["begins"]) {
        let copy = folder.join(KEPT).join(moment.to_string());
        let database = fs::read(copy.join(DATABASES[0])).unwrap();
        let log = fs::read(beside(&copy.join(DATABASES[0]), "-wal")).unwrap_or_default();
        for end in ends(&log, sure[0]) {
            for gone in [false, true] {
                states += 1;
                let left = folder.join(format!("left-{states}"));
                copied(&copy.join("film"), &left.join("film"));
                if gone {
                    unsure(&left, &watched, moment).iter().for_each(|file| fs::remove_file(file).unwrap());
                }
                fs::write(left.join(DATABASES[0]), &database).unwrap();
                fs::write(beside(&left.join(DATABASES[0]), "-wal"), &log[..end]).unwrap();
                let film = Folder::at(&left.join("film"));
                let (lock, walk) = (film.lock().unwrap(), film.walk_now().unwrap());
                let whole: BTreeSet<String> = fs::read_dir(left.join(MADE[0])).into_iter().flatten().filter_map(|file| folder::hash_regular(&file.unwrap().path()).ok()).collect();
                let named = |name: &str| lock.asset(name).into_iter().flat_map(|asset| &asset.versions).flat_map(|version| version.files.values()).cloned().collect::<Vec<_>>();
                let (photo, answer) = (named("photo"), named("chat"));
                let at = format!("flush {moment}, log cut at {end}, unsure files gone: {gone}");
                wrong.extend(photo.iter().chain(&answer).filter(|sha256| !whole.contains(*sha256)).map(|sha256| format!("{at}: a version names {sha256}, which isn't there")));
                let told = |what: &str| moment >= watched.told[what];
                // Till a model has it, a question is in the snapshot of its ask.
                let snapshots: Vec<_> = walk.walk.asks.iter().filter_map(|ask| film.asked(ask).ok()).collect();
                let asked = format!("{lock:?}{walk:?}{snapshots:?}").contains(QUESTION);
                wrong.extend([(told("dropped in") && photo.is_empty(), "the picture is lost"), (told("sent") && !asked, "the message is lost"), (told("answered") && answer.is_empty(), "the answer is lost")]
                    .into_iter().filter(|(lost, _)| *lost).map(|(_, what)| format!("{at}: {what}")));
                drop((lock, walk, film));
                fs::remove_dir_all(left).unwrap();
            }
        }
    }
    println!("{states} states");
    assert!(states > 20 && wrong.is_empty(), "{} went wrong in {states} states:\n{}", wrong.len(), wrong.join("\n"));
}

/// How it went on after a power loss.
#[derive(Debug, Serialize, Deserialize)]
struct WentOn {
    /// Whether Calcifer still knew the run before it was asked again.
    knew: bool,
    status: Status,
    reason: String,
    /// Whether what it made is in the project, whole, and on its list.
    kept: bool,
    /// How often it computed since.
    painted: usize,
    next: Status,
}

/// In a process of its own: a Calcifer that starts from what a power loss left.
#[test]
fn a_calcifer_starts_after_the_power_loss() {
    let Some(folder) = std::env::var_os(FOLDER).map(PathBuf::from) else { return };
    deep(async move {
        let live = folder.join(LIVE);
        let began = crate::store::now_ms();
        let (api, mut events, film) = started(&live).await;
        let knew = api.projects.store(&api, &film).await.unwrap().recorded("asked").unwrap().is_some();
        let run = asks(&api, &film, "asked").await;
        let run = over(&api, &film, &run).await;
        let next = asks(&api, &film, "next").await;
        let next = over(&api, &film, &next).await;
        let mut painted = 0;
        loop {
            match events.try_recv() {
                Ok((id, Event::Log { text, at_ms, .. })) if id == run.id && text.contains(PAINTS) && at_ms >= began => painted += 1,
                Ok(_) | Err(TryRecvError::Lagged(_)) => {}
                Err(_) => break,
            }
        }
        let made = run.output.first().and_then(|item| fs::read(item.path.as_ref()?).ok());
        let film = api.projects.open(&api, &live.join("film")).unwrap();
        // By what the file is: the record of a run that didn't end names no checksum (cl-1776).
        let on_the_list = made.as_ref().is_some_and(|made: &Vec<u8>| {
            let (digest, files) = (api::ids::Digest::of(made).to_string(), film.folder.lock().unwrap().files);
            files.values().any(|file| file.sha256 == digest && film.folder.file_exists(&file.path))
        });
        let went_on = WentOn {
            knew,
            status: run.status,
            reason: run.reason.map(|why| format!("{}: {}", why.code, why.message)).unwrap_or_default(),
            kept: on_the_list && made.is_some_and(|made| made.starts_with(b"\x89PNG") && made.windows(5).any(|word| word == b"asked")),
            painted,
            next: next.status,
        };
        fs::write(folder.join("went-on.json"), serde_json::to_vec(&went_on).unwrap()).unwrap();
        std::process::exit(0);
    });
}

#[test]
fn a_run_outlives_a_power_loss_at_any_moment_once_and_whole() {
    outlives(false);
}

#[test]
#[ignore = "minutes long: every cut, each night (journeys.yaml)"]
fn a_run_outlives_a_power_loss_at_every_moment() {
    outlives(true);
}

/// A new Calcifer goes on from every state that a power loss could leave of the run, or from a part of them: `a_part`.
fn outlives(every: bool) {
    let temp = on_a_disk();
    let folder = platform::durable::canonical(temp.path()).unwrap();
    let live = folder.join(LIVE);
    fs::create_dir(&live).unwrap();
    let began = Instant::now();
    let failed = fixture("a_run_is_watched", &folder);
    assert!(failed.is_empty(), "{failed}");
    let watched: Watched = serde_json::from_slice(&fs::read(folder.join("watched.json")).unwrap()).unwrap();
    println!("{} flushes ({:?}) in {:?}: asked at {}, answered at {}, computed at {}, saved at {}, over at {}", watched.moments.len(),
        watched.flushes, began.elapsed(), watched.asked, watched.answered, watched.painted, watched.saved, watched.ended);
    assert!(watched.flushes.iter().all(|flushes| *flushes > 0), "a database that nobody waited for: {:?}", watched.flushes);

    // Linked or fetched, a file is on the disk under its name before any row says that it's saved.
    for moment in 0..watched.moments.len() {
        let (saved, whole) = (rows_that_say_saved(&folder, moment), watched.whole.iter().filter(|(_, at)| *at <= moment).count());
        assert!(saved <= whole, "at flush {moment}, {saved} rows say that their file is saved, and {whole} files are on the disk for good");
    }
    let kinds = [watched.linked, watched.moments.len()].map(|end| rows_that_say_saved(&folder, end - 1));
    assert_eq!(kinds, [1, 2], "one file was linked, and one fetched");

    // Each state once, as it's left latest, when most has been said.
    let mut states = BTreeMap::new();
    for (moment, sure) in watched.moments.iter().enumerate().take(watched.linked).skip(watched.asked) {
        let copy = folder.join(KEPT).join(moment.to_string());
        let unsure = unsure(&copy, &watched, moment);
        let logs = DATABASES.map(|database| fs::read(beside(&copy.join(database), "-wal")).unwrap_or_default());
        let mut files = DefaultHasher::new();
        listed(&copy, &copy, &mut files);
        for database in DATABASES {
            fs::read(copy.join(database)).unwrap_or_default().hash(&mut files);
        }
        for cut in cuts(std::array::from_fn(|n| ends(&logs[n], sure[n]))) {
            let mut state = files.clone();
            logs.iter().zip(cut).for_each(|(log, end)| log[..end].hash(&mut state));
            for gone in [false, true].into_iter().take(1 + usize::from(!unsure.is_empty())) {
                let mut state = state.clone();
                gone.hash(&mut state);
                states.insert(state.finish(), (moment, cut, gone));
            }
        }
    }
    let mut states: Vec<_> = states.into_values().collect();
    states.sort_unstable();
    let all = states.len();
    if !every { states = a_part(&states, watched.saved); }
    println!("{} of {all} states", states.len());

    let (mut wrong, mut seen) = (vec![], BTreeMap::<String, usize>::new());
    for (moment, cut, gone) in states {
        fs::remove_dir_all(&live).unwrap();
        copied(&folder.join(KEPT).join(moment.to_string()), &live);
        if gone {
            unsure(&live, &watched, moment).iter().for_each(|file| fs::remove_file(file).unwrap());
        }
        for (database, end) in DATABASES.iter().zip(cut) {
            if let Ok(log) = fs::File::options().write(true).open(beside(&live.join(database), "-wal")) {
                log.set_len(end as u64).unwrap();
            }
        }
        let _ = fs::remove_file(folder.join("went-on.json"));
        let failed = fixture("a_calcifer_starts_after_the_power_loss", &folder);
        let [answered, painted, saved, ended] = [watched.answered, watched.painted, watched.saved, watched.ended].map(|at| at > 0 && moment >= at);
        let at = format!("flush {moment}, logs cut at {cut:?}, its file gone: {gone} (answered: {answered}, computed: {painted}, said to be saved: {saved}, over: {ended})");
        let Ok(said) = fs::read(folder.join("went-on.json")) else {
            wrong.push(format!("{at}: {failed}"));
            continue;
        };
        let went_on: WentOn = serde_json::from_slice(&said).unwrap();
        let completed = went_on.status == Status::Completed;
        let right = went_on.next == Status::Completed
            && (went_on.knew || !answered)
            && went_on.painted + usize::from(painted) <= 1
            && (completed || !ended)
            && (went_on.kept || !(completed || saved));
        *seen.entry(format!("computed before: {painted}, since: {}, {:?} {}", went_on.painted, went_on.status, went_on.reason)).or_default() += 1;
        if !right {
            wrong.push(format!("{at}: {went_on:?}"));
        }
    }
    println!("{:?} in all", began.elapsed());
    for (how, times) in seen {
        println!("{times} times: {how}");
    }
    assert!(wrong.is_empty(), "{} went wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// Where in the order of its flushes a power loss came, where it cut each log, and whether the file that wasn't flushed is gone.
type State = (usize, [usize; 3], bool);

/// Of `states`, in their order: the first and the last at each flush, all as the file was just said to be `saved` and the project has no more
/// than that, and every eighth.
fn a_part(states: &[State], saved: usize) -> Vec<State> {
    let least = states.iter().filter(|state| state.0 == saved).map(|state| state.1[0]).min();
    let another = |n: Option<&State>, state: &State| n.is_none_or(|n| n.0 != state.0);
    let chosen = states.iter().enumerate().filter(|(n, state)| {
        let edge = another(n.checked_sub(1).map(|n| &states[n]), state) || another(states.get(n + 1), state);
        edge || state.0 == saved && Some(state.1[0]) == least || n % 8 == 0
    });
    chosen.map(|(_, state)| *state).collect()
}

/// The files that runs made, of the copy or of what goes on from it, which weren't flushed whole before `moment`.
fn unsure(root: &Path, watched: &Watched, moment: usize) -> Vec<PathBuf> {
    let made = MADE.iter().flat_map(|at| fs::read_dir(root.join(at)).into_iter().flatten()).map(|file| file.unwrap().path()).filter(|file| file.is_file());
    made.filter(|file| !watched.whole.iter().any(|(whole, at)| *at <= moment && root.join(whole) == *file)).collect()
}

/// How many files the project says are saved, by all that was written up to `moment`.
fn rows_that_say_saved(folder: &Path, moment: usize) -> usize {
    let (copy, read) = (folder.join(KEPT).join(moment.to_string()).join(DATABASES[0]), folder.join("read.db"));
    if !copy.exists() {
        return 0;
    }
    for end in ["", "-wal", "-shm"] {
        let _ = fs::remove_file(beside(&read, end));
        let _ = fs::copy(beside(&copy, end), beside(&read, end));
    }
    let film = rusqlite::Connection::open(&read).unwrap();
    let saved = film.query_row("SELECT COUNT(*) FROM outputs WHERE exported_rev IS NOT NULL", [], |row| row.get::<_, i64>(0));
    saved.map_or(0, |saved| saved as usize)
}

/// Each database at each of its ends, with both others at their first or last: whatever one can have that another lacks.
fn cuts(ends: [Vec<usize>; 3]) -> BTreeSet<[usize; 3]> {
    let outer = ends.each_ref().map(|ends| [ends[0], ends[ends.len() - 1]]);
    let mut cuts = BTreeSet::new();
    for (n, all) in ends.iter().enumerate() {
        for others in 0..4 {
            let mut cut = [outer[0][others & 1], outer[1][others >> usize::from(n != 0) & 1], outer[2][others >> 1]];
            cuts.extend(all.iter().map(|end| {
                cut[n] = *end;
                cut
            }));
        }
    }
    cuts
}

/// The names and sizes of what stands below `at`, but the databases' own and the logs a person reads.
fn listed(root: &Path, at: &Path, into: &mut DefaultHasher) {
    let mut entries: Vec<PathBuf> = fs::read_dir(at).unwrap().map(|entry| entry.unwrap().path()).collect();
    entries.sort_unstable();
    for path in entries {
        let name = path.strip_prefix(root).unwrap().to_string_lossy().into_owned();
        if path.is_dir() && !path.is_symlink() {
            listed(root, &path, into);
        } else if !["-wal", ".sqlite3", ".db", ".log", ".jsonl"].iter().any(|end| name.ends_with(end)) {
            (name, path.symlink_metadata().map(|about| about.len()).unwrap_or_default()).hash(into);
        }
    }
}
