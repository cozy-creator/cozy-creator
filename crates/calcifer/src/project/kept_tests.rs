use reqwest::Method;
use serde_json::{Value, json};

use super::{copies::Copies, folder, migrate_tests::build_test_api, plain_tests::deep, purge, timeline_kept_tests::{Film, SEEN, served, still_at, without_ffmpeg}, vault::locking_tests::silent_machine, video_timeline_tests::filmed};

const LOOKS: &str = "a copper robot with one lamp for an eye, seen best";

async fn quay(film: &Film) {
    film.asks(Method::POST, "assets", json!({"name": "Quay", "exact": true, "kind": "video", "tool": "minimax-h3/generate", "fields": {"prompt": "A quay at dawn, a robot on a bench."}})).await;
    renders(film, "Quay").await;
    film.makes(1).await;
    film.is_over().await;
}

/// What the assistant's function answers for `arguments`, once search `run` has found `picture`.
async fn finds(film: &Film, arguments: Value, run: u64, picture: &std::path::Path) -> String {
    let find = film.asks(Method::POST, "functions/find", json!({"arguments": arguments}));
    tokio::join!(find, film.searched(run, Ok(Some(picture)))).0["output"].as_str().unwrap().to_owned()
}

/// Another picture than `still_at`'s: all `color`.
fn other_at(root: &std::path::Path, color: &str) -> std::path::PathBuf {
    let other = root.join(format!("{color}.png"));
    assert!(std::process::Command::new("ffmpeg").args(["-v", "error", "-f", "lavfi", "-i", &format!("color=c={color}:s=64x64"), "-frames:v", "1"]).arg(&other).status().unwrap().success());
    other
}

fn has(film: &Film, picture: &std::path::Path) -> bool { lies_in(&film.project.folder, picture) }

fn lies_in(folder: &folder::Folder, picture: &std::path::Path) -> bool {
    folder.lock().unwrap().files.get(&folder::hash(picture).unwrap()).is_some_and(|file| folder.file_exists(&file.path))
}

/// Cozy starts again, and the project in `at` is opened.
async fn again(at: &std::path::Path) -> Film {
    let api = build_test_api(at);
    let told = silent_machine(&api, "rental", at.join("rental.key")).await;
    let project = api.projects.open(&api, &at.join("project")).unwrap();
    let store = super::journal::RunOwner::of(&project, &api.calcifer).store().unwrap();
    api.calcifer.attach_project(&store).unwrap();
    super::take_up(&api, &store).unwrap();
    Film { at: served(&api, &project).await, api, project, told, clip: at.join("clip.mp4") }
}

async fn a_chat_saw(film: &Film, pictures: &[&std::path::PathBuf]) {
    film.asks(Method::POST, "assets", json!({"name": "chat", "exact": true, "kind": "text", "tool": super::chat_tests::TOOL, "fields": {}})).await;
    let mut answer = super::chat_tests::turn(1, 1, None, "");
    let shown = |picture: &&std::path::PathBuf| { let file = folder::hash(picture).unwrap(); json!({"key": file, "type": "image", "file": file}) };
    answer.turn.as_mut().unwrap().prompt = json!({"text": "Which robot?", "references": pictures.iter().map(shown).collect::<Vec<_>>()});
    film.project.folder.update_lock(|lock| lock.asset_mut("chat", "text").list(answer)).unwrap();
}

/// Answer `n` of the chat looks for `query` in Quay and keeps nothing.
fn a_chat_looks(film: &Film, n: u8, query: &str) {
    let mut version = super::chat_tests::turn(n, n.into(), None, query);
    version.turn.as_mut().unwrap().functions = std::iter::once("find".to_owned()).collect();
    film.project.folder.act(|| {
        let key = super::chat_tests::sent(&film.project, version, false);
        super::Walk::new(&film.api, &film.project).land(&key, &super::chat_work_tests::calling(&[("find", json!({"name": "Quay", "query": query}))])).map(drop)
    }).unwrap();
    super::chat_work::go_on(&film.api, &film.project);
}

/// What it's told of that.
async fn a_chat_hears(film: &Film, n: u8) -> super::chat::Did {
    let did = || film.project.folder.lock().unwrap().asset("chat").unwrap().by_id(&super::chat_tests::id_of(n)).unwrap().turn.as_ref().unwrap().did.values().next().cloned();
    let shown = async { while did().is_none() { tokio::time::sleep(std::time::Duration::from_millis(20)).await } };
    tokio::time::timeout(std::time::Duration::from_secs(60), shown).await.expect("the chat isn't told what was found");
    did().unwrap()
}

/// Both, and search `run` finds `picture`. Then the chat is stopped.
async fn a_chat_finds(film: &Film, n: u8, query: &str, run: u64, picture: &std::path::Path) {
    a_chat_looks(film, n, query);
    film.searched(run, Ok(Some(picture))).await;
    let file = a_chat_hears(film, n).await.file.unwrap();
    assert_eq!((file.sha256, file.of), (folder::hash(picture).unwrap(), Some(folder::hash(&film.clip).unwrap())));
    film.asks(Method::POST, "cancel", json!({"names": ["chat"]})).await;
    film.is_over().await;
}

fn owed(film: &Film) -> bool { matches!(film.project.folder.copies().unwrap(), Copies::Owed { .. }) }

async fn renders(film: &Film, name: &str) {
    let ask = json!({"names": [name], "on": ["rental"], "no_enhance": true});
    super::render(&film.api, &film.project.id, serde_json::from_value(ask).unwrap()).await.map_err(|refused| refused.0).unwrap();
}

/// The assistant finds a robot in Quay and keeps it: Pier is made with that picture. Quay is made anew, and before Pier is, the robot is
/// looked for in the new film, as it was in the old one.
#[test]
fn a_kept_picture_is_found_again_in_the_next_take() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        for (name, prompt) in [("Quay", "A quay at dawn, a robot on a bench."), ("Pier", "<Quay.robot> walks along a pier.")] {
            film.asks(Method::POST, "assets", json!({"name": name, "exact": true, "kind": "video", "tool": "minimax-h3/generate", "fields": {"prompt": prompt}})).await;
        }
        renders(&film, "Quay").await;
        film.makes(1).await;
        film.is_over().await;

        let still = still_at(root.path());
        let robot = folder::hash(&still).unwrap();
        let mut find = Box::pin(film.asks(Method::POST, "functions/find", json!({"arguments": {"name": "Quay", "query": "the robot, seen best", "from_s": -2.0, "keep": "robot"}})));
        let asked = tokio::select! {
            did = &mut find => panic!("it ended before anybody searched: {did}"),
            asked = film.sent(2) => asked,
        };
        let (did, ()) = tokio::join!(find, film.searched(2, Ok(Some(&still))));
        assert!(did["output"].as_str().unwrap().contains("<Quay.robot>"), "{did}");
        let look = (json!(["the robot, seen best"]), json!(-2.0));
        assert_eq!(((asked["queries"].clone(), asked["from_s"].clone()), &asked["video"]), (look.clone(), &json!(folder::hash(&film.clip).unwrap())));

        renders(&film, "Pier").await;
        let shown = |sent: &Value| sent["prompt"]["references"].as_array().unwrap().iter().map(|one| (one["type"].clone(), one["file"].clone())).collect::<Vec<_>>();
        let sent = film.sent(3).await;
        assert_eq!(shown(&sent), [(json!("image"), json!(robot))]);
        // H3 finds a picture by the name that its words have for it.
        assert_eq!((&sent["prompt"]["text"], &sent["prompt"]["references"][0]["key"]), (&json!("<Quay.robot> walks along a pier."), &json!("Quay.robot")));
        film.makes(3).await;
        film.is_over().await;

        // Quay again: another film, and another robot in it.
        let (second, other) = (root.path().join("second.mp4"), other_at(root.path(), "blue"));
        filmed(&second, "testsrc=", 5);
        film.asks(Method::PATCH, "assets/Quay", json!({"fields": {"prompt": "A quay at noon, a robot on a bench."}})).await;
        renders(&film, "Quay").await;
        film.makes_a(4, &second).await;
        film.is_over().await;
        renders(&film, "Pier").await;
        let asked = film.sent(5).await;
        assert_eq!(((asked["queries"].clone(), asked["from_s"].clone()), &asked["video"]), (look, &json!(folder::hash(&second).unwrap())));
        film.searched(5, Ok(Some(&other))).await;
        assert_eq!(shown(&film.sent(6).await), [(json!("image"), json!(folder::hash(&other).unwrap()))]);
        film.makes(6).await;
        film.is_over().await;

        // Of an older take it's told with its number.
        let older = finds(&film, json!({"name": "Quay", "take": 1, "query": "the bench", "keep": "bench"}), 7, &still).await;
        assert!(older.contains("<Quay.1.bench>"), "{older}");

        // A Timeline's shot that mentions it waits for it too.
        let third = root.path().join("third.mp4");
        filmed(&third, "smptebars=", 5);
        film.asks(Method::PATCH, "assets/Quay", json!({"fields": {"prompt": "A quay at night, a robot on a bench."}})).await;
        renders(&film, "Quay").await;
        film.makes_a(8, &third).await;
        film.is_over().await;
        film.changes(|plan| plan["shots"][0]["prompt"] = json!("<Quay.robot> waits for the ferry.")).await;
        renders(&film, "Movie").await;
        assert_eq!(film.sent(9).await["video"], json!(folder::hash(&third).unwrap()));
        film.searched(9, Ok(Some(&still))).await;
        let shots = [film.sent(10).await, film.sent(11).await];
        assert!(shots.iter().any(|sent| sent["prompt"].to_string().contains(&robot)), "{shots:?}");
        film.makes(10).await;
        film.makes(11).await;
        film.is_over().await;

        // Both stay with their takes, and nothing that isn't used goes from the project with them.
        let (doc, lock) = (super::Doc::load(&film.project.folder).unwrap(), film.project.folder.lock().unwrap());
        let kept = super::purge::kept(&doc, &lock, &[], &Default::default());
        assert!([&still, &other].into_iter().all(|picture| kept.contains(&folder::hash(picture).unwrap())));
        film.api.down().await.unwrap();
    });
}

/// A shot after a cut is given the last frame of the one before and notes of what that really showed. Both are looked for once, stay with that take, and
/// are looked for again in a new one. With nothing there yet, or no such frame, the shot is made all the same.
#[test]
fn a_shot_after_a_cut_is_written_from_what_the_one_before_showed() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        // By its model's name alone as well, as the page and the assistant say it.
        for (name, tool, prompt) in [("Quay", "minimax-h3/generate", "A quay at dawn."), ("Pier", "minimax-h3", "<after:Quay> She walks along a pier."), ("Boat", "minimax-h3/generate", "<after:Quay> A boat puts out.")] {
            film.asks(Method::POST, "assets", json!({"name": name, "exact": true, "kind": "video", "tool": tool, "fields": {"prompt": prompt}})).await;
        }
        let files = |sent: &Value| sent["prompt"]["references"].as_array().map(|all| all.iter().map(|one| one["file"].clone()).collect::<Vec<_>>()).unwrap_or_default();
        // Nothing of Quay is there: it's made without, and its model is told nothing of it.
        renders(&film, "Pier").await;
        let alone = film.sent(1).await;
        assert!(files(&alone).is_empty() && !alone["prompt"].to_string().contains("after:"), "{alone}");
        film.makes(1).await;
        film.is_over().await;

        renders(&film, "Quay").await;
        film.makes(2).await;
        film.is_over().await;
        let still = still_at(root.path());
        renders(&film, "Pier").await;
        let (last, whole) = {
            let last = film.sent(3).await;
            film.searched(3, Ok(Some(&still))).await;
            (last, film.sent(4).await)
        };
        assert_eq!((&last["from_s"], &whole["from_s"]), (&json!(-2.0), &Value::Null));
        assert!(whole["also"].as_str().unwrap().ends_with("A quay at dawn."), "{whole}");
        let best = other_at(root.path(), "blue");
        film.searched(4, Ok(Some(&best))).await;
        let sent = film.sent(5).await;
        // How it ended, and the thing at its best.
        let both = [&still, &best].map(|frame| json!(folder::hash(frame).unwrap()));
        assert_eq!(files(&sent), both, "{sent}");
        assert!(sent["prompt"]["references"][0]["asset_type"] == "environment" && sent["prompt"]["references"][1]["asset_type"] == "prop" && !sent["prompt"].to_string().contains("after:"), "{sent}");
        // The notes are for who writes the shot out, and not for its model.
        let told = |film: &Film, name: &str| {
            let (doc, lock) = (super::Doc::load(&film.project.folder).unwrap(), film.project.folder.lock().unwrap());
            super::shots_before(&doc, &lock, &doc.stand(&lock), doc.find(name).unwrap())
        };
        assert!(told(&film, "Pier").unwrap().starts_with("Quay (the shot before the cut): <Ines> stands at the left end") && !sent.to_string().contains("red scarf"), "{sent}");
        film.makes(5).await;
        film.is_over().await;
        // One that begins on a picture of its own gets no frame, which would pull it back. Its writer has the notes all the same.
        film.asks(Method::PATCH, "assets/Pier", json!({"fields": {"prompt": "<first-frame:Dawn> <after:Quay> She walks along a pier."}})).await;
        {
            let (doc, lock) = (super::Doc::load(&film.project.folder).unwrap(), film.project.folder.lock().unwrap());
            let (stand, pier) = (doc.stand(&lock), doc.find("Pier").unwrap());
            assert_eq!(super::kept::with_frames(&doc, &lock, &stand, Some(pier), "<first-frame:Dawn> <after:Quay> She walks."), "<first-frame:Dawn> She walks.");
        }
        assert!(told(&film, "Pier").is_some());
        film.asks(Method::PATCH, "assets/Pier", json!({"fields": {"prompt": "<after:Quay> She walks along a pier."}})).await;
        // Another shot after it: nobody looks again.
        renders(&film, "Boat").await;
        assert_eq!(files(&film.sent(6).await), both);
        film.makes(6).await;
        film.is_over().await;

        // Another Quay, whose end shows nobody: the notes alone are there, and the shot is made.
        let second = root.path().join("second.mp4");
        filmed(&second, "testsrc=", 5);
        film.asks(Method::PATCH, "assets/Quay", json!({"fields": {"prompt": "A quay at noon."}})).await;
        renders(&film, "Quay").await;
        film.makes_a(7, &second).await;
        film.is_over().await;
        renders(&film, "Pier").await;
        assert_eq!(film.sent(8).await["video"], json!(folder::hash(&second).unwrap()));
        film.searched(8, Ok(None)).await;
        film.searched(9, Ok(None)).await;
        assert!(files(&film.sent(10).await).is_empty() && told(&film, "Pier").is_some());
        film.makes(10).await;
        film.is_over().await;
        // Who looks at Pier is told how Quay showed the things: seen worse here, they don't change.
        film.asks(Method::POST, "assets", json!({"name": "Moor", "exact": true, "kind": "video", "tool": "minimax-h3/generate", "fields": {"prompt": "<after:Pier> A moor."}})).await;
        renders(&film, "Moor").await;
        film.searched(11, Ok(None)).await;
        let asked = film.sent(12).await;
        assert!(asked["also"].as_str().is_some_and(|also| also.contains("there; add only what this shot changed on it: a copper lantern with a dented lid, on the ground. The words") && also.chars().count() <= 4096), "{asked}");
        film.searched(12, Ok(None)).await;
        film.makes(13).await;
        film.is_over().await;
        film.api.down().await.unwrap();
    });
}

/// Nothing in the new film shows it: the assistant is told so, and what mentions it isn't made with the nearest thing, but refused.
#[test]
fn nothing_is_an_answer() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        quay(&film).await;
        finds(&film, json!({"name": "Quay", "query": "the robot", "keep": "robot"}), 2, &still_at(root.path())).await;
        let second = root.path().join("second.mp4");
        filmed(&second, "testsrc=", 5);
        film.asks(Method::PATCH, "assets/Quay", json!({"fields": {"prompt": "A quay at noon."}})).await;
        renders(&film, "Quay").await;
        film.makes_a(3, &second).await;
        film.is_over().await;
        let find = film.asks(Method::POST, "functions/find", json!({"arguments": {"name": "Quay", "query": "the robot", "keep": "robot"}}));
        let said = tokio::join!(find, film.searched(4, Ok(None))).0;
        assert!(said["output"].as_str().unwrap().contains("Nothing in Quay take 2 shows that. It isn't there."), "{said}");

        film.asks(Method::POST, "assets", json!({"name": "Pier", "exact": true, "kind": "video", "tool": "minimax-h3/generate", "fields": {"prompt": "<Quay.robot> walks along a pier."}})).await;
        renders(&film, "Pier").await;
        film.searched(5, Ok(None)).await;
        film.is_over().await;
        let ended = json!(film.project.jobs.board()).to_string();
        assert!(ended.contains("nothing in take 2 of Quay shows") && ended.contains("Take <Quay.robot> out of Pier"), "{ended}");
        assert_eq!(film.runs().await, 5, "Pier was made all the same");
        film.api.down().await.unwrap();
    });
}

/// What a search found and nobody named goes with the next search, and as Cozy starts again. What was kept goes with its take, once that's
/// deleted for good, also what another took the place of, and so do the words it was found by.
#[test]
fn what_was_found_goes_with_its_take() {
    if without_ffmpeg() { return }
    let root = tempfile::tempdir().unwrap();
    let (still, better, other) = (still_at(root.path()), other_at(root.path(), "green"), other_at(root.path(), "blue"));
    let (at, first, second, third) = (root.path().to_owned(), still.clone(), better.clone(), other.clone());
    deep(async move {
        let film = Film::of(&at).await;
        quay(&film).await;
        finds(&film, json!({"name": "Quay", "query": "the lamp"}), 2, &third).await;
        assert!(has(&film, &third), "it was just shown");
        finds(&film, json!({"name": "Quay", "query": "the robot", "keep": "robot"}), 3, &first).await;
        assert!(!has(&film, &third) && has(&film, &first), "the next search is over");
        assert!(!owed(&film), "nothing was deleted");
        finds(&film, json!({"name": "Quay", "query": LOOKS, "keep": "robot"}), 4, &second).await;
        finds(&film, json!({"name": "Quay", "query": "the lamp"}), 5, &third).await;
        assert!([&first, &second, &third].into_iter().all(|picture| has(&film, picture)), "a person's Undo can take each back");
        super::chat_fit_tests::exits(&film.api).await;
    });
    let at = root.path().to_owned();
    deep(async move {
        let film = again(&at).await;
        assert!(!has(&film, &other) && has(&film, &still) && has(&film, &better) && !owed(&film), "nobody waits for it any more");
        let said = || film.project.folder.ops().unwrap().iter().any(|row| format!("{row:?}").contains(LOOKS));
        assert!(said());
        film.asks(Method::DELETE, "assets/Quay/versions/1", json!({})).await;
        let gone = film.asks(Method::GET, "deleted", json!({})).await["items"][0]["id"].as_str().unwrap().to_owned();
        film.asks(Method::DELETE, &format!("deleted/{gone}"), json!({})).await;
        purge::purge(&film.project.folder, super::now_ms()).unwrap();
        assert!(!has(&film, &still) && !has(&film, &better) && !said());
        film.api.down().await.unwrap();
    });
}

/// So it does with its box, once nobody can bring that back, also what the last search shows, and though a chat saw it all: the chat hears that it's gone.
#[test]
fn what_was_kept_goes_with_its_box() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        let folder = &film.project.folder;
        let (first, second, shown) = (still_at(root.path()), other_at(root.path(), "green"), other_at(root.path(), "blue"));
        let all = [&first, &second, &shown];
        quay(&film).await;
        for (run, name, picture) in [(2, "robot", &first), (3, "robot", &second), (4, "lamp", &shown)] {
            finds(&film, json!({"name": "Quay", "query": name, "keep": name}), run, picture).await;
        }
        a_chat_saw(&film, &all).await;
        film.asks(Method::DELETE, "assets/Quay", json!({})).await;
        let ends = |now: i64| {
            purge::purge(folder, now).unwrap();
            let lock = folder.lock().unwrap();
            (all.map(|picture| has(&film, picture)), folder.gone(&lock, lock.asset("chat").unwrap().seen()).unwrap().len())
        };
        assert_eq!(ends(super::now_ms()), ([true; 3], 0), "Undo can bring it back");
        assert_eq!(ends(super::now_ms() + purge::window_ms() + 1), ([false; 3], 3));
        film.api.down().await.unwrap();
    });
}

/// What the assistant was shown of a film and nobody kept stays with the chat while the film is there, and goes with it, also what the last search
/// found. It stays while another box has the same film, and if it's kept in a box of its own or with another take.
#[test]
fn a_moment_that_a_chat_was_shown_goes_with_its_film() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        let folder = &film.project.folder;
        let (robot, lamp, last, wooden) = (other_at(root.path(), "green"), other_at(root.path(), "blue"), other_at(root.path(), "red"), other_at(root.path(), "white"));
        let all = [&robot, &wooden, &lamp, &last];
        quay(&film).await;
        film.asks(Method::POST, "assets", json!({"name": "chat", "exact": true, "kind": "text", "tool": super::chat_tests::TOOL, "fields": {}})).await;
        for (n, query, picture) in [(1, "the robot", &robot), (2, "the lamp", &lamp), (3, "the crate", &wooden), (4, "the crane", &last)] {
            a_chat_finds(&film, n, query, u64::from(n) + 1, picture).await;
        }
        // The robot in a box of its own, the crate kept with a take of another film, and Quay's film in a second box.
        let another = root.path().join("another.mp4");
        filmed(&another, "testsrc=", 5);
        let another = folder.keep(&another).unwrap();
        for (name, kind) in [("Robot", "image"), ("Dock", "video"), ("Pier", "video")] { film.asks(Method::POST, "assets", json!({"name": name, "exact": true, "kind": kind})).await; }
        folder.update_lock(|lock| {
            let take = |kind: &str, file: String| folder::Version { number: 1, files: [(kind.to_owned(), file)].into(), ..Default::default() };
            lock.asset_mut("Robot", "image").list(take("image", folder::hash(&robot).unwrap()));
            let said = serde_json::from_value(json!({"query": "the crate", "picture": folder::hash(&wooden).unwrap()})).unwrap();
            lock.asset_mut("Dock", "video").list(folder::Version { metadata: [("crate".to_owned(), said)].into(), ..take("video", another) });
            lock.asset_mut("Pier", "video").list(take("video", folder::hash(&film.clip).unwrap()));
        }).unwrap();
        let ends = |now: i64| {
            purge::purge(folder, now).unwrap();
            let lock = folder.lock().unwrap();
            let gone = folder.gone(&lock, lock.asset("chat").unwrap().seen()).unwrap();
            (all.map(|picture| has(&film, picture)), all.map(|picture| gone.contains(&folder::hash(picture).unwrap())))
        };
        let over = super::now_ms() + purge::window_ms() + 1;
        assert_eq!(ends(over), ([true; 4], [false; 4]), "the film is there");
        film.asks(Method::DELETE, "assets/Quay", json!({})).await;
        assert_eq!(ends(super::now_ms() + purge::window_ms() + 1), ([true; 4], [false; 4]), "Pier has the same film");
        film.asks(Method::DELETE, "assets/Pier", json!({})).await;
        assert_eq!(ends(super::now_ms()), ([true; 4], [false; 4]), "Undo can bring it back");
        assert_eq!(ends(super::now_ms() + purge::window_ms() + 1), ([true, true, false, false], [false, false, true, true]));
        let said = |n: u8| json!(super::chat::view(folder, &folder.lock().unwrap(), "chat", &super::chat_tests::id_of(n), &[], None).unwrap().messages).to_string();
        assert!(said(2).contains("The picture was deleted.") && !said(2).contains(&folder::hash(&lamp).unwrap()), "{}", said(2));
        assert!(said(1).contains(&folder::hash(&robot).unwrap()) && !said(1).contains("was deleted"), "{}", said(1));
        let marked = folder.document().unwrap().unwrap().purged_files(&[]).unwrap();
        assert!(marked.contains(&folder::hash(&film.clip).unwrap()) && [&robot, &wooden].into_iter().all(|picture| !marked.contains(&folder::hash(picture).unwrap())), "{marked:?}");
        film.api.down().await.unwrap();
    });
}

/// A film is deleted for good while the assistant looks through it: it's told so, and is shown nothing that would stay.
#[test]
fn a_film_deleted_for_good_while_its_looked_through_shows_nothing() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        let lamp = other_at(root.path(), "blue");
        quay(&film).await;
        film.asks(Method::POST, "assets", json!({"name": "chat", "exact": true, "kind": "text", "tool": super::chat_tests::TOOL, "fields": {}})).await;
        a_chat_looks(&film, 1, "the lamp");
        film.accepted(2).await;
        film.asks(Method::DELETE, "assets/Quay", json!({})).await;
        purge::purge(&film.project.folder, super::now_ms() + purge::window_ms() + 1).unwrap();
        assert!(!has(&film, &film.clip), "nothing else has it");
        film.searched(2, Ok(Some(&lamp))).await;
        let did = a_chat_hears(&film, 1).await;
        assert!(did.failed && did.file.is_none() && did.output.contains("was deleted for good"), "{did:?}");
        film.asks(Method::POST, "cancel", json!({"names": ["chat"]})).await;
        film.is_over().await;
        assert!(!has(&film, &lamp));
        film.api.down().await.unwrap();
    });
}

/// A question on its way holds a moment: its film waits for that, and then both go.
#[test]
fn a_film_waits_for_a_question_that_holds_its_moment() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        let (folder, lamp) = (&film.project.folder, other_at(root.path(), "blue"));
        quay(&film).await;
        film.asks(Method::POST, "assets", json!({"name": "chat", "exact": true, "kind": "text", "tool": super::chat_tests::TOOL, "fields": {}})).await;
        a_chat_finds(&film, 1, "the lamp", 2, &lamp).await;
        let asked = folder.written().unwrap();
        let chat = asked.get("chat").unwrap().id.clone();
        let (digest, snapshot) = asked.snapshot();
        let mut question = super::chat_tests::turn(2, 2, Some(1), "And at noon?");
        question.turn.as_mut().unwrap().prompt["references"] = json!([{"key": "lamp", "type": "image", "file": folder::hash(&lamp).unwrap()}]);
        let take = folder::Take { key: question.id.clone(), asset: "chat".into(), number: 2, ..Default::default() };
        folder.act(|| {
            folder.keep_snapshot(&digest, &snapshot)?;
            folder.update_walk(|walk| {
                walk.walk.asks.push(folder::Ask { id: "waits".into(), digest: digest.clone(), takes: vec![take.clone()].into(), ..Default::default() });
                walk.pending.insert(question.id.clone(), folder::Pending {
                    kind: "text".into(), job: String::new(), ask: "waits".into(), asset: "chat".into(), version: question.clone(), run: 99, take: None, words: Some("text".into()),
                    target: folder::Target::default(), stopped: false, box_id: chat.clone(),
                });
            })
        }).unwrap();
        super::assets::deleted(&film.api, &film.project, &film.project.id, "Quay").map_err(|refused| refused.0).unwrap();
        let late = super::now_ms() + purge::window_ms() + 1;
        purge::purge(folder, late).unwrap();
        assert!(has(&film, &film.clip) && has(&film, &lamp));
        folder.update_walk(|walk| { walk.pending.clear(); walk.walk.asks.clear(); }).unwrap();
        purge::purge(folder, late).unwrap();
        assert!(!has(&film, &film.clip) && !has(&film, &lamp));
        film.api.down().await.unwrap();
    });
}

/// Cozy is closed after a box was deleted, and starts again once its time is over: the purge comes before the project is opened. So it goes too if a
/// person had taken the keeping back.
#[test]
fn what_was_kept_goes_while_its_project_is_closed() {
    if without_ffmpeg() { return }
    [false, true].into_iter().for_each(goes_while_closed);
}

fn goes_while_closed(taken_back: bool) {
    let root = tempfile::tempdir().unwrap();
    let lamp = other_at(root.path(), "blue");
    let (at, shown) = (root.path().to_owned(), lamp.clone());
    deep(async move {
        let film = Film::of(&at).await;
        quay(&film).await;
        finds(&film, json!({"name": "Quay", "query": "the lamp", "keep": "lamp"}), 2, &shown).await;
        if taken_back { film.asks(Method::POST, "history/undo", json!({})).await; }
        assert_eq!(film.project.folder.lock().unwrap().asset("Quay").unwrap().versions[0].picture("lamp").is_none(), taken_back);
        a_chat_saw(&film, &[&shown]).await;
        film.asks(Method::DELETE, "assets/Quay", json!({})).await;
        super::chat_fit_tests::exits(&film.api).await;
    });
    let at = root.path().to_owned();
    deep(async move {
        let closed = folder::Folder::at(&at.join("project"));
        assert!(lies_in(&closed, &lamp));
        purge::purge(&closed, super::now_ms() + purge::window_ms() + 1).unwrap();
        assert!(!lies_in(&closed, &lamp));
        drop(closed);
        let film = again(&at).await;
        let lock = film.project.folder.lock().unwrap();
        assert!(!has(&film, &lamp) && film.project.folder.gone(&lock, lock.asset("chat").unwrap().seen()).unwrap().contains(&folder::hash(&lamp).unwrap()));
        film.api.down().await.unwrap();
    });
}

/// It goes with its box though another has the same film, but for a picture that's kept with that one's take too.
#[test]
fn what_was_kept_goes_though_its_film_stays() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        let (folder, lamp, robot) = (&film.project.folder, other_at(root.path(), "blue"), other_at(root.path(), "green"));
        quay(&film).await;
        film.asks(Method::POST, "assets", json!({"name": "Pier", "exact": true, "kind": "video"})).await;
        folder.update_lock(|lock| {
            let same = folder::Version { number: 1, files: lock.asset("Quay").unwrap().versions[0].files.clone(), ..Default::default() };
            lock.asset_mut("Pier", "video").list(same);
        }).unwrap();
        for (run, name) in [(2, "Quay"), (3, "Pier")] { finds(&film, json!({"name": name, "query": "the robot", "keep": "robot"}), run, &robot).await; }
        finds(&film, json!({"name": "Quay", "query": "the lamp", "keep": "lamp"}), 4, &lamp).await;
        a_chat_saw(&film, &[&lamp, &robot]).await;
        film.asks(Method::DELETE, "assets/Quay", json!({})).await;
        purge::purge(folder, super::now_ms() + purge::window_ms() + 1).unwrap();
        assert_eq!([&lamp, &robot, &film.clip].map(|file| has(&film, file)), [false, true, true]);
        film.api.down().await.unwrap();
    });
}

/// Of an encrypted project, neither the picture nor the words it's found by nor what's said of it are outside of it.
#[test]
fn what_is_kept_stays_in_an_encrypted_project() {
    use super::vault::locking_tests::{VAULT_TEST_SERIAL, clocks_off, make_api, open_test_vault};
    if without_ffmpeg() { return }
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let (temp, own) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let root = platform::durable::canonical(temp.path()).unwrap();
        let api = make_api(&root);
        let vault = open_test_vault(&api, &root, "film", "one");
        clocks_off(&vault.root);
        let project = api.projects.open(&api, &vault.root).unwrap();
        let film = Film::within(api, project, own.path()).await;
        let still = still_at(own.path());
        let picture = std::fs::read(&still).unwrap();
        quay(&film).await;
        finds(&film, json!({"name": "Quay", "query": LOOKS, "keep": "robot"}), 2, &still).await;
        let (mut dirs, mut outside, mut inside) = (vec![root.clone()], vec![], [false; 3]);
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|entry| entry.path()) {
                if entry.is_dir() { dirs.push(entry); continue }
                let held = std::fs::read(&entry).unwrap_or_default();
                let has = [&picture[..], LOOKS.as_bytes(), SEEN.as_bytes()].map(|what| held.windows(what.len()).any(|part| part == what));
                if !has.contains(&true) { continue }
                if entry.starts_with(&film.project.folder.dir) { (0..3).for_each(|n| inside[n] |= has[n]) } else { outside.push(entry) }
            }
        }
        assert_eq!((outside, inside), (vec![], [true; 3]));
        film.api.down().await.unwrap();
    });
}
