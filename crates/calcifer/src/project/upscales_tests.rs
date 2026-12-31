//! A take's upscales (cl-1912): what they're to their take, to the box's other takes, to who reads the box, and to another computer.
use std::{collections::BTreeMap, time::Duration};

use axum::extract::{Path, Query, State};
use reqwest::Method;
use serde_json::{Value, json};

use super::{
    Doc, director_loop_tests::snapshot_tree_files, folder::{Asset, FILMS, File, Files, Lock, UpscaleOf, Version}, plain_tests::deep, take_with_tests::{has_a_clip, next, sent},
    timeline_kept_tests::{Film, without_ffmpeg}, vault::locking_tests::{VAULT_TEST_SERIAL, locks, open_test_vault},
};

const ORIGINAL: &str = "take-1";

fn upscale() -> Value {
    json!({"names": ["Movie"], "on": ["rental"], "with": {"tool": "seedvr2/upscale", "fields": {"video": "<self.1>", "seed": 7}, "of": ORIGINAL}})
}

async fn take(film: &Film, number: u64) -> Value {
    let row = film.asks(Method::GET, "assets/Movie", json!({})).await;
    row["asset"]["prefixes"].as_array().unwrap().iter().find(|take| take["number"] == number).unwrap_or_else(|| panic!("no take {number}: {row}")).clone()
}

/// Take 1's upscales as the page has them: size, which of that size, and whether it's picked.
async fn listed(film: &Film) -> Vec<(String, u64, bool)> {
    let take = take(film, 1).await;
    take["upscales"].as_array().into_iter().flatten().map(|one| (one["size"].as_str().unwrap_or_default().to_owned(), one["nth"].as_u64().unwrap(), one["picked"] == true)).collect()
}

async fn id(film: &Film, at: usize) -> String { take(film, 1).await["upscales"][at]["id"].as_str().unwrap().to_owned() }

/// Upscales take 1, and the machine's film is `width` wide. The seed it was sent with.
async fn upscaled(film: &Film, after: u64, width: u32) -> (u64, u64) {
    let made = film.clip.with_file_name(format!("upscaled-{after}.mp4"));
    let source = format!("testsrc2=s={width}x{}:r=24:d=1,hue=h={}", width / 16 * 9, after * 40);
    let ran = std::process::Command::new("ffmpeg").args(["-v", "error", "-f", "lavfi", "-i", &source, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast"]).arg(&made).output().unwrap();
    assert!(ran.status.success(), "{}", String::from_utf8_lossy(&ran.stderr));
    let had = listed(film).await.len();
    film.asks(Method::POST, "runs", upscale()).await;
    let run = next(film, "seedvr2/upscale", after).await;
    assert_eq!(take(film, 1).await["upscaling"][0]["upscale_of"], ORIGINAL, "it's on its way beside its take");
    film.makes_a(run.number, &made).await;
    let there = async { while listed(film).await.len() == had || listed(film).await.iter().any(|(size, ..)| size.is_empty()) { tokio::time::sleep(Duration::from_millis(20)).await } };
    if tokio::time::timeout(Duration::from_secs(60), there).await.is_err() {
        let lock = film.project.folder.lock().unwrap();
        let films: Vec<_> = all_of(film).films.into_iter().map(|made| (made.number, made.upscale_of.clone(), made.main().and_then(|main| lock.files.get(main)).map(|file| (file.width, file.here)))).collect();
        panic!("the one after run {after} doesn't land: {films:?}, listed {:?}, on its way {:?}, {:?}", listed(film).await, lock.pending.len(), film.project.jobs.board().jobs);
    }
    film.is_over().await;
    (run.number, sent(&run)["seed"].as_u64().unwrap())
}

/// The file that box `name` reads of what it mentions first.
fn reads(film: &Film, name: &str) -> String {
    let (doc, lock) = (Doc::load(&film.project.folder).unwrap(), film.project.folder.lock().unwrap());
    super::folder::main_of(&doc.stand(&lock)[doc.find(name).unwrap()].reads[0].files).unwrap().clone()
}

async fn undoes(film: &Film) { film.asks(Method::POST, "history/undo", json!({})).await; }

fn all_of(film: &Film) -> Asset { film.project.folder.lock().unwrap().asset("Movie").unwrap().clone() }

/// Upscaled twice, a take has two more versions of itself, each its own, and the box has no take more. The picked one is what a timeline shows,
/// and nothing else's.
#[test]
fn a_takes_upscales_are_beside_it_and_no_takes() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        has_a_clip(&film);
        for (name, fields) in [("Cut", json!({"tool": "cozy/edit", "timeline": {"tracks": [{"clips": [{"clip": "<Movie>"}]}]}})), ("Other", json!({"tool": "minimax-h3/generate", "prompt": "As in <Movie>."}))] {
            let _ = film.asks(Method::POST, "assets", json!({"name": name, "exact": true, "kind": "video", "tool": fields["tool"], "fields": fields.as_object().unwrap().iter().filter(|(field, _)| *field != "tool").collect::<BTreeMap<_, _>>()})).await;
        }
        let own = reads(&film, "Other");
        let boxes = film.project.folder.written().unwrap().snapshot().1;

        let (one, first) = upscaled(&film, 0, 2560).await;
        let (two, second) = upscaled(&film, one, 2560).await;
        assert!(first != second && ![first, second].contains(&7), "each is a run of its own, whatever seed was said: {first}, {second}");
        let (three, _) = upscaled(&film, two, 1280).await;
        assert_eq!(listed(&film).await, [("2K".into(), 1, false), ("2K".into(), 2, false), ("720p".into(), 1, false)]);
        let row = film.asks(Method::GET, "assets/Movie", json!({})).await;
        assert_eq!((&row["asset"]["versions"], &row["asset"]["last_number"], row["versions"].as_array().unwrap().len()), (&json!(1), &json!(1), 1), "{row}");
        assert_eq!((film.versions(), &row["asset"]["failure"]), (vec![(1, false)], &Value::Null));
        assert_eq!(film.project.folder.written().unwrap().snapshot().1, boxes, "its box says what it said");
        assert_eq!([reads(&film, "Cut"), reads(&film, "Other")], [own.clone(), own.clone()], "with none picked it's the take's own");

        let picked = id(&film, 1).await;
        film.asks(Method::POST, "assets/Movie/versions/1/upscale", json!({"id": picked})).await;
        assert_eq!(listed(&film).await.iter().map(|one| one.2).collect::<Vec<_>>(), [false, true, false]);
        let larger = all_of(&film).upscale(&picked).unwrap().main().unwrap().clone();
        assert_eq!([reads(&film, "Cut"), reads(&film, "Other")], [larger.clone(), own.clone()]);
        undoes(&film).await;
        assert_eq!((listed(&film).await[1].2, reads(&film, "Cut")), (false, own.clone()), "Undo");
        film.asks(Method::POST, "assets/Movie/versions/1/upscale", json!({"id": picked})).await;

        let as_a_film = reqwest::Client::new().post(format!("{}/assets/Movie/films/{picked}", film.at)).send().await.unwrap();
        assert_eq!(as_a_film.status(), 404, "it's no shot's film");

        // Deleted, the original stands for the take again, and its number is never another's.
        film.asks(Method::DELETE, &format!("assets/Movie/upscales/{picked}"), json!({})).await;
        assert_eq!((listed(&film).await.len(), reads(&film, "Cut")), (2, own.clone()));
        let (four, _) = upscaled(&film, three, 2560).await;
        assert_eq!(listed(&film).await, [("2K".into(), 1, false), ("720p".into(), 1, false), ("2K".into(), 3, false)]);
        film.asks(Method::POST, &format!("assets/Movie/upscales/{picked}"), json!({})).await;
        assert_eq!((listed(&film).await[1].clone(), reads(&film, "Cut")), (("2K".into(), 2, true), larger.clone()), "brought back");

        // They go with their take, and come back with it. Meanwhile only the take is among what's deleted, and a copy of the box has neither.
        film.asks(Method::DELETE, &format!("assets/Movie/upscales/{}", id(&film, 0).await), json!({})).await;
        let deleted = async || film.asks(Method::GET, "deleted", json!({})).await["items"].as_array().unwrap().iter().map(|item| (item["noun"].as_str().unwrap().to_owned(), item["take"].as_u64().unwrap())).collect::<Vec<_>>();
        assert_eq!(deleted().await, [("2K upscale".to_owned(), 1)], "called as it was");
        film.asks(Method::DELETE, "assets/Movie/versions/1", json!({})).await;
        assert_eq!(deleted().await, [("take".to_owned(), 1)]);
        let copied = film.asks(Method::POST, "copies", json!({"boxes": [{"from": "Movie"}]})).await["made"][0]["name"].as_str().unwrap().to_owned();
        assert_eq!(film.project.folder.lock().unwrap().asset(&copied).map_or(0, |held| held.on_record().count()), 0);
        undoes(&film).await;
        let row = film.asks(Method::GET, "assets/Movie", json!({})).await;
        assert!(row["asset"]["prefixes"].as_array().is_none_or(Vec::is_empty) && film.versions().is_empty(), "{row}");
        undoes(&film).await;
        undoes(&film).await;
        assert_eq!((listed(&film).await.len(), reads(&film, "Cut")), (4, larger));

        // One that fails is no failed take, and the box has nothing to say of it.
        film.asks(Method::POST, "runs", upscale()).await;
        let lost = next(&film, "seedvr2/upscale", four).await;
        film.loses(lost.number).await;
        film.is_over().await;
        let row = film.asks(Method::GET, "assets/Movie", json!({})).await;
        assert_eq!((film.versions(), &row["asset"]["failure"], listed(&film).await.len()), (vec![(1, false)], &Value::Null, 4), "{row}");
        let failed = async || film.asks(Method::GET, "assets/Movie", json!({})).await["asset"]["prefixes"][0]["upscale_failed"].clone();
        let why = failed().await;
        assert!(why["id"].as_str().is_some_and(|id| !id.is_empty()) && why["error"]["message"].as_str().is_some_and(|said| !said.is_empty()) && why["run"].is_u64(), "its take says why: {why}");

        for (of, code) in [(picked.as_str(), "upscale_of_upscale"), ("take-9", "take_unknown")] {
            let mut asked = upscale();
            asked["with"]["of"] = json!(of);
            let refused = super::render(&film.api, &film.project.id, serde_json::from_value(asked).unwrap()).await.map_err(|refused| refused.0).unwrap_err();
            assert_eq!(refused.code, code, "{refused:?}");
        }
        assert_eq!(failed().await, why, "a refused ask changes nothing");
        super::take_with_tests::retried(&film, &lost).await;
        assert_eq!(failed().await, Value::Null, "asked again");
        let again = next(&film, "seedvr2/upscale", lost.number).await;
        assert_eq!(take(&film, 1).await["upscaling"][0]["upscale_of"], ORIGINAL, "of the same take");
        assert_ne!(sent(&again)["seed"], sent(&lost)["seed"], "a run of its own");
        film.loses(again.number).await;
        film.is_over().await;
        assert_ne!(failed().await["id"], why["id"]);
        film.api.down().await.unwrap();
    });
}

/// In an encrypted project an upscale is in the project and nowhere else, open or locked.
#[test]
fn an_encrypted_projects_upscale_is_nowhere_else() {
    if without_ffmpeg() { return }
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let root = tempfile::tempdir().unwrap();
        let api = super::migrate_tests::build_test_api(root.path());
        let vault = open_test_vault(&api, root.path(), "harbour", "a strong vault passphrase");
        let film = Film::within(api.clone(), api.projects.open(&api, &vault.root).unwrap(), root.path()).await;
        has_a_clip(&film);
        upscaled(&film, 0, 2560).await;
        let made = film.clip.with_file_name("upscaled-0.mp4");
        let bytes = std::fs::read(&made).unwrap();
        std::fs::remove_file(&made).unwrap();
        // A stretch from the middle of its picture, so that a copy in any file shows.
        let part = &bytes[bytes.len() / 2..][..64];
        let view = film.project.folder.dir.clone();
        let holding = |except: &[&std::path::Path]| -> Vec<_> {
            snapshot_tree_files(root.path()).into_iter().filter(|file| !except.iter().any(|at| file.starts_with(at)))
                .filter(|file| std::fs::read(file).unwrap_or_default().windows(part.len()).any(|at| at == part)).collect()
        };
        assert!(holding(&[]).iter().any(|file| file.starts_with(&view)), "the search is blind: the open project holds it");
        assert_eq!(holding(&[&view]), Vec::<std::path::PathBuf>::new(), "while it's open");
        let Film { project, .. } = film;
        drop(project);
        locks(&api, &vault);
        assert_eq!(holding(&[&view, &vault.root.join("project.vault.data")]), Vec::<std::path::PathBuf>::new(), "locked");
        api.down().await.unwrap();
    });
}

fn row(id: &str, of: Option<(&str, u32)>, at: i64) -> Version {
    let upscale_of = of.map(|(take, nth)| UpscaleOf { take: take.into(), size: if nth > 0 { "2K".into() } else { String::new() }, nth });
    Version { id: id.into(), number: 1, created_at_ms: Some(at), files: Files::from([("video".into(), id.into())]), upscale_of, ..Version::default() }
}

fn lock(films: Vec<Version>) -> Lock {
    let mut lock = Lock::default();
    for id in ["a", "b", "c", "d"] { lock.files.insert(id.into(), File { width: 3840, height: 2160, ..File::default() }); }
    let films = films.into_iter().zip(1..).map(|(film, n)| Version { number: FILMS + n, ..film }).collect();
    lock.assets.insert("movie".into(), Asset { name: "Movie".into(), versions: vec![row("t", None, 0)], films, ..Asset::default() });
    lock
}

fn names(lock: &Lock) -> Vec<(String, String, u32)> {
    let held = lock.asset("Movie").unwrap();
    held.upscales(&held.versions[0], &lock.files).into_iter().map(|(upscale, of)| (upscale.id.clone(), of.size, of.nth)).collect()
}

/// Two computers that each made the first of a size agree on which is the second, before either has written it down and after.
#[test]
fn two_computers_first_of_a_size_are_first_and_second_on_both() {
    let films = [row("b", Some(("t", 1)), 20), row("a", Some(("t", 1)), 10)];
    let expected = [("a".to_owned(), "2K".to_owned(), 1), ("b".to_owned(), "2K".to_owned(), 2)];
    for films in [films.to_vec(), films.iter().rev().cloned().collect()] {
        let mut lock = lock(films);
        assert_eq!(names(&lock), expected);
        lock.settle_upscales();
        assert_eq!(names(&lock), expected);
    }
}

/// A box whose only take is deleted while that is upscaled has nothing on its way that another could wait for: what names it says so, and is refused
/// before anything is queued (cl-1919).
#[test]
fn an_upscale_on_its_way_is_no_take_to_wait_for() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        has_a_clip(&film);
        film.asks(Method::POST, "assets", json!({"name": "Other", "exact": true, "kind": "video", "tool": "minimax-h3/generate", "fields": {"prompt": "As in <Movie>."}})).await;
        let says = async || {
            let read = super::state(State(film.api.clone()), Path(film.project.id.clone()), Query(super::Read { assets: true })).await.unwrap().0;
            serde_json::to_value(read).unwrap()["assets"].as_array().unwrap().iter().find(|row| row["name"] == "Other").unwrap()["runs"]["refused"].as_str().map(str::to_owned)
        };
        film.asks(Method::POST, "runs", upscale()).await;
        next(&film, "seedvr2/upscale", 0).await;
        assert_eq!(says().await, None);

        film.asks(Method::DELETE, "assets/Movie/versions/1", json!({})).await;
        let on_its_way = || super::takes_now(&film.project, &film.project.folder.walk_now().unwrap());
        assert!(on_its_way()["movie"][0].upscale_of.is_some(), "the upscale goes on");
        let said = says().await.expect("Other can't be rendered");
        assert!(said.starts_with("Movie has no video yet."), "{said}");
        let render = reqwest::Client::new().post(format!("{}/runs", film.at)).json(&json!({"names": ["Other"], "on": ["rental"], "rewriter": "off"})).send().await.unwrap();
        let (status, words) = (render.status(), render.text().await.unwrap());
        assert!(status.is_client_error() && words.contains("Movie has no video yet."), "{status} {words}");
        assert!(!on_its_way().contains_key("other"), "nothing is queued");
        film.api.down().await.unwrap();
    });
}

/// The highest of a size deleted for good takes its number with it, and a take deleted for good takes its upscales and their files.
#[test]
fn a_number_is_given_once_and_nothing_outlives_its_take() {
    let mut lock = lock(vec![row("a", Some(("t", 0)), 10), row("b", Some(("t", 0)), 20)]);
    lock.settle_upscales();
    assert_eq!(names(&lock).iter().map(|one| (one.1.as_str(), one.2)).collect::<Vec<_>>(), [("4K", 1), ("4K", 2)]);
    let held = lock.asset_mut("Movie", "video");
    held.discard(FILMS + 2);
    held.clear_discarded(None);
    held.list(Version { number: FILMS + 3, ..row("c", Some(("t", 0)), 30) });
    lock.settle_upscales();
    assert_eq!(names(&lock).iter().map(|one| one.2).collect::<Vec<_>>(), [1, 3]);

    let mut ended = lock.clone();
    ended.asset_mut("Movie", "video").discard(1);
    ended.end_take("Movie", 1, 5);
    let mut reclaimed = lock.clone();
    let held = reclaimed.asset_mut("Movie", "video");
    held.discard(1);
    held.clear_discarded(None);
    for (lock, all) in [(&mut ended, &["t", "a", "c"][..]), (&mut reclaimed, &["a", "c"][..])] {
        lock.settle_upscales();
        assert_eq!(lock.asset("Movie").unwrap().on_record().count(), 0);
        let gone = |lock: &Lock| lock.assets.values().filter(|held| held.deleted_ms.is_some()).flat_map(|held| held.on_record().map(|version| version.id.clone())).collect::<Vec<_>>();
        let (first, rows) = (gone(lock), lock.assets.len());
        assert_eq!(first.iter().map(String::as_str).collect::<std::collections::BTreeSet<_>>(), all.iter().copied().collect(), "the purge takes their files");
        lock.settle_upscales();
        assert_eq!((gone(lock), lock.assets.len()), (first, rows), "once");
    }

    // A take that this Cozy can't read is there all the same.
    let held = lock.asset_mut("Movie", "video");
    let take = held.versions.remove(0);
    held.unread.push(super::folder::Unread { id: take.id, number: 1, ..Default::default() });
    lock.settle_upscales();
    assert_eq!(lock.asset("Movie").unwrap().films.len(), 2);
}

/// A copy of a box has its take's upscales, each of the copy's own take, and the same one picked.
#[test]
fn a_copy_picks_its_own_upscale() {
    let mut take = row("t", None, 0);
    take.metadata.insert(super::folder::UPSCALE.into(), super::folder::picking("a"));
    let mut upscale = row("a", Some(("t", 1)), 10);
    let ids = BTreeMap::from([("t".to_owned(), "t2".to_owned()), ("a".to_owned(), "a2".to_owned())]);
    take.beside_as(&ids);
    upscale.beside_as(&ids);
    assert_eq!((take.picks(), upscale.upscale_of.unwrap().take.as_str()), (Some("a2"), "t2"));
}
