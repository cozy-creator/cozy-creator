//! Boxes two computers gave one name before they synced (cl-1477): whichever computer merges, what names a box goes on meaning the one it was
//! for, be it a mention, a take on its way or in the queue, a take's saved settings, or an undo.
use super::*;
use crate::project::{Project, RunStatus, Walk, audit_tests::sample_run, chat_work::Work, functions::{self, At, By, Came, Known}, plain_tests::{deep, rental}, folder::{Ask, Pending, Take, Target, Version}, written::Boxed};
use serde_json::{Value, json};

/// Whose box it is, by its id's first digit: that of the lowest id keeps the name.
pub(super) const A: char = '0';
pub(super) const B: char = '7';
const C: char = 'f';

fn id_of(whose: char, n: u8) -> String {
    format!("project-{whose}{}", &format!("{n:02x}").repeat(16)[1..])
}

pub(super) fn put_box(dir: &FsPath, id: String, name: &str, prompt: &str) {
    let fields = vec![("kind".to_owned(), json!("image")), ("prompt".to_owned(), json!(prompt))];
    edit(dir, |_, written| written.boxes.push(Boxed { id, name: name.to_owned(), fields, at: None }));
}

pub(super) fn hero(whose: char) -> String {
    id_of(whose, 1)
}

fn shot(whose: char) -> String {
    id_of(whose, 2)
}

/// `whose` computer's own `hero`, and a shot that mentions it.
fn add_hero(dir: &FsPath, whose: char) {
    put_box(dir, hero(whose), "hero", "a hero");
    put_box(dir, shot(whose), &format!("shot_{whose}"), &format!("{whose} <hero>"));
}

fn say(dir: &FsPath, name: &str, prompt: &str) {
    edit(dir, |_, written| drop(written.set(name, &serde_json::Map::from_iter([("prompt".to_owned(), json!(prompt))])).unwrap()));
}

fn rename(dir: &FsPath, from: &str, to: &str) {
    edit(dir, |lock, written| {
        written.renamed(from, to).unwrap();
        crate::project::renamed(lock, from, to);
    });
}

/// The project in `dir`, which its own reader opens.
pub(super) fn opened(dir: &FsPath) -> db::Stored {
    read_boxes(dir);
    let at = dir.join(db::DB);
    db::load(&db::open(&at).unwrap(), &at).unwrap()
}

fn boxed(dir: &FsPath, id: &str) -> (String, String) {
    let stored = opened(dir);
    let held = stored.written.boxes.iter().find(|held| held.id == id).unwrap_or_else(|| panic!("{id} is gone"));
    (held.name.clone(), held.get("prompt").and_then(|prompt| prompt.as_str()).unwrap_or_default().to_owned())
}

fn told(synced: &api::calcifer::project::VaultSyncResult) -> Vec<String> {
    synced.renamed.iter().map(|held| format!("{} {} is {}", if held.ours { "our" } else { "their" }, held.from, held.to)).collect()
}

/// All of them reach `step` before any goes on: at `Listed` none sees what the others send, at `Merge` each merges what the others also do.
pub(super) async fn at_once(f: &Fixture, dirs: &[&PathBuf], step: Step) {
    let holds: Vec<_> = dirs.iter().map(|dir| pause(dir, step)).collect();
    tokio::join!(futures_util::future::join_all(dirs.iter().map(|dir| f.sync(dir))), async {
        for hold in &holds {
            hold.arrived.notified().await;
        }
        holds.iter().for_each(|hold| hold.resume.notify_one());
    });
}

/// Synced until every copy has it all: they hold one document, and nothing more is sent.
pub(super) async fn settled(f: &Fixture, dirs: &[&PathBuf]) {
    for _ in 0..3 {
        for dir in dirs {
            f.sync(dir).await;
        }
    }
    let heads = |dir: &FsPath| {
        let mut heads = db::read_sync_snapshot(&dir.join(db::DB)).unwrap().doc.heads();
        heads.sort();
        heads
    };
    for dir in dirs {
        let still = f.sync(dir).await;
        assert_eq!((still.pushed_deltas, still.pulled_deltas), (0, 0), "{}", dir.display());
        assert_eq!(heads(dir), heads(dirs[0]), "{}", dir.display());
    }
}

/// The project as Cozy has it open, so that its walk is there to merge beside.
fn open(f: &Fixture, dir: &FsPath) -> (Arc<crate::api::Api>, Arc<Project>, PathBuf) {
    let root = f.home.path().join("open");
    fs::create_dir(&root).unwrap();
    let api = crate::project::migrate_tests::build_test_api(&root);
    let (project, dir) = open_with(&api, dir);
    (api, project, dir)
}

pub(super) fn open_with(api: &Arc<crate::api::Api>, dir: &FsPath) -> (Arc<Project>, PathBuf) {
    // The fixture's public code isn't one a project opens with: opening makes a real one.
    db::open(&dir.join(db::DB)).unwrap().execute("DELETE FROM meta WHERE key = 'code'", []).unwrap();
    let dir = platform::durable::canonical(dir).unwrap();
    (api.projects.open(api, &dir).unwrap(), dir)
}

impl Fixture {
    /// `sync`, of a project Cozy has open.
    pub(super) async fn sync_open(&self, dir: &FsPath, project: &Arc<Project>) -> Result<api::calcifer::project::VaultSyncResult, api::error::Error> {
        let keybag = self.created.keybag.to_bytes().unwrap();
        super::super::super::sync_project_dir_with_gate(super::super::super::Project::Plain(&keybag, Some(project)), dir, self.keys(), "nas", &self.client).await
    }
}

fn take(key: &str, name: &str) -> Take {
    let pickup = api::calcifer::project::Pickup { take: format!("<{name}.1>"), out_frame: 8 };
    Take { key: key.to_owned(), asset: name.to_owned(), approve: true, pickup: Some(pickup), ..Take::default() }
}

/// Take `key` of `hero` asked, and the walk that is to make it going.
fn queue(project: &Project, key: &str) {
    let (digest, snapshot) = project.folder.written().unwrap().snapshot();
    let ask = Ask { id: id_of('d', 1), digest: digest.clone(), takes: vec![take(key, "hero")].into(), ..Default::default() };
    project.folder.act(|| {
        project.folder.keep_snapshot(&digest, &snapshot)?;
        project.folder.update_walk(|walk| walk.walk.asks.push(ask.clone()))
    }).unwrap();
    project.join(&project.folder.lock().unwrap());
    *project.walking.lock().unwrap() = true;
}

/// Its run is going: what it makes lands as take `key` of `name`.
fn send(project: &Project, key: &str, name: &str) {
    let version = Version { id: key.to_owned(), number: 1, inputs: "inputs".into(), fields: Some(serde_json::Map::from_iter([("prompt".to_owned(), json!(format!("<{name}>")))])), ..Default::default() };
    let box_id = project.folder.written().unwrap().get(name).unwrap().id.clone();
    let pending = Pending {
        kind: "image".into(), job: String::new(), ask: String::new(), asset: name.to_owned(), version, run: 42,
        words: Some("text".into()), target: Target::default(), take: Some(Box::new(take(key, name))), stopped: false, box_id,
    };
    project.folder.update_walk(|walk| drop(walk.pending.insert(key.to_owned(), pending))).unwrap();
}

/// Take `key`'s run ends: what of it was listed.
fn land(api: &Arc<crate::api::Api>, project: &Arc<Project>, key: &str) {
    let mut run = sample_run(RunStatus::Completed, None);
    run.result = Some(json!({"text": format!("made by {key}")}));
    Walk::new(api, project).land(key, &run).map(drop).unwrap();
}

/// Each box's takes, by the box's id.
fn takes(dir: &FsPath) -> BTreeMap<String, Vec<String>> {
    opened(dir).lock.assets.values().map(|held| (held.id.clone(), held.versions.iter().map(|take| take.id.clone()).collect())).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_mention_keeps_its_box_whoever_merges() {
    for merge in [
        "a computer without either", "a new clone", "both at once", "one of them and one without, at once", "three at once", "the first of three", "the last of three",
        "two of three that each have another's", "one, as the other goes on writing",
    ] {
        println!("{merge}");
        let f = Fixture::new().await;
        // Both already have a prompt that says it.
        say(&f.a, "one", "look at <hero>");
        f.replicas().await;
        let c = f.home.path().join("C");
        if merge != "a new clone" {
            f.clone_to(&c).await;
        }
        add_hero(&f.a, A);
        add_hero(&f.b, B);
        let three = merge.contains("three");
        if three {
            add_hero(&c, C);
        }
        match merge {
            "a computer without either" | "a new clone" => {
                at_once(&f, &[&f.a, &f.b], Step::Listed).await;
                match merge {
                    "a new clone" => f.clone_to(&c).await,
                    _ => assert_eq!(told(&f.sync(&c).await), ["their hero is hero_2"]),
                }
                f.sync(&c).await;
                assert_eq!(told(&f.sync(&f.b).await), ["our hero is hero_2"]);
                assert!(told(&f.sync(&f.a).await).is_empty());
            }
            "both at once" => {
                at_once(&f, &[&f.a, &f.b], Step::Listed).await;
                at_once(&f, &[&f.a, &f.b], Step::Merge).await;
            }
            "one of them and one without, at once" => {
                at_once(&f, &[&f.a, &f.b], Step::Listed).await;
                say(&c, "one", "look at <hero> again");
                at_once(&f, &[&f.a, &c], Step::Merge).await;
            }
            "three at once" => {
                at_once(&f, &[&f.a, &f.b, &c], Step::Listed).await;
                at_once(&f, &[&f.a, &f.b, &c], Step::Merge).await;
            }
            "the first of three" | "the last of three" => {
                at_once(&f, &[&f.a, &f.b, &c], Step::Listed).await;
                f.sync(if merge.contains("first") { &f.a } else { &c }).await;
            }
            "two of three that each have another's" => {
                f.sync(&f.b).await;
                at_once(&f, &[&f.a, &c], Step::Merge).await;
            }
            _ => {
                at_once(&f, &[&f.a, &f.b], Step::Listed).await;
                assert_eq!(told(&f.sync(&f.a).await), ["their hero is hero_2"]);
                put_box(&f.b, id_of(B, 3), "late", "late <hero>");
                assert_eq!(told(&f.sync(&f.b).await), ["our hero is hero_2"]);
                assert_eq!(boxed(&f.b, &id_of(B, 3)).1, "late <hero_2>");
            }
        }
        settled(&f, &[&f.a, &f.b, &c]).await;
        for (whose, name) in [(A, "hero"), (B, "hero_2"), (C, "hero_3")].into_iter().take(if three { 3 } else { 2 }) {
            assert_eq!(boxed(&c, &hero(whose)).0, name, "{merge}");
            assert_eq!(boxed(&c, &shot(whose)).1, format!("{whose} <{name}>"), "{merge}");
        }
        assert!(read_boxes(&c)["one"].starts_with("look at <hero>"), "{merge}: {}", read_boxes(&c)["one"]);
        // Those that merge the same changes at once write one change: no two values of a name are left for the person to choose from.
        assert!(!["both at once", "three at once"].contains(&merge) || opened(&c).conflicts.is_empty(), "{merge}: {:?}", opened(&c).conflicts);
    }
}

/// A copy that already holds both, from before a merge parted them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_with_both_boxes_parts_them_as_it_syncs() {
    let f = Fixture::new().await;
    f.replicas().await;
    add_hero(&f.a, A);
    add_hero(&f.b, B);
    let held = db::read_sync_snapshot(&f.a.join(db::DB)).unwrap();
    let mut both = held.doc;
    both.merge_incremental(&[db::read_sync_snapshot(&f.b.join(db::DB)).unwrap().doc.doc.save()]).unwrap();
    let c = f.home.path().join("C");
    fs::create_dir_all(c.join(folder::FILES)).unwrap();
    db::create_from_synced(&c.join(db::DB), both, &held.lock, held.project_code.as_deref(), held.project_key.as_deref(), "{}").unwrap();
    f.sync(&f.a).await;
    f.sync(&c).await;
    settled(&f, &[&f.a, &f.b, &c]).await;
    for (whose, name) in [(A, "hero"), (B, "hero_2")] {
        assert_eq!((boxed(&c, &hero(whose)).0, boxed(&c, &shot(whose)).1), (name.to_owned(), format!("{whose} <{name}>")));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_box_renamed_or_deleted_as_another_computer_merges_keeps_its_mentions() {
    for (what, mine, theirs) in [("B renames", "hero", "lead"), ("B deletes", "hero", ""), ("A renames", "lead", "hero_2"), ("A deletes", "", "hero_2")] {
        println!("{what}");
        let f = Fixture::new().await;
        f.replicas().await;
        let c = f.home.path().join("C");
        f.clone_to(&c).await;
        add_hero(&f.a, A);
        add_hero(&f.b, B);
        at_once(&f, &[&f.a, &f.b], Step::Listed).await;
        f.sync(&c).await;
        let dir = if what.starts_with('A') { &f.a } else { &f.b };
        match what.ends_with("renames") {
            true => rename(dir, "hero", "lead"),
            false => edit(dir, |_, written| drop(written.removed("hero").unwrap())),
        }
        settled(&f, &[&f.a, &f.b, &c]).await;
        let names: BTreeSet<String> = read_boxes(&c).into_keys().collect();
        for (whose, name) in [(A, mine), (B, theirs)] {
            let said = boxed(&c, &shot(whose)).1;
            if name.is_empty() {
                // It names no box, as it did where that was deleted, and never the other one.
                let said = said.trim_start_matches(|at| at != '<').trim_matches(['<', '>']);
                assert!(!names.contains(said), "{what}: {said}");
                continue;
            }
            let is = boxed(&c, &hero(whose)).0;
            assert_eq!(said, format!("{whose} <{is}>"), "{what}");
            // Two new names at once, a person's and the merge's: either stands.
            assert!(is == name || (what == "B renames" && is == "hero_2"), "{what}: {is}");
        }
    }
}

/// A name from before names couldn't hold a `.` reads as its `_` form: the one a merge gives is free as the project reads it, and a mention
/// of such a box stays its own.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_name_a_merge_gives_is_free_as_the_project_reads_it() {
    for (older, ours, theirs, is, said, says) in [
        ("hero.2", "hero", "hero", "hero_3", "<hero> by <hero.2>", "<hero_3> by <hero.2>"),
        ("other", "hero_v1", "hero.v1", "hero_v1_2", "<edit:hero.v1>", "<edit:hero_v1_2>"),
    ] {
        let f = Fixture::new().await;
        put_box(&f.a, id_of(B, 9), older, "an old one");
        f.replicas().await;
        put_box(&f.a, hero(A), ours, "a hero");
        put_box(&f.b, hero(B), theirs, "a hero");
        put_box(&f.b, shot(B), "shot_7", said);
        settled(&f, &[&f.a, &f.b]).await;
        for dir in [&f.a, &f.b] {
            assert_eq!([hero(A), hero(B), id_of(B, 9)].map(|id| boxed(dir, &id).0), [ours, is, older]);
            assert_eq!(boxed(dir, &shot(B)).1, says);
        }
    }
}

/// One box back from a delete as another computer gives its name to a new one, and two names given one box at once.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_mention_follows_a_box_brought_back_and_one_renamed_twice() {
    let f = Fixture::new().await;
    put_box(&f.a, hero(A), "hero", "a hero");
    put_box(&f.a, shot(A), "shot_0", "0 <hero>");
    let mut back = None;
    edit(&f.a, |_, written| back = Some(written.removed("hero").unwrap()));
    f.replicas().await;
    edit(&f.a, |_, written| written.restored(back.unwrap()).unwrap());
    add_hero(&f.b, B);
    settled(&f, &[&f.a, &f.b]).await;
    assert_eq!(boxed(&f.b, &hero(A)).0, "hero");
    assert_eq!((boxed(&f.b, &hero(B)).0, boxed(&f.b, &shot(B)).1), ("hero_2".to_owned(), "7 <hero_2>".to_owned()));

    // Two names at once for one box: one stands, and everything that mentions it says that one.
    rename(&f.a, "hero_2", "lead");
    rename(&f.b, "hero_2", "star");
    put_box(&f.b, id_of(B, 3), "late", "late <star>");
    settled(&f, &[&f.a, &f.b]).await;
    let is = boxed(&f.a, &hero(B)).0;
    assert!(["lead", "star"].contains(&is.as_str()));
    assert_eq!((boxed(&f.a, &shot(B)).1, boxed(&f.a, &id_of(B, 3)).1), (format!("7 <{is}>"), format!("late <{is}>")));
}

/// What a take was made with is what the next one starts from.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_takes_saved_settings_keep_their_box() {
    for merges in ["A", "B"] {
        let f = Fixture::new().await;
        f.replicas().await;
        add_hero(&f.a, A);
        add_hero(&f.b, B);
        for (dir, whose) in [(&f.a, A), (&f.b, B)] {
            edit(dir, |lock, _| {
                lock.asset_mut(&format!("shot_{whose}"), "image").list(Version {
                    id: id_of(whose, 4),
                    number: 1,
                    fields: Some(serde_json::Map::from_iter([("prompt".to_owned(), json!(format!("{whose} <hero>")))])),
                    pickup: Some(api::calcifer::project::Pickup { take: "<hero.1>".into(), out_frame: 8 }),
                    clips: vec![api::calcifer::project::Clip { clip: "<hero.1>".into(), ..Default::default() }],
                    without: vec![folder::Without { piece: "hero".into(), why: "it has no video yet".into(), absent: false }],
                    ..Default::default()
                });
            });
        }
        let (first, second) = if merges == "B" { (&f.a, &f.b) } else { (&f.b, &f.a) };
        f.sync(first).await;
        f.sync(second).await;
        settled(&f, &[&f.a, &f.b]).await;
        for dir in [&f.a, &f.b] {
            let lock = opened(dir).lock;
            for (whose, name) in [(A, "hero"), (B, "hero_2")] {
                let saved = &lock.asset(&format!("shot_{whose}")).unwrap().versions[0];
                assert_eq!(saved.fields.as_ref().unwrap()["prompt"], format!("{whose} <{name}>"));
                assert_eq!(saved.pickup.as_ref().unwrap().take, format!("<{name}.1>"));
                assert_eq!(saved.clips[0].clip, format!("<{name}.1>"));
                assert_eq!(saved.without[0].piece, name);
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_take_on_its_way_lands_in_its_own_box() {
    for merges_first in ["B", "a third computer"] {
        let f = Fixture::new().await;
        f.replicas().await;
        add_hero(&f.a, A);
        add_hero(&f.b, B);
        import_on(&f.a, "hero", b"A take 1");
        let theirs = takes(&f.a)[&hero(A)].clone();
        let (api, project, b) = open(&f, &f.b);
        let (key, late) = (id_of('c', 1), id_of('c', 2));
        send(&project, &key, "hero");
        send(&project, &late, "hero");
        f.sync(&f.a).await;
        if merges_first != "B" {
            at_once(&f, &[&b], Step::Listed).await;
            let c = f.home.path().join("C");
            f.clone_to(&c).await;
            f.sync(&c).await;
        }
        f.sync_open(&b, &project).await.unwrap();
        let pending = project.folder.walk_now().unwrap().pending[&key].clone();
        assert_eq!((pending.asset.as_str(), &pending.version.fields.unwrap()["prompt"]), ("hero_2", &json!("<hero_2>")));
        assert_eq!(*pending.take.unwrap(), take(&key, "hero_2"));
        land(&api, &project, &key);
        // One that read its box's name just before the merge lists nothing in the box that took it.
        let refused = Walk::new(&api, &project).record(Some(&late), "hero", "image", Version { id: late.clone(), ..Default::default() }, "version", true, |_, _, _| {}).unwrap_err();
        assert_eq!(refused.code, crate::project::RENAMED);
        settled(&f, &[&b, &f.a]).await;
        for dir in [&b, &f.a] {
            let stored = opened(dir);
            let held = takes(dir);
            assert_eq!((&held[&hero(A)], &held[&hero(B)]), (&theirs, &vec![key.clone()]), "{merges_first}");
            assert_eq!((stored.written.get("hero").unwrap().get("approved"), stored.written.get("hero_2").unwrap().get("approved").is_some()), (None, true));
        }
    }
}

/// B's take is on its way as A's new names arrive: a rename, one whose old name is a new box's, two boxes that swapped names, and a box
/// deleted whose name is a new one's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_take_on_its_way_follows_a_rename_that_arrives() {
    for what in ["renamed", "renamed, its name reused", "swapped", "deleted, its name reused"] {
        println!("{what}");
        let f = Fixture::new().await;
        let (one, other) = (id_of(A, 5), id_of(A, 6));
        put_box(&f.a, one.clone(), "first", "first");
        put_box(&f.a, other.clone(), "other", "other");
        f.replicas().await;
        let (api, project, b) = open(&f, &f.b);
        let key = id_of('c', 1);
        project.folder.update_lock(|lock| assert_eq!(lock.number("first", "image"), 1)).unwrap();
        send(&project, &key, "first");
        match what {
            "swapped" => {
                rename(&f.a, "first", "aside");
                rename(&f.a, "other", "first");
                rename(&f.a, "aside", "other");
            }
            "deleted, its name reused" => edit(&f.a, |_, written| drop(written.removed("first").unwrap())),
            _ => rename(&f.a, "first", "second"),
        }
        let new = id_of(A, 7);
        if what.ends_with("reused") {
            put_box(&f.a, new.clone(), "first", "a new one");
        }
        f.sync(&f.a).await;
        f.sync_open(&b, &project).await.unwrap();
        // Its number is still its own box's: the next one's is 2.
        let name = project.folder.written().unwrap().boxes.iter().find(|held| held.id == one).map(|held| held.name.clone());
        assert_eq!(name.map(|name| project.folder.lock().unwrap().asset(&name).unwrap().last_number()), (!what.starts_with("deleted")).then_some(1), "{what}");
        land(&api, &project, &key);
        settled(&f, &[&b, &f.a]).await;
        let held = takes(&f.a);
        let landed: Vec<_> = held.iter().filter(|(_, takes)| takes.contains(&key)).map(|(id, _)| id.clone()).collect();
        // A deleted box's row, set aside, has it too, and goes with it.
        assert_eq!(landed, [one.clone()], "{what}");
        assert_eq!(opened(&f.a).lock.assets.values().find(|held| held.id == one).unwrap().deleted_ms.is_some(), what.starts_with("deleted"), "{what}");
        assert!(held.get(&new).is_none_or(Vec::is_empty) && held.get(&other).is_none_or(Vec::is_empty), "{what}");
    }
}

/// B's queue: what it asked goes on by the names the merge gave, in the project and in the walk that's going.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_queued_take_goes_on_with_its_own_box() {
    let f = Fixture::new().await;
    f.replicas().await;
    add_hero(&f.a, A);
    add_hero(&f.b, B);
    let (api, project, b) = open(&f, &f.b);
    let key = id_of('c', 1);
    queue(&project, &key);
    let work = Work { name: "hero".into(), target: Target::default(), waits: None, asked: BTreeMap::new() };
    project.folder.update_walk(|walk| {
        walk.walk.works.insert(key.clone(), work);
        // What couldn't be read of it is kept as the merge saves it.
        walk.unread = vec![json!("unread")];
    }).unwrap();
    f.sync(&f.a).await;
    f.sync_open(&b, &project).await.unwrap();

    let walk = project.folder.walk_now().unwrap();
    assert_eq!(walk.unread, [json!("unread")]);
    let walk = walk.walk;
    assert_eq!(walk.works[&key].name, "hero_2");
    let asked = &walk.asks[0];
    assert_eq!((asked.takes[0].asset.as_str(), asked.takes[0].pickup.as_ref().unwrap().take.as_str()), ("hero_2", "<hero_2.1>"));
    // It reads what it was asked on, which never had A's hero.
    let read = project.folder.asked(asked).unwrap();
    assert_eq!(read.get("shot_7").unwrap().get("prompt"), Some(&json!("7 <hero_2>")));
    assert!(read.get("hero").is_none() && walk.renames.is_empty());
    {
        let walker = project.walker.lock().unwrap();
        assert_eq!(walker.graph.jobs[walker.graph.id(&key).unwrap()].asset, "hero_2");
        assert!(walker.readings[&asked.digest].doc.find("hero_2").is_some());
    }
    // A cut or a frame begun before the merge, listed after it.
    let hash = format!("sha256:{}", write_media(&b, "png", b"cut"));
    let made = Version { id: key.clone(), files: [("image".to_owned(), hash)].into(), ..Default::default() };
    assert_eq!(Walk::new(&api, &project).record_free("hero", "image", made, "version", true).unwrap(), ("hero_2".to_owned(), 1));
    *project.walking.lock().unwrap() = false;
    settled(&f, &[&b, &f.a]).await;
    let held = takes(&f.a);
    assert_eq!((held.get(&hero(A)), held.get(&hero(B))), (None, Some(&vec![key])));
}

/// A render planned before the merge isn't begun by the names it had then, be it of the renamed box, one that reads it or a take of it, or
/// one that picks up from it. Asked again, it is its own box's. One that has to do with no renamed box goes ahead, also where it reads one
/// whose name is from before names couldn't hold a `.`.
#[test]
fn a_render_planned_before_a_merge_is_asked_again() {
    deep(async {
        for (name, pickup, again) in [("hero", None, Some("hero_2")), ("shot_7", None, Some("shot_7")), ("scene", None, Some("scene")), ("clip", Some("<hero.1>"), Some("clip")), ("clip", None, None), ("still", None, None)] {
            let f = Fixture::new().await;
            f.replicas().await;
            add_hero(&f.a, A);
            add_hero(&f.b, B);
            for (n, name, prompt) in [(3, "clip", "a clip"), (4, "scene", "a walk with <hero.1>"), (5, "old.v1", "an old one"), (6, "still", "beside <old.v1>")] {
                put_box(&f.b, id_of(B, n), name, prompt);
            }
            edit(&f.b, |_, written| written.boxes.iter_mut().for_each(|held| held.set("tool", json!("flux.3-klein/image"))));
            import_on(&f.b, "hero", b"B take 1");
            import_on(&f.b, "old_v1", b"An old one");
            let (api, project, b) = open(&f, &f.b);
            rental(&api, f.home.path());
            let asks = |name: &str| {
                let pickup = pickup.map(|take| json!({"take": take, "out_frame": 8}));
                serde_json::from_value::<api::calcifer::project::Runs>(json!({"names": [name], "on": ["rental"], "pickup": pickup})).unwrap()
            };
            let planned = crate::project::planned(&api, &project.id, asks(name), &Default::default()).await.map_err(|refused| refused.0).unwrap();
            f.sync(&f.a).await;
            f.sync_open(&b, &project).await.unwrap();
            let begun = crate::project::begin(&api, planned, &Default::default()).map_err(|refused| refused.0);
            if let Some(again) = again {
                assert_eq!(begun.unwrap_err().code, "render_plan_changed", "{name} {pickup:?}");
                assert!(project.folder.walk_now().unwrap().is_empty());
                assert_eq!(crate::project::render(&api, &project.id, asks(again)).await.map_err(|refused| refused.0).unwrap().added, 1);
            } else {
                assert_eq!(begun.unwrap().added, 1);
            }
            api.down().await.unwrap();
        }
    });
}

/// B's chat has read B's hero. What it had worked out to do to it as the merge came isn't done to A's, which holds the same, nor is what it
/// asks after by the old name. It reads the box by its new one and goes on.
#[test]
fn a_chat_never_changes_the_other_box() {
    deep(async {
        for (function, more) in [("write_box", json!({"description": "changed"})), ("delete_box", json!({}))] {
            let f = Fixture::new().await;
            f.replicas().await;
            add_hero(&f.a, A);
            add_hero(&f.b, B);
            let (api, project, b) = open(&f, &f.b);
            let args = |name: &str| {
                let mut args = more.clone();
                args["name"] = json!(name);
                args
            };
            let calls = async |known: &Known, function: &str, args: Value| functions::doing(&At { api: &api, project: &project, by: By::Chat("chat", known) }, function, &args).await;
            let done = async |doing: functions::Doing| {
                let did = std::sync::Mutex::new(None);
                let came = |came: Came| {
                    if let Came::Did(done) = came {
                        *did.lock().unwrap() = Some(done);
                    }
                    Ok(())
                };
                doing.done(&api, &project, functions::Goes::default(), functions::Kept { wanted: &|| Ok(()), came: &came, asked: None }).await?;
                Ok::<_, api::error::Error>(did.into_inner().unwrap().unwrap())
            };
            let reads = async |known: &mut Known, name: &str| known.learns(&done(calls(known, "read_box", json!({"name": name})).await.unwrap()).await.unwrap());
            let mut known = Known::default();
            reads(&mut known, "hero").await;
            let before = calls(&known, function, args("hero")).await.unwrap();
            f.sync(&f.a).await;
            f.sync_open(&b, &project).await.unwrap();
            assert!(done(before).await.is_err(), "{function}");
            let refused = calls(&known, function, args("hero")).await.err().unwrap();
            assert!(refused.message.starts_with("Read hero first"), "{function}: {}", refused.message);
            assert_eq!(boxed(&b, &hero(A)), ("hero".into(), "a hero".into()));
            reads(&mut known, "hero_2").await;
            done(calls(&known, function, args("hero_2")).await.unwrap()).await.unwrap();
            let changed: Vec<_> = opened(&b).written.boxes.iter().map(|held| (held.id.clone(), held.get("description").is_some())).filter(|(id, _)| [hero(A), hero(B)].contains(id)).collect();
            assert_eq!(changed, if function == "write_box" { vec![(hero(A), false), (hero(B), true)] } else { vec![(hero(A), false)] });
            api.down().await.unwrap();
        }
    });
}

/// A walk that wakes as the merge commits, or after it couldn't, drops nothing: it and the project have the old names, or both the new.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_merge_and_the_walk_change_names_as_one() {
    let f = Fixture::new().await;
    f.replicas().await;
    add_hero(&f.a, A);
    add_hero(&f.b, B);
    let (api, project, b) = open(&f, &f.b);
    let key = id_of('c', 1);
    queue(&project, &key);
    f.sync(&f.a).await;
    let called = || {
        let walker = project.walker.lock().unwrap();
        let asks = project.folder.walk_now().unwrap().walk.asks;
        (walker.graph.jobs[walker.graph.id(&key).unwrap()].asset.clone(), asks[0].takes.iter().map(|take| take.asset.clone()).collect::<Vec<_>>())
    };

    // A row nothing may refer to, which SQLite looks for as it commits.
    let conn = db::open(&b.join(db::DB)).unwrap();
    conn.execute_batch(
        "CREATE TABLE never (id INTEGER PRIMARY KEY);
         CREATE TABLE stop (id INTEGER REFERENCES never (id) DEFERRABLE INITIALLY DEFERRED);
         CREATE TRIGGER stopped AFTER INSERT ON walk BEGIN INSERT INTO stop VALUES (1); END;",
    ).unwrap();
    let refused = f.sync_open(&b, &project).await.unwrap_err();
    assert!(refused.message.contains("FOREIGN KEY"), "{}", refused.message);
    conn.execute_batch("DROP TRIGGER stopped; DROP TABLE stop; DROP TABLE never;").unwrap();
    assert!(!Walk::new(&api, &project).deletions().unwrap());
    assert_eq!(called(), ("hero".to_owned(), vec!["hero".to_owned()]));

    // What a wake would find, if it could look now.
    let look = |when: &str| {
        let Ok(walker) = project.walker.try_lock() else { return };
        let (names, asks) = (project.folder.written().unwrap().names(), project.folder.walk_now().unwrap().walk.asks);
        assert!(walker.graph.open_names().all(|name| names.contains(name)), "{when}: a box it makes is gone");
        assert!(asks.iter().all(|ask| walker.readings.contains_key(&ask.digest)), "{when}: what it was asked on is gone");
    };
    look("before the merge");
    let theirs = db::read_sync_snapshot(&f.a.join(db::DB)).unwrap().doc.doc.save();
    project.merged(|follow| {
        let cursor = Default::default();
        db::apply_synced_merge(&b.join(db::DB), &[theirs], &[], &BTreeMap::new(), None, None, &[], &cursor, &mut |moved, commit| {
            follow(moved, Box::new(|| {
                look("before it commits");
                commit()?;
                look("once it has");
                Ok(())
            }))
        })
    }).unwrap();
    look("after the merge");
    assert_eq!(called(), ("hero_2".to_owned(), vec!["hero_2".to_owned()]));
    *project.walking.lock().unwrap() = false;
    settled(&f, &[&b, &f.a]).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_undo_after_a_merge_changes_its_own_box() {
    let f = Fixture::new().await;
    f.replicas().await;
    add_hero(&f.a, A);
    add_hero(&f.b, B);
    for (dir, media) in [(&f.a, b"A take 1"), (&f.a, b"A take 2"), (&f.b, b"B take 1")] {
        import_on(dir, "hero", media);
    }
    let theirs = takes(&f.a)[&hero(A)].clone();
    let two = import(&f.b, b"B take 2").1;
    let (api, url, server) = f.controller().await;
    let (project, b) = open_with(&api, &f.b);
    let at = format!("{url}/v1/projects/{}", project.id);
    let http = reqwest::Client::new();
    let said = http.patch(format!("{at}/assets/shot_7")).json(&json!({"fields": {"prompt": "7 <hero> at dawn"}})).send().await.unwrap();
    assert!(said.status().is_success(), "{}", said.text().await.unwrap());
    let joined = http.post(format!("{at}/assets/hero/versions")).json(&json!({"source": two})).send().await.unwrap();
    assert!(joined.status().is_success(), "{}", joined.text().await.unwrap());
    let ours = takes(&b)[&hero(B)].clone();
    assert_eq!(ours.len(), 2);

    f.sync(&f.a).await;
    f.sync_open(&b, &project).await.unwrap();
    assert_eq!(boxed(&b, &shot(B)).1, "7 <hero_2> at dawn");
    let mut undone = vec![];
    for _ in 0..2 {
        let said = http.post(format!("{at}/history/undo")).send().await.unwrap();
        assert!(said.status().is_success(), "{}", said.text().await.unwrap());
        assert_eq!(takes(&b)[&hero(A)], theirs);
        undone.push(takes(&b)[&hero(B)].clone());
    }
    server.abort();
    // The take, then the prompt.
    assert_eq!(undone, [&ours[..1], &ours[..1]]);
    settled(&f, &[&b, &f.a]).await;
    for dir in [&b, &f.a] {
        let held = takes(dir);
        assert_eq!((&held[&hero(A)], &held[&hero(B)][..]), (&theirs, &ours[..1]));
        assert_eq!((boxed(dir, &shot(A)).1, boxed(dir, &shot(B)).1), ("0 <hero>".to_owned(), "7 <hero_2>".to_owned()));
    }
}
