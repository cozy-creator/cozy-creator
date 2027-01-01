//! Undo and Redo on computers that edit one project apart and sync now and then (cl-1572, cl-1583).
use super::*;
use api::calcifer::project::{Deleted, History, HistoryStepped};
use serde_json::{Value, json};

/// A computer: the project open in a Calcifer of its own, its folder, and where it answers.
pub(super) type Computer = (Arc<crate::project::Project>, PathBuf, String);

pub(super) async fn ask(method: &str, of: &Computer, path: &str, body: Value) -> (u16, String) {
    let said = reqwest::Client::new().request(method.parse().unwrap(), format!("{}/{path}", of.2)).json(&body).send().await.unwrap();
    (said.status().as_u16(), said.text().await.unwrap())
}

async fn history(of: &Computer) -> History {
    serde_json::from_str(&ask("GET", of, "history?limit=200", Value::Null).await.1).unwrap()
}

/// All that a person sees of the project: each box by its id, with its name, its fields and its takes.
fn seen(of: &Computer) -> BTreeMap<String, Value> {
    let is = names::opened(&of.1);
    let takes = |name: &str| is.lock.asset(name).map(|held| held.versions.iter().map(|version| version.id.clone()).collect::<Vec<_>>());
    is.written.boxes.iter().map(|held| (held.id.clone(), json!({"name": held.name, "fields": held.map(), "takes": takes(&held.name)}))).collect()
}

/// The words, list items and takes in it: each edit brings its own, as a letter no other edit has, and each take has its id.
fn pieces(seen: &BTreeMap<String, Value>) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    for held in seen.values() {
        found.extend(held["fields"].to_string().chars().filter(|&letter| letter as u32 >= 0x4E00).map(String::from));
        found.extend(held["takes"].as_array().into_iter().flatten().map(|id| id.as_str().unwrap().to_owned()));
    }
    found
}

/// B writes before and after the words that A changes. A's Undo gives A's old words back in their place, between B's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn undo_puts_words_back_between_another_computers() {
    for (on_a, merged) in [("a fox on a pier", "at dusk, a fox on a pier, in rain"), ("a blue fox on a pier", "at dusk, a blue fox on a pier, in rain")] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| {
            written.stamp_vocab();
            written.boxes[0].set("description", json!("a red fox on a pier"));
        });
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        let on_b = ["at dusk, a red fox on a pier", "at dusk, a red fox on a pier, in rain"].map(|words| json!({"description": words}));
        // Two more edits before it, so that A's is the next to undo.
        let on_a = [json!({"seed": 1}), json!({"seed": 2}), json!({"description": on_a})];
        for (of, edits) in [(&b, &on_b[..]), (&a, &on_a[..])] {
            for fields in edits {
                assert_eq!(ask("PATCH", of, "assets/one", json!({"fields": fields})).await.0, 200);
            }
        }
        for of in [&a, &b, &a] {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
        let words = || names::opened(&a.1).written.boxes[0].get("description").cloned().unwrap();
        assert_eq!(words(), merged);
        for (way, right) in [("undo", "at dusk, a red fox on a pier, in rain"), ("redo", merged)] {
            assert_eq!(ask("POST", &a, &format!("history/{way}"), json!({})).await.0, 200);
            assert_eq!(words(), right, "{way}");
        }
    }
}

/// What a step from `found` to `wanted` makes of what's there now: all that is still as `found` has it goes back, and nothing else moves.
#[test]
fn only_what_is_still_as_it_was_left_goes_back() {
    use crate::project::crdt::{Prose, taken_back};
    let tool = json!("qwen-image-2/image");
    let prose = Prose::of(Some(&tool), None);
    let lora = |items: &[(&str, f64)]| Value::from_iter(items.iter().map(|(name, strength)| json!({"ref": name, "strength": strength})));
    for (field, found, wanted, now, right) in [
        ("description", json!("a fox on a pier"), json!("a red fox on a pier"), json!("at dusk, a fox on a pier, in rain"), json!("at dusk, a red fox on a pier, in rain")),
        ("description", json!("a blue fox"), json!("a red fox"), json!("at dusk, a blue fox, in rain"), json!("at dusk, a red fox, in rain")),
        ("description", json!("a fox on a pier"), json!("a red fox on a pier"), json!("a fox on a long pier"), json!("a fox on a long pier")),
        ("description", json!("ha"), json!("ho"), json!("haha"), json!("haha")),
        ("description", json!("a photo of a fox"), json!(null), json!("a photo of a harbour"), json!("a photo of a harbour")),
        ("description", json!("a fox"), json!("a fox!"), json!("at dusk, a fox!"), json!("at dusk, a fox!")),
        ("description", json!("a fox"), json!(null), json!("a fox at night"), json!("a fox at night")),
        ("description", json!(null), json!("a fox"), json!("a boat"), json!("a boat")),
        ("aspect_ratio", json!("4:3"), json!("1:1"), json!("4:3:1"), json!("4:3:1")),
        ("lora", lora(&[("a", 0.5), ("b", 0.5)]), lora(&[("a", 1.0), ("b", 1.0)]), lora(&[("a", 0.5), ("b", 0.8)]), lora(&[("a", 1.0), ("b", 0.8)])),
        ("lora", lora(&[("a", 1.0), ("c", 1.0)]), lora(&[("a", 1.0), ("b", 1.0), ("c", 1.0)]), lora(&[("x", 1.0), ("a", 0.8), ("c", 1.0), ("y", 1.0)]), lora(&[("x", 1.0), ("a", 0.8), ("b", 1.0), ("c", 1.0), ("y", 1.0)])),
        ("lora", lora(&[("a", 1.0), ("b", 1.0)]), json!(null), lora(&[("a", 1.0), ("b", 0.8)]), lora(&[("b", 0.8)])),
        ("lora", json!([]), lora(&[("a", 1.0)]), lora(&[("a", 0.8)]), lora(&[("a", 0.8)])),
        ("images", json!(["<a>"]), json!(["<a>", "<a>"]), json!(["<a>", "<b>"]), json!(["<a>", "<a>", "<b>"])),
        ("images", json!(["<a>", "<b>"]), json!(["<c>", "<d>"]), json!(["<a>", "<e>"]), json!(["<c>", "<e>"])),
        ("map", json!({"x": 2, "y": 2, "z": 2}), json!({"x": 1, "y": 1}), json!({"x": 2, "y": 3, "z": 2, "of": "B"}), json!({"x": 1, "y": 3, "of": "B"})),
        ("map", json!({"ref": "a", "strength": 1}), json!({"ref": "b", "strength": 1}), json!({"ref": "a", "strength": 2}), json!({"ref": "a", "strength": 2})),
    ] {
        assert_eq!(taken_back(&prose, field, &found, &wanted, &now), right, "{field}: {found} to {wanted}, now {now}");
    }
}

const RATIOS: [&str; 5] = ["16:9", "1:1", "4:3", "4:5", "9:16"];

fn loras(refs: &[&str]) -> Value {
    refs.iter().map(|name| json!({"ref": name, "strength": 1.0})).collect()
}

/// `field` of the box both change, as `start`, and as A and B each set it before they sync: what each step back and forth on A leaves.
async fn both_set(tool: &str, field: &str, start: Value, on_a: Value, on_b: Value) -> (Value, Vec<Value>) {
    let f = Fixture::new().await;
    edit(&f.a, |_, written| {
        written.stamp_vocab();
        written.boxes[0].set("tool", json!(tool));
        written.boxes[0].set(field, start);
    });
    f.replicas().await;
    let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
    for (of, value) in [(&a, on_a), (&b, on_b)] {
        let (status, said) = ask("PATCH", of, "assets/one", json!({"fields": {field: value}})).await;
        assert_eq!(status, 200, "{said}");
    }
    for of in [&a, &b, &a] {
        f.sync_open(&of.1, &of.0).await.unwrap();
    }
    let is = || names::opened(&a.1).written.get("one").unwrap().get(field).cloned().unwrap_or(Value::Null);
    let merged = is();
    let mut steps = vec![];
    for way in ["undo", "undo", "redo", "redo"] {
        ask("POST", &a, &format!("history/{way}"), json!({})).await;
        steps.push(is());
    }
    (merged, steps)
}

/// A choice goes back whole or not at all, and an item of a list goes back whatever was put before it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_step_back_leaves_choices_and_other_items_whole() {
    let mut wrong = vec![];
    for (on_a, on_b) in [("4:3", "4:5"), ("4:5", "4:3"), ("9:16", "1:1")] {
        let (merged, steps) = both_set("qwen-image-2/image", "aspect_ratio", json!("16:9"), json!(on_a), json!(on_b)).await;
        if steps.iter().chain([&merged]).any(|is| ![json!("16:9"), json!(on_a), json!(on_b)].contains(is)) || steps[3] != merged {
            wrong.push(format!("{on_a} and {on_b}: {merged}, then {steps:?}"));
        }
    }
    for (start, on_a, on_b, both) in [
        (vec!["x/base"], vec!["x/of-a", "x/base"], vec!["x/base", "x/of-b"], vec!["x/of-a", "x/base", "x/of-b"]),
        (vec!["x/one", "x/two", "x/three"], vec!["x/two", "x/three"], vec!["x/one", "x/three"], vec!["x/three"]),
        (vec!["x/one", "x/two"], vec!["x/two"], vec!["x/one", "x/two", "x/of-b"], vec!["x/two", "x/of-b"]),
        (vec!["x/one", "x/one"], vec!["x/one"], vec!["x/one", "x/one", "x/of-b"], vec!["x/one", "x/of-b"]),
    ] {
        let (merged, steps) = both_set("qwen-image-2/image", "lora", loras(&start), loras(&on_a), loras(&on_b)).await;
        let once = [loras(&on_a), loras(&on_b)];
        if merged != loras(&both) || !once.contains(&steps[0]) || steps[1] != loras(&start) || steps[2] != steps[0] || steps[3] != merged {
            wrong.push(format!("{on_a:?} and {on_b:?}: {merged}, then {steps:?}"));
        }
    }
    // What its tool marks as prose goes back by character.
    let (start, on_a, on_b) = (json!("say it in French"), json!("say it all in French"), json!("say it in French, briefly"));
    let (merged, steps) = both_set("qwen3.5/write", "system", start.clone(), on_a.clone(), on_b.clone()).await;
    if merged != "say it all in French, briefly" || ![on_a, on_b].contains(&steps[0]) || steps[1] != start || steps[2] != steps[0] || steps[3] != merged {
        wrong.push(format!("system: {merged}, then {steps:?}"));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A deletes a box that B has renamed and given a take: it comes back as B left it, or under its old name if another box has the new one now.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_deleted_box_comes_back_with_its_new_name_and_takes() {
    for (b_first, taken) in [(false, false), (true, false), (false, true), (true, true)] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| {
            written.stamp_vocab();
            written.boxes[0].set("tool", json!("qwen-image-2/image"));
        });
        import(&f.a, MEDIA);
        add_box(&f.a, "shelf", "files to join");
        let file = import_on(&f.a, "shelf", b"joined").1;
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        assert_eq!(ask("POST", &b, "rename", json!({"from": "one", "to": "uno"})).await.0, 200);
        assert_eq!(ask("POST", &b, "assets/uno/versions", json!({"source": file})).await.0, 200);
        let left = seen(&b);
        assert_eq!(ask("DELETE", &a, "assets/one", Value::Null).await.0, 200);
        for of in if b_first { [&b, &a, &b] } else { [&a, &b, &a] } {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
        let merged = seen(&a);
        assert_eq!(merged.len(), 1);
        if taken {
            let deletion = history(&a).await.undo.unwrap();
            assert_eq!(ask("POST", &a, "assets", json!({"tool": "qwen-image-2/image", "name": "uno"})).await.0, 201);
            assert_eq!(ask("POST", &a, "history/undo", json!({"entry": deletion})).await.0, 200);
            let (id, held) = left.iter().find(|(_, held)| held["name"] == "uno").unwrap();
            let mut back = held.clone();
            back["name"] = json!("one");
            assert_eq!(seen(&a)[id], back, "B first {b_first}");
            continue;
        }
        assert_eq!(ask("POST", &a, "history/undo", json!({})).await.0, 200);
        assert_eq!(seen(&a), left, "B first {b_first}");
        for of in [&a, &b] {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
        assert_eq!(seen(&b), left, "B first {b_first}");
        assert_eq!(ask("POST", &a, "history/redo", json!({})).await.0, 200);
        assert_eq!(seen(&a), merged, "B first {b_first}");
    }
}

/// The takes of box `name` in the project at `dir`, by their number, read as this Cozy reads its own rows or `as_another`'s, from the document.
fn numbers(dir: &FsPath, name: &str, as_another: bool) -> Vec<u32> {
    let at = dir.join(db::DB);
    let mut conn = db::open(&at).unwrap();
    let tx = conn.transaction().unwrap();
    if as_another {
        assert_eq!(tx.execute("UPDATE meta SET value = json_set(value, '$.by', 'another build') WHERE key = 'rows_at'", []).unwrap(), 1);
    }
    let stored = db::load(&tx, &at).unwrap();
    stored.lock.asset(name).into_iter().flat_map(|held| &held.versions).map(|take| take.number).collect()
}

/// A's box is deleted, its time ends, and Undo brings it back without its take. It gets a new one, with a number of its own, B changes something, and they
/// sync: the take is on both, also as another build of Cozy reads it. Renamed, deleted and brought back once more, it's there all the same.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_box_that_came_back_after_its_time_keeps_what_it_makes() {
    use crate::project::{now_ms, purge};
    // The ids of its takes are drawn, and the document goes by them where two have one number.
    for round in 0..6 {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| written.stamp_vocab());
        import(&f.a, MEDIA);
        add_box(&f.a, "shelf", "files to join");
        let file = import_on(&f.a, "shelf", b"joined").1;
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        let ok = async |method: &str, of: &Computer, path: &str, body: Value| {
            let (status, said) = ask(method, of, path, body).await;
            assert!(status < 300, "{method} {path}: {status} {said}");
            said
        };
        let whole = async |of: &Computer| assert_eq!(ok("GET", of, "integrity", Value::Null).await, r#"{"differences":[]}"#, "round {round}");
        let ends = |of: &Computer| drop(purge::purge(&of.0.folder, now_ms() + purge::window_ms() + 1).unwrap());
        let synced = async |order: [&Computer; 3]| {
            for of in order {
                f.sync_open(&of.1, &of.0).await.unwrap();
            }
        };
        // An older edit keeps the row of what's over.
        ok("PATCH", &a, "canvas", json!({"cards": {"shelf": {"x": 40.0, "y": 60.0}}})).await;
        ok("DELETE", &a, "assets/one", Value::Null).await;
        ends(&a);
        ok("POST", &a, "history/undo", json!({})).await;
        assert!(numbers(&a.1, "one", false).is_empty());
        ok("POST", &a, "assets/one/versions", json!({"source": file})).await;
        whole(&a).await;
        assert_eq!((numbers(&a.1, "one", false), numbers(&a.1, "one", true)), (vec![2], vec![2]), "round {round}");
        ok("PATCH", &b, "assets/shelf", json!({"fields": {"description": "on B"}})).await;
        synced([&a, &b, &a]).await;
        whole(&a).await;
        assert_eq!((numbers(&a.1, "one", true), numbers(&b.1, "one", true)), (vec![2], vec![2]), "round {round}");

        ok("POST", &a, "rename", json!({"from": "one", "to": "again"})).await;
        ok("DELETE", &a, "assets/again", Value::Null).await;
        ok("PATCH", &b, "assets/shelf", json!({"fields": {"description": "on B, later"}})).await;
        synced([&b, &a, &b]).await;
        ok("POST", &a, "history/undo", json!({})).await;
        synced([&a, &b, &a]).await;
        assert_eq!((numbers(&a.1, "again", true), numbers(&b.1, "again", true)), (vec![2], vec![2]), "round {round}");
    }
}

/// A project as a Cozy before cl-1873 left it: the box that came back and the emptied row of its deletion both have its id, its new take has the number of
/// the old one, and the document says nothing of it. Read, saved, read by another build, and synced, the take is there, and is still take 1.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_take_beside_the_emptied_row_of_its_box_is_kept() {
    use crate::project::{now_ms, purge};
    for (round, synced_first) in [false, true, false, true, false, true].into_iter().enumerate() {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| written.stamp_vocab());
        import(&f.a, MEDIA);
        f.replicas().await;
        edit(&f.b, |_, written| written.boxes[0].set("description", json!("on B")));
        let at = f.a.join(db::DB);
        let folder = folder::Folder::at(&f.a);
        let id = folder.written().unwrap().get("one").unwrap().id.clone();
        // An edit from before keeps the row of what's over.
        let older = db::OpRow { uid: "older".into(), id: 1, at_ms: 1, by: r#"{"via": "page"}"#.into(), words: "Moved one".into(), edits: "[]".into(), changes: "[]".into(), undone: None, scope: String::new() };
        folder.act(|| folder.write_ops(vec![older], vec![])).unwrap();
        folder.update_lock(|lock| lock.set_aside("one", &id, None, BTreeSet::new())).unwrap();
        purge::purge(&folder, now_ms() + purge::window_ms() + 1).unwrap();
        drop(folder);
        let hash = format!("sha256:{}", write_media(&f.a, "png", b"a new picture"));
        let conn = db::open(&at).unwrap();
        conn.execute_batch("CREATE TABLE was_document AS SELECT * FROM crdt_document; CREATE TABLE was_tail AS SELECT * FROM crdt_tail; CREATE TABLE was_rows AS SELECT * FROM lock_assets; CREATE TABLE was_at AS SELECT * FROM meta WHERE key = 'rows_at';").unwrap();
        edit(&f.a, |lock, _| {
            lock.assets.retain(|key, _| !key.contains(folder::TOMBSTONE));
            let take = folder::Version { id: crate::project::new_key(), number: 1, files: [("image".into(), hash.clone())].into(), imported: true, ..Default::default() };
            lock.asset_mut("one", "image").list(take);
            lock.asset_mut("one", "image").id = id.clone();
        });
        conn.execute_batch("DELETE FROM crdt_document; INSERT INTO crdt_document SELECT * FROM was_document; DELETE FROM crdt_tail; INSERT INTO crdt_tail SELECT * FROM was_tail; INSERT INTO lock_assets SELECT * FROM was_rows WHERE key LIKE '%#%'; INSERT OR REPLACE INTO meta SELECT * FROM was_at; DROP TABLE was_document; DROP TABLE was_tail; DROP TABLE was_rows; DROP TABLE was_at;").unwrap();
        let rows: u32 = conn.query_row("SELECT count(*) FROM lock_assets WHERE json_extract(record, '$.id') = ?1", [&id], |row| row.get(0)).unwrap();
        assert_eq!(rows, 2);
        drop(conn);
        assert_eq!((numbers(&f.a, "one", false), numbers(&f.a, "one", true)), (vec![1], vec![1]), "read, round {round}");
        let landed = fs::metadata(f.a.join(folder::FILES).join(format!("{}.png", folder::hex_of(&hash)))).unwrap().modified().unwrap();
        let landed = landed.duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as i64;
        let made = || names::opened(&f.a).lock.asset("one").unwrap().versions[0].created_at_ms;
        assert_eq!(made(), Some(landed));
        if synced_first {
            f.sync(&f.b).await;
            f.sync(&f.a).await;
            assert_eq!(numbers(&f.a, "one", true), [1], "synced before any save, round {round}");
        }
        for description in ["saved", "saved twice"] {
            edit(&f.a, |_, written| written.boxes[0].set("name_of_it", json!(description)));
            assert_eq!((numbers(&f.a, "one", false), numbers(&f.a, "one", true)), (vec![1], vec![1]), "{description}, round {round}");
        }
        assert!(db::integrity(&db::open(&at).unwrap(), &at).unwrap().is_empty());
        assert_eq!(made(), Some(landed), "saved, round {round}");
        for dir in [&f.a, &f.b, &f.a, &f.b] {
            f.sync(dir).await;
        }
        assert_eq!((numbers(&f.a, "one", true), numbers(&f.b, "one", true)), (vec![1], vec![1]), "on both, round {round}");
    }
}

/// B writes in a box that A deletes: brought back from A's list, it says what B wrote. Deleted for good on B, it's gone from A too.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_list_of_what_was_deleted_keeps_to_what_the_other_computer_did() {
    use crate::project::{now_ms, purge};
    let f = Fixture::new().await;
    edit(&f.a, |_, written| written.stamp_vocab());
    import(&f.a, MEDIA);
    f.replicas().await;
    let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
    let synced = async |order: [&Computer; 3]| {
        for of in order {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
    };
    let listed = async |of: &Computer| serde_json::from_str::<Deleted>(&ask("GET", of, "deleted", Value::Null).await.1).unwrap().items;
    assert_eq!(ask("PATCH", &b, "assets/one", json!({"fields": {"description": "B's words"}})).await.0, 200);
    let left = seen(&b);
    assert_eq!(ask("DELETE", &a, "assets/one", Value::Null).await.0, 200);
    synced([&a, &b, &a]).await;
    let item = listed(&a).await.remove(0);
    let (status, said) = ask("POST", &a, &format!("deleted/{}", item.id), json!({})).await;
    assert_eq!(status, 200, "{said}");
    assert_eq!(seen(&a), left);

    assert_eq!(ask("DELETE", &a, "assets/one", Value::Null).await.0, 200);
    synced([&a, &b, &a]).await;
    let item = listed(&b).await.remove(0);
    assert_eq!(ask("DELETE", &b, &format!("deleted/{}", item.id), Value::Null).await.0, 204);
    synced([&b, &a, &b]).await;
    for of in [&a, &b] {
        for _ in 0..2 {
            purge::purge(&of.0.folder, now_ms()).unwrap();
        }
        assert!(!names::opened(&of.1).lock.assets.values().any(|held| held.holds()));
        for step in ["redo", "undo", "undo", "redo"] {
            ask("POST", of, &format!("history/{step}"), json!({})).await;
            assert!(seen(of).is_empty() && listed(of).await.is_empty(), "{step}");
        }
    }
}

/// Both computers have a photo of a character. A takes it out and deletes the box, and its time ends. It doesn't come back to A from B, nor with a read
/// of the whole log, nor in a clone. If B gave the photo to a box of its own before they synced, it does, also if only that box's Undo still names it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_photo_deleted_for_good_comes_back_only_if_something_names_it() {
    use crate::project::{now_ms, purge};
    for on_b in ["a box", "its past", "nothing"] {
        let f = Fixture::new().await;
        let hex = write_media(&f.a, "jpg", b"a face");
        let photo = format!("sha256:{hex}");
        edit(&f.a, |lock, written| {
            written.stamp_vocab();
            lock.files.insert(photo.clone(), folder::File { path: format!("files/{hex}.jpg"), ext: ".jpg".into(), row: true, ..Default::default() });
        });
        let lamp = write_media(&f.a, "png", b"a lamp");
        edit(&f.a, |lock, _| drop(lock.files.insert(format!("sha256:{lamp}"), folder::File { path: format!("files/{lamp}.png"), ext: ".png".into(), row: true, ..Default::default() })));
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        let here = |dir: &FsPath| dir.join(folder::FILES).join(format!("{hex}.jpg")).exists();
        let looks = json!([{"id": "default", "name": "Default", "prompt": "", "takes": []}]);
        let with = json!({"character": {"raws": ["<Gone.1>"], "rawPins": [{"sha256": photo}], "looks": looks}});
        let without = json!({"fields": {"character": {"raws": [], "rawPins": [], "looks": looks}}});
        let ok = async |method: &str, of: &Computer, path: &str, body: Value| {
            let (status, said) = ask(method, of, path, body).await;
            assert!(status < 300, "{method} {path}: {status} {said}");
        };
        let synced = async |order: [&Computer; 3]| {
            for of in order {
                f.sync_open(&of.1, &of.0).await.unwrap();
            }
        };
        ok("POST", &a, "assets", json!({"name": "actor", "exact": true, "kind": "image", "fields": with})).await;
        // A take that was made with it says so, and keeps nothing of it.
        ok("POST", &a, "assets", json!({"name": "clip", "exact": true, "kind": "image"})).await;
        a.0.folder.update_lock(|lock| lock.asset_mut("clip", "image").list(crate::project::deleted_tests::made_with(&photo))).unwrap();
        synced([&a, &b, &a]).await;
        if on_b != "nothing" {
            ok("POST", &b, "assets", json!({"name": "two", "exact": true, "kind": "image", "fields": with})).await;
        }
        if on_b == "its past" {
            ok("PATCH", &b, "assets/two", without.clone()).await;
        }
        ok("PATCH", &a, "assets/actor", without).await;
        ok("DELETE", &a, "assets/actor", Value::Null).await;
        assert!(serde_json::from_str::<Deleted>(&ask("GET", &a, "deleted", Value::Null).await.1).unwrap().synced);
        let ends = |of: &Computer| drop(purge::purge(&of.0.folder, now_ms() + purge::window_ms() + 1).unwrap());
        ends(&a);
        assert!(!here(&f.a) && here(&f.b), "its time is over on A");
        synced([&a, &b, &a]).await;
        ends(&b);
        synced([&b, &a, &b]).await;
        forget_the_entry(&f.a);
        synced([&a, &b, &a]).await;
        let c = f.home.path().join("C");
        f.clone_to(&c).await;
        let names = on_b != "nothing";
        // What the other computer has, it keeps.
        assert_eq!([here(&f.a), here(&f.b), here(&c)], [names, true, names], "on B: {on_b}");
    }
}

/// A chat names a picture whose box was deleted for good on A, and was shown a moment of a film that was too. Neither comes back to A from B, nor reaches a
/// clone, and both say of them that they're gone. B says it too as soon as its own files are.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_chats_picture_deleted_for_good_stays_gone_after_a_sync() {
    use crate::project::{chat::{Did, Looked, Turn}, now_ms, purge};
    let f = Fixture::new().await;
    let files = [("png", &b"a face"[..]), ("mp4", b"a film"), ("png", b"a moment of it")].map(|(ext, bytes)| (write_media(&f.a, ext, bytes), ext));
    let [face, clip, moment] = [0, 1, 2].map(|n| format!("sha256:{}", files[n].0));
    edit(&f.a, |lock, written| {
        written.stamp_vocab();
        for (hex, ext) in &files {
            lock.files.insert(format!("sha256:{hex}"), folder::File { path: format!("files/{hex}.{ext}"), ext: format!(".{ext}"), row: true, ..Default::default() });
        }
    });
    f.replicas().await;
    let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
    for (name, kind) in [("actor", "image"), ("quay", "video"), ("chat", "text")] {
        let (status, said) = ask("POST", &a, "assets", json!({"name": name, "exact": true, "kind": kind, "fields": if kind == "text" { json!({"text": "Words."}) } else { json!({}) }})).await;
        assert_eq!(status, 201, "{said}");
    }
    a.0.folder.update_lock(|lock| {
        for (name, kind, file) in [("actor", "image", &face), ("quay", "video", &clip)] {
            lock.asset_mut(name, kind).list(folder::Version { number: 1, files: [(kind.to_owned(), file.clone())].into(), ..Default::default() });
        }
        let prompt = json!({"text": "Who is <actor>?", "references": [{"key": "actor", "type": "image", "file": face}]});
        let shown = Did { file: Some(Looked { name: "quay".into(), kind: "image".into(), sha256: moment.clone(), of: Some(clip.clone()) }), ..Default::default() };
        let turn = Turn { prompt, did: [("call".to_owned(), shown)].into(), ..Default::default() };
        lock.asset_mut("chat", "text").list(folder::Version { number: 1, turn: Some(turn), ..Default::default() });
    }).unwrap();
    let at = |dir: &FsPath| files.iter().map(|(hex, ext)| dir.join(folder::FILES).join(format!("{hex}.{ext}"))).collect::<Vec<_>>();
    let here = |dir: &FsPath| at(dir).iter().map(|file| file.exists()).collect::<Vec<_>>();
    let gone = |held: &folder::Folder| {
        let lock = held.lock().unwrap();
        let gone = held.gone(&lock, lock.assets.values().flat_map(folder::Asset::seen)).unwrap();
        [&face, &moment].map(|file| gone.contains(file))
    };
    for of in [&a, &b, &a] { f.sync_open(&of.1, &of.0).await.unwrap(); }
    assert_eq!((here(&f.a), here(&f.b), gone(&a.0.folder), gone(&b.0.folder)), (vec![true; 3], vec![true; 3], [false; 2], [false; 2]));

    for name in ["actor", "quay"] { assert!(ask("DELETE", &a, &format!("assets/{name}"), Value::Null).await.0 < 300); }
    purge::purge(&a.0.folder, now_ms() + purge::window_ms() + 1).unwrap();
    for of in [&a, &b, &a] { f.sync_open(&of.1, &of.0).await.unwrap(); }
    let c = f.home.path().join("C");
    f.clone_to(&c).await;
    assert_eq!((here(&f.a), here(&c)), (vec![false; 3], vec![false; 3]));
    assert_eq!((gone(&a.0.folder), gone(&folder::Folder::at(&c))), ([true; 2], [true; 2]));
    at(&f.b).iter().filter(|file| file.exists()).for_each(|file| std::fs::remove_file(file).unwrap());
    assert_eq!(gone(&folder::Folder::at(&f.b)), [true; 2]);
}

/// An older entry asked for by its id takes no later edit with it: it goes back whole, or is refused until its turn.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_named_step_takes_no_later_edit_with_it() {
    let f = Fixture::new().await;
    let a = calcifer(&f, "ca", &f.a).await;
    assert_eq!(ask("POST", &a, "assets", json!({"tool": "qwen-image-2/image", "name": "two"})).await.0, 201);
    let made = history(&a).await.undo.unwrap();
    for fields in [json!({"prompt": "a fox"}), json!({"seed": 7})] {
        assert_eq!(ask("PATCH", &a, "assets/two", json!({"fields": fields})).await.0, 200);
    }
    let set = history(&a).await.entries[1].id.clone();
    let was = seen(&a);
    let (status, said) = ask("POST", &a, "history/undo", json!({"entry": made})).await;
    assert!(status == 409 && said.contains("history_conflict"), "{status}: {said}");
    assert_eq!(seen(&a), was);
    // Nothing later stands on the prompt.
    assert_eq!(ask("POST", &a, "history/undo", json!({"entry": set})).await.0, 200);
    let is = names::opened(&a.1).written.get("two").unwrap().clone();
    assert_eq!((is.get("prompt"), is.get("seed")), (None, Some(&json!(7))));
    for id in [history(&a).await.undo.unwrap(), made] {
        assert_eq!(ask("POST", &a, "history/undo", json!({"entry": id})).await.0, 200);
    }
    assert!(names::opened(&a.1).written.get("two").is_none());
}

pub(super) struct Dice(pub(super) u64);

impl Dice {
    pub(super) fn roll(&mut self, sides: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % sides.max(1)
    }
}

/// One edit of any kind on `of`, `letter` and the three after it its own.
async fn any_edit(of: &Computer, dice: &mut Dice, letter: char, files: &[String]) {
    let is = names::opened(&of.1);
    let own: Vec<_> = is.written.boxes.iter().filter(|held| held.name != "shelf").collect();
    if own.is_empty() || dice.roll(16) == 0 {
        let name = format!("box_{}", letter as u32 - 0x4E00);
        ask("POST", of, "assets", json!({"tool": "qwen-image-2/image", "name": name})).await;
        return;
    }
    let held = own[dice.roll(own.len())];
    let at = format!("assets/{}", held.name);
    let set = async |field: &str, value: Value| drop(ask("PATCH", of, &at, json!({"fields": {field: value}})).await);
    let words: Vec<char> = held.get("description").and_then(Value::as_str).unwrap_or_default().chars().collect();
    let items = held.get("lora").and_then(Value::as_array).cloned().unwrap_or_default();
    let takes: Vec<u32> = is.lock.asset(&held.name).map(|held| held.versions.iter().map(|version| version.number).collect()).unwrap_or_default();
    match dice.roll(18) {
        // Around all that's there, as one edit.
        0 => {
            let [before, after] = [0, 1].map(|n| char::from_u32(letter as u32 + n).unwrap());
            set("description", json!(format!("{before}{}{after}", words.iter().collect::<String>()))).await;
        }
        1..=3 => {
            let mut to = words;
            to.insert(dice.roll(to.len() + 1), letter);
            set("description", json!(to.iter().collect::<String>())).await;
        }
        4..=5 if !words.is_empty() => {
            let mut to = words;
            to.remove(dice.roll(to.len()));
            set("description", json!(to.iter().collect::<String>())).await;
        }
        6 => set("description", json!((letter..).take(4).collect::<String>())).await,
        7 => set("description", Value::Null).await,
        8 => set("seed", json!(dice.roll(4))).await,
        9 => set("aspect_ratio", json!(RATIOS[dice.roll(5)])).await,
        10 => {
            let mut to = items;
            to.insert(dice.roll(to.len() + 1), json!({"ref": format!("x/{letter}"), "strength": 1.0}));
            set("lora", json!(to)).await;
        }
        11 if !items.is_empty() => {
            let mut to = items;
            to.remove(dice.roll(to.len()));
            set("lora", json!(to)).await;
        }
        kind @ 12..=13 if !items.is_empty() => {
            let mut to = items;
            let strength = [0.2, 0.4, 0.6, 0.8][dice.roll(4)];
            let (first, many) = if kind == 12 { (0, to.len()) } else { (dice.roll(to.len()), 1) };
            to[first..first + many].iter_mut().for_each(|item| item["strength"] = json!(strength));
            set("lora", json!(to)).await;
        }
        14 => drop(ask("POST", of, &format!("{at}/versions"), json!({"source": files[dice.roll(files.len())]})).await),
        15 if !takes.is_empty() => drop(ask("DELETE", of, &format!("{at}/versions/{}", takes[dice.roll(takes.len())]), Value::Null).await),
        16 => drop(ask("DELETE", of, &at, Value::Null).await),
        _ => drop(ask("POST", of, "rename", json!({"from": held.name, "to": format!("name_{}", letter as u32 - 0x4E00)})).await),
    }
}

/// What an entry brought and took out, and each value it changed, as it was and as it left it: as the computer it was made on saw it.
#[derive(Default)]
struct Own {
    brought: BTreeSet<String>,
    took: BTreeSet<String>,
    set: BTreeMap<String, (Value, Value)>,
    /// The text of each box before.
    texts: BTreeMap<String, String>,
    /// It deleted a box, and with it all that was in it.
    whole: bool,
}

/// A choice that isn't one, or an item that is no longer whole.
fn cut(seen: &BTreeMap<String, Value>) -> Option<String> {
    let whole = |held: &&Value| {
        let (ratio, loras) = (&held["fields"]["aspect_ratio"], held["fields"]["lora"].as_array());
        (ratio.is_null() || RATIOS.iter().any(|one| ratio == one)) && loras.into_iter().flatten().all(|item| item["ref"].as_str().is_some_and(|name| name.chars().count() == 3))
    };
    seen.values().find(|held| !whole(held)).map(|held| format!("cut: {}", held["fields"]))
}

/// Each value that goes back whole or not at all: the numbers and choices of each box, and of each of its list's items.
fn values(seen: &BTreeMap<String, Value>) -> BTreeMap<String, Value> {
    let of = |(id, held): (&String, &Value)| {
        let fields = &held["fields"];
        let items = fields["lora"].as_array().into_iter().flatten().map(|item| (format!("{id} {}", item["ref"]), item["strength"].clone()));
        ["seed", "aspect_ratio"].map(|field| (format!("{id} {field}"), fields[field].clone())).into_iter().chain(items).collect::<Vec<_>>()
    };
    seen.iter().flat_map(of).collect()
}

/// The values in both that differ, as they are in `was` and in `is`.
fn changed(was: &BTreeMap<String, Value>, is: &BTreeMap<String, Value>) -> BTreeMap<String, (Value, Value)> {
    let is = values(is);
    values(was).into_iter().filter_map(|(what, old)| is.get(&what).filter(|new| **new != old).cloned().map(|new| (what, (old, new)))).collect()
}

fn text(held: &Value) -> &str {
    held["fields"]["description"].as_str().unwrap_or_default()
}

/// Whether no letter is there twice, as when a merge keeps two versions of one text.
fn once(text: &str) -> bool {
    text.chars().collect::<BTreeSet<_>>().len() == text.chars().count()
}

/// Whether the letters that `one` and `other` share stand in another order. A letter that is there twice has no one place.
fn reordered(one: &str, other: &str) -> bool {
    let shared = |of: &str, with: &str| of.chars().filter(|letter| with.contains(*letter)).collect::<String>();
    let (one, other) = (shared(one, other), shared(other, one));
    once(&one) && once(&other) && one != other
}

/// The letters of a box's text and the items of its list without `these`, in order.
fn rest(held: &Value, these: &BTreeSet<String>) -> (String, Vec<String>) {
    let other = |letter: &char| !these.contains(&letter.to_string());
    let items = held["fields"]["lora"].as_array().into_iter().flatten().map(|item| item["ref"].to_string());
    (text(held).chars().filter(other).collect(), items.filter(|name| name.chars().all(|letter| other(&letter))).collect())
}

/// Undo of one entry brings back only what that entry took out, and takes out only what it brought. All else stays, in its order. With a box that comes back comes what's
/// in it, but for what an edit that stands took out of it, unless Undo of another edit has put that back.
fn wrong_step(entry: &str, (was, is): (&BTreeMap<String, Value>, &BTreeMap<String, Value>), own: &BTreeMap<String, Own>, stands: &BTreeSet<String>) -> Option<String> {
    let none = Own::default();
    let made = own.get(entry).unwrap_or(&none);
    let took = |piece: &str, standing: bool| own.iter().any(|(by, held)| by != entry && !held.whole && stands.contains(by) == standing && held.took.contains(piece));
    let taken_out = |piece: &str| took(piece, true) && !took(piece, false);
    let (before, after) = (pieces(was), pieces(is));
    let came: Vec<_> = after.difference(&before).filter(|piece| !made.took.contains(*piece) && (is.len() <= was.len() || taken_out(piece))).collect();
    let lost: Vec<_> = before.difference(&after).filter(|piece| is.len() >= was.len() && !made.brought.contains(*piece)).collect();
    let set: Vec<_> = changed(was, is).into_iter().filter(|(what, (old, new))| made.set.get(what) != Some(&(new.clone(), old.clone()))).collect();
    // What another computer put back already may come a second time where both had replaced it, or where the whole text is there twice. Not where both took it out.
    let twice = |held: &Value| if made.brought.is_empty() && once(text(held)) { BTreeSet::new() } else { &made.brought | &made.took };
    let moved: Vec<_> = was.iter().filter_map(|(id, held)| Some((rest(held, &twice(held)), rest(is.get(id)?, &made.took)))).filter(|(old, new)| old != new).collect();
    let texts = is.iter().filter_map(|(id, held)| Some((made.texts.get(id)?, text(was.get(id)?), text(held))));
    let place: Vec<_> = texts.filter(|(old, then, new)| reordered(old, new) && !reordered(old, then)).collect();
    (!came.is_empty() || !lost.is_empty() || !set.is_empty() || !moved.is_empty() || !place.is_empty())
        .then(|| format!("came {came:?} lost {lost:?} set {set:?} moved {moved:?} place {place:?}"))
}

/// Whether all that a step did is to bring `text`, which another computer wrote and which was told of (cl-1574).
fn brings(text: &str, was: &BTreeMap<String, Value>, is: &BTreeMap<String, Value>) -> bool {
    was.keys().any(|id| {
        let mut with = was.clone();
        with.get_mut(id).unwrap()["fields"]["description"] = json!(text);
        with == *is
    })
}

/// One project, two or three computers, `seed`'s edits and syncs. What went wrong, if anything did.
async fn run(seed: u64) -> Vec<String> {
    let mut dice = Dice(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let f = Fixture::new().await;
    edit(&f.a, |_, written| {
        written.stamp_vocab();
        written.boxes[0].set("tool", json!("qwen-image-2/image"));
        written.boxes[0].set("description", json!("\u{4F10}\u{4F11}\u{4F12}\u{4F13}"));
        written.boxes[0].set("seed", json!(9));
        written.boxes[0].set("aspect_ratio", json!(RATIOS[0]));
        written.boxes[0].set("lora", loras(&["x/\u{4F00}", "x/\u{4F01}", "x/\u{4F02}"]));
    });
    import(&f.a, MEDIA);
    add_box(&f.a, "shelf", "files to join");
    let files: Vec<String> = (0..6).map(|n| import_on(&f.a, "shelf", format!("file {n}").as_bytes()).1).collect();
    f.replicas().await;
    let c = f.home.path().join("C");
    f.clone_to(&c).await;
    let mut computers = vec![calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await];
    if seed % 3 == 0 {
        computers.push(calcifer(&f, "cc", &c).await);
    }
    let mut wrong = vec![];
    let mut own = BTreeMap::<String, Own>::new();
    for step in 0..14u32 {
        let of = &computers[dice.roll(computers.len())];
        let (was, before) = (seen(of), history(of).await);
        match dice.roll(12) {
            0..=6 => {
                any_edit(of, &mut dice, char::from_u32(0x4E00 + 4 * step).unwrap(), &files).await;
                let (is, now) = (seen(of), history(of).await);
                if let Some(made) = now.entries.first().filter(|made| before.entries.iter().all(|held| held.id != made.id)) {
                    let (old, new) = (pieces(&was), pieces(&is));
                    own.insert(
                        made.id.clone(),
                        Own {
                            brought: new.difference(&old).cloned().collect(),
                            took: old.difference(&new).cloned().collect(),
                            set: changed(&was, &is),
                            texts: was.iter().map(|(id, held)| (id.clone(), text(held).into())).collect(),
                            whole: is.len() < was.len(),
                        },
                    );
                }
            }
            7 => drop(ask("POST", of, "history/undo", json!({})).await),
            8 => drop(ask("POST", of, "history/redo", json!({})).await),
            _ => drop(f.sync_open(&of.1, &of.0).await.unwrap()),
        }
    }
    let settle = async || {
        for of in computers.iter().chain(&computers).chain(&computers) {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
        computers.iter().map(seen).collect::<Vec<_>>()
    };
    let merged = settle().await;
    if merged.iter().any(|is| *is != merged[0]) {
        wrong.push(format!("the computers differ: {merged:?}"));
    }
    wrong.extend(merged.iter().filter_map(cut));
    for of in &computers {
        let who = of.1.file_name().unwrap().to_string_lossy();
        let merged = seen(of);
        let mut steps = 0;
        for way in ["undo", "redo"] {
            // What was undone before stays so.
            while way == "undo" || steps > 0 {
                let (was, others) = (seen(of), texts::told(of));
                // As the page does it: by the id of what the history says is next.
                let told = history(of).await;
                let next = if way == "undo" { told.undo } else { told.redo };
                let (status, said) = ask("POST", of, &format!("history/{way}"), json!({"entry": next})).await;
                if said.contains("history_empty") {
                    if way == "redo" {
                        wrong.push(format!("{who}: redo ends {steps} short"));
                    }
                    break;
                }
                if status != 200 {
                    wrong.push(format!("{who}: {way} refused: {said}"));
                    break;
                }
                let done: HistoryStepped = serde_json::from_str(&said).unwrap();
                let [entry] = &done.entries[..] else { panic!("{done:?}") };
                if next.as_ref() != Some(&entry.id) {
                    wrong.push(format!("{who}: {way} was to take {next:?}, not {:?}", entry.words));
                }
                steps = if way == "undo" { steps + 1 } else { steps - 1 };
                wrong.extend(cut(&seen(of)));
                if way == "undo" {
                    let is = seen(of);
                    let stands = history(of).await.entries.iter().filter(|entry| entry.undone.is_none()).map(|entry| entry.id.clone()).collect();
                    if let Some(what) = wrong_step(&entry.id, (&was, &is), &own, &stands).filter(|_| !others.iter().any(|text| brings(text, &was, &is))) {
                        wrong.push(format!("{who}: undo of {:?}: {what}\n  was {was:?}\n  is {is:?}", entry.words));
                    }
                }
            }
        }
        if seen(of) != merged {
            wrong.push(format!("{who}: redone isn't merged\n  merged {merged:?}\n  is {:?}", seen(of)));
        }
        let all = settle().await;
        if all.iter().any(|is| *is != all[0]) {
            wrong.push(format!("after {who} the computers differ: {all:?}"));
        }
    }
    wrong
}

/// Any edits on two or three computers with syncs in between, then on each: Undo to the start, never refused, each step taking back its own
/// edit and nothing else; Redo to exactly what was merged; and all computers the same.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn undo_and_redo_after_any_edits_and_syncs() {
    let mut wrong = BTreeMap::new();
    // Of 256, some that went wrong with the merge that was here before.
    for seed in [2, 32, 56, 60, 79, 87, 112, 113, 118] {
        let found = run(seed).await;
        if !found.is_empty() {
            wrong.insert(seed, found);
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A field saved whole, made on a read that another writer's change came after: what they added stays, what either took out is gone, and where
/// both set one value the later save stands. Sent twice, it lands once.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_field_saved_whole_keeps_what_was_written_since_it_was_read() {
    let f = Fixture::new().await;
    let hero = |photos: &[(&str, Value)]| {
        let (raws, pins): (Vec<_>, Vec<_>) = photos.iter().cloned().unzip();
        json!({"raws": raws, "rawPins": pins, "looks": [{"id": "default", "name": "Default", "prompt": "", "takes": []}]})
    };
    let cut = |clips: Value| json!({"tracks": [{"clips": clips}]});
    let plain = |names: &[&'static str]| hero(&names.iter().map(|name| (*name, Value::Null)).collect::<Vec<_>>());
    let bare = |names: &[&'static str]| { let mut hero = plain(names); hero.as_object_mut().unwrap().remove("rawPins"); hero };
    let pin = |of: char| json!({"sha256": format!("sha256:{}", of.to_string().repeat(64))});
    edit(&f.a, |_, written| {
        written.stamp_vocab();
        written.boxes[0].set("tool", json!("qwen-image-2/image"));
        for (name, tool, fields) in [("cut", "cozy/edit", json!({"tracks": [{"clips": []}]})), ("hero", "", json!({"node_kind": "image", "character": plain(&[])}))] {
            written.added(name, tool, fields.as_object().unwrap()).unwrap();
        }
    });
    let a = calcifer(&f, "ca", &f.a).await;
    // Of the box, of a draft of it that isn't open, of that one open, and closed again.
    for way in ["box", "closed", "open", "closed again"] {
    for (name, tool) in [("one", "qwen-image-2/image"), ("cut", "cozy/edit")] {
        if way == "closed" { assert_eq!(ask("PUT", &a, &format!("assets/{name}/drafts/other"), json!({"tool": tool, "fields": {}})).await.0, 200); }
        if way == "open" { assert_eq!(ask("PATCH", &a, &format!("assets/{name}/drafts/other"), json!({"active": true})).await.0, 200); }
        if way == "closed again" { assert_eq!(ask("PATCH", &a, &format!("assets/{name}/drafts/other"), json!({"active": false})).await.0, 200); }
    }
    let at = |name: &str| if way == "box" { format!("assets/{name}") } else { format!("assets/{name}/drafts/other") };
    let read = async |name: &str, field: &str| {
        let said: Value = serde_json::from_str(&ask("POST", &a, "read", json!({"names": [name]})).await.1).unwrap();
        let found = &said["found"][0];
        let fields = if way.starts_with("closed") { &found["drafts"]["takes"].as_array().unwrap().iter().find(|draft| draft["id"] == "other").unwrap()["fields"] } else { &found["fields"] };
        (fields[field].clone(), said["heads"].clone())
    };
    let save = async |name: &str, body: Value| {
        let (status, said) = ask("PATCH", &a, &at(name), body).await;
        assert_eq!(status, 200, "{name}: {said}");
        serde_json::from_str::<Value>(&said).unwrap()
    };
    let as_read = |field: &str, value: Value| if field == "character" { crate::project::character::listed(value) } else { value };
    let nowhere = json!(["0".repeat(64)]);
    // The page says `1` for the `1.0` that `cozy apply` wrote.
    let of_the_page = |names: &[&str]| names.iter().map(|name| json!({"ref": name, "strength": 1})).collect::<Value>();
    for (name, field, was, theirs, mine, right) in [
        ("hero", "character", plain(&["<n1>", "<n2>", "<n3>"]), plain(&["<n1>", "<n2>", "<n3>", "<hat>"]), plain(&["<n2>", "<n3>"]), plain(&["<n2>", "<n3>", "<hat>"])),
        ("hero", "character", plain(&["<n1>", "<n2>", "<n3>"]), plain(&["<n1>", "<n3>"]), plain(&["<n2>", "<n3>"]), plain(&["<n3>"])),
        ("hero", "character", plain(&["<n1>", "<n2>"]), bare(&["<n1>", "<n2>", "<hat>"]), plain(&["<n2>"]), plain(&["<n2>", "<hat>"])),
        ("hero", "character", plain(&["<n1>"]), plain(&[]), plain(&["<n1>", "<hat>"]), plain(&["<hat>"])),
        ("hero", "character", plain(&["<n1>"]), plain(&["<n1>", "<n2>"]), plain(&[]), plain(&["<n2>"])),
        ("hero", "character", plain(&["<n1>"]), plain(&[]), plain(&[]), plain(&[])),
        ("hero", "character",
            hero(&[("<n1.1>", pin('a')), ("<n2>", json!(null)), ("<n3>", json!(null))]),
            hero(&[("<n4.2>", pin('d')), ("<n1.1>", pin('a')), ("<n2>", json!(null)), ("<n3>", json!(null)), ("<n5.1>", pin('e'))]),
            hero(&[("<n1.1>", pin('a')), ("<n3>", json!(null)), ("<n6.1>", pin('f'))]),
            hero(&[("<n4.2>", pin('d')), ("<n1.1>", pin('a')), ("<n3>", json!(null)), ("<n6.1>", pin('f')), ("<n5.1>", pin('e'))])),
        ("one", "lora", json!(null), loras(&["b"]), of_the_page(&["a"]), of_the_page(&["a", "b"])),
        ("one", "lora", loras(&["a"]), loras(&["a", "b"]), json!(null), of_the_page(&["b"])),
        ("one", "lora", loras(&["a"]), json!(null), of_the_page(&["a", "b"]), of_the_page(&["b"])),
        ("one", "images", json!(["<a>", "<b>", "<c>"]), json!(["<a>", "<c>"]), json!(["<a>", "<b>", "<c>", "<d>"]), json!(["<a>", "<c>", "<d>"])),
        ("one", "images", json!(["<a>"]), json!(["<b>"]), json!(["<c>"]), json!(["<c>", "<b>"])),
        ("one", "aspect_ratio", json!("1:1"), json!("4:3"), json!("16:9"), json!("16:9")),
        ("cut", "timeline", cut(json!([{"clip": "<a>"}, {"clip": "<b>"}])), cut(json!([{"clip": "<a>"}, {"clip": "<b>", "out": 9}])), cut(json!([{"clip": "<a>"}, {"clip": "<b>"}, {"clip": "<c>"}])),
            cut(json!([{"clip": "<a>"}, {"clip": "<b>", "out": 9}, {"clip": "<c>"}]))),
        ("cut", "timeline", cut(json!([{"clip": "<a>"}, {"clip": "<b>"}])), cut(json!([{"clip": "<b>"}, {"clip": "<d>"}])), cut(json!([{"clip": "<a>"}, {"clip": "<b>", "in": 3}])),
            cut(json!([{"clip": "<b>", "in": 3}, {"clip": "<d>"}]))),
        // What either moved stays one, and goes where it was put.
        ("cut", "timeline", cut(json!([{"clip": "<a>"}, {"clip": "<b>"}])), cut(json!([{"clip": "<b>"}, {"clip": "<a>"}])), cut(json!([{"clip": "<a>", "out": 40}, {"clip": "<b>"}])),
            cut(json!([{"clip": "<b>"}, {"clip": "<a>", "out": 40}]))),
        ("cut", "timeline", cut(json!([{"clip": "<a>"}, {"clip": "<b>"}])), cut(json!([{"clip": "<b>"}, {"clip": "<a>"}])), cut(json!([{"clip": "<b>"}])), cut(json!([{"clip": "<b>"}]))),
        ("cut", "timeline", cut(json!([{"clip": "<a>"}, {"clip": "<b>"}, {"clip": "<c>"}])), cut(json!([{"clip": "<a>", "out": 40}, {"clip": "<b>"}, {"clip": "<c>"}, {"clip": "<d>"}])),
            cut(json!([{"clip": "<b>"}, {"clip": "<c>"}, {"clip": "<a>"}])), cut(json!([{"clip": "<b>"}, {"clip": "<c>"}, {"clip": "<a>", "out": 40}, {"clip": "<d>"}]))),
        ("cut", "timeline", cut(json!([{"clip": "<a>", "out": 9}, {"clip": "<a>", "in": 9}, {"clip": "<b>"}])), cut(json!([{"clip": "<a>", "in": 9}, {"clip": "<b>"}, {"clip": "<a>", "out": 9}])),
            cut(json!([{"clip": "<a>", "out": 5}, {"clip": "<a>", "in": 9}, {"clip": "<b>"}])), cut(json!([{"clip": "<a>", "in": 9}, {"clip": "<b>"}, {"clip": "<a>", "out": 5}]))),
        ("one", "images", json!(["<a>", "<b>"]), json!(["<b>", "<a>"]), json!(["<b>"]), json!(["<b>"])),
        // Where a clip begins and ends is one value.
        ("cut", "timeline", cut(json!([{"clip": "<a>", "out": 100}])), cut(json!([{"clip": "<a>", "in": 50, "out": 100}])), cut(json!([{"clip": "<a>", "out": 40}])), cut(json!([{"clip": "<a>", "out": 40}]))),
        ("one", "lora", loras(&["a", "b"]), json!([{"ref": "b", "strength": 0.4}]), of_the_page(&["a", "b", "c"]), json!([{"ref": "b", "strength": 0.4}, {"ref": "c", "strength": 1}])),
        // Added by both.
        ("one", "lora", json!(null), json!([{"ref": "a", "strength": 0.4}]), json!([{"ref": "a", "strength": 0.8}]), json!([{"ref": "a", "strength": 0.8}])),
    ] {
        // Whose photos they are is the box's own.
        if way != "box" && field == "character" { continue; }
        let case = format!("{way}: {name}'s {field}: {was} to {theirs} and {mine}");
        save(name, json!({"fields": {field: was}})).await;
        let (_, heads) = read(name, field).await;
        save(name, json!({"fields": {field: theirs}})).await;
        for _ in 0..2 {
            let said = save(name, json!({"fields": {field: mine}, "made_on": {field: heads}})).await;
            let right = as_read(field, right.clone());
            assert_eq!((&said["fields"][field], &read(name, field).await.0), (&right, &right), "{case}");
        }
        // As a page closes before the save that made it `was` is answered: it names that one, and has the heads from before it. That save was done, or never came.
        for done in [true, false] {
            let key = crate::project::new_key();
            save(name, json!({"fields": {field: if done { theirs.clone() } else { was.clone() }}})).await;
            let (_, before) = read(name, field).await;
            if done {
                let said = reqwest::Client::new().patch(format!("{}/{}", a.2, at(name))).header("idempotency-key", &key).json(&json!({"fields": {field: was}, "made_on": {field: before}})).send().await.unwrap();
                assert_eq!(said.status(), 200);
            }
            save(name, json!({"fields": {field: theirs}})).await;
            let first = if done { &was } else { &theirs };
            save(name, json!({"fields": {field: mine}, "made_on": {field: before}, "after": {"key": key, "fields": {field: first}}})).await;
            assert_eq!(read(name, field).await.0, as_read(field, right.clone()), "{case}, as the page closes, the save before it done: {done}");
        }
        // Made on what it's at, on heads nobody has, or on none, it's what was sent.
        for on in [read(name, field).await.1, nowhere.clone(), Value::Null] {
            let body = if on.is_null() { json!({"fields": {field: mine}}) } else { json!({"fields": {field: mine}, "made_on": {field: on}}) };
            save(name, body).await;
            assert_eq!(read(name, field).await.0, as_read(field, mine.clone()), "{case}");
            save(name, json!({"fields": {field: theirs}})).await;
        }
        let same = save(name, json!({"fields": {field: theirs}})).await;
        assert_eq!(same["etag"], same["was"], "{case}, said again");
        let changed = save(name, json!({"fields": {field: mine}})).await;
        assert!(field == "character" || changed["etag"] != same["etag"] && changed["was"] == same["etag"], "{case}: {changed}");
    }
    }
}

/// An Edit's draft with a timeline that isn't right can be put right while it's closed, and opened then.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_wrong_timeline_in_a_draft_can_be_put_right() {
    let f = Fixture::new().await;
    edit(&f.a, |_, written| { written.added("cut", "cozy/edit", json!({"tracks": [{"clips": []}]}).as_object().unwrap()).unwrap(); });
    let a = calcifer(&f, "ca", &f.a).await;
    let wrong = json!({"tracks": [{"clips": [{"clip": "<a>", "gain": 0.3}]}]});
    let right = json!({"tracks": [{"clips": [{"clip": "<a>"}]}]});
    assert_eq!(ask("PUT", &a, "assets/cut/drafts/other", json!({"tool": "cozy/edit", "fields": {"timeline": wrong}})).await.0, 200);
    let opens = async || ask("PATCH", &a, "assets/cut/drafts/other", json!({"active": true})).await;
    assert_ne!(opens().await.0, 200);
    let (status, said) = ask("PATCH", &a, "assets/cut/drafts/other", json!({"fields": {"timeline": right}})).await;
    assert_eq!((status, &serde_json::from_str::<Value>(&said).unwrap()["fields"]["timeline"]), (200, &right));
    let (status, said) = opens().await;
    assert_eq!(status, 200, "{said}");
}

/// A save made on what a page read before the draft was there is that draft's all the same: what the box said then was another draft's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_draft_newer_than_what_a_save_was_made_on_takes_it_whole() {
    for (opens, before) in [(true, true), (true, false), (false, true), (false, false)] {
        let (fox, lamps) = ("a red fox in the snow at dawn, soft light", "two brass lamps on a long workbench");
        let f = Fixture::new().await;
        edit(&f.a, |_, written| { written.boxes[0].set("tool", json!("qwen-image-2/image")); });
        let a = calcifer(&f, "ca", &f.a).await;
        let asks = async |method: &str, path: &str, body: Value| {
            let (status, said) = ask(method, &a, path, body).await;
            assert_eq!(status, 200, "{said}");
            serde_json::from_str::<Value>(&said).unwrap()
        };
        let draft = |words: &str, shape: &str, active: bool| json!({"tool": "qwen-image-2/image", "fields": {"prompt": words, "aspect_ratio": shape}, "active": active});
        asks("PATCH", "assets/one", json!({"fields": {"prompt": fox, "aspect_ratio": "16:9"}})).await;
        if before { asks("PUT", "assets/one/drafts/a", draft(fox, "16:9", true)).await; }
        let heads = asks("POST", "read", json!({"names": ["one"]})).await["heads"].clone();
        asks("PUT", "assets/one/drafts/b", draft(lamps, "1:1", false)).await;
        if opens { asks("PATCH", "assets/one/drafts/b", json!({"active": true})).await; }
        asks("PATCH", "assets/one/drafts/b", json!({"fields": {"aspect_ratio": "16:9"}, "made_on": {"aspect_ratio": heads}})).await;
        asks("PATCH", "assets/one/drafts/b", json!({"typed": {"heads": heads, "fields": {"prompt": [{"at": lamps.len(), "delete": 0, "insert": " at dusk"}]}}})).await;
        let read = asks("POST", "read", json!({"names": ["one"]})).await;
        let found = &read["found"][0];
        let fields = if opens { &found["fields"] } else { &found["drafts"]["takes"].as_array().unwrap().iter().find(|draft| draft["id"] == "b").unwrap()["fields"] };
        assert_eq!((&fields["aspect_ratio"], &fields["prompt"]), (&json!("16:9"), &json!(format!("{lamps} at dusk"))), "opened: {opens}, another open before: {before}");
    }
}

/// Two computers each change the photos of one Character and sync: each photo keeps its own pin, what either took out is gone, and it can be
/// saved. As two lists, two of three photos without pins taken out left one photo and two pins, and no save went through any more (cl-1687).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_computers_change_the_photos_of_a_character() {
    let pin = |of: char| json!({"sha256": format!("sha256:{}", of.to_string().repeat(64))});
    let hero = |photos: &[(&str, Value)]| {
        let (raws, pins): (Vec<_>, Vec<_>) = photos.iter().cloned().unzip();
        json!({"raws": raws, "rawPins": pins, "looks": [{"id": "default", "name": "Default", "prompt": "", "takes": []}]})
    };
    let (n1, n2, n3) = (("<n1>", Value::Null), ("<n2>", Value::Null), ("<n3>", Value::Null));
    let (p1, p2, p3, p4) = (("<n1.1>", pin('a')), ("<n2.1>", pin('b')), ("<n3.2>", pin('c')), ("<n4.1>", pin('d')));
    for (start, one, other, right) in [
        (vec![n1.clone(), n2.clone(), n3.clone()], vec![n2.clone(), n3.clone()], vec![n1.clone(), n3.clone()], vec![n3.clone()]),
        (vec![p1.clone(), n2.clone(), n3.clone()], vec![p1.clone(), n3.clone()], vec![p1.clone(), n2.clone()], vec![p1.clone()]),
        (vec![n1.clone(), n2.clone(), p3.clone()], vec![n2.clone(), p3.clone()], vec![n1.clone(), n2.clone(), p3.clone(), p4.clone()], vec![n2.clone(), p3.clone(), p4.clone()]),
        (vec![p1.clone(), p2.clone()], vec![p2.clone()], vec![p1.clone(), p2.clone(), p3.clone()], vec![p2.clone(), p3.clone()]),
        (vec![n1.clone(), n2.clone()], vec![n1.clone(), n2.clone(), p3.clone()], vec![p4.clone(), n1.clone(), n2.clone()], vec![p4.clone(), n1.clone(), n2.clone(), p3.clone()]),
    ] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| {
            written.stamp_vocab();
            written.added("hero", "", json!({"node_kind": "image", "character": hero(&start)}).as_object().unwrap()).unwrap();
        });
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        for (of, photos) in [(&a, &one), (&b, &other)] {
            let (status, said) = ask("PATCH", of, "assets/hero", json!({"fields": {"character": hero(photos)}})).await;
            assert_eq!(status, 200, "{said}");
        }
        for of in [&a, &b, &a] {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
        let right = crate::project::character::listed(hero(&right));
        for of in [&a, &b] {
            let is = names::opened(&of.1).written.get("hero").unwrap().get("character").cloned().unwrap();
            assert_eq!(is, right);
            let mut next = is.clone();
            next["looks"][0]["prompt"] = json!("in the rain");
            let (status, said) = ask("PATCH", of, "assets/hero", json!({"fields": {"character": next}})).await;
            assert_eq!(status, 200, "{said}");
        }
    }
}

/// A photo is added, and the next edit puts another one in its place. Of the first edit nothing is left to take back, and Undo says so, for
/// photos with pins and without.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn undo_of_a_photo_that_is_gone_already_does_nothing() {
    let hero = |photos: &[&str]| {
        let pins: Vec<_> = photos.iter().map(|photo| if photo.contains('.') { json!({"sha256": format!("sha256:{}", "a".repeat(64))}) } else { Value::Null }).collect();
        json!({"raws": photos, "rawPins": pins, "looks": [{"id": "default", "name": "Default", "prompt": "", "takes": []}]})
    };
    for [first, added, other] in [["<a>", "<x>", "<b>"], ["<a.1>", "<x.1>", "<b.1>"]] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| {
            written.stamp_vocab();
            written.added("hero", "", json!({"node_kind": "image", "character": hero(&[first])}).as_object().unwrap()).unwrap();
        });
        let a = calcifer(&f, "ca", &f.a).await;
        let mut edits = vec![];
        for photos in [[first, added], [first, other]] {
            let (status, said) = ask("PATCH", &a, "assets/hero", json!({"fields": {"character": hero(&photos)}})).await;
            assert_eq!(status, 200, "{said}");
            edits.push(history(&a).await.undo);
        }
        let (status, said) = ask("POST", &a, "history/undo", json!({"entry": edits[0]})).await;
        assert!(status == 409 && said.contains("hero's character changed since"), "{status}: {said}");
        assert_eq!(history(&a).await.undo, edits[1]);
    }
}

/// Only the document keeps pins by photo: what a client sends so goes past the check of `rawPins`, and isn't taken.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_client_sends_no_pins_by_photo() {
    let looks = json!([{"id": "default", "name": "Default", "prompt": "", "takes": []}]);
    let f = Fixture::new().await;
    edit(&f.a, |_, written| {
        written.stamp_vocab();
        written.added("hero", "", json!({"node_kind": "image", "character": {"raws": ["<n1.1>"], "looks": looks}}).as_object().unwrap()).unwrap();
    });
    let a = calcifer(&f, "ca", &f.a).await;
    let mut sent = json!({"raws": ["<n1.1>"], "pins": {"<n1.1>": {"sha256": "nonsense"}}, "looks": looks});
    for _ in 0..2 {
        let (status, said) = ask("PATCH", &a, "assets/hero", json!({"fields": {"character": sent}})).await;
        assert_eq!(status, 200, "{said}");
        sent = names::opened(&a.1).written.get("hero").unwrap().get("character").cloned().unwrap();
        assert_eq!(sent, json!({"raws": ["<n1.1>"], "looks": looks}));
    }
}

/// Each computer adds a box of the same name and a photo of its own one to a Character, and one of the boxes is called anew as they sync. The
/// photo goes with the new name, and so does its pin.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pin_follows_its_photo_to_a_new_name() {
    let pin = json!({"sha256": format!("sha256:{}", "a".repeat(64))});
    let looks = json!([{"id": "default", "name": "Default", "prompt": "", "takes": []}]);
    let f = Fixture::new().await;
    edit(&f.a, |_, written| {
        written.stamp_vocab();
        for hero in ["hero", "rival"] {
            written.added(hero, "", json!({"node_kind": "image", "character": {"raws": [], "looks": looks}}).as_object().unwrap()).unwrap();
        }
    });
    f.replicas().await;
    let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
    let mut photos = vec![];
    for (of, hero) in [(&a, "hero"), (&b, "rival")] {
        let (status, said) = ask("POST", of, "assets", json!({"name": "photo", "tool": "", "fields": {"text": "x"}})).await;
        assert!((200..300).contains(&status), "{said}");
        photos.push((hero, names::opened(&of.1).written.get("photo").unwrap().id.clone()));
        let (status, said) = ask("PATCH", of, &format!("assets/{hero}"), json!({"fields": {"character": {"raws": ["<photo.1>"], "rawPins": [pin], "looks": looks}}})).await;
        assert_eq!(status, 200, "{said}");
    }
    for of in [&a, &b, &a] {
        f.sync_open(&of.1, &of.0).await.unwrap();
    }
    for of in [&a, &b] {
        let is = names::opened(&of.1).written;
        let called = |id: &str| is.boxes.iter().find(|held| held.id == id).unwrap().name.clone();
        assert_ne!(called(&photos[0].1), called(&photos[1].1));
        for (hero, id) in &photos {
            let hero = is.get(hero).unwrap().get("character").unwrap();
            assert_eq!((&hero["raws"], &hero["rawPins"]), (&json!([format!("<{}.1>", called(id))]), &json!([pin])));
        }
    }
}

/// Which takes the cards show is the view of who sits here (cl-1711): no edit of the project, so nothing for Undo, and no other computer gets it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_the_cards_show_is_no_edit_and_stays_on_its_computer() {
    let f = Fixture::new().await;
    f.replicas().await;
    let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
    let (status, said) = ask("POST", &a, "assets", json!({"name": "note", "tool": "", "fields": {"text": "x"}})).await;
    assert!((200..300).contains(&status), "{said}");
    let project = async || (names::opened(&a.1).seq, ask("GET", &a, "history?limit=200", Value::Null).await.1);
    let viewed = async |of: &Computer| serde_json::from_str::<Value>(&ask("GET", of, "view", Value::Null).await.1).unwrap()["viewed"].clone();
    let before = project().await;
    let (status, said) = ask("PATCH", &a, "view", json!({"viewed": ["a-take"]})).await;
    assert_eq!(status, 200, "{said}");
    assert_eq!(project().await, before);
    for of in [&a, &b, &a] {
        f.sync_open(&of.1, &of.0).await.unwrap();
    }
    assert!(names::opened(&b.1).written.get("note").is_some());
    // The rest of the view is saved by itself, and leaves this as it is.
    assert_eq!(ask("PATCH", &a, "view", json!({"selection": ["note"]})).await.0, 200);
    assert_eq!((viewed(&a).await, viewed(&b).await), (json!(["a-take"]), json!([])));
}
