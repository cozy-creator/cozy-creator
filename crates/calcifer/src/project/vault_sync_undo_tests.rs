//! Undo and Redo on computers that edit one project apart and sync now and then (cl-1572, cl-1583).
use super::*;
use api::calcifer::project::{History, HistoryStepped};
use serde_json::{Value, json};

/// A computer: the project open in a Calcifer of its own, its folder, and where it answers.
type Computer = (Arc<crate::project::Project>, PathBuf, String);

async fn ask(method: &str, of: &Computer, path: &str, body: Value) -> (u16, String) {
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

/// Both replace the same words, and then both edits are undone. Each brings back what it took out itself, so the words are there twice:
/// better than to lose any, and Redo still gets back to what was merged.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn words_that_both_replaced_come_back_from_each() {
    let f = Fixture::new().await;
    edit(&f.a, |_, written| {
        written.stamp_vocab();
        written.boxes[0].set("description", json!("x"));
    });
    f.replicas().await;
    let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
    for (of, words) in [(&a, "A"), (&b, "B")] {
        assert_eq!(ask("PATCH", of, "assets/one", json!({"fields": {"description": words}})).await.0, 200);
    }
    for of in [&a, &b, &a] {
        f.sync_open(&of.1, &of.0).await.unwrap();
    }
    let words = || names::opened(&a.1).written.boxes[0].get("description").cloned().unwrap();
    let merged = words();
    assert!([json!("AB"), json!("BA")].contains(&merged), "{merged}");
    let mut steps = vec![];
    for way in ["undo", "undo", "redo", "redo"] {
        assert_eq!(ask("POST", &a, &format!("history/{way}"), json!({})).await.0, 200);
        steps.push(words());
    }
    let [one, none, again, all] = &steps[..] else { unreachable!() };
    assert!(["Ax", "xA", "Bx", "xB"].iter().any(|words| one == words), "{one}");
    assert_eq!((none, again, all), (&json!("xx"), one, &merged));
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

struct Dice(u64);

impl Dice {
    fn roll(&mut self, sides: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % sides.max(1)
    }
}

/// One edit of any kind on `of`, `letter` its own.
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
    match dice.roll(16) {
        0..=3 => {
            let mut to = words;
            to.insert(dice.roll(to.len() + 1), letter);
            set("description", json!(to.iter().collect::<String>())).await;
        }
        4..=5 if !words.is_empty() => {
            let mut to = words;
            to.remove(dice.roll(to.len()));
            set("description", json!(to.iter().collect::<String>())).await;
        }
        6 => set("description", json!(format!("{letter} instead"))).await,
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
        12 => drop(ask("POST", of, &format!("{at}/versions"), json!({"source": files[dice.roll(files.len())]})).await),
        13 if !takes.is_empty() => drop(ask("DELETE", of, &format!("{at}/versions/{}", takes[dice.roll(takes.len())]), Value::Null).await),
        14 => drop(ask("DELETE", of, &at, Value::Null).await),
        _ => drop(ask("POST", of, "rename", json!({"from": held.name, "to": format!("name_{}", letter as u32 - 0x4E00)})).await),
    }
}

/// What an entry brought and took out, as the computer it was made on saw it.
#[derive(Default)]
struct Own {
    brought: BTreeSet<String>,
    took: BTreeSet<String>,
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

/// Undo of one entry brings back only what that entry took out, and takes out only what it brought. With a box that comes back comes what's
/// in it, but for what an edit that stands took out of it.
fn wrong_step(entry: &str, (was, is): (&BTreeMap<String, Value>, &BTreeMap<String, Value>), own: &BTreeMap<String, Own>, stands: &BTreeSet<String>) -> Option<String> {
    let none = Own::default();
    let made = own.get(entry).unwrap_or(&none);
    let taken_out = |piece: &str| own.iter().any(|(by, held)| by != entry && !held.whole && stands.contains(by) && held.took.contains(piece));
    let (before, after) = (pieces(was), pieces(is));
    let came: Vec<_> = after.difference(&before).filter(|piece| !made.took.contains(*piece) && (is.len() <= was.len() || taken_out(piece))).collect();
    let lost: Vec<_> = before.difference(&after).filter(|piece| is.len() >= was.len() && !made.brought.contains(*piece)).collect();
    (!came.is_empty() || !lost.is_empty()).then(|| format!("came {came:?} lost {lost:?}"))
}

/// One project, two or three computers, `seed`'s edits and syncs. What went wrong, if anything did.
async fn run(seed: u64) -> Vec<String> {
    let mut dice = Dice(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let f = Fixture::new().await;
    edit(&f.a, |_, written| {
        written.stamp_vocab();
        written.boxes[0].set("tool", json!("qwen-image-2/image"));
        written.boxes[0].set("description", json!("start."));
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
                any_edit(of, &mut dice, char::from_u32(0x4E00 + step).unwrap(), &files).await;
                let (is, now) = (seen(of), history(of).await);
                if let Some(made) = now.entries.first().filter(|made| before.entries.iter().all(|held| held.id != made.id)) {
                    let (old, new) = (pieces(&was), pieces(&is));
                    own.insert(made.id.clone(), Own { brought: new.difference(&old).cloned().collect(), took: old.difference(&new).cloned().collect(), whole: is.len() < was.len() });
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
                let was = seen(of);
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
                    if let Some(what) = wrong_step(&entry.id, (&was, &is), &own, &stands) {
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
    // Of 256, some that also caught mistakes in this rule's own code: takes that a sync renumbered, a box that was there under another name,
    // and boxes that both computers deleted.
    for seed in [22, 64, 86, 142, 151, 164, 193, 195] {
        let found = run(seed).await;
        if !found.is_empty() {
            wrong.insert(seed, found);
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
