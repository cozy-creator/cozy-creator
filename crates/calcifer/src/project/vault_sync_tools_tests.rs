//! Two computers change a box's model and its settings apart, and then sync (cl-1738).
use super::{*, texts::save, undo::{Dice, ask}};
use serde_json::{Map, Value, json};

const KLEIN: &str = "flux.3-klein/image";
const H3: &str = "minimax-h3-image/generate";
const QWEN: &str = "qwen-image-2/image";

/// One edit of box `name` on the computer at `dir`: each of `fields` set, a null taken out.
fn set(dir: &FsPath, name: &str, fields: Value) {
    edit(dir, |_, written| {
        if !written.boxes.iter().any(|held| held.name == name) {
            written.boxes.push(crate::project::written::Boxed { id: crate::project::new_key(), name: name.to_owned(), fields: vec![], at: None });
        }
        let held = written.boxes.iter_mut().find(|held| held.name == name).unwrap();
        fields.as_object().unwrap().iter().for_each(|(field, value)| held.set(field, value.clone()));
    });
}

fn fields(dir: &FsPath, name: &str) -> Map<String, Value> {
    names::opened(dir).written.boxes.iter().find(|held| held.name == name).unwrap().map()
}

/// What `dir` tells of box `name`.
fn told(dir: &FsPath, name: &str) -> Vec<String> {
    names::opened(dir).conflicts.iter().filter(|told| told.contains(&format!(" of {name} "))).cloned().collect()
}

fn loras(names: &[&str]) -> Value {
    names.iter().map(|name| json!({"ref": name, "strength": 1.0})).collect()
}

/// The project of the first of `dirs` once it has what the others changed, all at once.
fn merged(dirs: &[&FsPath]) -> crate::project::crdt::Document {
    let read = |dir: &FsPath| db::read_sync_snapshot(&dir.join(db::DB)).unwrap().doc;
    let others: Vec<_> = dirs[1..].iter().map(|dir| read(dir).doc.save()).collect();
    let mut doc = read(dirs[0]);
    doc.merge_incremental(&others).unwrap();
    let sides = doc.doc.get_heads();
    assert_eq!(sides.len(), dirs.len());
    doc.settle_names(&sides).unwrap();
    doc.settle_boxes(&sides).unwrap();
    doc
}

/// Both gave the box another model, each its settings around it in another order: all of them come from one side, on every computer, and one
/// warning has what the other side had.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn settings_go_with_the_model_that_stands() {
    for b_first in [false, true] {
        let f = Fixture::new().await;
        set(&f.a, "shot", json!({"tool": KLEIN, "node_kind": "image", "aspect_ratio": "1:1", "seed": 1, "lora": loras(&["x/base"]), "images": ["<one>"], "steps": 4, "negative_prompt": "no rain at all", "description": "a card"}));
        f.replicas().await;
        for (dir, steps) in [
            (&f.a, [json!({"aspect_ratio": "16:9"}), json!({"seed": 2, "negative_prompt": "no rain and no fog"}), json!({"lora": loras(&["x/base", "x/of-h3"])}), json!({"tool": H3, "node_kind": "video", "steps": null, "turbo": true})]),
            (&f.b, [json!({"tool": QWEN, "images": null, "negative_prompt": null}), json!({"lora": loras(&["x/of-qwen"])}), json!({"seed": 3}), json!({"aspect_ratio": "4:3", "description": "b's card"})]),
        ] {
            steps.into_iter().for_each(|step| set(dir, "shot", step));
        }
        let (mut of_a, mut of_b) = (fields(&f.a, "shot"), fields(&f.b, "shot"));
        // What isn't the model's goes by itself: only B changed it.
        [&mut of_a, &mut of_b].map(|of| of.insert("description".into(), json!("b's card")));
        // Two that merge the same apart write the same.
        assert_eq!(merged(&[&f.a, &f.b]).heads(), merged(&[&f.b, &f.a]).heads());
        for dir in if b_first { [&f.b, &f.a, &f.b] } else { [&f.a, &f.b, &f.a] } {
            f.sync(dir).await;
        }
        let c = f.home.path().join("C");
        f.clone_to(&c).await;
        let is = fields(&f.a, "shot");
        let (stands, other, words) = if is["tool"] == json!(H3) {
            (&of_a, &of_b, ["The other had `qwen-image-2/image`", "`aspect_ratio` 4:3", "`lora` x/of-qwen", "`seed` 3"].to_vec())
        } else {
            (&of_b, &of_a, ["The other had `minimax-h3-image/generate`", "`aspect_ratio` 16:9", "`negative_prompt` no rain and no fog", "x/of-h3", "`turbo` true"].to_vec())
        };
        assert_eq!(is, *stands, "B first {b_first}, other {other:?}");
        for dir in [&f.a, &f.b, &c] {
            assert_eq!(fields(dir, "shot"), is);
            let told = told(dir, "shot");
            assert!(told.len() == 1 && words.iter().all(|word| told[0].contains(word)), "{told:#?}");
        }
        // It ends once one of what it names is changed.
        set(&f.b, "shot", json!({"seed": 9}));
        assert!(told(&f.b, "shot").is_empty(), "{:?}", told(&f.b, "shot"));
    }
}

/// Only one gave the box another model: the other's change stays where the new model has the field, and is told of where it hasn't.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_setting_changed_beside_a_change_of_model() {
    let start = json!({"tool": KLEIN, "aspect_ratio": "1:1", "seed": 1, "lora": loras(&["x/one", "x/two"]), "images": ["<one>"], "guidance": 3, "negative_prompt": "no rain at all"});
    let cases = [
        // The new model has the field and its change left it alone.
        ("ratio", json!({"tool": H3}), json!({"aspect_ratio": "4:3"}), json!({"aspect_ratio": "4:3"}), None),
        ("photo", json!({"tool": H3}), json!({"images": ["<one>", "<two>"]}), json!({"images": ["<one>", "<two>"]}), None),
        ("lora", json!({"tool": H3}), json!({"lora": loras(&["x/one", "x/two", "x/three"])}), json!({"lora": loras(&["x/one", "x/two", "x/three"])}), None),
        ("first_photo", json!({"tool": H3}), json!({"sources": ["<one>"]}), json!({"sources": ["<one>"]}), None),
        ("first_value", json!({"tool": H3}), json!({"megapixels": 2}), json!({"megapixels": 2}), None),
        ("unset", json!({"tool": H3}), json!({"guidance": null, "images": null}), json!({"guidance": null, "images": null}), None),
        // It changed it too.
        ("both", json!({"tool": H3, "aspect_ratio": "16:9"}), json!({"aspect_ratio": "4:3"}), json!({"aspect_ratio": "16:9"}), Some("`aspect_ratio` 4:3")),
        ("loras", json!({"tool": H3, "lora": loras(&["x/two"])}), json!({"lora": loras(&["x/one", "x/two", "x/three"])}), json!({"lora": loras(&["x/two"])}), Some("x/three")),
        // It hasn't the field.
        ("gone", json!({"tool": H3, "guidance": null}), json!({"guidance": 7}), json!({"guidance": null}), Some("`guidance` 7")),
        ("photos", json!({"tool": H3, "images": null}), json!({"images": ["<one>", "<two>"]}), json!({"images": null}), Some("<two>")),
        ("words_gone", json!({"tool": H3, "negative_prompt": null}), json!({"negative_prompt": "no rain and no fog"}), json!({"negative_prompt": null}), Some("`negative_prompt` no rain and no fog")),
        ("words", json!({"tool": H3}), json!({"negative_prompt": "no rain and no fog"}), json!({"negative_prompt": "no rain and no fog"}), None),
        // Another release is the same model.
        ("release", json!({"tool": "flux.3-klein/image@1.2.0"}), json!({"aspect_ratio": "4:3"}), json!({"aspect_ratio": "4:3"}), None),
    ];
    for b_first in [false, true] {
        let f = Fixture::new().await;
        cases.iter().for_each(|(name, ..)| set(&f.a, name, start.clone()));
        f.replicas().await;
        for (name, on_a, on_b, ..) in &cases {
            // Written last on B, so that its operations have the higher numbers.
            set(&f.a, name, on_a.clone());
            set(&f.b, name, json!({"seed": 5}));
            set(&f.b, name, on_b.clone());
        }
        for dir in if b_first { [&f.b, &f.a, &f.b] } else { [&f.a, &f.b, &f.a] } {
            f.sync(dir).await;
        }
        for (name, on_a, _, right, words) in &cases {
            let is = fields(&f.a, name);
            assert_eq!(fields(&f.b, name), is, "{name}");
            for (field, value) in right.as_object().unwrap().iter().chain([(&"tool".to_owned(), &on_a["tool"]), (&"seed".to_owned(), &json!(5))]) {
                assert_eq!(is.get(field).unwrap_or(&Value::Null), value, "{name}, {field}, B first {b_first}: {:?}", told(&f.a, name));
            }
            for dir in [&f.a, &f.b] {
                let told = told(dir, name);
                assert!(match words { None => told.is_empty(), Some(words) => told.len() == 1 && told[0].contains(words) }, "{name}: {told:#?}");
            }
        }
    }
}

/// One goes on without knowing of the decision: what it changes stands, though the decision put the values again; and what's told of stays so.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_made_before_hearing_of_the_decision_stands() {
    let f = Fixture::new().await;
    set(&f.a, "shot", json!({"tool": KLEIN, "aspect_ratio": "1:1", "seed": 1}));
    f.replicas().await;
    let c = f.home.path().join("C");
    f.clone_to(&c).await;
    set(&f.a, "shot", json!({"tool": H3, "aspect_ratio": "16:9", "seed": 2}));
    set(&f.b, "shot", json!({"tool": QWEN, "aspect_ratio": "4:3", "seed": 3}));
    f.sync(&f.a).await;
    f.sync(&f.b).await;
    let stands = fields(&f.b, "shot")["tool"].clone();
    let (lost, lost_seed) = if stands == json!(H3) { (QWEN, 3) } else { (H3, 2) };
    // A changes the format, and the third the seed, both without knowing.
    set(&f.a, "shot", json!({"aspect_ratio": "21:9"}));
    set(&c, "shot", json!({"seed": 7}));
    names::settled(&f, &[&f.a, &f.b, &c]).await;
    let is = fields(&f.a, "shot");
    assert_eq!([&fields(&f.b, "shot"), &fields(&c, "shot")], [&is, &is]);
    assert_eq!(is["tool"], stands);
    // A's own model stands, or it's the other's with all that goes with it.
    assert_eq!(is["aspect_ratio"], json!(if stands == json!(H3) { "21:9" } else { "4:3" }));
    let told = told(&f.a, "shot");
    assert!(told.iter().any(|told| told.contains(&format!("The other had `{lost}`")) && told.contains(&format!("`seed` {lost_seed}"))), "{told:#?}");
    assert!(!told.iter().any(|told| told.contains("set `aspect_ratio` of shot")), "{told:#?}");
    // With one model on all, a value that one alone changed is that one's, whatever was put again before.
    set(&f.b, "shot", json!({"aspect_ratio": "3:2"}));
    set(&f.b, "shot", json!({"aspect_ratio": is["aspect_ratio"]}));
    set(&f.a, "shot", json!({"aspect_ratio": "2:3"}));
    names::settled(&f, &[&f.b, &f.a, &c]).await;
    assert_eq!(fields(&c, "shot")["aspect_ratio"], json!("2:3"));
}

/// A list that a decision put as a new one, and what the side whose model stands does in its old one before it hears of that.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_list_changed_before_hearing_of_the_decision() {
    let at = |rows: &[(&str, f64)]| rows.iter().map(|(name, strength)| json!({"ref": name, "strength": strength})).collect::<Value>();
    let (base, h3) = (("x/base", 1.0), ("x/of-h3", 1.0));
    // What A changes without knowing, what B does knowing, what both have in the end, and what's told of.
    let cases = [
        ("one_more", json!({"lora": at(&[base, h3, ("x/more", 1.0)])}), json!({}), json!({"lora": at(&[base, h3, ("x/more", 1.0)])}), None),
        ("strength", json!({"lora": at(&[("x/base", 0.5), h3])}), json!({}), json!({"lora": at(&[("x/base", 0.5), h3])}), None),
        ("less", json!({"lora": at(&[h3])}), json!({}), json!({"lora": at(&[h3])}), None),
        ("none", json!({"lora": null}), json!({}), json!({"lora": null}), None),
        ("photo", json!({"images": ["<one>", "<two>"]}), json!({}), json!({"images": ["<one>", "<two>"]}), None),
        ("no_photo", json!({"images": null}), json!({}), json!({"images": null}), None),
        ("untouched", json!({"seed": 7}), json!({"lora": at(&[base, h3, ("x/late", 1.0)])}), json!({"lora": at(&[base, h3, ("x/late", 1.0)])}), None),
        ("both", json!({"lora": at(&[("x/base", 0.5), h3])}), json!({"lora": at(&[("x/base", 0.7), h3])}), Value::Null, Some("The other had `lora` x/base (0.")),
    ];
    let f = Fixture::new().await;
    cases.iter().for_each(|(name, ..)| set(&f.a, name, json!({"tool": KLEIN, "lora": at(&[base]), "images": ["<one>"]})));
    f.replicas().await;
    // The most operations are on A, so its models stand.
    (0..80).for_each(|step| set(&f.a, "one", json!({"seed": step})));
    for (name, ..) in &cases {
        set(&f.a, name, json!({"tool": H3, "lora": at(&[base, h3])}));
        set(&f.b, name, json!({"tool": QWEN, "lora": at(&[]), "images": null}));
    }
    f.sync(&f.a).await;
    f.sync(&f.b).await;
    for (name, on_a, on_b, ..) in &cases {
        assert_eq!([&fields(&f.b, name)["tool"], &fields(&f.b, name)["lora"]], [&json!(H3), &at(&[base, h3])], "{name}");
        set(&f.a, name, on_a.clone());
        if *on_b != json!({}) {
            set(&f.b, name, on_b.clone());
        }
    }
    names::settled(&f, &[&f.a, &f.b]).await;
    // `1` and `1.0` are one number.
    let whole = |value: &Value| value.to_string().replace(".0", "");
    for (name, _, _, right, words) in &cases {
        let is = fields(&f.a, name);
        assert_eq!((&fields(&f.b, name), &is["tool"]), (&is, &json!(H3)), "{name}");
        for (field, value) in right.as_object().into_iter().flatten() {
            assert_eq!(whole(is.get(field).unwrap_or(&Value::Null)), whole(value), "{name}, {field}");
        }
        if let Some(words) = words {
            assert!([0.5, 0.7].iter().any(|strength| whole(&is["lora"]) == whole(&at(&[("x/base", *strength), h3]))), "{name}: {is:?}");
            assert!(told(&f.a, name).iter().any(|told| told.contains(words)), "{name}: {:#?}", told(&f.a, name));
        }
    }
}

/// A LoRA that one side took out and the model that stands has: it comes back, and in no order of syncing twice.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lora_that_comes_back_is_there_once() {
    for order in [[0, 1, 2], [2, 1, 0], [1, 2, 0]] {
        let f = Fixture::new().await;
        set(&f.a, "shot", json!({"tool": KLEIN, "lora": loras(&["x/one", "x/two"])}));
        f.replicas().await;
        let c = f.home.path().join("C");
        f.clone_to(&c).await;
        let dirs = [&f.a, &f.b, &c];
        set(&f.a, "shot", json!({"tool": H3, "lora": loras(&["x/one", "x/two", "x/of-h3"])}));
        set(&f.b, "shot", json!({"tool": QWEN, "lora": loras(&["x/two"])}));
        set(&c, "shot", json!({"lora": loras(&["x/one"])}));
        let own = [&f.a, &f.b].map(|dir| fields(dir, "shot"));
        for at in order {
            f.sync(dirs[at]).await;
        }
        names::settled(&f, &[dirs[order[1]], dirs[order[0]], dirs[order[2]]]).await;
        let is = fields(&f.a, "shot");
        assert!(dirs.iter().all(|dir| fields(dir, "shot") == is));
        assert!(own.contains(&is), "{order:?}: {is:?}");
    }
}

/// Each of three has its own of two models: what each that lost had is told of. One of them goes on without knowing: its new settings are told of in
/// the place of its old.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn all_that_lost_are_told_of() {
    let f = Fixture::new().await;
    set(&f.a, "shot", json!({"tool": KLEIN, "seed": 1}));
    f.replicas().await;
    let c = f.home.path().join("C");
    f.clone_to(&c).await;
    let dirs = [&f.a, &f.b, &c];
    // The most operations are on C, so its model stands.
    set(&f.a, "shot", json!({"tool": QWEN, "seed": 2}));
    set(&f.b, "shot", json!({"tool": QWEN, "seed": 3}));
    for seed in 4..9 {
        set(&c, "shot", json!({"seed": seed}));
    }
    set(&c, "shot", json!({"tool": H3}));
    for dir in [&c, &f.a, &c, &f.b, &c] {
        f.sync(dir).await;
    }
    let is = fields(&c, "shot");
    assert_eq!([&is["tool"], &is["seed"]], [&json!(H3), &json!(8)]);
    let seeds = |dir: &FsPath| [2, 3, 5].map(|seed| told(dir, "shot").iter().filter(|told| told.contains(&format!("The other had `{QWEN}`, `seed` {seed}."))).count());
    assert_eq!(seeds(&c), [1, 1, 0], "{:#?}", told(&c, "shot"));
    // A has heard of C's, not of the decision about B's.
    f.sync(&f.a).await;
    names::settled(&f, &dirs).await;
    assert!(dirs.iter().all(|dir| seeds(dir) == [1, 1, 0]));

    let f = Fixture::new().await;
    set(&f.a, "shot", json!({"tool": KLEIN, "seed": 1}));
    f.replicas().await;
    set(&f.a, "shot", json!({"tool": QWEN, "seed": 2}));
    for seed in 4..9 {
        set(&f.b, "shot", json!({"seed": seed}));
    }
    set(&f.b, "shot", json!({"tool": H3}));
    f.sync(&f.a).await;
    f.sync(&f.b).await;
    set(&f.a, "shot", json!({"seed": 5}));
    names::settled(&f, &[&f.a, &f.b]).await;
    assert_eq!(fields(&f.a, "shot")["tool"], json!(H3));
    let told = told(&f.a, "shot");
    assert!(told.len() == 1 && told[0].contains(&format!("The other had `{QWEN}`")) && !told[0].contains("`seed` 2"), "{told:#?}");
}

/// Undo of the change of model that stands brings what was there before it, on both computers, and never a part of the other's. Redo brings it again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn undo_of_the_model_that_stands_brings_what_was_before() {
    let f = Fixture::new().await;
    edit(&f.a, |_, written| written.stamp_vocab());
    set(&f.a, "shot", json!({"tool": KLEIN, "aspect_ratio": "1:1", "seed": 1, "lora": loras(&["x/one"])}));
    f.replicas().await;
    let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
    save(&a, "shot", json!({"tool": H3, "aspect_ratio": "16:9", "lora": loras(&["x/one", "x/two"])})).await;
    save(&b, "shot", json!({"tool": QWEN, "aspect_ratio": "4:3", "lora": loras(&[])})).await;
    for of in [&a, &b, &a] {
        f.sync_open(&of.1, &of.0).await.unwrap();
    }
    let was = json!({"tool": KLEIN, "aspect_ratio": "1:1", "seed": 1, "lora": loras(&["x/one"])});
    let is = fields(&a.1, "shot");
    for of in [&a, &b] {
        let seen = |fields: &Map<String, Value>| ["tool", "aspect_ratio", "seed", "lora"].iter().map(|field| ((*field).to_owned(), fields.get(*field).cloned().unwrap_or_default())).collect::<Map<_, _>>();
        assert_eq!((seen(&fields(&of.1, "shot")), told(&of.1, "shot").len()), (seen(&is), 1));
        let (_, said) = ask("GET", of, "history?limit=200", Value::Null).await;
        let entry = serde_json::from_str::<Value>(&said).unwrap()["undo"].clone();
        for (way, right, warned) in [("undo", was.as_object().unwrap(), 0), ("redo", &is, 1)] {
            let (status, said) = ask("POST", of, &format!("history/{way}"), json!({"entry": entry})).await;
            assert_eq!(status, 200, "{way}: {said}");
            assert_eq!((seen(&fields(&of.1, "shot")), told(&of.1, "shot").len()), (seen(right), warned), "{way}: {:?}", told(&of.1, "shot"));
        }
    }
}

/// Two with one model met before, with nothing to decide, so that their states still stand side by side. A third that joins with its older model finds
/// all that either of the two changed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_that_met_before_count_as_one() {
    for turn in 0..4 {
        let f = Fixture::new().await;
        set(&f.a, "shot", json!({"tool": KLEIN, "seed": turn, "lora": loras(&["x/base"])}));
        f.replicas().await;
        let c = f.home.path().join("C");
        f.clone_to(&c).await;
        set(&f.a, "shot", json!({"tool": H3, "lora": loras(&["x/of-h3"])}));
        f.sync(&f.a).await;
        f.sync(&f.b).await;
        set(&f.b, "shot", json!({"seed": 11, "lora": loras(&["x/more", "x/of-h3"])}));
        set(&f.a, "shot", json!({"seed": 12, "aspect_ratio": "4:3"}));
        set(&c, "shot", json!({"seed": 13, "lora": loras(&["x/base", "x/of-klein"])}));
        f.sync(&f.b).await;
        f.sync(&f.a).await;
        f.sync(&c).await;
        let is = fields(&c, "shot");
        assert_eq!([&is["tool"], &is["lora"], &is["aspect_ratio"]], [&json!(H3), &loras(&["x/more", "x/of-h3"]), &json!("4:3")]);
        assert!(is["seed"] == json!(11) || is["seed"] == json!(12), "{is:?}");
        assert!(told(&c, "shot").iter().any(|told| told.contains("x/of-klein")), "{:?}", told(&c, "shot"));
        names::settled(&f, &[&f.a, &f.b, &c]).await;
        assert_eq!([&fields(&f.a, "shot"), &fields(&f.b, "shot")], [&is, &is]);
    }
}

/// Three states meet in one merge. With one model on all, of two formats one stands and the other is told of, never the one that nobody changed.
/// Where two have models of their own, it's the format of the one that stands.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn three_that_meet_at_once() {
    // Which is measured against the others goes by hashes, so each a few times.
    for models in [false, true, false, true, false, false, false] {
        let f = Fixture::new().await;
        set(&f.a, "shot", json!({"tool": KLEIN, "aspect_ratio": "1:1", "seed": 1}));
        f.replicas().await;
        let c = f.home.path().join("C");
        f.clone_to(&c).await;
        let of = |tool: &str, ratio: &str| if models { json!({"tool": tool, "aspect_ratio": ratio}) } else { json!({"aspect_ratio": ratio}) };
        set(&f.a, "shot", if models { of(H3, "16:9") } else { json!({"seed": 2}) });
        set(&f.b, "shot", of(QWEN, "4:3"));
        set(&c, "shot", of("ideogram-4/image", "9:16"));
        let all = [&f.a, &f.b, &c].map(PathBuf::as_path);
        let own = all.map(|dir| fields(dir, "shot"));
        let mut found = vec![];
        for turn in 0..3 {
            let doc = merged(&[all[turn], all[(turn + 1) % 3], all[(turn + 2) % 3]]);
            let is = doc.written_at(&doc.heads()).unwrap().boxes.iter().find(|held| held.name == "shot").unwrap().map();
            let told = doc.conflicts().join("\n");
            if models {
                assert!(own.contains(&is), "{is:?}");
                assert_eq!(told.matches("The other had").count(), 2, "{told}");
            } else {
                assert_eq!(is["seed"], json!(2));
                let other = if is["aspect_ratio"] == json!("4:3") { "9:16" } else { "4:3" };
                assert!(["4:3", "9:16"].iter().any(|ratio| is["aspect_ratio"] == json!(ratio)) && told.contains(other), "{is:?} {told}");
            }
            found.push(doc.heads());
        }
        assert!(found.iter().all(|heads| *heads == found[0]));
    }
}

/// Two with the model that stands both change the format, and a third state meets them: one with another model, whose format the merge would take or
/// not, or one that put the old format again as it decided. The format stands that the two have once they met (cl-1759), and all others are told of.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_formats_of_one_model_and_a_third_state() {
    // Which of the three is the first goes by hashes, so each a few times.
    for third in ["late", "early", "decided"] {
        for _ in 0..3 {
            let f = Fixture::new().await;
            set(&f.a, "shot", json!({"tool": KLEIN, "aspect_ratio": "1:1", "seed": 1}));
            f.replicas().await;
            let c = f.home.path().join("C");
            f.clone_to(&c).await;
            (0..9).for_each(|step| set(&f.a, "shot", json!({"seed": 100 + step})));
            set(&f.a, "shot", json!({"tool": H3, "aspect_ratio": "21:9"}));
            if third != "late" {
                set(&f.b, "shot", json!({"tool": QWEN, "aspect_ratio": "9:16"}));
            }
            f.sync(&f.a).await;
            f.sync(&c).await;
            let mut others = vec!["2:3", "3:2"];
            match third {
                // B has the older model still, and the highest number.
                "late" => {
                    (0..40).for_each(|step| set(&f.b, "shot", json!({"seed": 200 + step})));
                    set(&f.b, "shot", json!({"aspect_ratio": "4:5"}));
                    others.push("4:5");
                }
                "early" => others.push("9:16"),
                _ => drop(f.sync(&f.b).await),
            }
            set(&f.a, "shot", json!({"aspect_ratio": "2:3"}));
            set(&c, "shot", json!({"aspect_ratio": "3:2"}));
            let doc = merged(&[&f.a, &f.b, &c]);
            assert_eq!(doc.heads(), merged(&[&c, &f.a, &f.b]).heads());
            let shot = |doc: &crate::project::crdt::Document| doc.written_at(&doc.heads()).unwrap().boxes.iter().find(|held| held.name == "shot").unwrap().map();
            let (is, met) = (shot(&doc), shot(&merged(&[&f.a, &c])));
            let ratio = is["aspect_ratio"].as_str().unwrap();
            assert!(is["tool"] == json!(H3) && ["2:3", "3:2"].contains(&ratio) && is["aspect_ratio"] == met["aspect_ratio"], "{third}: {is:?}, {met:?}");
            let told = doc.conflicts().join("\n");
            assert!(others.iter().all(|other| *other == ratio || told.contains(other)), "{third}, {ratio}: {told}");
        }
    }
}

/// Each makes a Character, and each a cut, in a box that had none: one of the two stands whole.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn of_two_cuts_made_apart_one_stands() {
    let f = Fixture::new().await;
    set(&f.a, "cut", json!({"tool": "cozy/edit", "seed": 1}));
    f.replicas().await;
    let made = |clip: &str, photo: &str| json!({"tracks": [{"clips": [{"clip": clip, "in": 0, "out": 3}]}], "character": {"raws": [photo], "pins": {photo: "0d1d5bcfc154"}}});
    set(&f.a, "cut", made("<one>", "<two>"));
    set(&f.b, "cut", made("<two>", "<one>"));
    let own = [&f.a, &f.b].map(|dir| fields(dir, "cut"));
    names::settled(&f, &[&f.a, &f.b]).await;
    let is = fields(&f.a, "cut");
    assert_eq!(fields(&f.b, "cut"), is);
    for field in ["tracks", "character"] {
        assert!(own.iter().any(|own| own[field] == is[field]), "{field}: {is:?}");
    }
}

/// Three computers change the model, a LoRA and a setting, and sync in any order: after each sync a box has all that its model brought and nothing
/// of another, no LoRA twice, and at the end it's the same on all, with each LoRA that was added to it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn three_computers_change_the_model_in_any_order() {
    let mut wrong = vec![];
    for seed in 1..=12u64 {
        let mut dice = Dice(seed.wrapping_mul(0xD134_2543_DE82_EF95) | 1);
        let f = Fixture::new().await;
        // What a change to model `to` sets: a format and a LoRA of its own, and a field that only this model has.
        let change = |to: usize, step: usize| {
            let mut fields = json!({"tool": ([KLEIN, H3, QWEN][to]), "aspect_ratio": format!("m{to}:{step}"), "lora": loras(&[&format!("x/m{to}-{step}")]), "of_0": null, "of_1": null, "of_2": null});
            fields[format!("of_{to}")] = json!(step);
            fields
        };
        set(&f.a, "shot", change(0, 99));
        f.replicas().await;
        let c = f.home.path().join("C");
        f.clone_to(&c).await;
        let dirs = [&f.a, &f.b, &c];
        let mut trail = vec![];
        // Each LoRA that was added, by the change of model it was added to.
        let mut added: Vec<(Value, String)> = vec![];
        for step in 0..16 {
            let at = dice.roll(3);
            let is = fields(dirs[at], "shot");
            let model = [KLEIN, H3, QWEN].iter().position(|tool| is["tool"] == json!(tool)).unwrap();
            match dice.roll(6) {
                0 => set(dirs[at], "shot", change((model + 1 + dice.roll(2)) % 3, step)),
                1 => {
                    let mut lora = is["lora"].as_array().unwrap().clone();
                    lora.insert(dice.roll(lora.len() + 1), json!({"ref": format!("x/m{model}-{step}"), "strength": 1.0}));
                    added.push((is["aspect_ratio"].clone(), format!("x/m{model}-{step}")));
                    set(dirs[at], "shot", json!({"lora": lora}));
                }
                2 => set(dirs[at], "shot", json!({"seed": step})),
                _ => drop(f.sync(dirs[at]).await),
            }
            let is = fields(dirs[at], "shot");
            trail.push(format!("{at}: {}", Value::Object(is.clone())));
            let model = [KLEIN, H3, QWEN].iter().position(|tool| is["tool"] == json!(tool)).unwrap();
            let refs: Vec<&str> = is["lora"].as_array().unwrap().iter().filter_map(|lora| lora["ref"].as_str()).collect();
            let right = (0..3).all(|of| is.get(&format!("of_{of}")).is_some_and(|value| !value.is_null()) == (of == model))
                && is["aspect_ratio"].as_str().unwrap().starts_with(&format!("m{model}:"))
                && refs.iter().all(|lora| lora.starts_with(&format!("x/m{model}-")))
                && refs.iter().collect::<std::collections::BTreeSet<_>>().len() == refs.len();
            if !right {
                wrong.push(format!("run {seed}: not one model's\n{}", trail.join("\n")));
                break;
            }
        }
        names::settled(&f, &dirs).await;
        let ends = dirs.map(|dir| (fields(dir, "shot"), told(dir, "shot")));
        let there = ends[0].0["lora"].to_string();
        if let Some((_, lora)) = added.iter().find(|(change, lora)| *change == ends[0].0["aspect_ratio"] && !there.contains(&format!("\"{lora}\""))) {
            wrong.push(format!("run {seed}: {lora} is missing\n{}", trail.join("\n")));
        }
        if ends[0] != ends[1] || ends[0] != ends[2] {
            wrong.push(format!("run {seed}: {ends:#?}\n{}", trail.join("\n")));
        }
    }
    assert!(wrong.is_empty(), "{} wrong\n{}", wrong.len(), wrong[0]);
}
