//! One field that two computers change before they sync (cl-1618): a choice is one of the two, a list keeps the items neither touched,
//! and prose has what both wrote.
use super::*;
use automerge::{ObjType, ROOT, ReadDoc as _, Value as AmValue, transaction::Transactable as _};
use serde_json::{Value, json};

fn put_fields(dir: &FsPath, rows: &[(&str, &str, Value)]) {
    edit(dir, |_, written| {
        for (name, field, value) in rows {
            if !written.boxes.iter().any(|held| held.name == *name) {
                written.boxes.push(crate::project::written::Boxed { id: crate::project::new_key(), name: (*name).to_owned(), fields: vec![("kind".to_owned(), json!("image"))], at: None });
            }
            written.boxes.iter_mut().find(|held| held.name == *name).unwrap().set(field, value.clone());
        }
    });
}

fn field(dir: &FsPath, name: &str, field: &str) -> Value {
    names::opened(dir).written.boxes.iter().find(|held| held.name == name).and_then(|held| held.get(field).cloned()).unwrap_or(Value::Null)
}

fn loras(names: &[(&str, f64)]) -> Value {
    names.iter().map(|(name, strength)| json!({"ref": name, "strength": strength})).collect()
}

fn shots(prompts: &[&str]) -> Value {
    prompts.iter().map(|prompt| json!({"prompt": prompt, "duration": 4})).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn one_field_that_two_computers_change() {
    let rows = [
        ("ratio", "aspect_ratio", json!("16:9"), json!("4:3"), json!("1:1"), vec![json!("4:3"), json!("1:1")]),
        ("model", "tool", json!("qwen-image-2/image"), json!("flux.3-klein/image"), json!("ideogram-4/image"), vec![json!("flux.3-klein/image"), json!("ideogram-4/image")]),
        ("take", "approved", json!("0d1d5bcfc154"), json!("d1d5bcfc1540"), json!("77aa0d1d5bcf"), vec![json!("d1d5bcfc1540"), json!("77aa0d1d5bcf")]),
        ("two_removed", "lora", loras(&[("x/one", 1.0), ("x/two", 1.0), ("x/three", 1.0)]), loras(&[("x/two", 1.0), ("x/three", 1.0)]), loras(&[("x/one", 1.0), ("x/three", 1.0)]), vec![loras(&[("x/three", 1.0)])]),
        ("both_added", "lora", loras(&[("x/base", 1.0)]), loras(&[("x/of-a", 1.0), ("x/base", 1.0)]), loras(&[("x/base", 1.0), ("x/of-b", 1.0)]), vec![loras(&[("x/of-a", 1.0), ("x/base", 1.0), ("x/of-b", 1.0)])]),
        ("removed_and_changed", "lora", loras(&[("x/one", 1.0), ("x/two", 1.0)]), loras(&[("x/two", 1.0)]), loras(&[("x/one", 0.5), ("x/two", 1.0)]), vec![loras(&[("x/two", 1.0)])]),
        ("removed_and_other_changed", "lora", loras(&[("x/one", 1.0), ("x/two", 1.0)]), loras(&[("x/two", 1.0)]), loras(&[("x/one", 1.0), ("x/two", 0.5)]), vec![loras(&[("x/two", 0.5)])]),
        ("one_of_two_equal", "lora", loras(&[("x/a", 1.0), ("x/a", 1.0), ("x/b", 1.0)]), loras(&[("x/a", 1.0), ("x/b", 1.0)]), loras(&[("x/a", 1.0), ("x/a", 1.0), ("x/b", 1.0), ("x/c", 1.0)]), vec![loras(&[("x/a", 1.0), ("x/b", 1.0), ("x/c", 1.0)])]),
        ("words_removed", "sources", json!(["<one>", "<two>", "<three>"]), json!(["<two>", "<three>"]), json!(["<one>", "<three>"]), vec![json!(["<three>"])]),
        ("rows", "shots", shots(&["a fox runs", "it rains", "the end"]), shots(&["it rains", "the end"]), shots(&["a fox runs", "it rains hard", "the end"]), vec![shots(&["it rains hard", "the end"])]),
        ("one_row", "shots", shots(&["a fox runs", "it rains"]), shots(&["a red fox runs", "it rains"]), shots(&["a fox runs home", "it rains"]), vec![shots(&["a red fox runs home", "it rains"])]),
        ("prose", "prompt", json!("a red fox in the snow"), json!("a red fox in the deep snow"), json!("an old red fox in the snow"), vec![json!("an old red fox in the deep snow")]),
    ];
    let mut wrong = vec![];
    for b_first in [false, true] {
        let f = Fixture::new().await;
        put_fields(&f.a, &rows.iter().map(|row| (row.0, row.1, row.2.clone())).collect::<Vec<_>>());
        f.replicas().await;
        put_fields(&f.a, &rows.iter().map(|row| (row.0, row.1, row.3.clone())).collect::<Vec<_>>());
        put_fields(&f.b, &rows.iter().map(|row| (row.0, row.1, row.4.clone())).collect::<Vec<_>>());
        for dir in if b_first { [&f.b, &f.a, &f.b, &f.a] } else { [&f.a, &f.b, &f.a, &f.b] } {
            f.sync(dir).await;
        }
        let c = f.home.path().join("C");
        f.clone_to(&c).await;
        for (name, of, _, _, _, wanted) in &rows {
            let [a, b, c] = [&f.a, &f.b, &c].map(|dir| field(dir, name, of));
            if a != b || a != c || !wanted.contains(&a) {
                wrong.push(format!("{name}, B first {b_first}: {a} | {b} | {c}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The ratio of box `ratio` as a build before cl-1618 writes it: as text, each change a splice.
fn as_text(dir: &FsPath, ratio: &str) {
    let at = dir.join(db::DB);
    let mut doc = db::document(&db::open(&at).unwrap(), &at).unwrap().doc;
    let boxes = doc.get(ROOT, "boxes").unwrap().unwrap().1;
    let fields = doc.keys(&boxes).map(|id| doc.get(&boxes, id).unwrap().unwrap().1).filter_map(|held| Some(doc.get(&held, "fields").unwrap()?.1)).find(|fields| doc.get(fields, "aspect_ratio").unwrap().is_some()).unwrap();
    let text = match doc.get(&fields, "aspect_ratio").unwrap().map(|(value, text)| (matches!(value, AmValue::Object(ObjType::Text)), text)) {
        Some((true, text)) => text,
        _ => doc.put_object(&fields, "aspect_ratio", ObjType::Text).unwrap(),
    };
    let length = doc.length(&text) as isize;
    doc.splice_text(&text, 0, length, ratio).unwrap();
    doc.commit();
    db::apply_synced_merge(&at, &[doc.save()], &[], &BTreeMap::new(), None, None, &crate::project::vault_sync::PeerSyncCursor::default(), &mut |_, commit| commit()).unwrap();
}

/// One computer still runs a build that keeps a choice as text, and both change it at once: no sync fails, the box keeps what else was
/// written in it, and the choice is whole on both, also after the earlier build changes it again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_choice_that_an_earlier_build_changes_too() {
    for b_first in [false, true] {
        let f = Fixture::new().await;
        put_fields(&f.a, &[("ratio", "aspect_ratio", json!("16:9")), ("ratio", "prompt", json!("a fox"))]);
        as_text(&f.a, "16:9");
        f.replicas().await;
        put_fields(&f.a, &[("ratio", "aspect_ratio", json!("4:3")), ("ratio", "prompt", json!("a red fox"))]);
        put_fields(&f.b, &[("ratio", "prompt", json!("a fox runs"))]);
        as_text(&f.b, "1:1");
        let order = if b_first { [&f.b, &f.a, &f.b] } else { [&f.a, &f.b, &f.a] };
        for dir in order {
            f.sync(dir).await;
        }
        for dir in [&f.a, &f.b] {
            assert_eq!([field(dir, "ratio", "aspect_ratio"), field(dir, "ratio", "prompt")], [json!("4:3"), json!("a red fox runs")], "B first {b_first}");
        }
        as_text(&f.b, "9:16");
        for dir in [&f.b, &f.a] {
            f.sync(dir).await;
        }
        assert_eq!([field(&f.a, "ratio", "aspect_ratio"), field(&f.b, "ratio", "aspect_ratio")], [json!("9:16"), json!("9:16")]);
    }
}
