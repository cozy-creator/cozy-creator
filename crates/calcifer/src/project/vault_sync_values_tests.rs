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
        ("mention_renamed_by_both", "sources", json!(["<hero>", "<two>"]), json!(["<hero_2>", "<two>"]), json!(["<hero_2>", "<two>"]), vec![json!(["<hero_2>", "<two>"])]),
        ("mention_renamed_by_each", "sources", json!(["<hero>", "<two>"]), json!(["<hero_2>", "<two>"]), json!(["<lead>", "<two>"]), vec![json!(["<hero_2>", "<two>"]), json!(["<lead>", "<two>"])]),
        ("strength", "lora", loras(&[("x/one", 1.0)]), loras(&[("x/one", 0.5)]), loras(&[("x/one", 0.7)]), vec![loras(&[("x/one", 0.5)]), loras(&[("x/one", 0.7)])]),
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
        for dir in [&f.a, &f.b, &c] {
            let told = names::opened(dir).conflicts.iter().filter(|told| told.starts_with("More than one computer set `strength` in `lora` of strength before they synced.")).count();
            if told != 1 {
                wrong.push(format!("B first {b_first}: {:?}", names::opened(dir).conflicts));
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
    db::apply_synced_merge(&at, &[doc.save()], &[], &BTreeMap::new(), None, None, &[], &crate::project::vault_sync::PeerSyncCursor::default(), &mut |_, commit| commit()).unwrap();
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

/// A store with `acme/tale`, whose tool `tell` marks `story` as prose, and not `voice`.
fn tale(f: &Fixture) -> Arc<crate::packages_store::PackagesStore> {
    let packages = Arc::new(crate::packages_store::PackagesStore::new(f.home.path().join("packages")));
    let words = |name: &str, extra: Value| json!({"name": name, "type": "str", "wire": "optional", "default": "", "extra": extra});
    packages.install(crate::packages_store::InstallInput {
        package: "acme/tale".into(),
        version: "0.1.0".into(),
        summary: "Tale".into(),
        wasm_bytes: b"\0asm\x01\0\0\0".to_vec(),
        expected_sha256: None,
        interface_doc: json!({
            "format": "cozy.package/1", "package": "acme/tale", "release": "0.1.0",
            "functions": [{
                "name": "tell", "tool": {"label": "Tell", "named": "tale"}, "description": "Tells a tale", "module": "tale", "export": "tell",
                "request": {"fields": [words("story", json!({"prose": true})), words("voice", json!({}))]},
                "result": {"fields": [{"name": "image", "type": {"asset": "image"}}]},
            }],
        }),
        wit_version: None,
        signature: None,
        origin: Some("local".into()),
    }).unwrap();
    packages
}

/// Field `field` of the box of that name says `words`, written where `packages` are installed, or none are.
fn tell(dir: &FsPath, packages: Option<&Arc<crate::packages_store::PackagesStore>>, tool: &str, field: &str, words: &str) {
    let folder = folder::Folder::at(dir);
    if let Some(packages) = packages { folder.knows(packages); }
    let fields = serde_json::Map::from_iter([(field.to_owned(), json!(words))]);
    folder.act(|| folder.edit(|written| if written.get(field).is_some() { written.set(field, &fields).map(drop) } else { written.added(field, tool, &fields).map(drop) })).unwrap();
}

const TELL: &str = "acme/tale/tell";

/// What a tool marks as prose merges by character, a built-in's or an installed package's; its other words are one of the two.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_words_that_a_tool_marks() {
    let f = Fixture::new().await;
    let packages = tale(&f);
    let rows = [("qwen3.5/write", "system", true), (TELL, "story", true), (TELL, "voice", false)];
    let write = |dir: &FsPath, words: &str| rows.iter().for_each(|(tool, field, _)| tell(dir, Some(&packages), tool, field, words));
    write(&f.a, "say it in French");
    f.replicas().await;
    write(&f.a, "say it all in French");
    write(&f.b, "say it in French, briefly");
    for dir in [&f.a, &f.b, &f.a] { f.sync(dir).await; }
    for (_, name, prose) in rows {
        let [a, b] = [&f.a, &f.b].map(|dir| field(dir, name, name));
        assert_eq!(a, b, "{name}");
        assert!(if prose { a == "say it all in French, briefly" } else { a == "say it all in French" || a == "say it in French, briefly" }, "{name}: {a}");
    }
}

/// One of the computers that change a marked field doesn't know its tool, or didn't when the words were first written: they merge, or one of the
/// two stands and a warning names the other.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn marked_words_where_the_tool_is_not_known() {
    for (first, then, merges) in [(true, false, true), (false, true, false), (false, false, false)] {
        let f = Fixture::new().await;
        let packages = tale(&f);
        tell(&f.a, first.then_some(&packages), TELL, "story", "say it in French");
        f.replicas().await;
        tell(&f.a, (first || then).then_some(&packages), TELL, "story", "say it all in French");
        tell(&f.b, then.then_some(&packages), TELL, "story", "say it in French, briefly");
        for dir in [&f.a, &f.b, &f.a] { f.sync(dir).await; }
        let [a, b] = [&f.a, &f.b].map(|dir| field(dir, "story", "story"));
        assert_eq!(a, b);
        let told = names::opened(&f.a).conflicts.iter().any(|told| told.starts_with("More than one computer set `story`"));
        let one = a == "say it all in French" || a == "say it in French, briefly";
        assert!(if merges { a == "say it all in French, briefly" && !told } else { one && told }, "known first {first}, then {then}: {a}, told {told}");
    }
}

/// A sync that renames a mention, which knows no packages, takes nothing from what another computer writes in the same words meanwhile.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_sync_renames_a_mention_in_marked_words() {
    let f = Fixture::new().await;
    let packages = tale(&f);
    f.replicas().await;
    names::put_box(&f.a, names::hero(names::A), "hero", "a hero");
    names::put_box(&f.b, names::hero(names::B), "hero", "a hero");
    tell(&f.b, Some(&packages), TELL, "story", "<hero> walks");
    names::at_once(&f, &[&f.a, &f.b], Step::Listed).await;
    f.sync(&f.a).await;
    tell(&f.b, Some(&packages), TELL, "story", "<hero> walks home in the rain");
    f.sync(&f.b).await;
    names::settled(&f, &[&f.a, &f.b]).await;
    assert_eq!([&f.a, &f.b].map(|dir| field(dir, "story", "story")), [json!("<hero_2> walks home in the rain"), json!("<hero_2> walks home in the rain")]);
}
