//! A text that two computers each write anew before they sync (cl-1574): one stands whole on both, and the other is told of.
use super::{*, undo::{Computer, Dice, ask}};
use crate::project::edits::edits;
use serde_json::{Value, json};

pub(super) async fn save(of: &Computer, name: &str, fields: Value) {
    let (status, said) = ask("PATCH", of, &format!("assets/{name}"), json!({"fields": fields})).await;
    assert_eq!(status, 200, "{name}: {said}");
}

fn field(of: &Computer, name: &str, field: &str) -> Value {
    names::opened(&of.1).written.get(name).unwrap().get(field).cloned().unwrap_or_default()
}

/// The texts that `of` says were lost, by their warnings.
pub(super) fn told(of: &Computer) -> Vec<String> {
    let said = names::opened(&of.1).conflicts;
    said.iter().filter_map(|said| Some(said.split_once("One stands, and the other was: ")?.1.strip_suffix(" (This goes once it's changed.)")?.to_owned())).collect()
}

const FOX: &str = "a red fox in the snow at dawn, soft light";
const LIGHTHOUSE: &str = "A lighthouse on a cliff at dusk, heavy rain, long exposure";
const STORM: &str = "The storm is still far out and the sky is clear above it";

/// What two computers make of one text: `stands` says which may, and what's told of. Each in both orders of syncing, and in a third copy.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn one_of_two_texts_stands_whole_and_the_other_is_told_of() {
    let cases = [
        // Both wrote it anew: either may stand, the other is told of.
        ("both_anew", FOX, LIGHTHOUSE, STORM, vec![(LIGHTHOUSE, vec![STORM]), (STORM, vec![LIGHTHOUSE])]),
        ("from_none", "", LIGHTHOUSE, STORM, vec![(LIGHTHOUSE, vec![STORM]), (STORM, vec![LIGHTHOUSE])]),
        // One wrote it anew, and the other changed it.
        ("one_anew", FOX, LIGHTHOUSE, "a red fox in the deep snow at dawn, soft light", vec![(LIGHTHOUSE, vec!["a red fox in the deep snow at dawn, soft light"])]),
        ("other_anew", FOX, "a red fox in the snow at dawn, soft light, wide shot", STORM, vec![(STORM, vec!["a red fox in the snow at dawn, soft light, wide shot"])]),
        // Both say the same, or one left it as it was, or took it out: nothing is lost.
        ("same", FOX, LIGHTHOUSE, LIGHTHOUSE, vec![(LIGHTHOUSE, vec![])]),
        ("only_one", FOX, FOX, STORM, vec![(STORM, vec![])]),
        ("taken_out", FOX, "", "a red fox in the deep snow at dawn, soft light", vec![("a red fox in the deep snow at dawn, soft light", vec![])]),
        // Changes of one text merge as before.
        ("changes", FOX, "an old red fox in the snow at dawn, soft light", "a red fox in the snow at dusk, soft light", vec![("an old red fox in the snow at dusk, soft light", vec![])]),
    ];
    for b_first in [false, true] {
        let f = Fixture::new().await;
        for (name, from, ..) in &cases {
            add_box(&f.a, name, "");
            edit(&f.a, |_, written| written.boxes.iter_mut().find(|held| held.name == *name).unwrap().set("description", json!(from)));
        }
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        for (name, from, on_a, on_b, _) in &cases {
            for (of, words) in [(&a, on_a), (&b, on_b)] {
                if words != from {
                    save(of, name, json!({"description": words})).await;
                }
            }
        }
        for of in if b_first { [&b, &a, &b] } else { [&a, &b, &a] } {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
        let c = f.home.path().join("C");
        f.clone_to(&c).await;
        let c = calcifer(&f, "cc", &c).await;
        let mut lost: Vec<String> = vec![];
        for (name, .., right) in &cases {
            let is = field(&a, name, "description");
            let Some((_, others)) = right.iter().find(|(stands, _)| is == json!(stands)) else { panic!("{name}, B first {b_first}: {is}") };
            assert_eq!([field(&b, name, "description"), field(&c, name, "description")], [is.clone(), is], "{name}, B first {b_first}");
            lost.extend(others.iter().map(|other| (*other).to_owned()));
        }
        lost.sort();
        for of in [&a, &b, &c] {
            let mut told = told(of);
            told.sort();
            assert_eq!(told, lost, "B first {b_first}");
        }
        // Once it's changed, it's no longer told of.
        save(&b, "both_anew", json!({"description": "a boat"})).await;
        assert_eq!(told(&b).len(), lost.len() - 1);
    }
}

/// The texts of one box come from one side, also where one of the two only changed the second; an enhanced prompt goes with its prompt, and is
/// told of nowhere.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_texts_of_a_box_come_from_one_side() {
    let f = Fixture::new().await;
    edit(&f.a, |_, written| {
        written.stamp_vocab();
        written.boxes[0].set("prompt", json!(FOX));
        written.boxes[0].set("description", json!("blurry, low contrast, text"));
        written.boxes[0].set("enhanced", json!({"flux.3-klein/image": {"prompt": "A fox stands in snow."}}));
    });
    f.replicas().await;
    let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
    let side = |prompt: &str, other: &str, enhanced: &str| json!({"prompt": prompt, "description": other, "enhanced": {"flux.3-klein/image": {"prompt": enhanced}}});
    let sides = [side(LIGHTHOUSE, "people, birds", "A lighthouse stands on a cliff."), side(STORM, "ships and boats", "A storm gathers far out.")];
    for (of, side) in [&a, &b].into_iter().zip(&sides) {
        edit(&of.1, |_, written| side.as_object().unwrap().iter().for_each(|(field, value)| written.boxes[0].set(field, value.clone())));
    }
    for of in [&a, &b, &a] {
        f.sync_open(&of.1, &of.0).await.unwrap();
    }
    for of in [&a, &b] {
        let is: Value = ["prompt", "description", "enhanced"].map(|name| (name.to_owned(), field(of, "one", name))).into_iter().collect::<serde_json::Map<_, _>>().into();
        let at = sides.iter().position(|side| *side == is).unwrap_or_else(|| panic!("{is}"));
        let mut lost = told(of);
        lost.sort();
        let mut other = ["prompt", "description"].map(|name| sides[1 - at][name].as_str().unwrap().to_owned());
        other.sort();
        assert_eq!(lost, other);
    }
}

/// The step back from the text that stands brings the other one, on both computers, and forth again its own.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn undo_of_the_text_that_stands_brings_the_other() {
    for from in [json!(FOX), Value::Null, json!("")] {
        undo_brings_the_other(from).await;
    }
}

/// `from`: what the field said before both wrote in it.
async fn undo_brings_the_other(from: Value) {
    let f = Fixture::new().await;
    edit(&f.a, |_, written| {
        written.stamp_vocab();
        written.boxes[0].set("description", from);
    });
    f.replicas().await;
    let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
    for (of, words) in [(&a, LIGHTHOUSE), (&b, STORM)] {
        save(of, "one", json!({"description": words})).await;
    }
    for of in [&a, &b, &a] {
        f.sync_open(&of.1, &of.0).await.unwrap();
    }
    let stands = field(&a, "one", "description");
    let other = if stands == json!(LIGHTHOUSE) { STORM } else { LIGHTHOUSE };
    for of in [&a, &b] {
        assert_eq!((field(of, "one", "description"), told(of)), (stands.clone(), vec![other.to_owned()]));
        // The entry whose text stands, by name: the other computer's can be the newer one, and nothing of that is left to take back.
        let (_, said) = ask("GET", of, "history?limit=200", Value::Null).await;
        let said: Value = serde_json::from_str(&said).unwrap();
        let entry = said["undo"].clone();
        for (way, right, lost) in [("undo", json!(other), vec![]), ("redo", stands.clone(), vec![other.to_owned()]), ("undo", json!(other), vec![]), ("redo", stands.clone(), vec![other.to_owned()])] {
            let (status, said) = ask("POST", of, &format!("history/{way}"), json!({"entry": entry})).await;
            assert_eq!(status, 200, "{way}: {said}");
            assert_eq!((field(of, "one", "description"), told(of)), (right, lost), "{way}");
        }
    }
}

/// Both rewrite a box of words and put a model on it, which moves the words into its prompt. Undo takes that prompt out, whoever's entry goes first,
/// and leaves the other's in no field.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn undo_of_a_model_on_a_box_of_words_leaves_no_prompt() {
    for (on_a, on_b) in [(LIGHTHOUSE, STORM), (STORM, LIGHTHOUSE)] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| {
            written.stamp_vocab();
            let fields = vec![("kind".to_owned(), json!("text")), ("text".to_owned(), json!(FOX))];
            written.boxes.push(crate::project::written::Boxed { id: crate::project::new_key(), name: "note".to_owned(), fields, at: None });
        });
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        for (of, words) in [(&a, on_a), (&b, on_b)] {
            save(of, "note", json!({"text": words})).await;
            save(of, "note", json!({"tool": "qwen3/write", "text": null, "prompt": words})).await;
        }
        for of in [&a, &b, &a] {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
        let seen = |of: &Computer| ["tool", "text", "prompt"].map(|name| field(of, "note", name));
        for of in [&a, &b] {
            let (merged, lost) = (seen(of), told(of));
            assert_eq!((merged[1].clone(), lost.len()), (Value::Null, 1), "{merged:?}");
            let step = async |way: &str| {
                let (status, said) = ask("POST", of, &format!("history/{way}"), json!({})).await;
                assert_eq!(status, 200, "{way}: {said}");
            };
            let mut steps = 0;
            while steps < 2 && (steps == 0 || !seen(of)[0].is_null() || !seen(of)[2].is_null()) {
                step("undo").await;
                steps += 1;
            }
            let back = seen(of);
            assert!(back[0].is_null() && back[2].is_null() && [on_a, on_b].iter().any(|words| back[1] == json!(words)), "after {steps}: {back:?}");
            for _ in 0..steps {
                step("redo").await;
            }
            assert_eq!((seen(of), told(of)), (merged, lost));
        }
    }
}

/// A person types on what they see while a sync brings the other text. What's typed stands, and the other is told of: never the two mixed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_is_typed_as_a_sync_brings_the_other_text_stands() {
    for (on_a, on_b, more) in [(LIGHTHOUSE, STORM, ", seen from a boat"), (STORM, LIGHTHOUSE, ", seen from a boat"), (LIGHTHOUSE, STORM, ", seen "), (STORM, LIGHTHOUSE, ", seen ")] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| {
            written.stamp_vocab();
            written.boxes[0].set("description", json!(FOX));
        });
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        save(&a, "one", json!({"description": on_a})).await;
        save(&b, "one", json!({"description": on_b})).await;
        let heads = a.0.folder.reading_document(|_, heads| heads).unwrap();
        for of in [&b, &a] {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
        let to = format!("{on_a}{more}");
        let (status, said) = ask("PATCH", &a, "assets/one", json!({"fields": {}, "typed": {"heads": heads, "fields": {"description": edits(on_a, &to)}, "to": {"description": to}}})).await;
        assert_eq!(status, 200, "{said}");
        for of in [&a, &b] {
            f.sync_open(&of.1, &of.0).await.unwrap();
            assert_eq!((field(of, "one", "description"), told(of)), (json!(to.trim_end()), vec![on_b.to_owned()]), "{more:?}");
        }
    }
}

/// Whoever goes on writing without knowing that a sync decided meanwhile: the other text is still told of, by what stands then.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_other_text_is_told_of_while_one_goes_on() {
    for (on_a, on_b) in [(LIGHTHOUSE, STORM), (STORM, LIGHTHOUSE)] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| {
            written.stamp_vocab();
            written.boxes[0].set("description", json!(FOX));
        });
        f.replicas().await;
        let c = f.home.path().join("C");
        f.clone_to(&c).await;
        let [a, b, c] = [calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await, calcifer(&f, "cc", &c).await];
        save(&a, "one", json!({"description": on_a})).await;
        save(&b, "one", json!({"description": on_b})).await;
        // B decides, and A goes on before it hears of that.
        for of in [&a, &b] {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
        let more = format!("{on_a}, wide shot");
        save(&a, "one", json!({"description": more})).await;
        for of in [&a, &b] {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
        let is = field(&a, "one", "description");
        let other = if is == json!(more) { on_b.to_owned() } else { more.clone() };
        assert!([json!(more), json!(on_b)].contains(&is), "{is}");
        for of in [&a, &b] {
            assert_eq!((field(of, "one", "description"), told(of)), (is.clone(), vec![other.clone()]));
        }
        // The third has another text yet, and knows of neither.
        let boat = "an empty boat drifts across a lake of glass";
        save(&c, "one", json!({"description": boat})).await;
        for of in [&c, &a, &b, &c] {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
        let mut texts = vec![boat.to_owned(), more, on_b.to_owned()];
        let is = field(&a, "one", "description");
        texts.retain(|text| is != json!(text));
        assert_eq!(texts.len(), 2, "{is}");
        texts.sort();
        for of in [&a, &b, &c] {
            let mut told = told(of);
            told.sort();
            assert_eq!((field(of, "one", "description"), told), (is.clone(), texts.clone()));
        }
    }
}

/// Before the sync, one wrote a text anew and then changed a word of it. The step back over the word takes only that, and the next brings the
/// other's text.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn undo_of_a_small_change_keeps_the_other_text_told_of() {
    for (on_a, on_b) in [(LIGHTHOUSE, STORM), (STORM, LIGHTHOUSE)] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| {
            written.stamp_vocab();
            written.boxes[0].set("description", json!(FOX));
        });
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        let more = format!("{on_a}, wide shot");
        for words in [on_a, &more] {
            save(&a, "one", json!({"description": words})).await;
        }
        save(&b, "one", json!({"description": on_b})).await;
        for of in [&a, &b, &a] {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
        if field(&a, "one", "description") != json!(more) {
            continue;
        }
        let steps = [("undo", on_a, vec![on_b.to_owned()]), ("undo", on_b, vec![]), ("redo", on_a, vec![on_b.to_owned()]), ("redo", &more[..], vec![on_b.to_owned()])];
        for (way, right, lost) in steps {
            let (status, said) = ask("POST", &a, &format!("history/{way}"), json!({})).await;
            assert_eq!(status, 200, "{way}: {said}");
            assert_eq!((field(&a, "one", "description"), told(&a)), (json!(right), lost), "{way}");
        }
        return;
    }
    panic!("A's text never stood");
}

/// One empties their text without knowing that it stands against another's. Undo brings their own text back, and the next step the other's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn undo_of_an_emptied_text_brings_what_it_emptied() {
    for (on_a, on_b) in [(LIGHTHOUSE, STORM), (STORM, LIGHTHOUSE)] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| {
            written.stamp_vocab();
            written.boxes[0].set("description", json!(FOX));
        });
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        save(&a, "one", json!({"description": on_a})).await;
        save(&b, "one", json!({"description": on_b})).await;
        for of in [&a, &b] {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
        if field(&b, "one", "description") != json!(on_a) {
            continue;
        }
        save(&a, "one", json!({"description": ""})).await;
        for of in [&a, &b, &a] {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
        assert_eq!((field(&a, "one", "description"), told(&a)), (json!(""), vec![on_b.to_owned()]));
        let steps = [("undo", on_a, vec![on_b.to_owned()]), ("undo", on_b, vec![]), ("redo", on_a, vec![on_b.to_owned()]), ("redo", "", vec![on_b.to_owned()])];
        for (way, right, lost) in steps {
            let (status, said) = ask("POST", &a, &format!("history/{way}"), json!({})).await;
            assert_eq!(status, 200, "{way}: {said}");
            assert_eq!((field(&a, "one", "description"), told(&a)), (json!(right), lost), "{way}");
        }
        return;
    }
    panic!("A's text never stood");
}

/// Words typed in a field that was taken out meanwhile stay whole.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn words_typed_in_a_field_taken_out_meanwhile_stay_whole() {
    for out in [Value::Null, json!("")] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| {
            written.stamp_vocab();
            written.boxes[0].set("description", json!("a fox"));
        });
        let a = calcifer(&f, "ca", &f.a).await;
        let heads = a.0.folder.reading_document(|_, heads| heads).unwrap();
        save(&a, "one", json!({"description": out})).await;
        let body = json!({"fields": {}, "typed": {"heads": heads, "fields": {"description": edits("a fox", "a fox on a pier")}, "to": {"description": "a fox on a pier"}}});
        let (status, said) = ask("PATCH", &a, "assets/one", body).await;
        assert_eq!((status, field(&a, "one", "description")), (200, json!("a fox on a pier")), "{said}");
    }
}

/// Three computers change and rewrite one text, and now and then another box, and sync in any order: at the end it's the same on all, no text has words of two that were written
/// anew, and each that didn't stand is told of or in the history.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn three_computers_rewrite_one_text_in_any_order() {
    let mut wrong = vec![];
    for seed in 1..=12u64 {
        let mut dice = Dice(seed.wrapping_mul(0xD134_2543_DE82_EF95) | 1);
        let f = Fixture::new().await;
        // Each text written anew has words of its own.
        let mut texts = 0;
        let mut anew = || { texts += 1; (0..6).map(|word| format!("t{texts}w{word}")).collect::<Vec<_>>().join(" ") };
        let first = anew();
        edit(&f.a, |_, written| {
            written.stamp_vocab();
            written.boxes[0].set("description", json!(first));
            written.added("two", KLEIN, json!({"node_kind": "image", "prompt": "two"}).as_object().unwrap()).unwrap();
        });
        f.replicas().await;
        let c = f.home.path().join("C");
        f.clone_to(&c).await;
        let computers = [calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await, calcifer(&f, "cc", &c).await];
        let of_texts = |words: &str| words.split_whitespace().map(|word| word.split_once('w').unwrap().0.to_owned()).collect::<BTreeSet<String>>();
        let (mut trail, mut saved) = (vec![], vec![]);
        for step in 0..14 {
            let at = dice.roll(3);
            let of = &computers[at];
            let is = field(of, "one", "description").as_str().unwrap().to_owned();
            match dice.roll(6) {
                0 => {
                    saved.push(anew());
                    save(of, "one", json!({"description": saved.last()})).await;
                }
                1 => {
                    let mut words: Vec<_> = is.split_whitespace().map(str::to_owned).collect();
                    let text = words[0].split_once('w').unwrap().0.to_owned();
                    words.insert(dice.roll(words.len() + 1), format!("{text}w{}", 100 + step));
                    save(of, "one", json!({"description": words.join(" ")})).await;
                }
                2 => save(of, "two", json!({"prompt": format!("Gulls, {step}")})).await,
                _ => drop(f.sync_open(&of.1, &of.0).await.unwrap()),
            }
            let now = field(of, "one", "description").as_str().unwrap().to_owned();
            trail.push(format!("{at}: {now}"));
            if of_texts(&now).len() != 1 {
                wrong.push(format!("run {seed}: two texts in one\n{}", trail.join("\n")));
                break;
            }
        }
        for of in computers.iter().chain(&computers).chain(&computers) {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
        let ends = [0, 1, 2].map(|at| (field(&computers[at], "one", "description"), told(&computers[at])));
        if ends[0] != ends[1] || ends[0] != ends[2] {
            wrong.push(format!("run {seed}: {ends:#?}\n{}", trail.join("\n")));
        }
        // What isn't told of any more, as somebody changed the text that stood, is still in the history.
        let history: String = computers[0].0.folder.document().unwrap().unwrap().ops().unwrap().into_iter().map(|row| row.changes).collect();
        if let Some(gone) = saved.iter().find(|text| !history.contains(text.as_str())) {
            wrong.push(format!("run {seed}: {gone} is nowhere\n{}", trail.join("\n")));
        }
    }
    assert!(wrong.is_empty(), "{} wrong\n{}", wrong.len(), wrong[0]);
}

/// A draft written on one computer is on the other once they synced, and what each typed in another draft stands in that one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drafts_go_to_every_computer() {
    let f = Fixture::new().await;
    f.replicas().await;
    let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
    let sync = async || {
        for of in [&a, &b, &a] {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
    };
    let drafts = |of: &Computer| field(of, "one", "drafts")["kept"].clone();
    for (draft, words) in [("night", FOX), ("noon", LIGHTHOUSE)] {
        let (status, said) = ask("PUT", &a, &format!("assets/one/drafts/{draft}"), json!({"tool": "flux.3-klein/image", "fields": {"prompt": words}})).await;
        assert_eq!(status, 200, "{said}");
    }
    sync().await;
    assert_eq!((&drafts(&b)["night"]["fields"]["prompt"], &drafts(&b)["noon"]["fields"]["prompt"]), (&json!(FOX), &json!(LIGHTHOUSE)));

    for (of, draft, words) in [(&a, "night", "an old red fox in the snow at dawn, soft light"), (&b, "night", "a red fox in the snow at dusk, soft light"), (&b, "noon", STORM)] {
        let (status, said) = ask("PATCH", of, &format!("assets/one/drafts/{draft}"), json!({"fields": {"prompt": words}})).await;
        assert_eq!(status, 200, "{said}");
    }
    sync().await;
    for of in [&a, &b] {
        assert_eq!(drafts(of)["night"]["fields"]["prompt"], "an old red fox in the snow at dusk, soft light");
        assert_eq!(drafts(of)["noon"]["fields"]["prompt"], STORM);
        assert!(names::opened(&of.1).conflicts.is_empty());
    }
}

/// One computer opens another draft while the other types in the one that was open: each draft has its own words, on both, whoever syncs first. The
/// same if both open one, or both write one anew: then there are two of it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn words_stay_in_the_draft_they_were_typed_in() {
    for b_first in [false, true] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| written.boxes[0].set("prompt", Value::Null));
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        let sync = async || {
            for of in if b_first { [&b, &a, &b] } else { [&a, &b, &a] } {
                f.sync_open(&of.1, &of.0).await.unwrap();
            }
        };
        let does = async |of: &Computer, method: &str, draft: &str, body: Value| {
            let (status, said) = ask(method, of, &format!("assets/one/drafts/{draft}"), body).await;
            assert_eq!(status, 200, "{said}");
        };
        // What the box says, which draft is open, and the words of each draft: the open one's are the box's.
        let is = |of: &Computer| {
            let held = names::opened(&of.1).written.get("one").unwrap().map();
            let open = held["drafts"]["open"].as_str().unwrap_or_default().to_owned();
            let mut words: Vec<(String, String)> = held["drafts"]["kept"].as_object().unwrap().iter().map(|(id, draft)| (id.clone(), if *id == open { &held["prompt"] } else { &draft["fields"]["prompt"] }.as_str().unwrap().to_owned())).collect();
            words.sort();
            (open, words, held.get("aspect_ratio").cloned())
        };
        let both = |right: (&str, &[(&str, &str)], Option<Value>)| {
            let right = (right.0.to_owned(), right.1.iter().map(|(id, words)| ((*id).to_owned(), (*words).to_owned())).collect::<Vec<_>>(), right.2);
            assert_eq!([is(&a), is(&b)], [right.clone(), right], "B first: {b_first}");
            assert!([&a, &b].iter().all(|of| names::opened(&of.1).conflicts.is_empty()), "{:?}", names::opened(&a.1).conflicts);
        };
        const TOOL: &str = "flux.3-klein/image";
        does(&a, "PUT", "night", json!({"tool": TOOL, "fields": {"prompt": FOX, "aspect_ratio": "1:1"}})).await;
        does(&a, "PUT", "noon", json!({"tool": TOOL, "fields": {"prompt": LIGHTHOUSE, "aspect_ratio": "16:9"}})).await;
        does(&a, "PATCH", "night", json!({"active": true})).await;
        sync().await;
        both(("night", &[("night", FOX), ("noon", LIGHTHOUSE)], Some(json!("1:1"))));

        let old_fox = "an old red fox in the snow at dawn, soft light";
        does(&a, "PATCH", "noon", json!({"active": true})).await;
        does(&b, "PATCH", "night", json!({"fields": {"prompt": old_fox}})).await;
        sync().await;
        both(("noon", &[("night", old_fox), ("noon", LIGHTHOUSE)], Some(json!("16:9"))));

        // Both open the other one, and each changes another word of it.
        let (dusk, both_words) = ("an old red fox in the snow at dusk, soft light", "a very old red fox in the snow at dusk, soft light");
        for (of, words) in [(&a, dusk), (&b, "a very old red fox in the snow at dawn, soft light")] {
            does(of, "PATCH", "night", json!({"active": true})).await;
            does(of, "PATCH", "night", json!({"fields": {"prompt": words}})).await;
        }
        sync().await;
        let (open, words, _) = is(&a);
        assert_eq!((open.as_str(), is(&b)), ("night", is(&a)));
        assert!(words[0].1.contains("dusk") && words[0].1.contains("very old") && words[0].1.len() <= both_words.len() + 2, "{words:?}");

        // Both open one and write it anew: neither text is lost.
        for (of, words) in [(&a, STORM), (&b, "Two brass lamps on a workbench, warm light from the left")] {
            does(of, "PATCH", "noon", json!({"active": true, "fields": {"prompt": words}})).await;
        }
        sync().await;
        let (open, words, _) = is(&a);
        assert_eq!((open.as_str(), words.len(), is(&b)), ("noon", 3, is(&a)));
        assert!([STORM, "Two brass lamps on a workbench, warm light from the left"].iter().all(|text| words.iter().any(|(_, held)| held == text)), "{words:?}");
    }
}

/// The drafts of box `one` on `of`, by their words, the open one marked: its words are the box's. And what the box says.
fn drafts_on(of: &Computer) -> (BTreeSet<(bool, String)>, Value) {
    let held = names::opened(&of.1).written.get("one").unwrap().map();
    let open = held.get("drafts").and_then(|drafts| drafts.get("open")?.as_str().map(str::to_owned));
    let kept = held.get("drafts").and_then(|drafts| drafts.get("kept")?.as_object().cloned()).unwrap_or_default();
    let words = |is_open: bool, draft: &Value| if is_open { &held["prompt"] } else { &draft["fields"]["prompt"] }.as_str().unwrap_or_default().to_owned();
    let drafts = kept.iter().map(|(id, draft)| { let is_open = open.as_ref() == Some(id); (is_open, words(is_open, draft)) }).collect();
    (drafts, json!([held.get("tool"), held.get("prompt"), held.get("aspect_ratio")]))
}

async fn does(of: &Computer, method: &str, draft: &str, body: Value) {
    let (status, said) = ask(method, of, &format!("assets/one/drafts/{draft}"), body).await;
    assert_eq!(status, 200, "{said}");
}

const KLEIN: &str = "flux.3-klein/image";
fn picture(words: &str, shape: &str) -> Value { json!({"tool": KLEIN, "fields": {"prompt": words, "aspect_ratio": shape}}) }

/// One computer opens a draft that the other takes out: it stays, open, and the box has its words, model and settings on both. The same the other way
/// round, and one that nobody opened goes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_draft_that_is_opened_here_and_taken_out_there_stays() {
    for (b_first, opens) in [(false, true), (true, true), (false, false), (true, false)] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| written.boxes[0].set("prompt", Value::Null));
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        let sync = async || for of in if b_first { [&b, &a, &b] } else { [&a, &b, &a] } { f.sync_open(&of.1, &of.0).await.unwrap(); };
        does(&a, "PUT", "night", picture(FOX, "1:1")).await;
        does(&a, "PUT", "noon", picture(LIGHTHOUSE, "16:9")).await;
        does(&a, "PATCH", "night", json!({"active": true})).await;
        sync().await;
        if opens { does(&a, "PATCH", "noon", json!({"active": true})).await } else { save(&a, "one", json!({"description": "The coast"})).await }
        does(&b, "DELETE", "noon", Value::Null).await;
        sync().await;
        let right = match opens {
            true => ([(false, FOX.to_owned()), (true, LIGHTHOUSE.to_owned())].into(), json!([KLEIN, LIGHTHOUSE, "16:9"])),
            false => ([(true, FOX.to_owned())].into(), json!([KLEIN, FOX, "1:1"])),
        };
        assert_eq!([drafts_on(&a), drafts_on(&b)], [right.clone(), right], "B first: {b_first}, opened: {opens}");
        // The open one taken out here and the box changed there: it says what it said, with none open.
        does(&b, "DELETE", if opens { "noon" } else { "night" }, Value::Null).await;
        save(&a, "one", json!({"description": "The coast at night"})).await;
        sync().await;
        assert_eq!(drafts_on(&a), drafts_on(&b));
        assert_eq!(drafts_on(&a).1, if opens { json!([KLEIN, LIGHTHOUSE, "16:9"]) } else { json!([KLEIN, FOX, "1:1"]) });
    }
}

/// A sync has put the drafts together on one computer, and the other, which hasn't heard of it, writes one more and changes another: all are there.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_draft_written_while_another_computer_merges_is_kept() {
    let f = Fixture::new().await;
    edit(&f.a, |_, written| written.boxes[0].set("prompt", Value::Null));
    f.replicas().await;
    let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
    does(&a, "PUT", "night", picture(FOX, "1:1")).await;
    does(&a, "PUT", "noon", picture(LIGHTHOUSE, "16:9")).await;
    does(&a, "PATCH", "night", json!({"active": true})).await;
    for of in [&a, &b, &a] { f.sync_open(&of.1, &of.0).await.unwrap(); }
    // A opens the other one, B types; B hears of A and puts them together. A hasn't heard of that.
    does(&a, "PATCH", "noon", json!({"active": true})).await;
    f.sync_open(&a.1, &a.0).await.unwrap();
    does(&b, "PATCH", "night", json!({"fields": {"prompt": "an old red fox in the snow at dawn, soft light"}})).await;
    f.sync_open(&b.1, &b.0).await.unwrap();
    does(&a, "PUT", "storm", picture(STORM, "4:3")).await;
    does(&a, "PATCH", "night", json!({"fields": {"aspect_ratio": "3:2"}})).await;
    for of in [&a, &b, &a] { f.sync_open(&of.1, &of.0).await.unwrap(); }
    let right = ([(false, "an old red fox in the snow at dawn, soft light".to_owned()), (true, LIGHTHOUSE.to_owned()), (false, STORM.to_owned())].into(), json!([KLEIN, LIGHTHOUSE, "16:9"]));
    assert_eq!([drafts_on(&a), drafts_on(&b)], [right.clone(), right]);
    let shape = |of: &Computer| field(of, "one", "drafts")["kept"]["night"]["fields"]["aspect_ratio"].clone();
    assert_eq!([shape(&a), shape(&b)], [json!("3:2"), json!("3:2")]);
}

/// What an update does: two computers each have old drafts of one box beside the project, both get this version, and then they sync. Every draft of
/// both is there, on both, whoever syncs first, also where both had the first one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn old_drafts_of_two_computers_are_all_there_after_an_update() {
    for (b_first, open) in [(false, false), (true, false), (false, true), (true, true)] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| written.boxes[0].set("prompt", json!(FOX)));
        f.replicas().await;
        for (dir, own) in [(&f.a, [("a-1", LIGHTHOUSE), ("a-2", "Gulls over a grey sea")]), (&f.b, [("b-1", STORM), ("b-2", "Two brass lamps on a workbench")])] {
            let folder = crate::project::Folder::at(dir);
            let held = folder.reading_boxes(|written| crate::project::unseen::id_of(&written.boxes[0])).unwrap();
            folder.journal_write(|tx| {
                tx.execute_batch("CREATE TABLE project_drafts (box TEXT NOT NULL, id TEXT NOT NULL, number INTEGER NOT NULL, at_ms INTEGER NOT NULL, active INTEGER NOT NULL, record TEXT NOT NULL, gone_ms INTEGER, PRIMARY KEY (box, id)) STRICT, WITHOUT ROWID;")?;
                for (n, (id, words)) in own.iter().chain([&("shared", FOX)]).enumerate() {
                    tx.execute("INSERT INTO project_drafts (box, id, number, at_ms, active, record) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                        rusqlite::params![held, id, n as i64 + 1, 1000 + n as i64, open && *id == "shared", json!([KLEIN, {"prompt": words, "aspect_ratio": "1:1"}]).to_string()])?;
                }
                Ok(())
            }).unwrap();
            crate::project::draft_takes::move_in(&folder).unwrap();
        }
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        for of in if b_first { [&b, &a, &b] } else { [&a, &b, &a] } { f.sync_open(&of.1, &of.0).await.unwrap(); }
        let all: BTreeSet<(bool, String)> = [LIGHTHOUSE, "Gulls over a grey sea", STORM, "Two brass lamps on a workbench"].map(|words| (false, words.to_owned())).into_iter().chain([(open, FOX.to_owned())]).collect();
        for of in [&a, &b] {
            let (drafts, says) = drafts_on(of);
            assert_eq!((drafts, &says[1]), (all.clone(), &json!(FOX)), "B first: {b_first}, open: {open}");
        }
    }
}

/// With no draft open on B, only a setting is changed there, while A opens a draft with the same words: both are there, as they aren't alike.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_loose_text_with_another_setting_is_kept() {
    for b_first in [false, true] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| { written.boxes[0].set("prompt", json!(FOX)); written.boxes[0].set("aspect_ratio", json!("1:1")) });
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        does(&a, "PUT", "night", picture(FOX, "1:1")).await;
        does(&a, "PATCH", "night", json!({"active": true})).await;
        save(&b, "one", json!({"aspect_ratio": "3:2"})).await;
        for of in if b_first { [&b, &a, &b] } else { [&a, &b, &a] } { f.sync_open(&of.1, &of.0).await.unwrap(); }
        assert_eq!(drafts_on(&a), drafts_on(&b));
        let held = field(&a, "one", "drafts");
        let open = held["open"].as_str().unwrap().to_owned();
        let mut shapes: Vec<Value> = held["kept"].as_object().unwrap().iter().filter(|(id, _)| **id != open).map(|(_, draft)| draft["fields"]["aspect_ratio"].clone()).collect();
        shapes.push(field(&a, "one", "aspect_ratio"));
        assert!(shapes.contains(&json!("3:2")) && shapes.contains(&json!("1:1")), "B first: {b_first}: {shapes:?}");
    }
}

/// Two computers, neither knowing of the other, each write a box's first draft by the page's route: both are there, open or not, and what the box said.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_first_drafts_of_two_computers_are_both_kept() {
    for (b_first, open) in [(false, false), (true, false), (false, true), (true, true)] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| written.boxes[0].set("prompt", json!(FOX)));
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        for (of, draft, words) in [(&a, "night", LIGHTHOUSE), (&b, "noon", STORM)] {
            does(of, "PUT", draft, picture(words, "1:1")).await;
            if open { does(of, "PATCH", draft, json!({"active": true})).await }
        }
        for of in if b_first { [&b, &a, &b] } else { [&a, &b, &a] } { f.sync_open(&of.1, &of.0).await.unwrap(); }
        assert_eq!(drafts_on(&a), drafts_on(&b));
        let (drafts, says) = drafts_on(&a);
        let words: BTreeSet<&str> = drafts.iter().map(|(_, words)| words.as_str()).chain(says[1].as_str()).collect();
        assert_eq!(words, [FOX, LIGHTHOUSE, STORM].into(), "B first: {b_first}, open: {open}: {drafts:?}");
        assert_eq!(drafts.iter().filter(|(is_open, _)| *is_open).count(), usize::from(open));
    }
}

/// One computer takes a draft out while the other writes on in it, with nobody opening any: it stays, with what was written, on both. It goes on both if
/// nobody wrote in it, or both took it out. The same for a box's only draft, and beside another one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_draft_taken_out_here_and_written_on_there_stays() {
    for (b_first, beside, there) in [(false, false, "writes"), (true, false, "writes"), (false, true, "writes"), (true, true, "writes"), (false, true, "sets"), (false, false, ""), (true, true, ""), (false, true, "takes"),
        (false, true, "rewrites"), (true, false, "rewrites"), (false, true, "rewrites, writes")] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| written.boxes[0].set("prompt", json!(FOX)));
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        let sync = async || for of in if b_first { [&b, &a, &b] } else { [&a, &b, &a] } { f.sync_open(&of.1, &of.0).await.unwrap(); };
        if beside { does(&a, "PUT", "noon", picture(STORM, "4:3")).await }
        does(&a, "PUT", "night", picture(LIGHTHOUSE, "1:1")).await;
        sync().await;
        does(&a, "DELETE", "night", Value::Null).await;
        match there {
            "writes" => does(&b, "PATCH", "night", json!({"fields": {"prompt": "A lighthouse on a cliff at dawn, heavy rain, long exposure"}})).await,
            "sets" => does(&b, "PATCH", "night", json!({"fields": {"aspect_ratio": "3:2"}})).await,
            "takes" => does(&b, "DELETE", "night", Value::Null).await,
            // What a machine wrote with it is nobody's words.
            "rewrites" => does(&b, "PATCH", "night", json!({"fields": {"enhanced": {KLEIN: {"prompt": "A tall lighthouse, softly lit"}}}})).await,
            "rewrites, writes" => does(&b, "PATCH", "night", json!({"fields": {"prompt": "A lighthouse on a cliff at dawn, heavy rain, long exposure", "enhanced": {KLEIN: {"prompt": "A tall lighthouse, softly lit"}}}})).await,
            _ => save(&b, "one", json!({"description": "The coast"})).await,
        }
        sync().await;
        let night = match there { "writes" | "rewrites, writes" => Some("A lighthouse on a cliff at dawn, heavy rain, long exposure"), "sets" => Some(LIGHTHOUSE), _ => None };
        let right: BTreeSet<(bool, String)> = night.into_iter().chain(beside.then_some(STORM)).map(|words| (false, words.to_owned())).collect();
        for of in [&a, &b] {
            let (drafts, says) = drafts_on(of);
            assert_eq!((drafts, &says[1]), (right.clone(), &json!(FOX)), "B first: {b_first}, beside another: {beside}, there: {there}");
        }
        if there == "sets" { assert_eq!(field(&b, "one", "drafts")["kept"]["night"]["fields"]["aspect_ratio"], "3:2"); }
        if there == "rewrites, writes" { assert_eq!(field(&a, "one", "drafts")["kept"]["night"]["fields"]["enhanced"][KLEIN]["prompt"], "A tall lighthouse, softly lit"); }
    }
}

/// A take of a draft that isn't open lands on one computer, and the draft goes there. The other has written on in it meanwhile: it stays, on both.
/// If nobody did, it goes on both.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_draft_written_on_elsewhere_stays_as_its_take_lands() {
    use crate::project::{Folder, draft_takes};
    for (b_first, wrote) in [(false, true), (true, true), (false, false)] {
        let f = Fixture::new().await;
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        does(&a, "PUT", "night", picture(FOX, "1:1")).await;
        for of in [&a, &b] { f.sync_open(&of.1, &of.0).await.unwrap(); }
        let folder = Folder::at(&f.a);
        let drafted = draft_takes::ask(&mut folder.written().unwrap(), &["one".to_owned()], "night").unwrap();
        folder.act(|| draft_takes::landed(&folder, "one", "take-1", &drafted)).unwrap();
        assert!(drafts_on(&a).0.is_empty());
        if wrote { does(&b, "PATCH", "night", json!({"fields": {"aspect_ratio": "3:2"}})).await }
        for of in if b_first { [&b, &a, &b] } else { [&a, &b, &a] } { f.sync_open(&of.1, &of.0).await.unwrap(); }
        let left: BTreeSet<(bool, String)> = wrote.then(|| (false, FOX.to_owned())).into_iter().collect();
        assert_eq!([drafts_on(&a).0, drafts_on(&b).0], [left.clone(), left], "B first: {b_first}, wrote: {wrote}");
    }
}

/// Two computers have the words that a third wrote in the box, and changed other boxes since. One more, that hasn't heard of any of it, opens a draft:
/// those words become a draft on all, in whatever order the merge takes the three.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn words_that_two_computers_have_stay_as_a_third_opens_a_draft() {
    for round in 0..6 {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| {
            written.boxes[0].set("prompt", json!(FOX));
            for name in ["two", "three"] { written.added(name, KLEIN, json!({"node_kind": "image", "prompt": name}).as_object().unwrap()).unwrap(); }
        });
        f.replicas().await;
        let c = f.home.path().join("C");
        f.clone_to(&c).await;
        let (a, b, c) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await, calcifer(&f, "cc", &c).await);
        save(&b, "one", json!({"prompt": LIGHTHOUSE})).await;
        for of in [&b, &c] { f.sync_open(&of.1, &of.0).await.unwrap(); }
        save(&b, "two", json!({"prompt": format!("Two brass lamps, {round}")})).await;
        save(&c, "three", json!({"prompt": format!("Gulls over a grey sea, {round}")})).await;
        for of in [&b, &c] { f.sync_open(&of.1, &of.0).await.unwrap(); }
        does(&a, "PUT", "night", picture(STORM, "1:1")).await;
        does(&a, "PATCH", "night", json!({"active": true})).await;
        for of in [&a, &b, &c, &a] { f.sync_open(&of.1, &of.0).await.unwrap(); }
        for of in [&a, &b, &c] {
            let (drafts, says) = drafts_on(of);
            assert_eq!((drafts, &says[1]), ([(false, FOX.to_owned()), (false, LIGHTHOUSE.to_owned()), (true, STORM.to_owned())].into(), &json!(STORM)), "round {round}");
        }
    }
}

/// One computer opens a draft while the other takes out the only one it knows of: the first stays open, on both, and isn't there twice.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_draft_just_opened_stays_open_as_another_computer_takes_out_its_last() {
    for b_first in [false, true] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| written.boxes[0].set("prompt", json!(FOX)));
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        does(&a, "PUT", "noon", picture(STORM, "4:3")).await;
        for of in [&a, &b] { f.sync_open(&of.1, &of.0).await.unwrap(); }
        does(&a, "PUT", "night", picture(LIGHTHOUSE, "1:1")).await;
        does(&a, "PATCH", "night", json!({"active": true})).await;
        does(&b, "DELETE", "noon", Value::Null).await;
        for of in if b_first { [&b, &a, &b] } else { [&a, &b, &a] } { f.sync_open(&of.1, &of.0).await.unwrap(); }
        for of in [&a, &b] {
            assert_eq!(drafts_on(of), ([(false, FOX.to_owned()), (true, LIGHTHOUSE.to_owned())].into(), json!([KLEIN, LIGHTHOUSE, "1:1"])), "B first: {b_first}");
        }
    }
}

/// The open draft is a box's last, and one computer takes it out while the other writes on in it: it stays, open, with what was written. If nobody
/// wrote, it goes, and the box says its words.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_open_draft_stays_open_where_its_written_on() {
    for (b_first, wrote) in [(false, true), (true, true), (false, false), (true, false)] {
        let f = Fixture::new().await;
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        does(&a, "PUT", "night", picture(FOX, "1:1")).await;
        does(&a, "PATCH", "night", json!({"active": true})).await;
        for of in [&a, &b, &a] { f.sync_open(&of.1, &of.0).await.unwrap(); }
        for draft in names::opened(&a.1).written.get("one").unwrap().get("drafts").unwrap()["kept"].as_object().unwrap().keys().filter(|id| *id != "night") { does(&a, "DELETE", draft, Value::Null).await; }
        for of in [&a, &b, &a] { f.sync_open(&of.1, &of.0).await.unwrap(); }
        does(&b, "DELETE", "night", Value::Null).await;
        if wrote { save(&a, "one", json!({"prompt": "a red fox in the snow at dawn, soft light, seen from above"})).await } else { save(&a, "one", json!({"description": "The coast"})).await }
        for of in if b_first { [&b, &a, &b] } else { [&a, &b, &a] } { f.sync_open(&of.1, &of.0).await.unwrap(); }
        let right = match wrote {
            true => ([(true, "a red fox in the snow at dawn, soft light, seen from above".to_owned())].into(), json!([KLEIN, "a red fox in the snow at dawn, soft light, seen from above", "1:1"])),
            false => (BTreeSet::new(), json!([KLEIN, FOX, "1:1"])),
        };
        assert_eq!([drafts_on(&a), drafts_on(&b)], [right.clone(), right], "B first: {b_first}, wrote: {wrote}");
    }
}

/// Two computers wrote one text apart, and each has only seen its own; a third has both, and has written on since. The one that still has the first text
/// takes the last, in whatever order the merge takes the three: with none, and with a draft opened by the third.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_was_written_last_stands_over_what_two_sides_settled_before() {
    for (round, opens) in (0..8).map(|round| (round, round % 2 == 1)) {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| {
            written.boxes[0].set("prompt", json!(FOX));
            written.added("two", KLEIN, json!({"node_kind": "image", "prompt": "two"}).as_object().unwrap()).unwrap();
        });
        f.replicas().await;
        let c = f.home.path().join("C");
        f.clone_to(&c).await;
        let (a, b, c) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await, calcifer(&f, "cc", &c).await);
        save(&a, "one", json!({"prompt": LIGHTHOUSE})).await;
        save(&b, "one", json!({"prompt": STORM})).await;
        for of in [&a, &b, &a] { f.sync_open(&of.1, &of.0).await.unwrap(); }
        // B goes on in another box, which A gets beside its own next words.
        save(&b, "two", json!({"prompt": format!("Gulls, {round}")})).await;
        let last = "two brass lamps on a long workbench";
        if opens {
            does(&a, "PUT", "night", picture(last, "1:1")).await;
            does(&a, "PATCH", "night", json!({"active": true})).await;
        } else {
            save(&a, "one", json!({"prompt": last})).await;
        }
        save(&c, "two", json!({"aspect_ratio": "3:2"})).await;
        for of in [&b, &a, &c, &b, &a] { f.sync_open(&of.1, &of.0).await.unwrap(); }
        for of in [&a, &b, &c] {
            let (drafts, says) = drafts_on(of);
            assert_eq!((says[1].as_str(), drafts.iter().any(|(open, _)| *open)), (Some(last), opens), "round {round}: {drafts:?}");
        }
    }
}
