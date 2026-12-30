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

/// Three computers change and rewrite one text, and sync in any order: at the end it's the same on all, no text has words of two that were written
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
            match dice.roll(5) {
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
