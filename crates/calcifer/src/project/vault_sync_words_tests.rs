//! One text that computers change apart, each through a Calcifer of its own, and then sync (cl-1660).
use super::{*, undo::{Computer, Dice, ask}};
use crate::project::edits::edits;
use serde_json::{Value, json};

async fn save(of: &Computer, name: &str, body: Value) -> Value {
    let (status, said) = ask("PATCH", of, &format!("assets/{name}"), body).await;
    assert_eq!(status, 200, "{said}");
    serde_json::from_str(&said).unwrap()
}

fn words(of: &Computer, name: &str) -> String {
    let held = names::opened(&of.1);
    held.written.get(name).unwrap().get("description").and_then(Value::as_str).unwrap_or_default().to_owned()
}

/// Each saves once: both changes are in the text, in their places, and what neither changed is there once.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_saves_of_a_text_merge() {
    let long = (0..3000).map(|n| format!("word{n}")).collect::<Vec<_>>().join(" ");
    let around = |text: &str| format!("at dusk, {text}, in rain");
    let keys: String = (0..1000).map(|n| format!("\"key{n}\":\"v{n}\",")).collect();
    let row = |first: &str, last: &str| format!("{{\"first\":\"{first}\",{keys}\"last\":\"{last}\"}}");
    let cases = [
        ("both_ends", "a fox on a pier".into(), "a red fox on a pier".into(), "at dusk, a fox on a pier, in rain".into(), vec!["at dusk, a red fox on a pier, in rain".into()]),
        ("around", "a fox".into(), "at dusk, a fox, in rain".into(), "wide shot: a fox".into(), vec!["at dusk, wide shot: a fox, in rain".into(), "wide shot: at dusk, a fox, in rain".into()]),
        ("around_by_both", "一二".into(), "三一二四".into(), "五一二六".into(), ["三五一二四六", "三五一二六四", "五三一二四六", "五三一二六四"].map(String::from).to_vec()),
        ("replaced", "a red fox on a long pier".into(), "a blue fox on a short pier".into(), "a red fox sits on a long pier".into(), vec!["a blue fox sits on a short pier".into()]),
        // One takes out a word and the space beside it, and the other puts words right there: they stay words of their own.
        ("end_cut", "a fox on a pier".into(), "a fox on a long pier".into(), "a fox on a".into(), vec!["a fox on a long ".into()]),
        ("end_cut_replaced", "a fox on a pier".into(), "a fox by a pier".into(), "a fox on".into(), vec!["a fox by".into()]),
        ("start_cut", "a fox on a pier".into(), "a red fox on a pier".into(), "fox on a pier".into(), vec!["red fox on a pier".into()]),
        ("same_word", "a fox on a pier".into(), "a cat on a pier".into(), "a on a pier".into(), vec!["a cat on a pier".into()]),
        ("comma_cut", "a fox, red".into(), "a cat, red".into(), "a red".into(), vec!["a cat red".into()]),
        ("long", long.clone(), around(&long), long.replace("word1500 ", ""), vec![around(&long.replace("word1500 ", ""))]),
        ("no_spaces", row("one", "fox"), row("two", "fox"), row("one", "cat"), vec![row("two", "cat")]),
    ];
    let f = Fixture::new().await;
    for (name, from, ..) in &cases {
        add_box(&f.a, name, "");
        edit(&f.a, |_, written| written.boxes.iter_mut().find(|held| held.name == *name).unwrap().set("description", json!(from)));
    }
    f.replicas().await;
    let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
    for (name, _, on_a, on_b, _) in &cases {
        for (of, words) in [(&a, on_a), (&b, on_b)] {
            save(of, name, json!({"fields": {"description": words}})).await;
        }
    }
    for of in [&a, &b, &a] {
        f.sync_open(&of.1, &of.0).await.unwrap();
    }
    let said = |text: String| text.chars().take(200).collect::<String>();
    let wrong: Vec<_> = cases.iter().flat_map(|(name, .., wanted)| [&a, &b].map(|of| (name, words(of, name), wanted)))
        .filter(|(_, is, wanted)| !wanted.contains(is)).map(|(name, is, _)| (name, said(is))).collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Each made a box of one name: in the words of the one renamed, its mentions change and nothing else.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_box_renamed_by_a_merge_changes_only_its_mentions() {
    let f = Fixture::new().await;
    f.replicas().await;
    for (dir, shot) in [(&f.a, "shot_a"), (&f.b, "shot_b")] {
        add_box(dir, "hero", "a person");
        add_box(dir, shot, "<hero>, a fox (near <hero>:1.3), <hero>!");
    }
    for dir in [&f.a, &f.b, &f.a] {
        f.sync(dir).await;
    }
    let said = [&f.a, &f.b].map(|dir| {
        let held = names::opened(dir);
        ["shot_a", "shot_b"].map(|shot| held.written.get(shot).unwrap().get("prompt").unwrap().as_str().unwrap().to_owned())
    });
    let mut one = said[0].clone();
    one.sort();
    assert_eq!(one, ["<hero>, a fox (near <hero>:1.3), <hero>!", "<hero_2>, a fox (near <hero_2>:1.3), <hero_2>!"]);
    assert_eq!(said[0], said[1]);
}

/// The words of a text: each is a letter that no other word has.
fn letters(text: &str) -> Vec<char> {
    text.chars().filter(|letter| letter.is_alphabetic()).collect()
}

/// What all saves of a run were: each text as it was saved, all words written, and those taken out.
#[derive(Default)]
struct Saves { texts: Vec<Vec<char>>, made: Vec<char>, out: BTreeSet<char> }

impl Saves {
    /// `text` after up to three changes: words put in, some at both ends, and words taken out.
    fn next(&mut self, dice: &mut Dice, text: &str) -> String {
        let mut words: Vec<String> = text.split_whitespace().map(str::to_owned).collect();
        let mut new = || {
            let letter = char::from_u32(0x100 + self.made.len() as u32).unwrap();
            self.made.push(letter);
            format!("{letter}{}", [",", "", "", ""][self.made.len() % 4])
        };
        if dice.roll(3) == 0 {
            words.insert(0, new());
            words.push(new());
        }
        for _ in 0..1 + dice.roll(3) {
            if dice.roll(3) == 0 && !words.is_empty() {
                self.out.extend(letters(&words.remove(dice.roll(words.len()))));
            } else {
                words.insert(dice.roll(words.len() + 1), new());
            }
        }
        let text = words.join(" ");
        self.texts.push(letters(&text));
        text
    }
}

/// Three computers write in one text, whole as a chat or the CLI does, or as the page does, on the words it read last: at the end it's the
/// same on all, each word is there once unless it was taken out, a word of its own, and in the order of each save.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn each_word_is_there_once_and_in_its_place() {
    // In 5, 28 and 45 words ran together before a merge parted them. In the last four, words taken out came back or changed places while it put
    // the words beside a space in anew.
    const SEEDS: [u64; 10] = [1, 2, 3, 5, 28, 45, 324, 354, 455, 635];
    let mut wrong = vec![];
    for seed in SEEDS {
        let mut dice = Dice(seed.wrapping_mul(0xD134_2543_DE82_EF95) | 1);
        let f = Fixture::new().await;
        let mut saves = Saves::default();
        // Long enough that no side ever leaves less than half of it: here it's always one text (cl-1574).
        let mut first = String::new();
        while letters(&first).len() < 60 {
            first = saves.next(&mut dice, &first);
        }
        edit(&f.a, |_, written| {
            written.stamp_vocab();
            written.boxes[0].set("description", json!(first));
        });
        f.replicas().await;
        let c = f.home.path().join("C");
        f.clone_to(&c).await;
        let computers = [calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await, calcifer(&f, "cc", &c).await];
        let read = |of: &Computer| (words(of, "one"), of.0.folder.reading_document(|_, heads| heads).unwrap());
        let mut pages = [0, 1, 2].map(|at| read(&computers[at]));
        let mut trail = vec![];
        for _ in 0..30 {
            let at = dice.roll(3);
            let of = &computers[at];
            match dice.roll(10) {
                0..=2 => {
                    let to = saves.next(&mut dice, &words(of, "one"));
                    trail.push(format!("{at} saves {to}"));
                    save(of, "one", json!({"fields": {"description": to}})).await;
                }
                3..=5 => {
                    let (shown, heads) = &pages[at];
                    let to = saves.next(&mut dice, shown);
                    trail.push(format!("{at} types {to}"));
                    let said = save(of, "one", json!({"fields": {}, "typed": {"heads": heads, "fields": {"description": edits(shown, &to)}, "to": {"description": to}}})).await;
                    pages[at] = (said["fields"]["description"].as_str().unwrap_or_default().to_owned(), serde_json::from_value(said["heads"].clone()).unwrap());
                }
                6 => pages[at] = read(of),
                _ => drop(f.sync_open(&of.1, &of.0).await.unwrap()),
            }
            trail.push(format!("  {at} {}", words(of, "one")));
        }
        for of in computers.iter().chain(&computers).chain(&computers) {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
        let texts = [0, 1, 2].map(|at| words(&computers[at], "one"));
        let is = letters(&texts[0]);
        let mut there = is.clone();
        there.sort_unstable();
        let wanted: Vec<char> = saves.made.into_iter().filter(|word| !saves.out.contains(word)).collect();
        let moved = saves.texts.iter().any(|saved| {
            let places: Vec<_> = saved.iter().filter_map(|word| is.iter().position(|is| is == word)).collect();
            !places.is_sorted()
        });
        assert!(computers.iter().all(|of| names::opened(&of.1).conflicts.is_empty()), "run {seed}: decided");
        let joined = texts[0].split_whitespace().any(|word| letters(word).len() > 1);
        if there != wanted || moved || joined || texts.iter().any(|text| *text != texts[0]) {
            wrong.push(format!("run {seed}: moved {moved}, joined {joined}, wanted {wanted:?}\n{texts:#?}\n{}", trail.join("\n")));
        }
    }
    assert!(wrong.is_empty(), "{} of {} runs\n{}", wrong.len(), SEEDS.len(), wrong[0]);
}
