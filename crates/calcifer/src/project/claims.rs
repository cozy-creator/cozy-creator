//! What an assistant says it did, against what Cozy did for it. A model told every result still said now and then that a picture was rendered that
//! wasn't, or gave another length than the one it had just been told (cl-1928). Such an answer gets a line of Cozy's below it, taken from what was
//! done alone: so where the answer didn't mean it that way, the line is true all the same.
use serde_json::Value;

use super::{chat::{self, Did, Turn}, folder::Lock, meant};

/// Words that make a sentence say something else than that it's done.
const OPEN: [&str; 40] = [
    "not", "nothing", "never", "no", "none", "yet", "once", "when", "if", "want", "can", "could", "will", "would", "shall", "should", "before", "until", "after", "ready", "nicht", "nichts", "nie", "kein", "keine",
    "keins", "noch", "wenn", "sobald", "soll", "sollen", "kann", "könnte", "werde", "wird", "würde", "willst", "möchtest", "bevor", "bereit",
];

/// Words that tell of a part of a box or of a film, which a write takes out and brings back as well.
const PART: [&str; 18] = ["from", "out", "prompt", "words", "word", "text", "sentence", "line", "setting", "shot", "clip", "film", "timeline", "aus", "vom", "von", "satz", "szene"];

/// What was done for one message, by its answers' calls.
#[derive(Default)]
struct Done {
    /// Anything was called that changes the project.
    acted: bool,
    /// Something was written.
    wrote: bool,
    rendered: bool,
    deleted: bool,
    undone: bool,
    /// The boxes it wrote last without a character the person had named, and who that is.
    without: Vec<(String, Vec<String>)>,
    /// The film planned last, and how long it is.
    film: Option<(String, f64)>,
}

impl Done {
    fn of(turns: &[&Turn]) -> Self {
        let calls: Vec<(&str, &Did)> = turns.iter().flat_map(|turn| turn.own().filter_map(|call| Some((call.name.as_str(), turn.did.get(&call.id)?)))).collect();
        let did = |name: &str| calls.iter().any(|(called, did)| *called == name && !did.failed);
        let acted = calls.iter().any(|(called, _)| ["write_box", "plan_timeline", "delete_box", "render", "undo"].contains(called));
        // The newest answer is first, and only the last that was written in a box counts.
        let mut seen = vec![];
        let wrote = turns.iter().flat_map(|turn| turn.own().filter_map(|call| turn.did.get(&call.id)).collect::<Vec<_>>().into_iter().rev()).filter(|did| !did.failed && did.saw.is_some());
        let wrote = wrote.filter_map(|did| Some((&did.made.first()?.name, &did.without))).filter(|(name, _)| !seen.contains(name) && { seen.push(*name); true });
        let without = wrote.filter(|(_, without)| !without.is_empty()).map(|(name, without)| (name.clone(), without.clone())).collect();
        let planned = turns.iter().find_map(|turn| turn.own().filter(|call| call.name == "plan_timeline").filter_map(|call| turn.did.get(&call.id).filter(|did| !did.failed)).last());
        let film = planned.and_then(|did| serde_json::from_str::<Value>(did.output.lines().next()?).ok()).and_then(|said| Some((said["timeline"].as_str()?.to_owned(), said["length_s"].as_f64()?)));
        Self { film, without, acted, wrote: calls.iter().any(|(_, did)| !did.failed && did.saw.is_some() && !did.made.is_empty()), rendered: did("render"), deleted: did("delete_box") || did("undo"), undone: did("undo") }
    }
}

/// The same of the answer of turn `turn` in box `name`, as it lands.
pub(super) fn right(lock: &Lock, name: &str, turn: &Turn, text: String) -> String {
    let before = turn.after.as_ref().filter(|_| !turn.asks()).and_then(|after| lock.asset(name).and_then(|held| Some(chat::line(held, held.by_id(after)?).0))).unwrap_or_default();
    let asked = before.iter().position(|(_, turn)| turn.asks()).map_or(before.len(), |at| at + 1);
    put_right(text, &before[..asked].iter().map(|(_, turn)| *turn).collect::<Vec<_>>())
}

/// `text`, an answer that calls nothing more, with what it says is done and isn't put right below it. `turns`: the answers before it to the same message.
fn put_right(text: String, turns: &[&Turn]) -> String {
    let done = Done::of(turns);
    let parts = meant::sentences(&text).into_iter().flat_map(|sentence| sentence.split(['—', '–', ';'])).filter(|part| !part.ends_with('?'));
    let says: Vec<Vec<String>> = parts.map(words).filter(|words| !words.iter().any(|word| OPEN.contains(&&**word) || word.ends_with("n't"))).collect();
    // A film's length, if a sentence on all of it gives another.
    let long = done.film.as_ref().filter(|(_, long)| {
        let of_all = meant::sentences(&text).into_iter().filter(|sentence| {
            let words = words(sentence);
            let film = words.windows(2).any(|two| ["film", "timeline"].contains(&&*two[0]) && ["is", "runs", "lasts", "now", "ist", "dauert", "läuft"].contains(&&*two[1]));
            film || has(&words, &["total", "totals", "totaling", "totalling", "altogether", "insgesamt", "gesamt"])
        });
        let said: Vec<f64> = of_all.flat_map(seconds).collect();
        !said.is_empty() && said.iter().all(|said| (said - long).abs() > 0.5)
    });
    let mut wrong: Vec<(&str, &str)> = vec![];
    if !done.rendered && says.iter().any(|words| claims(words, &["rendered", "gerendert"], done.acted) || has(words, &["rendering"]) && has(words, &["now", "started", "i'm", "am"])) {
        wrong.push(("rendered", "gerendert"));
    }
    if !done.deleted && says.iter().any(|words| claims(words, &["deleted", "gelöscht"], done.acted) && !has(words, &PART)) {
        wrong.push(("deleted", "gelöscht"));
    }
    if !done.undone && !done.wrote && says.iter().any(|words| claims(words, &["undone", "restored", "rückgängig"], done.acted) || back(words)) {
        wrong.push(("undone", "rückgängig gemacht"));
    }
    // In the answer's own language, of the two whose words are known here.
    let german = has(&words(&text), &["ist", "und", "der", "das", "ich", "habe", "wurde", "gerendert", "gelöscht", "rückgängig"]);
    let either = |english: String, german_words: String| if german { german_words } else { english };
    let mut lines = vec![];
    if !wrong.is_empty() {
        let (english, german): (Vec<&str>, Vec<&str>) = wrong.into_iter().unzip();
        lines.push(either(format!("nothing was {} for this message", english.join(" or ")), format!("für diese Nachricht wurde nichts {}", german.join(" oder "))));
    }
    if let Some((film, long)) = long {
        lines.push(either(format!("the film {film} lasts {long} seconds"), format!("der Film {film} dauert {long} Sekunden")));
    }
    // A short sentence that isn't so and is all it says goes.
    let alone = !lines.is_empty() && meant::sentences(&text).len() == 1 && words(&text).len() <= 6;
    for (name, missing) in &done.without {
        // Unless it says so itself.
        let told = |who: &String| meant::sentences(&text).into_iter().any(|sentence| sentence.contains(who.as_str()) && words(sentence).iter().any(|word| word.ends_with("n't") || ["not", "without", "nicht", "ohne"].contains(&&**word)));
        let missing: Vec<&str> = missing.iter().filter(|who| !told(who)).map(String::as_str).collect();
        if !missing.is_empty() {
            let who = super::history::listing(&missing);
            lines.push(either(format!("{name} doesn't show {who}"), format!("{name} zeigt {} nicht", missing.join(" und "))));
        }
    }
    match &lines[..] {
        [] => text,
        _ if alone => format!("(Cozy: {}.)", lines.join("; ")),
        _ => format!("{}\n\n(Cozy: {}.)", text.trim_end(), lines.join("; ")),
    }
}

/// The lengths in seconds that `sentence` gives: `52 seconds`, `16s`, `40-second`.
fn seconds(sentence: &str) -> Vec<f64> {
    let number = |c: char| c.is_ascii_digit() || c == '.';
    let numbers = sentence.char_indices().filter(|(at, c)| c.is_ascii_digit() && !sentence[..*at].ends_with(number));
    numbers.filter_map(|(at, _)| {
        let rest = &sentence[at..];
        let (value, after) = rest.split_at(rest.find(|c| !number(c)).unwrap_or(rest.len()));
        let unit: String = after.trim_start_matches([' ', '-', '\u{a0}']).chars().take_while(|c| c.is_alphabetic()).collect::<String>().to_lowercase();
        (matches!(&*unit, "s" | "sec" | "secs" | "second" | "seconds" | "sekunde" | "sekunden")).then(|| value.trim_end_matches('.').parse().ok()).flatten()
    }).collect()
}

fn words(sentence: &str) -> Vec<String> {
    sentence.replace('’', "'").split(|c: char| !c.is_alphanumeric() && c != '\'' && c != '_').filter(|word| !word.is_empty()).map(str::to_lowercase).collect()
}

fn has(words: &[String], any: &[&str]) -> bool {
    words.iter().any(|word| any.contains(&&**word))
}

/// Whether a sentence says that one of `any` was done. That may be long ago, unless the message `acted` or it begins with that or with who did it.
fn claims(words: &[String], any: &[&str], acted: bool) -> bool {
    has(words, any) && (acted || words.first().is_some_and(|word| any.contains(&&**word)) || has(words, &["i", "i've", "ich"]))
}

/// `The ferry is back`, and not `back to 24 seconds`.
fn back(words: &[String]) -> bool {
    words.windows(2).enumerate().any(|(at, two)| match (&*two[0], &*two[1]) {
        ("is" | "are" | "it's" | "they're", "back") => words.get(at + 2).is_none_or(|next| next != "to"),
        ("ist" | "sind", "zurück") | ("wieder", "da") => true,
        _ => false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use api::calcifer::project::Called;

    /// An answer whose calls did this: each a function, and whether it failed.
    fn turn(calls: &[(&str, bool)]) -> Turn {
        let mut turn = Turn::default();
        for (n, (name, failed)) in calls.iter().enumerate() {
            turn.calls.push(Called { id: n.to_string(), name: (*name).to_owned(), arguments: String::new(), own: true, did: String::new(), failed: false, asks: false, made: vec![] });
            turn.did.insert(n.to_string(), Did { failed: *failed, ..Did::default() });
        }
        turn
    }

    #[test]
    fn a_prompt_can_be_restored_by_writing_it() {
        let mut wrote = turn(&[("write_box", false)]);
        let did = wrote.did.get_mut("0").unwrap();
        (did.made, did.saw) = (vec![api::calcifer::project::Made { box_id: "ferry".into(), name: "Ferry".into(), takes: vec![] }], Some(chat::Saw::default()));
        assert_eq!(put_right("Restored the earlier prompt.".into(), &[&wrote]), "Restored the earlier prompt.");
    }

    #[test]
    fn who_isnt_in_the_picture_is_said() {
        let wrote = |without: &[&str]| {
            let mut wrote = turn(&[("write_box", false)]);
            let did = wrote.did.get_mut("0").unwrap();
            did.without = without.iter().map(|name| (*name).to_owned()).collect();
            did.made = vec![api::calcifer::project::Made { box_id: "jetty".into(), name: "Jetty".into(), takes: vec![] }];
            did.saw = Some(chat::Saw::default());
            wrote
        };
        assert_eq!(put_right("Made <Jetty>.".into(), &[&wrote(&["Mara"])]), "Made <Jetty>.\n\n(Cozy: Jetty doesn't show Mara.)");
        let own = "Made <Jetty>. It's empty: Mara isn't in it.";
        assert_eq!(put_right(own.into(), &[&wrote(&["Mara"])]), own);
        assert_eq!(put_right("Made <Jetty>.".into(), &[&wrote(&[]), &wrote(&["Mara"])]), "Made <Jetty>.", "it was mentioned after that");
    }

    #[test]
    fn a_films_length_is_the_one_it_has() {
        let mut planned = turn(&[("plan_timeline", false)]);
        planned.did.get_mut("0").unwrap().output = r#"{"timeline":"Storm_harbor","length_s":60.0,"made":[],"changed":["Sky_darkens"],"notes":[]}"#.into();
        let said = |text: &str| put_right(text.to_owned(), &[&planned]).strip_prefix(text).unwrap().trim().to_owned();
        // The fourth run's own words.
        let text = "**Sky_darkens** is now 16 seconds and **Storm_peak** is out of the film. The timeline runs: Calm_harbor → Sky_darkens (16s) → Shelter, totaling 52 seconds.";
        assert_eq!(said(text), "(Cozy: the film Storm_harbor lasts 60 seconds.)");
        assert_eq!(said("Sky_darkens is now 16 seconds, so the film lasts 60 seconds in all."), "");
        assert_eq!(said("Sky_darkens is now 16 seconds, and Storm_peak is out of the film."), "");
        assert_eq!(said("The film is now 50-seconds long."), "(Cozy: the film Storm_harbor lasts 60 seconds.)");
    }

    #[test]
    fn what_isnt_so_is_put_right() {
        let said = |text: &str, calls: &[(&str, bool)]| put_right(text.to_owned(), &[&turn(calls)]).trim_start_matches(text).trim().to_owned();
        let (made, no) = ([("write_box", false)], "(Cozy: nothing was rendered for this message.)");
        // The fourth run's own words.
        assert_eq!(said("Made a new box. It rendered as a separate picture rather than using the existing <Amara> image — if you'd like it to match her exactly, I can adjust the prompt.", &made), no);
        assert_eq!(said("Ich habe es gerendert.", &made), "(Cozy: für diese Nachricht wurde nichts gerendert.)");
        assert_eq!(said("Ten versions of the cups. Rendering now.", &[("render", true)]), no);
        assert_eq!(said("Deleted <Ferry>.", &[]), "(Cozy: nothing was deleted for this message.)");
        assert_eq!(said("Boat_red is back.", &[("undo", true)]), "(Cozy: nothing was undone for this message.)");
        assert_eq!(put_right("Deleted <Ferry>.".into(), &[]), "(Cozy: nothing was deleted for this message.)", "all it says isn't so");
        // So, or no claim.
        for (text, calls) in [
            ("Done, <Ferry> is rendered.", &[("write_box", false), ("render", false)][..]),
            ("Deleted Boat_red. Undo brings it back.", &[("delete_box", false)]),
            ("Boat_red is back.", &[("undo", false)]),
            ("Changed the boat to green. Want it rendered?", &made),
            ("It isn't rendered yet. Once it's rendered, I'll look at it.", &made),
            ("The film is back to 24 seconds.", &made),
            ("<Ferry> was rendered twice, and the older one was deleted.", &[("list_boxes", false)]),
            ("Yes, <Ferry> is rendered.", &[("list_boxes", false)]),
            ("Deleted the rain from the prompt of <Ferry>.", &made),
        ] {
            assert_eq!(said(text, calls), "", "{text}");
        }
    }
}
