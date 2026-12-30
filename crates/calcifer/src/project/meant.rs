//! Which boxes words mean: a person's, when more than one fits, and a model's, when it writes a box's name without mentioning it. A guide
//! alone doesn't make a model ask or mention (cl-1928), so Cozy's functions look for themselves.
use std::collections::BTreeSet;

use super::{
    chat, folder::NodeSnapshot, format, graph::{self, name_key},
    written::Boxed,
};

/// Words that say what's to be done or what kind of thing it is, never which one.
const NO_NAME: [&str; 44] = [
    "the", "and", "but", "with", "from", "for", "this", "that", "its", "make", "made", "take", "change", "delete", "remove", "render", "put", "give", "show", "please", "can", "you", "new", "more", "again", "box",
    "picture", "pictures", "image", "photo", "video", "clip", "film", "shot", "sound", "text", "one", "ones", "both", "all", "not", "are", "was", "has",
];

/// Words that ask for all that fits.
const ALL_OF: [&str; 7] = ["both", "all", "every", "each", "beide", "beiden", "alle"];

/// The words in `text` that can tell a box, each as it is without an `s` at its end, and its numbers.
fn telling(text: &str) -> BTreeSet<String> {
    let number = |word: &str| word.chars().all(char::is_numeric);
    let words = text.split(|c: char| !c.is_alphanumeric()).map(str::to_lowercase).filter(|word| !word.is_empty() && (number(word) || word.chars().count() > 2 && !NO_NAME.contains(&word.as_str())));
    words.map(|word| word.strip_suffix('s').filter(|word| word.len() > 2).map_or(word.clone(), str::to_owned)).collect()
}

/// `text` without what stands in `< >`.
fn unbracketed(text: &str) -> String {
    graph::bracketed(text).into_iter().fold(text.to_owned(), |text, inner| text.replace(&format!("<{inner}>"), " "))
}

/// Whether `text` has `name` in it as words of their own, in the same case. `Old Harbor` is `Old_Harbor` too.
fn says(text: &str, name: &str) -> bool {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    [name.to_owned(), name.replace('_', " ")].iter().any(|name| text.match_indices(name.as_str()).any(|(at, _)| !text[..at].ends_with(word) && !text[at + name.len()..].starts_with(word)))
}

/// The other boxes that what the person of chat `chat` wrote in message `question` fits as well as box `held`, by their names and words. None if it says
/// which one or asks for all of them, or if they have it in sight or chosen. And whether they were asked that just before, so that this is their answer.
pub(super) fn rivals(read: &NodeSnapshot, chat: &str, question: &str, held: &Boxed) -> (Vec<String>, bool) {
    let none = (vec![], false);
    let Some((asset, version)) = read.lock.asset(chat).and_then(|asked| Some((asked, asked.by_id(question)?))) else { return none };
    let Some(own) = chat::own_words(version) else { return none };
    let sees = |held: &Boxed| version.turn.as_ref().and_then(|turn| turn.at.as_ref()).is_some_and(|at| at.box_id.as_ref() == Some(&held.id) || at.selected.contains(&held.id));
    let mentioned = graph::bracketed(&own).into_iter().filter_map(graph::mention).any(|read| name_key(read.name) == name_key(&held.name));
    if mentioned || sees(held) || says(&own, &held.name) {
        return none;
    }
    let asked = telling(&own);
    let fits = |held: &Boxed| {
        let words = held.fields.iter().filter(|(field, _)| [format::TEXT, "prompt", "description"].contains(&field.as_str())).filter_map(|(_, value)| value.as_str());
        let has = telling(&words.chain([held.name.as_str()]).collect::<Vec<_>>().join(" ").replace('_', " "));
        asked.intersection(&has).cloned().collect::<BTreeSet<_>>()
    };
    let its = fits(held);
    // `Both ferries` or `all of them` is every one that fits. `Keep all the others` speaks of something else.
    let spoken: Vec<String> = own.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()).map(str::to_lowercase).collect();
    let of = |after: &[String]| after.iter().take(2).any(|word| telling(word).is_subset(&its) && !telling(word).is_empty()) || matches!(after, [of, them, ..] if of == "of" && ["them", "these", "those"].contains(&them.as_str()));
    if (0..spoken.len()).any(|at| ALL_OF.contains(&spoken[at].as_str()) && of(&spoken[at + 1..])) {
        return none;
    }
    let others = read.written.boxes.iter().filter(|other| other.id != held.id && name_key(&other.name) != name_key(chat) && !its.is_empty() && fits(other).is_superset(&its));
    let line = chat::line(asset, version).0;
    let before = line.iter().skip(1).scan(false, |over, (_, turn)| (!std::mem::replace(over, turn.asks())).then_some(turn));
    let asked = before.flat_map(|turn| turn.did.values()).any(|did| !did.asks.is_empty());
    (others.map(|other| other.name.clone()).collect(), asked)
}

/// The boxes whose names `words`, for another box, say without mentioning them: the project's characters, and its other pictures and videos.
pub(super) fn unmentioned(read: &NodeSnapshot, words: &str, but: &str) -> (Vec<String>, Vec<String>) {
    let mentions: BTreeSet<String> = graph::bracketed(words).into_iter().filter_map(graph::mention).map(|read| name_key(read.name)).collect();
    let plain = unbracketed(words);
    let named = read.written.boxes.iter().filter(|held| name_key(&held.name) != name_key(but) && !mentions.contains(&name_key(&held.name)) && says(&plain, &held.name));
    let shows = |held: &&Boxed| held.get("character").is_some_and(|character| !character.is_null()) || held.get(format::ASSET_TYPE).and_then(|kind| kind.as_str()) == Some("character");
    let (characters, others): (Vec<&Boxed>, Vec<&Boxed>) = named.partition(shows);
    let seen = |held: &&Boxed| read.lock.asset(&held.name).and_then(super::folder::Asset::latest_succeeded).and_then(super::folder::Version::main).and_then(|sha256| read.lock.files.get(sha256)).is_some_and(|file| matches!(file.field(), "image" | "video"));
    let names = |of: Vec<&Boxed>| of.into_iter().map(|held| held.name.clone()).collect();
    (names(characters), names(others.into_iter().filter(seen).collect()))
}

/// What a model is told of `characters` it named without mentioning them.
pub(super) fn mention(characters: &[String]) -> String {
    let each = characters.iter().map(|name| format!("<{name}>")).collect::<Vec<_>>().join(" and ");
    match characters {
        [one] => format!("{one} is a character of this project, so write {each} for them: from the bare name somebody else comes out."),
        _ => format!("{} are characters of this project, so write {each} for them: from the bare names other people come out.", super::history::listing(&characters.iter().map(String::as_str).collect::<Vec<_>>())),
    }
}

/// The same of `pictures`, which a word can be the name of by chance.
pub(super) fn may_mean(pictures: &[String]) -> String {
    let each = pictures.iter().map(|name| format!("<{name}>")).collect::<Vec<_>>().join(", ");
    format!("The words say {}, also the name of a box here, without mentioning it, so its picture isn't used. Where you mean what it shows, change the words to {each}.", super::history::listing(&pictures.iter().map(String::as_str).collect::<Vec<_>>()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_is_said_only_as_a_word_of_its_own_in_its_case() {
        assert!(says("Ines waits.", "Ines") && says("The Old Harbor at dawn", "Old_Harbor"));
        assert!(!says("the rain falls", "Rain") && !says("Inessa waits", "Ines") && !says("Ines_2 waits", "Ines"));
        assert_eq!(unbracketed("<Ines> and Ines").trim(), "and Ines");
        assert_eq!(telling("Change the ferry's color, both ferries, and ferry 2").into_iter().collect::<Vec<_>>(), ["2", "color", "ferrie", "ferry"]);
    }
}
