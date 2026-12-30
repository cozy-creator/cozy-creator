//! Which boxes words mean: a person's, when more than one fits, and a model's, when it writes a box's name without mentioning it. A guide
//! alone doesn't make a model ask or mention (cl-1928), so Cozy's functions look for themselves.
use std::collections::BTreeSet;

use super::{
    chat, folder::{NodeSnapshot, Version}, format, graph::{self, name_key},
    timeline_plan,
    written::Boxed,
};

/// Words that say what's to be done or what kind of thing it is, never which one.
const NO_NAME: [&str; 42] = [
    "the", "and", "but", "with", "from", "for", "this", "that", "its", "make", "made", "take", "change", "delete", "remove", "render", "put", "give", "show", "please", "can", "you", "new", "more", "again", "box",
    "picture", "pictures", "image", "photo", "video", "clip", "film", "shot", "sound", "text", "both", "all", "not", "are", "was", "has",
];

/// Words that ask for all that fits.
const ALL_OF: [&str; 7] = ["both", "all", "every", "each", "beide", "beiden", "alle"];

/// The words in `text` that can tell a box, each as it is without an `s` at its end, and its numbers.
fn telling(text: &str) -> BTreeSet<String> {
    let number = |word: &str| word.chars().all(char::is_numeric);
    let words = text.split(|c: char| !c.is_alphanumeric()).map(str::to_lowercase).filter(|word| !word.is_empty() && (number(word) || word.chars().count() > 2 && !NO_NAME.contains(&word.as_str())));
    words.map(|word| word.strip_suffix('s').filter(|word| word.len() > 2).map_or(word.clone(), str::to_owned)).collect()
}

/// `text` by its sentences, each with what ends it.
pub(super) fn sentences(text: &str) -> Vec<&str> {
    let ends = |(at, c): (usize, char)| {
        let next = at + c.len_utf8();
        (c == '\n' || ".!?".contains(c) && text[next..].starts_with(|c: char| c.is_whitespace())).then_some(next)
    };
    let mut from = 0;
    let mut found: Vec<&str> = text.char_indices().filter_map(ends).map(|to| &text[std::mem::replace(&mut from, to)..to]).collect();
    found.push(&text[from..]);
    found.into_iter().map(str::trim).filter(|sentence| !sentence.is_empty()).collect()
}

/// The sentences a person put to `left`, what a chat had written, as `now` has them, that `new` leaves out. None if there was nothing or they changed
/// it: then `now` is theirs as a whole.
pub(super) fn dropped(left: &str, now: &str, new: &str) -> Vec<String> {
    let (was, is) = (sentences(left), sentences(now));
    let added: Vec<&str> = match now.strip_prefix(left.trim_end()).filter(|more| more.starts_with(char::is_whitespace)) {
        _ if was.is_empty() => return vec![],
        Some(more) => sentences(more),
        None if was.iter().all(|sentence| is.contains(sentence)) => is.into_iter().filter(|sentence| !was.contains(sentence)).collect(),
        None => return vec![],
    };
    let has = telling(new);
    added.into_iter().filter(|sentence| !new.contains(sentence) && (telling(sentence).is_empty() || !telling(sentence).is_subset(&has))).map(str::to_owned).collect()
}

/// The number that `word` stands for: 2 for `second`, `2nd`, `2` and `zweite`.
fn place(word: &str) -> Option<usize> {
    const PLACES: [(&str, &str); 6] = [("first", "erste"), ("second", "zweite"), ("third", "dritte"), ("fourth", "vierte"), ("fifth", "fünfte"), ("sixth", "sechste")];
    let digits = word.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    digits.parse().ok().or_else(|| PLACES.iter().position(|(english, german)| word == *english || word.starts_with(german)).map(|at| at + 1))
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

/// Where `text` first says `name` as a word of its own, in its case, and not in `< >`.
pub(super) fn first_said(text: &str, name: &str) -> Option<usize> {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    let inside = |at: usize| text[..at].rfind('<') > text[..at].rfind('>');
    let stands = |at: usize| !text[..at].ends_with(word) && !text[at + name.len()..].starts_with(word) && !inside(at);
    [name.to_owned(), name.replace('_', " ")].iter().filter_map(|name| text.match_indices(name.as_str()).map(|(at, _)| at).find(|at| stands(*at))).min()
}

/// The other boxes a person's words fit.
#[derive(Default)]
pub(super) struct Rivals {
    pub like: Vec<String>,
    /// The words that fit all of them.
    pub by: Vec<String>,
    pub tells: Tells,
}

/// What else tells which of the boxes that a person's words fit they mean. Enough for their model to judge it, and not to ask them again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Tells {
    #[default]
    Nothing,
    /// They were asked just before, so this is their answer.
    Asked,
    /// They say which clip of a film they mean, and it alone plays there.
    Place,
    /// It's the one of them that was last made, changed or rendered in this conversation.
    Last,
}

/// The other boxes that what the person of chat `chat` wrote in message `question` fits as well as box `held`, by their names and words. None if it says
/// which one or asks for all of them, or if they have it in sight or chosen.
pub(super) fn rivals(read: &NodeSnapshot, chat: &str, question: &str, held: &Boxed) -> Rivals {
    let none = Rivals::default();
    let Some((asset, version)) = read.lock.asset(chat).and_then(|asked| Some((asked, asked.by_id(question)?))) else { return none };
    let Some(own) = chat::own_words(version) else { return none };
    let sees = |held: &Boxed| version.turn.as_ref().and_then(|turn| turn.at.as_ref()).is_some_and(|at| at.box_id.as_ref() == Some(&held.id) || at.selected.contains(&held.id));
    let mentioned = graph::bracketed(&own).into_iter().filter_map(graph::mention).any(|read| name_key(read.name) == name_key(&held.name));
    // `The ferry` is the box Ferry, unless another one has that in its name too.
    let name = |held: &Boxed| telling(&held.name.replace('_', " "));
    let named = || says(&own.to_lowercase(), &held.name.to_lowercase()) && !read.written.boxes.iter().any(|other| other.id != held.id && name(other).is_superset(&name(held)));
    if mentioned || sees(held) || says(&own, &held.name) || named() {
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
    let others: Vec<&Boxed> = read.written.boxes.iter().filter(|other| other.id != held.id && name_key(&other.name) != name_key(chat) && !its.is_empty() && fits(other).is_superset(&its)).collect();
    // `The other ferry` is the one they don't look at.
    if matches!(&others[..], [one] if sees(one)) && spoken.iter().any(|word| ["other", "andere", "anderen"].contains(&word.as_str())) {
        return none;
    }
    let line = chat::line(asset, version).0;
    let asked = asked_before(&line).any(|did| !did.asks.is_empty());
    // Those of them that the newest message which came to anything with one of them was about.
    let mut about = BTreeSet::new();
    for (_, turn) in line.iter().skip(1) {
        let made = turn.did.values().filter(|did| !did.failed).flat_map(|did| &did.made).map(|made| name_key(&made.name));
        about.extend(made.filter(|key| *key == name_key(&held.name) || others.iter().any(|other| name_key(&other.name) == *key)));
        if turn.asks() && !about.is_empty() {
            break;
        }
    }
    // Whether it plays at a place they name, in any film.
    let said = |n: usize, of: usize| spoken.iter().any(|word| place(word) == Some(n) || n == of && (word == "last" || word.starts_with("letzte")));
    let plays = |held: &Boxed| timeline_plan::places_of(&read.written, &held.name).into_iter().any(|(_, n, of)| said(n, of));
    let tells = match about.len() == 1 && about.contains(&name_key(&held.name)) {
        _ if asked => Tells::Asked,
        // With another one there, or another one alone, which was changed last tells nothing either.
        _ if others.iter().any(|other| plays(other)) => Tells::Nothing,
        _ if plays(held) => Tells::Place,
        true => Tells::Last,
        false => Tells::Nothing,
    };
    Rivals { like: others.into_iter().map(|other| other.name.clone()).collect(), by: its.into_iter().collect(), tells }
}

/// What the calls for the message before the one that `line` begins with did.
fn asked_before<'a>(line: &'a [(&Version, &chat::Turn)]) -> impl Iterator<Item = &'a chat::Did> {
    let before = line.iter().skip(1).scan(false, |over, (_, turn)| (!std::mem::replace(over, turn.asks())).then_some(turn));
    before.flat_map(|turn| turn.did.values())
}

/// The boxes the person of chat `chat` was asked to choose from just before message `question`.
pub(super) fn just_asked(read: &NodeSnapshot, chat: &str, question: &str) -> Vec<String> {
    let line = read.lock.asset(chat).and_then(|held| Some(chat::line(held, held.by_id(question)?).0)).unwrap_or_default();
    asked_before(&line).flat_map(|did| did.asks.iter().cloned()).collect()
}

/// Whether the person of chat `chat` was asked just before message `question` whether box `name` is to go although a film uses it.
pub(super) fn asked_about(read: &NodeSnapshot, chat: &str, question: &str, name: &str) -> bool {
    let line = read.lock.asset(chat).and_then(|held| Some(chat::line(held, held.by_id(question)?).0)).unwrap_or_default();
    asked_before(&line).any(|did| matches!(&did.asks[..], [one] if name_key(one) == name_key(name)))
}

/// The box, with its newest take, whose words `words`, for a new box, mostly repeat without mentioning it: who wants its picture otherwise gets another.
pub(super) fn repeats(read: &NodeSnapshot, words: &str) -> Option<(String, u32)> {
    let mentions: BTreeSet<String> = graph::bracketed(words).into_iter().filter_map(graph::mention).map(|read| name_key(read.name)).collect();
    let said = telling(words);
    let alike = read.written.boxes.iter().filter(|held| !mentions.contains(&name_key(&held.name))).filter_map(|held| {
        let theirs = telling(held.get("prompt")?.as_str()?);
        let same = theirs.intersection(&said).count();
        let take = shown(read, held)?;
        (same >= 8 && same * 10 >= theirs.len() * 6).then(|| (same, held.name.clone(), take))
    });
    alike.max_by_key(|(same, ..)| *same).map(|(_, name, take)| (name, take))
}

/// The newest take of `held` if that's a picture or a video.
fn shown(read: &NodeSnapshot, held: &Boxed) -> Option<u32> {
    let take = read.lock.asset(&held.name)?.latest_succeeded()?;
    matches!(read.lock.files.get(take.main()?)?.field(), "image" | "video").then_some(take.number)
}

pub(super) fn is_character(held: &Boxed) -> bool {
    held.get("character").is_some_and(|character| !character.is_null()) || held.get(format::ASSET_TYPE).and_then(|kind| kind.as_str()) == Some("character")
}

/// The characters that `own`, what the person wrote, names, and that no text in `words` mentions. Not one they want it `without`, nor one whose own box,
/// one of `written`, the words are for.
pub(super) fn left_out(read: &NodeSnapshot, own: &str, words: &[&str], written: &[&str]) -> Vec<String> {
    let mentions: BTreeSet<String> = words.iter().flat_map(|words| graph::bracketed(words)).filter_map(graph::mention).map(|read| name_key(read.name)).collect();
    let spoken: Vec<&str> = own.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()).collect();
    let wanted = |name: &BTreeSet<String>| spoken.iter().enumerate().any(|(at, word)| {
        let without = spoken[at.saturating_sub(2)..at].iter().any(|word| ["without", "except", "ohne", "außer"].contains(&&*word.to_lowercase()));
        !without && telling(word).iter().any(|word| name.contains(word))
    });
    let named = |held: &&Boxed| {
        let name = telling(&held.name.replace('_', " "));
        !name.is_empty() && name.is_subset(&telling(own)) && wanted(&name)
    };
    read.written.boxes.iter().filter(|held| is_character(held) && !mentions.contains(&name_key(&held.name)) && !written.iter().any(|name| name_key(name) == name_key(&held.name))).filter(named).map(|held| held.name.clone()).collect()
}

/// The boxes whose names `words`, for another box, say without mentioning them: the project's characters, and its other pictures and videos.
pub(super) fn unmentioned(read: &NodeSnapshot, words: &str, but: &str) -> (Vec<String>, Vec<String>) {
    let mentions: BTreeSet<String> = graph::bracketed(words).into_iter().filter_map(graph::mention).map(|read| name_key(read.name)).collect();
    let plain = unbracketed(words);
    let named = read.written.boxes.iter().filter(|held| name_key(&held.name) != name_key(but) && !mentions.contains(&name_key(&held.name)) && says(&plain, &held.name));
    let (characters, others): (Vec<&Boxed>, Vec<&Boxed>) = named.partition(|held| is_character(held));
    let seen = |held: &&Boxed| shown(read, held).is_some();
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

/// What it's told of a new box whose words are nearly those of box `name`.
pub(super) fn repeated(name: &str, take: u32) -> String {
    format!("These are nearly the words of {name}, so a render of them shows somebody else, somewhere else. If it's to go on from what {name} shows, mention <{name}.{take}> and say only what's different.")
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
    fn what_a_person_typed_is_missed() {
        let left = "<Ines.1> waits. It rains.";
        assert_eq!(dropped(left, "<Ines.1> waits. It rains. Bells ring.", "<Ines.1> waits at night."), ["Bells ring."]);
        assert_eq!(dropped(left, "<Ines.1> waits. A dog barks. It rains.", "It rains on <Ines.1>."), ["A dog barks."]);
        assert_eq!(dropped("No full stop", "No full stop Bells ring.", "Night"), ["Bells ring."]);
        assert!(dropped(left, "<Ines.1> waits. It rains. Bells ring.", "The bells ring at night.").is_empty(), "said otherwise, it's there");
        assert!(dropped(left, "<Ines.1> runs. It rains. Bells ring.", "Night.").is_empty(), "they rewrote it themselves");
        assert!(dropped("", "Bells ring.", "Night.").is_empty(), "no chat had written anything");
        assert_eq!(dropped("A fox in a wood.", "A fox in a wood. The fox wears a small silver bell.", "A fox runs through a wood."), ["The fox wears a small silver bell."]);
    }

    #[test]
    fn a_name_is_said_only_as_a_word_of_its_own_in_its_case() {
        assert!(says("Ines waits.", "Ines") && says("The Old Harbor at dawn", "Old_Harbor"));
        assert!(!says("the rain falls", "Rain") && !says("Inessa waits", "Ines") && !says("Ines_2 waits", "Ines"));
        assert_eq!(unbracketed("<Ines> and Ines").trim(), "and Ines");
        assert_eq!(telling("Change the ferry's color, both ferries, and ferry 2").into_iter().collect::<Vec<_>>(), ["2", "color", "ferrie", "ferry"]);
    }
}
