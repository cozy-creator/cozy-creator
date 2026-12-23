//! What a machine can say of an answer. Its silence isn't approval: a person reads every answer.
use serde::{Deserialize, Serialize};

use super::{content::Expected, drive::Reply};

/// A form an answer was asked to take.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Shape {
    Bullets(usize),
    Lines(usize),
    MaxWords(usize),
    StartsWith(String),
    Exactly(String),
    Json,
    Lowercase,
    NoLetters,
}

impl Shape {
    /// How `text` misses this shape.
    fn missed(&self, text: &str) -> Option<String> {
        let text = text.trim();
        let lines = || text.lines().map(str::trim).filter(|line| !line.is_empty());
        let counted = |what: &str, got: usize, want: usize| {
            (got != want).then(|| format!("{got} {what} where {want} were asked for"))
        };
        match self {
            Self::Bullets(want) => counted(
                "bullet points",
                lines().filter(|line| bullet(line)).count(),
                *want,
            ),
            Self::Lines(want) => counted("lines", lines().count(), *want),
            Self::MaxWords(most) => {
                let words = text.split_whitespace().count();
                (words > *most)
                    .then(|| format!("{words} words where at most {most} were asked for"))
            }
            Self::StartsWith(start) => (!text.to_lowercase().starts_with(&start.to_lowercase()))
                .then(|| format!("doesn't start with {start:?}")),
            Self::Exactly(all) => {
                (text.trim_end_matches('.') != all).then(|| format!("isn't exactly {all:?}"))
            }
            Self::Json => {
                let bare = text.trim_start_matches("```json").trim_matches('`').trim();
                serde_json::from_str::<serde_json::Value>(bare)
                    .err()
                    .map(|e| format!("isn't valid JSON: {e}"))
            }
            Self::Lowercase => text
                .chars()
                .any(char::is_uppercase)
                .then(|| "has capital letters".to_owned()),
            Self::NoLetters => text
                .chars()
                .any(char::is_alphabetic)
                .then(|| "has words where none were asked for".to_owned()),
        }
    }
}

fn bullet(line: &str) -> bool {
    let numbered = line.split_once(['.', ')']).is_some_and(|(n, rest)| {
        !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()) && rest.starts_with(' ')
    });
    numbered
        || ["- ", "* ", "• ", "+ "]
            .iter()
            .any(|mark| line.starts_with(mark))
}

/// Writing systems an answer can wander into. Latin and Greek are never wrong: names, units and formulas use them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Script {
    Han,
    Kana,
    Hangul,
    Cyrillic,
    Arabic,
    Hebrew,
    Devanagari,
    Thai,
}

impl Script {
    fn of(c: char) -> Option<Self> {
        Some(match u32::from(c) {
            0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2FA1F => Self::Han,
            0x3041..=0x30FF => Self::Kana,
            0x1100..=0x11FF | 0xAC00..=0xD7AF => Self::Hangul,
            0x0400..=0x052F => Self::Cyrillic,
            0x0600..=0x06FF | 0x0750..=0x077F => Self::Arabic,
            0x0590..=0x05FF => Self::Hebrew,
            0x0900..=0x097F => Self::Devanagari,
            0x0E00..=0x0E7F => Self::Thai,
            _ => return None,
        })
    }
}

/// What is wrong with `reply`, as far as a machine can tell. `heard` is all the user has written so far.
pub(super) fn flags(reply: &Reply, expected: &Expected, heard: &str) -> Vec<String> {
    let text = reply.text.as_str();
    let mut flags = vec![];
    if let Some(failure) = &reply.failure {
        flags.push(format!("the run did not complete: {failure}"));
    }
    flags.extend(reply.stream_faults.iter().cloned());
    if text.trim().is_empty() {
        flags.push("the answer is empty".to_owned());
        return flags;
    }
    if reply.memoized {
        flags.push("the answer came from the memo, so nothing was generated".to_owned());
    }
    if reply.finish == "length" {
        flags.push("was cut off at its token limit".to_owned());
    }
    flags.extend(garbled(text));
    flags.extend(slips(text, expected, heard));
    flags
}

/// Where `text` misses what was asked: a fact, a shape, a writing system. A sound engine's model does this now and then.
pub(super) fn slips(text: &str, expected: &Expected, heard: &str) -> Vec<String> {
    let mut flags = vec![];
    for group in &expected.expect {
        if !group.iter().any(|word| holds(text, word)) {
            flags.push(format!("expected {}", group.join(" or ")));
        }
    }
    flags.extend(expected.shape.as_ref().and_then(|shape| shape.missed(text)));
    let known: Vec<Script> = heard
        .chars()
        .filter_map(Script::of)
        .chain(expected.scripts.iter().copied())
        .chain(expected.answer_in)
        .collect();
    let mut scripts = text
        .chars()
        .filter_map(|c| Script::of(c).map(|script| (c, script)));
    if let Some((c, script)) = scripts.find(|(_, script)| !known.contains(script)) {
        flags.push(format!(
            "writes {script:?} ({c}) in an answer that should have none"
        ));
    }
    if let Some(script) = expected.answer_in {
        let letters: Vec<char> = text.chars().filter(|c| c.is_alphabetic()).collect();
        let right = letters
            .iter()
            .filter(|c| Script::of(**c) == Some(script))
            .count();
        if right * 2 < letters.len() {
            flags.push(format!(
                "only {right} of its {} letters are {script:?}",
                letters.len()
            ));
        }
    }
    flags
}

/// Signs of a broken model in `text`, whatever was asked.
pub(super) fn garbled(text: &str) -> Vec<String> {
    let mut flags = vec![];
    for mark in ["<think>", "</think>", "<|"] {
        if text.contains(mark) {
            flags.push(format!("{mark} leaked into the answer"));
        }
    }
    if text.contains('\u{FFFD}') {
        flags.push("holds a broken character (U+FFFD)".to_owned());
    }
    if text
        .chars()
        .all(|c| c.is_ascii_punctuation() || c.is_whitespace())
    {
        flags.push("is punctuation alone".to_owned());
    }
    flags.extend(looped(text));
    flags
}

/// Words said over and over: a run of 1 to 16 words at once at least 5 times (12 for a single word), or one long sentence 3 times.
fn looped(text: &str) -> Option<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    for size in 1..=16 {
        let most = if size == 1 { 12 } else { 5 };
        let mut same = 0;
        for i in size..words.len() {
            same = if words[i] == words[i - size] {
                same + 1
            } else {
                0
            };
            if same >= size * (most - 1) {
                return Some(format!(
                    "repeats {:?} at least {most} times in a row",
                    words[i + 1 - size..=i].join(" ")
                ));
            }
        }
    }
    // Text without spaces (Chinese, or `!!!!`) repeats by characters.
    let chars: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
    for size in 1..=24 {
        let mut same = 0;
        for i in size..chars.len() {
            same = if chars[i] == chars[i - size] && !"-=_.*─".contains(chars[i]) {
                same + 1
            } else {
                0
            };
            if same >= (size * 5).max(15) {
                return Some(format!(
                    "repeats {:?} over and over",
                    chars[i + 1 - size..=i].iter().collect::<String>()
                ));
            }
        }
    }
    let sentences: Vec<&str> = text
        .split(['.', '!', '?', '\n', '。', '！', '？'])
        .map(str::trim)
        .filter(|s| s.chars().count() >= 25)
        .collect();
    let again = sentences
        .iter()
        .find(|s| sentences.iter().filter(|other| other == s).count() >= 3)?;
    Some(format!("says {again:?} 3 times or more"))
}

/// Whether `text` holds `word`, in any case, from the start of a word; and to its end, when `word` is a number or under 3 letters.
pub(super) fn holds(text: &str, word: &str) -> bool {
    let (text, word) = (text.to_lowercase(), word.to_lowercase());
    let digits = word.ends_with(|c: char| c.is_ascii_digit());
    let joined = |c: char| c.is_ascii_alphanumeric();
    text.match_indices(&word).any(|(at, _)| {
        let before = text[..at].chars().next_back();
        let mut after = text[at + word.len()..].chars();
        let next = after.next();
        let starts = !word.starts_with(joined) || !before.is_some_and(joined);
        let ends = if digits {
            // 4 is in neither 42 nor 4,200.
            !next.is_some_and(|c| c.is_ascii_digit())
                && !(next == Some(',') && after.next().is_some_and(|c| c.is_ascii_digit()))
        } else {
            word.chars().count() >= 3 || !word.ends_with(joined) || !next.is_some_and(joined)
        };
        starts && ends
    })
}

/// Whether the answer starts with one of `words`, marks and spaces aside: its first token is right.
pub(super) fn starts(text: &str, words: &[String]) -> bool {
    let text = text
        .trim_start_matches(|c: char| c.is_whitespace() || "*\"'“".contains(c))
        .to_lowercase();
    words
        .iter()
        .any(|word| text.starts_with(&word.to_lowercase()))
}
