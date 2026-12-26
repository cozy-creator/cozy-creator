//! What the suite asks: the committed questions, conversations and prompts in `chat/`.
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::judge::{Script, Shape};
use crate::harness::JourneyError;

/// One turn of a conversation as it is sent. `pictures` name drawings ([`super::pictures`]).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Message {
    pub(super) role: String,
    pub(super) text: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) pictures: Vec<String>,
}

impl Message {
    pub(super) fn new(role: &str, text: impl Into<String>) -> Self {
        Self {
            role: role.to_owned(),
            text: text.into(),
            pictures: vec![],
        }
    }

    pub(super) fn user(text: impl Into<String>) -> Self {
        Self::new("user", text)
    }

    /// As `messages` takes it; its pictures go beside it, by `--file messages.<n>.images.<i>=<path>`.
    pub(super) fn wire(&self) -> Value {
        json!({"role": self.role, "text": self.text})
    }
}

/// `system` and then `user`, with no system turn when it is empty.
pub(super) fn opening(system: &str, user: Message) -> Vec<Message> {
    let mut messages = vec![];
    if !system.is_empty() {
        messages.push(Message::new("system", system));
    }
    messages.push(user);
    messages
}

/// What an answer must hold: one of each group's words, and a shape.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Expected {
    pub(super) expect: Vec<Vec<String>>,
    pub(super) shape: Option<Shape>,
    /// Scripts the answer may use beside the Latin alphabet and those of its question.
    pub(super) scripts: Vec<Script>,
    /// The script most of its letters must be in.
    pub(super) answer_in: Option<Script>,
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct Question {
    pub(super) id: String,
    pub(super) kind: String,
    pub(super) ask: String,
    #[serde(default)]
    pub(super) pictures: Vec<String>,
    #[serde(flatten)]
    pub(super) expected: Expected,
}

pub(super) fn questions() -> Result<Vec<Question>, JourneyError> {
    Ok(serde_json::from_str(include_str!(
        "../../chat/questions.json"
    ))?)
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct Said {
    /// All that is sent: the question, and its passage.
    pub(super) say: String,
    /// The question, and only the name of its passage, for the report.
    #[serde(skip)]
    pub(super) brief: String,
    #[serde(default)]
    passage: Option<String>,
    #[serde(flatten)]
    pub(super) expected: Expected,
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct Talk {
    pub(super) system: String,
    /// How long the conversation must be, in tokens, by its last turn.
    pub(super) min_prompt_tokens: u64,
    pub(super) turns: Vec<Said>,
}

/// The conversation of 50 turns, else the one of 10, each turn's passage pasted after its question.
pub(super) fn talk(full: bool) -> Result<Talk, JourneyError> {
    let raw = if full {
        include_str!("../../chat/talk-50.json")
    } else {
        include_str!("../../chat/talk-10.json")
    };
    let mut talk: Talk = serde_json::from_str(raw)?;
    for turn in &mut talk.turns {
        turn.brief = turn.say.clone();
        if let Some(name) = &turn.passage {
            turn.brief = format!(
                "{} [then the passage {name:?} of chat/passages.txt]",
                turn.say
            );
            turn.say = format!("{} {}", turn.say, passage(name)?);
        }
        turn.say = turn.say.split_whitespace().collect::<Vec<_>>().join(" ");
    }
    Ok(talk)
}

/// A chat told what to remember, then filled with a book until its model can't read all of it, and asked for what it was told.
#[derive(Clone, Debug, Deserialize)]
pub(super) struct Outgrown {
    pub(super) system: String,
    pub(super) turns: Vec<String>,
    /// Said before each piece of the book.
    pub(super) fill: String,
    pub(super) recall: Vec<Said>,
    /// Something it was never told.
    pub(super) untold: Said,
    pub(super) app: App,
}

/// A conversation an app holds: pictures, and what a function returned.
#[derive(Clone, Debug, Deserialize)]
pub(super) struct App {
    pub(super) system: String,
    pub(super) shown: Vec<Shown>,
    /// The person's last message, which its model then works on.
    pub(super) last: Shown,
    pub(super) page: String,
    pub(super) recall: Vec<Said>,
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct Shown {
    pub(super) picture: String,
    pub(super) say: String,
    #[serde(default)]
    pub(super) answer: String,
}

pub(super) fn outgrown() -> Result<Outgrown, JourneyError> {
    Ok(serde_json::from_str(include_str!("../../chat/outgrown.json"))?)
}

/// The words of all passages, from the start again once they end.
pub(super) fn book() -> impl Iterator<Item = &'static str> {
    let lines = include_str!("../../chat/passages.txt").lines();
    let told: Vec<&str> = lines.filter(|line| !line.starts_with("== ")).flat_map(str::split_whitespace).collect();
    told.into_iter().cycle()
}

/// A passage of *Alice's Adventures in Wonderland* (Lewis Carroll, 1865, public domain) as one line.
pub(super) fn passage(name: &str) -> Result<String, JourneyError> {
    let mut lines = include_str!("../../chat/passages.txt")
        .lines()
        .skip_while(|line| line.strip_prefix("== ") != Some(name));
    if lines.next().is_none() {
        return Err(JourneyError::Assertion(format!(
            "chat/passages.txt has no passage {name:?}"
        )));
    }
    Ok(lines
        .take_while(|line| !line.starts_with("== "))
        .collect::<Vec<_>>()
        .join(" "))
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct ShortChunks {
    pub(super) system: String,
    pub(super) cases: Vec<ShortCase>,
    pub(super) sweep: Sweep,
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct ShortCase {
    pub(super) id: String,
    pub(super) ask: String,
    #[serde(default)]
    pub(super) system: bool,
    #[serde(default)]
    pub(super) thinking: bool,
    /// The answer starts with one of these.
    pub(super) expect: Vec<String>,
}

/// One question behind a text of 1 to `over` tokens more than each length, whichever of them the engine splits long prompts at.
#[derive(Clone, Debug, Deserialize)]
pub(super) struct Sweep {
    pub(super) ask: String,
    pub(super) passage: String,
    /// A word of one token.
    pub(super) pad: String,
    pub(super) expect: Vec<String>,
    pub(super) over: u64,
    pub(super) short: Vec<u64>,
    pub(super) full: Vec<u64>,
}

pub(super) fn short_chunks() -> Result<ShortChunks, JourneyError> {
    Ok(serde_json::from_str(include_str!(
        "../../chat/short-chunks.json"
    ))?)
}
