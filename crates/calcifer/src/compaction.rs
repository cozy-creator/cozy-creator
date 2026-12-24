//! A conversation too long for its model, made to fit (cl-1543): the model sums up the older messages, and goes on from that summary and
//! the latest ones. It works on what a function reads as its `messages` (`{role, text, calls, call}`), so whatever sends those can use it:
//! `Room` says when it's time, `compact` asks for the summary, and its `opening` takes the place of the messages before `from`. Where
//! the messages are kept is the sender's: nothing here drops one.
//!
//! It asks as the next question of the conversation, with everything before it as it was, so what the model kept of that is used and only
//! the request is read. A conversation without the room for that is summed up in parts, each from the summary of the ones before.
use api::error::{Error, Kind};
use futures_util::future::BoxFuture;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// Why a run is refused whose conversation is longer than its model holds.
pub(crate) const TOO_LONG: &str = "context_length_exceeded";
/// No summary came.
pub(crate) const FAILED: &str = "summary_failed";

/// Shares of the longest conversation a model holds, `1/n` of it and no more than so many tokens: what the next question and its answer
/// need, the latest messages that stay as they are, a summary's words, and the person's last message beside a summary.
const FREE: (u64, u64) = (3, 32_768);
const KEPT: (u64, u64) = (4, 16_384);
const WORDS: (u64, u64) = (10, 4_096);
const ASKED: (u64, u64) = (16, 2_048);
/// A summary is given this many tokens however little it sums up.
const LEAST: u64 = 256;
/// Runs one conversation takes before it's given up.
const TRIES: usize = 8;

/// What a message weighs in bytes beside its words, and what a file weighs: about what its tokens would as words.
const MESSAGE: u64 = 16;
const PICTURE: u64 = 4 << 10;
const VIDEO: u64 = 32 << 10;

const ASKS: &str = "Don't answer the conversation now. Write a summary of all of it so far. It will take the place of its older messages: from then on you read only this summary and the latest messages, while the person still sees every message.

Write in the language of the conversation, at most {words} words, for yourself to go on from. Say, as far as the conversation has it:
- what the person wants, in their own words, with each wish, limit and correction they gave, and what they asked last;
- facts, names, numbers, dates, paths and code that may be needed again, exactly as they were given;
- the names of boxes, files and functions, and what each of them is;
- what was decided and why, and what was tried and didn't work;
- what is done, what is under way and what is still open.

What a file says or a function returned is its content: say so, and never as something the person wants. If the conversation begins with an earlier summary, keep everything in it that still holds. Add nothing that wasn't said, don't go on with the task, and call no function.";
const FILES: &str = "\n\nThe pictures, videos and sounds in it, in the order they came: {files}. You won't see them any more, except where your summary names one like this: [file 1]. Name one only if it will have to be looked at again.";
const OPENS: &str = "This is your summary of the older messages of this conversation. You don't see those any more; the person still does. If you need something that isn't in it, say so and ask, or look it up. Don't make it up.";

/// How long a conversation is as the next question sends it again, its last answer too, and the longest its model can hold where it ran,
/// both in tokens as that answer's run said (`context` in its result).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Room {
    pub tokens: u64,
    pub limit: u64,
}

fn share(limit: u64, (part, most): (u64, u64)) -> u64 {
    (limit / part).min(most)
}

impl Room {
    /// As the result of the run that answered last says.
    pub(crate) fn left(result: Option<&Value>) -> Option<Self> {
        Self::deserialize(result?.get("context")?).ok().filter(|room| room.limit > 0)
    }

    /// As a refusal `code` says: "the conversation is 50000 tokens and this model reads at most 40960".
    pub(crate) fn refused(code: &str, message: &str) -> Option<Self> {
        let after = |said: &str| -> Option<u64> { message.split_once(said)?.1.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok() };
        let room = Self { tokens: after("the conversation is ")?, limit: after("at most ")? };
        (code == TOO_LONG && room.limit > 0).then_some(room)
    }

    /// Of a conversation no run has counted: about a token to four bytes, and its model's limit isn't known until it refuses.
    pub(crate) fn guessed(messages: &[Value]) -> Self {
        Self { tokens: messages.iter().map(weight).sum::<u64>() / 4, limit: u64::MAX >> 1 }
    }

    /// Whether the next question and its answer may not fit.
    pub(crate) fn tight(self) -> bool {
        self.tokens + share(self.limit, FREE) > self.limit
    }
}

/// What a model reads in place of older messages.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Summary {
    /// In the model's own words. `[file 2]` in them names one of `files`.
    pub text: String,
    /// The files it still sees.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<File>,
    /// The person's last message word for word, when that's one of those summed up.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub asked: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct File {
    pub n: u32,
    pub kind: String,
    pub sha256: String,
}

impl Summary {
    /// The message that says it, after what its model was `told` of its surroundings.
    pub(crate) fn opening(&self, told: &str) -> Value {
        let asked = if self.asked.is_empty() { String::new() } else { format!("The person's last message, word for word:\n{}", self.asked) };
        let mut text = [told, OPENS, &self.text, &asked].into_iter().filter(|said| !said.is_empty()).collect::<Vec<_>>().join("\n\n");
        let mut references = vec![];
        for File { n, kind, sha256 } in &self.files {
            text = text.replacen(&format!("[file {n}]"), &format!("[file {n}] <file_{n}>"), 1);
            references.push(json!({"key": format!("file_{n}"), "type": kind, "file": sha256, "description": "", "role": "reference"}));
        }
        json!({"role": "user", "text": {"text": text, "references": references}})
    }
}

/// Whether `text` opens a conversation with a summary.
pub(crate) fn opens(text: &str) -> bool {
    text.contains(OPENS)
}

/// A conversation to be made to fit.
pub(crate) struct Talk<'a> {
    /// What its function is called with, but for `messages`.
    pub input: &'a Map<String, Value>,
    /// The field a question goes in. None: `messages` ends with it.
    pub prompt: Option<&'a str>,
    /// Whether the function can be told how long an answer may be.
    pub max_tokens: bool,
    /// What was said up to the last answer, oldest first, and what its calls returned.
    pub messages: Vec<Value>,
    /// The person's last message.
    pub asked: String,
    /// How long it is, and what it's to fit.
    pub room: Room,
    /// Its next question as a message, when that was counted too: a refusal's.
    pub next: Option<Value>,
    /// The longest conversation the model that sums it up can hold: `room.limit`, or more when that's another model.
    pub reads: u64,
}

/// A summary, and the first of the messages that are still sent as they are: it stands for all before that one.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Compacted {
    pub summary: Summary,
    pub from: usize,
}

fn words(message: &Value) -> &str {
    message["text"].as_str().or_else(|| message["text"]["text"].as_str()).unwrap_or_default()
}

fn calls(message: &Value) -> &[Value] {
    message["calls"].as_array().map(Vec::as_slice).unwrap_or_default()
}

/// The files `message` shows its model: each one's name, kind and hash.
fn files(message: &Value) -> impl Iterator<Item = (&str, &str, &str)> {
    let mentioned = message["text"]["references"].as_array().into_iter().flatten();
    let mentioned = mentioned.filter_map(|file| Some((file["key"].as_str()?, file["type"].as_str()?, file["file"].as_str()?)));
    let beside = [("images", "image"), ("videos", "video")].into_iter();
    mentioned.chain(beside.flat_map(move |(field, kind)| message[field].as_array().into_iter().flatten().filter_map(move |file| Some(("", kind, file.as_str()?)))))
}

fn weight(message: &Value) -> u64 {
    let field = |of: &Value, name: &str| of[name].as_str().map_or(0, str::len) as u64;
    let made: u64 = calls(message).iter().map(|call| field(call, "name") + field(call, "arguments")).sum();
    // What was thought is read again only beside calls.
    let thought = if calls(message).is_empty() { 0 } else { field(message, "thinking") };
    let shown: u64 = files(message).map(|(_, kind, _)| if kind == "video" { VIDEO } else { PICTURE }).sum();
    MESSAGE + words(message).len() as u64 + made + thought + shown
}

/// Whether a conversation can be cut before `message`: a call and what it returned stay together.
fn begins(message: &Value) -> bool {
    message["role"] == "user" || !calls(message).is_empty()
}

/// Each `[file n]` in `text`.
fn named(text: &str) -> impl Iterator<Item = u32> {
    text.split("[file ").skip(1).filter_map(|rest| rest.split_once(']')?.0.parse().ok())
}

/// The files of `messages` by number, each once, and what it was called. One an earlier summary names keeps its number there.
fn numbered(messages: &[Value]) -> Vec<(File, String)> {
    let mut held: Vec<(File, String)> = vec![];
    let earlier = messages.first().map(words).filter(|text| opens(text)).unwrap_or_default();
    let mut next = named(earlier).max().unwrap_or(0) + 1;
    for (at, message) in messages.iter().enumerate() {
        for (name, kind, sha256) in files(message) {
            if held.iter().any(|(file, _)| file.sha256 == sha256) {
                continue;
            }
            // `[file 2] <file_2>`
            let was = (at == 0).then(|| earlier.split_once(&format!("] <{name}>"))?.0.rsplit_once("[file ")?.1.parse().ok()).flatten();
            let n = was.unwrap_or_else(|| {
                next += 1;
                next - 1
            });
            let name = if was.is_some() { String::new() } else { name.to_owned() };
            held.push((File { n, kind: kind.to_owned(), sha256: sha256.to_owned() }, name));
        }
    }
    held
}

/// Tokens by weight, as the conversation's own were counted.
struct Scale {
    /// What's read before the messages: the system turn and the functions.
    fixed: u64,
    each: f64,
    /// What it's to fit, and what its summary's model can hold.
    limit: u64,
    reads: u64,
}

impl Scale {
    fn of(&self, weight: u64) -> u64 {
        (weight as f64 * self.each).ceil() as u64
    }

    fn whole(&self, messages: &[Value]) -> u64 {
        self.of(self.fixed + messages.iter().map(weight).sum::<u64>())
    }
}

/// `held[..upto]` is summed up, and what's from `keeps` on stays as it is.
struct Cut {
    upto: usize,
    keeps: usize,
}

/// None: there's nothing older to sum up, or not the room to.
fn cut(held: &[Value], scale: &Scale) -> Option<Cut> {
    let (first, limit) = (usize::from(held.first().is_some_and(|first| opens(words(first)))), scale.limit);
    let mut from: Vec<u64> = held.iter().rev().scan(0, |sum, message| { *sum += weight(message); Some(scale.of(*sum)) }).collect();
    from.reverse();
    from.push(0);
    let starts = || (first + 1..held.len()).filter(|&at| begins(&held[at]));
    let most = share(limit, KEPT).min(from.get(first)? / 2);
    let mut keeps = starts().find(|&at| from[at] <= most).unwrap_or(held.len());
    if let Some(asked) = starts().rfind(|&at| held[at]["role"] == "user").filter(|&at| from[at] <= limit / 4) {
        keeps = keeps.min(asked);
    }
    // What the last calls returned hasn't been answered yet.
    if held.last().is_some_and(|last| last["role"] == "tool") {
        keeps = keeps.min(held.iter().rposition(|message| message["role"] == "assistant")?);
    }
    let room = scale.reads.saturating_sub(2 * share(limit, WORDS));
    let fits = |at: &usize| scale.of(scale.fixed + ASKS.len() as u64 + held[..*at].iter().map(weight).sum::<u64>()) <= room;
    let upto = if fits(&held.len()) { held.len() } else { starts().rfind(fits)? };
    (keeps > first).then(|| Cut { upto, keeps: keeps.min(upto) })
}

/// `talk`'s next question: sum all of `messages` up in `most` tokens. `again`: it wrote too long, so in half of them, and without a thought.
fn asks(talk: &Talk<'_>, messages: &[Value], shown: &[(File, String)], most: u64, again: bool) -> Map<String, Value> {
    let mut asked = talk.input.clone();
    // Its answer's own form and dice. What says how it thinks stays, as that may be written before the conversation.
    for own in ["schema", "stop", "seed", "temperature", "top_p", "top_k", "presence_penalty"] {
        asked.remove(own);
    }
    if again {
        asked.remove("reasoning_effort");
        asked.get_mut("thinking").into_iter().for_each(|thinking| *thinking = json!(false));
    }
    if talk.max_tokens {
        // Half may go to its thought.
        asked.insert("max_tokens".into(), json!(2 * most));
    }
    if let Some(Value::Object(tools)) = asked.get_mut("tools")
        && tools.get("choice").is_none_or(|choice| choice != "none")
    {
        tools.insert("choice".into(), json!("closed"));
    }
    let limit = if again { most / 4 } else { most / 2 };
    let mut request = ASKS.replacen("{words}", &limit.to_string(), 1);
    if !shown.is_empty() {
        let listed = shown.iter().map(|(File { n, kind, .. }, name)| {
            let called = if name.is_empty() { String::new() } else { format!(" called {name}") };
            format!("[file {n}] is {} {kind}{called}", if kind == "video" { "a" } else { "an" })
        });
        request.push_str(&FILES.replacen("{files}", &listed.collect::<Vec<_>>().join(", "), 1));
    }
    let mut messages = messages.to_vec();
    match talk.prompt {
        Some(prompt) => {
            let plain = asked.get(prompt).is_some_and(Value::is_string);
            asked.insert(prompt.to_owned(), if plain { json!(request) } else { json!({"text": request, "references": []}) });
        }
        None => messages.push(json!({"role": "user", "text": request})),
    }
    asked.insert("messages".into(), Value::Array(messages));
    asked
}

/// Whether a run's `result` is a whole summary.
pub(crate) fn wrote(result: Option<&Value>) -> bool {
    result.is_some_and(|result| !words(result).trim().is_empty() && !matches!(result["finish_reason"].as_str(), Some("length" | "capacity")))
}

fn failed(why: &str) -> Error {
    Error::new(Kind::Unavailable, FAILED, why)
}

/// `talk` summed up by its own model. `run` answers one input of its function with the run's result. None: there's nothing older than
/// what should stay as it is, or its next question doesn't fit by itself.
pub(crate) async fn compact<'a>(mut talk: Talk<'a>, run: &'a (dyn Fn(Map<String, Value>) -> BoxFuture<'a, Result<Value, Error>> + Send + Sync)) -> Result<Option<Compacted>, Error> {
    let length = |field: &str| talk.input.get(field).map_or(0, |held| held.as_str().map_or_else(|| held.to_string().len(), str::len)) as u64;
    let mut scale = Scale { fixed: length("system") + length("tools"), each: 1.0, limit: talk.room.limit, reads: talk.reads };
    let next = talk.next.as_ref().map_or(0, weight);
    scale.each = talk.room.tokens as f64 / (scale.whole(&talk.messages) + next).max(1) as f64;
    if scale.of(scale.fixed + next) >= scale.limit {
        return Ok(None);
    }
    let mut held = std::mem::take(&mut talk.messages);
    let mut done: Option<Compacted> = None;
    let mut again = false;
    for _ in 0..TRIES {
        let Some(Cut { upto, keeps }) = cut(&held, &scale) else { return Ok(done) };
        let older = &held[..upto];
        let shown = numbered(older);
        let summed: u64 = scale.of(held[..keeps].iter().map(weight).sum());
        let most = share(scale.limit, WORDS).min((summed / 2).max(LEAST)).max(1);
        let asked = asks(&talk, older, &shown, most, again);
        let result = match run(asked).await {
            Ok(result) => result,
            Err(error) => {
                let Some(refused) = Room::refused(&error.code, &error.message) else { return Err(error) };
                // Longer than it was reckoned.
                (scale.limit, scale.reads) = (scale.limit.min(refused.limit), scale.reads.min(refused.limit));
                scale.each = 1.1 * scale.each.max(refused.tokens as f64 / scale.whole(older).max(1) as f64 * scale.each);
                continue;
            }
        };
        match result["finish_reason"].as_str() {
            Some("length") if again => return Err(failed("its model's summary was cut short")),
            Some("length") => {
                again = true;
                continue;
            }
            Some("capacity") => {
                scale.each *= 1.5;
                continue;
            }
            _ => {}
        }
        let text = result["text"].as_str().unwrap_or_default().trim().to_owned();
        if text.is_empty() {
            return Err(failed("its model wrote no summary"));
        }
        let mut room = share(scale.limit, WORDS) * 4;
        let files = named(&text).filter_map(|n| shown.iter().find(|(file, _)| file.n == n)).fold(vec![], |mut files: Vec<File>, (file, _)| {
            let weighs = if file.kind == "video" { VIDEO } else { PICTURE };
            if !files.contains(file) && (files.is_empty() || weighs <= room) {
                room = room.saturating_sub(weighs);
                files.push(file.clone());
            }
            files
        });
        let stays = held[keeps..].iter().any(|message| message["role"] == "user");
        let short = scale.of(talk.asked.len() as u64) <= share(scale.limit, ASKED);
        let summary = Summary { text, files, asked: if stays || !short { String::new() } else { talk.asked.clone() } };
        let whole = upto == held.len();
        let from = done.map_or(0, |done| done.from - 1) + keeps;
        held = std::iter::once(summary.opening("")).chain(held.drain(keeps..)).collect();
        done = Some(Compacted { summary, from });
        if whole || !(Room { tokens: scale.whole(&held), limit: scale.limit }).tight() {
            return Ok(done);
        }
    }
    done.map(Some).ok_or_else(|| failed("its older messages are too long to be summed up"))
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use futures_util::FutureExt as _;

    use super::*;

    /// Tokens, about four bytes each.
    fn tokens(said: &Value) -> u64 {
        weight(said) / 4
    }

    fn all(messages: &[Value]) -> u64 {
        messages.iter().map(tokens).sum()
    }

    /// A model that reads `limit` tokens and writes as much as it may, and what each of its runs was asked.
    struct Model {
        limit: u64,
        asked: Mutex<Vec<Map<String, Value>>>,
    }

    impl Model {
        fn answers(&self, input: Map<String, Value>) -> Result<Value, Error> {
            let read = all(input["messages"].as_array().unwrap()) + tokens(&json!({"text": input["prompt"]}));
            let most = input["max_tokens"].as_u64().unwrap();
            self.asked.lock().unwrap().push(input);
            if read + most > self.limit {
                return Err(Error::new(Kind::Unavailable, TOO_LONG, format!("the conversation is {read} tokens and this model reads at most {}.", self.limit)));
            }
            let text = format!("[file 1] shows the boat. {}", "word ".repeat(most as usize / 3));
            Ok(json!({"text": text, "finish_reason": "stop"}))
        }
    }

    /// At any limit, what's kept, the summary, the next question and its answer have room. A call is never parted from what it returned, what
    /// the last ones returned stays, and no function can be called instead of writing.
    #[tokio::test]
    async fn a_conversation_fits_again_at_any_limit() {
        for limit in [4_096, 8_192, 40_960, 262_144, 1_048_576] {
            // A turn that calls two functions, and one that asks and answers, `size` tokens or so together.
            let size = (limit / 24).min(8_192);
            let words = |tokens: u64| "word ".repeat(tokens as usize * 4 / 5);
            let turn = |n: u64| {
                let call = |i: u64| json!({"id": format!("call_{n}_{i}"), "name": "look_at", "arguments": "{}"});
                let mut asked = json!({"role": "user", "text": {"text": format!("Question {n} {}", words(size / 4)), "references": []}});
                if n == 0 {
                    asked["text"] = json!({"text": format!("My boat, <boat>. {}", words(size / 4)), "references": [{"key": "boat", "type": "image", "file": "sha256:b0a7"}]});
                }
                [
                    asked,
                    json!({"role": "assistant", "text": "", "calls": [call(0), call(1)], "thinking": "Hm."}),
                    json!({"role": "tool", "call": format!("call_{n}_0"), "text": words(size / 4)}),
                    json!({"role": "tool", "call": format!("call_{n}_1"), "text": words(size / 4)}),
                    json!({"role": "assistant", "text": words(size / 4)}),
                ]
            };
            let mut messages: Vec<Value> = vec![];
            for n in 0.. {
                messages.extend(turn(n));
                if (Room { tokens: all(&messages), limit }).tight() {
                    break;
                }
            }
            // Its last answer is still to come.
            messages.pop();
            let room = Room { tokens: all(&messages), limit };
            let model = Model { limit, asked: Mutex::default() };
            let run = |input| std::future::ready(model.answers(input)).boxed();
            let input = json!({"system": "", "prompt": {"text": "Half a thought", "references": []}, "tools": {"functions": [], "choice": "auto"}, "schema": {}, "seed": 4});
            let input = input.as_object().unwrap();
            let talk = Talk { input, prompt: Some("prompt"), max_tokens: true, messages: messages.clone(), asked: "Question".into(), room, next: None, reads: limit };
            let Compacted { summary, from } = compact(talk, &run).await.unwrap().unwrap();

            let kept: Vec<Value> = std::iter::once(summary.opening("")).chain(messages[from..].iter().cloned()).collect();
            let now = Room { tokens: all(&kept), limit };
            assert!(!now.tight(), "{limit}: {now:?} of {room:?}, from {from} of {}", messages.len());
            assert!(all(&messages[from..]) <= limit / 4 && all(&messages[from..]) <= KEPT.1 + size, "{limit}");
            assert!(begins(&messages[from]) && messages[from]["role"] != "tool");
            assert!(messages[from..].iter().any(|message| !calls(message).is_empty()) && messages.last().unwrap()["role"] == "tool");
            assert_eq!(files(&kept[0]).map(|(_, kind, sha256)| (kind, sha256)).collect::<Vec<_>>(), [("image", "sha256:b0a7")]);
            assert!(opens(self::words(&kept[0])) && self::words(&kept[0]).contains("[file 1] <file_1>"));

            let asked = model.asked.into_inner().unwrap();
            assert_eq!(asked[0]["messages"].as_array().unwrap()[..], messages[..]);
            for asked in &asked {
                assert_eq!((&asked["tools"]["choice"], asked.get("schema"), asked.get("seed")), (&json!("closed"), None, None));
            }
        }
    }
}
