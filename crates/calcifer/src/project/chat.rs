//! A chat (cl-1462): a box whose function reads `messages`. Each of its versions is one turn: the question as its model was sent it,
//! and its answer. A take picked up from a version goes on from it: the turns up to there are sent again as they were, so the model
//! reads only what's new. A take picked up from nothing opens a conversation of its own. An answer that calls functions is gone on from
//! with what each returned: Cozy's, which its box lists by name, say so on the answer (`Did`, cl-1486).
use std::collections::{BTreeMap, BTreeSet};

use api::{
    calcifer::{Run, Status, project::{Called, Question, Returned}, tool::{FieldType, ToolField}},
    error::{Error, Kind},
    interface::{Struct, Type},
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::{
    folder::{self, Asset, Folder, Lock},
    format::{Doc, TEXT},
    graph,
};

/// The field that holds what was said before.
const MESSAGES: &str = "messages";
/// Why an answer ends before its model was done, in its words' metadata: `stopped`, `length` or `capacity`.
pub(crate) const CUT_SHORT: &str = "cut_short";
pub(crate) const STOPPED: &str = "stopped";

/// A version's question, which the turns after it send again.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Turn {
    /// The id of the version it goes on from. None: it opens its conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
    /// Its prompt as sent, `{text, references}`, each file by its hash.
    pub prompt: Value,
    /// What its model was told of the project before that (`functions::told`), when that was new to the conversation. Sent again as it
    /// was, as all of a conversation is, or what's saved of it would be read again.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub told: String,
    /// What the calls of the answer it goes on from returned, said before its prompt.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub returned: Vec<Returned>,
    /// The functions its own answer calls, and what the model thought before them, which it reads again with what they return.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calls: Vec<Called>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub thinking: String,
    /// Those of Cozy's functions its model could call (`functions`), and what each call of one did, by the call's id.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub functions: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub did: BTreeMap<String, Did>,
    /// A person let the chat go on here: what it does for one question counts from here.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub again: bool,
    /// Why its work stopped at this answer.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub ended: String,
}

/// What a call of one of Cozy's own functions did. It commits with what it changed.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Did {
    /// What the model reads of it.
    pub output: String,
    /// The same in a few words, for whoever watches.
    pub said: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub failed: bool,
    /// The file it looked at, which the model gets with it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<Looked>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saw: Option<Saw>,
    /// The same call said the same since a person last spoke, and its model is told so.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub again: bool,
    /// The boxes a person said no to a render of.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub refused: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Looked {
    pub name: String,
    pub kind: String,
    pub sha256: String,
}

/// What a call left its model knowing of a box: an edit after it is of that.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Saw {
    pub name: String,
    pub id: String,
    /// The box as it stood (`Boxed::etag`). Empty: it has to be read again.
    pub etag: String,
    /// The revision it was read at. None: the call wrote it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rev: Option<String>,
    /// Only this field of it was read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub only: Option<String>,
    /// The fields the model wasn't shown as they are.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub left: Vec<String>,
}

impl Did {
    pub(crate) fn failed(output: impl Into<String>, said: impl Into<String>) -> Self {
        Self { output: output.into(), said: said.into(), failed: true, ..Default::default() }
    }

    /// Its words as the model reads them, with its file as a question's mention gives one.
    fn text(&self) -> Value {
        let again = if self.again { "\n\nYou called this already and it said the same. Do something else, or answer the person." } else { "" };
        match &self.file {
            None => json!(format!("{}{again}", self.output)),
            Some(file) => json!({
                "text": format!("{}{again}\n<{}>", self.output, file.name),
                "references": [{"key": file.name, "type": file.kind, "file": file.sha256, "description": "", "role": "reference"}],
            }),
        }
    }
}

/// How a take of a chat was asked. Its words are in its render's snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Next {
    /// The field of its box its question is in.
    pub field: String,
    /// The id of the answer it goes on from: the one its pickup's number named when it was asked, as a sync can give that number to another.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
    /// Asked as a message (`Runs::question`), so someone waits for the answer.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub waited: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub returned: Vec<Returned>,
    /// A person let it go on (`Turn::again`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub again: bool,
}

impl Turn {
    /// Every file it needs: what its question mentions, and what its answer's calls looked at.
    pub(crate) fn kept(&self) -> impl Iterator<Item = &String> {
        self.files().chain(self.did.values().filter_map(|did| Some(&did.file.as_ref()?.sha256)))
    }

    /// The files its question mentions.
    pub(crate) fn files(&self) -> impl Iterator<Item = &String> {
        let references = self.prompt["references"].as_array();
        references.into_iter().flatten().filter_map(|reference| match reference.get("file") {
            Some(Value::String(file)) => Some(file),
            _ => None,
        })
    }

    /// Its words as its model was sent them.
    fn words(&self) -> &str {
        self.prompt.get("text").or(Some(&self.prompt)).and_then(Value::as_str).unwrap_or_default()
    }

    /// Its question as its model reads it.
    fn question(&self) -> Value {
        if self.told.is_empty() {
            return self.prompt.clone();
        }
        let text = json!(format!("{}\n\n{}", self.told, self.words()));
        let mut question = self.prompt.clone();
        match question.as_object_mut() {
            Some(question) => drop(question.insert("text".into(), text)),
            None => question = text,
        }
        question
    }

    /// Whether a person asked it, in words or files.
    pub(crate) fn asks(&self) -> bool {
        !self.words().trim().is_empty() || self.files().next().is_some()
    }

    /// What its answer's `run` called.
    pub(crate) fn answered(&mut self, run: &Run) {
        #[derive(Deserialize)]
        struct Call { id: String, name: String, arguments: String }
        let Some(item) = run.result.as_ref().and_then(|result| result.pointer("/items/0")) else { return };
        let calls: Vec<Call> = item.get("calls").and_then(|calls| serde_json::from_value(calls.clone()).ok()).unwrap_or_default();
        self.calls = (calls.into_iter())
            .map(|Call { id, name, arguments }| Called { own: self.functions.contains(&name), id, name, arguments, did: String::new(), failed: false })
            .collect();
        if !self.calls.is_empty() {
            self.thinking = item["thinking"].as_str().unwrap_or_default().to_owned();
        }
    }

    /// Its answer's calls of Cozy's own functions.
    pub(crate) fn own(&self) -> impl Iterator<Item = &Called> {
        self.calls.iter().filter(|call| call.own)
    }

    /// The first of those not done.
    pub(crate) fn undone(&self) -> Option<&Called> {
        self.own().find(|call| !self.did.contains_key(&call.id))
    }

    /// No more of them will be done, as `why` says.
    pub(crate) fn halted(&mut self, why: &str) {
        for call in self.calls.iter().filter(|call| call.own) {
            self.did.entry(call.id.clone()).or_insert_with(|| Did::failed(format!("Not done: {why}."), "Not done"));
        }
    }

    /// Its answer's calls as a read of the project says them.
    pub(crate) fn called(&self) -> Vec<Called> {
        self.calls.iter().map(|call| match self.did.get(&call.id) {
            Some(did) => Called { did: did.said.clone(), failed: did.failed, ..call.clone() },
            None => call.clone(),
        }).collect()
    }
}

/// The question `version` answers, as its box said it, else as it was sent. None: no chat's.
pub(crate) fn asked(version: &folder::Version) -> Option<Question> {
    let turn = version.turn.as_ref()?;
    let said = version.fields.as_ref().and_then(|fields| fields.get("prompt")?.as_str());
    Some(Question { text: said.unwrap_or_else(|| turn.words()).to_owned(), cut: false, files: turn.files().cloned().collect(), returned: turn.returned.clone() })
}

/// `asked` as a read of the project says it: no more of its text than an answer's.
pub(crate) fn shown(mut asked: Question) -> Question {
    let end = asked.text.floor_char_boundary(super::WORDS_MAX);
    asked.cut = end < asked.text.len();
    asked.text.truncate(end);
    asked
}

/// The question `text` asks as `doc` is read: the files it will be sent, as far as they stand now.
pub(crate) fn question(doc: &Doc, lock: &Lock, text: String, returned: Vec<Returned>) -> Question {
    let mentions: Vec<_> = graph::mentions(&text).into_iter().filter_map(graph::mention).collect();
    let stand = if mentions.is_empty() { vec![] } else { doc.stand(lock) };
    let mut files = vec![];
    for (i, version) in mentions.iter().filter_map(|mention| Some((doc.find(mention.name)?, mention.version))) {
        let held = version.map_or_else(|| stand[i].files.clone(), |number| doc.version_files(i, number, lock)).unwrap_or_default();
        files.extend(["video", "image", "audio"].iter().find_map(|kind| held.get(*kind)).filter(|file| !files.contains(*file)).cloned());
    }
    Question { text, cut: false, files, returned }
}

/// The prompt a function with `request` answers in a conversation. None: it holds none.
pub(crate) fn prompt_of(request: &Struct) -> Option<&str> {
    let said = |ty: &Type| matches!(ty.plain(), Type::List(item) if matches!(item.plain(), Type::Struct(message)
        if ["role", "text"].iter().all(|name| message.fields.iter().any(|field| field.name == *name))));
    request.fields.iter().find(|field| field.name == MESSAGES && said(&field.ty))?;
    request.fields.iter().find(|field| matches!(field.ty.plain(), Type::Prompt(_))).map(|field| field.name.as_str())
}

/// The field a tool with `fields` is asked in, as its box draws it. None: it holds no conversation.
pub(crate) fn field_of(fields: &[ToolField]) -> Option<&str> {
    fields.iter().find(|field| field.field == MESSAGES && field.ty == FieldType::Group && field.list)?;
    fields.iter().find(|field| field.ty == FieldType::Prompt && !field.hidden).map(|field| field.field.as_str())
}

/// The answer `from` (`<chat.3>`) names, which must be one of box `name`'s.
pub(crate) fn answer<'a>(lock: &'a Lock, name: &str, from: &str) -> Result<&'a folder::Version, Error> {
    let mention = graph::mentions(from).first().and_then(|inner| graph::mention(inner)).filter(|mention| graph::name_key(mention.name) == graph::name_key(name));
    let version = mention.and_then(|mention| lock.asset(name)?.version(mention.version?));
    version.filter(|version| version.answers()).ok_or_else(|| {
        Error::new(Kind::NotFound, "chat_no_answer", format!("{name}: {from} isn't one of its answers, so the chat can't go on from it."))
    })
}

/// Whether `returned` says what each call of `answer` returned but Cozy's own, once, and no more than a read of the project says.
pub(crate) fn returns(name: &str, answer: Option<&folder::Version>, returned: &[Returned]) -> Result<(), Error> {
    if returned.is_empty() {
        return Ok(());
    }
    let turn = answer.and_then(|answer| answer.turn.as_ref());
    if turn.is_some_and(|turn| turn.undone().is_some()) {
        return Err(Error::new(Kind::Conflict, "chat_working", format!("{name} is still working on the project. Send this once it's done.")));
    }
    let calls: Vec<&Called> = turn.map(|turn| turn.calls.iter().filter(|call| !call.own).collect()).unwrap_or_default();
    let each = calls.iter().all(|call| returned.iter().filter(|one| one.call == call.id).count() == 1);
    if calls.is_empty() || !each || returned.len() != calls.len() {
        let said = format!("{name}: say what each function the answer called returned, once, going on from that answer.");
        return Err(Error::new(Kind::Validation, "chat_returned", said));
    }
    if returned.iter().map(|one| one.output.len()).sum::<usize>() > super::WORDS_MAX {
        return Err(Error::new(Kind::Validation, "chat_returned", format!("{name}: what the functions returned can be {} KB at most.", super::WORDS_MAX / 1024)));
    }
    Ok(())
}

/// The answer a question of box `name` goes on from is gone.
pub(crate) fn deleted(name: &str) -> Error {
    Error::new(Kind::NotFound, "chat_no_answer", format!("{name}: the answer this question goes on from was deleted."))
}

/// What the calls of `turn`'s answer came to, as its model reads it: what Cozy's own did, and what was `returned` of any other.
fn tool_turns(turn: &Turn, returned: &[Returned]) -> Vec<Value> {
    let came = |call: &Called| match (turn.did.get(&call.id), returned.iter().find(|one| one.call == call.id)) {
        (Some(did), _) => Some(did.text()),
        (None, Some(one)) => Some(json!(one.output)),
        (None, None) => call.own.then(|| json!("Not done.")),
    };
    turn.calls.iter().filter_map(|call| Some(json!({"role": "tool", "call": call.id, "text": came(call)?}))).collect()
}

/// `payload`, box `name`'s call bound, as the turn after answer `after`, by its id: its `messages` filled with what was said up to there
/// and what that answer's calls `returned`, and the turn its version keeps. With it, a line for what of the conversation is gone.
pub(crate) fn turn(folder: &Folder, lock: &Lock, name: &str, prompt: &str, payload: &mut Map<String, Value>, after: Option<&str>, returned: &[Returned]) -> Result<(Turn, Option<String>), Error> {
    let mut turn = Turn { prompt: payload.get(prompt).cloned().unwrap_or_default(), returned: returned.to_vec(), ..Default::default() };
    let empty = || Error::new(Kind::Validation, "chat_empty", format!("{name}: write a message first."));
    let Some(after) = after else { return if turn.asks() { Ok((turn, None)) } else { Err(empty()) } };
    let held = lock.asset(name);
    let (Some(held), Some(version)) = (held, held.and_then(|held| held.by_id(after)).filter(|version| version.answers())) else {
        return Err(deleted(name));
    };
    let (mut said, cut) = said(folder, lock, name, held, version)?;
    if said.is_empty() && !returned.is_empty() {
        return Err(deleted(name));
    }
    let came = version.turn.as_ref().map(|answered| tool_turns(answered, returned)).unwrap_or_default();
    if came.is_empty() && !turn.asks() {
        return Err(empty());
    }
    said.extend(came);
    turn.after = Some(version.id.clone());
    payload.insert(MESSAGES.into(), Value::Array(said));
    Ok((turn, cut.then(|| format!("{name}: an earlier answer was deleted, so the model doesn't see what came before it."))))
}

/// The turns of box `name` that `turn` goes on from, the last first.
fn before<'a>(lock: &'a Lock, name: &str, turn: &Turn) -> Vec<(&'a folder::Version, &'a Turn)> {
    let held = lock.asset(name);
    held.zip(turn.after.as_ref()).and_then(|(held, after)| Some(line(held, held.by_id(after)?).0)).unwrap_or_default()
}

/// The files its model has been given by the time it reads `turn` of box `name`.
pub(crate) fn seen(lock: &Lock, name: &str, turn: &Turn) -> BTreeSet<String> {
    before(lock, name, turn).into_iter().flat_map(|(_, turn)| turn.kept()).chain(turn.kept()).cloned().collect()
}

/// `turn` of box `name`, told `told` before its question unless the conversation says that already.
pub(crate) fn tells(lock: &Lock, name: &str, prompt: &str, payload: &mut Map<String, Value>, turn: &mut Turn, told: String) {
    if before(lock, name, turn).iter().find(|(_, turn)| !turn.told.is_empty()).is_none_or(|(_, turn)| turn.told != told) {
        turn.told = told;
        payload.insert(prompt.to_owned(), turn.question());
    }
}

/// Why `run`'s answer ends before its model was done: someone stopped it, or it reached its longest answer or longest conversation.
pub(crate) fn cut_short(run: &Run) -> Option<&str> {
    if run.status == Status::Canceled {
        return Some(STOPPED);
    }
    run.result.as_ref()?.get("finish_reason")?.as_str().filter(|why| matches!(*why, "length" | "capacity"))
}

/// The answers `last` goes on from, itself first, and whether what came before them is gone.
pub(crate) fn line<'a>(held: &'a Asset, last: &'a folder::Version) -> (Vec<(&'a folder::Version, &'a Turn)>, bool) {
    let (mut line, mut seen, mut cut) = (vec![], BTreeSet::new(), false);
    let mut next = Some(last);
    while let Some(version) = next.filter(|version| seen.insert(version.id.as_str())) {
        let Some(turn) = &version.turn else { break };
        line.push((version, turn));
        next = turn.after.as_ref().and_then(|id| held.by_id(id));
        cut = turn.after.is_some() && next.is_none();
    }
    (line, cut)
}

/// What was said up to `last`'s answer, oldest first, and whether what came before it is gone.
fn said(folder: &Folder, lock: &Lock, name: &str, held: &Asset, last: &folder::Version) -> Result<(Vec<Value>, bool), Error> {
    let (line, cut) = line(held, last);
    let mut turns = vec![];
    for (at, (version, turn)) in line.iter().enumerate() {
        let file = version.files.get(TEXT).and_then(|sha256| lock.files.get(sha256));
        let answer = file.and_then(|file| folder::words(&folder.dir, file)).ok_or_else(|| {
            let said = format!("{name}: answer {} isn't on this computer. Open the project in the browser to download it.", version.number);
            Error::new(Kind::NotFound, "file_missing", said)
        })?;
        let mut answer = json!({"role": "assistant", "text": answer});
        if !turn.calls.is_empty() {
            let calls = turn.calls.iter().map(|call| json!({"id": call.id, "name": call.name, "arguments": call.arguments}));
            answer["calls"] = calls.collect();
            answer["thinking"] = json!(turn.thinking);
        }
        let asked = turn.asks().then(|| json!({"role": "user", "text": turn.question()}));
        let came = line.get(at + 1).map(|(_, before)| tool_turns(before, &turn.returned)).unwrap_or_default();
        turns.push((turn, came.into_iter().chain(asked).chain([answer]).collect::<Vec<_>>()));
    }
    // What was returned to an answer that's gone means nothing without its calls.
    while cut && turns.last().is_some_and(|(turn, _)| !turn.returned.is_empty() || !turn.asks()) {
        turns.pop();
    }
    turns.reverse();
    Ok((turns.into_iter().flat_map(|(_, said)| said).collect(), cut))
}
