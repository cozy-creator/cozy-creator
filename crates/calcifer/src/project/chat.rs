//! A chat (cl-1462): a box whose function reads `messages`. Each of its versions is one turn: the question as its model was sent it,
//! and its answer. A take picked up from a version goes on from it: the turns up to there are sent again as they were, so the model
//! reads only what's new. A take picked up from nothing opens a conversation of its own.
use std::collections::BTreeSet;

use api::{
    calcifer::{Run, Status, project::Question, tool::{FieldType, ToolField}},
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
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Turn {
    /// The id of the version it goes on from. None: it opens its conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
    /// Its prompt as sent, `{text, references}`, each file by its hash.
    pub prompt: Value,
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
}

impl Turn {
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

    fn asks(&self) -> bool {
        !self.words().trim().is_empty() || self.files().next().is_some()
    }
}

/// The question `version` answers, as its box said it, else as it was sent. None: no chat's.
pub(crate) fn asked(version: &folder::Version) -> Option<Question> {
    let turn = version.turn.as_ref()?;
    let said = version.fields.as_ref().and_then(|fields| fields.get("prompt")?.as_str());
    Some(Question { text: said.unwrap_or_else(|| turn.words()).to_owned(), cut: false, files: turn.files().cloned().collect() })
}

/// `asked` as a read of the project says it: no more of its text than an answer's.
pub(crate) fn shown(mut asked: Question) -> Question {
    let end = asked.text.floor_char_boundary(super::WORDS_MAX);
    asked.cut = end < asked.text.len();
    asked.text.truncate(end);
    asked
}

/// The question `text` asks as `doc` is read: the files it will be sent, as far as they stand now.
pub(crate) fn question(doc: &Doc, lock: &Lock, text: String) -> Question {
    let mentions: Vec<_> = graph::mentions(&text).into_iter().filter_map(graph::mention).collect();
    let stand = if mentions.is_empty() { vec![] } else { doc.stand(lock) };
    let mut files = vec![];
    for (i, version) in mentions.iter().filter_map(|mention| Some((doc.find(mention.name)?, mention.version))) {
        let held = version.map_or_else(|| stand[i].files.clone(), |number| doc.version_files(i, number, lock)).unwrap_or_default();
        files.extend(["video", "image", "audio"].iter().find_map(|kind| held.get(*kind)).filter(|file| !files.contains(*file)).cloned());
    }
    Question { text, cut: false, files }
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

/// The answer a question of box `name` goes on from is gone.
pub(crate) fn deleted(name: &str) -> Error {
    Error::new(Kind::NotFound, "chat_no_answer", format!("{name}: the answer this question goes on from was deleted."))
}

/// `payload`, box `name`'s call bound, as the turn after answer `after`, by its id: its `messages` filled with what was said up to there,
/// and the turn its version keeps. With it, a line for what of the conversation is gone.
pub(crate) fn turn(folder: &Folder, lock: &Lock, name: &str, prompt: &str, payload: &mut Map<String, Value>, after: Option<&str>) -> Result<(Turn, Option<String>), Error> {
    let mut turn = Turn { after: None, prompt: payload.get(prompt).cloned().unwrap_or_default() };
    if !turn.asks() {
        return Err(Error::new(Kind::Validation, "chat_empty", format!("{name}: write a message first.")));
    }
    let Some(after) = after else { return Ok((turn, None)) };
    let held = lock.asset(name);
    let (Some(held), Some(version)) = (held, held.and_then(|held| held.by_id(after)).filter(|version| version.answers())) else {
        return Err(deleted(name));
    };
    let (said, cut) = said(folder, lock, name, held, version)?;
    turn.after = Some(version.id.clone());
    payload.insert(MESSAGES.into(), Value::Array(said));
    Ok((turn, cut.then(|| format!("{name}: an earlier answer was deleted, so the model doesn't see what came before it."))))
}

/// Why `run`'s answer ends before its model was done: someone stopped it, or it reached its longest answer or longest conversation.
pub(crate) fn cut_short(run: &Run) -> Option<&str> {
    if run.status == Status::Canceled {
        return Some(STOPPED);
    }
    run.result.as_ref()?.get("finish_reason")?.as_str().filter(|why| matches!(*why, "length" | "capacity"))
}

/// What was said up to `last`'s answer, oldest first, and whether what came before it is gone.
fn said(folder: &Folder, lock: &Lock, name: &str, held: &Asset, last: &folder::Version) -> Result<(Vec<Value>, bool), Error> {
    let (mut turns, mut seen) = (vec![], BTreeSet::new());
    let mut next = Some(last);
    let mut cut = false;
    while let Some(version) = next.filter(|version| seen.insert(version.id.as_str())) {
        let Some(turn) = &version.turn else { break };
        let file = version.files.get(TEXT).and_then(|sha256| lock.files.get(sha256));
        let answer = file.and_then(|file| folder::words(&folder.dir, file)).ok_or_else(|| {
            let said = format!("{name}: answer {} isn't on this computer. Open the project in the browser to download it.", version.number);
            Error::new(Kind::NotFound, "file_missing", said)
        })?;
        turns.push([json!({"role": "user", "text": turn.prompt}), json!({"role": "assistant", "text": answer})]);
        next = turn.after.as_ref().and_then(|id| held.by_id(id));
        cut = turn.after.is_some() && next.is_none();
    }
    turns.reverse();
    Ok((turns.into_iter().flatten().collect(), cut))
}
