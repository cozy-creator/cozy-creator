//! A project's history (Paul, 11-06): every edit of it, by the page, the CLI or an import, in plain words, and what puts it back. Undo
//! belongs to the project, not to a tab: an agent's CLI edit is undone from the page, and the page's from the CLI. It's the op log of
//! `project.db` (cl-803): each entry a row of `ops`, written in the transaction of the edit it records, the last 200 kept.
//!
//! What an edit changed is read off its writes as they're made: a box added or gone (its fields), its fields (each as it was and is), a
//! canvas row, a take discarded, brought back or joined, a rename. A step back puts each back. What isn't as the edit left it any more, as
//! after a sync, stays as it is; of a list or a map, that's each item or entry by itself, and a text may have other words around it. An edit
//! with nothing left to take back is passed over. One asked for by its id is refused then, or while a later edit of the same thing stands. A
//! render is never undone, and nothing here rents or ends a machine.
//!
//! All a chat did for one message is one entry. Undone by its id, it goes back but for what was changed since, which stays an entry of its own.
//!
//! An entry is named by its `uid`, the same on every computer. Its `number` only puts the entries in order: two computers that edit apart
//! count on from the same one, so a merged history has numbers twice.
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

use axum::{
    Json,
    body::Bytes,
    extract::{Path, Query, Request, State, rejection::BytesRejection},
    http::{HeaderMap, Method, StatusCode},
    middleware::Next,
    response::Response,
};
use api::{
    error::{Error, Kind},
    calcifer::project::{By, Card, History, HistoryEntry, HistoryStep, HistoryStepped, Rename, Undone},
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::{
    Project, canvas, db,
    folder::{Folder, Lock, Made, TOMBSTONE},
    graph::{self, name_key},
    now_ms, project_id,
    written::{Boxed, Written, rename_field_mentions},
};
use crate::api::{Api, Refusal, parse};

/// The metadata key that turns a video.
const ORBIT: &str = "orbit";
/// `By::via` of a chat's edits.
const CHAT: &str = "chat";
/// History scope for canvas-level operations (create, delete, move, resize, rename, multi-node).
pub(super) const SCOPE_CANVAS: &str = "canvas";
/// How many entries a project keeps per scope.
const KEPT_PER_SCOPE: usize = 200;
/// Total history entry safety cap across all scopes in a project.
const KEPT_TOTAL: usize = 2000;
/// How many `GET` lists with no `limit`.
const LISTED: usize = 50;

/// Stable node-local history scope keyed by immutable `Boxed.id`, falling back to `node_name:<key>`
/// only for legacy boxes without an id.
pub(super) fn node_scope(id: &str, name: &str) -> String {
    if !id.is_empty() {
        format!("node:{id}")
    } else {
        format!("node_name:{}", name_key(name))
    }
}

fn infer_scope_with_ids(changes: &[Change], ids: &BTreeMap<String, String>) -> String {
    if changes.is_empty() {
        return SCOPE_CANVAS.to_owned();
    }
    let mut single: Option<String> = None;
    for change in changes {
        let candidate = match change {
            Change::Card { .. }
            | Change::Renamed { .. }
            | Change::Asset { before: None, .. }
            | Change::Asset { after: None, .. } => return SCOPE_CANVAS.to_owned(),
            Change::Asset { name, before: Some(before), after: Some(after) } => {
                if (!before.id.is_empty() && !after.id.is_empty() && before.id != after.id)
                    || name_key(&before.name) != name_key(&after.name)
                {
                    return SCOPE_CANVAS.to_owned();
                }
                let id = if !after.id.is_empty() {
                    after.id.as_str()
                } else if !before.id.is_empty() {
                    before.id.as_str()
                } else {
                    ids.get(&name_key(name)).map(String::as_str).unwrap_or("")
                };
                node_scope(id, name)
            }
            Change::Fields { name, .. } | Change::Take { name, .. } | Change::Metadata { name, .. } => {
                let id = ids.get(&name_key(name)).map(String::as_str).unwrap_or("");
                node_scope(id, name)
            }
        };
        match &single {
            None => single = Some(candidate),
            Some(held) if *held == candidate => {}
            Some(_) => return SCOPE_CANVAS.to_owned(),
        }
    }
    single.unwrap_or_else(|| SCOPE_CANVAS.to_owned())
}

pub(super) fn scope_of(changes: &[Change], written: &Written) -> String {
    infer_scope(changes, Some(written))
}

pub(super) fn infer_scope(changes: &[Change], written: Option<&Written>) -> String {
    let ids: BTreeMap<String, String> = written
        .map(|w| w.boxes.iter().map(|held| (name_key(&held.name), held.id.clone())).collect())
        .unwrap_or_default();
    infer_scope_with_ids(changes, &ids)
}

fn normalize_scopes(entries: &mut [Entry], written: Option<&Written>) {
    let mut ids: BTreeMap<String, String> = written
        .map(|w| w.boxes.iter().map(|held| (name_key(&held.name), held.id.clone())).collect())
        .unwrap_or_default();
    for entry in entries.iter_mut().rev() {
        if entry.scope.is_empty() {
            entry.scope = infer_scope_with_ids(&entry.changes, &ids);
        }
        if entry.undone.is_some() {
            continue;
        }
        for change in entry.changes.iter().rev() {
            match change {
                Change::Renamed { from, to } => {
                    if let Some(id) = ids.remove(&name_key(to)) {
                        ids.insert(name_key(from), id);
                    }
                }
                Change::Asset { name, before, after } => {
                    let key = name_key(name);
                    let id = after
                        .as_ref()
                        .filter(|b| !b.id.is_empty())
                        .or_else(|| before.as_ref().filter(|b| !b.id.is_empty()))
                        .map(|b| b.id.clone());
                    if before.is_none() && after.is_some() {
                        ids.remove(&key);
                    } else if let Some(id) = id {
                        ids.insert(key, id);
                    }
                }
                _ => {}
            }
        }
    }
}

/// All but the last `KEPT_PER_SCOPE` of each scope and `KEPT_TOTAL` in all, off `entries`. An older one that deleted something stays while that can still
/// come back, as "Recently deleted" goes by it: a box, whose words and place only it has, for its window, and a take for as long as it's off its box.
fn trim_kept(entries: &mut Vec<Entry>) -> Vec<(String, u64)> {
    let since = now_ms() - super::purge::window_ms();
    // The newest first, taken off the end as the oldest is looked at.
    let mut stays = Vec::with_capacity(entries.len());
    {
        let (mut counts, mut all, mut takes) = (BTreeMap::<&str, usize>::new(), 0, BTreeSet::new());
        for entry in entries.iter().rev() {
            let of_scope = counts.entry(entry.scope.as_str()).or_default();
            *of_scope += 1;
            let mut deleted = false;
            for change in entry.changes.iter().filter(|_| entry.undone.is_none()) {
                deleted |= match change {
                    Change::Asset { before: Some(_), after: None, .. } => entry.at_ms > since,
                    // Only the last that was done to it says where it is.
                    Change::Take { name, id, number, after, .. } => takes.insert(take_key(name, id, *number)) && *after == Took::Discarded,
                    _ => false,
                };
            }
            let kept = (*of_scope <= KEPT_PER_SCOPE && all < KEPT_TOTAL) || deleted;
            all += usize::from(kept);
            stays.push(kept);
        }
    }
    let mut gone = vec![];
    entries.retain(|entry| {
        let stays = stays.pop().unwrap_or(true);
        if !stays {
            gone.push((entry.uid.clone(), entry.number));
        }
        stays
    });
    gone
}

/// What a take of an asset is: on its list, set aside, or not on record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Took {
    Absent,
    Listed,
    Discarded,
}

impl Took {
    /// Whether a take that is `self` is as `wanted`: one never listed is as good as discarded, where a step back leaves one joined.
    fn is(self, wanted: Took) -> bool {
        self == wanted || (wanted == Took::Absent && self == Took::Discarded)
    }
}

/// One thing an edit changed, as it was and as the edit left it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum Change {
    /// A box added (`before` none), gone (`after` none), or rewritten whole.
    Asset { name: String, before: Option<Boxed>, after: Option<Boxed> },
    /// Fields of a box there before and after, each as it was and is; null is none. `draft` was open then, so its words were the box's own.
    Fields { name: String, fields: BTreeMap<String, (Value, Value)>, #[serde(default, skip_serializing_if = "Option::is_none")] draft: Option<String> },
    Card { name: String, before: Option<Card>, after: Option<Card> },
    /// `number` is only how people call the take: a sync can give it another. `id` is the take's own, and empty in entries from before it.
    Take { name: String, #[serde(default)] id: String, number: u32, noun: String, before: Took, after: Took },
    /// What a version's file `output` says of itself (`orbit`), as it was and is.
    Metadata { name: String, #[serde(default)] id: String, number: u32, noun: String, output: String, before: Map<String, Value>, after: Map<String, Value> },
    Renamed { from: String, to: String },
}

impl Change {
    fn name(&self) -> &str {
        match self {
            Change::Asset { name, .. } | Change::Fields { name, .. } | Change::Card { name, .. } | Change::Take { name, .. } | Change::Metadata { name, .. } => name,
            Change::Renamed { to, .. } => to,
        }
    }

    /// Its names by what each box is `called` now, and `called` as it was before it.
    fn renamed(&mut self, called: &mut BTreeMap<String, String>, undone: bool) {
        if let Change::Renamed { from, to } = self {
            if undone {
                if let Some(is) = called.get(&name_key(from)) {
                    from.clone_from(is);
                }
                return;
            }
            if let Some(is) = called.remove(&name_key(to)) {
                *to = is;
            }
            called.remove(&name_key(from));
            return;
        }
        let now = |name: &str| called.get(&name_key(name)).cloned();
        let mention = |said: &str| graph::mention(said).and_then(|read| graph::mention_moved(said, read.name, &now(read.name)?));
        let (Change::Asset { name, .. } | Change::Fields { name, .. } | Change::Card { name, .. } | Change::Take { name, .. } | Change::Metadata { name, .. } | Change::Renamed { to: name, .. }) = &mut *self;
        let was = name_key(name);
        if let Some(is) = now(name) {
            *name = is;
        }
        let mut added = false;
        match self {
            Change::Asset { before, after, .. } => {
                added = before.is_none();
                for held in [before, after].into_iter().flatten() {
                    if let Some(is) = now(&held.name) {
                        held.name = is;
                    }
                    held.fields.iter_mut().for_each(|(key, value)| rename_field_mentions(key, value, &mention));
                }
            }
            Change::Fields { fields, .. } => {
                for (key, (before, after)) in fields {
                    rename_field_mentions(key, before, &mention);
                    rename_field_mentions(key, after, &mention);
                }
            }
            Change::Card { .. } | Change::Take { .. } | Change::Metadata { .. } | Change::Renamed { .. } => {}
        }
        if added {
            called.remove(&was);
        }
    }

    /// Whether it changed what asset `name` is, as against where its box sits.
    fn touches(&self, name: &str) -> bool {
        let key = name_key(name);
        match self {
            Change::Renamed { from, to } => name_key(from) == key || name_key(to) == key,
            Change::Card { .. } => false,
            other => name_key(other.name()) == key,
        }
    }

    /// The take it's about, by its id or, in an entry from before it had one, its number.
    fn take(&self) -> Option<(&str, u32)> {
        match self {
            Change::Take { id, number, .. } | Change::Metadata { id, number, .. } => Some((id, if id.is_empty() { *number } else { 0 })),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Entry {
    #[serde(default = "super::new_key")]
    uid: String,
    number: u64,
    at_ms: i64,
    by: By,
    words: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    edits: Vec<String>,
    changes: Vec<Change>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    undone: Option<Undone>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    scope: String,
}

impl Entry {
    fn is_chats(&self) -> bool {
        self.by.via == CHAT
    }

    /// Whether take `version` was there as this entry made its box or brought it back: a dropped file's is named here, and a copy's or a
    /// brought back box's are older. One of an unknown time wasn't.
    fn came_with(&self, version: &super::folder::Version) -> bool {
        let named = |change: &Change| matches!(change, Change::Take { id, before: Took::Absent, .. } if !id.is_empty() && *id == version.id);
        version.created_at_ms.is_some_and(|at| at <= self.at_ms) || self.changes.iter().any(named)
    }

    fn listed(&self) -> HistoryEntry {
        let mut names: Vec<String> = vec![];
        for change in &self.changes {
            if !names.iter().any(|held| name_key(held) == name_key(change.name())) {
                names.push(change.name().to_owned());
            }
        }
        HistoryEntry {
            id: self.uid.clone(),
            at_ms: self.at_ms,
            by: self.by.clone(),
            words: self.words.clone(),
            names,
            edits: self.edits.clone(),
            undone: self.undone.clone(),
            scope: self.scope.clone(),
        }
    }

    /// `back` is what its change of that box brings back going `way`.
    fn holds(&mut self, way: Way, back: &Boxed) {
        for change in &mut self.changes {
            if let Change::Asset { name, before, after } = change
                && name_key(name.as_str()) == name_key(&back.name)
                && let (None, wanted) = way.ends(before, after)
            {
                *wanted = Some(back.clone());
            }
        }
    }

    fn row(&self) -> db::OpRow {
        db::OpRow {
            uid: self.uid.clone(),
            id: self.number,
            at_ms: self.at_ms,
            by: json(&self.by),
            words: self.words.clone(),
            edits: json(&self.edits),
            changes: json(&self.changes),
            undone: self.undone.as_ref().map(json),
            scope: self.scope.clone(),
        }
    }

    fn of(row: db::OpRow) -> Option<Self> {
        Some(Self {
            uid: row.uid,
            number: row.id,
            at_ms: row.at_ms,
            by: serde_json::from_str(&row.by).ok()?,
            words: row.words,
            edits: serde_json::from_str(&row.edits).unwrap_or_default(),
            changes: serde_json::from_str(&row.changes).ok()?,
            undone: row.undone.and_then(|undone| serde_json::from_str(&undone).ok()),
            scope: row.scope,
        })
    }
}

fn json<T: Serialize>(value: &T) -> String {
    serde_json::to_string(value).expect("a history row serializes")
}

/// `now` as it's written over `was`, the same entry as stored, with what this Cozy doesn't know of it (`unknown`).
pub(super) fn over(was: &db::OpRow, now: &db::OpRow) -> db::OpRow {
    fn part<T: Serialize + serde::de::DeserializeOwned>(was: &str, now: &str) -> String {
        serde_json::from_str::<T>(now).map_or_else(|_| now.to_owned(), |now| super::unknown::over(Some(was), &now))
    }
    db::OpRow {
        by: part::<By>(&was.by, &now.by),
        changes: part::<Vec<Change>>(&was.changes, &now.changes),
        undone: now.undone.as_ref().map(|now| was.undone.as_ref().map_or_else(|| now.clone(), |was| part::<Undone>(was, now))),
        scope: if now.scope.is_empty() { was.scope.clone() } else { now.scope.clone() },
        ..now.clone()
    }
}

/// The changes of `rows`, oldest first, that name a box by the name it had after the last of them, as they are now that each box is
/// `called` another, by the key of that name. Read from the last back: before it was renamed, or added, the name was another's.
pub(super) fn renamed_in(rows: Vec<db::OpRow>, mut called: BTreeMap<String, String>) -> BTreeMap<String, String> {
    called.retain(|was, is| name_key(is) != *was);
    let mut moved = BTreeMap::new();
    for row in rows.into_iter().rev() {
        if called.is_empty() {
            break;
        }
        let Ok(mut changes) = serde_json::from_str::<Vec<Change>>(&row.changes) else { continue };
        let was = json(&changes);
        changes.iter_mut().rev().for_each(|change| change.renamed(&mut called, row.undone.is_some()));
        let is = json(&changes);
        if is != was {
            moved.insert(row.uid, is);
        }
    }
    moved
}

/// One project's history as its rows say, and a turn for undo and redo, one at a time. Its folder holds it while the project is open.
pub(super) struct Book {
    entries: Mutex<Arc<Vec<Entry>>>,
    stepping: tokio::sync::Mutex<()>,
    /// The entries a step back on the canvas was refused for (`Now::creation_protected`): the next one passes them by,
    /// until something new is done there.
    refused: Mutex<BTreeSet<String>>,
}

impl Book {
    fn entries(&self) -> Arc<Vec<Entry>> {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn change<R>(&self, change: impl FnOnce(&mut Vec<Entry>) -> R) -> R {
        change(Arc::make_mut(&mut self.entries.lock().unwrap_or_else(|e| e.into_inner())))
    }
}

fn book(folder: &Folder) -> Arc<Book> {
    folder.book(|| {
        let mut entries: Vec<Entry> = match folder.ops() {
            Ok(rows) => rows.into_iter().filter_map(Entry::of).collect(),
            Err(error) => {
                crate::private_io::warn_of(&folder.dir, &format!("its history can't be read ({})", error.code), || error.message.clone());
                vec![]
            }
        };
        if entries.iter().any(|entry| entry.scope.is_empty()) {
            let written = folder.written().ok();
            normalize_scopes(&mut entries, written.as_ref());
        }
        Book { entries: Mutex::new(Arc::new(entries)), stepping: tokio::sync::Mutex::default(), refused: Mutex::default() }
    })
}

/// `folder`'s history is `rows`: a merge brought another computer's entries, or renamed what they're about.
pub(super) fn merged(folder: &Folder, rows: Vec<db::OpRow>) {
    let mut entries: Vec<Entry> = rows.into_iter().filter_map(Entry::of).collect();
    if entries.iter().any(|entry| entry.scope.is_empty()) {
        let written = folder.written().ok();
        normalize_scopes(&mut entries, written.as_ref());
    }
    book(folder).change(|held| *held = entries);
}

/// Who last changed `field` of box `name` (any of its fields with none): by an edit, or by undoing one, whichever came last. What a
/// conflict names.
pub(super) fn last_by(folder: &Folder, name: &str, field: Option<&str>) -> Option<By> {
    let entries = book(folder).entries();
    let key = name_key(name);
    let touched = |change: &Change| match change {
        Change::Fields { name, fields, .. } => name_key(name) == key && field.is_none_or(|field| fields.contains_key(field)),
        Change::Asset { name, .. } => name_key(name) == key,
        _ => false,
    };
    let when = |entry: &Entry| entry.undone.as_ref().map_or_else(|| (entry.at_ms, entry.by.clone()), |undone| (undone.at_ms, undone.by.clone()));
    entries.iter().filter(|entry| entry.changes.iter().any(touched)).map(when).max_by_key(|(at, _)| *at).map(|(_, by)| by)
}

/// What a person took out of `field` of box `name`, in the order it stood there: no chat made the last edit that stands and put it in or took it out. `holds`: what a value of it holds.
pub(super) fn taken_out_by_hand(folder: &Folder, name: &str, field: &str, holds: impl Fn(&Value) -> Vec<String>) -> Vec<String> {
    let (mut settled, mut gone) = (std::collections::BTreeSet::new(), vec![]);
    let entries = book(folder).entries();
    for entry in entries.iter().rev().filter(|entry| entry.undone.is_none()) {
        for change in entry.changes.iter().rev() {
            let Change::Fields { name: of, fields, .. } = change else { continue };
            let Some((was, is)) = fields.get(field).filter(|_| name_key(of) == name_key(name)).map(|(was, is)| (holds(was), holds(is))) else { continue };
            settled.extend(is.iter().filter(|one| !was.contains(one)).cloned());
            let out: Vec<String> = was.into_iter().filter(|one| !is.contains(one) && settled.insert(one.clone())).collect();
            if !entry.is_chats() {
                gone.splice(0..0, out);
            }
        }
    }
    gone
}

/// Snapshot of one history entry scoped to a specific video node (used by `director_sync` for
/// `cl-1842` user-edit & undo awareness without leaking `"canvas"` or other nodes' edits).
#[derive(Clone, Debug)]
pub(super) struct NodeHistoryEntry {
    pub uid: String,
    pub number: u64,
    pub at_ms: i64,
    pub is_chat: bool,
    pub by: By,
    pub words: String,
    pub edits: Vec<String>,
    pub undone: Option<Undone>,
    pub touched_fields: Vec<String>,
    /// Previous `video_timeline` JSON value before this entry (when `Change::Fields` touched it).
    pub video_timeline_before: Option<Value>,
}

/// Returns all history entries affecting the content of node `(box_id, current_name)` oldest-first,
/// tracing backwards through renames while excluding canvas card moves and edits to other nodes.
pub(super) fn node_entries(folder: &Folder, box_id: &str, current_name: &str) -> Vec<NodeHistoryEntry> {
    let entries = book(folder).entries();
    let mut tracked_name = current_name.to_owned();
    let mut matched = Vec::new();
    for entry in entries.iter().rev() {
        if entry.undone.is_none()
            && let Some(Change::Renamed { from, .. }) = entry
                .changes
                .iter()
                .find(|c| matches!(c, Change::Renamed { to, .. } if name_key(to) == name_key(&tracked_name)))
        {
            tracked_name = from.clone();
            continue;
        }
        let mut touched_fields = Vec::new();
        let mut video_timeline_before = None;
        let mut hits_node = false;
        for change in &entry.changes {
            match change {
                Change::Card { .. } | Change::Renamed { .. } => {}
                Change::Fields { name, fields, .. } if name_key(name) == name_key(&tracked_name) => {
                    hits_node = true;
                    if let Some((before, _)) = fields.get(super::format::VIDEO_TIMELINE) {
                        video_timeline_before = Some(before.clone());
                    }
                    for key in fields.keys() {
                        if !touched_fields.contains(key) {
                            touched_fields.push(key.clone());
                        }
                    }
                }
                Change::Asset { name, before, after } => {
                    let id_matches = !box_id.is_empty()
                        && (before.as_ref().is_some_and(|b| b.id == box_id)
                            || after.as_ref().is_some_and(|a| a.id == box_id));
                    let name_matches = name_key(name) == name_key(&tracked_name);
                    if id_matches || name_matches {
                        hits_node = true;
                        touched_fields.push("asset".to_owned());
                    }
                }
                Change::Take { name, .. } if name_key(name) == name_key(&tracked_name) => {
                    hits_node = true;
                    touched_fields.push("take".to_owned());
                }
                Change::Metadata { name, output, .. } if name_key(name) == name_key(&tracked_name) => {
                    hits_node = true;
                    touched_fields.push(format!("metadata:{output}"));
                }
                _ => {}
            }
        }
        if hits_node {
            matched.push(NodeHistoryEntry {
                uid: entry.uid.clone(),
                number: entry.number,
                at_ms: entry.at_ms,
                is_chat: entry.is_chats(),
                by: entry.by.clone(),
                words: entry.words.clone(),
                edits: entry.edits.clone(),
                undone: entry.undone.clone(),
                touched_fields,
                video_timeline_before,
            });
        }
    }
    matched.reverse();
    matched
}

/// When the oldest edit the history keeps was made: no Undo reaches past it.
pub(super) fn oldest_ms(folder: &Folder) -> Option<i64> {
    book(folder).entries().iter().map(|entry| entry.at_ms).min()
}

/// The files that an edit on record names, as it was or as it left it: Undo and Redo put them back.
#[derive(Default)]
pub(super) struct Named {
    whole: BTreeSet<String>,
    /// What an approval names is only the start of a hash.
    starts: Vec<String>,
}

impl Named {
    pub(super) fn has(&self, sha256: &str) -> bool {
        self.whole.contains(sha256) || self.starts.iter().any(|start| super::folder::hex_of(sha256).starts_with(start))
    }

    pub(super) fn add(&mut self, field: &str, value: &Value) {
        match value {
            Value::Array(items) => items.iter().for_each(|item| self.add("", item)),
            Value::Object(fields) => fields.values().for_each(|value| self.add("", value)),
            Value::Null | Value::Bool(_) => {}
            said => {
                let said = said.as_str().map_or_else(|| said.to_string(), str::to_owned).to_ascii_lowercase();
                self.whole.extend(said.split(|c: char| !c.is_ascii_hexdigit()).filter(|part| part.len() == 64).map(|hex| format!("sha256:{hex}")));
                if field == "approved" && !said.is_empty() { self.starts.push(said); }
            }
        }
    }
}

/// None: an edit on record is one that only a newer Cozy can read, so what it names can't be told.
pub(super) fn named(folder: &Folder) -> Result<Option<Named>, Error> {
    if folder.ops_unread()? { Ok(None) } else { Ok(named_by(folder.ops()?)) }
}

fn named_by(rows: impl IntoIterator<Item = db::OpRow>) -> Option<Named> {
    let mut named = Named::default();
    for row in rows {
        // As it's stored: a field that a newer Cozy added to a change it knows may name a file too.
        named.add("", &Value::String(row.changes.clone()));
        let entry = Entry::of(row)?;
        for change in &entry.changes {
            match change {
                Change::Asset { before, after, .. } => [before, after].into_iter().flatten().flat_map(|held| &held.fields).for_each(|(field, value)| named.add(field, value)),
                Change::Fields { fields, .. } => fields.iter().for_each(|(field, (before, after))| [before, after].into_iter().for_each(|value| named.add(field, value))),
                Change::Card { .. } | Change::Take { .. } | Change::Metadata { .. } | Change::Renamed { .. } => {}
            }
        }
    }
    Some(named)
}

/// The files that box `name` named itself at any time the history knows of (`media_refs`).
pub(super) fn past_files(folder: &Folder, id: &str, name: &str) -> BTreeSet<String> {
    let its = &Its::of_box(id, name);
    let entries = book(folder).entries();
    entries.iter().flat_map(|entry| entry.changes.iter().filter(move |change| its.whole(entry) || its.has(change))).flat_map(super::media_refs::of_change).collect()
}

/// What's named by an edit, a box, a draft or one of `takes`, as it was made with it, but for all that is of the deleted boxes `gone`.
/// None, as [`named`].
pub(super) fn named_beside<'a>(folder: &Folder, gone: &[Its], takes: impl Iterator<Item = &'a super::folder::Version>) -> Result<Option<Named>, Error> {
    if folder.ops_unread()? {
        return Ok(None);
    }
    let written = folder.written()?;
    let Some(mut named) = named_in(folder.ops()?, &written, gone) else { return Ok(None) };
    written.boxes.iter().flat_map(|held| &held.fields).for_each(|(field, value)| named.add(field, value));
    // What it was asked with needs no file to be there, and what a chat saw goes with the box it's from.
    let made = |take: &super::folder::Version| super::folder::Version { request: None, turn: None, ..take.clone() };
    takes.for_each(|take| named.add("", &serde_json::to_string(&made(take)).unwrap_or_default().into()));
    Ok(Some(named))
}

/// What the edits `rows` of a project with the boxes `written` name, but for those of the deleted boxes `gone`. None: one can't be read.
pub(super) fn named_in(rows: Vec<db::OpRow>, written: &Written, gone: &[Its]) -> Option<Named> {
    let mut entries: Vec<Entry> = rows.iter().cloned().map(Entry::of).collect::<Option<_>>()?;
    normalize_scopes(&mut entries, Some(written));
    named_by(rows.into_iter().zip(entries).filter(|(_, entry)| !gone.iter().any(|its| its.whole(entry))).map(|(row, mut entry)| {
        let was = entry.changes.len();
        entry.changes.retain(|change| !gone.iter().any(|its| its.has(change)));
        if entry.changes.len() == was { row } else { entry.row() }
    }))
}

/// `changes`, made by `by`, in `entries`: one more entry, or onto what `edits` began, if one did and it stands. The rows that change.
fn add(entries: &mut Vec<Entry>, by: By, edits: Vec<String>, override_words: Option<String>, changes: Vec<Change>, written: &Written, lock: Option<&Lock>) -> (Vec<db::OpRow>, Vec<(String, u64)>) {
    let joins = entries.iter_mut().rev().find(|entry| entry.undone.is_none() && entry.edits.iter().any(|edit| edits.contains(edit)));
    if let Some(entry) = joins {
        for change in changes {
            // Written over what somebody else wrote since: Undo goes back to that, not past it.
            if entry.is_chats() && between(&entry.changes, &change) { entry.changes.push(change) } else { push(&mut entry.changes, change) }
        }
        for edit in edits {
            if !entry.edits.contains(&edit) {
                entry.edits.push(edit);
            }
        }
        entry.words = override_words.unwrap_or_else(|| said_of(&entry.by, &entry.changes, lock));
        entry.scope = scope_of(&entry.changes, written);
        let (number, uid, empty) = (entry.number, entry.uid.clone(), entry.changes.is_empty());
        if empty {
            entries.retain(|entry| entry.uid != uid);
            return (vec![], vec![(uid, number)]);
        }
        let gone = trim_kept(entries);
        return (entries.iter().filter(|entry| entry.uid == uid).map(Entry::row).collect(), gone);
    }
    let mut composed = vec![];
    changes.into_iter().for_each(|change| push(&mut composed, change));
    if composed.is_empty() {
        return (vec![], vec![]);
    }
    let number = entries.last().map_or(0, |entry| entry.number) + 1;
    let words = override_words.unwrap_or_else(|| said_of(&by, &composed, lock));
    let scope = scope_of(&composed, written);
    let entry = Entry { uid: super::new_key(), number, at_ms: now_ms(), by, words, edits, changes: composed, undone: None, scope };
    let row = entry.row();
    entries.push(entry);
    let gone = trim_kept(entries);
    (vec![row], gone)
}

/// What an entry that stands deleted.
pub(super) struct Deletion {
    /// Names it for good: its entry, and the box or take by its own id.
    pub id: String,
    pub at_ms: i64,
    pub gone: Gone,
}

pub(super) enum Gone {
    /// A box, as it was, and where it sat.
    Box { back: Boxed, card: Option<Card> },
    Take { name: String, id: String, number: u32, noun: String },
}

/// A box by its id, or by its name where it has none.
fn box_key(name: &str, id: &str) -> String {
    if id.is_empty() { name_key(name) } else { id.to_owned() }
}

/// A take by its id, or by its box and number where it has none.
fn take_key(name: &str, id: &str, number: u32) -> String {
    if id.is_empty() { format!("{}~{number}", name_key(name)) } else { id.to_owned() }
}

/// The deletion that `change` of `entry` is, if it is one.
fn deletion(entry: &Entry, change: &Change) -> Option<Deletion> {
    let (key, gone) = match change {
        Change::Asset { name, before: Some(back), after: None } => {
            let card = entry.changes.iter().find_map(|change| match change {
                Change::Card { name: of, before: Some(card), after: None } if name_key(of) == name_key(name) => Some(card.clone()),
                _ => None,
            });
            (box_key(&back.name, &back.id), Gone::Box { back: back.clone(), card })
        }
        Change::Take { name, id, number, noun, before: Took::Listed, after: Took::Discarded } => {
            (take_key(name, id, *number), Gone::Take { name: name.clone(), id: id.clone(), number: *number, noun: noun.clone() })
        }
        _ => return None,
    };
    Some(Deletion { id: format!("{}.{key}", entry.uid), at_ms: entry.at_ms, gone })
}

/// What the edits that stand deleted, newest first.
pub(super) fn deletions(folder: &Folder) -> Vec<Deletion> {
    let entries = book(folder).entries();
    entries.iter().rev().filter(|entry| entry.undone.is_none()).flat_map(|entry| entry.changes.iter().filter_map(|change| deletion(entry, change))).collect()
}

/// Box `back` as the document has it, as a step back brings it: with what another computer wrote in it before it knew that it was deleted.
pub(super) fn documented(folder: &Folder, back: Boxed) -> Result<Boxed, Error> {
    let now = Now::of(folder, book(folder).entries())?;
    let by = By { via: String::new(), client: None };
    let change = Change::Asset { name: back.name.clone(), before: Some(back.clone()), after: None };
    let mut entry = Entry { uid: String::new(), number: 0, at_ms: 0, by, words: String::new(), edits: vec![], changes: vec![change], undone: None, scope: SCOPE_CANVAS.to_owned() };
    now.as_documented(&mut entry, Way::Back)?;
    Ok(match entry.changes.pop() {
        Some(Change::Asset { before: Some(back), .. }) => back,
        _ => back,
    })
}

/// What in the history is of one box or one take.
pub(super) struct Its {
    of_box: Option<String>,
    of_take: Option<String>,
    /// The takes of the box. What was said of them goes with it, wherever it was done.
    of_takes: BTreeSet<String>,
    /// The scope of what was done in the box.
    inside: Option<String>,
}

impl Its {
    pub(super) fn of_box(id: &str, name: &str) -> Self {
        Self { of_box: Some(box_key(name, id)), of_take: None, of_takes: BTreeSet::new(), inside: Some(node_scope(id, name)) }
    }

    /// Of box `name`, with these takes of it.
    pub(super) fn with<'a>(id: &str, name: &str, takes: impl Iterator<Item = &'a super::folder::Version>) -> Self {
        Self { of_takes: takes.map(|take| take_key(name, &take.id, take.number)).collect(), ..Self::of_box(id, name) }
    }

    /// Of a deleted box, with its takes.
    fn of_all(id: &str, name: &str, lock: &Lock) -> Self {
        let rows = lock.assets.iter().filter(|(key, held)| if id.is_empty() { key.contains(TOMBSTONE) && name_key(&held.name) == name_key(name) } else { held.id == id });
        Self::with(id, name, rows.flat_map(|(_, held)| held.on_record()))
    }

    fn whole(&self, entry: &Entry) -> bool {
        self.inside.as_ref() == Some(&entry.scope)
    }

    fn has(&self, change: &Change) -> bool {
        match change {
            Change::Asset { before, after, .. } => before.iter().chain(after).any(|held| self.of_box.as_ref() == Some(&box_key(&held.name, &held.id))),
            Change::Take { name, id, number, .. } => self.of_take.as_ref() == Some(&take_key(name, id, *number)),
            Change::Metadata { name, id, number, .. } => { let take = take_key(name, id, *number); self.of_take.as_ref() == Some(&take) || self.of_takes.contains(&take) }
            _ => false,
        }
    }
}

/// The history without `ended`, so that neither Undo nor Redo nor the list brings it back: a box with each time it was made, deleted or brought back and
/// all that was done in it, a take with each time it came and went. An entry of nothing else goes. In the act that ends it, and listed so as that commits.
pub(super) fn without(folder: &Folder, ended: &Gone) -> Result<(), Error> {
    let its = match ended {
        Gone::Box { back, .. } => Its::of_all(&back.id, &back.name, &folder.lock()?),
        Gone::Take { name, id, number, .. } => Its { of_box: None, of_take: Some(take_key(name, id, *number)), of_takes: BTreeSet::new(), inside: None },
    };
    let mut entries = Vec::clone(&book(folder).entries());
    let (mut rows, mut gone) = (vec![], vec![]);
    entries.retain_mut(|entry| {
        if its.whole(entry) {
            gone.push((entry.uid.clone(), entry.number));
            return false;
        }
        // Its place goes with it, unless another box of its name is in the same entry.
        let names = |going: bool| -> Vec<String> { entry.changes.iter().filter(|change| matches!(change, Change::Asset { .. }) && its.has(change) == going).map(|change| name_key(change.name())).collect() };
        let (going, staying) = (names(true), names(false));
        let was = entry.changes.len();
        entry.changes.retain(|change| match change {
            Change::Card { name, .. } => !going.contains(&name_key(name)) || staying.contains(&name_key(name)),
            change => !its.has(change),
        });
        if entry.changes.len() == was {
            return true;
        }
        if entry.changes.is_empty() {
            gone.push((entry.uid.clone(), entry.number));
            return false;
        }
        entry.words = said_of(&entry.by, &entry.changes, None);
        rows.push(entry.row());
        true
    });
    folder.write_ops(rows, gone)?;
    folder.in_history(move |folder| committed(folder, Some(entries)));
    Ok(())
}

/// The entries after the one `uid` names.
fn after<'a>(entries: &'a [Entry], uid: &str) -> &'a [Entry] {
    entries.iter().position(|entry| entry.uid == uid).map_or(&[], |at| &entries[at + 1..])
}

/// The boxes as the changes a step went through so far leave them: a chat's entry can have many of one box.
struct Walked<'a> {
    written: &'a Written,
    boxes: BTreeMap<String, Option<Boxed>>,
    /// By the name of each box that a change was to bring back, whether the last one did.
    back: BTreeMap<String, bool>,
    /// Boxes whose creation (`Asset { before: None, after: Some(_) }`) stayed on `Way::Back`.
    stayed_added: BTreeSet<String>,
}

impl Walked<'_> {
    fn get(&self, name: &str) -> Option<&Boxed> {
        self.boxes.get(&name_key(name)).map_or_else(|| self.written.get(name), Option::as_ref)
    }

    /// Past `change`, which `went` or stays.
    fn step(&mut self, change: &Change, way: Way, went: bool) {
        let key = name_key(change.name());
        if let Change::Asset { before, after, .. } = change
            && way.ends(before, after).0.is_none()
        {
            self.back.insert(key.clone(), went);
        }
        if way == Way::Back
            && !went
            && matches!(change, Change::Asset { before: None, after: Some(_), .. })
        {
            self.stayed_added.insert(key.clone());
        }
        match change {
            Change::Asset { before, after, .. } if went => drop(self.boxes.insert(key, way.ends(before, after).1.clone())),
            Change::Fields { name, fields, .. } if went => {
                let mut is = self.get(name).cloned();
                for (field, (before, after)) in fields {
                    is.iter_mut().for_each(|is| is.set(field, way.ends(before, after).1.clone()));
                }
                self.boxes.insert(key, is);
            }
            Change::Renamed { from, to } if went => {
                let (called, free) = way.ends(from, to);
                let is = self.get(called).map(|is| Boxed { name: free.clone(), ..is.clone() });
                self.boxes.extend([(name_key(called), None), (name_key(free), is)]);
            }
            _ => {}
        }
    }
}

/// What a step looks at: the project's boxes and history as they are.
struct Now<'a> {
    folder: &'a Folder,
    written: Written,
    entries: Arc<Vec<Entry>>,
    /// `Book::refused`.
    refused: BTreeSet<String>,
    /// The texts of other computers that one in the project stood against. Each is told of, so with nothing told there are none.
    lost: Vec<super::crdt::Lost>,
}

impl<'a> Now<'a> {
    fn of(folder: &'a Folder, entries: Arc<Vec<Entry>>) -> Result<Self, Error> {
        let lost = if folder.crdt_conflicts()?.is_empty() { vec![] } else { folder.document()?.map(|document| document.lost()).unwrap_or_default() };
        let refused = book(folder).refused.lock().expect("refused lock").clone();
        Ok(Self { folder, written: folder.written()?, entries, refused, lost })
    }

    /// `entry` with what a step `way` can take of it now, each change as the step finds it and as it leaves it, and why the rest stays.
    fn left(&self, entry: &Entry, way: Way) -> (Entry, Vec<String>) {
        let (left, _, why, _) = self.parted(entry, way);
        (left, why)
    }

    /// Projects a `node:*` scoped entry forward to the target box's current name (resolved by
    /// immutable `Boxed.id`, or across standing renames for legacy `node_name:` entries) and
    /// rewrites mentions of other boxes renamed since `entry`. Returns `Err(reasons)` when a
    /// `node:<box_id>` box no longer exists so a new box reusing the old name is never matched.
    fn resolved_for_node_scope(&self, entry: &Entry) -> Result<Entry, Vec<String>> {
        let is_node_id = entry.scope.strip_prefix("node:");
        let is_node_name = entry.scope.strip_prefix("node_name:");
        if is_node_id.is_none() && is_node_name.is_none() {
            return Ok(entry.clone());
        }
        let target_name: Option<String> = if let Some(box_id) = is_node_id {
            match self.written.boxes.iter().find(|held| held.id == box_id) {
                Some(held) => Some(held.name.clone()),
                None => {
                    let was = entry.changes.first().map(Change::name).unwrap_or("box");
                    return Err(vec![format!("{was} is gone")]);
                }
            }
        } else {
            None
        };

        let mut tracked: BTreeMap<String, Option<String>> = BTreeMap::new();
        fn collect_mentions(tracked: &mut BTreeMap<String, Option<String>>, value: &Value) {
            for mention in graph::mentions_in(value) {
                if let Some(read) = graph::mention(&mention) {
                    tracked.entry(name_key(read.name)).or_insert_with(|| Some(read.name.to_owned()));
                }
            }
        }
        for change in &entry.changes {
            let name = change.name();
            tracked.entry(name_key(name)).or_insert_with(|| Some(name.to_owned()));
            match change {
                Change::Fields { fields, .. } => {
                    for (before, after) in fields.values() {
                        collect_mentions(&mut tracked, before);
                        collect_mentions(&mut tracked, after);
                    }
                }
                Change::Asset { before, after, .. } => {
                    for held in [before, after].into_iter().flatten() {
                        for (_, value) in &held.fields {
                            collect_mentions(&mut tracked, value);
                        }
                    }
                }
                _ => {}
            }
        }
        for later in after(&self.entries, &entry.uid) {
            if later.undone.is_some() {
                continue;
            }
            for change in &later.changes {
                match change {
                    Change::Renamed { from, to } => {
                        let from_key = name_key(from);
                        for cur in tracked.values_mut() {
                            if cur.as_deref().is_some_and(|n| name_key(n) == from_key) {
                                *cur = Some(to.clone());
                            }
                        }
                    }
                    Change::Asset { name, before: Some(_), after: None } => {
                        let gone_key = name_key(name);
                        for cur in tracked.values_mut() {
                            if cur.as_deref().is_some_and(|n| name_key(n) == gone_key) {
                                *cur = None;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut moved: BTreeMap<String, String> = tracked
            .into_iter()
            .filter_map(|(orig_key, cur)| cur.filter(|now| name_key(now) != orig_key).map(|now| (orig_key, now)))
            .collect();
        if let Some(now) = &target_name {
            for change in &entry.changes {
                let orig_key = name_key(change.name());
                if orig_key != name_key(now) {
                    moved.insert(orig_key, now.clone());
                }
            }
        }
        let mention_rewrite = |said: &str| {
            graph::mention(said).and_then(|read| {
                let now = moved.get(&name_key(read.name))?;
                graph::mention_moved(said, read.name, now)
            })
        };

        let mut projected = entry.clone();
        for change in &mut projected.changes {
            let resolved_name = target_name
                .clone()
                .or_else(|| moved.get(&name_key(change.name())).cloned());
            match change {
                Change::Fields { name, fields, .. } => {
                    if let Some(now) = resolved_name {
                        *name = now;
                    }
                    if !moved.is_empty() {
                        for (key, (before, after)) in fields {
                            rename_field_mentions(key, before, &mention_rewrite);
                            rename_field_mentions(key, after, &mention_rewrite);
                        }
                    }
                }
                Change::Asset { name, before, after } => {
                    if let Some(now) = &resolved_name {
                        *name = now.clone();
                    }
                    for held in [before, after].into_iter().flatten() {
                        if let Some(now) = &resolved_name {
                            held.name = now.clone();
                        }
                        if !moved.is_empty() {
                            held.fields
                                .iter_mut()
                                .for_each(|(key, value)| rename_field_mentions(key, value, &mention_rewrite));
                        }
                    }
                }
                Change::Take { name, .. } | Change::Metadata { name, .. } => {
                    if let Some(now) = resolved_name {
                        *name = now;
                    }
                }
                _ => {}
            }
        }
        Ok(projected)
    }

    /// The same, and between them the changes that stay, as `entry` has them. And last all of its changes, each where it's to be made by now.
    fn parted(&self, entry: &Entry, way: Way) -> (Entry, Vec<Change>, Vec<String>, Vec<Change>) {
        let entry = match self.resolved_for_node_scope(entry) {
            Ok(projected) => projected,
            Err(why) => return (Entry { changes: vec![], ..entry.clone() }, entry.changes.clone(), why, vec![]),
        };
        let entry = &entry;
        let goes = |change: &mut Change, walked: &Walked, why: &mut Vec<String>, moved: &mut super::draft_takes::InItsDraft| {
            let mut stays = |what: String| {
                why.push(what);
                false
            };
            let name = change.name().to_owned();
            let (now, gone) = (walked.get(&name), format!("{name} is gone"));
            if matches!(change, Change::Fields { .. } | Change::Take { .. } | Change::Metadata { .. }) {
                match walked.back.get(&name_key(&name)) {
                    // Of a box that didn't come back, whatever has its name now.
                    Some(false) => return false,
                    _ if now.is_none() => return stays(gone),
                    // What a box had made comes back with it.
                    Some(true) if !matches!(change, Change::Fields { .. }) => return true,
                    _ => {}
                }
            }
            match change {
                Change::Card { .. } => true,
                Change::Fields { fields, draft, .. } => {
                    let prose = self.folder.prose(now.and_then(|now| now.get("tool")));
                    let id = now.filter(|_| way == Way::Back).map(|now| &now.id);
                    // Each in the draft it was made in, open or not by now.
                    if let Some(now) = now { *moved = super::draft_takes::in_its_draft(&prose, now, fields, draft, way == Way::Back); }
                    let stayed = &mut moved.stayed;
                    if now.is_some_and(|now| super::draft_takes::typed_on(now, fields, way == Way::Back)) {
                        stays(format!("somebody wrote on in a draft of {name}"));
                        fields.retain(|field, _| super::draft_takes::OF_BOX.contains(&field.as_str()) && field != super::format::DRAFTS);
                    }
                    // What came with another tool was moved there from another field, and goes back to it.
                    let moved = fields.contains_key("tool");
                    fields.retain(|field, (before, after)| {
                        let now = now.and_then(|now| now.get(field)).cloned().unwrap_or_default();
                        let (found, wanted) = way.ends(before, after);
                        if now != *found {
                            let is = match field == super::format::DRAFTS {
                                true => super::draft_takes::taken_back(&prose, found, wanted, &now),
                                false => super::crdt::taken_back(&prose, field, found, wanted, &now),
                            };
                            if is == now {
                                stayed.push(field.clone());
                                return false;
                            }
                            (*found, *wanted) = (now, is);
                        } else {
                            // Another computer wrote it anew too, and this text stood: without it, the other's does.
                            for lost in self.lost.iter().filter(|lost| Some(&lost.id) == id && lost.field == *field) {
                                let first = !moved && wanted.is_null() && found.as_str().is_some_and(|found| !found.is_empty() && found == lost.stands);
                                *wanted = if first { lost.text.clone().into() } else { super::crdt::with_lost(found, wanted, lost) };
                            }
                        }
                        true
                    });
                    if !stayed.is_empty() {
                        stays(format!("{name}'s {} changed since", listing(&stayed.iter().map(String::as_str).collect::<Vec<_>>())));
                    }
                    !fields.is_empty()
                }
                Change::Asset { before, after, .. } => {
                    let (found, wanted) = way.ends(before, after);
                    let Some(was) = found else {
                        // Also under another name, as a sync can leave it.
                        let there = |back: &Boxed| self.written.boxes.iter().any(|held| held.id == back.id);
                        return (now.is_none() && !wanted.as_ref().is_some_and(there)) || stays(format!("{name} is in the project again"));
                    };
                    // Another box can have its name now.
                    let Some(now) = now.filter(|now| was.id.is_empty() || was.id == now.id) else { return stays(gone) };
                    if wanted.is_some() {
                        return same_fields(was, now) || stays(format!("{name} changed since"));
                    }
                    if entry.is_chats() && !same_fields(was, now) {
                        return stays(format!("{name} changed since"));
                    }
                    if was.fields != now.fields || was.name != now.name {
                        // Going the other way it comes back as it is now, with its drafts.
                        *was = Boxed { at: self.written.find(&name).or(now.at), ..now.clone() };
                    }
                    true
                }
                Change::Take { id, number, noun, before, after, .. } => {
                    let (now, number) = self.folder.reading_lock(|lock| {
                        let (now, at) = took(lock, &name, id, *number);
                        // An upscale is called by which of its size it is, as its entry has it.
                        (now, if lock.asset(&name).is_some_and(|held| held.upscale(id).is_some()) { *number } else { super::folder::shown(at) })
                    }).unwrap_or((Took::Absent, super::folder::shown(*number)));
                    now.is(*way.ends(before, after).0) || stays(match now {
                        Took::Absent => format!("{name}'s {noun} {number} is gone. Clearing out unused files removed it, so it can't come back"),
                        Took::Listed => format!("{name}'s {noun} {number} is back already"),
                        Took::Discarded => format!("{name}'s {noun} {number} is discarded already"),
                    })
                }
                Change::Metadata { id, number, noun, output, before, after, .. } => {
                    let now = self.folder.reading_lock(|lock| {
                        let (is, number) = took(lock, &name, id, *number);
                        (is == Took::Listed).then(|| lock.asset(&name)?.version(number)?.metadata.get(output).cloned()).map(Option::unwrap_or_default)
                    });
                    now.ok().flatten().as_ref() == Some(way.ends(before, after).0) || stays(format!("what {name}'s {noun} {number} says of itself changed since"))
                }
                Change::Renamed { from, to } => {
                    let (called, free) = way.ends(from, to);
                    let taken = walked.get(free).is_some();
                    (walked.get(called).is_some() && !taken) || stays(if taken { format!("{free} is taken") } else { format!("{called} is gone") })
                }
            }
        };
        let (mut left, mut rest, mut why, mut meant) = (entry.clone(), vec![], vec![], vec![]);
        let mut walked = Walked {
            written: &self.written,
            boxes: BTreeMap::new(),
            back: BTreeMap::new(),
            stayed_added: BTreeSet::new(),
        };
        // In the order they're put back in, as `taken`.
        let turned = |changes: &mut Vec<Change>| if way == Way::Back { changes.reverse() };
        turned(&mut left.changes);
        left.changes.retain_mut(|change| {
            let was = change.clone();
            let mut moved = Default::default();
            let went = goes(change, &walked, &mut why, &mut moved);
            meant.push(if went && moved.whole && !moved.elsewhere.is_empty() { change.clone() } else { was.clone() });
            walked.step(change, way, went);
            match (was, &*change) {
                (was, _) if !went => rest.push(was),
                (Change::Fields { name, mut fields, draft }, Change::Fields { fields: gone, .. }) => {
                    fields.retain(|field, _| !gone.contains_key(field) && !moved.elsewhere.contains(field));
                    if !fields.is_empty() {
                        rest.push(Change::Fields { name, fields, draft });
                    }
                }
                _ => {}
            }
            went
        });
        if way == Way::Back && !walked.stayed_added.is_empty() {
            left.changes.retain(|change| {
                if let Change::Card { name, before: None, after: Some(_) } = change
                    && walked.stayed_added.contains(&name_key(name))
                {
                    rest.push(change.clone());
                    return false;
                }
                true
            });
        }
        turned(&mut left.changes);
        turned(&mut rest);
        turned(&mut meant);
        (left, rest, why, meant)
    }

    /// Whether `now`, a box `entry` made or brought back, has takes that came after that (`Entry::came_with`), or some on their way.
    fn has_takes_since(&self, entry: &Entry, now: &Boxed) -> bool {
        let has_lock_takes = self
            .folder
            .reading_lock(|lock| {
                lock.asset(&now.name).is_some_and(|held| {
                    (held.id.is_empty() || now.id.is_empty() || held.id == now.id)
                        && (held.on_record().any(|version| !entry.came_with(version)) || !held.unread.is_empty())
                })
            })
            .unwrap_or(false);
        if has_lock_takes {
            return true;
        }
        let key = name_key(&now.name);
        self.folder
            .walk_now()
            .map(|walk| {
                walk.pending.values().any(|pending| {
                    if !pending.box_id.is_empty() && !now.id.is_empty() {
                        pending.box_id == now.id
                    } else {
                        name_key(&pending.asset) == key
                    }
                }) || walk
                    .walk
                    .asks
                    .iter()
                    .flat_map(|ask| &ask.takes)
                    .any(|take| name_key(&take.asset) == key)
            })
            .unwrap_or(false)
    }

    /// Whether undoing `entry` on canvas would delete a box it made or brought back that has since received
    /// work (standing entries in its own node scope, takes that came since, or modified fields).
    /// Returns `"<Name> has changed since. Delete it instead."` when protected. A box a chat made
    /// stays by itself where its words changed (`parted`), so only its takes count here.
    fn creation_protected(&self, entry: &Entry) -> Option<String> {
        for change in &entry.changes {
            let Change::Asset { name, before: None, after: Some(was) } = change else { continue };
            let Some(now) = self.written.get(name).filter(|now| was.id.is_empty() || was.id == now.id) else {
                continue;
            };
            let scope = node_scope(&now.id, &now.name);
            let legacy_scope = (!now.id.is_empty()).then(|| format!("node_name:{}", name_key(&now.name)));
            let has_node_edits = after(&self.entries, &entry.uid).iter().any(|other| {
                other.undone.is_none()
                    && (other.scope == scope || legacy_scope.as_deref() == Some(other.scope.as_str()))
            });
            if (!entry.is_chats() && (has_node_edits || !same_fields(was, now))) || self.has_takes_since(entry, now) {
                return Some(format!("{} has changed since. Delete it instead.", now.name));
            }
        }
        None
    }

    /// The boxes `entry` brings back going `way`, as the document has them: a deleted box stays in it, with what another computer wrote in it
    /// before it knew, and with the name it has there, unless another box has that now.
    fn as_documented(&self, entry: &mut Entry, way: Way) -> Result<(), Error> {
        let Some(document) = self.folder.document()? else { return Ok(()) };
        let mut called = BTreeMap::new();
        for change in &mut entry.changes {
            let Change::Asset { name, before, after } = change else { continue };
            let (None, Some(back)) = way.ends(before, after) else { continue };
            let Some((is, held)) = document.record_of(&back.id) else { continue };
            back.fields.retain(|(field, _)| held.contains_key(field));
            held.into_iter().for_each(|(field, value)| back.set(&field, value));
            if name_key(&is) != name_key(name) && self.written.find(&is).is_none() {
                called.insert(name_key(name), is);
            }
        }
        if !called.is_empty() {
            entry.changes.iter_mut().rev().for_each(|change| change.renamed(&mut called, false));
        }
        Ok(())
    }

    /// What the box that was `name` in `entry` is called in `written`, if it's there: the page says what stays by it.
    fn called<'b>(&self, written: &'b Written, entry: &Entry, name: &str) -> Option<&'b str> {
        let since = after(&self.entries, &entry.uid).iter().filter(|later| later.undone.is_none()).flat_map(|later| &later.changes);
        let is = since.fold(name, |is, change| match change {
            Change::Renamed { from, to } if name_key(from) == name_key(is) => to,
            _ => is,
        });
        written.get(name).or_else(|| written.get(is)).map(|held| held.name.as_str())
    }

    fn takes(&self, entry: &Entry, way: Way) -> bool {
        !self.left(entry, way).0.changes.is_empty()
    }

    /// What a step back takes with nothing named: the newest that stands (in `scope`, if given) and has something left to take back.
    /// In `"canvas"` scope, a protected box creation stops the walk instead of being silently skipped, until a step was refused for it: then
    /// it's told, and what's older has its turn.
    fn undo_head(&self, scope: Option<&str>) -> Option<&Entry> {
        self.entries.iter().rev().find(|entry| {
            scope.is_none_or(|s| entry.scope == s)
                && entry.undone.is_none()
                && match scope == Some(SCOPE_CANVAS) && self.creation_protected(entry).is_some() {
                    true => !self.refused.contains(&entry.uid),
                    false => self.takes(entry, Way::Back),
                }
        })
    }

    /// What a step forward takes with nothing named: the last undone (in `scope`, if given), unless an edit in the same scope came after it.
    fn redo_head(&self, scope: Option<&str>) -> Option<&Entry> {
        let in_scope = |entry: &Entry| scope.is_none_or(|s| entry.scope == s);
        let undone_at = |entry: &Entry| entry.undone.as_ref().map_or(0, |undone| undone.at_ms);
        // Of those undone at once, the first: the last a step back took.
        let last = self.entries
            .iter()
            .rev()
            .filter(|entry| in_scope(entry) && entry.undone.is_some() && self.takes(entry, Way::Forth))
            .max_by_key(|entry| undone_at(entry))?;
        let since = after(&self.entries, &last.uid)
            .iter()
            .any(|entry| in_scope(entry) && entry.undone.is_none() && entry.at_ms > undone_at(last));
        (!since).then_some(last)
    }

    fn told(&self, scope: Option<&str>) -> History {
        History { entries: vec![], undo: self.undo_head(scope).map(|entry| entry.uid.clone()), redo: self.redo_head(scope).map(|entry| entry.uid.clone()) }
    }
}

/// Whether what `next` changes isn't as the last of `changes` left it.
fn between(changes: &[Change], next: &Change) -> bool {
    let last = changes.iter().rfind(|change| matches!(change, Change::Fields { .. } | Change::Asset { .. }) && name_key(change.name()) == name_key(next.name()));
    match (last, next) {
        (Some(Change::Fields { fields: left, .. }), Change::Fields { fields, .. }) => fields.iter().any(|(field, (before, _))| left.get(field).is_some_and(|(_, left)| left != before)),
        (Some(Change::Asset { after: Some(left), .. }), Change::Fields { fields, .. }) => fields.iter().any(|(field, (before, _))| left.get(field).unwrap_or(&Value::Null) != before),
        (Some(Change::Asset { after: Some(left), .. }), Change::Asset { before: Some(before), .. }) => !same_fields(left, before),
        _ => false,
    }
}

/// `next` after `changes`: onto the last change of the same thing, if it can go on it, else one more.
fn push(changes: &mut Vec<Change>, next: Change) {
    let key = name_key(next.name());
    let last = |wanted: fn(&Change) -> bool| changes.iter().rposition(|change| wanted(change) && name_key(change.name()) == key);
    let at = match &next {
        Change::Fields { .. } | Change::Asset { .. } => last(|change| matches!(change, Change::Asset { .. } | Change::Fields { .. })),
        Change::Card { .. } => last(|change| matches!(change, Change::Card { .. })),
        Change::Take { .. } => changes.iter().rposition(|change| matches!(change, Change::Take { name, .. } if name_key(name) == key) && change.take() == next.take()),
        Change::Metadata { output, .. } => changes.iter().rposition(|change| matches!(change, Change::Metadata { name, output: o, .. } if name_key(name) == key && o == output) && change.take() == next.take()),
        Change::Renamed { .. } => None,
    };
    let Some(at) = at else {
        let still = matches!(&next, Change::Card { before, after, .. } if before == after)
            || matches!(&next, Change::Take { before, after, .. } if before == after)
            || matches!(&next, Change::Metadata { before, after, .. } if before == after);
        if !still {
            changes.push(next);
        }
        return;
    };
    enum Then {
        Keep,
        Drop,
        Push(Change),
    }
    let then = match (&mut changes[at], next) {
        (Change::Fields { fields: held, draft: was, .. }, Change::Fields { fields, draft, .. }) if *was == draft => {
            for (field, (before, after)) in fields {
                held.entry(field).or_insert((before, Value::Null)).1 = after;
            }
            held.retain(|_, (before, after)| before != after);
            if held.is_empty() { Then::Drop } else { Then::Keep }
        }
        (Change::Asset { before: None, after: Some(added), .. }, Change::Fields { fields, .. }) => {
            fields.into_iter().for_each(|(field, (_, after))| added.set(&field, after));
            Then::Keep
        }
        // Added and gone in one edit: nothing was.
        (Change::Asset { before: None, .. }, Change::Asset { after: None, .. }) => Then::Drop,
        (Change::Card { before, after: held, .. }, Change::Card { after, .. }) => {
            *held = after;
            if before == held { Then::Drop } else { Then::Keep }
        }
        (Change::Take { before, after: held, .. }, Change::Take { after, .. }) => {
            *held = after;
            if before == held { Then::Drop } else { Then::Keep }
        }
        (Change::Metadata { before, after: held, .. }, Change::Metadata { after, .. }) => {
            *held = after;
            if before == held { Then::Drop } else { Then::Keep }
        }
        (_, next) => Then::Push(next),
    };
    match then {
        Then::Keep => {}
        Then::Drop => drop(changes.remove(at)),
        Then::Push(next) => changes.push(next),
    }
}

/// What changed between two writings of the project, box by box.
pub(super) fn diffed(before: &Written, after: &Written) -> Vec<Change> {
    // Each box by its name key, once: a lookup per box of each side made every write of a 5,000-box project take seconds.
    let index = |written: &Written| -> std::collections::HashMap<String, usize> {
        let mut index = std::collections::HashMap::new();
        for (at, held) in written.boxes.iter().enumerate() {
            index.entry(name_key(&held.name)).or_insert(at);
        }
        index
    };
    let (was_at, now_at) = (index(before), index(after));
    let mut keys: Vec<String> = before.boxes.iter().chain(&after.boxes).map(|held| name_key(&held.name)).collect();
    let mut seen = std::collections::HashSet::new();
    keys.retain(|key| seen.insert(key.clone()));
    // A box gone remembers where it was, so a step back puts it there.
    let placed = |written: &Written, at: Option<&usize>| at.map(|&at| Boxed { at: Some(at), ..written.boxes[at].clone() });
    keys.into_iter()
        .filter_map(|key| match (was_at.get(&key).map(|&at| &before.boxes[at]), now_at.get(&key).map(|&at| &after.boxes[at])) {
            (None, Some(now)) => Some(Change::Asset { name: now.name.clone(), before: None, after: placed(after, now_at.get(&key)) }),
            (Some(was), None) => Some(Change::Asset { name: was.name.clone(), before: placed(before, was_at.get(&key)), after: None }),
            (Some(was), Some(now)) if was == now => None,
            // Field deltas use null to mean deletion. Store both boxes when an explicit null
            // (a defaults override) changes, so Undo and Redo can restore it verbatim.
            (Some(was), Some(now)) if was.name != now.name
                || was.fields.iter().any(|(k, v)| v.is_null() && now.get(k) != Some(v))
                || now.fields.iter().any(|(k, v)| v.is_null() && was.get(k) != Some(v))
                => Some(Change::Asset { name: now.name.clone(), before: Some(was.clone()), after: Some(now.clone()) }),
            (Some(was), Some(now)) => {
                let open = super::draft_takes::open_of(now).filter(|open| super::draft_takes::open_of(was) == Some(open)).cloned();
                let (was, now) = (was.map(), now.map());
                let mut fields: Vec<&String> = was.keys().chain(now.keys()).collect();
                fields.sort();
                fields.dedup();
                let field = |held: &Map<String, Value>, field: &str| held.get(field).cloned().unwrap_or(Value::Null);
                let fields: BTreeMap<String, (Value, Value)> = fields.into_iter().map(|name| (name.clone(), (field(&was, name), field(&now, name)))).filter(|(_, (was, now))| was != now).collect();
                (!fields.is_empty()).then(|| Change::Fields { name: now_at.get(&key).map(|&at| after.boxes[at].name.clone()).unwrap_or_default(), fields, draft: open })
            }
            (None, None) => None,
        })
        .collect()
}

/// `names` as a person says them: `a`, `a and b`, `a, b and c`, `a, b and 4 more`.
pub(super) fn listing(names: &[&str]) -> String {
    match names {
        [] => String::new(),
        [one] => (*one).to_owned(),
        [a, b] => format!("{a} and {b}"),
        [a, b, c] => format!("{a}, {b} and {c}"),
        [a, b, rest @ ..] => format!("{a}, {b} and {} more", rest.len()),
    }
}

/// `changes` by `by` in words. A chat's step is all it did for one message, and nothing in it stands for something else.
fn said_of(by: &By, changes: &[Change], lock: Option<&Lock>) -> String {
    let of = |wanted: fn(&Change) -> bool| -> Vec<&str> { changes.iter().filter(|change| wanted(change)).map(Change::name).collect() };
    let added = of(|change| matches!(change, Change::Asset { before: None, .. }));
    let mut changed = of(|change| matches!(change, Change::Fields { .. } | Change::Asset { before: Some(_), after: Some(_), .. }));
    changed.retain(|name| !added.contains(name));
    let done = [("deleted", of(|change| matches!(change, Change::Asset { after: None, .. }))), ("made", added), ("changed", changed)];
    let done: Vec<String> = done.iter().filter(|(_, names)| !names.is_empty()).map(|(did, names)| format!("{did} {}", listing(names))).collect();
    if by.via != CHAT || done.len() < 2 {
        return words(changes, lock);
    }
    let said = done.join(", ");
    said[..1].to_uppercase() + &said[1..]
}

/// A tool as its asset's line says it, by its function: `qwen-image-2/generate_turbo@1.0` is `generate_turbo`.
fn tool_word(tool: &Value) -> String {
    let tool = tool.as_str().unwrap_or_default();
    tool.rsplit(['/', '\\']).next().unwrap_or(tool).split('@').next().unwrap_or(tool).to_owned()
}

/// What `changes` did, in a few words: what matters most of it, as the history says it.
fn words(changes: &[Change], lock: Option<&Lock>) -> String {
    if let Some(Change::Renamed { from, to }) = changes.iter().find(|change| matches!(change, Change::Renamed { .. })) {
        return format!("Renamed {from} to {to}");
    }
    let names = |wanted: fn(&Change) -> bool| -> Vec<&str> { changes.iter().filter(|change| wanted(change)).map(Change::name).collect() };
    let gone = names(|change| matches!(change, Change::Asset { after: None, .. }));
    let added = names(|change| matches!(change, Change::Asset { before: None, .. }));
    let joined = changes.iter().find(|change| matches!(change, Change::Take { before: Took::Absent, after: Took::Listed, .. }));
    if let (false, Some(into)) = (gone.is_empty(), joined) {
        return format!("Merged {} into {}", listing(&gone), into.name());
    }
    if !gone.is_empty() && !added.is_empty() {
        return format!("Replaced {} with {}", listing(&gone), listing(&added));
    }
    if !gone.is_empty() {
        return format!("Deleted {}", listing(&gone));
    }
    let left = changes.iter().find(|change| matches!(change, Change::Take { before: Took::Listed, after: Took::Discarded, .. }));
    if let ([to], Some(Change::Take { name, number, noun, .. })) = (added.as_slice(), left) {
        return format!("Moved {noun} {number} of {name} out as {to}");
    }
    if !added.is_empty() {
        return format!("Added {}", listing(&added));
    }
    let fields: Vec<(&str, &BTreeMap<String, (Value, Value)>)> = changes.iter().filter_map(|change| match change {
        Change::Fields { name, fields, .. } => Some((name.as_str(), fields)),
        _ => None,
    }).collect();
    let drafts: Vec<(&str, &(Value, Value))> = fields.iter().filter_map(|(name, fields)| Some((*name, fields.get(super::format::DRAFTS)?))).collect();
    if let Some((name, (before, after))) = drafts.first() {
        let count = |drafts: &Value| drafts.get("kept").and_then(Value::as_object).map_or(0, Map::len);
        let names: Vec<&str> = drafts.iter().map(|(name, _)| *name).collect();
        if drafts.iter().any(|(_, (before, after))| count(after) > count(before)) {
            return format!("Wrote a draft of {}", listing(&names));
        }
        if before.get("open") != after.get("open") {
            return format!("Opened another draft of {name}");
        }
        return format!("Changed a draft of {name}");
    }
    if let Some((name, (before, after))) = fields.iter().find_map(|(name, fields)| Some((*name, fields.get(super::written::TOOL)?))) {
        return match (before.is_null(), after.is_null()) {
            (true, _) => format!("Put {} on {name}", tool_word(after)),
            (_, true) => format!("Took {} off {name}", tool_word(before)),
            _ => format!("Switched {name} to {}", tool_word(after)),
        };
    }
    if let Some(Change::Metadata { name, number, noun, output, before, after, .. }) = changes.iter().find(|change| matches!(change, Change::Metadata { .. })) {
        if output == super::folder::UPSCALE {
            return format!("Picked {} for {noun} {number} of {name}", if after.is_empty() { "the original" } else { "an upscale" });
        }
        return match (before.contains_key(ORBIT), after.contains_key(ORBIT)) {
            (false, true) => format!("Turned on orbit viewing for {noun} {number} of {name}"),
            (true, false) => format!("Turned off orbit viewing for {noun} {number} of {name}"),
            _ => format!("Set what {noun} {number} of {name} says of itself"),
        };
    }
    if let Some(Change::Take { name, number, noun, before, after, .. }) = changes.iter().find(|change| matches!(change, Change::Take { .. })) {
        let number = super::folder::shown(*number);
        return match (before, after) {
            (_, Took::Discarded) | (_, Took::Absent) => format!("Discarded {noun} {number} of {name}"),
            (Took::Absent, _) => format!("Added {noun} {number} to {name}"),
            _ => format!("Brought back {noun} {number} of {name}"),
        };
    }
    if let Some((name, (_, after))) = fields.iter().find_map(|(name, fields)| Some((*name, fields.get(super::format::STARRED)?))) {
        return format!("{} {name}", if after.as_bool() == Some(true) { "Starred" } else { "Unstarred" });
    }
    if let Some((name, _)) = fields.iter().find(|(_, fields)| fields.contains_key(super::functions::FIELD)) {
        return format!("Changed which functions {name} has");
    }
    if let Some((name, (_, after))) = fields.iter().find_map(|(name, fields)| Some((*name, fields.get("approved")?))) {
        let Some(prefix) = after.as_str() else { return format!("Unapproved {name}") };
        let held = lock.and_then(|lock| lock.asset(name));
        let number = held.and_then(|held| held.versions.iter().find(|version| version.main().is_some_and(|main| main.trim_start_matches("sha256:").starts_with(prefix))));
        let noun = if held.is_some_and(|held| held.kind == "video") { "take" } else { "version" };
        return match number {
            Some(version) => format!("Approved {noun} {} of {name}", version.number),
            None => format!("Approved {name}"),
        };
    }
    if let [(name, only)] = fields.as_slice() && only.keys().all(|key| key == super::format::VIDEO_TIMELINE) {
        return format!("Changed the timeline of {name}");
    }
    if let [(name, only)] = fields.as_slice() && only.keys().all(|key| key == super::format::SCENE) {
        return format!("Changed the Scene {name}");
    }
    if let Some((_, first)) = fields.first() {
        let said: Vec<&str> = first
            .keys()
            .map(|k| match k.as_str() {
                "rewriter" => "prompt enhancer",
                super::format::VIDEO_TIMELINE => "timeline",
                other => other,
            })
            .collect();
        let on: Vec<&str> = fields.iter().map(|(name, _)| *name).collect();
        return format!("Set {} on {}", listing(&said), listing(&on));
    }
    if let Some(changed) = changes.iter().find(|change| matches!(change, Change::Asset { .. })) {
        return format!("Changed {}", changed.name());
    }
    let cards: Vec<(&str, &Option<Card>, &Option<Card>)> = changes.iter().filter_map(|change| match change {
        Change::Card { name, before, after } => Some((name.as_str(), before, after)),
        _ => None,
    }).collect();
    if let [(name, Some(before), Some(after))] = cards.as_slice() {
        if before.collapsed != after.collapsed {
            return if after.collapsed { format!("Collapsed {name}") } else { format!("Expanded {name}") };
        }
    }
    let resized = cards.iter().all(|(_, before, after)| matches!((before, after), (Some(before), Some(after)) if before.x == after.x && before.y == after.y));
    let boxes: Vec<&str> = cards.iter().map(|(name, ..)| *name).collect();
    match (resized, boxes.len()) {
        (true, _) => format!("Resized {}", listing(&boxes)),
        (_, 0..=3) => format!("Moved {}", listing(&boxes)),
        (_, n) => format!("Moved {n} boxes"),
    }
}

// Writes, as they're made

tokio::task_local! {
    /// Who a request that edits the project is, and what its client calls the edit.
    static EDITING: RefCell<Editing>;
}

/// Who asked one request's edit, and what its client calls it.
#[derive(Clone, Default)]
struct Editing {
    by: By,
    edits: Vec<String>,
    /// Optional explicit human-readable Undo label (used by `edit_video_timeline`'s `summary`).
    words: Option<String>,
    /// The page arranging its own boxes: nothing to undo.
    quiet: bool,
}

/// `edit` done as chat `name`'s, not a request's: its entry says so, and `tag` names it.
pub(super) async fn as_chat<R>(name: &str, tag: String, edit: impl Future<Output = R>) -> R {
    let by = By { via: CHAT.to_owned(), client: Some(name.to_owned()) };
    EDITING.scope(RefCell::new(Editing { by, edits: vec![tag], words: None, quiet: false }), edit).await
}

/// Test helper wrapping manual UI/page edits in `EDITING` so history entries are recorded.
#[cfg(test)]
pub(super) async fn as_page<R>(edit: impl Future<Output = R>) -> R {
    let by = By { via: "page".to_owned(), client: Some("test-tab".to_owned()) };
    EDITING.scope(RefCell::new(Editing { by, edits: vec![], words: None, quiet: false }), edit).await
}

/// `edit` done by node-scoped Director Chat for `box_name`, using `summary` as its Undo label (`cl-1846`).
pub(super) async fn as_director<R>(
    box_name: &str,
    tags: Vec<String>,
    summary: Option<String>,
    edit: impl Future<Output = R>,
) -> R {
    let by = By { via: CHAT.to_owned(), client: Some(box_name.to_owned()) };
    let words = summary.and_then(|s| normalize_director_words(&s));
    EDITING.scope(RefCell::new(Editing { by, edits: tags, words, quiet: false }), edit).await
}

/// Update the active `as_director` scope's Undo label after computing an edit inside `folder.edit`.
pub(super) fn set_director_words(summary: &str) {
    let words = normalize_director_words(summary);
    let _ = EDITING.try_with(|editing| editing.borrow_mut().words = words);
}

fn normalize_director_words(summary: &str) -> Option<String> {
    let joined = summary.split_whitespace().collect::<Vec<_>>().join(" ");
    let clipped: String = joined.chars().take(120).collect();
    (!clipped.is_empty()).then_some(clipped)
}

/// Rows this request's write set: each as it was and is now.
pub(super) fn cards(folder: &Folder, rows: Vec<(String, Option<Card>, Option<Card>)>) {
    for (name, before, after) in rows.into_iter().filter(|(_, before, after)| before != after) {
        folder.made(|| Made::Change(Change::Card { name, before, after }));
    }
}

/// `work` of Cozy's own, whoever's request it's done in: no edit, so no step of Undo.
pub(super) fn unnoted<R>(work: impl FnOnce() -> R) -> R {
    EDITING.sync_scope(RefCell::new(Editing { quiet: true, ..Editing::default() }), work)
}

/// This request only arranges the page's own boxes.
pub(super) fn quiet() {
    let _ = EDITING.try_with(|editing| editing.borrow_mut().quiet = true);
}

/// What version `number` of `name` says of its file `output` went from `before` to `after`.
pub(super) fn metadata(folder: &Folder, name: &str, number: u32, noun: &str, output: &str, before: Map<String, Value>, after: Map<String, Value>) {
    folder.made(|| Made::Change(Change::Metadata { name: name.to_owned(), id: id_of(folder, name, number), number, noun: noun.to_owned(), output: output.to_owned(), before, after }));
}

/// Upscale `id` of `name`, `nth` of its size, went from `before` to `after`.
pub(super) fn upscale(folder: &Folder, name: &str, id: &str, size: &str, nth: u32, before: Took, after: Took) {
    let noun = format!("{size} upscale").trim().to_owned();
    folder.made(|| Made::Change(Change::Take { name: name.to_owned(), id: id.to_owned(), number: nth, noun, before, after }));
}

/// Take `number` of `name` went from `before` to `after`.
pub(super) fn take(folder: &Folder, name: &str, number: u32, noun: &str, before: Took, after: Took) {
    folder.made(|| Made::Change(Change::Take { name: name.to_owned(), id: id_of(folder, name, number), number, noun: noun.to_owned(), before, after }));
}

fn id_of(folder: &Folder, name: &str, number: u32) -> String {
    folder.reading_lock(|lock| lock.asset(name)?.on_record().find(|version| version.number == number).map(|version| version.id.clone())).ok().flatten().unwrap_or_default()
}

/// `from` is called `to` now: a rename back undoes it, whatever else its writes changed.
pub(super) fn renamed(folder: &Folder, from: &str, to: &str) {
    folder.made(|| Made::Change(Change::Renamed { from: from.to_owned(), to: to.to_owned() }));
}

/// Who a request says it is: `Cozy-Client: page <tab>`, `cli`, else another client of the API.
pub(super) fn by_of(headers: &HeaderMap) -> By {
    let said = headers.get("cozy-client").and_then(|value| value.to_str().ok()).unwrap_or_default().trim();
    let (via, client) = said.split_once(' ').map_or((said, ""), |(via, client)| (via, client.trim()));
    let via = if matches!(via, "page" | "cli") { via } else { "api" };
    By { via: via.to_owned(), client: (!client.is_empty()).then(|| client.chars().take(64).collect()) }
}

/// Who this request is, for what records the client that wrote a row.
pub(super) fn by_now() -> String {
    EDITING.try_with(|editing| {
        let by = &editing.borrow().by;
        by.client.as_ref().map_or_else(|| by.via.clone(), |client| format!("{} {client}", by.via))
    }).unwrap_or_default()
}

/// Whether a request to this path is an edit of a project that its history keeps.
fn kept(method: &Method, path: &str) -> bool {
    let parts: Vec<&str> = path.trim_matches('/').split('/').collect();
    let ["v1", "projects", _, rest @ ..] = parts.as_slice() else { return false };
    match (method.as_str(), rest) {
        ("POST", ["imports" | "assets" | "copies" | "approve" | "unpin" | "rename" | "apply"]) => true,
        ("POST", ["assets", _, "versions" | "caption" | "crop"]) => true,
        ("POST", ["functions", _]) => true,
        ("PATCH" | "DELETE", ["assets", _]) => true,
        ("PATCH" | "DELETE", ["assets", _, "versions", _]) | ("PATCH", ["assets", _, "drafts", _]) => true,
        ("DELETE", ["assets", _, "films", _]) => true,
        ("POST" | "DELETE", ["assets", _, "upscales", _]) | ("POST", ["assets", _, "versions", _, "upscale"]) => true,
        ("PATCH", ["canvas"]) => true,
        ("POST", ["deleted", _]) => true,
        _ => false,
    }
}

/// Around every project route: who an edit's request is, for the entry its act writes. Every request says who it is, for the canvas rows it writes.
pub(super) async fn record(request: Request, next: Next) -> Response {
    let headers = request.headers();
    let said = |said: &str| said.split(',').map(|edit| edit.trim().chars().take(64).collect::<String>()).filter(|edit| !edit.is_empty()).collect::<Vec<_>>();
    let edits = kept(request.method(), request.uri().path()).then(|| headers.get("cozy-edit").and_then(|value| value.to_str().ok()).map(said).unwrap_or_default());
    let quiet = edits.is_none();
    let editing = Editing { by: by_of(headers), edits: edits.unwrap_or_default(), words: None, quiet };
    EDITING.scope(RefCell::new(editing), next.run(request)).await
}

/// What the entry of an act that made `made` will be, its rows in `extra`: none when no edit's request is making it.
pub(super) fn composed(folder: &Folder, made: Vec<Made>, written: &Written, extra: &mut db::Extra) -> Option<Vec<Entry>> {
    let editing = EDITING.try_with(|editing| editing.borrow().clone()).ok()?;
    if editing.quiet || made.is_empty() {
        return None;
    }
    let mut changes = vec![];
    for made in made {
        match made {
            Made::Written(before, after) => diffed(&before, &after).into_iter().for_each(|change| push(&mut changes, change)),
            Made::Change(change) => push(&mut changes, change),
        }
    }
    // A rename's writes are all its own: a rename back is what undoes them.
    if let Some(rename) = changes.iter().find(|change| matches!(change, Change::Renamed { .. })).cloned() {
        changes = vec![rename];
    }
    if changes.is_empty() {
        return None;
    }
    // Only an approval's words need the lock: which version that file is.
    let approves = changes.iter().any(|change| matches!(change, Change::Fields { fields, .. } if fields.contains_key("approved")));
    let lock = approves.then(|| folder.lock().ok()).flatten();
    let book = book(folder);
    let mut entries = Vec::clone(&book.entries());
    let (rows, gone) = add(&mut entries, editing.by, editing.edits, editing.words, changes, written, lock.as_ref());
    extra.ops.extend(rows);
    extra.ops_gone.extend(gone);
    Some(entries)
}

/// What `composed` planned, now its act has committed: what the history holds, told to every stream.
pub(super) fn committed(folder: &Folder, entries: Option<Vec<Entry>>) {
    let Some(entries) = entries else { return };
    let book = book(folder);
    if entries.last().is_some_and(|entry| entry.scope == SCOPE_CANVAS) {
        book.refused.lock().expect("refused lock").clear();
    }
    book.change(|held| *held = entries);
    tell(folder);
}

/// Whether the latest history entry tagged with `edit_tag` is currently undone and has not
/// been superseded by any newer standing edit (so an active Undo stays respected while Redo
/// remains available, without permanently disabling future project-open migrations).
pub(super) fn has_active_undone_tag(folder: &Folder, edit_tag: &str) -> bool {
    let entries = book(folder).entries();
    let Some(latest) = entries
        .iter()
        .rev()
        .find(|entry| entry.edits.iter().any(|tag| tag == edit_tag))
    else {
        return false;
    };
    let Some(undone) = &latest.undone else {
        return false;
    };
    !after(&entries, &latest.uid)
        .iter()
        .any(|other| other.undone.is_none() && other.at_ms >= undone.at_ms)
}

/// Prepares a single undoable history entry for a system-initiated edit (such as a one-shot
/// project-open migration) inside an active `Folder::act` transaction, which lists it as it commits.
pub(super) fn prepare_system_entry(
    folder: &Folder,
    words: String,
    edit_tag: &str,
    before: &Written,
    after: &Written,
) -> Result<(), Error> {
    let changes = diffed(before, after);
    if changes.is_empty() {
        return Ok(());
    }
    let book = book(folder);
    let mut entries = Vec::clone(&book.entries());
    let number = entries.last().map_or(0, |entry| entry.number) + 1;
    let scope = scope_of(&changes, after);
    let entry = Entry {
        uid: super::new_key(),
        number,
        at_ms: now_ms(),
        by: By { via: "api".to_owned(), client: Some("cozy-migration".to_owned()) },
        words,
        edits: vec![edit_tag.to_owned()],
        changes,
        undone: None,
        scope,
    };
    let row = entry.row();
    entries.push(entry);
    let gone = trim_kept(&mut entries);
    folder.write_ops(vec![row], gone)?;
    folder.in_history(move |folder| committed(folder, Some(entries)));
    Ok(())
}

/// Every stream that holds the project is told what Undo and Redo would take now.
pub(super) fn tell(folder: &Folder) {
    let Ok(now) = Now::of(folder, book(folder).entries()) else { return };
    let said = |entry: Option<&Entry>| entry.map(|entry| Box::new(entry.listed()));
    crate::events::history(&project_id(&folder.dir), said(now.undo_head(None)), said(now.redo_head(None)));
}

// The routes

#[derive(Deserialize)]
pub(super) struct Listing {
    limit: Option<usize>,
    scope: Option<String>,
}

/// `GET /v1/projects/{id}/history`.
pub(super) async fn list(State(api): State<Arc<Api>>, Path(id): Path<String>, Query(asked): Query<Listing>) -> Result<Json<History>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let now = Now::of(&project.folder, book(&project.folder).entries()).map_err(Refusal)?;
    let scope = asked.scope.as_deref().filter(|s| !s.is_empty());
    let limit = asked.limit.unwrap_or(LISTED).clamp(1, KEPT_PER_SCOPE);
    let entries = now
        .entries
        .iter()
        .rev()
        .filter(|entry| scope.is_none_or(|s| entry.scope == s))
        .take(limit)
        .map(Entry::listed)
        .collect();
    Ok(Json(History { entries, ..now.told(scope) }))
}

#[derive(Clone, Copy, PartialEq)]
enum Way {
    Back,
    Forth,
}

impl Way {
    fn verb(self) -> &'static str {
        match self {
            Way::Back => "undo",
            Way::Forth => "redo",
        }
    }

    /// What a step should find there of a change, and what it leaves.
    fn ends<T>(self, before: T, after: T) -> (T, T) {
        if self == Way::Back { (after, before) } else { (before, after) }
    }
}

/// `POST /v1/projects/{id}/history/undo`.
pub(super) async fn undo(state: State<Arc<Api>>, id: Path<String>, headers: HeaderMap, body: Result<Bytes, BytesRejection>) -> Result<Json<HistoryStepped>, Refusal> {
    step(state, id, headers, body, Way::Back).await
}

/// `POST /v1/projects/{id}/history/redo`.
pub(super) async fn redo(state: State<Arc<Api>>, id: Path<String>, headers: HeaderMap, body: Result<Bytes, BytesRejection>) -> Result<Json<HistoryStepped>, Refusal> {
    step(state, id, headers, body, Way::Forth).await
}

async fn step(State(api): State<Arc<Api>>, Path(id): Path<String>, headers: HeaderMap, body: Result<Bytes, BytesRejection>, way: Way) -> Result<Json<HistoryStepped>, Refusal> {
    let body = body?;
    let asked: HistoryStep = if body.iter().all(u8::is_ascii_whitespace) { HistoryStep::default() } else { parse(&body)? };
    let project = api.projects.get(&api, &id)?;
    Ok(Json(stepping(&api, &project, &asked, by_of(&headers), way, &|_| Ok(())).await?))
}

/// The newest of `edits`, a chat's messages by what names their edits, that still stands, and what it did in words.
pub(super) fn standing(folder: &Folder, edits: &[String]) -> Option<(String, String)> {
    let entries = book(folder).entries();
    edits.iter().find_map(|edit| {
        let entry = entries.iter().rev().find(|entry| entry.undone.is_none() && entry.edits.contains(edit))?;
        Some((edit.clone(), entry.words.clone()))
    })
}

/// All that chat `name` did for the message whose edits `edit` names, taken back as Undo takes it back. `with` is told of it in the same transaction.
pub(super) async fn taken_back(api: &Arc<Api>, project: &Arc<Project>, name: &str, edit: &str, with: &(dyn Fn(&HistoryStepped) -> Result<(), Error> + Send + Sync)) -> Result<HistoryStepped, Error> {
    let asked = HistoryStep { edit: Some(edit.to_owned()), ..HistoryStep::default() };
    let by = By { via: CHAT.to_owned(), client: Some(name.to_owned()) };
    stepping(api, project, &asked, by, Way::Back, with).await.map_err(|Refusal(why)| why)
}

async fn stepping(api: &Arc<Api>, project: &Arc<Project>, asked: &HistoryStep, by: By, way: Way, with: &(dyn Fn(&HistoryStepped) -> Result<(), Error> + Send + Sync)) -> Result<HistoryStepped, Refusal> {
    let book = book(&project.folder);
    let _one = book.stepping.lock().await;
    let (answer, films) = stepped(api, project, &book, asked, by, way, with).await?;
    if !films.is_empty() {
        super::settle(api, project, &films.iter().map(String::as_str).collect::<Vec<_>>()).await;
    }
    Ok(answer)
}

/// The step itself, and the boxes whose approval or takes it changed: which film of an Edit stands depends on nothing else.
async fn stepped(api: &Arc<Api>, project: &Arc<Project>, book: &Book, asked: &HistoryStep, by: By, way: Way, with: &(dyn Fn(&HistoryStepped) -> Result<(), Error> + Send + Sync)) -> Result<(HistoryStepped, Vec<String>), Refusal> {
    let id = project.id.clone();
    let scope = asked.scope.as_deref().filter(|s| !s.is_empty());
    let already = |now: &Now| {
        let History { undo, redo, .. } = now.told(scope);
        HistoryStepped { entries: vec![], already: true, lost: vec![], undo, redo }
    };
    let named = asked.entry.is_some() || asked.edit.is_some();
    // `walking` before any transaction, as every writer takes them: a rename put back follows a walk going. The gate, then `walking`,
    // then the writer: its read first, so its writes are granted beside it and never queue holding `walking`.
    let _read = super::vault::read_gate(&project.root).await.map_err(Refusal)?;
    let walking = project.walking.lock().expect("walking lock");
    let follows = *walking;
    // One transaction: all of it put back, and marked so, or none of it.
    let stepped = project.folder.act(|| {
        // Chosen here, where nobody else writes: an edit shows in the project just before it's in the history.
        let now = Now::of(&project.folder, book.entries())?;
        let Some(mut entry) = chosen(&now, asked, way)? else { return Ok((vec![], vec![], already(&now))) };
        now.as_documented(&mut entry, way)?;
        let entry = &entry;
        if way == Way::Back
            && scope == Some(SCOPE_CANVAS)
            && let Some(reason) = now.creation_protected(entry)
        {
            book.refused.lock().expect("refused lock").insert(entry.uid.clone());
            return Err(Error::new(Kind::Conflict, "history_conflict", reason).next("cozy open"));
        }
        let projected = now.resolved_for_node_scope(entry);
        let expected_changes = projected.as_ref().map(|e| &e.changes).unwrap_or(&entry.changes);
        let (left, rest, passed, meant) = now.parted(entry, way);
        // One that is named goes back whole, or is refused with the reason: only the one whose turn it is (in its requested scope,
        // or project-wide when unscoped) goes back in part, and a chat's, where a person can't name less.
        let early = way == Way::Back && !entry.is_chats() && left.changes != meant && now.undo_head(scope).is_none_or(|head| head.uid != entry.uid);
        if named && (left.changes.is_empty() || early) {
            return Err(conflict(entry, passed.first().map_or("it changed since", String::as_str), way, !left.changes.is_empty()));
        }
        if left.changes.is_empty() {
            return Ok((vec![], vec![], HistoryStepped { lost: passed, ..already(&now) }));
        }
        // A step that only changed or emptied a text that stands against another's: that one is still told of.
        for change in &left.changes {
            let Change::Fields { name, fields, .. } = change else { continue };
            let id = now.written.find(name).map(|at| &now.written.boxes[at].id);
            for lost in now.lost.iter().filter(|lost| Some(&lost.id) == id) {
                let Some((before, after)) = fields.get(&lost.field) else { continue };
                if let (Value::String(found), Value::String(is)) = way.ends(before, after)
                    && *found == lost.stands && *is != lost.text && (found.is_empty() || is.is_empty() || !super::edits::anew(found, is))
                {
                    project.folder.keep_beside(super::crdt::Lost { stands: is.clone(), ..lost.clone() })?;
                }
            }
        }
        let places = project.folder.canvas()?;
        let bare = taken(api, project, &id, &left, way, follows).map_err(|Refusal(why)| why)?;
        let moved_names = left.listed().names;
        let films: Vec<String> = left.changes.iter().filter(|change| match change {
            Change::Fields { fields, .. } => fields.contains_key("approved"),
            other => matches!(other, Change::Take { .. }),
        }).map(|change| change.name().to_owned()).collect();
        // What it passed over isn't the entry's any more, so a step the other way doesn't look for it. A chat's still stands, as an entry
        // of its own: it can go back once what came after it did. When the whole projected entry applied cleanly, keep the original
        // un-projected `entry` so cross-box mentions aren't permanently rewritten if a later rename is undone.
        let mut marked = if left.changes == *expected_changes && rest.is_empty() { entry.clone() } else { left };
        let mut stands = None;
        let mut except: Vec<String> = vec![];
        if entry.is_chats() && !rest.is_empty() {
            let written = project.folder.written()?;
            for name in rest.iter().filter_map(|change| now.called(&written, entry, change.name())) {
                if !except.iter().any(|held| held == name) {
                    except.push(name.to_owned());
                }
            }
            let rest_scope = scope_of(&rest, &written);
            stands = Some(Entry { uid: super::new_key(), words: said_of(&entry.by, &rest, None), edits: vec![], changes: rest, undone: entry.undone.clone(), scope: rest_scope, ..entry.clone() });
        }
        let is_director = marked.edits.iter().any(|tag| tag.starts_with("director_chat:"));
        if entry.is_chats() && way == Way::Forth && (!is_director || stands.is_some()) {
            marked.words = said_of(&marked.by, &marked.changes, None);
        }
        // Where a box stood is where the step the other way puts it back: an edit passed over (`Book::refused`) can have moved it since.
        for change in &mut marked.changes {
            if let Change::Card { name, before, after } = change
                && let (Some(found), Some(row)) = (way.ends(before, after).0, places.get(&name_key(name)))
            {
                *found = row.card.clone();
            }
        }
        // A box back without its files is what the entry holds from now: a step the other way finds it as it is.
        for held in &bare {
            marked.holds(way, &held.back);
        }
        marked.undone = (way == Way::Back).then(|| Undone { at_ms: now_ms(), by: by.clone(), except });
        project.folder.write_ops(stands.iter().chain([&marked]).map(Entry::row).collect(), vec![])?;
        let mut entries = Vec::clone(&now.entries);
        put_in(&mut entries, stands.as_ref(), &marked);
        let History { undo, redo, .. } = Now::of(&project.folder, Arc::new(entries))?.told(scope);
        let lost = bare.into_iter().map(|held| held.said).chain(passed).collect();
        let answer = HistoryStepped { entries: vec![marked.listed()], already: false, lost, undo, redo };
        // Its answer is kept with it, in its transaction (cl-885).
        super::keyed::answering(StatusCode::OK, &answer);
        with(&answer)?;
        project.folder.in_history(move |folder| {
            self::book(folder).change(|entries| put_in(entries, stands.as_ref(), &marked));
            tell(folder);
        });
        Ok((moved_names, films, answer))
    });
    let (moved_names, films, answer) = stepped.map_err(Refusal)?;
    drop(walking);
    for name in &moved_names {
        project.walker.lock().expect("walker lock").moved(name);
    }
    project.asked.notify_one();
    Ok((answer, films))
}

/// The take that `deletion` names back on its box, with what else went as it was discarded (its approval, its place in a character's look) and is
/// still as that left it. An edit of its own: the entry that discarded it stands.
pub(super) fn bring_take_back(api: &Arc<Api>, project: &Arc<Project>, deletion: &str) -> Result<(), Error> {
    let gone = || Error::new(Kind::Conflict, "deleted_changed", "That take can't come back: its box changed since.");
    let now = Now::of(&project.folder, book(&project.folder).entries())?;
    let named = now.entries.iter().find_map(|entry| Some((entry, entry.changes.iter().find(|change| self::deletion(entry, change).is_some_and(|held| held.id == deletion))?)));
    let Some((entry, change @ Change::Take { name, noun, .. })) = named else { return Err(gone()) };
    // Of several discarded at once nothing says which field went with which.
    let alone = entry.changes.iter().filter(|change| matches!(change, Change::Take { .. })).count() == 1;
    let with = entry.changes.iter().filter(|other| alone && matches!(other, Change::Fields { name: of, .. } if name_key(of) == name_key(name)));
    let (left, ..) = now.parted(&Entry { changes: with.chain([change]).cloned().collect(), ..entry.clone() }, Way::Back);
    let Some((number, name)) = left.changes.iter().find_map(|change| match change {
        Change::Take { name, id, number, .. } => project.folder.reading_lock(|lock| took(lock, name, id, *number).1).ok().map(|number| (number, name.clone())),
        _ => None,
    }) else { return Err(gone()) };
    taken(api, project, &project.id, &left, Way::Back, false).map_err(|Refusal(why)| why)?;
    take(&project.folder, &name, number, noun, Took::Discarded, Took::Listed);
    Ok(())
}

/// `marked` in place of the entry it was, and what `stands` of that before it.
fn put_in(entries: &mut Vec<Entry>, stands: Option<&Entry>, marked: &Entry) {
    let Some(at) = entries.iter().position(|held| held.uid == marked.uid) else { return };
    entries[at] = marked.clone();
    entries.splice(at..at, stands.cloned());
}

/// The entry a step takes; `None` when the one it names is so already.
fn chosen(now: &Now, asked: &HistoryStep, way: Way) -> Result<Option<Entry>, Error> {
    let entries = &now.entries;
    let stands = |entry: &Entry| entry.undone.is_none() == (way == Way::Back);
    let unknown = |what: String| Error::new(Kind::NotFound, "history_unknown", format!("This project's history has no {what}. It keeps only the last {KEPT_PER_SCOPE} edits per scope.")).next("cozy open");
    let one = |entry: Option<&Entry>, what: String| match entry {
        None => Err(unknown(what)),
        Some(entry) if stands(entry) => Ok(Some(entry.clone())),
        Some(_) => Ok(None),
    };
    if let Some(id) = &asked.entry {
        return one(entries.iter().find(|entry| entry.uid == *id), format!("entry {id}"));
    }
    if let Some(edit) = &asked.edit {
        return one(entries.iter().rev().find(|entry| entry.edits.contains(edit)), format!("edit {edit}"));
    }
    let scope = asked.scope.as_deref().filter(|s| !s.is_empty());
    let head = match way {
        Way::Back => now.undo_head(scope),
        Way::Forth => now.redo_head(scope),
    };
    match head {
        Some(entry) => Ok(Some(entry.clone())),
        None => Err(Error::new(Kind::Conflict, "history_empty", format!("There's nothing to {}.", way.verb())).next("cozy open")),
    }
}

/// `entry` taken back or done again, each of its changes in turn, inside the act its step is. A box it brings back whose files the purge
/// removed comes back without them (cl-919): its fields, words and place, and none of its takes. Those boxes.
fn taken(api: &Arc<Api>, project: &Arc<Project>, id: &str, entry: &Entry, way: Way, follows: bool) -> Result<Vec<Bare>, Refusal> {
    let bare = purged_boxes(&project.folder, entry, way).map_err(Refusal)?;
    let order: Vec<&Change> = match way {
        Way::Back => entry.changes.iter().rev().collect(),
        Way::Forth => entry.changes.iter().collect(),
    };
    for change in order {
        let of = bare.iter().find(|held| name_key(&held.back.name) == name_key(change.name()));
        match (change, of) {
            (Change::Take { .. } | Change::Metadata { .. }, Some(_)) => {}
            (Change::Asset { before, after, .. }, Some(held)) if way.ends(before, after).0.is_none() => {
                super::assets::put_back_box(project, id, held.back.clone(), None)?;
            }
            _ => put(api, project, id, change, way, follows)?,
        }
    }
    Ok(bare)
}

/// A box a step brings back without its files, as it comes back, and what the step says of it.
struct Bare {
    back: Boxed,
    said: String,
}

/// Each box `entry` brings back going `way` whose files the purge removed: its fields less what named them (`approved`, a version picked).
fn purged_boxes(folder: &Folder, entry: &Entry, way: Way) -> Result<Vec<Bare>, Error> {
    let backs: Vec<&Boxed> = (entry.changes.iter())
        .filter_map(|change| match change {
            Change::Asset { before, after, .. } => match way.ends(before, after) {
                (None, back) => back.as_ref(),
                _ => None,
            },
            _ => None,
        })
        .collect();
    if backs.is_empty() {
        return Ok(vec![]);
    }
    let purged: Vec<&Boxed> = folder.reading_lock(|lock| backs.into_iter().filter(|back| lapsed(folder, lock, back)).collect())?;
    let window = super::purge::window_said();
    Ok(purged
        .into_iter()
        .map(|back| {
            let mut back = back.clone();
            back.set("approved", Value::Null);
            back.set(super::format::SELECTED_VERSION, Value::Null);
            let said = format!("{}'s files were removed (deleted more than {window} ago), so it came back without them", back.name);
            Bare { back, said }
        })
        .collect())
}

fn conflict(entry: &Entry, what: &str, way: Way, in_part: bool) -> Error {
    let verb = way.verb();
    let what = what.trim_end_matches('.');
    let error = Error::new(Kind::Conflict, "history_conflict", format!("Can't {verb} \"{}\": {what}.", entry.words)).next("cozy open");
    if in_part { error.remedy(format!("Undo the edits after it first, then {verb} this one again.")) } else { error }
}

/// What a change going `way` leaves.
fn wanted<T>(way: Way, before: T, after: T) -> T {
    if way == Way::Back { before } else { after }
}

/// Whether box `back`, deleted, lost its files: what it held was set aside longer ago than the undo window, or its own file has left the project.
fn lapsed(folder: &Folder, lock: &Lock, back: &Boxed) -> bool {
    let now = now_ms();
    // Not by what its row holds: one that never got a file only knows the numbers it gave.
    if lock.deleted_box(&back.name, &back.id).is_some_and(|held| held.lapsed(now)) {
        return true;
    }
    if super::media_refs::of_box(back).iter().any(|digest| lock.files.get(digest).is_none_or(|file| folder.missing(file))) {
        return true;
    }
    let Some(approved) = back.get("approved").filter(|approved| !approved.is_null()) else { return false };
    super::format::approved_file(Some(approved), lock).is_none_or(|sha256| lock.files.get(&sha256).is_none_or(|file| folder.missing(file)))
}

fn same_fields(a: &Boxed, b: &Boxed) -> bool {
    let said = |held: &Boxed| {
        let mut fields = held.map();
        fields.remove(super::format::DRAFTS);
        super::format::canonical(&Value::Object(fields))
    };
    (a.name == b.name && a.fields == b.fields) || said(a) == said(b)
}

/// What take `id` of `name` is, and the number it has now: `number` where it has no id.
fn took(lock: &Lock, name: &str, id: &str, number: u32) -> (Took, u32) {
    let at = |versions: &[super::folder::Version]| versions.iter().find(|version| if id.is_empty() { version.number == number } else { version.id == id }).map(|version| version.number);
    let Some(held) = lock.asset(name) else { return (Took::Absent, number) };
    match (at(&held.versions).or_else(|| at(&held.films)), at(&held.discarded)) {
        (Some(now), _) => (Took::Listed, now),
        (_, Some(now)) => (Took::Discarded, now),
        _ => (Took::Absent, number),
    }
}

/// `change` made `way`: the same writes the route that made it makes.
fn put(api: &Arc<Api>, project: &Arc<Project>, id: &str, change: &Change, way: Way, follows: bool) -> Result<(), Refusal> {
    let folder = &project.folder;
    match change {
        Change::Asset { name, before, after } => {
            let there = folder.written().map_err(Refusal)?.get(name).is_some();
            match (wanted(way, before, after), there) {
                (None, _) => super::assets::deleted(api, project, id, name).map(drop),
                (Some(held), false) => super::assets::put_back_box(project, id, held.clone(), None).map(drop),
                (Some(held), true) => folder.edit(|written| written.replaced(name, held)).map_err(Refusal),
            }
        }
        Change::Fields { name, fields, .. } => {
            let set: Map<String, Value> = fields.iter().map(|(field, (before, after))| (field.clone(), wanted(way, before, after).clone())).collect();
            folder.edit(|written| written.restore_fields(name, &set)).map_err(Refusal)
        }
        // Before its asset is back, as a put back writes it: a page that reads the name has somewhere to put it.
        Change::Card { name, before, after } => canvas::set(folder, id, BTreeMap::from([(name.clone(), wanted(way, before, after).clone())])).map(drop).map_err(Refusal),
        Change::Take { name, id, number, before, after, .. } => {
            let wanted = *wanted(way, before, after);
            folder
                .update_lock(|lock| {
                    let number = took(lock, name, id, *number).1;
                    match wanted {
                        Took::Listed => lock.asset_mut(name, "").undiscard(number),
                        Took::Absent | Took::Discarded => lock.asset_mut(name, "").discard(number),
                    }
                })
                .map_err(Refusal)
        }
        Change::Metadata { name, id, number, output, before, after, .. } => {
            let wanted = wanted(way, before, after).clone();
            folder.update_lock(|lock| {
                let number = took(lock, name, id, *number).1;
                super::assets::set_metadata(lock, name, number, output, wanted)
            }).map_err(Refusal)
        }
        Change::Renamed { from, to } => {
            let (from, to) = if way == Way::Back { (to, from) } else { (from, to) };
            super::renamed_under(project, id, Rename { from: from.clone(), to: to.clone() }, follows).map(drop)
        }
    }
}

#[cfg(test)]
#[path = "history_scope_tests.rs"]
mod scope_tests;
