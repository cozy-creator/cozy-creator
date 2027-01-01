//! What a project says, as `project.db` holds it (cl-803): its head sections and its boxes in order, each box its fields in order. The
//! reader (`format::Doc`) reads it; a render reads the snapshot it was asked with (`snapshot`). Every edit sets values, so a write
//! changes only the fields it names.
use std::borrow::Cow;

use api::error::{Error, Kind};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

use super::{
    folder::prefix_of,
    format::{ASSET_TYPE, DRAFTS, VIDEO_TIMELINE, ENHANCED, NODE_KIND, REWRITER, SCENE, SELECTED_VERSION, SELECTED_VERSION_ID, STARRED, TEXT, canonical, end_trimmed, read_as},
    graph::{mention, mention_moved, name_key},
};

/// Where an asset's tool lands.
pub(super) const TOOL: &str = "tool";
const SECTION: &str = "assets";
/// What a box holds whatever its tool: the platform's words.
const BOX: [&str; 16] = ["tool", "approved", "description", "models", "lora", "text", NODE_KIND, ASSET_TYPE, VIDEO_TIMELINE, SCENE, SELECTED_VERSION, SELECTED_VERSION_ID, STARRED, ENHANCED, REWRITER, DRAFTS];

/// A project's boxes and what else it says, in order.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Written {
    /// Each section but `assets`: `version`, `defaults`.
    pub head: Vec<(String, Value)>,
    pub boxes: Vec<Boxed>,
}

/// One box: its name as written, and its fields in the order they were written.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct Boxed {
    /// Stable logical identity; names and positions can change. Absent until the project's document stores it.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    pub name: String,
    pub fields: Vec<(String, Value)>,
    /// Where it was in the list, for one taken out: a put back goes there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<usize>,
}

fn unknown(name: &str) -> Error {
    Error::new(Kind::NotFound, "asset_unknown", format!("There's no box called {name} in this project.")).next("cozy status")
}

impl PartialEq for Boxed {
    fn eq(&self, other: &Self) -> bool {
        // History from before stable IDs still compares the actual edit, not its storage bookkeeping.
        self.name == other.name && self.fields == other.fields && self.at == other.at
    }
}

impl Boxed {
    pub(crate) fn get(&self, field: &str) -> Option<&Value> {
        self.fields.iter().find(|(held, _)| held == field).map(|(_, value)| value)
    }

    /// `field` set to `value`, where it was or at the end; a null takes it off.
    pub(crate) fn set(&mut self, field: &str, value: Value) {
        let at = self.fields.iter().position(|(held, _)| held == field);
        let value = if field == "character" { super::character::listed(value) } else { value };
        match (at, value) {
            (Some(at), Value::Null) => drop(self.fields.remove(at)),
            (Some(at), value) => self.fields[at].1 = value,
            (None, Value::Null) => {}
            (None, value) => self.fields.push((field.to_owned(), value)),
        }
    }

    /// Its fields as a map, for what reads them.
    pub(crate) fn map(&self) -> Map<String, Value> {
        self.fields.iter().cloned().collect()
    }

    /// Its ETag: the digest of it, by value, so an edit of another moves nothing. Its drafts say when they change themselves (`Drafts::rev`).
    pub(crate) fn etag(&self) -> String {
        let mut fields = self.map();
        fields.remove(DRAFTS);
        let said = json!({"name": self.name, "fields": canonical(&Value::Object(fields))});
        format!("\"{}\"", hex::encode(Sha256::digest(said.to_string())))
    }
}

impl Written {
    pub(crate) fn find(&self, name: &str) -> Option<usize> {
        let key = name_key(name);
        self.boxes.iter().position(|held| name_key(&held.name) == key)
    }

    pub(crate) fn get(&self, name: &str) -> Option<&Boxed> {
        self.find(name).map(|at| &self.boxes[at])
    }

    /// Whether the box of `id` is called `name` in this, as the project's reader reads names.
    pub(crate) fn calls(&self, id: &str, name: &str) -> bool {
        self.boxes.iter().any(|held| held.id == id && name_key(&read_as(&held.name)) == name_key(&read_as(name)))
    }

    /// What the box of `id` is called now, if it's in this.
    pub(crate) fn name_of(&self, id: &str) -> Option<&str> {
        self.boxes.iter().find(|held| held.id == id).map(|held| held.name.as_str())
    }

    pub(super) fn get_mut(&mut self, name: &str) -> Result<&mut Boxed, Error> {
        let at = self.find(name).ok_or_else(|| unknown(name))?;
        Ok(&mut self.boxes[at])
    }

    /// Each mapping inside a value in key order, as project.db's document reads it back, so a project read again exports the same.
    /// The sections and each box's fields keep the order they were written.
    pub(crate) fn in_stored_order(&mut self) {
        for (_, value) in self.boxes.iter_mut().flat_map(|held| held.fields.iter_mut()).chain(self.head.iter_mut()) {
            value.sort_all_objects();
        }
    }

    /// Every box's name key.
    pub(crate) fn names(&self) -> std::collections::HashSet<String> {
        self.boxes.iter().map(|held| name_key(&held.name)).collect()
    }

    /// What the reader reads: the sections as one mapping, `assets` among them, and the boxes' names in order.
    pub(crate) fn reading(&self) -> (Map<String, Value>, Vec<String>) {
        let mut top: Map<String, Value> = self.head.iter().cloned().collect();
        let assets: Map<String, Value> = self.boxes.iter().map(|held| (held.name.clone(), if held.fields.is_empty() { Value::Null } else { Value::Object(held.map()) })).collect();
        if !self.boxes.is_empty() {
            top.insert(SECTION.to_owned(), Value::Object(assets));
        }
        (top, self.boxes.iter().map(|held| held.name.clone()).collect())
    }

    /// The document as a render keeps it while it goes, and the digest it goes by: an edit after it changes nothing of it.
    pub(crate) fn snapshot(&self) -> (String, String) {
        let json = serde_json::to_string(self).expect("a project serializes");
        (hex::encode(Sha256::digest(json.as_bytes())), json)
    }

    /// What `snapshot` kept.
    pub(crate) fn of_snapshot(json: &str) -> Result<Self, Error> {
        serde_json::from_str(json).map_err(|e| Error::new(Kind::Internal, "snapshot_unreadable", format!("a render's snapshot of the project: {}", super::unparsed(&e))))
    }

    /// Box `name`'s fields set, a null cleared, and what was said doing so. Setting what it holds changes nothing. A text is kept with
    /// nothing after its last word, as everything reads it: the space a chip leaves to type on isn't words, and a `|` block can't hold it.
    pub(crate) fn set(&mut self, name: &str, fields: &Map<String, Value>) -> Result<Vec<String>, Error> {
        super::format::node_kind(fields.get(NODE_KIND))?;
        super::format::asset_type(fields.get(ASSET_TYPE))?;
        super::format::selected_version(fields.get(SELECTED_VERSION))?;
        super::format::selected_version_id(fields.get(SELECTED_VERSION_ID))?;
        super::format::enhanced_map(fields.get(ENHANCED))?;
        super::format::rewriter_choice(fields.get(REWRITER))?;
        if let Some(scene) = fields.get(SCENE).filter(|scene| !scene.is_null()) {
            super::scene_plan::read(scene).map_err(|wrong| {
                let said: Vec<String> = wrong.into_iter().map(|(at, why)| if at.is_empty() { why } else { format!("{at}: {why}") }).collect();
                Error::new(Kind::Validation, "scene", said.join("\n"))
            })?;
        }
        if fields.contains_key(DRAFTS) {
            return Err(Error::new(Kind::Validation, "drafts_apart", "A box's drafts are written one by one, not with its fields."));
        }
        // An Edit's points count frames at its rate: a new rate moves them with it, whoever writes it (the page, PATCH, `cozy apply`).
        let held = self.get(name).filter(|_| fields.contains_key("fps"));
        let fields = match held.and_then(|held| super::tools::retimed_timeline(&held.map(), fields)) {
            Some(timeline) => {
                let mut with = fields.clone();
                with.insert("timeline".to_owned(), timeline);
                Cow::Owned(with)
            }
            None => Cow::Borrowed(fields),
        };
        let fields: &Map<String, Value> = &fields;
        let (mut translated, said) = super::tools::in_the_file(fields)?;
        if fields.contains_key("approved") && !fields.contains_key(SELECTED_VERSION) {
            translated.insert(SELECTED_VERSION.to_owned(), Value::Null);
            if !fields.contains_key(SELECTED_VERSION_ID) {
                translated.insert(SELECTED_VERSION_ID.to_owned(), Value::Null);
            }
        }
        let held = self.get_mut(name)?;
        if fields.contains_key(SCENE) || fields.contains_key(NODE_KIND) {
            let after = |field: &str| fields.get(field).or_else(|| held.get(field)).filter(|value| !value.is_null());
            if after(SCENE).is_some() && after(NODE_KIND).and_then(Value::as_str) != Some(SCENE) {
                return Err(Error::new(Kind::Validation, "scene", "Only a box of the kind scene holds a Scene."));
            }
        }
        super::character::guard(held, &mut translated)?;
        for (field, mut value) in translated {
            if field == NODE_KIND && value.as_str() == Some("video_edit") { value = json!("video"); }
            if field == ASSET_TYPE
                && let Some(normalized) = super::format::asset_type(Some(&value))?
            {
                value = json!(normalized);
            }
            end_trimmed(&mut value);
            if field == ENHANCED
                && let Some(was) = held.get(ENHANCED)
            {
                value = super::format::enhanced_over(was, value);
            }
            if held.get(&field).map_or(value.is_null(), |now| canonical(now) == canonical(&value)) {
                continue;
            }
            held.set(&field, value);
        }
        Ok(said)
    }

    /// What a change of its tool writes of box `name`, with what `fields` ask, `tool` empty taking it off, and its fields with it (Paul,
    /// 11-06). Its pictures, numbers, approval and description stay. Only a box with none of those pictures has its words moved, unless
    /// `fields` says them: from where they are (`words.from`, its tool's main text, else `text`) to where the next tool reads them
    /// (`words.to`, its main text), or to `text` with no tool. Typed media keep their type and prompt words when a model is removed.
    /// A tool going on a picture, `holds`, starts by reading it where `start` says.
    pub(crate) fn with_tool(&self, name: &str, tool: &str, holds: Option<u32>, start: Option<Start>, words: &Words, fields: &mut Map<String, Value>) -> Result<(), Error> {
        let held = self.get(name).ok_or_else(|| unknown(name))?.map();
        let kind = match fields.get(NODE_KIND) {
            Some(kind) => super::format::node_kind(Some(kind))?,
            None => super::format::node_kind(held.get(NODE_KIND)).ok().flatten(),
        };
        let media = kind.is_some_and(|kind| kind != TEXT);
        let from = words.from.as_deref().unwrap_or(TEXT);
        let to = if tool.is_empty() { Some(TEXT) } else { words.to.as_deref() };
        let said = fields.contains_key(TEXT) || fields.contains_key(from) || to.is_some_and(|to| fields.contains_key(to));
        let moved = |fields: &mut Map<String, Value>, to: Option<&str>| {
            let Some(to) = to.filter(|to| *to != from) else { return };
            if let Some(words) = held.get(from).filter(|_| !said) {
                fields.insert(to.to_owned(), words.clone());
                fields.insert(from.to_owned(), Value::Null);
            }
        };
        match (tool.is_empty(), holds) {
            // A box of words is its words, whatever versions a tool wrote on it (xs-204).
            (true, _) if !media => moved(fields, to),
            (false, _) if !media => moved(fields, to),
            (false, None) => moved(fields, to),
            (false, Some(number)) if !said && !held.contains_key(TOOL) => {
                let plain = format!("<self.{number}>");
                let edit = format!("<edit:self.{number}>");
                let has_edit = held.values().any(|value| {
                    super::graph::mentions_in(value)
                        .iter()
                        .any(|inner| mention(inner).is_some_and(|read| read.is_edit()))
                });
                let own = if has_edit { plain.clone() } else { edit.clone() };
                match start {
                    Some(Start::Slot(field)) if !held.contains_key(&field) => drop(fields.insert(field, json!(plain))),
                    Some(Start::Prompt(field)) => {
                        let existing = held.get(&field).and_then(Value::as_str);
                        // Whole or trimmed, to change or only mentioned; one frame of it, or it in a slot, is something else.
                        let own_file = |inner: &String| mention(inner).is_some_and(|read| {
                            read.name.eq_ignore_ascii_case("self") && read.version == Some(number) && read.part.is_none() && read.slot_key().is_none() && !read.span.is_some_and(|span| span.is_single_frame())
                        });
                        if !held.get(&field).is_some_and(|words| super::graph::mentions_in(words).iter().any(own_file)) {
                            let next = existing.filter(|words| !words.is_empty()).map_or_else(|| own.clone(), |words| format!("{own} {words}"));
                            fields.insert(field, json!(next));
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        // Off, its fields go with it; what it was given back by Undo is a write of them.
        if tool.is_empty() {
            let gone: Vec<String> = held.keys().filter(|field| !BOX.contains(&field.as_str()) && !(media && field.as_str() == from) && !fields.contains_key(*field)).cloned().collect();
            fields.extend(gone.into_iter().map(|field| (field, Value::Null)));
        }
        fields.insert(TOOL.to_owned(), if tool.is_empty() { Value::Null } else { json!(tool) });
        Ok(())
    }

    /// A new box at the end; a blank media container has no tool or implicit text input.
    pub(crate) fn added(&mut self, name: &str, tool: &str, fields: &Map<String, Value>) -> Result<Vec<String>, Error> {
        let media = super::format::node_kind(fields.get(NODE_KIND))?.is_some_and(|kind| kind != TEXT);
        let first = if !tool.is_empty() { vec![(TOOL.to_owned(), json!(tool))] }
            else if media { vec![] }
            else { vec![(TEXT.to_owned(), json!(""))] };
        self.push(Boxed { id: super::new_key(), name: name.to_owned(), fields: first, at: None })?;
        self.set(name, fields)
    }

    /// Box `from` again at the end, called `name`: its fields as they are, each mention as `renamed` says.
    pub(crate) fn copied(&mut self, from: &str, name: &str, renamed: &dyn Fn(&str) -> Option<String>) -> Result<(), Error> {
        let mut fields = self.get(from).ok_or_else(|| unknown(from))?.fields.clone();
        fields.retain(|(field, _)| field != DRAFTS);
        fields.iter_mut().for_each(|(key, value)| rename_field_mentions(key, value, renamed));
        self.push(Boxed { id: super::new_key(), name: name.to_owned(), fields, at: None })
    }

    /// A box holding one file: a name and the file it approves.
    pub(crate) fn constant(&mut self, name: &str, sha256: &str) -> Result<(), Error> {
        self.push(Boxed { id: super::new_key(), name: name.to_owned(), fields: vec![("approved".to_owned(), json!(prefix_of(sha256)))], at: None })
    }

    fn push(&mut self, held: Boxed) -> Result<(), Error> {
        if self.find(&held.name).is_some() {
            return Err(Error::new(Kind::Conflict, "asset_exists", format!("There's already a box called {} in this project.", held.name)));
        }
        self.boxes.push(held);
        Ok(())
    }

    pub(crate) fn approved(&mut self, name: &str, sha256: &str) -> Result<(), Error> {
        self.set(name, &Map::from_iter([
            ("approved".to_owned(), json!(prefix_of(sha256))),
            (SELECTED_VERSION.to_owned(), Value::Null),
            (SELECTED_VERSION_ID.to_owned(), Value::Null),
        ])).map(drop)
    }

    /// Selecting a version retains its exact number even when another version has identical media.
    pub(crate) fn selected(&mut self, name: &str, number: u32, sha256: &str) -> Result<(), Error> {
        self.selected_version(name, number, None, sha256)
    }

    /// Selecting a version retains its immutable take ID alongside its display number and content pin.
    pub(crate) fn selected_version(&mut self, name: &str, number: u32, version_id: Option<&str>, sha256: &str) -> Result<(), Error> {
        let mut fields = Map::from_iter([
            ("approved".to_owned(), json!(prefix_of(sha256))),
            (SELECTED_VERSION.to_owned(), json!(number)),
        ]);
        match version_id.filter(|id| !id.is_empty()) {
            Some(id) => {
                fields.insert(SELECTED_VERSION_ID.to_owned(), json!(id));
            }
            None => {
                fields.insert(SELECTED_VERSION_ID.to_owned(), Value::Null);
            }
        }
        self.set(name, &fields).map(drop)
    }

    pub(crate) fn unapproved(&mut self, name: &str) -> Result<(), Error> {
        self.set(name, &Map::from_iter([
            ("approved".to_owned(), Value::Null),
            (SELECTED_VERSION.to_owned(), Value::Null),
            (SELECTED_VERSION_ID.to_owned(), Value::Null),
        ])).map(drop)
    }

    /// Box `from` called `to`: its name, and every `<from>` and `<from.2>` in any box's words.
    pub(crate) fn renamed(&mut self, from: &str, to: &str) -> Result<(), Error> {
        let at = self.find(from).ok_or_else(|| unknown(from))?;
        // `<from.2>` is a version of it, unless something from before names couldn't end so goes by that.
        let held = self.names();
        let renamed = |name: &str| {
            let (_, stripped) = super::graph::strip_role(name);
            mention_moved(name, from, to).filter(|_| name_key(stripped) == name_key(from) || !held.contains(&name_key(stripped)))
        };
        for (key, value) in self.boxes.iter_mut().flat_map(|held| held.fields.iter_mut()).chain(self.head.iter_mut()) {
            rename_field_mentions(key, value, &renamed);
        }
        to.clone_into(&mut self.boxes[at].name);
        Ok(())
    }

    /// `renamed`, in a render's snapshot. A box that went by `to` when that was taken and is gone since makes way, with what mentions it, for a
    /// name that nobody has: else `to` would find that one, and the render be made with its words (cl-1833).
    pub(super) fn renamed_over(&mut self, from: &str, to: &str) -> Result<(), Error> {
        if name_key(from) != name_key(to) && self.find(from).is_some() && self.find(to).is_some() {
            let key = super::new_key();
            self.renamed(to, &format!("{to}_{}", &key[key.len() - 8..]))?;
        }
        self.renamed(from, to)
    }

    /// Each box in `names`, `(was, is)`, by its new name, as a render's snapshot takes them (`renamed_over`). False: it has none of them.
    pub(super) fn called(&mut self, names: &[(String, String)]) -> bool {
        names.iter().filter(|(was, is)| self.renamed_over(was, is).is_ok()).count() > 0
    }

    /// Box `name` gone, and what puts it back where it was.
    pub(crate) fn removed(&mut self, name: &str) -> Result<Boxed, Error> {
        let at = self.find(name).ok_or_else(|| unknown(name))?;
        Ok(Boxed { at: Some(at), ..self.boxes.remove(at) })
    }

    /// What `removed` took, back where it was, else at the end, under the name it had.
    pub(crate) fn restored(&mut self, mut back: Boxed) -> Result<(), Error> {
        if self.find(&back.name).is_some() {
            return Err(Error::new(Kind::Conflict, "asset_exists", format!("There's already a box called {} in this project.", back.name)));
        }
        let at = back.at.take().unwrap_or(self.boxes.len()).min(self.boxes.len());
        self.boxes.insert(at, back);
        Ok(())
    }

    /// Box `name`'s fields what they were once, where it is.
    pub(crate) fn replaced(&mut self, name: &str, back: &Boxed) -> Result<(), Error> {
        self.get_mut(name)?.fields.clone_from(&back.fields);
        Ok(())
    }

    /// Replay a previously committed history field diff verbatim on `name` (Undo / Redo).
    /// Values in `Change::Fields` were already normalized and validated when originally written;
    /// applying them directly preserves server-side transitions (such as atomic Character take
    /// discard/restore) while still enforcing the structural tool-less image invariant for Characters.
    pub(crate) fn restore_fields(&mut self, name: &str, fields: &Map<String, Value>) -> Result<(), Error> {
        let held = self.get_mut(name)?;
        super::character::check_shape(held, fields)?;
        for (field, value) in fields {
            held.set(field, value.clone());
        }
        Ok(())
    }
}

/// Where a box's words are as its tool changes: its tool's main text (`tool::main_text`) now (`from`, none with no tool or one not
/// read), and the next tool's (`to`). None of either is the box's own `text`.
#[derive(Clone, Default)]
pub(crate) struct Words {
    pub(crate) from: Option<String>,
    pub(crate) to: Option<String>,
}

/// Where a tool going on a picture or a video starts from it: its first required slot of that kind, else the start of its first prompt.
#[derive(Clone)]
pub(crate) enum Start {
    Slot(String),
    Prompt(String),
}

/// The boxes that a rewrite chose or left out, by the names it goes by, in `value` and in its words. A label like `<image1>` of a rewriter that
/// chooses none is a place in the model's inputs, whatever a box is called.
fn rewrites_renamed(value: &mut Value, renamed: &dyn Fn(&str) -> Option<String>) {
    // `Mia.winter.face` is of box `Mia`, and `walk:48-120` of `walk`.
    let of = |id: &str| id.find(['.', ':']).unwrap_or(id.len());
    let moved = |id: &str| renamed(&id[..of(id)]).map(|is| format!("{is}{}", &id[of(id)..]));
    for rewrite in value.as_object_mut().into_iter().flat_map(Map::values_mut).filter_map(Value::as_object_mut) {
        let mut chosen = std::collections::BTreeSet::new();
        for list in ["selected_references", "omitted_references", "pinned_references"] {
            for id in rewrite.get_mut(list).and_then(Value::as_array_mut).into_iter().flatten() {
                let Some(said) = id.as_str() else { continue };
                chosen.insert(name_key(&said[..of(said)]));
                if let Some(is) = moved(said) { *id = Value::String(is); }
            }
        }
        for field in ["prompt", "negative_prompt"] {
            let Some(Value::String(words)) = rewrite.get_mut(field) else { continue };
            let mut parts = words.split('<');
            let mut is = parts.next().unwrap_or_default().to_owned();
            for part in parts {
                let named = part.split_once('>').and_then(|(inner, after)| {
                    let role = inner.find(':').filter(|&at| ["edit", "face", "ref"].iter().any(|role| inner[..at].trim().eq_ignore_ascii_case(role)));
                    let (prefix, id) = inner.split_at(role.map_or(0, |at| at + 1));
                    let its = chosen.contains(&name_key(&id[..of(id)]));
                    Some(format!("{prefix}{}>{after}", moved(id).filter(|_| its)?))
                });
                is.push('<');
                is.push_str(named.as_deref().unwrap_or(part));
            }
            *words = is;
        }
    }
}

pub(super) fn rename_field_mentions(key: &str, value: &mut Value, renamed: &dyn Fn(&str) -> Option<String>) {
    match key {
        ENHANCED => rewrites_renamed(value, renamed),
        DRAFTS => {
            let drafts = value.get_mut("kept").and_then(Value::as_object_mut).into_iter().flat_map(Map::values_mut);
            for (field, value) in drafts.filter_map(|draft| draft.get_mut("fields")?.as_object_mut()).flatten() {
                rename_field_mentions(field, value, renamed);
            }
        }
        VIDEO_TIMELINE => {
            // Collect local v2 shot IDs: inside a timeline, shot IDs shadow canvas node names (`cl-1845` §2.3).
            let shot_ids: std::collections::BTreeSet<String> = value
                .get("shots")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|s| s.get("id").and_then(Value::as_str))
                .map(name_key)
                .collect();
            let guarded = |inner: &str| {
                let read = mention(inner)?;
                if shot_ids.contains(&name_key(read.name)) {
                    return None;
                }
                renamed(inner)
            };
            // Legacy v1 spans
            for span in value.get_mut("generate").and_then(Value::as_array_mut).into_iter().flatten() {
                if let Some(prompt) = span.get_mut("prompt") {
                    mentions_renamed(prompt, &guarded);
                }
            }
            // Canonical v2 shots
            for shot in value.get_mut("shots").and_then(Value::as_array_mut).into_iter().flatten() {
                if let Some(prompt) = shot.get_mut("prompt") {
                    mentions_renamed(prompt, &guarded);
                }
                for r in shot.get_mut("refs").and_then(Value::as_array_mut).into_iter().flatten() {
                    if r.get("kind").and_then(Value::as_str) == Some("mention")
                        && let Some(m) = r.get_mut("mention")
                    {
                        mentions_renamed(m, &guarded);
                    }
                }
                for kf in shot.get_mut("keyframes").and_then(Value::as_array_mut).into_iter().flatten() {
                    if let Some(image) = kf.get_mut("image") {
                        mentions_renamed(image, &guarded);
                    }
                }
            }
            // Time-aligned Edit Source & Audio tracks always name canvas nodes (`source_mention`).
            for key in ["edit_sources", "audio_tracks"] {
                for clip in value.get_mut(key).and_then(Value::as_array_mut).into_iter().flatten() {
                    if let Some(m) = clip.get_mut("source_mention") {
                        mentions_renamed(m, renamed);
                    }
                }
            }
        }
        "character" if value.get("looks").is_some_and(Value::is_array) => {
            if let Some(raws) = value.get_mut("raws") {
                mentions_renamed(raws, renamed);
            }
        }
        _ => mentions_renamed(value, renamed),
    }
}

/// `value` with each `<name>` in it as `renamed` says.
fn mentions_renamed(value: &mut Value, renamed: &dyn Fn(&str) -> Option<String>) {
    match value {
        Value::String(text) => *text = text_renamed(text, renamed),
        Value::Array(items) => items.iter_mut().for_each(|item| mentions_renamed(item, renamed)),
        Value::Object(fields) => fields.values_mut().for_each(|field| mentions_renamed(field, renamed)),
        _ => {}
    }
}

/// `text` with each `<name>` in it as `renamed` says.
pub(super) fn text_renamed(text: &str, renamed: &dyn Fn(&str) -> Option<String>) -> String {
    let (mut said, mut rest) = (String::with_capacity(text.len()), text);
    while let Some(open) = rest.find('<') {
        let after = &rest[open + 1..];
        let inner = after.find(['<', '>', '\n']).filter(|&end| after.as_bytes()[end] == b'>').map(|end| &after[..end]);
        said.push_str(&rest[..=open]);
        match inner.filter(|inner| mention(inner).is_some()).and_then(|inner| Some((inner, renamed(inner)?))) {
            Some((inner, to)) => {
                said.push_str(&to);
                rest = &after[inner.len()..];
            }
            None => rest = after,
        }
    }
    said.push_str(rest);
    said
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn with_tool_inserts_edit_self_for_prompt_and_plain_self_for_slot() {
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed { id: "a".into(), name: "photo".into(), fields: vec![(NODE_KIND.into(), json!("image"))], at: None },
                Boxed {
                    id: "b".into(),
                    name: "photo_with_words".into(),
                    fields: vec![(NODE_KIND.into(), json!("image")), ("prompt".into(), json!("make it sunset"))],
                    at: None,
                },
                Boxed {
                    id: "c".into(),
                    name: "photo_already_self".into(),
                    fields: vec![(NODE_KIND.into(), json!("image")), ("prompt".into(), json!("<self.1> keep lighting"))],
                    at: None,
                },
                Boxed {
                    id: "d".into(),
                    name: "photo_already_edit".into(),
                    fields: vec![(NODE_KIND.into(), json!("image")), ("prompt".into(), json!("<edit:self.1> keep lighting"))],
                    at: None,
                },
                Boxed {
                    id: "e".into(),
                    name: "photo_has_other_edit".into(),
                    fields: vec![(NODE_KIND.into(), json!("image")), ("prompt".into(), json!("relight <edit:hero>"))],
                    at: None,
                },
            ],
        };

        let mut prompt_fields = Map::new();
        written.with_tool("photo", "qwen-image-2/image", Some(1), Some(Start::Prompt("prompt".into())), &Words::default(), &mut prompt_fields).unwrap();
        assert_eq!(prompt_fields.get("prompt"), Some(&json!("<edit:self.1>")));

        let mut prepended = Map::new();
        written.with_tool("photo_with_words", "qwen-image-2/image", Some(2), Some(Start::Prompt("prompt".into())), &Words::default(), &mut prepended).unwrap();
        assert_eq!(prepended.get("prompt"), Some(&json!("<edit:self.2> make it sunset")));

        let mut kept_plain = Map::new();
        written.with_tool("photo_already_self", "qwen-image-2/image", Some(1), Some(Start::Prompt("prompt".into())), &Words::default(), &mut kept_plain).unwrap();
        assert!(!kept_plain.contains_key("prompt"));

        let mut kept_edit = Map::new();
        written.with_tool("photo_already_edit", "qwen-image-2/image", Some(1), Some(Start::Prompt("prompt".into())), &Words::default(), &mut kept_edit).unwrap();
        assert!(!kept_edit.contains_key("prompt"));

        for (words, next) in [
            ("<Edit:self.1:0-48> make it winter", None),
            ("<self.1:0-48> make it winter", None),
            ("sails on from <self.1:last>", Some("<edit:self.1> sails on from <self.1:last>")),
            ("<edit:self.2> make it winter", Some("<self.1> <edit:self.2> make it winter")),
        ] {
            let left = Written { head: vec![], boxes: vec![Boxed { id: "f".into(), name: "left".into(), fields: vec![(NODE_KIND.into(), json!("video")), ("prompt".into(), json!(words))], at: None }] };
            let mut fields = Map::new();
            left.with_tool("left", "ltx-2.5/generate", Some(1), Some(Start::Prompt("prompt".into())), &Words::default(), &mut fields).unwrap();
            assert_eq!(fields.get("prompt").and_then(Value::as_str), next, "{words}");
        }

        let mut other_edit = Map::new();
        written.with_tool("photo_has_other_edit", "qwen-image-2/image", Some(1), Some(Start::Prompt("prompt".into())), &Words::default(), &mut other_edit).unwrap();
        assert_eq!(other_edit.get("prompt"), Some(&json!("<self.1> relight <edit:hero>")));

        let mut slot_fields = Map::new();
        written.with_tool("photo", "upscaler/upscale", Some(1), Some(Start::Slot("image".into())), &Words::default(), &mut slot_fields).unwrap();
        assert_eq!(slot_fields.get("image"), Some(&json!("<self.1>")));
    }

    #[test]
    fn renamed_preserves_edit_prefix_and_selectors() {
        let mut written = Written {
            head: vec![],
            boxes: vec![
                Boxed { id: "a".into(), name: "hero".into(), fields: vec![], at: None },
                Boxed { id: "d".into(), name: "hero.2".into(), fields: vec![], at: None },
                Boxed {
                    id: "b".into(),
                    name: "shot".into(),
                    fields: vec![(
                        "prompt".into(),
                        json!("Edit <edit:hero.3:0-24> with <hero>, <first-frame:hero.3>, <last_frame:hero> and legacy <edit:hero.2>"),
                    )],
                    at: None,
                },
            ],
        };
        written.renamed("hero", "protagonist").unwrap();
        assert_eq!(
            written.get("shot").unwrap().get("prompt"),
            Some(&json!("Edit <edit:protagonist.3:0-24> with <protagonist>, <first-frame:protagonist.3>, <last_frame:protagonist> and legacy <edit:hero.2>"))
        );
    }

    #[test]
    fn with_tool_preserves_enhanced_and_renamed_leaves_enhanced_literal() {
        let enhanced = json!({
            "sdxl/image@purplesmartai/pony-diffusion-v6-xl": {
                "prompt": "score_9, <edit:hero> holding <sword>",
                "negative_prompt": "score_4, blurry"
            },
            "flux.3-klein/image": {
                "prompt": "A cinematic portrait of <hero> in rain"
            }
        });
        let mut written = Written {
            head: vec![],
            boxes: vec![
                Boxed { id: "h".into(), name: "hero".into(), fields: vec![(NODE_KIND.into(), json!("image"))], at: None },
                Boxed {
                    id: "s".into(),
                    name: "shot".into(),
                    fields: vec![
                        (NODE_KIND.into(), json!("image")),
                        ("tool".into(), json!("sdxl/image")),
                        ("prompt".into(), json!("<hero> in rain")),
                        ("guidance".into(), json!(7.0)),
                        (ENHANCED.into(), enhanced),
                    ],
                    at: None,
                },
            ],
        };

        // Swapping to another tool preserves `enhanced`.
        let mut swap_fields = Map::new();
        written
            .with_tool(
                "shot",
                "flux.3-klein/image",
                None,
                None,
                &Words { from: Some("prompt".into()), to: Some("prompt".into()) },
                &mut swap_fields,
            )
            .unwrap();
        assert!(!swap_fields.contains_key(ENHANCED));

        // Removing the tool clears tool-specific inputs (`guidance`) while preserving `enhanced`.
        let mut remove_fields = Map::new();
        written
            .with_tool(
                "shot",
                "",
                None,
                None,
                &Words { from: Some("prompt".into()), to: None },
                &mut remove_fields,
            )
            .unwrap();
        assert_eq!(remove_fields.get("guidance"), Some(&Value::Null));
        assert!(!remove_fields.contains_key(ENHANCED));

        // Under cl-1386 (#4784, 61314bcad), renaming `hero` -> `ranger` updates authored Original
        // mentions while keeping per-model `enhanced` prompts literal so native labels stay intact.
        written.renamed("hero", "ranger").unwrap();
        assert_eq!(
            written.get("shot").unwrap().get("prompt"),
            Some(&json!("<ranger> in rain"))
        );
        let after = written.get("shot").unwrap().get(ENHANCED).unwrap();
        assert_eq!(
            after["sdxl/image@purplesmartai/pony-diffusion-v6-xl"]["prompt"],
            json!("score_9, <edit:hero> holding <sword>")
        );
        assert_eq!(
            after["flux.3-klein/image"]["prompt"],
            json!("A cinematic portrait of <hero> in rain")
        );
    }

    #[test]
    fn renamed_respects_local_shot_id_shadowing_in_v2_video_timeline() {
        let mut written = Written {
            head: vec![],
            boxes: vec![
                Boxed { id: "a".into(), name: "Hero".into(), fields: vec![], at: None },
                Boxed { id: "b".into(), name: "master".into(), fields: vec![], at: None },
                Boxed { id: "c".into(), name: "Theme".into(), fields: vec![], at: None },
                Boxed {
                    id: "d".into(),
                    name: "Movie".into(),
                    fields: vec![(
                        VIDEO_TIMELINE.into(),
                        json!({
                            "version": 2,
                            "fps": {"num": 24, "den": 1},
                            "frames": 240,
                            "shots": [
                                {
                                    "id": "master",
                                    "frames": 120,
                                    "prompt": "Wide shot of <Hero>."
                                },
                                {
                                    "id": "cu_open",
                                    "frames": 120,
                                    "prompt": "Close-up of <Hero> matching <master:2.0s>.",
                                    "refs": [
                                        {"kind": "mention", "mention": "<Hero>"},
                                        {"kind": "mention", "mention": "<master:last>"},
                                        {"kind": "shot_frame", "shot_id": "master", "selector": {"by": "last"}}
                                    ],
                                    "keyframes": [
                                        {"image": "<Hero>", "at_s": 0.0},
                                        {"image": "<master:last>", "at_s": 4.95}
                                    ]
                                }
                            ],
                            "clips": [],
                            "edit_sources": [{"id": "es1", "at": 0, "in": 0, "out": 120, "sha256": format!("sha256:{}", "a".repeat(64)), "source_mention": "<master>"}],
                            "audio_tracks": [{"id": "a1", "lane": 0, "at": 0, "in_s": 0.0, "out_s": 5.0, "sha256": format!("sha256:{}", "b".repeat(64)), "source_mention": "<Theme>"}]
                        }),
                    )],
                    at: None,
                },
            ],
        };
        // Renaming canvas `Hero` -> `Protagonist` and `Theme` -> `NoirTheme` updates canvas mentions.
        written.renamed("Hero", "Protagonist").unwrap();
        written.renamed("Theme", "NoirTheme").unwrap();
        // Renaming canvas `master` -> `CanvasMaster` MUST NOT touch local shot `<master:...>` refs,
        // while still updating `edit_sources[].source_mention` (which always points to a canvas node).
        written.renamed("master", "CanvasMaster").unwrap();
        let tl = written.get("Movie").unwrap().get(VIDEO_TIMELINE).unwrap();
        assert_eq!(tl["shots"][0]["prompt"], json!("Wide shot of <Protagonist>."));
        assert_eq!(tl["shots"][1]["prompt"], json!("Close-up of <Protagonist> matching <master:2.0s>."));
        assert_eq!(tl["shots"][1]["refs"][0]["mention"], json!("<Protagonist>"));
        assert_eq!(tl["shots"][1]["refs"][1]["mention"], json!("<master:last>"));
        assert_eq!(tl["shots"][1]["refs"][2]["shot_id"], json!("master"));
        assert_eq!(tl["shots"][1]["keyframes"][0]["image"], json!("<Protagonist>"));
        assert_eq!(tl["shots"][1]["keyframes"][1]["image"], json!("<master:last>"));
        assert_eq!(tl["edit_sources"][0]["source_mention"], json!("<CanvasMaster>"));
        assert_eq!(tl["audio_tracks"][0]["source_mention"], json!("<NoirTheme>"));
    }
}
