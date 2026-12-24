//! `POST /v1/projects/{id}/apply` (tracker design/agent-api.md): a file of nodes merged into the project, each against the rev it was read
//! at, three ways. A value the file changes and the project didn't since is written; one the project changed and the file didn't stands;
//! one both changed conflicts, unless it's words whose edits don't overlap, which merge by character through the document's own text
//! (`Document::typed`, the path two page editors take). Everything is checked first and every error said with its fix; a conflict or an
//! error writes nothing. The writes are the page's own (`assets::made`, `assets::patched`, an import's element, a version joined), in one
//! transaction and one history entry, which the page's Undo takes back whole.
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::Arc,
};

use api::{
    calcifer::{
        node::{self, Applied, Apply, Changed, Conflict, Outcome, Said},
        project::{AssetPatch, Card, NewAsset, Splice},
        tool::{FieldType, Tool, ToolField},
    },
    error::{Error, Kind},
};
use axum::{
    Json,
    body::Bytes,
    extract::{Path, State, rejection::BytesRejection},
};
use serde_json::{Map, Value, json};

use super::{
    Doc, Project, assets, canvas,
    crdt::Document,
    db::CardRow,
    folder::{self, Folder, Lock},
    format::{self, ASSET_TYPE, ENHANCED, EnhancedPrompt, NODE_KIND, TEXT, canonical},
    graph::{self, name_key},
    history,
    nodes::{self, Shown, View},
    values::{self, or_list},
    written::{Boxed, Written},
};
use crate::api::{Api, Refusal, parse};

mod references;
mod timeline;

/// What a check says, by where in the file.
#[derive(Default)]
struct Told {
    errors: Vec<Said>,
    warnings: Vec<Said>,
    notes: Vec<Said>,
}

impl Told {
    fn error(&mut self, path: impl Into<String>, message: impl Into<String>) {
        self.errors.push(Said::new(path, message));
    }

    fn warn(&mut self, path: impl Into<String>, message: impl Into<String>) {
        self.warnings.push(Said::new(path, message));
    }
}

/// Presence of a nullable node patch field: omitted (`Absent`), explicitly cleared (`Null`), or set (`Present`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum FieldPresence<T> {
    #[default]
    Absent,
    Null,
    Present(T),
}

impl<T> FieldPresence<T> {
    fn is_set(&self) -> bool {
        !matches!(self, Self::Absent)
    }

    fn is_present(&self) -> bool {
        matches!(self, Self::Present(_))
    }

    fn present(&self) -> Option<&T> {
        match self {
            Self::Present(value) => Some(value),
            Self::Absent | Self::Null => None,
        }
    }

    fn as_option(&self) -> Option<Option<&T>> {
        match self {
            Self::Absent => None,
            Self::Null => Some(None),
            Self::Present(value) => Some(Some(value)),
        }
    }

    fn from_option(value: Option<T>) -> Self {
        match value {
            Some(value) => Self::Present(value),
            None => Self::Null,
        }
    }
}

/// One node of the file as written.
struct Wrote {
    name: String,
    rev: Option<String>,
    kind: Option<String>,
    asset_type: FieldPresence<String>,
    /// One project-owned document on a tool-less image. Treat it as a unit so
    /// a concurrent edit cannot silently combine different sets of takes.
    editorial: Option<(&'static str, Value)>,
    description: Option<String>,
    text: Option<String>,
    /// Canvas attachment target (text node only): `Present(host)` attaches, `Null` detaches.
    attached_to: FieldPresence<String>,
    /// Canvas collapsed state (text node only).
    collapsed: Option<bool>,
    /// Per-model enhanced prompts (`enhanced[model_key] -> { prompt, negative_prompt }`).
    enhanced: Option<BTreeMap<String, EnhancedPrompt>>,
    /// Its tool block, by the tool as written; a null block takes the tool off.
    tool: Option<(String, Option<Map<String, Value>>)>,
    approved: FieldPresence<u32>,
    /// What its takes import: held files, `sha256:<hex>`, in order.
    files: Vec<String>,
    /// Its other take entries, which are read-only.
    takes: Vec<Value>,
}

impl Wrote {
    /// Whether it says anything but its rev.
    fn says(&self) -> bool {
        self.kind.is_some()
            || self.asset_type.is_set()
            || self.editorial.is_some()
            || self.description.is_some()
            || self.text.is_some()
            || self.attached_to.is_set()
            || self.collapsed.is_some()
            || self.enhanced.is_some()
            || self.tool.is_some()
            || self.approved.is_set()
            || !self.files.is_empty()
    }
}

/// Node `name` as the file writes it, each of its keys checked.
fn wrote(name: &str, value: &Value, told: &mut Told) -> Option<Wrote> {
    let Value::Object(node) = value else {
        told.error(name, "a node is a mapping of its fields: kind, its tool's id, approved…");
        return None;
    };
    let mut wrote = Wrote {
        name: name.to_owned(),
        rev: None,
        kind: None,
        asset_type: FieldPresence::Absent,
        editorial: None,
        description: None,
        text: None,
        attached_to: FieldPresence::Absent,
        collapsed: None,
        enhanced: None,
        tool: None,
        approved: FieldPresence::Absent,
        files: vec![],
        takes: vec![],
    };
    let words = |key: &str, value: &Value, told: &mut Told| match value {
        Value::String(text) => Some(text.clone()),
        Value::Null => Some(String::new()),
        other => {
            told.error(format!("{name}.{key}"), format!("words, not {other}"));
            None
        }
    };
    let mut tools = vec![];
    let mut unknown: Vec<(&str, &Value)> = vec![];
    for (key, value) in node {
        let path = format!("{name}.{key}");
        match key.as_str() {
            "kind" => match value.as_str().filter(|kind| node::KINDS.contains(kind)) {
                Some(kind) => wrote.kind = Some(kind.to_owned()),
                None => told.error(path, format!("kind is image, video, audio, text or edit, not {value}")),
            },
            ASSET_TYPE => match value {
                Value::Null => wrote.asset_type = FieldPresence::Null,
                value => match format::asset_type(Some(value)) {
                    Ok(kind) => wrote.asset_type = FieldPresence::from_option(kind.map(str::to_owned)),
                    Err(_) => told.error(path, format!("asset_type is character, prop, environment or null, not {value}")),
                },
            },
            "character" | "storyboard" => {
                let (field, list) = if key == "character" { ("character", "looks") } else { ("storyboard", "shots") };
                if wrote.editorial.is_some() {
                    told.error(path, "a node can hold either a Character or a Storyboard");
                } else if !value[list].as_array().is_some_and(|items| items.iter().all(Value::is_object)) {
                    told.error(path, format!("{field} needs a {list} list"));
                } else if field == "character" && !value["raws"].as_array().is_some_and(|items| items.iter().all(Value::is_string)) {
                    told.error(path, "character needs a raws list of project references");
                } else {
                    wrote.editorial = Some((field, value.clone()));
                }
            }
            "description" => wrote.description = words(key, value, told),
            "text" => wrote.text = words(key, value, told),
            "attached_to" => match value {
                Value::Null => wrote.attached_to = FieldPresence::Null,
                Value::String(target) => {
                    let trimmed = target.trim();
                    wrote.attached_to = FieldPresence::from_option((!trimmed.is_empty()).then(|| trimmed.to_owned()));
                }
                other => told.error(path, format!("attached_to is a host node's name or null, not {other}")),
            },
            "collapsed" => match value {
                Value::Null => wrote.collapsed = Some(false),
                Value::Bool(flag) => wrote.collapsed = Some(*flag),
                other => told.error(path, format!("collapsed is true or false, not {other}")),
            },
            ENHANCED => match value {
                Value::Null => wrote.enhanced = Some(BTreeMap::new()),
                value => match format::enhanced_map(Some(value)) {
                    Ok(map) => wrote.enhanced = Some(map),
                    Err(why) => told.error(path, why.into_message()),
                },
            },
            "rev" => match value {
                Value::String(rev) => wrote.rev = Some(rev.clone()),
                Value::Null => {}
                other => told.error(path, format!("a rev is what cozy get printed, not {other}")),
            },
            "approved" => match value {
                Value::Null => wrote.approved = FieldPresence::Null,
                value => match value.as_u64().and_then(|number| u32::try_from(number).ok()).filter(|number| *number > 0) {
                    Some(number) => wrote.approved = FieldPresence::Present(number),
                    None => told.error(path, format!("approved is a take's number, or null, not {value}")),
                },
            },
            "takes" => match value {
                Value::Null => {}
                Value::Array(takes) => {
                    for (at, take) in takes.iter().enumerate() {
                        match take.as_object() {
                            Some(entry) if entry.len() == 1 && entry.contains_key("file") => match entry["file"].as_str() {
                                Some(file) => wrote.files.push(file.to_owned()),
                                None => told.error(format!("{path}.{at}.file"), "a file is its path"),
                            },
                            Some(_) => wrote.takes.push(take.clone()),
                            None => told.error(format!("{path}.{at}"), "a take is a mapping: {file: <path>} imports one"),
                        }
                    }
                }
                other => told.error(path, format!("takes are a list, not {other}")),
            },
            tool if node::is_tool(tool) => match value {
                Value::Object(block) => tools.push((tool.to_owned(), Some(block.clone()))),
                Value::Null => tools.push((tool.to_owned(), None)),
                other => told.error(path, format!("a tool's block is a mapping of its fields, or null to take it off, not {other}")),
            },
            other => {
                unknown.push((other, value));
            }
        }
    }
    if let Some((_, tool_val)) = unknown.iter().find(|(k, _)| *k == "tool") {
        let tool_hint = tool_val
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("<tool id>");
        let others: Vec<&str> = unknown.iter().map(|(k, _)| *k).filter(|k| *k != "tool").collect();
        let message = if others.is_empty() {
            format!("a node's tool is a key, not a `tool:` field: put `{tool_hint}:` as a key mapping to its fields")
        } else {
            format!(
                "a node's tool is a key, not a `tool:` field: put `{tool_hint}:` as a key with its fields ({}) nested under it",
                others.join(", ")
            )
        };
        let next = if tool_hint == "<tool id>" {
            "cozy explain".to_owned()
        } else {
            format!("cozy explain {tool_hint}")
        };
        told.errors.push(Said { next, ..Said::new(format!("{name}.tool"), message) });
    } else if unknown.len() == 1 {
        let (other, _) = unknown[0];
        let fix = node::near(other, node::KEYS).map_or_else(String::new, |near| format!(". Did you mean {near}?"));
        let hint = if let Some((tool_id, _)) = tools.first().filter(|_| tools.len() == 1) {
            format!(" (if this is a tool field, put it under `{tool_id}:`)")
        } else if fix.is_empty() {
            " (tool fields go inside a `<tool id>:` block; run `cozy explain`)".to_owned()
        } else {
            String::new()
        };
        told.error(format!("{name}.{other}"), format!("a node has no field {other}{fix}{hint}"));
    } else if unknown.len() > 1 {
        let keys: Vec<&str> = unknown.iter().map(|(k, _)| *k).collect();
        let hint = if let Some((tool_id, _)) = tools.first().filter(|_| tools.len() == 1) {
            format!("; if these are tool fields, put them under `{tool_id}:`")
        } else {
            "; a node's tool is a key (e.g. `qwen-image-2/image: { ... }`), not top-level fields".to_owned()
        };
        told.errors.push(Said {
            next: "cozy explain".to_owned(),
            ..Said::new(name, format!("unknown node fields: {}{hint}", keys.join(", ")))
        });
    }
    match tools.len() {
        0 | 1 => wrote.tool = tools.pop(),
        n => told.error(name, format!("one tool block, not {n}: {}", tools.iter().map(|(tool, _)| tool.as_str()).collect::<Vec<_>>().join(", "))),
    }
    Some(wrote)
}

/// Canvas layout changes (`attached_to`, `collapsed`) for an existing node.
#[derive(Clone, Debug, Default)]
struct CardChange {
    attached_to: Option<Option<String>>,
    collapsed: Option<bool>,
}

impl CardChange {
    fn is_empty(&self) -> bool {
        self.attached_to.is_none() && self.collapsed.is_none()
    }
}

/// What a node of the plan writes.
enum Write {
    /// A box made, as a drop of its tool, or of its first file (`element`), then each other file a take of it.
    New { ask: NewAsset, element: bool, files: Vec<String>, approved: Option<u32> },
    /// A box changed: its fields and tool as the page's controls set them, its approval, its canvas attachment/collapse, and each file a take of it.
    Edit { ask: AssetPatch, approved: Option<Option<u32>>, files: Vec<String>, card: Option<CardChange> },
}

/// One node of the file, worked out.
struct Planned {
    name: String,
    did: &'static str,
    changed: Vec<String>,
    write: Option<Write>,
    /// The box it was worked out on: the act writes only while it's still that.
    on: Option<Boxed>,
}

/// One declared media slot of the tool whose block is currently being checked.
struct ToolSlot {
    field: String,
    accept: Option<String>,
    multiple: bool,
}

/// Mutable state accumulated while merging an existing node's fields against its base rev.
struct NodeMerge<'m> {
    name: &'m str,
    rev: &'m str,
    wrote: &'m Wrote,
    was: &'m View,
    now: &'m View,
    heads: &'m [String],
    ask: AssetPatch,
    changed: Vec<String>,
    approved: Option<Option<u32>>,
    card: CardChange,
}

#[derive(Clone, Copy)]
enum NodeFieldKind {
    Scalar {
        crdt_key: &'static str,
        extract_wrote: fn(&Wrote) -> Option<Value>,
        extract_view: fn(&View) -> Value,
        validate_wrote: fn(&mut Planning<'_>, &NodeMerge<'_>, &str) -> bool,
        apply: fn(&mut Planning<'_>, &mut NodeMerge<'_>, &str, Value, Value),
    },
    CrdtWords {
        text_node_only: bool,
        extract_wrote: fn(&Wrote) -> Option<&str>,
        extract_view: fn(&View) -> Option<&str>,
    },
    CardLayout {
        apply: fn(&mut Planning<'_>, &mut NodeMerge<'_>, &str),
    },
}

struct NodeFieldSpec {
    key: &'static str,
    kind: NodeFieldKind,
}

fn always_valid(_planning: &mut Planning<'_>, _merge: &NodeMerge<'_>, _path: &str) -> bool {
    true
}

fn apply_kind(
    planning: &mut Planning<'_>,
    merge: &mut NodeMerge<'_>,
    path: &str,
    _before: Value,
    merged: Value,
) {
    let kind = merged.as_str().unwrap_or_default().to_owned();
    let has_tool = merge.now.tool.is_some() || matches!(&merge.wrote.tool, Some((_, Some(_))));
    let both_media =
        format::KINDS.contains(&kind.as_str()) && format::KINDS.contains(&merge.now.kind.as_str());
    match (has_tool, both_media) {
        (false, true) => {
            merge.ask.fields.insert(NODE_KIND.to_owned(), json!(kind));
            merge.changed.push(format!("kind {kind}"));
        }
        (true, _) => planning.told.error(
            path,
            format!("a node's tool makes its kind: {} is {}", merge.name, merge.now.kind),
        ),
        (false, false) => planning.told.error(
            path,
            format!(
                "{} is {}: a {} node can't become {kind}; make a new node",
                merge.name, merge.now.kind, merge.now.kind
            ),
        ),
    }
}

fn apply_asset_type(
    planning: &mut Planning<'_>,
    merge: &mut NodeMerge<'_>,
    path: &str,
    before: Value,
    merged: Value,
) {
    merge.ask.fields.insert(ASSET_TYPE.to_owned(), merged.clone());
    planning.change(path, before, merged);
    merge.changed.push(ASSET_TYPE.to_owned());
}

fn validate_approved(planning: &mut Planning<'_>, merge: &NodeMerge<'_>, path: &str) -> bool {
    let Some(&number) = merge.wrote.approved.present() else {
        return true;
    };
    let numbers: Vec<u32> = planning
        .lock
        .asset(merge.name)
        .into_iter()
        .flat_map(folder::Asset::succeeded_versions)
        .map(|version| version.number)
        .collect();
    let numbered = planning.lock.asset(merge.name).map_or(0, |held| held.numbered);
    let coming = number > numbered && (number - numbered) as usize <= merge.wrote.files.len();
    if !numbers.contains(&number) && !coming {
        let has = if numbers.is_empty() {
            "none".to_owned()
        } else {
            numbers.iter().map(u32::to_string).collect::<Vec<_>>().join(", ")
        };
        planning
            .told
            .error(path, format!("{} has no take {number}: it has {has}", merge.name));
        return false;
    }
    true
}

fn apply_approved(
    planning: &mut Planning<'_>,
    merge: &mut NodeMerge<'_>,
    path: &str,
    before: Value,
    merged: Value,
) {
    let number = merged.as_u64().and_then(|number| u32::try_from(number).ok());
    merge.approved = Some(number);
    planning.change(path, before, merged);
    merge.changed.push(
        number.map_or_else(|| "unapproved".to_owned(), |number| format!("approved {number}")),
    );
}

fn apply_attached_to(planning: &mut Planning<'_>, merge: &mut NodeMerge<'_>, path: &str) {
    let now_attached = planning
        .canvas
        .get(&name_key(merge.name))
        .and_then(|row| row.card.attached_to.clone());
    if let Some(next_attached) =
        planning.resolve_attached_to(merge.name, &merge.now.kind, &merge.wrote.attached_to)
        && next_attached != now_attached
    {
        merge.card.attached_to = Some(next_attached.clone());
        planning.change(path, json!(now_attached), json!(next_attached));
        merge.changed.push("attached_to".to_owned());
    }
}

fn apply_collapsed(planning: &mut Planning<'_>, merge: &mut NodeMerge<'_>, path: &str) {
    let Some(next_collapsed) = merge.wrote.collapsed else {
        return;
    };
    let now_collapsed = planning
        .canvas
        .get(&name_key(merge.name))
        .is_some_and(|row| row.card.collapsed);
    if next_collapsed && merge.now.kind != TEXT {
        planning.told.error(path, "only a text node can be collapsed");
    } else if next_collapsed != now_collapsed {
        merge.card.collapsed = Some(next_collapsed);
        planning.change(path, json!(now_collapsed), json!(next_collapsed));
        merge.changed.push("collapsed".to_owned());
    }
}

/// Declarative descriptor table for 3-way merging node fields in `Planning::existing`.
const NODE_FIELDS: &[NodeFieldSpec] = &[
    NodeFieldSpec {
        key: "kind",
        kind: NodeFieldKind::Scalar {
            crdt_key: NODE_KIND,
            extract_wrote: |w| w.kind.as_ref().map(|k| json!(k)),
            extract_view: |v| json!(v.kind),
            validate_wrote: always_valid,
            apply: apply_kind,
        },
    },
    NodeFieldSpec {
        key: ASSET_TYPE,
        kind: NodeFieldKind::Scalar {
            crdt_key: ASSET_TYPE,
            extract_wrote: |w| w.asset_type.as_option().map(|v| json!(v)),
            extract_view: |v| json!(v.asset_type),
            validate_wrote: always_valid,
            apply: apply_asset_type,
        },
    },
    NodeFieldSpec {
        key: "description",
        kind: NodeFieldKind::CrdtWords {
            text_node_only: false,
            extract_wrote: |w| w.description.as_deref(),
            extract_view: |v| Some(v.description.as_str()),
        },
    },
    NodeFieldSpec {
        key: TEXT,
        kind: NodeFieldKind::CrdtWords {
            text_node_only: true,
            extract_wrote: |w| w.text.as_deref(),
            extract_view: |v| v.text.as_deref(),
        },
    },
    NodeFieldSpec {
        key: "approved",
        kind: NodeFieldKind::Scalar {
            crdt_key: "approved",
            extract_wrote: |w| w.approved.as_option().map(|v| json!(v)),
            extract_view: |v| json!(v.approved),
            validate_wrote: validate_approved,
            apply: apply_approved,
        },
    },
    NodeFieldSpec {
        key: "attached_to",
        kind: NodeFieldKind::CardLayout {
            apply: apply_attached_to,
        },
    },
    NodeFieldSpec {
        key: "collapsed",
        kind: NodeFieldKind::CardLayout {
            apply: apply_collapsed,
        },
    },
];

/// What the plan reads, and what it says.
struct Planning<'a> {
    folder: &'a Folder,
    lock: &'a Lock,
    written: &'a Written,
    canvas: &'a BTreeMap<String, CardRow>,
    document: &'a Document,
    tools: &'a HashMap<String, Result<Tool, Error>>,
    /// Each rev of the file: the heads it stands for, and the boxes then.
    bases: &'a HashMap<String, (Vec<String>, Written)>,
    /// Every name the project and the file have, by key: what a mention can name.
    names: BTreeSet<String>,
    /// Canonical spelling for every name in the project and the file, by key.
    canonical_names: HashMap<String, String>,
    /// Nodes being attached in this apply batch (`node_key -> target_host_key`), preventing 2-hop chains within one batch.
    batch_attached: HashMap<String, String>,
    /// Name keys of nodes explicitly detached in this apply batch.
    batch_detached: BTreeSet<String>,
    /// What a file take imports, by its source: the field its bytes are.
    fields: &'a HashMap<String, &'static str>,
    force: bool,
    told: Told,
    changes: Vec<Changed>,
    conflicts: Vec<Conflict>,
    kept: Vec<Said>,
    /// What reads the presets of the tool whose block is being checked (`values::reads_of`).
    reads: values::Reads,
    /// Name of the node currently being checked in `checked_block`, so `<edit:self.N>` / `<first-frame:self.N>` resolve to `node.N`.
    node_name: String,
    /// First canonical `<edit:...>` target seen across the current node's prompt fields (`(canonical_key, written)`).
    edit_target: Option<(String, String)>,
    /// Declared `FieldType::Slot` fields on the tool currently being checked.
    tool_slots: Vec<ToolSlot>,
    /// First canonical `<slot:...>` target seen per single-value slot across the current node's prompt fields.
    slot_targets: HashMap<String, (String, String)>,
    /// Explicit non-null single-value slot targets present on the current node (`slot_field -> canonical_key`).
    explicit_slots: HashMap<String, String>,
}

impl Planning<'_> {
    fn tool(&mut self, path: &str, id: &str) -> Option<Tool> {
        match self.tools.get(id) {
            Some(Ok(tool)) => Some(tool.clone()),
            Some(Err(why)) => {
                let known = self.tools.iter().filter(|(_, read)| read.is_ok()).map(|(id, _)| id.as_str());
                let fix = node::near(id, known).map_or_else(String::new, |near| format!(": did you mean {near}?"));
                self.told.error(path, format!("{id} can't be read: {}{fix}", why.message));
                None
            }
            None => None,
        }
    }

    fn resolve_attached_to(&mut self, name: &str, kind: &str, mine: &FieldPresence<String>) -> Option<Option<String>> {
        let raw_host = match mine {
            FieldPresence::Absent => return None,
            FieldPresence::Null => return Some(None),
            FieldPresence::Present(host) => host,
        };
        let path = format!("{name}.attached_to");
        if kind != TEXT {
            self.told.error(path, "only a text node can attach to another node");
            return None;
        }
        let self_key = name_key(name);
        let host_key = name_key(raw_host);
        if host_key == self_key {
            self.told.error(path, "a text node can't attach to itself");
            return None;
        }
        let Some(canonical_host) = self.canonical_names.get(&host_key).cloned() else {
            let fix = node::near(raw_host, self.canonical_names.values().map(String::as_str))
                .map_or_else(String::new, |near| format!(": did you mean {near}?"));
            self.told.error(path, format!("there's no node called {raw_host} to attach to{fix}"));
            return None;
        };
        let host_is_attached = self.batch_attached.contains_key(&host_key)
            || (!self.batch_detached.contains(&host_key)
                && self.canvas.get(&host_key).is_some_and(|row| row.card.attached_to.is_some()));
        if host_is_attached {
            self.told.error(path, format!("{canonical_host} is already attached to another node; attach to its host instead"));
            return None;
        }
        let has_batch_child = self.batch_attached.iter().any(|(child, target)| child != &self_key && target == &self_key);
        let has_existing_child = self.canvas.iter().any(|(child, row)| {
            child != &self_key
                && row.card.attached_to.as_deref().is_some_and(|target| name_key(target) == self_key)
                && !self.batch_detached.contains(child)
                && !self.batch_attached.get(child).is_some_and(|new_target| new_target != &self_key)
        });
        if has_batch_child || has_existing_child {
            self.told.error(path, format!("{name} already has attached notes; detach them before attaching {name} to another node"));
            return None;
        }
        Some(Some(canonical_host))
    }

    fn plan(&mut self, wrote: &Wrote) -> Option<Planned> {
        let existing = self.written.get(&wrote.name);
        let held = existing.filter(|b| b.get("tool").and_then(Value::as_str).is_none_or(str::is_empty))
            .and_then(|b| ["character", "storyboard"].into_iter().find(|key| b.get(key).is_some()));
        if let Some(key) = wrote.editorial.as_ref().map(|(k, _)| *k).or(held) {
            if wrote.tool.is_some() || wrote.kind.as_deref().is_some_and(|k| k != "image")
                || !wrote.files.is_empty() || held.is_some_and(|old| old != key)
                || existing.is_some_and(|b| {
                    let view = nodes::view(b, self.lock, self.folder);
                    view.kind != "image" || view.tool.is_some()
                })
            {
                self.told.error(format!("{}.{key}", wrote.name), "use a separate image node with no tool or imported take");
                return None;
            }
        }
        match self.written.get(&wrote.name).cloned() {
            None => self.new_node(wrote),
            Some(boxed) => self.existing(wrote, boxed),
        }
    }

    /// A name the project doesn't have: a node made.
    fn new_node(&mut self, wrote: &Wrote) -> Option<Planned> {
        let name = &wrote.name;
        if let Err(why) = format::new_name(name) {
            self.told.error(name.as_str(), why.into_message());
            return None;
        }
        if let Some(rev) = &wrote.rev
            && self.bases.get(rev).is_some_and(|(_, then)| then.get(name).is_some())
        {
            self.told.error(name.as_str(), format!("deleted since its rev {rev}: take its rev out to make it anew"));
            return None;
        }
        let mut fields = Map::new();
        if let Some((key, value)) = &wrote.editorial {
            fields.insert((*key).to_owned(), value.clone());
        }
        if let Some(description) = wrote.description.as_ref().filter(|words| !words.trim().is_empty()) {
            fields.insert("description".to_owned(), json!(description));
        }
        if let Some(asset_type) = wrote.asset_type.present() {
            fields.insert(ASSET_TYPE.to_owned(), json!(asset_type));
        }
        if let Some(enhanced) = wrote.enhanced.as_ref().filter(|map| !map.is_empty()) {
            fields.insert(ENHANCED.to_owned(), format::enhanced_to_value(enhanced));
        }
        let approved = wrote.approved.present().copied();
        if approved.is_some_and(|number| number as usize > wrote.files.len()) {
            self.told.error(format!("{name}.approved"), format!("a new node's takes are its files: it has {}", wrote.files.len()));
        }
        let mut changed: Vec<String> = [
            (ASSET_TYPE, wrote.asset_type.is_present()),
            ("description", wrote.description.is_some()),
            (TEXT, wrote.text.is_some()),
            (ENHANCED, wrote.enhanced.as_ref().is_some_and(|map| !map.is_empty())),
        ].into_iter().filter(|(_, said)| *said).map(|(key, _)| key.to_owned()).collect();
        if let Some((key, _)) = &wrote.editorial {
            changed.push((*key).to_owned());
        }
        let (mut ask, element, kind) = match &wrote.tool {
            Some((id, None)) => {
                self.told.error(format!("{name}.{id}"), "null takes a tool off; a new node has none");
                return None;
            }
            Some((id, Some(block))) => {
                let (tool, kind) = if api::calcifer::tool::is_auto(id) {
                    let kind = match wrote.kind.as_deref() {
                        None => "image".to_owned(),
                        Some(k) if format::KINDS.contains(&k) => k.to_owned(),
                        Some(other) => {
                            self.told.error(format!("{name}.kind"), format!("{id} makes image, video or audio, not {other}"));
                            return None;
                        }
                    };
                    (api::calcifer::tool::auto_tool(&kind), kind)
                } else {
                    let tool = self.tool(&format!("{name}.{id}"), id)?;
                    let kind = node::kind_of(&tool.makes, Some(id)).to_owned();
                    if let Some(said) = wrote.kind.as_ref().filter(|said| **said != kind) {
                        self.told.error(format!("{name}.kind"), format!("{id} makes {kind}, not {said}"));
                    }
                    (tool, kind)
                };
                let empty = nodes::block(&Map::new(), Some(&tool));
                let asked = self.checked_block(name, id, &tool, block)?;
                let mut merged = empty.clone();
                merged.extend(asked);
                fields.extend(writes(&Map::new(), &empty, &merged, &tool));
                changed.push(id.clone());
                let media = if kind == "edit" { "video".to_owned() } else { tool.makes.clone() };
                (NewAsset { tool: id.clone(), name: Some(name.clone()), exact: true, fields, kind: Some(media), ..empty_ask() }, false, kind)
            }
            None => match (wrote.files.first(), wrote.kind.as_deref()) {
                (Some(first), kind) => {
                    let field = self.fields.get(first).copied();
                    if let (Some(field), Some(kind)) = (field, kind)
                        && field != kind
                    {
                        self.told.error(format!("{name}.kind"), format!("its file is {field}, not {kind}"));
                    }
                    let shown = field.or(kind).unwrap_or("image").to_owned();
                    (NewAsset { name: Some(name.clone()), exact: true, fields, ..empty_ask() }, true, shown)
                }
                (None, Some("edit")) => {
                    self.told.error(format!("{name}.kind"), "an edit's tool is cozy/edit: write its block, cozy/edit: {timeline: …}");
                    return None;
                }
                (None, Some(TEXT)) | (None, None) if wrote.text.is_some() || wrote.kind.is_some() => {
                    fields.insert(TEXT.to_owned(), json!(wrote.text.clone().unwrap_or_default()));
                    (NewAsset { name: Some(name.clone()), exact: true, fields, kind: Some(TEXT.to_owned()), ..empty_ask() }, false, TEXT.to_owned())
                }
                (None, Some(kind)) => {
                    if wrote.text.is_some() {
                        self.told.error(format!("{name}.text"), "only a text node has text");
                    }
                    fields.insert(NODE_KIND.to_owned(), json!(kind));
                    (NewAsset { name: Some(name.clone()), exact: true, fields, kind: Some(kind.to_owned()), ..empty_ask() }, false, kind.to_owned())
                }
                (None, None) => {
                    self.told.error(name.as_str(), "a new node needs a kind, a tool's block or a take's file");
                    return None;
                }
            },
        };
        let resolved_attach = self.resolve_attached_to(name, &kind, &wrote.attached_to).flatten();
        if wrote.collapsed == Some(true) && kind != TEXT {
            self.told.error(format!("{name}.collapsed"), "only a text node can be collapsed");
        }
        let collapsed = wrote.collapsed.unwrap_or(false) && kind == TEXT;
        if resolved_attach.is_some() || collapsed {
            let (x, y) = resolved_attach
                .as_deref()
                .and_then(|host| self.canvas.get(&name_key(host)))
                .map_or((0.0, 0.0), |row| (row.card.x + row.card.w.unwrap_or(240.0) + 16.0, row.card.y));
            ask.at = Some(Card {
                x,
                y,
                w: Some(240.0),
                attached_to: resolved_attach.clone(),
                collapsed,
            });
        }
        changed.extend((1..=wrote.files.len()).map(|number| format!("take {number}")));
        if resolved_attach.is_some() {
            changed.push("attached_to".to_owned());
        }
        if collapsed {
            changed.push("collapsed".to_owned());
        }
        // As kubectl diff shows an object made: its name and kind, then each field it sets on a line of its own.
        self.changes.push(Changed { path: name.clone(), before: Value::Null, after: json!({"kind": kind}) });
        if !ask.tool.is_empty() {
            self.changes.push(Changed { path: format!("{name}.tool"), before: Value::Null, after: json!(ask.tool) });
        }
        for (field, value) in ask.fields.iter().filter(|(field, _)| *field != NODE_KIND) {
            self.changes.push(Changed { path: format!("{name}.{field}"), before: Value::Null, after: value.clone() });
        }
        if let Some(host) = &resolved_attach {
            self.changes.push(Changed { path: format!("{name}.attached_to"), before: Value::Null, after: json!(host) });
        }
        if collapsed {
            self.changes.push(Changed { path: format!("{name}.collapsed"), before: Value::Null, after: json!(true) });
        }
        for number in 1..=wrote.files.len() {
            self.changes.push(Changed { path: format!("{name}.takes.{}", number - 1), before: Value::Null, after: json!(format!("take {number}, from its file")) });
        }
        Some(Planned { name: name.clone(), did: "created", changed, write: Some(Write::New { ask, element, files: wrote.files.clone(), approved }), on: None })
    }

    /// A node the project has: merged against its rev.
    fn existing(&mut self, wrote: &Wrote, boxed: Boxed) -> Option<Planned> {
        let name = boxed.name.clone();
        let now = nodes::view(&boxed, self.lock, self.folder);
        let tool_now = now.tool.as_ref().and_then(|id| {
            if api::calcifer::tool::is_auto(id) {
                Some(api::calcifer::tool::auto_tool(&now.kind))
            } else {
                self.tools.get(id).and_then(|read| read.as_ref().ok()).cloned()
            }
        });
        let Some(rev) = &wrote.rev else {
            if wrote.says() && !self.same_as(wrote, &now, tool_now.as_ref()) {
                self.told.error(name.as_str(), format!("no rev; run `cozy get {name}` first"));
                return None;
            }
            return Some(Planned { name, did: "unchanged", changed: vec![], write: None, on: Some(boxed) });
        };
        let (heads, then) = self.bases.get(rev)?;
        let Some(was) = then.boxes.iter().find(|held| held.id == boxed.id).map(|held| nodes::view(held, self.lock, self.folder)) else {
            self.told.error(name.as_str(), format!("not in the project at its rev {rev}: run `cozy get {name}` and edit that"));
            return None;
        };
        let heads = heads.clone();
        let mut merge = NodeMerge {
            name: &name,
            rev,
            wrote,
            was: &was,
            now: &now,
            heads: &heads,
            ask: AssetPatch { fields: Map::new(), tool: None, typed: None },
            changed: vec![],
            approved: None,
            card: CardChange::default(),
        };
        for spec in NODE_FIELDS {
            self.merge_node_field(spec, &mut merge);
        }
        let NodeMerge { mut ask, mut changed, approved, card: card_change, .. } = merge;
        let path = |key: &str| format!("{name}.{key}");
        if let Some((key, mine)) = &wrote.editorial {
            let base = was.fields.get(*key).unwrap_or(&Value::Null);
            let theirs = now.fields.get(*key).unwrap_or(&Value::Null);
            self.kept(&path(key), mine, base, theirs, &name, Some(key), rev);
            if let Some(merged) = self.scalar(&path(key), mine, base, theirs, rev, &name, Some(key))
                && merged != *theirs
            {
                self.change(&path(key), theirs.clone(), merged.clone());
                ask.fields.insert((*key).to_owned(), merged);
                changed.push((*key).to_owned());
            }
        }
        if let Some((id, block)) = &wrote.tool {
            self.tool_block(&name, id, block.as_ref(), &was, &now, &heads, rev, &mut ask, &mut changed);
        }
        if let Some(mine_map) = &wrote.enhanced {
            let keys: BTreeSet<&String> = mine_map
                .keys()
                .chain(was.enhanced.keys())
                .chain(now.enhanced.keys())
                .collect();
            let mut merged_map: BTreeMap<String, EnhancedPrompt> = BTreeMap::new();
            for model_key in keys {
                let mine_ep = mine_map.get(model_key);
                let was_ep = was.enhanced.get(model_key);
                let now_ep = now.enhanced.get(model_key);
                let mut merged_ep = EnhancedPrompt::default();
                for (sub, mine_val, was_val, now_val) in [
                    (
                        "prompt",
                        mine_ep.and_then(EnhancedPrompt::prompt_non_empty).unwrap_or(""),
                        was_ep.and_then(EnhancedPrompt::prompt_non_empty).unwrap_or(""),
                        now_ep.and_then(EnhancedPrompt::prompt_non_empty).unwrap_or(""),
                    ),
                    (
                        "negative_prompt",
                        mine_ep.and_then(EnhancedPrompt::negative_non_empty).unwrap_or(""),
                        was_ep.and_then(EnhancedPrompt::negative_non_empty).unwrap_or(""),
                        now_ep.and_then(EnhancedPrompt::negative_non_empty).unwrap_or(""),
                    ),
                ] {
                    let leaf_path = format!("{name}.{ENHANCED}.{model_key}.{sub}");
                    let crdt_at = format!("{ENHANCED}.{model_key}.{sub}");
                    self.kept(&leaf_path, &json!(mine_val), &json!(was_val), &json!(now_val), &name, Some(ENHANCED), rev);
                    let merged_str = self
                        .words(&leaf_path, &now.id, &crdt_at, &heads, rev, &name, was_val, mine_val, now_val)
                        .unwrap_or_else(|| now_val.to_owned());
                    if canonical(&json!(merged_str)) != canonical(&json!(now_val)) {
                        self.change(&leaf_path, json!(now_val), json!(merged_str));
                        changed.push(format!("{ENHANCED}.{model_key}.{sub}"));
                    }
                    if !merged_str.trim().is_empty() {
                        let trimmed = merged_str.trim_end().to_owned();
                        if sub == "prompt" {
                            merged_ep.prompt = Some(trimmed);
                        } else {
                            merged_ep.negative_prompt = Some(trimmed);
                        }
                    }
                }
                // Which text the box shows, and what its draft was written from: the file's when it changed them, else the project's.
                let active = |ep: Option<&EnhancedPrompt>| ep.is_some_and(|ep| ep.active);
                let basis = |ep: Option<&EnhancedPrompt>| ep.and_then(|ep| ep.basis.clone());
                merged_ep.active = if active(mine_ep) != active(was_ep) { active(mine_ep) } else { active(now_ep) };
                merged_ep.basis = if basis(mine_ep) != basis(was_ep) { basis(mine_ep) } else { basis(now_ep) };
                if !merged_ep.is_empty() || merged_ep.active {
                    merged_map.insert(model_key.clone(), merged_ep);
                }
            }
            let merged_val = format::enhanced_to_value(&merged_map);
            let now_val = format::enhanced_to_value(&now.enhanced);
            if canonical(&merged_val) != canonical(&now_val) {
                ask.fields.insert(
                    ENHANCED.to_owned(),
                    if merged_map.is_empty() { Value::Null } else { merged_val },
                );
            }
        }
        // A new frame rate moves an Edit's points, as its write will (`Written::set`): each said with the rest.
        let mut asked = ask.fields.clone();
        if let Some(tool) = &ask.tool {
            asked.insert("tool".to_owned(), json!(tool));
        }
        if let Some(timeline) = super::tools::retimed_timeline(&boxed.map(), &asked) {
            for (at, before, after) in leaves("timeline", now.fields.get("timeline").unwrap_or(&Value::Null), &timeline) {
                self.change(&path(&at), before, after);
                changed.push(at);
            }
        }
        let numbered = self.lock.asset(&name).map_or(0, |held| held.numbered);
        for (at, _) in wrote.files.iter().enumerate() {
            changed.push(format!("take {}", numbered as usize + at + 1));
        }
        if !wrote.files.is_empty() {
            self.change(&path("takes"), Value::Null, json!(wrote.files.len()));
        }
        if !wrote.takes.is_empty() {
            let shown = nodes::takes(&name, self.lock, &self.folder.dir, &[]);
            let listed = |take: &Value| shown.iter().any(|held| take.get("number").and_then(Value::as_u64) == held.number.map(u64::from)
                && take.get("file").is_none_or(|file| file.as_str() == held.file.as_deref()));
            if !wrote.takes.iter().all(listed) {
                self.told.notes.push(Said::new(path("takes"), "a take's own fields are read-only, and leaving one out deletes nothing: left as they are"));
            }
        }
        let card = (!card_change.is_empty()).then_some(card_change);
        let write = (!ask.fields.is_empty() || ask.tool.is_some() || approved.is_some() || card.is_some() || !wrote.files.is_empty())
            .then(|| Write::Edit { ask, approved, files: wrote.files.clone(), card });
        let did = if write.is_some() { "configured" } else { "unchanged" };
        Some(Planned { name, did, changed, write, on: Some(boxed) })
    }

    fn merge_node_field(&mut self, spec: &NodeFieldSpec, merge: &mut NodeMerge<'_>) {
        let field_path = format!("{}.{}", merge.name, spec.key);
        match spec.kind {
            NodeFieldKind::Scalar {
                crdt_key,
                extract_wrote,
                extract_view,
                validate_wrote,
                apply,
            } => {
                let Some(mine) = extract_wrote(merge.wrote) else {
                    return;
                };
                if !validate_wrote(self, merge, &field_path) {
                    return;
                }
                let base = extract_view(merge.was);
                let theirs = extract_view(merge.now);
                self.kept(&field_path, &mine, &base, &theirs, merge.name, Some(crdt_key), merge.rev);
                if let Some(merged) =
                    self.scalar(&field_path, &mine, &base, &theirs, merge.rev, merge.name, Some(crdt_key))
                    && merged != theirs
                {
                    apply(self, merge, &field_path, theirs, merged);
                }
            }
            NodeFieldKind::CrdtWords {
                text_node_only,
                extract_wrote,
                extract_view,
            } => {
                let Some(mine) = extract_wrote(merge.wrote) else {
                    return;
                };
                let Some(now_words) = extract_view(merge.now) else {
                    if text_node_only {
                        self.told.error(field_path, "only a text node has text");
                    }
                    return;
                };
                let was_words = extract_view(merge.was).unwrap_or_default();
                self.kept(
                    &field_path,
                    &json!(mine),
                    &json!(was_words),
                    &json!(now_words),
                    merge.name,
                    Some(spec.key),
                    merge.rev,
                );
                if let Some(words) = self.words(
                    &field_path,
                    &merge.now.id,
                    spec.key,
                    merge.heads,
                    merge.rev,
                    merge.name,
                    was_words,
                    mine,
                    now_words,
                ) && canonical(&json!(words)) != canonical(&json!(now_words))
                {
                    merge.ask.fields.insert(spec.key.to_owned(), json!(words));
                    self.change(&field_path, json!(now_words), json!(words));
                    merge.changed.push(spec.key.to_owned());
                }
            }
            NodeFieldKind::CardLayout { apply } => {
                apply(self, merge, &field_path);
            }
        }
    }

    /// Whether what `wrote` says of a node with no rev is what it holds now: then it changes nothing.
    fn same_as(&self, wrote: &Wrote, now: &View, tool: Option<&Tool>) -> bool {
        let words = |mine: &Option<String>, now: &str| mine.as_ref().is_none_or(|mine| canonical(&json!(mine)) == canonical(&json!(now)));
        let block = match &wrote.tool {
            None => true,
            Some((id, Some(block))) if Some(id) == now.tool.as_ref() => {
                let held = nodes::block(&now.fields, tool);
                block.iter().all(|(key, value)| held.get(key).is_some_and(|held| canonical(held) == canonical(value)))
            }
            Some(_) => false,
        };
        let current_card = self.canvas.get(&name_key(&now.name)).map(|row| &row.card);
        let now_attached = current_card.and_then(|card| card.attached_to.as_deref());
        let now_collapsed = current_card.is_some_and(|card| card.collapsed);
        let same_attached = wrote.attached_to.as_option().is_none_or(|mine| match (mine.map(String::as_str), now_attached) {
            (Some(a), Some(b)) => name_key(a) == name_key(b),
            (None, None) => true,
            _ => false,
        });
        let same_collapsed = wrote.collapsed.is_none_or(|flag| flag == now_collapsed);
        wrote.kind.as_ref().is_none_or(|kind| *kind == now.kind)
            && wrote.editorial.as_ref().is_none_or(|(key, mine)| now.fields.get(*key) == Some(mine))
            && wrote.asset_type.as_option().is_none_or(|asset_type| asset_type == now.asset_type.as_ref())
            && words(&wrote.description, &now.description)
            && words(&wrote.text, now.text.as_deref().unwrap_or_default())
            && same_attached
            && same_collapsed
            && wrote.enhanced.as_ref().is_none_or(|mine| {
                canonical(&format::enhanced_to_value(mine)) == canonical(&format::enhanced_to_value(&now.enhanced))
            })
            && block
            && wrote.approved.as_option().is_none_or(|approved| approved.copied() == now.approved)
            && wrote.files.is_empty()
    }

    /// The tool block of the file against the box's then and now.
    #[allow(clippy::too_many_arguments)]
    fn tool_block(&mut self, name: &str, id: &str, block: Option<&Map<String, Value>>, was: &View, now: &View, heads: &[String], rev: &str, ask: &mut AssetPatch, changed: &mut Vec<String>) {
        let path = format!("{name}.{id}");
        let same_tool = |a: Option<&String>| a.is_some_and(|a| node::plain(a) == node::plain(id) || a == id);
        let Some(block) = block else {
            // Null: the tool off, if it's the one it has.
            match (same_tool(now.tool.as_ref()), same_tool(was.tool.as_ref())) {
                (true, _) => {
                    ask.tool = Some(String::new());
                    self.change(&path, json!(id), Value::Null);
                    changed.push(format!("{id} off"));
                }
                (false, true) => self.told.error(path, format!("its tool is {} since its rev {rev}: run `cozy get {name}` and edit that", now.tool.as_deref().unwrap_or("none"))),
                (false, false) => self.told.error(path, format!("{name} has no tool {id} to take off")),
            }
            return;
        };
        // A tool that can't be read: a block that says what the box holds asks nothing of it.
        if self.tools.get(id).is_some_and(Result::is_err) && same_tool(now.tool.as_ref()) {
            let held = nodes::block(&now.fields, None);
            if block.iter().all(|(key, value)| held.get(key).is_some_and(|held| canonical(held) == canonical(value)) || (value.is_null() || value == &json!([])) && !held.contains_key(key)) {
                return;
            }
        }
        let Some(tool) = (if api::calcifer::tool::is_auto(id) {
            let kind = if format::KINDS.contains(&now.kind.as_str()) { now.kind.as_str() } else { "image" };
            Some(api::calcifer::tool::auto_tool(kind))
        } else {
            self.tool(&path, id)
        }) else { return };
        let mine_tool = !same_tool(was.tool.as_ref());
        let theirs_tool = was.tool != now.tool;
        if !mine_tool && theirs_tool {
            // The project changed its tool since: the file's block is of the one it had.
            let held = nodes::block(&was.fields, Some(&tool));
            let untouched = block.iter().all(|(key, value)| held.get(key).is_some_and(|held| canonical(held) == canonical(value)));
            if !untouched {
                self.told.error(path, format!("its tool is {} since its rev {rev}: run `cozy get {name}` and edit that", now.tool.as_deref().unwrap_or("none")));
            }
            return;
        }
        if mine_tool {
            if theirs_tool && !same_tool(now.tool.as_ref()) {
                self.told.error(path, format!("its tool is {} since its rev {rev}: run `cozy get {name}` and edit that", now.tool.as_deref().unwrap_or("none")));
                return;
            }
            if api::calcifer::tool::is_auto(id) {
                if !format::KINDS.contains(&now.kind.as_str()) && !(now.kind == TEXT && now.tool.is_none()) {
                    self.told.error(path, format!("{id} makes image, video or audio: {name} is {}; put it on a new node that mentions <{name}>", now.kind));
                    return;
                }
            } else {
                let kind = node::kind_of(&tool.makes, Some(id));
                if kind != now.kind && !(now.kind == TEXT && now.tool.is_none()) {
                    self.told.error(path, format!("{id} makes {kind}: {name} is {}; put it on a new node that mentions <{name}>", now.kind));
                    return;
                }
            }
            // A new tool: its block as written, over its defaults.
            let Some(asked) = self.checked_block(name, id, &tool, block) else { return };
            let empty = nodes::block(&Map::new(), Some(&tool));
            let mut merged = empty.clone();
            merged.extend(asked);
            ask.tool = Some(id.to_owned());
            ask.fields.extend(writes(&Map::new(), &empty, &merged, &tool));
            self.change(&format!("{name}.tool"), json!(now.tool), json!(id));
            changed.push(id.to_owned());
            return;
        }
        // The same tool: field by field.
        let Some(asked) = self.checked_block(name, id, &tool, block) else { return };
        let (then, held) = (nodes::block(&was.fields, Some(&tool)), nodes::block(&now.fields, Some(&tool)));
        let mut merged = held.clone();
        for (key, mut mine) in asked {
            let field = tool.fields.iter().find(|field| field.field == key);
            let at = format!("{name}.{key}");
            let mut base = then.get(&key).cloned().unwrap_or(Value::Null);
            let mut theirs = held.get(&key).cloned().unwrap_or(Value::Null);
            if field.is_some_and(|f| f.ty == FieldType::Timeline) && mine != base && theirs != base && mine != theirs {
                match timeline::align(&mut mine, &mut base, &mut theirs, |read| self.canonical_mention_key(read)) {
                    Ok(true) => self.kept.push(Said::new(&at, format!("the project's clip order since {rev} stands"))),
                    Ok(false) => {}
                    Err(why) => {
                        self.conflict(&at, mine.clone(), theirs, name, Some(&key), rev);
                        if self.force {
                            merged.insert(key, mine);
                        } else {
                            self.told.warn(&at, format!("{why}. Run `cozy get {name}` and reapply your changes to the current timeline."));
                        }
                        continue;
                    }
                }
            }
            self.kept(&at, &mine, &base, &theirs, name, Some(&key), rev);
            let text = Text { id: &now.id, heads, at: key.clone() };
            let value = self.merge(&at, &mine, &base, &theirs, field, &text, rev, name, &key);
            merged.insert(key, value);
        }
        for (key, value) in &merged {
            let before = held.get(key).cloned().unwrap_or(Value::Null);
            for (at, before, after) in leaves(key, &before, value) {
                self.change(&format!("{name}.{at}"), before, after);
                changed.push(at);
            }
        }
        ask.fields.extend(writes(&now.fields, &held, &merged, &tool));
    }

    /// Each key of `block` known to `tool` (or held by its box), its value checked and fixed where it can be.
    fn checked_block(&mut self, name: &str, id: &str, tool: &Tool, block: &Map<String, Value>) -> Option<Map<String, Value>> {
        let errors = self.told.errors.len();
        let held = self.written.get(name).map(|boxed| nodes::block(&nodes::view(boxed, self.lock, self.folder).fields, Some(tool))).unwrap_or_default();
        let tags = self.lock.reserved.get(&format::plain_tool(id, self.folder)).cloned().unwrap_or_default();
        let slots = node::model_slots(tool);
        self.reads = values::reads_of(id);
        self.node_name = name.to_owned();
        self.edit_target = None;
        self.tool_slots = tool
            .fields
            .iter()
            .filter(|field| field.ty == FieldType::Slot)
            .map(|field| ToolSlot { field: field.field.clone(), accept: field.accept.clone(), multiple: field.multiple })
            .collect();
        self.slot_targets.clear();
        self.explicit_slots.clear();
        for field in tool.fields.iter().filter(|field| field.ty == FieldType::Slot && !field.multiple) {
            let effective = match block.get(&field.field) {
                Some(Value::Null) => None,
                Some(val) => Some(val),
                None => held.get(&field.field).filter(|val| !val.is_null()),
            };
            if let Some(raw) = effective.and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
                let canonical = graph::mentions(raw)
                    .first()
                    .and_then(|inner| graph::mention(inner))
                    .map(|read| self.canonical_mention_key(&read))
                    .unwrap_or_else(|| raw.to_owned());
                self.explicit_slots.insert(field.field.clone(), canonical);
            }
        }
        let retired_reason = |key: &str| {
            super::binder::retired_option_reason(id, key)
                .or_else(|| api::builtins::retired_field_reason(id, key))
                .or_else(|| {
                    (api::calcifer::tool::is_auto(id) && key == "instructions")
                        .then(|| "The `instructions` field is retired; use `prompt` instead.".to_owned())
                })
        };
        let mut checked = Map::new();
        // Bind prompts in declaration order, as the render binder does. JSON
        // map iteration may be lexical or insertion-ordered depending on
        // enabled features. The second edit target must be the same in both.
        for field in &tool.fields {
            if retired_reason(&field.field).is_some() {
                continue;
            }
            let Some(value) = block.get(&field.field) else { continue };
            if let Some(value) = self.value(&format!("{name}.{}", field.field), field, value, &tags) {
                checked.insert(field.field.clone(), value);
            }
        }
        for (key, value) in block {
            let path = format!("{name}.{key}");
            // Check retired fields BEFORE the `held.contains_key` branch so `cozy apply`
            // refuses new writes to held retired fields (`instructions`, `summary`, `beats`,
            // `soundscape`, `music`, etc.) while still allowing explicit `null` to clear them.
            if let Some(reason) = retired_reason(key) {
                if value.is_null() && held.contains_key(key) {
                    checked.insert(key.clone(), Value::Null);
                } else {
                    self.told.error(path, reason);
                }
            } else if tool.fields.iter().any(|field| field.field == *key) {
                continue;
            } else if slots.iter().any(|(slot, _)| slot == key) || (held.contains_key(key) && *key != node::LORAS) {
                match value {
                    Value::String(_) | Value::Null => drop(checked.insert(key.clone(), value.clone())),
                    Value::Object(slot) if slot.get("ref").is_some_and(Value::is_string) => drop(checked.insert(key.clone(), value.clone())),
                    other if held.contains_key(key) => drop(checked.insert(key.clone(), other.clone())),
                    other => self.told.error(path, format!("a model, [org/]name@release, not {other}")),
                }
            } else if key == node::LORAS {
                match lora_list(value) {
                    Ok(list) => drop(checked.insert(key.clone(), list)),
                    Err(why) => self.told.error(path, why),
                }
            } else {
                let known = tool.fields.iter().map(|field| field.field.as_str()).chain(slots.iter().map(|(slot, _)| slot.as_str())).chain([node::LORAS]);
                let fix = node::near(key, known).map_or_else(String::new, |near| format!(". Did you mean {near}?"));
                self.told.error(path, format!("{id} has no field {key}{fix}"));
            }
        }
        (self.told.errors.len() == errors).then_some(checked)
    }

    /// `value` of `field` as the file writes it, checked: out of its range clamped, said; what can't be one of it refused.
    fn value(&mut self, path: &str, field: &ToolField, value: &Value, tags: &[String]) -> Option<Value> {
        if value.is_null() {
            return Some(Value::Null);
        }
        match field.ty {
            // A value alone, as the asset PATCH checks it too (`values::checked`); a prompt's mentions are the plan's.
            FieldType::Words | FieldType::Prompt | FieldType::Toggle | FieldType::Number | FieldType::Choice | FieldType::Shape | FieldType::Seed => {
                match values::checked(field, value, self.reads) {
                    Ok((kept, said)) => {
                        said.into_iter().for_each(|line| self.told.warn(path, line));
                        if field.ty == FieldType::Prompt && let Some(text) = kept.as_str() {
                            self.mentions(path, text, tags, true);
                        }
                        Some(kept)
                    }
                    Err(why) => {
                        self.told.error(path, why);
                        None
                    }
                }
            }
            FieldType::Slot => {
                let one = |planning: &mut Self, at: &str, item: &Value| match item.as_str().filter(|said| {
                    said.strip_prefix('<')
                        .and_then(|s| s.strip_suffix('>'))
                        .and_then(graph::mention)
                        .filter(|m| m.role.is_reference())
                        .is_some()
                }) {
                    Some(said) => {
                        planning.mentions(at, said, tags, false);
                        true
                    }
                    None => {
                        planning.told.error(at, format!("a mention of a{} {} node, <name> or <name.N>, not {item}", if matches!(field.accept.as_deref(), Some("image" | "audio")) { "n" } else { "" }, field.accept.as_deref().unwrap_or("media")));
                        false
                    }
                };
                match (field.multiple, value) {
                    (true, Value::Array(items)) => {
                        let mut good = true;
                        for (at, item) in items.iter().enumerate() {
                            good &= one(self, &format!("{path}.{at}"), item);
                        }
                        good.then(|| value.clone())
                    }
                    (true, item) => one(self, path, item).then(|| json!([item])),
                    (false, item) => one(self, path, item).then(|| item.clone()),
                }
            }
            FieldType::Group => {
                let row = |planning: &mut Self, at: &str, row: &Value| -> Option<Value> {
                    let Value::Object(members) = row else {
                        planning.told.error(at, format!("a mapping of {}, not {row}", or_list(&field.members.iter().map(|member| member.field.clone()).collect::<Vec<_>>())));
                        return None;
                    };
                    let mut checked = Map::new();
                    let mut good = true;
                    let mut ordered: Vec<_> = members.iter().collect();
                    ordered.sort_by_key(|(key, _)| field.members.iter().position(|member| member.field == **key).unwrap_or(usize::MAX));
                    for (key, value) in ordered {
                        let at = format!("{at}.{key}");
                        match field.members.iter().find(|member| member.field == *key) {
                            Some(member) => match planning.value(&at, member, value, tags) {
                                Some(value) => drop(checked.insert(key.clone(), value)),
                                None => good = false,
                            },
                            None => {
                                let fix = node::near(key, field.members.iter().map(|member| member.field.as_str())).map_or_else(String::new, |near| format!(". Did you mean {near}?"));
                                planning.told.error(at, format!("{} has no field {key}{fix}", field.field));
                                good = false;
                            }
                        }
                    }
                    good.then_some(Value::Object(checked))
                };
                match (field.list, value) {
                    (true, Value::Array(rows)) => {
                        if let Some(min) = field.min_items.filter(|min| (rows.len() as u64) < *min) {
                            self.told.error(path, format!("at least {min}, not {}", rows.len()));
                            return None;
                        }
                        let mut rows = rows.clone();
                        if let Some(max) = field.max_items.filter(|max| rows.len() as u64 > *max) {
                            self.told.warn(path, format!("at most {max}, so the first {max} of {}", rows.len()));
                            rows.truncate(max as usize);
                        }
                        let checked: Vec<Option<Value>> = rows.iter().enumerate().map(|(at, item)| row(self, &format!("{path}.{at}"), item)).collect();
                        checked.into_iter().collect::<Option<Vec<_>>>().map(Value::Array)
                    }
                    (true, other) => {
                        self.told.error(path, format!("a list, not {other}"));
                        None
                    }
                    (false, value) => row(self, path, value),
                }
            }
            FieldType::Timeline => {
                for mention in graph::mentions_in(value) {
                    self.mention(path, &mention, tags, false);
                }
                Some(value.clone())
            }
        }
    }

    fn slot_spec(&self, slot_key: &str) -> Option<&ToolSlot> {
        self.tool_slots.iter().find(|slot| graph::slot_field_key(&slot.field) == slot_key)
    }

    fn canonical_mention_key(&self, read: &graph::Mention<'_>) -> String {
        let resolved = if name_key(read.name) == graph::SELF && read.version.is_some() && !self.node_name.is_empty() {
            name_key(&self.node_name)
        } else {
            name_key(read.name)
        };
        read.spelled(&resolved)
    }

    /// Each `<name>` in `text` that names nothing: warned, and Cozy continues without it at render time.
    fn mentions(&mut self, path: &str, text: &str, tags: &[String], prompt: bool) {
        for raw in graph::bracketed(text) {
            match graph::malformed_role(raw) {
                Some(graph::MentionRole::Edit) => {
                    self.told.error(path, format!("<{raw}> is not a valid edit mention; write <edit:name>."));
                    continue;
                }
                Some(graph::MentionRole::Slot(prefix)) if prompt => {
                    let slot_key = graph::slot_field_key(prefix);
                    if self.slot_spec(&slot_key).is_some() || raw.ends_with(':') {
                        self.told.error(path, format!("<{raw}> is not a valid slot mention; write <{prefix}:name>."));
                        continue;
                    }
                }
                _ => {}
            }
            if graph::mention(raw).is_some() {
                self.mention(path, raw, tags, prompt);
            }
        }
    }

    fn mention(&mut self, path: &str, mention: &str, tags: &[String], prompt: bool) {
        let Some(read) = graph::mention(mention) else { return };
        if prompt {
            match read.role {
                graph::MentionRole::Edit => {
                    let canonical = self.canonical_mention_key(&read);
                    match &self.edit_target {
                        None => self.edit_target = Some((canonical, mention.to_owned())),
                        Some((first_key, first_written)) if *first_key != canonical => {
                            self.told.error(
                                path,
                                format!(
                                    "only one asset can be edited per run (already editing <{first_written}>, cannot also edit <{mention}>); use `<{}>` for additional references",
                                    read.spelled(read.name)
                                ),
                            );
                        }
                        _ => {}
                    }
                }
                graph::MentionRole::Slot(raw_prefix) => {
                    let slot_key = graph::slot_field_key(raw_prefix);
                    let spec = self.slot_spec(&slot_key).map(|s| (s.field.clone(), s.accept.clone(), s.multiple));
                    match spec {
                        None => {
                            let avail = if self.tool_slots.is_empty() {
                                String::new()
                            } else {
                                let names: Vec<String> = self.tool_slots.iter().map(|s| format!("`{}`", s.field)).collect();
                                format!(" (available slots: {})", names.join(", "))
                            };
                            self.told.error(path, format!("<{mention}> cannot bind here: this tool has no `{slot_key}` slot{avail}"));
                        }
                        Some((field, accept, multiple)) => {
                            let canonical = self.canonical_mention_key(&read);
                            if !multiple {
                                match self.slot_targets.get(&field) {
                                    None => {
                                        self.slot_targets.insert(field.clone(), (canonical.clone(), mention.to_owned()));
                                    }
                                    Some((first_key, first_written)) if *first_key != canonical => {
                                        self.told.error(
                                            path,
                                            format!(
                                                "only one asset can bind to `{field}` per run (already bound <{first_written}>, cannot also bind <{mention}>)"
                                            ),
                                        );
                                    }
                                    _ => {}
                                }
                                if let Some(explicit_key) = self.explicit_slots.get(&field)
                                    && *explicit_key != canonical
                                {
                                    self.told.error(path, format!("`{field}` is already set explicitly and conflicts with <{mention}>"));
                                }
                            }
                            if read.span.is_none()
                                && read.part.is_none()
                                && let Some(expected) = accept.as_deref().filter(|kind| *kind != "file")
                                && let Some(boxed) = self.written.get(read.name)
                            {
                                let actual = nodes::view(boxed, self.lock, self.folder).kind;
                                if actual != expected {
                                    self.told.error(path, format!("<{mention}> is {actual}, but `{field}` requires {expected}"));
                                }
                            }
                        }
                    }
                }
                graph::MentionRole::Reference => {}
            }
        }
        let key = name_key(read.name);
        if key == graph::SELF || self.names.contains(&key) || tags.iter().any(|tag| name_key(tag) == key) {
            return;
        }
        let known = self.written.boxes.iter().map(|held| held.name.as_str());
        let fix = node::near(read.name, known)
            .map_or_else(String::new, |near| format!(": did you mean <{}{near}{}>?", read.written_prefix(), read.suffix(mention)));
        self.told.warn(path, format!("<{mention}> names nothing in the project{fix}; Cozy will warn and continue without it"));
    }

    /// A value both sides may have changed: the file's, the rev's and the project's now, merged. Where they conflict, said, the
    /// project's stands, or with `--force-conflicts` the file's.
    #[allow(clippy::too_many_arguments)]
    fn merge(&mut self, path: &str, mine: &Value, base: &Value, theirs: &Value, field: Option<&ToolField>, text: &Text, rev: &str, name: &str, top: &str) -> Value {
        let same = |a: &Value, b: &Value| canonical(a) == canonical(b);
        if same(mine, base) {
            return theirs.clone();
        }
        if same(theirs, base) || same(mine, theirs) {
            return mine.clone();
        }
        let ty = field.map(|field| field.ty);
        match (mine, base, theirs) {
            (Value::String(mine), Value::String(base), Value::String(theirs)) if matches!(ty, Some(FieldType::Words | FieldType::Prompt)) => {
                json!(self.words(path, text.id, &text.at, text.heads, rev, name, base, mine, theirs).unwrap_or_else(|| theirs.clone()))
            }
            (Value::Object(mine), Value::Object(base), Value::Object(theirs)) => {
                let mut merged = theirs.clone();
                for (key, value) in mine {
                    let member = field.and_then(|field| field.members.iter().find(|member| member.field == *key));
                    let at = Text { id: text.id, heads: text.heads, at: format!("{}.{key}", text.at) };
                    let value = self.merge(&format!("{path}.{key}"), value, base.get(key).unwrap_or(&Value::Null), theirs.get(key).unwrap_or(&Value::Null), member, &at, rev, name, top);
                    merged.insert(key.clone(), value);
                }
                Value::Object(merged)
            }
            (Value::Array(mine), Value::Array(base), Value::Array(theirs)) => {
                // Lists of groups match by element: a row added meanwhile stays.
                let mut merged = vec![];
                for at in 0..mine.len().max(base.len()).max(theirs.len()) {
                    let row = Text { id: text.id, heads: text.heads, at: format!("{}.{at}", text.at) };
                    let at_path = format!("{path}.{at}");
                    match (mine.get(at), base.get(at), theirs.get(at)) {
                        (Some(mine), Some(base), Some(theirs)) => merged.push(self.merge(&at_path, mine, base, theirs, field, &row, rev, name, top)),
                        (None, Some(base), Some(theirs)) if !same(base, theirs) => {
                            self.conflict(&at_path, Value::Null, theirs.clone(), name, Some(top), rev);
                            if !self.force { merged.push(theirs.clone()); }
                        }
                        (Some(mine), Some(base), None) if !same(mine, base) => {
                            self.conflict(&at_path, mine.clone(), Value::Null, name, Some(top), rev);
                            if self.force { merged.push(mine.clone()); }
                        }
                        (Some(mine), None, Some(theirs)) if !same(mine, theirs) => {
                            self.conflict(&at_path, mine.clone(), theirs.clone(), name, Some(top), rev);
                            merged.push(if self.force { mine.clone() } else { theirs.clone() });
                        }
                        (Some(mine), None, _) => merged.push(mine.clone()),
                        (None, None, Some(theirs)) => merged.push(theirs.clone()),
                        _ => {}
                    }
                }
                Value::Array(merged)
            }
            _ => {
                self.conflict(path, mine.clone(), theirs.clone(), name, Some(top), rev);
                if self.force { mine.clone() } else { theirs.clone() }
            }
        }
    }

    /// One value of the node's own, three ways. None: a conflict, said.
    #[allow(clippy::too_many_arguments)]
    fn scalar(&mut self, path: &str, mine: &Value, base: &Value, theirs: &Value, rev: &str, name: &str, field: Option<&str>) -> Option<Value> {
        let same = |a: &Value, b: &Value| canonical(a) == canonical(b);
        if same(mine, base) {
            return Some(theirs.clone());
        }
        if same(theirs, base) || same(mine, theirs) {
            return Some(mine.clone());
        }
        self.conflict(path, mine.clone(), theirs.clone(), name, field, rev);
        self.force.then(|| mine.clone())
    }

    /// Words both sides may have edited: merged by character through the document's text when the edits don't overlap, else a conflict.
    #[allow(clippy::too_many_arguments)]
    fn words(&mut self, path: &str, id: &str, at: &str, heads: &[String], rev: &str, name: &str, base: &str, mine: &str, theirs: &str) -> Option<String> {
        let same = |a: &str, b: &str| a.trim_end() == b.trim_end();
        if same(mine, base) {
            return Some(theirs.to_owned());
        }
        if same(theirs, base) || same(mine, theirs) {
            return Some(mine.to_owned());
        }
        let (base, mine, theirs) = (base.trim_end(), mine.trim_end(), theirs.trim_end());
        let (ours, others) = (hunks(base, mine), hunks(base, theirs));
        if ours.iter().any(|one| others.iter().any(|other| one != other && overlap(one, other))) {
            self.conflict(path, json!(mine), json!(theirs), name, Some(at.split('.').next().unwrap_or(at)), rev);
            return self.force.then(|| mine.to_owned());
        }
        // From the last to the first, so each one's place is as the rev had it.
        let splices: Vec<Splice> = ours.iter().rev().filter(|one| !others.contains(one))
            .map(|one| Splice { at: one.start as u32, delete: (one.end - one.start) as u32, insert: one.insert.clone() }).collect();
        match self.document.typed(id, at, heads, &splices) {
            Ok(words) => Some(words),
            Err(why) => {
                self.told.error(path, why.into_message());
                None
            }
        }
    }

    fn change(&mut self, path: &str, before: Value, after: Value) {
        self.changes.push(Changed { path: path.to_owned(), before, after });
    }

    /// Both changed it: with `--force-conflicts` the file's stands, else it's said and nothing is written.
    fn conflict(&mut self, path: &str, yours: Value, theirs: Value, name: &str, field: Option<&str>, rev: &str) {
        let by = self.who(name, field);
        self.conflicts.push(Conflict { path: path.to_owned(), yours, theirs, by, rev: rev.to_owned() });
    }

    /// Who last changed `field` of `name`, as the history says: `the page`.
    fn who(&self, name: &str, field: Option<&str>) -> String {
        history::last_by(self.folder, name, field).map_or_else(|| "the project".to_owned(), |by| match by.via.as_str() {
            "page" => "the page".to_owned(),
            "cli" => "the CLI".to_owned(),
            _ => "the API".to_owned(),
        })
    }

    /// Each value at `path` the project changed since `rev` and the file left as it was then: it stands, and that's said, as nothing
    /// changes silently. A value the file changed too is the merge's to settle.
    #[allow(clippy::too_many_arguments)]
    fn kept(&mut self, path: &str, mine: &Value, base: &Value, theirs: &Value, name: &str, field: Option<&str>, rev: &str) {
        for (at, was, now) in leaves(path, base, theirs) {
            let left = pick(mine, &at[path.len()..]).is_none_or(|mine| canonical(mine) == canonical(&was));
            if left {
                let message = format!("{}'s change since {rev} stands ({})", self.who(name, field), briefly(&now));
                self.kept.push(Said::new(at, message));
            }
        }
    }
}

/// Each value that differs between `before` and `after`, as deep as both are groups or lists, by its path from `at`.
fn leaves(at: &str, before: &Value, after: &Value) -> Vec<(String, Value, Value)> {
    if canonical(before) == canonical(after) {
        return vec![];
    }
    match (before, after) {
        (Value::Object(was), Value::Object(now)) => {
            let keys: BTreeSet<&String> = was.keys().chain(now.keys()).collect();
            keys.into_iter().flat_map(|key| leaves(&format!("{at}.{key}"), was.get(key).unwrap_or(&Value::Null), now.get(key).unwrap_or(&Value::Null))).collect()
        }
        (Value::Array(was), Value::Array(now)) if was.len() == now.len() => {
            was.iter().zip(now).enumerate().flat_map(|(index, (was, now))| leaves(&format!("{at}.{index}"), was, now)).collect()
        }
        _ => vec![(at.to_owned(), before.clone(), after.clone())],
    }
}

/// What `value` holds at `path` (`.tracks.0.clips`; empty, itself).
fn pick<'a>(value: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').filter(|step| !step.is_empty()).try_fold(value, |at, step| match at {
        Value::Array(items) => items.get(step.parse::<usize>().ok()?),
        Value::Object(map) => map.get(step),
        _ => None,
    })
}

/// A value in a line: words as they are, cut at 60 characters; anything else as JSON.
fn briefly(value: &Value) -> String {
    let said = match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    };
    match said.chars().count() > 60 {
        true => format!("{}…", said.chars().take(59).collect::<String>()),
        false => said,
    }
}

/// Where a box's words are, for a merge through its text.
struct Text<'a> {
    id: &'a str,
    heads: &'a [String],
    at: String,
}

/// What a box's fields become for `merged`, a block over `held` (the block of the box's `fields`): each field that changed as the box
/// keeps it, a default it didn't hold left unwritten, model slots in its `models` and `loras` as its `lora`.
fn writes(fields: &Map<String, Value>, held: &Map<String, Value>, merged: &Map<String, Value>, tool: &Tool) -> Map<String, Value> {
    let mut written = Map::new();
    let mut models = fields.get("models").and_then(Value::as_object).cloned().unwrap_or_default();
    let mut models_changed = false;
    let slots = node::model_slots(tool);
    for (key, value) in merged {
        if held.get(key).is_some_and(|held| canonical(held) == canonical(value)) {
            continue;
        }
        if let Some((_, default)) = slots.iter().find(|(slot, _)| slot == key) {
            models_changed = true;
            // One key a slot: what named it by a child call's path goes.
            models.retain(|path, _| !path.ends_with(&format!(".models.{key}")));
            match value {
                Value::Null => drop(models.remove(key)),
                Value::String(reference) if default.as_deref() == Some(reference.as_str()) => drop(models.remove(key)),
                Value::String(reference) => drop(models.insert(key.clone(), json!({"ref": reference}))),
                Value::Object(entry) => {
                    let mut entry = entry.clone();
                    if let Some(lora) = entry.remove(node::LORAS) {
                        entry.insert("lora".to_owned(), lora);
                    }
                    models.insert(key.clone(), Value::Object(entry));
                }
                _ => {}
            }
        } else if key == node::LORAS {
            written.insert("lora".to_owned(), if value.as_array().is_none_or(Vec::is_empty) { Value::Null } else { value.clone() });
        } else {
            written.insert(key.clone(), unfilled(fields.get(key), held.get(key), value).unwrap_or(Value::Null));
        }
    }
    if models_changed {
        written.insert("models".to_owned(), if models.is_empty() { Value::Null } else { Value::Object(models) });
    }
    written
}

/// `merged` as a box keeps it: what it held where nothing changed, and a default it didn't hold left out. None: leave it out.
fn unfilled(held: Option<&Value>, filled: Option<&Value>, merged: &Value) -> Option<Value> {
    if filled.is_some_and(|filled| canonical(filled) == canonical(merged)) {
        return held.cloned();
    }
    match (merged, filled) {
        (Value::Object(merged), Some(Value::Object(filled))) => {
            let held = held.and_then(Value::as_object);
            Some(Value::Object(merged.iter().filter_map(|(key, value)| Some((key.clone(), unfilled(held.and_then(|held| held.get(key)), filled.get(key), value)?))).collect()))
        }
        (Value::Array(merged), Some(Value::Array(filled))) => {
            let held = held.and_then(Value::as_array);
            Some(Value::Array(merged.iter().enumerate().map(|(at, value)| {
                unfilled(held.and_then(|held| held.get(at)), filled.get(at), value).unwrap_or_else(|| filled.get(at).cloned().unwrap_or(Value::Null))
            }).collect()))
        }
        _ => Some(merged.clone()),
    }
}

/// `loras` as the file writes them: each `{ref, strength}`.
fn lora_list(value: &Value) -> Result<Value, String> {
    match value {
        Value::Null => Ok(json!([])),
        Value::Array(items) => {
            for item in items {
                let good = item.as_object().is_some_and(|entry| entry.get("ref").is_some_and(Value::is_string)
                    && entry.get("strength").is_none_or(Value::is_number) && entry.keys().all(|key| key == "ref" || key == "strength"));
                if !good {
                    return Err(format!("each LoRA is {{ref, strength}}, not {item}"));
                }
            }
            Ok(value.clone())
        }
        other => Err(format!("a list of {{ref, strength}}, not {other}")),
    }
}

fn empty_ask() -> NewAsset {
    NewAsset { tool: String::new(), at: None, name: None, exact: true, fields: Map::new(), kind: None, reads: None, moves: Default::default(), placed: Default::default() }
}

/// One edit of some words: `start..end` of the old, by character, as `insert`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Hunk {
    start: usize,
    end: usize,
    insert: String,
}

/// Whether two edits of the same words touch: ranges that overlap, or an insertion at or in the other's range.
fn overlap(a: &Hunk, b: &Hunk) -> bool {
    let inside = |point: usize, other: &Hunk| other.start <= point && point <= other.end;
    (a.start < b.end && b.start < a.end) || (a.start == a.end && inside(a.start, b)) || (b.start == b.end && inside(b.start, a))
}

/// The edits from `old` to `new`, by character: their common start and end aside, a longest common subsequence of the rest, else one edit.
fn hunks(old: &str, new: &str) -> Vec<Hunk> {
    let (a, b): (Vec<char>, Vec<char>) = (old.chars().collect(), new.chars().collect());
    let start = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let end = a[start..].iter().rev().zip(b[start..].iter().rev()).take_while(|(x, y)| x == y).count();
    let (a, b) = (&a[start..a.len() - end], &b[start..b.len() - end]);
    if a.is_empty() && b.is_empty() {
        return vec![];
    }
    let one = || vec![Hunk { start, end: start + a.len(), insert: b.iter().collect() }];
    if a.is_empty() || b.is_empty() || a.len() * b.len() > 4_000_000 {
        return one();
    }
    // lengths[i][j]: the longest common subsequence of a[i..] and b[j..].
    let width = b.len() + 1;
    let mut lengths = vec![0u16; (a.len() + 1) * width];
    for i in (0..a.len()).rev() {
        for j in (0..b.len()).rev() {
            lengths[i * width + j] = if a[i] == b[j] { lengths[(i + 1) * width + j + 1].saturating_add(1) } else { lengths[(i + 1) * width + j].max(lengths[i * width + j + 1]) };
        }
    }
    let (mut i, mut j, mut found, mut open): (usize, usize, Vec<Hunk>, Option<Hunk>) = (0, 0, vec![], None);
    while i < a.len() || j < b.len() {
        if i < a.len() && j < b.len() && a[i] == b[j] {
            found.extend(open.take());
            i += 1;
            j += 1;
            continue;
        }
        let hunk = open.get_or_insert_with(|| Hunk { start: start + i, end: start + i, insert: String::new() });
        if j < b.len() && (i == a.len() || lengths[i * width + j + 1] >= lengths[(i + 1) * width + j]) {
            hunk.insert.push(b[j]);
            j += 1;
        } else {
            i += 1;
            hunk.end = start + i;
        }
    }
    found.extend(open);
    found
}

/// What a rev of the file names: the heads it stands for and the boxes then, or why not.
fn bases(document: &Document, wrote: &[Wrote], told: &mut Told) -> HashMap<String, (Vec<String>, Written)> {
    let mut bases = HashMap::new();
    for wrote in wrote {
        let Some(rev) = wrote.rev.as_ref().filter(|rev| !bases.contains_key(*rev)) else { continue };
        match document.heads_of(rev).map(|heads| document.written_at(&heads).map(|then| (heads, then))) {
            Some(Ok(base)) => drop(bases.insert(rev.clone(), base)),
            Some(Err(why)) => told.error(wrote.name.as_str(), format!("its rev {rev} can't be read: {}", why.message)),
            None => told.error(wrote.name.as_str(), format!("rev {rev} isn't one of this project's: run `cozy get {}` again", wrote.name)),
        }
    }
    bases
}

/// `POST /v1/projects/{id}/apply`: `nodes` merged into the project as one edit, or with `dry_run` what it would do.
pub(super) async fn apply(State(api): State<Arc<Api>>, Path(id): Path<String>, body: Result<Bytes, BytesRejection>) -> Result<Json<Applied>, Refusal> {
    let asked: Apply = parse(&body?)?;
    if !asked.dry_run && !asked.preview_media.is_empty() {
        return Err(Refusal(Error::new(Kind::Validation, "preview_only", "Preview file kinds are valid only in a dry run.")));
    }
    let project = api.projects.get(&api, &id)?;
    let folder = &project.folder;
    let document = folder.document().map_err(Refusal)?.ok_or_else(|| Refusal(Error::new(Kind::Validation, "project_crdt", "This project's document could not be found.")))?;
    let written = folder.written().map_err(Refusal)?;
    let lock = folder.lock().map_err(Refusal)?;
    let canvas_rows = folder.canvas().map_err(Refusal)?;
    let mut told = Told::default();
    let wrote: Vec<Wrote> = asked.nodes.iter().filter_map(|(name, value)| wrote(name, value, &mut told)).collect();
    let bases = bases(&document, &wrote, &mut told);
    // Every tool the file, the boxes now and at their revs name.
    let mut named: Vec<String> = wrote.iter().filter_map(|wrote| Some(wrote.tool.as_ref()?.0.clone())).collect();
    for boxes in std::iter::once(&written).chain(bases.values().map(|(_, then)| then)) {
        named.extend(wrote.iter().filter_map(|wrote| boxes.get(&wrote.name)?.get("tool")?.as_str().map(str::to_owned)));
    }
    named.retain(|tool| !tool.trim().is_empty());
    let tools = nodes::tools(&api, named, &folder.dir).await;
    // What each file take is, from its bytes; kept for the project once the apply will write.
    let sources: BTreeSet<String> = wrote.iter().flat_map(|wrote| wrote.files.iter().cloned()).collect();
    let mut kept: HashMap<String, folder::Kept> = HashMap::new();
    let mut fields: HashMap<String, &'static str> = HashMap::new();
    for source in &sources {
        let read = match asked.dry_run {
            true => match source.parse::<api::ids::Digest>().ok().and_then(|digest| asked.preview_media.get(&digest)) {
                Some(kind) => api::calcifer::tool::MEDIA
                    .into_iter()
                    .find(|allowed| *allowed == kind.as_str())
                    .ok_or_else(|| Error::new(Kind::Validation, "import_failed", "Unknown preview media kind.")),
                None => held_field(folder, source),
            },
            // Digest-backed imports should not leave a file in the project
            // after a semantic refusal. A legacy direct path still uses the
            // existing import path to identify its kind.
            false if source.starts_with("sha256:") => held_field(folder, source),
            false => super::keep_file(folder, source).await.map(|file| {
                let field = file.field;
                kept.insert(source.clone(), file);
                field
            }).map_err(|Refusal(why)| why),
        };
        match read {
            Ok(field) => drop(fields.insert(source.clone(), field)),
            Err(why) => told.error(format!("takes.{source}"), why.into_message()),
        }
    }
    let names = written.boxes.iter().map(|held| name_key(&held.name)).chain(asked.nodes.keys().map(|name| name_key(name))).collect();
    let mut canonical_names: HashMap<String, String> = asked.nodes.keys().map(|name| (name_key(name), name.clone())).collect();
    for held in &written.boxes {
        canonical_names.insert(name_key(&held.name), held.name.clone());
    }
    let batch_attached: HashMap<String, String> = wrote
        .iter()
        .filter_map(|item| {
            let target = item.attached_to.present()?;
            Some((name_key(&item.name), name_key(target)))
        })
        .collect();
    let batch_detached: BTreeSet<String> = wrote
        .iter()
        .filter(|item| matches!(item.attached_to, FieldPresence::Null))
        .map(|item| name_key(&item.name))
        .collect();
    let mut planning = Planning {
        folder,
        lock: &lock,
        written: &written,
        canvas: &canvas_rows,
        document: &document,
        tools: &tools,
        bases: &bases,
        names,
        canonical_names,
        batch_attached,
        batch_detached,
        fields: &fields,
        force: asked.force_conflicts,
        told,
        changes: vec![],
        conflicts: vec![],
        kept: vec![],
        reads: values::reads_of(""),
        node_name: String::new(),
        edit_target: None,
        tool_slots: vec![],
        slot_targets: HashMap::new(),
        explicit_slots: HashMap::new(),
    };
    let planned: Vec<Planned> = wrote.iter().filter_map(|wrote| planning.plan(wrote)).collect();
    let Planning { mut told, changes, conflicts, kept: stood, .. } = planning;
    let checks = references::Checks::new(&planned, &tools, &mut told);
    let pins = checks.validate(&planned, &written, &lock, folder, &fields, &mut told);
    let mut answer = Applied {
        applied: false,
        nodes: planned.iter().map(|planned| Outcome { name: planned.name.clone(), did: planned.did.to_owned(), changed: planned.changed.clone() }).collect(),
        changes,
        conflicts,
        errors: told.errors,
        warnings: told.warnings,
        notes: told.notes,
        kept: stood,
        merged: None,
        next: vec![],
    };
    let refused = !answer.errors.is_empty() || (!answer.conflicts.is_empty() && !asked.force_conflicts);
    let writes: Vec<&Planned> = planned.iter().filter(|planned| planned.write.is_some()).collect();
    if refused || asked.dry_run {
        return Ok(Json(answer));
    }
    // What each write reads first, outside the transaction, as the page's own routes read it.
    let mut readied = vec![];
    for planned in &writes {
        let ready = match planned.write.as_ref().expect("a write") {
            // A file's node is an import's element: nothing to read first.
            Write::New { element: true, .. } => Ready::Element,
            Write::New { ask, .. } => {
                let mut ask = ask.clone();
                Ready::New(Box::new((assets::ready_new(&api, folder, &mut ask).await.map_err(Refusal)?, ask)))
            }
            Write::Edit { ask, .. } if !ask.fields.is_empty() || ask.tool.is_some() => Ready::Edit(Some(assets::ready_patch(&api, folder, &planned.name, ask).await.map_err(Refusal)?)),
            Write::Edit { .. } => Ready::Edit(None),
        };
        readied.push(ready);
    }
    for source in &sources {
        if !kept.contains_key(source) {
            let file = super::keep_file(folder, source).await?;
            if fields.get(source).copied() != Some(file.field) {
                return Err(Refusal(Error::new(Kind::Conflict, "apply_raced", "An imported file changed type while applying updates. Try again.")));
            }
            kept.insert(source.clone(), file);
        }
    }
    let approving = writes.iter().any(|planned| matches!(&planned.write, Some(Write::Edit { approved: Some(_), .. })));
    let made: Vec<String> = writes.iter().filter(|planned| planned.did == "created").map(|planned| planned.name.clone()).collect();
    folder.act(|| {
        // Worked out on the boxes as they were read: one changed since is applied again, never over.
        for planned in &planned {
            let now = folder.reading_boxes(|written| written.get(&planned.name).cloned())?;
            if now.as_ref().map(|held| (&held.id, &held.fields)) != planned.on.as_ref().map(|held| (&held.id, &held.fields)) {
                return Err(Error::new(Kind::Conflict, "apply_raced", format!("{} was modified while applying updates. Try again.", planned.name)).next("cozy apply again"));
            }
        }
        if !checks.empty() {
            let mut now = Told::default();
            let current = checks.validate(&planned, &folder.written()?, &folder.lock()?, folder, &fields, &mut now);
            if pins != current || !now.errors.is_empty() {
                return Err(Error::new(Kind::Conflict, "apply_raced", "A referenced take or node changed while this applied.")
                    .remedy("Review the current takes and retry the edit.")
                    .next("cozy get --all --takes"));
            }
        }
        for (planned, ready) in writes.iter().zip(&readied) {
            write(&project, folder, &planned.name, planned.write.as_ref().expect("a write"), ready, &kept)?;
        }
        folder.keep_shapes(kept.values())?;
        // Kept with it, in its transaction: what it did; what it reads as after, and what's next, are kept with the rest of its answer (cl-885).
        super::keyed::answering(axum::http::StatusCode::OK, &Applied { applied: true, ..answer.clone() });
        Ok(())
    }).map_err(Refusal)?;
    answer.applied = true;
    for reading in project.walker.lock().expect("walker lock").readings.values_mut() {
        made.iter().for_each(|name| reading.moved(name));
    }
    if !kept.is_empty() {
        super::measure_soon(&api, &project);
    }
    if approving {
        answer.warnings.extend(super::settle(&api, &project).await.into_iter().map(|said| Said::new("", said)));
    }
    let names: Vec<String> = asked.nodes.keys().cloned().collect();
    answer.merged = Some(nodes::nodes_of(&api, &project, &names, Shown::Some).await.map_err(Refusal)?);
    answer.next = next(folder, &planned).map_err(Refusal)?;
    Ok(Json(answer))
}

/// What a write read first.
enum Ready {
    Element,
    New(Box<(assets::NewReady, NewAsset)>),
    Edit(Option<assets::PatchReady>),
}

/// One node's write, in the apply's transaction.
fn write(project: &Arc<Project>, folder: &Folder, name: &str, write: &Write, ready: &Ready, kept: &HashMap<String, folder::Kept>) -> Result<(), Error> {
    let file = |source: &String| kept.get(source).ok_or_else(|| Error::new(Kind::Internal, "apply_file", format!("{source} wasn't kept")));
    let (files, approved) = match (write, ready) {
        (Write::New { ask, files, approved, .. }, Ready::Element) => {
            let first = files.first().ok_or_else(|| Error::new(Kind::Internal, "apply_file", format!("{name} has no file")))?;
            let description = ask.fields.get("description").and_then(Value::as_str);
            super::element(project, &project.id, name, None, description, copied(file(first)?), true, Default::default(), &Default::default()).map_err(|Refusal(why)| why)?;
            let mut extra = Map::new();
            if let Some(asset_type) = ask.fields.get(ASSET_TYPE) {
                extra.insert(ASSET_TYPE.to_owned(), asset_type.clone());
            }
            if let Some(enhanced) = ask.fields.get(ENHANCED) {
                extra.insert(ENHANCED.to_owned(), enhanced.clone());
            }
            if !extra.is_empty() {
                folder.edit(|written| written.set(name, &extra).map(drop))?;
            }
            (files[1..].to_vec(), approved.map(Some))
        }
        (Write::New { files, approved, .. }, Ready::New(readied)) => {
            assets::made(folder, &project.id, &readied.1, &readied.0)?;
            (files.clone(), approved.map(Some))
        }
        (Write::Edit { ask, approved, files, card }, Ready::Edit(ready)) => {
            if let Some(ready) = ready {
                assets::patched(folder, name, ask, ready)?;
            }
            if let Some(card_change) = card {
                let mut next_card = canvas::row(folder, name)?.unwrap_or(Card {
                    x: 0.0,
                    y: 0.0,
                    w: Some(240.0),
                    attached_to: None,
                    collapsed: false,
                });
                if let Some(attached_to) = &card_change.attached_to {
                    if let Some(host) = attached_to
                        && let Some(host_card) = canvas::row(folder, host)?
                    {
                        next_card.x = host_card.x + host_card.w.unwrap_or(240.0) + 16.0;
                        next_card.y = host_card.y;
                    }
                    next_card.attached_to = attached_to.clone();
                }
                if let Some(collapsed) = card_change.collapsed {
                    next_card.collapsed = collapsed;
                }
                canvas::set(folder, &project.id, BTreeMap::from([(name.to_owned(), Some(next_card))]))?;
            }
            (files.clone(), *approved)
        }
        _ => unreachable!("each write is readied as itself"),
    };
    for source in &files {
        let doc = Doc::load(folder)?;
        let i = doc.find(name).ok_or_else(|| Error::new(Kind::NotFound, "asset_unknown", format!("the project has nothing named {name}")))?;
        assets::joined(folder, &doc, i, file(source)?)?;
    }
    match approved {
        None => {}
        Some(None) => folder.edit(|written| written.unapproved(name))?,
        Some(Some(number)) => {
            let lock = folder.lock()?;
            let version = lock.asset(name).and_then(|held| held.version(number)).ok_or_else(|| Error::new(Kind::Usage, "version_unknown", format!("{name} has no take {number}")))?;
            let sha256 = version.main().cloned().ok_or_else(|| Error::new(Kind::Usage, "version_unknown", format!("{name}'s take {number} has no file")))?;
            let version_id = (!version.id.is_empty()).then(|| version.id.clone());
            folder.edit(|written| written.selected_version(name, number, version_id.as_deref(), &sha256))?;
        }
    }
    Ok(())
}

fn copied(kept: &folder::Kept) -> folder::Kept {
    folder::Kept { file: kept.file.clone(), field: kept.field, already: kept.already }
}

/// What a held file's bytes are, read without keeping it: what a dry run says of a file take.
fn held_field(folder: &Folder, source: &str) -> Result<&'static str, Error> {
    let digest: api::ids::Digest = source.parse().map_err(|why: &str| Error::new(Kind::Usage, "file_name_invalid", format!("{source}: {why}")))?;
    if let Some(kept) = folder.own(&digest.to_string()) {
        return Ok(kept.field);
    }
    let at = crate::runs::files::held_for(&folder.dir, &digest).ok_or_else(|| Error::new(Kind::NotFound, "file_not_held", format!("Calcifer holds no file {source}")))?;
    Folder::field_of(&at).map_err(|why| Error::new(Kind::Validation, "import_failed", why))
}

/// `cozy render` of each node whose own inputs this changed and that renders: what was edited, and nothing that reads it (cl-1192).
fn next(folder: &Folder, planned: &[Planned]) -> Result<Vec<String>, Error> {
    let changed: BTreeSet<String> = planned
        .iter()
        .filter(|planned| {
            planned.changed.iter().any(|said| {
                !said.starts_with("approved")
                    && !matches!(said.as_str(), "unapproved" | "attached_to" | "collapsed")
                    && !said.starts_with("take ")
            })
        })
        .map(|planned| name_key(&planned.name))
        .collect();
    if changed.is_empty() {
        return Ok(vec![]);
    }
    let written = folder.written()?;
    let renders = |held: &Boxed| held.get("tool").and_then(Value::as_str).is_some_and(|tool| !tool.trim().is_empty());
    let named: Vec<&str> = written.boxes.iter().filter(|held| changed.contains(&name_key(&held.name)) && renders(held)).map(|held| held.name.as_str()).collect();
    Ok(if named.is_empty() { vec![] } else { vec![format!("cozy render {}", named.join(" "))] })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_tool() -> Tool {
        serde_json::from_value(json!({
            "id": "test/tool",
            "package": "test",
            "function": "tool",
            "release": "1",
            "label": "Tool",
            "makes": "image",
            "fields": [
                {"field": "prompt", "type": "prompt", "label": "Prompt"},
                {"field": "secondary", "type": "prompt", "label": "Secondary"},
                {"field": "first_frame", "type": "slot", "label": "First frame", "accept": "image"},
                {"field": "last_frame", "type": "slot", "label": "Last frame", "accept": "image"}
            ]
        }))
        .unwrap()
    }

    #[test]
    fn apply_validates_malformed_edit_cardinality_and_typo_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let folder = Folder::at(dir.path());
        let lock = Lock::default();
        let document = Document::new(dir.path());
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed { id: "a".into(), name: "studio".into(), fields: vec![("node_kind".into(), json!("image"))], at: None },
                Boxed { id: "b".into(), name: "hero".into(), fields: vec![("node_kind".into(), json!("image"))], at: None },
                Boxed { id: "c".into(), name: "clip".into(), fields: vec![("node_kind".into(), json!("video"))], at: None },
                Boxed { id: "d".into(), name: "notes".into(), fields: vec![("text".into(), json!("camera notes"))], at: None },
            ],
        };
        let tools = HashMap::new();
        let bases = HashMap::new();
        let fields = HashMap::new();
        let canvas_rows = BTreeMap::new();
        let names: BTreeSet<String> = ["studio", "hero", "clip", "notes"].into_iter().map(str::to_owned).collect();
        let canonical_names: HashMap<String, String> = ["studio", "hero", "clip", "notes"].into_iter().map(|n| (n.to_owned(), n.to_owned())).collect();
        let tool = test_tool();

        let run = |block: Map<String, Value>| {
            let mut planning = Planning {
                folder: &folder,
                lock: &lock,
                written: &written,
                canvas: &canvas_rows,
                document: &document,
                tools: &tools,
                bases: &bases,
                names: names.clone(),
                canonical_names: canonical_names.clone(),
                batch_attached: HashMap::new(),
                batch_detached: BTreeSet::new(),
                fields: &fields,
                force: false,
                told: Told::default(),
                changes: vec![],
                conflicts: vec![],
                kept: vec![],
                reads: values::reads_of(""),
                node_name: String::new(),
                edit_target: None,
                tool_slots: vec![],
                slot_targets: HashMap::new(),
                explicit_slots: HashMap::new(),
            };
            let checked = planning.checked_block("shot", "test/tool", &tool, &block);
            (checked, planning.told)
        };

        // 1. Same canonical edit target repeated across prompt fields is valid
        let (ok, told) = run(serde_json::from_value(json!({
            "prompt": "Relight <edit:studio> using <hero>",
            "secondary": "Keep <EDIT:studio> crisp"
        }))
        .unwrap());
        assert!(ok.is_some());
        assert!(told.errors.is_empty());
        assert!(told.warnings.is_empty());

        // 1b. `<edit:self.1>` and `<edit:shot.1>` on node `shot` resolve to the same canonical edit target
        let (ok_self, told_self) = run(serde_json::from_value(json!({
            "prompt": "Relight <edit:self.1>",
            "secondary": "Keep <edit:shot.1> crisp"
        }))
        .unwrap());
        assert!(ok_self.is_some());
        assert!(told_self.errors.is_empty());

        // 2. Two distinct `<edit:...>` targets across prompt fields of one node are rejected
        let (bad, told) = run(serde_json::from_value(json!({
            "prompt": "Relight <edit:studio>",
            "secondary": "Also edit <edit:hero>"
        }))
        .unwrap());
        assert!(bad.is_none());
        assert!(told.errors.iter().any(|e| e.path == "shot.secondary" && e.message.contains("only one asset can be edited")));

        // A file may put secondary first. The binder still reads prompt
        // first and diagnoses the conflicting edit at secondary.
        let (reversed, other) = run(serde_json::from_value(json!({
            "secondary": "Also edit <edit:hero>",
            "prompt": "Relight <edit:studio>"
        }))
        .unwrap());
        assert!(reversed.is_none());
        assert_eq!(other.errors, told.errors);
        assert!(other.errors[0].message.contains("already editing <edit:studio>"));

        // 2b. Role-prefixed mentions are rejected in explicit slot fields
        let (bad, told) = run(serde_json::from_value(json!({
            "first_frame": "<edit:studio>"
        }))
        .unwrap());
        assert!(bad.is_none());
        assert!(told.errors.iter().any(|e| e.path == "shot.first_frame"));

        // 3. Malformed `<edit:>` is rejected as an error
        let (bad, told) = run(serde_json::from_value(json!({
            "prompt": "Broken <edit:> mention"
        }))
        .unwrap());
        assert!(bad.is_none());
        assert!(told.errors.iter().any(|e| e.path == "shot.prompt" && e.message.contains("not a valid edit mention")));

        // 4. Typo `<edit:studo>` preserves `edit:` in suggestion
        let (ok, told) = run(serde_json::from_value(json!({
            "prompt": "Relight <edit:studo>"
        }))
        .unwrap());
        assert!(ok.is_some());
        assert!(told.warnings.iter().any(|w| w.message.contains("did you mean <edit:studio>?")));

        // 5. Valid `<first-frame:studio>` + `<last-frame:hero>` and idempotent repeat pass
        let (ok, told) = run(serde_json::from_value(json!({
            "prompt": "<first-frame:studio> <last-frame:hero> Slow pan",
            "secondary": "Anchor <FIRST_FRAME:studio>"
        }))
        .unwrap());
        assert!(ok.is_some());
        assert!(told.errors.is_empty());
        assert!(told.warnings.is_empty());

        // 6. Duplicate distinct `<first-frame:...>` mentions fail
        let (bad, told) = run(serde_json::from_value(json!({
            "prompt": "<first-frame:studio> Pan",
            "secondary": "<first-frame:hero> Continue"
        }))
        .unwrap());
        assert!(bad.is_none());
        assert!(told.errors.iter().any(|e| e.message.contains("only one asset can bind to `first_frame`")));

        // 7. Conflicting explicit `first_frame` + `<first-frame:...>` fails; identical passes
        let (bad, told) = run(serde_json::from_value(json!({
            "first_frame": "<hero>",
            "prompt": "<first-frame:studio> Pan"
        }))
        .unwrap());
        assert!(bad.is_none());
        assert!(told.errors.iter().any(|e| e.message.contains("already set explicitly and conflicts")));

        let (ok, told) = run(serde_json::from_value(json!({
            "first_frame": "<studio>",
            "prompt": "<first-frame:studio> Pan"
        }))
        .unwrap());
        assert!(ok.is_some());
        assert!(told.errors.is_empty());

        // 8. Undeclared slot `<mask:studio>`, malformed `<first-frame:>`, and wrong media kinds fail
        let (bad, told) = run(serde_json::from_value(json!({
            "prompt": "<mask:studio> Pan"
        }))
        .unwrap());
        assert!(bad.is_none());
        assert!(told.errors.iter().any(|e| e.message.contains("no `mask` slot")));

        let (bad, told) = run(serde_json::from_value(json!({
            "prompt": "<first-frame:> Pan"
        }))
        .unwrap());
        assert!(bad.is_none());
        assert!(told.errors.iter().any(|e| e.message.contains("not a valid slot mention")));

        let (bad, told) = run(serde_json::from_value(json!({
            "prompt": "<first-frame:clip> Pan"
        }))
        .unwrap());
        assert!(bad.is_none());
        assert!(told.errors.iter().any(|e| e.message.contains("is video, but `first_frame` requires image")));

        let (bad, told) = run(serde_json::from_value(json!({
            "prompt": "<first-frame:notes> Pan"
        }))
        .unwrap());
        assert!(bad.is_none());
        assert!(told.errors.iter().any(|e| e.message.contains("is text, but `first_frame` requires image")));

        // 9. Typo `<first-frame:studo>` preserves `first-frame:` in suggestion
        let (ok, told) = run(serde_json::from_value(json!({
            "prompt": "<first-frame:studo> Pan"
        }))
        .unwrap());
        assert!(ok.is_some());
        assert!(told.warnings.iter().any(|w| w.message.contains("did you mean <first-frame:studio>?")));
    }

    #[test]
    fn checked_block_rejects_retired_option_even_when_declared_in_tool_fields() {
        let dir = tempfile::tempdir().unwrap();
        let folder = Folder::at(dir.path());
        let lock = Lock::default();
        let document = Document::new(dir.path());
        let written = Written {
            head: vec![],
            boxes: vec![Boxed {
                id: "card-1".into(),
                name: "portrait".into(),
                fields: vec![
                    ("tool".into(), json!("qwen-image-2/generate")),
                    ("keep_unchanged".into(), json!(true)),
                ],
                at: None,
            }],
        };
        let tools = HashMap::new();
        let bases = HashMap::new();
        let fields = HashMap::new();
        let canvas_rows = BTreeMap::new();
        let names: BTreeSet<String> = ["portrait".to_owned()].into_iter().collect();
        let canonical_names: HashMap<String, String> = [("portrait".to_owned(), "portrait".to_owned())].into_iter().collect();
        let tool: Tool = serde_json::from_value(json!({
            "id": "qwen-image-2/generate",
            "package": "qwen-image-2",
            "function": "generate",
            "release": "1",
            "label": "Generate",
            "makes": "image",
            "fields": [
                {"field": "prompt", "type": "prompt", "label": "Prompt"},
                {"field": "keep_unchanged", "type": "toggle", "label": "Keep unchanged"}
            ]
        }))
        .unwrap();

        let run = |block: Map<String, Value>| {
            let mut planning = Planning {
                folder: &folder,
                lock: &lock,
                written: &written,
                canvas: &canvas_rows,
                document: &document,
                tools: &tools,
                bases: &bases,
                names: names.clone(),
                canonical_names: canonical_names.clone(),
                batch_attached: HashMap::new(),
                batch_detached: BTreeSet::new(),
                fields: &fields,
                force: false,
                told: Told::default(),
                changes: vec![],
                conflicts: vec![],
                kept: vec![],
                reads: values::reads_of(""),
                node_name: String::new(),
                edit_target: None,
                tool_slots: vec![],
                slot_targets: HashMap::new(),
                explicit_slots: HashMap::new(),
            };
            let checked = planning.checked_block("portrait", "qwen-image-2/generate", &tool, &block);
            (checked, planning.told)
        };

        // Setting retired `keep_unchanged: true` must still be rejected even when declared in `tool.fields`.
        let (bad, told) = run(serde_json::from_value(json!({
            "prompt": "Warm studio lighting",
            "keep_unchanged": true
        }))
        .unwrap());
        assert!(bad.is_none());
        assert!(
            told.errors
                .iter()
                .any(|e| e.path == "portrait.keep_unchanged" && e.message.contains("keep_unchanged"))
        );

        // Clearing a saved card's retired `keep_unchanged` with `null` succeeds cleanly.
        let (cleared, told) = run(serde_json::from_value(json!({
            "keep_unchanged": null
        }))
        .unwrap());
        let checked = cleared.expect("clearing held retired option with null should succeed");
        assert_eq!(checked.get("keep_unchanged"), Some(&Value::Null));
        assert!(told.errors.is_empty());

        // Setting retired `instructions` on qwen-image-2 fails loudly with manifest retired reason.
        let (bad_instr, told_instr) = run(serde_json::from_value(json!({
            "instructions": "Warm studio lighting"
        }))
        .unwrap());
        assert!(bad_instr.is_none());
        assert!(
            told_instr
                .errors
                .iter()
                .any(|e| e.path == "portrait.instructions" && e.message.contains("prompt")),
            "{:?}",
            told_instr.errors
        );

        // Setting retired fields fails loudly even when already held on disk; `null` clears held retired keys.
        let held_written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "portrait".into(),
                    name: "portrait".into(),
                    fields: vec![("tool".into(), json!("qwen-image-2/image")), ("instructions".into(), json!("held"))],
                    at: None,
                },
                Boxed {
                    id: "shot".into(),
                    name: "shot".into(),
                    fields: vec![
                        ("tool".into(), json!("minimax-h3/generate")),
                        ("instructions".into(), json!("held")),
                        ("summary".into(), json!("held")),
                        ("beats".into(), json!([{"duration": 6, "description": "held"}])),
                        ("soundscape".into(), json!("held")),
                        ("music".into(), json!("held")),
                    ],
                    at: None,
                },
                Boxed {
                    id: "auto_box".into(),
                    name: "auto_box".into(),
                    fields: vec![("tool".into(), json!("cozy/auto")), ("instructions".into(), json!("held"))],
                    at: None,
                },
            ],
        };
        let held_names: BTreeSet<String> = ["portrait", "shot", "auto_box"].into_iter().map(str::to_owned).collect();
        let held_canonical: HashMap<String, String> = held_names.iter().map(|s| (s.clone(), s.clone())).collect();
        let run_held = |node: &str, id: &str, t: &api::calcifer::tool::Tool, block: Map<String, Value>| {
            let mut planning = Planning {
                folder: &folder, lock: &lock, written: &held_written, canvas: &canvas_rows,
                document: &document, tools: &tools, bases: &bases, names: held_names.clone(),
                canonical_names: held_canonical.clone(), batch_attached: HashMap::new(),
                batch_detached: BTreeSet::new(), fields: &fields, force: false, told: Told::default(),
                changes: vec![], conflicts: vec![], kept: vec![], reads: values::reads_of(""),
                node_name: String::new(), edit_target: None, tool_slots: vec![],
                slot_targets: HashMap::new(), explicit_slots: HashMap::new(),
            };
            (planning.checked_block(node, id, t, &block), planning.told)
        };

        let (res, told_held) = run_held("portrait", "qwen-image-2/image", &tool, serde_json::from_value(json!({ "instructions": "new" })).unwrap());
        assert!(res.is_none() && told_held.errors.iter().any(|e| e.path == "portrait.instructions"));
        let (cleared, told_clr) = run_held("portrait", "qwen-image-2/image", &tool, serde_json::from_value(json!({ "instructions": null })).unwrap());
        assert_eq!(cleared.unwrap().get("instructions"), Some(&Value::Null));
        assert!(told_clr.errors.is_empty());

        let auto_tool = api::calcifer::tool::auto_tool("image");
        assert!(run_held("auto_box", "cozy/auto", &auto_tool, serde_json::from_value(json!({ "instructions": "new" })).unwrap()).0.is_none());

        let h3_tool = api::builtins::tool_of("minimax-h3/generate").unwrap();
        for retired in ["instructions", "summary", "beats", "soundscape", "music"] {
            let (res, told_h3) = run_held("shot", "minimax-h3/generate", &h3_tool, serde_json::from_value(json!({ retired: "legacy" })).unwrap());
            assert!(res.is_none(), "minimax-h3/generate must reject held {retired}");
            assert!(
                told_h3.errors.iter().any(|e| e.path == format!("shot.{retired}") && e.message.contains("retired")),
                "expected retired-field refusal for minimax-h3.{retired}, got {:?}",
                told_h3.errors
            );
        }
    }

    #[test]
    fn apply_validates_attach_and_collapse_rules() {
        let dir = tempfile::tempdir().unwrap();
        let folder = Folder::at(dir.path());
        let lock = Lock::default();
        let document = Document::new(dir.path());
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed { id: "a".into(), name: "studio".into(), fields: vec![("node_kind".into(), json!("image"))], at: None },
                Boxed { id: "b".into(), name: "note_attached".into(), fields: vec![("text".into(), json!("existing note"))], at: None },
                Boxed { id: "c".into(), name: "note_host".into(), fields: vec![("text".into(), json!("host note"))], at: None },
                Boxed { id: "d".into(), name: "note_child".into(), fields: vec![("text".into(), json!("child note"))], at: None },
            ],
        };
        let mut canvas_rows = BTreeMap::new();
        canvas_rows.insert(
            name_key("studio"),
            CardRow {
                name: "studio".into(),
                card: Card { x: 100.0, y: 50.0, w: Some(300.0), attached_to: None, collapsed: false },
                seq: 1,
                by: "page".into(),
            },
        );
        canvas_rows.insert(
            name_key("note_attached"),
            CardRow {
                name: "note_attached".into(),
                card: Card { x: 416.0, y: 50.0, w: Some(240.0), attached_to: Some("studio".into()), collapsed: false },
                seq: 1,
                by: "page".into(),
            },
        );
        canvas_rows.insert(
            name_key("note_host"),
            CardRow {
                name: "note_host".into(),
                card: Card { x: 100.0, y: 400.0, w: Some(240.0), attached_to: None, collapsed: false },
                seq: 1,
                by: "page".into(),
            },
        );
        canvas_rows.insert(
            name_key("note_child"),
            CardRow {
                name: "note_child".into(),
                card: Card { x: 356.0, y: 400.0, w: Some(240.0), attached_to: Some("note_host".into()), collapsed: false },
                seq: 1,
                by: "page".into(),
            },
        );
        let tools = HashMap::new();
        let bases = HashMap::from([("r1".to_owned(), (vec![], written.clone()))]);
        let fields = HashMap::new();

        let plan_batch = |entries: &[(&str, Value)]| {
            let mut told = Told::default();
            let parsed: Vec<Wrote> = entries.iter().filter_map(|(name, value)| wrote(name, value, &mut told)).collect();
            let mut names: BTreeSet<String> = written.boxes.iter().map(|b| name_key(&b.name)).collect();
            let mut canonical_names: HashMap<String, String> = written.boxes.iter().map(|b| (name_key(&b.name), b.name.clone())).collect();
            for (name, _) in entries {
                names.insert(name_key(name));
                canonical_names.entry(name_key(name)).or_insert_with(|| (*name).to_owned());
            }
            let batch_attached: HashMap<String, String> = parsed
                .iter()
                .filter_map(|item| {
                    let target = item.attached_to.present()?;
                    Some((name_key(&item.name), name_key(target)))
                })
                .collect();
            let batch_detached: BTreeSet<String> = parsed
                .iter()
                .filter(|item| matches!(item.attached_to, FieldPresence::Null))
                .map(|item| name_key(&item.name))
                .collect();
            let mut planning = Planning {
                folder: &folder,
                lock: &lock,
                written: &written,
                canvas: &canvas_rows,
                document: &document,
                tools: &tools,
                bases: &bases,
                names,
                canonical_names,
                batch_attached,
                batch_detached,
                fields: &fields,
                force: false,
                told,
                changes: vec![],
                conflicts: vec![],
                kept: vec![],
                reads: values::reads_of(""),
                node_name: String::new(),
                edit_target: None,
                tool_slots: vec![],
                slot_targets: HashMap::new(),
                explicit_slots: HashMap::new(),
            };
            let planned: Vec<Planned> = parsed.iter().filter_map(|item| planning.plan(item)).collect();
            (planned, planning.told)
        };
        let plan_one = |name: &str, value: Value| {
            let (mut planned, told) = plan_batch(&[(name, value)]);
            (planned.pop(), told)
        };

        // 1. Valid new text note attached to host + collapsed places beside host's right edge
        let (planned, told) = plan_one("shot_note", json!({ "kind": "text", "text": "Rim light", "attached_to": "STUDIO", "collapsed": true }));
        assert!(told.errors.is_empty(), "unexpected errors: {:?}", told.errors);
        let Some(Write::New { ask, .. }) = planned.and_then(|p| p.write) else { panic!("expected Write::New") };
        let at = ask.at.expect("initial card");
        assert_eq!(at.attached_to.as_deref(), Some("studio"));
        assert!(at.collapsed);
        assert_eq!(at.x, 416.0);
        assert_eq!(at.y, 50.0);

        // 2. Non-text node cannot attach or collapse
        let (_, told) = plan_one("img_bad", json!({ "kind": "image", "attached_to": "studio", "collapsed": true }));
        assert!(told.errors.iter().any(|e| e.path == "img_bad.attached_to" && e.message.contains("only a text node")));
        assert!(told.errors.iter().any(|e| e.path == "img_bad.collapsed" && e.message.contains("only a text node")));

        // 3. Self-attach is refused
        let (_, told) = plan_one("self_note", json!({ "kind": "text", "text": "hi", "attached_to": "self_note" }));
        assert!(told.errors.iter().any(|e| e.path == "self_note.attached_to" && e.message.contains("can't attach to itself")));

        // 4. Unknown host gives typo suggestion
        let (_, told) = plan_one("typo_note", json!({ "kind": "text", "text": "hi", "attached_to": "studo" }));
        assert!(told.errors.iter().any(|e| e.path == "typo_note.attached_to" && e.message.contains("did you mean studio?")));

        // 5. Attaching to an already-attached note is refused
        let (_, told) = plan_one("chain_note", json!({ "kind": "text", "text": "hi", "attached_to": "note_attached" }));
        assert!(told.errors.iter().any(|e| e.path == "chain_note.attached_to" && e.message.contains("already attached")));

        // 6. Attaching a note that already hosts attached children is refused (prevents 2-hop chains from the parent side)
        let (_, told) = plan_one("note_host", json!({ "rev": "r1", "attached_to": "studio" }));
        assert!(told.errors.iter().any(|e| e.path == "note_host.attached_to" && e.message.contains("already has attached notes")));

        // 7. Detaching the child in the same batch allows attaching the former parent note cleanly
        let (planned, told) = plan_batch(&[
            ("note_child", json!({ "rev": "r1", "attached_to": null })),
            ("note_host", json!({ "rev": "r1", "attached_to": "studio" })),
        ]);
        assert!(told.errors.is_empty(), "unexpected errors when detaching child in same batch: {:?}", told.errors);
        assert_eq!(planned.len(), 2);
        assert!(planned.iter().all(|p| matches!(p.write, Some(Write::Edit { card: Some(_), .. }))));
    }

    #[test]
    fn apply_validates_creates_merges_and_clears_enhanced_prompts() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join(super::super::db::DB);
        super::super::db::create(&db_path, &super::super::db::Stored::default(), &[], &[]).unwrap();
        super::super::db::set_identity(
            &mut super::super::db::open(&db_path).unwrap(),
            &db_path,
            "test-apply-enh",
            "Test Apply Enh",
            None,
        )
        .unwrap();
        let folder = Folder::at(dir.path());

        // Seed box with dot-containing model_key in `enhanced`.
        folder
            .act(|| {
                folder.edit(|written| {
                    written
                        .added(
                            "shot",
                            "flux.3-klein/image",
                            &Map::from_iter([
                                ("prompt".to_owned(), json!("a fox")),
                                (
                                    ENHANCED.to_owned(),
                                    json!({
                                        "flux.3-klein/image": {
                                            "prompt": "a red fox in snow",
                                            "negative_prompt": "blurry"
                                        }
                                    }),
                                ),
                            ]),
                        )
                        .map(drop)
                })
            })
            .unwrap();
        let (written_v1, heads_v1) = folder.reading_document(|w, h| (w.clone(), h)).unwrap();
        let rev_v1 = node::rev_of(&heads_v1);

        // Concurrent peer edit appends " at dusk" to the prompt.
        folder
            .act(|| {
                folder.edit(|written| {
                    written
                        .set(
                            "shot",
                            &Map::from_iter([(
                                ENHANCED.to_owned(),
                                json!({
                                    "flux.3-klein/image": {
                                        "prompt": "a red fox in snow at dusk",
                                        "negative_prompt": "blurry"
                                    }
                                }),
                            )]),
                        )
                        .map(drop)
                })
            })
            .unwrap();

        let written_now = folder.written().unwrap();
        let document = folder.document().unwrap().unwrap();
        let lock = folder.lock().unwrap();
        let canvas_rows = BTreeMap::new();
        let tools = HashMap::new();
        let fields = HashMap::new();
        let bases = HashMap::from([(rev_v1.clone(), (heads_v1, written_v1))]);
        let names: BTreeSet<String> = ["shot".to_owned()].into_iter().collect();
        let canonical_names: HashMap<String, String> = [("shot".to_owned(), "shot".to_owned())].into_iter().collect();

        // 1. Non-overlapping edit against `rev_v1` merges cleanly at character level via Automerge!
        let mut told = Told::default();
        let parsed = wrote(
            "shot",
            &json!({
                "rev": rev_v1,
                "enhanced": {
                    "flux.3-klein/image": {
                        "prompt": "a silver fox in snow",
                        "negative_prompt": "blurry, watermark"
                    }
                }
            }),
            &mut told,
        )
        .unwrap();
        assert!(told.errors.is_empty(), "{:?}", told.errors);
        let mut planning = Planning {
            folder: &folder,
            lock: &lock,
            written: &written_now,
            canvas: &canvas_rows,
            document: &document,
            tools: &tools,
            bases: &bases,
            names: names.clone(),
            canonical_names: canonical_names.clone(),
            batch_attached: HashMap::new(),
            batch_detached: BTreeSet::new(),
            fields: &fields,
            force: false,
            told,
            changes: vec![],
            conflicts: vec![],
            kept: vec![],
            reads: values::reads_of(""),
            node_name: String::new(),
            edit_target: None,
            tool_slots: vec![],
            slot_targets: HashMap::new(),
            explicit_slots: HashMap::new(),
        };
        let planned = planning.plan(&parsed).unwrap();
        assert!(planning.told.errors.is_empty(), "{:?}", planning.told.errors);
        assert!(planning.conflicts.is_empty(), "{:?}", planning.conflicts);
        let Some(Write::Edit { ask, .. }) = planned.write else {
            panic!("expected Write::Edit");
        };
        assert_eq!(
            ask.fields[ENHANCED]["flux.3-klein/image"]["prompt"],
            json!("a silver fox in snow at dusk")
        );
        assert_eq!(
            ask.fields[ENHANCED]["flux.3-klein/image"]["negative_prompt"],
            json!("blurry, watermark")
        );

        // 2. Clearing `enhanced` with `null` against current rev emits `Value::Null`.
        let rev_now = node::rev_of(&document.heads());
        let bases_now = HashMap::from([(rev_now.clone(), (document.heads(), written_now.clone()))]);
        let mut told_clear = Told::default();
        let parsed_clear = wrote("shot", &json!({ "rev": rev_now, "enhanced": null }), &mut told_clear).unwrap();
        assert!(told_clear.errors.is_empty());
        let mut planning_clear = Planning {
            folder: &folder,
            lock: &lock,
            written: &written_now,
            canvas: &canvas_rows,
            document: &document,
            tools: &tools,
            bases: &bases_now,
            names,
            canonical_names,
            batch_attached: HashMap::new(),
            batch_detached: BTreeSet::new(),
            fields: &fields,
            force: false,
            told: told_clear,
            changes: vec![],
            conflicts: vec![],
            kept: vec![],
            reads: values::reads_of(""),
            node_name: String::new(),
            edit_target: None,
            tool_slots: vec![],
            slot_targets: HashMap::new(),
            explicit_slots: HashMap::new(),
        };
        let planned_clear = planning_clear.plan(&parsed_clear).unwrap();
        let Some(Write::Edit { ask: ask_clear, .. }) = planned_clear.write else {
            panic!("expected Write::Edit for clear");
        };
        assert_eq!(ask_clear.fields.get(ENHANCED), Some(&Value::Null));

        // 3. Invalid `enhanced` payload is rejected during `wrote()`.
        let mut told_bad = Told::default();
        let _ = wrote("shot", &json!({ "enhanced": { "sdxl/image": { "bad_key": "nope" } } }), &mut told_bad);
        assert!(told_bad.errors.iter().any(|e| e.path == "shot.enhanced"));
    }

    #[test]
    fn wrote_collapses_tool_field_mistake_and_multiple_unknown_keys() {
        let mut told = Told::default();
        let _ = wrote(
            "x",
            &json!({
                "kind": "image",
                "tool": "qwen-image-2/image",
                "prompt": "a fox",
                "aspect_ratio": "16:9",
            }),
            &mut told,
        );
        assert_eq!(told.errors.len(), 1, "expected 1 consolidated error, got {:?}", told.errors);
        assert!(told.errors[0].message.contains("qwen-image-2/image:"));
        assert!(told.errors[0].message.contains("prompt"));
        assert_eq!(told.errors[0].next, "cozy explain qwen-image-2/image");

        let mut told_multi = Told::default();
        let _ = wrote("y", &json!({ "foo": 1, "bar": 2, "baz": 3 }), &mut told_multi);
        assert_eq!(told_multi.errors.len(), 1, "expected 1 consolidated error, got {:?}", told_multi.errors);
        assert!(told_multi.errors[0].message.contains("foo"));
        assert!(told_multi.errors[0].message.contains("bar"));
        assert!(told_multi.errors[0].message.contains("baz"));
    }
}
