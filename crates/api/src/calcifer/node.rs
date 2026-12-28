//! A project as a file of nodes (tracker design/agent-api.md): a map of node name to node. Each node is its `kind`, its words, one tool
//! block keyed by the tool's id (its fields, model slots by name, and `loras`), `approved`, its `takes`, and the `rev` it was read at.
//! What a file can hold comes from the tools' own declarations (`GET /v1/tools`), never from running a package: `schema` as JSON Schema
//! 2020-12, `explain` in words.
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

use super::tool::{AUTO, EDIT, FieldType, Tool, ToolField};

/// What a node is: the page's node types.
pub const KINDS: [&str; 5] = ["image", "video", "audio", "text", "edit"];
/// Semantic asset categories for reference handling.
pub const ASSET_TYPES: [&str; 3] = ["character", "prop", "environment"];
/// A node's own keys, in the file's order; the tool block goes after `text`.
pub const KEYS: [&str; 13] = ["kind", "asset_type", "character", "video_timeline", "description", "text", "attached_to", "collapsed", "rewriter", "enhanced", "approved", "takes", "rev"];
/// A tool block's LoRAs, beside its fields and model slots.
pub const LORAS: &str = "loras";
/// What a take can be.
pub const STATES: [&str; 3] = ["done", "queued", "running"];

/// A node key that names a tool: `pkg/fn`, `org/pkg/fn@release`, or local code's `./dir/fn`.
pub fn is_tool(key: &str) -> bool {
    key.contains('/')
}

/// A tool id without its `@release`.
pub fn plain(id: &str) -> &str {
    id.split_once('@').map_or(id, |(plain, _)| plain)
}

/// What a node of a box is: an Edit's, else its file's kind.
pub fn kind_of<'a>(media: &'a str, tool: Option<&str>) -> &'a str {
    if tool.is_some_and(|tool| plain(tool) == EDIT) { "edit" } else { media }
}

/// The short id a read of the project at `heads` stamps on each node it gives: Calcifer maps it back to those heads.
pub fn rev_of(heads: &[String]) -> String {
    let mut heads = heads.to_vec();
    heads.sort();
    hex::encode(Sha256::digest(heads.join(",").as_bytes()))[..8].to_owned()
}

/// Edits from `a` to `b`, by character.
pub fn edits(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let next = (row[j + 1] + 1).min(row[j] + 1).min(diagonal + usize::from(x != y));
            diagonal = row[j + 1];
            row[j + 1] = next;
        }
    }
    row[b.len()]
}

/// What `word` is likely a typo of, among `known`: the closest within two edits, or one that starts with it.
pub fn near<'a>(word: &str, known: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let word = word.to_lowercase();
    let close = known.into_iter().map(|known| (edits(&word, &known.to_lowercase()), known));
    let close = close.filter(|(apart, known)| *apart <= 2.min(known.chars().count() / 2).max(1) || (word.len() >= 3 && known.starts_with(&word)));
    close.min_by_key(|(apart, _)| *apart).map(|(_, known)| known)
}

/// `GET /v1/projects/{id}/nodes`: the nodes asked, in the project's order, as the file holds them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Nodes {
    pub nodes: Map<String, Value>,
    /// How many takes of each node the file leaves out: the comment under its `takes:`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub older: BTreeMap<String, usize>,
    /// The rev each node carries.
    pub rev: String,
    /// What reading them said: a tool that can't be read, whose blocks show only what they set.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// `POST /v1/projects/{id}/apply`: nodes as a file holds them, each merged against its own rev. A take entry with only `file` names a
/// file held for the project (`sha256:<hex>`), which becomes the node's next take.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Apply {
    pub nodes: Map<String, Value>,
    /// Work it out and write nothing: `cozy diff`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub dry_run: bool,
    /// Local file kinds keyed by digest, exclusively for a dry run. No
    /// paths or file bytes cross this boundary. A write rejects these hints.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub preview_media: BTreeMap<crate::ids::Digest, String>,
    /// Where both sides changed a value, keep the file's.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub force_conflicts: bool,
}

/// What an apply did, or a dry run would do. Refused (`errors`, or `conflicts` without `force_conflicts`), it wrote nothing.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Applied {
    /// It wrote: one transaction, one entry of the project's history.
    pub applied: bool,
    /// Each node of the file, in its order.
    pub nodes: Vec<Outcome>,
    /// Each value it changes, as it is and as it would be.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub changes: Vec<Changed>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conflicts: Vec<Conflict>,
    /// What refuses it, each with its fix.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub errors: Vec<Said>,
    /// What it fixed and went on: a value clamped into its range, a mention of nothing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<Said>,
    /// What it left as it is: a take's own fields and a rewritten prompt, which are read-only.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<Said>,
    /// What the project changed since a node's rev that the file left as it was: the project's stands, and the file is rewritten to say so.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kept: Vec<Said>,
    /// Once written, each node of the file as it stands, with its new rev.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merged: Option<Nodes>,
    /// The commands that obviously follow: rendering what it changed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub next: Vec<String>,
}

/// One node of an apply.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Outcome {
    pub name: String,
    /// `created`, `configured` or `unchanged`.
    pub did: String,
    /// What changed of it: `prompt`, `approved 2`, `take 1`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub changed: Vec<String>,
}

/// A value an apply changes.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Changed {
    /// `shot_2.prompt`, or a node's name when it's made.
    pub path: String,
    pub before: Value,
    pub after: Value,
}

/// A value changed both in the file and in the project since the file's rev.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Conflict {
    pub path: String,
    pub yours: Value,
    pub theirs: Value,
    /// Who changed it since: `the page`, `the CLI`, `the API`.
    pub by: String,
    pub rev: String,
}

/// One line about one place in the file.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Said {
    pub path: String,
    pub message: String,
    /// Semantic checks identify one field and a recovery action for programmatic clients.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub code: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub remedy: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub next: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expected: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub available_takes: Option<Vec<u32>>,
}

impl Said {
    pub fn new(path: impl Into<String>, message: impl Into<String>) -> Self {
        Self { path: path.into(), message: message.into(), ..Default::default() }
    }
}

/// A tool's model slots as its block names them: each parameter once, a child call's `<call>.models.<parameter>` by its parameter, which a
/// box's `models` names every slot of. Its default with it.
pub fn model_slots(tool: &Tool) -> Vec<(String, Option<String>)> {
    let mut slots: Vec<(String, Option<String>)> = vec![];
    for slot in &tool.models {
        let key = slot.slot.rsplit_once(".models.").map_or(slot.slot.as_str(), |(_, param)| param);
        if !slots.iter().any(|(held, _)| held == key) {
            slots.push((key.to_owned(), slot.default.clone()));
        }
    }
    slots
}

/// A field's value when nothing sets it: its default, `[]` for a list, else null.
pub fn unset(field: &ToolField) -> Value {
    match (&field.default, field.ty) {
        (Some(value), _) => value.clone(),
        (None, FieldType::Group) if field.list => json!([]),
        (None, FieldType::Group) => Value::Object(field.members.iter().map(|member| (member.field.clone(), unset(member))).collect()),
        (None, FieldType::Slot) if field.multiple => json!([]),
        (None, FieldType::Timeline) => json!({"tracks": []}),
        (None, FieldType::Words | FieldType::Prompt) => json!(""),
        (None, _) => Value::Null,
    }
}

// The schema

const SCHEMA: &str = "https://json-schema.org/draft/2020-12/schema";
/// What a slot holds: a mention of a node, `<name>` or `<name.N>`.
const MENTION: &str = r"^<[A-Za-z0-9_-]+(\.[0-9]+)?>$";
const NAME: &str = r"^[A-Za-z0-9_-]+$";
const RATIO: &str = r"^[0-9]+(\.[0-9]+)?:[0-9]+(\.[0-9]+)?$";

/// JSON Schema 2020-12 for a file whose tool blocks are `tools`' (`cozy explain --schema`).
pub fn schema(tools: &[Tool]) -> Value {
    let mut defs = Map::new();
    let mut properties = Map::from_iter([
        ("kind".to_owned(), json!({"enum": KINDS, "description": "What it is. Implied by its tool, or by a take's file, on create"})),
        ("asset_type".to_owned(), json!({"enum": ["character", "prop", "environment", null], "description": "Semantic asset category for reference handling"})),
        ("video_timeline".to_owned(), json!({
            "description": "Multi-track video timeline on one frame clock (v2 canonical, v1 read-compatible). Use null to remove the draft.",
            "oneOf": [
                {"$ref": "#/$defs/video_timeline_v2"},
                {"$ref": "#/$defs/video_timeline_v1"},
                {"type": "null"}
            ]
        })),
        ("character".to_owned(), json!({
            "type":"object", "required":["raws","looks"],
            "description":"Character sources and Looks on an image node without a tool",
            "properties":{
                "raws":{"type":"array","items":{"type":"string"}},
                "looks":{"type":"array","items":{"type":"object"}}
            }
        })),
        ("description".to_owned(), json!({"type": "string", "description": "What it is, for whatever mentions it"})),
        ("text".to_owned(), json!({"type": "string", "description": "A text node's words: a mention of it reads them in place"})),
        ("attached_to".to_owned(), json!({"type": ["string", "null"], "description": "Text node only: host node name to attach beside on the canvas (layout metadata only; never a generation input)"})),
        ("collapsed".to_owned(), json!({"type": "boolean", "description": "Text node only: collapse the note to a compact strip on the canvas"})),
        ("rewriter".to_owned(), json!({"type": ["string", "null"], "description": "What rewrites its prompt before a render: `off` sends the prompt as you wrote it, `qwen4` or `native` picks one, null leaves it to Settings"})),
        ("enhanced".to_owned(), json!({
            "type": ["object", "null"],
            "readOnly": true,
            "description": "What the rewriter wrote from the prompt, by model (`<tool>` or `<tool>@<checkpoint>`). A render doesn't send one that says `active: false`: something it was written from has changed, or the box skips the rewrite or uses another model. It isn't for writing your own: put your own words in the prompt and set `rewriter: off`",
        })),
        ("approved".to_owned(), json!({"type": ["integer", "null"], "minimum": 1, "description": "The take it stands on"})),
        ("takes".to_owned(), json!({"type": "array", "items": {"$ref": "#/$defs/take"}})),
        ("rev".to_owned(), json!({"type": "string", "readOnly": true, "description": "The version of it this file was read from: `cozy apply` merges against it"})),
    ]);
    let mut patterns = Map::new();
    let mut dependent = Map::new();
    dependent.insert("video_timeline".to_owned(), json!({"properties":{"kind":{"const":"video"}}}));
    dependent.insert("character".to_owned(), json!({
        "properties":{"kind":{"const":"image"}},
        "propertyNames":{"not":{"pattern":"/"}}
    }));
    let mut unique_ids: Vec<&str> = Vec::with_capacity(tools.len());
    for tool in tools {
        if !unique_ids.contains(&tool.id.as_str()) {
            unique_ids.push(tool.id.as_str());
        }
    }
    for tool in tools {
        if defs.contains_key(&tool.id) {
            continue;
        }
        let def = pointer(&tool.id);
        defs.insert(tool.id.clone(), block_schema(tool));
        properties.insert(tool.id.clone(), json!({"$ref": format!("#/$defs/{def}")}));
        patterns.insert(format!("^{}@[^/@]+$", regex_escaped(&tool.id)), json!({"$ref": format!("#/$defs/{def}")}));
        let others: Vec<Value> = unique_ids.iter().filter(|id| **id != tool.id).map(|id| json!({"required": [id]})).collect();
        let mut tie = if tool.id == AUTO {
            json!({"properties": {"kind": {"enum": ["image", "video", "audio"]}}})
        } else {
            json!({"properties": {"kind": {"const": kind_of(&tool.makes, Some(&tool.id))}}})
        };
        if !others.is_empty() {
            tie["not"] = json!({"anyOf": others});
        }
        dependent.insert(tool.id.clone(), tie);
    }
    let shot_ref_schema = json!({
        "oneOf": [
            {
                "type": "object",
                "required": ["kind", "mention"],
                "additionalProperties": false,
                "properties": {
                    "kind": {"const": "mention"},
                    "mention": {"type": "string", "minLength": 1},
                    "label": {"type": ["string", "null"]},
                    "role": {"enum": ["reference", "voice", "style", "motion", null]},
                    "voice_owner": {"type": ["string", "null"]}
                }
            },
            {
                "type": "object",
                "required": ["kind", "shot_id", "selector"],
                "additionalProperties": false,
                "properties": {
                    "kind": {"const": "shot_frame"},
                    "shot_id": {"type": "string", "minLength": 1},
                    "selector": {
                        "oneOf": [
                            {"type": "object", "required": ["by", "frame"], "additionalProperties": false, "properties": {"by": {"const": "frame"}, "frame": {"type": "integer", "minimum": 0}}},
                            {"type": "object", "required": ["by", "at_s"], "additionalProperties": false, "properties": {"by": {"const": "seconds"}, "at_s": {"type": "number", "minimum": 0}}},
                            {"type": "object", "required": ["by"], "additionalProperties": false, "properties": {"by": {"const": "last"}}}
                        ]
                    },
                    "label": {"type": ["string", "null"]},
                    "subject": {"type": ["string", "null"]}
                }
            },
            {
                "type": "object",
                "required": ["kind", "key", "from_shot", "at", "mode", "role", "added_by"],
                "additionalProperties": false,
                "properties": {
                    "kind": {"const": "shot_anchor"},
                    "key": {"type": "string", "minLength": 1, "maxLength": 64},
                    "from_shot": {"type": "string", "minLength": 1},
                    "take_id": {"type": ["string", "null"]},
                    "at": {
                        "oneOf": [
                            {"type": "object", "required": ["kind", "at_s"], "additionalProperties": false, "properties": {"kind": {"const": "seconds"}, "at_s": {"type": "number", "minimum": 0}}},
                            {"type": "object", "required": ["kind", "frame"], "additionalProperties": false, "properties": {"kind": {"const": "frame"}, "frame": {"type": "integer", "minimum": 0}}},
                            {"type": "object", "required": ["kind"], "additionalProperties": false, "properties": {"kind": {"const": "last"}}},
                            {"type": "object", "required": ["kind"], "additionalProperties": false, "properties": {"kind": {"const": "auto"}, "from_s": {"type": ["number", "null"], "minimum": 0}, "until_s": {"type": ["number", "null"], "exclusiveMinimum": 0}}}
                        ]
                    },
                    "mode": {
                        "oneOf": [
                            {"type": "object", "required": ["mode"], "additionalProperties": false, "properties": {"mode": {"const": "frame"}}},
                            {"type": "object", "required": ["mode", "subject"], "additionalProperties": false, "properties": {"mode": {"const": "subject_cutout"}, "subject": {"type": "string", "minLength": 1}}},
                            {"type": "object", "required": ["mode", "description"], "additionalProperties": false, "properties": {"mode": {"const": "clean_background"}, "description": {"type": "string", "minLength": 1}}}
                        ]
                    },
                    "role": {"enum": ["world_state", "returns_subject", "returns_setting", "reference"]},
                    "description": {"type": "string"},
                    "resolved_sha256": {"type": ["string", "null"], "pattern": "^sha256:[a-f0-9]{64}$"},
                    "resolved_from_video_sha256": {"type": ["string", "null"], "pattern": "^sha256:[a-f0-9]{64}$"},
                    "added_by": {"enum": ["user", "qwen4"]}
                }
            },
            {
                "type": "object",
                "required": ["kind", "sha256", "media"],
                "additionalProperties": false,
                "properties": {
                    "kind": {"const": "digest"},
                    "sha256": {"type": "string", "pattern": "^sha256:[a-f0-9]{64}$"},
                    "media": {"enum": ["image", "video", "audio"]},
                    "take_id": {"type": ["string", "null"]},
                    "label": {"type": ["string", "null"]}
                }
            }
        ]
    });
    let shot_schema = json!({
        "type": "object",
        "required": ["id", "frames", "prompt"],
        "additionalProperties": false,
        "properties": {
            "id": {"type": "string", "minLength": 1, "pattern": "^[A-Za-z0-9_-]+$"},
            "label": {"type": ["string", "null"]},
            "color": {"type": ["integer", "null"], "minimum": 0, "maximum": 7},
            "frames": {"type": "integer", "minimum": 1, "maximum": 362},
            "prompt": {"type": "string"},
            "continue_from": {
                "type": ["object", "null"],
                "required": ["shot_id"],
                "additionalProperties": false,
                "properties": {
                    "shot_id": {"type": "string", "minLength": 1},
                    "carried_frames": {"enum": [22, 39, 56], "default": 22},
                    "out_frame": {"type": ["integer", "null"], "minimum": 22}
                }
            },
            "refs": {"type": "array", "items": shot_ref_schema},
            "keyframes": {
                "type": "array",
                "maxItems": 16,
                "items": {
                    "type": "object",
                    "required": ["image", "at_s"],
                    "additionalProperties": false,
                    "properties": {
                        "image": {"type": "string", "minLength": 1},
                        "at_s": {"type": "number", "minimum": 0}
                    }
                }
            },
            "edit_mode": {"enum": ["character_swap", "head_swap", "motion_transfer", "style_transfer", "vfx_edit", null]},
            "hear_source_audio": {"type": ["boolean", "null"]},
            "generate_audio": {"type": ["boolean", "null"]},
            "seed": {"type": ["integer", "null"], "minimum": 0},
            "quality": {"type": ["string", "null"]},
            "turbo": {"type": ["boolean", "null"]},
            "take": {"$ref": "#/$defs/video_timeline_shot_take"},
            "take_history": {"type": "array", "items": {"$ref": "#/$defs/video_timeline_shot_take"}},
            "prompt_edited_by": {"enum": ["user", "ai", null]},
            "synced_ledger_rev": {"type": "integer", "minimum": 0, "default": 0},
            "approved_take_id": {"type": ["string", "null"]}
        }
    });
    let clip_schema = json!({
        "type": "object",
        "required": ["id", "shot_id", "at", "in", "out"],
        "additionalProperties": false,
        "properties": {
            "id": {"type": "string", "minLength": 1},
            "shot_id": {"type": "string", "minLength": 1},
            "track": {"enum": ["V1", "V2"], "default": "V1"},
            "at": {"type": "integer", "minimum": 0},
            "in": {"type": "integer", "minimum": 0},
            "out": {"type": "integer", "minimum": 1},
            "audio_mode": {"enum": ["use_shot", "mute", "replace", "mix", null]},
            "audio_gain_db": {"type": ["number", "null"], "minimum": -60, "maximum": 12}
        }
    });
    let edit_source_schema = json!({
        "type": "object",
        "required": ["id", "at", "in", "out", "sha256"],
        "additionalProperties": false,
        "properties": {
            "id": {"type": "string", "minLength": 1},
            "at": {"type": "integer", "minimum": 0},
            "in": {"type": "integer", "minimum": 0},
            "out": {"type": "integer", "minimum": 1},
            "take_id": {"type": ["string", "null"]},
            "sha256": {"type": "string", "pattern": "^sha256:[a-f0-9]{64}$"},
            "source_mention": {"type": ["string", "null"]},
            "retain_audio": {"type": "boolean", "default": true}
        }
    });
    let audio_track_schema = json!({
        "type": "object",
        "required": ["id", "at", "in_s", "out_s", "sha256"],
        "additionalProperties": false,
        "properties": {
            "id": {"type": "string", "minLength": 1},
            "lane": {"type": "integer", "minimum": 0, "maximum": 3, "default": 0},
            "at": {"type": "integer", "minimum": 0},
            "in_s": {"type": "number", "minimum": 0},
            "out_s": {"type": "number", "exclusiveMinimum": 0},
            "take_id": {"type": ["string", "null"]},
            "sha256": {"type": "string", "pattern": "^sha256:[a-f0-9]{64}$"},
            "source_mention": {"type": ["string", "null"]},
            "feed_to_model": {"type": "boolean", "default": true},
            "gain_db": {"type": "number", "minimum": -60, "maximum": 12, "default": 0},
            "muted": {"type": "boolean", "default": false}
        }
    });
    defs.insert("video_timeline_v2".to_owned(), json!({
        "type": "object",
        "description": "Canonical multi-track video timeline v2: concrete <=15 s Shots, V1/V2 Clips, Edit Source clips, and time-aligned Audio tracks.",
        "required": ["version", "fps", "frames"],
        "additionalProperties": false,
        "properties": {
            "version": {"const": 2},
            "frames": {"type": "integer", "minimum": 1},
            "fps": {
                "type": "object",
                "required": ["num", "den"],
                "additionalProperties": false,
                "properties": {
                    "num": {"type": "integer", "minimum": 1},
                    "den": {"type": "integer", "minimum": 1}
                }
            },
            "shots": {"type": "array", "items": shot_schema},
            "clips": {"type": "array", "items": clip_schema},
            "edit_sources": {"type": "array", "items": edit_source_schema},
            "audio_tracks": {"type": "array", "items": audio_track_schema},
            "continuity": {"$ref": "#/$defs/video_timeline_continuity"}
        }
    }));
    defs.insert("video_timeline_continuity".to_owned(), json!({
        "type": ["object", "null"],
        "description": "VLM-observed & human-editable spatial/state continuity ledger (cl-1848).",
        "additionalProperties": false,
        "properties": {
            "version": {"const": 1},
            "setting": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "location": {"type": "string"},
                    "room_geometry": {"type": "string"},
                    "lighting": {"type": "string"},
                    "palette": {"type": "string"},
                    "audio_ambience": {"type": "string"},
                    "props": {
                        "type": "array",
                        "maxItems": 32,
                        "items": {
                            "type": "object",
                            "required": ["id", "name", "position", "state"],
                            "additionalProperties": false,
                            "properties": {
                                "id": {"type": "string", "pattern": "^[a-z0-9_-]{1,48}$"},
                                "name": {"type": "string"},
                                "position": {"type": "string"},
                                "state": {"type": "string"},
                                "last_updated_shot_id": {"type": ["string", "null"]}
                            }
                        }
                    },
                    "user_locked": {"type": "array", "items": {"type": "string"}}
                }
            },
            "entities": {
                "type": "array",
                "maxItems": 32,
                "items": {
                    "type": "object",
                    "required": ["id", "name", "kind", "origin"],
                    "additionalProperties": false,
                    "properties": {
                        "id": {"type": "string", "pattern": "^[a-z0-9_-]{1,48}$"},
                        "name": {"type": "string"},
                        "kind": {"enum": ["character", "animal", "prop"]},
                        "origin": {
                            "oneOf": [
                                {"type": "object", "required": ["kind", "mention"], "additionalProperties": false, "properties": {"kind": {"const": "user_referenced"}, "mention": {"type": "string"}}},
                                {"type": "object", "required": ["kind", "shot_id", "take_id"], "additionalProperties": false, "properties": {"kind": {"const": "invented_in_shot"}, "shot_id": {"type": "string"}, "take_id": {"type": "string"}}},
                                {"type": "object", "required": ["kind"], "additionalProperties": false, "properties": {"kind": {"const": "planned"}}}
                            ]
                        },
                        "appearance": {"type": "string"},
                        "blocking": {
                            "type": "object",
                            "additionalProperties": false,
                            "properties": {
                                "position": {"type": "string"},
                                "screen_side": {"enum": ["left", "center", "right", "offscreen", null]},
                                "facing": {"type": "string"}
                            }
                        },
                        "last_seen_shot_id": {"type": ["string", "null"]},
                        "best_anchor_key": {"type": ["string", "null"]},
                        "user_locked": {"type": "boolean"}
                    }
                }
            },
            "state_log": {
                "type": "array",
                "maxItems": 128,
                "items": {
                    "type": "object",
                    "required": ["shot_id", "take_id", "observed_at_ms", "summary", "source"],
                    "additionalProperties": false,
                    "properties": {
                        "shot_id": {"type": "string"},
                        "take_id": {"type": "string"},
                        "observed_at_ms": {"type": "integer", "minimum": 0},
                        "summary": {"type": "string"},
                        "deltas": {"type": "array", "maxItems": 12, "items": {"type": "string"}},
                        "visible_entities": {"type": "array", "items": {"type": "string"}},
                        "ending_entities": {"type": "array", "items": {"type": "string"}},
                        "setting_changed": {"type": "boolean"},
                        "source": {"enum": ["vlm_observed", "user_edited"]}
                    }
                }
            },
            "manual_notes": {"type": "string"},
            "revision": {"type": "integer", "minimum": 0}
        }
    }));
    defs.insert("video_timeline_shot_take".to_owned(), json!({
        "type": ["object", "null"],
        "required": ["take_id", "video_sha256", "model_frames", "input_digest"],
        "additionalProperties": false,
        "properties": {
            "take_id": {"type": "string", "minLength": 1},
            "run_id": {"type": ["string", "null"]},
            "video_sha256": {"type": "string", "pattern": "^sha256:[a-f0-9]{64}$"},
            "latents_sha256": {"type": ["string", "null"], "pattern": "^sha256:[a-f0-9]{64}$"},
            "model_frames": {"type": "integer", "minimum": 1},
            "content_offset_frames": {"type": "integer", "minimum": 0, "default": 0},
            "latents_carry_frames": {"enum": [0, 22, 39, 56], "default": 0},
            "input_digest": {"type": "string", "pattern": "^sha256:[a-f0-9]{64}$"},
            "seed": {"type": ["integer", "null"], "minimum": 0},
            "attempt": {"type": ["integer", "null"], "minimum": 1},
            "critique_summary": {"type": ["string", "null"]},
            "prompt_snapshot": {"type": ["string", "null"]},
            "created_at_ms": {"type": ["integer", "null"], "minimum": 0}
        }
    }));
    defs.insert("video_timeline_v1".to_owned(), json!({
        "type": "object",
        "description": "Legacy video timeline v1 (read-compatible; upgraded to v2 on execution/edit).",
        "required": ["version", "fps", "frames", "generate"],
        "additionalProperties": false,
        "properties": {
            "version": {"const": 1},
            "frames": {"type": "integer", "minimum": 1},
            "fps": {
                "type": "object",
                "required": ["num", "den"],
                "additionalProperties": false,
                "properties": {
                    "num": {"type": "integer", "minimum": 1},
                    "den": {"type": "integer", "minimum": 1}
                }
            },
            "source": {
                "type": ["object", "null"],
                "required": ["at", "in", "out", "sha256"],
                "additionalProperties": false,
                "properties": {
                    "at": {"type": "integer", "minimum": 0},
                    "in": {"type": "integer", "minimum": 0},
                    "out": {"type": "integer", "minimum": 1},
                    "take_id": {"type": ["string", "null"]},
                    "sha256": {"type": "string", "pattern": "^sha256:[a-f0-9]{64}$"}
                }
            },
            "generate": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["id", "start", "end", "prompt", "cut"],
                    "additionalProperties": false,
                    "properties": {
                        "id": {"type": "string", "minLength": 1},
                        "start": {"type": "integer", "minimum": 0},
                        "end": {"type": "integer", "minimum": 1},
                        "prompt": {"type": "string"},
                        "cut": {"type": "boolean"},
                        "same": {
                            "type": ["object", "null"],
                            "additionalProperties": false,
                            "properties": {
                                "look": {"type": "string"},
                                "people": {"type": "array", "items": {"type": "string"}},
                                "place": {"type": "string"},
                                "light": {"type": "string"},
                                "camera": {"type": "string"},
                                "sound": {"type": "string"},
                                "music": {"type": "string"}
                            }
                        },
                        "segments": {
                            "type": ["array", "null"],
                            "items": {
                                "type": "object",
                                "required": ["start", "end", "prompt"],
                                "additionalProperties": false,
                                "properties": {
                                    "start": {"type": "integer", "minimum": 0},
                                    "end": {"type": "integer", "minimum": 1},
                                    "prompt": {"type": "string"},
                                    "ends": {"type": "string"}
                                }
                            }
                        }
                    }
                }
            }
        }
    }));
    defs.insert("take".to_owned(), json!({
        "type": "object",
        "description": "A take is read-only, but one with only `file` imports that file, relative to the file, as the next take",
        "properties": {
            "number": {"type": "integer", "readOnly": true},
            "state": {"enum": STATES, "readOnly": true},
            "why": {"type": "string", "readOnly": true, "description": "Why a queued take waits, when none of its machines can run it"},
            "file": {"type": "string"},
            "id": {"type": "string", "readOnly": true, "description": "Stable project take identity when recorded"},
            "origin": {"enum": ["generated", "imported", "composed", "unknown"], "readOnly": true},
            "run": {"type": "integer", "readOnly": true, "description": "Project run number that made this take, when known"},
            "run_id": {"type": "string", "readOnly": true},
            "sha256": {"type": "string", "readOnly": true},
            "availability": {"enum": ["local", "remote", "missing", "unknown"], "readOnly": true},
            "media": {"type": "string", "readOnly": true},
            "width": {"type": "integer", "readOnly": true},
            "height": {"type": "integer", "readOnly": true},
            "frames": {"type": "integer", "readOnly": true},
            "fps": {"type": "number", "readOnly": true},
            "duration_ms": {"type": "integer", "readOnly": true},
            "sample_rate": {"type": "integer", "readOnly": true},
            "seed": {"type": "integer", "readOnly": true},
            "tool": {"type": "string", "readOnly": true},
            "routed": {"type": "object", "readOnly": true, "description": "Auto-routing provenance when generated via cozy/auto"},
            "inferred_params": {"type": "object", "readOnly": true, "description": "Invocation parameters inferred by the prompt enhancer for user-unset fields"},
            "warnings": {"type": "array", "items": {"type": "string"}, "readOnly": true},
            "seams": {"type": "array", "items": {"type": "integer"}, "readOnly": true},
            "shot": {"type": "object", "readOnly": true, "description": "The segments of a take made in several goes and their words, with --full"},
            "latents": {"type": "object", "readOnly": true},
            "fields": {"type": ["object", "null"], "readOnly": true, "description": "Recorded authoring fields with --full, null when unavailable"},
            "outputs": {"type": "object", "additionalProperties": {"type": "string"}, "readOnly": true},
            "execution_ms": {"type": "integer", "readOnly": true},
            "pickup": {"type": "object", "readOnly": true},
            "clips": {"type": "array", "items": {"type": "object"}, "readOnly": true},
        },
        "additionalProperties": false,
    }));
    defs.insert("node".to_owned(), json!({
        "type": "object",
        "properties": properties,
        "patternProperties": patterns,
        "additionalProperties": false,
        "dependentSchemas": dependent,
    }));
    json!({
        "$schema": SCHEMA,
        "title": "A Cozy project file: node name to node",
        "type": "object",
        "propertyNames": {"pattern": NAME},
        "additionalProperties": {"$ref": "#/$defs/node"},
        "$defs": defs,
    })
}

/// The schema of `tool`'s block: each field, each model slot, and `loras`.
pub fn block_schema(tool: &Tool) -> Value {
    let mut properties: Map<String, Value> = tool.fields.iter().map(|field| (field.field.clone(), field_schema(field))).collect();
    for (slot, default) in model_slots(tool) {
        let mut model = json!({"type": ["string", "null"], "description": "A model, [org/]name@release"});
        if let Some(default) = default {
            model["default"] = json!(default);
        }
        properties.insert(slot, model);
    }
    properties.insert(LORAS.to_owned(), json!({
        "type": "array",
        "items": {"type": "object", "properties": {"ref": {"type": "string"}, "strength": {"type": "number"}}, "required": ["ref"], "additionalProperties": false},
    }));
    let mut block = json!({"type": "object", "properties": properties, "additionalProperties": false});
    let description = [tool.label.as_str(), tool.description.as_str()].into_iter().filter(|said| !said.is_empty()).collect::<Vec<_>>().join(": ");
    if !description.is_empty() {
        block["description"] = json!(format!("{description}. Makes {}", tool.makes));
    }
    block
}

/// The schema of one field of a tool's struct.
pub fn field_schema(field: &ToolField) -> Value {
    let nullable = |ty: &str| if field.auto || !field.required { json!([ty, "null"]) } else { json!(ty) };
    let mut said = match field.ty {
        FieldType::Words | FieldType::Prompt => json!({"type": "string"}),
        FieldType::Toggle => json!({"type": nullable("boolean")}),
        FieldType::Number => {
            let mut number = json!({"type": nullable(if field.integer { "integer" } else { "number" })});
            if let Some(min) = field.min { number["minimum"] = json!(min); }
            if let Some(max) = field.longest.or(field.max) { number["maximum"] = json!(max); }
            if let Some(step) = field.step.filter(|step| *step > 0.0) { number["multipleOf"] = json!(step); }
            number
        }
        FieldType::Choice => {
            let mut options = field.options.clone().unwrap_or_default();
            if field.auto { options.push(Value::Null); }
            json!({"enum": options})
        }
        FieldType::Shape => match &field.ratios {
            Some(ratios) => json!({"enum": ratios.iter().cloned().chain([Value::Null]).collect::<Vec<_>>()}),
            None => json!({"type": ["string", "null"], "pattern": RATIO}),
        },
        FieldType::Slot => {
            let one = json!({"type": "string", "pattern": MENTION, "description": format!("a mention of a{} {} node", if field.accept.as_deref() == Some("image") || field.accept.as_deref() == Some("audio") { "n" } else { "" }, field.accept.as_deref().unwrap_or("media"))});
            if field.multiple { json!({"type": "array", "items": one}) } else { json!({"anyOf": [one, {"type": "null"}]}) }
        }
        FieldType::Group => {
            let members: Map<String, Value> = field.members.iter().map(|member| (member.field.clone(), field_schema(member))).collect();
            let row = json!({"type": "object", "properties": members, "additionalProperties": false});
            match field.list {
                true => {
                    let mut list = json!({"type": "array", "items": row});
                    if let Some(min) = field.min_items { list["minItems"] = json!(min); }
                    if let Some(max) = field.max_items { list["maxItems"] = json!(max); }
                    list
                }
                false => row,
            }
        }
        FieldType::Seed => json!({"type": ["integer", "null"], "minimum": 0, "description": "Null draws a new one each render"}),
        FieldType::Mapping => json!({"type": ["object", "null"]}),
        FieldType::Timeline => json!({
            "type": "object",
            "properties": {"tracks": {"type": "array", "maxItems": 1, "items": {"type": "object", "properties": {"clips": {"type": "array", "items": {
                "type": "object",
                "properties": {"clip": {"type": "string", "pattern": MENTION}, "in": {"type": "integer", "minimum": 0}, "out": {"type": "integer", "minimum": 1}, "frames": {"type": "integer", "minimum": 1}},
                "required": ["clip"],
                "additionalProperties": false,
            }}}, "additionalProperties": false}}},
            "additionalProperties": false,
        }),
    };
    if field.label.to_lowercase() != field.field.replace('_', " ") {
        said["title"] = json!(field.label);
    }
    if let Some(description) = &field.description {
        said["description"] = json!(said["description"].as_str().map_or_else(|| description.clone(), |ours| format!("{description} {ours}.")));
    }
    if let Some(default) = &field.default {
        said["default"] = default.clone();
    }
    said
}

/// `id` as one step of a JSON pointer.
fn pointer(id: &str) -> String {
    id.replace('~', "~0").replace('/', "~1")
}

fn regex_escaped(text: &str) -> String {
    text.chars().fold(String::new(), |mut out, c| {
        if "\\.^$|?*+()[]{}/".contains(c) {
            out.push('\\');
        }
        out.push(c);
        out
    })
}

// Explain

/// `cozy explain` with nothing: what a file holds, and the tools a block can be.
pub fn explain_file(tools: &[Tool]) -> Vec<String> {
    let mut lines = vec![
        "A file: node name to node, each in this order:".to_owned(),
        row("kind", "image, video, audio, text or edit; implied by its tool or a take's file"),
        row("asset_type", "character, prop or environment, or null"),
        row("video_timeline", "video node: multi-track v2 timeline (shots, V1/V2 clips, edit_sources, audio_tracks; v1 read-compatible)"),
        row("character", "image node without a tool: raws and looks. Each Look selects its approved take by ID"),
        row("description", "text, for whatever mentions it"),
        row("text", "a text node's words"),
        row("attached_to", "text node only: host node name to attach beside on the canvas, or null"),
        row("collapsed", "text node only: true to collapse on the canvas"),
        row("<tool id>", "the tool's id IS the YAML key (not `tool:`), mapping to its fields, model slots and loras: cozy explain <tool id>"),
        row("rewriter", "off sends the prompt as you wrote it; null leaves rewriting it to Settings"),
        row("enhanced", "read-only: what the rewriter wrote from the prompt, by model. active: false is one a render won't send"),
        row("approved", "a take number, or null"),
        row("takes", "read-only; an entry with only file: imports that file as the next take"),
        row("rev", "read-only: what apply merges against"),
        String::new(),
        "Example (new node — the tool id is a key, not a `tool:` field):".to_owned(),
        "  hero:".to_owned(),
        "    kind: image".to_owned(),
        "    qwen-image-2/image:".to_owned(),
        "      prompt: a fox in fresh snow".to_owned(),
        String::new(),
    ];
    lines.extend(tool_rows(tools.iter()));
    lines
}

/// `cozy explain <kind>`: a node of that kind, and the tools that make one.
pub fn explain_kind(kind: &str, tools: &[Tool]) -> Vec<String> {
    let making: Vec<&Tool> = tools.iter().filter(|tool| kind_of(&tool.makes, Some(&tool.id)) == kind).collect();
    let mut lines = vec![match kind {
        "text" => "text: words a mention reads in place, or a standalone note (no tool, no takes; un-mentioned notes never affect renders). Set attached_to: <node> to latch beside a host node's right edge and collapsed: true to compact it on the canvas".to_owned(),
        "edit" => "edit: videos and stills joined into one, by cozy/edit, free, with no machine".to_owned(),
        media => format!("{media}: a {media} file per take, made by its tool, or imported"),
    }];
    lines.extend(tool_rows(making.into_iter()));
    lines
}

fn tool_rows<'a>(tools: impl Iterator<Item = &'a Tool>) -> Vec<String> {
    let tools: Vec<&Tool> = tools.collect();
    if tools.is_empty() {
        return vec!["no tools listed: cozy package ls".to_owned()];
    }
    let width = tools.iter().map(|tool| tool.id.len()).max().unwrap_or(0);
    tools.iter().map(|tool| format!("{:width$}  {}, makes {}", tool.id, tool.named(), kind_of(&tool.makes, Some(&tool.id)))).collect()
}

/// `cozy explain <tool>[.field…]`: the tool's block, or one field of it, in words.
pub fn explain_tool(tool: &Tool, path: &[&str]) -> Result<Vec<String>, String> {
    let slots = model_slots(tool);
    let models = || slots.iter().map(|(slot, _)| slot.as_str());
    let Some((first, rest)) = path.split_first() else {
        let release = if tool.release.is_empty() { String::new() } else { format!(" {}", tool.release) };
        // Its first sentence: to a `:`, a `(`, or a `.` that ends one, so FLUX.2 and Qwen Image 2.1 stay whole.
        let first = tool.description.split([':', '(']).next().unwrap_or_default();
        let end = first.match_indices('.').map(|(at, _)| at).find(|&at| first[at + 1..].chars().next().is_none_or(char::is_whitespace));
        let first = first[..end.unwrap_or(first.len())].trim();
        let said = if first.is_empty() { tool.label.clone() } else { first.to_owned() };
        let mut lines = vec![format!("{}{release}: {said}. Makes {}", tool.id, kind_of(&tool.makes, Some(&tool.id)))];
        let mut rows = vec![];
        fields(&tool.fields, 0, &mut rows);
        for (slot, default) in &slots {
            rows.push((0, slot.clone(), default.as_ref().map_or_else(|| "model".to_owned(), |default| format!("model, default {default}"))));
        }
        rows.push((0, LORAS.to_owned(), "list of ref and strength".to_owned()));
        lines.extend(aligned(&rows));
        lines.extend(tool_example(tool));
        return Ok(lines);
    };
    let Some(field) = tool.fields.iter().find(|field| field.field == *first) else {
        if let Some((_, default)) = slots.iter().find(|(slot, _)| slot == first) {
            return Ok(vec![format!("{}.{first}: model{}", tool.id, default.as_ref().map_or_else(String::new, |default| format!(", default {default}")))]);
        }
        if *first == LORAS {
            return Ok(vec![format!("{}.{LORAS}: list of ref (a LoRA, [org/]name@release) and strength (default 1)", tool.id)]);
        }
        let known = tool.fields.iter().map(|field| field.field.as_str()).chain(models()).chain([LORAS]);
        return Err(no_field(&tool.id, first, near(first, known)));
    };
    let mut field = field;
    let mut at = format!("{}.{first}", tool.id);
    for step in rest {
        let Some(member) = field.members.iter().find(|member| member.field == *step) else {
            return Err(no_field(&at, step, near(step, field.members.iter().map(|member| member.field.as_str()))));
        };
        at = format!("{at}.{step}");
        field = member;
    }
    let mut lines = vec![format!("{at}: {}", words(field))];
    lines.extend(field.description.clone());
    let mut rows = vec![];
    if field.ty == FieldType::Prompt {
        let kind_hint = match &field.takes {
            Some(kinds) => or_list(kinds),
            None => "image, video, audio or text".to_owned(),
        };
        lines.push(format!(
            "structured: {{\"text\": \"...\", \"references\": [{{\"key\": \"<name>\", \"type\": \"{kind_hint}\", \"file\": \"<name or sha256:...>\", \"role\": \"edit|reference\"}}]}}"
        ));
        rows.push((1, "key".to_owned(), "reference name mentioned as <key> in text".to_owned()));
        rows.push((1, "type".to_owned(), kind_hint));
        rows.push((
            1,
            "file".to_owned(),
            format!(
                "attached file name (--file NAME=FILE), field path (--file {}.references.0.file=FILE), or sha256:<hex>",
                field.field
            ),
        ));
        rows.push((1, "role".to_owned(), "\"reference\" (default) or \"edit\"".to_owned()));
    }
    fields(&field.members, 0, &mut rows);
    lines.extend(aligned(&rows));
    if field.ty == FieldType::Timeline {
        lines.extend(timeline_example_lines("  "));
        lines.push(format!("schema: cozy explain --schema {at}"));
    }
    Ok(lines)
}

fn tool_example(tool: &Tool) -> Vec<String> {
    let kind = kind_of(&tool.makes, Some(&tool.id));
    if plain(&tool.id).trim_start_matches("_/") == super::tool::EDIT {
        let mut lines = vec![
            String::new(),
            "Example:".to_owned(),
            "  cut:".to_owned(),
            "    kind: edit".to_owned(),
            format!("    {}:", tool.id),
            "      fps: 24".to_owned(),
            "      timeline:".to_owned(),
        ];
        lines.extend(timeline_example_lines("        "));
        lines.push(format!("schema: cozy explain --schema {}.timeline", tool.id));
        return lines;
    }
    let mut lines = vec![
        String::new(),
        "Example (the tool id is a key, not a `tool:` field):".to_owned(),
        "  my_node:".to_owned(),
        format!("    kind: {kind}"),
        format!("    {}:", tool.id),
    ];
    if let Some(prompt) = tool.fields.iter().find(|f| matches!(f.ty, FieldType::Prompt | FieldType::Words) && !f.hidden) {
        lines.push(format!("      {}: \"...\"", prompt.field));
    } else if let Some(first) = tool.fields.iter().find(|f| !f.hidden) {
        lines.push(format!("      {}: ...", first.field));
    } else {
        lines.push("      {}".to_owned());
    }
    lines
}

fn timeline_example_lines(indent: &str) -> Vec<String> {
    vec![
        format!("{indent}tracks:"),
        format!("{indent}  - clips:"),
        format!("{indent}      - clip: \"<shot_01>\""),
        format!("{indent}      - clip: \"<shot_02>\""),
        format!("{indent}        in: 12"),
        format!("{indent}        out: 132"),
        format!("{indent}      - clip: \"<title_card>\""),
        format!("{indent}        frames: 48"),
    ]
}

fn no_field(at: &str, field: &str, near: Option<&str>) -> String {
    match near {
        Some(near) => format!("{at} has no field {field}. Did you mean {near}?"),
        None => format!("{at} has no field {field}"),
    }
}

fn fields(fields: &[ToolField], depth: usize, rows: &mut Vec<(usize, String, String)>) {
    for field in fields {
        rows.push((depth, field.field.clone(), words(field)));
        rows.extend(field.description.clone().map(|said| (depth, String::new(), said)));
        fields_of_group(field, depth, rows);
    }
}

fn fields_of_group(field: &ToolField, depth: usize, rows: &mut Vec<(usize, String, String)>) {
    if field.ty == FieldType::Group {
        fields(&field.members, depth + 1, rows);
    }
}

fn aligned(rows: &[(usize, String, String)]) -> Vec<String> {
    let width = rows.iter().map(|(depth, name, _)| depth * 2 + name.len()).max().unwrap_or(0) + 2;
    rows.iter().map(|(depth, name, said)| format!("{:width$}{said}", format!("{}{name}", "  ".repeat(*depth)))).collect()
}

fn row(name: &str, said: &str) -> String {
    format!("{name:13}{said}")
}

/// A field's type in words, its range, choices and default.
pub fn words(field: &ToolField) -> String {
    let default = |shown: &str| if field.default.is_some() { format!(", default {shown}") } else { String::new() };
    let value = |value: &Value| value.as_str().map_or_else(|| value.to_string(), str::to_owned);
    let default_value = field.default.as_ref().map(value).unwrap_or_default();
    let said = match field.ty {
        FieldType::Words => "text".to_owned(),
        FieldType::Prompt => match &field.takes {
            Some(kinds) => format!("text; <name> mentions a node ({} only)", or_list(kinds)),
            None => "text; <name> mentions a node".to_owned(),
        },
        FieldType::Toggle => format!("true or false{}{}", if field.auto { ", or null for the tool's choice" } else { "" }, default(&default_value)),
        FieldType::Number => {
            let number = |n: f64| if n.fract() == 0.0 { format!("{n:.0}") } else { n.to_string() };
            let range = match (field.min, field.longest.or(field.max)) {
                (Some(min), Some(max)) => format!("{}-{}", number(min), number(max)),
                _ => "a number".to_owned(),
            };
            let unit = field.unit.as_ref().map_or_else(String::new, |unit| format!(" {unit}"));
            let integer = if field.integer && field.step.is_none() { ", whole" } else { "" };
            let step = field.step.filter(|step| *step != 1.0).map_or_else(String::new, |step| format!(", in steps of {}", number(step)));
            format!("{range}{unit}{integer}{step}{}", default(&default_value))
        }
        FieldType::Choice => {
            let options: Vec<String> = field.options.iter().flatten().map(value).collect();
            format!("{}{}", or_list(&options), default(&default_value))
        }
        FieldType::Shape => match &field.ratios {
            Some(ratios) => format!("a ratio: {}{}", or_list(&ratios.iter().map(value).collect::<Vec<_>>()), default(&default_value)),
            None => format!("a ratio, width:height{}", default(&default_value)),
        },
        FieldType::Slot => {
            let one = format!("<{} node>", field.accept.as_deref().unwrap_or("media"));
            let described = if field.described { ", with its description" } else { "" };
            if field.multiple { format!("list of {one}{described}") } else { format!("{one}{described}") }
        }
        FieldType::Group if field.list => {
            let mut list = "list".to_owned();
            if let Some(min) = field.min_items.filter(|min| *min > 0) { list.push_str(&format!(", at least {min}")); }
            if let Some(max) = field.max_items { list.push_str(&format!(", at most {max}")); }
            list
        }
        FieldType::Group => "group".to_owned(),
        FieldType::Seed => "integer, default new each render".to_owned(),
        FieldType::Mapping => "mapping".to_owned(),
        FieldType::Timeline => "one track of clips, each clip: <name>, with in and out frames for part of a video, or frames for a still".to_owned(),
    };
    let label = (field.label.to_lowercase() != field.field.replace('_', " ")).then(|| field.label.to_lowercase());
    match (field.advanced, label) {
        (true, Some(label)) => format!("advanced: {label}; {said}"),
        (true, None) => format!("advanced; {said}"),
        (false, _) => said,
    }
}

/// `a`, `a or b`, `a, b or c`.
fn or_list(words: &[String]) -> String {
    match words {
        [] => String::new(),
        [one] => one.clone(),
        [rest @ .., last] => format!("{} or {last}", rest.join(", ")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calcifer::tool::{auto_tool_unified, edit};

    /// cl-1712: what a package says of a setting reaches `cozy explain`, its schema and, with that, Qwen4.
    #[test]
    fn a_setting_says_what_it_is_for() {
        let tool = crate::builtins::tool_of("minimax-h3/edit").unwrap();
        let field = tool.fields.iter().find(|field| field.field == "hear_source_audio").unwrap();
        let said = field.description.clone().expect("the package describes it");
        let lines = explain_tool(&tool, &[]).unwrap();
        let at = lines.iter().position(|line| line.starts_with("hear_source_audio ")).unwrap();
        assert_eq!((lines[at].ends_with("true or false, default true"), lines[at + 1].trim_start()), (true, said.as_str()), "{lines:#?}");
        assert_eq!(explain_tool(&tool, &["hear_source_audio"]).unwrap()[1..], [said.clone()]);
        let schema = block_schema(&tool);
        assert_eq!(schema["properties"]["hear_source_audio"]["description"], json!(said));
        assert!(schema["properties"]["turbo"].get("description").is_none());
        assert_eq!(explain_tool(&tool, &["turbo"]).unwrap().len(), 1);
        let seed = ToolField { ty: FieldType::Seed, description: Some("Which noise it starts from.".into()), ..ToolField::default() };
        assert_eq!(field_schema(&seed)["description"], "Which noise it starts from. Null draws a new one each render.");
    }

    #[test]
    fn schema_with_unified_auto_has_no_duplicate_defs_or_dependent_schemas() {
        let tools = vec![edit(), auto_tool_unified()];
        let doc = schema(&tools);
        let auto_props = doc["$defs"]["cozy/auto"]["properties"]
            .as_object()
            .expect("cozy/auto schema properties");
        for field in ["prompt", "aspect_ratio", "megapixels", "duration", "seed"] {
            assert!(auto_props.contains_key(field), "cozy/auto schema missing {field}");
        }
        let edit_not = doc["$defs"]["node"]["dependentSchemas"]["cozy/edit"]["not"]["anyOf"]
            .as_array()
            .expect("edit dependentSchema anyOf");
        assert_eq!(edit_not.len(), 1);
        assert_eq!(edit_not[0], json!({"required": ["cozy/auto"]}));
    }
}
