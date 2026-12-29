//! Atomic `edit_video_timeline` mutation tool & multi-error Rust validator for Qwen-4 Director
//! Chat (`cl-1846` §3 & §4).
//!
//! All times are authored in seconds (`f64`) and quantized deterministically to 24 fps integer
//! frames. Every op in `ops[]` applies in memory to a cloned [`Timeline`]; if ANY schema, H3
//! invocation, prompt grammar, reference, keyframe, boundary, edit source, audio track, continuity
//! ledger, or DAG cycle invariant fails, NOTHING is written and every diagnostic is returned in
//! one structured JSON payload so Qwen-4 can fix all errors in a single retry.
use std::collections::{BTreeMap, BTreeSet};

use api::{
    calcifer::node,
    canonical_prompt::{
        h3_sections::parse_section_line,
        six_section::{
            H3_MAX_AUDIO_REFERENCES, H3_MAX_IMAGE_REFERENCES, H3_MAX_REFERENCES,
            H3_MAX_VIDEO_REFERENCES,
        },
    },
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use strassen_media::timeline::{
    AudioTrackClip, BlockingState, CONTINUITY_LEDGER_VERSION, Clip, ClipAudioMode, ContinueFrom,
    ContinuityLedger, DepKind, EditSourceClip, EntityKind, EntityOrigin, EntityState,
    MAX_SHOT_FRAMES_H3, MAX_SHOT_KEYFRAMES, PropState, Rate, RefMediaKind,
    ScreenSide, Shot, ShotEditMode, ShotKeyframe, ShotRef, ShotRefRole, TIMELINE_V2,
    Timeline, VALID_CARRIED_FRAMES, VideoTrack, extract_bracketed_mentions, is_valid_sha256,
    is_valid_shot_id, name_key, parse_inline_frame_mention,
};

use super::{
    folder::{Folder, Lock},
    graph::{self, Span},
    nodes,
    written::Written,
};

pub(super) const TOOL_NAME: &str = "edit_video_timeline";
pub(super) const MAX_OPS_PER_CALL: usize = 64;
pub(super) const MAX_SHOTS: usize = 64;
pub(super) const MIN_SHOT_DURATION_S: f64 = 5.0;
pub(super) const MAX_SHOT_DURATION_S: f64 = 15.0;
pub(super) const DEFAULT_FPS: Rate = Rate { num: 24, den: 1 };

fn default_true() -> bool {
    true
}

/// Top-level arguments for `edit_video_timeline`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EditVideoTimelineArgs {
    pub summary: String,
    pub ops: Vec<TimelineOp>,
}

/// One atomic timeline edit operation (`#[serde(tag = "op", rename_all = "snake_case")]`).
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum TimelineOp {
    ReplacePlan {
        shots: Vec<ShotSpec>,
        #[serde(default)]
        clips: Option<Vec<ClipSpec>>,
        #[serde(default)]
        edit_sources: Option<Vec<EditSourceSpec>>,
        #[serde(default)]
        audio_tracks: Option<Vec<AudioTrackSpec>>,
        #[serde(default)]
        continuity_ledger: Option<ContinuityLedgerPatch>,
    },
    UpsertShot {
        id: String,
        #[serde(default)]
        label: Option<String>,
        #[serde(default)]
        duration_s: Option<f64>,
        #[serde(default)]
        prompt: Option<String>,
        #[serde(default)]
        refs: Option<Vec<RefSpec>>,
        #[serde(default)]
        keyframes: Option<Vec<KeyframeSpec>>,
        #[serde(default)]
        hear_source_audio: Option<bool>,
        #[serde(default)]
        generate_audio: Option<bool>,
        #[serde(default)]
        edit_mode: Option<Option<String>>,
        #[serde(default)]
        edit_source_id: Option<Option<String>>,
        #[serde(default)]
        continue_motion: Option<bool>,
        #[serde(default)]
        carried_frames: Option<u32>,
    },
    DeleteShot {
        id: String,
        #[serde(default = "default_true")]
        cascade_clips: bool,
    },
    UpsertClip {
        clip: ClipSpec,
    },
    DeleteClip {
        id: String,
    },
    SetBoundary {
        clip_id: String,
        continue_motion: bool,
        #[serde(default)]
        carried_frames: Option<u32>,
    },
    SetKeyframes {
        shot_id: String,
        keyframes: Vec<KeyframeSpec>,
    },
    SetRefs {
        shot_id: String,
        refs: Vec<RefSpec>,
    },
    UpsertEditSource {
        edit_source: EditSourceSpec,
    },
    DeleteEditSource {
        id: String,
    },
    UpsertAudioTrack {
        audio_track: AudioTrackSpec,
    },
    DeleteAudioTrack {
        id: String,
    },
    UpdateContinuityLedger {
        patch: ContinuityLedgerPatch,
    },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ShotSpec {
    pub id: String,
    #[serde(default)]
    pub label: Option<String>,
    pub duration_s: f64,
    pub prompt: String,
    #[serde(default)]
    pub refs: Option<Vec<RefSpec>>,
    #[serde(default)]
    pub keyframes: Option<Vec<KeyframeSpec>>,
    #[serde(default)]
    pub hear_source_audio: Option<bool>,
    #[serde(default)]
    pub generate_audio: Option<bool>,
    #[serde(default)]
    pub edit_mode: Option<String>,
    #[serde(default)]
    pub edit_source_id: Option<String>,
    #[serde(default)]
    pub continue_motion: Option<bool>,
    #[serde(default)]
    pub carried_frames: Option<u32>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ClipSpec {
    pub id: String,
    pub shot_id: String,
    #[serde(default = "default_track_name")]
    pub track: String,
    pub at_s: f64,
    #[serde(default)]
    pub in_s: Option<f64>,
    #[serde(default)]
    pub out_s: Option<f64>,
    #[serde(default)]
    pub continue_motion: Option<bool>,
    #[serde(default)]
    pub carried_frames: Option<u32>,
    #[serde(default)]
    pub audio_mode: Option<ClipAudioMode>,
    #[serde(default)]
    pub audio_gain_db: Option<f64>,
}

fn default_track_name() -> String {
    "V1".to_owned()
}

/// Reference Tray entry: accepts BOTH bare string shorthand (`"<Paul>"`, `"<shot-1:2.5s>"`) and
/// structured object `{ target, role?, voice_owner?, name?, looks? }`.
#[derive(Debug, Clone)]
pub(super) struct RefSpec {
    pub target: String,
    pub role: Option<String>,
    pub voice_owner: Option<String>,
    /// With `looks`: not the frame `target` names, but who or what is described so, called `name` in this shot.
    pub name: Option<String>,
    pub looks: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct RefSpecObject {
    target: String,
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    voice_owner: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    looks: Option<String>,
}

impl<'de> Deserialize<'de> for RefSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct RefVisitor;
        impl<'de> serde::de::Visitor<'de> for RefVisitor {
            type Value = RefSpec;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a reference string like `<Paul>` or an object `{ target, role?, voice_owner?, name?, looks? }`")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(RefSpec {
                    target: v.to_owned(),
                    role: None,
                    voice_owner: None,
                    name: None,
                    looks: None,
                })
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                let obj = RefSpecObject::deserialize(serde::de::value::MapAccessDeserializer::new(map))?;
                Ok(RefSpec {
                    target: obj.target,
                    role: obj.role,
                    voice_owner: obj.voice_owner,
                    name: obj.name,
                    looks: obj.looks,
                })
            }
        }
        deserializer.deserialize_any(RefVisitor)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct KeyframeSpec {
    pub image: String,
    pub at_s: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EditSourceSpec {
    pub id: String,
    pub source: String,
    pub at_s: f64,
    pub in_s: f64,
    pub out_s: f64,
    #[serde(default = "default_true")]
    pub retain_audio: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct AudioTrackSpec {
    pub id: String,
    pub source: String,
    pub at_s: f64,
    pub in_s: f64,
    pub out_s: f64,
    #[serde(default)]
    pub lane: u8,
    #[serde(default = "default_true")]
    pub feed_to_model: bool,
    #[serde(default)]
    pub gain_db: f64,
    #[serde(default)]
    pub muted: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct ContinuityLedgerPatch {
    pub location: Option<String>,
    pub room_geometry: Option<String>,
    pub lighting: Option<String>,
    pub palette: Option<String>,
    pub audio_ambience: Option<String>,
    pub props: Option<Vec<PropPatch>>,
    pub entities: Option<Vec<EntityPatch>>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PropPatch {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub position: String,
    #[serde(default)]
    pub state: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EntityPatch {
    pub id: String,
    pub name: String,
    #[serde(default = "default_entity_kind")]
    pub kind: EntityKind,
    #[serde(default)]
    pub mention: Option<String>,
    #[serde(default)]
    pub appearance: String,
    #[serde(default)]
    pub position: String,
    #[serde(default)]
    pub screen_side: Option<ScreenSide>,
    #[serde(default)]
    pub facing: String,
}

fn default_entity_kind() -> EntityKind {
    EntityKind::Character
}

/// One structured validation diagnostic returned to Qwen-4 for self-correction (`cl-1846` §4).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(super) struct TimelineValidationError {
    pub code: &'static str,
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub got: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected: Option<String>,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fix_example: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cycle: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edges: Option<Vec<CycleEdgeDetail>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(super) struct CycleEdgeDetail {
    pub from: String,
    pub to: String,
    pub kind: &'static str,
    pub path: String,
    pub value: String,
}

impl TimelineValidationError {
    fn simple(
        code: &'static str,
        path: impl Into<String>,
        got: Option<Value>,
        expected: Option<impl Into<String>>,
        message: impl Into<String>,
        fix_example: Option<Value>,
    ) -> Self {
        Self {
            code,
            path: path.into(),
            got,
            expected: expected.map(Into::into),
            message: message.into(),
            fix_example,
            cycle: None,
            edges: None,
        }
    }
}

/// Output of a validated atomic `edit_video_timeline` call ready to commit.
#[derive(Debug, Clone)]
pub(super) struct AppliedTimelineEdit {
    pub summary: String,
    pub timeline: Timeline,
    pub generation_order: Vec<String>,
    pub warnings: Vec<String>,
    pub dropped_rendered_shots: Vec<String>,
}

impl AppliedTimelineEdit {
    pub(super) fn confirmation_json(&self) -> Value {
        let total_duration_s =
            (f64::from(self.timeline.frames) / self.timeline.fps.as_f64() * 100.0).round() / 100.0;
        let mut out = json!({
            "ok": true,
            "committed": true,
            "summary": self.summary,
            "shot_count": self.timeline.shots.len(),
            "clip_count": self.timeline.clips.len(),
            "total_duration_s": total_duration_s,
            "generation_order": self.generation_order,
            "warnings": self.warnings,
        });
        if !self.dropped_rendered_shots.is_empty() {
            out["dropped_rendered_shots"] = json!(self.dropped_rendered_shots);
        }
        out
    }
}

/// Format the structured rejection JSON returned to Qwen-4 (`cl-1846` §4).
pub(super) fn format_rejection_json(
    errors: &[TimelineValidationError],
    retry_attempt: u8,
    max_retries: u8,
    retry_exhausted: bool,
    repeated_identical: bool,
) -> Value {
    let mut instruction = if retry_exhausted {
        format!(
            "Maximum self-correction retries ({max_retries}) reached for this turn. Nothing was written to the timeline. Stop calling edit_video_timeline and explain the remaining conflict cleanly to the user."
        )
    } else {
        "Nothing was written to the timeline. Fix every error above and call edit_video_timeline again with the corrected arguments.".to_owned()
    };
    if repeated_identical && !retry_exhausted {
        instruction.push_str(
            " You sent the exact same invalid payload again. Change the offending field(s) named in `errors[].path`.",
        );
    }
    json!({
        "ok": false,
        "committed": false,
        "retry_attempt": retry_attempt,
        "max_retries": max_retries,
        "retry_exhausted": retry_exhausted,
        "error_count": errors.len(),
        "errors": errors,
        "instruction": instruction,
    })
}

/// Exact JSON Schema exposed to Qwen-4 for `edit_video_timeline` (`cl-1846` §3).
pub(super) fn tool_schema() -> Value {
    json!({
        "name": TOOL_NAME,
        "description": "Atomically creates or modifies the focused video node's timeline (shots, clips, boundaries, keyframes, references, edit sources, audio tracks, and continuity ledger). All times are in seconds (24 fps). All ops validate together; if any check fails, nothing is written and exact diagnostics are returned so you can fix and retry.",
        "parameters": {
            "type": "object",
            "required": ["summary", "ops"],
            "additionalProperties": false,
            "properties": {
                "summary": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 120,
                    "description": "Short human-readable Undo label (e.g. 'Planned 5-shot alley fight (60s)' or 'Switched clip-2 to hard cut')."
                },
                "ops": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_OPS_PER_CALL,
                    "items": {
                        "type": "object",
                        "description": "Discriminated by `op`: replace_plan | upsert_shot | delete_shot | upsert_clip | delete_clip | set_boundary | set_keyframes | set_refs | upsert_edit_source | delete_edit_source | upsert_audio_track | delete_audio_track | update_continuity_ledger"
                    }
                }
            }
        }
    })
}

/// Snapshot of project boxes and media files used to validate `<BoxName>` references, media kinds,
/// video/audio trim bounds, and finished shot films on the focused video node.
pub(super) struct ProjectContext {
    boxes: BTreeMap<String, BoxInfo>,
    all_names: Vec<String>,
    rendered_shots: BTreeSet<String>,
}

struct BoxInfo {
    name: String,
    kind: String,
    main_sha256: Option<String>,
    take_id: Option<String>,
    frames: u64,
    duration_ms: u64,
}

impl ProjectContext {
    pub(super) fn from_snapshot(folder: &Folder, written: &Written, lock: &Lock) -> Self {
        Self::from_snapshot_for_box(folder, written, lock, None)
    }

    pub(super) fn from_snapshot_for_box(
        folder: &Folder,
        written: &Written,
        lock: &Lock,
        target_box: Option<&str>,
    ) -> Self {
        let mut boxes = BTreeMap::new();
        let mut all_names = Vec::new();
        for boxed in &written.boxes {
            let view = nodes::view(boxed, lock, folder);
            let latest = lock
                .asset(&boxed.name)
                .and_then(|a| a.latest_succeeded());
            let (main_sha256, take_id) = match latest {
                Some(v) => (v.main().cloned(), Some(v.id.clone())),
                None => (
                    super::format::approved_file(boxed.get("approved"), lock),
                    None,
                ),
            };
            let (frames, duration_ms) = main_sha256
                .as_deref()
                .and_then(|sha| lock.files.get(sha))
                .map(|f| (f.frames, f.lasts_ms()))
                .unwrap_or((0, 0));
            all_names.push(boxed.name.clone());
            boxes.insert(
                name_key(&boxed.name),
                BoxInfo {
                    name: boxed.name.clone(),
                    kind: view.kind.to_string(),
                    main_sha256,
                    take_id,
                    frames,
                    duration_ms,
                },
            );
        }
        let rendered_shots = target_box
            .and_then(|name| lock.asset(name))
            .map(|asset| {
                asset
                    .films
                    .iter()
                    .filter(|film| !film.is_failed())
                    .filter_map(|film| film.of_shot.as_ref().map(|of| name_key(&of.shot)))
                    .collect()
            })
            .unwrap_or_default();
        Self { boxes, all_names, rendered_shots }
    }

    fn has_rendered_film(&self, shot_id: &str) -> bool {
        self.rendered_shots.contains(&name_key(shot_id))
    }

    fn get(&self, name: &str) -> Option<&BoxInfo> {
        self.boxes.get(&name_key(name))
    }

    fn closest_names(&self, missing: &str) -> Vec<String> {
        let key = name_key(missing);
        let mut ranked: Vec<(&str, usize)> = self
            .all_names
            .iter()
            .map(|n| (n.as_str(), graph::edits(&key, &name_key(n))))
            .collect();
        ranked.sort_by_key(|&(n, d)| (d, n));
        ranked
            .into_iter()
            .take(3)
            .map(|(n, _)| format!("<{n}>"))
            .collect()
    }
}

/// Tracked per-clip continuation intent so all boundary checks validate cleanly even across
/// multi-op batches.
#[derive(Debug, Clone, Copy, Default)]
struct ClipBoundaryIntent {
    continue_motion: bool,
    carried_frames: u32,
}

#[derive(Debug, Clone)]
struct WorkingShot {
    shot: Shot,
    /// Exact authored seconds (`f64`) preserved for range diagnostics (`5.0..=15.0`).
    duration_s: f64,
    /// Optional explicit edit_source binding (`edit_source_id`).
    edit_source_id: Option<String>,
    /// Optional shot-level continuation shorthand (honored by `replace_plan` and `upsert_clip`).
    shorthand_continue: Option<bool>,
    shorthand_carried: Option<u32>,
    /// Explicitly authored refs to resolve & replace `shot.refs`; `None` preserves existing
    /// typed `ShotRef` entries (including `Digest { media, take_id, label }`, `ShotFrame { label, subject }`,
    /// and `Mention { label, role, voice_owner }`) untouched.
    authored_refs: Option<Vec<RefSpec>>,
}

/// Parse raw JSON text into typed `EditVideoTimelineArgs` with detailed schema diagnostics.
pub(super) fn parse_args(
    raw_arguments: &str,
) -> Result<EditVideoTimelineArgs, Vec<TimelineValidationError>> {
    let raw_val: Value = match serde_json::from_str(raw_arguments) {
        Ok(v) => v,
        Err(err) => {
            return Err(vec![TimelineValidationError::simple(
                "schema_malformed_json",
                "",
                Some(Value::String(raw_arguments.chars().take(240).collect())),
                Some("Valid JSON object `{ \"summary\": \"...\", \"ops\": [ ... ] }`"),
                format!(
                    "Malformed JSON at line {}, column {}: {err}. Output pure JSON without markdown fences.",
                    err.line(),
                    err.column()
                ),
                Some(json!({
                    "summary": "Planned 2-shot sequence",
                    "ops": [{ "op": "replace_plan", "shots": [] }]
                })),
            )]);
        }
    };

    parse_args_detailed(&raw_val)
}

/// Parse raw JSON text or `Value`, apply all `ops` atomically against `base` (cloned in memory),
/// and run the complete multi-error validator. Returns `Ok(AppliedTimelineEdit)` or ALL errors.
pub(super) fn parse_apply_and_validate(
    raw_arguments: &str,
    base: Option<&Timeline>,
    ctx: &ProjectContext,
) -> Result<AppliedTimelineEdit, Vec<TimelineValidationError>> {
    let args = parse_args(raw_arguments)?;
    apply_and_validate(&args, base, ctx)
}

/// Validate the raw JSON structure before typed deserialization so unknown fields receive
/// `node::near` suggestions and type/missing-field errors return structured paths.
fn parse_args_detailed(raw: &Value) -> Result<EditVideoTimelineArgs, Vec<TimelineValidationError>> {
    let mut errors = Vec::new();
    let Some(obj) = raw.as_object() else {
        return Err(vec![TimelineValidationError::simple(
            "schema_wrong_type",
            "",
            Some(raw.clone()),
            Some("JSON object with required keys `summary` and `ops`"),
            "Top-level arguments must be a JSON object.",
            Some(json!({ "summary": "Short Undo label", "ops": [] })),
        )]);
    };

    const TOP_KEYS: [&str; 2] = ["summary", "ops"];
    for key in obj.keys() {
        if !TOP_KEYS.contains(&key.as_str()) {
            let suggestion = node::near(key, TOP_KEYS);
            errors.push(TimelineValidationError::simple(
                "schema_unknown_field",
                key,
                Some(obj[key].clone()),
                Some(match suggestion {
                    Some(near) => format!("Remove `{key}`; did you mean `{near}`?"),
                    None => format!("Allowed top-level keys: {}", TOP_KEYS.join(", ")),
                }),
                format!(
                    "Unknown top-level field `{key}`.{}{}",
                    suggestion.map_or("", |_| " Did you mean `"),
                    suggestion.map_or_else(String::new, |s| format!("{s}`?"))
                ),
                None,
            ));
        }
    }

    match obj.get("summary") {
        None => errors.push(TimelineValidationError::simple(
            "schema_missing_field",
            "summary",
            None,
            Some("Non-empty string (1..=120 chars)"),
            "Missing required field `summary`.",
            Some(json!({ "summary": "Planned multi-shot timeline" })),
        )),
        Some(v) => match v.as_str() {
            None => errors.push(TimelineValidationError::simple(
                "schema_wrong_type",
                "summary",
                Some(v.clone()),
                Some("string (1..=120 chars)"),
                "`summary` must be a string.",
                None,
            )),
            Some(s) if s.trim().is_empty() || s.chars().count() > 120 => {
                errors.push(TimelineValidationError::simple(
                    "schema_wrong_type",
                    "summary",
                    Some(v.clone()),
                    Some("Non-empty string of at most 120 characters"),
                    "`summary` must be 1..=120 non-whitespace characters.",
                    None,
                ));
            }
            Some(_) => {}
        },
    }

    match obj.get("ops") {
        None => errors.push(TimelineValidationError::simple(
            "schema_missing_field",
            "ops",
            None,
            Some("Non-empty array of 1..=64 timeline op objects"),
            "Missing required field `ops`.",
            None,
        )),
        Some(Value::Array(arr)) => {
            if arr.is_empty() {
                errors.push(TimelineValidationError::simple(
                    "schema_empty_ops",
                    "ops",
                    Some(json!([])),
                    Some("Array with 1..=64 op objects"),
                    "`ops` cannot be empty; include at least one timeline operation.",
                    None,
                ));
            } else if arr.len() > MAX_OPS_PER_CALL {
                errors.push(TimelineValidationError::simple(
                    "schema_too_many_ops",
                    "ops",
                    Some(json!(arr.len())),
                    Some(format!("At most {MAX_OPS_PER_CALL} ops per call")),
                    format!(
                        "`ops` has {} operations, exceeding the per-call cap of {MAX_OPS_PER_CALL}.",
                        arr.len()
                    ),
                    None,
                ));
            } else {
                for (oi, item) in arr.iter().enumerate() {
                    precheck_op_json(oi, item, &mut errors);
                }
            }
        }
        Some(other) => errors.push(TimelineValidationError::simple(
            "schema_wrong_type",
            "ops",
            Some(other.clone()),
            Some("Array of timeline op objects"),
            "`ops` must be a JSON array.",
            None,
        )),
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    match serde_json::from_value::<EditVideoTimelineArgs>(raw.clone()) {
        Ok(args) => Ok(args),
        Err(err) => {
            let msg = err.to_string();
            let code = if msg.contains("unknown field") {
                "schema_unknown_field"
            } else if msg.contains("missing field") {
                "schema_missing_field"
            } else {
                "schema_wrong_type"
            };
            Err(vec![TimelineValidationError::simple(
                code,
                "ops",
                None,
                Some("Valid EditVideoTimelineArgs schema (see MiniMax-H3 Director Guide §4)"),
                msg,
                None,
            )])
        }
    }
}

const VALID_OPS: [&str; 13] = [
    "replace_plan",
    "upsert_shot",
    "delete_shot",
    "upsert_clip",
    "delete_clip",
    "set_boundary",
    "set_keyframes",
    "set_refs",
    "upsert_edit_source",
    "delete_edit_source",
    "upsert_audio_track",
    "delete_audio_track",
    "update_continuity_ledger",
];

const SHOT_KEYS: [&str; 12] = [
    "id",
    "label",
    "duration_s",
    "prompt",
    "refs",
    "keyframes",
    "hear_source_audio",
    "generate_audio",
    "edit_mode",
    "edit_source_id",
    "continue_motion",
    "carried_frames",
];

const CLIP_KEYS: [&str; 10] = [
    "id",
    "shot_id",
    "track",
    "at_s",
    "in_s",
    "out_s",
    "continue_motion",
    "carried_frames",
    "audio_mode",
    "audio_gain_db",
];

fn check_unknown_keys(
    obj: &Map<String, Value>,
    allowed: &[&str],
    prefix: &str,
    errors: &mut Vec<TimelineValidationError>,
) {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            let near = node::near(key, allowed.iter().copied());
            let path = if prefix.is_empty() {
                key.clone()
            } else {
                format!("{prefix}.{key}")
            };
            let hint = match near {
                Some(n) => format!("Did you mean `{n}`?"),
                None => format!("Allowed fields: {}", allowed.join(", ")),
            };
            errors.push(TimelineValidationError::simple(
                "schema_unknown_field",
                path,
                Some(obj[key].clone()),
                Some(hint.clone()),
                format!("Unknown field `{key}`. {hint}"),
                near.map(|n| json!({ n: obj[key] })),
            ));
        }
    }
}

fn check_finite_number(
    obj: &Map<String, Value>,
    field: &str,
    prefix: &str,
    required: bool,
    errors: &mut Vec<TimelineValidationError>,
) {
    let path = format!("{prefix}.{field}");
    match obj.get(field) {
        None if required => errors.push(TimelineValidationError::simple(
            "schema_missing_field",
            path,
            None,
            Some("Finite number in seconds (e.g. 10.0)"),
            format!("Missing required numeric field `{field}`."),
            None,
        )),
        Some(v) if !v.is_null() => {
            if !v.as_f64().is_some_and(f64::is_finite) {
                errors.push(TimelineValidationError::simple(
                    "schema_wrong_type",
                    path,
                    Some(v.clone()),
                    Some("Finite JSON number in seconds (not a string like \"12s\")"),
                    format!("`{field}` must be a finite number in seconds, got {v}."),
                    None,
                ));
            }
        }
        _ => {}
    }
}

fn precheck_op_json(oi: usize, item: &Value, errors: &mut Vec<TimelineValidationError>) {
    let prefix = format!("ops[{oi}]");
    let Some(obj) = item.as_object() else {
        errors.push(TimelineValidationError::simple(
            "schema_wrong_type",
            prefix,
            Some(item.clone()),
            Some("JSON object with `op` discriminator"),
            "Each item in `ops` must be a JSON object.",
            None,
        ));
        return;
    };
    let Some(op_val) = obj.get("op") else {
        errors.push(TimelineValidationError::simple(
            "schema_missing_field",
            format!("{prefix}.op"),
            None,
            Some(format!("One of: {}", VALID_OPS.join(" | "))),
            "Missing required `op` discriminator.",
            None,
        ));
        return;
    };
    let Some(op) = op_val.as_str() else {
        errors.push(TimelineValidationError::simple(
            "schema_wrong_type",
            format!("{prefix}.op"),
            Some(op_val.clone()),
            Some(format!("String: {}", VALID_OPS.join(" | "))),
            "`op` must be a string.",
            None,
        ));
        return;
    };
    if !VALID_OPS.contains(&op) {
        let near = node::near(op, VALID_OPS);
        errors.push(TimelineValidationError::simple(
            "schema_unknown_field",
            format!("{prefix}.op"),
            Some(json!(op)),
            Some(match near {
                Some(n) => format!("Did you mean `{n}`?"),
                None => format!("Valid ops: {}", VALID_OPS.join(", ")),
            }),
            format!(
                "Unknown op `{op}`.{}",
                near.map_or_else(String::new, |n| format!(" Did you mean `{n}`?"))
            ),
            None,
        ));
        return;
    }

    match op {
        "replace_plan" => {
            check_unknown_keys(
                obj,
                &["op", "shots", "clips", "edit_sources", "audio_tracks", "continuity_ledger"],
                &prefix,
                errors,
            );
            if let Some(Value::Array(shots)) = obj.get("shots") {
                for (si, s) in shots.iter().enumerate() {
                    if let Some(sobj) = s.as_object() {
                        let sp = format!("{prefix}.shots[{si}]");
                        check_unknown_keys(sobj, &SHOT_KEYS, &sp, errors);
                        check_finite_number(sobj, "duration_s", &sp, true, errors);
                    }
                }
            } else if obj.get("shots").is_none() {
                errors.push(TimelineValidationError::simple(
                    "schema_missing_field",
                    format!("{prefix}.shots"),
                    None,
                    Some("Array of ShotSpec objects"),
                    "`replace_plan` requires `shots`.",
                    None,
                ));
            }
            if let Some(Value::Array(clips)) = obj.get("clips") {
                for (ci, c) in clips.iter().enumerate() {
                    if let Some(cobj) = c.as_object() {
                        let cp = format!("{prefix}.clips[{ci}]");
                        check_unknown_keys(cobj, &CLIP_KEYS, &cp, errors);
                        check_finite_number(cobj, "at_s", &cp, true, errors);
                        check_finite_number(cobj, "in_s", &cp, false, errors);
                        check_finite_number(cobj, "out_s", &cp, false, errors);
                    }
                }
            }
            if let Some(patch_val) = obj.get("continuity_ledger").filter(|v| !v.is_null()) {
                precheck_continuity_patch_json(
                    patch_val,
                    &format!("{prefix}.continuity_ledger"),
                    errors,
                );
            }
        }
        "upsert_shot" => {
            let mut allowed = Vec::with_capacity(SHOT_KEYS.len() + 1);
            allowed.push("op");
            allowed.extend_from_slice(&SHOT_KEYS);
            check_unknown_keys(obj, &allowed, &prefix, errors);
            check_finite_number(obj, "duration_s", &prefix, false, errors);
        }
        "upsert_clip" => {
            check_unknown_keys(obj, &["op", "clip"], &prefix, errors);
            if let Some(cobj) = obj.get("clip").and_then(Value::as_object) {
                let cp = format!("{prefix}.clip");
                check_unknown_keys(cobj, &CLIP_KEYS, &cp, errors);
                check_finite_number(cobj, "at_s", &cp, true, errors);
                check_finite_number(cobj, "in_s", &cp, false, errors);
                check_finite_number(cobj, "out_s", &cp, false, errors);
            }
        }
        "set_boundary" => {
            check_unknown_keys(
                obj,
                &["op", "clip_id", "continue_motion", "carried_frames"],
                &prefix,
                errors,
            );
        }
        "set_keyframes" => {
            check_unknown_keys(obj, &["op", "shot_id", "keyframes"], &prefix, errors);
            if let Some(Value::Array(kfs)) = obj.get("keyframes") {
                for (ki, kf) in kfs.iter().enumerate() {
                    if let Some(kobj) = kf.as_object() {
                        let kp = format!("{prefix}.keyframes[{ki}]");
                        check_unknown_keys(kobj, &["image", "at_s"], &kp, errors);
                        check_finite_number(kobj, "at_s", &kp, true, errors);
                    }
                }
            }
        }
        "set_refs" => {
            check_unknown_keys(obj, &["op", "shot_id", "refs"], &prefix, errors);
        }
        "delete_shot" => {
            check_unknown_keys(obj, &["op", "id", "cascade_clips"], &prefix, errors);
        }
        "delete_clip" | "delete_edit_source" | "delete_audio_track" => {
            check_unknown_keys(obj, &["op", "id"], &prefix, errors);
        }
        "upsert_edit_source" => {
            check_unknown_keys(obj, &["op", "edit_source"], &prefix, errors);
            if let Some(eobj) = obj.get("edit_source").and_then(Value::as_object) {
                let ep = format!("{prefix}.edit_source");
                check_unknown_keys(
                    eobj,
                    &["id", "source", "at_s", "in_s", "out_s", "retain_audio"],
                    &ep,
                    errors,
                );
                check_finite_number(eobj, "at_s", &ep, true, errors);
                check_finite_number(eobj, "in_s", &ep, true, errors);
                check_finite_number(eobj, "out_s", &ep, true, errors);
            }
        }
        "upsert_audio_track" => {
            check_unknown_keys(obj, &["op", "audio_track"], &prefix, errors);
            if let Some(aobj) = obj.get("audio_track").and_then(Value::as_object) {
                let ap = format!("{prefix}.audio_track");
                check_unknown_keys(
                    aobj,
                    &["id", "source", "at_s", "in_s", "out_s", "lane", "feed_to_model", "gain_db", "muted"],
                    &ap,
                    errors,
                );
                check_finite_number(aobj, "at_s", &ap, true, errors);
                check_finite_number(aobj, "in_s", &ap, true, errors);
                check_finite_number(aobj, "out_s", &ap, true, errors);
            }
        }
        "update_continuity_ledger" => {
            check_unknown_keys(obj, &["op", "patch"], &prefix, errors);
            if let Some(patch_val) = obj.get("patch") {
                precheck_continuity_patch_json(patch_val, &format!("{prefix}.patch"), errors);
            }
        }
        _ => {}
    }
}

fn precheck_continuity_patch_json(
    val: &Value,
    path: &str,
    errors: &mut Vec<TimelineValidationError>,
) {
    const PATCH_KEYS: [&str; 7] = [
        "location",
        "room_geometry",
        "lighting",
        "palette",
        "audio_ambience",
        "props",
        "entities",
    ];
    const PROP_KEYS: [&str; 4] = ["id", "name", "position", "state"];
    const ENTITY_KEYS: [&str; 8] = [
        "id",
        "name",
        "kind",
        "mention",
        "appearance",
        "position",
        "screen_side",
        "facing",
    ];
    let Some(pobj) = val.as_object() else {
        return;
    };
    check_unknown_keys(pobj, &PATCH_KEYS, path, errors);
    if let Some(Value::Array(props)) = pobj.get("props") {
        for (pi, prop) in props.iter().enumerate() {
            if let Some(prop_obj) = prop.as_object() {
                check_unknown_keys(prop_obj, &PROP_KEYS, &format!("{path}.props[{pi}]"), errors);
            }
        }
    }
    if let Some(Value::Array(entities)) = pobj.get("entities") {
        for (ei, entity) in entities.iter().enumerate() {
            if let Some(ent_obj) = entity.as_object() {
                check_unknown_keys(
                    ent_obj,
                    &ENTITY_KEYS,
                    &format!("{path}.entities[{ei}]"),
                    errors,
                );
            }
        }
    }
}

pub(super) fn sec_to_frames(s: f64, fps: Rate) -> u32 {
    if !s.is_finite() || s <= 0.0 {
        0
    } else {
        (s * fps.as_f64()).round().min(f64::from(i32::MAX)) as u32
    }
}

fn parse_edit_mode(raw: &str) -> Option<ShotEditMode> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "vfx_edit" => Some(ShotEditMode::VfxEdit),
        "character_swap" => Some(ShotEditMode::CharacterSwap),
        "head_swap" => Some(ShotEditMode::HeadSwap),
        "motion_transfer" => Some(ShotEditMode::MotionTransfer),
        "style_transfer" => Some(ShotEditMode::StyleTransfer),
        _ => None,
    }
}

fn parse_track(raw: &str) -> Option<VideoTrack> {
    match raw.trim().to_ascii_uppercase().as_str() {
        "V1" => Some(VideoTrack::V1),
        "V2" => Some(VideoTrack::V2),
        _ => None,
    }
}

fn parse_ref_role(raw: &str) -> Option<ShotRefRole> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "character" | "prop" | "background" | "subject" | "reference" | "video" | "audio"
        | "world_state" => Some(ShotRefRole::Reference),
        "voice" | "voice_reference" => Some(ShotRefRole::Voice),
        "style" => Some(ShotRefRole::Style),
        "motion" => Some(ShotRefRole::Motion),
        _ => None,
    }
}

fn normalize_mention_target(target: &str) -> String {
    let t = target.trim();
    if t.starts_with('<') && t.ends_with('>') {
        t.to_owned()
    } else if is_valid_sha256(t) {
        t.to_owned()
    } else {
        format!("<{t}>")
    }
}

fn strip_angles(s: &str) -> &str {
    let t = s.trim();
    t.strip_prefix('<').and_then(|r| r.strip_suffix('>')).unwrap_or(t).trim()
}

pub(super) fn edit_source_display(es: &EditSourceClip) -> String {
    match es.source_mention.as_deref().map(str::trim) {
        Some(m) if !m.is_empty() && name_key(strip_angles(m)) != name_key(&es.id) => {
            format!("{} ({m})", es.id)
        }
        _ => es.id.clone(),
    }
}

pub(super) fn audio_track_display(at: &AudioTrackClip) -> String {
    match at.source_mention.as_deref().map(str::trim) {
        Some(m) if !m.is_empty() && name_key(strip_angles(m)) != name_key(&at.id) => {
            format!("{} ({m})", at.id)
        }
        _ => at.id.clone(),
    }
}

pub(super) fn same_media_source(
    old_sha256: &str,
    old_mention: Option<&str>,
    spec_source: &str,
) -> bool {
    let raw = strip_angles(spec_source);
    if is_valid_sha256(raw) {
        return raw.eq_ignore_ascii_case(old_sha256);
    }
    match old_mention {
        Some(m) => name_key(strip_angles(m)) == name_key(raw),
        None => true,
    }
}

fn shot_ref_display(r: &ShotRef) -> String {
    match r {
        ShotRef::Mention { mention, .. } => mention.clone(),
        ShotRef::ShotFrame { shot_id, selector, .. } => match r.whom() {
            Some((name, _)) => name.to_owned(),
            None => format!("<{shot_id}:{}>", selector.selector_text()),
        },
        ShotRef::Digest { sha256, label, .. } => {
            label.clone().unwrap_or_else(|| sha256.chars().take(18).collect())
        }
    }
}

fn shot_ref_matches_spec(old: &ShotRef, spec: &RefSpec) -> bool {
    let raw = spec.target.trim();
    match old {
        ShotRef::Digest { sha256, .. } => raw.eq_ignore_ascii_case(sha256),
        ShotRef::Mention { mention, .. } => {
            let old_inner = strip_angles(mention);
            let new_inner = strip_angles(raw);
            if old_inner.eq_ignore_ascii_case(new_inner) {
                return true;
            }
            match (graph::mention(old_inner), graph::mention(new_inner)) {
                (Some(a), Some(b)) => {
                    name_key(a.name) == name_key(b.name)
                        && a.span == b.span
                        && a.version == b.version
                        && a.part == b.part
                }
                _ => name_key(old_inner) == name_key(new_inner),
            }
        }
        ShotRef::ShotFrame { shot_id, selector, .. } => {
            // Somebody taken over from that shot stays them, whatever second is given now.
            if old.whom().is_some() || spec.looks.is_some() {
                return old.whom().zip(spec.name.as_deref()).is_some_and(|((name, _), now)| name_key(name) == name_key(now));
            }
            let new_inner = strip_angles(raw);
            parse_inline_frame_mention(new_inner).is_some_and(|p| {
                name_key(p.name) == name_key(shot_id) && p.selector == Some(*selector)
            })
        }
    }
}

pub(super) fn removed_shot_refs(old_refs: &[ShotRef], new_specs: &[RefSpec]) -> Vec<String> {
    old_refs
        .iter()
        .filter(|old| !new_specs.iter().any(|spec| shot_ref_matches_spec(old, spec)))
        .map(shot_ref_display)
        .collect()
}

fn shot_refs_differ(old_refs: &[ShotRef], new_specs: &[RefSpec]) -> bool {
    if old_refs.len() != new_specs.len() {
        return true;
    }
    old_refs.iter().zip(new_specs.iter()).any(|(old, spec)| {
        if !shot_ref_matches_spec(old, spec) {
            return true;
        }
        match old {
            ShotRef::Mention { role, voice_owner, .. } => {
                let old_role = role.unwrap_or(ShotRefRole::Reference);
                let new_role = spec
                    .role
                    .as_deref()
                    .and_then(parse_ref_role)
                    .unwrap_or(ShotRefRole::Reference);
                old_role != new_role || voice_owner.as_deref() != spec.voice_owner.as_deref()
            }
            ShotRef::Digest { media, .. } => match spec.role.as_deref() {
                Some("video") => *media != RefMediaKind::Video,
                Some("audio" | "voice_reference" | "voice") => *media != RefMediaKind::Audio,
                Some(_) => *media != RefMediaKind::Image,
                None => false,
            },
            ShotRef::ShotFrame { .. } => old.whom().map(|(_, looks)| looks) != spec.looks.as_deref().map(str::trim),
        }
    })
}

pub(super) fn clip_display(clip: &Clip) -> String {
    let track = match clip.track {
        VideoTrack::V1 => "V1",
        VideoTrack::V2 => "V2",
    };
    format!("{} ({track}, {})", clip.id, clip.shot_id)
}

fn clip_matches_spec(old: &Clip, spec: &ClipSpec, shot_frames: Option<u32>, fps: Rate) -> bool {
    if name_key(&old.shot_id) != name_key(&spec.shot_id) {
        return false;
    }
    if parse_track(&spec.track) != Some(old.track) {
        return false;
    }
    if sec_to_frames(spec.at_s, fps) != old.at {
        return false;
    }
    let spec_start = sec_to_frames(spec.in_s.unwrap_or(0.0), fps);
    let spec_end = match spec.out_s {
        Some(out_s) => sec_to_frames(out_s, fps),
        None => shot_frames.unwrap_or(old.end),
    };
    if spec_start != old.start || spec_end != old.end {
        return false;
    }
    let spec_audio_mode = spec.audio_mode.unwrap_or(match old.track {
        VideoTrack::V1 => ClipAudioMode::UseShot,
        VideoTrack::V2 => ClipAudioMode::Mute,
    });
    if old.effective_audio_mode() != spec_audio_mode {
        return false;
    }
    match (old.audio_gain_db, spec.audio_gain_db) {
        (None, None) => true,
        (Some(a), Some(b)) => (a - b).abs() <= 1e-6,
        _ => false,
    }
}

/// Whether `new` in the place of `old` shows another shot, or not all that `old` showed of it. Moving it, or showing more, takes nothing away.
pub(super) fn shows_less(old: &Clip, new: &ClipSpec, fps: Rate) -> bool {
    name_key(&old.shot_id) != name_key(&new.shot_id)
        || sec_to_frames(new.in_s.unwrap_or(0.0), fps) > old.start
        || new.out_s.is_some_and(|out_s| sec_to_frames(out_s, fps) < old.end)
}

pub(super) fn removed_or_replaced_clips(
    prior_clips: &[Clip],
    new_specs: &[ClipSpec],
    new_shot_frames: &BTreeMap<String, u32>,
    fps: Rate,
) -> Vec<String> {
    prior_clips
        .iter()
        .filter(|old| {
            !new_specs.iter().any(|spec| {
                let sf = new_shot_frames.get(&name_key(&spec.shot_id)).copied();
                clip_matches_spec(old, spec, sf, fps)
            })
        })
        .map(clip_display)
        .collect()
}

fn keyframe_matches_spec(old: &ShotKeyframe, spec: &KeyframeSpec) -> bool {
    let same_img = if is_valid_sha256(&old.image) || is_valid_sha256(spec.image.trim()) {
        old.image.eq_ignore_ascii_case(spec.image.trim())
    } else {
        let old_inner = strip_angles(&old.image);
        let new_inner = strip_angles(&spec.image);
        if old_inner.eq_ignore_ascii_case(new_inner) {
            true
        } else {
            match (
                parse_inline_frame_mention(old_inner),
                parse_inline_frame_mention(new_inner),
            ) {
                (Some(a), Some(b)) if a.selector.is_some() || b.selector.is_some() => {
                    name_key(a.name) == name_key(b.name) && a.selector == b.selector
                }
                _ => name_key(old_inner) == name_key(new_inner),
            }
        }
    };
    same_img && (old.at_s - spec.at_s).abs() <= 0.05
}

pub(super) fn removed_shot_keyframes(
    old_kfs: &[ShotKeyframe],
    new_specs: &[KeyframeSpec],
) -> Vec<String> {
    old_kfs
        .iter()
        .filter(|old| !new_specs.iter().any(|spec| keyframe_matches_spec(old, spec)))
        .map(|kf| format!("{}@{:.2}s", kf.image, kf.at_s))
        .collect()
}

fn apply_continuity_patch(
    existing: Option<ContinuityLedger>,
    patch: &ContinuityLedgerPatch,
    warnings: &mut Vec<String>,
) -> ContinuityLedger {
    let mut ledger = existing.unwrap_or_default();
    if ledger.version == 0 {
        ledger.version = CONTINUITY_LEDGER_VERSION;
    }
    let locked = &ledger.setting.user_locked;
    let mut set_setting_field = |field: &str, dest: &mut String, val: Option<&String>| {
        if let Some(v) = val {
            if locked.contains(field) {
                warnings.push(format!(
                    "Skipped locked continuity setting `{field}` (user_locked)."
                ));
            } else {
                *dest = v.clone();
            }
        }
    };
    set_setting_field("location", &mut ledger.setting.location, patch.location.as_ref());
    set_setting_field(
        "room_geometry",
        &mut ledger.setting.room_geometry,
        patch.room_geometry.as_ref(),
    );
    set_setting_field("lighting", &mut ledger.setting.lighting, patch.lighting.as_ref());
    set_setting_field("palette", &mut ledger.setting.palette, patch.palette.as_ref());
    set_setting_field(
        "audio_ambience",
        &mut ledger.setting.audio_ambience,
        patch.audio_ambience.as_ref(),
    );
    if let Some(props) = &patch.props {
        for p in props {
            let lock_key = format!("prop:{}", p.id);
            if ledger.setting.user_locked.contains(&lock_key) {
                warnings.push(format!("Skipped locked continuity prop `{}`.", p.id));
                continue;
            }
            if let Some(held) = ledger.setting.props.iter_mut().find(|x| x.id == p.id) {
                held.name = p.name.clone();
                held.position = p.position.clone();
                held.state = p.state.clone();
            } else {
                ledger.setting.props.push(PropState {
                    id: p.id.clone(),
                    name: p.name.clone(),
                    position: p.position.clone(),
                    state: p.state.clone(),
                    last_updated_shot_id: None,
                });
            }
        }
    }
    if let Some(entities) = &patch.entities {
        for e in entities {
            let origin = match &e.mention {
                Some(m) if !m.trim().is_empty() => EntityOrigin::UserReferenced {
                    mention: normalize_mention_target(m),
                },
                _ => EntityOrigin::Planned,
            };
            if let Some(held) = ledger.entities.iter_mut().find(|x| x.id == e.id) {
                if held.user_locked {
                    warnings.push(format!("Skipped locked continuity entity `{}`.", e.id));
                    continue;
                }
                held.name = e.name.clone();
                held.kind = e.kind;
                if !e.appearance.is_empty() {
                    held.appearance = e.appearance.clone();
                }
                if !e.position.is_empty() {
                    held.blocking.position = e.position.clone();
                }
                if e.screen_side.is_some() {
                    held.blocking.screen_side = e.screen_side;
                }
                if !e.facing.is_empty() {
                    held.blocking.facing = e.facing.clone();
                }
            } else {
                ledger.entities.push(EntityState {
                    id: e.id.clone(),
                    name: e.name.clone(),
                    kind: e.kind,
                    origin,
                    appearance: e.appearance.clone(),
                    blocking: BlockingState {
                        position: e.position.clone(),
                        screen_side: e.screen_side,
                        facing: e.facing.clone(),
                    },
                    last_seen_shot_id: None,
                    best_anchor_key: None,
                    user_locked: false,
                });
            }
        }
    }
    ledger.revision = ledger.revision.saturating_add(1);
    ledger
}

/// Whether `clips` are nothing but `shots` as a plan lays them by itself: each whole, once, on V1, right behind the one before.
fn one_after_another(clips: &[Clip], shots: &[Shot]) -> bool {
    let mut at = 0;
    clips.len() == shots.len()
        && shots.iter().all(|shot| {
            let from = at;
            at += shot.frames;
            clips.iter().any(|clip| {
                (name_key(&clip.shot_id), clip.track, clip.at, clip.start, clip.end) == (name_key(&shot.id), VideoTrack::V1, from, 0, shot.frames)
                    && clip.audio_mode.is_none()
                    && clip.audio_gain_db.is_none()
            })
        })
}

/// `shots` laid so, each in the clip it had among `prior`.
fn laid_in_order(shots: &[WorkingShot], prior: &[Clip]) -> Vec<Clip> {
    let mut at = 0;
    let mut clips: Vec<Clip> = Vec::with_capacity(shots.len());
    for shot in shots.iter().map(|ws| &ws.shot) {
        let had = prior.iter().find(|clip| name_key(&clip.shot_id) == name_key(&shot.id)).map(|clip| clip.id.clone());
        let id = had.unwrap_or_else(|| {
            let taken = |id: &String| prior.iter().chain(&clips).any(|clip| clip.id == *id);
            let named = (1..).map(|n| if n == 1 { format!("clip-{}", shot.id) } else { format!("clip-{}-{n}", shot.id) });
            named.into_iter().find(|id| !taken(id)).unwrap_or_default()
        });
        let from = at;
        at += shot.frames;
        clips.push(Clip { id, shot_id: shot.id.clone(), track: VideoTrack::V1, at: from, start: 0, end: shot.frames, audio_mode: None, audio_gain_db: None });
    }
    clips
}

/// What the notes on a plan's continuity say, each by what it's on, and that in words: "the light", "Mara". Two may be of one name.
pub(super) fn notes(ledger: Option<&ContinuityLedger>) -> Notes {
    let Some(ledger) = ledger else { return BTreeMap::new() };
    let room = &ledger.setting;
    let of_room = [("place", &room.location), ("room", &room.room_geometry), ("light", &room.lighting), ("colors", &room.palette), ("sound around it", &room.audio_ambience)];
    let props = room.props.iter().map(|prop| (("prop", prop.id.clone()), (prop.name.clone(), [prop.position.as_str(), &prop.state].join("; "))));
    let people = ledger.entities.iter().map(|one| {
        let side = one.blocking.screen_side.map(|side| format!("{side:?}")).unwrap_or_default();
        (("entity", one.id.clone()), (one.name.clone(), [one.appearance.as_str(), &one.blocking.position, &side, &one.blocking.facing].join("; ")))
    });
    of_room.iter().map(|(on, says)| (("room", (*on).to_owned()), (format!("the {on}"), (*says).clone()))).chain(props).chain(people)
        .filter(|(_, (_, says))| says.contains(char::is_alphanumeric)).collect()
}

/// What the notes that a chat wrote for one message say (`notes`).
pub(super) type Notes = BTreeMap<(&'static str, String), (String, String)>;

/// What of the notes on `current` `ops` write over or take away, but for what's in `own` as it stands: what each is on, in words.
pub(super) fn notes_taken(current: &Timeline, ops: &[TimelineOp], own: &Notes) -> Vec<String> {
    let mut ledger = current.continuity.clone();
    for op in ops {
        if let TimelineOp::UpdateContinuityLedger { patch } | TimelineOp::ReplacePlan { continuity_ledger: Some(patch), .. } = op {
            ledger = Some(apply_continuity_patch(ledger, patch, &mut vec![]));
        }
    }
    let after = notes(ledger.as_ref());
    notes(current.continuity.as_ref()).into_iter().filter(|(on, says)| after.get(on) != Some(says) && own.get(on) != Some(says)).map(|(_, (name, _))| name).collect()
}

/// Core atomic applier + comprehensive multi-error validator.
pub(super) fn apply_and_validate(
    args: &EditVideoTimelineArgs,
    base: Option<&Timeline>,
    ctx: &ProjectContext,
) -> Result<AppliedTimelineEdit, Vec<TimelineValidationError>> {
    let fps = base
        .map(|t| t.fps)
        .filter(|r| r.num > 0 && r.den > 0)
        .unwrap_or(DEFAULT_FPS);

    let mut errors = Vec::new();
    let mut warnings = Vec::new();

    // Seed working state from `base`, keeping existing `Shot.refs` intact unless explicitly
    // replaced by an op (`authored_refs: None`).
    let mut shots: Vec<WorkingShot> = base
        .map(|t| {
            t.shots
                .iter()
                .map(|s| WorkingShot {
                    duration_s: f64::from(s.frames) / fps.as_f64(),
                    shot: s.clone(),
                    edit_source_id: None,
                    shorthand_continue: None,
                    shorthand_carried: None,
                    authored_refs: None,
                })
                .collect()
        })
        .unwrap_or_default();

    let mut clips: Vec<Clip> = base.map(|t| t.clips.clone()).unwrap_or_default();
    let mut clip_intents: BTreeMap<String, ClipBoundaryIntent> = BTreeMap::new();
    if let Some(t) = base {
        for clip in &t.clips {
            if let Some(shot) = t.shot(&clip.shot_id)
                && let Some(cf) = &shot.continue_from
                && clip.start == 0
            {
                clip_intents.insert(
                    clip.id.clone(),
                    ClipBoundaryIntent {
                        continue_motion: true,
                        carried_frames: cf.carried_frames,
                    },
                );
            }
        }
    }
    let mut edit_sources: Vec<EditSourceClip> =
        base.map(|t| t.edit_sources.clone()).unwrap_or_default();
    let mut audio_tracks: Vec<AudioTrackClip> =
        base.map(|t| t.audio_tracks.clone()).unwrap_or_default();
    let mut continuity: Option<ContinuityLedger> = base.and_then(|t| t.continuity.clone());

    // Helper: resolve EditSourceSpec -> EditSourceClip (accumulating errors if invalid).
    let build_edit_source =
        |spec: &EditSourceSpec, path: &str, errs: &mut Vec<TimelineValidationError>| -> Option<EditSourceClip> {
            let mut ok = true;
            if spec.id.trim().is_empty() {
                errs.push(TimelineValidationError::simple(
                    "edit_source_invalid",
                    format!("{path}.id"),
                    Some(json!(spec.id)),
                    Some("Non-empty edit source ID"),
                    "Edit source `id` must be non-empty.",
                    None,
                ));
                ok = false;
            }
            if !spec.at_s.is_finite() || spec.at_s < 0.0 {
                errs.push(TimelineValidationError::simple(
                    "edit_source_invalid",
                    format!("{path}.at_s"),
                    Some(json!(spec.at_s)),
                    Some("at_s >= 0.0"),
                    format!("Edit source `{}` `at_s` must be >= 0.0.", spec.id),
                    None,
                ));
                ok = false;
            }
            if !spec.in_s.is_finite()
                || !spec.out_s.is_finite()
                || spec.in_s < 0.0
                || spec.out_s <= spec.in_s
            {
                errs.push(TimelineValidationError::simple(
                    "edit_source_invalid",
                    path,
                    Some(json!({ "in_s": spec.in_s, "out_s": spec.out_s })),
                    Some("0.0 <= in_s < out_s"),
                    format!("Edit source `{}` needs `0.0 <= in_s < out_s`.", spec.id),
                    None,
                ));
                ok = false;
            }
            let raw_name = strip_angles(&spec.source);
            let (sha256, take_id, mention) = if is_valid_sha256(raw_name) {
                (raw_name.to_owned(), None, None)
            } else if let Some(info) = ctx.get(raw_name) {
                if info.kind != "video" {
                    errs.push(TimelineValidationError::simple(
                        "edit_source_invalid",
                        format!("{path}.source"),
                        Some(json!(spec.source)),
                        Some("Existing video box (`kind == \"video\"`)"),
                        format!(
                            "Edit source `{}` references <{}> which is a `{}` box, not a video.",
                            spec.id, info.name, info.kind
                        ),
                        None,
                    ));
                    return None;
                }
                let Some(sha) = info.main_sha256.clone() else {
                    errs.push(TimelineValidationError::simple(
                        "edit_source_invalid",
                        format!("{path}.source"),
                        Some(json!(spec.source)),
                        Some("Video box with a rendered or imported video file"),
                        format!(
                            "Video box <{}> has no video file yet, so it cannot be an edit source.",
                            info.name
                        ),
                        None,
                    ));
                    return None;
                };
                if info.frames > 0 && u64::from(sec_to_frames(spec.out_s, fps)) > info.frames {
                    let max_s = (info.frames as f64) / fps.as_f64();
                    errs.push(TimelineValidationError::simple(
                        "edit_source_invalid",
                        format!("{path}.out_s"),
                        Some(json!(spec.out_s)),
                        Some(format!("out_s <= {max_s:.2}s ({} frames)", info.frames)),
                        format!(
                            "Edit source `{}` out_s ({:.2}s) exceeds <{}>'s duration ({max_s:.2}s).",
                            spec.id, spec.out_s, info.name
                        ),
                        None,
                    ));
                    ok = false;
                }
                (sha, info.take_id.clone(), Some(format!("<{}>", info.name)))
            } else {
                let near = ctx.closest_names(raw_name);
                errs.push(TimelineValidationError::simple(
                    "edit_source_invalid",
                    format!("{path}.source"),
                    Some(json!(spec.source)),
                    Some(if near.is_empty() {
                        "Existing video box in this project".to_owned()
                    } else {
                        format!("Existing video box (closest: {})", near.join(", "))
                    }),
                    format!("Edit source `{}` references missing video `{}`.", spec.id, spec.source),
                    None,
                ));
                return None;
            };
            if !ok {
                return None;
            }
            let start = sec_to_frames(spec.in_s, fps);
            let end = sec_to_frames(spec.out_s, fps).max(start + 1);
            Some(EditSourceClip {
                id: spec.id.clone(),
                at: sec_to_frames(spec.at_s, fps),
                start,
                end,
                take_id,
                sha256,
                source_mention: mention,
                retain_audio: spec.retain_audio,
            })
        };

    // Helper: resolve AudioTrackSpec -> AudioTrackClip.
    let build_audio_track =
        |spec: &AudioTrackSpec, path: &str, errs: &mut Vec<TimelineValidationError>| -> Option<AudioTrackClip> {
            let mut ok = true;
            if spec.id.trim().is_empty() {
                errs.push(TimelineValidationError::simple(
                    "audio_track_invalid",
                    format!("{path}.id"),
                    Some(json!(spec.id)),
                    Some("Non-empty audio track clip ID"),
                    "Audio track `id` must be non-empty.",
                    None,
                ));
                ok = false;
            }
            if !spec.at_s.is_finite() || spec.at_s < 0.0 {
                errs.push(TimelineValidationError::simple(
                    "audio_track_invalid",
                    format!("{path}.at_s"),
                    Some(json!(spec.at_s)),
                    Some("at_s >= 0.0"),
                    format!("Audio track `{}` `at_s` must be >= 0.0.", spec.id),
                    None,
                ));
                ok = false;
            }
            if !spec.in_s.is_finite()
                || !spec.out_s.is_finite()
                || spec.in_s < 0.0
                || spec.out_s <= spec.in_s
            {
                errs.push(TimelineValidationError::simple(
                    "audio_track_invalid",
                    path,
                    Some(json!({ "in_s": spec.in_s, "out_s": spec.out_s })),
                    Some("0.0 <= in_s < out_s"),
                    format!("Audio track `{}` needs `0.0 <= in_s < out_s`.", spec.id),
                    None,
                ));
                ok = false;
            }
            let raw_name = strip_angles(&spec.source);
            let (sha256, take_id, mention) = if is_valid_sha256(raw_name) {
                (raw_name.to_owned(), None, None)
            } else if let Some(info) = ctx.get(raw_name) {
                if !matches!(info.kind.as_str(), "audio" | "video") {
                    errs.push(TimelineValidationError::simple(
                        "audio_track_invalid",
                        format!("{path}.source"),
                        Some(json!(spec.source)),
                        Some("Existing audio or video box"),
                        format!(
                            "Audio track `{}` references <{}> (`{}`), which does not hold audio.",
                            spec.id, info.name, info.kind
                        ),
                        None,
                    ));
                    return None;
                }
                let Some(sha) = info.main_sha256.clone() else {
                    errs.push(TimelineValidationError::simple(
                        "audio_track_invalid",
                        format!("{path}.source"),
                        Some(json!(spec.source)),
                        Some("Audio/video box with a saved media file"),
                        format!("Box <{}> has no audio/video file yet.", info.name),
                        None,
                    ));
                    return None;
                };
                if info.duration_ms > 0 && spec.out_s > (info.duration_ms as f64) / 1000.0 + 0.05 {
                    let max_s = (info.duration_ms as f64) / 1000.0;
                    errs.push(TimelineValidationError::simple(
                        "audio_track_invalid",
                        format!("{path}.out_s"),
                        Some(json!(spec.out_s)),
                        Some(format!("out_s <= {max_s:.2}s")),
                        format!(
                            "Audio track `{}` out_s ({:.2}s) exceeds <{}>'s duration ({max_s:.2}s).",
                            spec.id, spec.out_s, info.name
                        ),
                        None,
                    ));
                    ok = false;
                }
                (sha, info.take_id.clone(), Some(format!("<{}>", info.name)))
            } else {
                let near = ctx.closest_names(raw_name);
                errs.push(TimelineValidationError::simple(
                    "audio_track_invalid",
                    format!("{path}.source"),
                    Some(json!(spec.source)),
                    Some(if near.is_empty() {
                        "Existing audio or video box".to_owned()
                    } else {
                        format!("Existing audio/video box (closest: {})", near.join(", "))
                    }),
                    format!("Audio track `{}` references missing asset `{}`.", spec.id, spec.source),
                    None,
                ));
                return None;
            };
            if !ok {
                return None;
            }
            Some(AudioTrackClip {
                id: spec.id.clone(),
                lane: spec.lane,
                at: sec_to_frames(spec.at_s, fps),
                start_s: spec.in_s,
                end_s: spec.out_s,
                take_id,
                sha256,
                source_mention: mention,
                feed_to_model: spec.feed_to_model,
                gain_db: spec.gain_db,
                muted: spec.muted,
            })
        };

    // Helper: build a Clip from ClipSpec (recording trim/track errors early when invalid).
    let build_clip = |spec: &ClipSpec,
                      path: &str,
                      shots_ref: &[WorkingShot],
                      errs: &mut Vec<TimelineValidationError>|
     -> (Clip, Option<ClipBoundaryIntent>) {
        let track = parse_track(&spec.track).unwrap_or_else(|| {
            errs.push(TimelineValidationError::simple(
                "schema_wrong_type",
                format!("{path}.track"),
                Some(json!(spec.track)),
                Some("\"V1\" or \"V2\""),
                format!("Clip `{}` track must be \"V1\" or \"V2\", got {:?}.", spec.id, spec.track),
                None,
            ));
            VideoTrack::V1
        });
        if !spec.at_s.is_finite() || spec.at_s < 0.0 {
            errs.push(TimelineValidationError::simple(
                "clip_trim_out_of_bounds",
                format!("{path}.at_s"),
                Some(json!(spec.at_s)),
                Some("Finite at_s >= 0.0"),
                format!("Clip `{}` `at_s` must be >= 0.0.", spec.id),
                None,
            ));
        }
        let shot_len = shots_ref
            .iter()
            .find(|s| name_key(&s.shot.id) == name_key(&spec.shot_id))
            .map(|s| (s.duration_s, s.shot.frames));
        let in_s = spec.in_s.unwrap_or(0.0);
        let out_s = spec.out_s.unwrap_or_else(|| shot_len.map_or(0.0, |(d, _)| d));
        if let Some((shot_dur_s, shot_frames)) = shot_len {
            let in_f = sec_to_frames(in_s, fps);
            let out_f = if spec.out_s.is_none() {
                shot_frames
            } else {
                sec_to_frames(out_s, fps)
            };
            if !in_s.is_finite()
                || !out_s.is_finite()
                || in_s < 0.0
                || out_s <= in_s
                || out_s > shot_dur_s + 0.021
                || out_f <= in_f
                || out_f > shot_frames
            {
                errs.push(TimelineValidationError::simple(
                    "clip_trim_out_of_bounds",
                    path,
                    Some(json!({ "in_s": in_s, "out_s": out_s })),
                    Some(format!("0.0 <= in_s < out_s <= {shot_dur_s:.2}s")),
                    format!(
                        "Clip `{}` trim [{in_s:.2}s, {out_s:.2}s) is outside shot `{}` duration ({shot_dur_s:.2}s).",
                        spec.id, spec.shot_id
                    ),
                    None,
                ));
            }
        }
        let in_f = sec_to_frames(in_s, fps);
        let out_f = if spec.out_s.is_none() {
            shot_len.map_or(0, |(_, f)| f)
        } else {
            sec_to_frames(out_s, fps)
        };
        let intent = if spec.continue_motion.is_some() || spec.carried_frames.is_some() {
            let cm = spec
                .continue_motion
                .unwrap_or_else(|| spec.carried_frames.is_some_and(|c| c > 0));
            let cf = spec.carried_frames.unwrap_or(if cm { 22 } else { 0 });
            Some(ClipBoundaryIntent {
                continue_motion: cm,
                carried_frames: cf,
            })
        } else if in_f == 0 {
            shots_ref
                .iter()
                .find(|s| name_key(&s.shot.id) == name_key(&spec.shot_id))
                .filter(|ws| ws.shorthand_continue.is_some() || ws.shorthand_carried.is_some())
                .map(|ws| {
                    let cm = ws
                        .shorthand_continue
                        .unwrap_or_else(|| ws.shorthand_carried.is_some_and(|c| c > 0));
                    let cf = ws.shorthand_carried.unwrap_or(if cm { 22 } else { 0 });
                    ClipBoundaryIntent {
                        continue_motion: cm,
                        carried_frames: cf,
                    }
                })
        } else {
            None
        };
        (
            Clip {
                id: spec.id.clone(),
                shot_id: spec.shot_id.clone(),
                track,
                at: sec_to_frames(spec.at_s, fps),
                start: in_f,
                end: out_f,
                audio_mode: spec.audio_mode,
                audio_gain_db: spec.audio_gain_db,
            },
            intent,
        )
    };

    let mut pruned_shots = false;
    let mut dropped_rendered_shots: Vec<String> = Vec::new();
    // Enforce the 5–15 s duration rule, non-empty prompt rule, and prompt-grammar checks ONLY on
    // shots created or modified in those fields by THIS call so a user's untouched shot never
    // blocks editing another shot (structural `validate_detailed()` still runs on the whole plan).
    let mut duration_touched_shots: BTreeSet<String> = BTreeSet::new();
    let mut prompt_touched_shots: BTreeSet<String> = BTreeSet::new();
    let mut refs_touched_shots: BTreeSet<String> = BTreeSet::new();

    // Execute every op in sequence.
    for (oi, op) in args.ops.iter().enumerate() {
        let op_path = format!("ops[{oi}]");
        match op {
            TimelineOp::ReplacePlan {
                shots: shot_specs,
                clips: clip_specs,
                edit_sources: es_specs,
                audio_tracks: at_specs,
                continuity_ledger,
            } => {
                pruned_shots = true;
                let prior_shots_ordered: Vec<Shot> =
                    std::mem::take(&mut shots).into_iter().map(|ws| ws.shot).collect();
                let prior_by_key: BTreeMap<String, &Shot> = prior_shots_ordered
                    .iter()
                    .map(|s| (name_key(&s.id), s))
                    .collect();
                let prior_clips = std::mem::take(&mut clips);
                let prior_intents = std::mem::take(&mut clip_intents);

                // Preserve existing `edit_sources` when omitted (`None`); warn on explicit removals.
                if let Some(specs) = es_specs {
                    let prior_es = std::mem::take(&mut edit_sources);
                    for (ei, es) in specs.iter().enumerate() {
                        if let Some(built) = build_edit_source(
                            es,
                            &format!("{op_path}.edit_sources[{ei}]"),
                            &mut errors,
                        ) {
                            edit_sources.push(built);
                        }
                    }
                    let removed_es: Vec<String> = prior_es
                        .iter()
                        .filter(|old| {
                            !specs.iter().any(|s| {
                                s.id == old.id
                                    && same_media_source(
                                        &old.sha256,
                                        old.source_mention.as_deref(),
                                        &s.source,
                                    )
                            })
                        })
                        .map(edit_source_display)
                        .collect();
                    if !removed_es.is_empty() {
                        warnings.push(format!(
                            "replace_plan removed edit source(s): {}. Tell the user these source videos were removed (Undo restores them).",
                            removed_es.join(", ")
                        ));
                    }
                }

                // Preserve existing `audio_tracks` when omitted (`None`); warn on explicit removals.
                if let Some(specs) = at_specs {
                    let prior_at = std::mem::take(&mut audio_tracks);
                    for (ai, at) in specs.iter().enumerate() {
                        if let Some(built) = build_audio_track(
                            at,
                            &format!("{op_path}.audio_tracks[{ai}]"),
                            &mut errors,
                        ) {
                            audio_tracks.push(built);
                        }
                    }
                    let removed_at: Vec<String> = prior_at
                        .iter()
                        .filter(|old| {
                            !specs.iter().any(|s| {
                                s.id == old.id
                                    && same_media_source(
                                        &old.sha256,
                                        old.source_mention.as_deref(),
                                        &s.source,
                                    )
                            })
                        })
                        .map(audio_track_display)
                        .collect();
                    if !removed_at.is_empty() {
                        warnings.push(format!(
                            "replace_plan removed audio track(s): {}. Tell the user these audio tracks were removed (Undo restores them).",
                            removed_at.join(", ")
                        ));
                    }
                }

                for (si, spec) in shot_specs.iter().enumerate() {
                    let skey = name_key(&spec.id);
                    let prev = prior_by_key.get(&skey).copied();
                    match prev {
                        None => {
                            duration_touched_shots.insert(skey.clone());
                            prompt_touched_shots.insert(skey.clone());
                            if spec.refs.is_some() {
                                refs_touched_shots.insert(skey.clone());
                            }
                        }
                        Some(old) => {
                            let old_dur_s = f64::from(old.frames) / fps.as_f64();
                            if !spec.duration_s.is_finite()
                                || sec_to_frames(spec.duration_s, fps) != old.frames
                                || (spec.duration_s - old_dur_s).abs()
                                    > 0.5 / fps.as_f64() + 1e-6
                            {
                                duration_touched_shots.insert(skey.clone());
                            }
                            if spec.prompt != old.prompt {
                                prompt_touched_shots.insert(skey.clone());
                            }
                            if let Some(new_refs) = &spec.refs
                                && shot_refs_differ(&old.refs, new_refs)
                            {
                                refs_touched_shots.insert(skey.clone());
                            }
                        }
                    }

                    let edit_mode = match &spec.edit_mode {
                        None => prev.and_then(|s| s.edit_mode).filter(|_| !edit_sources.is_empty()),
                        Some(raw) => match parse_edit_mode(raw) {
                            Some(m) => Some(m),
                            None => {
                                errors.push(TimelineValidationError::simple(
                                    "edit_source_shot_mismatch",
                                    format!("shots[{si}].edit_mode"),
                                    Some(json!(raw)),
                                    Some("One of: vfx_edit | character_swap | head_swap | motion_transfer | style_transfer"),
                                    format!("Unknown edit_mode `{raw}` on shot `{}`.", spec.id),
                                    None,
                                ));
                                None
                            }
                        },
                    };

                    let (preserved_refs, authored_refs) = match &spec.refs {
                        None => (prev.map(|s| s.refs.clone()).unwrap_or_default(), None),
                        Some(new_refs) => {
                            if let Some(old) = prev {
                                let removed = removed_shot_refs(&old.refs, new_refs);
                                if !removed.is_empty() {
                                    warnings.push(format!(
                                        "replace_plan removed reference(s) from shot `{}`: {}. Tell the user these references were removed (Undo restores them).",
                                        spec.id,
                                        removed.join(", ")
                                    ));
                                }
                            }
                            (
                                prev.map(|s| s.refs.clone()).unwrap_or_default(),
                                Some(new_refs.clone()),
                            )
                        }
                    };

                    let keyframes = match &spec.keyframes {
                        None => prev.map(|s| s.keyframes.clone()).unwrap_or_default(),
                        Some(new_kfs) => {
                            if let Some(old) = prev {
                                let removed = removed_shot_keyframes(&old.keyframes, new_kfs);
                                if !removed.is_empty() {
                                    warnings.push(format!(
                                        "replace_plan removed keyframe(s) from shot `{}`: {}. Tell the user these keyframes were removed (Undo restores them).",
                                        spec.id,
                                        removed.join(", ")
                                    ));
                                }
                            }
                            new_kfs
                                .iter()
                                .map(|k| ShotKeyframe {
                                    image: normalize_mention_target(&k.image),
                                    at_s: k.at_s,
                                })
                                .collect()
                        }
                    };

                    let hear_source_audio = spec.hear_source_audio.or_else(|| {
                        if es_specs.is_none() && at_specs.is_none() {
                            prev.and_then(|s| s.hear_source_audio)
                        } else {
                            prev.and_then(|s| s.hear_source_audio).filter(|&h| {
                                !h || !audio_tracks.is_empty() || !edit_sources.is_empty()
                            })
                        }
                    });
                    let generate_audio =
                        spec.generate_audio.or_else(|| prev.and_then(|s| s.generate_audio));

                    shots.push(WorkingShot {
                        shot: Shot {
                            id: spec.id.clone(),
                            label: spec.label.clone().or_else(|| prev.and_then(|s| s.label.clone())),
                            color: prev.and_then(|s| s.color),
                            frames: sec_to_frames(spec.duration_s, fps),
                            prompt: spec.prompt.clone(),
                            continue_from: None,
                            refs: preserved_refs,
                            keyframes,
                            edit_mode,
                            hear_source_audio,
                            generate_audio,
                            seed: prev.and_then(|s| s.seed),
                            quality: prev.and_then(|s| s.quality.clone()),
                            turbo: prev.and_then(|s| s.turbo),
                            take: None,
                        },
                        duration_s: spec.duration_s,
                        edit_source_id: spec.edit_source_id.clone(),
                        shorthand_continue: spec.continue_motion,
                        shorthand_carried: spec.carried_frames,
                        authored_refs,
                    });
                }

                let kept_keys: BTreeSet<String> =
                    shots.iter().map(|ws| name_key(&ws.shot.id)).collect();
                let mut dropped_now: Vec<String> = Vec::new();
                for old_shot in &prior_shots_ordered {
                    if !kept_keys.contains(&name_key(&old_shot.id))
                        && ctx.has_rendered_film(&old_shot.id)
                    {
                        let display = match old_shot.label.as_deref().map(str::trim) {
                            Some(lbl) if !lbl.is_empty() && !lbl.eq_ignore_ascii_case(&old_shot.id) => {
                                format!("{lbl} ({})", old_shot.id)
                            }
                            _ => old_shot.id.clone(),
                        };
                        if !dropped_rendered_shots.contains(&display) {
                            dropped_rendered_shots.push(display.clone());
                        }
                        dropped_now.push(display);
                    }
                }
                if !dropped_now.is_empty() {
                    warnings.push(format!(
                        "replace_plan dropped rendered shot(s) with existing takes: {}. Tell the user these rendered shots were removed (Undo restores them).",
                        dropped_now.join(", ")
                    ));
                }

                match clip_specs {
                    Some(specs) => {
                        for (ci, cspec) in specs.iter().enumerate() {
                            let (clip, intent) = build_clip(
                                cspec,
                                &format!("{op_path}.clips[{ci}]"),
                                &shots,
                                &mut errors,
                            );
                            if let Some(intent) = intent {
                                clip_intents.insert(clip.id.clone(), intent);
                            }
                            clips.push(clip);
                        }
                        let new_shot_frames: BTreeMap<String, u32> = shots
                            .iter()
                            .map(|ws| (name_key(&ws.shot.id), ws.shot.frames))
                            .collect();
                        let lost_clips =
                            removed_or_replaced_clips(&prior_clips, specs, &new_shot_frames, fps);
                        if !lost_clips.is_empty() {
                            warnings.push(format!(
                                "replace_plan removed or replaced clip(s): {}. Tell the user these timeline cuts/clips were changed (Undo restores them).",
                                lost_clips.join(", ")
                            ));
                        }
                    }
                    None => {
                        // Preserve all existing clips whose shot stayed in the new `shots` list
                        // (keeping exact track V1/V2, `at`, `start`, `end`, `audio_mode`,
                        // `audio_gain_db`, and multiple slices per shot — clamping `end` only if a
                        // shot was explicitly shortened), then append any newly added shots
                        // sequentially on V1 after the end of existing clips.
                        let new_shot_by_key: BTreeMap<String, usize> = shots
                            .iter()
                            .enumerate()
                            .map(|(i, ws)| (name_key(&ws.shot.id), i))
                            .collect();
                        // Where nothing was cut by hand, the plan's own order and lengths say where each shot is.
                        let prior_clips = if one_after_another(&prior_clips, &prior_shots_ordered) {
                            laid_in_order(&shots, &prior_clips)
                        } else {
                            prior_clips
                        };
                        let mut shots_with_clips: BTreeSet<String> = BTreeSet::new();
                        let mut used_clip_ids: BTreeSet<String> = BTreeSet::new();
                        let mut preserved_count = 0usize;

                        for old_clip in prior_clips {
                            let skey = name_key(&old_clip.shot_id);
                            let Some(&si) = new_shot_by_key.get(&skey) else {
                                continue;
                            };
                            let ws = &shots[si];
                            if old_clip.start >= ws.shot.frames {
                                warnings.push(format!(
                                    "replace_plan dropped clip {} because shot `{}` was shortened past its in-point.",
                                    clip_display(&old_clip),
                                    ws.shot.id
                                ));
                                continue;
                            }
                            let mut kept_clip = old_clip;
                            kept_clip.shot_id = ws.shot.id.clone();
                            if kept_clip.end > ws.shot.frames {
                                kept_clip.end = ws.shot.frames;
                            }
                            shots_with_clips.insert(skey);
                            used_clip_ids.insert(kept_clip.id.clone());
                            clips.push(kept_clip);
                            preserved_count += 1;
                        }

                        for clip in &clips[..preserved_count] {
                            let skey = name_key(&clip.shot_id);
                            let Some(&si) = new_shot_by_key.get(&skey) else {
                                continue;
                            };
                            let ws = &shots[si];
                            if clip.start == 0 {
                                if ws.shorthand_continue.is_some()
                                    || ws.shorthand_carried.is_some()
                                {
                                    let cm = ws.shorthand_continue.unwrap_or_else(|| {
                                        ws.shorthand_carried.is_some_and(|c| c > 0)
                                    });
                                    let cf = ws.shorthand_carried.unwrap_or(if cm { 22 } else { 0 });
                                    clip_intents.insert(
                                        clip.id.clone(),
                                        ClipBoundaryIntent {
                                            continue_motion: cm,
                                            carried_frames: cf,
                                        },
                                    );
                                } else if let Some(&intent) = prior_intents.get(&clip.id) {
                                    if !intent.continue_motion {
                                        clip_intents.insert(clip.id.clone(), intent);
                                    } else {
                                        let expected_prev_key = prior_by_key
                                            .get(&skey)
                                            .and_then(|s| s.continue_from.as_ref())
                                            .map(|cf| name_key(&cf.shot_id));
                                        let has_adjoining_prev =
                                            clips[..preserved_count].iter().any(|other| {
                                                other.track == clip.track
                                                    && other.end_at() == clip.at
                                                    && name_key(&other.shot_id) != skey
                                                    && expected_prev_key
                                                        .as_ref()
                                                        .is_none_or(|k| {
                                                            k.as_str() == name_key(&other.shot_id)
                                                        })
                                                    && other.len() >= intent.carried_frames
                                            });
                                        if has_adjoining_prev
                                            && ws.shot.frames.saturating_add(intent.carried_frames)
                                                <= MAX_SHOT_FRAMES_H3
                                        {
                                            clip_intents.insert(clip.id.clone(), intent);
                                        }
                                    }
                                }
                            }
                        }

                        let mut cursor = clips.iter().map(Clip::end_at).max().unwrap_or(0);
                        for ws in &shots {
                            let skey = name_key(&ws.shot.id);
                            if shots_with_clips.contains(&skey) {
                                continue;
                            }
                            let base_id = format!("clip-{}", ws.shot.id);
                            let mut clip_id = base_id.clone();
                            let mut suffix = 2u32;
                            while used_clip_ids.contains(&clip_id) {
                                clip_id = format!("{base_id}-{suffix}");
                                suffix += 1;
                            }
                            let len = ws.shot.frames;
                            clips.push(Clip {
                                id: clip_id.clone(),
                                shot_id: ws.shot.id.clone(),
                                track: VideoTrack::V1,
                                at: cursor,
                                start: 0,
                                end: len,
                                audio_mode: None,
                                audio_gain_db: None,
                            });
                            used_clip_ids.insert(clip_id.clone());
                            if ws.shorthand_continue.is_some() || ws.shorthand_carried.is_some() {
                                let cm = ws
                                    .shorthand_continue
                                    .unwrap_or_else(|| ws.shorthand_carried.is_some_and(|c| c > 0));
                                let cf = ws.shorthand_carried.unwrap_or(if cm { 22 } else { 0 });
                                clip_intents.insert(
                                    clip_id,
                                    ClipBoundaryIntent {
                                        continue_motion: cm,
                                        carried_frames: cf,
                                    },
                                );
                            }
                            cursor = cursor.saturating_add(len);
                        }
                    }
                }

                if let Some(patch) = continuity_ledger {
                    continuity = Some(apply_continuity_patch(continuity, patch, &mut warnings));
                }
            }
            TimelineOp::UpsertShot {
                id,
                label,
                duration_s,
                prompt,
                refs,
                keyframes,
                hear_source_audio,
                generate_audio,
                edit_mode,
                edit_source_id,
                continue_motion,
                carried_frames,
            } => {
                if let Some(ws) = shots.iter_mut().find(|s| name_key(&s.shot.id) == name_key(id)) {
                    let skey = name_key(id);
                    if let Some(l) = label {
                        ws.shot.label = Some(l.clone());
                    }
                    if let Some(d) = duration_s {
                        let old_frames = ws.shot.frames;
                        let old_dur = ws.duration_s;
                        let new_frames = sec_to_frames(*d, fps);
                        if !d.is_finite() || new_frames != old_frames || (*d - old_dur).abs() > 1e-6 {
                            duration_touched_shots.insert(skey.clone());
                        }
                        ws.duration_s = *d;
                        ws.shot.frames = new_frames;
                        // Keep full-length 1:1 clips synchronized when a shot's duration changes.
                        for c in &mut clips {
                            if name_key(&c.shot_id) == name_key(id) && c.start == 0 && c.end == old_frames {
                                c.end = new_frames;
                            }
                        }
                    }
                    if let Some(p) = prompt {
                        prompt_touched_shots.insert(skey.clone());
                        ws.shot.prompt = p.clone();
                    }
                    if let Some(r) = refs {
                        refs_touched_shots.insert(skey.clone());
                        ws.authored_refs = Some(r.clone());
                    }
                    if let Some(kfs) = keyframes {
                        ws.shot.keyframes = kfs
                            .iter()
                            .map(|k| ShotKeyframe {
                                image: normalize_mention_target(&k.image),
                                at_s: k.at_s,
                            })
                            .collect();
                    }
                    if let Some(h) = hear_source_audio {
                        ws.shot.hear_source_audio = Some(*h);
                    }
                    if let Some(g) = generate_audio {
                        ws.shot.generate_audio = Some(*g);
                    }
                    if let Some(em) = edit_mode {
                        ws.shot.edit_mode = match em {
                            None => None,
                            Some(raw) => match parse_edit_mode(raw) {
                                Some(m) => Some(m),
                                None => {
                                    errors.push(TimelineValidationError::simple(
                                        "edit_source_shot_mismatch",
                                        format!("{op_path}.edit_mode"),
                                        Some(json!(raw)),
                                        Some("One of: vfx_edit | character_swap | head_swap | motion_transfer | style_transfer"),
                                        format!("Unknown edit_mode `{raw}` on shot `{id}`."),
                                        None,
                                    ));
                                    None
                                }
                            },
                        };
                    }
                    if let Some(es_id) = edit_source_id {
                        ws.edit_source_id = es_id.clone();
                    }
                    if continue_motion.is_some() || carried_frames.is_some() {
                        if continue_motion.is_some() {
                            ws.shorthand_continue = *continue_motion;
                        }
                        if carried_frames.is_some() {
                            ws.shorthand_carried = *carried_frames;
                        }
                        let cm = ws
                            .shorthand_continue
                            .unwrap_or_else(|| ws.shorthand_carried.is_some_and(|c| c > 0));
                        let cf = ws.shorthand_carried.unwrap_or(if cm { 22 } else { 0 });
                        for c in &clips {
                            if name_key(&c.shot_id) == name_key(id) && c.start == 0 {
                                clip_intents.insert(
                                    c.id.clone(),
                                    ClipBoundaryIntent {
                                        continue_motion: cm,
                                        carried_frames: cf,
                                    },
                                );
                            }
                        }
                    }
                } else {
                    let Some(d) = duration_s else {
                        errors.push(TimelineValidationError::simple(
                            "schema_missing_field",
                            format!("{op_path}.duration_s"),
                            None,
                            Some("Finite number in 5.0..=15.0"),
                            format!("Creating new shot `{id}` requires `duration_s`."),
                            None,
                        ));
                        continue;
                    };
                    let Some(p) = prompt else {
                        errors.push(TimelineValidationError::simple(
                            "schema_missing_field",
                            format!("{op_path}.prompt"),
                            None,
                            Some("Non-empty MiniMax-H3 prompt string"),
                            format!("Creating new shot `{id}` requires `prompt`."),
                            None,
                        ));
                        continue;
                    };
                    let parsed_em = match edit_mode.as_ref().and_then(|x| x.as_ref()) {
                        None => None,
                        Some(raw) => match parse_edit_mode(raw) {
                            Some(m) => Some(m),
                            None => {
                                errors.push(TimelineValidationError::simple(
                                    "edit_source_shot_mismatch",
                                    format!("{op_path}.edit_mode"),
                                    Some(json!(raw)),
                                    Some("One of: vfx_edit | character_swap | head_swap | motion_transfer | style_transfer"),
                                    format!("Unknown edit_mode `{raw}` on shot `{id}`."),
                                    None,
                                ));
                                None
                            }
                        },
                    };
                    duration_touched_shots.insert(name_key(id));
                    prompt_touched_shots.insert(name_key(id));
                    if refs.is_some() {
                        refs_touched_shots.insert(name_key(id));
                    }
                    shots.push(WorkingShot {
                        shot: Shot {
                            id: id.clone(),
                            label: label.clone(),
                            color: None,
                            frames: sec_to_frames(*d, fps),
                            prompt: p.clone(),
                            continue_from: None,
                            refs: Vec::new(),
                            keyframes: keyframes
                                .clone()
                                .unwrap_or_default()
                                .into_iter()
                                .map(|k| ShotKeyframe {
                                    image: normalize_mention_target(&k.image),
                                    at_s: k.at_s,
                                })
                                .collect(),
                            edit_mode: parsed_em,
                            hear_source_audio: *hear_source_audio,
                            generate_audio: *generate_audio,
                            seed: None,
                            quality: None,
                            turbo: None,
                            take: None,
                        },
                        duration_s: *d,
                        edit_source_id: edit_source_id.clone().flatten(),
                        shorthand_continue: *continue_motion,
                        shorthand_carried: *carried_frames,
                        authored_refs: Some(refs.clone().unwrap_or_default()),
                    });
                }
            }
            TimelineOp::DeleteShot { id, cascade_clips } => {
                pruned_shots = true;
                let key = name_key(id);
                let before = shots.len();
                shots.retain(|s| name_key(&s.shot.id) != key);
                if shots.len() == before {
                    errors.push(TimelineValidationError::simple(
                        "clip_missing_shot",
                        format!("{op_path}.id"),
                        Some(json!(id)),
                        Some("Existing shot ID"),
                        format!("Cannot delete unknown shot `{id}`."),
                        None,
                    ));
                }
                if *cascade_clips {
                    let removed_ids: Vec<String> = clips
                        .iter()
                        .filter(|c| name_key(&c.shot_id) == key)
                        .map(|c| c.id.clone())
                        .collect();
                    for cid in removed_ids {
                        clip_intents.remove(&cid);
                    }
                    clips.retain(|c| name_key(&c.shot_id) != key);
                }
            }
            TimelineOp::UpsertClip { clip: cspec } => {
                let (clip, intent) =
                    build_clip(cspec, &format!("{op_path}.clip"), &shots, &mut errors);
                if let Some(intent) = intent {
                    clip_intents.insert(clip.id.clone(), intent);
                }
                if let Some(existing) = clips.iter_mut().find(|c| c.id == clip.id) {
                    *existing = clip;
                } else {
                    clips.push(clip);
                }
            }
            TimelineOp::DeleteClip { id } => {
                let before = clips.len();
                clips.retain(|c| c.id != *id);
                clip_intents.remove(id);
                if clips.len() == before {
                    errors.push(TimelineValidationError::simple(
                        "clip_id_invalid",
                        format!("{op_path}.id"),
                        Some(json!(id)),
                        Some("Existing clip ID"),
                        format!("Cannot delete unknown clip `{id}`."),
                        None,
                    ));
                }
            }
            TimelineOp::SetBoundary {
                clip_id,
                continue_motion,
                carried_frames,
            } => {
                if !clips.iter().any(|c| c.id == *clip_id) {
                    errors.push(TimelineValidationError::simple(
                        "clip_id_invalid",
                        format!("{op_path}.clip_id"),
                        Some(json!(clip_id)),
                        Some("Existing clip ID"),
                        format!("`set_boundary` references unknown clip `{clip_id}`."),
                        None,
                    ));
                } else {
                    let cf = carried_frames.unwrap_or(if *continue_motion { 22 } else { 0 });
                    clip_intents.insert(
                        clip_id.clone(),
                        ClipBoundaryIntent {
                            continue_motion: *continue_motion,
                            carried_frames: cf,
                        },
                    );
                }
            }
            TimelineOp::SetKeyframes { shot_id, keyframes } => {
                if let Some(ws) = shots.iter_mut().find(|s| name_key(&s.shot.id) == name_key(shot_id)) {
                    ws.shot.keyframes = keyframes
                        .iter()
                        .map(|k| ShotKeyframe {
                            image: normalize_mention_target(&k.image),
                            at_s: k.at_s,
                        })
                        .collect();
                } else {
                    errors.push(TimelineValidationError::simple(
                        "clip_missing_shot",
                        format!("{op_path}.shot_id"),
                        Some(json!(shot_id)),
                        Some("Existing shot ID"),
                        format!("`set_keyframes` references unknown shot `{shot_id}`."),
                        None,
                    ));
                }
            }
            TimelineOp::SetRefs { shot_id, refs } => {
                if let Some(ws) = shots.iter_mut().find(|s| name_key(&s.shot.id) == name_key(shot_id)) {
                    refs_touched_shots.insert(name_key(shot_id));
                    ws.authored_refs = Some(refs.clone());
                } else {
                    errors.push(TimelineValidationError::simple(
                        "clip_missing_shot",
                        format!("{op_path}.shot_id"),
                        Some(json!(shot_id)),
                        Some("Existing shot ID"),
                        format!("`set_refs` references unknown shot `{shot_id}`."),
                        None,
                    ));
                }
            }
            TimelineOp::UpsertEditSource { edit_source } => {
                if let Some(built) = build_edit_source(
                    edit_source,
                    &format!("{op_path}.edit_source"),
                    &mut errors,
                ) {
                    if let Some(existing) = edit_sources.iter_mut().find(|e| e.id == built.id) {
                        if existing.sha256 != built.sha256 {
                            warnings.push(format!("Replaced {} by another {}. Tell the user (Undo brings it back).", edit_source_display(existing), "source video"));
                        }
                        *existing = built;
                    } else {
                        edit_sources.push(built);
                    }
                }
            }
            TimelineOp::DeleteEditSource { id } => {
                let before = edit_sources.len();
                edit_sources.retain(|e| e.id != *id);
                if edit_sources.len() == before {
                    errors.push(TimelineValidationError::simple(
                        "edit_source_invalid",
                        format!("{op_path}.id"),
                        Some(json!(id)),
                        Some("Existing edit source ID"),
                        format!("Cannot delete unknown edit source `{id}`."),
                        None,
                    ));
                }
            }
            TimelineOp::UpsertAudioTrack { audio_track } => {
                if let Some(built) = build_audio_track(
                    audio_track,
                    &format!("{op_path}.audio_track"),
                    &mut errors,
                ) {
                    if let Some(existing) = audio_tracks.iter_mut().find(|a| a.id == built.id) {
                        if existing.sha256 != built.sha256 {
                            warnings.push(format!("Replaced {} by another {}. Tell the user (Undo brings it back).", audio_track_display(existing), "sound"));
                        }
                        *existing = built;
                    } else {
                        audio_tracks.push(built);
                    }
                }
            }
            TimelineOp::DeleteAudioTrack { id } => {
                let before = audio_tracks.len();
                audio_tracks.retain(|a| a.id != *id);
                if audio_tracks.len() == before {
                    errors.push(TimelineValidationError::simple(
                        "audio_track_invalid",
                        format!("{op_path}.id"),
                        Some(json!(id)),
                        Some("Existing audio track ID"),
                        format!("Cannot delete unknown audio track `{id}`."),
                        None,
                    ));
                }
            }
            TimelineOp::UpdateContinuityLedger { patch } => {
                continuity = Some(apply_continuity_patch(continuity, patch, &mut warnings));
            }
        }
    }

    // ------------------------------------------------------------------------
    // Post-Op Comprehensive Multi-Error Validation (`cl-1846` §4)
    // ------------------------------------------------------------------------

    if shots.len() > MAX_SHOTS {
        errors.push(TimelineValidationError::simple(
            "shot_count_limit",
            "shots",
            Some(json!(shots.len())),
            Some(format!("At most {MAX_SHOTS} shots per timeline")),
            format!(
                "Timeline has {} shots, exceeding the maximum of {MAX_SHOTS}.",
                shots.len()
            ),
            None,
        ));
    }

    // Index shots by normalized key and validate basic shot IDs, durations, and prompts.
    let mut shot_index_by_key: BTreeMap<String, usize> = BTreeMap::new();
    for (si, ws) in shots.iter().enumerate() {
        let id = &ws.shot.id;
        if id.len() > 48 || !is_valid_shot_id(id) {
            errors.push(TimelineValidationError::simple(
                "shot_id_invalid",
                format!("shots[{si}].id"),
                Some(json!(id)),
                Some("Unique `[a-zA-Z0-9_-]{1,48}` with at least one non-digit, not `self`"),
                format!("Invalid shot ID `{id}`."),
                Some(json!({ "op": "upsert_shot", "id": format!("shot_{}", si + 1) })),
            ));
        } else if let Some(prev_i) = shot_index_by_key.insert(name_key(id), si) {
            errors.push(TimelineValidationError::simple(
                "shot_id_invalid",
                format!("shots[{si}].id"),
                Some(json!(id)),
                Some("Unique shot ID"),
                format!("Duplicate shot ID `{id}` (conflicts with `shots[{prev_i}]`)."),
                None,
            ));
        }

        let skey = name_key(id);
        if duration_touched_shots.contains(&skey)
            && (!ws.duration_s.is_finite()
                || ws.duration_s < MIN_SHOT_DURATION_S - 1e-6
                || ws.duration_s > MAX_SHOT_DURATION_S + 1e-6)
        {
            errors.push(TimelineValidationError::simple(
                "shot_duration_out_of_range",
                format!("shots[{si}].duration_s"),
                Some(json!(ws.duration_s)),
                Some("5.0 <= duration_s <= 15.0"),
                format!(
                    "Shot `{id}` duration {:.2}s is outside MiniMax-H3's single-pass range [5.0s, 15.0s]. Split longer actions into multiple <= 15s shots.",
                    ws.duration_s
                ),
                Some(json!({ "op": "upsert_shot", "id": id, "duration_s": 12.0 })),
            ));
        }

        if prompt_touched_shots.contains(&skey) && ws.shot.prompt.trim().is_empty() {
            errors.push(TimelineValidationError::simple(
                "shot_prompt_empty",
                format!("shots[{si}].prompt"),
                Some(json!("")),
                Some("Non-empty MiniMax-H3 structured prompt"),
                format!("Shot `{id}` prompt cannot be empty."),
                None,
            ));
        }
    }

    // Validate Edit Sources overlaps & build lookup map.
    let mut es_by_id: BTreeMap<String, &EditSourceClip> = BTreeMap::new();
    let mut es_intervals: Vec<(usize, u32, u32, &EditSourceClip)> = Vec::new();
    for (ei, es) in edit_sources.iter().enumerate() {
        if es_by_id.insert(es.id.clone(), es).is_some() {
            errors.push(TimelineValidationError::simple(
                "edit_source_invalid",
                format!("edit_sources[{ei}].id"),
                Some(json!(es.id)),
                Some("Unique edit source ID"),
                format!("Duplicate edit source ID `{}`.", es.id),
                None,
            ));
        }
        es_intervals.push((ei, es.at, es.end_at(), es));
    }
    es_intervals.sort_by_key(|(_, at, _, _)| *at);
    for pair in es_intervals.windows(2) {
        if pair[1].1 < pair[0].2 {
            errors.push(TimelineValidationError::simple(
                "edit_source_invalid",
                format!("edit_sources[{}]", pair[1].0),
                Some(json!(pair[1].3.id)),
                Some("Non-overlapping edit_sources intervals"),
                format!(
                    "Edit source `{}` overlaps `{}`.",
                    pair[1].3.id, pair[0].3.id
                ),
                None,
            ));
        }
    }

    // Validate Clips: IDs, shot refs, per-track overlaps.
    let mut seen_clip_ids = BTreeSet::new();
    let mut track_clips: BTreeMap<VideoTrack, Vec<(usize, &Clip)>> = BTreeMap::new();
    for (ci, clip) in clips.iter().enumerate() {
        if clip.id.trim().is_empty() || !seen_clip_ids.insert(clip.id.as_str()) {
            errors.push(TimelineValidationError::simple(
                "clip_id_invalid",
                format!("clips[{ci}].id"),
                Some(json!(clip.id)),
                Some("Unique non-empty clip ID"),
                format!("Clip at index {ci} has empty or duplicate ID `{}`.", clip.id),
                None,
            ));
        }
        if !shot_index_by_key.contains_key(&name_key(&clip.shot_id)) {
            errors.push(TimelineValidationError::simple(
                "clip_missing_shot",
                format!("clips[{ci}].shot_id"),
                Some(json!(clip.shot_id)),
                Some("Existing shot ID from `shots[]`"),
                format!(
                    "Clip `{}` references unknown shot `{}`.",
                    clip.id, clip.shot_id
                ),
                None,
            ));
            continue;
        }
        track_clips.entry(clip.track).or_default().push((ci, clip));
    }
    for (track, list) in &mut track_clips {
        list.sort_by_key(|(_, c)| (c.at, c.end_at()));
        for pair in list.windows(2) {
            if pair[1].1.at < pair[0].1.end_at() {
                errors.push(TimelineValidationError::simple(
                    "clip_overlap_on_track",
                    format!("clips[{}]", pair[1].0),
                    Some(json!({
                        "clip": pair[1].1.id,
                        "at_s": f64::from(pair[1].1.at) / fps.as_f64(),
                    })),
                    Some(format!(
                        "at_s >= {:.2}s (or place cutaway on V2)",
                        f64::from(pair[0].1.end_at()) / fps.as_f64()
                    )),
                    format!(
                        "{track:?} clip `{}` overlaps earlier clip `{}`.",
                        pair[1].1.id, pair[0].1.id
                    ),
                    Some(json!({
                        "op": "upsert_clip",
                        "clip": {
                            "id": pair[1].1.id,
                            "shot_id": pair[1].1.shot_id,
                            "track": format!("{track:?}"),
                            "at_s": (f64::from(pair[0].1.end_at()) / fps.as_f64() * 100.0).round() / 100.0
                        }
                    })),
                ));
            }
        }
    }

    // Determine which shots are Edit Source shots (via explicit `edit_source_id` OR V1 placement
    // overlapping an EditSourceClip) and validate 1:1 alignment.
    let mut shot_is_edit: BTreeSet<String> = BTreeSet::new();
    for (si, ws) in shots.iter().enumerate() {
        let skey = name_key(&ws.shot.id);
        let shot_clips: Vec<&Clip> = clips
            .iter()
            .filter(|c| name_key(&c.shot_id) == skey)
            .collect();
        if let Some(es_id) = &ws.edit_source_id {
            shot_is_edit.insert(skey.clone());
            let Some(es) = es_by_id.get(es_id).copied() else {
                errors.push(TimelineValidationError::simple(
                    "edit_source_shot_mismatch",
                    format!("shots[{si}].edit_source_id"),
                    Some(json!(es_id)),
                    Some("Existing edit source ID from `edit_sources[]`"),
                    format!(
                        "Shot `{}` references unknown edit_source_id `{es_id}`.",
                        ws.shot.id
                    ),
                    None,
                ));
                continue;
            };
            if ws.shot.edit_mode.is_none() {
                errors.push(TimelineValidationError::simple(
                    "edit_source_shot_mismatch",
                    format!("shots[{si}].edit_mode"),
                    None,
                    Some("vfx_edit | character_swap | head_swap | motion_transfer | style_transfer"),
                    format!(
                        "Edit shot `{}` sets `edit_source_id` `{es_id}` and must also set `edit_mode`.",
                        ws.shot.id
                    ),
                    None,
                ));
            }
            let matching_v1 = shot_clips.iter().find(|c| {
                c.track == VideoTrack::V1 && c.at >= es.at && c.end_at() <= es.end_at()
            });
            if shot_clips.len() != 1 || matching_v1.is_none() {
                errors.push(TimelineValidationError::simple(
                    "edit_source_shot_mismatch",
                    format!("shots[{si}]"),
                    Some(json!(ws.shot.id)),
                    Some(format!(
                        "Single V1 clip aligned inside edit_source `{es_id}` [{:.2}s, {:.2}s)",
                        f64::from(es.at) / fps.as_f64(),
                        f64::from(es.end_at()) / fps.as_f64(),
                    )),
                    format!(
                        "Edit shot `{}` must have one V1 clip aligned 1:1 inside edit source `{es_id}`.",
                        ws.shot.id
                    ),
                    None,
                ));
            }
        } else {
            // Also detect shots positioned on V1 inside an EditSourceClip.
            for c in &shot_clips {
                if c.track == VideoTrack::V1
                    && edit_sources
                        .iter()
                        .any(|es| c.at >= es.at && c.end_at() <= es.end_at())
                {
                    shot_is_edit.insert(skey.clone());
                }
            }
        }
    }

    // Resolve `clip_intents` -> `Shot.continue_from` with full boundary validation!
    for ws in &mut shots {
        ws.shot.continue_from = None;
    }
    let mut shot_continue_seen: BTreeMap<String, (String, ClipBoundaryIntent)> = BTreeMap::new();
    for (track, ordered) in &track_clips {
        for (pos, &(ci, clip)) in ordered.iter().enumerate() {
            let Some(&intent) = clip_intents.get(&clip.id) else {
                continue;
            };
            let skey = name_key(&clip.shot_id);
            let Some(&si) = shot_index_by_key.get(&skey) else {
                continue;
            };

            // Validate carried_frames legality first.
            if !intent.continue_motion {
                if intent.carried_frames != 0 {
                    errors.push(TimelineValidationError::simple(
                        "boundary_invalid_carried_frames",
                        format!("clips[{ci}].carried_frames"),
                        Some(json!(intent.carried_frames)),
                        Some("0 when continue_motion is false"),
                        format!(
                            "Clip `{}` has continue_motion=false so carried_frames must be 0 (got {}).",
                            clip.id, intent.carried_frames
                        ),
                        Some(json!({
                            "op": "set_boundary",
                            "clip_id": clip.id,
                            "continue_motion": false,
                            "carried_frames": 0
                        })),
                    ));
                }
            } else {
                if !VALID_CARRIED_FRAMES.contains(&intent.carried_frames) {
                    errors.push(TimelineValidationError::simple(
                        "boundary_invalid_carried_frames",
                        format!("clips[{ci}].carried_frames"),
                        Some(json!(intent.carried_frames)),
                        Some("One of 22, 39, or 56 when continue_motion is true"),
                        format!(
                            "Clip `{}` has continue_motion=true; carried_frames must be 22, 39, or 56 (got {}).",
                            clip.id, intent.carried_frames
                        ),
                        Some(json!({
                            "op": "set_boundary",
                            "clip_id": clip.id,
                            "continue_motion": true,
                            "carried_frames": 22
                        })),
                    ));
                    continue;
                }
                // Check Razor slice conflict (`in_s > 0` may not request continuation).
                if clip.start > 0 {
                    errors.push(TimelineValidationError::simple(
                        "boundary_shared_shot_conflict",
                        format!("clips[{ci}]"),
                        Some(json!({ "in_s": f64::from(clip.start) / fps.as_f64(), "continue_motion": true })),
                        Some("continue_motion=false on slices with in_s > 0"),
                        format!(
                            "Clip `{}` is a continuation Razor slice (in_s > 0) of shot `{}` and MUST have continue_motion=false.",
                            clip.id, clip.shot_id
                        ),
                        Some(json!({
                            "op": "set_boundary",
                            "clip_id": clip.id,
                            "continue_motion": false
                        })),
                    ));
                    continue;
                }
                if shot_is_edit.contains(&skey) {
                    errors.push(TimelineValidationError::simple(
                        "boundary_incompatible_with_edit_source",
                        format!("clips[{ci}]"),
                        Some(json!({ "clip_id": clip.id, "continue_motion": true })),
                        Some("continue_motion=false on Edit Source shots"),
                        format!(
                            "Clip `{}` belongs to Edit Source shot `{}`; continue_motion is forbidden on video-edit shots.",
                            clip.id, clip.shot_id
                        ),
                        Some(json!({
                            "op": "set_boundary",
                            "clip_id": clip.id,
                            "continue_motion": false
                        })),
                    ));
                    continue;
                }
                // Must have an immediately adjoining preceding clip on the SAME track with different shot_id.
                let prev = pos.checked_sub(1).map(|p| ordered[p].1);
                let Some(prev) = prev.filter(|p| p.end_at() == clip.at && name_key(&p.shot_id) != skey) else {
                    errors.push(TimelineValidationError::simple(
                        "boundary_no_adjoining_predecessor",
                        format!("clips[{ci}]"),
                        Some(json!({ "clip_id": clip.id, "track": format!("{track:?}"), "at_s": f64::from(clip.at) / fps.as_f64() })),
                        Some("Immediately adjoining preceding clip of a different shot on the same track, or use continue_motion=false"),
                        format!(
                            "Clip `{}` requests continue_motion=true but has no immediately adjoining preceding clip of another shot on {track:?} (forbidden on clip 0 or across gaps).",
                            clip.id
                        ),
                        Some(json!({
                            "op": "set_boundary",
                            "clip_id": clip.id,
                            "continue_motion": false
                        })),
                    ));
                    continue;
                };
                if prev.len() < intent.carried_frames {
                    errors.push(TimelineValidationError::simple(
                        "boundary_predecessor_too_short",
                        format!("clips[{ci}]"),
                        Some(json!({ "predecessor_frames": prev.len(), "carried_frames": intent.carried_frames })),
                        Some(format!("Preceding clip must supply >= {} frames", intent.carried_frames)),
                        format!(
                            "Preceding clip `{}` supplies only {} frames, fewer than requested carried_frames ({}).",
                            prev.id, prev.len(), intent.carried_frames
                        ),
                        None,
                    ));
                    continue;
                }

                // Check conflicting boundary settings across Razor slices sharing `shot_id`.
                if let Some((other_clip, other_intent)) = shot_continue_seen.get(&skey)
                    && (other_intent.continue_motion != intent.continue_motion
                        || other_intent.carried_frames != intent.carried_frames)
                {
                    errors.push(TimelineValidationError::simple(
                        "boundary_shared_shot_conflict",
                        format!("clips[{ci}]"),
                        Some(json!({ "clip_id": clip.id, "other_clip": other_clip })),
                        Some("Consistent boundary settings across clips sharing one shot_id"),
                        format!(
                            "Clips `{}` and `{other_clip}` share shot `{}` with conflicting continue_motion settings.",
                            clip.id, clip.shot_id
                        ),
                        None,
                    ));
                    continue;
                }
                shot_continue_seen.insert(skey.clone(), (clip.id.clone(), intent));

                // Compute predecessor frame count before mutably borrowing `shots[si]`.
                let prev_shot_frames = shot_index_by_key
                    .get(&name_key(&prev.shot_id))
                    .map(|&pi| shots[pi].shot.frames);
                let out_frame = if prev_shot_frames == Some(prev.end) {
                    None
                } else {
                    Some(prev.end)
                };

                // Check single-pass ceiling: carried_frames + new_frames <= 362.
                let ws = &mut shots[si];
                let max_new_frames = MAX_SHOT_FRAMES_H3.saturating_sub(intent.carried_frames);
                if ws.shot.frames > max_new_frames {
                    let max_s = (f64::from(max_new_frames) / fps.as_f64() * 100.0).floor() / 100.0;
                    errors.push(TimelineValidationError::simple(
                        "shot_continuation_exceeds_single_pass_cap",
                        format!("shots[{si}].duration_s"),
                        Some(json!(ws.duration_s)),
                        Some(format!(
                            "5.0 <= duration_s <= {max_s:.2} with continue_motion=true and carried_frames={}",
                            intent.carried_frames
                        )),
                        format!(
                            "Shot '{}' requests {:.2}s ({} new frames) + {} carried_frames = {} frames, exceeding MiniMax-H3's {MAX_SHOT_FRAMES_H3}-frame single-pass ceiling.",
                            ws.shot.id,
                            ws.duration_s,
                            ws.shot.frames,
                            intent.carried_frames,
                            ws.shot.frames + intent.carried_frames,
                        ),
                        Some(json!({
                            "op": "upsert_shot",
                            "id": ws.shot.id,
                            "duration_s": (max_s - 0.5).max(5.0)
                        })),
                    ));
                }

                ws.shot.continue_from = Some(ContinueFrom {
                    shot_id: prev.shot_id.clone(),
                    carried_frames: intent.carried_frames,
                    out_frame,
                });
            }
        }
    }

    // Validate Refs, Selectors, Keyframes, Prompt Grammar, and Audio Modes per shot.
    let shot_durations: BTreeMap<String, (String, u32, f64)> = shots
        .iter()
        .map(|ws| (name_key(&ws.shot.id), (ws.shot.id.clone(), ws.shot.frames, ws.duration_s)))
        .collect();

    for (si, ws) in shots.iter_mut().enumerate() {
        let self_key = name_key(&ws.shot.id);
        let continues = ws.shot.continue_from.is_some();
        let is_edit = shot_is_edit.contains(&self_key);

        // 1. Validate refs & count modalities.
        // When `authored_refs` is `Some(specs)`, resolve and replace `ws.shot.refs`.
        // When `authored_refs` is `None` (untouched shot or non-ref patch), validate existing
        // `ws.shot.refs` in place WITHOUT overwriting `ShotRef::Digest { media, take_id, label }`,
        // `ShotRef::ShotFrame { label, subject }`, or `ShotRef::Mention { label, role, voice_owner }`.
        let mut ref_images = 0usize;
        let mut ref_videos = usize::from(is_edit);
        let mut ref_audios = 0usize;
        let mut named_ref_chips: Vec<String> = Vec::new();
        // Whom its references name, those that are refused below too: their names in the prompt aren't a second fault.
        let named: Vec<String> = ws.authored_refs.iter().flatten().filter_map(|spec| spec.name.as_deref().map(name_key)).collect();

        if let Some(authored) = ws.authored_refs.take() {
            let mut resolved_refs = Vec::new();
            for (ri, rspec) in authored.iter().enumerate() {
                let rpath = format!("shots[{si}].refs[{ri}]");
                let raw = rspec.target.trim();
                if raw.is_empty() {
                    errors.push(TimelineValidationError::simple(
                        "ref_selector_syntax_invalid",
                        rpath,
                        Some(json!(raw)),
                        Some("Reference like `<Paul>`, `<shot-1:2.0s>`, `<shot-1:last>`, or `<Video1:48-120>`"),
                        "Reference target cannot be empty.",
                        None,
                    ));
                    continue;
                }
                if is_valid_sha256(raw) {
                    let prev_digest = ws.shot.refs.iter().find_map(|r| match r {
                        ShotRef::Digest { sha256, media, take_id, label }
                            if sha256.eq_ignore_ascii_case(raw) =>
                        {
                            Some((*media, take_id.clone(), label.clone()))
                        }
                        _ => None,
                    });
                    let (media, take_id, label) = match rspec.role.as_deref() {
                        Some("video") => (RefMediaKind::Video, None, None),
                        Some("audio" | "voice_reference" | "voice") => {
                            (RefMediaKind::Audio, None, None)
                        }
                        Some(_) => (RefMediaKind::Image, None, None),
                        None => prev_digest.unwrap_or((RefMediaKind::Image, None, None)),
                    };
                    match media {
                        RefMediaKind::Image => ref_images += 1,
                        RefMediaKind::Video => ref_videos += 1,
                        RefMediaKind::Audio => ref_audios += 1,
                    }
                    resolved_refs.push(ShotRef::Digest {
                        sha256: raw.to_owned(),
                        media,
                        take_id,
                        label,
                    });
                    continue;
                }
                let normalized = normalize_mention_target(raw);
                let inner = strip_angles(&normalized);
                let parsed_inline = parse_inline_frame_mention(inner);
                let whom = match (&rspec.name, &rspec.looks) {
                    (None, None) => None,
                    (Some(name), Some(looks)) if parsed_inline.as_ref().is_some_and(|p| shot_durations.contains_key(&name_key(p.name))) => {
                        if let Some(held) = ctx.get(name) {
                            errors.push(TimelineValidationError::simple(
                                "ref_name_is_a_box",
                                rpath,
                                Some(json!(name)),
                                Some(format!("Reference their box, `<{0}>`, or give who is in the film another name", held.name)),
                                format!("There's a box named <{}>.", held.name),
                                None,
                            ));
                            continue;
                        }
                        Some((name.trim().to_owned(), looks.trim().to_owned()))
                    }
                    _ => {
                        errors.push(TimelineValidationError::simple(
                            "ref_subject_incomplete",
                            rpath,
                            Some(json!({ "target": raw, "name": rspec.name, "looks": rspec.looks })),
                            Some("`name` and `looks` together, with a moment of another shot as `target`: `<shot-1:0s>`"),
                            "Taking somebody over from another shot needs their `name`, how they look and that shot. A box is referenced by its name alone.",
                            Some(json!({ "target": "<shot-1:0s>", "name": "Mara", "looks": "a woman of about 30, short black hair, red wool coat" })),
                        ));
                        continue;
                    }
                };
                let parsed_graph = graph::mention(inner);

                // Check if target refers to a shot inside this timeline.
                if let Some(p) = &parsed_inline
                    && let Some((target_id, target_frames, target_dur)) =
                        shot_durations.get(&name_key(p.name))
                {
                    if name_key(target_id) == self_key {
                        errors.push(TimelineValidationError::simple(
                            "ref_self_reference",
                            rpath,
                            Some(json!(normalized)),
                            Some("Reference a different shot ID"),
                            format!("Shot `{}` cannot reference itself ({normalized}).", ws.shot.id),
                            None,
                        ));
                        continue;
                    }
                    match p.selector {
                        Some(sel) => {
                            if let Err(e) = sel.resolve_editorial_frame(*target_frames, fps) {
                                errors.push(TimelineValidationError::simple(
                                    "ref_selector_out_of_bounds",
                                    rpath,
                                    Some(json!(normalized)),
                                    Some(format!(
                                        "Timestamp within 0.0..={:.2}s or `:last`",
                                        target_dur
                                    )),
                                    format!("{normalized}: {e}"),
                                    Some(json!({ "op": "set_refs", "shot_id": ws.shot.id, "refs": [format!("<{target_id}:last>")] })),
                                ));
                                continue;
                            }
                            ref_images += 1;
                            if whom.is_none() {
                                named_ref_chips.push(format!("<{target_id}:{}>", sel.selector_text()));
                            }
                            // Who's taken over is somewhere in this shot, called by their name.
                            if let Some((name, _)) = whom.as_ref().filter(|(name, _)| !ws.shot.prompt.to_lowercase().contains(&name.to_lowercase())) {
                                errors.push(TimelineValidationError::simple(
                                    "shot_prompt_grammar_violation",
                                    rpath,
                                    Some(json!(name)),
                                    Some(format!("What `<{name}>` does in this shot, in its prompt")),
                                    format!("Shot `{}` takes {name} over from another shot but never says what they do. Write `<{name}>` in its prompt.", ws.shot.id),
                                    None,
                                ));
                                continue;
                            }
                            let place = whom.is_some() && matches!(rspec.role.as_deref().map(str::trim), Some("background" | "world_state"));
                            let (label, subject) = whom.unzip();
                            resolved_refs.push(ShotRef::ShotFrame {
                                shot_id: target_id.clone(),
                                selector: sel,
                                label,
                                subject,
                                place,
                            });
                        }
                        None => {
                            errors.push(TimelineValidationError::simple(
                                "ref_selector_syntax_invalid",
                                rpath,
                                Some(json!(normalized)),
                                Some(format!(
                                    "<{target_id}:2.0s>, <{target_id}:48>, or <{target_id}:last>"
                                )),
                                format!("Cross-shot reference `{normalized}` must specify a single-frame selector (`:2.0s`, `:48`, or `:last`)."),
                                None,
                            ));
                        }
                    }
                    continue;
                }

                // Otherwise, resolve against project canvas boxes.
                let Some(m) = parsed_graph else {
                    errors.push(TimelineValidationError::simple(
                        "ref_selector_syntax_invalid",
                        rpath,
                        Some(json!(normalized)),
                        Some("Valid `<BoxName>`, `<BoxName:7.2s>`, `<BoxName:48-120>`, or `<shotId:last>`"),
                        format!("Reference `{normalized}` has invalid selector syntax."),
                        None,
                    ));
                    continue;
                };

                let Some(box_info) = ctx.get(m.name) else {
                    let closest = ctx.closest_names(m.name);
                    errors.push(TimelineValidationError::simple(
                        "ref_target_not_found",
                        rpath,
                        Some(json!(normalized)),
                        Some(if closest.is_empty() {
                            "An existing box in this project or shot in this timeline".to_owned()
                        } else {
                            format!("Closest project boxes: {}", closest.join(", "))
                        }),
                        format!(
                            "Reference `{normalized}` names no box in this project or shot in this timeline.{}",
                            if closest.is_empty() {
                                String::new()
                            } else {
                                format!(" Closest matches: {}.", closest.join(", "))
                            }
                        ),
                        None,
                    ));
                    continue;
                };

                // Validate media kind & span bounds against project box.
                let slot_kind = match box_info.kind.as_str() {
                    "image" | "character" => {
                        if m.span.is_some() {
                            errors.push(TimelineValidationError::simple(
                                "ref_selector_syntax_invalid",
                                rpath,
                                Some(json!(normalized)),
                                Some(format!("<{}> (no time/frame selector on image box)", box_info.name)),
                                format!("Image box <{}> does not support time/frame selector `{normalized}`.", box_info.name),
                                None,
                            ));
                            continue;
                        }
                        ref_images += 1;
                        "image"
                    }
                    "video" => {
                        if let Some(span) = m.span {
                            let out_of_bounds = match span {
                                Span::Frame(f) => box_info.frames > 0 && u64::from(f) >= box_info.frames,
                                Span::Second(s) => {
                                    !s.is_finite()
                                        || s < 0.0
                                        || (box_info.duration_ms > 0
                                            && s > (box_info.duration_ms as f64) / 1000.0 + 0.05)
                                }
                                Span::Frames(a, b) => {
                                    b.is_some_and(|end| end <= a || (box_info.frames > 0 && u64::from(end) > box_info.frames))
                                        || (box_info.frames > 0 && u64::from(a) >= box_info.frames)
                                }
                                _ => false,
                            };
                            if out_of_bounds {
                                errors.push(TimelineValidationError::simple(
                                    "ref_selector_out_of_bounds",
                                    rpath,
                                    Some(json!(normalized)),
                                    Some(format!(
                                        "Within <{}>'s duration ({:.2}s / {} frames)",
                                        box_info.name,
                                        (box_info.duration_ms as f64) / 1000.0,
                                        box_info.frames
                                    )),
                                    format!("Selector `{normalized}` is out of bounds for video <{}>.", box_info.name),
                                    None,
                                ));
                                continue;
                            }
                            if span.is_single_frame() {
                                ref_images += 1;
                                "image"
                            } else {
                                ref_videos += 1;
                                "video"
                            }
                        } else {
                            ref_videos += 1;
                            "video"
                        }
                    }
                    "audio" => {
                        ref_audios += 1;
                        "audio"
                    }
                    other => {
                        errors.push(TimelineValidationError::simple(
                            "ref_wrong_media_kind",
                            rpath,
                            Some(json!({ "target": normalized, "kind": other })),
                            Some("image, character, video, or audio box"),
                            format!(
                                "Box <{}> has kind `{other}` and cannot be attached to a MiniMax-H3 visual/audio Reference Tray slot.",
                                box_info.name
                            ),
                            None,
                        ));
                        continue;
                    }
                };

                if let Some(role_str) = &rspec.role {
                    let role_ok = match role_str.trim().to_ascii_lowercase().as_str() {
                        "audio" | "voice_reference" | "voice" => {
                            slot_kind == "audio" || slot_kind == "video"
                        }
                        "video" => slot_kind == "video",
                        "character" | "prop" | "background" | "subject" | "world_state"
                        | "reference" | "style" | "motion" => true,
                        _ => false,
                    };
                    if !role_ok {
                        errors.push(TimelineValidationError::simple(
                            "ref_wrong_media_kind",
                            format!("shots[{si}].refs[{ri}].role"),
                            Some(json!(role_str)),
                            Some("Role compatible with box media kind"),
                            format!(
                                "Reference <{}> (`{slot_kind}`) is incompatible with role `{role_str}`.",
                                box_info.name
                            ),
                            None,
                        ));
                    }
                }

                named_ref_chips.push(format!("<{}>", box_info.name));
                resolved_refs.push(ShotRef::Mention {
                    mention: normalized,
                    label: None,
                    role: rspec.role.as_deref().and_then(parse_ref_role),
                    voice_owner: rspec.voice_owner.clone(),
                });
            }
            ws.shot.refs = resolved_refs;
        } else {
            // Untouched shot refs: validate and count modalities without mutating `ws.shot.refs`.
            for (ri, existing_ref) in ws.shot.refs.iter().enumerate() {
                let rpath = format!("shots[{si}].refs[{ri}]");
                match existing_ref {
                    ShotRef::Digest { sha256, media, .. } => {
                        if !is_valid_sha256(sha256) {
                            errors.push(TimelineValidationError::simple(
                                "ref_selector_syntax_invalid",
                                rpath,
                                Some(json!(sha256)),
                                Some("Valid `sha256:<64 hex>` digest"),
                                format!("Reference digest `{sha256}` is invalid."),
                                None,
                            ));
                            continue;
                        }
                        match media {
                            RefMediaKind::Image => ref_images += 1,
                            RefMediaKind::Video => ref_videos += 1,
                            RefMediaKind::Audio => ref_audios += 1,
                        }
                    }
                    ShotRef::ShotFrame { shot_id, selector, subject, .. } => {
                        let normalized = format!("<{shot_id}:{}>", selector.selector_text());
                        let Some((target_id, target_frames, target_dur)) =
                            shot_durations.get(&name_key(shot_id))
                        else {
                            errors.push(TimelineValidationError::simple(
                                "ref_target_not_found",
                                rpath,
                                Some(json!(normalized)),
                                Some("An existing shot ID in this timeline"),
                                format!("Reference `{normalized}` names removed or unknown shot `{shot_id}`."),
                                None,
                            ));
                            continue;
                        };
                        if name_key(target_id) == self_key {
                            errors.push(TimelineValidationError::simple(
                                "ref_self_reference",
                                rpath,
                                Some(json!(normalized)),
                                Some("Reference a different shot ID"),
                                format!("Shot `{}` cannot reference itself ({normalized}).", ws.shot.id),
                                None,
                            ));
                            continue;
                        }
                        if let Err(e) = selector.resolve_editorial_frame(*target_frames, fps) {
                            errors.push(TimelineValidationError::simple(
                                "ref_selector_out_of_bounds",
                                rpath,
                                Some(json!(normalized)),
                                Some(format!("Timestamp within 0.0..={:.2}s or `:last`", target_dur)),
                                format!("{normalized}: {e}"),
                                Some(json!({ "op": "set_refs", "shot_id": ws.shot.id, "refs": [format!("<{target_id}:last>")] })),
                            ));
                            continue;
                        }
                        ref_images += 1;
                        if subject.is_none() {
                            named_ref_chips.push(format!("<{target_id}:{}>", selector.selector_text()));
                        }
                    }
                    ShotRef::Mention { mention, .. } => {
                        let normalized = normalize_mention_target(mention);
                        let inner = strip_angles(&normalized);
                        if let Some(p) = parse_inline_frame_mention(inner)
                            && let Some((target_id, target_frames, target_dur)) =
                                shot_durations.get(&name_key(p.name))
                        {
                            if name_key(target_id) == self_key {
                                errors.push(TimelineValidationError::simple(
                                    "ref_self_reference",
                                    rpath,
                                    Some(json!(normalized)),
                                    Some("Reference a different shot ID"),
                                    format!("Shot `{}` cannot reference itself ({normalized}).", ws.shot.id),
                                    None,
                                ));
                                continue;
                            }
                            if let Some(sel) = p.selector {
                                if let Err(e) = sel.resolve_editorial_frame(*target_frames, fps) {
                                    errors.push(TimelineValidationError::simple(
                                        "ref_selector_out_of_bounds",
                                        rpath,
                                        Some(json!(normalized)),
                                        Some(format!("Timestamp within 0.0..={:.2}s or `:last`", target_dur)),
                                        format!("{normalized}: {e}"),
                                        None,
                                    ));
                                    continue;
                                }
                                ref_images += 1;
                                named_ref_chips
                                    .push(format!("<{target_id}:{}>", sel.selector_text()));
                            }
                            continue;
                        }
                        if let Some(m) = graph::mention(inner)
                            && let Some(box_info) = ctx.get(m.name)
                        {
                            match box_info.kind.as_str() {
                                "image" | "character" => ref_images += 1,
                                "video" => {
                                    if m.span.is_some_and(Span::is_single_frame) {
                                        ref_images += 1;
                                    } else {
                                        ref_videos += 1;
                                    }
                                }
                                "audio" => ref_audios += 1,
                                _ => {}
                            }
                            named_ref_chips.push(format!("<{}>", box_info.name));
                        }
                    }
                }
            }
        }

        // Modality caps (`<= 9` images, `<= 3` videos, `<= 3` audios, `<= 12` total).
        let total_refs = ref_images + ref_videos + ref_audios;
        if ref_images > H3_MAX_IMAGE_REFERENCES
            || ref_videos > H3_MAX_VIDEO_REFERENCES
            || ref_audios > H3_MAX_AUDIO_REFERENCES
            || total_refs > H3_MAX_REFERENCES
        {
            errors.push(TimelineValidationError::simple(
                "ref_modality_cap_exceeded",
                format!("shots[{si}].refs"),
                Some(json!({
                    "images": ref_images,
                    "videos": ref_videos,
                    "audios": ref_audios,
                    "total": total_refs,
                })),
                Some(format!(
                    "<= {H3_MAX_IMAGE_REFERENCES} images, <= {H3_MAX_VIDEO_REFERENCES} videos, <= {H3_MAX_AUDIO_REFERENCES} audios, <= {H3_MAX_REFERENCES} total"
                )),
                format!(
                    "Shot `{}` exceeds MiniMax-H3 Ref2VA limits (got {ref_images} images, {ref_videos} videos, {ref_audios} audios, {total_refs} total).",
                    ws.shot.id
                ),
                None,
            ));
        }

        // Audio-only Ref2VA check (`ref2va.rs:78`, `prompt_format.rs:544`).
        if ref_audios > 0
            && ref_images == 0
            && ref_videos == 0
            && ws.shot.keyframes.is_empty()
            && !is_edit
            && !continues
        {
            errors.push(TimelineValidationError::simple(
                "ref_audio_only_without_visual",
                format!("shots[{si}].refs"),
                Some(json!({ "audios": ref_audios, "images": 0, "videos": 0 })),
                Some("At least one visual reference, keyframe, edit source, or continue_motion=true alongside audio references"),
                format!(
                    "Shot `{}` attaches audio reference(s) with zero visual references, zero keyframes, no edit source, and continue_motion=false. MiniMax-H3 refuses audio-only Ref2VA requests.",
                    ws.shot.id
                ),
                None,
            ));
        }

        // 2. Validate Keyframes (`cr-757`).
        if ws.shot.keyframes.len() > MAX_SHOT_KEYFRAMES {
            errors.push(TimelineValidationError::simple(
                "keyframe_too_many",
                format!("shots[{si}].keyframes"),
                Some(json!(ws.shot.keyframes.len())),
                Some(format!("At most {MAX_SHOT_KEYFRAMES} keyframes per shot")),
                format!(
                    "Shot `{}` has {} keyframes, exceeding the limit of {MAX_SHOT_KEYFRAMES}.",
                    ws.shot.id,
                    ws.shot.keyframes.len()
                ),
                None,
            ));
        }
        let mut seen_kf_frames: BTreeMap<u32, usize> = BTreeMap::new();
        let mut has_intermediate_kf = false;
        for (ki, kf) in ws.shot.keyframes.iter_mut().enumerate() {
            let kpath = format!("shots[{si}].keyframes[{ki}]");
            if !kf.at_s.is_finite() || kf.at_s < 0.0 || kf.at_s > ws.duration_s + 1e-6 {
                errors.push(TimelineValidationError::simple(
                    "keyframe_at_s_out_of_bounds",
                    format!("{kpath}.at_s"),
                    Some(json!(kf.at_s)),
                    Some(format!("0.0 <= at_s <= {:.2}", ws.duration_s)),
                    format!(
                        "Keyframe [{ki}] at {}s is outside shot `{}` duration ({:.2}s).",
                        kf.at_s, ws.shot.id, ws.duration_s
                    ),
                    None,
                ));
            } else if ws.shot.frames > 0 {
                // Allow exact `at_s == duration_s` as end-frame shorthand by normalizing onto
                // `frames - 1` so `Timeline::validate_detailed()` accepts `last_frame` cleanly.
                let raw_f = kf.at_s * fps.as_f64();
                let q = if (kf.at_s - ws.duration_s).abs() <= 0.5 / fps.as_f64() + 1e-6 {
                    let last = ws.shot.frames - 1;
                    kf.at_s = f64::from(last) / fps.as_f64();
                    last
                } else {
                    raw_f.round() as u32
                };
                if q >= ws.shot.frames {
                    errors.push(TimelineValidationError::simple(
                        "keyframe_at_s_out_of_bounds",
                        format!("{kpath}.at_s"),
                        Some(json!(kf.at_s)),
                        Some(format!(
                            "0.0 <= at_s <= {:.3}s (frame 0..={})",
                            f64::from(ws.shot.frames - 1) / fps.as_f64(),
                            ws.shot.frames - 1
                        )),
                        format!(
                            "Keyframe [{ki}] ({}s -> frame {q}) is past shot `{}`'s final frame ({}).",
                            kf.at_s,
                            ws.shot.id,
                            ws.shot.frames - 1
                        ),
                        None,
                    ));
                } else {
                    if q > 0 && q < ws.shot.frames - 1 {
                        has_intermediate_kf = true;
                    }
                    if continues && q == 0 {
                        errors.push(TimelineValidationError::simple(
                            "keyframe_at_zero_on_continuation",
                            format!("{kpath}.at_s"),
                            Some(json!(kf.at_s)),
                            Some("at_s > 0.0 when continue_motion=true (or switch to Hard Cut)"),
                            format!(
                                "Shot `{}` continues motion from its predecessor, so frame 0 is owned by carried latents; cannot pin a keyframe at at_s=0.0.",
                                ws.shot.id
                            ),
                            Some(json!({ "op": "set_keyframes", "shot_id": ws.shot.id, "keyframes": [] })),
                        ));
                    }
                    if let Some(prev_ki) = seen_kf_frames.insert(q, ki) {
                        errors.push(TimelineValidationError::simple(
                            "keyframe_duplicate_frame",
                            format!("{kpath}.at_s"),
                            Some(json!(kf.at_s)),
                            Some("Distinct 24 fps frame timestamp for every keyframe"),
                            format!(
                                "Keyframe [{ki}] ({:.2}s) and keyframe [{prev_ki}] both snap to frame {q} at 24 fps.",
                                kf.at_s
                            ),
                            None,
                        ));
                    }
                }
            }

            // Validate keyframe image ref.
            if !is_valid_sha256(&kf.image) {
                let inner = strip_angles(&kf.image);
                let mut valid = false;
                if let Some(p) = parse_inline_frame_mention(inner)
                    && let Some((target_id, target_frames, target_dur)) = shot_durations.get(&name_key(p.name))
                {
                    if name_key(target_id) == self_key {
                        errors.push(TimelineValidationError::simple(
                            "ref_self_reference",
                            format!("{kpath}.image"),
                            Some(json!(kf.image)),
                            Some("Reference a different shot ID"),
                            format!("Keyframe on `{}` cannot reference itself (`{}`).", ws.shot.id, kf.image),
                            None,
                        ));
                        continue;
                    }
                    match p.selector {
                        Some(sel) => {
                            if let Err(e) = sel.resolve_editorial_frame(*target_frames, fps) {
                                errors.push(TimelineValidationError::simple(
                                    "ref_selector_out_of_bounds",
                                    format!("{kpath}.image"),
                                    Some(json!(kf.image)),
                                    Some(format!("Within 0.0..={target_dur:.2}s or `:last`")),
                                    format!("Keyframe `{}`: {e}", kf.image),
                                    None,
                                ));
                                continue;
                            }
                            valid = true;
                        }
                        None => {
                            errors.push(TimelineValidationError::simple(
                                "keyframe_invalid_image_ref",
                                format!("{kpath}.image"),
                                Some(json!(kf.image)),
                                Some(format!("<{target_id}:last> or <{target_id}:2.0s>")),
                                format!("Keyframe `{}` names shot `{target_id}` without a single-frame selector.", kf.image),
                                None,
                            ));
                            continue;
                        }
                    }
                } else if let Some(m) = graph::mention(inner)
                    && let Some(info) = ctx.get(m.name)
                {
                    let is_img = matches!(info.kind.as_str(), "image" | "character") && m.span.is_none();
                    let is_vid_frame = info.kind == "video" && m.span.is_some_and(Span::is_single_frame);
                    if is_img || is_vid_frame {
                        valid = true;
                    }
                }
                if !valid {
                    let closest = ctx.closest_names(inner);
                    errors.push(TimelineValidationError::simple(
                        "keyframe_invalid_image_ref",
                        format!("{kpath}.image"),
                        Some(json!(kf.image)),
                        Some(if closest.is_empty() {
                            "Existing image/character box or `<shotId:t>` / `<VideoBox:t>` single-frame ref".to_owned()
                        } else {
                            format!("Existing image/character box or single-frame selector (closest: {})", closest.join(", "))
                        }),
                        format!(
                            "Keyframe image `{}` does not resolve to an image box or valid single-frame selector.",
                            kf.image
                        ),
                        None,
                    ));
                }
            }
        }

        // 3. Validate H3 Prompt Grammar (`cl-1846` §4) ONLY on shots whose prompt or refs
        //    were set/changed by THIS call so untouched user shots (e.g. a tray ref not yet cited
        //    or stray `<something>` text) never block editing another shot.
        if prompt_touched_shots.contains(&self_key) || refs_touched_shots.contains(&self_key) {
            let is_ref_or_edit_mode = !ws.shot.refs.is_empty() || is_edit || has_intermediate_kf;
            validate_shot_prompt_grammar(
                si,
                &ws.shot,
                is_ref_or_edit_mode,
                &named_ref_chips,
                &named,
                &shot_durations,
                ctx,
                &mut errors,
            );
        }

        // 4. Validate Audio Mode conflict (`hear_source_audio: true` without any audio source).
        if ws.shot.hear_source_audio == Some(true) {
            let shot_has_audio_ref = ref_audios > 0 || ref_videos > 0;
            let shot_covered_by_audio_track = clips
                .iter()
                .filter(|c| name_key(&c.shot_id) == self_key)
                .any(|c| {
                    let cs = f64::from(c.at) / fps.as_f64();
                    let ce = f64::from(c.end_at()) / fps.as_f64();
                    audio_tracks.iter().any(|a| {
                        let a_s = f64::from(a.at) / fps.as_f64();
                        let a_e = a_s + (a.end_s - a.start_s);
                        a.feed_to_model && a_e > cs + 1e-6 && a_s < ce - 1e-6
                    })
                });
            if !is_edit && !shot_has_audio_ref && !shot_covered_by_audio_track {
                errors.push(TimelineValidationError::simple(
                    "audio_mode_conflict",
                    format!("shots[{si}].hear_source_audio"),
                    Some(json!(true)),
                    Some("hear_source_audio=false (or attach an overlapping audio_tracks[] clip / edit_source / <Audio> ref)"),
                    format!(
                        "Shot `{}` sets hear_source_audio=true but has no covering audio_tracks[] clip, no edit_source, and no <Audio>/<Video> reference.",
                        ws.shot.id
                    ),
                    Some(json!({ "op": "upsert_shot", "id": ws.shot.id, "hear_source_audio": false, "generate_audio": true })),
                ));
            }
        }
    }

    // Prune stale `continuity.state_log` and provenance shot IDs after `ReplacePlan` / `DeleteShot`.
    if pruned_shots
        && let Some(ledger) = &mut continuity
    {
        let valid_shot_keys: BTreeSet<String> =
            shots.iter().map(|ws| name_key(&ws.shot.id)).collect();
        ledger.prune_deleted_shots(&valid_shot_keys);
    }

    // Assemble candidate `Timeline` for DAG cycle detection & `Timeline::validate_detailed`.
    let max_end = clips
        .iter()
        .map(Clip::end_at)
        .chain(edit_sources.iter().map(EditSourceClip::end_at))
        .chain(audio_tracks.iter().map(|a| {
            let dur = ((a.end_s - a.start_s).max(0.0) * fps.as_f64()).ceil() as u32;
            a.at.saturating_add(dur)
        }))
        .max()
        .unwrap_or_else(|| base.map_or(1, |b| b.frames.max(1)))
        .max(1);

    let timeline = Timeline {
        version: TIMELINE_V2,
        fps,
        frames: max_end,
        shots: shots.into_iter().map(|ws| ws.shot).collect(),
        clips,
        edit_sources,
        audio_tracks,
        continuity,
    };

    // Explicit DAG cycle check with exact `cycle` + labeled `edges` + `fix_example`.
    let generation_order = match timeline.schedule() {
        Ok(sched) => sched.order,
        Err(cycle) => {
            let edges: Vec<CycleEdgeDetail> = cycle
                .participating_edges
                .iter()
                .map(|e| {
                    let (kind, value) = match &e.kind {
                        DepKind::ContinueMotion { carried_frames } => (
                            "continue_motion",
                            format!("continue_from={} ({carried_frames}f)", e.from_shot),
                        ),
                        DepKind::KeyframeRef { selector, .. } => {
                            ("keyframe", format!("<{}:{selector}>", e.from_shot))
                        }
                        DepKind::TrayRef { selector, .. } => {
                            ("ref", format!("<{}:{selector}>", e.from_shot))
                        }
                        DepKind::PromptRef { selector } => {
                            ("prompt_ref", format!("<{}:{selector}>", e.from_shot))
                        }
                    };
                    CycleEdgeDetail {
                        from: e.from_shot.clone(),
                        to: e.to_shot.clone(),
                        kind,
                        path: e.field_path.clone(),
                        value,
                    }
                })
                .collect();
            let path = edges
                .first()
                .map(|e| e.path.clone())
                .unwrap_or_else(|| "shots".to_owned());
            let fix_example = cycle.suggested_break.as_ref().map(|edge| match &edge.kind {
                DepKind::ContinueMotion { .. } => {
                    let clip_id = timeline
                        .clips
                        .iter()
                        .find(|c| name_key(&c.shot_id) == name_key(&edge.to_shot))
                        .map(|c| c.id.clone())
                        .unwrap_or_else(|| format!("clip-{}", edge.to_shot));
                    json!({ "op": "set_boundary", "clip_id": clip_id, "continue_motion": false })
                }
                DepKind::TrayRef { .. } => {
                    json!({ "op": "set_refs", "shot_id": edge.to_shot, "refs": [] })
                }
                DepKind::KeyframeRef { .. } => {
                    json!({ "op": "set_keyframes", "shot_id": edge.to_shot, "keyframes": [] })
                }
                DepKind::PromptRef { .. } => {
                    json!({ "op": "upsert_shot", "id": edge.to_shot, "prompt": "<remove cyclic shot frame ref>" })
                }
            });
            let chain = cycle.cycle_shots.join(" -> ");
            errors.push(TimelineValidationError {
                code: "dag_cycle",
                path,
                got: Some(json!(cycle.cycle_shots)),
                expected: Some("Acyclic shot dependency graph (DAG)".to_owned()),
                message: format!(
                    "Cyclic dependency detected: {chain}. Generation order must be a DAG; break one edge in `edges`."
                ),
                fix_example,
                cycle: Some(cycle.cycle_shots),
                edges: Some(edges),
            });
            Vec::new()
        }
    };

    // Run canonical `Timeline::validate_detailed()` as final safety net (e.g. continuity ledger
    // limits, edit source crossing, audio lane overlaps) without duplicating already-reported codes.
    let existing_paths: BTreeSet<String> = errors.iter().map(|e| e.path.clone()).collect();
    for issue in timeline.validate_detailed() {
        if issue.code == "timeline_dependency_cycle" {
            continue;
        }
        if existing_paths.contains(&issue.path) {
            continue;
        }
        let mapped_code = match issue.code {
            "overlapping_clips" => "clip_overlap_on_track",
            "overlapping_audio_clips" | "invalid_audio_lane" | "invalid_audio_gain"
            | "invalid_audio_range" | "audio_clip_out_of_timeline" => "audio_track_invalid",
            "clip_crosses_edit_source" | "edit_shot_multiple_clips" | "edit_shot_outside_source"
            | "edit_shot_on_v2" | "edit_mode_without_edit_source" => "edit_source_shot_mismatch",
            "edit_shot_cannot_continue" => "boundary_incompatible_with_edit_source",
            "continued_shot_too_long" => "shot_continuation_exceeds_single_pass_cap",
            "duplicate_keyframe_frame" => "keyframe_duplicate_frame",
            "too_many_keyframes" => "keyframe_too_many",
            "keyframe_out_of_range" | "invalid_keyframe_time" => "keyframe_at_s_out_of_bounds",
            other => other,
        };
        errors.push(TimelineValidationError::simple(
            mapped_code,
            issue.path,
            None,
            issue.remedy,
            issue.message,
            None,
        ));
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    let summary = args
        .summary
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(120)
        .collect();

    Ok(AppliedTimelineEdit {
        summary,
        timeline,
        generation_order,
        warnings,
        dropped_rendered_shots,
    })
}

/// Validate MiniMax-H3 prompt grammar invariants (`cl-1846` §2.2 & §4):
/// (a) `<d><lang>` angle-bracket bug -> must be `<d>[English]`;
/// (b) Ref2VA/Edit shots with partial headers missing `detailed_description:`;
/// (c) dialogue `<d>` or singing cues placed inside `non_diegetic_music:`;
/// (d) silent shot (`!generate_audio && !hear_source_audio`) containing `<d>` or non-`N/A` soundscape/music;
/// (e) Reference Tray chip uncited in `prompt`, or unknown `<Tag>` in `prompt` matching neither a box, shot, nor H3 tag.
fn validate_shot_prompt_grammar(
    si: usize,
    shot: &Shot,
    is_ref_or_edit_mode: bool,
    named_ref_chips: &[String],
    named: &[String],
    shot_durations: &BTreeMap<String, (String, u32, f64)>,
    ctx: &ProjectContext,
    errors: &mut Vec<TimelineValidationError>,
) {
    let prompt = shot.prompt.as_str();
    if prompt.trim().is_empty() {
        return;
    }
    let path = format!("shots[{si}].prompt");
    let lower = prompt.to_ascii_lowercase();

    // (a) `<d><lang>` angle-bracket bug.
    if let Some(pos) = lower.find("<d>") {
        let after = prompt[pos + 3..].trim_start();
        if after.starts_with('<') && !after.to_ascii_lowercase().starts_with("</d>") {
            let bad_tag = after
                .find('>')
                .map(|e| &after[..=e])
                .unwrap_or("<lang>");
            errors.push(TimelineValidationError::simple(
                "shot_prompt_grammar_violation",
                &path,
                Some(json!(format!("<d>{bad_tag}"))),
                Some("`<d>[English] ... </d>` with square brackets and capitalized language name"),
                format!(
                    "Shot `{}` uses angle brackets `{bad_tag}` inside `<d>`. Use square brackets with a capitalized language name, e.g. `<d>[English] ...</d>`.",
                    shot.id
                ),
                None,
            ));
        }
    }

    // Parse sections using `api::canonical_prompt::h3_sections::parse_section_line`.
    let mut sections: BTreeMap<&'static str, String> = BTreeMap::new();
    let mut saw_imd = false;
    let mut saw_detailed = false;
    let mut current: Option<&'static str> = None;
    for line in prompt.lines() {
        if let Some(parsed) = parse_section_line(line) {
            if parsed.is_imd {
                saw_imd = true;
            } else if parsed.canonical == "detailed_description" {
                saw_detailed = true;
            }
            current = Some(parsed.canonical);
            let body = line.get(parsed.body_start..).unwrap_or("").trim();
            let entry = sections.entry(parsed.canonical).or_default();
            if !body.is_empty() {
                if !entry.is_empty() {
                    entry.push('\n');
                }
                entry.push_str(body);
            }
        } else if let Some(sec) = current {
            let entry = sections.entry(sec).or_default();
            if !entry.is_empty() {
                entry.push('\n');
            }
            entry.push_str(line);
        }
    }

    // (b) Ref2VA / Edit shots with partial H3 headers missing `detailed_description:`.
    if is_ref_or_edit_mode && !sections.is_empty() && !saw_detailed {
        errors.push(TimelineValidationError::simple(
            "shot_prompt_grammar_violation",
            &path,
            Some(json!(sections.keys().collect::<Vec<_>>())),
            Some("6-section Ref2VA/Edit headers including `detailed_description:`"),
            format!(
                "Shot `{}` has references/edit_source/keyframes and uses H3 headers but is missing `detailed_description:`{}.",
                shot.id,
                if saw_imd { " (used `integrated_multimodal_description:` instead)" } else { "" }
            ),
            None,
        ));
    }

    // (c) Dialogue `<d>` or on-camera singing placed inside `non_diegetic_music:`.
    if let Some(ndm) = sections.get("non_diegetic_music") {
        let trimmed = ndm.trim();
        let ndm_lower = trimmed.to_ascii_lowercase();
        let is_na = ndm_lower.is_empty() || ndm_lower == "n/a" || ndm_lower == "none";
        if !is_na {
            let has_dialogue = ndm_lower.contains("<d>") || ndm_lower.contains("</d>");
            let has_singing = ["singing", "sings", "on-camera vocal", "lip-sync", "lyrics", "dialogue", "spoken"]
                .iter()
                .any(|kw| ndm_lower.contains(kw));
            if has_dialogue || has_singing {
                errors.push(TimelineValidationError::simple(
                    "shot_prompt_grammar_violation",
                    &path,
                    Some(json!(trimmed)),
                    Some("Move spoken dialogue and on-camera singing into `detailed_description:` / `integrated_multimodal_description:` and set `non_diegetic_music: N/A`"),
                    format!(
                        "Shot `{}` places dialogue or on-camera singing under `non_diegetic_music:`. Only off-screen underscore belongs in `non_diegetic_music:`.",
                        shot.id
                    ),
                    None,
                ));
            }
        }
    }

    // (d) Silent shot (`generate_audio == false && hear_source_audio == false`) invariants.
    if shot.generate_audio == Some(false) && shot.hear_source_audio == Some(false) {
        if lower.contains("<d>") || lower.contains("(s1)") {
            errors.push(TimelineValidationError::simple(
                "shot_prompt_grammar_violation",
                &path,
                Some(json!("<d> / (S1) in silent shot")),
                Some("Zero `<d>` or `(S1)` tags when generate_audio=false and hear_source_audio=false"),
                format!(
                    "Silent shot `{}` (generate_audio=false, hear_source_audio=false) cannot contain `<d>` dialogue or `(S1)` speaker tags.",
                    shot.id
                ),
                None,
            ));
        }
        for sec_name in ["overall_soundscape", "non_diegetic_music"] {
            if let Some(body) = sections.get(sec_name) {
                let t = body.trim();
                if !t.is_empty() && !t.eq_ignore_ascii_case("n/a") {
                    errors.push(TimelineValidationError::simple(
                        "shot_prompt_grammar_violation",
                        &path,
                        Some(json!(format!("{sec_name}: {t}"))),
                        Some(format!("{sec_name}: N/A")),
                        format!(
                            "Silent shot `{}` (generate_audio=false, hear_source_audio=false) must set `{sec_name}: N/A`.",
                            shot.id
                        ),
                        None,
                    ));
                }
            }
        }
    }

    // (e) Reference Tray chips must be cited verbatim in `prompt`, and every `<Tag>` in `prompt`
    // must match a known box, shot, or H3 reserved tag.
    for chip in named_ref_chips {
        let chip_inner = strip_angles(chip);
        let chip_key = name_key(chip_inner.split(':').next().unwrap_or(chip_inner));
        let cited = extract_bracketed_mentions(prompt).into_iter().any(|inner| {
            inner.eq_ignore_ascii_case(chip_inner)
                || parse_inline_frame_mention(inner)
                    .is_some_and(|p| name_key(p.name) == chip_key)
                || graph::mention(inner).is_some_and(|m| name_key(m.name) == chip_key)
        });
        if !cited {
            errors.push(TimelineValidationError::simple(
                "shot_prompt_grammar_violation",
                &path,
                Some(json!(chip)),
                Some(format!("Cite `{chip}` verbatim inside `shots[{si}].prompt` (e.g. in `subject_definitions:` and `[Shot 1]`)")),
                format!(
                    "Shot `{}` attaches `{chip}` in `refs[]` but never cites it in `prompt`.",
                    shot.id
                ),
                None,
            ));
        }
    }

    let whom: Vec<(&str, &str)> = shot.refs.iter().filter_map(strassen_media::timeline::ShotRef::whom).collect();
    // Check unknown `<Tag>` mentions inside `prompt` (ignoring H3's own tags).
    for inner in extract_bracketed_mentions(prompt) {
        if is_h3_reserved_tag(inner) || named.contains(&name_key(inner)) || whom.iter().any(|(name, _)| name_key(name) == name_key(inner)) {
            continue;
        }
        if let Some(p) = parse_inline_frame_mention(inner)
            && shot_durations.contains_key(&name_key(p.name))
        {
            if name_key(p.name) == name_key(&shot.id) {
                errors.push(TimelineValidationError::simple(
                    "ref_self_reference",
                    &path,
                    Some(json!(format!("<{inner}>"))),
                    Some("Reference a different shot ID"),
                    format!("Shot `{}` prompt references itself (`<{inner}>`).", shot.id),
                    None,
                ));
            }
            continue;
        }
        if let Some(m) = graph::mention(inner) {
            if m.name.eq_ignore_ascii_case(graph::SELF) || ctx.get(m.name).is_some() {
                continue;
            }
            let closest = ctx.closest_names(m.name);
            errors.push(TimelineValidationError::simple(
                "shot_prompt_grammar_violation",
                &path,
                Some(json!(format!("<{inner}>"))),
                Some(if closest.is_empty() {
                    "Remove `< >` around plain words or use an existing box/shot name".to_owned()
                } else {
                    format!("Use an existing box/shot name (closest: {})", closest.join(", "))
                }),
                format!(
                    "Prompt of shot `{}` contains unknown tag `<{inner}>` matching no project box, shot ID, or H3 tag.",
                    shot.id
                ),
                None,
            ));
        }
    }
}

fn is_h3_reserved_tag(inner: &str) -> bool {
    let t = inner.trim();
    if t.eq_ignore_ascii_case("d") || t.eq_ignore_ascii_case("/d") {
        return true;
    }
    let lower = t.to_ascii_lowercase();
    for prefix in ["picture ", "video ", "audio ", "subject "] {
        if let Some(rest) = lower.strip_prefix(prefix)
            && !rest.is_empty()
            && rest.bytes().all(|b| b.is_ascii_digit())
        {
            return true;
        }
    }
    false
}
