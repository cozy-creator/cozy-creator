//! Batched Qwen4 brief + multi-shot planning, per-shot visibility & beat validation,
//! deterministic MiniMax-H3 prompt composition, and validated `video_timeline` v2 construction.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strassen_media::timeline::{
    Clip, EditSourceClip, MAX_SHOT_FRAMES_H3, Rate, Shot, ShotEditMode, TIMELINE_V2, Timeline,
    VideoTrack,
};

use crate::brief::{
    CastSlot, ExplicitRole, ParsedBrief, Scope, collapse_ws, contains_forbidden_h3_header,
    normalize_cue_key,
};
use crate::cuts::{format_timestamp_mmss_mmm, round_ms_secs};
use crate::h3_prompt::{
    BeatObservation, BystanderObservation, H3PromptOptions, PromptFormat, SceneDetails,
    compose_direct_h3_prompt, compose_timeline_h3_prompt, trim_sentence, with_definite_article,
};

/// Maximum sampled stills sent in a single batched `_/qwen4/ask` call, matching
/// `AskInput::images` `max_items = 16` (covers single-shot 15s = 7 stills and 3-shot 18s Trilogy =
/// 15 stills in ONE call while bounding context on long 30–60s multi-shot videos).
pub(crate) const MAX_QWEN4_BATCH_STILLS: usize = 16;
pub(crate) const DEFAULT_MAX_BATCH_STILLS: usize = MAX_QWEN4_BATCH_STILLS;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct BoundRole {
    pub(crate) slot: CastSlot,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) source_cue: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) exceptions: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) description: Option<String>,
    pub(crate) ambiguous: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) ambiguity_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ValidatedBrief {
    pub(crate) roles: Vec<BoundRole>,
    pub(crate) global_edit: Option<String>,
    pub(crate) review_notes: Vec<String>,
}

impl ValidatedBrief {
    pub(crate) fn is_resolved(&self) -> bool {
        self.roles
            .iter()
            .all(|r| !r.ambiguous && r.source_cue.is_some())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Proposal {
    Replace,
    KeepSource,
    Review,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct ShotSpec {
    pub(crate) shot: usize,
    pub(crate) first: u32,
    pub(crate) end: u32,
    pub(crate) start_s: f64,
    pub(crate) end_s: f64,
    pub(crate) sample_frames: Vec<u32>,
    pub(crate) sample_times_s: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct PerformerObservation {
    pub(crate) slot: String,
    pub(crate) source: Option<String>,
    pub(crate) replacement: String,
    pub(crate) scope: Scope,
    pub(crate) status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) visible_cue: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) action: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct ShotDecision {
    pub(crate) shot: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) span_id: Option<String>,
    pub(crate) first_frame: u32,
    pub(crate) end_frame_exclusive: u32,
    pub(crate) start_s: f64,
    pub(crate) end_s: f64,
    pub(crate) sample_frames: Vec<u32>,
    pub(crate) sample_times_s: Vec<f64>,
    pub(crate) sample_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) run: Option<String>,
    pub(crate) proposal: Proposal,
    pub(crate) characters: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) scene: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) scene_details: Option<SceneDetails>,
    pub(crate) observations: Vec<PerformerObservation>,
    pub(crate) bystanders: Vec<BystanderObservation>,
    pub(crate) beats: Vec<BeatObservation>,
    pub(crate) review_warnings: Vec<String>,
    pub(crate) edit_instruction: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) h3_prompt: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct TimelinePlan {
    pub(crate) review_required: bool,
    pub(crate) has_unresolved_review_shots: bool,
    pub(crate) review_notes: Vec<String>,
    pub(crate) shots: Vec<ShotDecision>,
    pub(crate) video_timeline: Timeline,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct PlanBuildOptions {
    pub(crate) h3: H3PromptOptions,
    pub(crate) prompt_format: PromptFormat,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BriefSlotReport {
    source_cue: String,
    exceptions: String,
    ambiguous: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BriefReport {
    slots: BTreeMap<String, BriefSlotReport>,
    global_edit: String,
    notes: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SceneReport {
    camera: String,
    framing: String,
    lighting: String,
    color_grade: String,
    setting: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CharacterReport {
    slot: String,
    status: String,
    visible_cue: String,
    action: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BystanderReport {
    label: String,
    visual_cue: String,
    first_seen_s: f64,
    action: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BeatReport {
    time_s: f64,
    timestamp: String,
    description: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchedShotReport {
    shot_index: usize,
    scene: SceneReport,
    characters: Vec<CharacterReport>,
    bystanders: Vec<BystanderReport>,
    beats: Vec<BeatReport>,
}

/// Partition contiguous shots into bounded batches of at most `max_stills` sampled frames per
/// `_/qwen4/ask` call. Always returns at least one batch when `shots` is non-empty.
pub(crate) fn plan_shot_batches(shots: &[ShotSpec], max_stills: usize) -> Vec<Vec<usize>> {
    if shots.is_empty() {
        return Vec::new();
    }
    let limit = max_stills.max(1);
    let mut batches = Vec::new();
    let mut current = Vec::new();
    let mut current_stills = 0usize;

    for (idx, shot) in shots.iter().enumerate() {
        let count = shot.sample_frames.len();
        if !current.is_empty() && current_stills + count > limit {
            batches.push(current);
            current = Vec::new();
            current_stills = 0;
        }
        current.push(idx);
        current_stills += count;
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

fn build_cast_mapping_schema(slots: &[CastSlot]) -> Value {
    let mut slot_schemas = json!({});
    let mut required_slots = Vec::with_capacity(slots.len());
    for slot in slots {
        slot_schemas[slot.id.as_str()] = json!({
            "type": "object",
            "properties": {
                "source_cue": { "type": "string" },
                "exceptions": { "type": "string" },
                "ambiguous": { "type": "boolean" }
            },
            "required": ["source_cue", "exceptions", "ambiguous"],
            "additionalProperties": false
        });
        required_slots.push(slot.id.clone());
    }
    json!({
        "type": "object",
        "properties": {
            "slots": {
                "type": "object",
                "properties": slot_schemas,
                "required": required_slots,
                "additionalProperties": false
            },
            "global_edit": { "type": "string" },
            "notes": { "type": "string" }
        },
        "required": ["slots", "global_edit", "notes"],
        "additionalProperties": false
    })
}

fn build_shots_schema(slot_ids: &[String], batch_shot_indices: &[usize]) -> Value {
    json!({
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "shot_index": { "type": "integer", "enum": batch_shot_indices },
                "scene": {
                    "type": "object",
                    "properties": {
                        "camera": { "type": "string" },
                        "framing": { "type": "string" },
                        "lighting": { "type": "string" },
                        "color_grade": { "type": "string" },
                        "setting": { "type": "string" }
                    },
                    "required": ["camera", "framing", "lighting", "color_grade", "setting"],
                    "additionalProperties": false
                },
                "characters": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "slot": { "type": "string", "enum": slot_ids },
                            "status": { "type": "string", "enum": ["seen", "absent", "ambiguous"] },
                            "visible_cue": { "type": "string" },
                            "action": { "type": "string" }
                        },
                        "required": ["slot", "status", "visible_cue", "action"],
                        "additionalProperties": false
                    }
                },
                "bystanders": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": { "type": "string" },
                            "visual_cue": { "type": "string" },
                            "first_seen_s": { "type": "number" },
                            "action": { "type": "string" }
                        },
                        "required": ["label", "visual_cue", "first_seen_s", "action"],
                        "additionalProperties": false
                    }
                },
                "beats": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "time_s": { "type": "number" },
                            "timestamp": { "type": "string" },
                            "description": { "type": "string" }
                        },
                        "required": ["time_s", "timestamp", "description"],
                        "additionalProperties": false
                    }
                }
            },
            "required": ["shot_index", "scene", "characters", "bystanders", "beats"],
            "additionalProperties": false
        }
    })
}

fn build_batch_frame_descriptors(shots: &[&ShotSpec]) -> (Vec<Value>, Vec<Value>, Vec<usize>) {
    let mut shot_descriptors = Vec::with_capacity(shots.len());
    let mut frame_descriptors = Vec::new();
    let mut shot_indices = Vec::with_capacity(shots.len());
    let mut image_index = 1usize;

    for shot in shots {
        shot_indices.push(shot.shot);
        let start_s = round_ms_secs(shot.start_s);
        let end_s = round_ms_secs(shot.end_s);
        let duration_s = round_ms_secs((shot.end_s - shot.start_s).max(0.0));
        shot_descriptors.push(json!({
            "shot_index": shot.shot,
            "start_s": start_s,
            "end_s": end_s,
            "duration_s": duration_s,
            "start_timestamp": format_timestamp_mmss_mmm(start_s),
            "end_timestamp": format_timestamp_mmss_mmm(end_s),
        }));

        for (f_idx, &frame) in shot.sample_frames.iter().enumerate() {
            let raw_t = shot.sample_times_s.get(f_idx).copied().unwrap_or_else(|| {
                let total = (shot.end.saturating_sub(shot.first)).max(1) as f64;
                let frac = f64::from(frame.saturating_sub(shot.first)) / total;
                shot.start_s + frac * (shot.end_s - shot.start_s).max(0.0)
            });
            let time_s = round_ms_secs(raw_t);
            let ts = format_timestamp_mmss_mmm(time_s);
            frame_descriptors.push(json!({
                "image_index": image_index,
                "shot_index": shot.shot,
                "frame": frame,
                "time_s": time_s,
                "timestamp": ts,
                "label": format!("Shot {} @ {ts}", shot.shot),
            }));
            image_index += 1;
        }
    }

    (shot_descriptors, frame_descriptors, shot_indices)
}

/// Build `(prompt_payload, json_schema)` for ONE batched multimodal `_/qwen4/ask` call.
/// - When `brief` is `Some` (and `bound_roles` is `None`), performs BOTH brief `cast_mapping`
///   extraction and multi-shot inspection in ONE call using the mention-redacted instruction
///   (`[source_video]`, `[slot_N]`) with zero `<` or `>` characters.
/// - When `bound_roles` is `Some` (explicit `--replace` or Batch 2..K of a long multi-shot video),
///   inspects the batch's shots against already-validated performer cues.
pub(crate) fn batched_plan_request(
    brief: Option<&ParsedBrief>,
    bound_roles: Option<&[BoundRole]>,
    shots: &[&ShotSpec],
) -> Result<(Value, Value), String> {
    if shots.is_empty() {
        return Err("Cannot build a batched plan request for zero shots.".into());
    }
    let (shot_descriptors, frame_descriptors, shot_indices) = build_batch_frame_descriptors(shots);

    match (brief, bound_roles) {
        (Some(pb), None) => {
            let mut locked_slots = json!({});
            let mut slot_ids = Vec::with_capacity(pb.slots.len());
            for slot in &pb.slots {
                locked_slots[slot.id.as_str()] = json!({ "scope": slot.scope });
                slot_ids.push(slot.id.clone());
            }
            let payload = json!({
                "mode": "brief_and_shots",
                "instruction": pb.redacted_instruction,
                "slots": locked_slots,
                "shots": shot_descriptors,
                "frames": frame_descriptors,
            });
            let schema = json!({
                "type": "object",
                "properties": {
                    "cast_mapping": build_cast_mapping_schema(&pb.slots),
                    "shots": build_shots_schema(&slot_ids, &shot_indices),
                },
                "required": ["cast_mapping", "shots"],
                "additionalProperties": false
            });
            Ok((payload, schema))
        }
        (None, Some(roles)) => {
            let mut performers = json!({});
            let mut slot_ids = Vec::with_capacity(roles.len());
            for role in roles {
                let cue = role.source_cue.as_deref().ok_or_else(|| {
                    format!(
                        "Cannot inspect shots while {} ({}) has no bound source cue.",
                        role.slot.id, role.slot.tag
                    )
                })?;
                if cue.contains(['<', '>']) {
                    return Err(format!(
                        "Source cue for {} cannot contain angle brackets.",
                        role.slot.id
                    ));
                }
                performers[role.slot.id.as_str()] = json!({
                    "source_cue": cue,
                    "scope": role.slot.scope,
                });
                slot_ids.push(role.slot.id.clone());
            }
            let payload = json!({
                "mode": "shots_only",
                "performers": performers,
                "shots": shot_descriptors,
                "frames": frame_descriptors,
            });
            let schema = json!({
                "type": "object",
                "properties": {
                    "shots": build_shots_schema(&slot_ids, &shot_indices),
                },
                "required": ["shots"],
                "additionalProperties": false
            });
            Ok((payload, schema))
        }
        _ => Err("Provide either `brief` or `bound_roles` to `batched_plan_request`.".into()),
    }
}

/// Parse and validate one batched Qwen4 response into an optional [`ValidatedBrief`] (when
/// `cast_mapping` was requested) and a `shot_index -> raw shot report` map verifying every
/// expected shot appears exactly once.
pub(crate) fn parse_batched_response(
    expected_shot_indices: &[usize],
    brief_slots: Option<&[CastSlot]>,
    mut report: Value,
) -> Result<(Option<ValidatedBrief>, BTreeMap<usize, Value>), String> {
    let obj = report
        .as_object_mut()
        .ok_or("Batched Qwen4 response must be a JSON object.")?;

    let validated_brief = if let Some(slots) = brief_slots {
        let mapping = obj
            .remove("cast_mapping")
            .ok_or("Batched Qwen4 response is missing `cast_mapping`.")?;
        Some(validate_brief_extraction(slots, mapping)?)
    } else {
        if obj.contains_key("cast_mapping") {
            return Err("Unexpected `cast_mapping` in shots-only Qwen4 response.".into());
        }
        None
    };

    let shots_val = obj
        .remove("shots")
        .ok_or("Batched Qwen4 response is missing `shots`.")?;
    if !obj.is_empty() {
        return Err("Unexpected top-level keys in batched Qwen4 response.".into());
    }
    let shots_arr = shots_val
        .as_array()
        .ok_or("Batched Qwen4 `shots` must be an array.")?;

    let expected_set: BTreeSet<usize> = expected_shot_indices.iter().copied().collect();
    let mut by_shot: BTreeMap<usize, Value> = BTreeMap::new();
    for item in shots_arr {
        let shot_index = item
            .get("shot_index")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or("Batched Qwen4 shot item is missing a valid `shot_index`.")?;
        if !expected_set.contains(&shot_index) {
            return Err(format!(
                "Batched Qwen4 response included unexpected `shot_index` {shot_index}."
            ));
        }
        if by_shot.insert(shot_index, item.clone()).is_some() {
            return Err(format!(
                "Batched Qwen4 response included duplicate `shot_index` {shot_index}."
            ));
        }
    }

    for &idx in expected_shot_indices {
        if !by_shot.contains_key(&idx) {
            return Err(format!(
                "Batched Qwen4 response omitted expected `shot_index` {idx}."
            ));
        }
    }

    Ok((validated_brief, by_shot))
}

/// Validate Qwen4's structured brief extraction (`cast_mapping`) against code-locked slots.
/// Rejects schema/tag violations and flags empty, ambiguous, or duplicate cues for review
/// rather than guessing.
pub(crate) fn validate_brief_extraction(
    slots: &[CastSlot],
    report: Value,
) -> Result<ValidatedBrief, String> {
    let mut parsed: BriefReport =
        serde_json::from_value(report).map_err(|e| format!("Invalid brief report: {e}"))?;
    let mut review_notes = Vec::new();

    let global_edit_raw = collapse_ws(&parsed.global_edit);
    if global_edit_raw.contains(['<', '>']) || contains_forbidden_h3_header(&global_edit_raw) {
        return Err(
            "Brief extraction `global_edit` cannot contain angle brackets or H3 section headers."
                .into(),
        );
    }
    let global_edit = (!global_edit_raw.is_empty()).then_some(global_edit_raw);

    let notes_clean = collapse_ws(&parsed.notes.replace(['<', '>'], ""));
    if !notes_clean.is_empty() {
        review_notes.push(format!("Brief note: {notes_clean}"));
    }

    let mut roles = Vec::with_capacity(slots.len());
    let mut cue_owners: BTreeMap<String, Vec<usize>> = BTreeMap::new();

    for (idx, slot) in slots.iter().enumerate() {
        let row = parsed
            .slots
            .remove(&slot.id)
            .ok_or_else(|| format!("Missing {} in brief extraction report.", slot.id))?;
        let cue = collapse_ws(&row.source_cue);
        let exceptions_raw = collapse_ws(&row.exceptions);
        if exceptions_raw.contains(['<', '>']) || contains_forbidden_h3_header(&exceptions_raw) {
            return Err(format!(
                "Brief extraction `exceptions` for {} cannot contain angle brackets or H3 section headers.",
                slot.id
            ));
        }
        let exceptions = (!exceptions_raw.is_empty()).then_some(exceptions_raw);

        let mut ambiguous = row.ambiguous;
        let mut reason = None;
        if row.ambiguous {
            reason = Some(format!(
                "Brief extraction marked {} ({}) as ambiguous.",
                slot.id, slot.tag
            ));
        } else if cue.is_empty() || cue.len() > 256 {
            ambiguous = true;
            reason = Some(format!(
                "No clear source performer cue was found for {} ({}).",
                slot.id, slot.tag
            ));
        } else if cue.contains(['<', '>']) || contains_forbidden_h3_header(&cue) {
            ambiguous = true;
            reason = Some(format!(
                "Source cue for {} ({}) contained angle brackets or an H3 section header and was rejected.",
                slot.id, slot.tag
            ));
        }

        let bound_cue = if ambiguous {
            if let Some(msg) = &reason {
                review_notes.push(msg.clone());
            }
            None
        } else {
            let cue_key = normalize_cue_key(&cue);
            if cue_key.is_empty() {
                ambiguous = true;
                let msg = format!(
                    "Source cue for {} ({}) normalized to an empty cue.",
                    slot.id, slot.tag
                );
                review_notes.push(msg.clone());
                reason = Some(msg);
                None
            } else {
                cue_owners.entry(cue_key).or_default().push(idx);
                Some(cue)
            }
        };

        roles.push(BoundRole {
            slot: slot.clone(),
            source_cue: bound_cue,
            exceptions,
            description: None,
            ambiguous,
            ambiguity_reason: reason,
        });
    }

    if !parsed.slots.is_empty() {
        return Err("Unexpected slot in brief extraction report.".into());
    }

    for (cue_key, owners) in cue_owners {
        if owners.len() > 1 {
            let tags: Vec<&str> = owners.iter().map(|&i| roles[i].slot.tag.as_str()).collect();
            let msg = format!(
                "Brief ambiguity: multiple replacement slots ({}) bound to the same source cue `{cue_key}`.",
                tags.join(", ")
            );
            review_notes.push(msg.clone());
            for idx in owners {
                roles[idx].ambiguous = true;
                roles[idx].source_cue = None;
                roles[idx].ambiguity_reason = Some(msg.clone());
            }
        }
    }

    Ok(ValidatedBrief {
        roles,
        global_edit,
        review_notes,
    })
}

/// Build a [`ValidatedBrief`] directly from explicit `--replace` flags (no brief extraction needed).
pub(crate) fn from_explicit_roles(
    explicit: Vec<ExplicitRole>,
    global_edit: Option<String>,
) -> Result<ValidatedBrief, String> {
    let global_edit = match global_edit {
        Some(raw) => {
            let clean = collapse_ws(&raw);
            if clean.contains(['<', '>']) || contains_forbidden_h3_header(&clean) {
                return Err(
                    "`--global-edit` cannot contain angle brackets or H3 section headers.".into(),
                );
            }
            (!clean.is_empty()).then_some(clean)
        }
        None => None,
    };
    let roles = explicit
        .into_iter()
        .map(|r| BoundRole {
            slot: r.slot,
            source_cue: Some(r.source_cue),
            exceptions: None,
            description: None,
            ambiguous: false,
            ambiguity_reason: None,
        })
        .collect();
    Ok(ValidatedBrief {
        roles,
        global_edit,
        review_notes: Vec::new(),
    })
}

/// Compose a concise, self-contained per-shot summary (`edit_instruction`) carrying ONLY the
/// visible actors' exact `<Character>` / `<Face:Character>` tags, verified scope rules, user
/// exceptions, optional global edit, and shot visual context. Omits `<Edit:...>` because
/// `video_timeline` binds the pinned source plate directly.
pub(crate) fn compose_shot_prompt(
    visible: &[(&BoundRole, String)],
    global_edit: Option<&str>,
    scene: Option<&str>,
    generate_audio: bool,
) -> String {
    let mut sentences = Vec::new();

    for (role, action) in visible {
        let cue = role.source_cue.as_deref().unwrap_or("target performer");
        let target = with_definite_article(cue);
        let tag = &role.slot.tag;
        let mut details = match role.slot.scope {
            Scope::Full => format!(
                "full character replacement: apply {tag}'s face, hair, body, and approved wardrobe while matching the source performance and timing"
            ),
            Scope::FaceOnly => {
                "face-only replacement: preserve the original performer's hair, body, clothing, and performance from the source video"
                    .to_owned()
            }
        };
        if let Some(exc) = role
            .exceptions
            .as_deref()
            .map(trim_sentence)
            .filter(|s| !s.is_empty())
        {
            details.push_str(&format!("; exception: {exc}"));
        }
        let action_clean = trim_sentence(action);
        if !action_clean.is_empty() {
            details.push_str(&format!("; observed action: {action_clean}"));
        }
        let lead = match role.slot.scope {
            Scope::Full => format!("Replace {target} with {tag} ({details})."),
            Scope::FaceOnly => format!("Replace only the face of {target} with {tag} ({details})."),
        };
        sentences.push(lead);
    }

    if let Some(ge) = global_edit.map(trim_sentence).filter(|s| !s.is_empty()) {
        sentences.push(format!("Global edit: {ge}."));
    }

    if let Some(sc) = scene.map(trim_sentence).filter(|s| !s.is_empty()) {
        sentences.push(format!("Scene context: {sc}."));
    }

    if global_edit.is_some() {
        sentences.push(if generate_audio {
            "Apply the global edit across the shot while preserving the original camera motion, staging, unaltered subjects, and audio unless requested otherwise."
                .to_owned()
        } else {
            "Apply the global edit across the shot while preserving the original camera motion, staging, and unaltered subjects."
                .to_owned()
        });
    } else {
        sentences.push(if generate_audio {
            "Keep the original camera, framing, lighting, background, other people, and audio unchanged."
                .to_owned()
        } else {
            "Keep the original camera, framing, lighting, background, and other people unchanged."
                .to_owned()
        });
    }

    sentences.join(" ")
}

/// Normalize a timestamp returned by Qwen4 into `(video_time_s, shot_local_time_s, out_of_range)`.
/// Gracefully handles both video-absolute seconds (`[shot.start_s, shot.end_s]`) and
/// shot-relative seconds (`[0, shot_dur]`), and signals `out_of_range = true` when the raw
/// value lies outside both valid windows rather than silently clamping bogus values.
fn normalize_shot_time(raw_s: f64, shot: &ShotSpec) -> (f64, f64, bool) {
    let shot_dur = (shot.end_s - shot.start_s).max(0.0);
    if !raw_s.is_finite() {
        return (round_ms_secs(shot.start_s), 0.0, true);
    }
    let (local_s, out_of_range) = if raw_s >= shot.start_s - 0.25 && raw_s <= shot.end_s + 0.25 {
        ((raw_s - shot.start_s).clamp(0.0, shot_dur), false)
    } else if shot.start_s > 0.25 && raw_s >= -0.25 && raw_s <= shot_dur + 0.25 {
        (raw_s.clamp(0.0, shot_dur), false)
    } else {
        ((raw_s - shot.start_s).clamp(0.0, shot_dur), true)
    };
    let local_rounded = round_ms_secs(local_s);
    let abs_rounded = round_ms_secs(shot.start_s + local_rounded);
    (abs_rounded, local_rounded, out_of_range)
}

fn replace_bracketed_ci(text: &str, needle_inner: &str, replacement: &str) -> String {
    if needle_inner.is_empty() {
        return text.to_owned();
    }
    let needle = format!("[{}]", needle_inner.to_ascii_lowercase());
    let lower = text.to_ascii_lowercase();
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    while let Some(rel) = lower[cursor..].find(&needle) {
        let pos = cursor + rel;
        out.push_str(&text[cursor..pos]);
        out.push_str(replacement);
        cursor = pos + needle.len();
    }
    out.push_str(&text[cursor..]);
    out
}

fn contains_bracketed_ci(text: &str, needle_inner: &str) -> bool {
    if needle_inner.is_empty() {
        return false;
    }
    let needle = format!("[{}]", needle_inner.to_ascii_lowercase());
    text.to_ascii_lowercase().contains(&needle)
}

/// Find any `[slot_...]` or `[bystander_...]` placeholder (or any known brief `[slot_N]` for an
/// absent actor) that is NOT in `resolved_inners` (all lowercased).
fn find_unresolved_placeholders(
    text: &str,
    resolved_inners: &BTreeSet<String>,
    all_slot_ids: &BTreeSet<String>,
) -> Vec<String> {
    let mut unresolved = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            let mut j = i + 1;
            while j < bytes.len() && !matches!(bytes[j], b']' | b'[' | b'\n') {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b']' && j > i + 1 {
                let raw_inner = &text[i + 1..j];
                let norm = raw_inner.trim().to_ascii_lowercase();
                let is_placeholder = norm.starts_with("slot_")
                    || norm.starts_with("bystander_")
                    || all_slot_ids.contains(&norm);
                if is_placeholder && !resolved_inners.contains(&norm) {
                    let token = format!("[{raw_inner}]");
                    if !unresolved.contains(&token) {
                        unresolved.push(token);
                    }
                }
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    unresolved
}

fn build_edit_shot_chunks(
    base_id: &str,
    shot_num: usize,
    first: u32,
    end: u32,
    prompt: &str,
    edit_mode: ShotEditMode,
    hear_source_audio: bool,
    generate_audio: bool,
) -> (Vec<Shot>, Vec<Clip>) {
    let total = end.saturating_sub(first);
    let mut shots = Vec::new();
    let mut clips = Vec::new();
    let mut offset = 0u32;
    let mut part = 1usize;
    while offset < total {
        let len = (total - offset).min(MAX_SHOT_FRAMES_H3);
        let id = if total <= MAX_SHOT_FRAMES_H3 {
            base_id.to_owned()
        } else {
            format!("{base_id}-p{part}")
        };
        let label = if total <= MAX_SHOT_FRAMES_H3 {
            format!("Shot {shot_num}")
        } else {
            format!("Shot {shot_num} (part {part})")
        };
        shots.push(Shot {
            id: id.clone(),
            label: Some(label),
            color: None,
            frames: len,
            prompt: prompt.to_owned(),
            continue_from: None,
            refs: Vec::new(),
            keyframes: Vec::new(),
            edit_mode: Some(edit_mode),
            hear_source_audio: Some(hear_source_audio),
            generate_audio: Some(generate_audio),
            seed: None,
            quality: None,
            turbo: None,
            take: None,
            take_history: Vec::new(),
            prompt_edited_by: None,
            synced_ledger_rev: 0,
            approved_take_id: None,
        });
        clips.push(Clip {
            id: format!("clip-{id}"),
            shot_id: id,
            track: VideoTrack::V1,
            at: first + offset,
            start: 0,
            end: len,
            audio_mode: None,
            audio_gain_db: None,
        });
        offset += len;
        part += 1;
    }
    (shots, clips)
}

fn evaluate_shot(
    shot: &ShotSpec,
    brief: &ValidatedBrief,
    report: Option<Value>,
    run: Option<String>,
    fps: Rate,
    options: PlanBuildOptions,
) -> Result<(ShotDecision, Vec<Shot>, Vec<Clip>), String> {
    let mut review_warnings = Vec::new();

    if !brief.is_resolved() {
        let observations = brief
            .roles
            .iter()
            .map(|r| PerformerObservation {
                slot: r.slot.id.clone(),
                source: r.source_cue.clone(),
                replacement: r.slot.tag.clone(),
                scope: r.slot.scope,
                status: if r.ambiguous { "ambiguous" } else { "uninspected" }.to_owned(),
                visible_cue: None,
                action: None,
            })
            .collect();
        review_warnings.push(format!(
            "Shot {} [{}, {}) requires review because one or more replacement slots were ambiguous in the brief.",
            shot.shot, shot.first, shot.end
        ));
        let span_id = format!("shot-{}-review", shot.shot);
        let (tl_shots, tl_clips) = build_edit_shot_chunks(
            &span_id,
            shot.shot,
            shot.first,
            shot.end,
            "",
            ShotEditMode::CharacterSwap,
            options.h3.audio.hear_source_audio(),
            options.h3.audio.generate_audio(),
        );
        return Ok((
            ShotDecision {
                shot: shot.shot,
                span_id: Some(span_id),
                first_frame: shot.first,
                end_frame_exclusive: shot.end,
                start_s: shot.start_s,
                end_s: shot.end_s,
                sample_frames: shot.sample_frames.clone(),
                sample_times_s: shot.sample_times_s.clone(),
                sample_count: shot.sample_frames.len(),
                run,
                proposal: Proposal::Review,
                characters: Vec::new(),
                scene: None,
                scene_details: None,
                observations,
                bystanders: Vec::new(),
                beats: Vec::new(),
                review_warnings,
                edit_instruction: None,
                h3_prompt: None,
            },
            tl_shots,
            tl_clips,
        ));
    }

    let report_val =
        report.ok_or_else(|| format!("Shot {}: missing visibility inspection report.", shot.shot))?;
    let parsed: BatchedShotReport = serde_json::from_value(report_val)
        .map_err(|e| format!("Shot {}: invalid shot inspection report: {e}", shot.shot))?;
    if parsed.shot_index != shot.shot {
        return Err(format!(
            "Shot {}: report `shot_index` {} does not match shot {}.",
            shot.shot, parsed.shot_index, shot.shot
        ));
    }

    let mut uncertain = false;
    let scene_details = SceneDetails {
        camera: collapse_ws(&parsed.scene.camera),
        framing: collapse_ws(&parsed.scene.framing),
        lighting: collapse_ws(&parsed.scene.lighting),
        color_grade: collapse_ws(&parsed.scene.color_grade),
        setting: collapse_ws(&parsed.scene.setting),
    };
    let (scene_opt, scene_details_opt) =
        if scene_details.has_angle_brackets() || scene_details.has_forbidden_h3_header() {
            uncertain = true;
            review_warnings.push(format!(
                "Shot {}: scene description contained angle brackets or an H3 section header and requires review.",
                shot.shot
            ));
            (None, None)
        } else if scene_details.is_empty() {
            (None, None)
        } else {
            let summary = scene_details.summary_line();
            let line = (!summary.is_empty()).then_some(summary);
            (line, Some(scene_details))
        };

    // Index character rows by slot, enforcing exact 1-to-1 coverage with zero duplicates/unknowns.
    let mut by_slot: BTreeMap<String, CharacterReport> = BTreeMap::new();
    for row in parsed.characters {
        if by_slot.insert(row.slot.clone(), row).is_some() {
            return Err(format!(
                "Shot {}: duplicate character entry in visibility report.",
                shot.shot
            ));
        }
    }

    let mut observations = Vec::with_capacity(brief.roles.len());
    let mut visible: Vec<(&BoundRole, String)> = Vec::new();
    let mut seen_cues: BTreeSet<String> = BTreeSet::new();
    let mut swapped_cue_to_slot: BTreeMap<String, String> = BTreeMap::new();

    for role in &brief.roles {
        let row = by_slot
            .remove(&role.slot.id)
            .ok_or_else(|| format!("Shot {}: missing {}.", shot.shot, role.slot.id))?;
        let cue_clean = collapse_ws(&row.visible_cue);
        let action_clean = collapse_ws(&row.action);

        let mut obs = PerformerObservation {
            slot: role.slot.id.clone(),
            source: role.source_cue.clone(),
            replacement: role.slot.tag.clone(),
            scope: role.slot.scope,
            status: row.status.clone(),
            visible_cue: None,
            action: None,
        };

        match row.status.as_str() {
            "seen" => {
                let norm_cue = normalize_cue_key(&cue_clean);
                if cue_clean.is_empty()
                    || action_clean.is_empty()
                    || norm_cue.is_empty()
                    || cue_clean.contains(['<', '>'])
                    || action_clean.contains(['<', '>'])
                    || contains_forbidden_h3_header(&cue_clean)
                    || contains_forbidden_h3_header(&action_clean)
                {
                    uncertain = true;
                    review_warnings.push(format!(
                        "Shot {}: visibility report for {} ({}) had incomplete or invalid grounding.",
                        shot.shot, role.slot.id, role.slot.tag
                    ));
                } else if !seen_cues.insert(norm_cue.clone()) {
                    uncertain = true;
                    review_warnings.push(format!(
                        "Shot {}: multiple replacement slots matched the same visible cue `{cue_clean}`.",
                        shot.shot
                    ));
                } else {
                    swapped_cue_to_slot.insert(norm_cue, role.slot.id.clone());
                    if let Some(src) = role.source_cue.as_deref() {
                        let k = normalize_cue_key(src);
                        if !k.is_empty() {
                            swapped_cue_to_slot
                                .entry(k)
                                .or_insert_with(|| role.slot.id.clone());
                        }
                    }
                }
                if !cue_clean.is_empty() {
                    obs.visible_cue = Some(cue_clean);
                }
                if !action_clean.is_empty() {
                    obs.action = Some(action_clean.clone());
                }
                visible.push((role, action_clean));
            }
            "absent" => {
                if !cue_clean.is_empty() || !action_clean.is_empty() {
                    uncertain = true;
                    if !cue_clean.is_empty() {
                        obs.visible_cue = Some(cue_clean);
                    }
                    if !action_clean.is_empty() {
                        obs.action = Some(action_clean);
                    }
                    review_warnings.push(format!(
                        "Shot {}: performer {} ({}) was marked absent but included non-empty visible_cue/action; review required.",
                        shot.shot, role.slot.id, role.slot.tag
                    ));
                }
            }
            "ambiguous" => {
                uncertain = true;
                review_warnings.push(format!(
                    "Shot {}: performer `{}` ({}) was marked ambiguous; review required.",
                    shot.shot,
                    role.source_cue.as_deref().unwrap_or(&role.slot.id),
                    role.slot.tag
                ));
            }
            other => {
                return Err(format!(
                    "Shot {}: unknown visibility status `{other}`.",
                    shot.shot
                ));
            }
        }
        observations.push(obs);
    }

    if !by_slot.is_empty() {
        return Err(format!(
            "Shot {}: unexpected performer key in visibility report.",
            shot.shot
        ));
    }

    // Validate, deduplicate (preserving aliases & mapping swapped-actor echoes to their slot),
    // and disambiguate labels across distinct untouched bystanders.
    struct PendingBystander {
        label: String,
        aliases: Vec<String>,
        visual_cue: String,
        abs_s: f64,
        local_s: f64,
        action: String,
    }
    let mut raw_bystanders: Vec<PendingBystander> = Vec::new();
    let mut seen_bystander_cues: BTreeMap<String, usize> = BTreeMap::new();
    let mut used_labels: BTreeSet<String> = brief
        .roles
        .iter()
        .map(|r| r.slot.id.to_ascii_lowercase())
        .collect();
    let mut ambiguous_dup_labels: BTreeSet<String> = BTreeSet::new();
    let mut swapped_label_aliases: BTreeMap<String, String> = BTreeMap::new();

    for (idx, b) in parsed.bystanders.into_iter().enumerate() {
        let label = collapse_ws(&b.label);
        let visual_cue = collapse_ws(&b.visual_cue);
        let action = collapse_ws(&b.action);
        if label.contains(['<', '>'])
            || visual_cue.contains(['<', '>'])
            || action.contains(['<', '>'])
            || contains_forbidden_h3_header(&label)
            || contains_forbidden_h3_header(&visual_cue)
            || contains_forbidden_h3_header(&action)
        {
            uncertain = true;
            review_warnings.push(format!(
                "Shot {}: bystander entry contained angle brackets or an H3 section header and requires review.",
                shot.shot
            ));
            continue;
        }
        let cue_key = normalize_cue_key(&visual_cue);
        if visual_cue.is_empty() || cue_key.is_empty() {
            continue;
        }
        if let Some(slot_id) = swapped_cue_to_slot.get(&cue_key) {
            if !label.is_empty() {
                let norm = label.to_ascii_lowercase();
                if used_labels.insert(norm.clone()) {
                    swapped_label_aliases.insert(norm, slot_id.clone());
                } else {
                    swapped_label_aliases.remove(&norm);
                    ambiguous_dup_labels.insert(norm);
                }
            }
            continue;
        }
        let (abs_s, local_s, out_of_range) = normalize_shot_time(b.first_seen_s, shot);
        if out_of_range {
            review_warnings.push(format!(
                "Shot {}: bystander `{}` `first_seen_s` ({:.3}s) fell outside shot bounds [{:.3}s, {:.3}s] and was clamped; verify entrance timing before rendering.",
                shot.shot,
                if label.is_empty() { &visual_cue } else { &label },
                b.first_seen_s,
                shot.start_s,
                shot.end_s,
            ));
        }

        if let Some(&existing_idx) = seen_bystander_cues.get(&cue_key) {
            let existing = &mut raw_bystanders[existing_idx];
            if local_s < existing.local_s {
                existing.abs_s = abs_s;
                existing.local_s = local_s;
            }
            if !label.is_empty()
                && !existing.label.eq_ignore_ascii_case(&label)
                && !existing
                    .aliases
                    .iter()
                    .any(|a| a.eq_ignore_ascii_case(&label))
            {
                let norm = label.to_ascii_lowercase();
                if used_labels.insert(norm.clone()) {
                    existing.aliases.push(label);
                } else {
                    swapped_label_aliases.remove(&norm);
                    ambiguous_dup_labels.insert(norm);
                }
            }
        } else {
            let safe_label = if label.is_empty() {
                let mut n = idx + 1;
                loop {
                    let cand = format!("bystander_{n}");
                    if used_labels.insert(cand.to_ascii_lowercase()) {
                        break cand;
                    }
                    n += 1;
                }
            } else if !used_labels.insert(label.to_ascii_lowercase()) {
                // Distinct bystanders (or a swapped-actor echo) shared the same non-empty label —
                // disambiguate and record so any beat referencing `[<label>]` flags Review instead of guessing.
                let norm = label.to_ascii_lowercase();
                swapped_label_aliases.remove(&norm);
                ambiguous_dup_labels.insert(norm);
                let mut suffix = 2usize;
                loop {
                    let cand = format!("{label}_{suffix}");
                    if used_labels.insert(cand.to_ascii_lowercase()) {
                        break cand;
                    }
                    suffix += 1;
                }
            } else {
                label
            };
            seen_bystander_cues.insert(cue_key, raw_bystanders.len());
            raw_bystanders.push(PendingBystander {
                label: safe_label,
                aliases: Vec::new(),
                visual_cue,
                abs_s,
                local_s,
                action,
            });
        }
    }
    raw_bystanders.sort_by(|a, b| a.local_s.total_cmp(&b.local_s).then_with(|| a.label.cmp(&b.label)));

    let bystanders: Vec<BystanderObservation> = raw_bystanders
        .into_iter()
        .enumerate()
        .map(|(idx, b)| BystanderObservation {
            subject_label: format!("<Subject {}>", visible.len() + idx + 1),
            label: b.label,
            aliases: b.aliases,
            visual_cue: b.visual_cue,
            first_seen_s: b.abs_s,
            first_seen_timestamp: format_timestamp_mmss_mmm(b.abs_s),
            shot_first_seen_s: b.local_s,
            shot_first_seen_timestamp: format_timestamp_mmss_mmm(b.local_s),
            action: b.action,
        })
        .collect();

    // Build the exact set of valid resolvable placeholders for this shot.
    let mut resolved_placeholders: BTreeSet<String> = visible
        .iter()
        .map(|(r, _)| r.slot.id.to_ascii_lowercase())
        .collect();
    for b in &bystanders {
        resolved_placeholders.insert(b.label.to_ascii_lowercase());
        for alias in &b.aliases {
            resolved_placeholders.insert(alias.to_ascii_lowercase());
        }
    }
    let all_slot_ids: BTreeSet<String> = brief
        .roles
        .iter()
        .map(|r| r.slot.id.to_ascii_lowercase())
        .collect();

    // Validate, rewrite swapped-bystander aliases, check placeholder resolution, and sort beats.
    let mut beats: Vec<BeatObservation> = Vec::new();
    for beat in parsed.beats {
        let mut desc = collapse_ws(&beat.description);
        let ts_raw = collapse_ws(&beat.timestamp);
        if desc.contains(['<', '>'])
            || ts_raw.contains(['<', '>'])
            || contains_forbidden_h3_header(&desc)
            || contains_forbidden_h3_header(&ts_raw)
        {
            uncertain = true;
            review_warnings.push(format!(
                "Shot {}: beat description contained angle brackets or an H3 section header and requires review.",
                shot.shot
            ));
            continue;
        }
        if desc.is_empty() {
            continue;
        }
        for (alias_label, slot_id) in &swapped_label_aliases {
            desc = replace_bracketed_ci(&desc, alias_label, &format!("[{slot_id}]"));
        }
        for dup_label in &ambiguous_dup_labels {
            if contains_bracketed_ci(&desc, dup_label) {
                uncertain = true;
                review_warnings.push(format!(
                    "Shot {}: multiple distinct bystanders shared label `{dup_label}` referenced in beats; review required.",
                    shot.shot
                ));
            }
        }
        let (abs_s, local_s, out_of_range) = normalize_shot_time(beat.time_s, shot);
        let shot_ts = format_timestamp_mmss_mmm(local_s);
        if out_of_range {
            review_warnings.push(format!(
                "Shot {}: beat timestamp ({:.3}s) fell outside shot bounds [{:.3}s, {:.3}s] and was clamped; verify timing before rendering.",
                shot.shot, beat.time_s, shot.start_s, shot.end_s,
            ));
        }
        let unresolved =
            find_unresolved_placeholders(&desc, &resolved_placeholders, &all_slot_ids);
        if !unresolved.is_empty() {
            uncertain = true;
            review_warnings.push(format!(
                "Shot {}: beat at {shot_ts} referenced unresolved placeholder(s) {} and requires review.",
                shot.shot,
                unresolved.join(", ")
            ));
        }
        beats.push(BeatObservation {
            time_s: abs_s,
            timestamp: format_timestamp_mmss_mmm(abs_s),
            shot_time_s: local_s,
            shot_timestamp: shot_ts,
            description: desc,
        });
    }
    beats.sort_by(|a, b| a.shot_time_s.total_cmp(&b.shot_time_s));

    if uncertain {
        let span_id = format!("shot-{}-review", shot.shot);
        let (tl_shots, tl_clips) = build_edit_shot_chunks(
            &span_id,
            shot.shot,
            shot.first,
            shot.end,
            "",
            ShotEditMode::CharacterSwap,
            options.h3.audio.hear_source_audio(),
            options.h3.audio.generate_audio(),
        );
        return Ok((
            ShotDecision {
                shot: shot.shot,
                span_id: Some(span_id),
                first_frame: shot.first,
                end_frame_exclusive: shot.end,
                start_s: shot.start_s,
                end_s: shot.end_s,
                sample_frames: shot.sample_frames.clone(),
                sample_times_s: shot.sample_times_s.clone(),
                sample_count: shot.sample_frames.len(),
                run,
                proposal: Proposal::Review,
                characters: Vec::new(),
                scene: scene_opt,
                scene_details: scene_details_opt,
                observations,
                bystanders,
                beats,
                review_warnings,
                edit_instruction: None,
                h3_prompt: None,
            },
            tl_shots,
            tl_clips,
        ));
    }

    if visible.is_empty() && brief.global_edit.is_none() {
        review_warnings.push(format!(
            "Shot {} [{}, {}) proposed as keep_source (no named performer detected in {} sampled frame(s)); sampled absence is provisional — review clip for brief entrances before rendering.",
            shot.shot,
            shot.first,
            shot.end,
            shot.sample_frames.len()
        ));
        return Ok((
            ShotDecision {
                shot: shot.shot,
                span_id: None,
                first_frame: shot.first,
                end_frame_exclusive: shot.end,
                start_s: shot.start_s,
                end_s: shot.end_s,
                sample_frames: shot.sample_frames.clone(),
                sample_times_s: shot.sample_times_s.clone(),
                sample_count: shot.sample_frames.len(),
                run,
                proposal: Proposal::KeepSource,
                characters: Vec::new(),
                scene: scene_opt,
                scene_details: scene_details_opt,
                observations,
                bystanders,
                beats,
                review_warnings,
                edit_instruction: None,
                h3_prompt: None,
            },
            Vec::new(),
            Vec::new(),
        ));
    }

    let full_tags: Vec<&str> = visible
        .iter()
        .filter(|(r, _)| r.slot.scope == Scope::Full)
        .map(|(r, _)| r.slot.tag.as_str())
        .collect();
    let face_tags: Vec<&str> = visible
        .iter()
        .filter(|(r, _)| r.slot.scope == Scope::FaceOnly)
        .map(|(r, _)| r.slot.tag.as_str())
        .collect();
    if !full_tags.is_empty() && !face_tags.is_empty() {
        review_warnings.push(format!(
            "Shot {} mixes full replacement ({}) and face-only replacement ({}) in one shot; H3 currently applies one task adapter per call — review adapter selection before rendering.",
            shot.shot,
            full_tags.join(", "),
            face_tags.join(", ")
        ));
    }

    if visible.is_empty() && !brief.roles.is_empty() {
        review_warnings.push(format!(
            "Shot {} [{}, {}) detected no named performer in {} sampled frame(s) (applying global edit only); sampled absence is provisional — review clip for brief entrances before rendering.",
            shot.shot,
            shot.first,
            shot.end,
            shot.sample_frames.len()
        ));
    }

    let span_frames = shot.end - shot.first;
    let shot_duration_s = (shot.end_s - shot.start_s).max(0.0);
    let is_24fps = u64::from(fps.num) == u64::from(fps.den) * 24;
    if is_24fps && span_frames > MAX_SHOT_FRAMES_H3 {
        review_warnings.push(format!(
            "Shot {} is {span_frames} frames ({shot_duration_s:.2}s), exceeding H3's {MAX_SHOT_FRAMES_H3}-frame (15 s) single-shot limit; split into <= {MAX_SHOT_FRAMES_H3}-frame edit shots.",
            shot.shot
        ));
    }

    let edit_instruction = compose_shot_prompt(
        &visible,
        brief.global_edit.as_deref(),
        scene_opt.as_deref(),
        options.h3.include_generated_audio_reuse(),
    );
    let h3_prompt = compose_direct_h3_prompt(
        &visible,
        &bystanders,
        &beats,
        scene_details_opt.as_ref(),
        brief.global_edit.as_deref(),
        shot_duration_s,
        fps,
        options.h3,
    );
    let span_prompt = match options.prompt_format {
        PromptFormat::H3SixSection => compose_timeline_h3_prompt(
            &visible,
            &bystanders,
            &beats,
            scene_details_opt.as_ref(),
            brief.global_edit.as_deref(),
            shot_duration_s,
            fps,
            options.h3,
        ),
        PromptFormat::Concise => edit_instruction.clone(),
    };

    let edit_mode = if !visible.is_empty()
        && visible.iter().all(|(r, _)| r.slot.scope == Scope::FaceOnly)
        && brief.global_edit.is_none()
    {
        ShotEditMode::HeadSwap
    } else if visible.is_empty() && brief.global_edit.is_some() {
        ShotEditMode::VfxEdit
    } else {
        ShotEditMode::CharacterSwap
    };

    let characters = visible.iter().map(|(r, _)| r.slot.tag.clone()).collect();
    let span_id = format!("shot-{}", shot.shot);
    let (tl_shots, tl_clips) = build_edit_shot_chunks(
        &span_id,
        shot.shot,
        shot.first,
        shot.end,
        &span_prompt,
        edit_mode,
        options.h3.audio.hear_source_audio(),
        options.h3.audio.generate_audio(),
    );

    Ok((
        ShotDecision {
            shot: shot.shot,
            span_id: Some(span_id),
            first_frame: shot.first,
            end_frame_exclusive: shot.end,
            start_s: shot.start_s,
            end_s: shot.end_s,
            sample_frames: shot.sample_frames.clone(),
            sample_times_s: shot.sample_times_s.clone(),
            sample_count: shot.sample_frames.len(),
            run,
            proposal: Proposal::Replace,
            characters,
            scene: scene_opt,
            scene_details: scene_details_opt,
            observations,
            bystanders,
            beats,
            review_warnings,
            edit_instruction: Some(edit_instruction),
            h3_prompt: Some(h3_prompt),
        },
        tl_shots,
        tl_clips,
    ))
}

/// Assemble the complete shot decisions and a validated `video_timeline` v2 draft.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_timeline_plan(
    fps: Rate,
    total_frames: u32,
    source_sha256: String,
    source_take_id: Option<String>,
    brief: &ValidatedBrief,
    shots: &[ShotSpec],
    reports: Vec<(Option<String>, Option<Value>)>,
    options: PlanBuildOptions,
) -> Result<TimelinePlan, String> {
    if shots.len() != reports.len() {
        return Err("Shot count does not match visibility report count.".into());
    }
    let mut review_notes = brief.review_notes.clone();
    let mut decisions = Vec::with_capacity(shots.len());
    let mut tl_shots = Vec::new();
    let mut tl_clips = Vec::new();
    let mut has_unresolved = false;

    for (shot, (run, report)) in shots.iter().zip(reports) {
        let (decision, built_shots, built_clips) =
            evaluate_shot(shot, brief, report, run, fps, options)?;
        if decision.proposal == Proposal::Review {
            has_unresolved = true;
        }
        review_notes.extend(decision.review_warnings.iter().cloned());
        tl_shots.extend(built_shots);
        tl_clips.extend(built_clips);
        decisions.push(decision);
    }

    if !tl_shots.is_empty() && u64::from(fps.num) != u64::from(fps.den) * 24 {
        review_notes.push(format!(
            "Source frame rate is {}/{} fps; H3 timeline execution currently requires 24 fps.",
            fps.num, fps.den
        ));
    }

    let video_timeline = Timeline {
        version: TIMELINE_V2,
        fps,
        frames: total_frames,
        shots: tl_shots,
        clips: tl_clips,
        edit_sources: vec![EditSourceClip {
            id: "source-0".to_owned(),
            at: 0,
            start: 0,
            end: total_frames,
            take_id: source_take_id,
            sha256: source_sha256,
            source_mention: None,
            retain_audio: true,
        }],
        audio_tracks: Vec::new(),
        continuity: None,
    };
    video_timeline
        .validate()
        .map_err(|e| format!("Generated video_timeline failed validation: {e}"))?;

    Ok(TimelinePlan {
        review_required: true,
        has_unresolved_review_shots: has_unresolved,
        review_notes,
        shots: decisions,
        video_timeline,
    })
}
