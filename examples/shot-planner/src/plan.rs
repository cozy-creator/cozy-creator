//! Structured Qwen4 brief extraction, per-shot visibility decisions, H3 prompt
//! composition, and validated `video_timeline` v1 construction.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strassen_media::timeline::{Rate, Source, Span, Timeline};

use crate::brief::{CastSlot, ExplicitRole, ParsedBrief, Scope, collapse_ws, normalize_cue_key};

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct BoundRole {
    pub(crate) slot: CastSlot,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) source_cue: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) exceptions: Option<String>,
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
    pub(crate) sample_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) run: Option<String>,
    pub(crate) proposal: Proposal,
    pub(crate) characters: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) scene: Option<String>,
    pub(crate) observations: Vec<PerformerObservation>,
    pub(crate) review_warnings: Vec<String>,
    pub(crate) edit_instruction: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct TimelinePlan {
    pub(crate) review_required: bool,
    pub(crate) has_unresolved_review_shots: bool,
    pub(crate) review_notes: Vec<String>,
    pub(crate) shots: Vec<ShotDecision>,
    pub(crate) video_timeline: Timeline,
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
struct PerformerEvidence {
    status: String,
    visible_cue: String,
    action: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ShotReport {
    performers: BTreeMap<String, PerformerEvidence>,
    scene: String,
}

/// Build `(prompt_payload, json_schema)` for structured brief extraction via `_/qwen4/ask`.
/// Uses the mention-redacted instruction (`[source_video]`, `[slot_N]`) and omits raw `<...>`
/// tags so Calcifer's prompt binder never sees Character/Edit mentions on a text-only Qwen4 call.
pub(crate) fn brief_extraction_request(brief: &ParsedBrief) -> (Value, Value) {
    let mut locked_slots = json!({});
    let mut slot_schemas = json!({});
    let mut required_slots = Vec::with_capacity(brief.slots.len());

    for slot in &brief.slots {
        locked_slots[slot.id.as_str()] = json!({
            "scope": slot.scope,
        });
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

    let payload = json!({
        "instruction": brief.redacted_instruction,
        "slots": locked_slots,
    });
    let schema = json!({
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
    });
    (payload, schema)
}

/// Validate Qwen4's structured brief extraction against code-locked slots.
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
    if global_edit_raw.contains(['<', '>']) {
        return Err("Brief extraction `global_edit` cannot contain angle brackets.".into());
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
        if exceptions_raw.contains(['<', '>']) {
            return Err(format!(
                "Brief extraction `exceptions` for {} cannot contain angle brackets.",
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
        } else if cue.contains(['<', '>']) {
            ambiguous = true;
            reason = Some(format!(
                "Source cue for {} ({}) contained angle brackets and was rejected.",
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

/// Build a [`ValidatedBrief`] directly from explicit `--replace` flags (no brief VLM call needed).
pub(crate) fn from_explicit_roles(
    explicit: Vec<ExplicitRole>,
    global_edit: Option<String>,
) -> Result<ValidatedBrief, String> {
    let global_edit = match global_edit {
        Some(raw) => {
            let clean = collapse_ws(&raw);
            if clean.contains(['<', '>']) {
                return Err("`--global-edit` cannot contain angle brackets.".into());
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

/// Build `(prompt_payload, json_schema)` for per-shot visibility & scene inspection via `_/qwen4/ask`.
pub(crate) fn shot_inspection_request(roles: &[BoundRole]) -> Result<(Value, Value), String> {
    let mut performers = json!({});
    let mut performer_schemas = json!({});
    let mut required = Vec::with_capacity(roles.len());

    for role in roles {
        let cue = role.source_cue.as_deref().ok_or_else(|| {
            format!(
                "Cannot inspect shots while {} ({}) has no bound source cue.",
                role.slot.id, role.slot.tag
            )
        })?;
        performers[role.slot.id.as_str()] = json!(cue);
        performer_schemas[role.slot.id.as_str()] = json!({
            "type": "object",
            "properties": {
                "status": { "type": "string", "enum": ["seen", "ambiguous", "absent"] },
                "visible_cue": { "type": "string" },
                "action": { "type": "string" }
            },
            "required": ["status", "visible_cue", "action"],
            "additionalProperties": false
        });
        required.push(role.slot.id.clone());
    }

    let payload = json!({ "performers": performers });
    let schema = json!({
        "type": "object",
        "properties": {
            "performers": {
                "type": "object",
                "properties": performer_schemas,
                "required": required,
                "additionalProperties": false
            },
            "scene": { "type": "string" }
        },
        "required": ["performers", "scene"],
        "additionalProperties": false
    });
    Ok((payload, schema))
}

fn trim_sentence(text: &str) -> String {
    collapse_ws(text)
        .trim_end_matches(['.', ';', ',', ' '])
        .to_owned()
}

fn with_definite_article(cue: &str) -> String {
    let clean = trim_sentence(cue);
    let lower = clean.to_ascii_lowercase();
    let has_det = [
        "the ", "a ", "an ", "this ", "that ", "my ", "her ", "his ", "their ",
    ]
    .iter()
    .any(|prefix| lower.starts_with(prefix));
    if has_det {
        clean
    } else {
        format!("the {clean}")
    }
}

/// Compose a clean, self-contained per-shot H3 prompt carrying ONLY the visible actors'
/// exact `<Character>` / `<Face:Character>` tags, verified scope rules, user exceptions,
/// optional global edit, and shot visual context. Omits `<Edit:...>` because `video_timeline`
/// binds the pinned source plate directly.
pub(crate) fn compose_shot_prompt(
    visible: &[(&BoundRole, String)],
    global_edit: Option<&str>,
    scene: Option<&str>,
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
        sentences.push(
            "Apply the global edit across the shot while preserving the original camera motion, staging, unaltered subjects, and audio unless requested otherwise."
                .to_owned(),
        );
    } else {
        sentences.push(
            "Keep the original camera, framing, lighting, background, other people, and audio unchanged."
                .to_owned(),
        );
    }

    sentences.join(" ")
}

fn evaluate_shot(
    shot: &ShotSpec,
    brief: &ValidatedBrief,
    report: Option<Value>,
    run: Option<String>,
    fps: Rate,
) -> Result<(ShotDecision, Option<Span>), String> {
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
        let span = Span {
            id: span_id.clone(),
            start: shot.first,
            end: shot.end,
            prompt: String::new(),
            cut: true,
        };
        return Ok((
            ShotDecision {
                shot: shot.shot,
                span_id: Some(span_id),
                first_frame: shot.first,
                end_frame_exclusive: shot.end,
                start_s: shot.start_s,
                end_s: shot.end_s,
                sample_frames: shot.sample_frames.clone(),
                sample_count: shot.sample_frames.len(),
                run,
                proposal: Proposal::Review,
                characters: Vec::new(),
                scene: None,
                observations,
                review_warnings,
                edit_instruction: None,
            },
            Some(span),
        ));
    }

    let report_val =
        report.ok_or_else(|| format!("Shot {}: missing visibility inspection report.", shot.shot))?;
    let mut parsed: ShotReport = serde_json::from_value(report_val)
        .map_err(|e| format!("Shot {}: invalid visibility report: {e}", shot.shot))?;

    let mut uncertain = false;
    let scene_raw = collapse_ws(&parsed.scene);
    let scene = if scene_raw.contains(['<', '>']) {
        uncertain = true;
        review_warnings.push(format!(
            "Shot {}: scene description contained angle brackets and requires review.",
            shot.shot
        ));
        None
    } else {
        (!scene_raw.is_empty()).then_some(scene_raw)
    };

    let mut observations = Vec::with_capacity(brief.roles.len());
    let mut visible: Vec<(&BoundRole, String)> = Vec::new();
    let mut seen_cues: BTreeSet<String> = BTreeSet::new();

    for role in &brief.roles {
        let row = parsed
            .performers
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
                {
                    uncertain = true;
                    review_warnings.push(format!(
                        "Shot {}: visibility report for {} ({}) had incomplete or invalid grounding.",
                        shot.shot, role.slot.id, role.slot.tag
                    ));
                } else if !seen_cues.insert(norm_cue) {
                    uncertain = true;
                    review_warnings.push(format!(
                        "Shot {}: multiple replacement slots matched the same visible cue `{cue_clean}`.",
                        shot.shot
                    ));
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

    if !parsed.performers.is_empty() {
        return Err(format!(
            "Shot {}: unexpected performer key in visibility report.",
            shot.shot
        ));
    }

    if uncertain {
        let span_id = format!("shot-{}-review", shot.shot);
        let span = Span {
            id: span_id.clone(),
            start: shot.first,
            end: shot.end,
            prompt: String::new(),
            cut: true,
        };
        return Ok((
            ShotDecision {
                shot: shot.shot,
                span_id: Some(span_id),
                first_frame: shot.first,
                end_frame_exclusive: shot.end,
                start_s: shot.start_s,
                end_s: shot.end_s,
                sample_frames: shot.sample_frames.clone(),
                sample_count: shot.sample_frames.len(),
                run,
                proposal: Proposal::Review,
                characters: Vec::new(),
                scene,
                observations,
                review_warnings,
                edit_instruction: None,
            },
            Some(span),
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
                sample_count: shot.sample_frames.len(),
                run,
                proposal: Proposal::KeepSource,
                characters: Vec::new(),
                scene,
                observations,
                review_warnings,
                edit_instruction: None,
            },
            None,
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
    let is_24fps = u64::from(fps.num) == u64::from(fps.den) * 24;
    if is_24fps && !(120..=360).contains(&span_frames) {
        review_warnings.push(format!(
            "Shot {} is {span_frames} frames ({:.2}s); single-interval H3 edit currently accepts 5–15 s (120–360 frames) at 24 fps.",
            shot.shot,
            shot.end_s - shot.start_s
        ));
    }

    let prompt = compose_shot_prompt(&visible, brief.global_edit.as_deref(), scene.as_deref());
    let characters = visible.iter().map(|(r, _)| r.slot.tag.clone()).collect();
    let span_id = format!("shot-{}", shot.shot);
    let span = Span {
        id: span_id.clone(),
        start: shot.first,
        end: shot.end,
        prompt: prompt.clone(),
        cut: true,
    };

    Ok((
        ShotDecision {
            shot: shot.shot,
            span_id: Some(span_id),
            first_frame: shot.first,
            end_frame_exclusive: shot.end,
            start_s: shot.start_s,
            end_s: shot.end_s,
            sample_frames: shot.sample_frames.clone(),
            sample_count: shot.sample_frames.len(),
            run,
            proposal: Proposal::Replace,
            characters,
            scene,
            observations,
            review_warnings,
            edit_instruction: Some(prompt),
        },
        Some(span),
    ))
}

/// Assemble the complete shot decisions and a validated `video_timeline` v1 draft.
pub(crate) fn build_timeline_plan(
    fps: Rate,
    total_frames: u32,
    source_sha256: String,
    source_take_id: Option<String>,
    brief: &ValidatedBrief,
    shots: &[ShotSpec],
    reports: Vec<(Option<String>, Option<Value>)>,
) -> Result<TimelinePlan, String> {
    if shots.len() != reports.len() {
        return Err("Shot count does not match visibility report count.".into());
    }
    let mut review_notes = brief.review_notes.clone();
    let mut decisions = Vec::with_capacity(shots.len());
    let mut generate = Vec::new();
    let mut has_unresolved = false;

    for (shot, (run, report)) in shots.iter().zip(reports) {
        let (decision, span) = evaluate_shot(shot, brief, report, run, fps)?;
        if decision.proposal == Proposal::Review {
            has_unresolved = true;
        }
        review_notes.extend(decision.review_warnings.iter().cloned());
        if let Some(span) = span {
            generate.push(span);
        }
        decisions.push(decision);
    }

    if !generate.is_empty() && u64::from(fps.num) != u64::from(fps.den) * 24 {
        review_notes.push(format!(
            "Source frame rate is {}/{} fps; H3 timeline execution currently requires 24 fps.",
            fps.num, fps.den
        ));
    }
    if generate.len() > 1 {
        review_notes.push(format!(
            "Timeline contains {} Generate spans; Calcifer's current single-interval H3 executor (`cozy render <Video> --video-span <id>`) supports 1 span of 5–15 s (120–360 frames) at 24 fps at a time. Review or isolate one span before rendering.",
            generate.len()
        ));
    }

    let video_timeline = Timeline {
        version: 1,
        fps,
        frames: total_frames,
        source: Some(Source {
            at: 0,
            start: 0,
            end: total_frames,
            take_id: source_take_id,
            sha256: source_sha256,
        }),
        generate,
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
