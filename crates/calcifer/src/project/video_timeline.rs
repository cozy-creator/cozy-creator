//! Canonical `video_timeline` v2 planning, validation, content-addressed `effective_digest`
//! caching, J8-safe frame extraction, edit-plate / audio-slice materialization, and multi-track
//! assembly (`cl-1845`).
//!
//! Legacy single-shot gates (`one()`, `shot()`) have been deleted: every v2 timeline and every
//! multi-shot or edit-source timeline executes wave-by-wave via the topological DAG scheduler.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use api::{
    calcifer::project::Runs,
    error::{Error, Kind},
};
use serde_json::{Map, Value, json};
use strassen_media::timeline::{
    AnchorAuthor, AnchorMode, AnchorRole, AnchorTime, AssemblyPlan, ContinueFrom, FrameSelector,
    Goes, H3_DEFAULT_GOES, Prepared, RefMediaKind, Schedule, Shot, ShotAnchor, ShotEditMode,
    ShotFramePlan, ShotMedia, ShotRef, ShotTake, TIMELINE_V1, TIMELINE_V2, Timeline, TimelineIssue,
    VideoTrack, extract_bracketed_mentions, extract_single_frame_png, is_valid_sha256,
    materialize_audio_slice, name_key, parse_inline_frame_mention, unwrap_single_mention,
};

use super::{
    anchors,
    folder::{self, Folder, Lock},
    format::{self, Doc, VIDEO_TIMELINE, invalid},
    written::Written,
};

fn bad(why: impl ToString) -> Error {
    invalid(VIDEO_TIMELINE, why.to_string())
}

fn issue_error(issue: TimelineIssue) -> Error {
    let mut err = Error::new(Kind::Validation, issue.code, issue.message);
    if let Some(remedy) = issue.remedy {
        err = err.remedy(remedy);
    }
    err
}

/// Parse v1 (auto-upgraded to v2 in memory) or canonical v2 `video_timeline`, returning `None` for JSON `null`.
pub(super) fn parse(value: &Value) -> Result<Option<Timeline>, Error> {
    if value.is_null() {
        return Ok(None);
    }
    let draft = Timeline::from_value(value).map_err(bad)?;
    if let Some(first) = draft.validate_detailed().into_iter().next() {
        return Err(issue_error(first));
    }
    Ok(Some(draft))
}

/// Parse and return ALL structured field-level validation issues (for `apply.rs` / Qwen-4 self-correction).
pub(super) fn validate_issues(value: &Value) -> Vec<TimelineIssue> {
    if value.is_null() {
        return Vec::new();
    }
    match Timeline::from_value(value) {
        Ok(draft) => draft.validate_detailed(),
        Err(err) => vec![TimelineIssue {
            path: String::new(),
            code: "invalid_video_timeline",
            message: err.to_string(),
            remedy: Some("Provide a valid `video_timeline` v2 object with `version: 2`, `fps`, `frames`, `shots`, and `clips`.".into()),
        }],
    }
}

/// If a user/tool edit removed shots that existed in `prior`, call
/// `ContinuityLedger::prune_deleted_shots` so orphaned `state_log` / provenance entries for
/// deleted shots are cleaned up cleanly instead of failing with `unknown_continuity_shot`,
/// while still preserving any genuinely bogus (never-existed) shot IDs for validation to catch.
pub(super) fn prune_deleted_shots_against_prior(value: &Value, prior: Option<&Value>) -> Value {
    if value.is_null() || value.get("version").and_then(Value::as_u64) != Some(u64::from(TIMELINE_V2)) {
        return value.clone();
    }
    let Some(prior_val) = prior.filter(|v| !v.is_null()) else {
        return value.clone();
    };
    let (Ok(mut next_tl), Ok(prior_tl)) = (Timeline::from_value(value), Timeline::from_value(prior_val)) else {
        return value.clone();
    };
    if next_tl.continuity.is_none() {
        return value.clone();
    }
    let next_keys: BTreeSet<String> = next_tl.shots.iter().map(|s| name_key(&s.id)).collect();
    let prior_keys: BTreeSet<String> = prior_tl.shots.iter().map(|s| name_key(&s.id)).collect();
    let deleted: BTreeSet<String> = prior_keys.difference(&next_keys).cloned().collect();
    if deleted.is_empty() {
        return value.clone();
    }
    if let Some(ledger) = &mut next_tl.continuity {
        // Keep current shots PLUS any shot key not in `deleted` (so typos never in `prior` still
        // trigger `unknown_continuity_shot` in validation).
        let mut keep_keys = next_keys;
        for entry in &ledger.state_log {
            let k = name_key(&entry.shot_id);
            if !deleted.contains(&k) {
                keep_keys.insert(k);
            }
        }
        for prop in &ledger.setting.props {
            if let Some(id) = &prop.last_updated_shot_id {
                let k = name_key(id);
                if !deleted.contains(&k) {
                    keep_keys.insert(k);
                }
            }
        }
        for entity in &ledger.entities {
            if let Some(id) = &entity.last_seen_shot_id {
                let k = name_key(id);
                if !deleted.contains(&k) {
                    keep_keys.insert(k);
                }
            }
        }
        ledger.prune_deleted_shots(&keep_keys);
    }
    serde_json::to_value(&next_tl).unwrap_or_else(|_| value.clone())
}

/// Deterministic lookup key for materialized inline `#cutout:<subject>` / `auto#cutout:<subject>` mentions.
pub(super) fn inline_cutout_lookup_key(
    up_shot_id: &str,
    selector: Option<FrameSelector>,
    subject: &str,
) -> String {
    let sel = selector.map_or_else(|| "auto".to_owned(), |s| s.selector_text());
    format!(
        "__inline_cutout__:{}:{}:{}",
        name_key(up_shot_id),
        sel,
        subject.trim().to_ascii_lowercase()
    )
}

/// Collect all inline `#cutout:<subject>` (timed or `auto#cutout:<subject>`) mentions in a shot's
/// `prompt` and `refs` (`ShotRef::Mention`) as synthetic `ShotAnchor`s for `materialize_cutout_anchor`.
pub(super) fn inline_cutout_anchors_for_shot(
    timeline: &Timeline,
    shot: &Shot,
) -> Vec<(String, ShotAnchor)> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    let mut push_from_inner = |inner: &str| {
        let Some(parsed) = parse_inline_frame_mention(inner) else { return };
        let Some(subject) = parsed.cutout_subject else { return };
        if parsed.selector.is_none() && !parsed.auto_time {
            return;
        }
        let Some(up) = timeline.shot(parsed.name) else { return };
        let key = inline_cutout_lookup_key(&up.id, parsed.selector, subject);
        if !seen.insert(key.clone()) {
            return;
        }
        let at = match parsed.selector {
            Some(FrameSelector::Seconds { at_s }) => AnchorTime::Seconds { at_s },
            Some(FrameSelector::Frame { frame }) => AnchorTime::Frame { frame },
            Some(FrameSelector::Last) => AnchorTime::Last,
            None => AnchorTime::Auto {
                from_s: None,
                until_s: None,
            },
        };
        out.push((
            key.clone(),
            ShotAnchor {
                key,
                from_shot: up.id.clone(),
                take_id: None,
                at,
                mode: AnchorMode::SubjectCutout {
                    subject: subject.to_owned(),
                },
                role: AnchorRole::ReturnsSubject,
                description: subject.to_owned(),
                resolved_sha256: None,
                resolved_from_video_sha256: None,
                added_by: AnchorAuthor::User,
            },
        ));
    };

    for inner in extract_bracketed_mentions(&shot.prompt) {
        push_from_inner(inner);
    }
    for r in &shot.refs {
        if let ShotRef::Mention { mention, .. } = r
            && let Some(inner) = unwrap_single_mention(mention)
        {
            push_from_inner(inner);
        }
    }
    out
}

/// Check whether a raw JSON `video_timeline` is a legacy v1 single-span long shot that routes
/// through `runs::goes` until `divide.rs` is retired in Phase 2 (`cl-1846`).
pub(super) fn is_legacy_v1_divided_single_shot(value: &Value) -> bool {
    if value.get("version").and_then(Value::as_u64) != Some(u64::from(TIMELINE_V1)) {
        return false;
    }
    if value.get("source").is_some_and(|s| !s.is_null()) {
        return false;
    }
    let Some([span]) = value.get("generate").and_then(Value::as_array).map(Vec::as_slice) else {
        return false;
    };
    let has_segments = span.get("segments").is_some_and(Value::is_array);
    let len = span
        .get("end")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        .saturating_sub(span.get("start").and_then(Value::as_u64).unwrap_or(0));
    has_segments || len > u64::from(strassen_media::timeline::MAX_SHOT_FRAMES_H3)
}

/// True when a render of this video node should execute through the canonical v2 multi-shot DAG executor.
pub(super) fn uses_timeline_executor(value: Option<&Value>, target_shot: Option<&str>) -> bool {
    let Some(value) = value.filter(|v| !v.is_null()) else {
        return target_shot.is_some();
    };
    if target_shot.is_some() {
        return true;
    }
    if is_legacy_v1_divided_single_shot(value) {
        return false;
    }
    match Timeline::from_value(value) {
        Ok(tl) => !tl.shots.is_empty() || !tl.edit_sources.is_empty(),
        Err(_) => true,
    }
}

/// Built-in MiniMax-H3 go cadence from the catalog, falling back to `H3_DEFAULT_GOES`.
pub(super) fn h3_goes() -> Goes {
    api::builtins::find("_/minimax-h3")
        .and_then(|b| {
            b.interface()
                .callables
                .iter()
                .find(|c| c.name == "generate")
                .and_then(|c| c.goes_on.as_ref())
                .and_then(goes_of)
        })
        .unwrap_or(H3_DEFAULT_GOES)
}

pub(super) fn goes_of(goes: &api::interface::GoesOn) -> Option<Goes> {
    crate::runs::goes::grid(goes)
}

/// Resolve a requested `video_shot` / legacy `video_span` ID against `timeline.shots`
/// (accepting both exact `name_key` matches and v1 numeric-ID upgrades `shot_<id>`).
pub(super) fn resolve_target_shot<'a>(timeline: &'a Timeline, requested: &str) -> Option<&'a Shot> {
    timeline
        .shot(requested)
        .or_else(|| timeline.shot(&format!("shot_{requested}")))
}

/// Check every project-owned media file referenced by `draft` against `lock.files`.
pub(super) fn check_media(lock: &Lock, draft: &Timeline) -> Result<(), Error> {
    for (ei, es) in draft.edit_sources.iter().enumerate() {
        let file = lock
            .files
            .get(&es.sha256)
            .filter(|f| f.media() == Some("video"))
            .ok_or_else(|| {
                bad(format!(
                    "edit_sources[{ei}] (`{}`) needs a video held by this project.",
                    es.id
                ))
            })?;
        if file.frames > 0 && u64::from(es.end) > file.frames {
            return Err(bad(format!(
                "edit_sources[{ei}] (`{}`) trim extends past its {} frames.",
                es.id, file.frames
            )));
        }
    }
    for (ai, audio) in draft.audio_tracks.iter().enumerate() {
        let ok = lock
            .files
            .get(&audio.sha256)
            .is_some_and(|f| matches!(f.media(), Some("audio" | "video")));
        if !ok {
            return Err(bad(format!(
                "audio_tracks[{ai}] (`{}`) needs an audio or video file held by this project.",
                audio.id
            )));
        }
    }
    for (si, shot) in draft.shots.iter().enumerate() {
        for (ri, r) in shot.refs.iter().enumerate() {
            if let ShotRef::Digest { sha256, media, .. } = r {
                let expected = match media {
                    RefMediaKind::Image => "image",
                    RefMediaKind::Video => "video",
                    RefMediaKind::Audio => "audio",
                };
                let ok = lock
                    .files
                    .get(sha256)
                    .is_some_and(|f| f.media() == Some(expected));
                if !ok {
                    return Err(bad(format!(
                        "shots[{si}].refs[{ri}] needs a {expected} file held by this project."
                    )));
                }
            }
        }
        for take in shot.take.iter().chain(&shot.take_history) {
            if !lock.files.contains_key(&take.video_sha256) {
                return Err(bad(format!(
                    "shots[{si}] references rendered video {} not held by this project.",
                    folder::prefix_of(&take.video_sha256)
                )));
            }
            if let Some(latents) = &take.latents_sha256
                && !lock.files.contains_key(latents)
            {
                return Err(bad(format!(
                    "shots[{si}] references latents {} not held by this project.",
                    folder::prefix_of(latents)
                )));
            }
        }
    }
    Ok(())
}

/// Collect every `(take_id, sha256)` pair previously pinned in `prior` so editing unrelated fields
/// preserves pins to deleted or stale takes (e.g. copied old videos).
fn prior_take_pins(prior: Option<&Value>) -> BTreeSet<(String, String)> {
    let mut pins = BTreeSet::new();
    let Some(old) = prior.filter(|v| !v.is_null()) else {
        return pins;
    };
    if let Ok(tl) = Timeline::from_value(old) {
        for es in tl.edit_sources {
            if let Some(id) = es.take_id {
                pins.insert((id, es.sha256));
            }
        }
        for a in tl.audio_tracks {
            if let Some(id) = a.take_id {
                pins.insert((id, a.sha256));
            }
        }
        for s in tl.shots {
            for r in s.refs {
                if let ShotRef::Digest { sha256, take_id: Some(id), .. } = r {
                    pins.insert((id, sha256));
                }
            }
        }
    }
    pins
}

fn attach(lock: &Lock, draft: &Timeline, prior: Option<&Value>) -> Result<(), Error> {
    check_media(lock, draft)?;
    let previous = prior_take_pins(prior);
    let check_pin = |take_id: Option<&str>, sha256: &str, what: &str| -> Result<(), Error> {
        let Some(id) = take_id else { return Ok(()) };
        if previous.contains(&(id.to_owned(), sha256.to_owned())) {
            return Ok(());
        }
        let matches_live = lock
            .assets
            .values()
            .flat_map(|asset| &asset.versions)
            .any(|take| take.id == id && take.main().map(String::as_str) == Some(sha256));
        if !matches_live {
            return Err(bad(format!(
                "The selected take and {what} file no longer match."
            )));
        }
        Ok(())
    };
    for es in &draft.edit_sources {
        check_pin(es.take_id.as_deref(), &es.sha256, "source")?;
    }
    for a in &draft.audio_tracks {
        check_pin(a.take_id.as_deref(), &a.sha256, "audio")?;
    }
    for s in &draft.shots {
        for r in &s.refs {
            if let ShotRef::Digest { sha256, take_id, .. } = r {
                check_pin(take_id.as_deref(), sha256, "reference")?;
            }
        }
    }
    Ok(())
}

pub(super) fn check(
    folder: &Folder,
    kind: Option<&str>,
    value: &Value,
    prior: Option<&Value>,
) -> Result<(), Error> {
    if let Some(draft) = parse(value)? {
        if kind != Some("video") {
            return Err(bad("Only a video node can hold a generation timeline."));
        }
        folder.reading_lock(|lock| attach(lock, &draft, prior))??;
    }
    Ok(())
}

/// Legacy v1 divided long-shot bridge for `Asking::of` and `runs::goes` (deleted when `divide.rs`
/// retires in Phase 2 `cl-1846`). Non-divided & v2 timelines are handled by the DAG executor.
pub(super) fn shoot(api: &crate::api::Api, held: &mut super::written::Boxed) -> Result<(), Error> {
    let Some(raw) = held.get(VIDEO_TIMELINE).filter(|v| is_legacy_v1_divided_single_shot(v)) else {
        return Ok(());
    };
    let Some(fps_num) = raw["fps"]["num"].as_u64().filter(|&n| n > 0) else { return Ok(()) };
    let Some(fps_den) = raw["fps"]["den"].as_u64().filter(|&d| d > 0) else { return Ok(()) };
    let Some(span) = raw["generate"].as_array().and_then(|g| g.first()) else { return Ok(()) };
    let (Some(start), Some(end), Some(prompt)) = (
        span["start"].as_u64(),
        span["end"].as_u64(),
        span["prompt"].as_str(),
    ) else {
        return Ok(());
    };
    let length = |tool: &str| {
        let (_, _, function, interface) = super::vlm_routes::resolve_tool_interface(api, tool)?;
        interface
            .callables
            .into_iter()
            .find(|callable| callable.name == function)?
            .goes_on
            .map(|goes| goes.length)
    };
    let Some(length) = held.get("tool").and_then(Value::as_str).and_then(length) else {
        return Ok(());
    };
    let seconds = (end.saturating_sub(start) as f64) * (fps_den as f64) / (fps_num as f64);
    held.set("prompt", json!(prompt));
    held.set(&length, json!(seconds));
    Ok(())
}

/// What happens in each segment of a legacy v1 divided long shot. Retired in Phase 2 (`cl-1846`).
pub(super) fn divided(timeline: &Value, ends: &[u32]) -> Option<api::calcifer::goes::Divided> {
    use api::calcifer::goes::{Divided, Same, Segment};
    if !is_legacy_v1_divided_single_shot(timeline) {
        return None;
    }
    let span = timeline.get("generate")?.as_array()?.first()?;
    let span_start = u32::try_from(span.get("start")?.as_u64()?).ok()?;
    let segments_val = span.get("segments")?;
    let segments_raw: Vec<strassen_media::timeline::Segment> =
        serde_json::from_value(segments_val.clone()).ok()?;
    if !segments_raw
        .iter()
        .map(|s| s.end.saturating_sub(span_start))
        .eq(ends.iter().copied())
    {
        return None;
    }
    let same: strassen_media::timeline::Same = span
        .get("same")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();
    let strassen_media::timeline::Same {
        look,
        people,
        place,
        light,
        camera,
        sound,
        music,
    } = same;
    let segments = segments_raw
        .into_iter()
        .map(|part| Segment {
            happens: part.prompt,
            ends: part.ends,
        })
        .collect();
    Some(Divided {
        same: Same { look, people, place, light, camera, sound, music },
        segments,
        warnings: vec![],
    })
}

/// Validate and freeze multi-shot / single-shot timeline render requests into the render snapshot
/// (`written`), replacing the deleted v1 single-shot gate `snapshot()` / `one()` / `shot()`.
pub(super) fn prepare_snapshot(
    written: &mut Written,
    lock: &Lock,
    asked: &Runs,
    target_shot: Option<&str>,
) -> Result<(), Error> {
    if let Some(shot_id) = target_shot {
        let [name] = asked.names.as_slice() else {
            return Err(bad("Choose one video node when regenerating a specific timeline shot."));
        };
        if asked.n != 1
            || asked.pickup.is_some()
            || asked.seeds.len() > 1
            || asked.character_look.is_some()
            || asked.question.is_some()
            || !asked.returned.is_empty()
        {
            return Err(bad(
                "Regenerate a timeline shot without -n > 1, a pickup, Character look, or chat.",
            ));
        }
        let held = written.get_mut(name)?;
        let value = held
            .get(VIDEO_TIMELINE)
            .filter(|v| !v.is_null())
            .ok_or_else(|| bad("Save a video timeline first."))?
            .clone();
        let draft = parse(&value)?.ok_or_else(|| bad("Choose a saved video timeline."))?;
        check_media(lock, &draft)?;
        let goes = h3_goes();
        let assembly = draft.compile_assembly(&goes).map_err(bad)?;
        let resolved = resolve_target_shot(&draft, shot_id)
            .ok_or_else(|| bad(format!("Timeline has no shot `{shot_id}`.")))?;
        if assembly.edit_plates.contains_key(&resolved.id)
            && !(1..=strassen_media::timeline::MAX_SHOT_FRAMES_H3).contains(&resolved.frames)
        {
            return Err(bad("Edit shot duration must be between 1 and 362 frames."));
        }
        ensure_h3_tool_on_snapshot(held, &assembly);
        return Ok(());
    }

    for name in &asked.names {
        let Ok(held) = written.get_mut(name) else { continue };
        let Some(value) = held.get(VIDEO_TIMELINE).filter(|v| !v.is_null()).cloned() else {
            continue;
        };
        if is_legacy_v1_divided_single_shot(&value) {
            continue;
        }
        let draft = parse(&value)?.ok_or_else(|| bad("Invalid video timeline."))?;
        if draft.shots.is_empty() && draft.edit_sources.is_empty() {
            continue;
        }
        check_media(lock, &draft)?;
        let goes = h3_goes();
        let assembly = draft.compile_assembly(&goes).map_err(bad)?;
        ensure_h3_tool_on_snapshot(held, &assembly);
    }
    Ok(())
}

/// Ensure a video node with a `video_timeline` has a concrete MiniMax-H3 tool in the frozen render
/// snapshot so placement/quotes/rental admission reserve H3 cleanly (never mutating the saved doc).
fn ensure_h3_tool_on_snapshot(held: &mut super::written::Boxed, assembly: &AssemblyPlan) {
    let existing = held.get("tool").and_then(Value::as_str).unwrap_or("");
    let plain = existing
        .trim()
        .split('@')
        .next()
        .unwrap_or(existing)
        .trim()
        .trim_start_matches("_/");
    let all_edit = !assembly.required_shots.is_empty()
        && assembly
            .required_shots
            .iter()
            .all(|id| assembly.edit_plates.contains_key(id));
    let desired = if all_edit {
        "_/minimax-h3/edit"
    } else {
        "_/minimax-h3/generate"
    };
    if !matches!(plain, "minimax-h3/generate" | "minimax-h3/edit") {
        held.set("tool", json!(desired));
    }
}

/// Content-addressed per-shot `effective_digest` + freshness evaluation in topological wave order
/// (`cl-1845` §3.3).
pub(super) struct DigestState {
    pub digests: BTreeMap<String, String>,
    pub fresh: BTreeSet<String>,
}

/// Compute `effective_digest(S)` for every shot in `schedule.order` and determine which shots are
/// fresh (cached) vs. stale (need GPU execution).
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_effective_digests(
    timeline: &Timeline,
    schedule: &Schedule,
    assembly: &AssemblyPlan,
    doc: &Doc,
    lock: &Lock,
    stand: &[format::Standing],
    node_fields: &Map<String, Value>,
    forced: &BTreeSet<String>,
) -> DigestState {
    let mut digests: BTreeMap<String, String> = BTreeMap::new();
    let mut fresh: BTreeSet<String> = BTreeSet::new();

    let node_quality = node_fields.get("quality").and_then(Value::as_str);
    let node_turbo = node_fields.get("turbo").and_then(Value::as_bool);
    let node_steps = node_fields.get("steps").and_then(Value::as_u64);
    let node_aspect = node_fields.get("aspect_ratio").and_then(Value::as_str);
    let node_hear = node_fields.get("hear_source_audio").and_then(Value::as_bool);
    let node_gen_audio = node_fields.get("generate_audio").and_then(Value::as_bool);

    let upstream_key = |shot_id: &str, digests: &BTreeMap<String, String>, fresh: &BTreeSet<String>| -> Value {
        if let Some(up) = timeline.shot(shot_id) {
            if fresh.contains(&up.id)
                && let Some(take) = &up.take
            {
                return json!({
                    "video": take.video_sha256,
                    "latents": take.latents_sha256,
                    "offset": take.content_offset_frames,
                });
            }
            if let Some(d) = digests.get(&up.id) {
                return json!(format!("pending:{d}"));
            }
        }
        Value::Null
    };

    let canvas_mention_key = |inner: &str| -> Value {
        let Some(parsed) = super::graph::mention(inner) else {
            return json!(inner);
        };
        let Some(j) = doc.find(parsed.name) else {
            return json!(inner);
        };
        let files = match parsed.version {
            Some(v) => doc.version_files(j, v, lock),
            None => stand[j].files.clone().or_else(|| {
                lock.asset(&doc.assets[j].name)
                    .and_then(folder::Asset::latest_succeeded)
                    .map(|v| v.files.clone())
            }),
        };
        let main = files.as_ref().and_then(folder::main_of).cloned();
        json!({
            "node": doc.assets[j].name,
            "file": main,
            "span": parsed.span.map(|s| format!("{s:?}")),
            "part": parsed.part,
        })
    };

    let fps_f = timeline.fps.as_f64();
    let goes = h3_goes();

    for shot_id in &schedule.order {
        let Some(shot) = timeline.shot(shot_id) else { continue };
        let is_edit = assembly.edit_plates.contains_key(&shot.id);
        let entrypoint = if is_edit {
            "minimax-h3/edit"
        } else {
            "minimax-h3/generate"
        };
        let frame_plan = assembly
            .shot_plans
            .get(&shot.id)
            .copied()
            .or_else(|| ShotFramePlan::for_shot(shot, &goes, is_edit).ok());
        let resolved_prompt = doc.expand_text_mentions(&shot.prompt, &[]);

        // Resolved edit plate
        let edit_plate = assembly.edit_plates.get(&shot.id).map(|p| {
            json!({
                "sha256": p.sha256,
                "source_in": p.source_start,
                "source_out": p.source_end,
            })
        });

        // Overlapping `feed_to_model` audio track slices
        let audio_slices = shot_audio_slices_descriptor(timeline, shot);

        // Continue-from upstream binding
        let continue_from = shot.continue_from.as_ref().map(|cf| {
            let out_frame = cf.out_frame.or_else(|| timeline.shot(&cf.shot_id).map(|s| s.frames));
            json!({
                "shot_id": cf.shot_id,
                "carried_frames": cf.carried_frames,
                "out_frame": out_frame,
                "upstream_key": upstream_key(&cf.shot_id, &digests, &fresh),
            })
        });

        // Reference Tray keys (plus any inline mentions in prompt!)
        let mut ref_keys = Vec::new();
        for r in &shot.refs {
            match r {
                ShotRef::Mention { mention, role, voice_owner, .. } => {
                    let key = unwrap_single_mention(mention)
                        .map(|inner| {
                            if let Some(p) = parse_inline_frame_mention(inner)
                                && let Some(up) = timeline.shot(p.name)
                                && (p.selector.is_some()
                                    || (p.auto_time && p.cutout_subject.is_some()))
                            {
                                json!({
                                    "shot_frame": up.id,
                                    "selector": p.selector.map_or_else(|| "auto".to_owned(), |s| s.selector_text()),
                                    "cutout_subject": p.cutout_subject,
                                    "upstream_key": upstream_key(&up.id, &digests, &fresh),
                                })
                            } else {
                                canvas_mention_key(inner)
                            }
                        })
                        .unwrap_or_else(|| json!(mention));
                    ref_keys.push(json!({ "mention": key, "role": role, "voice_owner": voice_owner }));
                }
                ShotRef::ShotFrame { shot_id: target_id, selector, subject, .. } => {
                    ref_keys.push(json!({
                        "shot_frame": target_id,
                        "selector": selector.selector_text(),
                        "subject": subject,
                        "upstream_key": upstream_key(target_id, &digests, &fresh),
                    }));
                }
                ShotRef::ShotAnchor(anchor) => {
                    ref_keys.push(json!({
                        "shot_anchor": anchor.key,
                        "from_shot": anchor.from_shot,
                        "take_id": anchor.take_id,
                        "at": anchor.at,
                        "mode": anchor.mode,
                        "role": anchor.role,
                        "description": anchor.description,
                        "upstream_key": upstream_key(&anchor.from_shot, &digests, &fresh),
                    }));
                }
                ShotRef::Digest { sha256, media, .. } => {
                    ref_keys.push(json!({ "digest": sha256, "media": media }));
                }
            }
        }
        // Inline prompt mentions (canvas assets, `<segJ:t>` shot frames, and `<segJ:t#cutout:...>` / `<segJ:auto#cutout:...>`)
        let mut inline_keys = Vec::new();
        for inner in extract_bracketed_mentions(&resolved_prompt) {
            if let Some(p) = parse_inline_frame_mention(inner)
                && let Some(up) = timeline.shot(p.name)
                && (p.selector.is_some() || (p.auto_time && p.cutout_subject.is_some()))
            {
                inline_keys.push(json!({
                    "shot_frame": up.id,
                    "selector": p.selector.map_or_else(|| "auto".to_owned(), |s| s.selector_text()),
                    "cutout_subject": p.cutout_subject,
                    "upstream_key": upstream_key(&up.id, &digests, &fresh),
                }));
            } else {
                inline_keys.push(canvas_mention_key(inner));
            }
        }

        // Sorted keyframes
        let mut kf_keys: Vec<(u32, Value)> = shot
            .keyframes
            .iter()
            .map(|kf| {
                let frame = (kf.at_s * fps_f).round() as u32;
                let image_key = if is_valid_sha256(&kf.image) {
                    json!(kf.image)
                } else if let Some(inner) = unwrap_single_mention(&kf.image) {
                    if let Some(p) = parse_inline_frame_mention(inner)
                        && let Some(up) = timeline.shot(p.name)
                        && let Some(sel) = p.selector
                    {
                        json!({
                            "shot_frame": up.id,
                            "selector": sel.selector_text(),
                            "upstream_key": upstream_key(&up.id, &digests, &fresh),
                        })
                    } else {
                        canvas_mention_key(inner)
                    }
                } else {
                    json!(kf.image)
                };
                (frame, json!({ "frame": frame, "image_key": image_key }))
            })
            .collect();
        kf_keys.sort_by_key(|(f, _)| *f);
        let keyframes: Vec<Value> = kf_keys.into_iter().map(|(_, v)| v).collect();

        let eff_turbo = shot.turbo.or(node_turbo);
        let eff_steps = if eff_turbo == Some(true) { None } else { node_steps };
        let canonical = json!({
            "schema": "cozy.timeline_shot_digest/v2",
            "entrypoint": entrypoint,
            "frames": shot.frames,
            "model_frames": frame_plan.map(|p| p.total_model_frames),
            "new_model_frames": frame_plan.map(|p| p.new_model_frames),
            "prompt": resolved_prompt,
            "quality": shot.quality.as_deref().or(node_quality),
            "turbo": eff_turbo,
            "steps": eff_steps,
            "aspect_ratio": node_aspect,
            "seed": shot.seed,
            "hear_source_audio": shot.hear_source_audio.or(node_hear),
            "generate_audio": shot.generate_audio.or(node_gen_audio),
            "edit_mode": shot.edit_mode,
            "edit_plate": edit_plate,
            "audio_slices": audio_slices,
            "continue_from": continue_from,
            "refs": ref_keys,
            "inline_mentions": inline_keys,
            "keyframes": keyframes,
        });
        let digest = format!("sha256:{}", format::digest(&canonical));

        let is_fresh = !forced.contains(&shot.id)
            && shot.take.as_ref().is_some_and(|take| {
                take.input_digest == digest
                    && lock.files.contains_key(&take.video_sha256)
                    && take
                        .latents_sha256
                        .as_ref()
                        .is_none_or(|l| lock.files.contains_key(l))
            });
        if is_fresh {
            fresh.insert(shot.id.clone());
        }
        digests.insert(shot.id.clone(), digest);
    }

    DigestState { digests, fresh }
}

/// Deterministic descriptor of overlapping `feed_to_model` audio track slices for a shot.
fn shot_audio_slices_descriptor(timeline: &Timeline, shot: &Shot) -> Vec<Value> {
    let Some((origin_frames, _)) = shot_audio_origin(timeline, shot) else {
        return Vec::new();
    };
    let fps_f = timeline.fps.as_f64();
    let shot_start_s = f64::from(origin_frames) / fps_f;
    let shot_end_s = f64::from(origin_frames + shot.frames) / fps_f;
    let mut out = Vec::new();
    for clip in timeline.audio_tracks.iter().filter(|a| a.feed_to_model) {
        let clip_start_s = f64::from(clip.at) / fps_f;
        let clip_end_s = clip_start_s + (clip.end_s - clip.start_s);
        let ov_start = shot_start_s.max(clip_start_s);
        let ov_end = shot_end_s.min(clip_end_s);
        if ov_end <= ov_start + 1e-6 {
            continue;
        }
        let src_start_ms = ((clip.start_s + (ov_start - clip_start_s)) * 1000.0).round() as u64;
        let src_end_ms = ((clip.start_s + (ov_end - clip_start_s)) * 1000.0).round() as u64;
        let began_ms = ((ov_start - shot_start_s) * 1000.0).round() as u64;
        out.push(json!({
            "lane": clip.lane,
            "sha256": clip.sha256,
            "start_ms": src_start_ms,
            "end_ms": src_end_ms,
            "began_ms": began_ms,
        }));
    }
    out
}

/// Resolve the timeline origin frame of `shot` for model-hearing audio slicing, plus a flag
/// indicating whether non-contiguous placements disagree on offset (`cl-1845` §4.2).
pub(super) fn shot_audio_origin(timeline: &Timeline, shot: &Shot) -> Option<(u32, bool)> {
    let key = name_key(&shot.id);
    let mut placements: Vec<_> = timeline
        .clips
        .iter()
        .filter(|c| name_key(&c.shot_id) == key)
        .collect();
    if placements.is_empty() {
        return None;
    }
    // Prefer earliest V1 clip, else earliest clip overall.
    placements.sort_by_key(|c| (c.track != VideoTrack::V1, c.at));
    let first = placements[0];
    let origin = first.at.saturating_sub(first.start);
    let inconsistent = placements
        .iter()
        .any(|c| c.at.saturating_sub(c.start) != origin);
    Some((origin, inconsistent))
}

/// Use the project's existing scope so private footage never escapes to system scratch space (J8).
pub(super) fn scratch(folder: &Folder) -> Result<tempfile::TempDir, Error> {
    let scope = crate::private_io::of_path(&folder.dir)?;
    let root = crate::private_io::cache(scope.as_ref(), std::env::temp_dir(), "timeline")?;
    tempfile::Builder::new()
        .prefix("video-")
        .tempdir_in(root)
        .map_err(bad)
}

/// Extract exact frame `frame_idx` from `video_path` into `private_io::cache(..., "timeline-frames")`
/// (J8 encrypted-vault safe, zero stray canvas PNG boxes; `cl-1845` §2.4).
pub(super) fn extract_frame_ref(
    folder: &Folder,
    home: &platform::paths::Home,
    video_path: &Path,
    video_sha256: &str,
    frame_idx: usize,
) -> Result<(String, PathBuf), Error> {
    let scope = crate::private_io::of_path(&folder.dir)?;
    let cache_dir = crate::private_io::cache(
        scope.as_ref(),
        home.cache_dir().join("clips"),
        "timeline-frames",
    )?;
    let sha_hex = video_sha256.strip_prefix("sha256:").unwrap_or(video_sha256);
    let prefix: String = sha_hex.chars().take(16).collect();
    let cached = cache_dir.join(format!("{prefix}-f{frame_idx}.png"));
    if cached.is_file() {
        let digest = folder::hash(&cached)?;
        return Ok((digest, cached));
    }
    std::fs::create_dir_all(&cache_dir).map_err(bad)?;
    let png_bytes = extract_single_frame_png(video_path, frame_idx).map_err(bad)?;
    let mut temp = tempfile::NamedTempFile::new_in(&cache_dir).map_err(bad)?;
    std::io::Write::write_all(&mut temp, &png_bytes).map_err(bad)?;
    match temp.persist_noclobber(&cached) {
        Ok(_) => {}
        Err(err) if err.error.kind() == std::io::ErrorKind::AlreadyExists && cached.is_file() => {}
        Err(err) => return Err(bad(err.error)),
    }
    let digest = folder::hash(&cached)?;
    Ok((digest, cached))
}

/// Slice `[start_s, end_s)` from an `AudioTrackClip` into `private_io::cache(..., "timeline-audio")`
/// for H3 `hear_source_audio` conditioning (`cl-1845` §4.2), padding leading silence when the clip
/// begins after `shot_start_s` so the WAV always starts at this shot's `t = 0`.
pub(super) struct SlicedAudio {
    pub digest: String,
    pub path: PathBuf,
}

pub(super) fn materialize_shot_audio_slice(
    folder: &Folder,
    home: &platform::paths::Home,
    timeline: &Timeline,
    shot: &Shot,
    lock: &Lock,
) -> Result<(Option<SlicedAudio>, Vec<String>), Error> {
    let mut warnings = Vec::new();
    let Some((origin_frames, inconsistent)) = shot_audio_origin(timeline, shot) else {
        return Ok((None, warnings));
    };
    let fps_f = timeline.fps.as_f64();
    let shot_start_s = f64::from(origin_frames) / fps_f;
    let shot_end_s = f64::from(origin_frames + shot.frames) / fps_f;

    let overlapping = timeline
        .audio_tracks
        .iter()
        .filter(|a| a.feed_to_model)
        .find_map(|clip| {
            let clip_start_s = f64::from(clip.at) / fps_f;
            let clip_end_s = clip_start_s + (clip.end_s - clip.start_s);
            let ov_start = shot_start_s.max(clip_start_s);
            let ov_end = shot_end_s.min(clip_end_s);
            (ov_end > ov_start + 1e-6).then_some((clip, clip_start_s, ov_start, ov_end))
        });

    let Some((clip, clip_start_s, ov_start, ov_end)) = overlapping else {
        return Ok((None, warnings));
    };

    if inconsistent {
        warnings.push(format!(
            "Shot `{}` is placed at non-contiguous timeline offsets; audio conditioning uses its earliest placement ({:.2}s).",
            shot.id, shot_start_s
        ));
    }

    let file = lock
        .files
        .get(&clip.sha256)
        .and_then(|f| folder.file_exists(&f.path).then(|| folder.path(&f.path)).flatten())
        .ok_or_else(|| bad(format!("Audio track `{}` is not available locally.", clip.id)))?;

    let src_start_s = clip.start_s + (ov_start - clip_start_s);
    let src_end_s = clip.start_s + (ov_end - clip_start_s);
    let lead_silence_s = (ov_start - shot_start_s).max(0.0);

    let scope = crate::private_io::of_path(&folder.dir)?;
    let cache_dir = crate::private_io::cache(
        scope.as_ref(),
        home.cache_dir().join("clips"),
        "timeline-audio",
    )?;
    std::fs::create_dir_all(&cache_dir).map_err(bad)?;
    let sha_hex = clip.sha256.strip_prefix("sha256:").unwrap_or(&clip.sha256);
    let prefix: String = sha_hex.chars().take(16).collect();
    let start_ms = (src_start_s * 1000.0).round() as u64;
    let end_ms = (src_end_s * 1000.0).round() as u64;
    let lead_ms = (lead_silence_s * 1000.0).round() as u64;
    let cached = cache_dir.join(format!("{prefix}-{start_ms}-{end_ms}-lead{lead_ms}.wav"));
    if !cached.is_file() {
        materialize_audio_slice(&file, src_start_s, src_end_s, lead_silence_s, &cached)
            .map_err(bad)?;
    }
    let digest = folder::hash(&cached)?;
    Ok((
        Some(SlicedAudio {
            digest,
            path: cached,
        }),
        warnings,
    ))
}

/// Temporary lossless edit plate kept alive through upload, owned inside `private_io::cache`.
pub(super) struct Plate {
    pub file: PathBuf,
    pub digest: String,
    pub warnings: Vec<String>,
    _dir: tempfile::TempDir,
}

/// Resolve all local `edit_sources` and `audio_tracks` paths from `folder` and build `Prepared`.
pub(super) fn prepare_assembly(
    folder: &Folder,
    assembly: &AssemblyPlan,
) -> Result<Prepared, Error> {
    let lock = folder.lock()?;
    let mut edit_source_paths = BTreeMap::new();
    for es in &assembly.edit_sources {
        let path = lock
            .files
            .get(&es.sha256)
            .filter(|f| folder.file_exists(&f.path))
            .and_then(|f| folder.path(&f.path))
            .ok_or_else(|| bad(format!("Edit source `{}` is not available locally.", es.id)))?;
        let digest = folder::hash_regular(&path)
            .map_err(|_| bad(format!("Edit source `{}` is not available locally.", es.id)))?;
        if digest != es.sha256 {
            return Err(bad("Source bytes changed. Select the intended take again."));
        }
        edit_source_paths.insert(es.id.clone(), path);
    }
    let mut audio_clip_paths = BTreeMap::new();
    for lane in &assembly.audio_lanes {
        for clip in &lane.clips {
            let path = lock
                .files
                .get(&clip.sha256)
                .filter(|f| folder.file_exists(&f.path))
                .and_then(|f| folder.path(&f.path))
                .ok_or_else(|| {
                    bad(format!(
                        "Audio track clip `{}` is not available locally.",
                        clip.audio_clip_id
                    ))
                })?;
            audio_clip_paths.insert(clip.audio_clip_id.clone(), path);
        }
    }
    assembly
        .prepare(&edit_source_paths, &audio_clip_paths)
        .map_err(bad)
}

/// Materialize the exact lossless `[source_start, source_end)` plate MP4 for Edit shot `shot_id`.
pub(super) fn materialize_edit_plate(
    folder: &Folder,
    prepared: &Prepared,
    shot_id: &str,
) -> Result<Plate, Error> {
    let dir = scratch(folder)?;
    let file = dir.path().join("plate.mp4");
    prepared.materialize_edit_plate(shot_id, &file).map_err(bad)?;
    Ok(Plate {
        digest: folder::hash(&file)?,
        file,
        warnings: prepared.warnings.clone(),
        _dir: dir,
    })
}

/// Assemble all rendered shots + edit sources + audio tracks into the final composite take MP4
/// and persist it into `folder` (`folder.keep(&movie)`).
pub(super) fn assemble_timeline(
    folder: &Folder,
    prepared: &Prepared,
    shots: &BTreeMap<String, ShotMedia>,
) -> Result<String, Error> {
    let dir = scratch(folder)?;
    let movie = dir.path().join("movie.mp4");
    prepared.assemble(shots, &movie).map_err(bad)?;
    folder.keep(&movie)
}

/// Decide latent fast-path vs. video fallback handoff for a `continue_from` shot (`cl-1845` §4.1).
pub(super) struct PickupHandoff {
    pub wire_pickup: Value,
    /// `0` for unjoined latent fast-path; `prev.content_offset_frames + out` for joined video pickup.
    pub expected_content_offset: u32,
}

pub(super) fn resolve_pickup_handoff(
    prev_shot: &Shot,
    prev_take: &ShotTake,
    cf: &ContinueFrom,
    shot: &Shot,
    allow_latents: bool,
) -> Result<PickupHandoff, Error> {
    let out = cf.out_frame.unwrap_or(prev_shot.frames);
    let audio_compatible = prev_shot.generate_audio.unwrap_or(true) == shot.generate_audio.unwrap_or(true)
        && prev_shot.hear_source_audio.unwrap_or(false) == shot.hear_source_audio.unwrap_or(false);
    let can_use_latents = allow_latents
        && out == prev_take.model_frames
        && prev_take.latents_sha256.is_some()
        && prev_take.latents_carry_frames == cf.carried_frames
        && audio_compatible;

    if can_use_latents && let Some(latents) = &prev_take.latents_sha256 {
        return Ok(PickupHandoff {
            wire_pickup: json!({
                "take": { "latents": latents },
                "out_frame": out,
            }),
            expected_content_offset: 0,
        });
    }
    let video_out = prev_take.content_offset_frames + out;
    Ok(PickupHandoff {
        wire_pickup: json!({
            "take": { "file": prev_take.video_sha256 },
            "out_frame": video_out,
        }),
        expected_content_offset: video_out,
    })
}

/// Build the per-shot H3 `edit` or `generate` tool input fields, extracting all `<segJ:t>` frames
/// strictly inside `private_io::cache` (zero stray canvas PNGs) and honoring FL2VA fast-path (`cl-1845` §4.1).
pub(super) struct PreparedShotInputs {
    pub tool: &'static str,
    pub fields: Map<String, Value>,
    pub inline: Vec<super::binder::Inline>,
    pub extra_clips: Vec<(String, PathBuf)>,
    pub extra_prompt_refs: Vec<Value>,
    /// `name_key(canvas_mention_name) -> voice_owner` to apply onto bound audio `prompt.references`.
    pub mention_voice_owners: BTreeMap<String, String>,
    pub keyframes_payload: Option<Vec<Value>>,
    pub first_frame: Option<String>,
    pub last_frame: Option<String>,
    pub pickup_handoff: Option<PickupHandoff>,
    pub warnings: Vec<String>,
    pub _plate: Option<Plate>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_shot_inputs(
    folder: &Folder,
    home: &platform::paths::Home,
    timeline: &Timeline,
    assembly: &AssemblyPlan,
    prepared_assembly: Option<&Prepared>,
    shot: &Shot,
    frame_plan: ShotFramePlan,
    node_fields: &Map<String, Value>,
    doc: &Doc,
    lock: &Lock,
    stand: &[format::Standing],
    explicit_seed: Option<u64>,
    allow_pickup_latents: bool,
    resolved_anchors: &BTreeMap<String, (String, PathBuf)>,
) -> Result<PreparedShotInputs, Error> {
    let is_edit = assembly.edit_plates.contains_key(&shot.id);
    if is_edit && !shot.keyframes.is_empty() {
        return Err(bad(format!(
            "Edit shot `{}` cannot set `keyframes`; `minimax-h3/edit` follows the source plate directly.",
            shot.id
        )));
    }
    let mut fields = Map::new();
    let mut inline = Vec::new();
    let mut extra_clips: Vec<(String, PathBuf)> = Vec::new();
    let mut extra_prompt_refs: Vec<Value> = Vec::new();
    let mut mention_voice_owners: BTreeMap<String, String> = BTreeMap::new();
    let mut warnings = Vec::new();

    // Unique non-colliding inline ref name allocator.
    let mut next_inline_idx = 0usize;
    let mut alloc_inline_name = |prefix: &str| -> String {
        loop {
            let cand = format!("{prefix}_{next_inline_idx}");
            next_inline_idx += 1;
            if doc.find(&cand).is_none() && timeline.shot(&cand).is_none() {
                return cand;
            }
        }
    };

    // Helper: extract a single frame from an upstream shot in `timeline`.
    let extract_upstream_frame = |target_shot_id: &str,
                                  selector: FrameSelector,
                                  extra_clips: &mut Vec<(String, PathBuf)>|
     -> Result<String, Error> {
        let up = timeline
            .shot(target_shot_id)
            .ok_or_else(|| bad(format!("Unknown upstream shot `{target_shot_id}`.")))?;
        let take = up.take.as_ref().ok_or_else(|| {
            bad(format!(
                "Upstream shot `{}` has not rendered yet.",
                up.id
            ))
        })?;
        let local_frame = selector
            .resolve_editorial_frame(up.frames, timeline.fps)
            .map_err(bad)?;
        let file_frame = (take.content_offset_frames + local_frame) as usize;
        let video_path = lock
            .files
            .get(&take.video_sha256)
            .filter(|f| folder.file_exists(&f.path))
            .and_then(|f| folder.path(&f.path))
            .ok_or_else(|| {
                bad(format!(
                    "Upstream shot `{}` rendered video is not available locally.",
                    up.id
                ))
            })?;
        let (png_sha, png_path) =
            extract_frame_ref(folder, home, &video_path, &take.video_sha256, file_frame)?;
        extra_clips.push((png_sha.clone(), png_path));
        Ok(png_sha)
    };

    // 1. Rewrite inline `<segJ:t>`, `<segJ:t#cutout:...>`, and `<segJ:auto#cutout:...>` mentions
    //    inside `shot.prompt` to unique `binder::Inline` image keys.
    let mut rewritten_prompt = String::with_capacity(shot.prompt.len());
    let mut rest = shot.prompt.as_str();
    let mut inline_seen: BTreeMap<(String, String, Option<String>), String> = BTreeMap::new();
    while let Some(open) = rest.find('<') {
        let after = &rest[open + 1..];
        let inner = after
            .find(['<', '>', '\n'])
            .filter(|&end| end > 0 && after.as_bytes()[end] == b'>')
            .map(|end| &after[..end]);
        if let Some(inner) = inner
            && let Some(parsed) = parse_inline_frame_mention(inner)
            && let Some(up) = timeline.shot(parsed.name)
            && (parsed.selector.is_some() || (parsed.auto_time && parsed.cutout_subject.is_some()))
        {
            let sel_text = parsed
                .selector
                .map_or_else(|| "auto".to_owned(), |s| s.selector_text());
            let subj_norm = parsed
                .cutout_subject
                .map(|s| s.trim().to_ascii_lowercase());
            let cache_key = (up.id.clone(), sel_text, subj_norm);
            let inline_name = if let Some(existing) = inline_seen.get(&cache_key) {
                existing.clone()
            } else if let Some(subject) = parsed.cutout_subject {
                let lookup_key = inline_cutout_lookup_key(&up.id, parsed.selector, subject);
                let (cutout_sha, cutout_path) =
                    resolved_anchors.get(&lookup_key).cloned().ok_or_else(|| {
                        bad(format!(
                            "Inline cutout mention `<{inner}>` on shot `{}` has not been materialized yet.",
                            shot.id
                        ))
                    })?;
                extra_clips.push((cutout_sha.clone(), cutout_path));
                let name = alloc_inline_name("tlcutout");
                inline.push(super::binder::Inline {
                    name: name.clone(),
                    kind: "image".into(),
                    file: cutout_sha,
                    description: subject.to_owned(),
                    asset_type: Some("character".into()),
                    role: Some("returns".into()),
                });
                inline_seen.insert(cache_key, name.clone());
                name
            } else {
                let sel = parsed.selector.expect("checked above");
                let png_sha = extract_upstream_frame(&up.id, sel, &mut extra_clips)?;
                let name = alloc_inline_name("tlframe");
                inline.push(super::binder::Inline {
                    name: name.clone(),
                    kind: "image".into(),
                    file: png_sha,
                    ..Default::default()
                });
                inline_seen.insert(cache_key, name.clone());
                name
            };
            rewritten_prompt.push_str(&rest[..open]);
            rewritten_prompt.push('<');
            rewritten_prompt.push_str(&inline_name);
            rewritten_prompt.push('>');
            rest = &after[inner.len() + 1..];
        } else {
            rewritten_prompt.push_str(&rest[..=open]);
            rest = after;
        }
    }
    rewritten_prompt.push_str(rest);

    // Helper: rewrite `<old_inner>` (matching `target_key` via `name_key`) inside `prompt` to `<alias>`.
    let rewrite_anchor_mention = |prompt: &str, target_key: &str, alias: &str| -> String {
        let mut out = String::with_capacity(prompt.len());
        let mut cur = prompt;
        while let Some(open) = cur.find('<') {
            let after = &cur[open + 1..];
            let inner = after
                .find(['<', '>', '\n'])
                .filter(|&end| end > 0 && after.as_bytes()[end] == b'>')
                .map(|end| &after[..end]);
            if let Some(inner) = inner
                && name_key(inner) == target_key
            {
                out.push_str(&cur[..open]);
                out.push('<');
                out.push_str(alias);
                out.push('>');
                cur = &after[inner.len() + 1..];
            } else {
                out.push_str(&cur[..=open]);
                cur = after;
            }
        }
        out.push_str(cur);
        out
    };

    // 2. Process Reference Tray (`shot.refs`) items.
    for r in &shot.refs {
        match r {
            ShotRef::ShotFrame { shot_id: target_id, selector, .. } => {
                let cache_key = (
                    timeline
                        .shot(target_id)
                        .map_or_else(|| target_id.clone(), |s| s.id.clone()),
                    selector.selector_text(),
                    None,
                );
                if inline_seen.contains_key(&cache_key) {
                    continue;
                }
                let png_sha = extract_upstream_frame(target_id, *selector, &mut extra_clips)?;
                let key = alloc_inline_name("tlref");
                extra_prompt_refs.push(json!({
                    "key": key,
                    "type": "image",
                    "asset_type": "world_state",
                    "role": "reference",
                    "file": png_sha,
                }));
                inline_seen.insert(cache_key, key);
            }
            ShotRef::ShotAnchor(anchor) => {
                let (img_sha, img_path) = if let Some((sha, path)) = resolved_anchors.get(&anchor.key) {
                    (sha.clone(), path.clone())
                } else if matches!(anchor.mode, AnchorMode::Frame) {
                    let resolved = anchors::resolve_frame_anchor(folder, home, timeline, lock, anchor)?;
                    (resolved.sha256, resolved.path)
                } else if let Some(sha) = &anchor.resolved_sha256
                    && let Some(path) = anchors::find_cached_anchor_file(folder, home, sha)
                {
                    (sha.clone(), path)
                } else {
                    return Err(bad(format!(
                        "ShotAnchor `{}` on shot `{}` has not been materialized yet.",
                        anchor.key, shot.id
                    )));
                };
                extra_clips.push((img_sha.clone(), img_path));
                let anchor_nk = name_key(&anchor.key);
                let mentioned_in_prompt = extract_bracketed_mentions(&rewritten_prompt)
                    .iter()
                    .any(|m| name_key(m) == anchor_nk);
                if mentioned_in_prompt {
                    let (asset_type, role, desc) = anchors::h3_anchor_wire_meta(anchor);
                    if !inline.iter().any(|item| name_key(&item.name) == anchor_nk) {
                        let direct_ok = doc.find(&anchor.key).is_none()
                            && super::graph::mention(&anchor.key).is_some_and(|m| {
                                m.version.is_none() && m.part.is_none() && m.span.is_none()
                            });
                        let bind_name = if direct_ok {
                            anchor.key.clone()
                        } else {
                            let alias = alloc_inline_name("tlanchor");
                            rewritten_prompt = rewrite_anchor_mention(&rewritten_prompt, &anchor_nk, &alias);
                            alias
                        };
                        inline.push(super::binder::Inline {
                            name: bind_name,
                            kind: "image".into(),
                            file: img_sha,
                            description: desc,
                            asset_type: Some(asset_type.to_owned()),
                            role: Some(role.to_owned()),
                        });
                    }
                } else {
                    extra_prompt_refs.push(anchors::h3_prompt_reference_json(anchor, &img_sha));
                }
            }
            ShotRef::Mention { mention, voice_owner, .. } => {
                if let Some(inner) = unwrap_single_mention(mention)
                    && let Some(parsed) = parse_inline_frame_mention(inner)
                    && let Some(up) = timeline.shot(parsed.name)
                    && (parsed.selector.is_some()
                        || (parsed.auto_time && parsed.cutout_subject.is_some()))
                {
                    let sel_text = parsed
                        .selector
                        .map_or_else(|| "auto".to_owned(), |s| s.selector_text());
                    let subj_norm = parsed
                        .cutout_subject
                        .map(|s| s.trim().to_ascii_lowercase());
                    let cache_key = (up.id.clone(), sel_text, subj_norm);
                    if let std::collections::btree_map::Entry::Vacant(slot) =
                        inline_seen.entry(cache_key)
                    {
                        if let Some(subject) = parsed.cutout_subject {
                            let lookup_key =
                                inline_cutout_lookup_key(&up.id, parsed.selector, subject);
                            let (cutout_sha, cutout_path) =
                                resolved_anchors.get(&lookup_key).cloned().ok_or_else(|| {
                                    bad(format!(
                                        "Inline cutout mention `<{inner}>` on shot `{}` has not been materialized yet.",
                                        shot.id
                                    ))
                                })?;
                            extra_clips.push((cutout_sha.clone(), cutout_path));
                            let key = alloc_inline_name("tlcutout");
                            inline.push(super::binder::Inline {
                                name: key.clone(),
                                kind: "image".into(),
                                file: cutout_sha,
                                description: subject.to_owned(),
                                asset_type: Some("character".into()),
                                role: Some("returns".into()),
                            });
                            if !rewritten_prompt.is_empty() {
                                rewritten_prompt.push(' ');
                            }
                            rewritten_prompt.push('<');
                            rewritten_prompt.push_str(&key);
                            rewritten_prompt.push('>');
                            slot.insert(key);
                        } else {
                            let sel = parsed.selector.expect("checked above");
                            let png_sha = extract_upstream_frame(&up.id, sel, &mut extra_clips)?;
                            let key = alloc_inline_name("tlref");
                            extra_prompt_refs.push(json!({
                                "key": key,
                                "type": "image",
                                "file": png_sha,
                            }));
                            slot.insert(key);
                        }
                    }
                } else {
                    if let Some(owner) = voice_owner.as_deref().map(str::trim).filter(|s| !s.is_empty())
                        && let Some(inner) = unwrap_single_mention(mention)
                        && let Some(parsed) = super::graph::mention(inner)
                    {
                        let clean_owner = unwrap_single_mention(owner).unwrap_or(owner).trim();
                        if !clean_owner.is_empty() {
                            mention_voice_owners
                                .insert(name_key(parsed.name), clean_owner.to_owned());
                        }
                    }
                    if !rewritten_prompt.contains(mention) {
                        // Canvas node mention in the Reference Tray not already written in prompt text:
                        // keep it referenced cleanly via binder so Character/video-range/single-frame handling applies.
                        if !rewritten_prompt.is_empty() {
                            rewritten_prompt.push(' ');
                        }
                        rewritten_prompt.push_str(mention);
                    }
                }
            }
            ShotRef::Digest { sha256, media, .. } => {
                let kind = match media {
                    RefMediaKind::Image => "image",
                    RefMediaKind::Video => "video",
                    RefMediaKind::Audio => "audio",
                };
                let key = alloc_inline_name("tldigest");
                extra_prompt_refs.push(json!({
                    "key": key,
                    "type": kind,
                    "file": sha256,
                }));
            }
        }
    }

    // 3. Slice overlapping `feed_to_model` AudioTrackClip into H3 `prompt.references` + `hear_source_audio`.
    // Never set `began_s` on the pre-sliced WAV: `materialize_shot_audio_slice` already pads any
    // leading silence so the WAV always starts at this shot's `t = 0`, matching `sound_goes_on_at() == None`.
    let (sliced_audio, audio_warnings) =
        materialize_shot_audio_slice(folder, home, timeline, shot, lock)?;
    warnings.extend(audio_warnings);
    let has_audio_slice = sliced_audio.is_some();
    if let Some(audio) = sliced_audio {
        extra_clips.push((audio.digest.clone(), audio.path));
        extra_prompt_refs.push(json!({
            "key": alloc_inline_name("tlaudio"),
            "type": "audio",
            "file": audio.digest,
        }));
    }

    // 4. Resolve `cr-757` pinned `keyframes[]` (handling sha256, `<segJ:t>`, and canvas `<Video:t>`/`<Image>`).
    let fps_f = timeline.fps.as_f64();
    let mut resolved_kfs: Vec<(u32, f64, String)> = Vec::with_capacity(shot.keyframes.len());
    if !is_edit {
        for kf in &shot.keyframes {
            let frame = (kf.at_s * fps_f).round() as u32;
            let sha = if is_valid_sha256(&kf.image) {
                kf.image.clone()
            } else if let Some(inner) = unwrap_single_mention(&kf.image) {
                if let Some(parsed) = parse_inline_frame_mention(inner)
                    && let Some(sel) = parsed.selector
                    && let Some(up) = timeline.shot(parsed.name)
                {
                    extract_upstream_frame(&up.id, sel, &mut extra_clips)?
                } else {
                    resolve_canvas_keyframe_image(
                        folder,
                        home,
                        doc,
                        lock,
                        stand,
                        inner,
                        &mut extra_clips,
                    )?
                }
            } else {
                return Err(bad(format!("Invalid keyframe image `{}`.", kf.image)));
            };
            resolved_kfs.push((frame, kf.at_s, sha));
        }
    }
    resolved_kfs.sort_by_key(|(f, _, _)| *f);

    // Apply `cl-1845` §4.1 Note 3 FL2VA fast-path when possible.
    let mut first_frame = None;
    let mut last_frame = None;
    let mut keyframes_payload = None;
    if !resolved_kfs.is_empty() {
        let only_ends = resolved_kfs
            .iter()
            .all(|(f, _, _)| *f == 0 || *f == shot.frames.saturating_sub(1));
        let fl2va_eligible = !is_edit
            && shot.continue_from.is_none()
            && shot.refs.is_empty()
            && extra_prompt_refs.is_empty()
            && inline.is_empty()
            && extract_bracketed_mentions(&rewritten_prompt).is_empty()
            && only_ends
            && shot.frames == frame_plan.total_model_frames;
        if fl2va_eligible {
            for (f, _, sha) in resolved_kfs {
                if f == 0 {
                    first_frame = Some(sha);
                } else {
                    last_frame = Some(sha);
                }
            }
        } else {
            keyframes_payload = Some(
                resolved_kfs
                    .into_iter()
                    .map(|(_, at_s, sha)| json!({ "image": sha, "at_s": at_s }))
                    .collect(),
            );
        }
    }

    // 5. Materialize edit plate or resolve pickup handoff.
    let mut plate = None;
    let mut pickup_handoff = None;
    let tool = if is_edit {
        let prepared = prepared_assembly.ok_or_else(|| {
            bad(format!(
                "Edit shot `{}` requires prepared edit sources.",
                shot.id
            ))
        })?;
        let p = materialize_edit_plate(folder, prepared, &shot.id)?;
        fields.insert("plate".into(), json!(p.digest));
        let mode = match shot.edit_mode.unwrap_or(ShotEditMode::VfxEdit) {
            ShotEditMode::CharacterSwap => "character_swap",
            ShotEditMode::HeadSwap => "head_swap",
            ShotEditMode::MotionTransfer => "motion_transfer",
            ShotEditMode::StyleTransfer => "style_transfer",
            ShotEditMode::VfxEdit => "vfx_edit",
        };
        fields.insert("edit".into(), json!(mode));
        warnings.extend(p.warnings.iter().cloned());
        extra_clips.push((p.digest.clone(), p.file.clone()));
        plate = Some(p);
        "_/minimax-h3/edit"
    } else {
        if let Some(dur_s) = frame_plan.wire_duration_s(h3_goes().fps) {
            fields.insert("duration_s".into(), json!(dur_s));
        }
        let carried = if let Some(cf) = &shot.continue_from {
            let prev_shot = timeline
                .shot(&cf.shot_id)
                .ok_or_else(|| bad(format!("Missing upstream shot `{}`.", cf.shot_id)))?;
            let prev_take = prev_shot.take.as_ref().ok_or_else(|| {
                bad(format!(
                    "Upstream shot `{}` has not rendered yet.",
                    prev_shot.id
                ))
            })?;
            pickup_handoff = Some(resolve_pickup_handoff(
                prev_shot,
                prev_take,
                cf,
                shot,
                allow_pickup_latents,
            )?);
            cf.carried_frames
        } else {
            timeline.max_downstream_carried_frames(&shot.id)
        };
        fields.insert("carried_frames".into(), json!(carried));
        "_/minimax-h3/generate"
    };

    fields.insert("prompt".into(), json!(rewritten_prompt));

    // Carry through H3 options (shot overrides node).
    if let Some(q) = shot.quality.as_deref().or_else(|| node_fields.get("quality").and_then(Value::as_str)) {
        fields.insert("quality".into(), json!(q));
    }
    if let Some(t) = shot.turbo.or_else(|| node_fields.get("turbo").and_then(Value::as_bool)) {
        fields.insert("turbo".into(), json!(t));
    }
    if let Some(ar) = node_fields.get("aspect_ratio").and_then(Value::as_str)
        && !is_edit
    {
        fields.insert("aspect_ratio".into(), json!(ar));
    }
    if let Some(hear) = shot
        .hear_source_audio
        .or_else(|| has_audio_slice.then_some(true))
        .or_else(|| node_fields.get("hear_source_audio").and_then(Value::as_bool))
    {
        fields.insert("hear_source_audio".into(), json!(hear));
    }
    if let Some(gen_a) = shot
        .generate_audio
        .or_else(|| node_fields.get("generate_audio").and_then(Value::as_bool))
    {
        fields.insert("generate_audio".into(), json!(gen_a));
    }
    if let Some(seed) = explicit_seed.or(shot.seed) {
        fields.insert("seed".into(), json!(seed));
    }

    Ok(PreparedShotInputs {
        tool,
        fields,
        inline,
        extra_clips,
        extra_prompt_refs,
        mention_voice_owners,
        keyframes_payload,
        first_frame,
        last_frame,
        pickup_handoff,
        warnings,
        _plate: plate,
    })
}

/// Resolve a canvas `<Image>` or `<Video:t>` mention inside `ShotKeyframe.image` into a `sha256`
/// (preferring pinned/approved `stand[j].files` to match `compute_effective_digests`, and extracting
/// video frames on demand into `private_io::cache` with zero stray canvas PNGs).
fn resolve_canvas_keyframe_image(
    folder: &Folder,
    home: &platform::paths::Home,
    doc: &Doc,
    lock: &Lock,
    stand: &[format::Standing],
    inner: &str,
    extra_clips: &mut Vec<(String, PathBuf)>,
) -> Result<String, Error> {
    let parsed = super::graph::mention(inner)
        .ok_or_else(|| bad(format!("Invalid keyframe mention `<{inner}>`.")))?;
    let j = doc
        .find(parsed.name)
        .ok_or_else(|| bad(format!("Keyframe `<{inner}>` names no box in this project.")))?;
    let asset = &doc.assets[j];
    let version = match parsed.version {
        Some(num) => lock.asset(&asset.name).and_then(|a| a.version(num)),
        None => stand[j]
            .version()
            .and_then(|num| lock.asset(&asset.name).and_then(|a| a.version(num)))
            .or_else(|| lock.asset(&asset.name).and_then(folder::Asset::latest_succeeded)),
    };
    let files = match parsed.version {
        Some(num) => doc.live_version_files(j, num, lock),
        None => stand[j].files.clone().or_else(|| {
            lock.asset(&asset.name)
                .and_then(folder::Asset::latest_succeeded)
                .map(|v| v.files.clone())
        }),
    }
    .ok_or_else(|| bad(format!("Keyframe `<{inner}>` has no rendered take yet.")))?;
    let (file_key, sha) = match parsed.part {
        Some(part) => files.get(part).map(|s| (part.to_owned(), s.clone())),
        None => folder::main_of(&files).map(|s| {
            let k = files
                .iter()
                .find(|(_, v)| *v == s)
                .map(|(k, _)| k.clone())
                .unwrap_or_else(|| "video".to_owned());
            (k, s.clone())
        }),
    }
    .ok_or_else(|| bad(format!("Keyframe `<{inner}>` has no media file.")))?;
    let file = lock
        .files
        .get(&sha)
        .ok_or_else(|| bad(format!("Keyframe `<{inner}>` file is missing from lock.")))?;

    match (file.media(), parsed.span) {
        (Some("image"), None) => Ok(sha),
        (Some("video"), Some(span)) if span.is_single_frame() => {
            let frames = if file.frames > 0 {
                file.frames as u32
            } else if file.fps > 0.0 {
                (file.lasts_ms() as f64 / 1000.0 * file.fps).round() as u32
            } else {
                0
            };
            if frames == 0 {
                return Err(bad(format!("Video `<{inner}>` is not measured yet.")));
            }
            let idx = match span {
                super::graph::Span::Frame(n) => n.min(frames - 1),
                super::graph::Span::Second(sec) => {
                    if file.fps <= 0.0 {
                        return Err(bad(format!("Video `<{inner}>` has no measured fps.")));
                    }
                    ((sec * file.fps).round() as u32).min(frames - 1)
                }
                super::graph::Span::LastFrame => frames - 1,
                super::graph::Span::Angle(angle) => {
                    const EVEN: f64 = 1e-9;
                    let orbit = version
                        .and_then(|v| v.metadata.get(&file_key))
                        .and_then(|m| m.get("orbit"))
                        .and_then(Value::as_object)
                        .ok_or_else(|| {
                            bad(format!(
                                "Keyframe `<{inner}>` uses an angle selector, but `{}` is not an orbit video.",
                                asset.name
                            ))
                        })?;
                    let degrees = orbit
                        .get("degrees")
                        .and_then(Value::as_f64)
                        .filter(|d| d.is_finite() && *d > 0.0)
                        .unwrap_or(360.0);
                    let loops = orbit.get("loops").and_then(Value::as_bool) != Some(false);
                    let first = |a: f64| ((a * f64::from(frames) / degrees) + EVEN).floor() as u32;
                    if loops {
                        first(angle.rem_euclid(degrees)) % frames
                    } else {
                        first(angle.clamp(0.0, degrees)).min(frames - 1)
                    }
                }
                _ => return Err(bad(format!("Keyframe `<{inner}>` needs a single frame."))),
            };
            let video_path = folder
                .file_exists(&file.path)
                .then(|| folder.path(&file.path))
                .flatten()
                .ok_or_else(|| {
                    bad(format!(
                        "Video `<{inner}>` is not available locally for frame extraction."
                    ))
                })?;
            let (png_sha, png_path) =
                extract_frame_ref(folder, home, &video_path, &sha, idx as usize)?;
            extra_clips.push((png_sha.clone(), png_path));
            Ok(png_sha)
        }
        (actual, _) => Err(bad(format!(
            "Keyframe `<{inner}>` resolved to {:?}, expected an image or single-frame video selector.",
            actual
        ))),
    }
}

/// Persist updated `ShotTake`s back into a v2 node's `video_timeline` without touching legacy v1 drafts.
pub(super) fn persist_shot_takes(
    folder: &Folder,
    asset_name: &str,
    updated: &BTreeMap<String, ShotTake>,
) -> Result<(), Error> {
    if updated.is_empty() {
        return Ok(());
    }
    folder.edit(|written| {
        let Ok(held) = written.get_mut(asset_name) else {
            return Ok(());
        };
        let Some(raw) = held.get(VIDEO_TIMELINE).cloned() else {
            return Ok(());
        };
        if raw.get("version").and_then(Value::as_u64) != Some(u64::from(TIMELINE_V2)) {
            return Ok(());
        }
        let Ok(mut tl) = Timeline::from_value(&raw) else {
            return Ok(());
        };
        let mut changed = false;
        for (shot_id, take) in updated {
            if let Some(shot) = tl.shot_mut(shot_id) {
                shot.record_take(take.clone());
                changed = true;
            }
        }
        if changed && let Ok(serialized) = serde_json::to_value(&tl) {
            held.set(VIDEO_TIMELINE, serialized);
        }
        Ok(())
    })
}
