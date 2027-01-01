//! Canonical `video_timeline` v2 planning, validation, which film each shot plays, J8-safe frame extraction, edit-plate / audio-slice materialization, and multi-track
//! assembly (`cl-1845`).
//!
//! Plain single-shot timelines without edit sources, audio tracks, cutaways, refs, keyframes, or
//! per-shot overrides route through the ordinary direct render path (preserving RC parity); all
//! multi-shot, edit-source, cutaway, audio, and single-shot-targeted renders execute wave-by-wave
//! via the topological DAG scheduler.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use api::{
    calcifer::project::Runs,
    error::{Error, Kind},
};
use serde_json::{Map, Value, json};
use strassen_media::timeline::{
    AssemblyPlan, ContinueFrom, FrameSelector, Goes, H3_DEFAULT_GOES, Prepared,
    RefMediaKind, Shot, ShotEditMode, ShotFramePlan, ShotKeyframe, ShotMedia, ShotRef, ShotTake, TIMELINE_V1,
    Timeline, TimelineIssue, VideoTrack, extract_bracketed_mentions,
    extract_single_frame_png, is_valid_sha256, materialize_audio_slice, name_key,
    parse_inline_frame_mention, unwrap_single_mention,
};

use super::{
    folder::{self, Along, Folder, Lock, MadeFor, Version},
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

/// Upgrade a stored v1 `video_timeline` into canonical v2 JSON for API responses so Calcifer has
/// ONE single lossless v1 -> v2 upgrade path (`TimelineV1::into_v2`) and the web frontend never
/// needs a second client-side upgrader (`cl-1845`). Already-v2, `null`, and malformed values pass
/// through unchanged so validation / invalid-draft banners remain accurate.
pub(super) fn served(value: &Value) -> Value {
    if value.get("version").and_then(Value::as_u64) != Some(u64::from(TIMELINE_V1)) {
        return value.clone();
    }
    match Timeline::from_value(value) {
        Ok(upgraded) => serde_json::to_value(&upgraded).unwrap_or_else(|_| value.clone()),
        Err(_) => value.clone(),
    }
}

/// An old plan `held` with `splices` made at `path` of it as it's served, or saying `to` there, on what the same save has made of it so far (`now`).
/// None: it's no old plan, or that isn't words of its.
pub(super) fn typed_on_old(held: Option<&Value>, now: Option<&Value>, path: &str, splices: &[super::crdt::Splice], to: Option<&str>) -> Option<Value> {
    let steps = path.strip_prefix(VIDEO_TIMELINE)?.strip_prefix('.')?;
    let held = held.filter(|held| held.get("version").and_then(Value::as_u64) == Some(u64::from(TIMELINE_V1)))?;
    let mut plan = served(now.unwrap_or(held));
    let leaf = steps.split('.').try_fold(&mut plan, |at, step| match at {
        Value::Array(items) => items.get_mut(step.parse::<usize>().ok()?),
        Value::Object(map) => map.get_mut(step),
        _ => None,
    })?;
    let words = to.map_or_else(|| super::crdt::spliced(leaf.as_str().unwrap_or_default(), splices), str::to_owned);
    *leaf = Value::String(words);
    Some(plan)
}

/// In-place `served()` upgrade for a serialized field map (e.g. take `Version.fields` or `Draft.fields`).
pub(super) fn upgrade_fields_map(fields: &mut Map<String, Value>) {
    if let Some(tl) = fields.get_mut(VIDEO_TIMELINE) {
        *tl = served(tl);
    }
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

/// The words and length of the one shot of a plan that goes the ordinary way, as its box does: an old plan's one shot that edits nothing, whatever its
/// length, and a long one that nobody has divided. It keeps all of the box's settings, and Qwen4 rewrites and divides it.
fn plain_shot(value: &Value) -> Option<(String, f64)> {
    let (words, frames) = match value.get("version").and_then(Value::as_u64) == Some(u64::from(TIMELINE_V1)) {
        true => {
            let [span] = value.get("generate").and_then(Value::as_array)?.as_slice() else { return None };
            if value.get("source").is_some_and(|source| !source.is_null()) { return None }
            (span.get("prompt")?.as_str()?.to_owned(), span.get("end")?.as_u64()?.checked_sub(span.get("start")?.as_u64()?)?)
        }
        false => {
            let plan = Timeline::from_value(value).ok()?;
            let shot = plan.one_long_shot()?;
            (shot.prompt.clone(), shot.frames.into())
        }
    };
    let rate = |part: &str| value["fps"][part].as_u64().filter(|&n| n > 0);
    Some((words, frames as f64 * rate("den")? as f64 / rate("num")? as f64))
}

/// Whether `held` is a plan of one shot that's rendered as its box is (`plain_shot`).
pub(super) fn is_plain(held: Option<&Value>) -> bool {
    held.is_some_and(|value| plain_shot(value).is_some())
}

/// An old plan that edits a source was never what Render made: a section of it is made when it's asked for by its name, and the whole when its asker
/// was shown what that makes (`Runs::video_makes`).
fn old_over_a_source(value: &Value) -> bool {
    value.get("version").and_then(Value::as_u64) == Some(u64::from(TIMELINE_V1))
        && value.get("source").is_some_and(|source| !source.is_null())
        && value.get("generate").and_then(Value::as_array).is_some_and(|spans| !spans.is_empty())
}

/// Whether a render of this box makes the shots of its timeline one by one.
pub(super) fn uses_timeline_executor(value: Option<&Value>, target_shot: Option<&str>) -> bool {
    let Some(value) = value.filter(|v| !v.is_null()) else {
        return target_shot.is_some();
    };
    let old = value.get("version").and_then(Value::as_u64) == Some(u64::from(TIMELINE_V1));
    if plain_shot(value).is_some() || old && value.get("generate").and_then(Value::as_array).is_none_or(Vec::is_empty) {
        return false;
    }
    if target_shot.is_some() {
        return true;
    }
    // Until somebody changes it, or asks for what it shows, the box goes by its own fields.
    if old_over_a_source(value) {
        return false;
    }
    match Timeline::from_value(value) {
        // Without a shot there's nothing to make here: the box goes by its own fields, as it always did.
        Ok(tl) => !tl.shots.is_empty(),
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

/// A box whose plan goes the ordinary way is rendered with that shot's words and length, whatever its own fields say.
pub(super) fn shoot(api: &crate::api::Api, held: &mut super::written::Boxed) -> Result<(), Error> {
    let Some((words, seconds)) = held.get(VIDEO_TIMELINE).and_then(plain_shot) else { return Ok(()) };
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
    held.set("prompt", json!(words));
    held.set(&length, json!(seconds));
    Ok(())
}

/// `fields` of a box as `shoot` has them rendered.
pub(super) fn shoot_fields(plan: Option<&Value>, callable: &::api::interface::Callable, fields: &mut serde_json::Map<String, Value>) {
    if let (Some((words, seconds)), Some(goes)) = (plan.and_then(plain_shot), &callable.goes_on)
        && fields.get(&goes.pickup).is_none_or(Value::is_null)
    {
        fields.insert("prompt".into(), json!(words));
        fields.insert(goes.length.clone(), json!(seconds));
    }
}

/// What happens in each segment of a legacy v1 divided long shot. Retired in Phase 2 (`cl-1846`).
pub(super) fn divided(timeline: &Value, ends: &[u32]) -> Option<api::calcifer::goes::Divided> {
    use api::calcifer::goes::{Divided, Same, Segment};
    plain_shot(timeline)?;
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
            in_picture: part.in_picture,
            place_in_picture: part.place_in_picture,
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
        let resolved = resolve_target_shot(&draft, shot_id)
            .ok_or_else(|| match value["generate"].as_array().is_some_and(|spans| spans.iter().any(|span| span["id"] == shot_id)) {
                true => bad("Split the Generate span at the source boundary."),
                false => bad(format!("Timeline has no shot `{shot_id}`.")),
            })?;
        let assembly = draft.compile_shots(&h3_goes(), &BTreeSet::from([resolved.id.clone()])).map_err(bad)?;
        if assembly.edit_plates.contains_key(&resolved.id)
            && !(1..=strassen_media::timeline::MAX_SHOT_FRAMES_H3).contains(&resolved.frames)
        {
            return Err(bad("Edit shot duration must be between 1 and 362 frames."));
        }
        ensure_h3_tool_on_snapshot(held, &assembly);
        // The shot's asked for by its name, so its plan counts, an old one too: as it's read here (`uses_timeline_executor`).
        held.set(VIDEO_TIMELINE, served(&value));
        return Ok(());
    }

    for name in &asked.names {
        let Ok(held) = written.get_mut(name) else { continue };
        let Some(mut value) = held.get(VIDEO_TIMELINE).filter(|v| !v.is_null()).cloned() else {
            continue;
        };
        if asked.video_makes.is_some() && old_over_a_source(&value) {
            value = served(&value);
            held.set(VIDEO_TIMELINE, value.clone());
        }
        if !uses_timeline_executor(Some(&value), None) {
            continue;
        }
        if asked.n != 1 || asked.seeds.len() > 1 {
            return Err(bad("A video with a timeline is rendered once at a time. Render one of its shots again for another film of it."));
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

/// What each shot of a plan says now, and which film of its box's it plays.
#[derive(Default)]
pub(super) struct Shots {
    pub says: BTreeMap<String, MadeFor>,
    /// Those with a film that was made for it. A shot that starts from one without isn't among them: a render makes it too.
    pub plays: BTreeMap<String, ShotTake>,
    /// The film each shows: that one, else its last, if it's long enough.
    pub shows: BTreeMap<String, ShotTake>,
}

impl Shots {
    /// `timeline`'s shots with the films they show: what reads another shot's frames finds them there.
    pub(super) fn put_in(&self, timeline: &mut Timeline) {
        for shot in &mut timeline.shots {
            shot.take = self.shows.get(&shot.id).cloned();
        }
    }

    /// What a render of `shot` alone makes: it, and what it can't be made without.
    pub(super) fn to_make_one(&self, timeline: &Timeline, shot: &str) -> BTreeSet<String> {
        let mut make = BTreeSet::from([shot.to_owned()]);
        let mut left = vec![shot.to_owned()];
        while let Some(shot) = left.pop() {
            for edge in timeline.upstream_edges(&shot) {
                if !self.shows.contains_key(&edge.from_shot) && make.insert(edge.from_shot.clone()) { left.push(edge.from_shot); }
            }
        }
        make
    }
}

/// The box's own first and last picture, where the video begins and ends with `shot` and it has none pinned there.
fn box_ends<'a>(timeline: &Timeline, node_fields: &'a Map<String, Value>, shot: &Shot) -> Vec<(&'static str, &'a str)> {
    let picture = |field: &str| node_fields.get(field).and_then(Value::as_str).filter(|picture| !picture.trim().is_empty());
    let mine = |clip: &&strassen_media::timeline::Clip| clip.track == VideoTrack::V1 && name_key(&clip.shot_id) == name_key(&shot.id);
    let pinned = |frame: u32| shot.keyframes.iter().any(|pin| (pin.at_s * timeline.fps.as_f64()).round() as u32 == frame);
    let opens = shot.continue_from.is_none() && !pinned(0) && timeline.clips.iter().filter(mine).any(|clip| clip.at == 0 && clip.start == 0);
    let closes = !pinned(shot.frames - 1) && timeline.clips.iter().filter(mine).any(|clip| clip.end_at() == timeline.frames && clip.end == shot.frames);
    [("first_frame", opens), ("last_frame", closes)].into_iter().filter(|(_, there)| *there).filter_map(|(field, _)| Some((field, picture(field)?))).collect()
}

/// The box's own settings, as each run of a shot gets them, and so what a film was made with.
fn settings(node_fields: &Map<String, Value>, shot: &Shot, hears: bool, is_edit: bool) -> Map<String, Value> {
    let node = |field: &str| node_fields.get(field).filter(|value| !value.is_null()).cloned();
    let turbo = shot.turbo.map(Value::Bool).or_else(|| node("turbo"));
    [
        ("quality", shot.quality.clone().map(Value::String).or_else(|| node("quality"))),
        ("steps", node("steps").filter(|_| turbo != Some(Value::Bool(true)))),
        ("turbo", turbo),
        ("aspect_ratio", node("aspect_ratio").filter(|_| !is_edit)),
        ("edit", is_edit.then(|| shot.edit_mode.map(|kind| json!(kind)).or_else(|| node("edit")).unwrap_or_else(|| json!(ShotEditMode::VfxEdit)))),
        ("seed", shot.seed.map(|seed| json!(seed)).or_else(|| node("seed"))),
        ("hear_source_audio", shot.hear_source_audio.map(Value::Bool).or_else(|| hears.then_some(Value::Bool(true))).or_else(|| node("hear_source_audio"))),
        ("generate_audio", shot.generate_audio.map(Value::Bool).or_else(|| node("generate_audio"))),
    ].into_iter().filter_map(|(field, value)| Some((field.to_owned(), value?))).collect()
}

/// What asset `i` would say if it were its timeline's `shot` alone: the function that makes it, its words, length and settings.
pub(super) fn alone(doc: &Doc, i: usize, shot: &str) -> Option<Map<String, Value>> {
    let timeline = Timeline::from_value(doc.assets[i].video_timeline.as_ref()?).ok()?;
    let shot = timeline.shot(shot)?;
    let is_edit = edit_plate(&timeline, shot).is_some();
    let mut fields = settings(&doc.inputs_of(i), shot, !sound_along(&timeline, shot).is_empty(), is_edit);
    fields.insert("tool".to_owned(), json!(if is_edit { "_/minimax-h3/edit" } else { "_/minimax-h3/generate" }));
    fields.insert("prompt".to_owned(), json!(shot.prompt));
    fields.insert("duration_s".to_owned(), json!(f64::from(shot.frames) / timeline.fps.as_f64()));
    fields.insert(VIDEO_TIMELINE.to_owned(), Value::Null);
    Some(fields)
}

fn take_of(film: &Version) -> Option<ShotTake> {
    let of = film.of_shot.as_ref()?;
    let latents = film.files.get("latents").cloned();
    Some(ShotTake {
        take_id: film.id.clone(),
        video_sha256: film.files.get("video")?.clone(),
        latents_carry_frames: latents.as_ref().map_or(0, |_| of.carry),
        latents_sha256: latents,
        model_frames: of.holds,
        content_offset_frames: of.offset,
        seed: film.seed,
    })
}

/// Where in its edit source `shot` starts, if it's an edit of one.
fn edit_plate(timeline: &Timeline, shot: &Shot) -> Option<Value> {
    let clip = timeline.clips.iter().find(|clip| clip.track == VideoTrack::V1 && name_key(&clip.shot_id) == name_key(&shot.id))?;
    let source = timeline.edit_sources.iter().find(|source| source.at <= clip.at && clip.at < source.end_at())?;
    Some(json!([source.sha256, source.start + clip.at - source.at]))
}

/// What each shot of asset `i`'s `timeline` says now, in the order they're made, blind to names, and the film of its box's that was made for it.
/// `again`: those to make anew though they have one. `seed`: only a film made with it counts. Two shots with the same words have a film each.
pub(super) fn shots_now(timeline: &Timeline, order: &[String], doc: &Doc, lock: &Lock, stand: &[format::Standing], i: usize, again: &BTreeSet<String>, seed: Option<u64>) -> Shots {
    let mut now = Shots::default();
    let node_fields = doc.inputs_of(i);
    let held = lock.asset(&doc.assets[i].name);
    let edges = timeline.dependency_edges();

    // What another shot's film shows there, or what it will be made for.
    let film_of = |up: &Shot, frame: u32, now: &Shots| match (now.shows.get(&up.id), now.says.get(&up.id)) {
        (Some(film), _) => json!([film.video_sha256, film.content_offset_frames + frame]),
        (None, says) => json!([says.map(MadeFor::key), frame]),
    };
    let file_of = |inner: &str| -> Value {
        let Some((parsed, j)) = super::graph::mention(inner).and_then(|parsed| Some((parsed, doc.find(parsed.name)?))) else { return json!(inner) };
        let files = match parsed.version {
            Some(version) => doc.version_files(j, version, lock),
            None => stand[j].files.clone().or_else(|| lock.asset(&doc.assets[j].name).and_then(folder::Asset::latest_succeeded).map(|version| version.files.clone())),
        };
        json!({ "file": files.as_ref().and_then(folder::main_of), "span": parsed.span.map(|span| format!("{span:?}")), "part": parsed.part })
    };
    let named = |inner: &str, now: &Shots| -> Value {
        let shot = parse_inline_frame_mention(inner).and_then(|point| Some((timeline.shot(point.name)?, point.selector?)));
        match shot {
            Some((up, selector)) => match selector.resolve_editorial_frame(up.frames, timeline.fps) {
                Ok(frame) => film_of(up, frame, now),
                Err(_) => json!(selector.selector_text()),
            },
            None => file_of(inner),
        }
    };

    for id in order {
        let Some(shot) = timeline.shot(id) else { continue };
        let words = doc.expand_text_mentions(&shot.prompt, &[]);
        let mentions = extract_bracketed_mentions(&words);
        let blind = mentions.iter().enumerate().fold(words.clone(), |words, (n, inner)| words.replacen(&format!("<{inner}>"), &format!("<{n}>"), 1));
        let reads: Vec<Value> = mentions.iter().map(|inner| named(inner, &now)).collect();
        let refs: Vec<Value> = shot.refs.iter().map(|one| match one {
            ShotRef::Mention { mention, role, voice_owner, .. } => json!([unwrap_single_mention(mention).map_or_else(|| json!(mention), |inner| named(inner, &now)), role, voice_owner]),
            ShotRef::ShotFrame { shot_id, selector, place, .. } => {
                let shown = timeline.shot(shot_id).and_then(|up| Some(film_of(up, selector.resolve_editorial_frame(up.frames, timeline.fps).ok()?, &now)));
                json!([shown, one.whom().map(|whom| json!([whom, place]))])
            }
            ShotRef::Digest { sha256, media, .. } => json!([sha256, media]),
        }).collect();
        let goes_on = shot.continue_from.as_ref().map(|from| {
            let up = timeline.shot(&from.shot_id);
            json!([from.carried_frames, up.map(|up| film_of(up, from.out_frame.unwrap_or(up.frames), &now))])
        });
        let plate = edit_plate(timeline, shot);
        let ends: Vec<Value> = box_ends(timeline, &node_fields, shot).into_iter().filter(|_| plate.is_none())
            .map(|(field, picture)| json!([field, unwrap_single_mention(picture).map_or_else(|| json!(picture), |inner| named(inner, &now))])).collect();
        let along_sound = sound_along(timeline, shot);
        let settings = settings(&node_fields, shot, along_sound.iter().any(|sound| sound.frame < shot.frames), plate.is_some());
        let inputs = format::digest(&json!({
            "made": doc.assets[i].made, "settings": settings, "words": blind, "reads": reads, "refs": refs, "goes_on": goes_on, "ends": ends, "plate": plate, 
        }));
        let mut along: Vec<Along> = shot.keyframes.iter().map(|pin| {
            let shown = match unwrap_single_mention(&pin.image) {
                Some(inner) => named(inner, &now),
                None => json!(pin.image),
            };
            Along { frame: (pin.at_s * timeline.fps.as_f64()).round() as u32, inputs: format::digest(&shown), until: None }
        }).collect();
        along.extend(along_sound);
        along.sort_by(|a, b| (a.frame, &a.inputs).cmp(&(b.frame, &b.inputs)));
        let says = MadeFor { inputs, along };
        let films: Vec<(&folder::OfShot, ShotTake)> = held.into_iter().flat_map(|held| held.films_of(&shot.id)).filter(|film| seed.is_none() || film.seed == seed).filter_map(|film| Some((film.of_shot.as_ref()?, take_of(film)?))).collect();
        let suits = films.iter().find(|(of, _)| of.suits(&says, shot.frames)).map(|(_, film)| film.clone());
        if let Some(film) = suits.clone().or_else(|| films.iter().find(|(of, _)| of.frames >= shot.frames).map(|(_, film)| film.clone())) {
            now.shows.insert(shot.id.clone(), film);
        }
        // What it starts from is made anew by the same render, and then it is too.
        let stands = !again.contains(&shot.id) && edges.iter().filter(|edge| edge.to_shot == shot.id).all(|edge| now.plays.contains_key(&edge.from_shot));
        now.plays.extend(suits.filter(|_| stands).map(|film| (shot.id.clone(), film)));
        now.says.insert(shot.id.clone(), says);
    }
    now
}

/// How a shot's words name somebody.
#[derive(Debug, PartialEq)]
pub(super) enum Said {
    /// As a mention: `<Mara>`.
    Mentioned,
    /// As words of their own, first here.
    Plainly(std::ops::Range<usize>),
    Never,
}

/// How `text` names `name`, in any case. What's spoken (`<d>…</d>`) names nobody, nor does another mention that holds the name, nor the longer name of one
/// of `others`: "Mara Lind" isn't Mara.
pub(super) fn says(text: &str, name: &str, others: &[&str]) -> Said {
    if extract_bracketed_mentions(text).iter().any(|inner| name_key(inner) == name_key(name)) {
        return Said::Mentioned;
    }
    let alone = |next: Option<char>| next.is_none_or(|next| !next.is_alphanumeric());
    // Where `who` ends if it stands at `at` as words of its own.
    let ends = |at: usize, who: &str| {
        let rest = &text[at..];
        let end = at + rest.char_indices().nth(who.chars().count()).map_or(rest.len(), |(end, _)| end);
        (!who.is_empty() && text[at..end].to_lowercase() == who.to_lowercase() && alone(text[..at].chars().next_back()) && alone(text[end..].chars().next())).then_some(end)
    };
    let (mut at, mut spoken) = (0, false);
    while let Some(first) = text[at..].chars().next() {
        let rest = &text[at..];
        if first == '<' && let Some(end) = rest[1..].find(['<', '>', '\n']).filter(|end| rest[1 + end..].starts_with('>')) {
            spoken = match &rest[1..1 + end] { "d" => true, "/d" => false, _ => spoken };
            at += end + 2;
        } else if let Some(end) = others.iter().filter(|other| other.len() > name.len()).filter_map(|other| ends(at, other)).max() {
            at = end;
        } else if !spoken && let Some(end) = ends(at, name) {
            return Said::Plainly(at..end);
        } else {
            at += first.len_utf8();
        }
    }
    Said::Never
}

/// The sound that H3 hears as it makes `shot`: where in the shot each piece begins, and where it ends by itself.
fn sound_along(timeline: &Timeline, shot: &Shot) -> Vec<Along> {
    let Some((origin, _)) = shot_audio_origin(timeline, shot) else { return vec![] };
    let fps = timeline.fps.as_f64();
    let starts = f64::from(origin) / fps;
    let heard = timeline.audio_tracks.iter().filter(|clip| clip.feed_to_model).filter_map(|clip| {
        let at = f64::from(clip.at) / fps;
        let ends = at + clip.end_s - clip.start_s;
        let from = starts.max(at);
        (ends > from + 1e-6).then(|| Along {
            frame: ((from - starts) * fps).round() as u32,
            inputs: format::digest(&json!([clip.lane, clip.sha256, ((clip.start_s + from - at) * 1000.0).round() as u64, ((from - starts) * 1000.0).round() as u64])),
            until: Some(((ends - starts) * fps).round() as u32),
        })
    });
    heard.collect()
}

/// `shots` of asset `i`'s plan as a person calls them.
pub(super) fn called(doc: &Doc, i: usize, shots: &[String]) -> Vec<String> {
    let plan = doc.assets[i].video_timeline.as_ref().and_then(|value| Timeline::from_value(value).ok());
    shots.iter().map(|id| plan.as_ref().and_then(|plan| plan.shot(id)).map_or_else(|| id.clone(), Shot::called)).collect()
}

/// What a render of asset `i`'s timeline makes as it stands, and of each of its shots alone. None: it isn't made shot by shot.
pub(super) fn will_make(doc: &Doc, lock: &Lock, stand: &[format::Standing], i: usize) -> Option<api::calcifer::project::WillMake> {
    use api::calcifer::project::{ToMake, WillMake};
    // Rendered as its box is, a box without a model makes nothing: it says so, and what helps.
    let no_model = |value: &Value| doc.assets[i].tool.is_none() && plain_shot(value).is_some();
    let value = doc.assets[i].video_timeline.as_ref().filter(|value| old_over_a_source(value) || no_model(value) || uses_timeline_executor(Some(value), None))?;
    let refused = |why: String| ToMake { shots: vec![], refused: Some(why) };
    let plan = match Timeline::from_value(value) { Ok(plan) => plan, Err(why) => return Some(WillMake { video: refused(why.to_string()), ..WillMake::default() }) };
    let whole = |why: String| Some(WillMake { shots: plan.shots.iter().map(|shot| (shot.id.clone(), refused(why.clone()))).collect(), video: refused(why) });
    if no_model(value) {
        let helps = if plan.one_long_shot().is_some() { "Shorten its shot to 15 seconds or less" } else { "Change its timeline" };
        return whole(format!("This box has no model. {helps}, and H3 makes it."))
    }
    if let Some(issue) = plan.validate_detailed().into_iter().find(|issue| issue.code != "timeline_dependency_cycle") { return whole(issue.message) }
    let order = match plan.schedule() { Ok(schedule) => schedule.order, Err(_) => return whole("Some shots wait for each other. Remove one of their links.".into()) };
    let now = shots_now(&plan, &order, doc, lock, stand, i, &BTreeSet::new(), None);
    let goes = h3_goes();
    let said = |plan: Result<AssemblyPlan, strassen_media::MediaError>, makes: &dyn Fn(&String) -> bool| match plan {
        Ok(plan) => ToMake { shots: order.iter().filter(|shot| plan.required_shots.contains(shot) && makes(shot)).cloned().collect(), refused: None },
        Err(strassen_media::MediaError::Config(why)) => refused(why),
        Err(why) => refused(why.to_string()),
    };
    let shots = plan.shots.iter().map(|shot| (shot.id.clone(), said(plan.compile_shots(&goes, &now.to_make_one(&plan, &shot.id)), &|_| true))).collect();
    Some(WillMake { video: said(plan.compile_assembly(&goes), &|shot| !now.plays.contains_key(shot)), shots })
}

/// The films of asset `i`'s shots, as its page shows them: of each shot the one that plays first, whether it was made for what the shot says now or not.
pub(super) fn films_shown(doc: &Doc, lock: &Lock, stand: &[format::Standing], i: usize) -> Vec<(Version, bool, bool)> {
    let Some(held) = lock.asset(&doc.assets[i].name).filter(|held| !held.films.is_empty()) else { return vec![] };
    let plan = doc.assets[i].video_timeline.as_ref().and_then(|plan| Timeline::from_value(plan).ok());
    let now = plan.as_ref().and_then(|plan| Some(shots_now(plan, &plan.schedule().ok()?.order, doc, lock, stand, i, &BTreeSet::new(), None))).unwrap_or_default();
    let mut shots: Vec<&str> = plan.iter().flat_map(|plan| &plan.shots).map(|shot| shot.id.as_str()).collect();
    for of in held.films.iter().filter_map(|film| film.of_shot.as_ref()) {
        if !shots.iter().any(|shot| super::graph::name_key(shot) == super::graph::name_key(&of.shot)) { shots.push(&of.shot); }
    }
    let shown = shots.into_iter().flat_map(|shot| {
        let mut films = held.films_of(shot);
        let plays = now.shows.get(shot);
        let suits = now.plays.contains_key(shot);
        // One made for other words goes on playing until there's a new one.
        films.sort_by_key(|film| plays.is_some_and(|plays| plays.take_id != film.id));
        let in_plan = plan.as_ref().is_some_and(|plan| plan.shot(shot).is_some());
        films.into_iter().enumerate().map(move |(n, film)| (film.clone(), n == 0 && in_plan, n == 0 && suits)).collect::<Vec<_>>()
    });
    shown.collect()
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

/// Extract exact frame `frame_idx` from `video_path` into `private_io::cache(..., "clips")`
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
        "clips",
    )?;
    let sha_hex = video_sha256.strip_prefix("sha256:").unwrap_or(video_sha256);
    // Named as every piece cut from a file is: once that goes for good, `purge` finds it.
    let cached = cache_dir.join(format!("{sha_hex}-f{frame_idx}.png"));
    if cached.is_file() {
        let digest = folder::hash(&cached)?;
        return Ok((digest, cached));
    }
    std::fs::create_dir_all(&cache_dir).map_err(bad)?;
    let png_bytes = extract_single_frame_png(video_path, frame_idx).map_err(bad)?;
    let mut temp = tempfile::NamedTempFile::new_in(&cache_dir).map_err(bad)?;
    std::io::Write::write_all(&mut temp, &png_bytes).map_err(bad)?;
    platform::durable::put_once(temp.into_temp_path(), &cached).map_err(bad)?;
    let digest = folder::hash(&cached)?;
    Ok((digest, cached))
}

/// Slice `[start_s, end_s)` from an `AudioTrackClip` into `private_io::cache(..., "clips")`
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
        "clips",
    )?;
    std::fs::create_dir_all(&cache_dir).map_err(bad)?;
    let sha_hex = clip.sha256.strip_prefix("sha256:").unwrap_or(&clip.sha256);
    let start_ms = (src_start_s * 1000.0).round() as u64;
    let end_ms = (src_end_s * 1000.0).round() as u64;
    let lead_ms = (lead_silence_s * 1000.0).round() as u64;
    let cached = cache_dir.join(format!("{sha_hex}-{start_ms}-{end_ms}-lead{lead_ms}.wav"));
    // Another shot may have cut the same meanwhile.
    if !cached.is_file()
        && let Err(error) = materialize_audio_slice(&file, src_start_s, src_end_s, lead_silence_s, &cached)
        && !cached.is_file()
    {
        return Err(bad(error));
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

/// The lossless piece of its source that an edit shot is made on.
pub(super) struct Plate {
    pub file: PathBuf,
    pub digest: String,
    pub warnings: Vec<String>,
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

/// Materialize the exact lossless `[source_start, source_end)` plate MP4 for Edit shot `shot_id`, among the pieces cut from its source, by whose hash
/// it's named.
pub(super) fn materialize_edit_plate(
    folder: &Folder,
    home: &platform::paths::Home,
    assembly: &AssemblyPlan,
    prepared: &Prepared,
    shot_id: &str,
) -> Result<Plate, Error> {
    let of = assembly.edit_plates.get(shot_id).ok_or_else(|| bad(format!("Shot `{shot_id}` edits no source.")))?;
    let scope = crate::private_io::of_path(&folder.dir)?;
    let dir = crate::private_io::cache(scope.as_ref(), home.cache_dir().join("clips"), "clips")?;
    std::fs::create_dir_all(&dir).map_err(bad)?;
    let source = of.sha256.strip_prefix("sha256:").unwrap_or(&of.sha256);
    let file = dir.join(format!("{source}-{}-{}-plate-{}.mp4", of.source_start, of.source_end, assembly.fps.as_f64()));
    // Whole under its name, or not there; another shot may have cut the same meanwhile.
    if !file.is_file() && let Err(error) = prepared.materialize_edit_plate(shot_id, &file) && !file.is_file() {
        return Err(bad(error));
    }
    Ok(Plate { digest: folder::hash(&file)?, file, warnings: prepared.warnings.clone() })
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

/// Recover a pending single-interval (`video_span` / `video_shot`) run that was already in flight
/// across a restart or upgrade: splice its generated clip back into the frozen timeline and keep
/// ONLY the assembled film, never the raw intermediate clip.
pub(super) fn finish_interval(
    folder: &Folder,
    value: &Value,
    span: &str,
    edit: PathBuf,
) -> Result<String, Error> {
    let draft = parse(value)?.ok_or_else(|| bad("Missing frozen timeline."))?;
    let shot = resolve_target_shot(&draft, span)
        .ok_or_else(|| bad(format!("Timeline has no shot `{span}`.")))?;
    let goes = h3_goes();
    let assembly = draft.compile_assembly(&goes).map_err(bad)?;
    if assembly.required_shots.len() != 1 || assembly.required_shots[0] != shot.id {
        return Err(bad(
            "Single shot run cannot assemble a multi-shot timeline.",
        ));
    }
    let prepared = prepare_assembly(folder, &assembly)?;
    let mut shots = BTreeMap::new();
    shots.insert(
        shot.id.clone(),
        ShotMedia {
            path: edit,
            content_offset_frames: 0,
        },
    );
    assemble_timeline(folder, &prepared, &shots)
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
            "take": { "file": prev_take.video_sha256, "own": true },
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
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_shot_inputs(
    folder: &Folder,
    home: &platform::paths::Home,
    timeline: &Timeline,
    assembly: &AssemblyPlan,
    prepared_assembly: &Prepared,
    shot: &Shot,
    frame_plan: ShotFramePlan,
    node_fields: &Map<String, Value>,
    doc: &Doc,
    lock: &Lock,
    stand: &[format::Standing],
    explicit_seed: Option<u64>,
    allow_pickup_latents: bool,
    cutouts: &super::cutouts::Cutouts,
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

    // Who's taken over from another shot, by the name the words have for them. Without a picture of them only the name stays.
    let mut whom: BTreeMap<String, (&str, Option<String>)> = BTreeMap::new();
    for (at, one) in shot.refs.iter().enumerate() {
        let (ShotRef::ShotFrame { place, .. }, Some((name, looks))) = (one, one.whom()) else { continue };
        let key = cutouts.get(&at).map(|(file, path)| {
            // The binder has a box or a shot of that name, or can't read it: "Mara Lind" is two words.
            let taken = doc.find(name).is_some() || timeline.shot(name).is_some() || !super::graph::is_name(name);
            let key = if taken { alloc_inline_name("tlwho") } else { name.to_owned() };
            extra_clips.push((file.clone(), path.clone()));
            let kind = if *place { "background" } else { "character" };
            extra_prompt_refs.push(json!({"key": key, "type": "image", "file": file, "asset_type": kind, "role": "returns", "description": looks}));
            key
        });
        whom.insert(name_key(name), (name, key));
    }

    // 1. Expand text-box mentions and rewrite inline `<segJ:t>` mentions inside `shot.prompt` to unique `binder::Inline` image keys.
    let mut expanded_prompt = doc.expand_text_mentions(&shot.prompt, &[]);
    // H3 only looks at a picture whose name stands in angle brackets. Whoever is taken over is meant by their plain name too, the longer name first.
    let names: Vec<&str> = whom.values().map(|(name, _)| *name).collect();
    let mut seen: Vec<&str> = whom.values().filter(|(_, key)| key.is_some()).map(|(name, _)| *name).collect();
    seen.sort_by_key(|name| std::cmp::Reverse(name.len()));
    for name in seen {
        if let Said::Plainly(said) = says(&expanded_prompt, name, &names) {
            expanded_prompt.replace_range(said, &format!("<{name}>"));
        }
    }
    let mut rewritten_prompt = String::with_capacity(expanded_prompt.len());
    let mut rest = expanded_prompt.as_str();
    let mut inline_seen: BTreeMap<(String, String), String> = BTreeMap::new();
    while let Some(open) = rest.find('<') {
        let after = &rest[open + 1..];
        let inner = after
            .find(['<', '>', '\n'])
            .filter(|&end| end > 0 && after.as_bytes()[end] == b'>')
            .map(|end| &after[..end]);
        if let Some(inner) = inner
            && let Some((name, key)) = whom.get(&name_key(inner))
        {
            rewritten_prompt.push_str(&rest[..open]);
            match key {
                Some(key) => {
                    let file = extra_prompt_refs.iter().find(|one| one["key"] == **key).and_then(|one| one["file"].as_str()).unwrap_or_default();
                    if !inline.iter().any(|one: &super::binder::Inline| one.name == *key) {
                        inline.push(super::binder::Inline { name: key.clone(), kind: "image".into(), file: file.to_owned() });
                    }
                    rewritten_prompt.push_str(&format!("<{key}>"));
                }
                None => rewritten_prompt.push_str(name),
            }
            rest = &after[inner.len() + 1..];
        } else if let Some(inner) = inner
            && let Some(parsed) = parse_inline_frame_mention(inner)
            && let Some(sel) = parsed.selector
            && let Some(up) = timeline.shot(parsed.name)
        {
            let cache_key = (up.id.clone(), sel.selector_text());
            let inline_name = if let Some(existing) = inline_seen.get(&cache_key) {
                existing.clone()
            } else {
                let png_sha = extract_upstream_frame(&up.id, sel, &mut extra_clips)?;
                let name = alloc_inline_name("tlframe");
                inline.push(super::binder::Inline {
                    name: name.clone(),
                    kind: "image".into(),
                    file: png_sha,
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

    // 2. Process Reference Tray (`shot.refs`) items.
    for r in &shot.refs {
        match r {
            ShotRef::ShotFrame { subject: Some(_), .. } => {}
            ShotRef::ShotFrame { shot_id: target_id, selector, .. } => {
                let cache_key = (
                    timeline
                        .shot(target_id)
                        .map_or_else(|| target_id.clone(), |s| s.id.clone()),
                    selector.selector_text(),
                );
                if inline_seen.contains_key(&cache_key) {
                    continue;
                }
                let png_sha = extract_upstream_frame(target_id, *selector, &mut extra_clips)?;
                let key = alloc_inline_name("tlref");
                extra_prompt_refs.push(json!({
                    "key": key,
                    "type": "image",
                    "file": png_sha,
                }));
                inline_seen.insert(cache_key, key);
            }
            ShotRef::Mention { mention, voice_owner, .. } => {
                if let Some(inner) = unwrap_single_mention(mention)
                    && let Some(parsed) = parse_inline_frame_mention(inner)
                    && let Some(sel) = parsed.selector
                    && let Some(up) = timeline.shot(parsed.name)
                {
                    let cache_key = (up.id.clone(), sel.selector_text());
                    if let std::collections::btree_map::Entry::Vacant(slot) =
                        inline_seen.entry(cache_key)
                    {
                        let png_sha = extract_upstream_frame(&up.id, sel, &mut extra_clips)?;
                        let key = alloc_inline_name("tlref");
                        extra_prompt_refs.push(json!({
                            "key": key,
                            "type": "image",
                            "file": png_sha,
                        }));
                        slot.insert(key);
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
        // The box's own ends are pinned like any: H3 makes more frames than the shot holds, and its last picture belongs on the last one shown.
        let ends = box_ends(timeline, node_fields, shot).into_iter().map(|(field, picture)| ShotKeyframe {
            image: picture.to_owned(),
            at_s: if field == "first_frame" { 0.0 } else { f64::from(shot.frames - 1) / fps_f },
        });
        for kf in &ends.chain(shot.keyframes.iter().cloned()).collect::<Vec<_>>() {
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
        // The first picture is the first at any length. The last is only the last shown where H3 makes as many frames as the shot holds.
        let only_ends = resolved_kfs
            .iter()
            .all(|(f, _, _)| *f == 0 || *f == shot.frames.saturating_sub(1) && shot.frames == frame_plan.total_model_frames);
        let fl2va_eligible = !is_edit
            && shot.continue_from.is_none()
            && only_ends
            && (resolved_kfs.iter().all(|(f, _, _)| *f == 0)
                || shot.refs.is_empty()
                    && extra_prompt_refs.is_empty()
                    && inline.is_empty()
                    && extract_bracketed_mentions(&rewritten_prompt).is_empty());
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
    let mut pickup_handoff = None;
    let tool = if is_edit {
        let p = materialize_edit_plate(folder, home, assembly, prepared_assembly, &shot.id)?;
        fields.insert("plate".into(), json!(p.digest));
        warnings.extend(p.warnings.iter().cloned());
        extra_clips.push((p.digest.clone(), p.file.clone()));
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
            let own = node_fields.get("carried_frames").and_then(Value::as_u64).and_then(|own| u32::try_from(own).ok()).unwrap_or(0);
            timeline.max_downstream_carried_frames(&shot.id).max(own)
        };
        fields.insert("carried_frames".into(), json!(carried));
        "_/minimax-h3/generate"
    };

    fields.insert("prompt".into(), json!(rewritten_prompt));

    fields.extend(settings(node_fields, shot, has_audio_slice, is_edit));
    if let Some(seed) = explicit_seed {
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
