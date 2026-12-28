//! A draft lives on the video node. It is neither the model's input nor a request to render.
use api::error::Error;
use serde::Deserialize;
use serde_json::Value;
use strassen_media::timeline::Timeline;

use super::{
    folder::{self, Folder, Lock},
    format::{VIDEO_TIMELINE, invalid},
};

fn bad(why: impl ToString) -> Error {
    invalid(VIDEO_TIMELINE, why.to_string())
}

pub(super) fn parse(value: &Value) -> Result<Option<Timeline>, Error> {
    if value.is_null() {
        return Ok(None);
    }
    let draft = Timeline::deserialize(value).map_err(bad)?;
    draft.validate().map_err(bad)?;
    Ok(Some(draft))
}

/// Check the referenced project material, not the node's currently selected take.
/// A source may come from another node. Never look it up by a mutable display number.
pub(super) fn check_source(lock: &Lock, draft: &Timeline) -> Result<(), Error> {
    let Some(source) = &draft.source else {
        return Ok(());
    };
    let file = lock
        .files
        .get(&source.sha256)
        .filter(|file| file.media() == Some("video"))
        .ok_or_else(|| bad("The timeline needs a video held by this project."))?;
    if file.frames > 0 && u64::from(source.end) > file.frames {
        return Err(bad(format!(
            "The source trim extends past its {} frames.",
            file.frames
        )));
    }
    Ok(())
}

fn attach(lock: &Lock, draft: &Timeline, prior: Option<&Value>) -> Result<(), Error> {
    check_source(lock, draft)?;
    let Some(source) = &draft.source else {
        return Ok(());
    };
    // Check a new selection against a real project take. A previously pinned
    // digest remains valid after the source node is deleted or gets another take.
    if let Some(id) = source.take_id.as_deref()
        && !prior.is_some_and(|old| {
            old["source"]["take_id"] == id && old["source"]["sha256"] == source.sha256
        })
        && !lock
            .assets
            .values()
            .flat_map(|asset| &asset.versions)
            .any(|take| take.id == id && take.main() == Some(&source.sha256))
    {
        return Err(bad(
            "The selected video take and source file no longer match.",
        ));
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

use super::{format, written::Written};
use api::calcifer::project::Runs;
use serde_json::json;
use std::path::PathBuf;
use strassen_media::timeline::{Goes, Kind, Plan, Prepared, Span};

/// What `function` of the built-in `package` makes in one go.
fn goes(package: &str, function: &str) -> Option<Goes> {
    let interface = api::builtins::find(package)?.interface();
    interface.callables.iter().find(|callable| callable.name == function)?.goes_on.as_ref().and_then(goes_of)
}

pub(super) fn goes_of(goes: &api::interface::GoesOn) -> Option<Goes> {
    crate::runs::goes::grid(goes)
}

/// A single approved interval. Never publish a composite containing unrendered draft spans.
fn one(draft: &Timeline, id: &str) -> Result<(Plan, usize), Error> {
    let [span] = draft.generate.as_slice() else {
        return Err(bad(
            "Select one edit on the source video. Multiple generated intervals need a multi-shot render.",
        ));
    };
    if id != span.id || span.prompt.trim().is_empty() {
        return Err(bad("Select the current interval and describe the edit."));
    }
    // An edit makes the frames a new shot makes in one go.
    let goes = goes("_/minimax-h3", "generate").ok_or_else(|| bad("H3 isn't among this Cozy's packages."))?;
    let plan = draft.plan(&goes).map_err(bad)?;
    let index = plan
        .windows
        .iter()
        .position(|w| w.kind == Kind::Edit)
        .ok_or_else(|| bad("The selected interval must lie entirely on source footage."))?;
    if !(120..=360).contains(&(span.end - span.start)) {
        return Err(bad(
            "Select between 5 and 15 seconds of source footage for H3 Edit.",
        ));
    }
    Ok((plan, index))
}

/// The one shot of a timeline without a source video. None: it has a source, or no shot yet.
fn shot(value: &Value) -> Result<Option<(Timeline, Span)>, Error> {
    let Some(draft) = parse(value)?.filter(|draft| draft.source.is_none()) else { return Ok(None) };
    match draft.generate.as_slice() {
        [] => Ok(None),
        [span] => Ok(Some((draft.clone(), span.clone()))),
        _ => Err(bad("Only one shot can be rendered for now, of any length.")),
    }
}

/// A box with one shot on its timeline is rendered with that shot's words and length, whatever its own fields say.
pub(super) fn shoot(api: &crate::api::Api, held: &mut super::written::Boxed) -> Result<(), Error> {
    let Some((draft, span)) = held.get(VIDEO_TIMELINE).map(shot).transpose()?.flatten() else { return Ok(()) };
    let length = |tool: &str| {
        let (_, _, function, interface) = super::vlm_routes::resolve_tool_interface(api, tool)?;
        interface.callables.into_iter().find(|callable| callable.name == function)?.goes_on.map(|goes| goes.length)
    };
    let Some(length) = held.get("tool").and_then(Value::as_str).and_then(length) else { return Ok(()) };
    let seconds = f64::from(span.end - span.start) * f64::from(draft.fps.den) / f64::from(draft.fps.num);
    held.set("prompt", json!(span.prompt));
    held.set(&length, json!(seconds));
    Ok(())
}

/// What happens in each segment of the shot on `timeline`, as it was divided there. None: not into segments that end at `ends`.
pub(super) fn divided(timeline: &Value, ends: &[u32]) -> Option<api::calcifer::goes::Divided> {
    use api::calcifer::goes::{Divided, Same, Segment};
    let (_, span) = shot(timeline).ok()??;
    let (same, segments) = (span.same.unwrap_or_default(), span.segments?);
    if !segments.iter().map(|segment| segment.end - span.start).eq(ends.iter().copied()) {
        return None;
    }
    let strassen_media::timeline::Same { look, people, place, light, camera, sound, music } = same;
    let segments = segments.into_iter()
        .map(|part| Segment { happens: part.prompt, ends: part.ends, in_picture: part.in_picture, place_in_picture: part.place_in_picture }).collect();
    Some(Divided { same: Same { look, people, place, light, camera, sound, music }, segments, warnings: vec![] })
}

/// Only the frozen request becomes an edit. The original box, model, prompt and approval stay put.
pub(super) fn snapshot(
    written: &mut Written,
    lock: &Lock,
    asked: &Runs,
    id: &str,
) -> Result<(), Error> {
    let [name] = asked.names.as_slice() else {
        return Err(bad("Choose one video for an interval edit."));
    };
    if asked.approve
        || asked.n != 1
        || asked.pickup.is_some()
        || asked.seeds.len() > 1
        || asked.character_look.is_some()
        || asked.question.is_some()
        || !asked.returned.is_empty()
    {
        return Err(bad(
            "Render one video interval without automatic approval, a pickup or chat.",
        ));
    }
    let held = written.get_mut(name)?;
    let value = held
        .get(VIDEO_TIMELINE)
        .ok_or_else(|| bad("Save a video timeline first."))?
        .clone();
    let draft = parse(&value)?.ok_or_else(|| bad("Choose a saved video timeline."))?;
    let _ = one(&draft, id)?;
    check_source(lock, &draft)?;
    let source = draft
        .source
        .as_ref()
        .ok_or_else(|| bad("An edit needs a source video."))?;
    let span = &draft.generate[0];
    let mut fields = vec![
        (format::NODE_KIND.into(), json!("video")),
        ("tool".into(), json!("_/minimax-h3/edit")),
        ("plate".into(), json!(source.sha256)),
        ("prompt".into(), json!(span.prompt)),
        ("edit".into(), json!("vfx_edit")),
        (VIDEO_TIMELINE.into(), value),
    ];
    // Carry through compatible H3 options only. Never transplant an unrelated model's fields.
    if held.get("tool").and_then(Value::as_str).is_some_and(|t| {
        let tool = t.trim().split('@').next().unwrap_or(t).trim().trim_start_matches("_/");
        matches!(tool, "minimax-h3/generate" | "minimax-h3/edit")
    }) {
        for key in [
            "edit",
            "generate_audio",
            "hear_source_audio",
            "quality",
            "seed",
            "turbo",
        ] {
            if let Some(v) = held.get(key).filter(|v| !v.is_null()) {
                fields.retain(|(k, _)| k != key);
                fields.push((key.to_owned(), v.clone()));
            }
        }
    }
    held.fields = fields;
    Ok(())
}

fn prepared(
    folder: &Folder,
    value: &Value,
    id: &str,
) -> Result<(Prepared, usize, usize, String), Error> {
    let draft = parse(value)?.ok_or_else(|| bad("Missing frozen timeline."))?;
    let (plan, index) = one(&draft, id)?;
    let src = draft.source.ok_or_else(|| bad("No pinned video."))?;
    let file = folder
        .reading_lock(|lock| lock.files.get(&src.sha256).map(|f| f.path.clone()))?
        .filter(|s| folder.file_exists(s))
        .and_then(|s| folder.path(&s))
        .ok_or_else(|| bad("The selected source is not available locally."))?;
    let digest = folder::hash_regular(&file)
        .map_err(|_| bad("The selected source is not available locally."))?;
    if digest != src.sha256 {
        return Err(bad("Source bytes changed. Select the intended take again."));
    }
    let run = plan.prepare(Some(&file)).map_err(bad)?;
    Ok((run, index, plan.windows.len(), src.sha256))
}

/// Use the project's existing scope so private footage never escapes to system scratch space.
fn scratch(folder: &Folder) -> Result<tempfile::TempDir, Error> {
    let scope = crate::private_io::of_path(&folder.dir)?;
    let root = crate::private_io::cache(scope.as_ref(), std::env::temp_dir(), "timeline")?;
    tempfile::Builder::new()
        .prefix("video-")
        .tempdir_in(root)
        .map_err(bad)
}

pub(super) struct Plate {
    pub file: PathBuf,
    pub digest: String,
    pub warnings: Vec<String>,
    _dir: tempfile::TempDir,
}

pub(super) fn clip(folder: &Folder, value: &Value, id: &str, plate: &str) -> Result<Plate, Error> {
    let (run, index, _, expected) = prepared(folder, value, id)?;
    if expected != plate {
        return Err(bad("The edit source conflicts with the pinned video."));
    }
    let dir = scratch(folder)?;
    let file = dir.path().join("plate.mp4");
    run.materialize(index, &file).map_err(bad)?;
    let digest = folder::hash(&file)?;
    let clips = crate::private_io::cache(crate::private_io::of_path(&folder.dir)?.as_ref(), dir.path().to_owned(), "clips")?;
    Ok(Plate {
        file: crate::runs::clip::keep(&clips, plate, &file, &digest).map_err(bad)?,
        digest,
        warnings: run.warnings,
        _dir: dir,
    })
}

/// This runs off the async worker after the generated interval has landed. Only the
/// assembled movie is a take. Temporary context and model padding stay out of it.
pub(super) fn finish(
    folder: &Folder,
    value: &Value,
    id: &str,
    edit: PathBuf,
) -> Result<String, Error> {
    let (run, index, count, _) = prepared(folder, value, id)?;
    let mut results = vec![None; count];
    results[index] = Some(edit);
    let dir = scratch(folder)?;
    let movie = dir.path().join("movie.mp4");
    run.assemble(&results, &movie).map_err(bad)?;
    folder.keep(&movie)
}
