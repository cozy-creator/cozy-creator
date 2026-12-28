//! Keep project-owned references independently of their original boxes.
use super::{Doc, Lock, Value, folder, history::Change, written::Boxed};
use std::collections::BTreeSet;

fn timeline_digests(timeline: Option<&Value>) -> Vec<&str> {
    let Some(draft) = timeline else {
        return Vec::new();
    };
    let mut out = Vec::new();
    // Legacy v1 single source
    if let Some(s) = draft.get("source").and_then(|s| s.get("sha256")).and_then(Value::as_str) {
        out.push(s);
    }
    // Canonical v2 time-aligned layers
    for field in ["edit_sources", "audio_tracks"] {
        for clip in draft.get(field).and_then(Value::as_array).into_iter().flatten() {
            if let Some(s) = clip.get("sha256").and_then(Value::as_str) {
                out.push(s);
            }
        }
    }
    // Canonical v2 shot takes, take_history, digest refs, and sha256 keyframes
    for shot in draft.get("shots").and_then(Value::as_array).into_iter().flatten() {
        for take in shot
            .get("take")
            .into_iter()
            .chain(shot.get("take_history").and_then(Value::as_array).into_iter().flatten())
        {
            if let Some(v) = take.get("video_sha256").and_then(Value::as_str) {
                out.push(v);
            }
            if let Some(l) = take.get("latents_sha256").and_then(Value::as_str) {
                out.push(l);
            }
        }
        for r in shot.get("refs").and_then(Value::as_array).into_iter().flatten() {
            if r.get("kind").and_then(Value::as_str) == Some("digest")
                && let Some(s) = r.get("sha256").and_then(Value::as_str)
            {
                out.push(s);
            }
        }
        for kf in shot.get("keyframes").and_then(Value::as_array).into_iter().flatten() {
            if let Some(img) = kf.get("image").and_then(Value::as_str)
                && img.starts_with("sha256:")
            {
                out.push(img);
            }
        }
    }
    out
}

fn digests<'a>(character: Option<&'a Value>, timeline: Option<&'a Value>) -> impl Iterator<Item = &'a str> {
    let items = |field: &str| character.and_then(|value| value.get(field)?.as_array()).into_iter().flatten();
    let raws_arr = character.and_then(|value| value.get("raws")?.as_array());
    let raws = items("rawPins").enumerate().filter_map(move |(i, pin)| {
        // Only pinned `<Node.N>` references retain an independent file pin; unpinned `<Node>`
        // references follow the live source node's own retention.
        let is_unpinned = raws_arr
            .and_then(|arr| arr.get(i))
            .and_then(Value::as_str)
            .and_then(|s| s.strip_prefix('<')?.strip_suffix('>'))
            .and_then(super::graph::mention)
            .is_some_and(|m| m.version.is_none() && m.part.is_none());
        if is_unpinned {
            return None;
        }
        pin["sha256"].as_str()
    });
    let takes = items("looks").flat_map(|look| look["takes"].as_array().into_iter().flatten());
    // A Look copied with its Character can still select these sheets, even without a local version row.
    let sheets = takes.flat_map(|take| {
        [&take["face"], &take["body"]].into_iter()
            .chain(take["sources"].as_array().into_iter().flatten())
            .filter_map(Value::as_str)
    });
    let tl = timeline_digests(timeline);
    raws.chain(sheets).chain(tl).filter(|id| folder::valid_sha256(id))
}

pub(super) fn of_box(held: &Boxed) -> BTreeSet<String> {
    digests(held.get("character"), held.get(super::format::VIDEO_TIMELINE)).map(str::to_owned).collect()
}

/// The files that a take's settings, as it was made with them, name themselves.
pub(super) fn of_take(version: &folder::Version) -> BTreeSet<String> {
    let field = |field: &str| version.fields.as_ref().and_then(|fields| fields.get(field));
    digests(field("character"), field(super::format::VIDEO_TIMELINE)).map(str::to_owned).collect()
}

/// The files that its box named itself before or after `change`.
pub(super) fn of_change(change: &Change) -> BTreeSet<String> {
    match change {
        Change::Asset { before, after, .. } => before.iter().chain(after).flat_map(of_box).collect(),
        Change::Fields { fields, .. } => {
            let (character, timeline) = (fields.get("character"), fields.get(super::format::VIDEO_TIMELINE));
            let before = digests(character.map(|(was, _)| was), timeline.map(|(was, _)| was));
            before.chain(digests(character.map(|(_, is)| is), timeline.map(|(_, is)| is))).map(str::to_owned).collect()
        }
        Change::Card { .. } | Change::Take { .. } | Change::Metadata { .. } | Change::Renamed { .. } => BTreeSet::new(),
    }
}

/// The files that a box as it was asked names itself.
pub(super) fn of_asset(asset: &super::format::Asset) -> impl Iterator<Item = &str> {
    digests(asset.inputs.get("character"), asset.video_timeline.as_ref())
}

pub(super) fn retain(doc: &Doc, lock: &Lock, kept: &mut BTreeSet<String>) {
    let references = doc.assets.iter().flat_map(of_asset);
    kept.extend(references.filter(|id| lock.files.contains_key(*id)).map(str::to_owned));
}
