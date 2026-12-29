//! Semantic diff between two `video_timeline` v2 snapshots for Qwen-4 next-turn user-edit
//! & undo awareness (`cl-1846` §5).
use std::collections::BTreeMap;

use strassen_media::timeline::{
    AudioTrackClip, Clip, ContinueFrom, EditSourceClip, Rate, Shot, ShotKeyframe, ShotRef,
    Timeline, name_key,
};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct TimelineDiff {
    pub lines: Vec<String>,
}

impl TimelineDiff {
    pub(super) fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }
}

fn fmt_sec(frames: u32, fps: Rate) -> String {
    let s = f64::from(frames) / fps.as_f64();
    let rounded = format!("{s:.2}");
    let trimmed = rounded.trim_end_matches('0').trim_end_matches('.');
    format!("{trimmed}s")
}

fn fmt_continue(cf: Option<&ContinueFrom>) -> String {
    match cf {
        None => "Hard Cut (0f)".to_owned(),
        Some(c) => format!("Continue Motion from `{}` ({}f)", c.shot_id, c.carried_frames),
    }
}

fn fmt_ref(r: &ShotRef) -> String {
    match r {
        ShotRef::Mention { mention, .. } => mention.clone(),
        ShotRef::ShotFrame { shot_id, selector, label, subject, .. } => {
            let at = format!("<{shot_id}:{}>", selector.selector_text());
            match (label, subject) {
                (Some(name), Some(looks)) => format!("{name} ({looks}) out of {at}"),
                _ => at,
            }
        }
        ShotRef::Digest { sha256, .. } => sha256.chars().take(18).collect(),
    }
}

fn fmt_kf(kf: &ShotKeyframe) -> String {
    format!("{}@{:.2}s", kf.image, kf.at_s)
}

fn summarize_prompt_excerpt(prompt: &str) -> String {
    let flat = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    let end = flat.floor_char_boundary(72);
    if end < flat.len() {
        format!("{}…", &flat[..end])
    } else {
        flat
    }
}

/// Produce a concise semantic delta between `before` and `after` timelines.
pub(super) fn diff(before: Option<&Timeline>, after: Option<&Timeline>) -> TimelineDiff {
    let mut lines = Vec::new();
    match (before, after) {
        (None, None) => return TimelineDiff { lines },
        (None, Some(curr)) => {
            lines.push(format!(
                "Timeline initialized ({} shots, {} clips, total {}).",
                curr.shots.len(),
                curr.clips.len(),
                fmt_sec(curr.frames, curr.fps),
            ));
            return TimelineDiff { lines };
        }
        (Some(prev), None) => {
            lines.push(format!(
                "Timeline cleared (previously {} shots, total {}).",
                prev.shots.len(),
                fmt_sec(prev.frames, prev.fps),
            ));
            return TimelineDiff { lines };
        }
        (Some(prev), Some(curr)) => {
            if prev.fps != curr.fps {
                lines.push(format!(
                    "Frame rate changed: {}/{} -> {}/{} fps.",
                    prev.fps.num, prev.fps.den, curr.fps.num, curr.fps.den
                ));
            }
            if prev.frames != curr.frames {
                lines.push(format!(
                    "Total timeline duration changed: {} -> {}.",
                    fmt_sec(prev.frames, prev.fps),
                    fmt_sec(curr.frames, curr.fps),
                ));
            }
            diff_shots(prev, curr, &mut lines);
            diff_clips(prev, curr, &mut lines);
            diff_edit_sources(prev, curr, &mut lines);
            diff_audio_tracks(prev, curr, &mut lines);
            diff_continuity(prev, curr, &mut lines);
        }
    }
    TimelineDiff { lines }
}

fn diff_shots(prev: &Timeline, curr: &Timeline, lines: &mut Vec<String>) {
    let prev_map: BTreeMap<String, &Shot> =
        prev.shots.iter().map(|s| (name_key(&s.id), s)).collect();
    let curr_map: BTreeMap<String, &Shot> =
        curr.shots.iter().map(|s| (name_key(&s.id), s)).collect();

    for shot in &curr.shots {
        let key = name_key(&shot.id);
        let Some(old) = prev_map.get(&key).copied() else {
            lines.push(format!(
                "Added shot `{}` ({}, \"{}\").",
                shot.id,
                fmt_sec(shot.frames, curr.fps),
                summarize_prompt_excerpt(&shot.prompt),
            ));
            continue;
        };
        let mut parts = Vec::new();
        if old.frames != shot.frames {
            parts.push(format!(
                "duration {} -> {}",
                fmt_sec(old.frames, prev.fps),
                fmt_sec(shot.frames, curr.fps),
            ));
        }
        if old.prompt != shot.prompt {
            parts.push("prompt manually edited (preserve user wording unless asked)".to_owned());
        }
        if old.label != shot.label {
            parts.push(format!("label {:?} -> {:?}", old.label, shot.label));
        }
        if old.continue_from != shot.continue_from {
            parts.push(format!(
                "boundary {} -> {}",
                fmt_continue(old.continue_from.as_ref()),
                fmt_continue(shot.continue_from.as_ref()),
            ));
        }
        if old.hear_source_audio != shot.hear_source_audio
            || old.generate_audio != shot.generate_audio
        {
            parts.push(format!(
                "audio flags (hear={:?}, gen={:?}) -> (hear={:?}, gen={:?})",
                old.hear_source_audio,
                old.generate_audio,
                shot.hear_source_audio,
                shot.generate_audio,
            ));
        }
        if old.edit_mode != shot.edit_mode {
            parts.push(format!(
                "edit_mode {:?} -> {:?}",
                old.edit_mode, shot.edit_mode
            ));
        }
        if old.refs != shot.refs {
            let old_refs: Vec<String> = old.refs.iter().map(fmt_ref).collect();
            let new_refs: Vec<String> = shot.refs.iter().map(fmt_ref).collect();
            let removed: Vec<&String> = old_refs.iter().filter(|r| !new_refs.contains(r)).collect();
            let added: Vec<&String> = new_refs.iter().filter(|r| !old_refs.contains(r)).collect();
            let mut ref_notes = Vec::new();
            if !removed.is_empty() {
                ref_notes.push(format!(
                    "removed refs [{}]",
                    removed.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
                ));
            }
            if !added.is_empty() {
                ref_notes.push(format!(
                    "added refs [{}]",
                    added.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
                ));
            }
            if ref_notes.is_empty() {
                ref_notes.push("refs reordered/updated".to_owned());
            }
            parts.push(ref_notes.join(", "));
        }
        if old.keyframes != shot.keyframes {
            let old_kfs: Vec<String> = old.keyframes.iter().map(fmt_kf).collect();
            let new_kfs: Vec<String> = shot.keyframes.iter().map(fmt_kf).collect();
            parts.push(format!(
                "keyframes [{}] -> [{}]",
                old_kfs.join(", "),
                new_kfs.join(", "),
            ));
        }
        if !parts.is_empty() {
            lines.push(format!("Shot `{}` changed: {}.", shot.id, parts.join("; ")));
        }
    }

    for shot in &prev.shots {
        if !curr_map.contains_key(&name_key(&shot.id)) {
            lines.push(format!("Removed shot `{}`.", shot.id));
        }
    }
}

fn diff_clips(prev: &Timeline, curr: &Timeline, lines: &mut Vec<String>) {
    let prev_map: BTreeMap<&str, &Clip> = prev.clips.iter().map(|c| (c.id.as_str(), c)).collect();
    let curr_map: BTreeMap<&str, &Clip> = curr.clips.iter().map(|c| (c.id.as_str(), c)).collect();

    for clip in &curr.clips {
        let Some(old) = prev_map.get(clip.id.as_str()).copied() else {
            lines.push(format!(
                "Added clip `{}` (shot `{}`, {:?}, at {}, [{}, {})).",
                clip.id,
                clip.shot_id,
                clip.track,
                fmt_sec(clip.at, curr.fps),
                fmt_sec(clip.start, curr.fps),
                fmt_sec(clip.end, curr.fps),
            ));
            continue;
        };
        let mut parts = Vec::new();
        if name_key(&old.shot_id) != name_key(&clip.shot_id) {
            parts.push(format!("shot `{}` -> `{}`", old.shot_id, clip.shot_id));
        }
        if old.track != clip.track {
            parts.push(format!("track {:?} -> {:?}", old.track, clip.track));
        }
        if old.at != clip.at {
            parts.push(format!(
                "position {} -> {}",
                fmt_sec(old.at, prev.fps),
                fmt_sec(clip.at, curr.fps),
            ));
        }
        if old.start != clip.start || old.end != clip.end {
            parts.push(format!(
                "trim [{}, {}) -> [{}, {})",
                fmt_sec(old.start, prev.fps),
                fmt_sec(old.end, prev.fps),
                fmt_sec(clip.start, curr.fps),
                fmt_sec(clip.end, curr.fps),
            ));
        }
        if old.audio_mode != clip.audio_mode {
            parts.push(format!(
                "audio_mode {:?} -> {:?}",
                old.audio_mode, clip.audio_mode
            ));
        }
        if !parts.is_empty() {
            lines.push(format!("Clip `{}` changed: {}.", clip.id, parts.join("; ")));
        }
    }

    for clip in &prev.clips {
        if !curr_map.contains_key(clip.id.as_str()) {
            lines.push(format!(
                "Removed clip `{}` (shot `{}`).",
                clip.id, clip.shot_id
            ));
        }
    }
}

fn diff_edit_sources(prev: &Timeline, curr: &Timeline, lines: &mut Vec<String>) {
    let prev_map: BTreeMap<&str, &EditSourceClip> =
        prev.edit_sources.iter().map(|e| (e.id.as_str(), e)).collect();
    let curr_map: BTreeMap<&str, &EditSourceClip> =
        curr.edit_sources.iter().map(|e| (e.id.as_str(), e)).collect();

    for es in &curr.edit_sources {
        match prev_map.get(es.id.as_str()).copied() {
            None => lines.push(format!(
                "Added edit source `{}` ({:?} at {}, [{}, {})).",
                es.id,
                es.source_mention.as_deref().unwrap_or(&es.sha256),
                fmt_sec(es.at, curr.fps),
                fmt_sec(es.start, curr.fps),
                fmt_sec(es.end, curr.fps),
            )),
            Some(old) if old != es => lines.push(format!(
                "Modified edit source `{}` (at {}, [{}, {})).",
                es.id,
                fmt_sec(es.at, curr.fps),
                fmt_sec(es.start, curr.fps),
                fmt_sec(es.end, curr.fps),
            )),
            _ => {}
        }
    }
    for es in &prev.edit_sources {
        if !curr_map.contains_key(es.id.as_str()) {
            lines.push(format!("Removed edit source `{}`.", es.id));
        }
    }
}

fn diff_audio_tracks(prev: &Timeline, curr: &Timeline, lines: &mut Vec<String>) {
    let prev_map: BTreeMap<&str, &AudioTrackClip> =
        prev.audio_tracks.iter().map(|a| (a.id.as_str(), a)).collect();
    let curr_map: BTreeMap<&str, &AudioTrackClip> =
        curr.audio_tracks.iter().map(|a| (a.id.as_str(), a)).collect();

    for a in &curr.audio_tracks {
        match prev_map.get(a.id.as_str()).copied() {
            None => lines.push(format!(
                "Added audio track `{}` (lane {}, at {}, {:.2}s..{:.2}s).",
                a.id,
                a.lane,
                fmt_sec(a.at, curr.fps),
                a.start_s,
                a.end_s,
            )),
            Some(old) if old != a => lines.push(format!(
                "Modified audio track `{}` (lane {}, at {}, {:.2}s..{:.2}s).",
                a.id,
                a.lane,
                fmt_sec(a.at, curr.fps),
                a.start_s,
                a.end_s,
            )),
            _ => {}
        }
    }
    for a in &prev.audio_tracks {
        if !curr_map.contains_key(a.id.as_str()) {
            lines.push(format!("Removed audio track `{}`.", a.id));
        }
    }
}

fn diff_continuity(prev: &Timeline, curr: &Timeline, lines: &mut Vec<String>) {
    if prev.continuity == curr.continuity {
        return;
    }
    match (&prev.continuity, &curr.continuity) {
        (None, Some(_)) => lines.push("Continuity ledger initialized.".to_owned()),
        (Some(_), None) => lines.push("Continuity ledger cleared.".to_owned()),
        (Some(old), Some(new)) => {
            let mut parts = Vec::new();
            if old.manual_notes != new.manual_notes {
                parts.push("manual_notes edited (authoritative — do not overwrite)".to_owned());
            }
            if old.setting != new.setting {
                parts.push("setting updated".to_owned());
            }
            if old.entities != new.entities {
                parts.push(format!(
                    "entities updated ({} -> {})",
                    old.entities.len(),
                    new.entities.len()
                ));
            }
            if old.state_log != new.state_log {
                parts.push(format!(
                    "state_log updated ({} -> {})",
                    old.state_log.len(),
                    new.state_log.len()
                ));
            }
            if !parts.is_empty() {
                lines.push(format!("Continuity ledger changed: {}.", parts.join("; ")));
            }
        }
        (None, None) => {}
    }
}
