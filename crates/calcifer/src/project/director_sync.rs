//! Pre-turn user-edit and node-local Undo/Redo awareness for Node-Scoped Director Chat
//! (`cl-1846` §5, integrated with `cl-1842` node history scopes).
//!
//! Critical invariant: `history::step` mutates `ops.undone` IN PLACE without incrementing `ops.id`.
//! Therefore [`TimelineSyncCursor`] tracks BOTH `last_seen_op_id` AND
//! `last_seen_undone_uids: BTreeMap<String, i64>` (`uid -> undone.at_ms`), plus the canonical
//! `last_seen_timeline` JSON snapshot and `last_seen_etag` fallback.
use std::collections::{BTreeMap, BTreeSet};

use api::{calcifer::project::TimelineSyncCursor, error::Error};
use serde_json::{Value, json};
use strassen_media::timeline::{Timeline, name_key};

use super::{
    folder::Folder,
    format::VIDEO_TIMELINE,
    history::{self, NodeHistoryEntry},
    nodes,
    timeline_diff, timeline_plan,
};

/// Maximum project boxes listed in the compact per-turn asset inventory.
const MAX_LISTED_ASSETS: usize = 80;

/// Result of computing the pre-turn synchronization state for one Director Chat turn.
#[derive(Clone, Debug)]
pub(super) struct SyncReport {
    /// Text block injected into `Turn.told` before the user's message.
    pub told: String,
    /// True when no timeline/history changes occurred since `prev_cursor`.
    pub unchanged: bool,
    /// Newly undone AI edits detected since `prev_cursor`.
    pub undone_ai_edits: Vec<NodeHistoryEntry>,
    /// Previously undone AI edits that were redone since `prev_cursor`.
    pub redone_ai_edits: Vec<NodeHistoryEntry>,
    /// New standing manual user edits since `prev_cursor`.
    pub manual_user_edits: Vec<NodeHistoryEntry>,
    /// Manual user edits newly undone since `prev_cursor`.
    pub undone_manual_edits: Vec<NodeHistoryEntry>,
    /// Semantic diff lines between `prev_cursor.last_seen_timeline` and current timeline.
    pub diff_lines: Vec<String>,
}

/// Read the canonical `video_timeline` v2 value (upgrading v1 in memory if present).
fn canonical_timeline(raw: Option<&Value>) -> (Option<Timeline>, Option<Value>) {
    let Some(raw) = raw.filter(|v| !v.is_null()) else {
        return (None, None);
    };
    match Timeline::from_value(raw) {
        Ok(tl) => {
            let val = serde_json::to_value(&tl).ok();
            (Some(tl), val)
        }
        Err(_) => (None, Some(raw.clone())),
    }
}

/// Snapshot the video node's current history cursor and canonical timeline at turn completion.
pub(super) fn snapshot_cursor(
    folder: &Folder,
    box_id: &str,
    current_name: &str,
) -> Result<TimelineSyncCursor, Error> {
    let (etag, raw_timeline) = folder.reading_boxes(|written| {
        let held = written
            .boxes
            .iter()
            .find(|b| !box_id.is_empty() && b.id == box_id)
            .or_else(|| written.get(current_name));
        held.map(|b| (b.etag(), b.get(VIDEO_TIMELINE).cloned()))
            .unwrap_or_default()
    })?;
    let (_, canonical_val) = canonical_timeline(raw_timeline.as_ref());
    let entries = history::node_entries(folder, box_id, current_name);
    let last_seen_op_id = entries.iter().map(|e| e.number).max().unwrap_or(0);
    let last_seen_undone_uids: BTreeMap<String, i64> = entries
        .iter()
        .filter_map(|e| e.undone.as_ref().map(|u| (e.uid.clone(), u.at_ms)))
        .collect();
    Ok(TimelineSyncCursor {
        last_seen_op_id,
        last_seen_undone_uids,
        last_seen_timeline: match timeline_plan::state(folder, box_id, current_name)? {
            None => canonical_val,
            state => state,
        },
        last_seen_etag: etag,
    })
}

/// Compact list of project boxes (`<Name> (kind, duration_s?)`) so Qwen-4 knows immediately which
/// `<Character>`, `<Image>`, `<Video>`, and `<Audio>` assets exist before asking questions.
pub(super) fn project_asset_inventory(folder: &Folder, focused_box_id: &str) -> Result<String, Error> {
    let snap = folder.node_snapshot()?;
    let mut items = Vec::new();
    for boxed in snap.written.boxes.iter().take(MAX_LISTED_ASSETS) {
        let view = nodes::view(boxed, &snap.lock, folder);
        let dur = snap
            .lock
            .asset(&boxed.name)
            .and_then(|a| a.latest_succeeded())
            .and_then(|v| v.main())
            .and_then(|sha| snap.lock.files.get(sha))
            .map(|f| f.lasts_ms())
            .filter(|&ms| ms > 0)
            .map(|ms| format!(", {:.1}s", (ms as f64) / 1000.0))
            .unwrap_or_default();
        let focused = if !focused_box_id.is_empty() && boxed.id == focused_box_id {
            ", THIS ONE"
        } else {
            ""
        };
        items.push(format!("<{}> ({}{}{})", boxed.name, view.kind, dur, focused));
    }
    let more = snap.written.boxes.len().saturating_sub(MAX_LISTED_ASSETS);
    if items.is_empty() {
        return Ok("[Project Assets: none]".to_owned());
    }
    let suffix = if more > 0 {
        format!(", and {more} more (call list_boxes to inspect)")
    } else {
        String::new()
    };
    Ok(format!("[Project Assets: {}{suffix}]", items.join(", ")))
}

/// Whom a shot takes over from another as `edit_video_timeline` is asked for it, so that the chat can keep it; any other reference as it's kept.
fn as_asked(one: &strassen_media::timeline::ShotRef) -> Value {
    let strassen_media::timeline::ShotRef::ShotFrame { shot_id, selector, place, .. } = one else { return json!(one) };
    match one.whom() {
        Some((name, looks)) => json!({"target": format!("<{shot_id}:{}>", selector.selector_text()), "name": name, "looks": looks, "role": if *place { "background" } else { "character" }}),
        None => json!(one),
    }
}

/// Format current `video_timeline` into a compact LLM-friendly JSON object with readable seconds
/// metadata alongside the canonical v2 schema.
fn timeline_context_json(
    tl: Option<&Timeline>,
    raw: Option<&Value>,
    rendered_shots: &BTreeSet<String>,
) -> String {
    match tl {
        Some(tl) => {
            let fps = tl.fps.as_f64();
            let summary = json!({
                "version": tl.version,
                "fps": tl.fps,
                "frames": tl.frames,
                "total_duration_s": (f64::from(tl.frames) / fps * 100.0).round() / 100.0,
                "shots": tl.shots.iter().map(|s| json!({
                    "id": s.id,
                    "label": s.label,
                    "duration_s": (f64::from(s.frames) / fps * 100.0).round() / 100.0,
                    "frames": s.frames,
                    "prompt": s.prompt,
                    "continue_from": s.continue_from,
                    "refs": s.refs.iter().map(as_asked).collect::<Vec<_>>(),
                    "keyframes": s.keyframes,
                    "edit_mode": s.edit_mode,
                    "hear_source_audio": s.hear_source_audio,
                    "generate_audio": s.generate_audio,
                    "has_take": rendered_shots.contains(&name_key(&s.id)),
                })).collect::<Vec<_>>(),
                "clips": tl.clips.iter().map(|c| json!({
                    "id": c.id,
                    "shot_id": c.shot_id,
                    "track": c.track,
                    "at_s": (f64::from(c.at) / fps * 100.0).round() / 100.0,
                    "in_s": (f64::from(c.start) / fps * 100.0).round() / 100.0,
                    "out_s": (f64::from(c.end) / fps * 100.0).round() / 100.0,
                    "audio_mode": c.audio_mode,
                })).collect::<Vec<_>>(),
                "edit_sources": tl.edit_sources.iter().map(|e| json!({
                    "id": e.id,
                    "source": e.source_mention.as_deref().unwrap_or(&e.sha256),
                    "at_s": (f64::from(e.at) / fps * 100.0).round() / 100.0,
                    "in_s": (f64::from(e.start) / fps * 100.0).round() / 100.0,
                    "out_s": (f64::from(e.end) / fps * 100.0).round() / 100.0,
                    "retain_audio": e.retain_audio,
                })).collect::<Vec<_>>(),
                "audio_tracks": tl.audio_tracks.iter().map(|a| json!({
                    "id": a.id,
                    "lane": a.lane,
                    "source": a.source_mention.as_deref().unwrap_or(&a.sha256),
                    "at_s": (f64::from(a.at) / fps * 100.0).round() / 100.0,
                    "in_s": a.start_s,
                    "out_s": a.end_s,
                    "feed_to_model": a.feed_to_model,
                    "muted": a.muted,
                })).collect::<Vec<_>>(),
                "continuity": tl.continuity,
            });
            serde_json::to_string_pretty(&summary).unwrap_or_else(|_| "{}".to_owned())
        }
        None => match raw.filter(|v| !v.is_null()) {
            Some(v) => serde_json::to_string_pretty(v).unwrap_or_else(|_| "null".to_owned()),
            None => "null (empty timeline — no shots yet)".to_owned(),
        },
    }
}

/// Compute the `[Node Timeline Sync]` block injected into `Turn.told` before Qwen-4's next turn.
pub(super) fn build_sync_block(
    folder: &Folder,
    box_id: &str,
    current_name: &str,
    prev_cursor: Option<&TimelineSyncCursor>,
) -> Result<SyncReport, Error> {
    let (current_etag, raw_timeline) = folder.reading_boxes(|written| {
        let held = written
            .boxes
            .iter()
            .find(|b| !box_id.is_empty() && b.id == box_id)
            .or_else(|| written.get(current_name));
        held.map(|b| (b.etag(), b.get(VIDEO_TIMELINE).cloned()))
            .unwrap_or_default()
    })?;
    let (curr_tl, _) = canonical_timeline(raw_timeline.as_ref());
    let rendered_shots: BTreeSet<String> = folder
        .reading_lock(|lock| {
            lock.asset(current_name)
                .map(|asset| {
                    asset
                        .films
                        .iter()
                        .filter(|film| !film.is_failed())
                        .filter_map(|film| film.of_shot.as_ref().map(|of| name_key(&of.shot)))
                        .collect()
                })
                .unwrap_or_default()
        })?;
    let assets_line = project_asset_inventory(folder, box_id)?;
    let scope = history::node_scope(box_id, current_name);

    let Some(cursor) = prev_cursor else {
        let body = format!(
            "[Node Timeline Sync — Initial State | node: <{current_name}> | scope: {scope}]\n{assets_line}\nCurrent video_timeline:\n{}",
            timeline_context_json(curr_tl.as_ref(), raw_timeline.as_ref(), &rendered_shots),
        );
        return Ok(SyncReport {
            told: body,
            unchanged: false,
            undone_ai_edits: Vec::new(),
            redone_ai_edits: Vec::new(),
            manual_user_edits: Vec::new(),
            undone_manual_edits: Vec::new(),
            diff_lines: Vec::new(),
        });
    };

    let entries = history::node_entries(folder, box_id, current_name);
    let mut undone_ai_edits = Vec::new();
    let mut redone_ai_edits = Vec::new();
    let mut manual_user_edits = Vec::new();
    let mut undone_manual_edits = Vec::new();

    for entry in entries {
        match (&entry.undone, entry.is_chat) {
            (Some(u), true) => {
                if cursor.last_seen_undone_uids.get(&entry.uid) != Some(&u.at_ms) {
                    undone_ai_edits.push(entry);
                }
            }
            (None, true) => {
                if cursor.last_seen_undone_uids.contains_key(&entry.uid) {
                    redone_ai_edits.push(entry);
                }
            }
            (None, false) => {
                if entry.number > cursor.last_seen_op_id {
                    manual_user_edits.push(entry);
                }
            }
            (Some(u), false) => {
                if cursor.last_seen_undone_uids.get(&entry.uid) != Some(&u.at_ms) {
                    undone_manual_edits.push(entry);
                }
            }
        }
    }

    let (prev_tl, _) = canonical_timeline(cursor.last_seen_timeline.as_ref());
    let mut semantic = timeline_diff::diff(prev_tl.as_ref(), curr_tl.as_ref());
    // When the previous turn observed an empty timeline (e.g., right after Undo) and the user both
    // Redid an earlier timeline and manually edited it before this turn, diff against the earliest
    // manual edit's `before` snapshot so Qwen-4 sees the exact post-Redo manual changes instead of
    // only "Timeline initialized".
    if prev_tl.is_none()
        && !redone_ai_edits.is_empty()
        && let Some(before_val) = manual_user_edits
            .iter()
            .find_map(|e| e.video_timeline_before.as_ref())
    {
        let (manual_before_tl, _) = canonical_timeline(Some(before_val));
        if manual_before_tl.is_some() {
            let post_redo = timeline_diff::diff(manual_before_tl.as_ref(), curr_tl.as_ref());
            if !post_redo.is_empty() {
                semantic = post_redo;
            }
        }
    }
    let etag_changed = current_etag != cursor.last_seen_etag;

    if !etag_changed
        && undone_ai_edits.is_empty()
        && redone_ai_edits.is_empty()
        && manual_user_edits.is_empty()
        && undone_manual_edits.is_empty()
        && semantic.is_empty()
    {
        return Ok(SyncReport {
            told: format!("[Node Timeline Sync: unchanged since your last turn]\n{assets_line}"),
            unchanged: true,
            undone_ai_edits,
            redone_ai_edits,
            manual_user_edits,
            undone_manual_edits,
            diff_lines: Vec::new(),
        });
    }

    let mut out = String::new();
    out.push_str(&format!(
        "[Node Timeline Sync | node: <{current_name}> | scope: {scope}]\n"
    ));
    out.push_str("Changes occurred on this video node since your previous turn:\n");

    if !undone_ai_edits.is_empty() {
        for entry in &undone_ai_edits {
            let tag = entry
                .edits
                .iter()
                .find(|t| t.starts_with("director_chat:"))
                .map(|t| format!(" ({t})"))
                .unwrap_or_default();
            out.push_str(&format!(
                "- USER UNDO of your earlier edit{tag}: \"{}\"\n",
                entry.words
            ));
        }
        out.push_str(
            "IMPORTANT: Do NOT re-apply these reverted changes unless the user explicitly asks.\n",
        );
    }

    for entry in &redone_ai_edits {
        out.push_str(&format!(
            "- USER REDO of your earlier edit: \"{}\"\n",
            entry.words
        ));
    }

    for entry in &manual_user_edits {
        let fields = if entry.touched_fields.is_empty() {
            String::new()
        } else {
            format!(" [fields: {}]", entry.touched_fields.join(", "))
        };
        out.push_str(&format!(
            "- MANUAL USER EDIT ({}): \"{}\"{fields}\n",
            entry.by.via, entry.words
        ));
    }

    for entry in &undone_manual_edits {
        out.push_str(&format!(
            "- USER UNDO of a manual edit: \"{}\"\n",
            entry.words
        ));
    }

    if etag_changed
        && undone_ai_edits.is_empty()
        && redone_ai_edits.is_empty()
        && manual_user_edits.is_empty()
        && undone_manual_edits.is_empty()
    {
        out.push_str("- Timeline changed externally or via replica sync.\n");
    }

    if !semantic.is_empty() {
        out.push_str("Semantic diff since your last turn:\n");
        for line in &semantic.lines {
            out.push_str(&format!("  * {line}\n"));
        }
    }

    out.push_str(&format!("{assets_line}\n"));
    out.push_str("Current video_timeline (authoritative):\n");
    out.push_str(&timeline_context_json(
        curr_tl.as_ref(),
        raw_timeline.as_ref(),
        &rendered_shots,
    ));

    Ok(SyncReport {
        told: out,
        unchanged: false,
        undone_ai_edits,
        redone_ai_edits,
        manual_user_edits,
        undone_manual_edits,
        diff_lines: semantic.lines,
    })
}
