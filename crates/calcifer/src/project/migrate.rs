//! One-shot, undoable project-open migration for legacy retired prompt fields:
//! - Renames `instructions` -> `prompt` (preserving exact text & references/mentions).
//! - Composes legacy MiniMax-H3 `summary`/`beats`/`soundscape`/`music` into canonical single-field
//!   `prompt` + clamped `duration_s` (`5..=15`, emitting a clear overflow warning when > 15s).
//! - Renames `strength` -> `denoise` on models that left the catalog, before their boxes go to another one.
//! - Removes retired keys so migrated boxes render cleanly and subsequent PATCHes never fail
//!   `option_retired`, while keeping loud refusals for all new writes.
use api::error::Error;
use serde_json::{Value, json};

use super::{
    folder::Folder,
    format::{self, PROMPT, canonical, end_trimmed},
    history,
    written::{Boxed, Written},
};

pub(super) mod request_vocab;

pub(super) const MIGRATION_EDIT_TAG: &str = "migration:prompt_v1";
pub(super) const MIGRATION_TIMELINE_V2_TAG: &str = "migration:video_timeline_v2";

const INSTRUCTIONS: &str = "instructions";
const STRENGTH: &str = "strength";
const DENOISE: &str = "denoise";
/// Functions of removed models that re-noised a picture by `strength`, `denoise` since. `request_vocab` reads only the
/// catalog, so a project may be stamped current with the old word in it. Kandinsky 6's `guidance_scale` stays: no video tool
/// offered reads `guidance`.
const DENOISED_BY_STRENGTH: [(&str, &str); 5] =
    [("_/anima", "generate"), ("_/anima", "image"), ("_/moss-image", "image_to_image"), ("_/sdxl", "generate"), ("_/sdxl", "image")];
const LEGACY_H3_FIELDS: [&str; 4] = ["summary", "beats", "soundscape", "music"];
const H3_MIN_DURATION_S: i64 = 5;
const H3_MAX_DURATION_S: i64 = 15;
const H3_DEFAULT_BEAT_DURATION_S: f64 = 15.0;
const H3_SECTION_HEADERS: [&str; 7] = [
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
    "integrated_multimodal_description",
];

pub(super) struct MigrationOutcome {
    pub after: Written,
    pub migrated_names: Vec<String>,
    pub warnings: Vec<String>,
}

/// Runs the project-open migrations on `folder`: legacy prompt fields, legacy v1 `video_timeline`
/// (`Span.segments` -> canonical v2 `Shot`+`Clip`, `cl-1846`), then Diffusers' request words
/// (`request_vocab`, xs-282). Each is zero-op where clean.
pub(super) fn on_open(folder: &Folder) -> Result<Vec<String>, Error> {
    let mut warnings = prompt_fields_on_open(folder)?;
    warnings.extend(video_timeline_v2_on_open(folder)?);
    warnings.extend(request_vocab::on_open(folder)?);
    Ok(warnings)
}

fn has_legacy_v1_timelines(written: &Written) -> bool {
    written.boxes.iter().any(|b| {
        b.get(format::VIDEO_TIMELINE)
            .and_then(|v| v.get("version"))
            .and_then(Value::as_u64)
            == Some(u64::from(strassen_media::timeline::TIMELINE_V1))
    })
}

/// One-shot, undoable project-open migration converting any legacy `version: 1` `video_timeline`
/// (including `Span.segments` / `Span.same`) into canonical v2 `Shot` + `Clip` entries chained
/// with `continue_from` (`carried_frames: 22`, `cl-1846` §6).
fn video_timeline_v2_on_open(folder: &Folder) -> Result<Vec<String>, Error> {
    if !folder.reading_boxes(has_legacy_v1_timelines)?
        || history::has_active_undone_tag(folder, MIGRATION_TIMELINE_V2_TAG)
    {
        return Ok(vec![]);
    }
    let committed = folder.act(|| {
        if history::has_active_undone_tag(folder, MIGRATION_TIMELINE_V2_TAG) {
            return Ok(None);
        }
        let before = folder.written()?;
        let mut after = before.clone();
        let mut migrated = Vec::new();
        let mut warnings = Vec::new();
        for boxed in &mut after.boxes {
            let Some(raw) = boxed.get(format::VIDEO_TIMELINE).cloned() else { continue };
            if raw.get("version").and_then(Value::as_u64)
                != Some(u64::from(strassen_media::timeline::TIMELINE_V1))
            {
                continue;
            }
            match strassen_media::timeline::Timeline::from_value(&raw) {
                Ok(v2) => {
                    if let Ok(encoded) = serde_json::to_value(&v2) {
                        boxed.set(format::VIDEO_TIMELINE, encoded);
                        migrated.push(boxed.name.clone());
                    }
                }
                Err(err) => {
                    warnings.push(format!(
                        "{}: kept legacy v1 video_timeline as-is because automatic v2 upgrade failed ({err}).",
                        boxed.name
                    ));
                }
            }
        }
        if migrated.is_empty() {
            return Ok(Some((None, warnings)));
        }
        after.in_stored_order();
        let names: Vec<&str> = migrated.iter().map(String::as_str).collect();
        let words = format!(
            "Upgraded legacy v1 video timeline to v2 on {}",
            history::listing(&names)
        );
        let entries = history::prepare_system_entry(
            folder,
            words,
            MIGRATION_TIMELINE_V2_TAG,
            &before,
            &after,
        )?;
        folder.replace_written(after)?;
        Ok(Some((entries, warnings)))
    })?;
    let Some((entries, warnings)) = committed else {
        return Ok(vec![]);
    };
    history::committed(folder, entries);
    Ok(warnings)
}

/// Runs the undoable legacy prompt migration when opening `folder`.
/// Zero-op (no write lock, no commit, no history entry) if clean or while a migration Undo is
/// still active on the Redo stack.
fn prompt_fields_on_open(folder: &Folder) -> Result<Vec<String>, Error> {
    if !folder.reading_boxes(has_legacy_fields)?
        || history::has_active_undone_tag(folder, MIGRATION_EDIT_TAG)
    {
        return Ok(vec![]);
    }
    let committed = folder.act(|| {
        if history::has_active_undone_tag(folder, MIGRATION_EDIT_TAG) {
            return Ok(None);
        }
        let before = folder.written()?;
        let mut outcome = migrate_written(&before);
        if outcome.migrated_names.is_empty() {
            return Ok(None);
        }
        outcome.after.in_stored_order();
        let names: Vec<&str> = outcome.migrated_names.iter().map(String::as_str).collect();
        let words = format!("Migrated legacy prompt fields on {}", history::listing(&names));
        let entries = history::prepare_system_entry(
            folder,
            words,
            MIGRATION_EDIT_TAG,
            &before,
            &outcome.after,
        )?;
        folder.replace_written(outcome.after)?;
        Ok(Some((entries, outcome.warnings)))
    })?;
    let Some((entries, warnings)) = committed else {
        return Ok(vec![]);
    };
    history::committed(folder, entries);
    Ok(warnings)
}

pub(super) fn has_legacy_fields(written: &Written) -> bool {
    written.boxes.iter().any(|b| {
        let tool = box_tool(b);
        (LEGACY_H3_FIELDS.iter().any(|f| b.get(f).is_some()) && is_migratable_for_h3(tool))
            || (b.get(INSTRUCTIONS).is_some() && is_migratable_for_instructions(tool))
            || denoised_by_strength(b)
    })
}

fn denoised_by_strength(boxed: &Boxed) -> bool {
    let tool = box_tool(boxed);
    boxed.get(STRENGTH).is_some()
        && boxed.get(DENOISE).is_none()
        && api::builtins::removed(tool).is_some_and(|model| {
            let function = api::target::Published::parse(api::calcifer::node::plain(tool)).ok().and_then(|named| named.function);
            DENOISED_BY_STRENGTH.iter().any(|&(package, name)| package == model.package && Some(name) == function.as_deref())
        })
}

fn is_local_or_internal(tool: &str) -> bool {
    format::made_here(tool) || api::target::written_as_path(tool) || tool.ends_with(".py")
}

fn is_migratable_for_h3(tool: &str) -> bool {
    let t = tool.trim();
    if is_local_or_internal(t) {
        return false;
    }
    t.is_empty()
        || api::calcifer::tool::is_auto(t)
        || LEGACY_H3_FIELDS
            .iter()
            .any(|field| api::builtins::retired_field_reason(t, field).is_some())
}

fn is_migratable_for_instructions(tool: &str) -> bool {
    let t = tool.trim();
    if is_local_or_internal(t) {
        return false;
    }
    t.is_empty()
        || api::calcifer::tool::is_auto(t)
        || api::builtins::retired_field_reason(t, INSTRUCTIONS).is_some()
        || api::builtins::removed(t).is_some()
}

fn box_tool(boxed: &Boxed) -> &str {
    boxed.get("tool").and_then(Value::as_str).unwrap_or("").trim()
}

fn value_has_content(value: Option<&Value>) -> bool {
    match value {
        Some(Value::String(s)) => !s.trim().is_empty(),
        Some(Value::Object(obj)) => {
            obj.get("text").and_then(Value::as_str).is_some_and(|s| !s.trim().is_empty())
                || obj.get("references").and_then(Value::as_array).is_some_and(|a| !a.is_empty())
        }
        _ => false,
    }
}

fn extract_prompt_part(value: &Value, refs: &mut Vec<Value>) -> String {
    match value {
        Value::String(s) => s.trim().to_owned(),
        Value::Object(obj) => {
            if let Some(items) = obj.get("references").and_then(Value::as_array) {
                for item in items {
                    let key = canonical(item);
                    if !refs.iter().any(|existing| canonical(existing) == key) {
                        refs.push(item.clone());
                    }
                }
            }
            obj.get("text").and_then(Value::as_str).map(str::trim).unwrap_or_default().to_owned()
        }
        _ => String::new(),
    }
}

fn format_timestamp_ms(ms: u64) -> String {
    format!("{:02}:{:02}.{:03}", ms / 60_000, (ms % 60_000) / 1_000, ms % 1_000)
}

fn format_seconds(dur: f64) -> String {
    if (dur - dur.round()).abs() < 1e-6 {
        format!("{}", dur.round() as i64)
    } else {
        format!("{dur:.2}").trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

fn starts_with_h3_section_header(text: &str) -> bool {
    let Some(first) = text.lines().find(|line| !line.trim().is_empty()) else { return false };
    let trimmed = first.trim();
    let token = if let Some(rest) = trimmed.strip_prefix('[')
        && let Some(close) = rest.find(']')
    {
        &rest[..close]
    } else if let Some(colon) = trimmed.find(':') {
        &trimmed[..colon]
    } else {
        return false;
    };
    let norm = token.trim().to_ascii_lowercase().replace([' ', '-'], "_");
    H3_SECTION_HEADERS.contains(&norm.as_str())
}

fn leading_shot_tag_end(text: &str) -> Option<usize> {
    let b = text.as_bytes();
    if b.len() < 7 || b[0] != b'[' || !b[1..5].eq_ignore_ascii_case(b"shot") {
        return None;
    }
    let mut j = 5;
    while j < b.len() && matches!(b[j], b' ' | b'\t') { j += 1; }
    let d0 = j;
    while j < b.len() && b[j].is_ascii_digit() { j += 1; }
    (j > d0 && j < b.len() && b[j] == b']').then_some(j + 1)
}

fn format_beat_line(shot_num: usize, start_ms: u64, desc: &str) -> String {
    let ts = format_timestamp_ms(start_ms);
    if let Some(end) = leading_shot_tag_end(desc) {
        let rest = desc[end..].trim_start();
        if rest.get(..3).is_some_and(|h| h.eq_ignore_ascii_case("at ")) {
            desc.to_owned()
        } else if rest.is_empty() {
            format!("{} At {ts}", &desc[..end])
        } else {
            format!("{} At {ts}, {rest}", &desc[..end])
        }
    } else {
        format!("[Shot {shot_num}] At {ts}, {desc}")
    }
}

/// Non-destructively merges `incoming_text` and `incoming_refs` into an existing non-empty
/// `prompt` value without dropping or duplicating content. Returns `(merged, added)` where
/// `added` is `true` iff new text or references were appended.
fn merge_prompt(existing: &Value, incoming_text: &str, incoming_refs: &[Value]) -> (Value, bool) {
    let mut refs = Vec::new();
    let existing_text = extract_prompt_part(existing, &mut refs);
    let refs_before = refs.len();
    for item in incoming_refs {
        let key = canonical(item);
        if !refs.iter().any(|held| canonical(held) == key) {
            refs.push(item.clone());
        }
    }
    let added_refs = refs.len() > refs_before;
    let incoming_trimmed = incoming_text.trim();
    let added_text = !incoming_trimmed.is_empty() && incoming_trimmed != existing_text;
    let merged_text = match (existing_text.is_empty(), added_text) {
        (true, true) => incoming_trimmed.to_owned(),
        (false, true) => format!("{existing_text}\n\n{incoming_trimmed}"),
        _ => existing_text,
    };
    let mut value = if refs.is_empty() {
        Value::String(merged_text)
    } else {
        json!({ "text": merged_text, "references": refs })
    };
    end_trimmed(&mut value);
    (value, added_text || added_refs)
}

pub(super) fn migrate_written(before: &Written) -> MigrationOutcome {
    let mut after = before.clone();
    let (mut migrated_names, mut warnings) = (Vec::new(), Vec::new());
    for boxed in &mut after.boxes {
        let tool = box_tool(boxed).to_owned();
        let denoised = denoised_by_strength(boxed);
        if denoised && let Some(value) = boxed.get(STRENGTH).cloned() {
            boxed.set(DENOISE, value);
            boxed.set(STRENGTH, Value::Null);
        }
        if LEGACY_H3_FIELDS.iter().any(|f| boxed.get(f).is_some()) && is_migratable_for_h3(&tool) {
            migrate_h3_box(boxed, &mut warnings);
            migrated_names.push(boxed.name.clone());
        } else if boxed.get(INSTRUCTIONS).is_some() && is_migratable_for_instructions(&tool) {
            let instr = boxed.get(INSTRUCTIONS).cloned();
            if let Some(existing) = boxed
                .get(PROMPT)
                .filter(|v| value_has_content(Some(v)))
                .cloned()
            {
                if let Some(val) = instr.filter(|v| value_has_content(Some(v))) {
                    let mut instr_refs = Vec::new();
                    let instr_text = extract_prompt_part(&val, &mut instr_refs);
                    let (merged, added) = merge_prompt(&existing, &instr_text, &instr_refs);
                    if added {
                        boxed.set(PROMPT, merged);
                        warnings.push(format!(
                            "{}: already had `prompt`, so legacy `instructions` text was appended to `prompt` to preserve it.",
                            boxed.name,
                        ));
                    }
                }
            } else if let Some(mut val) = instr.filter(|v| value_has_content(Some(v))) {
                end_trimmed(&mut val);
                boxed.set(PROMPT, val);
            }
            boxed.set(INSTRUCTIONS, Value::Null);
            migrated_names.push(boxed.name.clone());
        } else if denoised {
            migrated_names.push(boxed.name.clone());
        }
    }
    MigrationOutcome { after, migrated_names, warnings }
}

fn migrate_h3_box(boxed: &mut Boxed, warnings: &mut Vec<String>) {
    let mut refs = Vec::new();
    let had_summary = value_has_content(boxed.get("summary"));
    let had_instr = value_has_content(boxed.get(INSTRUCTIONS));
    let had_soundscape = value_has_content(boxed.get("soundscape"));
    let had_music = value_has_content(boxed.get("music"));

    let part = |k: &str, refs: &mut Vec<Value>| {
        boxed.get(k).map(|v| extract_prompt_part(v, refs)).unwrap_or_default()
    };
    let summary_txt = part("summary", &mut refs);
    let instr_txt = part(INSTRUCTIONS, &mut refs);
    let soundscape_txt = part("soundscape", &mut refs);
    let music_txt = part("music", &mut refs);

    let (mut beat_lines, mut total_dur_s, mut cumulative_ms, mut has_beats, mut had_beats_content) =
        (Vec::new(), 0.0_f64, 0.0_f64, false, false);
    if let Some(beats) = boxed.get("beats").and_then(Value::as_array)
        && !beats.is_empty()
    {
        has_beats = true;
        for beat in beats {
            let Some(bmap) = beat.as_object() else { continue };
            let dur_s = match bmap.get("duration") {
                Some(v) if !v.is_null() => {
                    v.as_f64().filter(|d| d.is_finite() && *d >= 0.0).unwrap_or(H3_DEFAULT_BEAT_DURATION_S)
                }
                _ => H3_DEFAULT_BEAT_DURATION_S,
            };
            if let Some(desc_val) = bmap.get("description") {
                let refs_before = refs.len();
                let desc = extract_prompt_part(desc_val, &mut refs);
                if !desc.is_empty() || refs.len() > refs_before {
                    had_beats_content = true;
                }
                if !desc.is_empty() {
                    beat_lines.push(format_beat_line(
                        beat_lines.len() + 1,
                        cumulative_ms.round() as u64,
                        &desc,
                    ));
                }
            }
            cumulative_ms += dur_s * 1000.0;
            total_dur_s += dur_s;
        }
    }

    let (lead, combined_lead) = match (summary_txt.is_empty(), instr_txt.is_empty()) {
        (false, false) if summary_txt != instr_txt => {
            (format!("{summary_txt}\n\n{instr_txt}"), true)
        }
        (false, _) => (summary_txt, false),
        (true, false) => (instr_txt, false),
        (true, true) => (String::new(), false),
    };
    let has_other = !beat_lines.is_empty() || !soundscape_txt.is_empty() || !music_txt.is_empty();
    let mut sections = Vec::new();
    if !lead.is_empty() {
        sections.push(if !has_other || starts_with_h3_section_header(&lead) {
            lead
        } else {
            format!("summary:\n{lead}")
        });
    }
    if !beat_lines.is_empty() {
        sections.push(format!("detailed_description:\n{}", beat_lines.join("\n")));
    }
    if !soundscape_txt.is_empty() {
        sections.push(format!("overall_soundscape:\n{soundscape_txt}"));
    }
    if !music_txt.is_empty() {
        sections.push(format!("non_diegetic_music:\n{music_txt}"));
    }

    let composed = sections.join("\n\n");
    if !composed.is_empty() || !refs.is_empty() {
        if let Some(existing) = boxed
            .get(PROMPT)
            .filter(|v| value_has_content(Some(v)))
            .cloned()
        {
            let (merged, added) = merge_prompt(&existing, &composed, &refs);
            if added {
                boxed.set(PROMPT, merged);
                let mut sources = Vec::new();
                if had_summary { sources.push("`summary`"); }
                if had_instr { sources.push("`instructions`"); }
                if had_beats_content { sources.push("`beats`"); }
                if had_soundscape { sources.push("`soundscape`"); }
                if had_music { sources.push("`music`"); }
                warnings.push(format!(
                    "{}: already had `prompt`, so legacy {} text was appended to `prompt` to preserve it.",
                    boxed.name,
                    history::listing(&sources),
                ));
            }
        } else {
            let mut prompt_val = if refs.is_empty() {
                Value::String(composed)
            } else {
                json!({ "text": composed, "references": refs })
            };
            end_trimmed(&mut prompt_val);
            boxed.set(PROMPT, prompt_val);
            if combined_lead {
                warnings.push(format!(
                    "{}: had both legacy `summary` and `instructions`, so both were preserved in `prompt`.",
                    boxed.name,
                ));
            }
        }
    }

    if has_beats && boxed.get("duration_s").is_none_or(Value::is_null) {
        let clamped = (total_dur_s.round() as i64).clamp(H3_MIN_DURATION_S, H3_MAX_DURATION_S);
        boxed.set("duration_s", json!(clamped));
        if total_dur_s > H3_MAX_DURATION_S as f64 {
            let overflow = total_dur_s - H3_MAX_DURATION_S as f64;
            warnings.push(format!(
                "{}: migrated beats totaled {}s ({}s overflow past MiniMax-H3's {H3_MAX_DURATION_S}s single-pass cap), so duration_s was clamped to {H3_MAX_DURATION_S}s.",
                boxed.name,
                format_seconds(total_dur_s),
                format_seconds(overflow),
            ));
        } else if total_dur_s > 0.0 && total_dur_s < H3_MIN_DURATION_S as f64 {
            warnings.push(format!(
                "{}: migrated beats totaled {}s (below MiniMax-H3's {H3_MIN_DURATION_S}s minimum), so duration_s was clamped to {H3_MIN_DURATION_S}s.",
                boxed.name,
                format_seconds(total_dur_s),
            ));
        }
    }

    for retired in LEGACY_H3_FIELDS {
        boxed.set(retired, Value::Null);
    }
    boxed.set(INSTRUCTIONS, Value::Null);
}
