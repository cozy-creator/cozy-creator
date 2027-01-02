//! What H3's text encoder is told: the author's text, with the parts it lacks inserted. Headers get
//! upstream's form and `<Picture N>` and the like their slot's number; everything else stays as
//! written, line breaks too.
//!
//! Upstream: `MiniMaxAI/MiniMax-H3@12253298adb81e36757eabebb81d2ba1c0cc70cc`,
//! `docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md` (text, first and last frames) and
//! `docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md` (references, six sections). Headers in brackets,
//! such as `[summary]`, are Cozy's own shorthand; starter and saved projects have them.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use cozy_plugin_spec::h3_sections::{REF2VA_SECTIONS, parse_section_line};

use crate::ref2va::{
    H3_MAX_AUDIO_REFERENCES, H3_MAX_IMAGE_REFERENCES, H3_MAX_REFERENCES, H3_MAX_VIDEO_REFERENCES,
    RefKind,
};

/// Verbatim upstream I2VA first-frame instruction (`VIDEO_PROMPT_WRITING_GUIDE_base_en.md` §2.1).
pub const I2VA_ALIGNMENT_INSTRUCTION: &str = crate::assets::I2VA_ALIGNMENT_INSTRUCTION;

pub const KEEP_LOOK_RETENTION: &str = "fully_preserved - keep the look shown in the reference.";

/// What a picture of who comes back gives the take, and what's kept of it: upstream's own way to take the looks from a picture and what they do
/// from elsewhere ("whose appearance comes from <Picture 1> and whose walking motion comes from <Video 1>", ref guide). Shown as any other
/// reference, they come back in the pose of the picture, and with a cut.
const RETURNS_SOMEBODY: (&str, &str) = (
    "the person whose appearance comes from {slot} and whose pose and actions come from [Shot 1]",
    "fully_preserved - the person's identity, face, hair and clothing are retained, with the pose and actions newly set by [Shot 1].",
);
const RETURNS_PLACE: (&str, &str) = ("the place in {slot}", "fully_preserved - the place's walls, furniture and larger things are retained.");

const REF2VA_TASKS: [&str; 6] = [
    "video editing",
    "video continuation",
    "keyframe completion",
    "reference generation",
    "audio reuse",
    "audio reference",
];

/// What the maker of Motion Transfer v2.0 has every text end its shots with, but for a sentence that asks for each subject's looks on
/// screens, photographs and in reflections: H3 hung pictures of them on an empty wall and made a copy of a second person (cr-804).
const MOTION_TRANSFER_CLOSING: &str = include_str!("motion_transfer_closing.txt");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptReferenceKind {
    Character,
    Prop,
    Background,
    /// Untyped image reference (`asset_type` omitted or generic); uses neutral `"subject"`
    /// wording instead of falsely labeling a set/environment or prop photo as `"character"`.
    Subject,
    Audio,
    Video,
    /// Aligned edit plate (`qwen_sees_plate == false`); packed last and never named `<Video N>`.
    AnchorVideo,
    /// The clip of an edit whose LoRA takes it as a reference: `<Video 1>`.
    SourceVideo,
    /// Soft set/layout picture (`attribute_transfer`, read at 512 px).
    WorldState,
    /// Edit target image (`role == "edit"`); uses `partially_preserved` while applying edits.
    EditImage,
}

impl PromptReferenceKind {
    #[inline]
    pub const fn ref_kind(self) -> RefKind {
        match self {
            Self::Audio => RefKind::Audio,
            Self::Video | Self::AnchorVideo | Self::SourceVideo => RefKind::Video,
            _ => RefKind::Image,
        }
    }

    #[inline]
    pub const fn slot_kind(self) -> &'static str {
        match self {
            Self::Audio => "audio",
            Self::Video | Self::AnchorVideo | Self::SourceVideo => "video",
            _ => "picture",
        }
    }

    #[inline]
    pub const fn role_name(self) -> &'static str {
        match self {
            Self::Character => "character",
            Self::Prop => "prop",
            Self::Background => "background",
            Self::Subject => "subject",
            Self::Audio => "audio",
            Self::Video => "video",
            Self::AnchorVideo => "anchor_video",
            Self::SourceVideo => "source_video",
            Self::WorldState => "world_state",
            Self::EditImage => "edit_image",
        }
    }

    pub fn from_image_asset_type(asset_type: &str, follow_loose: bool) -> Self {
        if follow_loose {
            return Self::WorldState;
        }
        match asset_type.trim().to_ascii_lowercase().as_str() {
            "character" | "person" => Self::Character,
            "prop" | "object" => Self::Prop,
            "environment" | "background" | "scene" | "location" | "set" => Self::Background,
            "world_state" | "world-state" | "world state" | "layout" => Self::WorldState,
            "" | "subject" | "reference" | "image" => Self::Subject,
            _ => Self::Subject,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptReference {
    pub name: String,
    pub kind: PromptReferenceKind,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub use_audio: bool,
    #[serde(default)]
    pub has_voice: bool,
    #[serde(default)]
    pub source_index: Option<usize>,
    #[serde(default)]
    pub voice_owner: Option<String>,
    /// A picture out of the take that's going on: whom it shows comes back into it. It gives their looks and nothing of what they do.
    #[serde(default)]
    pub returns: bool,
}

impl PromptReference {
    pub fn new(name: impl Into<String>, kind: PromptReferenceKind) -> Self {
        Self {
            name: name.into(),
            kind,
            description: String::new(),
            use_audio: false,
            has_voice: false,
            source_index: None,
            voice_owner: None,
            returns: false,
        }
    }

    pub fn with_description(mut self, d: impl Into<String>) -> Self { self.description = d.into(); self }
    pub fn with_use_audio(mut self, use_audio: bool) -> Self { self.use_audio = use_audio; self }
    pub fn with_voice(mut self, has_voice: bool) -> Self { self.has_voice = has_voice; self }
    pub fn with_source_index(mut self, index: usize) -> Self { self.source_index = Some(index); self }
    pub fn with_voice_owner(mut self, owner: impl Into<String>) -> Self { self.voice_owner = Some(owner.into()); self }
    pub fn with_returns(mut self, returns: bool) -> Self { self.returns = returns; self }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentCallOptions {
    pub forced: BTreeSet<String>,
    pub keyframes: bool,
    pub continues: bool,
    /// The take that's gone on from shows who's heard, so a sound needs no picture beside it.
    pub picked_up: bool,
    /// When `false`, drop `<Audio N>` refs, suppress `<Audio N>` slot synthesis / `audio reuse` /
    /// `audio reference` task tags, and suppress unmatched `<Audio N>` warnings.
    pub allow_audio_conditioning: bool,
    /// When `false` (`generate_audio == false`), suppress unmatched `<Audio N>` warnings when no
    /// audio reference is attached.
    pub generate_audio: bool,
}

impl Default for SegmentCallOptions {
    fn default() -> Self {
        Self {
            forced: BTreeSet::new(),
            keyframes: false,
            continues: false,
            picked_up: false,
            allow_audio_conditioning: true,
            generate_audio: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentCall {
    pub prompt: String,
    pub references: Vec<PromptReference>,
    pub warnings: Vec<String>,
}

/// Canonical match key: lowercase, `_` and `-` folded to space, whitespace collapsed.
pub fn name_key(name: &str) -> String {
    name.replace(['_', '-'], " ").split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// Deduplicate reference names by [`name_key`], renaming collisions (`<Bob>` -> `<Bob 2>`).
pub fn unique_names(references: &mut [PromptReference]) -> Vec<String> {
    let (mut taken, mut warnings) = (BTreeSet::new(), Vec::new());
    for r in references.iter_mut() {
        let orig = r.name.clone();
        let (mut cand, mut n) = (orig.clone(), 1usize);
        while taken.contains(&name_key(&cand)) {
            n += 1;
            cand = format!("{orig} {n}");
        }
        if n > 1 {
            warnings.push(format!(
                "two references are named <{orig}>: <{orig}> means the first, and the other is <{cand}>"
            ));
            r.name = cand.clone();
        }
        taken.insert(name_key(&cand));
    }
    warnings
}

/// True when the first non-empty line starts with a canonical H3 section header.
pub fn starts_with_section_header(text: &str) -> bool {
    text.split('\n')
        .find(|l| !l.trim().is_empty())
        .and_then(|l| parse_section_line(l.strip_suffix('\r').unwrap_or(l)))
        .is_some()
}

/// Normalize Cozy `[section]` shorthand and `integrated_multimodal_description:` into canonical
/// Ref2VA `<section>:` headers without touching `[Shot N]` / `[task]` tags.
pub fn normalize_prompt_headers(text: &str) -> String {
    rewrite_headers(after_alignment_instruction(text).unwrap_or(text), false)
}

/// Return the highest `[Shot N]` number present in `text`, defaulting to `1`.
pub fn final_shot_index(text: &str) -> usize {
    let (bytes, mut max_shot, mut i) = (text.as_bytes(), 1usize, 0);
    while i + 6 < bytes.len() {
        if bytes[i] == b'[' && bytes[i + 1..i + 5].eq_ignore_ascii_case(b"shot") {
            let mut j = i + 5;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t' | b'\r' | b'\n') { j += 1; }
            let d0 = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() { j += 1; }
            if j > d0 && j < bytes.len() && bytes[j] == b']' {
                if let Ok(n) = text[d0..j].parse::<usize>() { max_shot = max_shot.max(n); }
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    max_shot
}

/// Verbatim upstream keyframe alignment instruction (`VIDEO_PROMPT_WRITING_GUIDE_base_en.md` §2.1).
pub fn keyframe_alignment_instruction(
    has_first_frame: bool,
    has_last_frame: bool,
    final_shot: usize,
    duration_s: f64,
) -> Option<String> {
    let n = final_shot.max(1);
    let dur = if duration_s.is_finite() && duration_s > 0.0 { duration_s } else { 5.0 };
    match (has_first_frame, has_last_frame) {
        (false, false) => None,
        (true, false) => Some(I2VA_ALIGNMENT_INSTRUCTION.to_owned()),
        (true, true) => Some(format!(
            "How the reference pictures align with the target video \u{2014} \
             Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; \
             Picture 2 (from Shot {n}) aligns with the {dur:.2}-second mark of the target video."
        )),
        (false, true) => Some(format!(
            "How the reference pictures align with the target video \u{2014} \
             <Picture 1> (from [Shot {n}]) aligns with the {dur:.2}-second mark of the target video."
        )),
    }
}

/// Final text passed to H3's Qwen3-VL encoder: appends `non_diegetic_music` `N/A` when absent
/// (guarding against invented background score per `VIDEO_PROMPT_WRITING_GUIDE_base_en.md` §4.7).
pub fn encoder_prompt(is_fl2va: bool, prompt: &str) -> String {
    if prompt.to_ascii_lowercase().contains("non_diegetic_music")
        || parse_sections(prompt).contains_key("non_diegetic_music")
    {
        return prompt.to_owned();
    }
    let line = if is_fl2va { "non_diegetic_music: N/A" } else { "non_diegetic_music:\nN/A" };
    let trimmed = prompt.trim_end();
    if trimmed.is_empty() { line.to_owned() } else { format!("{trimmed}\n\n{line}") }
}

/// Deterministically enforce silent audio sections (`overall_soundscape: N/A` and
/// `non_diegetic_music: N/A`) when MiniMax-H3 is not generating target audio and has no active
/// locked source audio (`generate_audio == false` without active locked audio), stripping dangling
/// soundtrack-copy / `<Audio N>` directives so the joint A/V DiT does not hallucinate speech,
/// lip-sync, or background music (`cr-609`, `cr-611`).
pub fn enforce_silent_audio_sections(is_fl2va: bool, prompt: &str) -> String {
    if is_fl2va {
        let mut kept: Vec<String> = Vec::new();
        let mut skipping_audio_sec = false;
        for line in prompt.lines() {
            if let Some(p) = parse_section_line(line) {
                skipping_audio_sec =
                    matches!(p.canonical, "overall_soundscape" | "non_diegetic_music");
                if skipping_audio_sec {
                    continue;
                }
            }
            if !skipping_audio_sec {
                kept.push(line.to_owned());
            }
        }
        let body = kept.join("\n");
        let trimmed = body.trim_end();
        return if trimmed.is_empty() {
            "overall_soundscape: N/A\n\nnon_diegetic_music: N/A".to_owned()
        } else {
            format!("{trimmed}\n\noverall_soundscape: N/A\n\nnon_diegetic_music: N/A")
        };
    }

    let sections = parse_sections(prompt);
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    for name in ["subject_definitions", "retention_analysis"] {
        if let Some(&span) = sections.get(name) {
            let raw = &prompt[span.body_start..span.body_end];
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let lines: Vec<&str> = trimmed.lines().collect();
                let kept: Vec<&str> = lines
                    .iter()
                    .copied()
                    .filter(|l| !is_standalone_audio_copy_line(l))
                    .collect();
                if kept.len() != lines.len() {
                    if kept.iter().all(|l| l.trim().is_empty()) {
                        edits.push((span.header_start, span.body_end, String::new()));
                    } else {
                        let rel = raw.find(trimmed).unwrap_or(0);
                        edits.push((
                            span.body_start + rel,
                            span.body_start + rel + trimmed.len(),
                            kept.join("\n"),
                        ));
                    }
                }
            }
        }
    }
    if let Some(&span) = sections.get("summary") {
        let raw = &prompt[span.body_start..span.body_end];
        let trimmed = raw.trim();
        let cleaned = strip_audio_tasks_from_summary(trimmed);
        if cleaned != trimmed {
            let rel = raw.find(trimmed).unwrap_or(0);
            edits.push((
                span.body_start + rel,
                span.body_start + rel + trimmed.len(),
                cleaned,
            ));
        }
    }
    for name in ["overall_soundscape", "non_diegetic_music"] {
        if let Some(&span) = sections.get(name) {
            let raw = &prompt[span.body_start..span.body_end];
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                edits.push((span.body_start, span.body_start, "\nN/A".to_owned()));
            } else if !trimmed.eq_ignore_ascii_case("N/A") {
                let rel = raw.find(trimmed).unwrap_or(0);
                edits.push((
                    span.body_start + rel,
                    span.body_start + rel + trimmed.len(),
                    "N/A".to_owned(),
                ));
            }
        }
    }
    edits.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    let mut out = prompt.to_owned();
    for (start, end, rep) in edits {
        out.replace_range(start..end, &rep);
    }
    fill_sections(&out, &[("overall_soundscape", "N/A"), ("non_diegetic_music", "N/A")])
}

fn is_standalone_audio_copy_line(line: &str) -> bool {
    let trimmed = line.trim_start_matches([' ', '\t', '-', '*']);
    if let Some((inner, _)) = leading_mention(trimmed)
        && parse_media_label(&name_key(inner)).is_some_and(|(k, _)| k == "audio")
    {
        return true;
    }
    copies_the_clips_sound(line)
}

/// Whether a line is about nothing but the sound of the clip that's edited.
fn copies_the_clips_sound(line: &str) -> bool {
    let lower = line.trim_start_matches([' ', '\t', '-', '*']).to_ascii_lowercase();
    lower.starts_with("soundtrack of the guide plate:")
        || lower.starts_with("the synchronized soundtrack of the guide plate")
        || lower.starts_with("synchronized soundtrack of the guide plate:")
}

fn strip_audio_tasks_from_summary(summary: &str) -> String {
    let trimmed = summary.trim();
    let Some((inside, rest)) = trimmed.strip_prefix('[').and_then(|r| r.split_once(']')) else {
        return summary.to_owned();
    };
    if inside.contains('\n') || !has_summary_tasks(trimmed) {
        return summary.to_owned();
    }
    let kept: Vec<&str> = inside
        .split('+')
        .map(str::trim)
        .filter(|t| !t.eq_ignore_ascii_case("audio reuse") && !t.eq_ignore_ascii_case("audio reference"))
        .collect();
    if kept.is_empty() {
        return rest.trim_start().to_owned();
    }
    let tag = kept.join(" + ");
    if rest.trim().is_empty() {
        format!("[{tag}]")
    } else {
        format!("[{tag}]{rest}")
    }
}

/// Format a base T2VA/I2VA/FL2VA/L2VA prompt per upstream base guide (never forcing
/// `overall_soundscape: N/A`, always guarding `non_diegetic_music: N/A`).
pub fn fl2va_prompt(
    text: &str,
    has_first_frame: bool,
    has_last_frame: bool,
    duration_s: f64,
) -> String {
    let stripped = rewrite_headers(&without_reference_sections(text), true);
    let rest = after_alignment_instruction(&stripped).unwrap_or(stripped.trim());
    let body = if rest.is_empty() || has_imd_header(rest) || starts_with_base_audio_header(rest) {
        rest.to_owned()
    } else {
        format!("integrated_multimodal_description: {rest}")
    };
    let inst_owned = keyframe_alignment_instruction(
        has_first_frame,
        has_last_frame,
        final_shot_index(rest),
        duration_s,
    );
    let combined = match (inst_owned, body.is_empty()) {
        (Some(inst), true) => inst,
        (Some(inst), false) => format!("{inst}\n\n{body}"),
        (None, _) => body,
    };
    encoder_prompt(true, &combined)
}

/// Shorthand for [`fl2va_prompt`] without keyframes (T2VA).
pub fn fl2va_text(text: &str) -> String {
    fl2va_prompt(text, false, false, 0.0)
}

/// Bind prompt references deterministically to H3 tensor slots (`<Picture N>` / `<Video N>` /
/// `<Audio N>`) and synthesize the canonical 6-section Ref2VA prompt (or base prompt when no
/// visual references remain).
pub fn segment_call(
    text: &str,
    references: &[PromptReference],
    options: &SegmentCallOptions,
) -> SegmentCall {
    use PromptReferenceKind as K;

    let allow_audio = options.allow_audio_conditioning;
    let filtered_refs: Vec<PromptReference>;
    let effective_refs: &[PromptReference] = if allow_audio {
        references
    } else {
        filtered_refs = references
            .iter()
            .filter(|r| r.kind != K::Audio)
            .cloned()
            .map(|mut r| {
                r.use_audio = false;
                r.has_voice = false;
                r
            })
            .collect();
        &filtered_refs
    };

    let index = RefIndex::new(effective_refs);
    if index.pool.is_empty() {
        return SegmentCall { prompt: fl2va_text(text), references: Vec::new(), warnings: Vec::new() };
    }

    let (mut unmatched, mut unmatched_seen, mut warnings, mut named) =
        (Vec::new(), BTreeSet::new(), Vec::new(), BTreeSet::new());
    for (_, _, inner) in find_mentions(text) {
        if let Some(idx) = index.lookup(inner) {
            named.insert(index.pool[idx].name.clone());
        } else if let Some((kind, _)) = parse_media_label(&name_key(inner))
            && ((allow_audio && options.generate_audio) || kind != "audio")
        {
            let full = format!("<{inner}>");
            if unmatched_seen.insert(full.clone()) { unmatched.push(full); }
        }
    }
    if !unmatched.is_empty() {
        warnings.push(format!("{} match no reference; left as written.", unmatched.join(", ")));
    }

    let active_owner_keys: BTreeSet<String> = named
        .union(&options.forced)
        .map(|s| name_key(s))
        .collect();
    for r in &index.pool {
        if let Some(ref owner) = r.voice_owner {
            if let Some(owner_idx) = index.lookup(owner) {
                if active_owner_keys.contains(&name_key(&index.pool[owner_idx].name)) {
                    named.insert(r.name.clone());
                }
            } else {
                warnings.push(format!(
                    "audio reference <{}> sets voice_owner={owner:?}, which matches no reference.",
                    r.name
                ));
            }
        }
    }

    let mut used: Vec<PromptReference> = index
        .pool
        .iter()
        .filter(|r| named.contains(&r.name) || options.forced.contains(&r.name))
        .cloned()
        .collect();
    used.sort_by_key(|r| r.kind == K::AnchorVideo);

    let (used, left) = within_limits(&used);
    if !left.is_empty() {
        let dropped: Vec<String> = left.iter().map(|r| format!("<{}>", r.name)).collect();
        warnings.push(format!(
            "H3 takes at most {H3_MAX_IMAGE_REFERENCES} pictures, {H3_MAX_VIDEO_REFERENCES} videos, \
             {H3_MAX_AUDIO_REFERENCES} sounds, so it goes without {}.",
            dropped.join(", ")
        ));
    }
    if used.is_empty() || !options.picked_up && used.iter().all(|r| r.kind == K::Audio) {
        warnings.push(if used.is_empty() {
            "Prompt names none of the shot's references, so it renders without them.".to_owned()
        } else {
            "Prompt names only audio and no picture, so it renders without references.".to_owned()
        });
        return SegmentCall { prompt: fl2va_text(text), references: Vec::new(), warnings };
    }

    let mut work = fill_sections(&normalize_prompt_headers(text), &[("non_diegetic_music", "N/A")]);
    // Motion transfer's clip is a reference, and its words are its LoRA's own (cr-804). Qwen4 calls the clip of any edit the guide plate, and
    // the words without Qwen4 the guide video.
    let from_clip = used.iter().any(|r| r.kind == K::SourceVideo);
    if from_clip {
        work = work.replace("guide video", "guide plate").replace("Guide video", "Guide plate");
        // H3 doesn't hear that clip, so it isn't told of its sound.
        work = work.lines().filter(|line| !copies_the_clips_sound(line)).collect::<Vec<_>>().join("\n");
        for name in ["the guide plate", "The guide plate", "Guide plate", "guide plate"] {
            work = work.replace(name, "<Video 1>");
        }
    }
    let mut sections = parse_sections(&work);

    let (mut retained, mut copied_audio, mut kept_subjects) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    if let Some(ra) = sections.get("retention_analysis") {
        for line in work[ra.body_start..ra.body_end].lines() {
            let trimmed = line.trim_start_matches([' ', '\t', '-', '*']);
            if let Some((who, kept)) = trimmed.split_once(':')
                && !kept.trim().is_empty()
            {
                kept_subjects.extend(find_mentions(who).into_iter().map(|(_, _, inner)| name_key(inner)));
            }
            if let Some((inner, after)) = leading_mention(trimmed)
                && !after.split_once(':').is_some_and(|(_, r)| r.trim().is_empty())
                && let Some(idx) = index.lookup(inner)
            {
                let part = index.part(inner, idx);
                if part.1 == "audio"
                    && let Some((_, val)) = after.split_once(':')
                    && matches!(val.split_whitespace().next(), Some("fully_copy" | "partially_copy"))
                {
                    copied_audio.insert(part.0.clone());
                }
                retained.insert(part);
            }
        }
    }

    if from_clip && !work.contains(MOTION_TRANSFER_CLOSING.trim())
        && let Some(shots) = sections.get("detailed_description")
    {
        let end = shots.body_start + work[shots.body_start..shots.body_end].trim_end().len();
        let stop = if work[..end].ends_with(['.', '!', '?', ':', '>']) { "" } else { "." };
        work.insert_str(end, &format!("{stop} {}", MOTION_TRANSFER_CLOSING.trim()));
        sections = parse_sections(&work);
    }
    let editing = from_clip || used.iter().any(|r| r.kind == K::AnchorVideo);
    let has_characters = used.iter().any(|r| r.kind == K::Character);
    let used_names: BTreeSet<String> = used.iter().map(|r| r.name.clone()).collect();
    let child = numbers_of(&used);
    let voiced: BTreeMap<String, String> = used
        .iter()
        .filter_map(|r| r.voice_owner.as_ref().map(|o| (r.name.clone(), index.speaker_tag(&work, o))))
        .collect();

    let (own, named_only, subjects) = apply_author_subject_def_edits(&mut work, &sections, &index, &used_names);
    work = index.renumber(&work, &child);

    let (mut definitions, mut retention, mut tasks) = (Vec::new(), Vec::new(), BTreeSet::new());
    if editing { tasks.insert("video editing"); }
    // With a picture of who comes back it's told that it makes them, not that it goes on from them.
    if options.continues && !used.iter().any(|r| r.returns) { tasks.insert("video continuation"); }
    if options.keyframes { tasks.insert("keyframe completion"); }
    if !from_clip && used.iter().any(|r| !matches!(r.kind, K::Audio | K::AnchorVideo)) {
        tasks.insert("reference generation");
    }

    let slot_of = |name: &str, k: &'static str| format_media_tag(k, child[&(name.to_owned(), k)]);

    for r in used.iter().filter(|r| r.kind != K::AnchorVideo) {
        let slot = slot_of(&r.name, r.kind.slot_kind());
        if allow_audio && (r.kind == K::Audio || r.use_audio) {
            tasks.insert(if r.voice_owner.is_none() && copied_audio.contains(&r.name) {
                "audio reuse"
            } else {
                "audio reference"
            });
        }
        if allow_audio
            && r.kind == K::Video
            && r.use_audio
            && !own.contains(&(r.name.clone(), "audio"))
        {
            definitions.push(format!("{} is the synchronized audio track of {slot}.", slot_of(&r.name, "audio")));
        }
        if own.contains(&(r.name.clone(), r.kind.slot_kind())) {
            if !retained.contains(&(r.name.clone(), "picture")) {
                let unsaid = subjects.get(&r.name).into_iter().flatten().filter(|subject| !kept_subjects.contains(&name_key(subject)));
                retention.extend(unsaid.map(|subject| format!("<{subject}>: {KEEP_LOOK_RETENTION}")));
            }
            continue;
        }
        if r.returns {
            let place = r.kind == K::Background;
            let (looks, keeps) = if place { RETURNS_PLACE } else { RETURNS_SOMEBODY };
            let described = r.description.trim().trim_end_matches('.');
            let colon = if described.is_empty() { "" } else { ": " };
            definitions.push(format!("<{}> is {}{colon}{described}.", r.name, looks.replace("{slot}", &slot)));
            if !retained.contains(&(r.name.clone(), "picture")) {
                retention.push(format!("<{}> (appears in [Shot 1]): {keeps}", r.name));
            }
            continue;
        }
        // The text says what it is. What H3 still has to be told is which one it is.
        let of_text = named_only.get(&r.name);
        let voice_of = r.voice_owner.as_ref().map(|owner| {
            let spk = voiced.get(&r.name).map(String::as_str).unwrap_or("");
            let canonical_owner = index
                .lookup(owner)
                .map(|i| index.pool[i].name.as_str())
                .unwrap_or(owner.as_str());
            format!("the voice-timbre reference for <{}>{spk}", subjects.get(canonical_owner).filter(|made| made.len() == 1).and_then(BTreeSet::first).map_or(canonical_owner, String::as_str))
        });
        let mut def = if let Some(line) = of_text {
            // By the name as the text writes it, and with whose voice it is where the text names nobody.
            let name = leading_mention(line).map_or(r.name.as_str(), |(name, _)| name);
            let whose = voice_of.filter(|_| find_mentions(line).len() < 2).map_or_else(String::new, |of| format!(", {of}"));
            format!("<{name}> is {} in {slot}{whose}.", if r.kind == K::Audio { "heard" } else { "shown" })
        } else if let Some(voice_of) = voice_of {
            format!("{slot} is {voice_of}.")
        } else {
            match r.kind {
                K::Audio => format!("{slot} is the supplied audio reference for <{}>.", r.name),
                K::SourceVideo => {
                    if !retained.contains(&(r.name.clone(), "video")) {
                        retention.push(format!("{slot}: partially_preserved"));
                    }
                    format!("{slot} is the source video to edit.")
                }
                K::Video if parse_media_label(&r.name).is_some() => format!("{slot} is a video reference."),
                K::Video => format!("<{}> is the video reference in {slot}.", r.name),
                K::WorldState => {
                    let where_c = if has_characters { "where each person and object stands." } else { "where everything in it stands." };
                    if !retained.contains(&(r.name.clone(), "picture")) {
                        let layout = if has_characters { "characters and background" } else { "the set" };
                        retention.push(format!(
                            "<{}>: attribute_transfer - use the layout of {layout} in {slot} as a \
                             starting point, not its exact frame, framing or moment.",
                            r.name
                        ));
                    }
                    format!("<{}> is the world state shown in {slot}: how the set is arranged and {where_c}", r.name)
                }
                K::EditImage => {
                    if !retained.contains(&(r.name.clone(), "picture")) {
                        retention.push(format!(
                            "<{}>: partially_preserved - preserve the scene, background, framing, \
                             and lighting from {slot} while applying the requested edits and \
                             subject replacements.",
                            r.name
                        ));
                    }
                    format!("<{}> is the base image to edit shown in {slot}.", r.name)
                }
                _ => format!("<{}> is the {} shown in {slot}.", r.name, r.kind.role_name()),
            }
        };
        if !r.description.trim().is_empty() && !of_text.is_some_and(|line| line.contains(r.description.trim())) {
            def.push_str(&format!(" {}\n", r.description.trim()));
        }
        definitions.push(def);

        if !retained.contains(&(r.name.clone(), r.kind.slot_kind()))
            && r.kind.ref_kind() == RefKind::Image
            && !matches!(r.kind, K::WorldState | K::EditImage)
        {
            let keeps = if from_clip { "attribute_transfer" } else { KEEP_LOOK_RETENTION };
            retention.push(format!("<{}>: {keeps}", r.name));
        }
    }

    let tag = REF2VA_TASKS.into_iter().filter(|t| tasks.contains(t)).collect::<Vec<_>>().join(" + ");
    // The author's own task list stays.
    let summary = parse_sections(&work).get("summary").copied();
    if let Some(sum) = summary {
        let trimmed = work[sum.body_start..sum.body_end].trim_start();
        if trimmed.is_empty() {
            work.insert_str(sum.body_start, &format!("\n[{tag}]"));
        } else if !has_summary_tasks(trimmed) {
            work.insert_str(sum.body_end - trimmed.len(), &format!("[{tag}] "));
        }
    }

    // In a take of its own nobody comes back: there they only look as they did.
    let back: Vec<String> = used.iter().filter(|r| options.continues && r.returns && r.kind != K::Background).map(|r| format!("<{}>", r.name)).collect();
    let goes_on = match back.split_last() {
        None => String::new(),
        Some((one, [])) => format!(" The take goes on, and {one} comes back into the picture."),
        Some((last, others)) => format!(" The take goes on, and {} and {last} come back into the picture.", others.join(", ")),
    };
    // `overall_soundscape: N/A` asks for silence (base guide §4.6), so it is never added.
    let summary_add = if summary.is_some() { String::new() } else { format!("[{tag}]{goes_on}") };
    let (defs, rets) = (definitions.join("\n"), retention.join("\n"));
    let prompt = fill_sections(
        &work,
        &[
            ("subject_definitions", defs.as_str()),
            ("summary", summary_add.as_str()),
            ("retention_analysis", rets.as_str()),
        ],
    );
    SegmentCall { prompt, references: used, warnings }
}

// ============================================================================
// Internal reference index, sections & parsers
// ============================================================================

struct RefIndex {
    pool: Vec<PromptReference>,
    by_key: BTreeMap<String, usize>,
    by_slot: BTreeMap<(&'static str, usize), usize>,
}

impl RefIndex {
    fn new(references: &[PromptReference]) -> Self {
        let mut pool = Vec::with_capacity(references.len());
        for r in references {
            pool.push(r.clone());
            if r.has_voice && r.voice_owner.is_none() && r.kind != PromptReferenceKind::Audio {
                pool.push(PromptReference {
                    name: format!("{}'s voice", r.name),
                    kind: PromptReferenceKind::Audio,
                    description: String::new(),
                    use_audio: false,
                    has_voice: false,
                    source_index: r.source_index,
                    voice_owner: Some(r.name.clone()),
                    returns: false,
                });
            }
        }
        let by_key = pool.iter().enumerate().map(|(i, r)| (name_key(&r.name), i)).collect();
        let by_slot = build_numbering(&pool);
        Self { pool, by_key, by_slot }
    }

    fn lookup(&self, inner: &str) -> Option<usize> {
        let key = name_key(inner);
        self.by_key.get(&key).copied().or_else(|| parse_media_label(&key).and_then(|m| self.by_slot.get(&m).copied()))
    }

    fn part(&self, inner: &str, idx: usize) -> (String, &'static str) {
        let key = name_key(inner);
        let slot = if !self.by_key.contains_key(&key)
            && let Some((media_kind, _)) = parse_media_label(&key)
        {
            media_kind
        } else {
            self.pool[idx].kind.slot_kind()
        };
        (self.pool[idx].name.clone(), slot)
    }

    fn speaker_tag(&self, text: &str, owner: &str) -> String {
        let owner_key = self
            .lookup(owner)
            .map(|i| name_key(&self.pool[i].name))
            .unwrap_or_else(|| name_key(owner));
        for (_, end, inner) in find_mentions(text) {
            if self.lookup(inner).is_some_and(|i| name_key(&self.pool[i].name) == owner_key) {
                let trimmed = text[end..].trim_start();
                let b = trimmed.as_bytes();
                if b.starts_with(b"(S") {
                    let j = 2 + b[2..].iter().take_while(|c| c.is_ascii_digit()).count();
                    if j > 2 && b.get(j) == Some(&b')') {
                        return format!(" ({})", &trimmed[1..j]);
                    }
                }
            }
        }
        String::new()
    }

    fn renumber(&self, text: &str, child: &BTreeMap<(String, &'static str), usize>) -> String {
        let mentions = find_mentions(text);
        if mentions.is_empty() {
            return text.to_owned();
        }
        let (mut out, mut cursor) = (String::with_capacity(text.len()), 0usize);
        for (start, end, inner) in mentions {
            out.push_str(&text[cursor..start]);
            let rep = parse_media_label(&name_key(inner))
                .and_then(|_| self.lookup(inner))
                .and_then(|idx| {
                    let p = self.part(inner, idx);
                    child.get(&p).map(|&num| format_media_tag(p.1, num))
                });
            out.push_str(rep.as_deref().unwrap_or(&text[start..end]));
            cursor = end;
        }
        out.push_str(&text[cursor..]);
        out
    }
}

#[derive(Clone, Copy)]
struct SectionSpan {
    header_start: usize,
    body_start: usize,
    body_end: usize,
}

fn parse_sections(text: &str) -> BTreeMap<&'static str, SectionSpan> {
    let (mut headers, mut line_start) = (Vec::new(), 0usize);
    for raw in text.split('\n') {
        if let Some(p) = parse_section_line(raw.strip_suffix('\r').unwrap_or(raw)) {
            headers.push((p.canonical, line_start, line_start + p.body_start));
        }
        line_start += raw.len() + 1;
    }
    let mut found = BTreeMap::new();
    for (i, &(name, header_start, body_start)) in headers.iter().enumerate() {
        let body_end = headers.get(i + 1).map_or(text.len(), |h| h.1);
        found.entry(name).or_insert(SectionSpan { header_start, body_start, body_end });
    }
    let lead = headers.first().map_or(text.len(), |h| h.1);
    if !found.contains_key("detailed_description") && !text[..lead].trim().is_empty() {
        found.insert("detailed_description", SectionSpan { header_start: 0, body_start: 0, body_end: lead });
    }
    found
}

fn fill_sections(text: &str, raw_additions: &[(&'static str, &str)]) -> String {
    let ordered: Vec<_> = REF2VA_SECTIONS
        .iter()
        .filter_map(|&s| raw_additions.iter().find(|&&(n, v)| n == s && !v.is_empty()).copied())
        .collect();
    if text.trim().is_empty() {
        return ordered.iter().map(|(n, v)| format!("{n}:\n{v}")).collect::<Vec<_>>().join("\n\n");
    }
    let found = parse_sections(text);
    let mut edits: Vec<(usize, usize, usize, String)> = Vec::new();
    for (order, &(name, add)) in ordered.iter().enumerate() {
        if let Some(span) = found.get(name) {
            let body = text[span.body_start..span.body_end].trim();
            if !body.is_empty() && (name == "non_diegetic_music" || add.eq_ignore_ascii_case("N/A")) {
                continue;
            }
            if body.eq_ignore_ascii_case("N/A") {
                if let Some(rel) = text[span.body_start..span.body_end].find(body) {
                    let at = span.body_start + rel;
                    edits.push((at, order, at + body.len(), add.to_owned()));
                }
            } else {
                let at = span.body_start + text[span.body_start..span.body_end].trim_end().len();
                edits.push((at, order, at, format!("\n{add}")));
            }
            continue;
        }
        let sec_idx = REF2VA_SECTIONS.iter().position(|&s| s == name).unwrap_or(0);
        let later = REF2VA_SECTIONS[sec_idx + 1..]
            .iter()
            .filter_map(|&n| found.get(n).map(|s| s.header_start))
            .min();
        let section = format!("{name}:\n{add}");
        if let Some(at) = later {
            edits.push((at, order, at, format!("{section}\n\n")));
        } else {
            let at = text.trim_end().len();
            edits.push((at, order, at, format!("\n\n{section}")));
        }
    }
    if found.get("detailed_description").is_some_and(|s| s.header_start == 0 && s.body_start == 0)
        && edits.iter().any(|e| e.0 == 0)
    {
        edits.push((0, ordered.len(), 0, "detailed_description:\n".to_owned()));
    }
    edits.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)).then_with(|| b.2.cmp(&a.2)));
    let mut out = text.to_owned();
    for (s, _, e, ins) in edits {
        out.replace_range(s..e, &ins);
    }
    out
}

fn apply_author_subject_def_edits(
    work: &mut String,
    sections: &BTreeMap<&'static str, SectionSpan>,
    index: &RefIndex,
    used_names: &BTreeSet<String>,
) -> (BTreeSet<(String, &'static str)>, BTreeMap<String, String>, BTreeMap<String, BTreeSet<String>>) {
    // Clips and sounds that a line defines by their name alone, with that line: H3 knows them by their label (cr-812).
    let mut named_only: BTreeMap<String, String> = BTreeMap::new();
    let mut own: BTreeMap<(String, &'static str), usize> = BTreeMap::new();
    // The subjects that lines make of a picture they name alone: `<Subject 2> is the woman in <Ella>.`
    let mut subjects_of: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    let sd_start = sections.get("subject_definitions").map_or(0, |s| s.body_start);
    if let Some(sd) = sections.get("subject_definitions") {
        let slot_for_idx: BTreeMap<usize, (&'static str, usize)> = index
            .by_slot
            .iter()
            .map(|(&(kind, num), &idx)| (idx, (kind, num)))
            .collect();
        let mut outside_named: BTreeSet<usize> = BTreeSet::new();
        for outside in [&work[..sd.header_start], &work[sd.body_end..]] {
            for (_, _, inner) in find_mentions(outside) {
                if parse_media_label(&name_key(inner)).is_none()
                    && let Some(idx) = index.lookup(inner)
                {
                    outside_named.insert(idx);
                }
            }
        }

        let mut cursor = sd.body_start;
        for raw_line in work[sd.body_start..sd.body_end].split('\n') {
            let line_start = cursor;
            let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
            let line_end = line_start + line.len();
            cursor += raw_line.len() + 1;
            let trimmed = line.trim_start_matches([' ', '\t', '-', '*']);
            if trimmed.is_empty() {
                continue;
            }
            // Native subjects need not have the same names as the supplied files.
            // One definition can consume multiple views and a picture can be shared,
            // whether the line starts with `<Subject 1>`, a list number (`1.`), or prose
            // (`The person in <Picture 1> and <Picture 2> is <Subject 1>.`).
            let mentions = find_mentions(line);
            let mut slot_bound_on_line: BTreeSet<usize> = BTreeSet::new();
            let mut slot_bound_images: BTreeSet<usize> = BTreeSet::new();
            for &(_, _, inner) in &mentions {
                if parse_media_label(&name_key(inner)).is_some()
                    && let Some(idx) = index.lookup(inner)
                    && used_names.contains(&index.pool[idx].name)
                {
                    own.entry(index.part(inner, idx)).or_insert(line_end);
                    slot_bound_on_line.insert(idx);
                    if index.pool[idx].kind.ref_kind() == RefKind::Image {
                        slot_bound_images.insert(idx);
                    }
                }
            }
            let mut named_image_mentions: Vec<(usize, usize, usize)> = Vec::new();
            let mut distinct_named_images: BTreeSet<usize> = BTreeSet::new();
            for &(m_start, m_end, inner) in &mentions {
                if parse_media_label(&name_key(inner)).is_none()
                    && let Some(idx) = index.lookup(inner)
                {
                    let r = &index.pool[idx];
                    if r.kind != PromptReferenceKind::AnchorVideo
                        && r.kind.ref_kind() == RefKind::Image
                        && used_names.contains(&r.name)
                        && !slot_bound_on_line.contains(&idx)
                    {
                        named_image_mentions.push((m_start, m_end, idx));
                        distinct_named_images.insert(idx);
                    }
                }
            }
            // When a single grouped `<Subject N>` definition binds 2+ image views (either all
            // named `<front>` + `<profile>`, or mixed `<Picture 1>` + `<profile>`) and none of
            // the named views are used outside `subject_definitions:`, inline-resolve each
            // `<name>` to its `<Picture N>` slot so `segment_call` does not append duplicates.
            if !distinct_named_images.is_empty()
                && distinct_named_images.len() + slot_bound_images.len() >= 2
                && distinct_named_images
                    .iter()
                    .all(|idx| !outside_named.contains(idx))
            {
                for (m_start, m_end, idx) in named_image_mentions {
                    if let Some(&(slot_kind, slot_num)) = slot_for_idx.get(&idx) {
                        edits.push((
                            line_start + m_start,
                            line_start + m_end,
                            format_media_tag(slot_kind, slot_num),
                        ));
                        own.entry((index.pool[idx].name.clone(), slot_kind))
                            .or_insert(line_end);
                    }
                }
            } else if slot_bound_images.is_empty()
                && let (Some(&idx), None) = (distinct_named_images.first(), distinct_named_images.iter().nth(1))
                && let Some(subject) = only_subject(&mentions)
                && !index.pool[idx].returns
                && !matches!(index.pool[idx].kind, PromptReferenceKind::WorldState | PromptReferenceKind::EditImage)
                && let Some(&(slot_kind, slot_num)) = slot_for_idx.get(&idx)
            {
                // The line says which picture the subject is from, so it isn't defined a second time, and it's called by its number from here on.
                edits.extend(named_image_mentions.iter().map(|&(from, to, _)| (line_start + from, line_start + to, format_media_tag(slot_kind, slot_num))));
                own.entry((index.pool[idx].name.clone(), slot_kind)).or_insert(line_end);
                subjects_of.entry(idx).or_default().insert(subject.to_owned());
            }
            if let Some((first, _)) = leading_mention(trimmed)
                && let Some(ref_idx) = index.lookup(first)
            {
                let r = &index.pool[ref_idx];
                if r.kind != PromptReferenceKind::AnchorVideo
                    && used_names.contains(&r.name)
                    && r.kind.ref_kind() != RefKind::Image
                {
                    named_only.entry(r.name.clone()).or_insert_with(|| trimmed.to_owned());
                }
            }
        }
        // Everywhere else, in the other definitions too, the box's name means who was made of it.
        let done: BTreeSet<usize> = edits.iter().map(|edit| edit.0).collect();
        for (from, outside) in [(0, &work[..sd.header_start]), (sd.body_start, &work[sd.body_start..sd.body_end]), (sd.body_end, &work[sd.body_end..])] {
            for (start, end, inner) in find_mentions(outside) {
                if !done.contains(&(from + start))
                    && parse_media_label(&name_key(inner)).is_none()
                    && let Some(idx) = index.lookup(inner)
                    && let Some(subjects) = subjects_of.get(&idx)
                    && let Some(&(slot_kind, slot_num)) = slot_for_idx.get(&idx)
                {
                    // Two people of one picture are both meant by its name, so it's the picture there.
                    let called = subjects.first().filter(|_| subjects.len() == 1).map_or_else(|| format_media_tag(slot_kind, slot_num), |subject| format!("<{subject}>"));
                    edits.push((from + start, from + end, called));
                }
            }
        }
    }
    for ((name, kind), &at) in &own {
        if let Some(&idx) = index.by_key.get(&name_key(name)) {
            let desc = index.pool[idx].description.trim();
            if *kind == index.pool[idx].kind.slot_kind() && !desc.is_empty() && !work[sd_start..at].contains(desc) {
                edits.push((at, at, format!(" {desc}")));
            }
        }
    }
    edits.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    for (s, e, rep) in edits {
        work.replace_range(s..e, &rep);
    }
    let subjects = subjects_of.into_iter().map(|(idx, subjects)| (index.pool[idx].name.clone(), subjects));
    (own.into_keys().collect(), named_only, subjects.collect())
}

/// The one `Subject N` that a line speaks of. None: none, or several.
fn only_subject<'a>(mentions: &[(usize, usize, &'a str)]) -> Option<&'a str> {
    let mut named = mentions.iter().map(|&(_, _, inner)| inner).filter(|inner| {
        name_key(inner).strip_prefix("subject ").is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
    });
    let first = named.next()?;
    named.all(|other| name_key(other) == name_key(first)).then_some(first)
}

/// `text` without the sections that speak of references, where it's written in six of them and there are none: the base form has no place for them.
fn without_reference_sections(text: &str) -> String {
    let normal = normalize_prompt_headers(text);
    let sections = parse_sections(&normal);
    if !sections.contains_key("detailed_description") || !["subject_definitions", "retention_analysis"].iter().any(|name| sections.contains_key(name)) {
        return text.to_owned();
    }
    let mut spans: Vec<SectionSpan> = ["subject_definitions", "summary", "retention_analysis"].iter().filter_map(|name| sections.get(name).copied()).collect();
    spans.sort_by_key(|span| std::cmp::Reverse(span.header_start));
    let mut kept = normal;
    for span in spans {
        kept.replace_range(span.header_start..span.body_end, "");
    }
    kept.trim().to_owned()
}

fn format_media_tag(slot_kind: &str, num: usize) -> String {
    let cap = match slot_kind { "picture" => "Picture", "audio" => "Audio", "video" => "Video", k => k };
    format!("<{cap} {num}>")
}

fn find_mentions(text: &str) -> Vec<(usize, usize, &str)> {
    let (bytes, mut out, mut i) = (text.as_bytes(), Vec::new(), 0);
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let mut j = i + 1;
            while j < bytes.len() && !matches!(bytes[j], b'>' | b'<' | b'\n') { j += 1; }
            if j < bytes.len() && bytes[j] == b'>' && j > i + 1 {
                out.push((i, j + 1, &text[i + 1..j]));
                i = j + 1;
                continue;
            }
            if j < bytes.len() && bytes[j] == b'<' { i = j; continue; }
        }
        i += 1;
    }
    out
}

fn leading_mention(s: &str) -> Option<(&str, &str)> {
    let rest = s.strip_prefix('<')?;
    let i = rest.find(['>', '<', '\n'])?;
    (i > 0 && rest.as_bytes()[i] == b'>').then(|| (&rest[..i], &rest[i + 1..]))
}

fn parse_media_label(raw: &str) -> Option<(&'static str, usize)> {
    let mut parts = raw.split_whitespace();
    let (k, n) = (parts.next()?, parts.next()?);
    if parts.next().is_some() || !n.bytes().all(|b| b.is_ascii_digit()) { return None; }
    let kind = ["picture", "audio", "video"].into_iter().find(|&c| k.eq_ignore_ascii_case(c))?;
    Some((kind, n.parse().ok()?))
}

fn build_numbering(references: &[PromptReference]) -> BTreeMap<(&'static str, usize), usize> {
    let (mut counts, mut slots) = ([0usize; 3], BTreeMap::new());
    for (idx, r) in references.iter().enumerate() {
        if r.kind == PromptReferenceKind::AnchorVideo { continue; }
        if r.kind == PromptReferenceKind::Video && r.use_audio {
            counts[1] += 1; slots.insert(("audio", counts[1]), idx);
            counts[2] += 1; slots.insert(("video", counts[2]), idx);
        } else {
            let slot = r.kind.slot_kind();
            let ci = match slot { "picture" => 0, "audio" => 1, _ => 2 };
            counts[ci] += 1;
            slots.insert((slot, counts[ci]), idx);
        }
    }
    slots
}

/// What each of `used` is called by kind. Names of one file share its number: it's attached once.
fn numbers_of(used: &[PromptReference]) -> BTreeMap<(String, &'static str), usize> {
    let firsts: Vec<usize> = (0..used.len()).filter(|&at| first_of(used, at) == at).collect();
    // A clip whose sound is asked for under one of its names has it under each.
    let sounds = |first: usize| (0..used.len()).any(|at| first_of(used, at) == first && used[at].use_audio);
    let attached: Vec<PromptReference> = firsts.iter().map(|&at| PromptReference { use_audio: sounds(at), ..used[at].clone() }).collect();
    let mut numbers = BTreeMap::new();
    for ((kind, number), place) in build_numbering(&attached) {
        for at in (0..used.len()).filter(|&at| first_of(used, at) == firsts[place]) {
            numbers.insert((used[at].name.clone(), kind), number);
        }
    }
    numbers
}

/// The first of `references` that has the file of the one at `idx`.
fn first_of(references: &[PromptReference], idx: usize) -> usize {
    let one = &references[idx];
    let same = |r: &PromptReference| r.source_index == one.source_index && r.kind.slot_kind() == one.kind.slot_kind();
    one.source_index.and_then(|_| references.iter().position(same)).unwrap_or(idx)
}

fn within_limits(used: &[PromptReference]) -> (Vec<PromptReference>, Vec<PromptReference>) {
    let (mut keep, mut left) = (vec![true; used.len()], Vec::new());
    for i in (0..used.len()).rev() {
        if used[i].kind == PromptReferenceKind::AnchorVideo { continue; }
        let rk = used[i].kind.ref_kind();
        let lim = match rk {
            RefKind::Image => H3_MAX_IMAGE_REFERENCES,
            RefKind::Video => H3_MAX_VIDEO_REFERENCES,
            RefKind::Audio => H3_MAX_AUDIO_REFERENCES,
        };
        let counted = |j: usize| keep[j] && first_of(used, j) == j;
        let total = (0..used.len()).filter(|&j| counted(j)).count();
        let of_kind = (0..used.len()).filter(|&j| counted(j) && used[j].kind.ref_kind() == rk).count();
        if of_kind > lim || total > H3_MAX_REFERENCES {
            keep[i] = false;
            left.push(used[i].clone());
        }
    }
    (used.iter().enumerate().filter(|&(i, _)| keep[i]).map(|(_, r)| r.clone()).collect(), left)
}

fn has_summary_tasks(trimmed: &str) -> bool {
    let Some((inside, _)) = trimmed.strip_prefix('[').and_then(|r| r.split_once(']')) else { return false };
    !inside.contains('\n') && inside.split('+').all(|t| REF2VA_TASKS.iter().any(|k| t.trim().eq_ignore_ascii_case(k)))
}

fn rewrite_headers(text: &str, for_base: bool) -> String {
    let mut out = String::with_capacity(text.len());
    for raw in text.split_inclusive('\n') {
        let (line, nl) = raw.strip_suffix('\n').map_or((raw, false), |s| (s, true));
        let clean = line.strip_suffix('\r').unwrap_or(line);
        match parse_section_line(clean) {
            Some(p) if !for_base && (p.is_bracket || p.is_imd) => {
                out.push_str(p.canonical);
                out.push(':');
                let after = clean[p.body_start..].trim_start_matches([' ', '\t']);
                if !after.is_empty() { out.push('\n'); out.push_str(after); }
            }
            Some(p) if for_base && !p.is_imd && matches!(p.canonical, "summary" | "detailed_description") => {
                let after = clean[p.body_start..].trim_start_matches([' ', '\t']);
                if after.is_empty() { continue; }
                out.push_str(after);
            }
            Some(p) if for_base && p.is_bracket => {
                out.push_str(if p.is_imd { "integrated_multimodal_description" } else { p.canonical });
                out.push(':');
                let after = clean[p.body_start..].trim_start_matches([' ', '\t']);
                if !after.is_empty() { out.push(' '); out.push_str(after); }
            }
            _ => out.push_str(line),
        }
        if nl { out.push('\n'); }
    }
    out
}

fn parse_ascii_digits(s: &str) -> Option<&str> {
    let n = s.bytes().take_while(|b| b.is_ascii_digit()).count();
    (n > 0).then(|| &s[n..])
}

fn parse_ascii_decimal(s: &str) -> Option<&str> {
    let rest = parse_ascii_digits(s)?;
    if let Some(after_dot) = rest.strip_prefix('.') {
        parse_ascii_digits(after_dot)
    } else {
        Some(rest)
    }
}

/// Strictly match only the exact structured alignment instruction templates emitted by
/// [`keyframe_alignment_instruction`] (I2VA / FL2VA / L2VA). Arbitrary user prose starting with
/// `"For the target video,"` or `"How the reference pictures align..."` never matches.
fn is_generated_alignment_instruction(line: &str) -> bool {
    if line == I2VA_ALIGNMENT_INSTRUCTION {
        return true;
    }
    if let Some(rest) = line.strip_prefix("For the target video, at ")
        && let Some(rest) = parse_ascii_decimal(rest)
        && let Some(rest) =
            rest.strip_prefix(" seconds into the target video, <Picture 1> (from [Shot ")
        && let Some(rest) = parse_ascii_digits(rest)
        && rest == "]) is fully referenced."
    {
        return true;
    }
    if let Some(rest) = line.strip_prefix(
        "How the reference pictures align with the target video \u{2014} Picture 1 (from Shot ",
    ) && let Some(rest) = parse_ascii_digits(rest)
        && let Some(rest) = rest.strip_prefix(") aligns with the ")
        && let Some(rest) = parse_ascii_decimal(rest)
        && let Some(rest) =
            rest.strip_prefix("-second mark of the target video; Picture 2 (from Shot ")
        && let Some(rest) = parse_ascii_digits(rest)
        && let Some(rest) = rest.strip_prefix(") aligns with the ")
        && let Some(rest) = parse_ascii_decimal(rest)
        && rest == "-second mark of the target video."
    {
        return true;
    }
    if let Some(rest) = line.strip_prefix(
        "How the reference pictures align with the target video \u{2014} <Picture 1> (from [Shot ",
    ) && let Some(rest) = parse_ascii_digits(rest)
        && let Some(rest) = rest.strip_prefix("]) aligns with the ")
        && let Some(rest) = parse_ascii_decimal(rest)
        && rest == "-second mark of the target video."
    {
        return true;
    }
    false
}

/// What follows the line [`keyframe_alignment_instruction`] writes, if `body` starts with one.
fn after_alignment_instruction(body: &str) -> Option<&str> {
    let body = body.trim();
    let (first, rest) = body.split_once('\n').unwrap_or((body, ""));
    is_generated_alignment_instruction(first.trim()).then(|| rest.trim_start())
}

fn has_imd_header(text: &str) -> bool {
    text.lines().any(|raw| {
        parse_section_line(raw.strip_suffix('\r').unwrap_or(raw)).is_some_and(|p| p.is_imd)
    })
}

fn starts_with_base_audio_header(text: &str) -> bool {
    text.lines()
        .find(|l| !l.trim().is_empty())
        .and_then(|l| parse_section_line(l.strip_suffix('\r').unwrap_or(l)))
        .is_some_and(|p| matches!(p.canonical, "overall_soundscape" | "non_diegetic_music"))
}

#[cfg(test)]
mod tests {
    use cozy_model_catalog::models::minimax_h3::{EditInput, GenerateInput};
    use cozy_plugin_spec::ModelInputs as _;
    use serde_json::{Value, json};

    use super::*;
    use crate::plugin_video_req::{MinimaxH3PreparedRequest, prepare_edit_request, prepare_generate_request};

    fn told(request: Value) -> String {
        let prepared = if request.get("plate").is_some() {
            prepare_edit_request(&EditInput::from_wire_value(request).expect("parse EditInput"), (None, None))
        } else {
            prepare_generate_request(&GenerateInput::from_wire_value(request).expect("parse GenerateInput"), (None, None))
        };
        match prepared.expect("prepare") {
            MinimaxH3PreparedRequest::Standard(req) => req.effective_prompt,
            _ => panic!("expected a standard request"),
        }
    }

    /// The same words with other line breaks are another conditioning, so whole texts are compared.
    #[test]
    fn h3_is_told_these_texts_to_the_byte() {
        let cases: Vec<Value> =
            serde_json::from_str(include_str!("../tests/fixtures/prompt_texts.json")).unwrap();
        let mut differ = Vec::new();
        for case in &cases {
            let lines: Vec<&str> = case["told"].as_array().unwrap().iter().map(|l| l.as_str().unwrap()).collect();
            let (told, expected) = (told(case["request"].clone()), lines.join("\n"));
            if told != expected {
                differ.push(format!("{}\n  expected {expected:?}\n  told     {told:?}", case["name"]));
            }
        }
        assert!(differ.is_empty(), "{} of {} differ:\n{}", differ.len(), cases.len(), differ.join("\n"));
    }

    #[test]
    fn a_first_line_that_only_resembles_the_alignment_line_stays() {
        let line = "How the reference pictures align with the target video \u{2014} Picture 1 (from Shot 1) \
                    aligns with the 0.00-second mark of the target video. She stands up at the \
                    5.00-second mark of the target video.";
        assert_eq!(
            told(json!({ "prompt": { "text": line }, "first_frame": "first_img" })),
            format!("{I2VA_ALIGNMENT_INSTRUCTION}\n\nintegrated_multimodal_description: {line}\n\nnon_diegetic_music: N/A")
        );
        let hint = "For the target video, at 1.5 seconds into the target video, <Picture 1> (from [Shot 1]) \
                    is only a hint; <Picture 2> (from [Shot 2]) is fully referenced.";
        for line in [line, hint] {
            let text = format!("{line}\nA street.");
            assert_eq!(normalize_prompt_headers(&text), text);
        }
        // The one H3's own form writes is replaced, not doubled.
        let own = keyframe_alignment_instruction(true, true, 2, 10.0).unwrap();
        assert_eq!(normalize_prompt_headers(&format!("{own}\n\nA street.")), "A street.");
    }

    #[test]
    fn edit_image_emits_base_image_definition_and_partially_preserved_retention() {
        let refs = vec![
            PromptReference::new("Scene", PromptReferenceKind::EditImage),
            PromptReference::new("Woman1", PromptReferenceKind::Character),
            PromptReference::new("Person2", PromptReferenceKind::Character),
        ];
        let call = segment_call(
            "Replace the two people in <Scene> with <Woman1> and <Person2> chatting over coffee.",
            &refs,
            &SegmentCallOptions::default(),
        );
        assert!(call.warnings.is_empty(), "warnings: {:?}", call.warnings);
        assert_eq!(call.references.len(), 3);
        assert_eq!(call.references[0].kind, PromptReferenceKind::EditImage);

        let p = &call.prompt;
        assert!(p.contains("<Scene> is the base image to edit shown in <Picture 1>."));
        assert!(!p.contains("<Scene> is the character"));
        assert!(p.contains("<Woman1> is the character shown in <Picture 2>."));
        assert!(p.contains("<Person2> is the character shown in <Picture 3>."));
        assert!(p.contains("[reference generation]"));
        assert!(!p.contains("[video editing"));
        assert!(p.contains(
            "<Scene>: partially_preserved - preserve the scene, background, framing, and lighting \
             from <Picture 1> while applying the requested edits and subject replacements."
        ));
        assert!(!p.contains("<Scene>: fully_preserved"));
        assert!(p.contains(&format!("<Woman1>: {KEEP_LOOK_RETENTION}")));
        assert!(p.contains(&format!("<Person2>: {KEEP_LOOK_RETENTION}")));
        assert!(p.contains("non_diegetic_music:\nN/A"));
        assert!(!p.contains("overall_soundscape:"));
    }

    #[test]
    fn edit_image_respects_author_supplied_subject_definition_and_retention_verbatim() {
        let refs = vec![
            PromptReference::new("Scene", PromptReferenceKind::EditImage),
            PromptReference::new("Woman1", PromptReferenceKind::Character),
        ];
        let authored = "\
subject_definitions:
<Scene> is the rainy neon street in <Picture 1>.

summary:
[reference generation] Replace the pedestrian in <Scene> with <Woman1>.

retention_analysis:
<Scene>: attribute_transfer - keep only the wet pavement and neon glow from <Picture 1>.

detailed_description:
[Shot 1] <Woman1> walks through <Scene> under steady rain.";
        let call = segment_call(authored, &refs, &SegmentCallOptions::default());
        assert!(call.warnings.is_empty(), "warnings: {:?}", call.warnings);
        assert!(call.prompt.contains("<Scene> is the rainy neon street in <Picture 1>."));
        assert!(!call.prompt.contains("base image to edit"));
        assert!(call.prompt.contains(
            "<Scene>: attribute_transfer - keep only the wet pavement and neon glow from <Picture 1>."
        ));
        assert!(!call.prompt.contains("partially_preserved"));
        assert!(!call.prompt.contains("<Scene>: fully_preserved"));
        assert!(call.prompt.contains("<Woman1> is the character shown in <Picture 2>."));
        assert!(call.prompt.contains(&format!("<Woman1>: {KEEP_LOOK_RETENTION}")));

        let by_picture_slot = "\
retention_analysis:
<Picture 1>: weak_reference - borrow only the dusk framing.

detailed_description:
[Shot 1] <Woman1> stands in <Scene>.";
        let slot_call = segment_call(by_picture_slot, &refs, &SegmentCallOptions::default());
        assert!(slot_call.warnings.is_empty(), "warnings: {:?}", slot_call.warnings);
        assert!(slot_call.prompt.contains("<Picture 1>: weak_reference - borrow only the dusk framing."));
        assert!(!slot_call.prompt.contains("partially_preserved"));
        assert!(!slot_call.prompt.contains("<Scene>: fully_preserved"));
        assert!(slot_call.prompt.contains(&format!("<Woman1>: {KEEP_LOOK_RETENTION}")));
    }

    #[test]
    fn non_edit_character_behavior_is_unchanged() {
        let refs = vec![PromptReference::new("Woman1", PromptReferenceKind::Character)];
        let call = segment_call(
            "<Woman1> smiles by a sunlit window.",
            &refs,
            &SegmentCallOptions::default(),
        );
        assert!(call.warnings.is_empty(), "warnings: {:?}", call.warnings);
        assert!(call.prompt.contains("<Woman1> is the character shown in <Picture 1>."));
        assert!(call.prompt.contains(&format!("<Woman1>: {KEEP_LOOK_RETENTION}")));
        assert!(call.prompt.contains("[reference generation]"));
        assert!(!call.prompt.contains("base image to edit"));
        assert!(!call.prompt.contains("partially_preserved"));
    }

    #[test]
    fn slot_renumbering_limits_anchor_voice_and_base_alignment_invariants() {
        let refs = vec![
            PromptReference::new("Unused", PromptReferenceKind::Character),
            PromptReference::new("Plate", PromptReferenceKind::AnchorVideo),
            PromptReference::new("Hero", PromptReferenceKind::Character).with_voice(true),
            PromptReference::new("Set", PromptReferenceKind::WorldState),
        ];
        let mut opts = SegmentCallOptions::default();
        opts.forced.insert("Plate".into());
        let call = segment_call("In <Set>, <Hero> (S1) looks at <Picture 2>.", &refs, &opts);
        assert!(call.warnings.is_empty(), "warnings: {:?}", call.warnings);
        assert_eq!(call.references.last().unwrap().kind, PromptReferenceKind::AnchorVideo);
        assert!(call.prompt.contains("<Hero> is the character shown in <Picture 1>."));
        assert!(call.prompt.contains("<Audio 1> is the voice-timbre reference for <Hero> (S1)."));
        assert!(call.prompt.contains("<Set> is the world state shown in <Picture 2>"));
        assert!(call.prompt.contains("<Set>: attribute_transfer"));
        assert!(call.prompt.contains("looks at <Picture 1>."));
        assert!(call.prompt.contains("[video editing + reference generation + audio reference]"));

        // Max-ref limit drops excess pictures while keeping AnchorVideo intact.
        let many: Vec<_> = (1..=H3_MAX_IMAGE_REFERENCES + 2)
            .map(|i| PromptReference::new(format!("P{i}"), PromptReferenceKind::Character))
            .chain(std::iter::once(PromptReference::new("Plate", PromptReferenceKind::AnchorVideo)))
            .collect();
        let all_names = (1..=H3_MAX_IMAGE_REFERENCES + 2).map(|i| format!("<P{i}>")).collect::<Vec<_>>().join(" ");
        let lim = segment_call(&all_names, &many, &opts);
        assert_eq!(lim.warnings.len(), 1);
        assert_eq!(lim.references.last().unwrap().kind, PromptReferenceKind::AnchorVideo);

        // Keyframe alignment, Calcifer [summary] shorthand, and music guard idempotence.
        let fl2va = fl2va_prompt("[summary]\nIntro.\n\n[detailed_description]\n[Shot 1] Wide.\n[Shot 2] Close.", true, true, 10.0);
        assert!(fl2va.contains("Picture 2 (from Shot 2) aligns with the 10.00-second mark"));
        assert!(fl2va.contains("integrated_multimodal_description:"));
        assert!(fl2va.contains("non_diegetic_music: N/A"));
        assert!(!fl2va.contains("overall_soundscape:"));
        assert_eq!(fl2va_prompt(&fl2va, true, true, 10.0), fl2va);

        // Silent-audio enforcement overwrites invented soundscape/music on both Ref2VA and FL2VA
        // while preserving untouched Ref2VA line breaks and section order (`cr-608`, `cr-609`).
        let silent_fl2va = enforce_silent_audio_sections(
            true,
            "integrated_multimodal_description: [Shot 1] Dancer moves.\n\noverall_soundscape: Talking.\n\nnon_diegetic_music: Jazz.",
        );
        assert!(silent_fl2va.contains("overall_soundscape: N/A"));
        assert!(silent_fl2va.contains("non_diegetic_music: N/A"));
        assert!(!silent_fl2va.contains("Talking"));
        assert!(!silent_fl2va.contains("Jazz"));

        let silent_ref2va = enforce_silent_audio_sections(
            false,
            "body_swap:\n\nsubject_definitions:\n<Hero> is shown in <Picture 1>.\n<Audio 1> is the synchronized audio track.\n\n\nsummary:\n[video editing + reference generation + audio reuse] Swap.\n\nretention_analysis:\n<Hero>: fully_preserved.\n<Audio 1>: fully_copy.\n\ndetailed_description:\n[Shot 1] Moves cleanly.\n\noverall_soundscape:\nStudio chatter.\n\nnon_diegetic_music:\nPop beat.",
        );
        assert!(silent_ref2va.contains("body_swap:\n\nsubject_definitions:\n<Hero> is shown in <Picture 1>.\n\n\nsummary:\n[video editing + reference generation] Swap."));
        assert!(!silent_ref2va.contains("<Audio 1>"));
        assert!(!silent_ref2va.contains("Studio chatter"));
        assert!(!silent_ref2va.contains("Pop beat"));
        assert!(silent_ref2va.contains("overall_soundscape:\nN/A\n\nnon_diegetic_music:\nN/A"));

        // `voice_owner` accepts slot labels like `"Picture 1"` identically to canonical names
        // (including `(S1)` speaker-tag matching), and warns when `voice_owner` matches no ref.
        let slot_voice_refs = vec![
            PromptReference::new("Hero", PromptReferenceKind::Character),
            PromptReference::new("HeroVoice", PromptReferenceKind::Audio)
                .with_voice_owner("Picture 1"),
        ];
        let slot_call = segment_call(
            "<Hero> (S1) smiles and says <d>Ready when you are.</d>",
            &slot_voice_refs,
            &opts,
        );
        assert!(slot_call.warnings.is_empty(), "warnings: {:?}", slot_call.warnings);
        assert_eq!(slot_call.references.len(), 2);
        assert!(
            slot_call
                .prompt
                .contains("<Audio 1> is the voice-timbre reference for <Hero> (S1)."),
            "prompt:\n{}",
            slot_call.prompt
        );

        let missing_owner_refs = vec![
            PromptReference::new("Hero", PromptReferenceKind::Character),
            PromptReference::new("MysteryVoice", PromptReferenceKind::Audio)
                .with_voice_owner("Ghost"),
        ];
        let missing_call = segment_call("<Hero> waves.", &missing_owner_refs, &opts);
        assert!(
            missing_call
                .warnings
                .iter()
                .any(|w| w.contains("voice_owner") && w.contains("Ghost")),
            "expected unmatched voice_owner warning, got: {:?}",
            missing_call.warnings
        );
    }

    #[test]
    fn grouped_multiview_subject_definitions_never_duplicate_picture_lines() {
        let refs = vec![
            PromptReference::new("front", PromptReferenceKind::Character),
            PromptReference::new("profile", PromptReferenceKind::Character),
        ];
        let opts = SegmentCallOptions::default();

        // 1. Standard `<Subject 1>` grouped definition with `<Picture 1>` and `<Picture 2>`.
        let standard = "\
subject_definitions:
<Subject 1> is the person in <Picture 1> and <Picture 2>.

summary:
[reference generation] <Subject 1> enters.

retention_analysis:
<Subject 1>: fully_preserved - retain the same person as seen in both views.

detailed_description:
[Shot 1] The camera tracks <Subject 1>.

overall_soundscape:
Footsteps.

non_diegetic_music:
N/A";
        let c1 = segment_call(standard, &refs, &opts);
        assert!(c1.warnings.is_empty(), "warnings: {:?}", c1.warnings);
        assert!(!c1.prompt.contains("<front>"), "must not duplicate <front>:\n{}", c1.prompt);
        assert!(!c1.prompt.contains("<profile>"), "must not duplicate <profile>:\n{}", c1.prompt);
        assert_eq!(c1.prompt.matches("<Picture 1>").count(), 1);
        assert_eq!(c1.prompt.matches("<Picture 2>").count(), 1);

        // 2. Prose-led and numbered-list grouped definitions (`The person in <Picture 1> and <Picture 2>...`, `1. <Subject 1>...`).
        for prose_def in [
            "The person in <Picture 1> and <Picture 2> is <Subject 1>.",
            "1. <Subject 1> is the person in <Picture 1> and <Picture 2>.",
            "<Subject 1>:\nThe person shown in <Picture 1> and <Picture 2>.",
        ] {
            let text = format!(
                "subject_definitions:\n{prose_def}\n\nsummary:\n[reference generation] <Subject 1> enters.\n\nretention_analysis:\n<Subject 1>: fully_preserved - retain both views.\n\ndetailed_description:\n[Shot 1] <Subject 1> enters."
            );
            let c = segment_call(&text, &refs, &opts);
            assert!(c.warnings.is_empty(), "warnings: {:?}", c.warnings);
            assert!(!c.prompt.contains("<front>"), "duplicated <front> for {prose_def:?}:\n{}", c.prompt);
            assert!(!c.prompt.contains("<profile>"), "duplicated <profile> for {prose_def:?}:\n{}", c.prompt);
        }

        // 3. Multi-view grouped definition referencing named views (`<front>` and `<profile>`)
        //    inline-resolves to `<Picture 1>` and `<Picture 2>` (even after unused-ref renumbering).
        let refs_with_unused = vec![
            PromptReference::new("unused", PromptReferenceKind::Subject),
            PromptReference::new("front", PromptReferenceKind::Character),
            PromptReference::new("profile", PromptReferenceKind::Character),
        ];
        let named_grouped = "\
subject_definitions:
<Subject 1> is the person in <front> and <profile>.

summary:
[reference generation] <Subject 1> enters.

retention_analysis:
<Subject 1>: fully_preserved - retain the same person across both views.

detailed_description:
[Shot 1] <Subject 1> enters calmly.";
        let c3 = segment_call(named_grouped, &refs_with_unused, &opts);
        assert!(c3.warnings.is_empty(), "warnings: {:?}", c3.warnings);
        assert!(
            c3.prompt
                .contains("<Subject 1> is the person in <Picture 1> and <Picture 2>."),
            "expected inline-resolved slots, got:\n{}",
            c3.prompt
        );
        assert!(!c3.prompt.contains("<front>"), "must not duplicate <front>:\n{}", c3.prompt);
        assert!(!c3.prompt.contains("<profile>"), "must not duplicate <profile>:\n{}", c3.prompt);

        // 4. Mixed slot + named multi-view grouping (`<Picture 1>` and `<profile>`) also resolves
        //    cleanly without duplicating `<profile>`.
        let mixed_grouped = "\
subject_definitions:
<Subject 1> is the person in <Picture 1> and <profile>.

summary:
[reference generation] <Subject 1> enters.

retention_analysis:
<Subject 1>: fully_preserved - retain both views.

detailed_description:
[Shot 1] <Subject 1> enters calmly.";
        let c4 = segment_call(mixed_grouped, &refs, &opts);
        assert!(c4.warnings.is_empty(), "warnings: {:?}", c4.warnings);
        assert!(
            c4.prompt
                .contains("<Subject 1> is the person in <Picture 1> and <Picture 2>."),
            "expected mixed slot+named grouping to resolve cleanly, got:\n{}",
            c4.prompt
        );
        assert!(!c4.prompt.contains("<front>"), "must not duplicate <front>:\n{}", c4.prompt);
        assert!(!c4.prompt.contains("<profile>"), "must not duplicate <profile>:\n{}", c4.prompt);
    }

    /// What Cozy's guide teaches: each subject is said to be from a box, by the box's name. H3 gets each of them once, by its picture's number.
    #[test]
    fn a_subject_from_one_named_picture_is_defined_once() {
        let example = include_str!("../PROMPT_EXAMPLES.md").split("```").nth(1).unwrap().trim();
        let refs = ["Cafe", "Ella", "Finn"].map(|name| PromptReference::new(name, PromptReferenceKind::Subject));
        let call = segment_call(example, &refs, &SegmentCallOptions::default());
        assert!(call.warnings.is_empty(), "{:?}", call.warnings);
        let expected = example.replace("<Cafe>", "<Picture 1>").replace("<Ella>", "<Picture 2>").replace("<Finn>", "<Picture 3>");
        assert_eq!(call.prompt.trim(), expected);

        // Where the scene calls them by their boxes' names, they're the subjects too.
        let by_name = "subject_definitions:\n<Subject 1> is the woman in <Ella>.\n\nsummary:\n[reference generation] <Ella> waits.\n\nretention_analysis:\n<Ella>: fully_preserved - her face.\n\ndetailed_description:\n[Shot 1] <Ella> waits.\n\nnon_diegetic_music:\nN/A";
        let call = segment_call(by_name, &refs, &SegmentCallOptions::default());
        assert_eq!(call.prompt.trim(), by_name.replace("in <Ella>", "in <Picture 1>").replace("<Ella>", "<Subject 1>"));
        assert_eq!(call.references.len(), 1);

        // Two people of one picture: its name means both.
        let couple = "subject_definitions:\n<Subject 1> is the woman in <Couple>.\n<Subject 2> is the man in <Couple>.\n\nsummary:\n[reference generation] <Couple> dance.\n\nretention_analysis:\n<Couple>: fully_preserved - both of them.\n\ndetailed_description:\n[Shot 1] <Couple> dance, <Subject 2> leads.\n\nnon_diegetic_music:\nN/A";
        let call = segment_call(couple, &[PromptReference::new("Couple", PromptReferenceKind::Subject)], &SegmentCallOptions::default());
        assert_eq!(call.prompt.trim(), couple.replace("<Couple>", "<Picture 1>"));

        // A name in another definition means who was made of it.
        let coat = "subject_definitions:\n<Subject 1> is the woman in <Ella>.\n<Subject 2> is the coat of <Ella>, as in <Coat>.\n\nsummary:\n[reference generation] <Ella> waits.\n\nretention_analysis:\n<Subject 1>: fully_preserved - her face.\n<Subject 2>: fully_preserved - the coat.\n\ndetailed_description:\n[Shot 1] <Ella> waits in <Subject 2>.\n\nnon_diegetic_music:\nN/A";
        let call = segment_call(coat, &[PromptReference::new("Ella", PromptReferenceKind::Subject), PromptReference::new("Coat", PromptReferenceKind::Subject)], &SegmentCallOptions::default());
        assert!(call.prompt.contains("<Subject 2> is the coat of <Subject 1>, as in <") && !call.prompt.contains("<Ella>"), "{}", call.prompt);

        // Whose looks the text says nothing of, H3 is told to keep them.
        let unsaid = couple.replace("retention_analysis:\n<Couple>: fully_preserved - both of them.\n\n", "").replace("<Couple>", "<Ella>");
        let call = segment_call(&unsaid, &refs, &SegmentCallOptions::default());
        assert!(call.prompt.contains(&format!("retention_analysis:\n<Subject 1>: {KEEP_LOOK_RETENTION}\n<Subject 2>: {KEEP_LOOK_RETENTION}\n")), "{}", call.prompt);

        // A voice is said to be of the subject, too.
        let voiced = [PromptReference::new("Ella", PromptReferenceKind::Subject), PromptReference::new("Her voice", PromptReferenceKind::Audio).with_voice_owner("Ella")];
        let call = segment_call(by_name, &voiced, &SegmentCallOptions::default());
        assert!(call.prompt.contains("is the voice-timbre reference for <Subject 1>") && !call.prompt.contains("<Ella>"), "{}", call.prompt);
    }

    /// Six sections for a shot without any reference are the base form's: what speaks of references goes.
    #[test]
    fn a_shot_without_references_has_no_sections_about_them() {
        let six = "subject_definitions:\nN/A\n\nsummary:\n[keyframe completion] A lift.\n\nretention_analysis:\nN/A\n\ndetailed_description:\nCold light.\n[Shot 1] The door opens.\n\noverall_soundscape:\nA hum.\n\nnon_diegetic_music:\nN/A";
        let base = fl2va_prompt(six, true, false, 5.0);
        assert!(base.contains("integrated_multimodal_description: Cold light.\n[Shot 1] The door opens."), "{base}");
        assert!(!["subject_definitions", "retention_analysis", "keyframe completion"].iter().any(|gone| base.contains(gone)), "{base}");
    }

    #[test]
    fn untyped_image_references_default_to_neutral_subject_not_character() {
        assert_eq!(
            PromptReferenceKind::from_image_asset_type("", false),
            PromptReferenceKind::Subject
        );
        assert_eq!(
            PromptReferenceKind::from_image_asset_type("character", false),
            PromptReferenceKind::Character
        );
        assert_eq!(
            PromptReferenceKind::from_image_asset_type("environment", false),
            PromptReferenceKind::Background
        );
        assert_eq!(
            PromptReferenceKind::from_image_asset_type("prop", false),
            PromptReferenceKind::Prop
        );
        assert_eq!(
            PromptReferenceKind::from_image_asset_type("", true),
            PromptReferenceKind::WorldState
        );
        assert_eq!(
            PromptReferenceKind::from_image_asset_type("world state", false),
            PromptReferenceKind::WorldState
        );

        let refs = vec![
            PromptReference::new("Coast", PromptReferenceKind::from_image_asset_type("", false)),
            PromptReference::new(
                "Eve",
                PromptReferenceKind::from_image_asset_type("character", false),
            ),
            PromptReference::new(
                "Studio",
                PromptReferenceKind::from_image_asset_type("environment", false),
            ),
        ];
        let call = segment_call(
            "<Eve> stands by <Coast> and <Studio>.",
            &refs,
            &SegmentCallOptions::default(),
        );
        assert!(call.prompt.contains("<Coast> is the subject shown in <Picture 1>."));
        assert!(!call.prompt.contains("<Coast> is the character"));
        assert!(call.prompt.contains("<Eve> is the character shown in <Picture 2>."));
        assert!(call.prompt.contains("<Studio> is the background shown in <Picture 3>."));
    }

    #[test]
    fn prompt_guide_enforces_square_bracket_language_tags_and_anti_talking() {
        let guide = include_str!("../PROMPT_GUIDE.md");
        // Fix 1: upstream square-bracket language tags inside `<d>`, never angle-bracket `<japanese>`.
        assert!(guide.contains("<d>[English]"));
        assert!(guide.contains("<d>[Japanese]"));
        assert!(!guide.contains("<d><japanese>"));
        assert!(!guide.contains("<d><english>"));
        assert!(guide.contains("character references"));
        assert!(guide.contains("reference pictures"));

        // Duration and audio fields, silent and dialogue rules,
        // and white-backdrop discard.
        assert!(guide.contains("duration_s"));
        assert!(guide.contains("generate_audio"));
        assert!(guide.contains("hear_source_audio"));
        assert!(guide.contains("remains silent with lips closed"));
        // Upstream's own list for `overall_soundscape`, with the sounds that people make without speaking.
        assert!(guide.contains("impacts, breathing, laughter, or panting"));
        assert!(guide.contains("8–14 words"));
        assert!(guide.contains("20–30 words"));
        assert!(guide.contains("34–48 words"));
        assert!(guide.contains("discard any plain white studio backdrop or sheet grid"));
    }
}
