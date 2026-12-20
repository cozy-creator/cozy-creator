//! Pure-Rust port of `packages/minimax-h3/story.py` (Owner decision 2026-12-13, `cozy-creator#4408` Phase 1).
//!
//! Resolves `<name>` and `<Picture N>` / `<Audio N>` / `<Video N>` mentions, deduplicates reference
//! names, enforces MiniMax-H3 reference limits, keeps `anchor_video` (`plate`,
//! `qwen_sees_plate == false`) packed last without ever emitting a dangling `<Video N>` in
//! `subject_definitions:` / `retention_analysis:`, computes the official `[task + task]` summary
//! tag (`VIDEO_PROMPT_WRITING_GUIDE_ref_en.md` §3), synthesizes the 6 canonical Ref2VA sections in
//! exact order, and formats FL2VA / T2VA encoder prompts with `non_diegetic_music: N/A` suppression
//! when absent so H3 never hallucinates unwanted music.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::ref2va::{
    H3_MAX_AUDIO_REFERENCES, H3_MAX_IMAGE_REFERENCES, H3_MAX_REFERENCES, H3_MAX_VIDEO_REFERENCES,
    RefKind,
};

/// MiniMax-H3 Ref2VA sections in their canonical order (`story.py::SECTIONS`).
pub const STORY_SECTIONS: [&str; 6] = [
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
];

/// Official `[task + task]` tags for `summary:` in canonical order (`story.py::TASKS`,
/// `VIDEO_PROMPT_WRITING_GUIDE_ref_en.md` §3).
pub const STORY_TASKS: [&str; 6] = [
    "video editing",
    "video continuation",
    "keyframe completion",
    "reference generation",
    "audio reuse",
    "audio reference",
];

/// Default retention clause for image references (`character`, `prop`, `background`) when the
/// prompt author did not write their own retention line.
pub const KEEP_LOOK_RETENTION: &str = "fully_preserved - keep the look shown in the reference.";

/// Semantic role of one reference attached to a MiniMax-H3 story segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoryReferenceKind {
    Character,
    Prop,
    Background,
    Audio,
    Video,
    /// Aligned edit plate followed frame-by-frame (`guide_rows`). Always packed last and NEVER
    /// named as `<Video N>` in `subject_definitions:` or `retention_analysis:` because
    /// `qwen_sees_plate == false`.
    AnchorVideo,
    /// Soft set/layout picture (`attribute_transfer`, read at 512 px).
    WorldState,
}

impl StoryReferenceKind {
    /// Underlying media modality for H3 policy limits and packing.
    #[inline]
    pub const fn ref_kind(self) -> RefKind {
        match self {
            Self::Character | Self::Prop | Self::Background | Self::WorldState => RefKind::Image,
            Self::Audio => RefKind::Audio,
            Self::Video | Self::AnchorVideo => RefKind::Video,
        }
    }

    /// Qwen3-VL media slot kind (`"picture"`, `"audio"`, or `"video"`).
    #[inline]
    pub const fn slot_kind(self) -> &'static str {
        match self {
            Self::Character | Self::Prop | Self::Background | Self::WorldState => "picture",
            Self::Audio => "audio",
            Self::Video | Self::AnchorVideo => "video",
        }
    }

    /// Whether this reference is read from a video clip (`video` or `anchor_video`).
    #[inline]
    pub const fn is_clip(self) -> bool {
        matches!(self, Self::Video | Self::AnchorVideo)
    }

    /// Lowercase role noun emitted in `subject_definitions:` (`character`, `prop`, `background`, etc.).
    #[inline]
    pub const fn role_name(self) -> &'static str {
        match self {
            Self::Character => "character",
            Self::Prop => "prop",
            Self::Background => "background",
            Self::Audio => "audio",
            Self::Video => "video",
            Self::AnchorVideo => "anchor_video",
            Self::WorldState => "world_state",
        }
    }

    /// Map an image reference's `asset_type` + `follow == "loose"` flag onto its story kind
    /// (matches `packages/minimax-h3/h3.py::_KINDS` + `_reference`).
    pub fn from_image_asset_type(asset_type: &str, follow_loose: bool) -> Self {
        if follow_loose {
            return Self::WorldState;
        }
        match asset_type.trim().to_ascii_lowercase().as_str() {
            "" | "character" | "person" => Self::Character,
            "prop" | "object" => Self::Prop,
            "environment" | "background" | "scene" | "location" | "set" => Self::Background,
            _ => Self::WorldState,
        }
    }
}

/// One named reference attached to a MiniMax-H3 segment (`story.py::StoryReference`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoryReference {
    pub name: String,
    pub kind: StoryReferenceKind,
    #[serde(default)]
    pub description: String,
    /// Whether a video clip's own soundtrack is also passed to H3 (dropped unless set).
    #[serde(default)]
    pub use_audio: bool,
    /// Whether this character carries a companion voice-timbre audio reference (`<Name>'s voice`).
    #[serde(default)]
    pub has_voice: bool,
    /// Optional caller-owned index into the caller's input list for reconstructing media order.
    #[serde(default)]
    pub source_index: Option<usize>,
    /// Set on synthetic voice-timbre references created by [`expand_voices`]; stores the owning
    /// character's name.
    #[serde(default)]
    pub voice_owner: Option<String>,
}

impl StoryReference {
    pub fn new(name: impl Into<String>, kind: StoryReferenceKind) -> Self {
        Self {
            name: name.into(),
            kind,
            description: String::new(),
            use_audio: false,
            has_voice: false,
            source_index: None,
            voice_owner: None,
        }
    }

    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }

    pub fn with_use_audio(mut self, use_audio: bool) -> Self {
        self.use_audio = use_audio;
        self
    }

    pub fn with_voice(mut self, has_voice: bool) -> Self {
        self.has_voice = has_voice;
        self
    }

    pub fn with_source_index(mut self, index: usize) -> Self {
        self.source_index = Some(index);
        self
    }
}

/// Call-level options for [`segment_call`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SegmentCallOptions {
    pub soundscape: String,
    pub music: String,
    /// Zero-based segment index (`Segment {index + 1}: ...` in warnings).
    pub index: usize,
    /// Exact reference names that are always kept even if not mentioned in the prompt text
    /// (e.g. an edit `Plate` or unnamed positional references).
    pub forced: BTreeSet<String>,
    /// Per-reference retention clauses (keyed by [`name_key`]) carried over from the shot's
    /// original `retention_analysis:` section on continuation segments (see [`own_retention`]).
    pub retained: BTreeMap<String, String>,
    /// Exact reference names added automatically by Cozy at a segment join (`world_state` plates).
    pub added: BTreeSet<String>,
    /// Whether this segment carries a `first_frame` or `last_frame` keyframe anchor.
    pub keyframes: bool,
    /// Whether this segment continues a previous video / `AVContext`.
    pub continues: bool,
}

/// Output of [`segment_call`]: synthesized prompt, call-local ordered references, and warnings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentCall {
    pub prompt: String,
    pub references: Vec<StoryReference>,
    pub warnings: Vec<String>,
}

/// Canonical match key for reference names and `<mentions>`: lowercase, `_` and `-` folded to
/// space, whitespace collapsed. Exact match with `story.py` and `calcifer::project::graph::name_key`.
pub fn name_key(name: &str) -> String {
    name.replace(['_', '-'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Ensure every reference has a unique [`name_key`], renaming duplicates (`<Bob>` -> `<Bob 2>`)
/// and returning one warning per renamed reference (`story.py::unique_names`).
pub fn unique_names(references: &mut [StoryReference]) -> Vec<String> {
    let mut taken: BTreeSet<String> = BTreeSet::new();
    let mut warnings = Vec::new();
    for reference in references.iter_mut() {
        let orig = reference.name.clone();
        let mut candidate = orig.clone();
        let mut number: usize = 1;
        while taken.contains(&name_key(&candidate)) {
            number += 1;
            candidate = format!("{orig} {number}");
        }
        if number > 1 {
            warnings.push(format!(
                "two references are named <{orig}>: <{orig}> means the first, and the other is <{candidate}>"
            ));
            reference.name = candidate.clone();
        }
        taken.insert(name_key(&candidate));
    }
    warnings
}

/// Expand each reference with `has_voice == true` by inserting its companion audio reference
/// `"<Name>'s voice"` immediately after it (`story.py::voices`).
pub fn expand_voices(references: &[StoryReference]) -> Vec<StoryReference> {
    let mut pool = Vec::with_capacity(references.len());
    for reference in references {
        pool.push(reference.clone());
        if reference.has_voice && reference.voice_owner.is_none() {
            pool.push(StoryReference {
                name: format!("{}'s voice", reference.name),
                kind: StoryReferenceKind::Audio,
                description: String::new(),
                use_audio: false,
                has_voice: false,
                source_index: reference.source_index,
                voice_owner: Some(reference.name.clone()),
            });
        }
    }
    pool
}

/// Return the exact names of all references mentioned in `text` (by name first, else by global
/// `<Picture N>` / `<Audio N>` / `<Video N>` slot; matches `story.py::named_in`).
pub fn named_in(text: &str, references: &[StoryReference]) -> BTreeSet<String> {
    let pool = expand_voices(references);
    let by_key = build_by_key(&pool);
    let by_slot = build_numbering(&pool);
    let mut out = BTreeSet::new();
    for token in find_mentions(text) {
        if let Some(idx) = lookup_mention(token.inner, &by_key, &by_slot) {
            out.insert(pool[idx].name.clone());
        }
    }
    out
}

/// Byte `(start, end)` span of `detailed_description` in `text`, or the leading text before the
/// first canonical section header when no `detailed_description:` header exists
/// (`story.py::description_span`).
pub fn description_span(text: &str) -> (usize, usize) {
    parse_sections(text)
        .get("detailed_description")
        .map_or((0, 0), |s| (s.body_start, s.body_end))
}

/// Extract author-written retention lines from `retention_analysis:`, keyed by [`name_key`], with
/// any `(appears in ...)` parenthetical stripped (`story.py::own_retention`).
pub fn own_retention(text: &str) -> BTreeMap<String, String> {
    let sections = parse_sections(text);
    let Some(span) = sections.get("retention_analysis") else {
        return BTreeMap::new();
    };
    let mut out = BTreeMap::new();
    for line in text[span.body_start..span.body_end].lines() {
        if let Some((name, body)) = parse_own_retention_line(line) {
            out.insert(name_key(name), body.to_owned());
        }
    }
    out
}

/// Returns `true` when the first non-empty line of `text` begins with a recognized canonical
/// MiniMax-H3 section header (`subject_definitions:`, `summary:`, `retention_analysis:`,
/// `detailed_description:`, `integrated_multimodal_description:`, `overall_soundscape:`, or
/// `non_diegetic_music:`, in either colon or `[section]` bracket syntax), using the exact same
/// indent and header normalization rules as [`parse_sections`].
pub fn starts_with_section_header(text: &str) -> bool {
    let Some(raw_line) = text.split('\n').find(|l| !l.trim().is_empty()) else {
        return false;
    };
    let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
    parse_section_line(line).is_some()
}

/// Normalize MiniMax-H3 bracket section headers (`[summary]`, `[subject_definitions]`,
/// `[retention_analysis]`, `[detailed_description]`, `[integrated_multimodal_description]`,
/// `[overall_soundscape]`, `[non_diegetic_music]`) and `integrated_multimodal_description:`
/// into canonical Ref2VA `<section>:` headers without dropping user text or touching shot/task
/// markers like `[Shot 1]`, `[reference generation]`, `[video editing]`, or `<d>[English]`.
pub fn normalize_prompt_headers(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while !rest.is_empty() {
        let (line, next) = match rest.find('\n') {
            Some(nl) => (&rest[..nl], &rest[nl + 1..]),
            None => (rest, ""),
        };
        let had_nl = rest.len() > line.len();
        let line_no_cr = line.strip_suffix('\r').unwrap_or(line);
        if let Some(parsed) = parse_section_line(line_no_cr)
            && (parsed.is_bracket || parsed.is_integrated_multimodal)
        {
            out.push_str(parsed.canonical);
            out.push(':');
            let inline = line_no_cr[parsed.body_start..].trim_start_matches([' ', '\t']);
            if !inline.is_empty() {
                out.push('\n');
                out.push_str(inline);
            }
            if had_nl {
                out.push('\n');
            }
        } else {
            out.push_str(line);
            if had_nl {
                out.push('\n');
            }
        }
        rest = next;
    }
    out
}

/// Appends `addition` to the end of an explicit canonical section (e.g. `"detailed_description"`)
/// in `text` while preserving any following sections, returning `None` when `text` has no explicit
/// header for `section` (ignoring any implicit leading `detailed_description` span).
pub fn append_to_explicit_section(text: &str, section: &str, addition: &str) -> Option<String> {
    let span = parse_sections(text)
        .get(section)
        .copied()
        .filter(|s| s.body_start > s.header_start)?;
    let addition = addition.trim();
    if addition.is_empty() {
        return Some(text.to_owned());
    }
    let at = span.body_start + text[span.body_start..span.body_end].trim_end().len();
    let mut out = text.to_owned();
    out.insert_str(at, &format!("\n{addition}"));
    Some(out)
}

/// Remove the named canonical sections (headers and bodies) from `text`
/// (`story.py::without_sections`).
pub fn without_sections(text: &str, names: &[&str]) -> String {
    let found = parse_sections(text);
    let mut ranges: Vec<(usize, usize)> = names
        .iter()
        .filter_map(|&name| found.get(name).map(|s| (s.header_start, s.body_end)))
        .collect();
    ranges.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    let mut out = text.to_owned();
    for (start, end) in ranges {
        out.replace_range(start..end, "");
    }
    out
}

/// Final text passed to H3's Qwen3-VL encoder: `prompt` verbatim, plus `non_diegetic_music: N/A`
/// (for FL2VA / T2VA) or `non_diegetic_music:\nN/A` (for Ref2VA) when no `non_diegetic_music`
/// field/section is already present (`story.py::encoder_prompt`).
pub fn encoder_prompt(is_fl2va: bool, prompt: &str) -> String {
    if prompt.to_ascii_lowercase().contains("non_diegetic_music")
        || parse_sections(prompt).contains_key("non_diegetic_music")
    {
        return prompt.to_owned();
    }
    let line = if is_fl2va {
        "non_diegetic_music: N/A"
    } else {
        "non_diegetic_music:\nN/A"
    };
    let trimmed = prompt.trim_end();
    if trimmed.is_empty() {
        line.to_owned()
    } else {
        format!("{trimmed}\n\n{line}")
    }
}

/// Format a T2VA / FL2VA segment prompt (no Ref2VA visual references): normalizes `[summary]` /
/// `[overall_soundscape]` / `[non_diegetic_music]` / `integrated_multimodal_description:` syntax,
/// strips Ref2VA-only `summary:` / `detailed_description:` headings without dropping user text,
/// and appends `audio:` and `non_diegetic_music:` lines when absent (defaulting empty fields to
/// `N/A`; matches `h3.py::_fl2va_text`).
pub fn fl2va_text(text: &str, soundscape: &str, music: &str) -> String {
    let cleaned = strip_ref2va_headings(text);
    let mut body = cleaned.trim().to_owned();
    if !has_soundscape_header(&body) {
        let s = soundscape.trim();
        let audio_line = format!("audio: {}", if s.is_empty() { "N/A" } else { s });
        if body.is_empty() {
            body = audio_line;
        } else if let Some(music_span) = parse_sections(&body).get("non_diegetic_music").copied() {
            let prefix = body[..music_span.header_start].trim_end();
            let suffix = &body[music_span.header_start..];
            if prefix.is_empty() {
                body = format!("{audio_line}\n\n{suffix}");
            } else {
                body = format!("{prefix}\n\n{audio_line}\n\n{suffix}");
            }
        } else {
            body = format!("{}\n\n{audio_line}", body.trim_end());
        }
    }
    if !body.to_ascii_lowercase().contains("non_diegetic_music")
        && !parse_sections(&body).contains_key("non_diegetic_music")
    {
        let m = music.trim();
        let music_line = format!(
            "non_diegetic_music: {}",
            if m.is_empty() { "N/A" } else { m }
        );
        if body.is_empty() {
            body = music_line;
        } else {
            body = format!("{}\n\n{music_line}", body.trim_end());
        }
    }
    body
}

/// Resolve references and synthesize the canonical 6-section Ref2VA prompt (or clean FL2VA / T2VA
/// base prompt when no visual references remain) for one segment (`story.py::segment_call`).
pub fn segment_call(
    text: &str,
    references: &[StoryReference],
    options: &SegmentCallOptions,
) -> SegmentCall {
    let pool = expand_voices(references);
    if pool.is_empty() {
        return SegmentCall {
            prompt: fl2va_text(text, &options.soundscape, &options.music),
            references: Vec::new(),
            warnings: Vec::new(),
        };
    }

    let by_key = build_by_key(&pool);
    let by_slot = build_numbering(&pool);

    let soundscape = options.soundscape.trim();
    let music = options.music.trim();

    // Collect unmatched explicit media labels (`<Picture 9>`, `<Video 1>`, etc.) for warnings.
    let mut unmatched: Vec<String> = Vec::new();
    let mut unmatched_seen: BTreeSet<String> = BTreeSet::new();
    for span_text in [text, soundscape, music] {
        for token in find_mentions(span_text) {
            if parse_media_label(&name_key(token.inner)).is_some()
                && lookup_mention(token.inner, &by_key, &by_slot).is_none()
            {
                let full = format!("<{}>", token.inner);
                if unmatched_seen.insert(full.clone()) {
                    unmatched.push(full);
                }
            }
        }
    }
    let mut warnings = Vec::new();
    if !unmatched.is_empty() {
        warnings.push(format!(
            "Segment {}: {} match no reference; left as written.",
            options.index + 1,
            unmatched.join(", ")
        ));
    }

    // Determine which references are mentioned across the text, soundscape, and music.
    let mut named: BTreeSet<String> = BTreeSet::new();
    for span_text in [text, soundscape, music] {
        for idx in mentioned_indices(span_text, &by_key, &by_slot) {
            named.insert(pool[idx].name.clone());
        }
    }
    // A character's voice follows the character whenever the character is named or forced.
    let active_owners: BTreeSet<String> = named.union(&options.forced).cloned().collect();
    for reference in &pool {
        if let Some(ref owner) = reference.voice_owner
            && active_owners.contains(owner)
        {
            named.insert(reference.name.clone());
        }
    }

    // Filter to named | forced, keeping request order with `AnchorVideo` packed last so removing
    // the plate (`qwen_sees_plate == false`) never shifts any public `<Video N>` slot.
    let mut used: Vec<StoryReference> = pool
        .iter()
        .filter(|r| named.contains(&r.name) || options.forced.contains(&r.name))
        .cloned()
        .collect();
    used.sort_by_key(|r| r.kind == StoryReferenceKind::AnchorVideo);

    let (used, left) = within_limits(&used, &options.added);
    if !left.is_empty() {
        let dropped: Vec<String> = left.iter().map(|r| format!("<{}>", r.name)).collect();
        warnings.push(format!(
            "Segment {}: H3 takes at most {H3_MAX_IMAGE_REFERENCES} pictures, \
             {H3_MAX_VIDEO_REFERENCES} videos, {H3_MAX_AUDIO_REFERENCES} sounds, so it goes without {}.",
            options.index + 1,
            dropped.join(", ")
        ));
    }

    if used.iter().all(|r| r.kind == StoryReferenceKind::Audio) {
        if used.is_empty() {
            warnings.push(format!(
                "Segment {} names none of the shot's references, so it renders without them.",
                options.index + 1
            ));
        } else {
            warnings.push(format!(
                "Segment {} names only audio and no picture, so it renders without references.",
                options.index + 1
            ));
        }
        return SegmentCall {
            prompt: fl2va_text(text, soundscape, music),
            references: Vec::new(),
            warnings,
        };
    }

    // Ref2VA path: normalize bracket / `integrated_multimodal_description:` headers to canonical
    // 6-section syntax, then seed `non_diegetic_music` before editing sections (`story.py:199`).
    let normalized_text = normalize_prompt_headers(text);
    let mut work = fill_sections(
        &normalized_text,
        &[(
            "non_diegetic_music",
            if music.is_empty() { "N/A" } else { music },
        )],
    );

    let sections = parse_sections(&work);

    // Discover `[Shot N]` spans inside `detailed_description` to bind motion clips to the
    // characters appearing in those shots.
    let shots: Vec<BTreeSet<String>> =
        if let Some(dd) = sections.get("detailed_description") {
            let markers = find_shot_markers(&work, dd.body_start, dd.body_end);
            let mut spans = Vec::with_capacity(markers.len());
            for (i, marker) in markers.iter().enumerate() {
                let end = if i + 1 < markers.len() {
                    markers[i + 1].start
                } else {
                    dd.body_end
                };
                let found: BTreeSet<String> = mentioned_indices(&work[marker.start..end], &by_key, &by_slot)
                    .into_iter()
                    .map(|idx| pool[idx].name.clone())
                    .collect();
                spans.push(found);
            }
            spans
        } else {
            Vec::new()
        };

    // Detect `(character, clip)` pairs already bound on the same line of `subject_definitions:`.
    let mut bound: BTreeSet<(String, String)> = BTreeSet::new();
    if let Some(sd) = sections.get("subject_definitions") {
        for line in work[sd.body_start..sd.body_end].lines() {
            let here = mentioned_indices(line, &by_key, &by_slot);
            for &p_idx in &here {
                if pool[p_idx].kind != StoryReferenceKind::Character {
                    continue;
                }
                for &c_idx in &here {
                    if pool[c_idx].kind == StoryReferenceKind::Video {
                        bound.insert((pool[p_idx].name.clone(), pool[c_idx].name.clone()));
                    }
                }
            }
        }
    }

    // Detect author-written lines in `retention_analysis:` so generated defaults give way.
    let mut retained: BTreeSet<(String, &'static str)> = BTreeSet::new();
    if let Some(ra) = sections.get("retention_analysis") {
        for line in work[ra.body_start..ra.body_end].lines() {
            let trimmed = line.trim_start_matches([' ', '\t', '-', '*']);
            if let Some(first) = match_leading_mention(trimmed)
                && !trimmed[first.end..]
                    .split_once(':')
                    .is_some_and(|(_, rhs)| rhs.trim().is_empty())
                && let Some(idx) = lookup_mention(first.inner, &by_key, &by_slot)
            {
                retained.insert(mention_part(first.inner, &pool[idx], &by_key));
            }
        }
    }

    let editing = used
        .iter()
        .any(|r| r.kind == StoryReferenceKind::AnchorVideo);

    // Call-local numbering for Qwen3-VL media blocks (`AnchorVideo` excluded since
    // `qwen_sees_plate == false`).
    let child_slots = build_numbering(&used);
    let mut child: BTreeMap<(String, &'static str), usize> = BTreeMap::new();
    for ((slot_kind, number), used_idx) in &child_slots {
        child.insert((used[*used_idx].name.clone(), *slot_kind), *number);
    }

    let used_names: BTreeSet<String> = used.iter().map(|r| r.name.clone()).collect();
    let characters: Vec<&StoryReference> = used
        .iter()
        .filter(|r| r.kind == StoryReferenceKind::Character)
        .collect();
    let clips: Vec<&StoryReference> = used
        .iter()
        .filter(|r| r.kind == StoryReferenceKind::Video)
        .collect();

    // Motion clip -> performing characters mapping (suppressed during plate editing).
    let mut motion: BTreeMap<String, Vec<String>> = BTreeMap::new();
    if !editing {
        for clip in &clips {
            let mut cast: BTreeSet<String> = BTreeSet::new();
            for shot_names in &shots {
                if shot_names.contains(&clip.name) {
                    cast.extend(shot_names.iter().cloned());
                }
            }
            let performers: Vec<String> = if cast.is_empty() {
                characters.iter().map(|c| c.name.clone()).collect()
            } else {
                let matched: Vec<String> = characters
                    .iter()
                    .filter(|c| cast.contains(&c.name))
                    .map(|c| c.name.clone())
                    .collect();
                if matched.is_empty() {
                    characters.iter().map(|c| c.name.clone()).collect()
                } else {
                    matched
                }
            };
            motion.insert(clip.name.clone(), performers);
        }
    }

    // Speaker tag `(S1)` attached to a voiced character in `work`.
    let mut voiced: BTreeMap<String, String> = BTreeMap::new();
    for reference in &used {
        if let Some(ref owner_name) = reference.voice_owner {
            let spk = find_speaker_tag(&work, owner_name, &pool, &by_key, &by_slot);
            voiced.insert(reference.name.clone(), spk);
        }
    }

    // Detect author-written `subject_definitions:` lines, rewrite any single mismatched
    // `<Picture N>` slot on a named image reference's line to that reference's own slot so it
    // never contradicts or duplicates, and append any missing reference `description` onto them.
    let mut own: BTreeMap<(String, &'static str), usize> = BTreeMap::new();
    let mut sd_edits: Vec<(usize, usize, String)> = Vec::new();
    let sd_start = sections.get("subject_definitions").map_or(0, |s| s.body_start);
    if let Some(sd) = sections.get("subject_definitions") {
        let mut cursor = sd.body_start;
        for raw_line in work[sd.body_start..sd.body_end].split('\n') {
            let line_start = cursor;
            let line_no_cr = raw_line.strip_suffix('\r').unwrap_or(raw_line);
            let line_end = line_start + line_no_cr.len();
            cursor += raw_line.len() + 1;
            if line_no_cr.is_empty() {
                continue;
            }
            let trimmed = line_no_cr.trim_start_matches([' ', '\t', '-', '*']);
            let Some(first) = match_leading_mention(trimmed) else {
                continue;
            };
            let Some(ref_idx) = lookup_mention(first.inner, &by_key, &by_slot) else {
                continue;
            };
            let reference = &pool[ref_idx];
            if reference.kind == StoryReferenceKind::AnchorVideo
                || !used_names.contains(&reference.name)
            {
                continue;
            }
            let cited = if reference.kind.ref_kind() != RefKind::Image {
                true
            } else {
                let pic_tokens: Vec<MentionSpan<'_>> = find_mentions(line_no_cr)
                    .into_iter()
                    .filter(|tok| {
                        parse_media_label(&name_key(tok.inner))
                            .is_some_and(|(kind, _)| kind == "picture")
                    })
                    .collect();
                if pic_tokens
                    .iter()
                    .any(|tok| lookup_mention(tok.inner, &by_key, &by_slot) == Some(ref_idx))
                {
                    true
                } else if pic_tokens.len() == 1
                    && parse_media_label(&name_key(first.inner)).is_none()
                    && let Some(global_slot) = by_slot.iter().find_map(|(&(kind, num), &idx)| {
                        (kind == "picture" && idx == ref_idx).then_some(num)
                    })
                {
                    let tok = pic_tokens[0];
                    sd_edits.push((
                        line_start + tok.start,
                        line_start + tok.end,
                        format!("<Picture {global_slot}>"),
                    ));
                    true
                } else {
                    false
                }
            };
            if cited {
                own.entry(mention_part(first.inner, reference, &by_key))
                    .or_insert(line_end);
            }
        }
    }

    // Append reference `description` onto author-written `subject_definitions:` lines and apply
    // any mismatched `<Picture N>` slot rewrites in reverse offset order so byte indices stay valid.
    for ((name, kind), &at) in &own {
        if let Some(&idx) = by_key.get(&name_key(name)) {
            let reference = &pool[idx];
            let desc = reference.description.trim();
            if *kind == reference.kind.slot_kind()
                && !desc.is_empty()
                && !work[sd_start..at].contains(desc)
            {
                sd_edits.push((at, at, format!(" {desc}")));
            }
        }
    }
    sd_edits.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    for (start, end, replacement) in sd_edits {
        work.replace_range(start..end, &replacement);
    }

    // Renumber `<Picture N>` / `<Audio N>` / `<Video N>` labels to call-local 1-based slots.
    work = renumber_media_mentions(&work, &pool, &by_key, &by_slot, &child);
    let soundscape_renumbered =
        renumber_media_mentions(soundscape, &pool, &by_key, &by_slot, &child);

    // Synthesize `subject_definitions:`, `retention_analysis:`, and `[task + task]` tags.
    let mut definitions: Vec<String> = Vec::new();
    let mut retention: Vec<String> = Vec::new();
    let mut tasks: BTreeSet<&'static str> = BTreeSet::new();
    if editing {
        tasks.insert("video editing");
    }
    if options.continues {
        tasks.insert("video continuation");
    }
    if options.keyframes {
        tasks.insert("keyframe completion");
    }
    if used
        .iter()
        .any(|r| !matches!(r.kind, StoryReferenceKind::Audio | StoryReferenceKind::AnchorVideo))
    {
        tasks.insert("reference generation");
    }

    let format_slot = |name: &str, slot_kind: &'static str| -> String {
        let num = child[&(name.to_owned(), slot_kind)];
        let cap = match slot_kind {
            "picture" => "Picture",
            "audio" => "Audio",
            "video" => "Video",
            _ => slot_kind,
        };
        format!("<{cap} {num}>")
    };

    for reference in &used {
        // `AnchorVideo` (`plate`, `qwen_sees_plate == false`) is NEVER named as `<Video N>` in
        // `subject_definitions:` or `retention_analysis:`.
        if reference.kind == StoryReferenceKind::AnchorVideo {
            continue;
        }
        let slot = format_slot(&reference.name, reference.kind.slot_kind());
        let def_idx = definitions.len();
        if let Some(ref owner_name) = reference.voice_owner {
            let spk = voiced.get(&reference.name).map(String::as_str).unwrap_or("");
            definitions.push(format!(
                "{slot} is the voice-timbre reference for <{owner_name}>{spk}."
            ));
            tasks.insert("audio reference");
        } else if reference.kind == StoryReferenceKind::Audio {
            definitions.push(format!(
                "{slot} is the supplied audio reference for <{}>.",
                reference.name
            ));
            tasks.insert("audio reuse");
        } else if reference.kind == StoryReferenceKind::Video {
            let role = if editing {
                "source video"
            } else {
                "motion and camera reference"
            };
            let who = motion
                .get(&reference.name)
                .filter(|m| !m.is_empty())
                .map(|m| format!(" for {}", join_angle_names(m)))
                .unwrap_or_default();
            if parse_media_label(&reference.name).is_some() {
                definitions.push(format!("{slot} is the {role}{who}."));
            } else {
                definitions.push(format!("<{}> is the {role} in {slot}{who}.", reference.name));
            }
            if reference.use_audio {
                let sound = format_slot(&reference.name, "audio");
                if !own.contains_key(&(reference.name.clone(), "audio")) {
                    definitions.push(format!(
                        "{sound} is the synchronized audio track of {slot}."
                    ));
                }
                if !retained.contains(&(reference.name.clone(), "audio")) {
                    tasks.insert("audio reuse");
                }
            }
        } else if reference.kind == StoryReferenceKind::WorldState {
            let where_clause = if !characters.is_empty() {
                "where each person and object stands."
            } else {
                "where everything in it stands."
            };
            definitions.push(format!(
                "<{}> is the world state shown in {slot}: how the set is arranged and {where_clause}",
                reference.name
            ));
            if options.added.contains(&reference.name) {
                let kept = if !characters.is_empty() {
                    "each person's and object's position"
                } else {
                    "where everything in it stands"
                };
                retention.push(format!(
                    "<{}>: attribute_transfer - keep the set's arrangement and {kept} from {slot}, \
                     not its exact frame, framing or moment.",
                    reference.name
                ));
            } else if !retained.contains(&(reference.name.clone(), "picture"))
                && !options.retained.contains_key(&name_key(&reference.name))
            {
                let layout = if !characters.is_empty() {
                    "characters and background"
                } else {
                    "the set"
                };
                retention.push(format!(
                    "<{}>: attribute_transfer - use the layout of {layout} in {slot} as a starting point, \
                     not its exact frame, framing or moment.",
                    reference.name
                ));
            }
        } else {
            let mut moves = Vec::new();
            for clip in &clips {
                let performs = motion
                    .get(&clip.name)
                    .is_some_and(|m| m.iter().any(|n| n == &reference.name));
                if performs && !bound.contains(&(reference.name.clone(), clip.name.clone())) {
                    if parse_media_label(&clip.name).is_some() {
                        moves.push(format_slot(&clip.name, "video"));
                    } else {
                        moves.push(format!("<{}>", clip.name));
                    }
                }
            }
            let binding = if moves.is_empty() {
                String::new()
            } else {
                format!(", whose movements come from {}", moves.join(" and "))
            };
            definitions.push(format!(
                "<{}> is the {} shown in {slot}{binding}.",
                reference.name,
                reference.kind.role_name()
            ));
        }

        if own.contains_key(&(reference.name.clone(), reference.kind.slot_kind())) {
            definitions.remove(def_idx);
        } else if !reference.description.trim().is_empty() {
            definitions[def_idx].push_str(&format!(" {}\n", reference.description.trim()));
        }

        if !retained.contains(&(reference.name.clone(), reference.kind.slot_kind())) {
            if let Some(line) = options.retained.get(&name_key(&reference.name)) {
                retention.push(format!("<{}>: {line}", reference.name));
            } else if reference.kind.ref_kind() == RefKind::Image
                && reference.kind != StoryReferenceKind::WorldState
            {
                retention.push(format!("<{}>: {KEEP_LOOK_RETENTION}", reference.name));
            }
        }
    }

    let tag = STORY_TASKS
        .iter()
        .copied()
        .filter(|t| tasks.contains(t))
        .collect::<Vec<_>>()
        .join(" + ");

    let given = parse_summary_tasks(&work);
    if !given.is_empty() {
        let given_set: BTreeSet<String> = given.iter().map(|t| t.to_ascii_lowercase()).collect();
        let expected_set: BTreeSet<String> = tasks.iter().map(|&t| t.to_owned()).collect();
        if given_set != expected_set {
            warnings.push(format!(
                "Segment {}: the summary's [{}] is not what its references are, so it goes as [{tag}]",
                options.index + 1,
                given.join(" + ")
            ));
        }
    }

    let sections_after = parse_sections(&work);
    let has_summary = sections_after.contains_key("summary");
    if let Some(sum) = sections_after.get("summary") {
        if !given.is_empty()
            && let Some((inner_start, inner_end)) =
                match_bracket_prefix(&work, sum.body_start, sum.body_end)
        {
            work.replace_range(inner_start..inner_end, &tag);
        } else {
            let body_slice = &work[sum.body_start..sum.body_end];
            let trimmed_start = body_slice.trim_start();
            if !trimmed_start.is_empty() {
                let insert_at = sum.body_end - trimmed_start.len();
                work.insert_str(insert_at, &format!("[{tag}] "));
            } else {
                work.insert_str(sum.body_start, &format!("\n[{tag}]"));
            }
        }
    }

    let defs_joined = definitions.join("\n");
    let ret_joined = retention.join("\n");
    let summary_add = if has_summary {
        String::new()
    } else {
        format!("[{tag}]")
    };
    let soundscape_add = if !soundscape_renumbered.is_empty() {
        soundscape_renumbered.as_str()
    } else if has_soundscape_header(&work) {
        ""
    } else {
        "N/A"
    };

    let prompt = fill_sections(
        &work,
        &[
            ("subject_definitions", defs_joined.as_str()),
            ("summary", summary_add.as_str()),
            ("retention_analysis", ret_joined.as_str()),
            ("overall_soundscape", soundscape_add),
        ],
    );

    SegmentCall {
        prompt,
        references: used,
        warnings,
    }
}

// ============================================================================
// Internal zero-regex parsers & helpers
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct MentionSpan<'a> {
    start: usize,
    end: usize,
    inner: &'a str,
}

#[derive(Debug, Clone, Copy)]
struct SectionSpan {
    header_start: usize,
    body_start: usize,
    body_end: usize,
}

#[derive(Debug, Clone, Copy)]
struct ShotMarker {
    start: usize,
}

fn find_mentions(text: &str) -> Vec<MentionSpan<'_>> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let mut j = i + 1;
            let mut closed = None;
            while j < bytes.len() {
                match bytes[j] {
                    b'>' => {
                        if j > i + 1 {
                            closed = Some(j);
                        }
                        break;
                    }
                    b'<' | b'\n' => break,
                    _ => j += 1,
                }
            }
            if let Some(close) = closed {
                out.push(MentionSpan {
                    start: i,
                    end: close + 1,
                    inner: &text[i + 1..close],
                });
                i = close + 1;
                continue;
            }
            if j < bytes.len() && bytes[j] == b'<' {
                i = j;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn match_leading_mention(text: &str) -> Option<MentionSpan<'_>> {
    let bytes = text.as_bytes();
    if bytes.first() != Some(&b'<') {
        return None;
    }
    let mut j = 1;
    while j < bytes.len() {
        match bytes[j] {
            b'>' => {
                if j > 1 {
                    return Some(MentionSpan {
                        start: 0,
                        end: j + 1,
                        inner: &text[1..j],
                    });
                }
                return None;
            }
            b'<' | b'\n' => return None,
            _ => j += 1,
        }
    }
    None
}

fn parse_media_label(raw: &str) -> Option<(&'static str, usize)> {
    let mut parts = raw.split_whitespace();
    let kind_raw = parts.next()?;
    let num_raw = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let kind = if kind_raw.eq_ignore_ascii_case("picture") {
        "picture"
    } else if kind_raw.eq_ignore_ascii_case("audio") {
        "audio"
    } else if kind_raw.eq_ignore_ascii_case("video") {
        "video"
    } else {
        return None;
    };
    if num_raw.is_empty() || !num_raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let num = num_raw.parse::<usize>().ok()?;
    Some((kind, num))
}

fn build_by_key(pool: &[StoryReference]) -> BTreeMap<String, usize> {
    let mut map = BTreeMap::new();
    for (idx, r) in pool.iter().enumerate() {
        map.insert(name_key(&r.name), idx);
    }
    map
}

/// Assign 1-based `<Picture N>`, `<Audio N>`, `<Video N>` slots in order, excluding `AnchorVideo`
/// (`qwen_sees_plate == false`). A video with `use_audio == true` takes an `<Audio N>` slot right
/// before its `<Video N>` slot (`story.py::_numbering`).
fn build_numbering(references: &[StoryReference]) -> BTreeMap<(&'static str, usize), usize> {
    let mut counts: [usize; 3] = [0; 3]; // 0=picture, 1=audio, 2=video
    let mut slots = BTreeMap::new();
    for (idx, r) in references.iter().enumerate() {
        if r.kind == StoryReferenceKind::AnchorVideo {
            continue;
        }
        if r.kind == StoryReferenceKind::Video && r.use_audio {
            counts[1] += 1;
            slots.insert(("audio", counts[1]), idx);
            counts[2] += 1;
            slots.insert(("video", counts[2]), idx);
        } else {
            let slot = r.kind.slot_kind();
            let ci = match slot {
                "picture" => 0,
                "audio" => 1,
                _ => 2,
            };
            counts[ci] += 1;
            slots.insert((slot, counts[ci]), idx);
        }
    }
    slots
}

fn lookup_mention(
    inner: &str,
    by_key: &BTreeMap<String, usize>,
    by_slot: &BTreeMap<(&'static str, usize), usize>,
) -> Option<usize> {
    let key = name_key(inner);
    if let Some(&idx) = by_key.get(&key) {
        return Some(idx);
    }
    let media = parse_media_label(&key)?;
    by_slot.get(&media).copied()
}

fn mention_part(
    inner: &str,
    reference: &StoryReference,
    by_key: &BTreeMap<String, usize>,
) -> (String, &'static str) {
    let key = name_key(inner);
    let named = by_key.contains_key(&key);
    let slot = if !named
        && let Some((media_kind, _)) = parse_media_label(&key)
    {
        media_kind
    } else {
        reference.kind.slot_kind()
    };
    (reference.name.clone(), slot)
}

fn mentioned_indices(
    span: &str,
    by_key: &BTreeMap<String, usize>,
    by_slot: &BTreeMap<(&'static str, usize), usize>,
) -> Vec<usize> {
    let mut seen: BTreeSet<usize> = BTreeSet::new();
    let mut out = Vec::new();
    for token in find_mentions(span) {
        if let Some(idx) = lookup_mention(token.inner, by_key, by_slot)
            && seen.insert(idx)
        {
            out.push(idx);
        }
    }
    out
}

fn within_limits(
    used: &[StoryReference],
    added: &BTreeSet<String>,
) -> (Vec<StoryReference>, Vec<StoryReference>) {
    let mut kept_flags = vec![true; used.len()];
    let mut left = Vec::new();

    let mut drop_order: Vec<usize> = Vec::new();
    for (i, r) in used.iter().enumerate() {
        if added.contains(&r.name) {
            drop_order.push(i);
        }
    }
    for (i, r) in used.iter().enumerate().rev() {
        if !added.contains(&r.name) && r.kind != StoryReferenceKind::AnchorVideo {
            drop_order.push(i);
        }
    }

    for idx in drop_order {
        let kind = used[idx].kind.ref_kind();
        let limit = match kind {
            RefKind::Image => H3_MAX_IMAGE_REFERENCES,
            RefKind::Video => H3_MAX_VIDEO_REFERENCES,
            RefKind::Audio => H3_MAX_AUDIO_REFERENCES,
        };
        let kept_total = kept_flags.iter().filter(|&&k| k).count();
        let kept_of_kind = used
            .iter()
            .enumerate()
            .filter(|(i, r)| kept_flags[*i] && r.kind.ref_kind() == kind)
            .count();
        if kept_of_kind > limit || kept_total > H3_MAX_REFERENCES {
            kept_flags[idx] = false;
            left.push(used[idx].clone());
        }
    }

    let kept = used
        .iter()
        .enumerate()
        .filter(|(i, _)| kept_flags[*i])
        .map(|(_, r)| r.clone())
        .collect();
    (kept, left)
}

#[derive(Debug, Clone, Copy)]
struct ParsedSectionLine {
    canonical: &'static str,
    body_start: usize,
    is_bracket: bool,
    is_integrated_multimodal: bool,
}

fn canonicalize_header_token(raw: &str) -> Option<(&'static str, bool)> {
    let trimmed = raw.trim_matches([' ', '\t']);
    if trimmed.is_empty()
        || trimmed.starts_with(['_', '-'])
        || trimmed.ends_with(['_', '-'])
    {
        return None;
    }
    let mut norm = String::with_capacity(trimmed.len());
    let mut prev_sep = false;
    for ch in trimmed.chars() {
        if matches!(ch, ' ' | '_' | '-') {
            if !prev_sep {
                norm.push('_');
                prev_sep = true;
            }
        } else {
            norm.push(ch.to_ascii_lowercase());
            prev_sep = false;
        }
    }
    if norm == "integrated_multimodal_description" {
        return Some(("detailed_description", true));
    }
    STORY_SECTIONS
        .iter()
        .copied()
        .find(|&s| s == norm)
        .map(|s| (s, false))
}

fn normalize_section_header(raw: &str) -> Option<&'static str> {
    canonicalize_header_token(raw)
        .filter(|&(_, is_imd)| !is_imd)
        .map(|(canon, _)| canon)
}

fn parse_section_line(line: &str) -> Option<ParsedSectionLine> {
    let indent = line
        .bytes()
        .take_while(|&b| b == b' ' || b == b'\t')
        .count();
    let rest = &line[indent..];
    if let Some(after_open) = rest.strip_prefix('[')
        && let Some(close_rel) = after_open.find(']')
    {
        let inner = &after_open[..close_rel];
        if let Some((canonical, is_integrated_multimodal)) = canonicalize_header_token(inner) {
            let after_close = &after_open[close_rel + 1..];
            if after_close.is_empty() {
                return Some(ParsedSectionLine {
                    canonical,
                    body_start: indent + 1 + close_rel + 1,
                    is_bracket: true,
                    is_integrated_multimodal,
                });
            }
            if after_close.starts_with(':') {
                return Some(ParsedSectionLine {
                    canonical,
                    body_start: indent + 1 + close_rel + 2,
                    is_bracket: true,
                    is_integrated_multimodal,
                });
            }
            if after_close.starts_with([' ', '\t']) {
                return Some(ParsedSectionLine {
                    canonical,
                    body_start: indent + 1 + close_rel + 1,
                    is_bracket: true,
                    is_integrated_multimodal,
                });
            }
        }
    }
    if let Some(colon_rel) = rest.find(':') {
        let candidate = &rest[..colon_rel];
        if let Some((canonical, is_integrated_multimodal)) = canonicalize_header_token(candidate) {
            return Some(ParsedSectionLine {
                canonical,
                body_start: indent + colon_rel + 1,
                is_bracket: false,
                is_integrated_multimodal,
            });
        }
    }
    None
}

fn parse_sections(text: &str) -> BTreeMap<&'static str, SectionSpan> {
    let mut headers: Vec<(&'static str, usize, usize)> = Vec::new();
    let mut line_start = 0usize;
    for raw_line in text.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if let Some(parsed) = parse_section_line(line) {
            headers.push((parsed.canonical, line_start, line_start + parsed.body_start));
        }
        line_start += raw_line.len() + 1;
    }

    let mut found: BTreeMap<&'static str, SectionSpan> = BTreeMap::new();
    for (i, &(name, header_start, body_start)) in headers.iter().enumerate() {
        let body_end = if i + 1 < headers.len() {
            headers[i + 1].1
        } else {
            text.len()
        };
        found.entry(name).or_insert(SectionSpan {
            header_start,
            body_start,
            body_end,
        });
    }

    let lead = headers.first().map_or(text.len(), |h| h.1);
    if !found.contains_key("detailed_description") && !text[..lead].trim().is_empty() {
        found.insert(
            "detailed_description",
            SectionSpan {
                header_start: 0,
                body_start: 0,
                body_end: lead,
            },
        );
    }
    found
}

fn find_shot_markers(text: &str, start: usize, end: usize) -> Vec<ShotMarker> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = start;
    while i < end {
        if bytes[i] == b'['
            && i + 5 <= end
            && bytes[i + 1..i + 5].eq_ignore_ascii_case(b"shot")
        {
            let mut j = i + 5;
            while j < end && matches!(bytes[j], b' ' | b'\t' | b'\r' | b'\n') {
                j += 1;
            }
            let digits_start = j;
            while j < end && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > digits_start && j < end && bytes[j] == b']' {
                out.push(ShotMarker { start: i });
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn find_speaker_tag(
    span: &str,
    owner_name: &str,
    pool: &[StoryReference],
    by_key: &BTreeMap<String, usize>,
    by_slot: &BTreeMap<(&'static str, usize), usize>,
) -> String {
    for token in find_mentions(span) {
        if let Some(idx) = lookup_mention(token.inner, by_key, by_slot)
            && pool[idx].name == owner_name
            && let Some(tag) = match_speaker_after(&span[token.end..])
        {
            return format!(" ({tag})");
        }
    }
    String::new()
}

fn match_speaker_after(after: &str) -> Option<&str> {
    let trimmed = after.trim_start();
    let bytes = trimmed.as_bytes();
    if bytes.first() != Some(&b'(') || bytes.get(1) != Some(&b'S') {
        return None;
    }
    let mut j = 2;
    while j < bytes.len() && bytes[j].is_ascii_digit() {
        j += 1;
    }
    if j > 2 && bytes.get(j) == Some(&b')') {
        Some(&trimmed[1..j])
    } else {
        None
    }
}

fn match_bracket_prefix(text: &str, start: usize, end: usize) -> Option<(usize, usize)> {
    let slice = &text[start..end];
    let ws = slice.len() - slice.trim_start().len();
    let open = start + ws;
    if open >= end || text.as_bytes()[open] != b'[' {
        return None;
    }
    let rest = &text[open + 1..end];
    let close_rel = rest.find([']', '\n'])?;
    if rest.as_bytes()[close_rel] == b']' {
        Some((open + 1, open + 1 + close_rel))
    } else {
        None
    }
}

fn parse_summary_tasks(text: &str) -> Vec<String> {
    let sections = parse_sections(text);
    let Some(sum) = sections.get("summary") else {
        return Vec::new();
    };
    let Some((inner_start, inner_end)) = match_bracket_prefix(text, sum.body_start, sum.body_end)
    else {
        return Vec::new();
    };
    let given: Vec<String> = text[inner_start..inner_end]
        .split('+')
        .map(|part| part.trim().to_owned())
        .collect();
    if given.is_empty() {
        return Vec::new();
    }
    let all_valid = given.iter().all(|g| {
        let lower = g.to_ascii_lowercase();
        STORY_TASKS.iter().any(|&t| t == lower)
    });
    if all_valid { given } else { Vec::new() }
}

fn parse_own_retention_line(line: &str) -> Option<(&str, &str)> {
    let rest = line.trim_start_matches([' ', '\t', '*', '-']);
    let mention = match_leading_mention(rest)?;
    let mut after = rest[mention.end..].trim_start_matches([' ', '\t']);
    if after.starts_with('(')
        && after
            .as_bytes()
            .get(1..12)
            .is_some_and(|b| b.eq_ignore_ascii_case(b"appears in "))
    {
        let close = after.find(')')?;
        after = after[close + 1..].trim_start_matches([' ', '\t']);
    }
    let body = after.strip_prefix(':')?.trim();
    if body.is_empty() {
        return None;
    }
    Some((mention.inner, body))
}

fn renumber_media_mentions(
    text: &str,
    pool: &[StoryReference],
    by_key: &BTreeMap<String, usize>,
    by_slot: &BTreeMap<(&'static str, usize), usize>,
    child: &BTreeMap<(String, &'static str), usize>,
) -> String {
    let mentions = find_mentions(text);
    if mentions.is_empty() {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    for token in mentions {
        out.push_str(&text[cursor..token.start]);
        let key = name_key(token.inner);
        let replaced = if parse_media_label(&key).is_some()
            && let Some(idx) = lookup_mention(token.inner, by_key, by_slot)
        {
            let reference = &pool[idx];
            let p = mention_part(token.inner, reference, by_key);
            child.get(&p).map(|&num| {
                let cap = match p.1 {
                    "picture" => "Picture",
                    "audio" => "Audio",
                    "video" => "Video",
                    other => other,
                };
                format!("<{cap} {num}>")
            })
        } else {
            None
        };
        if let Some(rep) = replaced {
            out.push_str(&rep);
        } else {
            out.push_str(&text[token.start..token.end]);
        }
        cursor = token.end;
    }
    out.push_str(&text[cursor..]);
    out
}

fn join_angle_names(names: &[String]) -> String {
    let tokens: Vec<String> = names.iter().map(|n| format!("<{n}>")).collect();
    match tokens.len() {
        0 => String::new(),
        1 => tokens[0].clone(),
        _ => format!(
            "{} and {}",
            tokens[..tokens.len() - 1].join(", "),
            tokens[tokens.len() - 1]
        ),
    }
}

fn fill_sections(text: &str, raw_additions: &[(&'static str, &str)]) -> String {
    let mut ordered: Vec<(&'static str, &str)> = Vec::new();
    for &sec in &STORY_SECTIONS {
        if let Some(&(_, val)) = raw_additions
            .iter()
            .find(|&&(name, val)| name == sec && !val.is_empty())
        {
            ordered.push((sec, val));
        }
    }
    if text.trim().is_empty() {
        return ordered
            .iter()
            .map(|(name, value)| format!("{name}:\n{value}"))
            .collect::<Vec<_>>()
            .join("\n\n");
    }

    let found = parse_sections(text);
    // Tuple: `(start, order, end, insert)` sorted descending so earlier-ordered insertions at the
    // same byte offset land BEFORE later-ordered ones (exact match with `story.py::_fill`).
    let mut edits: Vec<(usize, usize, usize, String)> = Vec::new();
    for (order, &(name, addition)) in ordered.iter().enumerate() {
        if let Some(span) = found.get(name) {
            let body = text[span.body_start..span.body_end].trim();
            if !body.is_empty()
                && (name == "non_diegetic_music" || addition.eq_ignore_ascii_case("N/A"))
            {
                continue;
            }
            if body.eq_ignore_ascii_case("N/A") {
                if let Some(rel) = text[span.body_start..span.body_end].find(body) {
                    let at = span.body_start + rel;
                    edits.push((at, order, at + body.len(), addition.to_owned()));
                }
            } else {
                let at = span.body_start + text[span.body_start..span.body_end].trim_end().len();
                edits.push((at, order, at, format!("\n{addition}")));
            }
            continue;
        }
        let sec_idx = STORY_SECTIONS.iter().position(|&s| s == name).unwrap_or(0);
        let later = STORY_SECTIONS[sec_idx + 1..]
            .iter()
            .filter_map(|&n| found.get(n).map(|s| s.header_start))
            .min();
        let section = format!("{name}:\n{addition}");
        if let Some(at) = later {
            edits.push((at, order, at, format!("{section}\n\n")));
        } else {
            let at = text.trim_end().len();
            edits.push((at, order, at, format!("\n\n{section}")));
        }
    }

    let implicit_dd = found
        .get("detailed_description")
        .is_some_and(|s| s.header_start == 0 && s.body_start == 0);
    if implicit_dd && edits.iter().any(|e| e.0 == 0) {
        edits.push((0, ordered.len(), 0, "detailed_description:\n".to_owned()));
    }

    edits.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
    });

    let mut out = text.to_owned();
    for (start, _, end, insert) in edits {
        out.replace_range(start..end, &insert);
    }
    out
}

fn strip_ref2va_headings(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while !rest.is_empty() {
        let (line, next) = match rest.find('\n') {
            Some(nl) => (&rest[..nl], &rest[nl + 1..]),
            None => (rest, ""),
        };
        let had_nl = rest.len() > line.len();
        let line_no_cr = line.strip_suffix('\r').unwrap_or(line);
        if let Some(parsed) = parse_section_line(line_no_cr) {
            let after_ws = line_no_cr[parsed.body_start..].trim_start_matches([' ', '\t']);
            if parsed.is_integrated_multimodal {
                if parsed.is_bracket {
                    out.push_str("integrated_multimodal_description:");
                    if !after_ws.is_empty() {
                        out.push(' ');
                        out.push_str(after_ws);
                    }
                    if had_nl {
                        out.push('\n');
                    }
                } else {
                    out.push_str(line);
                    if had_nl {
                        out.push('\n');
                    }
                }
            } else if matches!(parsed.canonical, "summary" | "detailed_description") {
                if !after_ws.is_empty() {
                    out.push_str(after_ws);
                    if had_nl {
                        out.push('\n');
                    }
                }
                // If nothing followed the heading on this line, drop the heading + its newline.
            } else if parsed.is_bracket {
                out.push_str(parsed.canonical);
                out.push(':');
                if !after_ws.is_empty() {
                    out.push(' ');
                    out.push_str(after_ws);
                }
                if had_nl {
                    out.push('\n');
                }
            } else {
                out.push_str(line);
                if had_nl {
                    out.push('\n');
                }
            }
        } else {
            out.push_str(line);
            if had_nl {
                out.push('\n');
            }
        }
        rest = next;
    }
    out
}

fn has_soundscape_header(text: &str) -> bool {
    for raw_line in text.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if parse_section_line(line).is_some_and(|p| p.canonical == "overall_soundscape") {
            return true;
        }
        let trimmed = line.trim_start_matches([' ', '\t']);
        if let Some(colon) = trimmed.find(':') {
            let head = trimmed[..colon].trim_end_matches([' ', '\t']);
            if head.eq_ignore_ascii_case("audio")
                || normalize_section_header(head) == Some("overall_soundscape")
            {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn name_key_matches_story_py_and_calcifer() {
        assert_eq!(name_key("Hero_One"), "hero one");
        assert_eq!(name_key("hero-one"), "hero one");
        assert_eq!(name_key("  Hero   One "), "hero one");
        assert_eq!(name_key("Picture_1"), "picture 1");
        assert_eq!(name_key("Theo's voice"), "theo's voice");
    }

    #[test]
    fn unique_names_deduplicates_case_and_separator_insensitively() {
        let mut refs = vec![
            StoryReference::new("Bob", StoryReferenceKind::Character),
            StoryReference::new("bob", StoryReferenceKind::Character),
            StoryReference::new("Bob-2", StoryReferenceKind::Prop),
        ];
        let warnings = unique_names(&mut refs);
        assert_eq!(refs[0].name, "Bob");
        assert_eq!(refs[1].name, "bob 2");
        assert_eq!(refs[2].name, "Bob-2 2");
        assert_eq!(warnings.len(), 2);
        assert!(warnings[0].contains("<bob 2>"));
    }

    #[test]
    fn t2va_and_fl2va_base_format_and_encoder_prompt_music_suppression() {
        let call = segment_call(
            "A quiet mountain lake at dusk.",
            &[],
            &SegmentCallOptions::default(),
        );
        assert!(call.references.is_empty());
        assert!(call.warnings.is_empty());
        assert!(!call.prompt.contains("subject_definitions:"));
        assert!(!call.prompt.contains("retention_analysis:"));
        assert!(call.prompt.contains("A quiet mountain lake at dusk."));
        assert!(call.prompt.contains("audio: N/A"));
        assert!(call.prompt.contains("non_diegetic_music: N/A"));

        // `encoder_prompt` appends task-appropriate `non_diegetic_music` only when absent.
        assert_eq!(
            encoder_prompt(true, "A quiet lake"),
            "A quiet lake\n\nnon_diegetic_music: N/A"
        );
        assert_eq!(
            encoder_prompt(false, "A quiet lake"),
            "A quiet lake\n\nnon_diegetic_music:\nN/A"
        );
        let already = "A quiet lake\n\nnon_diegetic_music: Soft piano";
        assert_eq!(encoder_prompt(true, already), already);
        let hyphenated = "A quiet lake\n\nNon-Diegetic Music:\nSoft piano";
        assert_eq!(encoder_prompt(false, hyphenated), hyphenated);
    }

    #[test]
    fn multi_character_and_environment_ref2va_synthesizes_six_canonical_sections() {
        let refs = vec![
            StoryReference::new("Theo", StoryReferenceKind::Character)
                .with_description("Weathered harbor captain in a navy wool coat."),
            StoryReference::new("Juno", StoryReferenceKind::Character)
                .with_description("Young marine biologist wearing yellow rain gear."),
            StoryReference::new("Dock", StoryReferenceKind::Background)
                .with_description("Foggy wooden pier lined with coiled ropes."),
            StoryReference::new("UnusedProp", StoryReferenceKind::Prop),
        ];
        let opts = SegmentCallOptions {
            soundscape: "Lapping harbor water and distant foghorn.".into(),
            music: String::new(),
            keyframes: true,
            ..SegmentCallOptions::default()
        };
        let call = segment_call(
            "summary:\n<Theo> and <juno> meet on <Dock> at dawn.\n\ndetailed_description:\n[Shot 1] <Theo> hands a lantern to <Juno> on <Dock>.",
            &refs,
            &opts,
        );

        assert!(call.warnings.is_empty());
        assert_eq!(call.references.len(), 3, "unmentioned <UnusedProp> dropped");
        let p = &call.prompt;

        // Exact canonical section order.
        let positions: Vec<usize> = STORY_SECTIONS
            .iter()
            .map(|sec| {
                p.find(&format!("{sec}:"))
                    .unwrap_or_else(|| panic!("missing section {sec}: in:\n{p}"))
            })
            .collect();
        assert!(
            positions.windows(2).all(|w| w[0] < w[1]),
            "sections out of canonical order: {positions:?}\n{p}"
        );

        assert!(p.contains(
            "<Theo> is the character shown in <Picture 1>. Weathered harbor captain in a navy wool coat."
        ));
        assert!(p.contains(
            "<Juno> is the character shown in <Picture 2>. Young marine biologist wearing yellow rain gear."
        ));
        assert!(p.contains(
            "<Dock> is the background shown in <Picture 3>. Foggy wooden pier lined with coiled ropes."
        ));
        assert!(p.contains("[keyframe completion + reference generation] <Theo> and <juno> meet on <Dock> at dawn."));
        assert!(p.contains(&format!("<Theo>: {KEEP_LOOK_RETENTION}")));
        assert!(p.contains(&format!("<Juno>: {KEEP_LOOK_RETENTION}")));
        assert!(p.contains(&format!("<Dock>: {KEEP_LOOK_RETENTION}")));
        assert!(p.contains("overall_soundscape:\nLapping harbor water and distant foghorn."));
        assert!(p.contains("non_diegetic_music:\nN/A"));
    }

    #[test]
    fn character_voice_reference_follows_character_and_adds_audio_reference_task() {
        let refs = vec![
            StoryReference::new("Theo", StoryReferenceKind::Character).with_voice(true),
        ];
        let call = segment_call(
            "[Shot 1] <Theo> (S1) says, \"Cast off the bow line!\"",
            &refs,
            &SegmentCallOptions::default(),
        );
        assert_eq!(call.references.len(), 2);
        assert_eq!(call.references[0].name, "Theo");
        assert_eq!(call.references[1].name, "Theo's voice");
        assert_eq!(call.references[1].kind, StoryReferenceKind::Audio);
        assert!(
            call.prompt
                .contains("<Audio 1> is the voice-timbre reference for <Theo> (S1).")
        );
        assert!(
            call.prompt
                .contains("summary:\n[reference generation + audio reference]")
        );
    }

    #[test]
    fn plate_anchor_video_packs_last_and_never_emits_dangling_video_1() {
        let refs = vec![
            StoryReference::new("Plate", StoryReferenceKind::AnchorVideo),
            StoryReference::new("Hero", StoryReferenceKind::Character),
        ];
        let mut forced = BTreeSet::new();
        forced.insert("Plate".to_owned());
        let opts = SegmentCallOptions {
            forced,
            ..SegmentCallOptions::default()
        };
        let call = segment_call("Replace the main subject with <Hero>.", &refs, &opts);

        // AnchorVideo MUST pack last after public references.
        assert_eq!(call.references.len(), 2);
        assert_eq!(call.references[0].name, "Hero");
        assert_eq!(call.references[1].name, "Plate");
        assert_eq!(call.references[1].kind, StoryReferenceKind::AnchorVideo);

        // MUST include `[video editing + reference generation]` and NEVER emit `<Video 1>` or `<Plate>`.
        assert!(
            call.prompt
                .contains("summary:\n[video editing + reference generation]")
        );
        assert!(
            call.prompt
                .contains("<Hero> is the character shown in <Picture 1>.")
        );
        assert!(
            !call.prompt.contains("<Video 1>"),
            "plate anchor_video must NEVER emit dangling <Video 1>:\n{}",
            call.prompt
        );
        assert!(
            !call.prompt.contains("<Plate>"),
            "plate anchor_video must NEVER appear in subject_definitions or retention_analysis:\n{}",
            call.prompt
        );
    }

    #[test]
    fn user_authored_subject_definitions_retention_and_world_state_preserved() {
        let refs = vec![
            StoryReference::new("Theo", StoryReferenceKind::Character)
                .with_description("Navy wool coat."),
            StoryReference::new("SetLayout", StoryReferenceKind::WorldState),
        ];
        let text = "\
subject_definitions:
<Theo> is the grizzled sailor in <Picture 1>.

summary:
[reference generation] <Theo> crosses <SetLayout>.

retention_analysis:
<Theo>: fully_preserved - keep his exact face and wool coat.

detailed_description:
[Shot 1] <Theo> walks across <SetLayout>.";

        let call = segment_call(text, &refs, &SegmentCallOptions::default());
        assert!(call.warnings.is_empty());
        // Author's subject_definition preserved (no duplicate line), description appended once.
        assert_eq!(
            call.prompt.matches("<Theo> is the").count(),
            1,
            "should not duplicate user-authored subject_definition:\n{}",
            call.prompt
        );
        assert!(
            call.prompt
                .contains("<Theo> is the grizzled sailor in <Picture 1>. Navy wool coat.")
        );
        // Author's retention line preserved (no duplicate default line).
        assert_eq!(
            call.prompt.matches("<Theo>:").count(),
            1,
            "should not duplicate user-authored retention line:\n{}",
            call.prompt
        );
        // WorldState gets `attribute_transfer`.
        assert!(
            call.prompt
                .contains("<SetLayout>: attribute_transfer - use the layout")
        );
    }

    #[test]
    fn media_slot_renumbering_remaps_to_call_local_indices() {
        let refs = vec![
            StoryReference::new("Unused", StoryReferenceKind::Character),
            StoryReference::new("Juno", StoryReferenceKind::Character),
        ];
        // Global `<Picture 2>` refers to Juno, who becomes call-local `<Picture 1>`.
        let call = segment_call(
            "<Picture 2> looks out over the sea.",
            &refs,
            &SegmentCallOptions::default(),
        );
        assert_eq!(call.references.len(), 1);
        assert_eq!(call.references[0].name, "Juno");
        assert!(
            call.prompt
                .contains("<Juno> is the character shown in <Picture 1>.")
        );
        assert!(call.prompt.contains("<Picture 1> looks out over the sea."));
        assert!(!call.prompt.contains("<Picture 2>"));
    }

    #[test]
    fn empty_soundscape_and_music_default_to_na_and_audio_only_falls_back() {
        let audio_only = vec![StoryReference::new("Song", StoryReferenceKind::Audio)];
        let call = segment_call(
            "Play <Song> gently.",
            &audio_only,
            &SegmentCallOptions::default(),
        );
        assert!(call.references.is_empty());
        assert!(
            call.warnings
                .iter()
                .any(|w| w.contains("names only audio and no picture"))
        );
        assert!(!call.prompt.contains("subject_definitions:"));
        assert!(call.prompt.contains("audio: N/A"));
        assert!(call.prompt.contains("non_diegetic_music: N/A"));
    }

    #[test]
    fn video_ref_with_use_audio_binds_motion_and_warns_on_mismatched_summary_tag() {
        let refs = vec![
            StoryReference::new("Theo", StoryReferenceKind::Character),
            StoryReference::new("DanceClip", StoryReferenceKind::Video).with_use_audio(true),
        ];
        let text = "\
summary:
[video editing] <Theo> performs <DanceClip>.

detailed_description:
[Shot 1] <Theo> moves like <DanceClip>.";
        let call = segment_call(text, &refs, &SegmentCallOptions::default());
        assert_eq!(call.references.len(), 2);
        assert!(
            call.warnings
                .iter()
                .any(|w| w.contains("[video editing]") && w.contains("[reference generation + audio reuse]")),
            "expected mismatched summary tag warning, got {:?}",
            call.warnings
        );
        assert!(
            call.prompt
                .contains("<Theo> is the character shown in <Picture 1>, whose movements come from <DanceClip>.")
        );
        assert!(
            call.prompt
                .contains("<DanceClip> is the motion and camera reference in <Video 1> for <Theo>.")
        );
        assert!(
            call.prompt
                .contains("<Audio 1> is the synchronized audio track of <Video 1>.")
        );
        assert!(
            call.prompt
                .contains("[reference generation + audio reuse] <Theo> performs <DanceClip>.")
        );
    }

    #[test]
    fn helpers_handle_own_retention_without_sections_and_non_ascii_safely() {
        let prompt = "\
summary:
A scene [日本語] with <Theo>.

retention_analysis:
- <Theo> (appears in [Shot 1]): fully_preserved - keep his coat.
- <日本語> (appears in [Shot 1]): fully_preserved - keep texture.

detailed_description:
[Shot 1] <Theo> walks.";
        let ret = own_retention(prompt);
        assert_eq!(
            ret.get("theo").map(String::as_str),
            Some("fully_preserved - keep his coat.")
        );
        assert_eq!(
            ret.get("日本語").map(String::as_str),
            Some("fully_preserved - keep texture.")
        );
        let (dd_start, dd_end) = description_span(prompt);
        assert!(prompt[dd_start..dd_end].contains("[Shot 1] <Theo> walks."));
        let stripped = without_sections(prompt, &["retention_analysis"]);
        assert!(!stripped.contains("retention_analysis:"));
        assert!(stripped.contains("summary:"));
        assert!(stripped.contains("detailed_description:"));

        let refs = vec![StoryReference::new("Theo", StoryReferenceKind::Character)];
        assert!(named_in(prompt, &refs).contains("Theo"));

        // Whitespace-only retention line (`<Theo>:   `) must be ignored and fall back to default.
        let blank_ret = "retention_analysis:\n<Theo>:   \n\ndetailed_description:\n<Theo> waves.";
        assert!(own_retention(blank_ret).is_empty());
        let blank_call = segment_call(blank_ret, &refs, &SegmentCallOptions::default());
        assert!(
            blank_call
                .prompt
                .contains(&format!("<Theo>: {KEEP_LOOK_RETENTION}")),
            "whitespace-only retention line must fall back to KEEP_LOOK_RETENTION:\n{}",
            blank_call.prompt
        );
    }

    #[test]
    fn starts_with_section_header_append_explicit_and_mismatched_picture_slot_rewrite() {
        assert!(starts_with_section_header("subject_definitions:\nfoo"));
        assert!(starts_with_section_header("  Subject Definitions:\nfoo"));
        assert!(starts_with_section_header("\n\tRetention-Analysis:\nfoo"));
        assert!(starts_with_section_header("SUMMARY: inline"));
        assert!(!starts_with_section_header("[reference generation] foo"));
        assert!(!starts_with_section_header("At 00:05.000, foo"));
        assert!(!starts_with_section_header("- summary: bulleted line"));
        assert!(!starts_with_section_header(""));

        assert_eq!(
            append_to_explicit_section("Neon rain in Tokyo", "detailed_description", "[Shot 1] X"),
            None
        );
        let merged = append_to_explicit_section(
            "summary:\n[reference generation] Test.\n\ndetailed_description:\n[Shot 1] First.\n\noverall_soundscape:\nRain.",
            "detailed_description",
            "[Shot 2] Second.",
        )
        .unwrap();
        assert_eq!(
            merged,
            "summary:\n[reference generation] Test.\n\ndetailed_description:\n[Shot 1] First.\n[Shot 2] Second.\n\noverall_soundscape:\nRain."
        );

        let refs = vec![
            StoryReference::new("Dock", StoryReferenceKind::Background),
            StoryReference::new("Theo", StoryReferenceKind::Character)
                .with_description("Navy wool coat."),
        ];
        // Author copied `<Theo> is the character shown in <Picture 1>.` even though `<Dock>` is
        // `<Picture 1>` and `<Theo>` is `<Picture 2>`.
        let text = "\
subject_definitions:
<Theo> is the character shown in <Picture 1>.

summary:
[reference generation] <Theo> walks on <Dock>.

detailed_description:
[Shot 1] <Theo> walks across <Dock>.";
        let call = segment_call(text, &refs, &SegmentCallOptions::default());
        assert!(call.warnings.is_empty(), "warnings: {:?}", call.warnings);
        assert_eq!(
            call.prompt.matches("<Theo> is the").count(),
            1,
            "must not duplicate <Theo> definition:\n{}",
            call.prompt
        );
        assert!(
            call.prompt
                .contains("<Theo> is the character shown in <Picture 2>. Navy wool coat."),
            "must rewrite mismatched <Picture 1> to <Theo>'s own <Picture 2> and append description:\n{}",
            call.prompt
        );
        assert!(
            !call
                .prompt
                .contains("<Theo> is the character shown in <Picture 1>"),
            "must not leave contradictory <Picture 1> on <Theo>'s line:\n{}",
            call.prompt
        );
        assert!(
            call.prompt
                .contains("<Dock> is the background shown in <Picture 1>."),
            "must preserve <Dock> as <Picture 1>:\n{}",
            call.prompt
        );
    }

    #[test]
    fn single_field_bracket_summary_and_integrated_multimodal_description_normalization() {
        // 1. Bracket headers (`[summary]`, `[detailed_description]`, etc.) and
        //    `integrated_multimodal_description:` are recognized; shot/task tags are not.
        assert!(starts_with_section_header("[summary]\nA red fox runs."));
        assert!(starts_with_section_header("[summary] A red fox runs."));
        assert!(starts_with_section_header("integrated_multimodal_description: [Shot 1] Hi"));
        assert!(starts_with_section_header("[integrated_multimodal_description]\n[Shot 1] Hi"));
        assert!(!starts_with_section_header("[Shot 1] A red fox runs."));
        assert!(!starts_with_section_header("[reference generation] A red fox runs."));
        assert!(!starts_with_section_header("[video editing] Replace the sky."));

        // 2. T2VA / FL2VA with `[summary]` bracket header strips Ref2VA heading, keeps all user
        //    text, and suppresses hallucinated music with `non_diegetic_music: N/A`.
        let t2va_bracket = fl2va_text("[summary]\nA quiet mountain lake at dusk.", "", "");
        assert_eq!(
            t2va_bracket,
            "A quiet mountain lake at dusk.\n\naudio: N/A\n\nnon_diegetic_music: N/A"
        );
        let t2va_inline = fl2va_text("[summary] A quiet mountain lake at dusk.", "", "");
        assert_eq!(
            t2va_inline,
            "A quiet mountain lake at dusk.\n\naudio: N/A\n\nnon_diegetic_music: N/A"
        );

        // 3. T2VA / FL2VA preserves `integrated_multimodal_description:`, `[overall_soundscape]`,
        //    and `[non_diegetic_music]` without emitting duplicate `audio: N/A` or music `N/A`.
        let t2va_imd = fl2va_text(
            "integrated_multimodal_description: [Shot 1] A steady tracking shot.\n\naudio: Birdsong.",
            "",
            "",
        );
        assert_eq!(
            t2va_imd,
            "integrated_multimodal_description: [Shot 1] A steady tracking shot.\n\naudio: Birdsong.\n\nnon_diegetic_music: N/A"
        );
        let t2va_bracket_full = fl2va_text(
            "[summary]\nBaker opens shop.\n\n[detailed_description]\n[Shot 1] Medium shot.\n\n[overall_soundscape]\nShutters scrape open.\n\n[non_diegetic_music]\nSoft acoustic guitar.",
            "",
            "",
        );
        assert!(t2va_bracket_full.contains("Baker opens shop."));
        assert!(t2va_bracket_full.contains("[Shot 1] Medium shot."));
        assert!(t2va_bracket_full.contains("overall_soundscape:\nShutters scrape open."));
        assert!(t2va_bracket_full.contains("non_diegetic_music:\nSoft acoustic guitar."));
        assert!(!t2va_bracket_full.contains("audio: N/A"));
        assert!(!t2va_bracket_full.contains("non_diegetic_music: N/A"));

        // 4. T2VA / FL2VA with music only inserts `audio: N/A` before `non_diegetic_music:`.
        let t2va_music_only = fl2va_text(
            "[Shot 1] Slow push-in on wet cobblestones.\n\nnon_diegetic_music: Solo cello.",
            "",
            "",
        );
        assert_eq!(
            t2va_music_only,
            "[Shot 1] Slow push-in on wet cobblestones.\n\naudio: N/A\n\nnon_diegetic_music: Solo cello."
        );

        // 5. Ref2VA with `[summary]` + `[integrated_multimodal_description]` synthesizes the
        //    official 6-section template cleanly without losing user prose.
        let refs = vec![StoryReference::new("Hero", StoryReferenceKind::Character)];
        let ref_call = segment_call(
            "[summary]\n<Hero> crosses a foggy bridge at dawn.\n\n[integrated_multimodal_description]\n[Shot 1] <Hero> strides forward as fog curls around the railing.\n\n[overall_soundscape]\nFootsteps on wet planks.",
            &refs,
            &SegmentCallOptions::default(),
        );
        assert!(ref_call.warnings.is_empty(), "warnings: {:?}", ref_call.warnings);
        let p = &ref_call.prompt;
        assert!(p.contains("subject_definitions:\n<Hero> is the character shown in <Picture 1>."));
        assert!(p.contains("summary:\n[reference generation] <Hero> crosses a foggy bridge at dawn."));
        assert!(p.contains(&format!("retention_analysis:\n<Hero>: {KEEP_LOOK_RETENTION}")));
        assert!(p.contains("detailed_description:\n[Shot 1] <Hero> strides forward as fog curls around the railing."));
        assert!(p.contains("overall_soundscape:\nFootsteps on wet planks."));
        assert!(p.contains("non_diegetic_music:\nN/A"));

        // 6. Ref2VA `--no-enhance` raw prompt wraps cleanly without dropping user text.
        let raw_call = segment_call(
            "<Hero> waves from the pier.",
            &refs,
            &SegmentCallOptions::default(),
        );
        assert!(raw_call.prompt.contains("summary:\n[reference generation]"));
        assert!(raw_call.prompt.contains("detailed_description:\n<Hero> waves from the pier."));
        assert!(raw_call.prompt.contains("overall_soundscape:\nN/A"));
        assert!(raw_call.prompt.contains("non_diegetic_music:\nN/A"));
    }
}
