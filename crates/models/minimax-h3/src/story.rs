//! Single-field prompt normalization and Ref2VA/Base prompt synthesis for MiniMax-H3.
//!
//! Upstream templates & rules:
//! - Base (T2VA / I2VA / FL2VA / L2VA): `MiniMaxAI/MiniMax-H3@12253298adb81e36757eabebb81d2ba1c0cc70cc`
//!   `docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md` (`integrated_multimodal_description:`,
//!   `overall_soundscape:`, `non_diegetic_music:`, plus keyframe alignment instructions).
//! - Full-reference (Ref2VA): `MiniMaxAI/MiniMax-H3@12253298adb81e36757eabebb81d2ba1c0cc70cc`
//!   `docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md` (6 colon-terminated sections).
//!
//! Cozy-specific shorthand: bracketed section headers such as `[summary]` and
//! `[detailed_description]` are Cozy's own input shorthand (not upstream syntax); they are
//! accepted gracefully and normalized to canonical upstream colon-terminated labels.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::ref2va::{
    H3_MAX_AUDIO_REFERENCES, H3_MAX_IMAGE_REFERENCES, H3_MAX_REFERENCES, H3_MAX_VIDEO_REFERENCES,
    RefKind,
};

/// Upstream source citation for MiniMax-H3's T2VA / I2VA / FL2VA / L2VA prompt guide.
pub const UPSTREAM_BASE_GUIDE_REF: &str =
    "MiniMaxAI/MiniMax-H3@12253298adb81e36757eabebb81d2ba1c0cc70cc:docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md";

/// Upstream source citation for MiniMax-H3's Ref2VA 6-section prompt guide.
pub const UPSTREAM_REF_GUIDE_REF: &str =
    "MiniMaxAI/MiniMax-H3@12253298adb81e36757eabebb81d2ba1c0cc70cc:docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md";

/// Canonical upstream base-mode core fields (`VIDEO_PROMPT_WRITING_GUIDE_base_en.md` §2.2).
pub const BASE_SECTIONS: [&str; 3] = [
    "integrated_multimodal_description",
    "overall_soundscape",
    "non_diegetic_music",
];

/// Verbatim upstream I2VA first-frame instruction (`VIDEO_PROMPT_WRITING_GUIDE_base_en.md` §2.1).
pub const I2VA_ALIGNMENT_INSTRUCTION: &str =
    "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.";

/// Canonical upstream Ref2VA 6-section headers (`VIDEO_PROMPT_WRITING_GUIDE_ref_en.md` §1).
pub const STORY_SECTIONS: [&str; 6] = [
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
];

pub const STORY_TASKS: [&str; 6] = [
    "video editing",
    "video continuation",
    "keyframe completion",
    "reference generation",
    "audio reuse",
    "audio reference",
];

pub const KEEP_LOOK_RETENTION: &str = "fully_preserved - keep the look shown in the reference.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoryReferenceKind {
    Character,
    Prop,
    Background,
    Audio,
    Video,
    /// Aligned edit plate (`qwen_sees_plate == false`); packed last and never named `<Video N>`.
    AnchorVideo,
    /// Soft set/layout picture (`attribute_transfer`, read at 512 px).
    WorldState,
}

impl StoryReferenceKind {
    #[inline]
    pub const fn ref_kind(self) -> RefKind {
        match self {
            Self::Character | Self::Prop | Self::Background | Self::WorldState => RefKind::Image,
            Self::Audio => RefKind::Audio,
            Self::Video | Self::AnchorVideo => RefKind::Video,
        }
    }

    #[inline]
    pub const fn slot_kind(self) -> &'static str {
        match self {
            Self::Character | Self::Prop | Self::Background | Self::WorldState => "picture",
            Self::Audio => "audio",
            Self::Video | Self::AnchorVideo => "video",
        }
    }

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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoryReference {
    pub name: String,
    pub kind: StoryReferenceKind,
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

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SegmentCallOptions {
    pub forced: BTreeSet<String>,
    pub keyframes: bool,
    pub continues: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentCall {
    pub prompt: String,
    pub references: Vec<StoryReference>,
    pub warnings: Vec<String>,
}

/// Canonical match key: lowercase, `_` and `-` folded to space, whitespace collapsed.
pub fn name_key(name: &str) -> String {
    name.replace(['_', '-'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Deduplicate reference names by [`name_key`], renaming collisions (`<Bob>` -> `<Bob 2>`).
pub fn unique_names(references: &mut [StoryReference]) -> Vec<String> {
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

/// Normalize Cozy's `[section]` bracket shorthand and upstream `integrated_multimodal_description:`
/// into canonical Ref2VA `<section>:` headers without dropping user text or touching `[Shot N]` /
/// `[task]` tags.
pub fn normalize_prompt_headers(text: &str) -> String {
    let body = match split_alignment_instruction(text) {
        (Some(_), rest) => rest,
        (None, _) => text,
    };
    let mut out = String::with_capacity(body.len());
    for raw in body.split_inclusive('\n') {
        let (line, nl) = raw.strip_suffix('\n').map_or((raw, false), |s| (s, true));
        let clean = line.strip_suffix('\r').unwrap_or(line);
        if let Some(p) = parse_section_line(clean)
            && (p.is_bracket || p.is_imd)
        {
            out.push_str(p.canonical);
            out.push(':');
            let inline = clean[p.body_start..].trim_start_matches([' ', '\t']);
            if !inline.is_empty() {
                out.push('\n');
                out.push_str(inline);
            }
        } else {
            out.push_str(line);
        }
        if nl {
            out.push('\n');
        }
    }
    out
}

/// Return the highest `[Shot N]` number present in `text`, defaulting to `1` for single-shot prose.
pub fn final_shot_index(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut max_shot = 1usize;
    for start in find_shot_markers(text, 0, text.len()) {
        let mut j = start + 5;
        while j < bytes.len() && matches!(bytes[j], b' ' | b'\t' | b'\r' | b'\n') {
            j += 1;
        }
        let d0 = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if let Ok(n) = text[d0..j].parse::<usize>()
            && n > max_shot
        {
            max_shot = n;
        }
    }
    max_shot
}

/// Build the verbatim upstream keyframe alignment instruction line from
/// `docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md` §2.1 for I2VA / FL2VA / L2VA (`None` for T2VA).
pub fn keyframe_alignment_instruction(
    has_first_frame: bool,
    has_last_frame: bool,
    final_shot: usize,
    duration_s: f64,
) -> Option<String> {
    let n = final_shot.max(1);
    let dur = if duration_s.is_finite() && duration_s > 0.0 {
        duration_s
    } else {
        5.0
    };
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

/// Format a single-field base prompt (T2VA / I2VA / FL2VA / L2VA) using upstream
/// `docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md`:
/// - Emits the verbatim I2VA / FL2VA / L2VA keyframe alignment instruction line (unless already
///   present in `text`) using the final `[Shot N]` index and effective `duration_s` (`S.SS`).
/// - Normalizes Cozy's `[summary]` / `[detailed_description]` / `[overall_soundscape]` bracket
///   shorthand into canonical upstream colon syntax (`integrated_multimodal_description:`,
///   `overall_soundscape:`, `non_diegetic_music:`).
/// - Never forces `overall_soundscape: N/A` (or non-upstream `audio: N/A`) when no explicit
///   soundscape header is given, since upstream reserves `N/A` strictly for explicit user requests
///   for complete silence; diegetic audio written in prose is preserved while `non_diegetic_music: N/A`
///   remains the default guard against unrequested background score.
pub fn fl2va_prompt(
    text: &str,
    has_first_frame: bool,
    has_last_frame: bool,
    duration_s: f64,
) -> String {
    let stripped = strip_ref2va_headings(text);
    let (_, rest) = split_alignment_instruction(&stripped);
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

/// Format a single-field T2VA prompt (shorthand for [`fl2va_prompt`] without keyframes).
pub fn fl2va_text(text: &str) -> String {
    fl2va_prompt(text, false, false, 0.0)
}

/// Resolve single-field prompt references and synthesize the canonical 6-section Ref2VA prompt
/// (or clean FL2VA / T2VA base prompt when no visual references remain).
pub fn segment_call(
    text: &str,
    references: &[StoryReference],
    options: &SegmentCallOptions,
) -> SegmentCall {
    let pool = expand_voices(references);
    if pool.is_empty() {
        return SegmentCall { prompt: fl2va_text(text), references: Vec::new(), warnings: Vec::new() };
    }

    let by_key: BTreeMap<String, usize> =
        pool.iter().enumerate().map(|(i, r)| (name_key(&r.name), i)).collect();
    let by_slot = build_numbering(&pool);

    let (mut unmatched, mut unmatched_seen, mut warnings) = (Vec::new(), BTreeSet::new(), Vec::new());
    for tok in find_mentions(text) {
        if parse_media_label(&name_key(tok.inner)).is_some()
            && lookup_mention(tok.inner, &by_key, &by_slot).is_none()
        {
            let full = format!("<{}>", tok.inner);
            if unmatched_seen.insert(full.clone()) {
                unmatched.push(full);
            }
        }
    }
    if !unmatched.is_empty() {
        warnings.push(format!("{} match no reference; left as written.", unmatched.join(", ")));
    }

    let mut named: BTreeSet<String> = mentioned_indices(text, &by_key, &by_slot)
        .into_iter()
        .map(|i| pool[i].name.clone())
        .collect();
    let active_owners: BTreeSet<String> = named.union(&options.forced).cloned().collect();
    for r in &pool {
        if r.voice_owner.as_ref().is_some_and(|o| active_owners.contains(o)) {
            named.insert(r.name.clone());
        }
    }

    let mut used: Vec<StoryReference> = pool
        .iter()
        .filter(|r| named.contains(&r.name) || options.forced.contains(&r.name))
        .cloned()
        .collect();
    used.sort_by_key(|r| r.kind == StoryReferenceKind::AnchorVideo);

    let (used, left) = within_limits(&used);
    if !left.is_empty() {
        let dropped: Vec<String> = left.iter().map(|r| format!("<{}>", r.name)).collect();
        warnings.push(format!(
            "H3 takes at most {H3_MAX_IMAGE_REFERENCES} pictures, {H3_MAX_VIDEO_REFERENCES} videos, \
             {H3_MAX_AUDIO_REFERENCES} sounds, so it goes without {}.",
            dropped.join(", ")
        ));
    }
    if used.iter().all(|r| r.kind == StoryReferenceKind::Audio) {
        warnings.push(if used.is_empty() {
            "Prompt names none of the shot's references, so it renders without them.".to_owned()
        } else {
            "Prompt names only audio and no picture, so it renders without references.".to_owned()
        });
        return SegmentCall { prompt: fl2va_text(text), references: Vec::new(), warnings };
    }

    let mut work = fill_sections(&normalize_prompt_headers(text), &[("non_diegetic_music", "N/A")]);
    let sections = parse_sections(&work);

    let shots: Vec<BTreeSet<String>> = sections
        .get("detailed_description")
        .map(|dd| {
            let markers = find_shot_markers(&work, dd.body_start, dd.body_end);
            markers.iter().enumerate().map(|(i, &s)| {
                let e = markers.get(i + 1).copied().unwrap_or(dd.body_end);
                mentioned_indices(&work[s..e], &by_key, &by_slot)
                    .into_iter()
                    .map(|idx| pool[idx].name.clone())
                    .collect()
            }).collect()
        })
        .unwrap_or_default();

    let mut bound = BTreeSet::new();
    if let Some(sd) = sections.get("subject_definitions") {
        for line in work[sd.body_start..sd.body_end].lines() {
            let here = mentioned_indices(line, &by_key, &by_slot);
            for &p in here.iter().filter(|&&i| pool[i].kind == StoryReferenceKind::Character) {
                for &c in here.iter().filter(|&&i| pool[i].kind == StoryReferenceKind::Video) {
                    bound.insert((pool[p].name.clone(), pool[c].name.clone()));
                }
            }
        }
    }

    let mut retained = BTreeSet::new();
    if let Some(ra) = sections.get("retention_analysis") {
        for line in work[ra.body_start..ra.body_end].lines() {
            let trimmed = line.trim_start_matches([' ', '\t', '-', '*']);
            if let Some(first) = match_leading_mention(trimmed)
                && !trimmed[first.end..].split_once(':').is_some_and(|(_, r)| r.trim().is_empty())
                && let Some(idx) = lookup_mention(first.inner, &by_key, &by_slot)
            {
                retained.insert(mention_part(first.inner, &pool[idx], &by_key));
            }
        }
    }

    let editing = used.iter().any(|r| r.kind == StoryReferenceKind::AnchorVideo);
    let child: BTreeMap<(String, &'static str), usize> = build_numbering(&used)
        .into_iter()
        .map(|((k, num), idx)| ((used[idx].name.clone(), k), num))
        .collect();
    let used_names: BTreeSet<String> = used.iter().map(|r| r.name.clone()).collect();
    let characters: Vec<&StoryReference> =
        used.iter().filter(|r| r.kind == StoryReferenceKind::Character).collect();
    let clips: Vec<&StoryReference> =
        used.iter().filter(|r| r.kind == StoryReferenceKind::Video).collect();

    let mut motion: BTreeMap<String, Vec<String>> = BTreeMap::new();
    if !editing {
        for clip in &clips {
            let mut cast = BTreeSet::new();
            for shot in shots.iter().filter(|s| s.contains(&clip.name)) {
                cast.extend(shot.iter().cloned());
            }
            let matched: Vec<String> = characters
                .iter()
                .filter(|c| cast.contains(&c.name))
                .map(|c| c.name.clone())
                .collect();
            motion.insert(
                clip.name.clone(),
                if matched.is_empty() {
                    characters.iter().map(|c| c.name.clone()).collect()
                } else {
                    matched
                },
            );
        }
    }

    let voiced: BTreeMap<String, String> = used
        .iter()
        .filter_map(|r| {
            r.voice_owner.as_ref().map(|o| {
                (r.name.clone(), find_speaker_tag(&work, o, &pool, &by_key, &by_slot))
            })
        })
        .collect();

    let own = apply_author_subject_def_edits(
        &mut work, &sections, &pool, &by_key, &by_slot, &used_names,
    );
    work = renumber_media_mentions(&work, &pool, &by_key, &by_slot, &child);

    let (mut definitions, mut retention, mut tasks) = (Vec::new(), Vec::new(), BTreeSet::new());
    if editing { tasks.insert("video editing"); }
    if options.continues { tasks.insert("video continuation"); }
    if options.keyframes { tasks.insert("keyframe completion"); }
    if used.iter().any(|r| !matches!(r.kind, StoryReferenceKind::Audio | StoryReferenceKind::AnchorVideo)) {
        tasks.insert("reference generation");
    }

    let slot_of = |name: &str, k: &'static str| format_media_tag(k, child[&(name.to_owned(), k)]);

    for r in used.iter().filter(|r| r.kind != StoryReferenceKind::AnchorVideo) {
        let slot = slot_of(&r.name, r.kind.slot_kind());
        let def_idx = definitions.len();
        if let Some(ref owner) = r.voice_owner {
            let spk = voiced.get(&r.name).map(String::as_str).unwrap_or("");
            definitions.push(format!("{slot} is the voice-timbre reference for <{owner}>{spk}."));
            tasks.insert("audio reference");
        } else if r.kind == StoryReferenceKind::Audio {
            definitions.push(format!("{slot} is the supplied audio reference for <{}>.", r.name));
            tasks.insert("audio reuse");
        } else if r.kind == StoryReferenceKind::Video {
            let role = if editing { "source video" } else { "motion and camera reference" };
            let who = motion
                .get(&r.name)
                .filter(|m| !m.is_empty())
                .map(|m| format!(" for {}", join_angle_names(m)))
                .unwrap_or_default();
            definitions.push(if parse_media_label(&r.name).is_some() {
                format!("{slot} is the {role}{who}.")
            } else {
                format!("<{}> is the {role} in {slot}{who}.", r.name)
            });
            if r.use_audio {
                let sound = slot_of(&r.name, "audio");
                if !own.contains(&(r.name.clone(), "audio")) {
                    definitions.push(format!("{sound} is the synchronized audio track of {slot}."));
                }
                if !retained.contains(&(r.name.clone(), "audio")) {
                    tasks.insert("audio reuse");
                }
            }
        } else if r.kind == StoryReferenceKind::WorldState {
            let where_c = if characters.is_empty() {
                "where everything in it stands."
            } else {
                "where each person and object stands."
            };
            definitions.push(format!(
                "<{}> is the world state shown in {slot}: how the set is arranged and {where_c}",
                r.name
            ));
            if !retained.contains(&(r.name.clone(), "picture")) {
                let layout = if characters.is_empty() { "the set" } else { "characters and background" };
                retention.push(format!(
                    "<{}>: attribute_transfer - use the layout of {layout} in {slot} as a starting point, \
                     not its exact frame, framing or moment.",
                    r.name
                ));
            }
        } else {
            let moves: Vec<String> = clips
                .iter()
                .filter(|c| {
                    motion.get(&c.name).is_some_and(|m| m.iter().any(|n| n == &r.name))
                        && !bound.contains(&(r.name.clone(), c.name.clone()))
                })
                .map(|c| {
                    if parse_media_label(&c.name).is_some() {
                        slot_of(&c.name, "video")
                    } else {
                        format!("<{}>", c.name)
                    }
                })
                .collect();
            let binding = if moves.is_empty() {
                String::new()
            } else {
                format!(", whose movements come from {}", moves.join(" and "))
            };
            definitions.push(format!("<{}> is the {} shown in {slot}{binding}.", r.name, r.kind.role_name()));
        }

        if own.contains(&(r.name.clone(), r.kind.slot_kind())) {
            definitions.remove(def_idx);
        } else if !r.description.trim().is_empty() {
            definitions[def_idx].push_str(&format!(" {}\n", r.description.trim()));
        }

        if !retained.contains(&(r.name.clone(), r.kind.slot_kind()))
            && r.kind.ref_kind() == RefKind::Image
            && r.kind != StoryReferenceKind::WorldState
        {
            retention.push(format!("<{}>: {KEEP_LOOK_RETENTION}", r.name));
        }
    }

    let tag = STORY_TASKS.iter().copied().filter(|t| tasks.contains(t)).collect::<Vec<_>>().join(" + ");
    let given = parse_summary_tasks(&work);
    if !given.is_empty() {
        let gset: BTreeSet<String> = given.iter().map(|t| t.to_ascii_lowercase()).collect();
        let eset: BTreeSet<String> = tasks.iter().map(|&t| t.to_owned()).collect();
        if gset != eset {
            warnings.push(format!(
                "The summary's [{}] is not what its references are, so it goes as [{tag}]",
                given.join(" + ")
            ));
        }
    }

    let sections_after = parse_sections(&work);
    let has_summary = sections_after.contains_key("summary");
    if let Some(sum) = sections_after.get("summary") {
        if !given.is_empty()
            && let Some((a, b)) = match_bracket_prefix(&work, sum.body_start, sum.body_end)
        {
            work.replace_range(a..b, &tag);
        } else {
            let trimmed = work[sum.body_start..sum.body_end].trim_start();
            if !trimmed.is_empty() {
                work.insert_str(sum.body_end - trimmed.len(), &format!("[{tag}] "));
            } else {
                work.insert_str(sum.body_start, &format!("\n[{tag}]"));
            }
        }
    }

    let (defs, rets) = (definitions.join("\n"), retention.join("\n"));
    let summary_add = if has_summary { String::new() } else { format!("[{tag}]") };
    // Per upstream `VIDEO_PROMPT_WRITING_GUIDE_base_en.md` §4.6 ("Use `N/A` only when the user
    // explicitly requests complete silence"), never synthesize `overall_soundscape:\nN/A` when
    // the prompt omits an explicit soundscape section — leave diegetic audio to prose while
    // keeping explicit user/Orbit `overall_soundscape: N/A` lines intact.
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
// Internal zero-regex parsers & helpers
// ============================================================================

#[derive(Clone, Copy)]
struct MentionSpan<'a> {
    start: usize,
    end: usize,
    inner: &'a str,
}

#[derive(Clone, Copy)]
struct SectionSpan {
    header_start: usize,
    body_start: usize,
    body_end: usize,
}

#[derive(Clone, Copy)]
struct ParsedSectionLine {
    canonical: &'static str,
    body_start: usize,
    is_bracket: bool,
    is_imd: bool,
}

fn expand_voices(references: &[StoryReference]) -> Vec<StoryReference> {
    let mut pool = Vec::with_capacity(references.len());
    for r in references {
        pool.push(r.clone());
        if r.has_voice && r.voice_owner.is_none() {
            pool.push(StoryReference {
                name: format!("{}'s voice", r.name),
                kind: StoryReferenceKind::Audio,
                description: String::new(),
                use_audio: false,
                has_voice: false,
                source_index: r.source_index,
                voice_owner: Some(r.name.clone()),
            });
        }
    }
    pool
}

fn format_media_tag(slot_kind: &str, num: usize) -> String {
    let cap = match slot_kind {
        "picture" => "Picture",
        "audio" => "Audio",
        "video" => "Video",
        other => other,
    };
    format!("<{cap} {num}>")
}

fn apply_author_subject_def_edits(
    work: &mut String,
    sections: &BTreeMap<&'static str, SectionSpan>,
    pool: &[StoryReference],
    by_key: &BTreeMap<String, usize>,
    by_slot: &BTreeMap<(&'static str, usize), usize>,
    used_names: &BTreeSet<String>,
) -> BTreeSet<(String, &'static str)> {
    let mut own: BTreeMap<(String, &'static str), usize> = BTreeMap::new();
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    let sd_start = sections.get("subject_definitions").map_or(0, |s| s.body_start);
    if let Some(sd) = sections.get("subject_definitions") {
        let mut cursor = sd.body_start;
        for raw_line in work[sd.body_start..sd.body_end].split('\n') {
            let line_start = cursor;
            let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
            let line_end = line_start + line.len();
            cursor += raw_line.len() + 1;
            let trimmed = line.trim_start_matches([' ', '\t', '-', '*']);
            let Some(first) = match_leading_mention(trimmed) else { continue };
            let Some(ref_idx) = lookup_mention(first.inner, by_key, by_slot) else { continue };
            let r = &pool[ref_idx];
            if r.kind == StoryReferenceKind::AnchorVideo || !used_names.contains(&r.name) {
                continue;
            }
            let cited = if r.kind.ref_kind() != RefKind::Image {
                true
            } else {
                let pics: Vec<_> = find_mentions(line)
                    .into_iter()
                    .filter(|t| parse_media_label(&name_key(t.inner)).is_some_and(|(k, _)| k == "picture"))
                    .collect();
                if pics.iter().any(|t| lookup_mention(t.inner, by_key, by_slot) == Some(ref_idx)) {
                    true
                } else if pics.len() == 1
                    && parse_media_label(&name_key(first.inner)).is_none()
                    && let Some(slot) = by_slot.iter().find_map(|(&(k, n), &i)| (k == "picture" && i == ref_idx).then_some(n))
                {
                    edits.push((line_start + pics[0].start, line_start + pics[0].end, format!("<Picture {slot}>")));
                    true
                } else {
                    false
                }
            };
            if cited {
                own.entry(mention_part(first.inner, r, by_key)).or_insert(line_end);
            }
        }
    }
    for ((name, kind), &at) in &own {
        if let Some(&idx) = by_key.get(&name_key(name)) {
            let desc = pool[idx].description.trim();
            if *kind == pool[idx].kind.slot_kind() && !desc.is_empty() && !work[sd_start..at].contains(desc) {
                edits.push((at, at, format!(" {desc}")));
            }
        }
    }
    edits.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    for (s, e, rep) in edits {
        work.replace_range(s..e, &rep);
    }
    own.into_keys().collect()
}

fn find_mentions(text: &str) -> Vec<MentionSpan<'_>> {
    let (bytes, mut out, mut i) = (text.as_bytes(), Vec::new(), 0);
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let mut j = i + 1;
            while j < bytes.len() && !matches!(bytes[j], b'>' | b'<' | b'\n') {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'>' && j > i + 1 {
                out.push(MentionSpan { start: i, end: j + 1, inner: &text[i + 1..j] });
                i = j + 1;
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
    let rest = text.strip_prefix('<')?;
    let close = rest.find(['>', '<', '\n'])?;
    (close > 0 && rest.as_bytes()[close] == b'>').then_some(MentionSpan {
        start: 0,
        end: close + 2,
        inner: &rest[..close],
    })
}

fn parse_media_label(raw: &str) -> Option<(&'static str, usize)> {
    let mut parts = raw.split_whitespace();
    let (k, n) = (parts.next()?, parts.next()?);
    if parts.next().is_some() || n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let kind = if k.eq_ignore_ascii_case("picture") {
        "picture"
    } else if k.eq_ignore_ascii_case("audio") {
        "audio"
    } else if k.eq_ignore_ascii_case("video") {
        "video"
    } else {
        return None;
    };
    Some((kind, n.parse().ok()?))
}

fn build_numbering(references: &[StoryReference]) -> BTreeMap<(&'static str, usize), usize> {
    let (mut counts, mut slots) = ([0usize; 3], BTreeMap::new());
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
            let ci = match slot { "picture" => 0, "audio" => 1, _ => 2 };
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
    by_key.get(&key).copied().or_else(|| parse_media_label(&key).and_then(|m| by_slot.get(&m).copied()))
}

fn mention_part(
    inner: &str,
    reference: &StoryReference,
    by_key: &BTreeMap<String, usize>,
) -> (String, &'static str) {
    let key = name_key(inner);
    let slot = if !by_key.contains_key(&key)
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
    let (mut seen, mut out) = (BTreeSet::new(), Vec::new());
    for tok in find_mentions(span) {
        if let Some(idx) = lookup_mention(tok.inner, by_key, by_slot) && seen.insert(idx) {
            out.push(idx);
        }
    }
    out
}

fn within_limits(used: &[StoryReference]) -> (Vec<StoryReference>, Vec<StoryReference>) {
    let (mut kept_flags, mut left) = (vec![true; used.len()], Vec::new());
    for idx in (0..used.len()).rev() {
        if used[idx].kind == StoryReferenceKind::AnchorVideo {
            continue;
        }
        let kind = used[idx].kind.ref_kind();
        let limit = match kind {
            RefKind::Image => H3_MAX_IMAGE_REFERENCES,
            RefKind::Video => H3_MAX_VIDEO_REFERENCES,
            RefKind::Audio => H3_MAX_AUDIO_REFERENCES,
        };
        let total = kept_flags.iter().filter(|&&k| k).count();
        let of_kind = used.iter().enumerate().filter(|(i, r)| kept_flags[*i] && r.kind.ref_kind() == kind).count();
        if of_kind > limit || total > H3_MAX_REFERENCES {
            kept_flags[idx] = false;
            left.push(used[idx].clone());
        }
    }
    let kept = used.iter().enumerate().filter(|(i, _)| kept_flags[*i]).map(|(_, r)| r.clone()).collect();
    (kept, left)
}

fn canonicalize_header_token(raw: &str) -> Option<(&'static str, bool)> {
    let trimmed = raw.trim_matches([' ', '\t']);
    if trimmed.is_empty() || trimmed.starts_with(['_', '-']) || trimmed.ends_with(['_', '-']) {
        return None;
    }
    let (mut norm, mut prev_sep) = (String::with_capacity(trimmed.len()), false);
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
    STORY_SECTIONS.iter().copied().find(|&s| s == norm).map(|s| (s, false))
}

fn parse_section_line(line: &str) -> Option<ParsedSectionLine> {
    let indent = line.bytes().take_while(|&b| b == b' ' || b == b'\t').count();
    let rest = &line[indent..];
    if let Some(after_open) = rest.strip_prefix('[')
        && let Some(close) = after_open.find(']')
        && let Some((canonical, is_imd)) = canonicalize_header_token(&after_open[..close])
    {
        let after = &after_open[close + 1..];
        let extra = if after.starts_with(':') { 2 } else if after.is_empty() || after.starts_with([' ', '\t']) { 1 } else { 0 };
        if extra > 0 {
            return Some(ParsedSectionLine { canonical, body_start: indent + 1 + close + extra, is_bracket: true, is_imd });
        }
    }
    if let Some(colon) = rest.find(':')
        && let Some((canonical, is_imd)) = canonicalize_header_token(&rest[..colon])
    {
        return Some(ParsedSectionLine { canonical, body_start: indent + colon + 1, is_bracket: false, is_imd });
    }
    None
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

fn find_shot_markers(text: &str, start: usize, end: usize) -> Vec<usize> {
    let (bytes, mut out, mut i) = (text.as_bytes(), Vec::new(), start);
    while i < end {
        if bytes[i] == b'[' && i + 5 <= end && bytes[i + 1..i + 5].eq_ignore_ascii_case(b"shot") {
            let mut j = i + 5;
            while j < end && matches!(bytes[j], b' ' | b'\t' | b'\r' | b'\n') { j += 1; }
            let d0 = j;
            while j < end && bytes[j].is_ascii_digit() { j += 1; }
            if j > d0 && j < end && bytes[j] == b']' {
                out.push(i);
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
    for tok in find_mentions(span) {
        if lookup_mention(tok.inner, by_key, by_slot).is_some_and(|i| pool[i].name == owner_name) {
            let trimmed = span[tok.end..].trim_start();
            let b = trimmed.as_bytes();
            if b.first() == Some(&b'(') && b.get(1) == Some(&b'S') {
                let j = 2 + b[2..].iter().take_while(|c| c.is_ascii_digit()).count();
                if j > 2 && b.get(j) == Some(&b')') {
                    return format!(" ({})", &trimmed[1..j]);
                }
            }
        }
    }
    String::new()
}

fn match_bracket_prefix(text: &str, start: usize, end: usize) -> Option<(usize, usize)> {
    let slice = &text[start..end];
    let open = start + (slice.len() - slice.trim_start().len());
    if open >= end || text.as_bytes()[open] != b'[' {
        return None;
    }
    let rest = &text[open + 1..end];
    let close = rest.find([']', '\n'])?;
    (rest.as_bytes()[close] == b']').then_some((open + 1, open + 1 + close))
}

fn parse_summary_tasks(text: &str) -> Vec<String> {
    let Some(sum) = parse_sections(text).get("summary").copied() else { return Vec::new() };
    let Some((a, b)) = match_bracket_prefix(text, sum.body_start, sum.body_end) else { return Vec::new() };
    let given: Vec<String> = text[a..b].split('+').map(|p| p.trim().to_owned()).collect();
    if !given.is_empty() && given.iter().all(|g| STORY_TASKS.contains(&g.to_ascii_lowercase().as_str())) {
        given
    } else {
        Vec::new()
    }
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
    let (mut out, mut cursor) = (String::with_capacity(text.len()), 0usize);
    for tok in mentions {
        out.push_str(&text[cursor..tok.start]);
        let rep = parse_media_label(&name_key(tok.inner))
            .and_then(|_| lookup_mention(tok.inner, by_key, by_slot))
            .and_then(|idx| {
                let p = mention_part(tok.inner, &pool[idx], by_key);
                child.get(&p).map(|&num| format_media_tag(p.1, num))
            });
        out.push_str(rep.as_deref().unwrap_or(&text[tok.start..tok.end]));
        cursor = tok.end;
    }
    out.push_str(&text[cursor..]);
    out
}

fn join_angle_names(names: &[String]) -> String {
    let t: Vec<String> = names.iter().map(|n| format!("<{n}>")).collect();
    match t.len() {
        0 => String::new(),
        1 => t[0].clone(),
        _ => format!("{} and {}", t[..t.len() - 1].join(", "), t[t.len() - 1]),
    }
}

fn fill_sections(text: &str, raw_additions: &[(&'static str, &str)]) -> String {
    let ordered: Vec<_> = STORY_SECTIONS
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
        let sec_idx = STORY_SECTIONS.iter().position(|&s| s == name).unwrap_or(0);
        let later = STORY_SECTIONS[sec_idx + 1..]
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

fn strip_ref2va_headings(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for raw in text.split_inclusive('\n') {
        let (line, nl) = raw.strip_suffix('\n').map_or((raw, false), |s| (s, true));
        let clean = line.strip_suffix('\r').unwrap_or(line);
        if let Some(p) = parse_section_line(clean) {
            let after = clean[p.body_start..].trim_start_matches([' ', '\t']);
            if p.is_imd && p.is_bracket {
                out.push_str("integrated_multimodal_description:");
                if !after.is_empty() { out.push(' '); out.push_str(after); }
            } else if !p.is_imd && matches!(p.canonical, "summary" | "detailed_description") {
                if after.is_empty() { continue; }
                out.push_str(after);
            } else if p.is_bracket {
                out.push_str(p.canonical);
                out.push(':');
                if !after.is_empty() { out.push(' '); out.push_str(after); }
            } else {
                out.push_str(line);
            }
        } else {
            out.push_str(line);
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

fn split_alignment_instruction(body: &str) -> (Option<&str>, &str) {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return (None, "");
    }
    let (first_line, rest) = match trimmed.find('\n') {
        Some(pos) => (&trimmed[..pos], &trimmed[pos + 1..]),
        None => (trimmed, ""),
    };
    let clean = first_line.strip_suffix('\r').unwrap_or(first_line).trim();
    if is_generated_alignment_instruction(clean) {
        (Some(clean), rest.trim_start())
    } else {
        (None, trimmed)
    }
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
    use super::*;

    #[test]
    fn name_key_and_unique_names() {
        assert_eq!(name_key("Hero_One"), "hero one");
        assert_eq!(name_key("hero-one"), "hero one");
        assert_eq!(name_key("  Hero   One "), "hero one");
        assert_eq!(name_key("Theo's voice"), "theo's voice");

        let mut refs = vec![
            StoryReference::new("Bob", StoryReferenceKind::Character),
            StoryReference::new("bob", StoryReferenceKind::Character),
            StoryReference::new("Bob-2", StoryReferenceKind::Prop),
        ];
        let warnings = unique_names(&mut refs);
        assert_eq!((refs[0].name.as_str(), refs[1].name.as_str(), refs[2].name.as_str()), ("Bob", "bob 2", "Bob-2 2"));
        assert_eq!(warnings.len(), 2);
    }

    #[test]
    fn fl2va_and_single_field_header_normalization() {
        assert!(starts_with_section_header("subject_definitions:\nfoo"));
        assert!(starts_with_section_header("  Subject Definitions:\nfoo"));
        assert!(starts_with_section_header("[summary]\nA red fox runs."));
        assert!(starts_with_section_header("integrated_multimodal_description: [Shot 1] Hi"));
        assert!(!starts_with_section_header("[Shot 1] A red fox runs."));
        assert!(!starts_with_section_header("[reference generation] foo"));
        assert!(!starts_with_section_header("- summary: bulleted"));

        // Cozy `[summary]` shorthand normalizes into upstream `integrated_multimodal_description:`
        // without injecting `audio: N/A` or `overall_soundscape: N/A`.
        assert_eq!(
            fl2va_text("[summary]\nA quiet mountain lake at dusk."),
            "integrated_multimodal_description: A quiet mountain lake at dusk.\n\nnon_diegetic_music: N/A"
        );
        assert_eq!(
            fl2va_text("[Shot 1] Wet cobblestones.\n\nnon_diegetic_music: Solo cello."),
            "integrated_multimodal_description: [Shot 1] Wet cobblestones.\n\nnon_diegetic_music: Solo cello."
        );
        assert_eq!(encoder_prompt(true, "A quiet lake"), "A quiet lake\n\nnon_diegetic_music: N/A");
        assert_eq!(encoder_prompt(false, "A quiet lake"), "A quiet lake\n\nnon_diegetic_music:\nN/A");
        let already = "A quiet lake\n\nNon-Diegetic Music:\nSoft piano";
        assert_eq!(encoder_prompt(false, already), already);
    }

    #[test]
    fn t2va_i2va_fl2va_l2va_upstream_templates_and_no_silence_override() {
        // 1. T2VA with diegetic audio in prose NEVER emits `audio: N/A` or `overall_soundscape: N/A`.
        let t2va = fl2va_prompt(
            "[Shot 1] Live-action coastal cliff with waves crashing on rocks under mist.",
            false,
            false,
            5.0,
        );
        assert_eq!(
            t2va,
            "integrated_multimodal_description: [Shot 1] Live-action coastal cliff with waves crashing on rocks under mist.\n\nnon_diegetic_music: N/A"
        );
        assert!(!t2va.contains("audio: N/A"));
        assert!(!t2va.contains("overall_soundscape"));

        // 2. I2VA emits verbatim upstream first-frame instruction line + core colon fields.
        let i2va = fl2va_prompt(
            "[Shot 1] The woman in <Picture 1> listens to waves crashing on rocks.",
            true,
            false,
            5.0,
        );
        assert_eq!(
            i2va,
            format!(
                "{I2VA_ALIGNMENT_INSTRUCTION}\n\n\
                 integrated_multimodal_description: [Shot 1] The woman in <Picture 1> listens to waves crashing on rocks.\n\n\
                 non_diegetic_music: N/A"
            )
        );
        assert!(!i2va.contains("audio: N/A"));
        assert!(!i2va.contains("overall_soundscape"));

        // 3. FL2VA emits verbatim upstream first+last alignment line using final Shot N & S.SS.
        let fl2va = fl2va_prompt(
            "[Shot 1] Cyclist lifts umbrella as rain patters. [Shot 2] At 00:04.000, she steps under the canopy.",
            true,
            true,
            8.0,
        );
        assert!(fl2va.starts_with(
            "How the reference pictures align with the target video \u{2014} \
             Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; \
             Picture 2 (from Shot 2) aligns with the 8.00-second mark of the target video.\n\n\
             integrated_multimodal_description: [Shot 1]"
        ));
        assert!(fl2va.ends_with("\n\nnon_diegetic_music: N/A"));
        assert!(!fl2va.contains("audio: N/A"));
        assert!(!fl2va.contains("overall_soundscape"));

        // Already-canonical upstream FL2VA prompt is idempotent (no duplicate instruction/header).
        assert_eq!(fl2va_prompt(&fl2va, true, true, 8.0), fl2va);

        // 4. L2VA emits verbatim upstream last-frame alignment line with S.SS.
        let l2va = fl2va_prompt(
            "[Shot 1] Intact glass tips off the counter and shatters.",
            false,
            true,
            6.0,
        );
        assert!(l2va.starts_with(
            "How the reference pictures align with the target video \u{2014} \
             <Picture 1> (from [Shot 1]) aligns with the 6.00-second mark of the target video.\n\n\
             integrated_multimodal_description: [Shot 1]"
        ));
        assert!(!l2va.contains("audio: N/A"));
        assert!(!l2va.contains("overall_soundscape"));

        // 5. Explicit user silence (`overall_soundscape: N/A`) IS preserved verbatim.
        let silent = fl2va_text("[Shot 1] Empty vacuum of space.\n\noverall_soundscape: N/A");
        assert_eq!(
            silent,
            "integrated_multimodal_description: [Shot 1] Empty vacuum of space.\n\noverall_soundscape: N/A\n\nnon_diegetic_music: N/A"
        );
    }

    #[test]
    fn ref2va_six_section_synthesis_voice_plate_and_slot_renumbering() {
        let refs = vec![
            StoryReference::new("Theo", StoryReferenceKind::Character).with_description("Navy wool coat.").with_voice(true),
            StoryReference::new("Dock", StoryReferenceKind::Background),
            StoryReference::new("Unused", StoryReferenceKind::Prop),
        ];
        let call = segment_call(
            "[summary]\n<Theo> on <Dock>.\n\n[integrated_multimodal_description]\n[Shot 1] <Theo> (S1) waves on <Dock> as waves crashing on rocks echo below.",
            &refs,
            &SegmentCallOptions { keyframes: true, ..Default::default() },
        );
        assert!(call.warnings.is_empty(), "warnings: {:?}", call.warnings);
        assert_eq!(call.references.len(), 3);
        let p = &call.prompt;
        let present = [
            "subject_definitions",
            "summary",
            "retention_analysis",
            "detailed_description",
            "non_diegetic_music",
        ];
        let pos: Vec<usize> = present.iter().map(|s| p.find(&format!("{s}:")).expect(s)).collect();
        assert!(pos.windows(2).all(|w| w[0] < w[1]));
        assert!(p.contains("<Audio 1> is the voice-timbre reference for <Theo> (S1)."));
        assert!(p.contains("[keyframe completion + reference generation + audio reference]"));
        assert!(p.contains(&format!("<Theo>: {KEEP_LOOK_RETENTION}")));
        assert!(!p.contains("overall_soundscape:\nN/A"));
        assert!(!p.contains("overall_soundscape: N/A"));
        assert!(!p.contains("audio: N/A"));
        assert!(p.contains("non_diegetic_music:\nN/A"));

        // Explicit `overall_soundscape:` (diegetic or explicit silence) keeps all 6 sections ordered.
        let with_sound = segment_call(
            "[summary]\n<Theo> on <Dock>.\n\n[detailed_description]\n[Shot 1] <Theo> walks.\n\noverall_soundscape:\nWaves crashing on rocks.",
            &refs,
            &SegmentCallOptions::default(),
        );
        let pos6: Vec<usize> = STORY_SECTIONS
            .iter()
            .map(|s| with_sound.prompt.find(&format!("{s}:")).expect(s))
            .collect();
        assert!(pos6.windows(2).all(|w| w[0] < w[1]));
        assert!(with_sound.prompt.contains("Waves crashing on rocks."));

        let explicit_silence = segment_call(
            "detailed_description:\n[Shot 1] <Theo> on <Dock>.\n\noverall_soundscape:\nN/A",
            &refs,
            &SegmentCallOptions::default(),
        );
        assert!(explicit_silence.prompt.contains("overall_soundscape:\nN/A"));

        let plate_refs = vec![
            StoryReference::new("Plate", StoryReferenceKind::AnchorVideo),
            StoryReference::new("Hero", StoryReferenceKind::Character),
        ];
        let mut forced = BTreeSet::new();
        forced.insert("Plate".to_owned());
        let plate_call = segment_call(
            "Replace subject with <Hero>.",
            &plate_refs,
            &SegmentCallOptions { forced, ..Default::default() },
        );
        assert_eq!(plate_call.references.last().unwrap().kind, StoryReferenceKind::AnchorVideo);
        assert!(plate_call.prompt.contains("[video editing + reference generation]"));
        assert!(!plate_call.prompt.contains("<Video 1>") && !plate_call.prompt.contains("<Plate>"));

        let renum = segment_call(
            "<Picture 2> looks out.",
            &[
                StoryReference::new("Unused", StoryReferenceKind::Character),
                StoryReference::new("Juno", StoryReferenceKind::Character),
            ],
            &SegmentCallOptions::default(),
        );
        assert_eq!(renum.references.len(), 1);
        assert!(renum.prompt.contains("<Picture 1> looks out.") && !renum.prompt.contains("<Picture 2>"));

        let aud = segment_call(
            "Play <Song>.",
            &[StoryReference::new("Song", StoryReferenceKind::Audio)],
            &SegmentCallOptions::default(),
        );
        assert!(aud.references.is_empty());
        assert!(aud.prompt.contains("integrated_multimodal_description:"));
        assert!(aud.prompt.contains("non_diegetic_music: N/A"));
        assert!(!aud.prompt.contains("audio: N/A"));
        assert!(!aud.prompt.contains("overall_soundscape"));
    }

    #[test]
    fn user_authored_sections_mismatched_picture_rewrite_and_video_audio() {
        let refs = vec![
            StoryReference::new("Dock", StoryReferenceKind::Background),
            StoryReference::new("Theo", StoryReferenceKind::Character).with_description("Navy wool coat."),
        ];
        let text = "\
subject_definitions:
<Theo> is the character shown in <Picture 1>.

summary:
[reference generation] <Theo> walks on <Dock>.

retention_analysis:
<Theo>:   

detailed_description:
[Shot 1] <Theo> walks across <Dock>.";
        let call = segment_call(text, &refs, &SegmentCallOptions::default());
        assert!(call.warnings.is_empty(), "warnings: {:?}", call.warnings);
        assert_eq!(call.prompt.matches("<Theo> is the").count(), 1);
        assert!(call.prompt.contains("<Theo> is the character shown in <Picture 2>. Navy wool coat."));
        assert!(call.prompt.contains(&format!("<Theo>: {KEEP_LOOK_RETENTION}")));

        let vid_refs = vec![
            StoryReference::new("Theo", StoryReferenceKind::Character),
            StoryReference::new("Dance", StoryReferenceKind::Video).with_use_audio(true),
        ];
        let vcall = segment_call(
            "summary:\n[video editing] <Theo> performs <Dance>.\n\ndetailed_description:\n[Shot 1] <Theo> moves like <Dance>.",
            &vid_refs,
            &SegmentCallOptions::default(),
        );
        assert!(vcall.warnings.iter().any(|w| w.contains("[video editing]")));
        assert!(vcall.prompt.contains("<Audio 1> is the synchronized audio track of <Video 1>."));
        assert!(vcall.prompt.contains("[reference generation + audio reuse]"));
    }

    #[test]
    fn alignment_detection_preserves_user_prose_and_recomputes_on_reformat() {
        // Ordinary prose starting with "For the target video," or "How the reference pictures align..."
        // must NEVER be stripped or mistaken for a generated alignment header.
        let dog_prose = "For the target video, a dog runs across a sunlit park.\nThen it leaps into a creek.";
        let t2va = fl2va_prompt(dog_prose, false, false, 5.0);
        assert_eq!(t2va, format!("integrated_multimodal_description: {dog_prose}\n\nnon_diegetic_music: N/A"));
        let i2va = fl2va_prompt(dog_prose, true, false, 5.0);
        assert_eq!(
            i2va,
            format!("{I2VA_ALIGNMENT_INSTRUCTION}\n\nintegrated_multimodal_description: {dog_prose}\n\nnon_diegetic_music: N/A")
        );
        let diagram_prose = "How the reference pictures align with the target video is sketched on a chalkboard.";
        assert!(fl2va_prompt(diagram_prose, false, false, 5.0).starts_with(&format!("integrated_multimodal_description: {diagram_prose}")));
        assert_eq!(normalize_prompt_headers(dog_prose), dog_prose);

        // Re-formatting an already-formatted FL2VA prompt recomputes alignment from current frames & duration.
        let orig = fl2va_prompt("[Shot 1] Rain begins. [Shot 2] Lantern glows.", true, true, 8.0);
        assert!(orig.contains("Shot 2) aligns with the 8.00-second mark"));

        let longer = fl2va_prompt(&orig, true, true, 12.0);
        assert!(longer.contains("Shot 2) aligns with the 12.00-second mark") && !longer.contains("8.00-second mark"));

        let edited_one_shot = orig.replace(" [Shot 2] Lantern glows.", "");
        let shrunk = fl2va_prompt(&edited_one_shot, true, true, 5.0);
        assert!(shrunk.contains("Picture 2 (from Shot 1) aligns with the 5.00-second mark"));

        let to_i2va = fl2va_prompt(&orig, true, false, 12.0);
        assert!(to_i2va.starts_with(I2VA_ALIGNMENT_INSTRUCTION) && !to_i2va.contains("Picture 2"));

        let to_l2va = fl2va_prompt(&orig, false, true, 6.0);
        assert!(to_l2va.starts_with("How the reference pictures align with the target video \u{2014} <Picture 1> (from [Shot 2]) aligns with the 6.00-second mark"));

        let to_t2va = fl2va_prompt(&orig, false, false, 12.0);
        assert!(to_t2va.starts_with("integrated_multimodal_description: [Shot 1]") && !to_t2va.contains("aligns with"));

        let to_ref2va = normalize_prompt_headers(&orig);
        assert!(to_ref2va.starts_with("detailed_description:\n[Shot 1]") && !to_ref2va.contains("aligns with"));
    }
}
