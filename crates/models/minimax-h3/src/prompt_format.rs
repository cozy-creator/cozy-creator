//! Single-field prompt formatting, upstream template guards, and deterministic Ref2VA slot
//! binding for MiniMax-H3 (`VIDEO_PROMPT_WRITING_GUIDE_base_en.md` and
//! `VIDEO_PROMPT_WRITING_GUIDE_ref_en.md` from `MiniMaxAI/MiniMax-H3@12253298`).
//! Cozy `[section]` shorthand (used by Calcifer starter/saved projects) is normalized cleanly.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::ref2va::{
    H3_MAX_AUDIO_REFERENCES, H3_MAX_IMAGE_REFERENCES, H3_MAX_REFERENCES, H3_MAX_VIDEO_REFERENCES,
    RefKind,
};

/// Verbatim upstream I2VA first-frame instruction (`VIDEO_PROMPT_WRITING_GUIDE_base_en.md` §2.1).
pub const I2VA_ALIGNMENT_INSTRUCTION: &str = crate::assets::I2VA_ALIGNMENT_INSTRUCTION;

pub const KEEP_LOOK_RETENTION: &str = "fully_preserved - keep the look shown in the reference.";

const REF2VA_SECTIONS: [&str; 6] = [
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
];

const REF2VA_TASKS: [&str; 6] = [
    "video editing",
    "video continuation",
    "keyframe completion",
    "reference generation",
    "audio reuse",
    "audio reference",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptReferenceKind {
    Character,
    Prop,
    Background,
    Audio,
    Video,
    /// Aligned edit plate (`qwen_sees_plate == false`); packed last and never named `<Video N>`.
    AnchorVideo,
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
            Self::Video | Self::AnchorVideo => RefKind::Video,
            _ => RefKind::Image,
        }
    }

    #[inline]
    pub const fn slot_kind(self) -> &'static str {
        match self {
            Self::Audio => "audio",
            Self::Video | Self::AnchorVideo => "video",
            _ => "picture",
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
            Self::EditImage => "edit_image",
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
        }
    }

    pub fn with_description(mut self, d: impl Into<String>) -> Self { self.description = d.into(); self }
    pub fn with_use_audio(mut self, use_audio: bool) -> Self { self.use_audio = use_audio; self }
    pub fn with_voice(mut self, has_voice: bool) -> Self { self.has_voice = has_voice; self }
    pub fn with_source_index(mut self, index: usize) -> Self { self.source_index = Some(index); self }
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
    text.lines().find(|l| !l.trim().is_empty()).and_then(parse_section_line).is_some()
}

/// Normalize Cozy `[section]` shorthand and `integrated_multimodal_description:` into canonical
/// Ref2VA `<section>:` headers without touching `[Shot N]` / `[task]` tags.
pub fn normalize_prompt_headers(text: &str) -> String {
    rewrite_headers(strip_alignment_header(text), false)
}

/// Return the highest `[Shot N]` number present in `text`, defaulting to `1`.
pub fn final_shot_index(text: &str) -> usize {
    let (bytes, mut max_shot, mut i) = (text.as_bytes(), 1usize, 0);
    while i + 6 < bytes.len() {
        if bytes[i] == b'[' && bytes[i + 1..i + 5].eq_ignore_ascii_case(b"shot") {
            let mut j = i + 5;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() { j += 1; }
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

/// Guard against invented background music by appending `non_diegetic_music` `N/A` when absent.
pub fn encoder_prompt(is_fl2va: bool, prompt: &str) -> String {
    let has_music = prompt.to_ascii_lowercase().contains("non_diegetic_music")
        || prompt.lines().any(|l| parse_section_line(l).is_some_and(|p| p.canonical == "non_diegetic_music"));
    if has_music {
        return prompt.to_owned();
    }
    let line = if is_fl2va { "non_diegetic_music: N/A" } else { "non_diegetic_music:\nN/A" };
    let trimmed = prompt.trim_end();
    if trimmed.is_empty() { line.to_owned() } else { format!("{trimmed}\n\n{line}") }
}

/// Format a base T2VA/I2VA/FL2VA/L2VA prompt per upstream base guide (never forcing
/// `overall_soundscape: N/A`, always guarding `non_diegetic_music: N/A`).
pub fn fl2va_prompt(text: &str, has_first_frame: bool, has_last_frame: bool, duration_s: f64) -> String {
    let stripped = rewrite_headers(text, true);
    let rest = strip_alignment_header(&stripped).trim();
    let has_imd = rest.lines().any(|l| parse_section_line(l).is_some_and(|p| p.is_imd));
    let starts_audio = rest
        .lines()
        .find(|l| !l.trim().is_empty())
        .and_then(parse_section_line)
        .is_some_and(|p| matches!(p.canonical, "overall_soundscape" | "non_diegetic_music"));
    let body = if rest.is_empty() || has_imd || starts_audio {
        rest.to_owned()
    } else {
        format!("integrated_multimodal_description: {rest}")
    };
    let inst = keyframe_alignment_instruction(has_first_frame, has_last_frame, final_shot_index(rest), duration_s);
    let combined = match (inst, body.is_empty()) {
        (Some(i), true) => i,
        (Some(i), false) => format!("{i}\n\n{body}"),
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

    let index = RefIndex::new(references);
    if index.pool.is_empty() {
        return SegmentCall { prompt: fl2va_text(text), references: Vec::new(), warnings: Vec::new() };
    }

    let (mut unmatched, mut unmatched_seen, mut warnings, mut named) =
        (Vec::new(), BTreeSet::new(), Vec::new(), BTreeSet::new());
    for (_, _, inner) in find_mentions(text) {
        if let Some(idx) = index.lookup(inner) {
            named.insert(index.pool[idx].name.clone());
        } else if parse_media_label(&name_key(inner)).is_some() {
            let full = format!("<{inner}>");
            if unmatched_seen.insert(full.clone()) { unmatched.push(full); }
        }
    }
    if !unmatched.is_empty() {
        warnings.push(format!("{} match no reference; left as written.", unmatched.join(", ")));
    }

    let active_owners: BTreeSet<String> = named.union(&options.forced).cloned().collect();
    for r in &index.pool {
        if r.voice_owner.as_ref().is_some_and(|o| active_owners.contains(o)) {
            named.insert(r.name.clone());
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
    if used.iter().all(|r| r.kind == K::Audio) {
        warnings.push(if used.is_empty() {
            "Prompt names none of the shot's references, so it renders without them.".to_owned()
        } else {
            "Prompt names only audio and no picture, so it renders without references.".to_owned()
        });
        return SegmentCall { prompt: fl2va_text(text), references: Vec::new(), warnings };
    }

    let mut doc = PromptDoc::parse(text);
    doc.merge("non_diegetic_music", "N/A");

    let (mut retained, mut copied_audio) = (BTreeSet::new(), BTreeSet::new());
    if let Some(ra) = doc.sections.get("retention_analysis") {
        for line in ra.lines() {
            let trimmed = line.trim_start_matches([' ', '\t', '-', '*']);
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

    let editing = used.iter().any(|r| r.kind == K::AnchorVideo);
    let has_characters = used.iter().any(|r| r.kind == K::Character);
    let used_names: BTreeSet<String> = used.iter().map(|r| r.name.clone()).collect();
    let child: BTreeMap<(String, &'static str), usize> = build_numbering(&used)
        .into_iter()
        .map(|((k, num), idx)| ((used[idx].name.clone(), k), num))
        .collect();
    let voiced: BTreeMap<String, String> = used
        .iter()
        .filter_map(|r| r.voice_owner.as_ref().map(|o| (r.name.clone(), index.speaker_tag(text, o))))
        .collect();

    let own = apply_author_subject_defs(&mut doc, &index, &used_names);
    if !doc.preamble.is_empty() { doc.preamble = index.renumber(&doc.preamble, &child); }
    for body in doc.sections.values_mut() { *body = index.renumber(body, &child); }

    let (mut definitions, mut retention, mut tasks) = (Vec::new(), Vec::new(), BTreeSet::new());
    if editing { tasks.insert("video editing"); }
    if options.continues { tasks.insert("video continuation"); }
    if options.keyframes { tasks.insert("keyframe completion"); }
    if used.iter().any(|r| !matches!(r.kind, K::Audio | K::AnchorVideo)) {
        tasks.insert("reference generation");
    }

    let slot_of = |name: &str, k: &'static str| format_media_tag(k, child[&(name.to_owned(), k)]);

    for r in used.iter().filter(|r| r.kind != K::AnchorVideo) {
        let slot = slot_of(&r.name, r.kind.slot_kind());
        if r.kind == K::Audio || r.use_audio {
            tasks.insert(if r.voice_owner.is_none() && copied_audio.contains(&r.name) {
                "audio reuse"
            } else {
                "audio reference"
            });
        }
        if r.kind == K::Video && r.use_audio && !own.contains(&(r.name.clone(), "audio")) {
            definitions.push(format!("{} is the synchronized audio track of {slot}.", slot_of(&r.name, "audio")));
        }
        if own.contains(&(r.name.clone(), r.kind.slot_kind())) {
            continue;
        }
        let mut def = if let Some(ref owner) = r.voice_owner {
            let spk = voiced.get(&r.name).map(String::as_str).unwrap_or("");
            format!("{slot} is the voice-timbre reference for <{owner}>{spk}.")
        } else {
            match r.kind {
                K::Audio => format!("{slot} is the supplied audio reference for <{}>.", r.name),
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
        if !r.description.trim().is_empty() {
            def.push(' ');
            def.push_str(r.description.trim());
        }
        definitions.push(def);

        if !retained.contains(&(r.name.clone(), r.kind.slot_kind()))
            && r.kind.ref_kind() == RefKind::Image
            && !matches!(r.kind, K::WorldState | K::EditImage)
        {
            retention.push(format!("<{}>: {KEEP_LOOK_RETENTION}", r.name));
        }
    }

    let tag = REF2VA_TASKS.into_iter().filter(|t| tasks.contains(t)).collect::<Vec<_>>().join(" + ");
    let summary = doc.sections.entry("summary").or_default();
    let st = summary.trim();
    if st.is_empty() || st.eq_ignore_ascii_case("N/A") {
        *summary = format!("[{tag}]");
    } else if !has_summary_tasks(st) {
        *summary = format!("[{tag}] {st}");
    }
    doc.merge("subject_definitions", &definitions.join("\n"));
    doc.merge("retention_analysis", &retention.join("\n"));
    SegmentCall { prompt: doc.render(), references: used, warnings }
}

// ============================================================================
// Internal Reference Index, Single-Pass Document & Parsers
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
            if r.has_voice && r.voice_owner.is_none() {
                pool.push(PromptReference {
                    name: format!("{}'s voice", r.name),
                    kind: PromptReferenceKind::Audio,
                    description: String::new(),
                    use_audio: false,
                    has_voice: false,
                    source_index: r.source_index,
                    voice_owner: Some(r.name.clone()),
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
        for (_, end, inner) in find_mentions(text) {
            if self.lookup(inner).is_some_and(|i| self.pool[i].name == owner) {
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

struct PromptDoc {
    preamble: String,
    sections: BTreeMap<&'static str, String>,
}

impl PromptDoc {
    fn parse(text: &str) -> Self {
        let (mut current, mut leading, mut buckets) = (None, Vec::new(), BTreeMap::<&'static str, Vec<&str>>::new());
        for line in strip_alignment_header(text).lines() {
            if let Some(p) = parse_section_line(line) {
                current = Some(p.canonical);
                let inline = line[p.body_start..].trim_start_matches([' ', '\t']);
                let entry = buckets.entry(p.canonical).or_default();
                if !inline.is_empty() { entry.push(inline); }
            } else if let Some(sec) = current {
                buckets.entry(sec).or_default().push(line);
            } else {
                leading.push(line);
            }
        }
        let mut sections: BTreeMap<&'static str, String> =
            buckets.into_iter().map(|(k, ls)| (k, ls.join("\n").trim().to_owned())).collect();
        let lead = leading.join("\n").trim().to_owned();
        let preamble = if lead.is_empty() || sections.contains_key("detailed_description") {
            lead
        } else {
            sections.insert("detailed_description", lead);
            String::new()
        };
        Self { preamble, sections }
    }

    fn merge(&mut self, name: &'static str, add: &str) {
        let add = add.trim();
        if add.is_empty() { return; }
        match self.sections.get_mut(name) {
            Some(body) if body.trim().is_empty() => *body = add.to_owned(),
            Some(_) if name == "non_diegetic_music" || add.eq_ignore_ascii_case("N/A") => {}
            Some(body) if body.trim().eq_ignore_ascii_case("N/A") => *body = add.to_owned(),
            Some(body) => { body.push('\n'); body.push_str(add); }
            None => { self.sections.insert(name, add.to_owned()); }
        }
    }

    fn render(&self) -> String {
        let mut blocks = Vec::with_capacity(REF2VA_SECTIONS.len() + 1);
        if !self.preamble.trim().is_empty() { blocks.push(self.preamble.trim().to_owned()); }
        for &name in &REF2VA_SECTIONS {
            if let Some(body) = self.sections.get(name) && !body.trim().is_empty() {
                blocks.push(format!("{name}:\n{}", body.trim()));
            }
        }
        blocks.join("\n\n")
    }
}

fn apply_author_subject_defs(
    doc: &mut PromptDoc,
    index: &RefIndex,
    used_names: &BTreeSet<String>,
) -> BTreeSet<(String, &'static str)> {
    let Some(sd) = doc.sections.get_mut("subject_definitions") else { return BTreeSet::new() };
    let mut own: BTreeMap<(String, &'static str), usize> = BTreeMap::new();
    let mut lines: Vec<String> = sd.lines().map(str::to_owned).collect();
    for (li, line) in lines.iter().enumerate() {
        let Some((first, _)) = leading_mention(line.trim_start_matches([' ', '\t', '-', '*'])) else {
            continue;
        };
        for (_, _, inner) in find_mentions(line) {
            if let Some(label) = parse_media_label(inner)
                && let Some(&idx) = index.by_slot.get(&label)
                && used_names.contains(&index.pool[idx].name)
            {
                own.entry((index.pool[idx].name.clone(), label.0)).or_insert(li);
            }
        }
        if let Some(ref_idx) = index.lookup(first) {
            let r = &index.pool[ref_idx];
            if r.kind != PromptReferenceKind::AnchorVideo
                && used_names.contains(&r.name)
                && r.kind.ref_kind() != RefKind::Image
            {
                own.entry(index.part(first, ref_idx)).or_insert(li);
            }
        }
    }
    for ((name, kind), &li) in &own {
        if let Some(&idx) = index.by_key.get(&name_key(name)) {
            let desc = index.pool[idx].description.trim();
            if *kind == index.pool[idx].kind.slot_kind()
                && !desc.is_empty()
                && !lines[..=li].iter().any(|l| l.contains(desc))
            {
                lines[li].push(' ');
                lines[li].push_str(desc);
            }
        }
    }
    *sd = lines.join("\n");
    own.into_keys().collect()
}

#[derive(Clone, Copy)]
struct ParsedSectionLine {
    canonical: &'static str,
    body_start: usize,
    is_bracket: bool,
    is_imd: bool,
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
        let total = keep.iter().filter(|&&k| k).count();
        let of_kind = used.iter().enumerate().filter(|&(j, r)| keep[j] && r.kind.ref_kind() == rk).count();
        if of_kind > lim || total > H3_MAX_REFERENCES {
            keep[i] = false;
            left.push(used[i].clone());
        }
    }
    (used.iter().enumerate().filter(|&(i, _)| keep[i]).map(|(_, r)| r.clone()).collect(), left)
}

fn canonicalize_header(raw: &str) -> Option<(&'static str, bool)> {
    let t = raw.trim_matches([' ', '\t']);
    if t.is_empty() || t.starts_with(['_', '-']) || t.ends_with(['_', '-']) { return None; }
    let norm = name_key(t).replace(' ', "_");
    if norm == "integrated_multimodal_description" {
        return Some(("detailed_description", true));
    }
    REF2VA_SECTIONS.into_iter().find(|&s| s == norm).map(|s| (s, false))
}

fn parse_section_line(line: &str) -> Option<ParsedSectionLine> {
    let clean = line.strip_suffix('\r').unwrap_or(line);
    let rest = clean.trim_start_matches([' ', '\t']);
    let indent = clean.len() - rest.len();
    if let Some(after_open) = rest.strip_prefix('[')
        && let Some((tok, after)) = after_open.split_once(']')
        && let Some((canonical, is_imd)) = canonicalize_header(tok)
        && (after.is_empty() || after.starts_with([':', ' ', '\t']))
    {
        let skip = usize::from(after.starts_with(':'));
        return Some(ParsedSectionLine { canonical, body_start: indent + tok.len() + 2 + skip, is_bracket: true, is_imd });
    }
    let (tok, _) = rest.split_once(':')?;
    let (canonical, is_imd) = canonicalize_header(tok)?;
    Some(ParsedSectionLine { canonical, body_start: indent + tok.len() + 1, is_bracket: false, is_imd })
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

fn strip_alignment_header(body: &str) -> &str {
    let trimmed = body.trim();
    let (first, rest) = trimmed.split_once('\n').unwrap_or((trimmed, ""));
    let line = first.trim();
    let is_align = line == I2VA_ALIGNMENT_INSTRUCTION
        || (line.starts_with("How the reference pictures align with the target video \u{2014} ")
            && line.ends_with("-second mark of the target video."))
        || (line.starts_with("For the target video, at ")
            && line.contains(" seconds into the target video, <Picture 1> (from [Shot ")
            && line.ends_with("]) is fully referenced."));
    if is_align { rest.trim_start() } else { body }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    }
}
