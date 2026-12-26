//! Deterministic canonical MiniMax-H3 6-section prompt assembly (`cl-1610`).
//!
//! Produces both:
//! - Direct standalone H3 6-section prompts (`<Subject 1>` + `<Picture 1>`/`<Picture 2>` +
//!   plain-prose `"the guide plate"` for Alissonerdx `--mode edit`, OR `<Video 1>` + `<Audio 1>`
//!   + `audio reuse` strictly for Akatz `--mode reference`),
//! - Cozy `video_timeline` span 6-section prompts using verified `<Character>` / `<Face:Character>`
//!   tags and plain-prose `"the guide plate"` (emitting zero `<Edit:Video>`, `<Video 1>`, or
//!   `<Audio 1>` tags because `--video-span` always executes `_/minimax-h3/edit` with `plate`)
//!   so Calcifer's binder resolves approved Character sheets and runs with `no_enhance = true`.

use clap::ValueEnum;
use serde::Serialize;
use strassen_media::timeline::Rate;

use crate::brief::{Scope, collapse_ws, contains_forbidden_h3_header};
use crate::cuts::format_timestamp_mmss_mmm;
use crate::plan::BoundRole;

const REANCHOR_INTERVAL_S: f64 = 4.0;
const LATE_BYSTANDER_THRESHOLD_S: f64 = 1.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum VideoMode {
    /// Alissonerdx aligned guide-plate editing (`_/minimax-h3/edit`, plain-prose guide plate).
    #[default]
    Edit,
    /// Akatz video-reference editing (`_/minimax-h3/generate` + LoRA, `<Video 1>` + `<Audio 1>`).
    Reference,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum PromptFormat {
    /// Emit full canonical timestamped MiniMax-H3 6-section prompts into `video_timeline.generate[].prompt`.
    #[default]
    H3SixSection,
    /// Emit concise 1-paragraph `edit_instruction` summaries into `video_timeline.generate[].prompt`.
    Concise,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RefLayout {
    /// Cozy Character 2-sheet layout: `<Picture 1>` face + `<Picture 2>` body for full swaps (`<Picture 1>` only for `Face:`).
    #[default]
    Sheets,
    /// Single reference image per Character (`<Picture 1>` for face, hair, skin, and outfit).
    Portrait,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptTarget {
    DirectH3,
    TimelineSpan,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct SceneDetails {
    pub(crate) camera: String,
    pub(crate) framing: String,
    pub(crate) lighting: String,
    pub(crate) color_grade: String,
    pub(crate) setting: String,
}

impl SceneDetails {
    pub(crate) fn has_angle_brackets(&self) -> bool {
        [
            self.camera.as_str(),
            self.framing.as_str(),
            self.lighting.as_str(),
            self.color_grade.as_str(),
            self.setting.as_str(),
        ]
        .iter()
        .any(|s| s.contains(['<', '>']))
    }

    pub(crate) fn has_forbidden_h3_header(&self) -> bool {
        [
            self.camera.as_str(),
            self.framing.as_str(),
            self.lighting.as_str(),
            self.color_grade.as_str(),
            self.setting.as_str(),
        ]
        .iter()
        .any(|s| contains_forbidden_h3_header(s))
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.camera.is_empty()
            && self.framing.is_empty()
            && self.lighting.is_empty()
            && self.color_grade.is_empty()
            && self.setting.is_empty()
    }

    pub(crate) fn summary_line(&self) -> String {
        let mut parts = Vec::new();
        for raw in [&self.framing, &self.camera, &self.setting, &self.lighting] {
            let clean = trim_sentence(raw);
            if !clean.is_empty() {
                parts.push(clean);
            }
        }
        parts.join("; ")
    }

    pub(crate) fn style_opener(&self) -> String {
        let mut parts = Vec::new();
        for raw in [&self.framing, &self.camera, &self.lighting, &self.color_grade] {
            let clean = trim_sentence(raw);
            if !clean.is_empty() {
                parts.push(clean);
            }
        }
        if parts.is_empty() {
            "Photorealistic, preserving the exact camera, lighting, and color grade of the source video.".to_owned()
        } else {
            format!("Photorealistic, {}.", parts.join(", "))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct BystanderObservation {
    pub(crate) subject_label: String,
    pub(crate) label: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) aliases: Vec<String>,
    pub(crate) visual_cue: String,
    pub(crate) first_seen_s: f64,
    pub(crate) first_seen_timestamp: String,
    pub(crate) shot_first_seen_s: f64,
    pub(crate) shot_first_seen_timestamp: String,
    pub(crate) action: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct BeatObservation {
    pub(crate) time_s: f64,
    pub(crate) timestamp: String,
    pub(crate) shot_time_s: f64,
    pub(crate) shot_timestamp: String,
    pub(crate) description: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum AudioPlanMode {
    /// Keep the source video's original soundtrack without generating new audio (`hear_source_audio=true, generate_audio=false`; `overall_soundscape: N/A`, `non_diegetic_music: N/A`).
    #[default]
    Original,
    /// Re-synthesize synchronized audio conditioned on the source video's soundtrack (`hear_source_audio=true, generate_audio=true`, reusing `<Audio 1>` only when the source video has an audio stream).
    Resync,
    /// Synthesize fresh synchronized audio from scratch without source audio conditioning (`hear_source_audio=false, generate_audio=true`).
    Generate,
    /// Video only with no audio track (`hear_source_audio=false, generate_audio=false`; `overall_soundscape: N/A`, `non_diegetic_music: N/A`).
    Mute,
}

impl AudioPlanMode {
    pub(crate) const fn hear_source_audio(self) -> bool {
        matches!(self, Self::Original | Self::Resync)
    }

    pub(crate) const fn generate_audio(self) -> bool {
        matches!(self, Self::Resync | Self::Generate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct H3PromptOptions {
    pub(crate) mode: VideoMode,
    pub(crate) ref_layout: RefLayout,
    pub(crate) audio: AudioPlanMode,
    pub(crate) source_has_audio: bool,
}

impl Default for H3PromptOptions {
    fn default() -> Self {
        Self {
            mode: VideoMode::Edit,
            ref_layout: RefLayout::Sheets,
            audio: AudioPlanMode::Original,
            source_has_audio: false,
        }
    }
}

impl H3PromptOptions {
    pub(crate) fn include_generated_audio_reuse(self) -> bool {
        self.audio.hear_source_audio() && self.audio.generate_audio() && self.source_has_audio
    }
}

struct ActorBinding<'a> {
    role: &'a BoundRole,
    action: &'a str,
    /// Token used in prompt text (`<Subject 1>` for direct H3, `<Character1>`/`<Face:Character2>` for timeline spans).
    token: String,
    face_pic: Option<String>,
    body_pic: Option<String>,
    reanchor_phrase: String,
}

pub(crate) fn trim_sentence(text: &str) -> String {
    collapse_ws(text)
        .trim_end_matches(['.', ';', ',', ' '])
        .to_owned()
}

pub(crate) fn with_definite_article(cue: &str) -> String {
    let clean = trim_sentence(cue);
    let lower = clean.to_ascii_lowercase();
    let has_det = [
        "the ", "a ", "an ", "this ", "that ", "my ", "her ", "his ", "their ",
    ]
    .iter()
    .any(|prefix| lower.starts_with(prefix));
    if has_det {
        clean
    } else {
        format!("the {clean}")
    }
}

fn format_fps(fps: Rate) -> String {
    if fps.den == 1 {
        fps.num.to_string()
    } else {
        let exact = f64::from(fps.num) / f64::from(fps.den);
        if (exact - exact.round()).abs() < 1e-6 {
            format!("{}", exact.round() as u32)
        } else {
            format!("{exact:.2}")
        }
    }
}

fn ensure_period(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.ends_with(['.', '!', '?']) {
        trimmed.to_owned()
    } else {
        format!("{trimmed}.")
    }
}

fn compact_reanchor_description(raw: &str) -> String {
    let clean = collapse_ws(raw);
    let clauses: Vec<String> = clean
        .split('.')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            let stripped = s
                .strip_prefix("She wears ")
                .or_else(|| s.strip_prefix("He wears "))
                .or_else(|| s.strip_prefix("They wear "))
                .or_else(|| s.strip_prefix("Wears "))
                .map(|rest| format!("wearing {rest}"))
                .or_else(|| {
                    s.strip_prefix("She has ")
                        .or_else(|| s.strip_prefix("He has "))
                        .or_else(|| s.strip_prefix("They have "))
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| s.to_owned());
            let mut chars = stripped.chars();
            match chars.next() {
                Some(first) if first.is_ascii_uppercase() => {
                    format!("{}{}", first.to_ascii_lowercase(), chars.as_str())
                }
                _ => stripped,
            }
        })
        .collect();
    let joined = clauses.join(", ");
    if joined.len() <= 240 {
        joined
    } else {
        let mut cutoff = 240;
        while cutoff > 0 && !joined.is_char_boundary(cutoff) {
            cutoff -= 1;
        }
        joined[..cutoff]
            .rsplit_once(' ')
            .map_or(&joined[..cutoff], |(head, _)| head)
            .trim_end_matches([',', ';', ' '])
            .to_owned()
    }
}

fn replace_token_ci(haystack: &str, needle: &str, replacement: &str) -> (String, bool) {
    if needle.is_empty() {
        return (haystack.to_owned(), false);
    }
    let lower_hay = haystack.to_ascii_lowercase();
    let lower_needle = needle.to_ascii_lowercase();
    let mut out = String::with_capacity(haystack.len());
    let mut cursor = 0usize;
    let mut matched = false;
    while let Some(rel) = lower_hay[cursor..].find(&lower_needle) {
        let pos = cursor + rel;
        out.push_str(&haystack[cursor..pos]);
        out.push_str(replacement);
        cursor = pos + needle.len();
        matched = true;
    }
    out.push_str(&haystack[cursor..]);
    (out, matched)
}

fn replace_first_token_ci(
    haystack: &str,
    needle: &str,
    token: &str,
    reanchor_phrase: &str,
) -> (String, bool) {
    if needle.is_empty() {
        return (haystack.to_owned(), false);
    }
    let lower_hay = haystack.to_ascii_lowercase();
    let lower_needle = needle.to_ascii_lowercase();
    let mut out = String::with_capacity(haystack.len());
    let mut cursor = 0usize;
    let mut anchored = false;
    while let Some(rel) = lower_hay[cursor..].find(&lower_needle) {
        let pos = cursor + rel;
        let after = pos + needle.len();
        out.push_str(&haystack[cursor..pos]);
        let rest = &haystack[after..];
        let possessive_next = rest.starts_with(['\'', '\u{2019}']);
        if !anchored && !possessive_next {
            let trimmed_rest = rest.trim_start();
            let ends_clause = trimmed_rest.is_empty()
                || trimmed_rest.starts_with([',', '.', ';', ':', '!', '?', ')']);
            if ends_clause {
                out.push_str(&format!("{token}, {reanchor_phrase}"));
            } else {
                out.push_str(&format!("{token}, {reanchor_phrase},"));
            }
            anchored = true;
        } else {
            out.push_str(token);
        }
        cursor = after;
    }
    out.push_str(&haystack[cursor..]);
    (out, anchored)
}

fn join_english_list(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [a] => a.clone(),
        [a, b] => format!("{a} and {b}"),
        [init @ .., last] => format!("{}, and {last}", init.join(", ")),
    }
}

/// Only standalone Akatz video-reference calls attach `<Video 1>` / `<Audio 1>` media slots.
/// Both `--mode edit` (`_/minimax-h3/edit`) and ALL `video_timeline` spans (`--video-span`,
/// which always executes `_/minimax-h3/edit` with `plate`) refer to the guide plate and its
/// soundtrack in plain prose with zero dangling `<Edit:Video>`, `<Video 1>`, or `<Audio 1>` tags.
fn uses_reference_video_media(mode: VideoMode, target: PromptTarget) -> bool {
    matches!((mode, target), (VideoMode::Reference, PromptTarget::DirectH3))
}

fn source_video_label(mode: VideoMode, target: PromptTarget) -> &'static str {
    if uses_reference_video_media(mode, target) {
        "<Video 1>"
    } else {
        "the guide plate"
    }
}

fn source_video_definition_prefix(mode: VideoMode, target: PromptTarget) -> &'static str {
    if uses_reference_video_media(mode, target) {
        "<Video 1> is the source video for the target video edit"
    } else {
        "The guide plate is the aligned source video for the target video edit"
    }
}

fn source_video_retention_label(mode: VideoMode, target: PromptTarget) -> &'static str {
    if uses_reference_video_media(mode, target) {
        "<Video 1>"
    } else {
        "The guide plate"
    }
}

fn build_actor_bindings<'a>(
    visible: &'a [(&'a BoundRole, String)],
    target: PromptTarget,
    options: H3PromptOptions,
) -> Vec<ActorBinding<'a>> {
    let source_ref = source_video_label(options.mode, target);
    let mut next_pic = 1usize;
    let mut out = Vec::with_capacity(visible.len());

    for (idx, (role, action)) in visible.iter().enumerate() {
        let subj_num = idx + 1;
        let token = match target {
            PromptTarget::DirectH3 => format!("<Subject {subj_num}>"),
            PromptTarget::TimelineSpan => role.slot.tag.clone(),
        };
        let (face_pic, body_pic) = match target {
            PromptTarget::DirectH3 => match (role.slot.scope, options.ref_layout) {
                (Scope::FaceOnly, _) => {
                    let face = format!("<Picture {next_pic}>");
                    next_pic += 1;
                    (Some(face), None)
                }
                (Scope::Full, RefLayout::Portrait) => {
                    let pic = format!("<Picture {next_pic}>");
                    next_pic += 1;
                    (Some(pic), None)
                }
                (Scope::Full, RefLayout::Sheets) => {
                    let face = format!("<Picture {next_pic}>");
                    let body = format!("<Picture {}>", next_pic + 1);
                    next_pic += 2;
                    (Some(face), Some(body))
                }
            },
            PromptTarget::TimelineSpan => (None, None),
        };

        let reanchor_phrase = match role.slot.scope {
            Scope::Full => {
                if let Some(desc) = role.description.as_deref().filter(|s| !s.trim().is_empty()) {
                    compact_reanchor_description(desc)
                } else {
                    match (&face_pic, &body_pic) {
                        (Some(f), Some(b)) => {
                            format!(
                                "maintaining the facial identity of {f} and the build, hair, and outfit of {b}"
                            )
                        }
                        (Some(p), None) => {
                            format!("maintaining the face, hair, skin, and outfit of {p}")
                        }
                        _ => format!(
                            "maintaining the face, hair, skin, and approved wardrobe of {token}"
                        ),
                    }
                }
            }
            Scope::FaceOnly => {
                let mut phrase = match &face_pic {
                    Some(f) => format!(
                        "with only the facial identity of {f}, preserving the original performer's hair, body, and outfit from {source_ref}"
                    ),
                    None => format!(
                        "with only the facial identity of {token}, preserving the original performer's hair, body, and clothing from {source_ref}"
                    ),
                };
                if let Some(exc) = role
                    .exceptions
                    .as_deref()
                    .map(trim_sentence)
                    .filter(|s| !s.is_empty())
                {
                    phrase.push_str(&format!("; {exc}"));
                }
                phrase
            }
        };

        out.push(ActorBinding {
            role,
            action: action.as_str(),
            token,
            face_pic,
            body_pic,
            reanchor_phrase,
        });
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn compose_six_section(
    visible: &[(&BoundRole, String)],
    bystanders: &[BystanderObservation],
    beats: &[BeatObservation],
    scene: Option<&SceneDetails>,
    global_edit: Option<&str>,
    shot_duration_s: f64,
    fps: Rate,
    target: PromptTarget,
    options: H3PromptOptions,
) -> String {
    let actors = build_actor_bindings(visible, target, options);
    let uses_ref_media = uses_reference_video_media(options.mode, target);
    let source_label = source_video_label(options.mode, target);
    let source_def_prefix = source_video_definition_prefix(options.mode, target);
    let source_ret_label = source_video_retention_label(options.mode, target);
    let fps_str = format_fps(fps);
    let dur_s = shot_duration_s.max(0.0);
    let global_clean = global_edit.map(trim_sentence).filter(|s| !s.is_empty());

    let setting_subj_num = actors.len() + bystanders.len() + 1;
    let setting_label = format!("<Subject {setting_subj_num}>");

    // ------------------------------------------------------------------------
    // 1. subject_definitions:
    // ------------------------------------------------------------------------
    let mut subject_defs = Vec::new();
    for actor in &actors {
        let cue = with_definite_article(
            actor
                .role
                .source_cue
                .as_deref()
                .unwrap_or("target performer"),
        );
        let exc_clause = actor
            .role
            .exceptions
            .as_deref()
            .map(trim_sentence)
            .filter(|s| !s.is_empty())
            .map(|e| format!(" Exception: {e}."))
            .unwrap_or_default();

        match actor.role.slot.scope {
            Scope::Full => {
                let mut line = match (&actor.face_pic, &actor.body_pic) {
                    (Some(face), Some(body)) => {
                        let desc = actor
                            .role
                            .description
                            .as_deref()
                            .map(ensure_period)
                            .unwrap_or_default();
                        let desc_part = if desc.is_empty() {
                            String::new()
                        } else {
                            format!(" {desc}")
                        };
                        format!(
                            "{} is one person using the facial features from {face} and the build, hair, and outfit from {body}; never show a sheet layout.{desc_part} None of the source person's clothes, headwear, glasses, jewellery, or accessories remain. {} replaces {cue} in {source_label} in every frame, from the very first frame.{exc_clause}",
                            actor.token, actor.token
                        )
                    }
                    (Some(pic), None) => {
                        let desc = actor
                            .role
                            .description
                            .as_deref()
                            .map(ensure_period)
                            .unwrap_or_default();
                        let desc_part = if desc.is_empty() {
                            String::new()
                        } else {
                            format!(" {desc}")
                        };
                        format!(
                            "{} is the person from {pic}.{desc_part} They wear the outfit from {pic}; none of the source person's clothes, headwear, glasses, jewellery, or accessories remain. {} replaces {cue} in {source_label} in every frame, from the very first frame.{exc_clause}",
                            actor.token, actor.token
                        )
                    }
                    _ => {
                        let desc = actor
                            .role
                            .description
                            .as_deref()
                            .map(ensure_period)
                            .unwrap_or_default();
                        let desc_part = if desc.is_empty() {
                            String::new()
                        } else {
                            format!(" {desc}")
                        };
                        format!(
                            "{} is one person (full character replacement).{desc_part} Apply {}'s face, hair, body, and approved wardrobe while matching the source performance and timing; none of the source person's clothes, headwear, glasses, jewellery, or accessories remain. {} replaces {cue} in {source_label} in every frame, from the very first frame.{exc_clause}",
                            actor.token, actor.token, actor.token
                        )
                    }
                };
                if !actor.action.trim().is_empty() && beats.is_empty() {
                    line.push_str(&format!(" Observed motion: {}.", trim_sentence(actor.action)));
                }
                subject_defs.push(line);
            }
            Scope::FaceOnly => {
                let line = match &actor.face_pic {
                    Some(face) => format!(
                        "{} is one person using {face} for facial identity only (face-only replacement); never show a sheet layout. {} replaces only the face of {cue} in {source_label} in every frame while preserving the original performer's hair, body, clothing, headwear, accessories, expression, and performance from {source_label}.{exc_clause}",
                        actor.token, actor.token
                    ),
                    None => format!(
                        "{} is one person (face-only replacement). {} replaces only the face of {cue} in {source_label} in every frame while preserving the original performer's hair, body, clothing, headwear, accessories, expression, and performance from {source_label}.{exc_clause}",
                        actor.token, actor.token
                    ),
                };
                subject_defs.push(line);
            }
        }
    }

    for bystander in bystanders {
        let cue = with_definite_article(&bystander.visual_cue);
        let line = if bystander.shot_first_seen_s > LATE_BYSTANDER_THRESHOLD_S {
            format!(
                "{} is {cue} in {source_label}, who enters at {}, is not replaced, and keeps their exact original face, hair, and outfit.",
                bystander.subject_label, bystander.shot_first_seen_timestamp
            )
        } else {
            format!(
                "{} is {cue} in {source_label}, who is not replaced and keeps their exact original face, hair, and outfit.",
                bystander.subject_label
            )
        };
        subject_defs.push(line);
    }

    let setting_desc = scene
        .map(|s| trim_sentence(&s.setting))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "the original environment and background".to_owned());
    subject_defs.push(format!(
        "{setting_label} is the setting of {source_label}: {}.",
        ensure_period(&setting_desc).trim_end_matches('.')
    ));
    let include_audio_reuse = options.include_generated_audio_reuse();
    let motion_clauses = if include_audio_reuse {
        "exact camera framing, camera movement, cuts, timing, body movement, gestures, gaze, expressions, lip movement and choreography"
    } else {
        "exact camera framing, camera movement, cuts, timing, body movement, gestures, gaze, expressions, and choreography"
    };
    subject_defs.push(format!(
        "{source_def_prefix}, a {dur_s:.2}-second section at {fps_str} fps. It provides the {motion_clauses}."
    ));
    if include_audio_reuse {
        if uses_ref_media {
            subject_defs.push(
                "<Audio 1> is the synchronized soundtrack of <Video 1> and is reused unchanged."
                    .to_owned(),
            );
        } else {
            subject_defs.push(
                "The synchronized soundtrack of the guide plate is reused unchanged.".to_owned(),
            );
        }
    }

    // ------------------------------------------------------------------------
    // 2. summary:
    // ------------------------------------------------------------------------
    let task_list = if uses_ref_media && include_audio_reuse {
        "video editing + reference generation + audio reuse"
    } else {
        "video editing + reference generation"
    };
    let mut summary_sentences = vec![format!(
        "[{task_list}] The target video is an edited version of {source_label}."
    )];
    for actor in &actors {
        let cue = with_definite_article(
            actor
                .role
                .source_cue
                .as_deref()
                .unwrap_or("target performer"),
        );
        let exc = actor
            .role
            .exceptions
            .as_deref()
            .map(trim_sentence)
            .filter(|s| !s.is_empty())
            .map(|e| format!(" ({e})"))
            .unwrap_or_default();
        match actor.role.slot.scope {
            Scope::Full => summary_sentences.push(format!(
                "{} replaces {cue} with full character replacement (face, hair, skin, body, and approved wardrobe){exc}.",
                actor.token
            )),
            Scope::FaceOnly => summary_sentences.push(format!(
                "{} replaces only the face of {cue} (face-only replacement), preserving the original hair, body, and clothing from {source_label}{exc}.",
                actor.token
            )),
        }
    }
    if let Some(ge) = &global_clean {
        summary_sentences.push(format!("Global edit applied across the shot: {ge}."));
    }
    if include_audio_reuse {
        let audio_summary_ref = if uses_ref_media {
            "the <Audio 1> soundtrack"
        } else {
            "the guide plate's soundtrack"
        };
        if global_clean.is_some() {
            summary_sentences.push(format!(
                "The camera framing, camera movement, cuts, timing, performance, gestures, unaltered people, and {audio_summary_ref} are preserved unless explicitly altered by the global edit."
            ));
        } else {
            summary_sentences.push(format!(
                "The camera framing, camera movement, cuts, timing, performance, gestures, setting, lighting, color grade, all other people, and {audio_summary_ref} are preserved exactly."
            ));
        }
    } else if global_clean.is_some() {
        summary_sentences.push(
            "The camera framing, camera movement, cuts, timing, performance, gestures, and unaltered people are preserved unless explicitly altered by the global edit."
                .to_owned(),
        );
    } else {
        summary_sentences.push(
            "The camera framing, camera movement, cuts, timing, performance, gestures, setting, lighting, color grade, and all other people are preserved exactly."
                .to_owned(),
        );
    }
    let summary_text = summary_sentences.join(" ");

    // ------------------------------------------------------------------------
    // 3. retention_analysis:
    // ------------------------------------------------------------------------
    let mut retention_lines = Vec::new();
    for actor in &actors {
        let cue = with_definite_article(
            actor
                .role
                .source_cue
                .as_deref()
                .unwrap_or("target performer"),
        );
        let exc = actor
            .role
            .exceptions
            .as_deref()
            .map(trim_sentence)
            .filter(|s| !s.is_empty())
            .map(|e| format!(" Exception: {e}."))
            .unwrap_or_default();
        match actor.role.slot.scope {
            Scope::Full => {
                let media_ref = match (&actor.face_pic, &actor.body_pic) {
                    (Some(f), Some(b)) => format!("from {f} and {b}"),
                    (Some(p), None) => format!("from {p}"),
                    _ => format!("of {}", actor.token),
                };
                let face_ref = actor.face_pic.as_deref().unwrap_or(actor.token.as_str());
                retention_lines.push(format!(
                    "{} (appears in [Shot 1]): attribute_transfer - the identity and outfit {media_ref} replaces {cue} in {source_label} in every frame, from the very first frame; never show the face, hair, headwear, or clothes of the source person.{exc}",
                    actor.token
                ));
                retention_lines.push(format!(
                    "Face of {}: attribute_transfer - the face of {face_ref} replaces the face of {cue} in every frame.",
                    actor.token
                ));
                retention_lines.push(format!(
                    "Hair of {}: attribute_transfer - the hair {media_ref} replaces the hair of {cue} in every frame.",
                    actor.token
                ));
                retention_lines.push(format!(
                    "Skin of {} (face, neck, and hands in [Shot 1]): attribute_transfer - maintain consistent natural skin tone matching {face_ref} in every frame.",
                    actor.token
                ));
            }
            Scope::FaceOnly => {
                let face_ref = actor.face_pic.as_deref().unwrap_or(actor.token.as_str());
                retention_lines.push(format!(
                    "{} (appears in [Shot 1]): attribute_transfer - face-only replacement: transfer only the facial identity of {face_ref} onto {cue} in {source_label} in every frame.{exc}",
                    actor.token
                ));
                retention_lines.push(format!(
                    "Hair and clothing of {}: fully_preserved - keep the original performer's hair, body, clothing, and accessories from {source_label} unchanged.",
                    actor.token
                ));
            }
        }
    }

    for bystander in bystanders {
        if bystander.shot_first_seen_s > LATE_BYSTANDER_THRESHOLD_S {
            retention_lines.push(format!(
                "{} (enters at {} in [Shot 1]): fully_preserved - not present before {}; once visible, kept exactly as in {source_label}.",
                bystander.subject_label,
                bystander.shot_first_seen_timestamp,
                bystander.shot_first_seen_timestamp
            ));
        } else {
            retention_lines.push(format!(
                "{} (appears in [Shot 1]): fully_preserved - exactly as in {source_label}.",
                bystander.subject_label
            ));
        }
    }

    if let Some(ge) = &global_clean {
        retention_lines.push(format!(
            "{setting_label} (appears in [Shot 1]): partially_preserved - retain geometry and layout from {source_label} while applying the requested global edit ({ge})."
        ));
    } else {
        retention_lines.push(format!(
            "{setting_label} (appears in [Shot 1]): fully_preserved - retained exactly, from the same camera angles."
        ));
    }

    let video_excl = if actors.is_empty() {
        "apply only the requested global edit."
    } else if actors.iter().all(|a| a.role.slot.scope == Scope::FaceOnly) {
        "do not preserve the replaced people's faces while keeping their original hair and clothes."
    } else if actors.iter().all(|a| a.role.slot.scope == Scope::Full) {
        "do not preserve the replaced people's faces, hair, headwear, or clothes."
    } else {
        "do not preserve replaced faces, and replace hair and clothes only for full-replacement subjects."
    };
    let perf_preserve = if include_audio_reuse {
        "preserve every camera move, cut, pose, gesture, gaze, expression, lip movement and timing"
    } else {
        "preserve every camera move, cut, pose, gesture, gaze, expression, and timing"
    };
    retention_lines.push(format!(
        "{source_ret_label} (camera, cuts, timing and performance): partially_preserved - {perf_preserve}; {video_excl}"
    ));
    if include_audio_reuse {
        if uses_ref_media {
            retention_lines.push(
                "<Audio 1>: fully_copy - <Audio 1> is reused 1:1 as the target video's complete final audio track."
                    .to_owned(),
            );
        } else {
            retention_lines.push(
                "Soundtrack of the guide plate: fully_copy - the guide plate's synchronized soundtrack is preserved unchanged."
                    .to_owned(),
            );
        }
    }

    // ------------------------------------------------------------------------
    // 4. detailed_description:
    // ------------------------------------------------------------------------
    let mut opener = scene
        .map(SceneDetails::style_opener)
        .unwrap_or_else(|| {
            "Photorealistic, preserving the exact camera, lighting, and color grade of the source video."
                .to_owned()
        });
    if let Some(ge) = &global_clean {
        opener.push_str(&format!(" Global edit: {ge}."));
    }

    let mut shot_parts = Vec::new();
    let framing_lead = scene
        .map(|s| {
            let mut bits = Vec::new();
            let fr = trim_sentence(&s.framing);
            if !fr.is_empty() {
                bits.push(fr);
            }
            let cam = trim_sentence(&s.camera);
            if !cam.is_empty() {
                bits.push(cam);
            }
            bits.join(", ")
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "The shot".to_owned());

    let late_bystanders: Vec<&BystanderObservation> = bystanders
        .iter()
        .filter(|b| b.shot_first_seen_s > LATE_BYSTANDER_THRESHOLD_S)
        .collect();
    if !late_bystanders.is_empty() {
        let first_ts = late_bystanders[0].shot_first_seen_timestamp.as_str();
        let all_same_ts = late_bystanders
            .iter()
            .all(|b| b.shot_first_seen_timestamp == first_ts);
        let verb = if late_bystanders.len() == 1 {
            "is"
        } else {
            "are"
        };
        if all_same_ts {
            let names: Vec<String> = late_bystanders
                .iter()
                .map(|b| b.subject_label.clone())
                .collect();
            shot_parts.push(format!(
                "[Shot 1] {framing_lead} in {setting_label}. At 00:00.000, {} {verb} not yet in frame (entering at {first_ts}).",
                join_english_list(&names)
            ));
        } else {
            let entries: Vec<String> = late_bystanders
                .iter()
                .map(|b| {
                    format!(
                        "{} (entering at {})",
                        b.subject_label, b.shot_first_seen_timestamp
                    )
                })
                .collect();
            shot_parts.push(format!(
                "[Shot 1] {framing_lead} in {setting_label}. At 00:00.000, {} {verb} not yet in frame.",
                join_english_list(&entries)
            ));
        }
    } else {
        shot_parts.push(format!("[Shot 1] {framing_lead} in {setting_label}."));
    }

    let mut last_reanchor_s: Vec<Option<f64>> = vec![None; actors.len()];
    if !beats.is_empty() {
        for (b_idx, beat) in beats.iter().enumerate() {
            let is_first = b_idx == 0;
            let is_last = b_idx + 1 == beats.len();
            let mut desc = trim_sentence(&beat.description);

            // Substitute untouched bystander labels AND deduplicated aliases (`[bystander_1]` -> `<Subject 2>`).
            for bystander in bystanders {
                for tok_label in std::iter::once(bystander.label.as_str())
                    .chain(bystander.aliases.iter().map(String::as_str))
                {
                    let bracketed = format!("[{tok_label}]");
                    let (next, _) = replace_token_ci(&desc, &bracketed, &bystander.subject_label);
                    desc = next;
                }
            }

            // Substitute replaced character slots (`[slot_1]` -> `<Subject 1>` or `<Character1>`)
            // and inject deterministic periodic identity/wardrobe re-anchoring!
            let mut unmentioned_anchors = Vec::new();
            for (a_idx, actor) in actors.iter().enumerate() {
                let need_anchor = is_first
                    || last_reanchor_s[a_idx]
                        .is_none_or(|prev| beat.shot_time_s - prev >= REANCHOR_INTERVAL_S)
                    || (is_last
                        && dur_s >= 5.0
                        && last_reanchor_s[a_idx]
                            .is_none_or(|prev| beat.shot_time_s - prev >= 1.5));

                let bracketed = format!("[{}]", actor.role.slot.id);
                let (next, anchored) = if need_anchor {
                    replace_first_token_ci(
                        &desc,
                        &bracketed,
                        &actor.token,
                        &actor.reanchor_phrase,
                    )
                } else {
                    let (replaced, _) = replace_token_ci(&desc, &bracketed, &actor.token);
                    (replaced, false)
                };
                desc = next;
                if anchored {
                    last_reanchor_s[a_idx] = Some(beat.shot_time_s);
                } else if need_anchor && (is_first || (is_last && dur_s >= 5.0)) {
                    unmentioned_anchors
                        .push(format!("{} ({})", actor.token, actor.reanchor_phrase));
                    last_reanchor_s[a_idx] = Some(beat.shot_time_s);
                }
            }

            if !unmentioned_anchors.is_empty() {
                if desc.is_empty() {
                    desc = format!(
                        "{} remains clearly visible",
                        join_english_list(&unmentioned_anchors)
                    );
                } else {
                    desc.push_str(&format!(
                        ", with {} clearly visible",
                        join_english_list(&unmentioned_anchors)
                    ));
                }
            }

            // Strip any redundant leading "At MM:SS.mmm," from VLM text before prepending our canonical timestamp.
            let cleaned_desc = strip_leading_timestamp(&desc);
            if !cleaned_desc.is_empty() {
                shot_parts.push(format!(
                    "At {}, {}",
                    beat.shot_timestamp,
                    ensure_period(cleaned_desc)
                ));
            }
        }
    } else {
        // Graceful fallback when no beats were supplied.
        let mut fallback = Vec::new();
        for actor in &actors {
            let act = trim_sentence(actor.action);
            if act.is_empty() {
                fallback.push(format!(
                    "{} ({}) follows the exact motion and timing from {source_label}.",
                    actor.token, actor.reanchor_phrase
                ));
            } else {
                fallback.push(format!(
                    "{} ({}) {act}.",
                    actor.token, actor.reanchor_phrase
                ));
            }
        }
        for bystander in bystanders {
            let act = trim_sentence(&bystander.action);
            if !act.is_empty() {
                if bystander.shot_first_seen_s > LATE_BYSTANDER_THRESHOLD_S {
                    fallback.push(format!(
                        "At {}, {} {act}.",
                        bystander.shot_first_seen_timestamp, bystander.subject_label
                    ));
                } else {
                    fallback.push(format!("{} {act}.", bystander.subject_label));
                }
            }
        }
        if fallback.is_empty() {
            let end_ts = format_timestamp_mmss_mmm(dur_s);
            fallback.push(format!(
                "From 00:00.000 to {end_ts}, the camera and subjects follow {source_label} identically."
            ));
        }
        shot_parts.extend(fallback);
    }

    let detailed = format!("{opener}\n{}", shot_parts.join(" "));

    // ------------------------------------------------------------------------
    // 5. overall_soundscape: & 6. non_diegetic_music:
    // ------------------------------------------------------------------------
    let soundscape = if !options.audio.generate_audio() {
        "N/A"
    } else if include_audio_reuse {
        if uses_ref_media {
            "The soundtrack <Audio 1> is copied in full."
        } else {
            "Preserve the original synchronized soundtrack from the guide plate."
        }
    } else {
        "Natural synchronized ambient and diegetic sound matching the visual scene and actions."
    };
    format!(
        "subject_definitions:\n{}\n\nsummary:\n{summary_text}\n\nretention_analysis:\n{}\n\ndetailed_description:\n{detailed}\n\noverall_soundscape:\n{soundscape}\n\nnon_diegetic_music:\nN/A",
        subject_defs.join("\n"),
        retention_lines.join("\n"),
    )
}

fn strip_leading_timestamp(text: &str) -> &str {
    let trimmed = text.trim();
    let Some(rest) = trimmed
        .strip_prefix("At ")
        .or_else(|| trimmed.strip_prefix("at "))
    else {
        return trimmed;
    };
    let bytes = rest.as_bytes();
    // Match `MM:SS.mmm` (9 bytes) optionally followed by `,` or `:` and whitespace.
    if bytes.len() >= 9
        && bytes[0].is_ascii_digit()
        && bytes[1].is_ascii_digit()
        && bytes[2] == b':'
        && bytes[3].is_ascii_digit()
        && bytes[4].is_ascii_digit()
        && bytes[5] == b'.'
        && bytes[6].is_ascii_digit()
        && bytes[7].is_ascii_digit()
        && bytes[8].is_ascii_digit()
    {
        rest[9..].trim_start_matches([',', ':', '-', ' '])
    } else {
        trimmed
    }
}

/// Build the standalone canonical MiniMax-H3 6-section prompt (`<Subject 1>` + `<Picture N>`,
/// using plain-prose guide plate for `--mode edit` or `<Video 1>` + `<Audio 1>` for `--mode reference`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn compose_direct_h3_prompt(
    visible: &[(&BoundRole, String)],
    bystanders: &[BystanderObservation],
    beats: &[BeatObservation],
    scene: Option<&SceneDetails>,
    global_edit: Option<&str>,
    shot_duration_s: f64,
    fps: Rate,
    options: H3PromptOptions,
) -> String {
    compose_six_section(
        visible,
        bystanders,
        beats,
        scene,
        global_edit,
        shot_duration_s,
        fps,
        PromptTarget::DirectH3,
        options,
    )
}

/// Build the Cozy `video_timeline` span 6-section prompt using verified `<Character>` /
/// `<Face:Character>` tags and plain-prose guide plate (never `<Edit:...>`, `<Video 1>`, or
/// `<Audio 1>`) so Calcifer binds Character sheets cleanly and executes `--video-span` on
/// `_/minimax-h3/edit` with `no_enhance = true`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compose_timeline_h3_prompt(
    visible: &[(&BoundRole, String)],
    bystanders: &[BystanderObservation],
    beats: &[BeatObservation],
    scene: Option<&SceneDetails>,
    global_edit: Option<&str>,
    shot_duration_s: f64,
    fps: Rate,
    options: H3PromptOptions,
) -> String {
    compose_six_section(
        visible,
        bystanders,
        beats,
        scene,
        global_edit,
        shot_duration_s,
        fps,
        PromptTarget::TimelineSpan,
        options,
    )
}
