//! Declarative per-tool & per-checkpoint Prompt Profiles and Universal Live Prompt Rewriter
//! (`#4406` Phase 1) plus shared asset auto-captioning prompts (`#4408` Phase 3).
use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::project::graph;

/// How aggressively the Live Rewriter transforms the user's draft prompt.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RewriteMode {
    /// Automatically chooses edit-preservation vs full generation expansion based on `<edit:...>`.
    #[default]
    Auto,
    /// Expands a brief draft into a richly detailed production prompt.
    Expand,
    /// Refines clarity, composition, lighting, and specificity while keeping similar length.
    Polish,
    /// Tightens into a concise, high-impact prompt while preserving all visual essentials.
    Shorten,
}

/// Metadata for a `<name>` or `<edit:name>` mention resolved from the project.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub(crate) struct RewriteMention {
    /// Canonical key spelled as the box spells it (e.g. `"hero"`, `"hero.2"`, `"walk:48-120"`).
    pub(crate) key: String,
    /// `"edit"` when written as `<edit:name>`, otherwise `"reference"`.
    pub(crate) role: String,
    /// Media kind (`"image"`, `"video"`, `"audio"`, `"text"`, or `"unknown"`).
    pub(crate) kind: String,
    /// Optional asset semantic role (`"character"`, `"prop"`, `"environment"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) asset_type: Option<String>,
    /// Cached visual description of the asset (from VLM auto-captioning or manual edit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) description: Option<String>,
}

/// Input to the declarative prompt rewriter.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub(crate) struct RewriteRequest {
    /// Tool target (e.g. `"minimax-h3/generate"`, `"qwen-image-2/image"`, `"sdxl/image"`).
    pub(crate) tool: String,
    /// Optional checkpoint or model name (e.g. `"pony-diffusion-v6-xl"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) model: Option<String>,
    /// Optional model / checkpoint discovery tags (e.g. `["dialect-pony"]`).
    #[serde(default)]
    pub(crate) model_tags: Vec<String>,
    /// Target prompt field (e.g. `"instructions"`, `"summary"`, `"beats.0.description"`).
    #[serde(default)]
    pub(crate) field: String,
    /// User's raw draft prompt.
    pub(crate) prompt: String,
    /// Mentions resolved from `prompt` (with cached descriptions & roles).
    #[serde(default)]
    pub(crate) mentions: Vec<RewriteMention>,
    /// Desired rewrite mode.
    #[serde(default)]
    pub(crate) mode: RewriteMode,
    /// Optional framing aspect ratio hint (e.g. `"16:9"`, `"3:4"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) aspect_ratio: Option<String>,
}

/// A declarative tool/checkpoint prompt engineering profile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PromptProfile {
    /// Stable profile identifier returned to callers in the `done` SSE event.
    pub(crate) id: &'static str,
    /// Human-readable label shown in UI badges.
    pub(crate) label: &'static str,
    /// Whether this profile is tailored for in-place editing (`<edit:name>`).
    pub(crate) edit_mode: bool,
    /// Expert system-prompt rules distilled from each model's official prompting guide.
    pub(crate) rules: &'static str,
    /// Recommended sampling temperature for this profile.
    pub(crate) temperature: f32,
    /// Recommended maximum output tokens for this profile.
    pub(crate) max_tokens: u32,
}

const PROFILE_MINIMAX_H3: PromptProfile = PromptProfile {
    id: "minimax-h3",
    label: "MiniMax-H3 Video",
    edit_mode: false,
    rules: "\
You are an expert video prompt writer for MiniMax-H3 following the official VIDEO_PROMPT_WRITING_GUIDE.
Write vivid, physically grounded cinema prose describing concrete subject actions, expressions, lighting, materials, environment, camera framing, camera movement (motion type + amplitude + speed, e.g. 'slow medium dolly in', 'gentle pan right'), pacing, and synchronized audio/soundscape cues.
Never invent vague cinematic filler ('masterpiece', '8k', 'award-winning'). Avoid markdown code fences or commentary.",
    temperature: 0.45,
    max_tokens: 1024,
};

const PROFILE_MINIMAX_H3_EDIT: PromptProfile = PromptProfile {
    id: "minimax-h3-edit",
    label: "MiniMax-H3 Video Edit",
    edit_mode: true,
    rules: "\
You are an expert video editing prompt writer for MiniMax-H3 following the official VIDEO_PROMPT_WRITING_GUIDE_ref_en.md.
Clearly specify what changes on the edited subject/plate and what remains preserved (camera framing, timing, untouched subjects, background continuity). Use explicit timestamped continuity cues (`At MM:SS.mmm, ...`) when describing sequential edits over a clip, with concrete camera motion type + amplitude + speed, lighting integration, and synchronized audio/soundscape cues.
Avoid markdown code fences or commentary.",
    temperature: 0.35,
    max_tokens: 1024,
};

const PROFILE_MINIMAX_H3_IMAGE: PromptProfile = PromptProfile {
    id: "minimax-h3-image",
    label: "MiniMax-H3 Image",
    edit_mode: false,
    rules: "\
You are an expert image prompt writer for MiniMax-H3-Image following the official t2i-en guide.
Expand the draft into rich, concrete photographic or artistic prose specifying subject appearance, pose, expression, wardrobe, environment, foreground/background composition, lighting direction and color temperature, materials, texture, lens/depth of field, and mood.
If reference `<name>` subjects are present, place them naturally into a brand-new composed scene without copying any studio backdrop. Never add filler buzzwords ('8k', 'trending on artstation'). Output only the prompt text.",
    temperature: 0.45,
    max_tokens: 768,
};

const PROFILE_MINIMAX_H3_IMAGE_EDIT: PromptProfile = PromptProfile {
    id: "minimax-h3-image-edit",
    label: "MiniMax-H3 Image Edit",
    edit_mode: true,
    rules: "\
You are an expert image editing prompt writer for MiniMax-H3-Image following the official edit-en guide.
Explicitly state the exact changes to make on the `<edit:...>` target image AND explicitly state what must remain fully preserved (untouched subjects, pose, framing, camera angle, background elements, lighting consistency unless changed). Describe materials, lighting integration, and shadows naturally so the edit blends seamlessly.
Output only the prompt text.",
    temperature: 0.35,
    max_tokens: 768,
};

const PROFILE_DIALECT_PONY: PromptProfile = PromptProfile {
    id: "dialect-pony",
    label: "SDXL (Pony v6)",
    edit_mode: false,
    rules: "\
You are an expert prompt writer for Pony Diffusion V6 XL checkpoints.
Format the prompt strictly in Pony v6 Booru tag syntax:
1. Always begin with the canonical quality tag prefix: `score_9, score_8_up, score_7_up, score_6_up, score_5_up, score_4_up` followed by an appropriate source tag (`source_anime`, `source_cartoon`, `source_furry`, or photographic style tags matching the draft's intent).
2. Follow with clean, concise, comma-separated Danbooru-style visual tags ordered by: subject count/identity, appearance & clothing, pose/action/expression, setting/background, lighting/atmosphere, framing/camera angle.
3. Keep all `<name>` and `<edit:name>` mention tokens verbatim inside the tag list. Do NOT write prose paragraphs or markdown.",
    temperature: 0.35,
    max_tokens: 512,
};

const PROFILE_DIALECT_ILLUSTRIOUS: PromptProfile = PromptProfile {
    id: "dialect-illustrious",
    label: "SDXL (Illustrious)",
    edit_mode: false,
    rules: "\
You are an expert prompt writer for Illustrious-XL checkpoints.
Format the prompt strictly in Illustrious Danbooru tag dialect:
1. Begin with clean quality tags: `masterpiece, best quality, newest, absurdres, highres`.
2. Follow with concise, comma-separated Danbooru tags ordered by: subject count & character traits, hair/eyes/outfit, pose/action/expression, environment/background, lighting/color palette, camera angle/composition.
3. Keep all `<name>` and `<edit:name>` mention tokens verbatim inside the tag list. Avoid verbose prose sentences or markdown.",
    temperature: 0.35,
    max_tokens: 512,
};

const PROFILE_DIALECT_NOOBAI: PromptProfile = PromptProfile {
    id: "dialect-noobai",
    label: "SDXL (NoobAI)",
    edit_mode: false,
    rules: "\
You are an expert prompt writer for NoobAI-XL (v-pred / eps) checkpoints.
Format the prompt strictly in NoobAI Danbooru tag dialect:
1. Begin with clean quality & era tags: `masterpiece, best quality, newest, absurdres, highres`.
2. Follow with structured, comma-separated Danbooru tags ordered by: subject count & identity, distinctive physical features & outfit, pose/expression/action, setting/background details, lighting/shading/atmosphere, framing/perspective.
3. Keep all `<name>` and `<edit:name>` mention tokens verbatim inside the tag list. Avoid verbose prose paragraphs or markdown.",
    temperature: 0.35,
    max_tokens: 512,
};

const PROFILE_SDXL: PromptProfile = PromptProfile {
    id: "sdxl",
    label: "SDXL",
    edit_mode: false,
    rules: "\
You are an expert prompt writer for photorealistic and artistic SDXL checkpoints.
Write a crisp, high-signal natural photography or fine-art prompt tuned to CLIP's token window: lead with the primary subject and action, followed by wardrobe/materials, environment, lighting direction and mood, camera lens/aperture/depth of field, and framing.
Avoid empty keyword spam ('8k', 'masterpiece', 'ultra detailed'). Output only the prompt text.",
    temperature: 0.4,
    max_tokens: 512,
};

const PROFILE_QWEN_IMAGE_2: PromptProfile = PromptProfile {
    id: "qwen-image-2",
    label: "Qwen-Image 2.1 (Reference)",
    edit_mode: false,
    rules: "\
You are an expert prompt writer for Qwen-Image 2.1 in Text-to-Image / Subject-Reference generation mode.
When `<name>` subject references are present, explicitly design a brand-new scene, pose, expression, camera angle, lighting setup, and full environment using `<name>` strictly as subject identity reference (never copying any white/gray studio cutout, pose, or backdrop from the reference image).
Describe concrete visual details, materials, spatial layout, lighting, color palette, and exact quoted text if typography is requested. Output only the prompt text.",
    temperature: 0.45,
    max_tokens: 768,
};

const PROFILE_QWEN_IMAGE_2_EDIT: PromptProfile = PromptProfile {
    id: "qwen-image-2-edit",
    label: "Qwen-Image 2.1 (Edit)",
    edit_mode: true,
    rules: "\
You are an expert image-editing prompt writer for Qwen-Image 2.1 in Edit mode.
Name the exact, targeted modifications to apply to `<edit:...>` (what is changed, added, removed, or relit) and explicitly instruct preserving all untouched regions, subject identity, framing, pose, and background details of `<edit:...>`.
Be concrete about lighting match, shadows, reflections, and material texture. Output only the prompt text.",
    temperature: 0.35,
    max_tokens: 768,
};

const PROFILE_IDEOGRAM_4_6: PromptProfile = PromptProfile {
    id: "ideogram-4-6",
    label: "Ideogram 4.6",
    edit_mode: false,
    rules: "\
You are an expert prompt writer for Ideogram 4.6, specializing in graphic design, typography, posters, illustrations, and photography.
Describe layout hierarchy, typography style (weight, serif/sans/script, material, color, exact placement), visual elements, color palette, lighting, and texture with precision.
CRITICAL: Keep EVERY exact quoted text literal (\"...\") verbatim without altering spelling, capitalization, or punctuation. Output only the prompt text.",
    temperature: 0.4,
    max_tokens: 768,
};

const PROFILE_MOSS_IMAGE: PromptProfile = PromptProfile {
    id: "moss-image",
    label: "MOSS-Image",
    edit_mode: false,
    rules: "\
You are an expert prompt writer for MOSS-Image.
Write detailed, concrete descriptive prose that explicitly names every subject and object (never use vague subjectless verbs like 'make it red' or 'change the outfit' — always name the concrete subject/element).
When text or signage is requested, specify exact quoted text along with clean placement, font style, and surface material cues. Output only the prompt text.",
    temperature: 0.4,
    max_tokens: 768,
};

const PROFILE_FIBO_2: PromptProfile = PromptProfile {
    id: "fibo-2",
    label: "Fibo-2",
    edit_mode: false,
    rules: "\
You are an expert prompt writer for Fibo-2.
Produce a structured, concrete visual specification covering: primary subject and action, clothing/materials, spatial composition and framing, environment/background details, lighting direction/quality/color temperature, camera lens and perspective, color palette, and style medium.
Keep prose direct, concrete, and free of filler buzzwords. Output only the prompt text.",
    temperature: 0.35,
    max_tokens: 768,
};

const PROFILE_HY_NOMAS: PromptProfile = PromptProfile {
    id: "hy-nomas",
    label: "Cinematic Video",
    edit_mode: false,
    rules: "\
You are an expert cinematic video prompt writer (Hy-Nomas / LTX-2.5 / Kandinsky-6).
Write concrete temporal motion prose detailing subject movement and choreography, camera trajectory (dolly, tracking, crane, handheld, pan, speed, framing), lighting evolution, material/atmospheric motion (wind, rain, reflections, particles), and synchronized ambient soundscape / audio cues.
Avoid empty buzzwords. Output only the prompt text.",
    temperature: 0.45,
    max_tokens: 896,
};

const PROFILE_FLUX_2: PromptProfile = PromptProfile {
    id: "flux-2",
    label: "Natural Visual",
    edit_mode: false,
    rules: "\
You are an expert visual prompt writer for modern diffusion and flow-matching image models (FLUX.2, FLUX.3-Klein, Krea-2, HiDream, HunyuanImage, Anima).
Write crisp, vivid, natural-language visual prose covering subject identity, pose and expression, clothing and surface textures, setting and spatial composition, lighting direction and atmosphere, and photographic or artistic style.
Never add empty buzzword filler ('8k', 'masterpiece', 'trending on artstation'). Output only the prompt text.",
    temperature: 0.45,
    max_tokens: 768,
};

/// Official 6-section MiniMax-H3 Ref2VA / Edit template appended whenever `<asset>` references are present
/// (`VIDEO_PROMPT_WRITING_GUIDE_ref_en.md`, owner decision 2026-12-13).
const MINIMAX_H3_REF_TEMPLATE: &str = "\
Because `<asset>` references are present, emit the official 6-section MiniMax-H3 Ref2VA template verbatim using these exact section headers:
1. `subject_definitions:` — map each `<asset>` token to its role and concise visual appearance (using provided descriptions/images).
2. `summary:` — one concise overview line prefixed with `[reference generation]` (or `[video editing]` when editing a plate/`<edit:...>`).
3. `retention_analysis:` — for each `<asset>`, state `<asset>: fully_preserved - ...`, `partially_preserved - ...`, or `attribute_transfer - ...` so MiniMax-H3 extracts subject identity into motion instead of freezing or copying the reference frame.
4. `detailed_description:` — beat-by-beat shots starting with `[Shot 1] ...`, `[Shot 2] At 00:05.000, ...` with concrete action, camera motion type + amplitude + speed, lighting, and pacing.
5. `overall_soundscape:` — grounded diegetic ambient & foley sound cues.
6. `non_diegetic_music:` — musical score/mood cues, or `N/A` if silent/diegetic only.";

/// Official MiniMax-H3 T2VA template used when no `<asset>` references are present.
const MINIMAX_H3_T2VA_TEMPLATE: &str = "\
Because no `<asset>` references are present (pure T2VA), emit the official MiniMax-H3 T2VA format:
- Shot-by-shot visual prose starting with `[Shot 1] ...` (and `[Shot 2] At 00:05.000, ...` if multi-shot) detailing concrete action, camera motion type + amplitude + speed, lighting, and pacing.
- `overall_soundscape:` — grounded diegetic ambient & foley sound cues.
- `non_diegetic_music:` — musical score/mood cues, or `N/A` if silent/diegetic only.";

/// Splits a Cozy tool target (`[org/]package[/function][@release]`) into lowercase `(package, function)`.
fn parse_tool_parts(tool: &str) -> (String, String) {
    let trimmed = tool.trim();
    let without_release = trimmed.split('@').next().unwrap_or(trimmed).trim();
    let segments: Vec<&str> = without_release
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();
    match segments.as_slice() {
        [] => (String::new(), String::new()),
        [pkg] => (pkg.to_ascii_lowercase(), String::new()),
        [first, second] => {
            if matches!(*first, "_" | "local" | "cozy" | "cozy-creator") {
                (second.to_ascii_lowercase(), String::new())
            } else {
                (first.to_ascii_lowercase(), second.to_ascii_lowercase())
            }
        }
        [.., pkg, func] => (pkg.to_ascii_lowercase(), func.to_ascii_lowercase()),
    }
}

fn normalize_tag(tag: &str) -> String {
    tag.trim().to_ascii_lowercase().replace([':', '_', ' '], "-")
}

fn has_explicit_dialect_tag(model_tags: &[String], needle: &str) -> bool {
    let exact = format!("dialect-{needle}");
    model_tags.iter().any(|tag| normalize_tag(tag) == exact)
}

fn has_general_dialect_tag(model_tags: &[String], needle: &str) -> bool {
    let suffix = format!("-{needle}");
    model_tags.iter().any(|tag| {
        let norm = normalize_tag(tag);
        norm == needle
            || norm.ends_with(&suffix)
            || (needle == "pony" && matches!(norm.as_str(), "pony-xl" | "ponyxl"))
            || (needle == "illustrious"
                && matches!(norm.as_str(), "illustriousxl" | "illustrious-xl"))
            || (needle == "noobai"
                && matches!(norm.as_str(), "noob-ai" | "noobai-xl" | "noob-ai-xl"))
    })
}

/// Matches `pony` or `ponyxl` on separator or CamelCase boundaries so slugs like
/// `purplesmartai/pony-diffusion-v6-xl`, `cyberdelia/cyberrealistic-pony`, and
/// `ponyDiffusionV6XL` match while unrelated words like `ponytail` do not.
fn contains_pony_token(raw: &str) -> bool {
    for segment in raw.split(|c: char| !c.is_ascii_alphanumeric()) {
        if segment.is_empty() {
            continue;
        }
        let lower = segment.to_ascii_lowercase();
        if lower == "pony" || lower == "ponyxl" {
            return true;
        }
        let bytes = segment.as_bytes();
        let mut idx = 0;
        while let Some(rel) = lower[idx..].find("pony") {
            let start = idx + rel;
            let end = start + 4;
            let boundary_before = start == 0
                || (bytes[start].is_ascii_uppercase() && bytes[start - 1].is_ascii_lowercase());
            let boundary_after =
                end == bytes.len() || bytes[end].is_ascii_uppercase() || bytes[end].is_ascii_digit();
            if boundary_before && boundary_after {
                return true;
            }
            idx = start + 1;
        }
    }
    false
}

fn slug_dialect_profile(model: &str) -> Option<&'static PromptProfile> {
    let trimmed = model.trim();
    let without_pin = trimmed.split('@').next().unwrap_or(trimmed);
    let (base, _) = ::api::model_ref::components(without_pin);
    let lower = base.to_ascii_lowercase().replace(['_', ' '], "-");

    if contains_pony_token(base) {
        Some(&PROFILE_DIALECT_PONY)
    } else if lower.contains("noobai") || lower.contains("noob-ai") {
        Some(&PROFILE_DIALECT_NOOBAI)
    } else if lower.contains("illustrious") || lower.contains("nova-anime-xl") {
        Some(&PROFILE_DIALECT_ILLUSTRIOUS)
    } else {
        None
    }
}

/// Resolves an SDXL checkpoint's prompt dialect using three tiers:
/// 1. Explicit `dialect-*` tags (highest precedence)
/// 2. General dialect discovery tags (`pony`, `illustrious`, `noobai`, etc.)
/// 3. Fallback slug heuristics when no dialect tags are present or cached
fn sdxl_dialect_profile(
    model: Option<&str>,
    model_tags: &[String],
) -> Option<&'static PromptProfile> {
    if has_explicit_dialect_tag(model_tags, "pony") {
        return Some(&PROFILE_DIALECT_PONY);
    }
    if has_explicit_dialect_tag(model_tags, "illustrious") {
        return Some(&PROFILE_DIALECT_ILLUSTRIOUS);
    }
    if has_explicit_dialect_tag(model_tags, "noobai") {
        return Some(&PROFILE_DIALECT_NOOBAI);
    }

    if has_general_dialect_tag(model_tags, "pony") {
        return Some(&PROFILE_DIALECT_PONY);
    }
    if has_general_dialect_tag(model_tags, "noobai") {
        return Some(&PROFILE_DIALECT_NOOBAI);
    }
    if has_general_dialect_tag(model_tags, "illustrious") {
        return Some(&PROFILE_DIALECT_ILLUSTRIOUS);
    }

    model.and_then(slug_dialect_profile)
}

/// Selects the declarative [`PromptProfile`] for `(tool, model, model_tags, has_edit)`.
pub(crate) fn profile_for(
    tool: &str,
    model: Option<&str>,
    model_tags: &[String],
    has_edit: bool,
) -> &'static PromptProfile {
    let (pkg, func) = parse_tool_parts(tool);
    match pkg.as_str() {
        "minimax-h3" => {
            if has_edit || matches!(func.as_str(), "edit" | "retake") {
                &PROFILE_MINIMAX_H3_EDIT
            } else {
                &PROFILE_MINIMAX_H3
            }
        }
        "minimax-h3-image" => {
            if has_edit || func == "edit" {
                &PROFILE_MINIMAX_H3_IMAGE_EDIT
            } else {
                &PROFILE_MINIMAX_H3_IMAGE
            }
        }
        "sdxl" => sdxl_dialect_profile(model, model_tags).unwrap_or(&PROFILE_SDXL),
        "qwen-image-2" => {
            if has_edit || func == "edit" {
                &PROFILE_QWEN_IMAGE_2_EDIT
            } else {
                &PROFILE_QWEN_IMAGE_2
            }
        }
        "ideogram-4-6" => &PROFILE_IDEOGRAM_4_6,
        "moss-image" => &PROFILE_MOSS_IMAGE,
        "fibo-2" => &PROFILE_FIBO_2,
        "hy-nomas" | "ltx-2.5" | "kandinsky-6" | "steppe-h3-video" => &PROFILE_HY_NOMAS,
        "flux-2" | "flux.3-klein" | "krea-2" | "hidream-o1" | "p-h3-image" | "anima"
        | "hunyuan-image-3" => &PROFILE_FLUX_2,
        _ => {
            // Allow checkpoint dialect tags to override even if tool string is custom/empty.
            sdxl_dialect_profile(model, model_tags).unwrap_or(&PROFILE_FLUX_2)
        }
    }
}

/// Extracts all unique `<name>` / `<edit:name>` mention tokens from `text` in order of first appearance.
pub(crate) fn extract_mention_tokens(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for inner in graph::mentions(text) {
        let canonical = canonical_mention_token(inner);
        if seen.insert(canonical) {
            out.push(format!("<{inner}>"));
        }
    }
    out
}

/// Canonical comparison key for a mention's inner text (preserving role/slot prefix distinction while
/// folding case and `_`/`-` in the box name and slot prefix as Cozy's mention parser does).
fn canonical_mention_token(inner: &str) -> String {
    match graph::mention(inner) {
        Some(m) => format!(
            "{}{}",
            m.canonical_prefix(),
            m.spelled(&graph::name_key(m.name)).to_ascii_lowercase()
        ),
        None => inner.trim().to_ascii_lowercase(),
    }
}

/// Verifies that EVERY `<name>` and `<edit:name>` token present in `original` survives in `rewritten`.
/// Returns the original mention tokens (with angle brackets) that are missing from `rewritten`.
pub(crate) fn verify_preserved_mentions(original: &str, rewritten: &str) -> Vec<String> {
    let rewritten_keys: HashSet<String> = graph::mentions(rewritten)
        .into_iter()
        .map(canonical_mention_token)
        .collect();
    let mut seen = HashSet::new();
    let mut missing = Vec::new();
    for inner in graph::mentions(original) {
        let key = canonical_mention_token(inner);
        if seen.insert(key.clone()) && !rewritten_keys.contains(&key) {
            missing.push(format!("<{inner}>"));
        }
    }
    missing
}

/// Assembles the `(system_prompt, user_prompt, profile)` tuple for a [`RewriteRequest`].
pub(crate) fn build_messages(req: &RewriteRequest) -> (String, String, &'static PromptProfile) {
    let original_tokens = extract_mention_tokens(&req.prompt);
    let has_edit = req
        .mentions
        .iter()
        .any(|m| m.role.eq_ignore_ascii_case("edit"))
        || original_tokens.iter().any(|tok| {
            tok.as_bytes()
                .get(1..6)
                .is_some_and(|head| head.eq_ignore_ascii_case(b"edit:"))
        });
    let has_refs = req.mentions.iter().any(|m| {
        m.role.eq_ignore_ascii_case("reference") || m.role.eq_ignore_ascii_case("edit")
    }) || original_tokens.iter().any(|tok| {
        let inner = tok.trim_start_matches('<').trim_end_matches('>');
        graph::mention(inner).is_none_or(|m| m.role.is_reference() || m.is_edit())
    });

    let profile = profile_for(&req.tool, req.model.as_deref(), &req.model_tags, has_edit);
    let (pkg, _) = parse_tool_parts(&req.tool);

    let mut system = String::new();
    system.push_str(profile.rules);

    // MiniMax-H3 Ref2VA 6-section vs T2VA template (owner decision 2026-12-13).
    // Never append the pure T2VA template when in video-editing mode (`minimax-h3/edit` / `retake`).
    if pkg == "minimax-h3" {
        if has_refs {
            system.push_str("\n\n");
            system.push_str(MINIMAX_H3_REF_TEMPLATE);
        } else if !profile.edit_mode {
            system.push_str("\n\n");
            system.push_str(MINIMAX_H3_T2VA_TEMPLATE);
        }
    }

    // Mode guidance.
    system.push_str("\n\nREWRITE MODE:\n");
    match req.mode {
        RewriteMode::Auto if has_edit => {
            system.push_str(
                "Edit mode detected (`<edit:...>` present): clearly describe the targeted edits while explicitly preserving all untouched parts of the edited image/video.",
            );
        }
        RewriteMode::Auto | RewriteMode::Expand => {
            system.push_str(
                "Expand the user's draft into a rich, concrete, production-ready prompt while staying 100% faithful to their creative intent.",
            );
        }
        RewriteMode::Polish => {
            system.push_str(
                "Polish phrasing, visual clarity, and camera/lighting specificity while keeping roughly the same length and structure as the draft.",
            );
        }
        RewriteMode::Shorten => {
            system.push_str(
                "Shorten and tighten the draft into a crisp, high-impact prompt, removing redundancy while preserving every essential visual detail.",
            );
        }
    }

    if !req.field.trim().is_empty() {
        system.push_str(&format!("\nTARGET FIELD: `{}`", req.field.trim()));
    }
    if let Some(ratio) = req
        .aspect_ratio
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        system.push_str(&format!(
            "\nASPECT RATIO: {ratio} (compose framing naturally for this aspect ratio)."
        ));
    }

    // Referenced asset context (with cached VLM descriptions!).
    if !req.mentions.is_empty() {
        system.push_str("\n\nREFERENCED PROJECT ASSETS:\n");
        for m in &req.mentions {
            let token = if m.role.eq_ignore_ascii_case("edit") {
                format!("<edit:{}>", m.key)
            } else if m.role.eq_ignore_ascii_case("reference") || m.role.trim().is_empty() {
                format!("<{}>", m.key)
            } else {
                format!("<{}:{}>", m.role.replace('_', "-"), m.key)
            };
            system.push_str(&format!("- {token} (kind={}, role={}", m.kind, m.role));
            if let Some(asset_type) = m.asset_type.as_deref().filter(|s| !s.is_empty()) {
                system.push_str(&format!(", asset_type={asset_type}"));
            }
            system.push(')');
            if let Some(desc) = m
                .description
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                system.push_str(&format!(": {desc}"));
            }
            system.push('\n');
        }
    }

    // Hard mention-preservation invariant.
    system.push_str("\nHARD RULES:\n");
    if !original_tokens.is_empty() {
        system.push_str(&format!(
            "- You MUST preserve EVERY one of these mention tokens verbatim (exact spelling, brackets, and any `edit:` or slot prefix): {}.\n",
            original_tokens.join(", ")
        ));
        system.push_str(
            "- Do NOT rename, remove, split, or invent any new `<...>` mention tokens.\n",
        );
    } else {
        system.push_str(
            "- Do NOT invent any `<...>` mention tokens that were not in the user's draft.\n",
        );
    }
    if has_edit && !profile.edit_mode {
        system.push_str(
            "- Because an `<edit:...>` mention is present, explicitly specify what changes and what stays preserved on the edited asset.\n",
        );
    }
    system.push_str(
        "- Output ONLY the rewritten prompt text with no preamble, no explanation, no surrounding quotes, and no markdown code fences.",
    );

    let user = format!("Rewrite this prompt:\n\n{}", req.prompt.trim());
    (system, user, profile)
}

/// Builds `(system_prompt, user_prompt)` for per-asset VLM auto-captioning (`#4408` Phase 3, `se-066` style).
pub(crate) fn caption_prompts(name: &str, asset_type: Option<&str>) -> (String, String) {
    let focus = match asset_type
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("character") => {
            "Focus on the character's physical appearance, hair, face, build, clothing, colors, accessories, and distinctive visual traits. Ignore any plain or studio background."
        }
        Some("prop") => {
            "Focus on the object's shape, materials, colors, surface wear/finish, markings, and distinctive physical details. Ignore any plain or studio background."
        }
        Some("environment") => {
            "Focus on the setting, architecture or landscape, lighting, atmosphere, color palette, and key spatial landmarks."
        }
        _ => {
            "Focus on the main visual subject's appearance, clothing or materials, colors, and distinctive visual traits."
        }
    };
    let system = format!(
        "You write concise, factual visual reference descriptions for generative AI asset libraries.\n\
         Write 1 to 2 concise sentences (under 45 words) describing the visual subject clearly and objectively.\n\
         {focus}\n\
         Do not start with 'This image shows' or 'The image depicts'. Output ONLY the plain description text with no quotes, no bullet points, and no markdown."
    );
    let user = format!("Describe the visual asset `{name}` concisely in 1-2 sentences.");
    (system, user)
}

/// Cleans a raw VLM caption into a single tidy description string suitable for asset storage.
pub(crate) fn clean_caption(raw: &str) -> String {
    let stripped = crate::vlm::strip_think_blocks(raw);
    let trimmed = stripped
        .trim()
        .trim_matches(|c| c == '"' || c == '\'')
        .trim();
    trimmed.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_selection_covers_all_sdxl_dialects_and_base() {
        // Pony via tag and via model name
        assert_eq!(
            profile_for("sdxl/image", None, &["dialect-pony".into()], false).id,
            "dialect-pony"
        );
        assert_eq!(
            profile_for("sdxl/image", None, &["dialect:pony".into()], false).id,
            "dialect-pony"
        );
        assert_eq!(
            profile_for("sdxl/image", Some("pony-diffusion-v6-xl"), &[], false).id,
            "dialect-pony"
        );

        // Illustrious via tag and via model name
        assert_eq!(
            profile_for("sdxl/image", None, &["dialect-illustrious".into()], false).id,
            "dialect-illustrious"
        );
        assert_eq!(
            profile_for("sdxl/image", Some("waiNSFWIllustrious_v140"), &[], false).id,
            "dialect-illustrious"
        );

        // NoobAI via tag and via model name
        assert_eq!(
            profile_for("sdxl/image", None, &["dialect-noobai".into()], false).id,
            "dialect-noobai"
        );
        assert_eq!(
            profile_for("sdxl/image", Some("noobai-xl-vpred-1.0"), &[], false).id,
            "dialect-noobai"
        );

        // Photoreal / base SDXL default
        assert_eq!(
            profile_for("sdxl/image", Some("juggernaut-xl-v9"), &[], false).id,
            "sdxl"
        );
    }

    #[test]
    fn profile_selection_covers_all_11_production_tensorhub_sdxl_checkpoints() {
        let cases: &[(&str, &[&str], &str)] = &[
            // Pony dialect (2)
            (
                "purplesmartai/pony-diffusion-v6-xl",
                &[
                    "anime",
                    "base-model",
                    "dialect-pony",
                    "my-little-pony",
                    "nsfw",
                    "pony",
                    "sdxl",
                    "western-art",
                ],
                "dialect-pony",
            ),
            (
                "cyberdelia/cyberrealistic-pony",
                &[
                    "base-model",
                    "cute",
                    "dialect-pony",
                    "man",
                    "nsfw",
                    "photoreal",
                    "pony",
                    "pony-xl",
                    "realism",
                    "realistic",
                    "sdxl",
                    "women",
                ],
                "dialect-pony",
            ),
            // Illustrious dialect (4)
            (
                "wai0731/wai-illustrious-sdxl",
                &[
                    "anime",
                    "base-model",
                    "dialect-illustrious",
                    "illustrious",
                    "nsfw",
                    "sdxl",
                ],
                "dialect-illustrious",
            ),
            (
                "ikena/hassaku-xl-illustrious",
                &[
                    "anime",
                    "base-model",
                    "characters",
                    "dialect-illustrious",
                    "illustrious",
                    "nsfw",
                    "sdxl",
                ],
                "dialect-illustrious",
            ),
            (
                "stable-yogi/realism-illustrious",
                &[
                    "anime",
                    "base-model",
                    "girls",
                    "illustrious",
                    "illustriousxl",
                    "male",
                    "nsfw",
                    "photoreal",
                    "photorealistic",
                    "realism",
                    "realistic",
                    "sdxl",
                    "woman",
                ],
                "dialect-illustrious",
            ),
            (
                "crody/nova-anime-xl",
                &[
                    "2d",
                    "anime",
                    "base-model",
                    "colorful",
                    "dialect-illustrious",
                    "digital-art",
                    "fantasy",
                    "illustration",
                    "illustrious",
                    "landscape",
                    "model",
                    "nsfw",
                    "sdxl",
                ],
                "dialect-illustrious",
            ),
            // NoobAI dialect (1)
            (
                "l-a-x/noobai-xl",
                &[
                    "anime",
                    "base-model",
                    "based",
                    "noobai",
                    "nsfw",
                    "sdxl",
                    "styles",
                ],
                "dialect-noobai",
            ),
            // Photoreal / general SDXL (4)
            (
                "kandooai/juggernaut-xl",
                &[
                    "base-model",
                    "characters",
                    "cinematic",
                    "nsfw",
                    "photo",
                    "photoreal",
                    "photorealistic",
                    "sdxl",
                ],
                "sdxl",
            ),
            (
                "sg-161222/realvisxl",
                &[
                    "base-model",
                    "man",
                    "nsfw",
                    "photoreal",
                    "photorealistic",
                    "realism",
                    "realistic",
                    "sdxl",
                    "semi-realistic",
                    "sfw",
                    "woman",
                ],
                "sdxl",
            ),
            (
                "epinikion/epicrealism-xl",
                &[
                    "base-model",
                    "nsfw",
                    "photo",
                    "photography",
                    "photoreal",
                    "photorealism",
                    "realism",
                    "realistic",
                    "sdxl",
                    "woman",
                ],
                "sdxl",
            ),
            (
                "cyberdelia/cyberrealistic-xl",
                &[
                    "base-model",
                    "girls",
                    "lora",
                    "man",
                    "nsfw",
                    "photoreal",
                    "photorealisic",
                    "photorealistic",
                    "realism",
                    "realistic",
                    "sdxl",
                    "woman",
                ],
                "sdxl",
            ),
        ];

        assert_eq!(cases.len(), 11);
        for &(slug, raw_tags, expected) in cases {
            let tags: Vec<String> = raw_tags.iter().map(|t| (*t).to_owned()).collect();
            let pinned = format!("{slug}@0.1.0");

            // 1. Bare slug with empty tags (cold cache / offline fallback)
            assert_eq!(
                profile_for("sdxl/image", Some(slug), &[], false).id,
                expected,
                "bare slug mismatch for {slug}"
            );
            // 2. Release-pinned slug with empty tags (as stored on box `models`)
            assert_eq!(
                profile_for("sdxl/image", Some(&pinned), &[], false).id,
                expected,
                "pinned slug mismatch for {pinned}"
            );
            // 3. Production TensorHub tags alone (even without slug)
            assert_eq!(
                profile_for("sdxl/image", None, &tags, false).id,
                expected,
                "TensorHub tags mismatch for {slug}"
            );
            // 4. Both pinned slug and production TensorHub tags together
            assert_eq!(
                profile_for("sdxl/image", Some(&pinned), &tags, false).id,
                expected,
                "combined slug+tags mismatch for {slug}"
            );
        }
    }

    #[test]
    fn profile_selection_respects_explicit_dialect_tag_precedence_and_avoids_false_positives() {
        // Explicit `dialect-*` tags override conflicting slug heuristics and general tags.
        assert_eq!(
            profile_for(
                "sdxl/image",
                Some("studio/pony-merge-v2"),
                &["dialect-illustrious".into()],
                false
            )
            .id,
            "dialect-illustrious"
        );
        assert_eq!(
            profile_for(
                "sdxl/image",
                Some("crody/nova-anime-xl"),
                &["dialect-pony".into()],
                false
            )
            .id,
            "dialect-pony"
        );
        assert_eq!(
            profile_for(
                "sdxl/image",
                Some("stable-yogi/realism-illustrious"),
                &["illustrious".into(), "dialect-noobai".into()],
                false
            )
            .id,
            "dialect-noobai"
        );

        // Illustrious-derived NoobAI checkpoints prefer `dialect-noobai` over `dialect-illustrious`.
        assert_eq!(
            profile_for(
                "sdxl/image",
                None,
                &["illustrious".into(), "noobai".into()],
                false
            )
            .id,
            "dialect-noobai"
        );
        assert_eq!(
            profile_for("sdxl/image", Some("org/noobai-illustrious-xl"), &[], false).id,
            "dialect-noobai"
        );
        assert_eq!(
            profile_for("sdxl/image", None, &["ponyxl".into()], false).id,
            "dialect-pony"
        );

        // Innocent words containing `pony` (e.g. `ponytail`) never false-match Pony dialect.
        assert_eq!(
            profile_for(
                "sdxl/image",
                Some("studio/ponytail-portrait-xl"),
                &["ponytail".into(), "sdxl".into()],
                false
            )
            .id,
            "sdxl"
        );
        // CamelCase Pony checkpoints still match on word boundaries.
        assert_eq!(
            profile_for("sdxl/image", Some("ponyDiffusionV6XL"), &[], false).id,
            "dialect-pony"
        );
        assert_eq!(
            profile_for("sdxl/image", Some("cyberrealisticPony"), &[], false).id,
            "dialect-pony"
        );
    }

    #[test]
    fn profile_selection_covers_qwen_minimax_ideogram_moss_fibo_video_and_fallback() {
        // Qwen-Image 2.1 Reference vs Edit
        let qwen_ref = profile_for("qwen-image-2/image", None, &[], false);
        assert_eq!(qwen_ref.id, "qwen-image-2");
        assert!(!qwen_ref.edit_mode);
        let qwen_edit = profile_for("qwen-image-2/image", None, &[], true);
        assert_eq!(qwen_edit.id, "qwen-image-2-edit");
        assert!(qwen_edit.edit_mode);

        // MiniMax-H3 Video Generate vs Edit/Retake
        assert_eq!(
            profile_for("minimax-h3/generate", None, &[], false).id,
            "minimax-h3"
        );
        assert_eq!(
            profile_for("minimax-h3/edit", None, &[], false).id,
            "minimax-h3-edit"
        );
        assert_eq!(
            profile_for("minimax-h3/retake", None, &[], false).id,
            "minimax-h3-edit"
        );
        assert_eq!(
            profile_for("minimax-h3/generate", None, &[], true).id,
            "minimax-h3-edit"
        );

        // MiniMax-H3-Image T2I vs Edit
        assert_eq!(
            profile_for("minimax-h3-image/generate", None, &[], false).id,
            "minimax-h3-image"
        );
        assert_eq!(
            profile_for("minimax-h3-image/generate", None, &[], true).id,
            "minimax-h3-image-edit"
        );

        // Other tool profiles
        assert_eq!(
            profile_for("_/ideogram-4-6/image@0.1.0", None, &[], false).id,
            "ideogram-4-6"
        );
        assert_eq!(
            profile_for("moss-image/image", None, &[], false).id,
            "moss-image"
        );
        assert_eq!(profile_for("fibo-2/image", None, &[], false).id, "fibo-2");
        assert_eq!(
            profile_for("hy-nomas/generate", None, &[], false).id,
            "hy-nomas"
        );
        assert_eq!(
            profile_for("ltx-2.5/generate", None, &[], false).id,
            "hy-nomas"
        );
        assert_eq!(
            profile_for("kandinsky-6/generate", None, &[], false).id,
            "hy-nomas"
        );
        assert_eq!(profile_for("flux-2/image", None, &[], false).id, "flux-2");
        assert_eq!(
            profile_for("unknown-tool/run", None, &[], false).id,
            "flux-2"
        );
    }

    #[test]
    fn minimax_h3_messages_switch_between_six_section_ref2va_and_t2va() {
        let ref_req = RewriteRequest {
            tool: "minimax-h3/generate".into(),
            model: None,
            model_tags: vec![],
            field: "summary".into(),
            prompt: "<hero> leaps across <coast> during a storm".into(),
            mentions: vec![
                RewriteMention {
                    key: "hero".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: Some("character".into()),
                    description: Some("A red-haired ranger in a weathered leather cloak.".into()),
                },
                RewriteMention {
                    key: "coast".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: Some("environment".into()),
                    description: Some("Jagged black basalt cliffs pounded by gray surf.".into()),
                },
            ],
            mode: RewriteMode::Auto,
            aspect_ratio: Some("16:9".into()),
        };
        let (sys_ref, _user_ref, prof_ref) = build_messages(&ref_req);
        assert_eq!(prof_ref.id, "minimax-h3");
        for section in [
            "subject_definitions:",
            "summary:",
            "retention_analysis:",
            "detailed_description:",
            "overall_soundscape:",
            "non_diegetic_music:",
        ] {
            assert!(
                sys_ref.contains(section),
                "missing Ref2VA section `{section}` in system prompt"
            );
        }
        assert!(sys_ref.contains("A red-haired ranger in a weathered leather cloak."));
        assert!(sys_ref.contains("Jagged black basalt cliffs pounded by gray surf."));
        assert!(sys_ref.contains("<hero>"));
        assert!(sys_ref.contains("<coast>"));

        let t2va_req = RewriteRequest {
            mentions: vec![],
            prompt: "A lone lighthouse beam cuts through thick fog at midnight".into(),
            ..ref_req.clone()
        };
        let (sys_t2va, _user_t2va, _prof_t2va) = build_messages(&t2va_req);
        assert!(sys_t2va.contains("[Shot 1]"));
        assert!(sys_t2va.contains("overall_soundscape:"));
        assert!(sys_t2va.contains("non_diegetic_music:"));
        assert!(!sys_t2va.contains("retention_analysis:"));

        // `minimax-h3/edit` with no `<asset>` mentions stays in video-editing mode (never pure T2VA).
        let edit_no_refs = RewriteRequest {
            tool: "minimax-h3/edit".into(),
            mentions: vec![],
            prompt: "Replace the rainy sky with warm golden sunset clouds".into(),
            ..ref_req.clone()
        };
        let (sys_edit, _user_edit, prof_edit) = build_messages(&edit_no_refs);
        assert_eq!(prof_edit.id, "minimax-h3-edit");
        assert!(prof_edit.edit_mode);
        assert!(!sys_edit.contains("pure T2VA"));
        assert!(!sys_edit.contains("retention_analysis:"));

        // FL2VA-only `<first-frame:...>` / `<last-frame:...>` slot mentions stay on the T2VA/FL2VA template
        // (never misclassified as Ref2VA) and render with kebab-case slot prefixes in REFERENCED PROJECT ASSETS.
        let fl2va_req = RewriteRequest {
            tool: "minimax-h3/generate".into(),
            prompt: "<first-frame:opening> <last-frame:ending> Camera rises above the cliffs".into(),
            mentions: vec![
                RewriteMention {
                    key: "opening".into(),
                    role: "first_frame".into(),
                    kind: "image".into(),
                    asset_type: Some("environment".into()),
                    description: Some("Wide shot of foggy sea cliffs at dawn.".into()),
                },
                RewriteMention {
                    key: "ending".into(),
                    role: "last_frame".into(),
                    kind: "image".into(),
                    asset_type: Some("environment".into()),
                    description: Some("Warm lantern room at the lighthouse summit.".into()),
                },
            ],
            ..ref_req.clone()
        };
        let (sys_fl2va, _user_fl2va, prof_fl2va) = build_messages(&fl2va_req);
        assert_eq!(prof_fl2va.id, "minimax-h3");
        assert!(sys_fl2va.contains("[Shot 1]"));
        assert!(!sys_fl2va.contains("retention_analysis:"));
        assert!(sys_fl2va.contains("- <first-frame:opening> (kind=image, role=first_frame"));
        assert!(sys_fl2va.contains("- <last-frame:ending> (kind=image, role=last_frame"));

        // Mixed `<first-frame:...>` + plain `<hero>` reference selects Ref2VA and preserves both token formats.
        let hero_mention = ref_req.mentions[0].clone();
        let mixed_req = RewriteRequest {
            tool: "minimax-h3/generate".into(),
            prompt: "<first-frame:opening> <hero> strides along the cliff".into(),
            mentions: vec![fl2va_req.mentions[0].clone(), hero_mention],
            ..ref_req
        };
        let (sys_mixed, _user_mixed, _prof_mixed) = build_messages(&mixed_req);
        assert!(sys_mixed.contains("retention_analysis:"));
        assert!(sys_mixed.contains("- <first-frame:opening> (kind=image, role=first_frame"));
        assert!(sys_mixed.contains("- <hero> (kind=image, role=reference"));
    }

    #[test]
    fn build_messages_detects_edit_mode_and_embeds_asset_descriptions() {
        let req = RewriteRequest {
            tool: "qwen-image-2/image".into(),
            model: None,
            model_tags: vec![],
            field: "instructions".into(),
            prompt: "Change <edit:hero>'s jacket to crimson while holding <sword>".into(),
            mentions: vec![
                RewriteMention {
                    key: "hero".into(),
                    role: "edit".into(),
                    kind: "image".into(),
                    asset_type: Some("character".into()),
                    description: Some(
                        "Young woman with dark braided hair in a canvas jacket.".into(),
                    ),
                },
                RewriteMention {
                    key: "sword".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: Some("prop".into()),
                    description: Some("Ornate silver broadsword with a sapphire pommel.".into()),
                },
            ],
            mode: RewriteMode::Auto,
            aspect_ratio: Some("3:4".into()),
        };
        let (system, user, profile) = build_messages(&req);
        assert_eq!(profile.id, "qwen-image-2-edit");
        assert!(profile.edit_mode);
        assert!(system.contains("<edit:hero>"));
        assert!(system.contains("<sword>"));
        assert!(system.contains("Young woman with dark braided hair in a canvas jacket."));
        assert!(system.contains("Ornate silver broadsword with a sapphire pommel."));
        assert!(system.contains("ASPECT RATIO: 3:4"));
        assert!(user.contains("<edit:hero>"));
    }

    #[test]
    fn verify_preserved_mentions_catches_dropped_or_role_mutated_tokens() {
        let orig = "Repaint <edit:hero> holding <sword.2> on <coast>";

        // Exact preservation (including case-insensitive edit prefix) passes with empty missing list
        assert!(
            verify_preserved_mentions(
                orig,
                "Keep untouched regions of <EDIT:hero>, replace jacket, holding <sword.2> on <coast>."
            )
            .is_empty()
        );

        // Dropping `<sword.2>` or downgrading `<edit:hero>` to plain `<hero>` is caught!
        let missing = verify_preserved_mentions(orig, "A wide scene of <hero> on <coast>.");
        assert_eq!(
            missing,
            vec!["<edit:hero>".to_owned(), "<sword.2>".to_owned()]
        );
    }

    #[test]
    fn caption_helpers_tailor_by_asset_type_and_strip_think_and_quotes() {
        let (char_sys, char_user) = caption_prompts("mara", Some("character"));
        assert!(char_sys.contains("clothing"));
        assert!(char_user.contains("mara"));

        let (env_sys, _) = caption_prompts("harbor", Some("environment"));
        assert!(env_sys.contains("architecture or landscape"));

        assert_eq!(
            clean_caption(
                "<think>inspecting</think>\n\"  A weathered brass compass\nwith a cracked glass face. \""
            ),
            "A weathered brass compass with a cracked glass face."
        );
    }
}
