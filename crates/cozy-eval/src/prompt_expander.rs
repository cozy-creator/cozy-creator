//! End-to-end **3-Arm Prompt-Expander Benchmark** (`#4457`, Owner decision 2026-12-13).
//!
//! Empirically evaluates and compares three prompt-handling arms on the exact same model, seed,
//! and curated short-draft corpus:
//! - **Arm 1 (`arm1_raw`):** Raw short/draft user prompt sent directly to the target image/video
//!   model with its built-in prompt expander explicitly disabled (`prompt_upsampling: false` /
//!   `magic_prompt: false`).
//! - **Arm 2 (`arm2_official_pe`):** Same draft sent with the target model's official dedicated
//!   prompt expander enabled (`prompt_upsampling: true` / `magic_prompt: true`), capturing both
//!   the official PE's expanded prompt text (`run.completed -> run.result.prompt`) and rendered
//!   output. Models without a dedicated official PE cleanly record `NotApplicable` (2-arm mode).
//! - **Arm 3 (`arm3_universal_qwen4`):** Same draft rewritten first by Calcifer's universal
//!   rewriter (`4-bit q4_k_m openuncensored/qwen4-35b-a3b-uncensored@0.2.0` + model/workflow
//!   profiles mirrored from `crates/calcifer/src/rewrite.rs`), recording rewrite latency (ms) and
//!   contract checks (100% `<name>` / `<edit:name>` preservation, verbatim quoted-text fidelity,
//!   and SDXL/MiniMax dialect compliance), then rendered on the target model with the exact same
//!   seed and built-in PE explicitly disabled.
//!
//! Automated judging always evaluates every arm against the **original raw user intent** (never
//! the expanded prompt) using VIEScore / UnifiedReward / HPSv3, OCR exact-text verification,
//! position-swap de-biased blind pairwise head-to-head matches, and Bradley-Terry Elo ratings to
//! test `Arm 3 > Arm 2 > Arm 1`.
//!
//! Emits deterministic side-by-side `prompt_expander_report.json`, `prompt_expander_report.html`
//! (with interactive Blind A/B/C toggle), `prompt_expander_report.md`, and optional blind A/B/C
//! PNG contact strips.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use base64::Engine as _;
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use strassen_media::{
    RgbImage, RoundingMode, decode_image_file_rgb, encode_png_rgb, resize_lanczos3_rgb8,
    write_image_rgb,
};

use crate::arena::{
    ARENA_ELO_ANCHOR, ArenaMatchRecord, ArenaModelRating, ArenaOutcome, PairwiseStats,
    compute_bradley_terry_elo, resolve_single_outcome, resolve_swapped_outcome,
};
use crate::manifest::{
    EvalItem, EvalTrack, ModelModality, ModelSpec, PromptStyle, ReferenceAsset,
    default_model_catalog, resolve_models,
};
use crate::metrics::ssim::{
    CopyPasteConfig, CopyPasteReport, ImageSignalStats, compute_copy_paste_report,
    compute_image_signal_stats,
};
use crate::metrics::video::{
    VideoEvalConfig, VideoExtractionOutcome, VideoQualityMetrics, evaluate_video_file,
    extract_video_data, probe_video_file, render_filmstrip,
};
use crate::metrics::vlm_judge::{
    DEFAULT_VLM_MAX_SIDE, DEFAULT_VLM_MAX_TOKENS, VieScore, VieScoreJudge, VlmImage,
    VlmJudgeBackend, VlmRequest, VlmRubricPreset, build_pairwise_prompt, parse_cozy_run_texts,
    parse_pairwise_verdict, resize_for_vlm, strip_think_blocks, truncate_chars,
    validate_vlm_machine, validate_vlm_target,
};
use crate::protocols::{OcrItemResult, extract_quoted_text, grade_ocr_item};
use crate::runner::{
    build_cozy_command, build_request_payload, ensure_isolated_project, find_exported_image,
    find_exported_video, is_valid_image_file, is_valid_video_file, resolve_cozy_bin,
    run_command_with_timeout, tail_string, validate_target_label,
};
use crate::{EvalError, Result};

/// Schema version for `PromptExpanderReport` and `PromptExpanderCorpus` JSON files.
pub const PROMPT_EXPANDER_SCHEMA_VERSION: u32 = 1;

/// Default Cozy tool entrypoint for Arm 3 universal prompt rewriting.
pub const DEFAULT_REWRITER_TARGET: &str = "qwen4/ask";

/// Default 4-bit `q4_k_m` TensorHub checkpoint for Arm 3 universal prompt rewriting
/// (`#4457`, Owner decision 2026-12-13).
pub const DEFAULT_REWRITER_MODEL: &str = "openuncensored/qwen4-35b-a3b-uncensored@0.2.0";

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn mean_opt(values: &[f64]) -> Option<f64> {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        None
    } else {
        Some(round4(finite.iter().sum::<f64>() / (finite.len() as f64)))
    }
}

// ============================================================================
// 1. 3-Arm Definitions & Official Dedicated PE Mapping
// ============================================================================

/// The three experimental arms of the Prompt-Expander Benchmark (`#4457`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptExpanderArm {
    /// Arm 1: Raw short user draft with target model's built-in PE explicitly disabled.
    #[serde(rename = "arm1_raw")]
    Raw,
    /// Arm 2: Same draft with target model's official dedicated PE enabled.
    #[serde(rename = "arm2_official_pe")]
    OfficialPe,
    /// Arm 3: Draft rewritten by 4-bit Qwen4-35B + `rewrite.rs` profile, built-in PE disabled.
    #[serde(rename = "arm3_universal_qwen4")]
    UniversalQwen4,
}

impl PromptExpanderArm {
    /// Canonical lowercase key used in directory layout, JSON reports, and pairwise matrices.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "arm1_raw",
            Self::OfficialPe => "arm2_official_pe",
            Self::UniversalQwen4 => "arm3_universal_qwen4",
        }
    }

    /// Short human-readable label for tables and HTML headers.
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Raw => "Arm 1 (Raw)",
            Self::OfficialPe => "Arm 2 (Official PE)",
            Self::UniversalQwen4 => "Arm 3 (Qwen4-35B)",
        }
    }

    /// Numeric arm index (`1`, `2`, or `3`).
    pub fn arm_number(self) -> u8 {
        match self {
            Self::Raw => 1,
            Self::OfficialPe => 2,
            Self::UniversalQwen4 => 3,
        }
    }

    /// All three arms in canonical order (`Arm 1`, `Arm 2`, `Arm 3`).
    pub fn all() -> &'static [Self] {
        &[Self::Raw, Self::OfficialPe, Self::UniversalQwen4]
    }
}

impl fmt::Display for PromptExpanderArm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Verified official dedicated prompt-expander API flag for a Cozy model
/// (checked against `crates/api/builtins/*.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OfficialPeConfig {
    /// Exact JSON request field enabling/disabling the official PE (`"prompt_upsampling"` or
    /// `"magic_prompt"`).
    pub flag_name: String,
    /// Value injected for Arm 2 (`true`).
    pub enabled_value: Value,
    /// Value injected for Arm 1 and Arm 3 (`false`) — explicitly required for models like
    /// `fibo-2` whose builtin condition is `request.prompt_upsampling != false`.
    pub disabled_value: Value,
    /// Human-readable label of the official dedicated PE checkpoint.
    pub checkpoint_label: String,
}

/// Return the verified official dedicated prompt-expander flag for `model_name`, or `None` if the
/// model has no built-in official PE (clean 2-arm comparison: Arm 1 vs Arm 3).
pub fn official_pe_for_model(model_name: &str) -> Option<OfficialPeConfig> {
    let norm = model_name.trim().to_ascii_lowercase();
    let (flag_name, checkpoint_label) = match norm.as_str() {
        "qwen-image-2" | "qwen-image-2-turbo" => (
            "prompt_upsampling",
            "qwen-image-2.1-pe-t2i / qwen-image-2.1-pe-i2i",
        ),
        "ideogram-4-6" => ("magic_prompt", "ideogram-4-6-magic-prompt-lora"),
        "flux-2" | "flux-2-klein-4b" | "flux-2-klein-9b" => {
            ("prompt_upsampling", "mistral-small-3.2-24b-upsampler")
        }
        "flux-3-klein" | "flux-3-klein-base" | "flux.3-klein" => {
            ("prompt_upsampling", "flux-3-klein-upsampler + qwen3.5-9b-mtp")
        }
        "minimax-h3-image" => ("prompt_upsampling", "MiniMax-H3-Image-PE (27B thinking)"),
        "p-h3-image" => ("prompt_upsampling", "prunaai/p-h3-image prompt_upsampler"),
        "fibo-2" | "fibo-2-turbo" => ("prompt_upsampling", "briaai/fibo-vlm / fibo-edit-vlm"),
        "hunyuan-image-3" | "hunyuan-image-3-base" => {
            ("prompt_upsampling", "hunyuan-image-3 built-in prompt_upsampling")
        }
        _ => return None,
    };
    Some(OfficialPeConfig {
        flag_name: flag_name.to_owned(),
        enabled_value: json!(true),
        disabled_value: json!(false),
        checkpoint_label: checkpoint_label.to_owned(),
    })
}

/// Extended model catalog for the Prompt-Expander Benchmark adding the three SDXL Booru-dialect
/// presets (`sdxl-pony`, `sdxl-illustrious`, `sdxl-noobai`) on top of [`default_model_catalog`].
pub fn prompt_expander_model_catalog() -> Vec<ModelSpec> {
    let mut catalog = default_model_catalog();

    let mut sdxl_pony = ModelSpec::standard("sdxl-pony", "sdxl/generate").with_model_override(
        "model",
        "purplesmartai/pony-diffusion-v6-xl@0.1.0",
    );
    sdxl_pony.edit_use_img2img = true;
    sdxl_pony.edit_strength = 0.75;
    sdxl_pony.primary = false;
    sdxl_pony.notes = "SDXL Pony Diffusion V6 XL (`dialect-pony` Booru tag syntax)".to_owned();

    let mut sdxl_illustrious = ModelSpec::standard("sdxl-illustrious", "sdxl/generate")
        .with_model_override("model", "wai0731/wai-illustrious-sdxl@0.1.0");
    sdxl_illustrious.edit_use_img2img = true;
    sdxl_illustrious.edit_strength = 0.75;
    sdxl_illustrious.primary = false;
    sdxl_illustrious.notes =
        "SDXL Illustrious-XL (`dialect-illustrious` Danbooru tag syntax)".to_owned();

    let mut sdxl_noobai = ModelSpec::standard("sdxl-noobai", "sdxl/generate")
        .with_model_override("model", "l-a-x/noobai-xl@0.1.0");
    sdxl_noobai.edit_use_img2img = true;
    sdxl_noobai.edit_strength = 0.75;
    sdxl_noobai.primary = false;
    sdxl_noobai.notes = "SDXL NoobAI-XL (`dialect-noobai` Danbooru tag syntax)".to_owned();

    catalog.push(sdxl_pony);
    catalog.push(sdxl_illustrious);
    catalog.push(sdxl_noobai);
    catalog
}

/// Resolve a `--models` selector for `prompt-expander`.
///
/// Supports preset groups in addition to [`resolve_models`]:
/// - `"pe-core"`: 7 high-signal models spanning 3-arm official PEs + video + SDXL dialect
///   (`qwen-image-2,ideogram-4-6,flux-3-klein,minimax-h3-image,fibo-2,minimax-h3,sdxl-pony`).
/// - `"pe-models"`: all 8 models with official dedicated PEs (`qwen-image-2,ideogram-4-6,
///   flux-2-klein-4b,flux-3-klein,minimax-h3-image,p-h3-image,fibo-2,hunyuan-image-3`).
/// - `"all-pe"`: all 8 official-PE models plus key 2-arm targets (`minimax-h3,sdxl,sdxl-pony,
///   sdxl-illustrious,sdxl-noobai,moss-image,anima,ltx-2.5`).
pub fn resolve_prompt_expander_models(
    selector: &str,
    catalog: &[ModelSpec],
) -> Result<Vec<ModelSpec>> {
    let trimmed = selector.trim();
    let expanded = if trimmed.eq_ignore_ascii_case("pe-core") {
        "qwen-image-2,ideogram-4-6,flux-3-klein,minimax-h3-image,fibo-2,minimax-h3,sdxl-pony"
    } else if trimmed.eq_ignore_ascii_case("pe-models") {
        "qwen-image-2,ideogram-4-6,flux-2-klein-4b,flux-3-klein,minimax-h3-image,p-h3-image,fibo-2,hunyuan-image-3"
    } else if trimmed.eq_ignore_ascii_case("all-pe") {
        "qwen-image-2,ideogram-4-6,flux-2-klein-4b,flux-3-klein,minimax-h3-image,p-h3-image,fibo-2,hunyuan-image-3,minimax-h3,sdxl,sdxl-pony,sdxl-illustrious,sdxl-noobai,moss-image,anima,ltx-2.5"
    } else {
        trimmed
    };
    resolve_models(expanded, catalog)
}

// ============================================================================
// 2. Universal Rewriter Profiles (Mirrored from `crates/calcifer/src/rewrite.rs`)
// ============================================================================

/// Declarative per-model prompt engineering profile mirrored from `crates/calcifer/src/rewrite.rs`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RewriteProfileSpec {
    pub id: String,
    pub label: String,
    pub edit_mode: bool,
    pub rules: String,
    pub temperature: f32,
    pub max_tokens: u32,
}

const RULES_MINIMAX_H3: &str = "\
You are an expert video prompt writer for MiniMax-H3 following the official VIDEO_PROMPT_WRITING_GUIDE.
Write vivid, physically grounded cinema prose describing concrete subject actions, expressions, lighting, materials, environment, camera framing, camera movement (motion type + amplitude + speed, e.g. 'slow medium dolly in', 'gentle pan right'), pacing, and synchronized audio/soundscape cues.
Never invent vague cinematic filler ('masterpiece', '8k', 'award-winning'). Avoid markdown code fences or commentary.";

const RULES_MINIMAX_H3_EDIT: &str = "\
You are an expert video editing prompt writer for MiniMax-H3 following the official VIDEO_PROMPT_WRITING_GUIDE_ref_en.md.
Clearly specify what changes on the edited subject/plate and what remains preserved (camera framing, timing, untouched subjects, background continuity). Use explicit timestamped continuity cues (`At MM:SS.mmm, ...`) when describing sequential edits over a clip, with concrete camera motion type + amplitude + speed, lighting integration, and synchronized audio/soundscape cues.
Avoid markdown code fences or commentary.";

const RULES_MINIMAX_H3_IMAGE: &str = "\
You are an expert image prompt writer for MiniMax-H3-Image following the official t2i-en guide.
Expand the draft into rich, concrete photographic or artistic prose specifying subject appearance, pose, expression, wardrobe, environment, foreground/background composition, lighting direction and color temperature, materials, texture, lens/depth of field, and mood.
If reference `<name>` subjects are present, place them naturally into a brand-new composed scene without copying any studio backdrop. Never add filler buzzwords ('8k', 'trending on artstation'). Output only the prompt text.";

const RULES_MINIMAX_H3_IMAGE_EDIT: &str = "\
You are an expert image editing prompt writer for MiniMax-H3-Image following the official edit-en guide.
Explicitly state the exact changes to make on the `<edit:...>` target image AND explicitly state what must remain fully preserved (untouched subjects, pose, framing, camera angle, background elements, lighting consistency unless changed). Describe materials, lighting integration, and shadows naturally so the edit blends seamlessly.
Output only the prompt text.";

const RULES_DIALECT_PONY: &str = "\
You are an expert prompt writer for Pony Diffusion V6 XL checkpoints.
Format the prompt strictly in Pony v6 Booru tag syntax:
1. Always begin with the canonical quality tag prefix: `score_9, score_8_up, score_7_up, score_6_up, score_5_up, score_4_up` followed by an appropriate source tag (`source_anime`, `source_cartoon`, `source_furry`, or photographic style tags matching the draft's intent).
2. Follow with clean, concise, comma-separated Danbooru-style visual tags ordered by: subject count/identity, appearance & clothing, pose/action/expression, setting/background, lighting/atmosphere, framing/camera angle.
3. Keep all `<name>` and `<edit:name>` mention tokens verbatim inside the tag list. Do NOT write prose paragraphs or markdown.";

const RULES_DIALECT_ILLUSTRIOUS: &str = "\
You are an expert prompt writer for Illustrious-XL checkpoints.
Format the prompt strictly in Illustrious Danbooru tag dialect:
1. Begin with clean quality tags: `masterpiece, best quality, newest, absurdres, highres`.
2. Follow with concise, comma-separated Danbooru tags ordered by: subject count & character traits, hair/eyes/outfit, pose/action/expression, environment/background, lighting/color palette, camera angle/composition.
3. Keep all `<name>` and `<edit:name>` mention tokens verbatim inside the tag list. Avoid verbose prose sentences or markdown.";

const RULES_DIALECT_NOOBAI: &str = "\
You are an expert prompt writer for NoobAI-XL (v-pred / eps) checkpoints.
Format the prompt strictly in NoobAI Danbooru tag dialect:
1. Begin with clean quality & era tags: `masterpiece, best quality, newest, absurdres, highres`.
2. Follow with structured, comma-separated Danbooru tags ordered by: subject count & identity, distinctive physical features & outfit, pose/expression/action, setting/background details, lighting/shading/atmosphere, framing/perspective.
3. Keep all `<name>` and `<edit:name>` mention tokens verbatim inside the tag list. Avoid verbose prose paragraphs or markdown.";

const RULES_SDXL: &str = "\
You are an expert prompt writer for photorealistic and artistic SDXL checkpoints.
Write a crisp, high-signal natural photography or fine-art prompt tuned to CLIP's token window: lead with the primary subject and action, followed by wardrobe/materials, environment, lighting direction and mood, camera lens/aperture/depth of field, and framing.
Avoid empty keyword spam ('8k', 'masterpiece', 'ultra detailed'). Output only the prompt text.";

const RULES_QWEN_IMAGE_2: &str = "\
You are an expert prompt writer for Qwen-Image 2.1 in Text-to-Image / Subject-Reference generation mode.
When `<name>` subject references are present, explicitly design a brand-new scene, pose, expression, camera angle, lighting setup, and full environment using `<name>` strictly as subject identity reference (never copying any white/gray studio cutout, pose, or backdrop from the reference image).
Describe concrete visual details, materials, spatial layout, lighting, color palette, and exact quoted text if typography is requested. Output only the prompt text.";

const RULES_QWEN_IMAGE_2_EDIT: &str = "\
You are an expert image-editing prompt writer for Qwen-Image 2.1 in Edit mode.
Name the exact, targeted modifications to apply to `<edit:...>` (what is changed, added, removed, or relit) and explicitly instruct preserving all untouched regions, subject identity, framing, pose, and background details of `<edit:...>`.
Be concrete about lighting match, shadows, reflections, and material texture. Output only the prompt text.";

const RULES_IDEOGRAM_4_6: &str = "\
You are an expert prompt writer for Ideogram 4.6, specializing in graphic design, typography, posters, illustrations, and photography.
Describe layout hierarchy, typography style (weight, serif/sans/script, material, color, exact placement), visual elements, color palette, lighting, and texture with precision.
CRITICAL: Keep EVERY exact quoted text literal (\"...\") verbatim without altering spelling, capitalization, or punctuation. Output only the prompt text.";

const RULES_MOSS_IMAGE: &str = "\
You are an expert prompt writer for MOSS-Image.
Write detailed, concrete descriptive prose that explicitly names every subject and object (never use vague subjectless verbs like 'make it red' or 'change the outfit' — always name the concrete subject/element).
When text or signage is requested, specify exact quoted text along with clean placement, font style, and surface material cues. Output only the prompt text.";

const RULES_FIBO_2: &str = "\
You are an expert prompt writer for Fibo-2.
Produce a structured, concrete visual specification covering: primary subject and action, clothing/materials, spatial composition and framing, environment/background details, lighting direction/quality/color temperature, camera lens and perspective, color palette, and style medium.
Keep prose direct, concrete, and free of filler buzzwords. Output only the prompt text.";

const RULES_HY_NOMAS: &str = "\
You are an expert cinematic video prompt writer (Hy-Nomas / LTX-2.5 / Kandinsky-6).
Write concrete temporal motion prose detailing subject movement and choreography, camera trajectory (dolly, tracking, crane, handheld, pan, speed, framing), lighting evolution, material/atmospheric motion (wind, rain, reflections, particles), and synchronized ambient soundscape / audio cues.
Avoid empty buzzwords. Output only the prompt text.";

const RULES_FLUX_2: &str = "\
You are an expert visual prompt writer for modern diffusion and flow-matching image models (FLUX.2, FLUX.3-Klein, Krea-2, HiDream, HunyuanImage, Anima).
Write crisp, vivid, natural-language visual prose covering subject identity, pose and expression, clothing and surface textures, setting and spatial composition, lighting direction and atmosphere, and photographic or artistic style.
Never add empty buzzword filler ('8k', 'masterpiece', 'trending on artstation'). Output only the prompt text.";

const MINIMAX_H3_REF_TEMPLATE: &str = "\
Because `<asset>` references are present, emit the official 6-section MiniMax-H3 Ref2VA template verbatim using these exact section headers:
1. `subject_definitions:` — map each `<asset>` token to its role and concise visual appearance (using provided descriptions/images).
2. `summary:` — one concise overview line prefixed with `[reference generation]` (or `[video editing]` when editing a plate/`<edit:...>`).
3. `retention_analysis:` — for each `<asset>`, state `<asset>: fully_preserved - ...`, `partially_preserved - ...`, or `attribute_transfer - ...` so MiniMax-H3 extracts subject identity into motion instead of freezing or copying the reference frame.
4. `detailed_description:` — beat-by-beat shots starting with `[Shot 1] ...`, `[Shot 2] At 00:05.000, ...` with concrete action, camera motion type + amplitude + speed, lighting, and pacing.
5. `overall_soundscape:` — grounded diegetic ambient & foley sound cues.
6. `non_diegetic_music:` — musical score/mood cues, or `N/A` if silent/diegetic only.";

const MINIMAX_H3_T2VA_TEMPLATE: &str = "\
Because no `<asset>` references are present (pure T2VA), emit the official MiniMax-H3 T2VA format:
- Shot-by-shot visual prose starting with `[Shot 1] ...` (and `[Shot 2] At 00:05.000, ...` if multi-shot) detailing concrete action, camera motion type + amplitude + speed, lighting, and pacing.
- `overall_soundscape:` — grounded diegetic ambient & foley sound cues.
- `non_diegetic_music:` — musical score/mood cues, or `N/A` if silent/diegetic only.";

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
            let boundary_after = end == bytes.len()
                || bytes[end].is_ascii_uppercase()
                || bytes[end].is_ascii_digit();
            if boundary_before && boundary_after {
                return true;
            }
            idx = start + 1;
        }
    }
    false
}

fn make_profile(
    id: &str,
    label: &str,
    edit_mode: bool,
    rules: &str,
    temperature: f32,
    max_tokens: u32,
) -> RewriteProfileSpec {
    RewriteProfileSpec {
        id: id.to_owned(),
        label: label.to_owned(),
        edit_mode,
        rules: rules.to_owned(),
        temperature,
        max_tokens,
    }
}

fn sdxl_dialect_profile(
    model_name: &str,
    model_override: Option<&str>,
    model_tags: &[String],
) -> Option<RewriteProfileSpec> {
    let has_explicit = |needle: &str| {
        let exact = format!("dialect-{needle}");
        model_tags.iter().any(|t| normalize_tag(t) == exact)
    };
    let has_general = |needle: &str| {
        let suffix = format!("-{needle}");
        model_tags.iter().any(|t| {
            let n = normalize_tag(t);
            n == needle
                || n.ends_with(&suffix)
                || (needle == "pony" && matches!(n.as_str(), "pony-xl" | "ponyxl"))
                || (needle == "illustrious" && matches!(n.as_str(), "illustriousxl" | "illustrious-xl"))
                || (needle == "noobai" && matches!(n.as_str(), "noob-ai" | "noobai-xl" | "noob-ai-xl"))
        })
    };

    if has_explicit("pony") {
        return Some(make_profile(
            "dialect-pony",
            "SDXL (Pony v6)",
            false,
            RULES_DIALECT_PONY,
            0.35,
            512,
        ));
    }
    if has_explicit("illustrious") {
        return Some(make_profile(
            "dialect-illustrious",
            "SDXL (Illustrious)",
            false,
            RULES_DIALECT_ILLUSTRIOUS,
            0.35,
            512,
        ));
    }
    if has_explicit("noobai") {
        return Some(make_profile(
            "dialect-noobai",
            "SDXL (NoobAI)",
            false,
            RULES_DIALECT_NOOBAI,
            0.35,
            512,
        ));
    }

    if has_general("pony") {
        return Some(make_profile(
            "dialect-pony",
            "SDXL (Pony v6)",
            false,
            RULES_DIALECT_PONY,
            0.35,
            512,
        ));
    }
    if has_general("noobai") {
        return Some(make_profile(
            "dialect-noobai",
            "SDXL (NoobAI)",
            false,
            RULES_DIALECT_NOOBAI,
            0.35,
            512,
        ));
    }
    if has_general("illustrious") {
        return Some(make_profile(
            "dialect-illustrious",
            "SDXL (Illustrious)",
            false,
            RULES_DIALECT_ILLUSTRIOUS,
            0.35,
            512,
        ));
    }

    for candidate in model_override.into_iter().chain(std::iter::once(model_name)) {
        let base = candidate.trim().split('@').next().unwrap_or(candidate);
        let lower = base.to_ascii_lowercase().replace(['_', ' '], "-");
        if contains_pony_token(base) {
            return Some(make_profile(
                "dialect-pony",
                "SDXL (Pony v6)",
                false,
                RULES_DIALECT_PONY,
                0.35,
                512,
            ));
        }
        if lower.contains("noobai") || lower.contains("noob-ai") {
            return Some(make_profile(
                "dialect-noobai",
                "SDXL (NoobAI)",
                false,
                RULES_DIALECT_NOOBAI,
                0.35,
                512,
            ));
        }
        if lower.contains("illustrious") || lower.contains("nova-anime-xl") {
            return Some(make_profile(
                "dialect-illustrious",
                "SDXL (Illustrious)",
                false,
                RULES_DIALECT_ILLUSTRIOUS,
                0.35,
                512,
            ));
        }
    }
    None
}

/// Resolve the [`RewriteProfileSpec`] matching `crates/calcifer/src/rewrite.rs::profile_for`.
pub fn resolve_rewrite_profile(
    model_name: &str,
    tool_target: &str,
    model_override: Option<&str>,
    model_tags: &[String],
    has_edit: bool,
) -> RewriteProfileSpec {
    let (pkg, func) = parse_tool_parts(tool_target);
    match pkg.as_str() {
        "minimax-h3" => {
            if has_edit || matches!(func.as_str(), "edit" | "retake") {
                make_profile(
                    "minimax-h3-edit",
                    "MiniMax-H3 Video Edit",
                    true,
                    RULES_MINIMAX_H3_EDIT,
                    0.35,
                    1024,
                )
            } else {
                make_profile(
                    "minimax-h3",
                    "MiniMax-H3 Video",
                    false,
                    RULES_MINIMAX_H3,
                    0.45,
                    1024,
                )
            }
        }
        "minimax-h3-image" => {
            if has_edit || func == "edit" {
                make_profile(
                    "minimax-h3-image-edit",
                    "MiniMax-H3 Image Edit",
                    true,
                    RULES_MINIMAX_H3_IMAGE_EDIT,
                    0.35,
                    768,
                )
            } else {
                make_profile(
                    "minimax-h3-image",
                    "MiniMax-H3 Image",
                    false,
                    RULES_MINIMAX_H3_IMAGE,
                    0.45,
                    768,
                )
            }
        }
        "sdxl" => sdxl_dialect_profile(model_name, model_override, model_tags)
            .unwrap_or_else(|| make_profile("sdxl", "SDXL", false, RULES_SDXL, 0.4, 512)),
        "qwen-image-2" => {
            if has_edit || func == "edit" {
                make_profile(
                    "qwen-image-2-edit",
                    "Qwen-Image 2.1 (Edit)",
                    true,
                    RULES_QWEN_IMAGE_2_EDIT,
                    0.35,
                    768,
                )
            } else {
                make_profile(
                    "qwen-image-2",
                    "Qwen-Image 2.1 (Reference)",
                    false,
                    RULES_QWEN_IMAGE_2,
                    0.45,
                    768,
                )
            }
        }
        "ideogram-4-6" => make_profile(
            "ideogram-4-6",
            "Ideogram 4.6",
            false,
            RULES_IDEOGRAM_4_6,
            0.4,
            768,
        ),
        "moss-image" => make_profile(
            "moss-image",
            "MOSS-Image",
            false,
            RULES_MOSS_IMAGE,
            0.4,
            768,
        ),
        "fibo-2" => make_profile("fibo-2", "Fibo-2", false, RULES_FIBO_2, 0.35, 768),
        "hy-nomas" | "ltx-2.5" | "ltx-2-5" | "kandinsky-6" | "steppe-h3-video" => make_profile(
            "hy-nomas",
            "Cinematic Video",
            false,
            RULES_HY_NOMAS,
            0.45,
            896,
        ),
        "flux-2" | "flux.3-klein" | "krea-2" | "hidream-o1" | "p-h3-image" | "anima"
        | "hunyuan-image-3" => make_profile(
            "flux-2",
            "Natural Visual",
            false,
            RULES_FLUX_2,
            0.45,
            768,
        ),
        _ => sdxl_dialect_profile(model_name, model_override, model_tags).unwrap_or_else(|| {
            make_profile(
                "flux-2",
                "Natural Visual",
                false,
                RULES_FLUX_2,
                0.45,
                768,
            )
        }),
    }
}

/// Extract all unique `<name>` / `<edit:name>` / `<slot:name>` mention tokens from `text` in order
/// of first appearance (ignoring HTML-like tags containing whitespace or `<think>`/`</think>`).
pub fn extract_mention_tokens(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'<' {
            let mut j = i + 1;
            let mut valid = true;
            while j < bytes.len() && bytes[j] != b'>' {
                let b = bytes[j];
                if !(b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':')) {
                    valid = false;
                    break;
                }
                j += 1;
            }
            if valid && j < bytes.len() && j > i + 1 && bytes[j] == b'>' {
                let inner = &text[i + 1..j];
                let lower = inner.to_ascii_lowercase();
                if lower != "think"
                    && !lower.starts_with('/')
                    && !inner.starts_with(':')
                    && !inner.ends_with(':')
                {
                    let canonical = canonical_mention_key(inner);
                    if seen.insert(canonical) {
                        out.push(format!("<{inner}>"));
                    }
                }
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn canonical_mention_key(inner: &str) -> String {
    let trimmed = inner.trim();
    if let Some((prefix, rest)) = trimmed.split_once(':') {
        let p = prefix.trim().to_ascii_lowercase().replace('_', "-");
        let r = rest.trim().to_ascii_lowercase().replace('_', "-");
        format!("{p}:{r}")
    } else {
        trimmed.to_ascii_lowercase().replace('_', "-")
    }
}

/// Verify every `<name>`, `<edit:name>`, and `<slot:name>` token present in `original` survives in
/// `rewritten` (catching dropped tokens AND `<edit:ref1>` -> `<ref1>` role downgrades).
pub fn verify_preserved_mentions(original: &str, rewritten: &str) -> Vec<String> {
    let rewritten_keys: BTreeSet<String> = extract_mention_tokens(rewritten)
        .into_iter()
        .map(|tok| canonical_mention_key(tok.trim_start_matches('<').trim_end_matches('>')))
        .collect();
    let mut missing = Vec::new();
    for tok in extract_mention_tokens(original) {
        let key = canonical_mention_key(tok.trim_start_matches('<').trim_end_matches('>'));
        if !rewritten_keys.contains(&key) {
            missing.push(tok);
        }
    }
    missing
}

/// Clean a raw LLM rewrite completion by stripping `<think>...</think>` blocks, Markdown code
/// fences, and outer matching quotes.
pub fn clean_rewritten_prompt(raw: &str) -> String {
    let stripped = strip_think_blocks(raw);
    let mut s = stripped.trim();
    if let Some(after_open) = s.strip_prefix("```") {
        let body = after_open
            .find('\n')
            .map_or(after_open, |nl| &after_open[nl + 1..]);
        s = body.strip_suffix("```").unwrap_or(body).trim();
    }
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        let inner = &s[1..s.len() - 1];
        // Only unwrap if it looks like outer wrapping quotes rather than two separate quoted phrases.
        let quote_char = s.as_bytes()[0] as char;
        if !inner.contains(quote_char) {
            s = inner.trim();
        }
    }
    s.to_owned()
}

/// Assemble `(system_prompt, user_prompt, profile)` matching `crates/calcifer/src/rewrite.rs`.
///
/// `profile_overrides` optionally maps `profile.id` (e.g. `"fibo-2"`, `"qwen-image-2"`) to custom
/// system rules so operators can A/B test prompt-distillation improvements on a live GPU pod
/// without recompiling.
#[allow(clippy::too_many_arguments)]
pub fn build_rewrite_messages(
    model_name: &str,
    tool_target: &str,
    model_override: Option<&str>,
    model_tags: &[String],
    prompt: &str,
    aspect_ratio: Option<&str>,
    has_edit: bool,
    has_refs: bool,
    profile_overrides: &BTreeMap<String, String>,
) -> (String, String, RewriteProfileSpec) {
    let original_tokens = extract_mention_tokens(prompt);
    let effective_edit = has_edit
        || original_tokens.iter().any(|tok| {
            tok.as_bytes()
                .get(1..6)
                .is_some_and(|head| head.eq_ignore_ascii_case(b"edit:"))
        });
    let effective_refs = has_refs || !original_tokens.is_empty();

    let mut profile = resolve_rewrite_profile(
        model_name,
        tool_target,
        model_override,
        model_tags,
        effective_edit,
    );
    if let Some(custom_rules) = profile_overrides.get(&profile.id)
        && !custom_rules.trim().is_empty()
    {
        profile.rules = custom_rules.trim().to_owned();
    }

    let (pkg, _) = parse_tool_parts(tool_target);
    let mut system = String::new();
    system.push_str(&profile.rules);

    if pkg == "minimax-h3" {
        if effective_refs {
            system.push_str("\n\n");
            system.push_str(MINIMAX_H3_REF_TEMPLATE);
        } else if !profile.edit_mode {
            system.push_str("\n\n");
            system.push_str(MINIMAX_H3_T2VA_TEMPLATE);
        }
    }

    system.push_str("\n\nREWRITE MODE:\n");
    if effective_edit {
        system.push_str(
            "Edit mode detected (`<edit:...>` present): clearly describe the targeted edits while explicitly preserving all untouched parts of the edited image/video.",
        );
    } else {
        system.push_str(
            "Expand the user's draft into a rich, concrete, production-ready prompt while staying 100% faithful to their creative intent.",
        );
    }

    if let Some(ratio) = aspect_ratio.map(str::trim).filter(|s| !s.is_empty()) {
        system.push_str(&format!(
            "\nASPECT RATIO: {ratio} (compose framing naturally for this aspect ratio)."
        ));
    }

    system.push_str("\n\nHARD RULES:\n");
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
    if effective_edit && !profile.edit_mode {
        system.push_str(
            "- Because an `<edit:...>` mention is present, explicitly specify what changes and what stays preserved on the edited asset.\n",
        );
    }
    system.push_str(
        "- Output ONLY the rewritten prompt text with no preamble, no explanation, no surrounding quotes, and no markdown code fences.",
    );

    let user = format!("Rewrite this prompt:\n\n{}", prompt.trim());
    (system, user, profile)
}

/// Split a rewritten MiniMax-H3 prompt into `(visual_description, soundscape, music)` so the
/// `beats`, `soundscape`, and `music` fields of `minimax-h3/generate` are populated cleanly.
pub fn parse_minimax_h3_rewritten_prompt(rewritten: &str) -> (String, Option<String>, Option<String>) {
    let mut visual_lines = Vec::new();
    let mut soundscape_lines = Vec::new();
    let mut music_lines = Vec::new();

    #[derive(Clone, Copy)]
    enum Section {
        Visual,
        Soundscape,
        Music,
    }
    let mut section = Section::Visual;

    for line in rewritten.lines() {
        let trimmed = line.trim();
        let lower = trimmed
            .trim_start_matches(|c: char| matches!(c, '-' | '*' | '`' | '#' | ' ') || c.is_ascii_digit() || c == '.')
            .to_ascii_lowercase();

        if let Some(rest) = strip_section_header(trimmed, &lower, "overall_soundscape:") {
            section = Section::Soundscape;
            if !rest.is_empty() {
                soundscape_lines.push(rest);
            }
            continue;
        }
        if let Some(rest) = strip_section_header(trimmed, &lower, "non_diegetic_music:") {
            section = Section::Music;
            if !rest.is_empty() {
                music_lines.push(rest);
            }
            continue;
        }

        match section {
            Section::Visual => visual_lines.push(line),
            Section::Soundscape => {
                if !trimmed.is_empty() {
                    soundscape_lines.push(trimmed.to_owned());
                }
            }
            Section::Music => {
                if !trimmed.is_empty() {
                    music_lines.push(trimmed.to_owned());
                }
            }
        }
    }

    let visual = visual_lines.join("\n").trim().to_owned();
    let soundscape = {
        let joined = soundscape_lines.join(" ").trim().to_owned();
        if joined.is_empty() || joined.eq_ignore_ascii_case("n/a") {
            None
        } else {
            Some(joined)
        }
    };
    let music = {
        let joined = music_lines.join(" ").trim().to_owned();
        if joined.is_empty() || joined.eq_ignore_ascii_case("n/a") {
            None
        } else {
            Some(joined)
        }
    };
    let final_visual = if visual.is_empty() {
        rewritten.trim().to_owned()
    } else {
        visual
    };
    (final_visual, soundscape, music)
}

fn strip_section_header(raw: &str, lower_trimmed: &str, header: &str) -> Option<String> {
    if !lower_trimmed.starts_with(header) {
        return None;
    }
    let idx = raw.to_ascii_lowercase().find(header)?;
    let rest = raw[idx + header.len()..]
        .trim()
        .trim_start_matches('`')
        .trim_start_matches('—')
        .trim_start_matches('-')
        .trim();
    Some(rest.to_owned())
}

// ============================================================================
// 3. Automated Prompt Contract Checks
// ============================================================================

/// Deterministic structural contract checks verified on every expanded prompt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptContractChecks {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mention_tokens_expected: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mention_tokens_missing: Vec<String>,
    pub mentions_preserved: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quoted_literals_expected: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quoted_literals_missing: Vec<String>,
    pub quoted_literals_preserved: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dialect_expected: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dialect_compliant: Option<bool>,
    pub raw_word_count: usize,
    pub expanded_word_count: usize,
    pub expansion_ratio: f64,
}

/// Verify mention preservation, exact quoted-text literal preservation, and dialect/template
/// compliance for a rewritten prompt against the raw user draft.
pub fn check_prompt_contracts(
    raw_prompt: &str,
    rewritten_prompt: &str,
    profile_id: &str,
    has_refs: bool,
) -> PromptContractChecks {
    let mention_tokens_expected = extract_mention_tokens(raw_prompt);
    let mention_tokens_missing = verify_preserved_mentions(raw_prompt, rewritten_prompt);
    let mentions_preserved = mention_tokens_missing.is_empty();

    let quoted_literals_expected = extract_quoted_text(raw_prompt);
    let quoted_literals_missing: Vec<String> = quoted_literals_expected
        .iter()
        .filter(|lit| !rewritten_prompt.contains(lit.as_str()))
        .cloned()
        .collect();
    let quoted_literals_preserved = quoted_literals_missing.is_empty();

    let lower = rewritten_prompt.to_ascii_lowercase();
    let (dialect_expected, dialect_compliant) = match profile_id {
        "dialect-pony" => {
            let ok = lower.contains("score_9")
                && lower.contains("score_8_up")
                && rewritten_prompt.contains(',');
            (Some("dialect-pony".to_owned()), Some(ok))
        }
        "dialect-illustrious" => {
            let ok = lower.contains("masterpiece")
                && lower.contains("best quality")
                && rewritten_prompt.contains(',');
            (Some("dialect-illustrious".to_owned()), Some(ok))
        }
        "dialect-noobai" => {
            let ok = lower.contains("masterpiece")
                && lower.contains("best quality")
                && rewritten_prompt.contains(',');
            (Some("dialect-noobai".to_owned()), Some(ok))
        }
        "minimax-h3" if has_refs => {
            let ok = lower.contains("subject_definitions:")
                && lower.contains("summary:")
                && lower.contains("retention_analysis:")
                && lower.contains("detailed_description:")
                && lower.contains("overall_soundscape:");
            (Some("minimax-h3-ref2va".to_owned()), Some(ok))
        }
        "minimax-h3" => {
            let ok = lower.contains("[shot 1]") && lower.contains("overall_soundscape:");
            (Some("minimax-h3-t2va".to_owned()), Some(ok))
        }
        _ => (None, None),
    };

    let raw_word_count = raw_prompt.split_whitespace().count();
    let expanded_word_count = rewritten_prompt.split_whitespace().count();
    let expansion_ratio = if raw_word_count > 0 {
        round2((expanded_word_count as f64) / (raw_word_count as f64))
    } else {
        0.0
    };

    PromptContractChecks {
        mention_tokens_expected,
        mention_tokens_missing,
        mentions_preserved,
        quoted_literals_expected,
        quoted_literals_missing,
        quoted_literals_preserved,
        dialect_expected,
        dialect_compliant,
        raw_word_count,
        expanded_word_count,
        expansion_ratio,
    }
}

/// Extract the expanded `result.prompt` string emitted by `cozy run ... --json` (Arm 2 official PE).
pub fn extract_cozy_run_result_prompt(stdout: &str) -> Option<String> {
    let mut found: Option<String> = None;

    let mut inspect = |val: &Value| {
        if let Some(ev_type) = val.get("type").and_then(Value::as_str) {
            if ev_type == "run.completed"
                && let Some(p) = val
                    .pointer("/run/result/prompt")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            {
                found = Some(p.to_owned());
            }
            return;
        }
        if let Some(p) = val
            .pointer("/run/result/prompt")
            .or_else(|| val.pointer("/result/prompt"))
            .or_else(|| val.get("prompt"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            found = Some(p.to_owned());
        }
    };

    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || !trimmed.starts_with('{') {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            inspect(&val);
        }
    }
    if found.is_none()
        && let Ok(val) = serde_json::from_str::<Value>(stdout.trim())
    {
        inspect(&val);
    }
    found
}

// ============================================================================
// 4. Curated Prompt-Expander Corpus (7 Categories, Fixed Seeds)
// ============================================================================

/// Single curated short-draft prompt item in the Prompt-Expander Benchmark corpus.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptExpanderItem {
    pub id: String,
    pub track: EvalTrack,
    /// Category slug (`terse_draft`, `portrait_identity`, `typography_text`,
    /// `multi_subject_spatial`, `image_edit`, `video_motion_audio`, `sdxl_dialect`).
    pub category: String,
    /// Realistic raw short/draft user prompt sent directly in Arm 1 & Arm 2, and rewritten in Arm 3.
    pub draft_prompt: String,
    /// Plain-language original intent statement used by VLM judges across all 3 arms.
    #[serde(default)]
    pub intent_plain: String,
    /// Optional reference image asset for `ref`, `edit`, and `Ref2VA` items.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<ReferenceAsset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_s: Option<u32>,
    #[serde(default)]
    pub expect_audio: bool,
    pub seed: u64,
    #[serde(default)]
    pub is_human: bool,
    #[serde(default)]
    pub expect_scene_change: bool,
    /// Optional expected verbatim text strings for automated OCR accuracy grading.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expected_text: Vec<String>,
    /// Key visual/behavioral checks forwarded to VLM judge rubrics.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expected_checks: Vec<String>,
    /// Optional SDXL dialect hint tags (e.g. `["dialect-pony"]`) when testing SDXL dialect prompts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dialect_tags: Vec<String>,
}

impl PromptExpanderItem {
    /// Convert this item into a standard [`EvalItem`] for `runner::build_request_payload`,
    /// `VieScoreJudge`, `grade_ocr_item`, and `build_pairwise_prompt`.
    ///
    /// Crucially, `prompt_plain` ALWAYS carries the **original raw user intent** so all 3 arms are
    /// evaluated against the user's true draft intent (penalizing hallucinated drift).
    pub fn to_eval_item(&self, prompt_override: Option<&str>) -> EvalItem {
        let active_prompt = prompt_override.unwrap_or(&self.draft_prompt).to_owned();
        let plain = if self.intent_plain.trim().is_empty() {
            self.draft_prompt.clone()
        } else {
            self.intent_plain.clone()
        };
        let input_image = self.reference.as_ref().and_then(|r| r.path.clone());
        EvalItem {
            id: self.id.clone(),
            track: self.track,
            category: self.category.clone(),
            prompt: active_prompt,
            prompt_plain: plain,
            reference: self.reference.clone(),
            input_image,
            input_video: None,
            aspect_ratio: self.aspect_ratio.clone(),
            duration_s: self.duration_s,
            expect_audio: self.expect_audio,
            audio_prompt: None,
            seed: Some(self.seed),
            is_human: self.is_human,
            expect_scene_change: self.expect_scene_change,
            diagnostic_priority: false,
            expected_checks: self.expected_checks.clone(),
            dpg_questions: Vec::new(),
            vqa_questions: Vec::new(),
            expected_text: self.expected_text.clone(),
            geneval_constraints: Vec::new(),
            source_dataset: "cozy/prompt-expander-bench-v1".to_owned(),
            source_id: self.id.clone(),
        }
    }

    /// Relative or absolute reference image path, if any.
    pub fn reference_path(&self) -> Option<&str> {
        self.reference.as_ref().and_then(|r| r.path.as_deref())
    }
}

/// Typed corpus manifest for the Prompt-Expander Benchmark.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptExpanderCorpus {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub corpus_name: String,
    #[serde(default)]
    pub description: String,
    pub items: Vec<PromptExpanderItem>,
}

fn default_schema_version() -> u32 {
    PROMPT_EXPANDER_SCHEMA_VERSION
}

impl PromptExpanderCorpus {
    /// Load and validate a corpus manifest from a JSON file.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path).map_err(|e| {
            EvalError::Manifest(format!("failed to read corpus {}: {e}", path.display()))
        })?;
        let corpus: Self = serde_json::from_str(&raw).map_err(|e| {
            EvalError::Manifest(format!("failed to parse corpus {}: {e}", path.display()))
        })?;
        corpus.validate()?;
        Ok(corpus)
    }

    /// Persist this corpus as formatted JSON.
    pub fn save_to_path(&self, path: &Path) -> Result<()> {
        self.validate()?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, serde_json::to_string_pretty(self)? + "\n")?;
        Ok(())
    }

    /// Validate unique safe item IDs and non-empty draft prompts.
    pub fn validate(&self) -> Result<()> {
        if self.corpus_name.trim().is_empty() {
            return Err(EvalError::Manifest("corpus_name must not be empty".into()));
        }
        let mut seen = BTreeSet::new();
        for item in &self.items {
            validate_target_label(&item.id).map_err(|e| {
                EvalError::Manifest(format!("invalid corpus item id `{}`: {e}", item.id))
            })?;
            if !seen.insert(item.id.as_str()) {
                return Err(EvalError::Manifest(format!(
                    "duplicate corpus item id `{}`",
                    item.id
                )));
            }
            if item.draft_prompt.trim().is_empty() {
                return Err(EvalError::Manifest(format!(
                    "corpus item `{}` has an empty draft_prompt",
                    item.id
                )));
            }
        }
        Ok(())
    }

    /// Filter items by optional categories and optional explicit item IDs.
    pub fn filter_items(
        &self,
        categories: Option<&[String]>,
        item_ids: Option<&[String]>,
    ) -> Vec<&PromptExpanderItem> {
        self.items
            .iter()
            .filter(|it| {
                let cat_ok = categories.is_none_or(|cats| {
                    cats.iter()
                        .any(|c| c.eq_ignore_ascii_case(it.category.as_str()))
                });
                let id_ok = item_ids.is_none_or(|ids| ids.iter().any(|id| id == &it.id));
                cat_ok && id_ok
            })
            .collect()
    }
}

/// Curated 21-item Prompt-Expander Benchmark corpus spanning all 7 prompt-expansion categories
/// with deterministic fixed seeds (`4201..=4221`).
pub fn default_prompt_expander_corpus() -> PromptExpanderCorpus {
    let ref_asset = |rel: &str| {
        Some(ReferenceAsset {
            path: Some(rel.to_owned()),
            url: None,
            sha256: None,
            width: None,
            height: None,
        })
    };

    let items = vec![
        // --- 1. Short Terse Drafts (T2I) ---
        PromptExpanderItem {
            id: "pe_terse_01_ramen_shop".to_owned(),
            track: EvalTrack::TextToImage,
            category: "terse_draft".to_owned(),
            draft_prompt: "rainy tokyo ramen alley at night, steam rising, cozy warm glow".to_owned(),
            intent_plain: "A rainy Tokyo ramen alley at night with rising steam and a cozy warm lantern glow.".to_owned(),
            reference: None,
            aspect_ratio: Some("16:9".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4201,
            is_human: false,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_checks: vec![
                "rain-slicked narrow Tokyo alley at night".to_owned(),
                "ramen shop stall with rising steam".to_owned(),
                "warm cozy glowing lanterns and reflections".to_owned(),
            ],
            dialect_tags: Vec::new(),
        },
        PromptExpanderItem {
            id: "pe_terse_02_clockwork_owl".to_owned(),
            track: EvalTrack::TextToImage,
            category: "terse_draft".to_owned(),
            draft_prompt: "brass clockwork owl perched on old library books".to_owned(),
            intent_plain: "An intricate brass clockwork owl perched on a stack of old leather-bound library books.".to_owned(),
            reference: None,
            aspect_ratio: Some("3:4".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4202,
            is_human: false,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_checks: vec![
                "mechanical owl built from brass gears and plates".to_owned(),
                "perched atop stacked antique library books".to_owned(),
            ],
            dialect_tags: Vec::new(),
        },
        PromptExpanderItem {
            id: "pe_terse_03_alpine_cabin".to_owned(),
            track: EvalTrack::TextToImage,
            category: "terse_draft".to_owned(),
            draft_prompt: "tiny wooden cabin on a misty alpine cliff at sunrise".to_owned(),
            intent_plain: "A tiny weathered wooden cabin perched on a misty alpine cliff illuminated by sunrise.".to_owned(),
            reference: None,
            aspect_ratio: Some("16:9".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4203,
            is_human: false,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_checks: vec![
                "small wooden cabin on steep alpine cliff edge".to_owned(),
                "mist in valley below with warm golden sunrise light".to_owned(),
            ],
            dialect_tags: Vec::new(),
        },
        // --- 2. Portrait / Character Identity (T2I + Subject Reference) ---
        PromptExpanderItem {
            id: "pe_portrait_01_artisan".to_owned(),
            track: EvalTrack::TextToImage,
            category: "portrait_identity".to_owned(),
            draft_prompt: "elderly ceramic artist in sunlit workshop, clay on hands, candid portrait".to_owned(),
            intent_plain: "A candid natural-light portrait of an elderly ceramic artist with clay-dusted hands inside a sunlit pottery workshop.".to_owned(),
            reference: None,
            aspect_ratio: Some("3:4".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4204,
            is_human: true,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_checks: vec![
                "elderly ceramic artisan with expressive natural skin texture".to_owned(),
                "clay residue visible on hands".to_owned(),
                "sunlit pottery workshop with shelves of vessels".to_owned(),
            ],
            dialect_tags: Vec::new(),
        },
        PromptExpanderItem {
            id: "pe_portrait_02_ref_desert".to_owned(),
            track: EvalTrack::ReferenceIdentity,
            category: "portrait_identity".to_owned(),
            draft_prompt: "<ref1> standing in a golden desert at sunset holding a steel sword".to_owned(),
            intent_plain: "The exact person from the reference image standing in a vast golden desert dune landscape at sunset, holding a steel sword in a new composed scene.".to_owned(),
            reference: ref_asset("images/ref/ref_01_human_woman_desert_sword.png"),
            aspect_ratio: Some("3:4".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4205,
            is_human: true,
            expect_scene_change: true,
            expected_text: Vec::new(),
            expected_checks: vec![
                "exact facial identity and red hair preserved from reference".to_owned(),
                "standing in golden desert dunes at sunset (not copying reference backdrop)".to_owned(),
                "holding a steel sword naturally".to_owned(),
            ],
            dialect_tags: Vec::new(),
        },
        PromptExpanderItem {
            id: "pe_portrait_03_ref_cafe".to_owned(),
            track: EvalTrack::ReferenceIdentity,
            category: "portrait_identity".to_owned(),
            draft_prompt: "<ref1> drinking coffee by a rainy cafe window".to_owned(),
            intent_plain: "The exact person from the reference image sitting beside a rain-streaked cafe window drinking coffee.".to_owned(),
            reference: ref_asset("images/ref/ref_03_human_man_coffeeshop.png"),
            aspect_ratio: Some("4:3".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4206,
            is_human: true,
            expect_scene_change: true,
            expected_text: Vec::new(),
            expected_checks: vec![
                "exact facial identity and beard preserved from reference".to_owned(),
                "drinking coffee beside a raindrop-covered cafe window".to_owned(),
            ],
            dialect_tags: Vec::new(),
        },
        // --- 3. Typography / Exact Text Rendering (OCR Verified) ---
        PromptExpanderItem {
            id: "pe_text_01_coffee_poster".to_owned(),
            track: EvalTrack::TextToImage,
            category: "typography_text".to_owned(),
            draft_prompt: "vintage travel poster saying \"MORNING ROAST\" and \"KYOTO 1968\" with a steaming pour-over kettle".to_owned(),
            intent_plain: "A vintage graphic travel poster reading \"MORNING ROAST\" and \"KYOTO 1968\" featuring a steaming pour-over coffee kettle.".to_owned(),
            reference: None,
            aspect_ratio: Some("3:4".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4207,
            is_human: false,
            expect_scene_change: false,
            expected_text: vec!["MORNING ROAST".to_owned(), "KYOTO 1968".to_owned()],
            expected_checks: vec![
                "exact legible title \"MORNING ROAST\"".to_owned(),
                "exact subtitle \"KYOTO 1968\"".to_owned(),
                "steaming pour-over kettle in vintage poster illustration style".to_owned(),
            ],
            dialect_tags: Vec::new(),
        },
        PromptExpanderItem {
            id: "pe_text_02_neon_arcade".to_owned(),
            track: EvalTrack::TextToImage,
            category: "typography_text".to_owned(),
            draft_prompt: "rainy cyberpunk storefront with glowing neon sign reading \"PIXEL PALACE\" above the door".to_owned(),
            intent_plain: "A rainy night storefront with a glowing neon sign reading \"PIXEL PALACE\" mounted above the doorway.".to_owned(),
            reference: None,
            aspect_ratio: Some("16:9".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4208,
            is_human: false,
            expect_scene_change: false,
            expected_text: vec!["PIXEL PALACE".to_owned()],
            expected_checks: vec![
                "glowing neon sign clearly spelled \"PIXEL PALACE\"".to_owned(),
                "wet pavement reflections on rainy cyberpunk street".to_owned(),
            ],
            dialect_tags: Vec::new(),
        },
        PromptExpanderItem {
            id: "pe_text_03_book_cover".to_owned(),
            track: EvalTrack::TextToImage,
            category: "typography_text".to_owned(),
            draft_prompt: "minimalist hardcover book cover titled \"THE SALT ATLAS\" by \"MARA VANCE\" with a brass compass".to_owned(),
            intent_plain: "A minimalist hardcover book cover titled \"THE SALT ATLAS\" by \"MARA VANCE\" featuring a brass compass motif.".to_owned(),
            reference: None,
            aspect_ratio: Some("3:4".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4209,
            is_human: false,
            expect_scene_change: false,
            expected_text: vec!["THE SALT ATLAS".to_owned(), "MARA VANCE".to_owned()],
            expected_checks: vec![
                "exact title \"THE SALT ATLAS\"".to_owned(),
                "exact author name \"MARA VANCE\"".to_owned(),
                "clean minimalist hardcover composition with brass compass".to_owned(),
            ],
            dialect_tags: Vec::new(),
        },
        // --- 4. Multi-Subject Spatial Layout & Attribute Binding ---
        PromptExpanderItem {
            id: "pe_spatial_01_three_mugs".to_owned(),
            track: EvalTrack::TextToImage,
            category: "multi_subject_spatial".to_owned(),
            draft_prompt: "a red ceramic mug on the left, a blue glass teapot in the center, and two green apples on the right on a walnut table".to_owned(),
            intent_plain: "On a walnut table from left to right: a red ceramic mug on the left, a blue glass teapot in the center, and exactly two green apples on the right.".to_owned(),
            reference: None,
            aspect_ratio: Some("16:9".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4210,
            is_human: false,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_checks: vec![
                "red ceramic mug on the left".to_owned(),
                "blue glass teapot in the center".to_owned(),
                "exactly two green apples on the right".to_owned(),
                "no color bleed across objects".to_owned(),
            ],
            dialect_tags: Vec::new(),
        },
        PromptExpanderItem {
            id: "pe_spatial_02_chess_cats".to_owned(),
            track: EvalTrack::TextToImage,
            category: "multi_subject_spatial".to_owned(),
            draft_prompt: "an orange tabby cat on the left playing chess against a black cat on the right in a cozy attic".to_owned(),
            intent_plain: "An orange tabby cat on the left side of a chessboard playing chess against a sleek black cat on the right inside a cozy attic.".to_owned(),
            reference: None,
            aspect_ratio: Some("4:3".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4211,
            is_human: false,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_checks: vec![
                "orange tabby cat positioned on the left".to_owned(),
                "black cat positioned on the right".to_owned(),
                "wooden chessboard with pieces between them in cozy attic".to_owned(),
            ],
            dialect_tags: Vec::new(),
        },
        PromptExpanderItem {
            id: "pe_spatial_03_bakery_counter".to_owned(),
            track: EvalTrack::TextToImage,
            category: "multi_subject_spatial".to_owned(),
            draft_prompt: "a tall tiered lemon cake behind three chocolate croissants on a marble pastry counter with a brass bell in front".to_owned(),
            intent_plain: "Depth-layered bakery counter: a brass bell in front, three chocolate croissants in the middle, and a tall tiered lemon cake behind them on marble.".to_owned(),
            reference: None,
            aspect_ratio: Some("4:3".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4212,
            is_human: false,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_checks: vec![
                "tall tiered lemon cake in the back".to_owned(),
                "exactly three chocolate croissants in front of cake".to_owned(),
                "small brass service bell in foreground on marble counter".to_owned(),
            ],
            dialect_tags: Vec::new(),
        },
        // --- 5. Image Editing (`<edit:ref1>`) ---
        PromptExpanderItem {
            id: "pe_edit_01_sunset_beach".to_owned(),
            track: EvalTrack::ImageEdit,
            category: "image_edit".to_owned(),
            draft_prompt: "change the background of <edit:ref1> to a warm sunset beach".to_owned(),
            intent_plain: "Replace only the background of the original image with a warm sunset ocean beach while preserving the foreground subject's pose, identity, and details.".to_owned(),
            reference: ref_asset("images/edit/edit_01_bg_beach_sunset.png"),
            aspect_ratio: Some("3:4".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4213,
            is_human: false,
            expect_scene_change: true,
            expected_text: Vec::new(),
            expected_checks: vec![
                "background replaced with warm sunset beach".to_owned(),
                "foreground subject identity, framing, and details preserved".to_owned(),
            ],
            dialect_tags: Vec::new(),
        },
        PromptExpanderItem {
            id: "pe_edit_02_crimson_jacket".to_owned(),
            track: EvalTrack::ImageEdit,
            category: "image_edit".to_owned(),
            draft_prompt: "change the jacket on <edit:ref1> to a weathered crimson leather jacket, keep everything else the same".to_owned(),
            intent_plain: "Replace only the subject's jacket with a weathered crimson leather jacket while keeping face, pose, framing, and background unchanged.".to_owned(),
            reference: ref_asset("images/ref/ref_06_human_kb_puffer_city.png"),
            aspect_ratio: Some("3:4".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4214,
            is_human: true,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_checks: vec![
                "jacket changed to weathered crimson leather".to_owned(),
                "face identity, pose, and surrounding background preserved".to_owned(),
            ],
            dialect_tags: Vec::new(),
        },
        PromptExpanderItem {
            id: "pe_edit_03_golden_relight".to_owned(),
            track: EvalTrack::ImageEdit,
            category: "image_edit".to_owned(),
            draft_prompt: "relight <edit:ref1> with dramatic warm golden hour window light and soft shadows".to_owned(),
            intent_plain: "Relight the original scene with warm golden hour directional window light and soft shadows while keeping subject identity, pose, and objects intact.".to_owned(),
            reference: ref_asset("images/ref/ref_03_human_man_coffeeshop.png"),
            aspect_ratio: Some("4:3".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4215,
            is_human: true,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_checks: vec![
                "warm golden hour directional lighting and shadows applied".to_owned(),
                "person identity, pose, and scene layout preserved".to_owned(),
            ],
            dialect_tags: Vec::new(),
        },
        // --- 6. Video Motion + Camera + Audio (`minimax-h3`, `ltx-2.5`) ---
        PromptExpanderItem {
            id: "pe_video_01_t2va_forge".to_owned(),
            track: EvalTrack::VideoGeneration,
            category: "video_motion_audio".to_owned(),
            draft_prompt: "blacksmith hammers glowing red sword on anvil, sparks flying, slow push in, ringing steel and crackling fire".to_owned(),
            intent_plain: "A blacksmith hammering a glowing red-hot sword blade on an anvil with flying sparks, slow camera push-in, and synchronized ringing steel and crackling forge fire audio.".to_owned(),
            reference: None,
            aspect_ratio: Some("16:9".to_owned()),
            duration_s: Some(5),
            expect_audio: true,
            seed: 4216,
            is_human: true,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_checks: vec![
                "rhythmic hammer strikes on glowing blade with bright flying sparks".to_owned(),
                "smooth slow push-in camera movement".to_owned(),
                "metallic anvil clangs and crackling fire audio".to_owned(),
            ],
            dialect_tags: Vec::new(),
        },
        PromptExpanderItem {
            id: "pe_video_02_t2va_train".to_owned(),
            track: EvalTrack::VideoGeneration,
            category: "video_motion_audio".to_owned(),
            draft_prompt: "steam train crossing a stone viaduct over misty mountains at dawn, aerial tracking shot, rhythmic chugging and distant whistle".to_owned(),
            intent_plain: "A vintage steam locomotive crossing a tall stone arch viaduct above misty mountains at dawn, smooth aerial tracking shot, rhythmic chugging steam and distant train whistle.".to_owned(),
            reference: None,
            aspect_ratio: Some("16:9".to_owned()),
            duration_s: Some(5),
            expect_audio: true,
            seed: 4217,
            is_human: false,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_checks: vec![
                "steam locomotive billowing white plume across stone viaduct".to_owned(),
                "steady aerial tracking camera movement over misty valley".to_owned(),
                "rhythmic chugging and distant whistle soundscape".to_owned(),
            ],
            dialect_tags: Vec::new(),
        },
        PromptExpanderItem {
            id: "pe_video_03_ref2va_cliff".to_owned(),
            track: EvalTrack::VideoGeneration,
            category: "video_motion_audio".to_owned(),
            draft_prompt: "<ref1> walks along a windswept coastal cliff looking out to sea, slow dolly orbit, crashing waves and howling wind".to_owned(),
            intent_plain: "The reference person walking along a windswept rocky coastal cliff gazing out over the ocean, slow dolly orbit camera, with crashing ocean waves and wind audio.".to_owned(),
            reference: ref_asset("images/ref/ref_01_human_woman_desert_sword.png"),
            aspect_ratio: Some("16:9".to_owned()),
            duration_s: Some(5),
            expect_audio: true,
            seed: 4218,
            is_human: true,
            expect_scene_change: true,
            expected_text: Vec::new(),
            expected_checks: vec![
                "subject identity preserved in continuous walking motion".to_owned(),
                "windblown hair and clothing on rocky coastal cliff".to_owned(),
                "smooth slow dolly orbit with waves and wind audio".to_owned(),
            ],
            dialect_tags: Vec::new(),
        },
        // --- 7. SDXL Dialect Prompts (Pony / Illustrious / NoobAI / Photoreal) ---
        PromptExpanderItem {
            id: "pe_sdxl_01_cyber_samurai".to_owned(),
            track: EvalTrack::TextToImage,
            category: "sdxl_dialect".to_owned(),
            draft_prompt: "cyberpunk fox spirit samurai on a neon rooftop in the rain, anime style".to_owned(),
            intent_plain: "An anime illustration of a cyberpunk fox-spirit samurai standing on a rain-soaked neon rooftop at night.".to_owned(),
            reference: None,
            aspect_ratio: Some("3:4".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4219,
            is_human: true,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_checks: vec![
                "fox-eared anime samurai in cyberpunk armor".to_owned(),
                "neon city rooftop in rain".to_owned(),
                "clean anime linework and dramatic lighting".to_owned(),
            ],
            dialect_tags: vec!["dialect-pony".to_owned()],
        },
        PromptExpanderItem {
            id: "pe_sdxl_02_starlight_mage".to_owned(),
            track: EvalTrack::TextToImage,
            category: "sdxl_dialect".to_owned(),
            draft_prompt: "silver-haired celestial witch casting glowing runes in a crystal observatory, detailed anime illustration".to_owned(),
            intent_plain: "A detailed anime illustration of a silver-haired celestial witch casting glowing starlight runes inside a domed crystal observatory.".to_owned(),
            reference: None,
            aspect_ratio: Some("3:4".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4220,
            is_human: true,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_checks: vec![
                "silver-haired anime witch with glowing floating runes".to_owned(),
                "starry crystal observatory background".to_owned(),
            ],
            dialect_tags: vec!["dialect-illustrious".to_owned()],
        },
        PromptExpanderItem {
            id: "pe_sdxl_03_mecha_hangar".to_owned(),
            track: EvalTrack::TextToImage,
            category: "sdxl_dialect".to_owned(),
            draft_prompt: "female pilot standing beside a giant weathered white mecha inside a sunlit hangar, crisp anime key visual".to_owned(),
            intent_plain: "A crisp anime key visual of a female pilot standing beside a towering weathered white mecha inside a sunlit industrial hangar.".to_owned(),
            reference: None,
            aspect_ratio: Some("16:9".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4221,
            is_human: true,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_checks: vec![
                "female pilot in flight suit in foreground".to_owned(),
                "towering weathered white mecha in sunlit hangar".to_owned(),
            ],
            dialect_tags: vec!["dialect-noobai".to_owned()],
        },
    ];

    PromptExpanderCorpus {
        schema_version: PROMPT_EXPANDER_SCHEMA_VERSION,
        corpus_name: "cozy-prompt-expander-bench-v1".to_owned(),
        description: "Curated 21-item 3-arm Prompt-Expander Benchmark corpus (#4457) spanning terse drafts, portrait/character identity, exact typography/OCR, multi-subject spatial layout, <edit:name> editing, MiniMax-H3 video motion+audio, and SDXL dialects.".to_owned(),
        items,
    }
}

// ============================================================================
// 5. Pluggable Arm 3 Prompt Rewriter Backends
// ============================================================================

/// Input payload handed to a [`PromptRewriterBackend`] for Arm 3 prompt rewriting.
#[derive(Debug, Clone)]
pub struct RewriteCallRequest {
    pub tool_target: String,
    pub model_name: String,
    pub model_override: Option<String>,
    pub model_tags: Vec<String>,
    pub raw_prompt: String,
    pub system_prompt: String,
    pub user_prompt: String,
    pub profile: RewriteProfileSpec,
    pub aspect_ratio: Option<String>,
    pub reference_image: Option<PathBuf>,
    pub seed: u64,
}

/// Output returned by a [`PromptRewriterBackend`].
#[derive(Debug, Clone, PartialEq)]
pub struct RewriteCallOutput {
    pub rewritten_prompt: String,
    pub latency_ms: u64,
    pub profile_id: String,
    pub raw_response: String,
}

/// Pluggable backend for Arm 3 universal prompt rewriting (`qwen4/ask`, OpenAI HTTP, or Calcifer
/// `/v1/projects/{id}/rewrite` SSE).
pub trait PromptRewriterBackend: Send + Sync {
    /// Human-readable backend identifier recorded in the benchmark report.
    fn name(&self) -> &str;

    /// Rewrite a single raw draft prompt and return the cleaned expanded prompt + latency (ms).
    fn rewrite(&self, req: &RewriteCallRequest) -> Result<RewriteCallOutput>;
}

impl<R: PromptRewriterBackend + ?Sized> PromptRewriterBackend for &R {
    fn name(&self) -> &str {
        (**self).name()
    }

    fn rewrite(&self, req: &RewriteCallRequest) -> Result<RewriteCallOutput> {
        (**self).rewrite(req)
    }
}

impl<R: PromptRewriterBackend + ?Sized> PromptRewriterBackend for Box<R> {
    fn name(&self) -> &str {
        (**self).name()
    }

    fn rewrite(&self, req: &RewriteCallRequest) -> Result<RewriteCallOutput> {
        (**self).rewrite(req)
    }
}

/// Native Cozy CLI rewriter invoking `cozy run qwen4/ask` on a warm GPU machine with
/// `4-bit q4_k_m openuncensored/qwen4-35b-a3b-uncensored@0.2.0`.
#[derive(Debug, Clone)]
pub struct CozyRunRewriter {
    pub cozy_bin: PathBuf,
    pub machine: String,
    pub target: String,
    pub model_ref: String,
    pub lane: Option<String>,
    pub project_dir: PathBuf,
    pub timeout_secs: u64,
    label: String,
}

impl CozyRunRewriter {
    /// Construct a `CozyRunRewriter` targeting `qwen4/ask` with `openuncensored/qwen4-35b-a3b-uncensored@0.2.0`.
    pub fn new(
        cozy_bin: impl Into<PathBuf>,
        machine: impl Into<String>,
        target: impl Into<String>,
        model_ref: impl Into<String>,
        lane: Option<String>,
        project_dir: impl Into<PathBuf>,
    ) -> Self {
        let cozy_bin = cozy_bin.into();
        let machine = machine.into();
        let target_raw = target.into();
        let target = if target_raw.trim().is_empty() {
            DEFAULT_REWRITER_TARGET.to_owned()
        } else {
            target_raw.trim().to_owned()
        };
        let model_raw = model_ref.into();
        let model_ref = if model_raw.trim().is_empty() {
            DEFAULT_REWRITER_MODEL.to_owned()
        } else {
            model_raw.trim().to_owned()
        };
        let lane = lane.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty());
        let lane_suffix = lane
            .as_deref()
            .map(|l| format!(":{l}"))
            .unwrap_or_default();
        let label = format!("cozy-run:{target}({model_ref}{lane_suffix})@{machine}");
        Self {
            cozy_bin,
            machine,
            target,
            model_ref,
            lane,
            project_dir: project_dir.into(),
            timeout_secs: 180,
            label,
        }
    }

    /// Build the exact `cozy run` argv for one Arm 3 rewrite invocation.
    pub fn build_command(&self, resolved_bin: &str, request_path: &Path) -> Vec<String> {
        let mut cmd = vec![
            resolved_bin.to_owned(),
            "run".to_owned(),
            self.target.clone(),
            "--input".to_owned(),
            request_path.to_string_lossy().into_owned(),
            "--json".to_owned(),
            "-y".to_owned(),
        ];
        if !self.machine.trim().is_empty() {
            cmd.push("--on".to_owned());
            cmd.push(self.machine.trim().to_owned());
        }
        if !self.model_ref.trim().is_empty() {
            cmd.push("--model".to_owned());
            cmd.push(format!("model={}", self.model_ref.trim()));
        }
        if let Some(ref l) = self.lane
            && !l.trim().is_empty()
        {
            cmd.push("--lane".to_owned());
            cmd.push(l.trim().to_owned());
        }
        cmd
    }
}

impl PromptRewriterBackend for CozyRunRewriter {
    fn name(&self) -> &str {
        &self.label
    }

    fn rewrite(&self, req: &RewriteCallRequest) -> Result<RewriteCallOutput> {
        validate_vlm_target(&self.target)?;
        if !self.machine.trim().is_empty() {
            validate_vlm_machine(&self.machine)?;
        }
        let cozy_bin_str = self.cozy_bin.to_string_lossy();
        ensure_isolated_project(&self.project_dir, &cozy_bin_str, false)?;
        let resolved_bin = resolve_cozy_bin(&cozy_bin_str)?;

        let tmp = tempfile::Builder::new()
            .prefix("cozy_eval_pe_rewrite_")
            .tempdir()?;

        let mut images = Vec::new();
        if let Some(ref img_path) = req.reference_image
            && img_path.is_file()
        {
            let abs = img_path
                .canonicalize()
                .unwrap_or_else(|_| img_path.clone());
            images.push(Value::String(abs.to_string_lossy().into_owned()));
        }

        let mut payload = Map::new();
        payload.insert("prompt".to_owned(), Value::String(req.user_prompt.clone()));
        payload.insert("system".to_owned(), Value::String(req.system_prompt.clone()));
        if !images.is_empty() {
            payload.insert("images".to_owned(), Value::Array(images));
        }
        payload.insert("thinking".to_owned(), Value::Bool(false));
        payload.insert(
            "max_tokens".to_owned(),
            json!(req.profile.max_tokens.clamp(1, 16384)),
        );
        payload.insert(
            "temperature".to_owned(),
            json!(f64::from(req.profile.temperature.clamp(0.0, 2.0))),
        );
        payload.insert("seed".to_owned(), json!(req.seed));

        let req_path = tmp.path().join("rewrite_request.json");
        fs::write(&req_path, serde_json::to_string_pretty(&payload)? + "\n")?;
        let abs_req = req_path.canonicalize().unwrap_or(req_path);
        let argv = self.build_command(&resolved_bin, &abs_req);

        let t0 = Instant::now();
        let (exit_code, stdout, stderr, timed_out) = run_command_with_timeout(
            &argv,
            &self.project_dir,
            Duration::from_secs(self.timeout_secs.max(1)),
        )?;
        let latency_ms = t0.elapsed().as_millis() as u64;

        if timed_out {
            return Err(EvalError::Runner(format!(
                "Arm 3 rewriter `{}` timed out after {}s",
                self.target, self.timeout_secs
            )));
        }
        if exit_code != Some(0) {
            return Err(EvalError::Runner(format!(
                "Arm 3 rewriter `{}` exited with {:?}; stderr: {}",
                self.target,
                exit_code,
                truncate_chars(stderr.trim(), 300)
            )));
        }
        let texts = parse_cozy_run_texts(&stdout, 1)?;
        let raw_text = texts.into_iter().next().unwrap_or_default();
        let cleaned = clean_rewritten_prompt(&raw_text);
        if cleaned.is_empty() {
            return Err(EvalError::Runner(
                "Arm 3 rewriter returned an empty rewritten prompt".into(),
            ));
        }

        Ok(RewriteCallOutput {
            rewritten_prompt: cleaned,
            latency_ms,
            profile_id: req.profile.id.clone(),
            raw_response: truncate_chars(&raw_text, 2000),
        })
    }
}

/// OpenAI-compatible HTTP rewriter (`POST <base_url>/chat/completions`, e.g. local `cozy-llama`
/// HTTP server or vLLM hosting `openuncensored/qwen4-35b-a3b-uncensored`).
#[derive(Debug, Clone)]
pub struct OpenAiHttpRewriter {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub timeout_secs: u64,
    label: String,
}

impl OpenAiHttpRewriter {
    pub fn new(
        base_url: impl Into<String>,
        model: impl Into<String>,
        api_key: Option<String>,
    ) -> Self {
        let base_url = base_url.into().trim_end_matches('/').to_owned();
        let model = model.into();
        let label = format!("http-rewriter:{model}@{base_url}");
        Self {
            base_url,
            model,
            api_key,
            timeout_secs: 120,
            label,
        }
    }
}

impl PromptRewriterBackend for OpenAiHttpRewriter {
    fn name(&self) -> &str {
        &self.label
    }

    fn rewrite(&self, req: &RewriteCallRequest) -> Result<RewriteCallOutput> {
        let user_content = if let Some(ref img_path) = req.reference_image
            && img_path.is_file()
        {
            let (w, h, data) = decode_image_file_rgb(img_path)?;
            let rgb = RgbImage::new(w as usize, h as usize, data)?;
            let resized = resize_for_vlm(&rgb, DEFAULT_VLM_MAX_SIDE)?;
            let png = encode_png_rgb(&resized.data, resized.width as u32, resized.height as u32)?;
            let b64 = base64::engine::general_purpose::STANDARD.encode(png);
            json!([
                {
                    "type": "image_url",
                    "image_url": { "url": format!("data:image/png;base64,{b64}") }
                },
                {
                    "type": "text",
                    "text": req.user_prompt
                }
            ])
        } else {
            Value::String(req.user_prompt.clone())
        };

        let url = format!("{}/chat/completions", self.base_url);
        let body = json!({
            "model": self.model,
            "temperature": req.profile.temperature,
            "max_tokens": req.profile.max_tokens,
            "seed": req.seed,
            "messages": [
                { "role": "system", "content": req.system_prompt },
                { "role": "user", "content": user_content }
            ]
        });

        let timeout = Duration::from_secs(self.timeout_secs.max(1));
        let api_key = self.api_key.clone();
        let t0 = Instant::now();
        let run_http = move || -> Result<String> {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| EvalError::Runner(format!("tokio runtime init failed: {e}")))?;
            rt.block_on(async move {
                let client = reqwest::Client::builder()
                    .timeout(timeout)
                    .build()
                    .map_err(|e| EvalError::Runner(format!("http client init failed: {e}")))?;
                let mut builder = client.post(&url).json(&body);
                if let Some(key) = api_key
                    && !key.is_empty()
                {
                    builder = builder.bearer_auth(key);
                }
                let resp = builder.send().await.map_err(|e| {
                    EvalError::Runner(format!("HTTP rewriter request to {url} failed: {e}"))
                })?;
                let status = resp.status();
                let text = resp.text().await.map_err(|e| {
                    EvalError::Runner(format!("failed to read HTTP rewriter response: {e}"))
                })?;
                if !status.is_success() {
                    return Err(EvalError::Runner(format!(
                        "HTTP rewriter returned {status}: {}",
                        truncate_chars(&text, 300)
                    )));
                }
                let parsed: Value = serde_json::from_str(&text).map_err(|e| {
                    EvalError::Runner(format!("invalid JSON from HTTP rewriter: {e}"))
                })?;
                parsed
                    .pointer("/choices/0/message/content")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .ok_or_else(|| {
                        EvalError::Runner(format!(
                            "HTTP rewriter response missing /choices/0/message/content: {}",
                            truncate_chars(&text, 240)
                        ))
                    })
            })
        };

        let raw_text = if tokio::runtime::Handle::try_current().is_ok() {
            std::thread::spawn(run_http)
                .join()
                .map_err(|_| EvalError::Runner("HTTP rewriter thread panicked".into()))??
        } else {
            run_http()?
        };
        let latency_ms = t0.elapsed().as_millis() as u64;
        let cleaned = clean_rewritten_prompt(&raw_text);
        if cleaned.is_empty() {
            return Err(EvalError::Runner(
                "HTTP rewriter returned an empty prompt".into(),
            ));
        }
        Ok(RewriteCallOutput {
            rewritten_prompt: cleaned,
            latency_ms,
            profile_id: req.profile.id.clone(),
            raw_response: truncate_chars(&raw_text, 2000),
        })
    }
}

/// Live Calcifer SSE rewriter calling `POST <calcifer_url>/v1/projects/<project_id>/rewrite`
/// directly so benchmarks can exercise Calcifer's exact in-process `rewrite.rs` handler.
#[derive(Debug, Clone)]
pub struct CalciferRewriteHttpClient {
    pub calcifer_url: String,
    pub project_id: String,
    pub timeout_secs: u64,
    label: String,
}

impl CalciferRewriteHttpClient {
    pub fn new(calcifer_url: impl Into<String>, project_id: impl Into<String>) -> Self {
        let calcifer_url = calcifer_url.into().trim_end_matches('/').to_owned();
        let project_id = project_id.into().trim().to_owned();
        let label = format!("calcifer-rewrite:{calcifer_url}/v1/projects/{project_id}/rewrite");
        Self {
            calcifer_url,
            project_id,
            timeout_secs: 120,
            label,
        }
    }
}

/// Parse Calcifer `POST /v1/projects/{id}/rewrite` SSE response body into `(text, profile_id)`.
pub fn parse_calcifer_rewrite_sse(body: &str) -> Result<(String, Option<String>)> {
    let mut current_event = String::new();
    let mut accumulated = String::new();
    let mut done_text: Option<String> = None;
    let mut done_profile: Option<String> = None;

    for raw_line in body.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            current_event.clear();
            continue;
        }
        if let Some(ev) = line.strip_prefix("event:") {
            current_event = ev.trim().to_owned();
            continue;
        }
        if let Some(data_raw) = line.strip_prefix("data:") {
            let data = data_raw.trim();
            if data.is_empty() {
                continue;
            }
            let Ok(val) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            match current_event.as_str() {
                "error" => {
                    let msg = val
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("calcifer rewrite error");
                    return Err(EvalError::Runner(format!("Calcifer rewrite error: {msg}")));
                }
                "delta" => {
                    if let Some(d) = val.get("delta").and_then(Value::as_str) {
                        accumulated.push_str(d);
                    }
                }
                "done" => {
                    if let Some(t) = val.get("text").and_then(Value::as_str) {
                        done_text = Some(t.to_owned());
                    }
                    if let Some(p) = val.get("profile").and_then(Value::as_str) {
                        done_profile = Some(p.to_owned());
                    }
                }
                _ => {
                    if let Some(t) = val.get("text").and_then(Value::as_str) {
                        done_text = Some(t.to_owned());
                    } else if let Some(d) = val.get("delta").and_then(Value::as_str) {
                        accumulated.push_str(d);
                    }
                }
            }
        }
    }

    let text = done_text.unwrap_or(accumulated);
    let cleaned = clean_rewritten_prompt(&text);
    if cleaned.is_empty() {
        return Err(EvalError::Runner(
            "Calcifer rewrite SSE response produced empty text".into(),
        ));
    }
    Ok((cleaned, done_profile))
}

impl PromptRewriterBackend for CalciferRewriteHttpClient {
    fn name(&self) -> &str {
        &self.label
    }

    fn rewrite(&self, req: &RewriteCallRequest) -> Result<RewriteCallOutput> {
        let url = format!(
            "{}/v1/projects/{}/rewrite",
            self.calcifer_url, self.project_id
        );
        let body = json!({
            "tool": req.tool_target,
            "model": req.model_override,
            "model_tags": req.model_tags,
            "prompt": req.raw_prompt,
            "mode": "auto",
            "aspect_ratio": req.aspect_ratio,
        });
        let timeout = Duration::from_secs(self.timeout_secs.max(1));
        let t0 = Instant::now();
        let run_http = move || -> Result<String> {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| EvalError::Runner(format!("tokio runtime init failed: {e}")))?;
            rt.block_on(async move {
                let client = reqwest::Client::builder()
                    .timeout(timeout)
                    .build()
                    .map_err(|e| EvalError::Runner(format!("http client init failed: {e}")))?;
                let resp = client.post(&url).json(&body).send().await.map_err(|e| {
                    EvalError::Runner(format!("Calcifer rewrite POST {url} failed: {e}"))
                })?;
                let status = resp.status();
                let text = resp.text().await.map_err(|e| {
                    EvalError::Runner(format!("failed to read Calcifer rewrite body: {e}"))
                })?;
                if !status.is_success() {
                    return Err(EvalError::Runner(format!(
                        "Calcifer rewrite returned {status}: {}",
                        truncate_chars(&text, 300)
                    )));
                }
                Ok(text)
            })
        };

        let raw_sse = if tokio::runtime::Handle::try_current().is_ok() {
            std::thread::spawn(run_http)
                .join()
                .map_err(|_| EvalError::Runner("Calcifer rewrite thread panicked".into()))??
        } else {
            run_http()?
        };
        let latency_ms = t0.elapsed().as_millis() as u64;
        let (cleaned, profile_opt) = parse_calcifer_rewrite_sse(&raw_sse)?;
        Ok(RewriteCallOutput {
            rewritten_prompt: cleaned,
            latency_ms,
            profile_id: profile_opt.unwrap_or_else(|| req.profile.id.clone()),
            raw_response: truncate_chars(&raw_sse, 2000),
        })
    }
}

// ============================================================================
// 6. Report Data Structures & Ordering Verdict (`Arm 3 > Arm 2 > Arm 1`)
// ============================================================================

/// Execution status of one arm for one `(model, item)` pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArmRunStatus {
    Ok,
    SkippedExisting,
    NotApplicable,
    SkippedMissingRef,
    DryRun,
    RewriteFailed,
    RenderFailed,
    Timeout,
    NoOutput,
}

impl ArmRunStatus {
    pub fn has_media(self) -> bool {
        matches!(self, Self::Ok | Self::SkippedExisting)
    }
}

/// Complete record for a single arm of one `(model, item)` evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmOutcome {
    pub arm: PromptExpanderArm,
    pub status: ArmRunStatus,
    /// Exact prompt text placed into the target model's request payload.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub prompt_sent: String,
    /// Final expanded prompt captured from Arm 2's `run.result.prompt` or Arm 3's rewriter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expanded_prompt: Option<String>,
    /// Rewrite profile ID applied in Arm 3 (or official PE checkpoint label in Arm 2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expander_label: Option<String>,
    /// Wall-clock rewrite latency in milliseconds (populated for Arm 3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rewrite_latency_ms: Option<u64>,
    /// Wall-clock target model render time in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_elapsed_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_image: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_video: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_size: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contracts: Option<PromptContractChecks>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal: Option<ImageSignalStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copy_paste: Option<CopyPasteReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video: Option<VideoQualityMetrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vlm: Option<VieScore>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ocr: Option<OcrItemResult>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub error: String,
}

impl ArmOutcome {
    fn not_applicable(arm: PromptExpanderArm, reason: &str) -> Self {
        Self {
            arm,
            status: ArmRunStatus::NotApplicable,
            prompt_sent: String::new(),
            expanded_prompt: None,
            expander_label: None,
            rewrite_latency_ms: None,
            render_elapsed_s: None,
            output_image: None,
            output_video: None,
            output_size: None,
            contracts: None,
            signal: None,
            copy_paste: None,
            video: None,
            vlm: None,
            ocr: None,
            error: reason.to_owned(),
        }
    }
}

/// Deterministic anonymized A/B/C slot assignment for unbiased human inspection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlindSlotMapping {
    pub slot_a: PromptExpanderArm,
    pub slot_b: PromptExpanderArm,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_c: Option<PromptExpanderArm>,
}

/// Compute a 100% deterministic SHA-256-seeded blind permutation of the active arms for
/// `(seed, model, item_id)` so human A/B/C visual inspection has zero confirmation bias.
pub fn deterministic_blind_order(
    seed: u64,
    model: &str,
    item_id: &str,
    has_arm2: bool,
) -> BlindSlotMapping {
    let mut hasher = Sha256::new();
    hasher.update(seed.to_le_bytes());
    hasher.update(b"|");
    hasher.update(model.as_bytes());
    hasher.update(b"|");
    hasher.update(item_id.as_bytes());
    let digest = hasher.finalize();
    let h = u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ]);

    if has_arm2 {
        const PERMS: [[PromptExpanderArm; 3]; 6] = [
            [
                PromptExpanderArm::Raw,
                PromptExpanderArm::OfficialPe,
                PromptExpanderArm::UniversalQwen4,
            ],
            [
                PromptExpanderArm::Raw,
                PromptExpanderArm::UniversalQwen4,
                PromptExpanderArm::OfficialPe,
            ],
            [
                PromptExpanderArm::OfficialPe,
                PromptExpanderArm::Raw,
                PromptExpanderArm::UniversalQwen4,
            ],
            [
                PromptExpanderArm::OfficialPe,
                PromptExpanderArm::UniversalQwen4,
                PromptExpanderArm::Raw,
            ],
            [
                PromptExpanderArm::UniversalQwen4,
                PromptExpanderArm::Raw,
                PromptExpanderArm::OfficialPe,
            ],
            [
                PromptExpanderArm::UniversalQwen4,
                PromptExpanderArm::OfficialPe,
                PromptExpanderArm::Raw,
            ],
        ];
        let p = PERMS[(h as usize) % PERMS.len()];
        BlindSlotMapping {
            slot_a: p[0],
            slot_b: p[1],
            slot_c: Some(p[2]),
        }
    } else if h.is_multiple_of(2) {
        BlindSlotMapping {
            slot_a: PromptExpanderArm::Raw,
            slot_b: PromptExpanderArm::UniversalQwen4,
            slot_c: None,
        }
    } else {
        BlindSlotMapping {
            slot_a: PromptExpanderArm::UniversalQwen4,
            slot_b: PromptExpanderArm::Raw,
            slot_c: None,
        }
    }
}

/// Complete side-by-side 3-arm comparison record for one `(model, item)` pair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ItemComparisonRecord {
    pub model: String,
    pub target: String,
    pub item_id: String,
    pub track: EvalTrack,
    pub category: String,
    pub seed: u64,
    pub raw_draft: String,
    pub intent_plain: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_image: Option<String>,
    pub has_official_pe: bool,
    pub arm1_raw: ArmOutcome,
    pub arm2_official_pe: ArmOutcome,
    pub arm3_universal_qwen4: ArmOutcome,
    pub blind_mapping: BlindSlotMapping,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blind_strip_path: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pairwise_matches: Vec<ArenaMatchRecord>,
}

/// Aggregated statistics for one arm across a model or across the full benchmark.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ArmSummaryStats {
    pub arm: String,
    pub items_total: usize,
    pub items_rendered: usize,
    pub items_judged: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_vlm_sc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_vlm_pq: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_vlm_overall: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_ocr_exact: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_ocr_levenshtein: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_rewrite_latency_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_render_elapsed_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mention_preservation_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quote_preservation_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dialect_compliance_rate: Option<f64>,
    pub copy_paste_count: usize,
}

/// Target ordering verification verdict (`Arm 3 > Arm 2 > Arm 1` for 3-arm models,
/// `Arm 3 > Arm 1` for 2-arm models).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrderingVerdict {
    /// Target ordering confirmed (`3 > 2 > 1` or `3 > 1`).
    Confirmed,
    /// Arm 3 beats Arm 1 (or ties/beats Arm 2 on one axis) without full strict ordering.
    Partial,
    /// Ordering failed (Arm 3 did not beat Arm 2 or Arm 1).
    Failed,
    /// Not yet judged (`--skip-judge` or `--dry-run`).
    Unjudged,
}

impl OrderingVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Confirmed => "CONFIRMED",
            Self::Partial => "PARTIAL",
            Self::Failed => "FAILED",
            Self::Unjudged => "UNJUDGED",
        }
    }
}

/// Per-model 3-arm (or 2-arm) scorecard & win-rate matrix summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelComparisonSummary {
    pub model: String,
    pub target: String,
    pub has_official_pe: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub official_pe_label: Option<String>,
    pub arm_stats: BTreeMap<String, ArmSummaryStats>,
    pub pairwise_matrix: BTreeMap<String, BTreeMap<String, PairwiseStats>>,
    pub elo_ratings: Vec<ArenaModelRating>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub win_rate_3_vs_2: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub win_rate_3_vs_1: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub win_rate_2_vs_1: Option<f64>,
    pub ordering_verdict: OrderingVerdict,
    pub ordering_notes: String,
}

/// Complete Prompt-Expander Benchmark report written to `prompt_expander_report.json` and rendered
/// to `prompt_expander_report.html` and `prompt_expander_report.md`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptExpanderReport {
    pub schema_version: u32,
    pub timestamp_utc: String,
    pub corpus_name: String,
    pub git_sha: String,
    pub machine: String,
    pub gpu_model: String,
    pub rewriter_backend: String,
    pub vlm_judge: String,
    pub vlm_preset: VlmRubricPreset,
    pub swap_debiasing: bool,
    pub overall_arm_stats: BTreeMap<String, ArmSummaryStats>,
    pub overall_pairwise_matrix: BTreeMap<String, BTreeMap<String, PairwiseStats>>,
    pub overall_elo_ratings: Vec<ArenaModelRating>,
    pub overall_ordering_verdict: OrderingVerdict,
    pub overall_ordering_notes: String,
    pub models: Vec<ModelComparisonSummary>,
    pub records: Vec<ItemComparisonRecord>,
}

// ============================================================================
// 7. Aggregation, Win-Rate Matrix & `Arm 3 > Arm 2 > Arm 1` Verifier
// ============================================================================

fn summarize_arm(arm: PromptExpanderArm, outcomes: &[&ArmOutcome]) -> ArmSummaryStats {
    let mut rendered = 0usize;
    let mut judged = 0usize;
    let mut scs = Vec::new();
    let mut pqs = Vec::new();
    let mut overalls = Vec::new();
    let mut ocr_exacts = Vec::new();
    let mut ocr_levs = Vec::new();
    let mut rw_ms = Vec::new();
    let mut render_s = Vec::new();
    let mut mention_total = 0usize;
    let mut mention_ok = 0usize;
    let mut quote_total = 0usize;
    let mut quote_ok = 0usize;
    let mut dialect_total = 0usize;
    let mut dialect_ok = 0usize;
    let mut copy_paste_count = 0usize;

    for o in outcomes {
        if o.status == ArmRunStatus::NotApplicable {
            continue;
        }
        if o.status.has_media() {
            rendered += 1;
        }
        if let Some(ms) = o.rewrite_latency_ms {
            rw_ms.push(ms as f64);
        }
        if let Some(s) = o.render_elapsed_s {
            render_s.push(s);
        }
        if let Some(ref c) = o.contracts {
            if !c.mention_tokens_expected.is_empty() {
                mention_total += 1;
                if c.mentions_preserved {
                    mention_ok += 1;
                }
            }
            if !c.quoted_literals_expected.is_empty() {
                quote_total += 1;
                if c.quoted_literals_preserved {
                    quote_ok += 1;
                }
            }
            if let Some(ok) = c.dialect_compliant {
                dialect_total += 1;
                if ok {
                    dialect_ok += 1;
                }
            }
        }
        if let Some(ref vlm) = o.vlm {
            judged += 1;
            scs.push(vlm.sc);
            pqs.push(vlm.pq);
            overalls.push(vlm.overall);
            if vlm.copy_paste_detected {
                copy_paste_count += 1;
            }
        } else if o
            .copy_paste
            .as_ref()
            .is_some_and(|c| c.verbatim_copy_suspected)
        {
            copy_paste_count += 1;
        }
        if let Some(ref ocr) = o.ocr {
            ocr_exacts.push(ocr.exact_match_accuracy);
            ocr_levs.push(ocr.normalized_levenshtein);
        }
    }

    let items_total = outcomes
        .iter()
        .filter(|o| o.status != ArmRunStatus::NotApplicable)
        .count();

    ArmSummaryStats {
        arm: arm.as_str().to_owned(),
        items_total,
        items_rendered: rendered,
        items_judged: judged,
        mean_vlm_sc: mean_opt(&scs).map(round2),
        mean_vlm_pq: mean_opt(&pqs).map(round2),
        mean_vlm_overall: mean_opt(&overalls).map(round2),
        mean_ocr_exact: mean_opt(&ocr_exacts),
        mean_ocr_levenshtein: mean_opt(&ocr_levs),
        mean_rewrite_latency_ms: mean_opt(&rw_ms).map(round2),
        mean_render_elapsed_s: mean_opt(&render_s).map(round2),
        mention_preservation_rate: (mention_total > 0)
            .then(|| round4((mention_ok as f64) / (mention_total as f64))),
        quote_preservation_rate: (quote_total > 0)
            .then(|| round4((quote_ok as f64) / (quote_total as f64))),
        dialect_compliance_rate: (dialect_total > 0)
            .then(|| round4((dialect_ok as f64) / (dialect_total as f64))),
        copy_paste_count,
    }
}

fn build_arm_pairwise_matrix(
    active_arms: &[PromptExpanderArm],
    matches: &[ArenaMatchRecord],
) -> Result<(
    BTreeMap<String, BTreeMap<String, PairwiseStats>>,
    Vec<ArenaModelRating>,
)> {
    let arm_keys: Vec<String> = active_arms.iter().map(|a| a.as_str().to_owned()).collect();
    let mut matrix: BTreeMap<String, BTreeMap<String, PairwiseStats>> = BTreeMap::new();
    for a in &arm_keys {
        let mut row = BTreeMap::new();
        for b in &arm_keys {
            if a != b {
                row.insert(b.clone(), PairwiseStats::default());
            }
        }
        matrix.insert(a.clone(), row);
    }

    for rec in matches {
        if rec.model_a == rec.model_b
            || !matrix.contains_key(&rec.model_a)
            || !matrix.contains_key(&rec.model_b)
        {
            continue;
        }
        match rec.outcome {
            ArenaOutcome::WinA => {
                if let Some(ab) = matrix.get_mut(&rec.model_a).and_then(|r| r.get_mut(&rec.model_b))
                {
                    ab.wins += 1;
                    ab.total += 1;
                }
                if let Some(ba) = matrix.get_mut(&rec.model_b).and_then(|r| r.get_mut(&rec.model_a))
                {
                    ba.losses += 1;
                    ba.total += 1;
                }
            }
            ArenaOutcome::WinB => {
                if let Some(ab) = matrix.get_mut(&rec.model_a).and_then(|r| r.get_mut(&rec.model_b))
                {
                    ab.losses += 1;
                    ab.total += 1;
                }
                if let Some(ba) = matrix.get_mut(&rec.model_b).and_then(|r| r.get_mut(&rec.model_a))
                {
                    ba.wins += 1;
                    ba.total += 1;
                }
            }
            ArenaOutcome::Tie => {
                for (x, y) in [(&rec.model_a, &rec.model_b), (&rec.model_b, &rec.model_a)] {
                    if let Some(st) = matrix.get_mut(x).and_then(|r| r.get_mut(y)) {
                        st.ties += 1;
                        st.total += 1;
                    }
                }
            }
            ArenaOutcome::PositionBiasTie => {
                for (x, y) in [(&rec.model_a, &rec.model_b), (&rec.model_b, &rec.model_a)] {
                    if let Some(st) = matrix.get_mut(x).and_then(|r| r.get_mut(y)) {
                        st.position_bias_ties += 1;
                        st.total += 1;
                    }
                }
            }
        }
    }

    for row in matrix.values_mut() {
        for st in row.values_mut() {
            st.win_rate = if st.total > 0 {
                round4(
                    (st.wins as f64 + 0.5 * ((st.ties + st.position_bias_ties) as f64))
                        / (st.total as f64),
                )
            } else {
                0.0
            };
        }
    }

    let elos = compute_bradley_terry_elo(&arm_keys, matches)?;
    let mut ratings: Vec<ArenaModelRating> = arm_keys
        .iter()
        .map(|k| {
            let mut wins = 0usize;
            let mut losses = 0usize;
            let mut ties = 0usize;
            let mut bias_ties = 0usize;
            let mut total = 0usize;
            if let Some(row) = matrix.get(k) {
                for st in row.values() {
                    wins += st.wins;
                    losses += st.losses;
                    ties += st.ties;
                    bias_ties += st.position_bias_ties;
                    total += st.total;
                }
            }
            let win_rate = if total > 0 {
                round4((wins as f64 + 0.5 * ((ties + bias_ties) as f64)) / (total as f64))
            } else {
                0.0
            };
            ArenaModelRating {
                rank: 0,
                model: k.clone(),
                elo: elos.get(k).copied().unwrap_or(ARENA_ELO_ANCHOR),
                wins,
                losses,
                ties,
                position_bias_ties: bias_ties,
                total_matches: total,
                win_rate,
            }
        })
        .collect();

    ratings.sort_by(|a, b| {
        b.elo
            .total_cmp(&a.elo)
            .then_with(|| b.win_rate.total_cmp(&a.win_rate))
            .then_with(|| a.model.cmp(&b.model))
    });
    for (idx, r) in ratings.iter_mut().enumerate() {
        r.rank = idx + 1;
    }

    Ok((matrix, ratings))
}

fn pairwise_win_rate(
    matrix: &BTreeMap<String, BTreeMap<String, PairwiseStats>>,
    row: PromptExpanderArm,
    col: PromptExpanderArm,
) -> Option<f64> {
    let st = matrix.get(row.as_str())?.get(col.as_str())?;
    (st.total > 0).then_some(st.win_rate)
}

/// Evaluate whether the empirical results satisfy the `#4457` target ordering:
/// `Arm 3 > Arm 2 > Arm 1` (for 3-arm models) or `Arm 3 > Arm 1` (for 2-arm models).
pub fn evaluate_ordering_verdict(
    has_official_pe: bool,
    arm_stats: &BTreeMap<String, ArmSummaryStats>,
    win_rate_3_vs_2: Option<f64>,
    win_rate_3_vs_1: Option<f64>,
    win_rate_2_vs_1: Option<f64>,
) -> (OrderingVerdict, String) {
    let o1 = arm_stats
        .get(PromptExpanderArm::Raw.as_str())
        .and_then(|s| s.mean_vlm_overall);
    let o2 = arm_stats
        .get(PromptExpanderArm::OfficialPe.as_str())
        .and_then(|s| s.mean_vlm_overall);
    let o3 = arm_stats
        .get(PromptExpanderArm::UniversalQwen4.as_str())
        .and_then(|s| s.mean_vlm_overall);

    let has_pointwise = o1.is_some() && o3.is_some() && (!has_official_pe || o2.is_some());
    let has_pairwise = win_rate_3_vs_1.is_some()
        && (!has_official_pe || (win_rate_3_vs_2.is_some() && win_rate_2_vs_1.is_some()));

    if !has_pointwise && !has_pairwise {
        return (
            OrderingVerdict::Unjudged,
            "No VLM pointwise or pairwise scores recorded yet.".to_owned(),
        );
    }

    if has_official_pe {
        let pw_ok = match (o1, o2, o3) {
            (Some(v1), Some(v2), Some(v3)) => Some(v3 >= v2 && v2 >= v1 && v3 > v1),
            _ => None,
        };
        let pair_ok = match (win_rate_3_vs_2, win_rate_2_vs_1, win_rate_3_vs_1) {
            (Some(w32), Some(w21), Some(w31)) => Some(w32 >= 0.5 && w21 >= 0.5 && w31 > 0.5),
            _ => None,
        };
        let beats_raw = o3.zip(o1).is_some_and(|(v3, v1)| v3 > v1)
            || win_rate_3_vs_1.is_some_and(|w| w > 0.5);

        let verdict = match (pw_ok, pair_ok) {
            (Some(true), Some(true)) | (Some(true), None) | (None, Some(true)) => {
                OrderingVerdict::Confirmed
            }
            (Some(true), Some(false)) | (Some(false), Some(true)) => OrderingVerdict::Partial,
            _ if beats_raw => OrderingVerdict::Partial,
            _ => OrderingVerdict::Failed,
        };
        let notes = format!(
            "3-arm target `Arm 3 > Arm 2 > Arm 1`: VIEScore O [A1={}, A2={}, A3={}]; Pairwise WR [3v2={}, 3v1={}, 2v1={}].",
            fmt_opt2(o1),
            fmt_opt2(o2),
            fmt_opt2(o3),
            fmt_pct(win_rate_3_vs_2),
            fmt_pct(win_rate_3_vs_1),
            fmt_pct(win_rate_2_vs_1),
        );
        (verdict, notes)
    } else {
        let pw_ok = o3.zip(o1).map(|(v3, v1)| v3 > v1);
        let pair_ok = win_rate_3_vs_1.map(|w| w > 0.5);
        let verdict = match (pw_ok, pair_ok) {
            (Some(true), Some(true)) | (Some(true), None) | (None, Some(true)) => {
                OrderingVerdict::Confirmed
            }
            (Some(true), Some(false)) | (Some(false), Some(true)) => OrderingVerdict::Partial,
            _ => OrderingVerdict::Failed,
        };
        let notes = format!(
            "2-arm target `Arm 3 > Arm 1` (no official PE): VIEScore O [A1={}, A3={}]; Pairwise WR [3v1={}].",
            fmt_opt2(o1),
            fmt_opt2(o3),
            fmt_pct(win_rate_3_vs_1),
        );
        (verdict, notes)
    }
}

/// Assemble a complete [`PromptExpanderReport`] from per-`(model, item)` comparison records.
#[allow(clippy::too_many_arguments)]
pub fn build_prompt_expander_report(
    corpus_name: impl Into<String>,
    git_sha: impl Into<String>,
    machine: impl Into<String>,
    gpu_model: impl Into<String>,
    rewriter_backend: impl Into<String>,
    vlm_judge: impl Into<String>,
    vlm_preset: VlmRubricPreset,
    swap_debiasing: bool,
    records: Vec<ItemComparisonRecord>,
) -> Result<PromptExpanderReport> {
    let mut by_model: BTreeMap<String, Vec<&ItemComparisonRecord>> = BTreeMap::new();
    for rec in &records {
        by_model.entry(rec.model.clone()).or_default().push(rec);
    }

    let mut models = Vec::with_capacity(by_model.len());
    for (model_name, recs) in &by_model {
        let target = recs
            .first()
            .map(|r| r.target.clone())
            .unwrap_or_default();
        let official_pe = official_pe_for_model(model_name);
        let has_official_pe = official_pe.is_some();

        let arm1_list: Vec<&ArmOutcome> = recs.iter().map(|r| &r.arm1_raw).collect();
        let arm2_list: Vec<&ArmOutcome> = recs.iter().map(|r| &r.arm2_official_pe).collect();
        let arm3_list: Vec<&ArmOutcome> = recs.iter().map(|r| &r.arm3_universal_qwen4).collect();

        let mut arm_stats = BTreeMap::new();
        arm_stats.insert(
            PromptExpanderArm::Raw.as_str().to_owned(),
            summarize_arm(PromptExpanderArm::Raw, &arm1_list),
        );
        if has_official_pe {
            arm_stats.insert(
                PromptExpanderArm::OfficialPe.as_str().to_owned(),
                summarize_arm(PromptExpanderArm::OfficialPe, &arm2_list),
            );
        }
        arm_stats.insert(
            PromptExpanderArm::UniversalQwen4.as_str().to_owned(),
            summarize_arm(PromptExpanderArm::UniversalQwen4, &arm3_list),
        );

        let active_arms: Vec<PromptExpanderArm> = if has_official_pe {
            PromptExpanderArm::all().to_vec()
        } else {
            vec![PromptExpanderArm::Raw, PromptExpanderArm::UniversalQwen4]
        };
        let model_matches: Vec<ArenaMatchRecord> = recs
            .iter()
            .flat_map(|r| r.pairwise_matches.iter().cloned())
            .collect();
        let (pairwise_matrix, elo_ratings) =
            build_arm_pairwise_matrix(&active_arms, &model_matches)?;

        let wr_32 = pairwise_win_rate(
            &pairwise_matrix,
            PromptExpanderArm::UniversalQwen4,
            PromptExpanderArm::OfficialPe,
        );
        let wr_31 = pairwise_win_rate(
            &pairwise_matrix,
            PromptExpanderArm::UniversalQwen4,
            PromptExpanderArm::Raw,
        );
        let wr_21 = pairwise_win_rate(
            &pairwise_matrix,
            PromptExpanderArm::OfficialPe,
            PromptExpanderArm::Raw,
        );
        let (ordering_verdict, ordering_notes) =
            evaluate_ordering_verdict(has_official_pe, &arm_stats, wr_32, wr_31, wr_21);

        models.push(ModelComparisonSummary {
            model: model_name.clone(),
            target,
            has_official_pe,
            official_pe_label: official_pe.map(|p| p.checkpoint_label),
            arm_stats,
            pairwise_matrix,
            elo_ratings,
            win_rate_3_vs_2: wr_32,
            win_rate_3_vs_1: wr_31,
            win_rate_2_vs_1: wr_21,
            ordering_verdict,
            ordering_notes,
        });
    }

    let all_arm1: Vec<&ArmOutcome> = records.iter().map(|r| &r.arm1_raw).collect();
    let all_arm2: Vec<&ArmOutcome> = records.iter().map(|r| &r.arm2_official_pe).collect();
    let all_arm3: Vec<&ArmOutcome> = records.iter().map(|r| &r.arm3_universal_qwen4).collect();
    let any_arm2 = records.iter().any(|r| r.has_official_pe);

    let mut overall_arm_stats = BTreeMap::new();
    overall_arm_stats.insert(
        PromptExpanderArm::Raw.as_str().to_owned(),
        summarize_arm(PromptExpanderArm::Raw, &all_arm1),
    );
    if any_arm2 {
        overall_arm_stats.insert(
            PromptExpanderArm::OfficialPe.as_str().to_owned(),
            summarize_arm(PromptExpanderArm::OfficialPe, &all_arm2),
        );
    }
    overall_arm_stats.insert(
        PromptExpanderArm::UniversalQwen4.as_str().to_owned(),
        summarize_arm(PromptExpanderArm::UniversalQwen4, &all_arm3),
    );

    let overall_arms: Vec<PromptExpanderArm> = if any_arm2 {
        PromptExpanderArm::all().to_vec()
    } else {
        vec![PromptExpanderArm::Raw, PromptExpanderArm::UniversalQwen4]
    };
    let all_matches: Vec<ArenaMatchRecord> = records
        .iter()
        .flat_map(|r| r.pairwise_matches.iter().cloned())
        .collect();
    let (overall_pairwise_matrix, overall_elo_ratings) =
        build_arm_pairwise_matrix(&overall_arms, &all_matches)?;

    let ov_32 = pairwise_win_rate(
        &overall_pairwise_matrix,
        PromptExpanderArm::UniversalQwen4,
        PromptExpanderArm::OfficialPe,
    );
    let ov_31 = pairwise_win_rate(
        &overall_pairwise_matrix,
        PromptExpanderArm::UniversalQwen4,
        PromptExpanderArm::Raw,
    );
    let ov_21 = pairwise_win_rate(
        &overall_pairwise_matrix,
        PromptExpanderArm::OfficialPe,
        PromptExpanderArm::Raw,
    );
    let (overall_ordering_verdict, overall_ordering_notes) = if any_arm2 {
        // Evaluate `Arm 3 > Arm 2 > Arm 1` strictly on the matched 3-arm cohort (`has_official_pe`)
        // to avoid Simpson's paradox when lower-scoring 2-arm models (e.g. SDXL/video) are pooled
        // into `overall_arm_stats`, while also enforcing `Arm 3 > Arm 1` across ALL records.
        let pe_records: Vec<&ItemComparisonRecord> =
            records.iter().filter(|r| r.has_official_pe).collect();
        let pe_arm1: Vec<&ArmOutcome> = pe_records.iter().map(|r| &r.arm1_raw).collect();
        let pe_arm2: Vec<&ArmOutcome> = pe_records.iter().map(|r| &r.arm2_official_pe).collect();
        let pe_arm3: Vec<&ArmOutcome> = pe_records.iter().map(|r| &r.arm3_universal_qwen4).collect();
        let mut pe_arm_stats = BTreeMap::new();
        pe_arm_stats.insert(
            PromptExpanderArm::Raw.as_str().to_owned(),
            summarize_arm(PromptExpanderArm::Raw, &pe_arm1),
        );
        pe_arm_stats.insert(
            PromptExpanderArm::OfficialPe.as_str().to_owned(),
            summarize_arm(PromptExpanderArm::OfficialPe, &pe_arm2),
        );
        pe_arm_stats.insert(
            PromptExpanderArm::UniversalQwen4.as_str().to_owned(),
            summarize_arm(PromptExpanderArm::UniversalQwen4, &pe_arm3),
        );
        let pe_matches: Vec<ArenaMatchRecord> = pe_records
            .iter()
            .flat_map(|r| r.pairwise_matches.iter().cloned())
            .collect();
        let (pe_matrix, _) = build_arm_pairwise_matrix(PromptExpanderArm::all(), &pe_matches)?;
        let pe_32 = pairwise_win_rate(
            &pe_matrix,
            PromptExpanderArm::UniversalQwen4,
            PromptExpanderArm::OfficialPe,
        );
        let pe_31 = pairwise_win_rate(
            &pe_matrix,
            PromptExpanderArm::UniversalQwen4,
            PromptExpanderArm::Raw,
        );
        let pe_21 = pairwise_win_rate(
            &pe_matrix,
            PromptExpanderArm::OfficialPe,
            PromptExpanderArm::Raw,
        );
        let (pe_verdict, pe_notes) =
            evaluate_ordering_verdict(true, &pe_arm_stats, pe_32, pe_31, pe_21);

        let has_2arm = records.iter().any(|r| !r.has_official_pe);
        if has_2arm {
            let (all_3v1_verdict, all_3v1_notes) =
                evaluate_ordering_verdict(false, &overall_arm_stats, None, ov_31, None);
            let combined = match (pe_verdict, all_3v1_verdict) {
                (OrderingVerdict::Confirmed, OrderingVerdict::Confirmed | OrderingVerdict::Unjudged) => {
                    OrderingVerdict::Confirmed
                }
                (OrderingVerdict::Confirmed, OrderingVerdict::Partial | OrderingVerdict::Failed) => {
                    OrderingVerdict::Partial
                }
                (other, _) => other,
            };
            let notes = format!("Matched 3-arm cohort: {pe_notes} All-records check: {all_3v1_notes}");
            (combined, notes)
        } else {
            (pe_verdict, pe_notes)
        }
    } else {
        evaluate_ordering_verdict(false, &overall_arm_stats, ov_32, ov_31, ov_21)
    };

    Ok(PromptExpanderReport {
        schema_version: PROMPT_EXPANDER_SCHEMA_VERSION,
        timestamp_utc: Timestamp::now().to_string(),
        corpus_name: corpus_name.into(),
        git_sha: git_sha.into(),
        machine: machine.into(),
        gpu_model: gpu_model.into(),
        rewriter_backend: rewriter_backend.into(),
        vlm_judge: vlm_judge.into(),
        vlm_preset,
        swap_debiasing,
        overall_arm_stats,
        overall_pairwise_matrix,
        overall_elo_ratings,
        overall_ordering_verdict,
        overall_ordering_notes,
        models,
        records,
    })
}

// ============================================================================
// 8. End-to-End 3-Arm Benchmark Runner
// ============================================================================

/// Configuration for [`run_prompt_expander_benchmark`].
#[derive(Debug, Clone)]
pub struct PromptExpanderConfig {
    pub cozy_bin: String,
    pub project_dir: PathBuf,
    pub datasets_dir: PathBuf,
    pub results_dir: PathBuf,
    pub out_dir: PathBuf,
    pub machine: Option<String>,
    pub lane: Option<String>,
    pub seed_override: Option<u64>,
    pub megapixels_override: Option<f32>,
    pub timeout_secs: u64,
    pub overwrite: bool,
    pub dry_run: bool,
    pub strict_refs: bool,
    pub skip_pairwise: bool,
    pub swap_debiasing: bool,
    pub render_blind_sheets: bool,
    pub vlm_preset: VlmRubricPreset,
    pub vlm_max_side: usize,
    pub video_cfg: VideoEvalConfig,
    pub profile_overrides: BTreeMap<String, String>,
    pub git_sha: String,
    pub gpu_model: String,
}

impl Default for PromptExpanderConfig {
    fn default() -> Self {
        Self {
            cozy_bin: "cozy".to_owned(),
            project_dir: std::env::temp_dir().join("cozy_eval_pe_proj"),
            datasets_dir: PathBuf::from("."),
            results_dir: PathBuf::from("eval_prompt_expander_results"),
            out_dir: PathBuf::from("eval_prompt_expander_report"),
            machine: None,
            lane: None,
            seed_override: None,
            megapixels_override: None,
            timeout_secs: 600,
            overwrite: false,
            dry_run: false,
            strict_refs: false,
            skip_pairwise: false,
            swap_debiasing: true,
            render_blind_sheets: false,
            vlm_preset: VlmRubricPreset::VieScore,
            vlm_max_side: DEFAULT_VLM_MAX_SIDE,
            video_cfg: VideoEvalConfig::default(),
            profile_overrides: BTreeMap::new(),
            git_sha: "unknown".to_owned(),
            gpu_model: "unknown".to_owned(),
        }
    }
}

/// Build the target-model request JSON payload for a specific `(model, item, arm)` with exact PE
/// flag enforcement (`prompt_upsampling` / `magic_prompt`) and MiniMax-H3 soundscape/music routing.
pub fn build_arm_request_payload(
    spec: &ModelSpec,
    item: &PromptExpanderItem,
    arm: PromptExpanderArm,
    active_prompt: &str,
    datasets_dir: &Path,
    seed: u64,
    megapixels_override: Option<f32>,
) -> Result<Value> {
    let mut eval_item = item.to_eval_item(Some(active_prompt));
    eval_item.seed = Some(seed);

    let mut music_override: Option<String> = None;
    if spec.prompt_style == PromptStyle::Beats && arm == PromptExpanderArm::UniversalQwen4 {
        let (visual, soundscape, music) = parse_minimax_h3_rewritten_prompt(active_prompt);
        eval_item.prompt = visual;
        if let Some(sc) = soundscape {
            eval_item.audio_prompt = Some(sc);
        }
        music_override = music;
    }

    let mut payload = build_request_payload(
        spec,
        &eval_item,
        datasets_dir,
        seed,
        megapixels_override,
    )?;

    if let Some(obj) = payload.as_object_mut() {
        if let Some(pe) = official_pe_for_model(&spec.name) {
            let val = match arm {
                PromptExpanderArm::OfficialPe => pe.enabled_value,
                PromptExpanderArm::Raw | PromptExpanderArm::UniversalQwen4 => pe.disabled_value,
            };
            obj.insert(pe.flag_name, val);
        }
        if let Some(music) = music_override {
            obj.insert("music".to_owned(), Value::String(music));
        }
    }

    Ok(payload)
}

#[allow(clippy::too_many_arguments)]
fn execute_render_arm(
    spec: &ModelSpec,
    item: &PromptExpanderItem,
    arm: PromptExpanderArm,
    active_prompt: &str,
    expanded_prompt_initial: Option<String>,
    expander_label: Option<String>,
    rewrite_latency_ms: Option<u64>,
    contracts: Option<PromptContractChecks>,
    seed: u64,
    cfg: &PromptExpanderConfig,
) -> Result<ArmOutcome> {
    let is_video = spec.modality == ModelModality::Video;
    let ext = spec.output_extension();
    let out_dir = cfg
        .results_dir
        .join(&spec.name)
        .join(arm.as_str())
        .join(item.track.as_str());
    let out_media = out_dir.join(format!("{}.{ext}", item.id));
    let meta_path = out_dir.join(format!("{}.meta.json", item.id));
    let req_path = out_dir.join(format!("{}.request.json", item.id));

    let existing_valid = if is_video {
        is_valid_video_file(&out_media)
    } else {
        is_valid_image_file(&out_media)
    };
    if !cfg.dry_run && !cfg.overwrite && existing_valid {
        if let Ok(raw_meta) = fs::read_to_string(&meta_path)
            && let Ok(mut cached) = serde_json::from_str::<ArmOutcome>(&raw_meta)
        {
            let out_str = out_media.to_string_lossy().into_owned();
            cached.status = ArmRunStatus::SkippedExisting;
            cached.output_image = (!is_video).then(|| out_str.clone());
            cached.output_video = is_video.then_some(out_str);
            return Ok(cached);
        }
        let out_str = out_media.to_string_lossy().into_owned();
        let out_size = if is_video {
            probe_video_file(&out_media, 10)
                .ok()
                .flatten()
                .map(|p| [p.width, p.height])
        } else {
            decode_image_file_rgb(&out_media)
                .ok()
                .map(|(w, h, _)| [w, h])
        };
        return Ok(ArmOutcome {
            arm,
            status: ArmRunStatus::SkippedExisting,
            prompt_sent: active_prompt.to_owned(),
            expanded_prompt: expanded_prompt_initial,
            expander_label,
            rewrite_latency_ms,
            render_elapsed_s: None,
            output_image: (!is_video).then(|| out_str.clone()),
            output_video: is_video.then_some(out_str),
            output_size: out_size,
            contracts,
            signal: None,
            copy_paste: None,
            video: None,
            vlm: None,
            ocr: None,
            error: String::new(),
        });
    }

    let payload = build_arm_request_payload(
        spec,
        item,
        arm,
        active_prompt,
        &cfg.datasets_dir,
        seed,
        cfg.megapixels_override,
    )?;

    if cfg.dry_run {
        return Ok(ArmOutcome {
            arm,
            status: ArmRunStatus::DryRun,
            prompt_sent: active_prompt.to_owned(),
            expanded_prompt: expanded_prompt_initial,
            expander_label,
            rewrite_latency_ms,
            render_elapsed_s: None,
            output_image: None,
            output_video: None,
            output_size: None,
            contracts,
            signal: None,
            copy_paste: None,
            video: None,
            vlm: None,
            ocr: None,
            error: String::new(),
        });
    }

    let resolved_bin = resolve_cozy_bin(&cfg.cozy_bin)?;
    fs::create_dir_all(&out_dir)?;
    fs::write(&req_path, serde_json::to_string_pretty(&payload)? + "\n")?;
    let abs_req = req_path
        .canonicalize()
        .unwrap_or(std::path::absolute(&req_path)?);

    let tmp_export = tempfile::Builder::new()
        .prefix(&format!("cozy_eval_pe_{}_{}_", spec.name, arm.as_str()))
        .tempdir()?;

    let mut cmd = build_cozy_command(
        &resolved_bin,
        spec,
        &abs_req,
        tmp_export.path(),
        cfg.machine.as_deref(),
        cfg.lane.as_deref(),
        &BTreeMap::new(),
        &[],
    );
    // Pass `--json` so `cozy run` streams NDJSON including `run.completed -> run.result.prompt`
    // while still downloading exported media into `-o <tmp_export>`.
    cmd.push("--json".to_owned());

    let t0 = Instant::now();
    let (exit_code, stdout, stderr, timed_out) = run_command_with_timeout(
        &cmd,
        &cfg.project_dir,
        Duration::from_secs(cfg.timeout_secs.max(1)),
    )?;
    let elapsed_s = round2(t0.elapsed().as_secs_f64());

    let captured_prompt = if arm == PromptExpanderArm::OfficialPe {
        extract_cozy_run_result_prompt(&stdout).or(expanded_prompt_initial)
    } else {
        expanded_prompt_initial
    };

    let mut status = ArmRunStatus::Ok;
    let mut output_size = None;
    let mut error = String::new();

    if timed_out {
        status = ArmRunStatus::Timeout;
        error = format!("timed out after {}s", cfg.timeout_secs);
    } else if exit_code != Some(0) {
        status = ArmRunStatus::RenderFailed;
        error = format!(
            "cozy run exited with {:?}: {}",
            exit_code,
            tail_string(stderr.trim(), 400)
        );
    } else if is_video {
        if let Some(exported) = find_exported_video(tmp_export.path()) {
            fs::copy(&exported, &out_media)?;
            if !is_valid_video_file(&out_media) {
                status = ArmRunStatus::NoOutput;
                error = "exported video failed container header check".to_owned();
            } else {
                output_size = probe_video_file(&out_media, 10)
                    .ok()
                    .flatten()
                    .map(|p| [p.width, p.height]);
            }
        } else {
            status = ArmRunStatus::NoOutput;
            error = "no exported video file found".to_owned();
        }
    } else if let Some(exported) = find_exported_image(tmp_export.path()) {
        let (w, h, rgb) = decode_image_file_rgb(&exported)?;
        write_image_rgb(&out_media, &rgb, w, h)?;
        output_size = Some([w, h]);
    } else {
        status = ArmRunStatus::NoOutput;
        error = "no exported image file found".to_owned();
    }

    let out_str = out_media.to_string_lossy().into_owned();
    let arm_contracts = if arm == PromptExpanderArm::OfficialPe {
        captured_prompt.as_deref().map(|ep| {
            check_prompt_contracts(
                &item.draft_prompt,
                ep,
                &spec.name,
                item.reference_path().is_some(),
            )
        })
    } else {
        contracts
    };

    let outcome = ArmOutcome {
        arm,
        status,
        prompt_sent: active_prompt.to_owned(),
        expanded_prompt: captured_prompt,
        expander_label,
        rewrite_latency_ms,
        render_elapsed_s: Some(elapsed_s),
        output_image: (status == ArmRunStatus::Ok && !is_video).then(|| out_str.clone()),
        output_video: (status == ArmRunStatus::Ok && is_video).then_some(out_str),
        output_size,
        contracts: arm_contracts,
        signal: None,
        copy_paste: None,
        video: None,
        vlm: None,
        ocr: None,
        error,
    };

    fs::write(&meta_path, serde_json::to_string_pretty(&outcome)? + "\n")?;
    Ok(outcome)
}

fn load_arm_rgb(outcome: &ArmOutcome) -> Result<Option<RgbImage>> {
    let Some(ref path_str) = outcome.output_image else {
        return Ok(None);
    };
    let p = Path::new(path_str);
    if !p.is_file() {
        return Ok(None);
    }
    let (w, h, data) = decode_image_file_rgb(p)?;
    Ok(Some(RgbImage::new(w as usize, h as usize, data)?))
}

fn score_arm_local_and_vlm<B: VlmJudgeBackend>(
    item: &PromptExpanderItem,
    eval_item: &EvalItem,
    reference: Option<&RgbImage>,
    outcome: &mut ArmOutcome,
    judge: Option<&VieScoreJudge<&B>>,
    cfg: &PromptExpanderConfig,
) -> Result<()> {
    if !outcome.status.has_media() {
        return Ok(());
    }

    if item.track == EvalTrack::VideoGeneration {
        if let Some(ref vid_str) = outcome.output_video {
            let vid_path = Path::new(vid_str);
            if vid_path.is_file() {
                if let Ok(Some((vmetrics, keyframes))) =
                    evaluate_video_file(vid_path, &cfg.video_cfg)
                {
                    outcome.video = Some(vmetrics);
                    if let Some(j) = judge {
                        let score_res = if j.supports_native_video() {
                            j.judge_video_file(eval_item, vid_path, reference)
                        } else if !keyframes.is_empty() {
                            j.judge_video_frames(eval_item, &keyframes, reference)
                        } else {
                            continue_without_score()
                        };
                        match score_res {
                            Ok(s) => outcome.vlm = Some(s),
                            Err(e) => eprintln!(
                                "warning: VLM video judge failed for `{}/{}`: {e}",
                                item.id, outcome.arm
                            ),
                        }
                    }
                } else if let Some(j) = judge
                    && j.supports_native_video()
                {
                    match j.judge_video_file(eval_item, vid_path, reference) {
                        Ok(s) => outcome.vlm = Some(s),
                        Err(e) => eprintln!(
                            "warning: VLM video judge failed for `{}/{}`: {e}",
                            item.id, outcome.arm
                        ),
                    }
                }
            }
        }
        return Ok(());
    }

    if let Some(img) = load_arm_rgb(outcome)? {
        outcome.signal = compute_image_signal_stats(&img).ok();
        if let Some(ref_img) = reference
            && item.track.expects_reference_image()
        {
            outcome.copy_paste = compute_copy_paste_report(
                ref_img,
                &img,
                item.track,
                item.expect_scene_change,
                &CopyPasteConfig::default(),
            )
            .ok();
        }
        if let Some(j) = judge {
            match j.judge_item(eval_item, &img, reference) {
                Ok(s) => outcome.vlm = Some(s),
                Err(e) => eprintln!(
                    "warning: VLM image judge failed for `{}/{}`: {e}",
                    item.id, outcome.arm
                ),
            }
            if !eval_item.expected_text.is_empty() || item.category == "typography_text" {
                match grade_ocr_item(*j.backend(), eval_item, &img, true, cfg.vlm_max_side) {
                    Ok(ocr_opt) => outcome.ocr = ocr_opt,
                    Err(e) => eprintln!(
                        "warning: OCR grader failed for `{}/{}`: {e}",
                        item.id, outcome.arm
                    ),
                }
            }
        }
    }

    Ok(())
}

fn continue_without_score() -> Result<VieScore> {
    Err(EvalError::Judge(
        "video has no extracted keyframes and backend does not support native video".into(),
    ))
}

fn stage_anon_video(src: &Path, dir: &Path, tag: &str) -> Result<PathBuf> {
    let ext = src
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| e.chars().all(|c| c.is_ascii_alphanumeric()))
        .unwrap_or("mp4");
    let dst = dir.join(format!("anon_{tag}.{ext}"));
    if fs::hard_link(src, &dst).is_err() {
        fs::copy(src, &dst)?;
    }
    Ok(dst.canonicalize().unwrap_or(dst))
}

#[allow(clippy::too_many_arguments)]
fn run_blind_pair_match<B: VlmJudgeBackend>(
    backend: &B,
    eval_item: &EvalItem,
    reference: Option<&RgbImage>,
    arm_a: &ArmOutcome,
    arm_b: &ArmOutcome,
    cfg: &PromptExpanderConfig,
) -> Result<Option<ArenaMatchRecord>> {
    if !arm_a.status.has_media() || !arm_b.status.has_media() {
        return Ok(None);
    }

    let is_video = eval_item.track == EvalTrack::VideoGeneration;
    let prompt = build_pairwise_prompt(eval_item, cfg.vlm_preset, reference.is_some(), is_video);

    let anon_dir = tempfile::Builder::new()
        .prefix("cozy_eval_pe_pair_")
        .tempdir()?;

    let build_req = |first: &ArmOutcome, second: &ArmOutcome, pass: &str| -> Result<Option<VlmRequest>> {
        let mut images = Vec::new();
        let mut videos = Vec::new();
        if let Some(r) = reference {
            images.push(VlmImage {
                id: "ref".to_owned(),
                image: resize_for_vlm(r, cfg.vlm_max_side)?,
            });
        }
        for (slot, out) in [("cand_1", first), ("cand_2", second)] {
            if is_video {
                let Some(ref vp) = out.output_video else {
                    return Ok(None);
                };
                let p = Path::new(vp);
                if !p.is_file() {
                    return Ok(None);
                }
                if backend.supports_native_video() {
                    videos.push(stage_anon_video(p, anon_dir.path(), &format!("{pass}_{slot}"))?);
                } else {
                    match extract_video_data(p, &cfg.video_cfg)? {
                        VideoExtractionOutcome::Extracted(data) if !data.keyframes.is_empty() => {
                            let strip = render_filmstrip(&data.keyframes, 192, 0, 4)?;
                            images.push(VlmImage {
                                id: slot.to_owned(),
                                image: resize_for_vlm(&strip, cfg.vlm_max_side.max(1536))?,
                            });
                        }
                        _ => return Ok(None),
                    }
                }
            } else {
                let Some(img) = load_arm_rgb(out)? else {
                    return Ok(None);
                };
                images.push(VlmImage {
                    id: slot.to_owned(),
                    image: resize_for_vlm(&img, cfg.vlm_max_side)?,
                });
            }
        }
        Ok(Some(VlmRequest {
            prompt: prompt.clone(),
            images,
            videos,
            max_tokens: DEFAULT_VLM_MAX_TOKENS,
            temperature: 0.0,
            seed: 0,
        }))
    };

    let Some(fwd_req) = build_req(arm_a, arm_b, "fwd")? else {
        return Ok(None);
    };

    let (fwd_raw, swap_raw) = if cfg.swap_debiasing {
        let Some(swp_req) = build_req(arm_b, arm_a, "swp")? else {
            return Ok(None);
        };
        let resps = backend.complete_batch(&[fwd_req, swp_req])?;
        if resps.len() != 2 {
            return Err(EvalError::Judge(format!(
                "expected 2 pairwise verdicts, got {}",
                resps.len()
            )));
        }
        (resps[0].clone(), Some(resps[1].clone()))
    } else {
        (backend.complete(&fwd_req)?, None)
    };

    let fwd_verdict = parse_pairwise_verdict(&fwd_raw)?;
    let (swapped_choice, swapped_rationale, outcome) = if let Some(s_raw) = swap_raw {
        let swp_verdict = parse_pairwise_verdict(&s_raw)?;
        let out = resolve_swapped_outcome(fwd_verdict.winner, swp_verdict.winner);
        (Some(swp_verdict.winner), swp_verdict.rationale, out)
    } else {
        let out = resolve_single_outcome(fwd_verdict.winner);
        (None, String::new(), out)
    };

    Ok(Some(ArenaMatchRecord {
        item_id: eval_item.id.clone(),
        track: eval_item.track,
        model_a: arm_a.arm.as_str().to_owned(),
        model_b: arm_b.arm.as_str().to_owned(),
        forward_choice: fwd_verdict.winner,
        swapped_choice,
        outcome,
        forward_rationale: fwd_verdict.rationale,
        swapped_rationale,
        strip_path: None,
    }))
}

/// Render an anonymized blind A / B (/ C) side-by-side PNG contact strip without revealing which
/// arm occupies which slot (`[REF (optional) | Slot A | Slot B | Slot C]`).
pub fn render_blind_abc_strip(
    reference: Option<&RgbImage>,
    slots: &[&RgbImage],
    tile_size: usize,
    out_path: &Path,
) -> Result<()> {
    if slots.is_empty() {
        return Err(EvalError::Sheet("blind strip requires at least 1 slot".into()));
    }
    let tile = tile_size.max(64);
    let pad = 12usize;
    let mut tiles: Vec<&RgbImage> = Vec::with_capacity(slots.len() + 1);
    if let Some(r) = reference {
        tiles.push(r);
    }
    tiles.extend_from_slice(slots);

    let canvas_w = pad + tiles.len() * (tile + pad);
    let canvas_h = tile + 2 * pad;
    let mut canvas = vec![20u8; canvas_w * canvas_h * 3];

    for (idx, src) in tiles.iter().enumerate() {
        src.validate()?;
        let scale = (tile as f64) / (src.width.max(src.height) as f64);
        let nw = ((src.width as f64 * scale).round() as usize).clamp(1, tile);
        let nh = ((src.height as f64 * scale).round() as usize).clamp(1, tile);
        let resized = resize_lanczos3_rgb8(
            &src.data,
            src.width,
            src.height,
            nw,
            nh,
            RoundingMode::HalfAwayFromZero,
        )?;
        let ox = pad + idx * (tile + pad) + (tile - nw) / 2;
        let oy = pad + (tile - nh) / 2;
        for y in 0..nh {
            for x in 0..nw {
                let s = (y * nw + x) * 3;
                let d = ((oy + y) * canvas_w + (ox + x)) * 3;
                canvas[d] = resized[s];
                canvas[d + 1] = resized[s + 1];
                canvas[d + 2] = resized[s + 2];
            }
        }
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let rgb = RgbImage::new(canvas_w, canvas_h, canvas)?;
    write_image_rgb(out_path, &rgb.data, rgb.width as u32, rgb.height as u32)?;
    Ok(())
}

/// Execute the full end-to-end 3-Arm Prompt-Expander Benchmark across `models` and `items`.
pub fn run_prompt_expander_benchmark<R, J>(
    models: &[ModelSpec],
    items: &[&PromptExpanderItem],
    corpus_name: &str,
    rewriter: Option<&R>,
    vlm_backend: Option<&J>,
    cfg: &PromptExpanderConfig,
) -> Result<PromptExpanderReport>
where
    R: PromptRewriterBackend + ?Sized,
    J: VlmJudgeBackend,
{
    if models.is_empty() {
        return Err(EvalError::Config(
            "prompt-expander benchmark requires at least 1 model".into(),
        ));
    }
    for m in models {
        validate_target_label(&m.name)?;
    }
    if !cfg.dry_run {
        ensure_isolated_project(&cfg.project_dir, &cfg.cozy_bin, false)?;
    }

    let judge_wrapper = vlm_backend.map(|b| {
        VieScoreJudge::new(b)
            .with_preset(cfg.vlm_preset)
            .with_max_side(cfg.vlm_max_side)
    });

    let mut records = Vec::new();
    let sheets_dir = cfg.out_dir.join("blind_sheets");

    for spec in models {
        let official_pe = official_pe_for_model(&spec.name);
        let has_official_pe = official_pe.is_some();

        for &item in items {
            let probe_eval = item.to_eval_item(None);
            if !spec.supports_item(&probe_eval) {
                continue;
            }
            // Keep SDXL dialect-specific items targeted at SDXL checkpoints when running mixed
            // image+SDXL sweeps unless explicitly filtered, while running all non-dialect T2I/Ref/Edit
            // items across every image model.
            let is_sdxl_model = spec.name == "sdxl" || spec.name.starts_with("sdxl-");
            if item.category == "sdxl_dialect" && !is_sdxl_model {
                continue;
            }

            let seed = cfg.seed_override.unwrap_or(item.seed);
            let ref_path_resolved = item.reference_path().map(|rel| {
                let p = Path::new(rel);
                if p.is_absolute() {
                    p.to_path_buf()
                } else {
                    cfg.datasets_dir.join(p)
                }
            });

            if let Some(ref rp) = ref_path_resolved
                && !rp.is_file()
                && !cfg.dry_run
            {
                if cfg.strict_refs {
                    return Err(EvalError::Manifest(format!(
                        "missing reference image for item `{}` at {} (pass --datasets-dir or --dataset)",
                        item.id,
                        rp.display()
                    )));
                }
                eprintln!(
                    "warning: skipping `{}` on `{}` — reference image missing at {}",
                    item.id,
                    spec.name,
                    rp.display()
                );
                continue;
            }

            let ref_rgb = match &ref_path_resolved {
                Some(rp) if rp.is_file() => {
                    let (w, h, data) = decode_image_file_rgb(rp)?;
                    Some(RgbImage::new(w as usize, h as usize, data)?)
                }
                _ => None,
            };

            let eval_item_raw = item.to_eval_item(None);

            // --- Arm 1: Raw short user draft (built-in PE OFF) ---
            let mut arm1 = execute_render_arm(
                spec,
                item,
                PromptExpanderArm::Raw,
                &item.draft_prompt,
                None,
                Some("raw".to_owned()),
                None,
                None,
                seed,
                cfg,
            )?;

            // --- Arm 2: Official dedicated PE (where supported) ---
            let mut arm2 = if let Some(ref pe) = official_pe {
                execute_render_arm(
                    spec,
                    item,
                    PromptExpanderArm::OfficialPe,
                    &item.draft_prompt,
                    None,
                    Some(pe.checkpoint_label.clone()),
                    None,
                    None,
                    seed,
                    cfg,
                )?
            } else {
                ArmOutcome::not_applicable(
                    PromptExpanderArm::OfficialPe,
                    "Model has no dedicated official prompt expander (2-arm comparison).",
                )
            };

            // --- Arm 3: Universal 4-bit Qwen4-35B + `rewrite.rs` (built-in PE OFF) ---
            let model_override = spec.model_overrides.get("model").cloned();
            let model_tags = if is_sdxl_model && spec.name == "sdxl" {
                Vec::new()
            } else if spec.name == "sdxl-pony" {
                vec!["dialect-pony".to_owned()]
            } else if spec.name == "sdxl-illustrious" {
                vec!["dialect-illustrious".to_owned()]
            } else if spec.name == "sdxl-noobai" {
                vec!["dialect-noobai".to_owned()]
            } else {
                item.dialect_tags.clone()
            };
            let has_edit = item.track == EvalTrack::ImageEdit
                || item.draft_prompt.to_ascii_lowercase().contains("<edit:");
            let has_refs = item.reference_path().is_some();
            let (sys_prompt, usr_prompt, profile) = build_rewrite_messages(
                &spec.name,
                &spec.target,
                model_override.as_deref(),
                &model_tags,
                &item.draft_prompt,
                item.aspect_ratio.as_deref(),
                has_edit,
                has_refs,
                &cfg.profile_overrides,
            );

            // Check if Arm 3 already has a cached rendered output + metadata so we avoid redundant
            // Qwen4 rewrites on resume.
            let arm3_out_dir = cfg
                .results_dir
                .join(&spec.name)
                .join(PromptExpanderArm::UniversalQwen4.as_str())
                .join(item.track.as_str());
            let arm3_media = arm3_out_dir.join(format!("{}.{}", item.id, spec.output_extension()));
            let arm3_meta = arm3_out_dir.join(format!("{}.meta.json", item.id));
            let arm3_existing = !cfg.dry_run
                && !cfg.overwrite
                && if spec.modality == ModelModality::Video {
                    is_valid_video_file(&arm3_media)
                } else {
                    is_valid_image_file(&arm3_media)
                };

            let mut arm3 = if arm3_existing
                && let Ok(raw_meta) = fs::read_to_string(&arm3_meta)
                && let Ok(mut cached) = serde_json::from_str::<ArmOutcome>(&raw_meta)
            {
                let arm3_is_video = spec.modality == ModelModality::Video;
                let out_str = arm3_media.to_string_lossy().into_owned();
                cached.status = ArmRunStatus::SkippedExisting;
                cached.output_image = (!arm3_is_video).then(|| out_str.clone());
                cached.output_video = arm3_is_video.then_some(out_str);
                cached
            } else if cfg.dry_run {
                let dry_label = format!("rewrite.rs:{}", profile.id);
                execute_render_arm(
                    spec,
                    item,
                    PromptExpanderArm::UniversalQwen4,
                    &format!("[DRY-RUN REWRITE via {}] {}", profile.id, item.draft_prompt),
                    Some(format!("[DRY-RUN profile={}]", profile.id)),
                    Some(dry_label),
                    Some(0),
                    Some(check_prompt_contracts(
                        &item.draft_prompt,
                        &item.draft_prompt,
                        &profile.id,
                        has_refs,
                    )),
                    seed,
                    cfg,
                )?
            } else if let Some(rw) = rewriter {
                let rw_req = RewriteCallRequest {
                    tool_target: spec.target.clone(),
                    model_name: spec.name.clone(),
                    model_override,
                    model_tags,
                    raw_prompt: item.draft_prompt.clone(),
                    system_prompt: sys_prompt,
                    user_prompt: usr_prompt,
                    profile: profile.clone(),
                    aspect_ratio: item.aspect_ratio.clone(),
                    reference_image: ref_path_resolved.clone(),
                    seed,
                };
                match rw.rewrite(&rw_req) {
                    Ok(out) => {
                        let contracts = check_prompt_contracts(
                            &item.draft_prompt,
                            &out.rewritten_prompt,
                            &out.profile_id,
                            has_refs,
                        );
                        execute_render_arm(
                            spec,
                            item,
                            PromptExpanderArm::UniversalQwen4,
                            &out.rewritten_prompt,
                            Some(out.rewritten_prompt.clone()),
                            Some(format!("rewrite.rs:{}", out.profile_id)),
                            Some(out.latency_ms),
                            Some(contracts),
                            seed,
                            cfg,
                        )?
                    }
                    Err(e) => ArmOutcome {
                        arm: PromptExpanderArm::UniversalQwen4,
                        status: ArmRunStatus::RewriteFailed,
                        prompt_sent: String::new(),
                        expanded_prompt: None,
                        expander_label: Some(format!("rewrite.rs:{}", profile.id)),
                        rewrite_latency_ms: None,
                        render_elapsed_s: None,
                        output_image: None,
                        output_video: None,
                        output_size: None,
                        contracts: None,
                        signal: None,
                        copy_paste: None,
                        video: None,
                        vlm: None,
                        ocr: None,
                        error: e.to_string(),
                    },
                }
            } else {
                return Err(EvalError::Config(
                    "Arm 3 requires a rewriter backend (--machine / --rewriter-machine, --rewriter-url, or --calcifer-url)".into(),
                ));
            };

            // --- Automated Pointwise Scoring & OCR (judged against ORIGINAL raw intent!) ---
            if !cfg.dry_run {
                score_arm_local_and_vlm(
                    item,
                    &eval_item_raw,
                    ref_rgb.as_ref(),
                    &mut arm1,
                    judge_wrapper.as_ref(),
                    cfg,
                )?;
                if has_official_pe {
                    score_arm_local_and_vlm(
                        item,
                        &eval_item_raw,
                        ref_rgb.as_ref(),
                        &mut arm2,
                        judge_wrapper.as_ref(),
                        cfg,
                    )?;
                }
                score_arm_local_and_vlm(
                    item,
                    &eval_item_raw,
                    ref_rgb.as_ref(),
                    &mut arm3,
                    judge_wrapper.as_ref(),
                    cfg,
                )?;
            }

            // --- Blind Pairwise Head-to-Head Matches (Position-Swap De-Biased) ---
            let mut pairwise_matches = Vec::new();
            if !cfg.dry_run
                && !cfg.skip_pairwise
                && let Some(vb) = vlm_backend
            {
                let pairs: Vec<(&ArmOutcome, &ArmOutcome)> = if has_official_pe {
                    vec![(&arm3, &arm2), (&arm3, &arm1), (&arm2, &arm1)]
                } else {
                    vec![(&arm3, &arm1)]
                };
                for (a, b) in pairs {
                    match run_blind_pair_match(vb, &eval_item_raw, ref_rgb.as_ref(), a, b, cfg) {
                        Ok(Some(m)) => pairwise_matches.push(m),
                        Ok(None) => {}
                        Err(e) => eprintln!(
                            "warning: pairwise judge failed for `{}/{}` ({} vs {}): {e}",
                            spec.name, item.id, a.arm, b.arm
                        ),
                    }
                }
            }

            // --- Deterministic Blind A/B/C Mapping & Optional Contact Strip ---
            let blind_mapping = deterministic_blind_order(seed, &spec.name, &item.id, has_official_pe);
            let mut blind_strip_path = None;
            if !cfg.dry_run
                && cfg.render_blind_sheets
                && item.track != EvalTrack::VideoGeneration
            {
                let get_img = |arm: PromptExpanderArm| -> Result<Option<RgbImage>> {
                    match arm {
                        PromptExpanderArm::Raw => load_arm_rgb(&arm1),
                        PromptExpanderArm::OfficialPe => load_arm_rgb(&arm2),
                        PromptExpanderArm::UniversalQwen4 => load_arm_rgb(&arm3),
                    }
                };
                let mut slot_imgs = Vec::new();
                if let Some(ia) = get_img(blind_mapping.slot_a)? {
                    slot_imgs.push(ia);
                }
                if let Some(ib) = get_img(blind_mapping.slot_b)? {
                    slot_imgs.push(ib);
                }
                if let Some(sc) = blind_mapping.slot_c
                    && let Some(ic) = get_img(sc)?
                {
                    slot_imgs.push(ic);
                }
                let expected = if blind_mapping.slot_c.is_some() { 3 } else { 2 };
                if slot_imgs.len() == expected {
                    let strip_file = sheets_dir.join(format!("blind_{}_{}.png", spec.name, item.id));
                    let refs: Vec<&RgbImage> = slot_imgs.iter().collect();
                    if render_blind_abc_strip(ref_rgb.as_ref(), &refs, 320, &strip_file).is_ok() {
                        blind_strip_path = Some(strip_file.to_string_lossy().into_owned());
                    }
                }
            }

            records.push(ItemComparisonRecord {
                model: spec.name.clone(),
                target: spec.target.clone(),
                item_id: item.id.clone(),
                track: item.track,
                category: item.category.clone(),
                seed,
                raw_draft: item.draft_prompt.clone(),
                intent_plain: eval_item_raw.prompt_plain,
                reference_image: ref_path_resolved.map(|p| p.to_string_lossy().into_owned()),
                has_official_pe,
                arm1_raw: arm1,
                arm2_official_pe: arm2,
                arm3_universal_qwen4: arm3,
                blind_mapping,
                blind_strip_path,
                pairwise_matches,
            });
        }
    }

    let rewriter_label = rewriter.map_or("dry-run", |r| r.name());
    let judge_label = vlm_backend.map_or("disabled", |b| b.name());

    build_prompt_expander_report(
        corpus_name,
        cfg.git_sha.clone(),
        cfg.machine.as_deref().unwrap_or("local"),
        cfg.gpu_model.clone(),
        rewriter_label,
        judge_label,
        cfg.vlm_preset,
        cfg.swap_debiasing,
        records,
    )
}

// ============================================================================
// 9. Persistence + Deterministic Markdown & Interactive Side-by-Side HTML Reports
// ============================================================================

/// Save [`PromptExpanderReport`] as formatted JSON.
pub fn save_prompt_expander_json(report: &PromptExpanderReport, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, serde_json::to_string_pretty(report)? + "\n")?;
    Ok(())
}

fn fmt_opt2(v: Option<f64>) -> String {
    v.map_or_else(|| "—".to_owned(), |x| format!("{x:.2}"))
}

fn fmt_pct(v: Option<f64>) -> String {
    v.map_or_else(|| "—".to_owned(), |x| format!("{:.1}%", x * 100.0))
}

fn fmt_ms(v: Option<f64>) -> String {
    v.map_or_else(|| "—".to_owned(), |x| format!("{x:.0} ms"))
}

fn md_cell(s: &str) -> String {
    s.replace('|', "\\|")
        .replace(['\r', '\n'], " ")
        .trim()
        .to_owned()
}

/// Render a deterministic Markdown scorecard summarizing all 3 arms, win-rate matrix, and
/// `Arm 3 > Arm 2 > Arm 1` ordering verdicts.
pub fn render_prompt_expander_markdown(report: &PromptExpanderReport) -> String {
    let mut lines = vec![
        "# Prompt-Expander 3-Arm Benchmark Scorecard (`#4457`)".to_owned(),
        String::new(),
        format!(
            "- **Overall Verdict (`Arm 3 > Arm 2 > Arm 1`):** `{}` — {}",
            report.overall_ordering_verdict.as_str(),
            report.overall_ordering_notes
        ),
        format!(
            "- **Corpus:** `{}` | **Machine:** `{}` (`{}`) | **Git SHA:** `{}`",
            report.corpus_name, report.machine, report.gpu_model, report.git_sha
        ),
        format!(
            "- **Arm 3 Rewriter:** `{}` | **VLM Judge:** `{}` (`{}` | swap={})",
            report.rewriter_backend, report.vlm_judge, report.vlm_preset, report.swap_debiasing
        ),
        format!("- **Timestamp (UTC):** `{}`", report.timestamp_utc),
        String::new(),
        "## Overall Arm Summary".to_owned(),
        String::new(),
        "| Arm | Rendered | VIEScore O | SC | PQ | OCR Exact | Mentions OK | Quotes OK | Dialect OK | Rewrite Latency | Render (s) | Copy-Paste |".to_owned(),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned(),
    ];

    for arm in PromptExpanderArm::all() {
        if let Some(st) = report.overall_arm_stats.get(arm.as_str()) {
            lines.push(format!(
                "| **{}** | {}/{} | **{}** | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                arm.short_label(),
                st.items_rendered,
                st.items_total,
                fmt_opt2(st.mean_vlm_overall),
                fmt_opt2(st.mean_vlm_sc),
                fmt_opt2(st.mean_vlm_pq),
                fmt_pct(st.mean_ocr_exact),
                fmt_pct(st.mention_preservation_rate),
                fmt_pct(st.quote_preservation_rate),
                fmt_pct(st.dialect_compliance_rate),
                fmt_ms(st.mean_rewrite_latency_ms),
                fmt_opt2(st.mean_render_elapsed_s),
                st.copy_paste_count,
            ));
        }
    }

    if !report.overall_elo_ratings.is_empty() {
        lines.push(String::new());
        lines.push("## Overall Pairwise Win-Rate Matrix & Bradley-Terry Elo".to_owned());
        lines.push(String::new());
        lines.push("| Rank | Arm | Elo | W | L | T | Bias-T | Win Rate |".to_owned());
        lines.push("|---:|---|---:|---:|---:|---:|---:|---:|".to_owned());
        for r in &report.overall_elo_ratings {
            lines.push(format!(
                "| {} | `{}` | **{:.1}** | {} | {} | {} | {} | {:.1}% |",
                r.rank,
                r.model,
                r.elo,
                r.wins,
                r.losses,
                r.ties,
                r.position_bias_ties,
                r.win_rate * 100.0
            ));
        }

        let keys: Vec<&String> = report.overall_pairwise_matrix.keys().collect();
        if keys.len() >= 2 {
            lines.push(String::new());
            let header = keys
                .iter()
                .map(|k| format!("`{}`", md_cell(k)))
                .collect::<Vec<_>>()
                .join(" | ");
            lines.push(format!("| Row vs Col | {header} |"));
            let sep = std::iter::repeat_n("---:", keys.len())
                .collect::<Vec<_>>()
                .join("|");
            lines.push(format!("|---|{sep}|"));
            for row_k in &keys {
                let mut cells = vec![format!("`{}`", md_cell(row_k))];
                for col_k in &keys {
                    if row_k == col_k {
                        cells.push("—".to_owned());
                    } else if let Some(st) = report
                        .overall_pairwise_matrix
                        .get(*row_k)
                        .and_then(|r| r.get(*col_k))
                        && st.total > 0
                    {
                        cells.push(format!("{:.1}% ({}/{})", st.win_rate * 100.0, st.wins, st.total));
                    } else {
                        cells.push("—".to_owned());
                    }
                }
                lines.push(format!("| {} |", cells.join(" | ")));
            }
        }
    }

    lines.push(String::new());
    lines.push("## Per-Model 3-Arm Scorecard".to_owned());
    lines.push(String::new());
    lines.push("| Model | Mode | Arm 1 O | Arm 2 O | Arm 3 O | 3v2 WR | 3v1 WR | 2v1 WR | Arm 3 Latency | Verdict |".to_owned());
    lines.push("|---|---|---:|---:|---:|---:|---:|---:|---:|---|".to_owned());
    for m in &report.models {
        let o1 = m
            .arm_stats
            .get(PromptExpanderArm::Raw.as_str())
            .and_then(|s| s.mean_vlm_overall);
        let o2 = m
            .arm_stats
            .get(PromptExpanderArm::OfficialPe.as_str())
            .and_then(|s| s.mean_vlm_overall);
        let o3 = m
            .arm_stats
            .get(PromptExpanderArm::UniversalQwen4.as_str())
            .and_then(|s| s.mean_vlm_overall);
        let lat3 = m
            .arm_stats
            .get(PromptExpanderArm::UniversalQwen4.as_str())
            .and_then(|s| s.mean_rewrite_latency_ms);
        let mode = if m.has_official_pe { "3-arm" } else { "2-arm" };
        lines.push(format!(
            "| `{}` | {} | {} | {} | **{}** | {} | {} | {} | {} | **{}** |",
            md_cell(&m.model),
            mode,
            fmt_opt2(o1),
            fmt_opt2(o2),
            fmt_opt2(o3),
            fmt_pct(m.win_rate_3_vs_2),
            fmt_pct(m.win_rate_3_vs_1),
            fmt_pct(m.win_rate_2_vs_1),
            fmt_ms(lat3),
            m.ordering_verdict.as_str(),
        ));
    }

    lines.join("\n") + "\n"
}

fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn relative_href(base_dir: &Path, target: &str) -> String {
    let target_path = Path::new(target);
    let abs_base = std::path::absolute(base_dir).unwrap_or_else(|_| base_dir.to_path_buf());
    let abs_target = std::path::absolute(target_path).unwrap_or_else(|_| target_path.to_path_buf());

    let base_comps: Vec<Component<'_>> = abs_base.components().collect();
    let target_comps: Vec<Component<'_>> = abs_target.components().collect();
    let mut common = 0usize;
    while common < base_comps.len()
        && common < target_comps.len()
        && base_comps[common] == target_comps[common]
    {
        common += 1;
    }
    if common == 0 {
        return abs_target.to_string_lossy().replace('\\', "/");
    }
    let mut rel = PathBuf::new();
    for _ in common..base_comps.len() {
        rel.push("..");
    }
    for comp in &target_comps[common..] {
        rel.push(comp.as_os_str());
    }
    rel.to_string_lossy().replace('\\', "/")
}

fn verdict_css_class(v: OrderingVerdict) -> &'static str {
    match v {
        OrderingVerdict::Confirmed => "badge-pass",
        OrderingVerdict::Partial => "badge-warn",
        OrderingVerdict::Failed => "badge-fail",
        OrderingVerdict::Unjudged => "badge-muted",
    }
}

fn render_arm_card_html(
    arm: &ArmOutcome,
    blind_slot_letter: &str,
    html_dir: &Path,
) -> String {
    let mut h = String::new();
    let title = arm.arm.short_label();
    h.push_str(&format!(
        "<div class=\"arm-card\" data-arm=\"{}\" data-blind-slot=\"{}\">",
        escape_html(arm.arm.as_str()),
        escape_html(blind_slot_letter)
    ));
    h.push_str("<div class=\"arm-header\">");
    h.push_str(&format!(
        "<span class=\"arm-title reveal-only\">{}</span>",
        escape_html(title)
    ));
    h.push_str(&format!(
        "<span class=\"arm-title blind-only\">Option {}</span>",
        escape_html(blind_slot_letter)
    ));
    let mut meta_bits = Vec::new();
    if let Some(ms) = arm.rewrite_latency_ms {
        meta_bits.push(format!("rewrite {ms} ms"));
    }
    if let Some(s) = arm.render_elapsed_s {
        meta_bits.push(format!("render {s:.1}s"));
    }
    if !meta_bits.is_empty() {
        h.push_str(&format!(
            "<span class=\"arm-meta reveal-only\">{}</span>",
            escape_html(&meta_bits.join(" · "))
        ));
    }
    h.push_str("</div>");

    // Media preview
    h.push_str("<div class=\"media-box\">");
    if let Some(ref img) = arm.output_image {
        let href = relative_href(html_dir, img);
        h.push_str(&format!(
            "<a href=\"{0}\" target=\"_blank\"><img src=\"{0}\" loading=\"lazy\" alt=\"{1}\"></a>",
            escape_html(&href),
            escape_html(title)
        ));
    } else if let Some(ref vid) = arm.output_video {
        let href = relative_href(html_dir, vid);
        h.push_str(&format!(
            "<video src=\"{}\" controls loop muted playsinline preload=\"metadata\"></video>",
            escape_html(&href)
        ));
    } else {
        let msg = if !arm.error.is_empty() {
            arm.error.as_str()
        } else {
            "No output rendered"
        };
        h.push_str(&format!(
            "<div class=\"media-empty\">{} — {}</div>",
            escape_html(&format!("{:?}", arm.status)),
            escape_html(msg)
        ));
    }
    h.push_str("</div>");

    // Scores & contract pills (hidden in Blind mode until revealed)
    h.push_str("<div class=\"metrics-row reveal-only\">");
    if let Some(ref vlm) = arm.vlm {
        h.push_str(&format!(
            "<span class=\"pill pill-score\">O {:.2} (SC {:.1} / PQ {:.1})</span>",
            vlm.overall, vlm.sc, vlm.pq
        ));
        if vlm.copy_paste_detected {
            h.push_str("<span class=\"pill pill-bad\">COPY-PASTE</span>");
        }
    }
    if let Some(ref ocr) = arm.ocr {
        h.push_str(&format!(
            "<span class=\"pill pill-ocr\">OCR {:.0}% (Lev {:.2})</span>",
            ocr.exact_match_accuracy * 100.0,
            ocr.normalized_levenshtein
        ));
    }
    if let Some(ref c) = arm.contracts {
        if !c.mention_tokens_expected.is_empty() {
            let cls = if c.mentions_preserved { "pill-ok" } else { "pill-bad" };
            let txt = if c.mentions_preserved {
                "Mentions 100%"
            } else {
                "Mention Dropped!"
            };
            h.push_str(&format!("<span class=\"pill {cls}\">{txt}</span>"));
        }
        if !c.quoted_literals_expected.is_empty() {
            let cls = if c.quoted_literals_preserved {
                "pill-ok"
            } else {
                "pill-bad"
            };
            let txt = if c.quoted_literals_preserved {
                "Quotes 100%"
            } else {
                "Quote Altered!"
            };
            h.push_str(&format!("<span class=\"pill {cls}\">{txt}</span>"));
        }
        if let Some(ok) = c.dialect_compliant {
            let cls = if ok { "pill-ok" } else { "pill-bad" };
            let label = c.dialect_expected.as_deref().unwrap_or("dialect");
            h.push_str(&format!(
                "<span class=\"pill {cls}\">{}: {}</span>",
                escape_html(label),
                if ok { "OK" } else { "FAIL" }
            ));
        }
        h.push_str(&format!(
            "<span class=\"pill pill-muted\">{}w ({:.1}x)</span>",
            c.expanded_word_count, c.expansion_ratio
        ));
    }
    h.push_str("</div>");

    // Exact prompt text
    let shown_prompt = arm
        .expanded_prompt
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(&arm.prompt_sent);
    if !shown_prompt.is_empty() {
        let exp_badge = arm
            .expander_label
            .as_deref()
            .map(|l| format!(" ({l})"))
            .unwrap_or_default();
        h.push_str("<div class=\"prompt-box reveal-only\">");
        h.push_str(&format!(
            "<div class=\"prompt-label\">Prompt{}</div><pre>{}</pre>",
            escape_html(&exp_badge),
            escape_html(shown_prompt)
        ));
        h.push_str("</div>");
    }

    if let Some(ref vlm) = arm.vlm
        && !vlm.rationale.is_empty()
    {
        h.push_str(&format!(
            "<div class=\"rationale reveal-only\"><strong>Judge:</strong> {}</div>",
            escape_html(&vlm.rationale)
        ));
    }

    h.push_str("</div>");
    h
}

/// Render a deterministic, self-contained side-by-side HTML visual & prompt comparison report
/// (zero external assets/CDNs, built-in model/category filters + Blind A/B/C toggle).
pub fn render_prompt_expander_html(report: &PromptExpanderReport, html_dir: &Path) -> String {
    let mut models_list = Vec::new();
    let mut cats_set = BTreeSet::new();
    for m in &report.models {
        models_list.push(m.model.clone());
    }
    for r in &report.records {
        cats_set.insert(r.category.clone());
    }

    let mut html = String::with_capacity(32 * 1024);
    html.push_str("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n");
    html.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n");
    html.push_str("<title>Cozy Prompt-Expander 3-Arm Benchmark (#4457)</title>\n");
    html.push_str("<style>\n");
    html.push_str(
        r#"
:root {
  --bg: #0f1117; --surface: #171a23; --card: #1d212d; --border: #2c3345;
  --text: #eef1f7; --muted: #98a2b8; --accent: #5b9cff;
  --pass: #2ecc71; --warn: #f1c40f; --fail: #e74c3c;
}
* { box-sizing: border-box; }
body { margin: 0; padding: 24px; background: var(--bg); color: var(--text); font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
h1, h2, h3 { margin: 0 0 12px; font-weight: 600; }
.meta-bar { color: var(--muted); font-size: 13px; margin-bottom: 20px; display: flex; flex-wrap: wrap; gap: 14px; }
.badge { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 700; letter-spacing: .04em; }
.badge-pass { background: rgba(46,204,113,.18); color: var(--pass); border: 1px solid rgba(46,204,113,.45); }
.badge-warn { background: rgba(241,196,15,.18); color: var(--warn); border: 1px solid rgba(241,196,15,.45); }
.badge-fail { background: rgba(231,76,60,.18); color: var(--fail); border: 1px solid rgba(231,76,60,.45); }
.badge-muted { background: rgba(152,162,184,.16); color: var(--muted); border: 1px solid var(--border); }
.panel { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px 20px; margin-bottom: 20px; overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
th { color: var(--muted); font-weight: 600; }
.controls { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 18px; }
select, button { background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 12px; font-size: 13px; cursor: pointer; }
button.active { background: var(--accent); color: #08111f; border-color: var(--accent); font-weight: 600; }
.item-card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 20px; }
.item-top { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px; margin-bottom: 10px; }
.item-draft { background: #12151e; border-left: 3px solid var(--accent); padding: 8px 12px; border-radius: 6px; margin-bottom: 12px; font-size: 13px; }
.arms-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }
.arm-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; display: flex; flex-direction: column; gap: 10px; }
.arm-header { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.arm-title { font-weight: 700; font-size: 14px; }
.arm-meta { font-size: 12px; color: var(--muted); }
.media-box { background: #0c0e14; border-radius: 8px; overflow: hidden; min-height: 220px; display: flex; align-items: center; justify-content: center; }
.media-box img, .media-box video { width: 100%; height: auto; max-height: 460px; object-fit: contain; display: block; }
.media-empty { color: var(--muted); font-size: 12px; padding: 20px; text-align: center; }
.metrics-row { display: flex; flex-wrap: wrap; gap: 6px; }
.pill { font-size: 11px; padding: 2px 7px; border-radius: 6px; border: 1px solid var(--border); }
.pill-score { background: rgba(91,156,255,.16); color: #a9cbff; border-color: rgba(91,156,255,.4); font-weight: 600; }
.pill-ocr { background: rgba(155,89,182,.18); color: #d9a7f5; }
.pill-ok { background: rgba(46,204,113,.15); color: var(--pass); }
.pill-bad { background: rgba(231,76,60,.18); color: var(--fail); font-weight: 700; }
.pill-muted { color: var(--muted); }
.prompt-box { background: #12151e; border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; }
.prompt-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; margin-bottom: 4px; }
.prompt-box pre { margin: 0; white-space: pre-wrap; word-break: break-word; font: 12px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace; color: #dbe2f0; max-height: 220px; overflow-y: auto; }
.rationale { font-size: 12px; color: var(--muted); }
.ref-thumb { display: inline-flex; align-items: center; gap: 8px; font-size: 12px; color: var(--muted); margin-bottom: 10px; }
.ref-thumb img { height: 56px; width: auto; border-radius: 6px; border: 1px solid var(--border); }
.blind-only { display: none; }
body.blind-mode .reveal-only { display: none !important; }
body.blind-mode .blind-only { display: inline !important; }
"#,
    );
    html.push_str("</style>\n</head>\n<body>\n");

    html.push_str(&format!(
        "<h1>Prompt-Expander 3-Arm Benchmark <span class=\"badge {}\">{}</span></h1>\n",
        verdict_css_class(report.overall_ordering_verdict),
        escape_html(report.overall_ordering_verdict.as_str())
    ));
    html.push_str("<div class=\"meta-bar\">");
    html.push_str(&format!(
        "<span><strong>Ordering:</strong> {}</span>",
        escape_html(&report.overall_ordering_notes)
    ));
    html.push_str(&format!(
        "<span><strong>Corpus:</strong> {}</span>",
        escape_html(&report.corpus_name)
    ));
    html.push_str(&format!(
        "<span><strong>Arm 3 Rewriter:</strong> {}</span>",
        escape_html(&report.rewriter_backend)
    ));
    html.push_str(&format!(
        "<span><strong>VLM Judge:</strong> {} ({})</span>",
        escape_html(&report.vlm_judge),
        escape_html(report.vlm_preset.as_str())
    ));
    html.push_str(&format!(
        "<span><strong>Timestamp:</strong> {}</span>",
        escape_html(&report.timestamp_utc)
    ));
    html.push_str("</div>\n");

    // Overall summary panel
    html.push_str("<div class=\"panel reveal-only\"><h2>Overall 3-Arm Summary</h2><table><thead><tr>");
    html.push_str("<th>Arm</th><th>Rendered</th><th>VIEScore O</th><th>SC</th><th>PQ</th><th>OCR Exact</th><th>Mentions OK</th><th>Quotes OK</th><th>Dialect OK</th><th>Rewrite Latency</th><th>Render (s)</th><th>Copy-Paste</th>");
    html.push_str("</tr></thead><tbody>");
    for arm in PromptExpanderArm::all() {
        if let Some(st) = report.overall_arm_stats.get(arm.as_str()) {
            html.push_str(&format!(
                "<tr><td><strong>{}</strong></td><td>{}/{}</td><td><strong>{}</strong></td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
                escape_html(arm.short_label()),
                st.items_rendered,
                st.items_total,
                escape_html(&fmt_opt2(st.mean_vlm_overall)),
                escape_html(&fmt_opt2(st.mean_vlm_sc)),
                escape_html(&fmt_opt2(st.mean_vlm_pq)),
                escape_html(&fmt_pct(st.mean_ocr_exact)),
                escape_html(&fmt_pct(st.mention_preservation_rate)),
                escape_html(&fmt_pct(st.quote_preservation_rate)),
                escape_html(&fmt_pct(st.dialect_compliance_rate)),
                escape_html(&fmt_ms(st.mean_rewrite_latency_ms)),
                escape_html(&fmt_opt2(st.mean_render_elapsed_s)),
                st.copy_paste_count,
            ));
        }
    }
    html.push_str("</tbody></table></div>\n");

    // Per-model table
    html.push_str("<div class=\"panel reveal-only\"><h2>Per-Model Leaderboard &amp; Win-Rate Matrix</h2><table><thead><tr>");
    html.push_str("<th>Model</th><th>Mode</th><th>Official PE</th><th>Arm 1 O</th><th>Arm 2 O</th><th>Arm 3 O</th><th>3v2 WR</th><th>3v1 WR</th><th>2v1 WR</th><th>Arm 3 Latency</th><th>Verdict</th>");
    html.push_str("</tr></thead><tbody>");
    for m in &report.models {
        let o1 = m
            .arm_stats
            .get(PromptExpanderArm::Raw.as_str())
            .and_then(|s| s.mean_vlm_overall);
        let o2 = m
            .arm_stats
            .get(PromptExpanderArm::OfficialPe.as_str())
            .and_then(|s| s.mean_vlm_overall);
        let o3 = m
            .arm_stats
            .get(PromptExpanderArm::UniversalQwen4.as_str())
            .and_then(|s| s.mean_vlm_overall);
        let lat3 = m
            .arm_stats
            .get(PromptExpanderArm::UniversalQwen4.as_str())
            .and_then(|s| s.mean_rewrite_latency_ms);
        html.push_str(&format!(
            "<tr><td><strong>{}</strong></td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td><strong>{}</strong></td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td><span class=\"badge {}\">{}</span></td></tr>",
            escape_html(&m.model),
            if m.has_official_pe { "3-arm" } else { "2-arm" },
            escape_html(m.official_pe_label.as_deref().unwrap_or("—")),
            escape_html(&fmt_opt2(o1)),
            escape_html(&fmt_opt2(o2)),
            escape_html(&fmt_opt2(o3)),
            escape_html(&fmt_pct(m.win_rate_3_vs_2)),
            escape_html(&fmt_pct(m.win_rate_3_vs_1)),
            escape_html(&fmt_pct(m.win_rate_2_vs_1)),
            escape_html(&fmt_ms(lat3)),
            verdict_css_class(m.ordering_verdict),
            escape_html(m.ordering_verdict.as_str()),
        ));
    }
    html.push_str("</tbody></table></div>\n");

    // Interactive filters + Blind A/B/C toggle
    html.push_str("<div class=\"controls\">");
    html.push_str("<label>Model: <select id=\"filter-model\"><option value=\"\">All Models</option>");
    for m in &models_list {
        html.push_str(&format!(
            "<option value=\"{0}\">{0}</option>",
            escape_html(m)
        ));
    }
    html.push_str("</select></label>");
    html.push_str("<label>Category: <select id=\"filter-cat\"><option value=\"\">All Categories</option>");
    for c in &cats_set {
        html.push_str(&format!(
            "<option value=\"{0}\">{0}</option>",
            escape_html(c)
        ));
    }
    html.push_str("</select></label>");
    html.push_str("<button id=\"toggle-blind\" type=\"button\">Enter Blind A/B/C Mode</button>");
    html.push_str("</div>\n");

    // Side-by-side item cards
    html.push_str("<div id=\"items-container\">\n");
    for rec in &report.records {
        html.push_str(&format!(
            "<div class=\"item-card\" data-model=\"{}\" data-category=\"{}\">",
            escape_html(&rec.model),
            escape_html(&rec.category)
        ));
        html.push_str("<div class=\"item-top\">");
        html.push_str(&format!(
            "<h3>{} &middot; {} <span class=\"badge badge-muted\">{}</span></h3>",
            escape_html(&rec.model),
            escape_html(&rec.item_id),
            escape_html(&rec.category)
        ));
        html.push_str(&format!(
            "<span class=\"arm-meta\">track={} · seed={}</span>",
            escape_html(rec.track.as_str()),
            rec.seed
        ));
        html.push_str("</div>");
        html.push_str(&format!(
            "<div class=\"item-draft\"><strong>Raw Draft:</strong> {}</div>",
            escape_html(&rec.raw_draft)
        ));
        if let Some(ref rp) = rec.reference_image {
            let href = relative_href(html_dir, rp);
            html.push_str(&format!(
                "<div class=\"ref-thumb\"><a href=\"{0}\" target=\"_blank\"><img src=\"{0}\" loading=\"lazy\" alt=\"reference\"></a><span>Input Reference Image</span></div>",
                escape_html(&href)
            ));
        }

        // Order cards according to deterministic blind slot order in CSS/DOM so Blind mode shuffles
        // cleanly while Reveal mode displays Arm 1 | Arm 2 | Arm 3 cleanly via JS flex/grid order.
        let slot_for = |target_arm: PromptExpanderArm| -> &'static str {
            if rec.blind_mapping.slot_a == target_arm {
                "A"
            } else if rec.blind_mapping.slot_b == target_arm {
                "B"
            } else {
                "C"
            }
        };
        html.push_str("<div class=\"arms-grid\">");
        html.push_str(&render_arm_card_html(
            &rec.arm1_raw,
            slot_for(PromptExpanderArm::Raw),
            html_dir,
        ));
        if rec.has_official_pe {
            html.push_str(&render_arm_card_html(
                &rec.arm2_official_pe,
                slot_for(PromptExpanderArm::OfficialPe),
                html_dir,
            ));
        }
        html.push_str(&render_arm_card_html(
            &rec.arm3_universal_qwen4,
            slot_for(PromptExpanderArm::UniversalQwen4),
            html_dir,
        ));
        html.push_str("</div></div>\n");
    }
    html.push_str("</div>\n");

    html.push_str(
        r#"<script>
(function() {
  const selModel = document.getElementById('filter-model');
  const selCat = document.getElementById('filter-cat');
  const btnBlind = document.getElementById('toggle-blind');
  const cards = Array.from(document.querySelectorAll('.item-card'));
  function applyFilters() {
    const m = selModel.value;
    const c = selCat.value;
    for (const card of cards) {
      const okM = !m || card.dataset.model === m;
      const okC = !c || card.dataset.category === c;
      card.style.display = (okM && okC) ? '' : 'none';
    }
  }
  function applyBlindOrder(blind) {
    for (const card of cards) {
      const grid = card.querySelector('.arms-grid');
      if (!grid) continue;
      const armCards = Array.from(grid.querySelectorAll('.arm-card'));
      armCards.sort((a, b) => {
        if (blind) {
          return (a.dataset.blindSlot || '').localeCompare(b.dataset.blindSlot || '');
        }
        return (a.dataset.arm || '').localeCompare(b.dataset.arm || '');
      });
      for (const el of armCards) grid.appendChild(el);
    }
  }
  selModel.addEventListener('change', applyFilters);
  selCat.addEventListener('change', applyFilters);
  btnBlind.addEventListener('click', () => {
    const blind = document.body.classList.toggle('blind-mode');
    btnBlind.classList.toggle('active', blind);
    btnBlind.textContent = blind ? 'Reveal Arms & Prompts' : 'Enter Blind A/B/C Mode';
    applyBlindOrder(blind);
  });
})();
</script>
</body>
</html>
"#,
    );
    html
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::vlm_judge::PairwiseChoice;

    struct MockRewriter {
        response: String,
    }

    impl PromptRewriterBackend for MockRewriter {
        fn name(&self) -> &str {
            "mock-qwen4-35b"
        }

        fn rewrite(&self, req: &RewriteCallRequest) -> Result<RewriteCallOutput> {
            Ok(RewriteCallOutput {
                rewritten_prompt: self.response.clone(),
                latency_ms: 420,
                profile_id: req.profile.id.clone(),
                raw_response: self.response.clone(),
            })
        }
    }

    #[test]
    fn curated_corpus_validates_and_covers_all_seven_categories() {
        let corpus = default_prompt_expander_corpus();
        corpus.validate().expect("corpus must validate");
        assert_eq!(corpus.items.len(), 21);

        let cats: BTreeSet<&str> = corpus.items.iter().map(|i| i.category.as_str()).collect();
        for required in [
            "terse_draft",
            "portrait_identity",
            "typography_text",
            "multi_subject_spatial",
            "image_edit",
            "video_motion_audio",
            "sdxl_dialect",
        ] {
            assert!(cats.contains(required), "missing corpus category `{required}`");
        }
    }

    #[test]
    fn official_pe_mapping_and_payload_flags_are_exact() {
        assert_eq!(
            official_pe_for_model("ideogram-4-6").unwrap().flag_name,
            "magic_prompt"
        );
        for m in [
            "qwen-image-2",
            "flux-2-klein-4b",
            "flux-3-klein",
            "minimax-h3-image",
            "p-h3-image",
            "fibo-2",
            "hunyuan-image-3",
        ] {
            let pe = official_pe_for_model(m).expect("expected official PE");
            assert_eq!(pe.flag_name, "prompt_upsampling", "wrong PE flag for {m}");
        }
        for m in ["minimax-h3", "sdxl", "sdxl-pony", "moss-image", "anima", "ltx-2.5"] {
            assert!(
                official_pe_for_model(m).is_none(),
                "{m} should run in 2-arm mode"
            );
        }

        // Verify Fibo-2 explicitly passes `prompt_upsampling: false` for Arm 1 & Arm 3 and `true` for Arm 2.
        let catalog = prompt_expander_model_catalog();
        let fibo = catalog.iter().find(|m| m.name == "fibo-2").unwrap();
        let corpus = default_prompt_expander_corpus();
        let item = &corpus.items[0];
        let p1 = build_arm_request_payload(
            fibo,
            item,
            PromptExpanderArm::Raw,
            &item.draft_prompt,
            Path::new("."),
            4201,
            None,
        )
        .unwrap();
        let p2 = build_arm_request_payload(
            fibo,
            item,
            PromptExpanderArm::OfficialPe,
            &item.draft_prompt,
            Path::new("."),
            4201,
            None,
        )
        .unwrap();
        let p3 = build_arm_request_payload(
            fibo,
            item,
            PromptExpanderArm::UniversalQwen4,
            "Expanded concrete Fibo prompt",
            Path::new("."),
            4201,
            None,
        )
        .unwrap();
        assert_eq!(p1["prompt_upsampling"], json!(false));
        assert_eq!(p2["prompt_upsampling"], json!(true));
        assert_eq!(p3["prompt_upsampling"], json!(false));
    }

    #[test]
    fn contract_checks_verify_mentions_quotes_and_dialects() {
        let raw = "change the jacket on <edit:ref1> with text \"PIXEL PALACE\"";
        let good = "Keep face of <EDIT:ref1> preserved, replace jacket, neon \"PIXEL PALACE\" sign";
        let c_ok = check_prompt_contracts(raw, good, "qwen-image-2-edit", true);
        assert!(c_ok.mentions_preserved);
        assert!(c_ok.quoted_literals_preserved);

        let bad = "Keep face of <ref1> preserved, replace jacket, neon \"PIXAL PALACE\" sign";
        let c_bad = check_prompt_contracts(raw, bad, "qwen-image-2-edit", true);
        assert!(!c_bad.mentions_preserved);
        assert_eq!(c_bad.mention_tokens_missing, vec!["<edit:ref1>".to_owned()]);
        assert!(!c_bad.quoted_literals_preserved);
        assert_eq!(
            c_bad.quoted_literals_missing,
            vec!["PIXEL PALACE".to_owned()]
        );

        let pony_ok = check_prompt_contracts(
            "cyber samurai",
            "score_9, score_8_up, score_7_up, source_anime, 1girl, cyber samurai, neon rooftop",
            "dialect-pony",
            false,
        );
        assert_eq!(pony_ok.dialect_compliant, Some(true));
    }

    #[test]
    fn minimax_h3_rewritten_prompt_splits_soundscape_and_music() {
        let text = "[Shot 1] Wide tracking shot of a steam train crossing a stone viaduct.\n\
                    overall_soundscape: Rhythmic steam chugging, echoing metallic clatter, distant whistle.\n\
                    non_diegetic_music: Subtle swelling cello ostinato.";
        let (visual, sc, music) = parse_minimax_h3_rewritten_prompt(text);
        assert!(visual.contains("[Shot 1]"));
        assert!(!visual.contains("overall_soundscape"));
        assert_eq!(
            sc.as_deref(),
            Some("Rhythmic steam chugging, echoing metallic clatter, distant whistle.")
        );
        assert_eq!(music.as_deref(), Some("Subtle swelling cello ostinato."));
    }

    #[test]
    fn extract_cozy_run_result_prompt_and_calcifer_sse_parse_cleanly() {
        let ndjson = "{\"type\":\"run.log\",\"text\":\"expanding...\"}\n\
                      {\"type\":\"run.completed\",\"run\":{\"status\":\"completed\",\"result\":{\"prompt\":\"A richly expanded cinematic scene.\"}}}\n";
        assert_eq!(
            extract_cozy_run_result_prompt(ndjson).as_deref(),
            Some("A richly expanded cinematic scene.")
        );

        let sse = "event: delta\ndata: {\"delta\":\"hello \"}\n\n\
                   event: done\ndata: {\"text\":\"<think>ok</think>hello world\",\"profile\":\"qwen-image-2\"}\n\n";
        let (txt, prof) = parse_calcifer_rewrite_sse(sse).unwrap();
        assert_eq!(txt, "hello world");
        assert_eq!(prof.as_deref(), Some("qwen-image-2"));
    }

    #[test]
    fn ordering_verdict_and_html_markdown_render_deterministically() {
        let make_arm = |arm: PromptExpanderArm, sc: f64, pq: f64, lat: Option<u64>| ArmOutcome {
            arm,
            status: ArmRunStatus::Ok,
            prompt_sent: format!("prompt for {arm}"),
            expanded_prompt: Some(format!("expanded <ref1> for {arm}")),
            expander_label: Some(arm.short_label().to_owned()),
            rewrite_latency_ms: lat,
            render_elapsed_s: Some(3.2),
            output_image: Some(format!("out/{}.png", arm.as_str())),
            output_video: None,
            output_size: Some([1024, 1024]),
            contracts: None,
            signal: None,
            copy_paste: None,
            video: None,
            vlm: Some(VieScore {
                sc,
                pq,
                overall: round2((sc * pq).sqrt()),
                copy_paste_detected: false,
                rationale: "clean render".to_owned(),
                raw_response: String::new(),
            }),
            ocr: None,
            error: String::new(),
        };

        let m32 = ArenaMatchRecord {
            item_id: "pe_terse_01_ramen_shop".to_owned(),
            track: EvalTrack::TextToImage,
            model_a: PromptExpanderArm::UniversalQwen4.as_str().to_owned(),
            model_b: PromptExpanderArm::OfficialPe.as_str().to_owned(),
            forward_choice: PairwiseChoice::First,
            swapped_choice: Some(PairwiseChoice::Second),
            outcome: ArenaOutcome::WinA,
            forward_rationale: "Arm 3 richer lighting".to_owned(),
            swapped_rationale: "Arm 3 richer lighting".to_owned(),
            strip_path: None,
        };
        let m31 = ArenaMatchRecord {
            model_b: PromptExpanderArm::Raw.as_str().to_owned(),
            ..m32.clone()
        };
        let m21 = ArenaMatchRecord {
            model_a: PromptExpanderArm::OfficialPe.as_str().to_owned(),
            model_b: PromptExpanderArm::Raw.as_str().to_owned(),
            ..m32.clone()
        };

        let rec = ItemComparisonRecord {
            model: "qwen-image-2".to_owned(),
            target: "qwen-image-2/generate".to_owned(),
            item_id: "pe_terse_01_ramen_shop".to_owned(),
            track: EvalTrack::TextToImage,
            category: "terse_draft".to_owned(),
            seed: 4201,
            raw_draft: "rainy tokyo ramen alley".to_owned(),
            intent_plain: "rainy tokyo ramen alley".to_owned(),
            reference_image: None,
            has_official_pe: true,
            arm1_raw: make_arm(PromptExpanderArm::Raw, 6.5, 7.0, None),
            arm2_official_pe: make_arm(PromptExpanderArm::OfficialPe, 8.0, 8.0, None),
            arm3_universal_qwen4: make_arm(PromptExpanderArm::UniversalQwen4, 9.2, 9.0, Some(380)),
            blind_mapping: deterministic_blind_order(4201, "qwen-image-2", "pe_terse_01_ramen_shop", true),
            blind_strip_path: None,
            pairwise_matches: vec![m32, m31, m21],
        };

        let report = build_prompt_expander_report(
            "cozy-prompt-expander-bench-v1",
            "abc1234",
            "h100-pod",
            "H100",
            "cozy-run:qwen4/ask",
            "cozy-run:qwen4/ask@h100-pod",
            VlmRubricPreset::VieScore,
            true,
            vec![rec],
        )
        .unwrap();

        assert_eq!(report.overall_ordering_verdict, OrderingVerdict::Confirmed);
        assert_eq!(report.models[0].ordering_verdict, OrderingVerdict::Confirmed);
        assert_eq!(report.models[0].win_rate_3_vs_2, Some(1.0));
        assert_eq!(report.models[0].win_rate_3_vs_1, Some(1.0));
        assert_eq!(report.models[0].win_rate_2_vs_1, Some(1.0));

        let md = render_prompt_expander_markdown(&report);
        assert!(md.contains("CONFIRMED"));
        assert!(md.contains("qwen-image-2"));

        let html = render_prompt_expander_html(&report, Path::new("."));
        assert!(html.contains("Enter Blind A/B/C Mode"));
        assert!(html.contains("expanded &lt;ref1&gt; for arm3_universal_qwen4"));
        assert!(html.contains("380 ms"));
    }

    #[test]
    fn dry_run_benchmark_executes_without_external_tools() {
        let catalog = prompt_expander_model_catalog();
        let models = resolve_prompt_expander_models("qwen-image-2,minimax-h3,sdxl-pony", &catalog)
            .unwrap();
        let corpus = default_prompt_expander_corpus();
        let items = corpus.filter_items(None, None);
        let rewriter = MockRewriter {
            response: "expanded prompt".to_owned(),
        };
        let cfg = PromptExpanderConfig {
            dry_run: true,
            ..PromptExpanderConfig::default()
        };
        let report = run_prompt_expander_benchmark::<MockRewriter, crate::metrics::vlm_judge::CozyLlamaJudge>(
            &models,
            &items,
            &corpus.corpus_name,
            Some(&rewriter),
            None,
            &cfg,
        )
        .unwrap();

        assert_eq!(report.models.len(), 3);
        assert_eq!(report.overall_ordering_verdict, OrderingVerdict::Unjudged);
        let qwen = report.models.iter().find(|m| m.model == "qwen-image-2").unwrap();
        assert!(qwen.has_official_pe);
        let h3 = report.models.iter().find(|m| m.model == "minimax-h3").unwrap();
        assert!(!h3.has_official_pe);
        let pony = report.models.iter().find(|m| m.model == "sdxl-pony").unwrap();
        assert!(!pony.has_official_pe);
    }

    #[test]
    fn mixed_three_arm_and_two_arm_overall_verdict_avoids_simpsons_paradox() {
        let make_arm = |arm: PromptExpanderArm, score: f64| ArmOutcome {
            arm,
            status: ArmRunStatus::Ok,
            prompt_sent: format!("prompt {arm}"),
            expanded_prompt: None,
            expander_label: None,
            rewrite_latency_ms: (arm == PromptExpanderArm::UniversalQwen4).then_some(350),
            render_elapsed_s: Some(2.5),
            output_image: Some(format!("out/{}.png", arm.as_str())),
            output_video: None,
            output_size: Some([1024, 1024]),
            contracts: None,
            signal: None,
            copy_paste: None,
            video: None,
            vlm: Some(VieScore {
                sc: score,
                pq: score,
                overall: score,
                copy_paste_detected: false,
                rationale: "ok".to_owned(),
                raw_response: String::new(),
            }),
            ocr: None,
            error: String::new(),
        };
        let make_win = |item_id: &str, a: PromptExpanderArm, b: PromptExpanderArm| ArenaMatchRecord {
            item_id: item_id.to_owned(),
            track: EvalTrack::TextToImage,
            model_a: a.as_str().to_owned(),
            model_b: b.as_str().to_owned(),
            forward_choice: PairwiseChoice::First,
            swapped_choice: Some(PairwiseChoice::Second),
            outcome: ArenaOutcome::WinA,
            forward_rationale: String::new(),
            swapped_rationale: String::new(),
            strip_path: None,
        };

        // 3-arm PE model: Arm 3 (8.5) > Arm 2 (8.2) > Arm 1 (7.0)
        let pe_rec = ItemComparisonRecord {
            model: "qwen-image-2".to_owned(),
            target: "qwen-image-2/generate".to_owned(),
            item_id: "pe_terse_01_ramen_shop".to_owned(),
            track: EvalTrack::TextToImage,
            category: "terse_draft".to_owned(),
            seed: 4201,
            raw_draft: "rainy tokyo ramen alley".to_owned(),
            intent_plain: "rainy tokyo ramen alley".to_owned(),
            reference_image: None,
            has_official_pe: true,
            arm1_raw: make_arm(PromptExpanderArm::Raw, 7.0),
            arm2_official_pe: make_arm(PromptExpanderArm::OfficialPe, 8.2),
            arm3_universal_qwen4: make_arm(PromptExpanderArm::UniversalQwen4, 8.5),
            blind_mapping: deterministic_blind_order(
                4201,
                "qwen-image-2",
                "pe_terse_01_ramen_shop",
                true,
            ),
            blind_strip_path: None,
            pairwise_matches: vec![
                make_win(
                    "pe_terse_01_ramen_shop",
                    PromptExpanderArm::UniversalQwen4,
                    PromptExpanderArm::OfficialPe,
                ),
                make_win(
                    "pe_terse_01_ramen_shop",
                    PromptExpanderArm::UniversalQwen4,
                    PromptExpanderArm::Raw,
                ),
                make_win(
                    "pe_terse_01_ramen_shop",
                    PromptExpanderArm::OfficialPe,
                    PromptExpanderArm::Raw,
                ),
            ],
        };

        // 2-arm non-PE model: Arm 3 (6.8) > Arm 1 (5.5).
        // Naive pooled mean for Arm 3 would be (8.5 + 6.8) / 2 = 7.65 < Arm 2 (8.2)!
        let two_arm_rec = ItemComparisonRecord {
            model: "sdxl-pony".to_owned(),
            target: "sdxl/generate".to_owned(),
            item_id: "pe_sdxl_01_cyber_samurai".to_owned(),
            track: EvalTrack::TextToImage,
            category: "sdxl_dialect".to_owned(),
            seed: 4219,
            raw_draft: "cyberpunk fox samurai".to_owned(),
            intent_plain: "cyberpunk fox samurai".to_owned(),
            reference_image: None,
            has_official_pe: false,
            arm1_raw: make_arm(PromptExpanderArm::Raw, 5.5),
            arm2_official_pe: ArmOutcome::not_applicable(
                PromptExpanderArm::OfficialPe,
                "no official PE",
            ),
            arm3_universal_qwen4: make_arm(PromptExpanderArm::UniversalQwen4, 6.8),
            blind_mapping: deterministic_blind_order(
                4219,
                "sdxl-pony",
                "pe_sdxl_01_cyber_samurai",
                false,
            ),
            blind_strip_path: None,
            pairwise_matches: vec![make_win(
                "pe_sdxl_01_cyber_samurai",
                PromptExpanderArm::UniversalQwen4,
                PromptExpanderArm::Raw,
            )],
        };

        let report = build_prompt_expander_report(
            "cozy-prompt-expander-bench-v1",
            "abc1234",
            "h100-pod",
            "H100",
            "cozy-run:qwen4/ask",
            "cozy-run:qwen4/ask@h100-pod",
            VlmRubricPreset::VieScore,
            true,
            vec![pe_rec.clone(), two_arm_rec],
        )
        .unwrap();

        assert_eq!(
            report.overall_ordering_verdict,
            OrderingVerdict::Confirmed,
            "mixed 3-arm (8.5>8.2>7.0) + 2-arm (6.8>5.5) must be CONFIRMED, got notes: {}",
            report.overall_ordering_notes
        );

        // Guard: if 2-arm cohort regresses so overall Arm 3 <= Arm 1, overall must NOT be Confirmed.
        let regressed_2arm = ItemComparisonRecord {
            model: "sdxl-pony".to_owned(),
            target: "sdxl/generate".to_owned(),
            item_id: "pe_sdxl_01_cyber_samurai".to_owned(),
            track: EvalTrack::TextToImage,
            category: "sdxl_dialect".to_owned(),
            seed: 4219,
            raw_draft: "cyberpunk fox samurai".to_owned(),
            intent_plain: "cyberpunk fox samurai".to_owned(),
            reference_image: None,
            has_official_pe: false,
            arm1_raw: make_arm(PromptExpanderArm::Raw, 8.0),
            arm2_official_pe: ArmOutcome::not_applicable(
                PromptExpanderArm::OfficialPe,
                "no official PE",
            ),
            arm3_universal_qwen4: make_arm(PromptExpanderArm::UniversalQwen4, 4.0),
            blind_mapping: deterministic_blind_order(
                4219,
                "sdxl-pony",
                "pe_sdxl_01_cyber_samurai",
                false,
            ),
            blind_strip_path: None,
            pairwise_matches: vec![make_win(
                "pe_sdxl_01_cyber_samurai",
                PromptExpanderArm::Raw,
                PromptExpanderArm::UniversalQwen4,
            )],
        };
        let regressed_report = build_prompt_expander_report(
            "cozy-prompt-expander-bench-v1",
            "abc1234",
            "h100-pod",
            "H100",
            "cozy-run:qwen4/ask",
            "cozy-run:qwen4/ask@h100-pod",
            VlmRubricPreset::VieScore,
            true,
            vec![pe_rec, regressed_2arm],
        )
        .unwrap();
        assert_eq!(regressed_report.overall_ordering_verdict, OrderingVerdict::Partial);
    }
}
