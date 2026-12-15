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
    ARENA_ELO_ANCHOR, ArenaMatchRecord, ArenaModelRating, ArenaOutcome,
    DEFAULT_BOOTSTRAP_RESAMPLES, DEFAULT_BOOTSTRAP_SEED, PairwiseStats, binomial_two_sided_p_value,
    bootstrap_bradley_terry_elo_ci, bootstrap_pairwise_win_rate_ci, compute_bradley_terry_elo,
    resolve_single_outcome, resolve_swapped_outcome,
};
use crate::manifest::{
    DpgQuestion, EvalItem, EvalTrack, GenEvalConstraint, ModelModality, ModelSpec, PromptStyle,
    ReferenceAsset, default_model_catalog, resolve_models,
};
use crate::metrics::clip::NativeClipScorer;
use crate::metrics::dinov2::NativeDinov2Scorer;
use crate::metrics::ssim::{
    CopyPasteConfig, CopyPasteReport, ImageSignalStats, compute_copy_paste_report,
    compute_image_signal_stats,
};
use crate::metrics::video::{
    VideoEvalConfig, VideoExtractionOutcome, VideoQualityMetrics, evaluate_video_file,
    extract_video_data, probe_video_file, render_filmstrip,
};
use crate::metrics::vlm_judge::{
    DEFAULT_COZY_VLM_BATCH_SIZE, DEFAULT_VLM_MAX_SIDE, DEFAULT_VLM_MAX_TOKENS,
    MAX_COZY_RUN_BATCH_SIZE, VieScore, VieScoreJudge, VlmBatchItem, VlmBatchMedia, VlmImage,
    VlmJudgeBackend, VlmRequest, VlmRubricPreset, build_pairwise_prompt, parse_cozy_run_texts,
    parse_pairwise_verdict, resize_for_vlm, strip_think_blocks, truncate_chars,
    validate_vlm_machine, validate_vlm_target,
};
use crate::protocols::{
    AbsenceItemResult, DpgItemResult, GenEvalItemResult, OcrItemResult, build_absence_prompt,
    build_dpg_vqa_prompt, build_geneval_prompt, build_ocr_prompt, effective_expected_text,
    evaluate_absence_results, evaluate_dpg_dependency_graph, evaluate_geneval_results,
    extract_quoted_text, parse_absence_response, parse_dpg_vqa_response, parse_geneval_response,
    parse_ocr_response, resolve_dpg_questions, score_ocr_targets,
};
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
        "minimax-h3-image" => ("prompt_upsampling", "MiniMax-H3-Image-PE (27B thinking)"),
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

/// Extended model catalog for the Prompt-Expander Benchmark adding `flux-2` and the community
/// SDXL checkpoint presets (`sdxl-pony`, `sdxl-pony-real`, `sdxl-illustrious`,
/// `sdxl-illustrious-real`, `sdxl-noobai`) on top of [`default_model_catalog`].
pub fn prompt_expander_model_catalog() -> Vec<ModelSpec> {
    let mut catalog = default_model_catalog();

    let mut flux2_default = ModelSpec::standard("flux-2", "flux-2/generate")
        .with_model_override("model", "black-forest-labs/flux-2-klein-9b@0.1.0");
    flux2_default.primary = false;
    flux2_default.notes = "FLUX.2 Klein 9B (multi-ref & edit capable)".to_owned();

    let mut sdxl_pony = ModelSpec::standard("sdxl-pony", "sdxl/generate").with_model_override(
        "model",
        "purplesmartai/pony-diffusion-v6-xl@0.1.0",
    );
    sdxl_pony.edit_use_img2img = true;
    sdxl_pony.edit_strength = 0.75;
    sdxl_pony.primary = false;
    sdxl_pony.notes = "SDXL Pony Diffusion V6 XL (`dialect-pony` Booru tag syntax)".to_owned();

    let mut sdxl_pony_real = ModelSpec::standard("sdxl-pony-real", "sdxl/generate")
        .with_model_override("model", "cyberdelia/cyberrealistic-pony@0.1.0");
    sdxl_pony_real.edit_use_img2img = true;
    sdxl_pony_real.edit_strength = 0.75;
    sdxl_pony_real.primary = false;
    sdxl_pony_real.notes =
        "SDXL CyberRealistic Pony (`dialect-pony` photoreal fine-tune)".to_owned();

    let mut sdxl_illustrious = ModelSpec::standard("sdxl-illustrious", "sdxl/generate")
        .with_model_override("model", "wai0731/wai-illustrious-sdxl@0.1.0");
    sdxl_illustrious.edit_use_img2img = true;
    sdxl_illustrious.edit_strength = 0.75;
    sdxl_illustrious.primary = false;
    sdxl_illustrious.notes =
        "SDXL WAI Illustrious-XL (`dialect-illustrious` Danbooru tag syntax)".to_owned();

    let mut sdxl_illustrious_real = ModelSpec::standard("sdxl-illustrious-real", "sdxl/generate")
        .with_model_override("model", "stable-yogi/realism-illustrious@0.1.0");
    sdxl_illustrious_real.edit_use_img2img = true;
    sdxl_illustrious_real.edit_strength = 0.75;
    sdxl_illustrious_real.primary = false;
    sdxl_illustrious_real.notes =
        "SDXL Realism Illustrious (`dialect-illustrious` photoreal fine-tune)".to_owned();

    let mut sdxl_noobai = ModelSpec::standard("sdxl-noobai", "sdxl/generate")
        .with_model_override("model", "l-a-x/noobai-xl@0.1.0");
    sdxl_noobai.edit_use_img2img = true;
    sdxl_noobai.edit_strength = 0.75;
    sdxl_noobai.primary = false;
    sdxl_noobai.notes = "SDXL NoobAI-XL (`dialect-noobai` Danbooru tag syntax)".to_owned();

    catalog.push(flux2_default);
    catalog.push(sdxl_pony);
    catalog.push(sdxl_pony_real);
    catalog.push(sdxl_illustrious);
    catalog.push(sdxl_illustrious_real);
    catalog.push(sdxl_noobai);
    catalog
}

/// Resolve a `--models` selector for `prompt-expander`.
///
/// Supports preset groups in addition to [`resolve_models`]:
/// - `"pe-large-n"`: 7 flagship DiTs + community SDXL checkpoints (NEVER vanilla SDXL 1.0):
///   `fibo-2,ideogram-4-6,qwen-image-2,minimax-h3-image,flux-2,sdxl-pony,sdxl-illustrious`.
/// - `"pe-core"`: 7 high-signal models spanning 3-arm official PEs + video + SDXL dialect
///   (`qwen-image-2,ideogram-4-6,flux-3-klein,minimax-h3-image,fibo-2,minimax-h3,sdxl-pony`).
/// - `"pe-models"`: all models with official dedicated PEs (`qwen-image-2,ideogram-4-6,
///   minimax-h3-image,fibo-2,hunyuan-image-3`).
/// - `"all-pe"`: flagship official-PE models plus key 2-arm targets (`flux-2,flux-3-klein,
///   minimax-h3,sdxl-pony,sdxl-pony-real,sdxl-illustrious,sdxl-illustrious-real,sdxl-noobai,
///   moss-image,anima,ltx-2.5`).
pub fn resolve_prompt_expander_models(
    selector: &str,
    catalog: &[ModelSpec],
) -> Result<Vec<ModelSpec>> {
    let trimmed = selector.trim();
    let expanded = if trimmed.eq_ignore_ascii_case("pe-large-n")
        || trimmed.eq_ignore_ascii_case("large-n")
    {
        "fibo-2,ideogram-4-6,qwen-image-2,minimax-h3-image,flux-2,sdxl-pony,sdxl-illustrious"
    } else if trimmed.eq_ignore_ascii_case("pe-core") {
        "qwen-image-2,ideogram-4-6,flux-3-klein,minimax-h3-image,fibo-2,minimax-h3,sdxl-pony"
    } else if trimmed.eq_ignore_ascii_case("pe-models") {
        "qwen-image-2,ideogram-4-6,minimax-h3-image,fibo-2,hunyuan-image-3"
    } else if trimmed.eq_ignore_ascii_case("all-pe") {
        "qwen-image-2,ideogram-4-6,flux-2,flux-3-klein,minimax-h3-image,p-h3-image,fibo-2,hunyuan-image-3,minimax-h3,sdxl-pony,sdxl-pony-real,sdxl-illustrious,sdxl-illustrious-real,sdxl-noobai,moss-image,anima,ltx-2.5"
    } else {
        trimmed
    };
    resolve_models(expanded, catalog)
}

// ============================================================================
// 2. Universal Rewriter Profiles (Mirrored from `crates/calcifer/src/rewrite.rs`)
// ============================================================================

/// Declarative per-model prompt engineering profile synced with `crates/calcifer/src/rewrite.rs`
/// (`#4546`, `#4554`, `#4561`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RewriteProfileSpec {
    pub id: String,
    pub label: String,
    pub edit_mode: bool,
    #[serde(default)]
    pub json_output: bool,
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
Expand the draft into rich, concrete photographic or artistic prose specifying subject appearance, pose, expression, wardrobe, lighting direction and color temperature, materials, texture, lens/depth of field, and mood.
Structure scenes in three explicit depth layers: a concrete tactile foreground anchor, an active midground, and atmospheric background storytelling; for posters or graphics, integrate iconic background scenery into a full-bleed rich color ground instead of leaving plain blank margins.
Do NOT invent unsolicited signage, menus, slogans, or random lettering; keep any incidental background signs softly out-of-focus bokeh unless exact quoted text was requested, and on posters/typography NEVER invent extra taglines beyond the user's exact quoted strings.
If reference `<name>` subjects are present, place them naturally into a brand-new composed scene without copying any studio backdrop. Never add filler buzzwords ('8k', 'trending on artstation'). Output only the prompt text.";

const RULES_MINIMAX_H3_IMAGE_EDIT: &str = "\
You are an expert image editing prompt writer for MiniMax-H3-Image following the official edit-en guide.
Explicitly state the exact changes to make on the `<edit:...>` target image AND explicitly state what must remain fully preserved (untouched subjects, pose, framing, camera angle, background elements, lighting consistency unless changed). Describe materials, lighting integration, and shadows naturally so the edit blends seamlessly.
Output only the prompt text.";

const RULES_DIALECT_PONY: &str = "\
You are an expert prompt writer for Pony Diffusion V6 XL checkpoints.
Format the prompt strictly in Pony V6 Booru tag syntax within ~55-65 CLIP tokens (comfortably inside CLIP's 77-token window):
1. Always begin with the canonical quality tag prefix: `score_9, score_8_up, score_7_up` (never put `score_6_up`, `score_5_up`, or `score_4_up` in the positive prompt). For stylized/anime Pony checkpoints, add an appropriate source tag (`source_anime`, `source_cartoon`, or `source_pony`) when stylized; for photorealistic Pony checkpoints, omit `source_anime`/`source_cartoon`/`source_pony`.
2. Follow with clean, concise, comma-separated booru/visual tags ordered by: subject count/identity (`1girl`/`1boy`), appearance & clothing, pose/action/expression, setting/background, lighting/atmosphere, framing/camera angle.
3. Keep all `<name>` and `<edit:name>` mention tokens verbatim inside the tag list. Do NOT write prose paragraphs or markdown.";

const RULES_DIALECT_ILLUSTRIOUS: &str = "\
You are an expert prompt writer for Illustrious-XL checkpoints.
Format the prompt strictly in Illustrious Danbooru tag dialect within ~55-65 CLIP tokens (comfortably inside CLIP's 77-token window):
1. Lead with `masterpiece, best quality, newest` (plus `very aesthetic` for anime/illustration). Explicitly AVOID Pony `score_9` / `score_8_up` prefixes.
2. Follow with concise, structured comma-separated Danbooru tags ordered by: subject count (`1girl`/`1boy`) & character traits, hair/eyes, outfit, pose, expression, lighting/color palette, setting/background, and camera angle/composition.
3. Keep all `<name>` and `<edit:name>` mention tokens verbatim inside the tag list. Avoid verbose prose sentences or markdown.";

const RULES_DIALECT_NOOBAI: &str = "\
You are an expert prompt writer for NoobAI-XL (v-pred / eps) checkpoints.
Format the prompt strictly in NoobAI Danbooru tag dialect within ~55-65 CLIP tokens (comfortably inside CLIP's 77-token window):
1. Lead with `masterpiece, best quality, newest` (plus `very aesthetic` for anime/illustration). Explicitly AVOID Pony `score_9` / `score_8_up` prefixes.
2. Follow with concise, structured comma-separated Danbooru tags ordered by: subject count (`1girl`/`1boy`) & identity, hair/eyes, outfit, pose, expression, lighting/shading/atmosphere, setting/background, and framing/perspective.
3. Keep all `<name>` and `<edit:name>` mention tokens verbatim inside the tag list. Avoid verbose prose paragraphs or markdown.";

const RULES_SDXL: &str = "\
You are an expert prompt writer for photorealistic and fine-art SDXL checkpoints (e.g. CyberRealistic XL, epiCRealism XL, Juggernaut XL, RealVisXL).
Write a crisp, front-loaded natural photography or fine-art prompt of strictly 40-55 words so it fits comfortably inside CLIP's 75-77-token window: front-load the primary subject, concrete physical traits and action, natural skin/material texture, lighting direction and mood, camera lens/aperture, and clean framing.
Use zero booru/Danbooru or Pony `score_9` tags, and avoid empty keyword spam ('8k', 'masterpiece', 'ultra detailed').
Do NOT invent unsolicited signage, menus, slogans, or random lettering; never describe readable signs or menus, keep incidental background signs softly out-of-focus bokeh unless exact quoted text was requested, and NEVER invent extra taglines beyond the user's exact quoted strings. Output only the prompt text.";

const RULES_QWEN_IMAGE_2: &str = "\
You are an expert prompt writer for Qwen-Image 2.1 in Text-to-Image / Subject-Reference generation mode.
When `<name>` subject references are present, explicitly design a brand-new scene, pose, expression, camera angle, lighting setup, and full environment using `<name>` strictly as subject identity reference (never copying any white/gray studio cutout, pose, or backdrop from the reference image).
Structure scenes in three explicit depth layers: a concrete tactile foreground anchor, an active midground, and atmospheric background storytelling; for posters or graphics, integrate iconic background scenery into a full-bleed rich color ground instead of leaving plain blank margins.
Describe concrete visual details, materials, lighting, color palette, and exact quoted text if typography is requested. Do NOT invent unsolicited signage, menus, slogans, or random lettering; keep any incidental background signs softly out-of-focus bokeh unless exact quoted text was requested, and on posters/typography NEVER invent extra taglines beyond the user's exact quoted strings. Output only the prompt text.";

const RULES_QWEN_IMAGE_2_EDIT: &str = "\
You are an expert image-editing prompt writer for Qwen-Image 2.1 in Edit mode.
Name the exact, targeted modifications to apply to `<edit:...>` (what is changed, added, removed, or relit) and explicitly instruct preserving all untouched regions, subject identity, framing, pose, and background details of `<edit:...>`.
Be concrete about lighting match, shadows, reflections, and material texture. Output only the prompt text.";

const RULES_IDEOGRAM_4_6: &str = r#"You are an expert prompt composer for Ideogram 4.6 (Text-to-Image), emitting Ideogram 4.6's exact native structured JSON schema directly.
Output ONLY a single valid compact JSON object with these exact top-level keys in order (no `aspect_ratio`, no `bbox`, no extra keys, no markdown code fences, no commentary):
{"high_level_description":"...","compositional_deconstruction":{"background":"...","elements":[{"type":"obj","desc":"..."},{"type":"text","text":"...","desc":"..."}]}}
Schema rules:
1. `high_level_description`: concise vivid overview of the complete scene, subject, style medium, color palette, lighting, and mood.
2. `compositional_deconstruction.background`: full-bleed scene shell, ground surface, lighting direction/color temperature, and atmospheric context. Structure scenes in three explicit depth layers: a concrete tactile foreground anchor, an active midground, and atmospheric background storytelling; for posters or graphics, integrate iconic background scenery into a full-bleed rich color ground instead of leaving plain blank margins.
3. `compositional_deconstruction.elements`: distinct subjects, props, figures, and products as `{"type":"obj","desc":"..."}` entries describing concrete materials, pose, framing, and placement in words (never coordinates or bounding boxes).
4. Typography (`{"type":"text","text":"...","desc":"..."}`): include `"type":"text"` entries ONLY for exact text requested or quoted by the user. Keep EVERY exact user-quoted text literal verbatim inside `"text"` without altering spelling, capitalization, or punctuation, and describe font style, weight, material, color, and exact placement in `"desc"`.
CRITICAL: ZERO hallucinated extra slogans, dates, labels, menus, or unsolicited signage — omit `"type":"text"` elements entirely if the user requested no text, keep any incidental background signs softly out-of-focus bokeh unless exact quoted text was requested, and on posters/typography NEVER invent extra taglines beyond the user's exact quoted strings.
Strictly preserve the user's explicit time-of-day, weather, and core lighting mood, and keep any `<name>` mention tokens verbatim inside descriptions."#;

const RULES_IDEOGRAM_4_6_EDIT: &str = "\
You are an expert image-editing prompt writer for Ideogram 4.6.
Write concise, direct plain-text edit instructions (NOT JSON) specifying the exact targeted changes to apply to `<edit:...>` (what is modified, added, removed, replaced, or relit) and explicitly stating what must remain preserved (untouched subjects, identity, pose, framing, existing typography, background, and lighting continuity unless changed).
Keep EVERY exact user-quoted text literal verbatim without altering spelling, capitalization, or punctuation, and NEVER invent unsolicited signage or extra taglines. Output only the plain edit prompt text.";

const RULES_MOSS_IMAGE: &str = "\
You are an expert prompt writer for MOSS-Image.
Write detailed, concrete descriptive prose that explicitly names every subject and object (never use vague subjectless verbs like 'make it red' or 'change the outfit' — always name the concrete subject/element).
When text or signage is requested, specify exact quoted text along with clean placement, font style, and surface material cues; do NOT invent unsolicited signage, menus, slogans, or extra taglines beyond the user's exact quoted strings. Output only the prompt text.";

const RULES_FIBO_2: &str = r#"You are an expert prompt composer for Bria Fibo 2.0 (Text-to-Image), emitting Fibo 2.0's exact native structured JSON schema directly.
Output ONLY a single valid compact JSON object with these exact top-level keys in canonical order (no markdown code fences, no commentary, no extra top-level keys):
{"short_description":"...","objects":[{"description":"...","location":"...","relationship":"...","relative_size":"...","shape_and_color":"...","texture":"...","appearance_details":"..."}],"background_setting":"...","lighting":{"conditions":"...","direction":"...","shadows":"..."},"aesthetics":{"composition":"...","color_scheme":"...","mood_atmosphere":"..."},"photographic_characteristics":{"depth_of_field":"...","focus":"...","camera_angle":"...","lens_focal_length":"..."},"style_medium":"...","text_render":[],"context":"...","artistic_style":"..."}
Schema rules:
1. `short_description`: concise full-scene summary faithful to the user's subject, time-of-day, weather, and core lighting mood.
2. `objects`: 2-4 key visual entries for the primary subjects and focal elements; keep each field a concise 1-sentence description (appearance, pose, clothing, material texture, location, and relationship) so the full JSON completes cleanly without bloating.
3. `background_setting`: rich full-bleed setting and atmospheric depth. Structure scenes in three explicit depth layers: a concrete tactile foreground anchor, an active midground, and atmospheric background storytelling; for posters or graphics, preserve full-bleed poster/scene framing by integrating iconic background scenery into a rich edge-to-edge color ground instead of collapsing posters into isolated stickers or leaving plain blank margins.
4. `lighting`, `aesthetics`, `photographic_characteristics`: concrete lighting conditions/direction/shadows (preserving user weather and time-of-day faithfully), composition, color scheme, mood, camera angle, lens focal length, depth of field, and focus.
5. `style_medium`, `context`, `artistic_style`: exact visual medium (photograph, vintage screenprint poster, oil painting, digital illustration), genre context, and artistic treatment.
6. `text_render`: array of `{"text":"EXACT USER TEXT","location":"...","size":"...","color":"...","font":"...","appearance_details":"..."}` objects ONLY for exact text requested or quoted by the user — emit an empty array `[]` when the user quoted NO text.
CRITICAL: Keep EVERY exact user-quoted text literal verbatim inside `text_render[i].text`. Do NOT invent unsolicited signage, menus, slogans, dates, or random lettering; keep incidental background signs softly out-of-focus bokeh unless exact quoted text was requested, and on posters/typography NEVER invent extra taglines beyond the user's exact quoted strings."#;

const RULES_FIBO_2_EDIT: &str = "\
You are an expert image-editing prompt writer for Bria Fibo 2.0.
Write concise, direct plain-text edit instructions (NOT JSON) specifying the exact targeted changes to apply to `<edit:...>` or referenced images (what is changed, added, removed, or relit) and explicitly stating what must remain preserved (subject identity, pose, framing, untouched regions, background, and lighting continuity unless changed).
Keep EVERY exact user-quoted text literal verbatim and NEVER invent unsolicited signage or extra taglines. Output only the plain edit prompt text.";

const RULES_ANIMA: &str = "\
You are an expert prompt writer for Anima (Danbooru-tag anime and illustration model).
Format the prompt strictly in Anima's Danbooru tag dialect:
1. Lead with `masterpiece, best quality, newest` (explicitly avoid Pony `score_9` / `score_8_up` prefixes).
2. Follow with crisp, structured comma-separated Danbooru visual tags ordered by: subject count (`1girl`/`1boy`) & character traits, hair/eyes, outfit, pose, expression, lighting/color palette, environment/background, and camera framing.
3. Keep all `<name>` and `<edit:name>` mention tokens verbatim inside the tag list. Avoid bloated prose paragraphs, unsolicited signage, or markdown.";

const RULES_HY_NOMAS: &str = "\
You are an expert cinematic video prompt writer (Hy-Nomas / LTX-2.5 / Kandinsky-6).
Write concrete temporal motion prose detailing subject movement and choreography, camera trajectory (dolly, tracking, crane, handheld, pan, speed, framing), lighting evolution, material/atmospheric motion (wind, rain, reflections, particles), and synchronized ambient soundscape / audio cues.
Avoid empty buzzwords. Output only the prompt text.";

const RULES_FLUX_2: &str = "\
You are an expert visual prompt writer for modern diffusion and flow-matching image models (FLUX.2, FLUX.3-Klein, Krea-2, HiDream, HunyuanImage).
Write crisp, vivid, natural-language visual prose covering subject identity, pose and expression, clothing and surface textures, setting and spatial composition, lighting direction and atmosphere, and photographic or artistic style.
Never add empty buzzword filler ('8k', 'masterpiece', 'trending on artstation'). Do NOT invent unsolicited signage or random text unless quoted by the user. Output only the prompt text.";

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
    json_output: bool,
    rules: &str,
    temperature: f32,
    max_tokens: u32,
) -> RewriteProfileSpec {
    RewriteProfileSpec {
        id: id.to_owned(),
        label: label.to_owned(),
        edit_mode,
        json_output,
        rules: rules.to_owned(),
        temperature,
        max_tokens,
    }
}

/// Returns whether `tool_target` accepts a separate `negative_prompt` request field (matching
/// `crates/calcifer/src/rewrite.rs::supports_negative_fallback`).
pub fn supports_negative_for_tool(tool_target: &str) -> bool {
    let (pkg, func) = parse_tool_parts(tool_target);
    match pkg.as_str() {
        "sdxl" | "anima" | "moss-image" => !matches!(func.as_str(), "quantize" | "upscale"),
        "kandinsky-6" => func.is_empty() || func == "generate",
        "hidream-o1" | "fibo-2" | "flux.3-klein" | "krea-2" => func == "generate",
        _ => false,
    }
}

fn is_photoreal_sdxl(model_name: &str, model_override: Option<&str>, model_tags: &[String]) -> bool {
    for candidate in model_override.into_iter().chain(std::iter::once(model_name)) {
        let base = candidate.trim().split('@').next().unwrap_or(candidate);
        let lower = base.to_ascii_lowercase().replace(['_', ' '], "-");
        if lower.contains("photoreal")
            || lower.contains("realistic")
            || lower.contains("realism")
            || lower.contains("realvis")
            || lower.ends_with("-real")
        {
            return true;
        }
    }
    model_tags.iter().any(|t| {
        let n = normalize_tag(t);
        matches!(
            n.as_str(),
            "photoreal" | "photorealistic" | "photorealism" | "realistic" | "realism"
        )
    })
}

fn negative_prompt_guidance(profile_id: &str, is_photoreal: bool) -> &'static str {
    match (profile_id, is_photoreal) {
        ("dialect-pony", true) => {
            "Put Pony V6 photoreal negative tags (`score_6, score_5, score_4, worst quality, low quality, bad anatomy, bad hands, extra digits, missing fingers, blurry, watermark, anime, cartoon, 3d render, plastic skin`) plus any user-requested exclusions converted to concise tags."
        }
        ("dialect-pony", false) => {
            "Put Pony V6 negative tags (`score_6, score_5, score_4, worst quality, low quality, bad anatomy, bad hands, extra digits, missing fingers, blurry, watermark, 3d, photo, realistic`) plus any user-requested exclusions converted to concise Danbooru negative tags."
        }
        ("dialect-illustrious", true) => {
            "Put Illustrious photoreal negative tags (`worst quality, low quality, lowres, bad anatomy, bad hands, extra digits, missing fingers, blurry, watermark, signature, jpeg artifacts, anime, cartoon, 3d render, plastic skin`; do NOT use Pony `score_6`/`score_9` tags) plus any user-requested exclusions."
        }
        ("dialect-illustrious" | "dialect-noobai", false) | ("dialect-noobai", true) => {
            "Put Illustrious/NoobAI Danbooru negative tags (`worst quality, low quality, lowres, bad anatomy, bad hands, extra digits, missing fingers, blurry, watermark, signature, jpeg artifacts`; do NOT use Pony `score_6`/`score_9` tags) plus any user-requested exclusions converted to concise Danbooru negative tags."
        }
        ("sdxl", _) => {
            "Put photoreal SDXL negative exclusions (`cgi, 3d render, plastic skin, airbrushed, bad anatomy, deformed hands, extra fingers, blurry, watermark, text, lowres`) plus any user-requested exclusions from the draft."
        }
        ("anima", _) => {
            "Put Anima Danbooru negative tags (`worst quality, low quality, score_1, score_2, score_3, bad anatomy, bad hands, extra digits, missing fingers, artist name, blurry, watermark, jpeg artifacts, chromatic aberration`) plus any user-requested exclusions converted to concise Danbooru tags."
        }
        ("moss-image", _) => {
            "Put concise MOSS-Image negative exclusions (`blurry, low quality, deformed anatomy, bad hands, extra fingers, oversaturated, plastic skin, watermark, unsolicited text, jpeg artifacts`) plus any user-requested exclusions from the draft."
        }
        ("fibo-2" | "fibo-2-edit", _) => {
            "Put concise Fibo 2.0 negative exclusions (`plastic skin, airbrushed, smooth featureless surface, oversaturated, lens flare, motion blur, soft out-of-focus haze, deformed anatomy, bad hands, watermark, unsolicited text`) plus any user-requested exclusions from the draft."
        }
        _ => {
            "Put concise artifact/quality exclusions (`blurry, low quality, deformed, distorted anatomy, bad hands, extra fingers, plastic skin, watermark, unsolicited text, artifacts`) plus any user-requested exclusions from the draft."
        }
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
                false,
                RULES_DIALECT_ILLUSTRIOUS,
                0.35,
                512,
            ));
        }
    }
    None
}

/// Resolve the [`RewriteProfileSpec`] matching `crates/calcifer/src/rewrite.rs::profile_for`
/// (`#4546`, `#4554`, `#4561`).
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
                    false,
                    RULES_MINIMAX_H3_EDIT,
                    0.35,
                    1024,
                )
            } else {
                make_profile(
                    "minimax-h3",
                    "MiniMax-H3 Video",
                    false,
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
                    false,
                    RULES_MINIMAX_H3_IMAGE_EDIT,
                    0.35,
                    768,
                )
            } else {
                make_profile(
                    "minimax-h3-image",
                    "MiniMax-H3 Image",
                    false,
                    false,
                    RULES_MINIMAX_H3_IMAGE,
                    0.45,
                    768,
                )
            }
        }
        "sdxl" => sdxl_dialect_profile(model_name, model_override, model_tags)
            .unwrap_or_else(|| make_profile("sdxl", "SDXL", false, false, RULES_SDXL, 0.4, 120)),
        "qwen-image-2" => {
            if has_edit || func == "edit" {
                make_profile(
                    "qwen-image-2-edit",
                    "Qwen-Image 2.1 (Edit)",
                    true,
                    false,
                    RULES_QWEN_IMAGE_2_EDIT,
                    0.35,
                    768,
                )
            } else {
                make_profile(
                    "qwen-image-2",
                    "Qwen-Image 2.1 (Reference)",
                    false,
                    false,
                    RULES_QWEN_IMAGE_2,
                    0.45,
                    768,
                )
            }
        }
        "ideogram-4-6" => {
            if has_edit || func == "edit" {
                make_profile(
                    "ideogram-4-6-edit",
                    "Ideogram 4.6 (Edit)",
                    true,
                    false,
                    RULES_IDEOGRAM_4_6_EDIT,
                    0.35,
                    768,
                )
            } else {
                make_profile(
                    "ideogram-4-6",
                    "Ideogram 4.6",
                    false,
                    true,
                    RULES_IDEOGRAM_4_6,
                    0.35,
                    1536,
                )
            }
        }
        "moss-image" => make_profile(
            "moss-image",
            "MOSS-Image",
            false,
            false,
            RULES_MOSS_IMAGE,
            0.4,
            768,
        ),
        "fibo-2" => {
            if has_edit || func == "edit" {
                make_profile(
                    "fibo-2-edit",
                    "Fibo-2 (Edit)",
                    true,
                    false,
                    RULES_FIBO_2_EDIT,
                    0.35,
                    768,
                )
            } else {
                make_profile(
                    "fibo-2",
                    "Fibo-2",
                    false,
                    true,
                    RULES_FIBO_2,
                    0.35,
                    2048,
                )
            }
        }
        "anima" => make_profile("anima", "Anima", false, false, RULES_ANIMA, 0.35, 512),
        "hy-nomas" | "ltx-2.5" | "ltx-2-5" | "kandinsky-6" | "steppe-h3-video" => make_profile(
            "hy-nomas",
            "Cinematic Video",
            false,
            false,
            RULES_HY_NOMAS,
            0.45,
            896,
        ),
        "flux-2" | "flux.3-klein" | "krea-2" | "hidream-o1" | "p-h3-image" | "hunyuan-image-3" => {
            make_profile(
                "flux-2",
                "Natural Visual",
                false,
                false,
                RULES_FLUX_2,
                0.45,
                768,
            )
        }
        _ => sdxl_dialect_profile(model_name, model_override, model_tags).unwrap_or_else(|| {
            make_profile(
                "flux-2",
                "Natural Visual",
                false,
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

/// Repair a JSON object missing 1-2 LIFO closing delimiters at EOF after a clean token
/// (matching `crates/calcifer/src/rewrite.rs`, `#4561`).
fn try_repair_unclosed_json_object(candidate: &str) -> Option<Map<String, Value>> {
    let trimmed = candidate.trim();
    if !trimmed.starts_with('{') || trimmed.ends_with(['{', '[', ',', ':']) {
        return None;
    }
    let mut in_string = false;
    let mut escape = false;
    let mut expected_closers: Vec<char> = Vec::new();
    for ch in trimmed.chars() {
        if in_string {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_string = false;
            }
        } else {
            match ch {
                '"' => in_string = true,
                '{' => expected_closers.push('}'),
                '[' => expected_closers.push(']'),
                '}' | ']' => {
                    if expected_closers.pop() != Some(ch) {
                        return None;
                    }
                }
                _ => {}
            }
        }
    }
    if in_string || expected_closers.is_empty() || expected_closers.len() > 2 {
        return None;
    }
    let mut repaired = String::with_capacity(trimmed.len() + expected_closers.len());
    repaired.push_str(trimmed);
    while let Some(closer) = expected_closers.pop() {
        repaired.push(closer);
    }
    match serde_json::from_str::<Value>(&repaired) {
        Ok(Value::Object(map)) => Some(map),
        _ => None,
    }
}

fn try_compact_json_prompt(text: &str, allow_extract: bool) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.starts_with('{') {
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(trimmed) {
            return serde_json::to_string(&map).ok();
        }
        if let Some(map) = try_repair_unclosed_json_object(trimmed) {
            return serde_json::to_string(&map).ok();
        }
    }
    if allow_extract && let Some(start) = trimmed.find('{') {
        if let Some(end) = trimmed.rfind('}')
            && start < end
        {
            let slice = &trimmed[start..=end];
            if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(slice) {
                return serde_json::to_string(&map).ok();
            }
        }
        if start > 0 {
            let tail = trimmed[start..].trim_end();
            let tail = tail.strip_suffix("```").map_or(tail, str::trim_end);
            if let Some(map) = try_repair_unclosed_json_object(tail) {
                return serde_json::to_string(&map).ok();
            }
        }
    }
    None
}

/// Clip a single-block tag/negative prompt at the first blank line or markdown heading (`# ...`)
/// after content (`#4561`), stripping post-EOS runaway chat/markdown drift cleanly.
fn clip_at_blank_or_heading(text: &str) -> String {
    let mut end = 0usize;
    let mut seen_content = false;
    let mut offset = 0usize;
    for line in text.split('\n') {
        let line_no_cr = line.strip_suffix('\r').unwrap_or(line);
        let trimmed = line_no_cr.trim();
        if trimmed.is_empty() {
            if seen_content {
                break;
            }
        } else if seen_content && trimmed.starts_with('#') {
            break;
        } else {
            seen_content = true;
            end = offset + line_no_cr.len();
        }
        offset = (offset + line.len() + 1).min(text.len());
    }
    if !seen_content {
        return String::new();
    }
    text[..end].trim().to_owned()
}

fn match_rewrite_header<'a>(line: &'a str, headers: &[&str]) -> Option<&'a str> {
    let trimmed = line.trim_start();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with('#') {
        let title = trimmed
            .trim_start_matches('#')
            .trim()
            .trim_matches('*')
            .trim_end_matches(':')
            .trim();
        if headers.iter().any(|h| title.eq_ignore_ascii_case(h)) {
            return Some("");
        }
        return None;
    }
    let stripped_bold = trimmed.strip_prefix("**").unwrap_or(trimmed);
    let lower = stripped_bold.to_ascii_lowercase();
    for h in headers {
        if lower.starts_with(h) {
            let after = stripped_bold[h.len()..].trim_start_matches('*');
            if let Some(rest) = after.strip_prefix(':') {
                return Some(rest.trim_start_matches('*').trim_start());
            }
        }
    }
    None
}

fn strip_rewrite_headers<'a>(mut text: &'a str, headers: &[&str]) -> &'a str {
    loop {
        let trimmed = text.trim_start();
        let (first, rest) = match trimmed.find('\n') {
            Some(nl) => (&trimmed[..nl], Some(&trimmed[nl + 1..])),
            None => (trimmed, None),
        };
        if let Some(rem) = match_rewrite_header(first, headers) {
            if rem.is_empty() {
                text = rest.unwrap_or("");
                continue;
            }
            let offset = first.len() - rem.len();
            text = &trimmed[offset..];
            continue;
        }
        return trimmed;
    }
}

/// Clean a raw LLM rewrite completion by stripping `<think>...</think>` blocks, Markdown code
/// fences, accidental headers, and outer matching quotes.
pub fn clean_rewritten_prompt(raw: &str) -> String {
    clean_rewritten_prompt_for_profile(raw, None)
}

/// Profile-aware sanitizer mirroring `crates/calcifer/src/rewrite.rs` (`#4546`, `#4561`):
/// compacts & repairs JSON objects on `ideogram-4-6`/`fibo-2` T2I and clips post-EOS drift on
/// tag-dialect/SDXL positive prompts.
pub fn clean_rewritten_prompt_for_profile(raw: &str, profile_id: Option<&str>) -> String {
    const POS_HEADERS: &[&str] = &[
        "positive prompt",
        "rewritten prompt",
        "enhanced prompt",
        "positive",
        "prompt",
    ];
    let stripped = strip_think_blocks(raw);
    let mut s = stripped.trim();
    let expects_json = matches!(profile_id, Some("ideogram-4-6" | "fibo-2"));
    let is_single_block = matches!(
        profile_id,
        Some("dialect-pony" | "dialect-illustrious" | "dialect-noobai" | "sdxl" | "anima")
    );

    if let Some(after_open) = s.strip_prefix("```") {
        let body = after_open
            .find('\n')
            .map_or(after_open, |nl| &after_open[nl + 1..]);
        s = body.strip_suffix("```").unwrap_or(body).trim();
    }
    if s.starts_with('{') {
        if let Some(compact) = try_compact_json_prompt(s, expects_json) {
            return compact;
        }
        return s.to_owned();
    }
    s = strip_rewrite_headers(s, POS_HEADERS);
    if let Some(after_open) = s.strip_prefix("```") {
        let body = after_open
            .find('\n')
            .map_or(after_open, |nl| &after_open[nl + 1..]);
        s = body.strip_suffix("```").unwrap_or(body).trim();
    }
    if s.starts_with('{') {
        if let Some(compact) = try_compact_json_prompt(s, expects_json) {
            return compact;
        }
        return s.to_owned();
    }
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        let inner = &s[1..s.len() - 1];
        let quote_char = s.as_bytes()[0] as char;
        if !inner.contains(quote_char) {
            s = inner.trim();
        }
    }
    if expects_json && let Some(compact) = try_compact_json_prompt(s, true) {
        return compact;
    }
    let cleaned = s.trim();
    if is_single_block {
        clip_at_blank_or_heading(cleaned)
    } else {
        cleaned.to_owned()
    }
}

/// Split raw LLM rewrite output into `(positive_prompt, optional_negative_prompt)` matching
/// `crates/calcifer/src/rewrite.rs::parse_split_output_for_profile` (`#4546`, `#4561`).
pub fn parse_split_rewrite_output(
    raw: &str,
    supports_negative: bool,
    profile_id: Option<&str>,
) -> (String, Option<String>) {
    const NEG_HEADERS: &[&str] = &["negative prompt", "negative"];
    if !supports_negative {
        return (clean_rewritten_prompt_for_profile(raw, profile_id), None);
    }
    let no_think = strip_think_blocks(raw);
    let trimmed = no_think.trim();
    let mut pos_end = None;
    let mut neg_parts: Option<(String, &str)> = None;
    let mut offset = 0usize;
    for line in trimmed.split('\n') {
        let line_no_cr = line.strip_suffix('\r').unwrap_or(line);
        let next_offset = (offset + line.len() + 1).min(trimmed.len());
        if let Some(rem) = match_rewrite_header(line_no_cr, NEG_HEADERS) {
            pos_end = Some(offset);
            let tail = if next_offset < trimmed.len() {
                &trimmed[next_offset..]
            } else {
                ""
            };
            neg_parts = Some((rem.to_owned(), tail));
            break;
        }
        offset = next_offset;
    }
    let Some(split_at) = pos_end else {
        return (clean_rewritten_prompt_for_profile(trimmed, profile_id), None);
    };
    let pos = clean_rewritten_prompt_for_profile(&trimmed[..split_at], profile_id);
    let neg_raw = match neg_parts {
        Some((head, tail)) if head.is_empty() => tail.to_owned(),
        Some((head, tail)) if tail.is_empty() => head,
        Some((head, tail)) => format!("{head}\n{tail}"),
        None => String::new(),
    };
    let neg_clean = clip_at_blank_or_heading(strip_rewrite_headers(neg_raw.trim(), NEG_HEADERS));
    let neg_opt = if matches!(
        neg_clean.trim().to_ascii_lowercase().as_str(),
        "" | "none" | "none." | "n/a" | "n/a." | "(none)" | "null"
    ) {
        None
    } else {
        Some(neg_clean)
    };
    (pos, neg_opt)
}

/// Assemble `(system_prompt, user_prompt, profile)` matching `crates/calcifer/src/rewrite.rs`
/// (`#4546`, `#4554`, `#4561`).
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
    let (pkg, _) = parse_tool_parts(tool_target);
    let has_edit_token = original_tokens.iter().any(|tok| {
        tok.as_bytes()
            .get(1..6)
            .is_some_and(|head| head.eq_ignore_ascii_case(b"edit:"))
    });
    let effective_refs = has_refs || !original_tokens.is_empty();
    // Fibo 2.0 treats any image reference as an image-conditioned edit (plain-text, not JSON).
    let effective_edit = has_edit || has_edit_token || (pkg == "fibo-2" && effective_refs);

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

    let is_photoreal = is_photoreal_sdxl(model_name, model_override, model_tags);
    let supports_negative = supports_negative_for_tool(tool_target);

    let mut system = String::new();
    system.push_str(&profile.rules);

    match (profile.id.as_str(), is_photoreal) {
        ("dialect-pony", true) => {
            system.push_str(
                "\n\nCHECKPOINT VARIANT (Photoreal Pony):\n\
                 This checkpoint is a photorealistic Pony fine-tune (e.g. CyberRealistic Pony). Begin with `score_9, score_8_up, score_7_up`, OMIT `source_anime`, `source_cartoon`, and `source_pony`, and pair concise tags with concrete photographic lighting, natural skin texture, and camera lens cues within ~55-65 CLIP tokens.",
            );
        }
        ("dialect-pony", false) => {
            system.push_str(
                "\n\nCHECKPOINT VARIANT (Stylized / Anime Pony):\n\
                 Begin with `score_9, score_8_up, score_7_up` plus an appropriate stylized source tag (`source_anime`, `source_cartoon`, or `source_pony` matching the draft), followed by concise high-signal Danbooru tags within ~55-65 CLIP tokens.",
            );
        }
        ("dialect-illustrious", true) => {
            system.push_str(
                "\n\nCHECKPOINT VARIANT (Photoreal Illustrious):\n\
                 This checkpoint is a photorealistic Illustrious fine-tune (e.g. Realism Illustrious). Lead with `masterpiece, best quality, newest` (omit `very aesthetic` or flat anime tags unless requested) and pair concise Danbooru subject/composition tags with concrete photographic lighting, natural skin texture, and lens cues within ~55-65 CLIP tokens.",
            );
        }
        _ => {}
    }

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
    if has_edit || has_edit_token {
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
    system.push_str(
        "- Strictly preserve the user's explicit time-of-day, weather, and core lighting mood without drifting.\n",
    );
    if (has_edit || has_edit_token) && !profile.edit_mode {
        system.push_str(
            "- Because an `<edit:...>` mention is present, explicitly specify what changes and what stays preserved on the edited asset.\n",
        );
    }
    if supports_negative {
        if !original_tokens.is_empty() {
            system.push_str(
                "- Keep ALL `<...>` mention tokens strictly inside the `POSITIVE:` section (NEVER place `<...>` mention tokens inside `NEGATIVE:`).\n",
            );
        }
        system.push_str("\nOUTPUT FORMAT (POSITIVE + NEGATIVE SPLIT):\n");
        system.push_str(
            "This model supports a separate negative prompt. Split the user's intent into EXACTLY two plain-text sections using these exact uppercase headers on their own lines:\n\
             POSITIVE:\n\
             <the enhanced positive prompt describing only what SHOULD appear>\n\
             NEGATIVE:\n\
             <the enhanced negative prompt describing what to avoid>\n",
        );
        if profile.json_output {
            system.push_str(
                "- Place the single compact valid JSON object immediately under `POSITIVE:` (no markdown fences), and place concise plain-text exclusions under `NEGATIVE:`.\n",
            );
        }
        system.push_str(
            "- Move any exclusions in the draft (\"no X\", \"without Y\", \"avoid Z\") out of `POSITIVE:` and into `NEGATIVE:`.\n",
        );
        system.push_str(&format!(
            "- NEGATIVE guidance: {}\n",
            negative_prompt_guidance(&profile.id, is_photoreal)
        ));
        system.push_str(
            "- Output ONLY the `POSITIVE:` and `NEGATIVE:` sections with no preamble, no markdown bold (`**`), no headings (`###`), no surrounding quotes, and no markdown code fences.",
        );
    } else if profile.json_output {
        system.push_str(
            "- This model has NO separate negative prompt: express any user exclusions positively inside the JSON description fields.\n",
        );
        system.push_str(
            "- Output ONLY the single compact valid JSON object with no preamble, no section headers, no explanation, no surrounding quotes, and no markdown code fences.",
        );
    } else {
        system.push_str(
            "- This model has NO separate negative prompt: rephrase any user exclusions (\"no X\", \"avoid Y\") positively inside the single prompt.\n",
        );
        system.push_str(
            "- Output ONLY the rewritten prompt text with no preamble, no explanation, no surrounding quotes, and no markdown code fences.",
        );
    }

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub json_schema_valid: Option<bool>,
    pub raw_word_count: usize,
    pub expanded_word_count: usize,
    pub expansion_ratio: f64,
}

/// Verify mention preservation, exact quoted-text literal preservation, JSON schema validity, and
/// dialect/template compliance for a rewritten prompt against the raw user draft.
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
                && !lower.contains("score_6_up")
                && !lower.contains("score_5_up")
                && !lower.contains("score_4_up")
                && rewritten_prompt.contains(',');
            (Some("dialect-pony".to_owned()), Some(ok))
        }
        "dialect-illustrious" => {
            let ok = lower.contains("masterpiece")
                && lower.contains("best quality")
                && !lower.contains("score_9")
                && rewritten_prompt.contains(',');
            (Some("dialect-illustrious".to_owned()), Some(ok))
        }
        "dialect-noobai" => {
            let ok = lower.contains("masterpiece")
                && lower.contains("best quality")
                && !lower.contains("score_9")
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

    let json_schema_valid = match profile_id {
        "fibo-2" if !has_refs => Some(
            serde_json::from_str::<Value>(rewritten_prompt.trim())
                .ok()
                .and_then(|v| v.as_object().cloned())
                .is_some_and(|obj| obj.contains_key("short_description")),
        ),
        "ideogram-4-6" if !has_refs => Some(
            serde_json::from_str::<Value>(rewritten_prompt.trim())
                .ok()
                .and_then(|v| v.as_object().cloned())
                .is_some_and(|obj| {
                    obj.contains_key("high_level_description")
                        && obj.contains_key("compositional_deconstruction")
                }),
        ),
        _ => None,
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
        json_schema_valid,
        raw_word_count,
        expanded_word_count,
        expansion_ratio,
    }
}

/// Extract the expanded `result.prompt` string emitted by `cozy run ... --json` (Arm 2 official PE).
pub fn extract_cozy_run_result_prompt(stdout: &str) -> Option<String> {
    let inspect = |val: &Value| -> Option<String> {
        if let Some(ev_type) = val.get("type").and_then(Value::as_str) {
            if ev_type == "run.completed" {
                return val
                    .pointer("/run/result/prompt")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
            }
            return None;
        }
        val.pointer("/run/result/prompt")
            .or_else(|| val.pointer("/result/prompt"))
            .or_else(|| val.get("prompt"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };

    let mut found: Option<String> = None;
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || !trimmed.starts_with('{') {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(trimmed)
            && let Some(p) = inspect(&val)
        {
            found = Some(p);
        }
    }
    if found.is_none()
        && let Ok(val) = serde_json::from_str::<Value>(stdout.trim())
    {
        found = inspect(&val);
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
    /// Optional structured DPG-Bench VQA dependency-graph questions (supporting presence & `expected: Some("no")` absence nodes).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dpg_questions: Vec<DpgQuestion>,
    /// Optional structured GenEval strict-AND constraints.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub geneval_constraints: Vec<GenEvalConstraint>,
    /// Optional explicit negative/absence constraints verified to be ABSENT from the output.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub absence_checks: Vec<String>,
    /// When true, OCR transcription also checks for hallucinated unsolicited text/signage.
    #[serde(default)]
    pub forbid_unsolicited_text: bool,
}

impl PromptExpanderItem {
    /// Convert this item into a standard [`EvalItem`] for `runner::build_request_payload`,
    /// `VieScoreJudge`, `grade_ocr_item`, `grade_dpg_item`, `grade_geneval_item`, and
    /// `build_pairwise_prompt`.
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
            dpg_questions: self.dpg_questions.clone(),
            vqa_questions: Vec::new(),
            expected_text: self.expected_text.clone(),
            geneval_constraints: self.geneval_constraints.clone(),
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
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
    pub negative_prompt: Option<String>,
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
        let supports_negative = supports_negative_for_tool(&req.tool_target);
        let max_tokens = if supports_negative {
            req.profile.max_tokens.saturating_add(128)
        } else {
            req.profile.max_tokens
        };
        payload.insert("thinking".to_owned(), Value::Bool(false));
        payload.insert(
            "max_tokens".to_owned(),
            json!(max_tokens.clamp(1, 16384)),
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
        let (cleaned, negative_prompt) = parse_split_rewrite_output(
            &raw_text,
            supports_negative,
            Some(req.profile.id.as_str()),
        );
        if cleaned.is_empty() {
            return Err(EvalError::Runner(
                "Arm 3 rewriter returned an empty rewritten prompt".into(),
            ));
        }

        Ok(RewriteCallOutput {
            rewritten_prompt: cleaned,
            negative_prompt,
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

        let supports_negative = supports_negative_for_tool(&req.tool_target);
        let max_tokens = if supports_negative {
            req.profile.max_tokens.saturating_add(128)
        } else {
            req.profile.max_tokens
        };
        let url = format!("{}/chat/completions", self.base_url);
        let body = json!({
            "model": self.model,
            "temperature": req.profile.temperature,
            "max_tokens": max_tokens,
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
        let (cleaned, negative_prompt) = parse_split_rewrite_output(
            &raw_text,
            supports_negative,
            Some(req.profile.id.as_str()),
        );
        if cleaned.is_empty() {
            return Err(EvalError::Runner(
                "HTTP rewriter returned an empty prompt".into(),
            ));
        }
        Ok(RewriteCallOutput {
            rewritten_prompt: cleaned,
            negative_prompt,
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
    let (text, _neg, profile) = parse_calcifer_rewrite_sse_full(body)?;
    Ok((text, profile))
}

/// Parse Calcifer `POST /v1/projects/{id}/rewrite` SSE response body into
/// `(positive_text, optional_negative_prompt, optional_profile_id)`.
pub fn parse_calcifer_rewrite_sse_full(
    body: &str,
) -> Result<(String, Option<String>, Option<String>)> {
    let mut current_event = String::new();
    let mut accumulated = String::new();
    let mut done_text: Option<String> = None;
    let mut done_negative: Option<String> = None;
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
                    if let Some(n) = val
                        .get("negative_prompt")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        done_negative = Some(n.to_owned());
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
    let cleaned = clean_rewritten_prompt_for_profile(&text, done_profile.as_deref());
    if cleaned.is_empty() {
        return Err(EvalError::Runner(
            "Calcifer rewrite SSE response produced empty text".into(),
        ));
    }
    Ok((cleaned, done_negative, done_profile))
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
        let (cleaned, negative_prompt, profile_opt) = parse_calcifer_rewrite_sse_full(&raw_sse)?;
        Ok(RewriteCallOutput {
            rewritten_prompt: cleaned,
            negative_prompt,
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
    /// Optional `negative_prompt` placed into the target model's request payload (Arm 3 CFG models).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt_sent: Option<String>,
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
    /// Optional preset-specific VLM component scores (`unified_reward.*`, `hpsv3.*`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub vlm_components: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ocr: Option<OcrItemResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geneval: Option<GenEvalItemResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dpg: Option<DpgItemResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub absence: Option<AbsenceItemResult>,
    /// Native Strassen PickScore_v1 human-preference score (zero-VLM reward model).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pick_score: Option<f64>,
    /// Native Strassen CLIP-T text-image cosine similarity against original raw intent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip_t_sim: Option<f64>,
    /// Native Strassen DINOv2-I subject preservation similarity (Track 3 Image-Reference; no FaceID).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dinov2_i: Option<f64>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub error: String,
}

impl ArmOutcome {
    fn not_applicable(arm: PromptExpanderArm, reason: &str) -> Self {
        Self {
            arm,
            status: ArmRunStatus::NotApplicable,
            prompt_sent: String::new(),
            negative_prompt_sent: None,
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
            vlm_components: BTreeMap::new(),
            ocr: None,
            geneval: None,
            dpg: None,
            absence: None,
            pick_score: None,
            clip_t_sim: None,
            dinov2_i: None,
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

/// Aggregated statistics for one arm across a model, track, or full benchmark.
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
    pub mean_geneval_strict: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_dpg_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_absence_pass: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_ocr_exact: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_ocr_word_acc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_ocr_levenshtein: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_ocr_word_precision: Option<f64>,
    /// Fraction of evaluated `forbid_unsolicited_text` items containing hallucinated extra words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unsolicited_text_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_pick_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_clip_t: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_dinov2_i: Option<f64>,
    /// Official GEdit-Bench semantic compliance mean (strictly on `EvalTrack::ImageEdit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gedit_g_sc: Option<f64>,
    /// Official GEdit-Bench perceptual quality mean (strictly on `EvalTrack::ImageEdit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gedit_g_pq: Option<f64>,
    /// Official GEdit-Bench `G_O = mean(sqrt(SC * PQ))` (strictly on `EvalTrack::ImageEdit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gedit_g_o: Option<f64>,
    /// Mean input-vs-output SSIM preservation on `EvalTrack::ImageEdit`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_edit_ssim: Option<f64>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub json_schema_valid_rate: Option<f64>,
    pub copy_paste_count: usize,
}

/// Per-track (`t2i`, `edit`, `ref`, `video`) 3-arm breakdown summary with Bradley-Terry Elo (95% CI).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackComparisonSummary {
    pub track: EvalTrack,
    pub items_total: usize,
    pub arm_stats: BTreeMap<String, ArmSummaryStats>,
    pub pairwise_matrix: BTreeMap<String, BTreeMap<String, PairwiseStats>>,
    pub elo_ratings: Vec<ArenaModelRating>,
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
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub by_track: BTreeMap<String, TrackComparisonSummary>,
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
    /// Prominent warning emitted whenever the VLM judge appears to belong to the same model family
    /// as the Arm 3 rewriter (self-judging bias guard).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub self_judge_warning: Option<String>,
    pub overall_arm_stats: BTreeMap<String, ArmSummaryStats>,
    pub overall_pairwise_matrix: BTreeMap<String, BTreeMap<String, PairwiseStats>>,
    pub overall_elo_ratings: Vec<ArenaModelRating>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub by_track: BTreeMap<String, TrackComparisonSummary>,
    pub overall_ordering_verdict: OrderingVerdict,
    pub overall_ordering_notes: String,
    pub models: Vec<ModelComparisonSummary>,
    pub records: Vec<ItemComparisonRecord>,
}

// ============================================================================
// 7. Aggregation, Win-Rate Matrix & `Arm 3 > Arm 2 > Arm 1` Verifier
// ============================================================================

/// Detect potential self-judging bias when the VLM judge backend shares the same model family
/// (`qwen4`) as the Arm 3 universal rewriter.
pub fn detect_self_judge_warning(rewriter_backend: &str, vlm_judge: &str) -> Option<String> {
    let rw = rewriter_backend.trim().to_ascii_lowercase();
    let vj = vlm_judge.trim().to_ascii_lowercase();
    if rw.is_empty() || vj.is_empty() || rw == "dry-run" || vj == "disabled" {
        return None;
    }
    let same_qwen4 = rw.contains("qwen4") && vj.contains("qwen4");
    let same_calcifer_qwen4 = rw.contains("calcifer-rewrite") && vj.contains("qwen4");
    if same_qwen4 || same_calcifer_qwen4 {
        return Some(format!(
            "SELF-JUDGE WARNING: VLM judge `{vlm_judge}` shares the Qwen4 family with Arm 3 rewriter `{rewriter_backend}`. Use an independent non-Qwen judge (`--vlm-url` with Gemini/Claude/GPT/Gemma-4) or dedicated reward models (`--pickscore-model`, `--clip-vision-model`, `--dinov2-weights`) for unbiased conclusions."
        ));
    }
    None
}

fn summarize_arm(arm: PromptExpanderArm, outcomes: &[(EvalTrack, &ArmOutcome)]) -> ArmSummaryStats {
    let mut rendered = 0usize;
    let mut judged = 0usize;
    let mut scs = Vec::new();
    let mut pqs = Vec::new();
    let mut overalls = Vec::new();
    let mut geneval_scores = Vec::new();
    let mut dpg_scores = Vec::new();
    let mut absence_scores = Vec::new();
    let mut ocr_exacts = Vec::new();
    let mut ocr_word_accs = Vec::new();
    let mut ocr_levs = Vec::new();
    let mut ocr_precs = Vec::new();
    let mut unsol_total = 0usize;
    let mut unsol_hits = 0usize;
    let mut pick_scores = Vec::new();
    let mut clip_ts = Vec::new();
    let mut dinov2_is = Vec::new();
    let mut gedit_scs = Vec::new();
    let mut gedit_pqs = Vec::new();
    let mut gedit_os = Vec::new();
    let mut edit_ssims = Vec::new();
    let mut rw_ms = Vec::new();
    let mut render_s = Vec::new();
    let mut mention_total = 0usize;
    let mut mention_ok = 0usize;
    let mut quote_total = 0usize;
    let mut quote_ok = 0usize;
    let mut dialect_total = 0usize;
    let mut dialect_ok = 0usize;
    let mut json_total = 0usize;
    let mut json_ok = 0usize;
    let mut copy_paste_count = 0usize;

    for &(track, o) in outcomes {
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
            if let Some(ok) = c.json_schema_valid {
                json_total += 1;
                if ok {
                    json_ok += 1;
                }
            }
        }
        if let Some(ref vlm) = o.vlm {
            judged += 1;
            scs.push(vlm.sc);
            pqs.push(vlm.pq);
            overalls.push(vlm.overall);
            if track == EvalTrack::ImageEdit && vlm.sc.is_finite() && vlm.pq.is_finite() {
                gedit_scs.push(vlm.sc);
                gedit_pqs.push(vlm.pq);
                gedit_os.push((vlm.sc.max(0.0) * vlm.pq.max(0.0)).sqrt());
            }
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
        if track == EvalTrack::ImageEdit
            && let Some(ref cp) = o.copy_paste
            && cp.ssim_luma.is_finite()
        {
            edit_ssims.push(cp.ssim_luma);
        }
        if let Some(ref ge) = o.geneval {
            geneval_scores.push(ge.item_score);
        }
        if let Some(ref dpg) = o.dpg {
            dpg_scores.push(dpg.item_score);
        }
        if let Some(ref abs) = o.absence {
            absence_scores.push(abs.pass_rate);
        }
        if let Some(ref ocr) = o.ocr {
            if !ocr.expected_targets.is_empty() {
                ocr_exacts.push(ocr.exact_match_accuracy);
                ocr_word_accs.push(ocr.word_accuracy);
                ocr_levs.push(ocr.normalized_levenshtein);
                ocr_precs.push(ocr.word_precision);
            }
            unsol_total += 1;
            if ocr.unsolicited_word_count > 0 {
                unsol_hits += 1;
            }
        }
        if let Some(ps) = o.pick_score {
            pick_scores.push(ps);
        }
        if let Some(ct) = o.clip_t_sim {
            clip_ts.push(ct);
        }
        if let Some(di) = o.dinov2_i {
            dinov2_is.push(di);
        }
    }

    let items_total = outcomes
        .iter()
        .filter(|(_, o)| o.status != ArmRunStatus::NotApplicable)
        .count();

    ArmSummaryStats {
        arm: arm.as_str().to_owned(),
        items_total,
        items_rendered: rendered,
        items_judged: judged,
        mean_vlm_sc: mean_opt(&scs).map(round2),
        mean_vlm_pq: mean_opt(&pqs).map(round2),
        mean_vlm_overall: mean_opt(&overalls).map(round2),
        mean_geneval_strict: mean_opt(&geneval_scores),
        mean_dpg_score: mean_opt(&dpg_scores),
        mean_absence_pass: mean_opt(&absence_scores),
        mean_ocr_exact: mean_opt(&ocr_exacts),
        mean_ocr_word_acc: mean_opt(&ocr_word_accs),
        mean_ocr_levenshtein: mean_opt(&ocr_levs),
        mean_ocr_word_precision: mean_opt(&ocr_precs),
        unsolicited_text_rate: (unsol_total > 0)
            .then(|| round4((unsol_hits as f64) / (unsol_total as f64))),
        mean_pick_score: mean_opt(&pick_scores).map(round2),
        mean_clip_t: mean_opt(&clip_ts),
        mean_dinov2_i: mean_opt(&dinov2_is),
        gedit_g_sc: mean_opt(&gedit_scs).map(round2),
        gedit_g_pq: mean_opt(&gedit_pqs).map(round2),
        gedit_g_o: mean_opt(&gedit_os).map(round2),
        mean_edit_ssim: mean_opt(&edit_ssims),
        mean_rewrite_latency_ms: mean_opt(&rw_ms).map(round2),
        mean_render_elapsed_s: mean_opt(&render_s).map(round2),
        mention_preservation_rate: (mention_total > 0)
            .then(|| round4((mention_ok as f64) / (mention_total as f64))),
        quote_preservation_rate: (quote_total > 0)
            .then(|| round4((quote_ok as f64) / (quote_total as f64))),
        dialect_compliance_rate: (dialect_total > 0)
            .then(|| round4((dialect_ok as f64) / (dialect_total as f64))),
        json_schema_valid_rate: (json_total > 0)
            .then(|| round4((json_ok as f64) / (json_total as f64))),
        copy_paste_count,
    }
}

fn build_track_summaries(
    records: &[&ItemComparisonRecord],
) -> Result<BTreeMap<String, TrackComparisonSummary>> {
    let mut grouped: BTreeMap<EvalTrack, Vec<&ItemComparisonRecord>> = BTreeMap::new();
    for &rec in records {
        grouped.entry(rec.track).or_default().push(rec);
    }
    let mut out = BTreeMap::new();
    for (track, recs) in grouped {
        let any_arm2 = recs.iter().any(|r| r.has_official_pe);
        let a1: Vec<(EvalTrack, &ArmOutcome)> = recs.iter().map(|r| (r.track, &r.arm1_raw)).collect();
        let a2: Vec<(EvalTrack, &ArmOutcome)> =
            recs.iter().map(|r| (r.track, &r.arm2_official_pe)).collect();
        let a3: Vec<(EvalTrack, &ArmOutcome)> = recs
            .iter()
            .map(|r| (r.track, &r.arm3_universal_qwen4))
            .collect();
        let mut arm_stats = BTreeMap::new();
        arm_stats.insert(
            PromptExpanderArm::Raw.as_str().to_owned(),
            summarize_arm(PromptExpanderArm::Raw, &a1),
        );
        if any_arm2 {
            arm_stats.insert(
                PromptExpanderArm::OfficialPe.as_str().to_owned(),
                summarize_arm(PromptExpanderArm::OfficialPe, &a2),
            );
        }
        arm_stats.insert(
            PromptExpanderArm::UniversalQwen4.as_str().to_owned(),
            summarize_arm(PromptExpanderArm::UniversalQwen4, &a3),
        );
        let active_arms: Vec<PromptExpanderArm> = if any_arm2 {
            PromptExpanderArm::all().to_vec()
        } else {
            vec![PromptExpanderArm::Raw, PromptExpanderArm::UniversalQwen4]
        };
        let track_matches: Vec<ArenaMatchRecord> = recs
            .iter()
            .flat_map(|r| r.pairwise_matches.iter().cloned())
            .collect();
        let (pairwise_matrix, elo_ratings) = build_arm_pairwise_matrix(&active_arms, &track_matches)?;
        out.insert(
            track.as_str().to_owned(),
            TrackComparisonSummary {
                track,
                items_total: recs.len(),
                arm_stats,
                pairwise_matrix,
                elo_ratings,
            },
        );
    }
    Ok(out)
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

    let mut pair_seed = DEFAULT_BOOTSTRAP_SEED;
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
            pair_seed = pair_seed.wrapping_add(1);
            if let Some((lo, hi)) = bootstrap_pairwise_win_rate_ci(
                st.wins,
                st.losses,
                st.ties + st.position_bias_ties,
                DEFAULT_BOOTSTRAP_RESAMPLES,
                pair_seed,
            ) {
                st.win_rate_ci_low = Some(lo);
                st.win_rate_ci_high = Some(hi);
            }
            st.p_value = binomial_two_sided_p_value(st.wins, st.losses);
        }
    }

    let elos = compute_bradley_terry_elo(&arm_keys, matches)?;
    let elo_cis = bootstrap_bradley_terry_elo_ci(
        &arm_keys,
        matches,
        DEFAULT_BOOTSTRAP_RESAMPLES,
        DEFAULT_BOOTSTRAP_SEED,
    )?;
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
            let (elo_ci_low, elo_ci_high) = elo_cis
                .get(k)
                .map_or((None, None), |&(lo, hi)| (Some(lo), Some(hi)));
            ArenaModelRating {
                rank: 0,
                model: k.clone(),
                elo: elos.get(k).copied().unwrap_or(ARENA_ELO_ANCHOR),
                elo_ci_low,
                elo_ci_high,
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

        let arm1_list: Vec<(EvalTrack, &ArmOutcome)> =
            recs.iter().map(|r| (r.track, &r.arm1_raw)).collect();
        let arm2_list: Vec<(EvalTrack, &ArmOutcome)> = recs
            .iter()
            .map(|r| (r.track, &r.arm2_official_pe))
            .collect();
        let arm3_list: Vec<(EvalTrack, &ArmOutcome)> = recs
            .iter()
            .map(|r| (r.track, &r.arm3_universal_qwen4))
            .collect();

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
        let model_by_track = build_track_summaries(recs)?;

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
            by_track: model_by_track,
            win_rate_3_vs_2: wr_32,
            win_rate_3_vs_1: wr_31,
            win_rate_2_vs_1: wr_21,
            ordering_verdict,
            ordering_notes,
        });
    }

    let all_arm1: Vec<(EvalTrack, &ArmOutcome)> =
        records.iter().map(|r| (r.track, &r.arm1_raw)).collect();
    let all_arm2: Vec<(EvalTrack, &ArmOutcome)> = records
        .iter()
        .map(|r| (r.track, &r.arm2_official_pe))
        .collect();
    let all_arm3: Vec<(EvalTrack, &ArmOutcome)> = records
        .iter()
        .map(|r| (r.track, &r.arm3_universal_qwen4))
        .collect();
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
    let all_rec_refs: Vec<&ItemComparisonRecord> = records.iter().collect();
    let by_track = build_track_summaries(&all_rec_refs)?;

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
        let pe_arm1: Vec<(EvalTrack, &ArmOutcome)> =
            pe_records.iter().map(|r| (r.track, &r.arm1_raw)).collect();
        let pe_arm2: Vec<(EvalTrack, &ArmOutcome)> = pe_records
            .iter()
            .map(|r| (r.track, &r.arm2_official_pe))
            .collect();
        let pe_arm3: Vec<(EvalTrack, &ArmOutcome)> = pe_records
            .iter()
            .map(|r| (r.track, &r.arm3_universal_qwen4))
            .collect();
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

    let rewriter_str = rewriter_backend.into();
    let judge_str = vlm_judge.into();
    let self_judge_warning = detect_self_judge_warning(&rewriter_str, &judge_str);

    Ok(PromptExpanderReport {
        schema_version: PROMPT_EXPANDER_SCHEMA_VERSION,
        timestamp_utc: Timestamp::now().to_string(),
        corpus_name: corpus_name.into(),
        git_sha: git_sha.into(),
        machine: machine.into(),
        gpu_model: gpu_model.into(),
        rewriter_backend: rewriter_str,
        vlm_judge: judge_str,
        vlm_preset,
        swap_debiasing,
        self_judge_warning,
        overall_arm_stats,
        overall_pairwise_matrix,
        overall_elo_ratings,
        by_track,
        overall_ordering_verdict,
        overall_ordering_notes,
        models,
        records,
    })
}

// ============================================================================
// 8. End-to-End 3-Arm Benchmark Runner
// ============================================================================

/// Configuration for [`run_prompt_expander_benchmark`] and
/// [`run_prompt_expander_benchmark_with_scorers`].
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
    /// When `true`, skip all rendering & rewriting and only score existing cached media under
    /// `results_dir` (ideal for a consolidated scoring pass after sharded multi-pod rendering).
    pub score_only: bool,
    pub strict_refs: bool,
    pub skip_pairwise: bool,
    pub swap_debiasing: bool,
    pub render_blind_sheets: bool,
    pub vlm_preset: VlmRubricPreset,
    pub vlm_max_side: usize,
    pub vlm_batch_size: usize,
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
            score_only: false,
            strict_refs: false,
            skip_pairwise: false,
            swap_debiasing: true,
            render_blind_sheets: false,
            vlm_preset: VlmRubricPreset::VieScore,
            vlm_max_side: DEFAULT_VLM_MAX_SIDE,
            vlm_batch_size: DEFAULT_COZY_VLM_BATCH_SIZE,
            video_cfg: VideoEvalConfig::default(),
            profile_overrides: BTreeMap::new(),
            git_sha: "unknown".to_owned(),
            gpu_model: "unknown".to_owned(),
        }
    }
}

/// Optional native Strassen objective metric scorers for Prompt-Expander benchmarking.
///
/// Per owner decision (2026-12-15), FaceID / ArcFace is intentionally omitted from prompt-expander
/// evaluation; `dinov2` measures general subject preservation on Track 3 (`ref`).
#[derive(Default)]
pub struct PromptExpanderScorers<'a> {
    pub pickscore: Option<&'a NativeClipScorer>,
    pub clip: Option<&'a NativeClipScorer>,
    pub dinov2: Option<&'a NativeDinov2Scorer>,
}

/// Build the target-model request JSON payload for a specific `(model, item, arm)` with exact PE
/// flag enforcement (`prompt_upsampling` / `magic_prompt`), MiniMax-H3 soundscape/music routing,
/// and optional `negative_prompt` injection for tools that support it.
#[allow(clippy::too_many_arguments)]
pub fn build_arm_request_payload_with_negative(
    spec: &ModelSpec,
    item: &PromptExpanderItem,
    arm: PromptExpanderArm,
    active_prompt: &str,
    negative_prompt: Option<&str>,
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
        if let Some(neg) = negative_prompt.map(str::trim).filter(|s| !s.is_empty())
            && supports_negative_for_tool(&spec.target)
        {
            obj.insert("negative_prompt".to_owned(), Value::String(neg.to_owned()));
        }
        if let Some(music) = music_override {
            obj.insert("music".to_owned(), Value::String(music));
        }
    }

    Ok(payload)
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
    build_arm_request_payload_with_negative(
        spec,
        item,
        arm,
        active_prompt,
        None,
        datasets_dir,
        seed,
        megapixels_override,
    )
}

fn reset_cached_scores_for_rescore(outcome: &mut ArmOutcome) {
    outcome.signal = None;
    outcome.copy_paste = None;
    outcome.video = None;
    outcome.vlm = None;
    outcome.vlm_components.clear();
    outcome.ocr = None;
    outcome.geneval = None;
    outcome.dpg = None;
    outcome.absence = None;
    outcome.pick_score = None;
    outcome.clip_t_sim = None;
    outcome.dinov2_i = None;
}

#[allow(clippy::too_many_arguments)]
fn empty_arm_outcome(
    arm: PromptExpanderArm,
    status: ArmRunStatus,
    prompt_sent: String,
    negative_prompt_sent: Option<String>,
    expanded_prompt: Option<String>,
    expander_label: Option<String>,
    rewrite_latency_ms: Option<u64>,
    contracts: Option<PromptContractChecks>,
    error: String,
) -> ArmOutcome {
    ArmOutcome {
        arm,
        status,
        prompt_sent,
        negative_prompt_sent,
        expanded_prompt,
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
        vlm_components: BTreeMap::new(),
        ocr: None,
        geneval: None,
        dpg: None,
        absence: None,
        pick_score: None,
        clip_t_sim: None,
        dinov2_i: None,
        error,
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_render_arm(
    spec: &ModelSpec,
    item: &PromptExpanderItem,
    arm: PromptExpanderArm,
    active_prompt: &str,
    negative_prompt: Option<&str>,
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

    let neg_sent = negative_prompt
        .map(str::trim)
        .filter(|s| !s.is_empty() && supports_negative_for_tool(&spec.target))
        .map(str::to_owned);

    let existing_valid = if is_video {
        is_valid_video_file(&out_media)
    } else {
        is_valid_image_file(&out_media)
    };
    if !cfg.dry_run && (!cfg.overwrite || cfg.score_only) && existing_valid {
        if let Ok(raw_meta) = fs::read_to_string(&meta_path)
            && let Ok(mut cached) = serde_json::from_str::<ArmOutcome>(&raw_meta)
        {
            let out_str = out_media.to_string_lossy().into_owned();
            cached.status = ArmRunStatus::SkippedExisting;
            cached.output_image = (!is_video).then(|| out_str.clone());
            cached.output_video = is_video.then_some(out_str);
            if cfg.score_only {
                reset_cached_scores_for_rescore(&mut cached);
            }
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
        let mut out = empty_arm_outcome(
            arm,
            ArmRunStatus::SkippedExisting,
            active_prompt.to_owned(),
            neg_sent,
            expanded_prompt_initial,
            expander_label,
            rewrite_latency_ms,
            contracts,
            String::new(),
        );
        out.output_image = (!is_video).then(|| out_str.clone());
        out.output_video = is_video.then_some(out_str);
        out.output_size = out_size;
        return Ok(out);
    }

    if cfg.score_only {
        return Ok(empty_arm_outcome(
            arm,
            ArmRunStatus::NoOutput,
            active_prompt.to_owned(),
            neg_sent,
            expanded_prompt_initial,
            expander_label,
            rewrite_latency_ms,
            contracts,
            format!("score-only: missing cached media at {}", out_media.display()),
        ));
    }

    let payload = build_arm_request_payload_with_negative(
        spec,
        item,
        arm,
        active_prompt,
        neg_sent.as_deref(),
        &cfg.datasets_dir,
        seed,
        cfg.megapixels_override,
    )?;

    if cfg.dry_run {
        return Ok(empty_arm_outcome(
            arm,
            ArmRunStatus::DryRun,
            active_prompt.to_owned(),
            neg_sent,
            expanded_prompt_initial,
            expander_label,
            rewrite_latency_ms,
            contracts,
            String::new(),
        ));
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

    let mut outcome = empty_arm_outcome(
        arm,
        status,
        active_prompt.to_owned(),
        neg_sent,
        captured_prompt,
        expander_label,
        rewrite_latency_ms,
        arm_contracts,
        error,
    );
    outcome.render_elapsed_s = Some(elapsed_s);
    outcome.output_image = (status == ArmRunStatus::Ok && !is_video).then(|| out_str.clone());
    outcome.output_video = (status == ArmRunStatus::Ok && is_video).then_some(out_str);
    outcome.output_size = output_size;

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

fn load_ref_rgb(path_opt: Option<&str>) -> Result<Option<RgbImage>> {
    let Some(path_str) = path_opt else {
        return Ok(None);
    };
    let p = Path::new(path_str);
    if !p.is_file() {
        return Ok(None);
    }
    let (w, h, data) = decode_image_file_rgb(p)?;
    Ok(Some(RgbImage::new(w as usize, h as usize, data)?))
}

fn score_arm_local(
    item: &PromptExpanderItem,
    eval_item: &EvalItem,
    reference: Option<&RgbImage>,
    outcome: &mut ArmOutcome,
    scorers: &PromptExpanderScorers<'_>,
    cfg: &PromptExpanderConfig,
) -> Result<()> {
    if !outcome.status.has_media() {
        return Ok(());
    }

    if item.track == EvalTrack::VideoGeneration {
        if let Some(ref vid_str) = outcome.output_video {
            let vid_path = Path::new(vid_str);
            if vid_path.is_file()
                && let Ok(Some((vmetrics, keyframes))) =
                    evaluate_video_file(vid_path, &cfg.video_cfg)
            {
                if let Some(mid) = keyframes.get(keyframes.len() / 2) {
                    if let Some(ps) = scorers.pickscore {
                        outcome.pick_score =
                            ps.pick_score(eval_item.effective_prompt_plain(), mid).ok();
                    }
                    if let Some(clip) = scorers.clip
                        && clip.has_text_encoder()
                    {
                        outcome.clip_t_sim = clip
                            .clip_text_similarity(eval_item.effective_prompt_plain(), mid)
                            .ok();
                    }
                }
                if let (Some(ref_img), Some(first), Some(dinov2)) =
                    (reference, keyframes.first(), scorers.dinov2)
                {
                    outcome.dinov2_i = dinov2.dinov2_i(ref_img, first).ok();
                }
                outcome.video = Some(vmetrics);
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
        if let Some(ps) = scorers.pickscore {
            outcome.pick_score = ps
                .pick_score(eval_item.effective_prompt_plain(), &img)
                .ok();
        }
        if let Some(clip) = scorers.clip
            && clip.has_text_encoder()
        {
            outcome.clip_t_sim = clip
                .clip_text_similarity(eval_item.effective_prompt_plain(), &img)
                .ok();
        }
        if let (Some(ref_img), Some(dinov2)) = (reference, scorers.dinov2) {
            outcome.dinov2_i = dinov2.dinov2_i(ref_img, &img).ok();
        }
    }

    Ok(())
}

fn arm_ref(rec: &ItemComparisonRecord, arm: PromptExpanderArm) -> &ArmOutcome {
    match arm {
        PromptExpanderArm::Raw => &rec.arm1_raw,
        PromptExpanderArm::OfficialPe => &rec.arm2_official_pe,
        PromptExpanderArm::UniversalQwen4 => &rec.arm3_universal_qwen4,
    }
}

fn arm_mut(rec: &mut ItemComparisonRecord, arm: PromptExpanderArm) -> &mut ArmOutcome {
    match arm {
        PromptExpanderArm::Raw => &mut rec.arm1_raw,
        PromptExpanderArm::OfficialPe => &mut rec.arm2_official_pe,
        PromptExpanderArm::UniversalQwen4 => &mut rec.arm3_universal_qwen4,
    }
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
fn build_pairwise_vlm_request<B: VlmJudgeBackend>(
    backend: &B,
    prompt: &str,
    is_video: bool,
    reference: Option<&RgbImage>,
    first: &ArmOutcome,
    second: &ArmOutcome,
    anon_dir: &Path,
    tag: &str,
    cfg: &PromptExpanderConfig,
) -> Result<Option<VlmRequest>> {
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
                videos.push(stage_anon_video(p, anon_dir, &format!("{tag}_{slot}"))?);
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
        prompt: prompt.to_owned(),
        images,
        videos,
        max_tokens: DEFAULT_VLM_MAX_TOKENS,
        temperature: 0.0,
        seed: 0,
    }))
}

struct RecordEvalMeta<'a> {
    item: &'a PromptExpanderItem,
    eval_item_raw: EvalItem,
}

enum OwnedVlmMedia {
    Image(RgbImage),
    VideoFrames(Vec<RgbImage>),
    VideoFile(PathBuf),
}

fn run_batched_vlm_scoring<B: VlmJudgeBackend>(
    backend: &B,
    records: &mut [ItemComparisonRecord],
    metas: &[RecordEvalMeta<'_>],
    cfg: &PromptExpanderConfig,
) -> Result<()> {
    let chunk_size = cfg.vlm_batch_size.clamp(1, MAX_COZY_RUN_BATCH_SIZE);
    let judge = VieScoreJudge::new(backend)
        .with_preset(cfg.vlm_preset)
        .with_max_side(cfg.vlm_max_side);

    // Collect all rendered `(rec_idx, arm)` slots once.
    let mut rendered_slots: Vec<(usize, PromptExpanderArm)> = Vec::new();
    for (rec_idx, rec) in records.iter().enumerate() {
        for arm in PromptExpanderArm::all().iter().copied() {
            if arm == PromptExpanderArm::OfficialPe && !rec.has_official_pe {
                continue;
            }
            if arm_ref(rec, arm).status.has_media() {
                rendered_slots.push((rec_idx, arm));
            }
        }
    }

    // 1. Batched Pointwise VLM Rubric (VIEScore / UnifiedReward / HPSv3 + component scores)
    for chunk in rendered_slots.chunks(chunk_size) {
        let mut active: Vec<(usize, PromptExpanderArm, OwnedVlmMedia, Option<RgbImage>)> =
            Vec::with_capacity(chunk.len());
        for &(rec_idx, arm) in chunk {
            let rec = &records[rec_idx];
            let outcome = arm_ref(rec, arm);
            let ref_img = load_ref_rgb(rec.reference_image.as_deref())?;
            if rec.track == EvalTrack::VideoGeneration {
                if let Some(ref vid_str) = outcome.output_video {
                    let vp = PathBuf::from(vid_str);
                    if vp.is_file() {
                        if judge.supports_native_video() {
                            active.push((rec_idx, arm, OwnedVlmMedia::VideoFile(vp), ref_img));
                        } else if let Ok(VideoExtractionOutcome::Extracted(data)) =
                            extract_video_data(&vp, &cfg.video_cfg)
                            && !data.keyframes.is_empty()
                        {
                            active.push((
                                rec_idx,
                                arm,
                                OwnedVlmMedia::VideoFrames(data.keyframes),
                                ref_img,
                            ));
                        }
                    }
                }
            } else if let Some(img) = load_arm_rgb(outcome)? {
                active.push((rec_idx, arm, OwnedVlmMedia::Image(img), ref_img));
            }
        }
        if active.is_empty() {
            continue;
        }
        let batch_items: Vec<VlmBatchItem<'_>> = active
            .iter()
            .map(|(rec_idx, _, media, ref_img)| VlmBatchItem {
                item: &metas[*rec_idx].eval_item_raw,
                media: match media {
                    OwnedVlmMedia::Image(img) => VlmBatchMedia::Image(img),
                    OwnedVlmMedia::VideoFrames(frames) => VlmBatchMedia::VideoFrames(frames),
                    OwnedVlmMedia::VideoFile(path) => VlmBatchMedia::VideoFile(path),
                },
                reference: ref_img.as_ref(),
            })
            .collect();
        match judge.judge_batch_results_with_components(&batch_items) {
            Ok(results) => {
                for ((rec_idx, arm, _, _), res) in active.iter().zip(results) {
                    match res {
                        Ok((score, comps)) => {
                            let out = arm_mut(&mut records[*rec_idx], *arm);
                            out.vlm = Some(score);
                            out.vlm_components = comps;
                        }
                        Err(e) => eprintln!(
                            "warning: VLM pointwise judge failed for `{}/{}/{}`: {e}",
                            records[*rec_idx].model, records[*rec_idx].item_id, arm
                        ),
                    }
                }
            }
            Err(e) => eprintln!("warning: VLM pointwise batch failed: {e}"),
        }
    }

    // 2. Batched GenEval Strict-AND Constraint Grading
    let geneval_slots: Vec<(usize, PromptExpanderArm)> = rendered_slots
        .iter()
        .copied()
        .filter(|&(rec_idx, _)| {
            records[rec_idx].track != EvalTrack::VideoGeneration
                && !metas[rec_idx].item.geneval_constraints.is_empty()
        })
        .collect();
    for chunk in geneval_slots.chunks(chunk_size) {
        let mut reqs = Vec::with_capacity(chunk.len());
        let mut keys = Vec::with_capacity(chunk.len());
        for &(rec_idx, arm) in chunk {
            let outcome = arm_ref(&records[rec_idx], arm);
            let Some(img) = load_arm_rgb(outcome)? else {
                continue;
            };
            let meta = &metas[rec_idx];
            reqs.push(VlmRequest {
                prompt: build_geneval_prompt(&meta.eval_item_raw, &meta.item.geneval_constraints),
                images: vec![VlmImage {
                    id: "output".to_owned(),
                    image: resize_for_vlm(&img, cfg.vlm_max_side)?,
                }],
                videos: Vec::new(),
                max_tokens: DEFAULT_VLM_MAX_TOKENS.max(768),
                temperature: 0.0,
                seed: 0,
            });
            keys.push((rec_idx, arm));
        }
        if reqs.is_empty() {
            continue;
        }
        match backend.complete_batch(&reqs) {
            Ok(resps) => {
                for ((rec_idx, arm), raw) in keys.into_iter().zip(resps) {
                    let constraints = &metas[rec_idx].item.geneval_constraints;
                    match parse_geneval_response(&raw, constraints) {
                        Ok(verdicts) => {
                            arm_mut(&mut records[rec_idx], arm).geneval =
                                Some(evaluate_geneval_results(constraints, &verdicts));
                        }
                        Err(e) => eprintln!(
                            "warning: GenEval parse failed for `{}/{}/{}`: {e}",
                            records[rec_idx].model, records[rec_idx].item_id, arm
                        ),
                    }
                }
            }
            Err(e) => eprintln!("warning: GenEval batch failed: {e}"),
        }
    }

    // 3. Batched DPG-Bench Dependency-Graph VQA (presence + negative/absence nodes)
    let dpg_slots: Vec<(usize, PromptExpanderArm)> = rendered_slots
        .iter()
        .copied()
        .filter(|&(rec_idx, _)| {
            records[rec_idx].track != EvalTrack::VideoGeneration
                && !resolve_dpg_questions(&metas[rec_idx].eval_item_raw).is_empty()
        })
        .collect();
    for chunk in dpg_slots.chunks(chunk_size) {
        let mut reqs = Vec::with_capacity(chunk.len());
        let mut keys: Vec<(usize, PromptExpanderArm, Vec<DpgQuestion>)> =
            Vec::with_capacity(chunk.len());
        for &(rec_idx, arm) in chunk {
            let outcome = arm_ref(&records[rec_idx], arm);
            let Some(img) = load_arm_rgb(outcome)? else {
                continue;
            };
            let meta = &metas[rec_idx];
            let qs = resolve_dpg_questions(&meta.eval_item_raw);
            if qs.is_empty() {
                continue;
            }
            reqs.push(VlmRequest {
                prompt: build_dpg_vqa_prompt(&meta.eval_item_raw, &qs),
                images: vec![VlmImage {
                    id: "output".to_owned(),
                    image: resize_for_vlm(&img, cfg.vlm_max_side)?,
                }],
                videos: Vec::new(),
                max_tokens: DEFAULT_VLM_MAX_TOKENS.max(768),
                temperature: 0.0,
                seed: 0,
            });
            keys.push((rec_idx, arm, qs));
        }
        if reqs.is_empty() {
            continue;
        }
        match backend.complete_batch(&reqs) {
            Ok(resps) => {
                for ((rec_idx, arm, qs), raw) in keys.into_iter().zip(resps) {
                    match parse_dpg_vqa_response(&raw, &qs) {
                        Ok(answers) => {
                            arm_mut(&mut records[rec_idx], arm).dpg =
                                Some(evaluate_dpg_dependency_graph(&qs, &answers));
                        }
                        Err(e) => eprintln!(
                            "warning: DPG-Bench parse failed for `{}/{}/{}`: {e}",
                            records[rec_idx].model, records[rec_idx].item_id, arm
                        ),
                    }
                }
            }
            Err(e) => eprintln!("warning: DPG-Bench batch failed: {e}"),
        }
    }

    // 4. Batched Explicit Absence / Negative-Constraint Checks
    let absence_slots: Vec<(usize, PromptExpanderArm)> = rendered_slots
        .iter()
        .copied()
        .filter(|&(rec_idx, _)| {
            records[rec_idx].track != EvalTrack::VideoGeneration
                && !metas[rec_idx].item.absence_checks.is_empty()
        })
        .collect();
    for chunk in absence_slots.chunks(chunk_size) {
        let mut reqs = Vec::with_capacity(chunk.len());
        let mut keys = Vec::with_capacity(chunk.len());
        for &(rec_idx, arm) in chunk {
            let outcome = arm_ref(&records[rec_idx], arm);
            let Some(img) = load_arm_rgb(outcome)? else {
                continue;
            };
            let meta = &metas[rec_idx];
            reqs.push(VlmRequest {
                prompt: build_absence_prompt(&meta.eval_item_raw, &meta.item.absence_checks),
                images: vec![VlmImage {
                    id: "output".to_owned(),
                    image: resize_for_vlm(&img, cfg.vlm_max_side)?,
                }],
                videos: Vec::new(),
                max_tokens: DEFAULT_VLM_MAX_TOKENS.max(768),
                temperature: 0.0,
                seed: 0,
            });
            keys.push((rec_idx, arm));
        }
        if reqs.is_empty() {
            continue;
        }
        match backend.complete_batch(&reqs) {
            Ok(resps) => {
                for ((rec_idx, arm), raw) in keys.into_iter().zip(resps) {
                    let constraints = &metas[rec_idx].item.absence_checks;
                    match parse_absence_response(&raw, constraints) {
                        Ok(verdicts) => {
                            arm_mut(&mut records[rec_idx], arm).absence =
                                Some(evaluate_absence_results(constraints, &verdicts));
                        }
                        Err(e) => eprintln!(
                            "warning: Absence check parse failed for `{}/{}/{}`: {e}",
                            records[rec_idx].model, records[rec_idx].item_id, arm
                        ),
                    }
                }
            }
            Err(e) => eprintln!("warning: Absence check batch failed: {e}"),
        }
    }

    // 5. Batched OCR Exact-Text + Unsolicited-Gibberish Verification
    let ocr_slots: Vec<(usize, PromptExpanderArm, Vec<String>)> = rendered_slots
        .iter()
        .copied()
        .filter_map(|(rec_idx, arm)| {
            if records[rec_idx].track == EvalTrack::VideoGeneration {
                return None;
            }
            let meta = &metas[rec_idx];
            let allow_extract = matches!(
                meta.item.category.as_str(),
                "typography_text" | "ocr_typography" | "text_edit"
            );
            let targets = effective_expected_text(&meta.eval_item_raw, allow_extract);
            if !targets.is_empty() || meta.item.forbid_unsolicited_text {
                Some((rec_idx, arm, targets))
            } else {
                None
            }
        })
        .collect();
    for chunk in ocr_slots.chunks(chunk_size) {
        let mut reqs = Vec::with_capacity(chunk.len());
        let mut keys: Vec<(usize, PromptExpanderArm, Vec<String>)> =
            Vec::with_capacity(chunk.len());
        for (rec_idx, arm, targets) in chunk {
            let outcome = arm_ref(&records[*rec_idx], *arm);
            let Some(img) = load_arm_rgb(outcome)? else {
                continue;
            };
            reqs.push(VlmRequest {
                prompt: build_ocr_prompt(&metas[*rec_idx].eval_item_raw),
                images: vec![VlmImage {
                    id: "output".to_owned(),
                    image: resize_for_vlm(&img, cfg.vlm_max_side.max(1024))?,
                }],
                videos: Vec::new(),
                max_tokens: DEFAULT_VLM_MAX_TOKENS,
                temperature: 0.0,
                seed: 0,
            });
            keys.push((*rec_idx, *arm, targets.clone()));
        }
        if reqs.is_empty() {
            continue;
        }
        match backend.complete_batch(&reqs) {
            Ok(resps) => {
                for ((rec_idx, arm, targets), raw) in keys.into_iter().zip(resps) {
                    match parse_ocr_response(&raw) {
                        Ok(extracted) => {
                            arm_mut(&mut records[rec_idx], arm).ocr =
                                Some(score_ocr_targets(&targets, &extracted));
                        }
                        Err(e) => eprintln!(
                            "warning: OCR parse failed for `{}/{}/{}`: {e}",
                            records[rec_idx].model, records[rec_idx].item_id, arm
                        ),
                    }
                }
            }
            Err(e) => eprintln!("warning: OCR batch failed: {e}"),
        }
    }

    // 6. Batched Position-Swap De-Biased Blind Pairwise Head-to-Head Matches
    if !cfg.skip_pairwise {
        let mut pair_jobs: Vec<(usize, PromptExpanderArm, PromptExpanderArm)> = Vec::new();
        for (rec_idx, rec) in records.iter().enumerate() {
            let pairs: &[(PromptExpanderArm, PromptExpanderArm)] = if rec.has_official_pe {
                &[
                    (PromptExpanderArm::UniversalQwen4, PromptExpanderArm::OfficialPe),
                    (PromptExpanderArm::UniversalQwen4, PromptExpanderArm::Raw),
                    (PromptExpanderArm::OfficialPe, PromptExpanderArm::Raw),
                ]
            } else {
                &[(PromptExpanderArm::UniversalQwen4, PromptExpanderArm::Raw)]
            };
            for &(a, b) in pairs {
                if arm_ref(rec, a).status.has_media() && arm_ref(rec, b).status.has_media() {
                    pair_jobs.push((rec_idx, a, b));
                }
            }
        }

        let pairs_per_chunk = if cfg.swap_debiasing {
            (chunk_size / 2).max(1)
        } else {
            chunk_size
        };
        for chunk in pair_jobs.chunks(pairs_per_chunk) {
            let anon_dir = tempfile::Builder::new()
                .prefix("cozy_eval_pe_pair_")
                .tempdir()?;
            let mut reqs = Vec::with_capacity(chunk.len() * if cfg.swap_debiasing { 2 } else { 1 });
            let mut active_pairs: Vec<(usize, PromptExpanderArm, PromptExpanderArm)> =
                Vec::with_capacity(chunk.len());

            for (idx_in_chunk, &(rec_idx, arm_a, arm_b)) in chunk.iter().enumerate() {
                let rec = &records[rec_idx];
                let eval_item = &metas[rec_idx].eval_item_raw;
                let ref_img = load_ref_rgb(rec.reference_image.as_deref())?;
                let is_video = rec.track == EvalTrack::VideoGeneration;
                let prompt = build_pairwise_prompt(
                    eval_item,
                    cfg.vlm_preset,
                    ref_img.is_some(),
                    is_video,
                );
                let out_a = arm_ref(rec, arm_a);
                let out_b = arm_ref(rec, arm_b);
                let Some(fwd) = build_pairwise_vlm_request(
                    backend,
                    &prompt,
                    is_video,
                    ref_img.as_ref(),
                    out_a,
                    out_b,
                    anon_dir.path(),
                    &format!("p{idx_in_chunk}_fwd"),
                    cfg,
                )?
                else {
                    continue;
                };
                if cfg.swap_debiasing {
                    let Some(swp) = build_pairwise_vlm_request(
                        backend,
                        &prompt,
                        is_video,
                        ref_img.as_ref(),
                        out_b,
                        out_a,
                        anon_dir.path(),
                        &format!("p{idx_in_chunk}_swp"),
                        cfg,
                    )?
                    else {
                        continue;
                    };
                    reqs.push(fwd);
                    reqs.push(swp);
                } else {
                    reqs.push(fwd);
                }
                active_pairs.push((rec_idx, arm_a, arm_b));
            }
            if reqs.is_empty() {
                continue;
            }
            match backend.complete_batch(&reqs) {
                Ok(resps) => {
                    let stride = if cfg.swap_debiasing { 2 } else { 1 };
                    if resps.len() != active_pairs.len() * stride {
                        eprintln!(
                            "warning: pairwise VLM batch returned {} responses for {} expected",
                            resps.len(),
                            active_pairs.len() * stride
                        );
                        continue;
                    }
                    for (pair_i, (rec_idx, arm_a, arm_b)) in active_pairs.into_iter().enumerate() {
                        let fwd_raw = &resps[pair_i * stride];
                        let fwd_verdict = match parse_pairwise_verdict(fwd_raw) {
                            Ok(v) => v,
                            Err(e) => {
                                eprintln!(
                                    "warning: pairwise forward parse failed for `{}/{}` ({} vs {}): {e}",
                                    records[rec_idx].model, records[rec_idx].item_id, arm_a, arm_b
                                );
                                continue;
                            }
                        };
                        let (swapped_choice, swapped_rationale, outcome) = if cfg.swap_debiasing {
                            let swp_raw = &resps[pair_i * stride + 1];
                            match parse_pairwise_verdict(swp_raw) {
                                Ok(swp) => {
                                    let out = resolve_swapped_outcome(fwd_verdict.winner, swp.winner);
                                    (Some(swp.winner), swp.rationale, out)
                                }
                                Err(e) => {
                                    eprintln!(
                                        "warning: pairwise swapped parse failed for `{}/{}` ({} vs {}): {e}",
                                        records[rec_idx].model, records[rec_idx].item_id, arm_a, arm_b
                                    );
                                    continue;
                                }
                            }
                        } else {
                            let out = resolve_single_outcome(fwd_verdict.winner);
                            (None, String::new(), out)
                        };
                        let rec = &mut records[rec_idx];
                        rec.pairwise_matches.push(ArenaMatchRecord {
                            item_id: rec.item_id.clone(),
                            track: rec.track,
                            model_a: arm_a.as_str().to_owned(),
                            model_b: arm_b.as_str().to_owned(),
                            forward_choice: fwd_verdict.winner,
                            swapped_choice,
                            outcome,
                            forward_rationale: fwd_verdict.rationale,
                            swapped_rationale,
                            strip_path: None,
                        });
                    }
                }
                Err(e) => eprintln!("warning: pairwise VLM batch failed: {e}"),
            }
        }
    }

    Ok(())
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

/// Execute the full end-to-end 3-Arm Prompt-Expander Benchmark across `models` and `items` with
/// optional native Strassen reward/similarity scorers (`PickScore_v1`, `CLIP-T`, `DINOv2-I`) and
/// batched VLM protocol + pairwise scoring.
pub fn run_prompt_expander_benchmark_with_scorers<R, J>(
    models: &[ModelSpec],
    items: &[&PromptExpanderItem],
    corpus_name: &str,
    rewriter: Option<&R>,
    vlm_backend: Option<&J>,
    scorers: &PromptExpanderScorers<'_>,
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
    if !cfg.dry_run && !cfg.score_only {
        ensure_isolated_project(&cfg.project_dir, &cfg.cozy_bin, false)?;
    }

    let mut records = Vec::new();
    let mut eval_metas: Vec<RecordEvalMeta<'_>> = Vec::new();
    let sheets_dir = cfg.out_dir.join("blind_sheets");

    for spec in models {
        let official_pe = official_pe_for_model(&spec.name);
        let has_official_pe = official_pe.is_some();

        for &item in items {
            let probe_eval = item.to_eval_item(None);
            if !spec.supports_item(&probe_eval) {
                continue;
            }
            // Keep legacy `sdxl_dialect` items targeted at SDXL checkpoints when running mixed
            // sweeps, while running Large-N `aesthetic_sdxl_dialect` items across all image models.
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
            let model_tags = match spec.name.as_str() {
                "sdxl" => Vec::new(),
                "sdxl-pony" => vec!["dialect-pony".to_owned()],
                "sdxl-pony-real" => vec!["dialect-pony".to_owned(), "photoreal".to_owned()],
                "sdxl-illustrious" => vec!["dialect-illustrious".to_owned()],
                "sdxl-illustrious-real" => {
                    vec!["dialect-illustrious".to_owned(), "photoreal".to_owned()]
                }
                "sdxl-noobai" => vec!["dialect-noobai".to_owned()],
                _ => item.dialect_tags.clone(),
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
            // Qwen4 rewrites on resume or in `--score-only` mode.
            let arm3_out_dir = cfg
                .results_dir
                .join(&spec.name)
                .join(PromptExpanderArm::UniversalQwen4.as_str())
                .join(item.track.as_str());
            let arm3_media = arm3_out_dir.join(format!("{}.{}", item.id, spec.output_extension()));
            let arm3_meta = arm3_out_dir.join(format!("{}.meta.json", item.id));
            let arm3_existing = !cfg.dry_run
                && (!cfg.overwrite || cfg.score_only)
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
                if cfg.score_only {
                    reset_cached_scores_for_rescore(&mut cached);
                }
                cached
            } else if cfg.score_only {
                execute_render_arm(
                    spec,
                    item,
                    PromptExpanderArm::UniversalQwen4,
                    &item.draft_prompt,
                    None,
                    None,
                    Some(format!("rewrite.rs:{}", profile.id)),
                    None,
                    None,
                    seed,
                    cfg,
                )?
            } else if cfg.dry_run {
                let dry_label = format!("rewrite.rs:{}", profile.id);
                execute_render_arm(
                    spec,
                    item,
                    PromptExpanderArm::UniversalQwen4,
                    &format!("[DRY-RUN REWRITE via {}] {}", profile.id, item.draft_prompt),
                    None,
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
                            out.negative_prompt.as_deref(),
                            Some(out.rewritten_prompt.clone()),
                            Some(format!("rewrite.rs:{}", out.profile_id)),
                            Some(out.latency_ms),
                            Some(contracts),
                            seed,
                            cfg,
                        )?
                    }
                    Err(e) => empty_arm_outcome(
                        PromptExpanderArm::UniversalQwen4,
                        ArmRunStatus::RewriteFailed,
                        String::new(),
                        None,
                        None,
                        Some(format!("rewrite.rs:{}", profile.id)),
                        None,
                        None,
                        e.to_string(),
                    ),
                }
            } else {
                return Err(EvalError::Config(
                    "Arm 3 requires a rewriter backend (--machine / --rewriter-machine, --rewriter-url, or --calcifer-url)".into(),
                ));
            };

            // --- Local Native Strassen Scoring (Signal, SSIM/Copy-Paste, PickScore, CLIP-T, DINOv2-I) ---
            if !cfg.dry_run {
                score_arm_local(item, &eval_item_raw, ref_rgb.as_ref(), &mut arm1, scorers, cfg)?;
                if has_official_pe {
                    score_arm_local(
                        item,
                        &eval_item_raw,
                        ref_rgb.as_ref(),
                        &mut arm2,
                        scorers,
                        cfg,
                    )?;
                }
                score_arm_local(item, &eval_item_raw, ref_rgb.as_ref(), &mut arm3, scorers, cfg)?;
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

            let intent_plain = eval_item_raw.prompt_plain.clone();
            records.push(ItemComparisonRecord {
                model: spec.name.clone(),
                target: spec.target.clone(),
                item_id: item.id.clone(),
                track: item.track,
                category: item.category.clone(),
                seed,
                raw_draft: item.draft_prompt.clone(),
                intent_plain,
                reference_image: ref_path_resolved.map(|p| p.to_string_lossy().into_owned()),
                has_official_pe,
                arm1_raw: arm1,
                arm2_official_pe: arm2,
                arm3_universal_qwen4: arm3,
                blind_mapping,
                blind_strip_path,
                pairwise_matches: Vec::new(),
            });
            eval_metas.push(RecordEvalMeta {
                item,
                eval_item_raw,
            });
        }
    }

    // --- Batched VLM Protocol & Blind Pairwise Scoring (judged against ORIGINAL raw intent!) ---
    if !cfg.dry_run
        && let Some(vb) = vlm_backend
    {
        run_batched_vlm_scoring(vb, &mut records, &eval_metas, cfg)?;
    }

    let rewriter_label = if cfg.score_only {
        "score-only"
    } else {
        rewriter.map_or("dry-run", |r| r.name())
    };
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
    run_prompt_expander_benchmark_with_scorers(
        models,
        items,
        corpus_name,
        rewriter,
        vlm_backend,
        &PromptExpanderScorers::default(),
        cfg,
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

fn fmt_opt3(v: Option<f64>) -> String {
    v.map_or_else(|| "—".to_owned(), |x| format!("{x:.3}"))
}

fn fmt_pct(v: Option<f64>) -> String {
    v.map_or_else(|| "—".to_owned(), |x| format!("{:.1}%", x * 100.0))
}

fn fmt_ms(v: Option<f64>) -> String {
    v.map_or_else(|| "—".to_owned(), |x| format!("{x:.0} ms"))
}

fn fmt_elo_ci(r: &ArenaModelRating) -> String {
    match (r.elo_ci_low, r.elo_ci_high) {
        (Some(lo), Some(hi)) => format!("**{:.1}** [{lo:.1}, {hi:.1}]", r.elo),
        _ => format!("**{:.1}**", r.elo),
    }
}

fn fmt_elo_ci_plain(r: &ArenaModelRating) -> String {
    match (r.elo_ci_low, r.elo_ci_high) {
        (Some(lo), Some(hi)) => format!("{:.1} [{lo:.1}, {hi:.1}]", r.elo),
        _ => format!("{:.1}", r.elo),
    }
}

fn fmt_pairwise_cell(st: &PairwiseStats) -> String {
    if st.total == 0 {
        return "—".to_owned();
    }
    let ci = match (st.win_rate_ci_low, st.win_rate_ci_high) {
        (Some(lo), Some(hi)) => format!(" [{:.0}–{:.0}%]", lo * 100.0, hi * 100.0),
        _ => String::new(),
    };
    let p = st
        .p_value
        .map(|pv| {
            if pv < 0.001 {
                ", p<0.001".to_owned()
            } else {
                format!(", p={pv:.3}")
            }
        })
        .unwrap_or_default();
    format!("{:.1}%{ci} ({}/{}{p})", st.win_rate * 100.0, st.wins, st.total)
}

fn md_cell(s: &str) -> String {
    s.replace('|', "\\|")
        .replace(['\r', '\n'], " ")
        .trim()
        .to_owned()
}

/// Render a deterministic Markdown scorecard summarizing all 3 arms, 4 metric families,
/// per-track (`t2i`, `edit`, `ref`) breakdowns, win-rate matrix with 95% bootstrap CIs and exact
/// binomial p-values, and `Arm 3 > Arm 2 > Arm 1` ordering verdicts.
pub fn render_prompt_expander_markdown(report: &PromptExpanderReport) -> String {
    let mut lines = vec![
        "# Prompt-Expander 3-Arm Benchmark Scorecard (`#4457`)".to_owned(),
        String::new(),
    ];

    if let Some(ref warn) = report.self_judge_warning {
        lines.push(format!("> [!WARNING]\n> {warn}"));
        lines.push(String::new());
    }

    lines.extend([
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
        "## Overall Arm Summary (All 4 Metric Families)".to_owned(),
        String::new(),
        "| Arm | Rendered | VLM O (SC / PQ) | GenEval | DPG | Absence | OCR Exact / Word | Unsol Text | PickScore | CLIP-T | DINOv2-I | GEdit G_O (SSIM) | Mentions / Quotes / JSON | Latency | Copy-Paste |".to_owned(),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned(),
    ]);

    for arm in PromptExpanderArm::all() {
        if let Some(st) = report.overall_arm_stats.get(arm.as_str()) {
            let vlm_str = format!(
                "**{}** ({} / {})",
                fmt_opt2(st.mean_vlm_overall),
                fmt_opt2(st.mean_vlm_sc),
                fmt_opt2(st.mean_vlm_pq)
            );
            let ocr_str = format!(
                "{} / {}",
                fmt_pct(st.mean_ocr_exact),
                fmt_pct(st.mean_ocr_word_acc)
            );
            let gedit_str = format!(
                "{} ({})",
                fmt_opt2(st.gedit_g_o),
                fmt_opt3(st.mean_edit_ssim)
            );
            let contracts_str = format!(
                "{} / {} / {}",
                fmt_pct(st.mention_preservation_rate),
                fmt_pct(st.quote_preservation_rate),
                fmt_pct(st.json_schema_valid_rate)
            );
            lines.push(format!(
                "| **{}** | {}/{} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                arm.short_label(),
                st.items_rendered,
                st.items_total,
                vlm_str,
                fmt_pct(st.mean_geneval_strict),
                fmt_pct(st.mean_dpg_score),
                fmt_pct(st.mean_absence_pass),
                ocr_str,
                fmt_pct(st.unsolicited_text_rate),
                fmt_opt2(st.mean_pick_score),
                fmt_opt3(st.mean_clip_t),
                fmt_opt3(st.mean_dinov2_i),
                gedit_str,
                contracts_str,
                fmt_ms(st.mean_rewrite_latency_ms),
                st.copy_paste_count,
            ));
        }
    }

    if !report.overall_elo_ratings.is_empty() {
        lines.push(String::new());
        lines.push("## Overall Pairwise Win-Rate Matrix & Bradley-Terry Elo (95% Bootstrap CI)".to_owned());
        lines.push(String::new());
        lines.push("| Rank | Arm | Elo [95% CI] | W | L | T | Bias-T | Win Rate |".to_owned());
        lines.push("|---:|---|---:|---:|---:|---:|---:|---:|".to_owned());
        for r in &report.overall_elo_ratings {
            lines.push(format!(
                "| {} | `{}` | {} | {} | {} | {} | {} | {:.1}% |",
                r.rank,
                r.model,
                fmt_elo_ci(r),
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
                        cells.push(fmt_pairwise_cell(st));
                    } else {
                        cells.push("—".to_owned());
                    }
                }
                lines.push(format!("| {} |", cells.join(" | ")));
            }
        }
    }

    if !report.by_track.is_empty() {
        lines.push(String::new());
        lines.push("## Per-Track Breakdown (`t2i`, `edit`, `ref`)".to_owned());
        for (track_key, ts) in &report.by_track {
            lines.push(String::new());
            lines.push(format!("### Track `{track_key}` ({} records)", ts.items_total));
            lines.push(String::new());
            lines.push("| Arm | Rendered | VLM O | GenEval | DPG | Absence | OCR Exact | PickScore | CLIP-T | DINOv2-I | GEdit G_SC / G_PQ / G_O | Edit SSIM | Mentions OK | Elo [95% CI] |".to_owned());
            lines.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned());
            for arm in PromptExpanderArm::all() {
                if let Some(st) = ts.arm_stats.get(arm.as_str()) {
                    let elo_str = ts
                        .elo_ratings
                        .iter()
                        .find(|r| r.model == arm.as_str())
                        .map(fmt_elo_ci)
                        .unwrap_or_else(|| "—".to_owned());
                    let gedit = format!(
                        "{} / {} / {}",
                        fmt_opt2(st.gedit_g_sc),
                        fmt_opt2(st.gedit_g_pq),
                        fmt_opt2(st.gedit_g_o)
                    );
                    lines.push(format!(
                        "| **{}** | {}/{} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                        arm.short_label(),
                        st.items_rendered,
                        st.items_total,
                        fmt_opt2(st.mean_vlm_overall),
                        fmt_pct(st.mean_geneval_strict),
                        fmt_pct(st.mean_dpg_score),
                        fmt_pct(st.mean_absence_pass),
                        fmt_pct(st.mean_ocr_exact),
                        fmt_opt2(st.mean_pick_score),
                        fmt_opt3(st.mean_clip_t),
                        fmt_opt3(st.mean_dinov2_i),
                        gedit,
                        fmt_opt3(st.mean_edit_ssim),
                        fmt_pct(st.mention_preservation_rate),
                        elo_str,
                    ));
                }
            }
        }
    }

    lines.push(String::new());
    lines.push("## Per-Model 3-Arm Scorecard".to_owned());
    lines.push(String::new());
    lines.push("| Model | Mode | Arm 1 O | Arm 2 O | Arm 3 O | A3 GenEval | A3 DPG | A3 Absence | A3 OCR | A3 PickScore | A3 DINOv2-I | A3 GEdit G_O | 3v2 WR | 3v1 WR | 2v1 WR | Arm 3 Latency | Verdict |".to_owned());
    lines.push("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|".to_owned());
    for m in &report.models {
        let s1 = m.arm_stats.get(PromptExpanderArm::Raw.as_str());
        let s2 = m.arm_stats.get(PromptExpanderArm::OfficialPe.as_str());
        let s3 = m.arm_stats.get(PromptExpanderArm::UniversalQwen4.as_str());
        let mode = if m.has_official_pe { "3-arm" } else { "2-arm" };
        lines.push(format!(
            "| `{}` | {} | {} | {} | **{}** | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | **{}** |",
            md_cell(&m.model),
            mode,
            fmt_opt2(s1.and_then(|s| s.mean_vlm_overall)),
            fmt_opt2(s2.and_then(|s| s.mean_vlm_overall)),
            fmt_opt2(s3.and_then(|s| s.mean_vlm_overall)),
            fmt_pct(s3.and_then(|s| s.mean_geneval_strict)),
            fmt_pct(s3.and_then(|s| s.mean_dpg_score)),
            fmt_pct(s3.and_then(|s| s.mean_absence_pass)),
            fmt_pct(s3.and_then(|s| s.mean_ocr_exact)),
            fmt_opt2(s3.and_then(|s| s.mean_pick_score)),
            fmt_opt3(s3.and_then(|s| s.mean_dinov2_i)),
            fmt_opt2(s3.and_then(|s| s.gedit_g_o)),
            fmt_pct(m.win_rate_3_vs_2),
            fmt_pct(m.win_rate_3_vs_1),
            fmt_pct(m.win_rate_2_vs_1),
            fmt_ms(s3.and_then(|s| s.mean_rewrite_latency_ms)),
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
    if let Some(ref ge) = arm.geneval {
        let cls = if ge.strict_pass { "pill-ok" } else { "pill-bad" };
        h.push_str(&format!(
            "<span class=\"pill {cls}\">GenEval {} ({:.0}%)</span>",
            if ge.strict_pass { "PASS" } else { "FAIL" },
            ge.constraint_pass_rate * 100.0
        ));
    }
    if let Some(ref dpg) = arm.dpg {
        h.push_str(&format!(
            "<span class=\"pill pill-score\">DPG {:.0}% ({}/{})</span>",
            dpg.item_score * 100.0,
            dpg.nodes_passed,
            dpg.nodes_total
        ));
    }
    if let Some(ref abs) = arm.absence {
        let cls = if abs.strict_pass { "pill-ok" } else { "pill-bad" };
        h.push_str(&format!(
            "<span class=\"pill {cls}\">Absence {}/{}</span>",
            abs.checks_passed, abs.checks_total
        ));
    }
    if let Some(ref ocr) = arm.ocr {
        if !ocr.expected_targets.is_empty() {
            h.push_str(&format!(
                "<span class=\"pill pill-ocr\">OCR {:.0}% (Lev {:.2})</span>",
                ocr.exact_match_accuracy * 100.0,
                ocr.normalized_levenshtein
            ));
        }
        if ocr.unsolicited_word_count > 0 {
            h.push_str(&format!(
                "<span class=\"pill pill-bad\">+{} unsol words</span>",
                ocr.unsolicited_word_count
            ));
        }
    }
    if let Some(ps) = arm.pick_score {
        h.push_str(&format!("<span class=\"pill pill-score\">Pick {ps:.2}</span>"));
    }
    if let Some(ct) = arm.clip_t_sim {
        h.push_str(&format!("<span class=\"pill pill-score\">CLIP-T {ct:.3}</span>"));
    }
    if let Some(di) = arm.dinov2_i {
        h.push_str(&format!("<span class=\"pill pill-score\">DINOv2 {di:.3}</span>"));
    }
    if let Some(ref cp) = arm.copy_paste {
        h.push_str(&format!(
            "<span class=\"pill pill-muted\">SSIM {:.3}</span>",
            cp.ssim_luma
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
        if let Some(ok) = c.json_schema_valid {
            let cls = if ok { "pill-ok" } else { "pill-bad" };
            h.push_str(&format!(
                "<span class=\"pill {cls}\">JSON: {}</span>",
                if ok { "OK" } else { "INVALID" }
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
        if let Some(ref neg) = arm.negative_prompt_sent
            && !neg.is_empty()
        {
            h.push_str(&format!(
                "<div class=\"prompt-label\" style=\"margin-top:6px\">Negative Prompt</div><pre>{}</pre>",
                escape_html(neg)
            ));
        }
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
/// (zero external assets/CDNs, built-in model/track/category filters + Blind A/B/C toggle).
pub fn render_prompt_expander_html(report: &PromptExpanderReport, html_dir: &Path) -> String {
    let mut models_list = Vec::new();
    let mut tracks_set = BTreeSet::new();
    let mut cats_set = BTreeSet::new();
    for m in &report.models {
        models_list.push(m.model.clone());
    }
    for r in &report.records {
        tracks_set.insert(r.track.as_str().to_owned());
        cats_set.insert(r.category.clone());
    }

    let mut html = String::with_capacity(48 * 1024);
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
.warn-banner { background: rgba(241,196,15,.14); border: 1px solid rgba(241,196,15,.5); color: #f8e38c; border-radius: 10px; padding: 12px 16px; margin-bottom: 18px; font-size: 13px; }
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
    if let Some(ref warn) = report.self_judge_warning {
        html.push_str(&format!(
            "<div class=\"warn-banner\">{}</div>\n",
            escape_html(warn)
        ));
    }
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
    html.push_str("<div class=\"panel reveal-only\"><h2>Overall 3-Arm Summary (All 4 Metric Families)</h2><table><thead><tr>");
    html.push_str("<th>Arm</th><th>Rendered</th><th>VLM O (SC/PQ)</th><th>GenEval</th><th>DPG</th><th>Absence</th><th>OCR Exact/Word</th><th>Unsol Text</th><th>PickScore</th><th>CLIP-T</th><th>DINOv2-I</th><th>GEdit G_O (SSIM)</th><th>Mentions/Quotes/JSON</th><th>Latency</th><th>Copy-Paste</th>");
    html.push_str("</tr></thead><tbody>");
    for arm in PromptExpanderArm::all() {
        if let Some(st) = report.overall_arm_stats.get(arm.as_str()) {
            let vlm_s = format!(
                "{} ({}/{})",
                fmt_opt2(st.mean_vlm_overall),
                fmt_opt2(st.mean_vlm_sc),
                fmt_opt2(st.mean_vlm_pq)
            );
            let ocr_s = format!(
                "{} / {}",
                fmt_pct(st.mean_ocr_exact),
                fmt_pct(st.mean_ocr_word_acc)
            );
            let gedit_s = format!(
                "{} ({})",
                fmt_opt2(st.gedit_g_o),
                fmt_opt3(st.mean_edit_ssim)
            );
            let contracts_s = format!(
                "{} / {} / {}",
                fmt_pct(st.mention_preservation_rate),
                fmt_pct(st.quote_preservation_rate),
                fmt_pct(st.json_schema_valid_rate)
            );
            html.push_str(&format!(
                "<tr><td><strong>{}</strong></td><td>{}/{}</td><td><strong>{}</strong></td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
                escape_html(arm.short_label()),
                st.items_rendered,
                st.items_total,
                escape_html(&vlm_s),
                escape_html(&fmt_pct(st.mean_geneval_strict)),
                escape_html(&fmt_pct(st.mean_dpg_score)),
                escape_html(&fmt_pct(st.mean_absence_pass)),
                escape_html(&ocr_s),
                escape_html(&fmt_pct(st.unsolicited_text_rate)),
                escape_html(&fmt_opt2(st.mean_pick_score)),
                escape_html(&fmt_opt3(st.mean_clip_t)),
                escape_html(&fmt_opt3(st.mean_dinov2_i)),
                escape_html(&gedit_s),
                escape_html(&contracts_s),
                escape_html(&fmt_ms(st.mean_rewrite_latency_ms)),
                st.copy_paste_count,
            ));
        }
    }
    html.push_str("</tbody></table></div>\n");

    // Per-track breakdown panel
    if !report.by_track.is_empty() {
        html.push_str("<div class=\"panel reveal-only\"><h2>Per-Track Breakdown (t2i / edit / ref)</h2>");
        for (track_key, ts) in &report.by_track {
            html.push_str(&format!(
                "<h3>Track <code>{}</code> ({} records)</h3><table><thead><tr>",
                escape_html(track_key),
                ts.items_total
            ));
            html.push_str("<th>Arm</th><th>Rendered</th><th>VLM O</th><th>GenEval</th><th>DPG</th><th>Absence</th><th>OCR Exact</th><th>PickScore</th><th>CLIP-T</th><th>DINOv2-I</th><th>GEdit G_O</th><th>Edit SSIM</th><th>Mentions OK</th><th>Elo [95% CI]</th>");
            html.push_str("</tr></thead><tbody>");
            for arm in PromptExpanderArm::all() {
                if let Some(st) = ts.arm_stats.get(arm.as_str()) {
                    let elo_s = ts
                        .elo_ratings
                        .iter()
                        .find(|r| r.model == arm.as_str())
                        .map(fmt_elo_ci_plain)
                        .unwrap_or_else(|| "—".to_owned());
                    html.push_str(&format!(
                        "<tr><td><strong>{}</strong></td><td>{}/{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
                        escape_html(arm.short_label()),
                        st.items_rendered,
                        st.items_total,
                        escape_html(&fmt_opt2(st.mean_vlm_overall)),
                        escape_html(&fmt_pct(st.mean_geneval_strict)),
                        escape_html(&fmt_pct(st.mean_dpg_score)),
                        escape_html(&fmt_pct(st.mean_absence_pass)),
                        escape_html(&fmt_pct(st.mean_ocr_exact)),
                        escape_html(&fmt_opt2(st.mean_pick_score)),
                        escape_html(&fmt_opt3(st.mean_clip_t)),
                        escape_html(&fmt_opt3(st.mean_dinov2_i)),
                        escape_html(&fmt_opt2(st.gedit_g_o)),
                        escape_html(&fmt_opt3(st.mean_edit_ssim)),
                        escape_html(&fmt_pct(st.mention_preservation_rate)),
                        escape_html(&elo_s),
                    ));
                }
            }
            html.push_str("</tbody></table>");
        }
        html.push_str("</div>\n");
    }

    // Per-model table
    html.push_str("<div class=\"panel reveal-only\"><h2>Per-Model Leaderboard &amp; Win-Rate Matrix</h2><table><thead><tr>");
    html.push_str("<th>Model</th><th>Mode</th><th>Official PE</th><th>Arm 1 O</th><th>Arm 2 O</th><th>Arm 3 O</th><th>A3 GenEval</th><th>A3 DPG</th><th>A3 Absence</th><th>A3 OCR</th><th>A3 PickScore</th><th>A3 DINOv2</th><th>3v2 WR</th><th>3v1 WR</th><th>2v1 WR</th><th>Latency</th><th>Verdict</th>");
    html.push_str("</tr></thead><tbody>");
    for m in &report.models {
        let s1 = m.arm_stats.get(PromptExpanderArm::Raw.as_str());
        let s2 = m.arm_stats.get(PromptExpanderArm::OfficialPe.as_str());
        let s3 = m.arm_stats.get(PromptExpanderArm::UniversalQwen4.as_str());
        html.push_str(&format!(
            "<tr><td><strong>{}</strong></td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td><strong>{}</strong></td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td><span class=\"badge {}\">{}</span></td></tr>",
            escape_html(&m.model),
            if m.has_official_pe { "3-arm" } else { "2-arm" },
            escape_html(m.official_pe_label.as_deref().unwrap_or("—")),
            escape_html(&fmt_opt2(s1.and_then(|s| s.mean_vlm_overall))),
            escape_html(&fmt_opt2(s2.and_then(|s| s.mean_vlm_overall))),
            escape_html(&fmt_opt2(s3.and_then(|s| s.mean_vlm_overall))),
            escape_html(&fmt_pct(s3.and_then(|s| s.mean_geneval_strict))),
            escape_html(&fmt_pct(s3.and_then(|s| s.mean_dpg_score))),
            escape_html(&fmt_pct(s3.and_then(|s| s.mean_absence_pass))),
            escape_html(&fmt_pct(s3.and_then(|s| s.mean_ocr_exact))),
            escape_html(&fmt_opt2(s3.and_then(|s| s.mean_pick_score))),
            escape_html(&fmt_opt3(s3.and_then(|s| s.mean_dinov2_i))),
            escape_html(&fmt_pct(m.win_rate_3_vs_2)),
            escape_html(&fmt_pct(m.win_rate_3_vs_1)),
            escape_html(&fmt_pct(m.win_rate_2_vs_1)),
            escape_html(&fmt_ms(s3.and_then(|s| s.mean_rewrite_latency_ms))),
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
    html.push_str("<label>Track: <select id=\"filter-track\"><option value=\"\">All Tracks</option>");
    for t in &tracks_set {
        html.push_str(&format!(
            "<option value=\"{0}\">{0}</option>",
            escape_html(t)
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
            "<div class=\"item-card\" data-model=\"{}\" data-track=\"{}\" data-category=\"{}\">",
            escape_html(&rec.model),
            escape_html(rec.track.as_str()),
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
  const selTrack = document.getElementById('filter-track');
  const selCat = document.getElementById('filter-cat');
  const btnBlind = document.getElementById('toggle-blind');
  const cards = Array.from(document.querySelectorAll('.item-card'));
  function applyFilters() {
    const m = selModel.value;
    const t = selTrack.value;
    const c = selCat.value;
    for (const card of cards) {
      const okM = !m || card.dataset.model === m;
      const okT = !t || card.dataset.track === t;
      const okC = !c || card.dataset.category === c;
      card.style.display = (okM && okT && okC) ? '' : 'none';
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
  selTrack.addEventListener('change', applyFilters);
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
    use crate::pe_corpus::{
        apply_item_shard, large_n_prompt_expander_corpus, parse_shard_spec, resolve_corpus_preset,
    };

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
                negative_prompt: None,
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
    fn large_n_corpus_validates_144_items_across_all_three_first_class_tracks() {
        let corpus = large_n_prompt_expander_corpus();
        corpus.validate().expect("large-n corpus must validate");
        assert_eq!(corpus.items.len(), 144);
        assert_eq!(resolve_corpus_preset("large-n").unwrap().items.len(), 144);
        assert_eq!(resolve_corpus_preset("default").unwrap().items.len(), 21);

        let t2i: Vec<_> = corpus
            .items
            .iter()
            .filter(|i| i.track == EvalTrack::TextToImage)
            .collect();
        let edit: Vec<_> = corpus
            .items
            .iter()
            .filter(|i| i.track == EvalTrack::ImageEdit)
            .collect();
        let refs: Vec<_> = corpus
            .items
            .iter()
            .filter(|i| i.track == EvalTrack::ReferenceIdentity)
            .collect();
        assert_eq!(t2i.len(), 112);
        assert_eq!(edit.len(), 16);
        assert_eq!(refs.len(), 16);

        // Verify all 6 GenEval constraint categories are represented
        let ge_cats: BTreeSet<&str> = t2i
            .iter()
            .flat_map(|i| i.geneval_constraints.iter().map(|c| c.category_name()))
            .collect();
        for cat in [
            "single_object",
            "two_object",
            "counting",
            "colors",
            "position",
            "color_attr",
        ] {
            assert!(ge_cats.contains(cat), "missing GenEval category `{cat}`");
        }

        // Verify explicit absence / negative-constraint items exist across T2I, Edit, and Ref
        assert!(t2i.iter().filter(|i| !i.absence_checks.is_empty()).count() >= 12);
        assert!(
            t2i.iter()
                .flat_map(|i| i.dpg_questions.iter())
                .any(|q| q.expected.as_deref() == Some("no"))
        );
        assert!(t2i.iter().filter(|i| i.forbid_unsolicited_text).count() >= 12);
        assert!(t2i.iter().filter(|i| !i.expected_text.is_empty()).count() == 24);

        // Verify all Track 2 edit items carry `<edit:ref1>` and Track 3 ref items carry `<ref1>`
        for it in &edit {
            assert!(
                it.draft_prompt.contains("<edit:ref1>"),
                "edit item {} missing <edit:ref1>",
                it.id
            );
            assert!(it.reference_path().is_some());
        }
        for it in &refs {
            assert!(
                it.draft_prompt.contains("<ref1>"),
                "ref item {} missing <ref1>",
                it.id
            );
            assert!(it.reference_path().is_some());
            assert!(!it.dpg_questions.is_empty());
        }

        // Verify deterministic contiguous sharding covers all 144 items with zero overlap
        let all_refs: Vec<&PromptExpanderItem> = corpus.items.iter().collect();
        let mut combined = Vec::new();
        for shard_idx in 1..=4 {
            let (s, t) = parse_shard_spec(&format!("{shard_idx}/4")).unwrap();
            let slice = apply_item_shard(&all_refs, s, t);
            assert_eq!(slice.len(), 36);
            combined.extend(slice.into_iter().map(|i| i.id.clone()));
        }
        assert_eq!(combined.len(), 144);
        let uniq: BTreeSet<_> = combined.into_iter().collect();
        assert_eq!(uniq.len(), 144);
    }

    #[test]
    fn rewrite_profile_4561_json_repair_negative_split_and_pony_prefix_work() {
        // 1. Fibo-2 JSON EOF-brace repair
        let fibo_profile = resolve_rewrite_profile("fibo-2", "fibo-2/generate", None, &[], false);
        assert!(fibo_profile.json_output);
        let repaired = clean_rewritten_prompt_for_profile(
            r#"{"short_description":"red mug on table","objects":[{"description":"mug"}]"#,
            &fibo_profile,
        );
        assert!(serde_json::from_str::<Value>(&repaired).is_ok());

        // 2. Pony V6 split POSITIVE / NEGATIVE + positive-prefix contract check
        let pony_profile = resolve_rewrite_profile(
            "sdxl-pony",
            "sdxl/generate",
            Some("purplesmartai/pony-diffusion-v6-xl@0.1.0"),
            &["dialect-pony".to_owned()],
            false,
        );
        let (pos, neg) = parse_split_rewrite_output(
            "POSITIVE:\nscore_9, score_8_up, score_7_up, source_anime, 1girl, cyber samurai\n\nNEGATIVE:\nscore_6, score_5, score_4, worst quality, blurry",
            &pony_profile,
            true,
        );
        assert!(pos.starts_with("score_9, score_8_up, score_7_up"));
        assert!(neg.as_deref().is_some_and(|n| n.contains("score_6")));

        // Positive leaking score_6_up must fail Pony dialect compliance!
        let bad_pony = check_prompt_contracts(
            "cyber samurai",
            "score_9, score_8_up, score_7_up, score_6_up, 1girl",
            "dialect-pony",
            false,
        );
        assert_eq!(bad_pony.dialect_compliant, Some(false));

        // 3. Self-judge detector flags Qwen4 judging Qwen4, stays silent for Gemma/Qwen3.6/Gemini
        assert!(detect_self_judge_warning("cozy-run:qwen4/ask", "cozy-run:qwen4/ask@h100").is_some());
        assert!(detect_self_judge_warning("calcifer-rewrite:http://127.0.0.1:8881", "cozy-run:qwen4/ask@h100").is_some());
        assert!(detect_self_judge_warning("cozy-run:qwen4/ask", "openai-http:google/gemma-4-31b-it").is_none());
        assert!(detect_self_judge_warning("cozy-run:qwen4/ask", "cozy-run:qwen3.6/ask@h100").is_none());

        // 4. `pe-large-n` model preset contains flagship DiTs + Pony V6 & Illustrious (NEVER vanilla sdxl)
        let catalog = prompt_expander_model_catalog();
        let large_n_models = resolve_prompt_expander_models("pe-large-n", &catalog).unwrap();
        let names: Vec<&str> = large_n_models.iter().map(|m| m.name.as_str()).collect();
        for expected in [
            "fibo-2",
            "ideogram-4-6",
            "qwen-image-2",
            "minimax-h3-image",
            "flux-2",
            "sdxl-pony",
            "sdxl-illustrious",
        ] {
            assert!(names.contains(&expected), "pe-large-n missing {expected}");
        }
        assert!(
            !names.contains(&"sdxl"),
            "pe-large-n must NEVER include vanilla SDXL 1.0"
        );
    }

    #[test]
    fn official_pe_mapping_and_payload_flags_are_exact() {
        assert_eq!(
            official_pe_for_model("ideogram-4-6").unwrap().flag_name,
            "magic_prompt"
        );
        for m in [
            "qwen-image-2",
            "minimax-h3-image",
            "fibo-2",
            "hunyuan-image-3",
        ] {
            let pe = official_pe_for_model(m).expect("expected official PE");
            assert_eq!(pe.flag_name, "prompt_upsampling", "wrong PE flag for {m}");
        }
        for m in [
            "flux-2",
            "flux-2-klein-4b",
            "flux-2-klein-9b",
            "flux-3-klein",
            "p-h3-image",
            "minimax-h3",
            "sdxl",
            "sdxl-pony",
            "moss-image",
            "anima",
            "ltx-2.5",
        ] {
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
        let p3 = build_arm_request_payload_with_negative(
            fibo,
            item,
            PromptExpanderArm::UniversalQwen4,
            "Expanded concrete Fibo prompt",
            Some("watermark, blurry text"),
            Path::new("."),
            4201,
            None,
        )
        .unwrap();
        assert_eq!(p1["prompt_upsampling"], json!(false));
        assert_eq!(p2["prompt_upsampling"], json!(true));
        assert_eq!(p3["prompt_upsampling"], json!(false));
        assert_eq!(p3["negative_prompt"], json!("watermark, blurry text"));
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
                   event: done\ndata: {\"text\":\"<think>ok</think>hello world\",\"negative_prompt\":\"blurry, watermark\",\"profile\":\"qwen-image-2\"}\n\n";
        let (txt, prof) = parse_calcifer_rewrite_sse(sse).unwrap();
        assert_eq!(txt, "hello world");
        assert_eq!(prof.as_deref(), Some("qwen-image-2"));
        let (txt2, neg2, prof2) = parse_calcifer_rewrite_sse_full(sse).unwrap();
        assert_eq!(txt2, "hello world");
        assert_eq!(neg2.as_deref(), Some("blurry, watermark"));
        assert_eq!(prof2.as_deref(), Some("qwen-image-2"));
    }

    #[test]
    fn ordering_verdict_and_html_markdown_render_deterministically() {
        let make_arm = |arm: PromptExpanderArm, sc: f64, pq: f64, lat: Option<u64>| ArmOutcome {
            arm,
            status: ArmRunStatus::Ok,
            prompt_sent: format!("prompt for {arm}"),
            negative_prompt_sent: None,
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
            vlm_components: BTreeMap::new(),
            ocr: None,
            geneval: None,
            dpg: None,
            absence: None,
            pick_score: Some(21.5),
            clip_t_sim: Some(0.32),
            dinov2_i: None,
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
        assert!(report.self_judge_warning.is_some());
        assert!(report.by_track.contains_key("t2i"));
        assert!(report.overall_elo_ratings[0].elo_ci_low.is_some());

        let md = render_prompt_expander_markdown(&report);
        assert!(md.contains("CONFIRMED"));
        assert!(md.contains("qwen-image-2"));
        assert!(md.contains("Per-Track Breakdown"));
        assert!(md.contains("SELF-JUDGE WARNING"));

        let html = render_prompt_expander_html(&report, Path::new("."));
        assert!(html.contains("Enter Blind A/B/C Mode"));
        assert!(html.contains("expanded &lt;ref1&gt; for arm3_universal_qwen4"));
        assert!(html.contains("380 ms"));
        assert!(html.contains("Per-Track Breakdown"));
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
            negative_prompt_sent: None,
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
            vlm_components: BTreeMap::new(),
            ocr: None,
            geneval: None,
            dpg: None,
            absence: None,
            pick_score: None,
            clip_t_sim: None,
            dinov2_i: None,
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
