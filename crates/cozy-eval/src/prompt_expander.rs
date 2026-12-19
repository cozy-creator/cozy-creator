//! End-to-end **3-Arm Prompt-Expander Benchmark** (`#4457`, `#4611`).
//!
//! Empirically evaluates and compares three prompt-handling arms on the exact same model, seed,
//! and curated short-draft corpus:
//! - **Arm 1 (`arm1_raw`):** Raw short/draft user prompt sent directly to the target image/video
//!   model with Calcifer automatic prompt enhancement explicitly disabled (`--no-enhance` on
//!   `cozy run` / `no_enhance: true, rewriter: Some("off")` on `CalciferRunsRequest`), running 0
//!   enhancer calls.
//! - **Arm 2 (`arm2_official_pe`):** Same draft sent with Calcifer's official dedicated native
//!   prompt enhancer enabled (`--rewriter native` on `cozy run` / `rewriter: Some("native")` on
//!   `CalciferRunsRequest`), capturing both the official PE's expanded prompt text
//!   (`run.completed -> run.result.prompt`) and rendered output. Models without a declared native
//!   enhancer in `api::builtins` cleanly record `NotApplicable` (2-arm Raw vs Qwen-4 mode).
//! - **Arm 3 (`arm3_universal_qwen4`):** Same draft routed through **Calcifer's REAL
//!   `POST /v1/projects/{id}/rewrite` SSE endpoint** with `rewriter: "qwen4"` (`vlm_routes.rs` +
//!   `rewrite.rs`, including real staged project image assets via `collect_rewrite_context` +
//!   `load_vlm_images`), recording rewrite latency (ms) and contract checks (`<name>` /
//!   `<edit:name>` preservation, verbatim quoted-text fidelity, JSON schema, and SDXL/MiniMax
//!   dialect compliance), then bound & rendered through **Calcifer's REAL project-box path**
//!   (`POST /v1/projects/{id}/assets` with `rewriter: "qwen4"` and `enhanced[model_key]`,
//!   `binder.rs`, and `POST /v1/projects/{id}/runs` with `rewriter: Some("qwen4")`).
//!
//! Automated judging always evaluates every arm against the **original raw user intent** (never
//! the expanded prompt) using VIEScore / VLM rubric presets, OCR exact-text verification,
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
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use api::calcifer::{
    Holder as CalciferHolder, On as CalciferOn, PROCESS_HEADER as CALCIFER_PROCESS_HEADER,
    project::{
        Address as CalciferProjectAddress, Asked as CalciferRunsAsked,
        AssetMade as CalciferAssetMade, AssetVersions as CalciferAssetVersions,
        Import as CalciferProjectImport, NewAsset as CalciferNewAsset, Open as CalciferProjectOpen,
        Opened as CalciferProjectOpened, Runs as CalciferRunsRequest, Standing as CalciferStanding,
        State as CalciferProjectState,
    },
};
use jiff::Timestamp;
use platform::{
    lock::{Kind as LockKind, LockFile},
    paths::Home as CozyHome,
    process::{Birth as ProcessBirth, State as ProcessState},
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};
use strassen_media::{
    RgbImage, RoundingMode, decode_image_file_rgb, resize_lanczos3_rgb8, write_image_rgb,
};

use crate::arena::{
    ARENA_ELO_ANCHOR, ArenaBiasDiagnostics, ArenaMatchRecord, ArenaModelRating, ArenaOutcome,
    DEFAULT_BOOTSTRAP_RESAMPLES, DEFAULT_BOOTSTRAP_SEED, PairwiseStats, binomial_two_sided_p_value,
    bootstrap_bradley_terry_elo_ci, bootstrap_pairwise_win_rate_ci, compute_arena_bias_diagnostics,
    compute_bradley_terry_elo, resolve_single_outcome, resolve_swapped_outcome,
};
use crate::manifest::{
    BenchmarkSuite, DpgQuestion, EvalItem, EvalTrack, GenEvalConstraint, ModelModality, ModelSpec,
    PromptStyle, ReferenceAsset, ReferenceStyle, default_model_catalog,
    discover_calcifer_base_and_token, pull_hub_dataset_via_calcifer, resolve_models,
    verify_file_sha256,
};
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
    VlmJudgeBackend, VlmRequest, VlmRubricPreset, build_pairwise_prompt_with_refs,
    normalize_pair_for_arena, parse_pairwise_verdict, resize_for_vlm, strip_think_blocks,
    truncate_chars,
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
use crate::validity::passes_preservation_gate;
use crate::{EvalError, Result};

/// Schema version for `PromptExpanderReport` and `PromptExpanderCorpus` JSON files.
pub const PROMPT_EXPANDER_SCHEMA_VERSION: u32 = 1;

static CALCIFER_IDEMPOTENCY_SEQ: AtomicU64 = AtomicU64::new(1);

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

/// Verified official dedicated prompt-expander metadata for a Cozy model, delegated directly to
/// Calcifer's authoritative built-in tool metadata (`api::builtins::tool_of` / `native_rewriter`,
/// Owner decision 2026-12-18).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OfficialPeConfig {
    /// Calcifer `--rewriter` / `CalciferRunsRequest.rewriter` selector used for Arm 2 (`"native"`).
    pub rewriter_id: String,
    /// Human-readable label of the official dedicated PE (from `ToolRewriter::label`).
    pub checkpoint_label: String,
    /// Model slot names declared by the native rewriter (from `ToolRewriter::slots`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slots: Vec<String>,
}

fn callable_native_rewriter(
    package: &str,
    interface: &api::interface::Interface,
    callable: &api::interface::Callable,
) -> Option<api::calcifer::tool::ToolRewriter> {
    let models: Vec<api::calcifer::tool::ToolModel> = callable
        .models
        .iter()
        .map(|slot| api::calcifer::tool::ToolModel {
            slot: slot.param.clone(),
            default: slot.default.clone(),
            family: None,
            kind: None,
            class: (!slot.class.is_empty()).then(|| slot.class.clone()),
            weights: slot.weights,
        })
        .collect();
    api::calcifer::tool::native_rewriter_for_callable(package, "", interface, callable, &models)
}

fn lookup_builtin_native_rewriter(model_name: &str) -> Option<api::calcifer::tool::ToolRewriter> {
    let trimmed = model_name.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Direct `api::builtins::tool_of(...)` lookup when `model_name` is a full tool ID
    //    (e.g. `qwen-image-2/image`, `minimax-h3-image/generate`, `ideogram-4-6/image`) or a
    //    single-tool package name.
    if let Some(tool) = api::builtins::tool_of(trimmed) {
        return tool.native_rewriter;
    }

    // 2. Resolve `(package, callable)` via `api::builtins::find(...)`, handling eval-catalog
    //    variant suffixes (`-turbo`, `-base`) and multi-callable packages (including non-UI
    //    callables like `ideogram-4-6/generate`).
    let (pkg, func) = parse_tool_parts(trimmed);
    let builtin = api::builtins::find(&pkg).or_else(|| {
        pkg.strip_suffix("-turbo")
            .or_else(|| pkg.strip_suffix("-base"))
            .and_then(api::builtins::find)
    })?;

    let tools = builtin.tools();
    if !func.is_empty() {
        if let Some(tool) = tools
            .into_iter()
            .find(|t| t.function.eq_ignore_ascii_case(&func))
        {
            return tool.native_rewriter;
        }
        let iface = builtin.interface();
        let callable = iface
            .callables
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case(&func))?;
        return callable_native_rewriter(builtin.package, &iface, callable);
    }

    if let Some(native) = tools.into_iter().find_map(|t| t.native_rewriter) {
        return Some(native);
    }
    let iface = builtin.interface();
    iface
        .callables
        .iter()
        .find_map(|c| callable_native_rewriter(builtin.package, &iface, c))
}

/// Return the verified official dedicated prompt-expander metadata for `model_name` from
/// `api::builtins::tool_of` / `native_rewriter`, or `None` if the model has no declared native PE
/// (clean 2-arm comparison: Arm 1 Raw vs Arm 3 Qwen-4).
pub fn official_pe_for_model(model_name: &str) -> Option<OfficialPeConfig> {
    let native = lookup_builtin_native_rewriter(model_name)?;
    Some(OfficialPeConfig {
        rewriter_id: native.id,
        checkpoint_label: native.label,
        slots: native.slots,
    })
}

/// Alias for [`official_pe_for_model`] matching Calcifer's native-enhancer lookup naming.
pub fn official_pe_config_for(model_name: &str) -> Option<OfficialPeConfig> {
    official_pe_for_model(model_name)
}

/// Return the exact `cozy run` CLI enhancer flags for `arm` (Owner decision 2026-12-18):
/// - Arm 1 (`arm1_raw`): `--no-enhance` (0 enhancer calls)
/// - Arm 2 (`arm2_official_pe`): `--rewriter native` (tool's official native prompt enhancer)
/// - Arm 3 (`arm3_universal_qwen4`): `--rewriter qwen4` (Calcifer universal Qwen-4)
pub fn arm_cli_rewriter_args(arm: PromptExpanderArm) -> Vec<String> {
    match arm {
        PromptExpanderArm::Raw => vec!["--no-enhance".to_owned()],
        PromptExpanderArm::OfficialPe => vec!["--rewriter".to_owned(), "native".to_owned()],
        PromptExpanderArm::UniversalQwen4 => vec!["--rewriter".to_owned(), "qwen4".to_owned()],
    }
}

/// Return the exact `(rewriter, no_enhance)` fields for [`CalciferRunsRequest`] for `arm`
/// (Owner decision 2026-12-18):
/// - Arm 1 (`arm1_raw`): `(Some("off"), true)` (0 enhancer calls)
/// - Arm 2 (`arm2_official_pe`): `(Some("native"), false)` (official native prompt enhancer)
/// - Arm 3 (`arm3_universal_qwen4`): `(Some("qwen4"), false)` (Calcifer universal Qwen-4)
pub fn arm_calcifer_runs_rewriter(arm: PromptExpanderArm) -> (Option<String>, bool) {
    match arm {
        PromptExpanderArm::Raw => (Some("off".to_owned()), true),
        PromptExpanderArm::OfficialPe => (Some("native".to_owned()), false),
        PromptExpanderArm::UniversalQwen4 => (Some("qwen4".to_owned()), false),
    }
}

/// Construct a [`CalciferRunsRequest`] with the arm's exact `(rewriter, no_enhance)` settings.
pub fn build_arm_calcifer_runs_request(
    arm: PromptExpanderArm,
    names: Vec<String>,
    on: Vec<CalciferOn>,
) -> CalciferRunsRequest {
    let (rewriter, no_enhance) = arm_calcifer_runs_rewriter(arm);
    CalciferRunsRequest {
        names,
        n: 1,
        on,
        hub: String::new(),
        approve: false,
        pickup: None,
        seeds: Vec::new(),
        takes: Vec::new(),
        agreed: None,
        rewriter,
        no_enhance,
    }
}

/// Build the full `cozy run` CLI argument vector for `arm`, including Calcifer enhancer flags
/// (`--no-enhance` / `--rewriter native` / `--rewriter qwen4`) and `--json`.
#[allow(clippy::too_many_arguments)]
pub fn build_arm_cozy_command(
    cozy_bin: &str,
    spec: &ModelSpec,
    arm: PromptExpanderArm,
    request_path: &Path,
    export_dir: &Path,
    machine: Option<&str>,
    lane: Option<&str>,
) -> Vec<String> {
    let mut cmd = build_cozy_command(
        cozy_bin,
        spec,
        request_path,
        export_dir,
        machine,
        lane,
        &BTreeMap::new(),
        &[],
    );
    cmd.extend(arm_cli_rewriter_args(arm));
    cmd.push("--json".to_owned());
    cmd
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
    sdxl_pony.supports_edit = false;
    sdxl_pony.primary = false;
    sdxl_pony.notes = "SDXL Pony Diffusion V6 XL (`dialect-pony` Booru tag syntax)".to_owned();

    let mut sdxl_pony_real = ModelSpec::standard("sdxl-pony-real", "sdxl/generate")
        .with_model_override("model", "cyberdelia/cyberrealistic-pony@0.1.0");
    sdxl_pony_real.supports_edit = false;
    sdxl_pony_real.primary = false;
    sdxl_pony_real.notes =
        "SDXL CyberRealistic Pony (`dialect-pony` photoreal fine-tune)".to_owned();

    let mut sdxl_illustrious = ModelSpec::standard("sdxl-illustrious", "sdxl/generate")
        .with_model_override("model", "wai0731/wai-illustrious-sdxl@0.1.0");
    sdxl_illustrious.supports_edit = false;
    sdxl_illustrious.primary = false;
    sdxl_illustrious.notes =
        "SDXL WAI Illustrious-XL (`dialect-illustrious` Danbooru tag syntax)".to_owned();

    let mut sdxl_illustrious_real = ModelSpec::standard("sdxl-illustrious-real", "sdxl/generate")
        .with_model_override("model", "stable-yogi/realism-illustrious@0.1.0");
    sdxl_illustrious_real.supports_edit = false;
    sdxl_illustrious_real.primary = false;
    sdxl_illustrious_real.notes =
        "SDXL Realism Illustrious (`dialect-illustrious` photoreal fine-tune)".to_owned();

    let mut sdxl_noobai = ModelSpec::standard("sdxl-noobai", "sdxl/generate")
        .with_model_override("model", "l-a-x/noobai-xl@0.1.0");
    sdxl_noobai.supports_edit = false;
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
// 2. Authoritative Tool & Lineage Metadata (`api::builtins` + `api::guides`)
// ============================================================================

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

/// Returns whether `tool_target` accepts a separate `negative_prompt` request field by
/// inspecting Cozy's authoritative embedded package interface (`crates/api/builtins/*.json`).
pub fn supports_negative_for_tool(tool_target: &str) -> bool {
    let (pkg, func) = parse_tool_parts(tool_target);
    let Some(builtin) = api::builtins::find(&pkg) else {
        return false;
    };
    let iface = builtin.interface();
    let callable = if func.is_empty() {
        iface
            .callables
            .iter()
            .find(|c| c.tool.is_some())
            .or_else(|| iface.callables.first())
    } else {
        iface.callables.iter().find(|c| c.name == func)
    };
    callable.is_some_and(|c| c.field("negative_prompt").is_some())
}

/// Derive the expected Calcifer rewrite profile ID directly from Cozy's single manifest source
/// (`api::guides::resolve_profile_for_tool`, `xs-251`) — zero duplicate lookup tables.
pub fn infer_dry_run_profile_id(
    tool_target: &str,
    _model_override: Option<&str>,
    model_tags: &[String],
    has_edit: bool,
) -> String {
    let (_, func) = parse_tool_parts(tool_target);
    let edit = has_edit || matches!(func.as_str(), "edit" | "retake");
    if let Some(profile) = api::guides::resolve_profile_for_tool(tool_target, model_tags) {
        if edit && profile.edit_rules.is_some() {
            return profile
                .edit_id
                .unwrap_or_else(|| format!("{}-edit", profile.id));
        }
        return profile.id;
    }
    if edit {
        "flux-2-edit".to_owned()
    } else {
        "flux-2".to_owned()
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
        } else if ch == '"' {
            in_string = true;
        } else if ch == '{' {
            expected_closers.push('}');
        } else if ch == '[' {
            expected_closers.push(']');
        } else if matches!(ch, '}' | ']') && expected_closers.pop() != Some(ch) {
            return None;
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
/// compacts & repairs JSON objects on `ideogram-4-6`/`ideogram-4-6-edit`/`fibo-2`/`fibo-2-edit`
/// and clips post-EOS drift on tag-dialect/SDXL positive prompts.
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
    let expects_json = matches!(
        profile_id,
        Some("ideogram-4-6" | "ideogram-4-6-edit" | "fibo-2" | "fibo-2-edit")
    );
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
        Some((head, "")) => head,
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mention_tokens_leaked: Vec<String>,
    pub mentions_preserved: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binder_ref_bound: Option<bool>,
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

/// Whether `profile_id` preserves Cozy `<name>` / `<edit:name>` angle-bracket mentions verbatim in
/// rewritten prompts (matching `crates/calcifer/src/rewrite.rs::profile_preserves_angle_mentions`:
/// only `minimax-h3` and `minimax-h3-edit`; all other profiles strip angle brackets and rely on
/// `binder.rs` to carry Original's references forward).
pub fn profile_preserves_angle_mentions(profile_id: &str) -> bool {
    matches!(profile_id, "minimax-h3" | "minimax-h3-edit")
}

/// Verify mention preservation (for `minimax-h3` / `minimax-h3-edit` angle-bracket profiles) or
/// absence of leaked raw `<...>` tokens (for `#4612` non-angle profiles whose bindings are checked
/// via `binder.rs`), exact quoted-text literal preservation, JSON schema validity, and
/// dialect/template compliance for a rewritten prompt against the raw user draft.
pub fn check_prompt_contracts(
    raw_prompt: &str,
    rewritten_prompt: &str,
    profile_id: &str,
    has_refs: bool,
) -> PromptContractChecks {
    let mention_tokens_expected = extract_mention_tokens(raw_prompt);
    let (mention_tokens_missing, mention_tokens_leaked, mentions_preserved) =
        if profile_preserves_angle_mentions(profile_id) {
            let missing = verify_preserved_mentions(raw_prompt, rewritten_prompt);
            let ok = missing.is_empty();
            (missing, Vec::new(), ok)
        } else {
            let leaked = if mention_tokens_expected.is_empty() {
                Vec::new()
            } else {
                extract_mention_tokens(rewritten_prompt)
                    .into_iter()
                    .filter(|tok| {
                        !(matches!(profile_id, "qwen-image-2" | "qwen-image-2-edit")
                            && tok
                                .strip_prefix("<image")
                                .and_then(|s| s.strip_suffix('>'))
                                .is_some_and(|n| {
                                    !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())
                                }))
                    })
                    .collect()
            };
            let ok = leaked.is_empty();
            (Vec::new(), leaked, ok)
        };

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
        "fibo-2-edit" => Some(
            serde_json::from_str::<Value>(rewritten_prompt.trim())
                .ok()
                .and_then(|v| v.as_object().cloned())
                .is_some_and(|obj| {
                    obj.contains_key("short_description") && obj.contains_key("edit_instruction")
                }),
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
        "ideogram-4-6-edit" => Some(
            serde_json::from_str::<Value>(rewritten_prompt.trim())
                .ok()
                .and_then(|v| v.as_object().cloned())
                .is_some_and(|obj| {
                    obj.get("instruction_caption")
                        .and_then(Value::as_object)
                        .is_some_and(|ic| ic.contains_key("high_level_instruction"))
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
        mention_tokens_leaked,
        mentions_preserved,
        binder_ref_bound: None,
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
    /// Optional reference image asset for `ref`, `edit`, and `Ref2VA` items (bound as `<ref1>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<ReferenceAsset>,
    /// Additional reference images (`ref2`, `ref3`, ...) for multi-image benchmarks (e.g. OmniContext).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_references: Vec<ReferenceAsset>,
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
            extra_references: self.extra_references.clone(),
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

    /// Relative or absolute primary reference image path, if any.
    pub fn reference_path(&self) -> Option<&str> {
        self.reference.as_ref().and_then(|r| r.path.as_deref())
    }

    /// All reference image paths in binding order (`ref1`, `ref2`, `ref3`, ...).
    pub fn all_reference_paths(&self) -> Vec<&str> {
        let mut out = Vec::new();
        if let Some(p) = self.reference_path() {
            out.push(p);
        }
        for extra in &self.extra_references {
            if let Some(p) = extra.path.as_deref() {
                out.push(p);
            }
        }
        out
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

    /// Convert a loaded [`BenchmarkSuite`] manifest into a [`PromptExpanderCorpus`].
    pub fn from_benchmark_suite(suite: &BenchmarkSuite) -> Self {
        let items = suite
            .items
            .iter()
            .enumerate()
            .map(|(idx, item)| {
                let reference = item.reference.clone().or_else(|| {
                    item.input_image.clone().map(|path| ReferenceAsset {
                        path: Some(path),
                        url: None,
                        sha256: None,
                        width: None,
                        height: None,
                    })
                });
                PromptExpanderItem {
                    id: item.id.clone(),
                    track: item.track,
                    category: item.category.clone(),
                    draft_prompt: item.prompt.clone(),
                    intent_plain: item.effective_prompt_plain().to_owned(),
                    reference,
                    extra_references: item.extra_references.clone(),
                    aspect_ratio: item.aspect_ratio.clone(),
                    duration_s: item.duration_s,
                    expect_audio: item.expect_audio,
                    seed: item.seed.unwrap_or(42 + idx as u64),
                    is_human: item.is_human,
                    expect_scene_change: item.expect_scene_change,
                    expected_text: item.expected_text.clone(),
                    expected_checks: item.expected_checks.clone(),
                    dialect_tags: Vec::new(),
                    dpg_questions: item.dpg_questions.clone(),
                    geneval_constraints: item.geneval_constraints.clone(),
                    absence_checks: Vec::new(),
                    forbid_unsolicited_text: false,
                }
            })
            .collect();
        Self {
            schema_version: PROMPT_EXPANDER_SCHEMA_VERSION,
            corpus_name: suite.suite_name.clone(),
            description: suite.description.clone(),
            items,
        }
    }
}

/// Parse a `--shard <INDEX/TOTAL>` specification (1-based `INDEX`, `1 <= INDEX <= TOTAL`).
pub fn parse_shard_spec(spec: &str) -> Result<(usize, usize)> {
    let trimmed = spec.trim();
    let Some((lhs, rhs)) = trimmed.split_once('/') else {
        return Err(EvalError::Config(format!(
            "invalid --shard `{spec}` (expected 1-based `INDEX/TOTAL`, e.g. `1/4`)"
        )));
    };
    let index: usize = lhs.trim().parse().map_err(|_| {
        EvalError::Config(format!(
            "invalid shard index in `{spec}` (expected positive integer)"
        ))
    })?;
    let total: usize = rhs.trim().parse().map_err(|_| {
        EvalError::Config(format!(
            "invalid shard total in `{spec}` (expected positive integer)"
        ))
    })?;
    if total == 0 || index == 0 || index > total {
        return Err(EvalError::Config(format!(
            "invalid --shard `{spec}`: require 1 <= INDEX <= TOTAL"
        )));
    }
    Ok((index, total))
}

/// Deterministically partition items into round-robin shard `index` of `total` (1-based) so each
/// shard receives a balanced mix of tracks and categories.
pub fn apply_item_shard<'a>(
    items: &[&'a PromptExpanderItem],
    shard: Option<(usize, usize)>,
) -> Vec<&'a PromptExpanderItem> {
    let Some((index, total)) = shard else {
        return items.to_vec();
    };
    let target_rem = index - 1;
    items
        .iter()
        .enumerate()
        .filter(|(i, _)| i % total == target_rem)
        .map(|(_, &item)| item)
        .collect()
}

/// Validate all reference paths inside `corpus` against `datasets_dir` (refusing traversal,
/// absolute paths, and symlink escapes) and verify any declared SHA-256 digests.
pub fn verify_corpus_references(corpus: &PromptExpanderCorpus, datasets_dir: &Path) -> Result<usize> {
    verify_corpus_references_inner(corpus, datasets_dir, false)
}

fn verify_corpus_references_inner(
    corpus: &PromptExpanderCorpus,
    datasets_dir: &Path,
    allow_absolute_paths: bool,
) -> Result<usize> {
    let canon_root = if !allow_absolute_paths {
        Some(datasets_dir.canonicalize().map_err(|e| {
            EvalError::Manifest(format!(
                "failed to canonicalize datasets_dir `{}`: {e}",
                datasets_dir.display()
            ))
        })?)
    } else {
        None
    };

    let check_symlink_containment = |full: &Path, item_id: &str| -> Result<()> {
        if let Some(ref root) = canon_root
            && fs::symlink_metadata(full).is_ok()
        {
            let canon = full.canonicalize().map_err(|e| {
                EvalError::Manifest(format!(
                    "corpus item `{item_id}` reference path `{}` failed canonicalization: {e}",
                    full.display()
                ))
            })?;
            if !canon.starts_with(root) {
                return Err(EvalError::Manifest(format!(
                    "corpus item `{item_id}` reference path `{}` escapes datasets_dir `{}` via symlink",
                    full.display(),
                    root.display()
                )));
            }
        }
        Ok(())
    };

    let mut verified = 0usize;
    for item in &corpus.items {
        for asset in item.reference.iter().chain(item.extra_references.iter()) {
            if let Some(raw_path) = asset.path.as_deref()
                && !(allow_absolute_paths && Path::new(raw_path).is_absolute())
            {
                api::hub::datasets::validate_dataset_path(raw_path).map_err(|e| {
                    EvalError::Manifest(format!(
                        "corpus item `{}` has unsafe reference path: {e}",
                        item.id
                    ))
                })?;
                let mut joined = datasets_dir.to_path_buf();
                for seg in raw_path.split('/') {
                    joined.push(seg);
                }
                check_symlink_containment(&joined, &item.id)?;
            }
            let Some(expected_sha) = asset.sha256.as_deref() else {
                continue;
            };
            let Some(rel_path) = asset.path.as_deref() else {
                return Err(EvalError::Manifest(format!(
                    "corpus item `{}` declares reference.sha256 without a reference path",
                    item.id
                )));
            };
            let full_path = if allow_absolute_paths && Path::new(rel_path).is_absolute() {
                PathBuf::from(rel_path)
            } else {
                let mut joined = datasets_dir.to_path_buf();
                for seg in rel_path.split('/') {
                    joined.push(seg);
                }
                joined
            };
            if !full_path.is_file() {
                return Err(EvalError::Manifest(format!(
                    "corpus item `{}` reference asset missing at {}",
                    item.id,
                    full_path.display()
                )));
            }
            check_symlink_containment(&full_path, &item.id)?;
            verify_file_sha256(&full_path, expected_sha)?;
            verified += 1;
        }
    }
    Ok(verified)
}

/// Pulls and materializes a TensorHub dataset (`<org>/<name>[@<release|sha256:...>]`), loads
/// `corpus.json` (or `manifest.json`, or `corpus_override` if supplied), and verifies all
/// reference paths and digests against the materialized directory.
pub async fn resolve_hub_prompt_expander_corpus_with_calcifer(
    base_url: &str,
    token: Option<&str>,
    cas: &api::hub::datasets::LocalDatasetCas,
    spec: &str,
    corpus_override: Option<&Path>,
) -> Result<(PromptExpanderCorpus, PathBuf, api::hub::datasets::PullResult)> {
    let pulled = pull_hub_dataset_via_calcifer(base_url, token, cas, spec).await?;
    let mat_dir = pulled.materialized_dir.clone();
    let (corpus, allow_absolute_paths) = match corpus_override {
        Some(path) => (PromptExpanderCorpus::load_from_path(path)?, true),
        None => {
            let bundled_corpus = mat_dir.join("corpus.json");
            let bundled_manifest = mat_dir.join("manifest.json");
            if bundled_corpus.is_file() {
                (PromptExpanderCorpus::load_from_path(&bundled_corpus)?, false)
            } else if bundled_manifest.is_file() {
                let raw = fs::read_to_string(&bundled_manifest).map_err(|e| {
                    EvalError::Manifest(format!(
                        "failed to read {}: {e}",
                        bundled_manifest.display()
                    ))
                })?;
                let val: Value = serde_json::from_str(&raw).map_err(|e| {
                    EvalError::Manifest(format!(
                        "failed to parse {}: {e}",
                        bundled_manifest.display()
                    ))
                })?;
                if val.get("suite_name").is_some() && val.get("corpus_name").is_none() {
                    let suite: BenchmarkSuite = serde_json::from_value(val).map_err(|e| {
                        EvalError::Manifest(format!(
                            "failed to parse {} as BenchmarkSuite: {e}",
                            bundled_manifest.display()
                        ))
                    })?;
                    suite.validate()?;
                    let converted = PromptExpanderCorpus::from_benchmark_suite(&suite);
                    converted.validate()?;
                    (converted, false)
                } else {
                    let parsed: PromptExpanderCorpus =
                        serde_json::from_value(val).map_err(|e| {
                            EvalError::Manifest(format!(
                                "failed to parse {} as PromptExpanderCorpus: {e}",
                                bundled_manifest.display()
                            ))
                        })?;
                    parsed.validate()?;
                    (parsed, false)
                }
            } else {
                return Err(EvalError::Manifest(format!(
                    "dataset `{spec}` contains neither `corpus.json` nor `manifest.json` at {}; pass `--corpus-file <path.json>` or publish a corpus manifest with the dataset",
                    mat_dir.display()
                )));
            }
        }
    };
    verify_corpus_references_inner(&corpus, &mat_dir, allow_absolute_paths)?;
    Ok((corpus, mat_dir, pulled))
}

/// Synchronous CLI entrypoint wrapping [`resolve_hub_prompt_expander_corpus_with_calcifer`].
pub fn resolve_hub_prompt_expander_corpus(
    spec: &str,
    corpus_override: Option<&Path>,
) -> Result<(PromptExpanderCorpus, PathBuf, api::hub::datasets::PullResult)> {
    let (base_url, token) = discover_calcifer_base_and_token()?;
    let cas = api::hub::datasets::LocalDatasetCas::default_cache();
    let rt = tokio::runtime::Runtime::new()
        .map_err(|e| EvalError::Config(format!("failed to create async runtime: {e}")))?;
    rt.block_on(resolve_hub_prompt_expander_corpus_with_calcifer(
        &base_url,
        token.as_deref(),
        &cas,
        spec,
        corpus_override,
    ))
}

// ============================================================================
// 5. Real Calcifer HTTP Rewriter + Project-Box Render Client
// ============================================================================

/// Input payload handed to a [`PromptRewriterBackend`] for Arm 3 prompt rewriting.
#[derive(Debug, Clone)]
pub struct RewriteCallRequest {
    pub tool_target: String,
    pub model_name: String,
    pub model_override: Option<String>,
    pub model_tags: Vec<String>,
    pub prompt_field: String,
    pub raw_prompt: String,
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
    pub model_key: String,
    pub warnings: Vec<String>,
    pub raw_response: String,
}

/// Pluggable backend for Arm 3 universal prompt rewriting (Calcifer
/// `POST /v1/projects/{id}/rewrite` SSE in live runs, or mock rewriters in offline unit tests).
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

/// Full structured `done` payload parsed from Calcifer's `POST /v1/projects/{id}/rewrite` SSE stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalciferRewriteSseDone {
    pub rewritten_prompt: String,
    pub negative_prompt: Option<String>,
    pub profile_id: Option<String>,
    pub profile_label: Option<String>,
    pub model_key: Option<String>,
    pub supports_negative: Option<bool>,
    pub warnings: Vec<String>,
}

fn next_idempotency_key(tag: &str) -> String {
    let seq = CALCIFER_IDEMPOTENCY_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("cozy-eval-{}-{}-{seq}", tag, std::process::id())
}

fn run_calcifer_async<T, Fut>(fut: Fut) -> Result<T>
where
    T: Send + 'static,
    Fut: std::future::Future<Output = Result<T>> + Send + 'static,
{
    let run_on_thread = move || -> Result<T> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| EvalError::Runner(format!("tokio runtime init failed: {e}")))?;
        rt.block_on(fut)
    };
    if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::spawn(run_on_thread)
            .join()
            .map_err(|_| EvalError::Runner("Calcifer HTTP thread panicked".into()))?
    } else {
        run_on_thread()
    }
}

/// Percent-encode an arbitrary UTF-8 path segment using RFC 3986 unreserved bytes
/// (`A-Za-z0-9-._~`) so local filesystem paths can be queried safely on `/v1/projects/{id}/address`.
pub fn percent_encode_path_segment(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() * 3);
    for &b in raw.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            use std::fmt::Write as _;
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

/// Compute Calcifer's deterministic `enhanced[model_key]` key matching
/// `crates/calcifer/src/rewrite.rs::model_key`:
/// strips `@release` and leading `_/`/`local/` from `tool_target`, then appends `@<slug>` when
/// `model_override` is present.
pub fn calcifer_model_key(tool_target: &str, model_override: Option<&str>) -> String {
    let trimmed = tool_target.trim();
    let without_release = trimmed.split('@').next().unwrap_or(trimmed).trim();
    let plain_tool = without_release
        .strip_prefix("_/")
        .or_else(|| without_release.strip_prefix("local/"))
        .unwrap_or(without_release)
        .trim();
    if plain_tool.is_empty() {
        return String::new();
    }
    if let Some(raw_model) = model_override.map(str::trim).filter(|s| !s.is_empty()) {
        let slug = raw_model.split('@').next().unwrap_or(raw_model).trim();
        if !slug.is_empty() {
            return format!("{plain_tool}@{slug}");
        }
    }
    plain_tool.to_owned()
}

/// Build the exact JSON body expected by Calcifer's `POST /v1/projects/{id}/rewrite` handler
/// (`crates/calcifer/src/project/vlm_routes.rs::RewriteHttpRequest`) for Arm 3 (`qwen4`).
pub fn build_calcifer_rewrite_request_body(req: &RewriteCallRequest) -> Value {
    json!({
        "tool": req.tool_target,
        "model": req.model_override,
        "model_tags": req.model_tags,
        "field": req.prompt_field,
        "prompt": req.raw_prompt,
        "mode": "auto",
        "aspect_ratio": req.aspect_ratio,
        "include_images": true,
        "rewriter": "qwen4",
    })
}

/// Return the primary box prompt field name for `spec` (`"summary"` for Beats, otherwise
/// `spec.prompt_field` or `"prompt"`).
pub fn resolve_prompt_field_for_box(spec: &ModelSpec) -> &str {
    match spec.prompt_style {
        PromptStyle::Beats => "summary",
        PromptStyle::Field | PromptStyle::None => {
            if spec.prompt_field.trim().is_empty() {
                "prompt"
            } else {
                spec.prompt_field.trim()
            }
        }
    }
}

/// Deterministic 8-hex-character item scope suffix derived from `item_id` via SHA-256.
pub fn scoped_item_hash(item_id: &str) -> String {
    let digest = Sha256::digest(item_id.as_bytes());
    hex::encode(&digest[..4])
}

/// Deterministic Calcifer project asset name for 1-based reference slot `slot_index` of `item_id`
/// (e.g. `"ref1_a1b2c3d4"`). Uses only Calcifer-valid box name characters (`[a-z0-9_]`) so
/// concurrent `--shard` workers sharing `--project-dir` never race on a shared `"ref1"` asset.
pub fn scoped_ref_asset_name(item_id: &str, slot_index: usize) -> String {
    format!("ref{slot_index}_{}", scoped_item_hash(item_id))
}

/// Deterministic Calcifer Arm 3 box name scoped per `item_id` (e.g. `"pe_arm3_a1b2c3d4"`),
/// preventing concurrent `--shard` runs sharing `--project-dir` from colliding on `"pe_arm3"`.
pub fn scoped_arm3_box_name(item_id: &str) -> String {
    format!("pe_arm3_{}", scoped_item_hash(item_id))
}

/// Rewrite `<refN>` and `<edit:refN>` mention tokens (for `1..=ref_count`) in `prompt` to
/// `item_id`'s scoped Calcifer project asset names (`<refN_<8hex>>` / `<edit:refN_<8hex>>`).
pub fn scope_prompt_ref_mentions(prompt: &str, item_id: &str, ref_count: usize) -> String {
    if ref_count == 0 {
        return prompt.to_owned();
    }
    let suffix = scoped_item_hash(item_id);
    let mut out = prompt.to_owned();
    for slot in 1..=ref_count {
        let scoped = format!("ref{slot}_{suffix}");
        out = out
            .replace(&format!("<edit:ref{slot}>"), &format!("<edit:{scoped}>"))
            .replace(&format!("<ref{slot}>"), &format!("<{scoped}>"));
    }
    out
}

/// Normalize `item.draft_prompt` for `spec` so Calcifer's project context and `binder.rs` handle
/// both `<edit:ref1>` tools (`Type::Prompt`) and `pictures`-based tools (`hidream-o1`,
/// `hunyuan-image-3`, `Type::Str`), binding all reference images (`ref1`, `ref2`, `ref3`, ...)
/// without role drift or missing mentions.
pub fn normalize_raw_prompt_for_model(spec: &ModelSpec, item: &PromptExpanderItem) -> String {
    let ref_count = item.all_reference_paths().len();
    if ref_count == 0 {
        return item.draft_prompt.clone();
    }
    match spec.reference_style {
        ReferenceStyle::Pictures => {
            crate::runner::bind_reference_tags(&item.draft_prompt, ref_count, false, true)
        }
        ReferenceStyle::InlineReferences if item.track == EvalTrack::ImageEdit => {
            crate::runner::bind_reference_tags(&item.draft_prompt, ref_count, true, false)
        }
        ReferenceStyle::InlineReferences => {
            crate::runner::bind_reference_tags(&item.draft_prompt, ref_count, false, false)
        }
        ReferenceStyle::FirstFrame => {
            if spec.prompt_style == PromptStyle::Beats {
                crate::runner::bind_reference_tags(&item.draft_prompt, ref_count, false, false)
            } else {
                item.draft_prompt.clone()
            }
        }
        ReferenceStyle::VideoInput | ReferenceStyle::Img2Img => item.draft_prompt.clone(),
    }
}

fn parse_lora_field_value(raw: &str) -> (Option<String>, Value) {
    let trimmed = raw.trim();
    let (slot, spec) = match trimmed.split_once('=') {
        Some((s, rest)) if !s.trim().is_empty() => (Some(s.trim().to_owned()), rest.trim()),
        _ => (None, trimmed),
    };
    let (reference, strength) = match spec.rsplit_once(',') {
        Some((r, scale)) if scale.trim().parse::<f64>().is_ok() => (
            r.trim(),
            scale.trim().parse::<f64>().ok(),
        ),
        _ => match spec.rsplit_once(':') {
            Some((r, scale))
                if !r.is_empty() && scale.trim().parse::<f64>().is_ok_and(f64::is_finite) =>
            {
                (r.trim(), scale.trim().parse::<f64>().ok())
            }
            _ => (spec, None),
        },
    };
    let mut obj = Map::new();
    obj.insert("ref".to_owned(), Value::String(reference.to_owned()));
    if let Some(scale) = strength {
        obj.insert("strength".to_owned(), json!(scale));
    }
    (slot, Value::Object(obj))
}

/// Construct `NewAsset::fields` for an Arm 3 Calcifer project box (`pe_arm3`) so Calcifer's real
/// `binder.rs` resolves the Original draft prompt + `enhanced[model_key]` (with `<ref1>` /
/// `<edit:ref1>` bound to project asset `ref1`), `negative_prompt`, disabled official PE flag,
/// model overrides, `pictures` / `first_frame` slots, and MiniMax-H3 structured `beats` fields.
#[allow(clippy::too_many_arguments)]
pub fn build_calcifer_arm3_box_fields(
    spec: &ModelSpec,
    item: &PromptExpanderItem,
    raw_prompt_for_box: &str,
    rewritten_prompt: &str,
    negative_prompt: Option<&str>,
    model_key: &str,
    seed: u64,
    megapixels_override: Option<f32>,
) -> Result<Map<String, Value>> {
    build_calcifer_arm3_box_fields_with_ref_names(
        spec,
        item,
        raw_prompt_for_box,
        rewritten_prompt,
        negative_prompt,
        model_key,
        seed,
        megapixels_override,
        None,
    )
}

/// Construct `NewAsset::fields` for an Arm 3 Calcifer project box using explicit staged project
/// reference asset names (e.g. `["ref1_a1b2c3d4", "ref2_a1b2c3d4"]`) when provided, falling back
/// to `"ref1"`, `"ref2"`, ... when `ref_slot_names` is `None`.
#[allow(clippy::too_many_arguments)]
pub fn build_calcifer_arm3_box_fields_with_ref_names(
    spec: &ModelSpec,
    item: &PromptExpanderItem,
    raw_prompt_for_box: &str,
    rewritten_prompt: &str,
    negative_prompt: Option<&str>,
    model_key: &str,
    seed: u64,
    megapixels_override: Option<f32>,
    ref_slot_names: Option<&[String]>,
) -> Result<Map<String, Value>> {
    let mut fields = Map::new();
    let effective_duration = item.duration_s.or(spec.default_duration_s).unwrap_or(5);

    match spec.prompt_style {
        PromptStyle::Field => {
            let prompt_field = resolve_prompt_field_for_box(spec);
            fields.insert(
                prompt_field.to_owned(),
                Value::String(raw_prompt_for_box.to_owned()),
            );
        }
        PromptStyle::Beats => {
            fields.insert(
                "summary".to_owned(),
                Value::String(raw_prompt_for_box.to_owned()),
            );
            let (_visual, soundscape, music) = parse_minimax_h3_rewritten_prompt(rewritten_prompt);
            let beat_dur = effective_duration.clamp(1, 15);
            // Keep `beats[0].description` empty because `enhanced[model_key].prompt` overrides
            // `summary` (the primary prompt field in `binder.rs`) with the full rewritten script,
            // preventing `minimax_h3_app.rs` from duplicating `[Shot 1]` or 6-section headers.
            fields.insert(
                "beats".to_owned(),
                json!([{
                    "duration": beat_dur,
                    "description": "",
                }]),
            );
            if let Some(sc) = soundscape {
                fields.insert("soundscape".to_owned(), Value::String(sc));
            }
            if let Some(m) = music {
                fields.insert("music".to_owned(), Value::String(m));
            }
        }
        PromptStyle::None => {}
    }

    if !rewritten_prompt.trim().is_empty() && spec.prompt_style != PromptStyle::None {
        let resolved_key = if model_key.trim().is_empty() {
            calcifer_model_key(
                &spec.target,
                spec.model_overrides.get("model").map(String::as_str),
            )
        } else {
            model_key.trim().to_owned()
        };
        let mut enh_entry = Map::new();
        enh_entry.insert("prompt".to_owned(), Value::String(rewritten_prompt.to_owned()));
        if let Some(neg) = negative_prompt
            .map(str::trim)
            .filter(|s| !s.is_empty() && supports_negative_for_tool(&spec.target))
        {
            enh_entry.insert("negative_prompt".to_owned(), Value::String(neg.to_owned()));
        }
        let mut enh_map = Map::new();
        enh_map.insert(resolved_key, Value::Object(enh_entry));
        fields.insert("enhanced".to_owned(), Value::Object(enh_map));
    }

    fields.insert("seed".to_owned(), json!(seed));
    if spec.supports_duration_s {
        fields.insert("duration_s".to_owned(), json!(effective_duration));
    }
    if spec.supports_aspect_ratio
        && let Some(ar) = item.aspect_ratio.as_deref().map(str::trim).filter(|s| !s.is_empty())
    {
        fields.insert("aspect_ratio".to_owned(), Value::String(ar.to_owned()));
    }
    if let Some(mut mp) = megapixels_override
        && spec.supports_megapixels
    {
        if let Some(min_mp) = spec.megapixels_min {
            mp = mp.max(min_mp);
        }
        if let Some(max_mp) = spec.megapixels_max {
            mp = mp.min(max_mp);
        }
        if spec.name.starts_with("qwen-image-2") {
            let discrete = [1.0_f32, 2.0, 4.0];
            mp = discrete
                .into_iter()
                .min_by(|a, b| (a - mp).abs().total_cmp(&(b - mp).abs()))
                .unwrap_or(1.0);
        }
        fields.insert("megapixels".to_owned(), json!(mp));
    }

    for (k, v) in &spec.extra_inputs {
        fields.insert(k.clone(), v.clone());
    }
    if let Some(track_map) = spec.track_overrides.get(&item.track) {
        for (k, v) in track_map {
            fields.insert(k.clone(), v.clone());
        }
    }
    fields.insert("rewriter".to_owned(), Value::String("qwen4".to_owned()));

    if !spec.model_overrides.is_empty() {
        let mut models_obj = Map::new();
        for (slot, reference) in &spec.model_overrides {
            models_obj.insert(slot.clone(), json!({ "ref": reference }));
        }
        fields.insert("models".to_owned(), Value::Object(models_obj));
    }

    if !spec.lora_overrides.is_empty() {
        let mut root_loras = Vec::new();
        for raw_lora in &spec.lora_overrides {
            if raw_lora.trim().is_empty() {
                continue;
            }
            let (slot, entry) = parse_lora_field_value(raw_lora);
            if let Some(slot_name) = slot {
                let models_entry = fields
                    .entry("models".to_owned())
                    .or_insert_with(|| Value::Object(Map::new()));
                if let Value::Object(models_map) = models_entry {
                    let slot_val = models_map
                        .entry(slot_name)
                        .or_insert_with(|| Value::Object(Map::new()));
                    if let Value::Object(slot_obj) = slot_val {
                        let arr = slot_obj
                            .entry("lora".to_owned())
                            .or_insert_with(|| Value::Array(Vec::new()));
                        if let Value::Array(list) = arr {
                            list.push(entry);
                        }
                    }
                }
            } else {
                root_loras.push(entry);
            }
        }
        if !root_loras.is_empty() {
            fields.insert("lora".to_owned(), Value::Array(root_loras));
        }
    }

    let ref_paths = item.all_reference_paths();
    if !ref_paths.is_empty() {
        let slot_name_at = |idx: usize| -> String {
            ref_slot_names
                .and_then(|slots| slots.get(idx))
                .cloned()
                .unwrap_or_else(|| format!("ref{}", idx + 1))
        };
        let slot1 = slot_name_at(0);
        match spec.reference_style {
            ReferenceStyle::Pictures => {
                let pics: Vec<Value> = (0..ref_paths.len())
                    .map(|idx| {
                        let slot = slot_name_at(idx);
                        json!({ "name": slot, "image": format!("<{slot}>") })
                    })
                    .collect();
                fields.insert("pictures".to_owned(), Value::Array(pics));
            }
            ReferenceStyle::FirstFrame => {
                fields.insert("first_frame".to_owned(), json!(format!("<{slot1}>")));
            }
            ReferenceStyle::InlineReferences | ReferenceStyle::Img2Img => {
                if item.track == EvalTrack::ImageEdit && spec.edit_use_img2img {
                    fields.insert("image".to_owned(), json!(format!("<{slot1}>")));
                    fields.insert("strength".to_owned(), json!(spec.edit_strength));
                }
            }
            ReferenceStyle::VideoInput => {
                return Err(EvalError::Config(format!(
                    "model `{}` requires an input video (`input_video`), which item `{}` does not provide",
                    spec.name, item.id
                )));
            }
        }
    }

    Ok(fields)
}

/// Probe an ordered list of Calcifer lock paths (`calcifer.lock` + `.holder` sidecars) and return
/// the first live [`CalciferHolder`] whose kernel `flock` is actively held and whose process is
/// still alive.
pub fn find_live_calcifer_holder_in_paths(paths: &[PathBuf]) -> Option<CalciferHolder> {
    let alive = |pid: u32| {
        ProcessBirth::of(pid)
            .and_then(|birth| birth.state())
            .is_ok_and(|s| s != ProcessState::Gone)
    };
    for path in paths {
        if !path.exists() {
            continue;
        }
        let lock = LockFile::new(path);
        let free = matches!(lock.try_lock(LockKind::Shared), Ok(Some(_)));
        if free {
            continue;
        }
        let Ok(Some(raw)) = lock.holder() else {
            continue;
        };
        if let Ok(holder) = serde_json::from_slice::<CalciferHolder>(&raw)
            && alive(holder.pid)
        {
            return Some(holder);
        }
    }
    None
}

fn resolve_eval_cozy_home() -> Option<CozyHome> {
    api::config::load().ok().map(|loaded| loaded.home)
}

/// Discover a running local Calcifer instance from `<runtime_dir>/calcifer.lock`.
pub fn discover_calcifer_holder() -> Option<CalciferHolder> {
    let home = resolve_eval_cozy_home()?;
    find_live_calcifer_holder_in_paths(&[home.calcifer_lock()])
}

fn collect_live_calcifer_holders() -> Vec<CalciferHolder> {
    let Some(home) = resolve_eval_cozy_home() else {
        return Vec::new();
    };
    find_live_calcifer_holder_in_paths(&[home.calcifer_lock()])
        .into_iter()
        .collect()
}

fn normalized_loopback_authority(raw_url: &str) -> Option<(String, u16)> {
    let trimmed = raw_url.trim().trim_end_matches('/');
    let without_scheme = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .unwrap_or(trimmed);
    let authority = without_scheme.split('/').next()?.trim();
    if let Some(rest) = authority.strip_prefix('[') {
        let (host, after_bracket) = rest.split_once(']')?;
        let port = after_bracket.strip_prefix(':')?.parse::<u16>().ok()?;
        let norm_host = if host == "::1" {
            "localhost"
        } else {
            host
        };
        return Some((norm_host.to_ascii_lowercase(), port));
    }
    let (host, port_str) = authority.rsplit_once(':')?;
    let port = port_str.parse::<u16>().ok()?;
    let norm_host = if matches!(host.to_ascii_lowercase().as_str(), "127.0.0.1" | "localhost") {
        "localhost".to_owned()
    } else {
        host.to_ascii_lowercase()
    };
    Some((norm_host, port))
}

/// Resolve the bearer token for a Calcifer HTTP base URL: prefers an explicit token, then falls
/// back to a live lockfile [`CalciferHolder`] matching `url`'s loopback address/port (and when only
/// one live Calcifer holder exists on the machine for a loopback URL without port differences,
/// matches exact `host:port`).
pub fn resolve_token_for_calcifer_url(
    url: &str,
    explicit_token: Option<&str>,
    holders: &[CalciferHolder],
) -> Option<String> {
    if let Some(tok) = explicit_token.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(tok.to_owned());
    }
    let target = normalized_loopback_authority(url)?;
    holders.iter().find_map(|h| {
        let holder_url = format!("http://{}", h.address);
        (normalized_loopback_authority(&holder_url).as_ref() == Some(&target))
            .then(|| h.token.clone())
    })
}

/// Parse Calcifer `POST /v1/projects/{id}/rewrite` SSE response body into `(text, profile_id)`.
pub fn parse_calcifer_rewrite_sse(body: &str) -> Result<(String, Option<String>)> {
    let parsed = parse_calcifer_rewrite_sse_detailed(body)?;
    Ok((parsed.rewritten_prompt, parsed.profile_id))
}

/// Parse Calcifer `POST /v1/projects/{id}/rewrite` SSE response body into
/// `(positive_text, optional_negative_prompt, optional_profile_id)`.
pub fn parse_calcifer_rewrite_sse_full(
    body: &str,
) -> Result<(String, Option<String>, Option<String>)> {
    let parsed = parse_calcifer_rewrite_sse_detailed(body)?;
    Ok((
        parsed.rewritten_prompt,
        parsed.negative_prompt,
        parsed.profile_id,
    ))
}

/// Parse Calcifer `POST /v1/projects/{id}/rewrite` SSE response body into the full
/// [`CalciferRewriteSseDone`] struct (`prompt` / `text`, `negative_prompt`, `profile`,
/// `profile_label`, `model_key`, `supports_negative`, and `warnings`).
pub fn parse_calcifer_rewrite_sse_detailed(body: &str) -> Result<CalciferRewriteSseDone> {
    let mut current_event = String::new();
    let mut accumulated = String::new();
    let mut done_text: Option<String> = None;
    let mut done_negative: Option<String> = None;
    let mut done_profile: Option<String> = None;
    let mut done_profile_label: Option<String> = None;
    let mut done_model_key: Option<String> = None;
    let mut done_supports_negative: Option<bool> = None;
    let mut done_warnings: Vec<String> = Vec::new();

    for raw_line in body.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            current_event.clear();
            continue;
        }
        if line.starts_with(':') {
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
            let record_done = |val: &Value,
                               done_text: &mut Option<String>,
                               done_negative: &mut Option<String>,
                               done_profile: &mut Option<String>,
                               done_profile_label: &mut Option<String>,
                               done_model_key: &mut Option<String>,
                               done_supports_negative: &mut Option<bool>,
                               done_warnings: &mut Vec<String>| {
                if let Some(t) = val
                    .get("prompt")
                    .or_else(|| val.get("text"))
                    .and_then(Value::as_str)
                {
                    *done_text = Some(t.to_owned());
                }
                if let Some(n) = val
                    .get("negative_prompt")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    *done_negative = Some(n.to_owned());
                }
                if let Some(p) = val.get("profile").and_then(Value::as_str) {
                    *done_profile = Some(p.to_owned());
                }
                if let Some(pl) = val.get("profile_label").and_then(Value::as_str) {
                    *done_profile_label = Some(pl.to_owned());
                }
                if let Some(mk) = val
                    .get("model_key")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    *done_model_key = Some(mk.to_owned());
                }
                if let Some(sn) = val.get("supports_negative").and_then(Value::as_bool) {
                    *done_supports_negative = Some(sn);
                }
                if let Some(ws) = val.get("warnings").and_then(Value::as_array) {
                    done_warnings.extend(
                        ws.iter()
                            .filter_map(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned),
                    );
                }
            };
            match current_event.as_str() {
                "error" => {
                    let code = val.get("code").and_then(Value::as_str).unwrap_or("error");
                    let msg = val
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("calcifer rewrite error");
                    return Err(EvalError::Runner(format!(
                        "Calcifer rewrite error ({code}): {msg}"
                    )));
                }
                "delta" => {
                    if let Some(d) = val.get("delta").and_then(Value::as_str) {
                        accumulated.push_str(d);
                    }
                }
                "done" => record_done(
                    &val,
                    &mut done_text,
                    &mut done_negative,
                    &mut done_profile,
                    &mut done_profile_label,
                    &mut done_model_key,
                    &mut done_supports_negative,
                    &mut done_warnings,
                ),
                _ => {
                    if val.get("prompt").is_some() || val.get("text").is_some() {
                        record_done(
                            &val,
                            &mut done_text,
                            &mut done_negative,
                            &mut done_profile,
                            &mut done_profile_label,
                            &mut done_model_key,
                            &mut done_supports_negative,
                            &mut done_warnings,
                        );
                    } else if let Some(d) = val.get("delta").and_then(Value::as_str) {
                        accumulated.push_str(d);
                    }
                }
            }
        }
    }

    let cleaned = match done_text {
        // Trust Calcifer's finalized `done.prompt` verbatim (preserving canonical JSON key order
        // for Ideogram / Fibo-2 instead of re-parsing through BTreeMap-backed `serde_json::Map`).
        Some(prompt_text) => prompt_text.trim().to_owned(),
        None => clean_rewritten_prompt_for_profile(&accumulated, done_profile.as_deref()),
    };
    if cleaned.is_empty() {
        return Err(EvalError::Runner(
            "Calcifer rewrite SSE response produced empty text".into(),
        ));
    }
    Ok(CalciferRewriteSseDone {
        rewritten_prompt: cleaned,
        negative_prompt: done_negative,
        profile_id: done_profile,
        profile_label: done_profile_label,
        model_key: done_model_key,
        supports_negative: done_supports_negative,
        warnings: done_warnings,
    })
}

/// Verify that Calcifer's bound `call` payload (`GET /v1/projects/{id}/assets/{name}?call=true`)
/// actually resolved the corpus item's reference/edit image into the submitted `RunSpec`
/// (`binder.rs` carrying Original's `<ref1>` / `<edit:ref1>` forward even when `enhanced[model_key]`
/// omits angle brackets under `#4612`, plus `pictures` / `first_frame` / img2img `image` slots).
pub fn verify_calcifer_bound_call(
    spec: &ModelSpec,
    item: &PromptExpanderItem,
    call_val: &Value,
) -> std::result::Result<(), String> {
    if item.reference_path().is_none() {
        return Ok(());
    }
    let has_sha256_str = |v: &Value| v.as_str().is_some_and(|s| s.starts_with("sha256:"));
    let has_bound_prompt_ref = |prompt_val: Option<&Value>, require_edit_role: bool| {
        prompt_val
            .and_then(|v| v.get("references"))
            .and_then(Value::as_array)
            .is_some_and(|refs| {
                refs.iter().any(|r| {
                    r.get("file").is_some_and(has_sha256_str)
                        && r.get("type").and_then(Value::as_str) == Some("image")
                        && (!require_edit_role
                            || r.get("role").and_then(Value::as_str) == Some("edit"))
                })
            })
    };

    match spec.reference_style {
        ReferenceStyle::Pictures => {
            let ok = call_val
                .get("pictures")
                .and_then(Value::as_array)
                .is_some_and(|pics| {
                    pics.iter()
                        .any(|p| p.get("image").is_some_and(has_sha256_str))
                });
            if !ok {
                return Err(format!(
                    "expected `pictures[0].image` bound to `sha256:...` for `{}`",
                    spec.target
                ));
            }
        }
        ReferenceStyle::FirstFrame => {
            let ff_ok = call_val.get("first_frame").is_some_and(|v| {
                has_sha256_str(v) || v.get("file").is_some_and(has_sha256_str)
            });
            if !ff_ok {
                return Err(format!(
                    "expected `first_frame` bound to `sha256:...` for `{}`",
                    spec.target
                ));
            }
            if spec.prompt_style == PromptStyle::Beats
                && !has_bound_prompt_ref(
                    call_val.get("summary"),
                    item.track == EvalTrack::ImageEdit,
                )
            {
                return Err(format!(
                    "expected `summary.references` bound to `sha256:...` for `{}`",
                    spec.target
                ));
            }
        }
        ReferenceStyle::InlineReferences => {
            if item.track == EvalTrack::ImageEdit && spec.edit_use_img2img {
                let img_ok = call_val.get("image").is_some_and(|v| {
                    has_sha256_str(v) || v.get("file").is_some_and(has_sha256_str)
                });
                if !img_ok {
                    return Err(format!(
                        "expected img2img `image` slot bound to `sha256:...` for `{}`",
                        spec.target
                    ));
                }
            } else {
                let prompt_field = resolve_prompt_field_for_box(spec);
                let require_edit = item.track == EvalTrack::ImageEdit;
                if !has_bound_prompt_ref(call_val.get(prompt_field), require_edit) {
                    return Err(format!(
                        "expected `{prompt_field}.references` with `type: \"image\"`{} and `sha256:...` file for `{}`",
                        if require_edit {
                            ", `role: \"edit\"`"
                        } else {
                            ""
                        },
                        spec.target
                    ));
                }
            }
        }
        ReferenceStyle::Img2Img => {
            if item.track == EvalTrack::ImageEdit && spec.edit_use_img2img {
                let img_ok = call_val.get("image").is_some_and(|v| {
                    has_sha256_str(v) || v.get("file").is_some_and(has_sha256_str)
                });
                if !img_ok {
                    return Err(format!(
                        "expected img2img `image` slot bound to `sha256:...` for `{}`",
                        spec.target
                    ));
                }
            }
        }
        ReferenceStyle::VideoInput => {}
    }

    Ok(())
}

/// Live Calcifer HTTP client driving BOTH `POST /v1/projects/{id}/rewrite` SSE prompt rewriting
/// and real Calcifer project asset/box binding (`binder.rs`) + execution (`POST /v1/projects/{id}/runs`).
#[derive(Debug, Clone)]
pub struct CalciferRewriteHttpClient {
    pub calcifer_url: String,
    pub project_id: String,
    pub bearer_token: Option<String>,
    pub timeout_secs: u64,
    label: String,
}

impl CalciferRewriteHttpClient {
    /// Construct a Calcifer HTTP client for a known base URL and project ID.
    pub fn new(calcifer_url: impl Into<String>, project_id: impl Into<String>) -> Self {
        let calcifer_url = calcifer_url.into().trim_end_matches('/').to_owned();
        let project_id = project_id.into().trim().to_owned();
        let label = format!("calcifer-rewrite:{calcifer_url}/v1/projects/{project_id}/rewrite");
        Self {
            calcifer_url,
            project_id,
            bearer_token: None,
            timeout_secs: 180,
            label,
        }
    }

    /// Attach a Calcifer loopback bearer token from `calcifer.lock.holder` or `--calcifer-token`.
    pub fn with_bearer_token(mut self, token: impl Into<String>) -> Self {
        let tok = token.into().trim().to_owned();
        self.bearer_token = (!tok.is_empty()).then_some(tok);
        self
    }

    /// Override per-request HTTP/render timeout in seconds.
    pub fn with_timeout_secs(mut self, timeout_secs: u64) -> Self {
        self.timeout_secs = timeout_secs.max(1);
        self
    }

    /// Connect to a live Calcifer daemon (`calcifer_url` or auto-discovered from `calcifer.lock.holder`),
    /// verify `/v1/status` health, validate `project_dir`, and resolve or create the project ID on
    /// Calcifer (using `calcifer_project` when specified or `GET /v1/projects/{path}/address` +
    /// `POST /v1/projects`). Fails loudly when Calcifer is unreachable or unauthenticated.
    pub fn connect(
        calcifer_url: Option<&str>,
        calcifer_project: Option<&str>,
        calcifer_token: Option<&str>,
        project_dir: &Path,
        cozy_bin: &str,
        timeout_secs: u64,
    ) -> Result<Self> {
        ensure_isolated_project(project_dir, cozy_bin, true)?;
        let canonical_dir = crate::runner::resolve_canonical_with_missing_tail(project_dir)?;

        let holders = collect_live_calcifer_holders();
        let (base_url, token) = match calcifer_url.map(str::trim).filter(|s| !s.is_empty()) {
            Some(explicit_url) => {
                let clean = explicit_url.trim_end_matches('/').to_owned();
                let tok = resolve_token_for_calcifer_url(&clean, calcifer_token, &holders);
                (clean, tok)
            }
            None => {
                let Some(holder) = holders.into_iter().next() else {
                    return Err(EvalError::Config(
                        "live `cozy-eval prompt-expander` requires a running Calcifer daemon (`calcifer.lock` not found or stale). Start Calcifer (e.g. `cozy open` or `cozy daemon`) or pass `--calcifer-url http://127.0.0.1:<port>` with `--calcifer-token`.".into(),
                    ));
                };
                let url = format!("http://{}", holder.address);
                let tok = calcifer_token
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .unwrap_or(holder.token);
                (url, Some(tok))
            }
        };

        let explicit_proj = calcifer_project
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let timeout = Duration::from_secs(timeout_secs.clamp(5, 180));
        let base_clone = base_url.clone();
        let token_clone = token.clone();
        let dir_clone = canonical_dir.clone();

        let project_id = run_calcifer_async(async move {
            let http = build_calcifer_http_client(timeout)?;
            let status_url = format!("{base_clone}/v1/status");
            let status_resp = apply_calcifer_headers(
                http.get(&status_url),
                token_clone.as_deref(),
                None,
            )
            .send()
            .await
            .map_err(|e| {
                EvalError::Config(format!(
                    "cannot reach Calcifer at {status_url}: {e} (is Calcifer running? Pass `--calcifer-url` / `--calcifer-token` if needed)"
                ))
            })?;
            let status_code = status_resp.status();
            let status_body = status_resp.text().await.unwrap_or_default();
            if !status_code.is_success() {
                return Err(EvalError::Config(format!(
                    "Calcifer health probe GET {status_url} returned {status_code}: {}",
                    extract_calcifer_error_message(&status_body)
                )));
            }

            if let Some(proj_id) = explicit_proj {
                let encoded = percent_encode_path_segment(&proj_id);
                let addr_url = format!("{base_clone}/v1/projects/{encoded}/address");
                let addr_resp = apply_calcifer_headers(
                    http.get(&addr_url),
                    token_clone.as_deref(),
                    None,
                )
                .send()
                .await
                .map_err(|e| {
                    EvalError::Config(format!("Calcifer GET {addr_url} failed: {e}"))
                })?;
                let code = addr_resp.status();
                let body = addr_resp.text().await.unwrap_or_default();
                if !code.is_success() {
                    return Err(EvalError::Config(format!(
                        "Calcifer project `{proj_id}` lookup GET {addr_url} returned {code}: {}",
                        extract_calcifer_error_message(&body)
                    )));
                }
                let addr: CalciferProjectAddress = serde_json::from_str(&body).map_err(|e| {
                    EvalError::Runner(format!("invalid Calcifer Address JSON from {addr_url}: {e}"))
                })?;
                if let Some(ref gone) = addr.gone {
                    return Err(EvalError::Config(format!(
                        "Calcifer project `{proj_id}` folder is missing on disk ({gone})"
                    )));
                }
                return Ok(addr.id);
            }

            let encoded_path =
                percent_encode_path_segment(&dir_clone.to_string_lossy());
            let addr_url = format!("{base_clone}/v1/projects/{encoded_path}/address");
            let addr_resp =
                apply_calcifer_headers(http.get(&addr_url), token_clone.as_deref(), None)
                    .send()
                    .await
                    .map_err(|e| {
                        EvalError::Runner(format!("Calcifer GET {addr_url} failed: {e}"))
                    })?;
            let addr_status = addr_resp.status();
            let addr_body = addr_resp.text().await.unwrap_or_default();
            if addr_status.is_success() {
                let addr: CalciferProjectAddress =
                    serde_json::from_str(&addr_body).map_err(|e| {
                        EvalError::Runner(format!(
                            "invalid Calcifer Address JSON from {addr_url}: {e}"
                        ))
                    })?;
                if addr.gone.is_none() {
                    return Ok(addr.id);
                }
            } else if addr_status != reqwest::StatusCode::NOT_FOUND {
                return Err(EvalError::Config(format!(
                    "Calcifer GET {addr_url} returned {addr_status}: {}",
                    extract_calcifer_error_message(&addr_body)
                )));
            }

            let open_url = format!("{base_clone}/v1/projects");
            let open_body = CalciferProjectOpen {
                path: dir_clone,
                starter: false,
                unencrypted: true,
                passphrase: None,
            };
            let key = next_idempotency_key("open-project");
            let open_resp = apply_calcifer_headers(
                http.post(&open_url).json(&open_body),
                token_clone.as_deref(),
                Some(&key),
            )
            .send()
            .await
            .map_err(|e| {
                EvalError::Runner(format!("Calcifer POST {open_url} failed: {e}"))
            })?;
            let open_status = open_resp.status();
            let open_text = open_resp.text().await.unwrap_or_default();
            if !open_status.is_success() {
                return Err(EvalError::Runner(format!(
                    "Calcifer POST {open_url} returned {open_status}: {}",
                    extract_calcifer_error_message(&open_text)
                )));
            }
            let opened: CalciferProjectOpened = serde_json::from_str(&open_text).map_err(|e| {
                EvalError::Runner(format!(
                    "invalid Calcifer Opened JSON from {open_url}: {e}"
                ))
            })?;
            Ok(opened.id)
        })?;

        let mut client = Self::new(base_url, project_id).with_timeout_secs(timeout_secs);
        if let Some(tok) = token {
            client = client.with_bearer_token(tok);
        }
        Ok(client)
    }

    /// Stage a local reference or edit image file into this Calcifer project as the asset named
    /// `"ref1"` (`PUT /v1/project-files/sha256:{hex}?project={id}`, `DELETE` any prior `ref1`, then
    /// `POST /v1/projects/{id}/imports`), returning `"sha256:<hex>"` so `collect_rewrite_context`
    /// + `load_vlm_images` and `binder.rs` bind the exact item image.
    pub fn stage_reference_asset_ref1(
        &self,
        path: &Path,
        cached_sha256: Option<&str>,
    ) -> Result<String> {
        self.stage_reference_asset("ref1", path, cached_sha256)
    }

    /// Stage a local reference image file into this Calcifer project under `asset_name`
    /// (e.g. `"ref1"`, `"ref2"`, `"ref3"`), returning `"sha256:<hex>"`.
    pub fn stage_reference_asset(
        &self,
        asset_name: &str,
        path: &Path,
        cached_sha256: Option<&str>,
    ) -> Result<String> {
        let bytes = fs::read(path).map_err(|e| {
            EvalError::Manifest(format!(
                "failed to read reference image {}: {e}",
                path.display()
            ))
        })?;
        let hex = hex::encode(Sha256::digest(&bytes));
        let sha256 = format!("sha256:{hex}");
        if cached_sha256 == Some(sha256.as_str()) {
            return Ok(sha256);
        }

        let base_url = self.calcifer_url.clone();
        let proj = percent_encode_path_segment(&self.project_id);
        let proj_raw = self.project_id.clone();
        let asset_name_owned = asset_name.to_owned();
        let asset_seg = percent_encode_path_segment(asset_name);
        let token = self.bearer_token.clone();
        let timeout = Duration::from_secs(self.timeout_secs.max(30));
        let sha_ret = sha256.clone();

        run_calcifer_async(async move {
            let http = build_calcifer_http_client(timeout)?;

            let get_ref_url = format!("{base_url}/v1/projects/{proj}/assets/{asset_seg}");
            if let Ok(resp) =
                apply_calcifer_headers(http.get(&get_ref_url), token.as_deref(), None)
                    .send()
                    .await
            {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                if status.is_success()
                    && let Ok(av) = serde_json::from_str::<CalciferAssetVersions>(&body)
                    && av.asset.sha256.as_deref() == Some(sha256.as_str())
                    && !av.asset.absent
                {
                    return Ok(sha256);
                }
            }

            let put_url = format!("{base_url}/v1/project-files/{sha256}");
            let put_len = bytes.len() as u64;
            let put_resp = apply_calcifer_headers(
                http.put(&put_url)
                    .query(&[("project", proj_raw.as_str())])
                    .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
                    .header(reqwest::header::CONTENT_LENGTH, put_len)
                    .body(bytes),
                token.as_deref(),
                None,
            )
            .send()
            .await
            .map_err(|e| {
                EvalError::Runner(format!("Calcifer PUT {put_url} failed: {e}"))
            })?;
            let put_status = put_resp.status();
            let put_body = put_resp.text().await.unwrap_or_default();
            if !put_status.is_success() {
                return Err(EvalError::Runner(format!(
                    "Calcifer upload PUT {put_url} returned {put_status}: {}",
                    extract_calcifer_error_message(&put_body)
                )));
            }

            let del_url = format!("{base_url}/v1/projects/{proj}/assets/{asset_seg}");
            let del_key = next_idempotency_key(&format!("del-{asset_name_owned}"));
            let del_resp =
                apply_calcifer_headers(http.delete(&del_url), token.as_deref(), Some(&del_key))
                    .send()
                    .await
                    .map_err(|e| {
                        EvalError::Runner(format!("Calcifer DELETE {del_url} failed: {e}"))
                    })?;
            let del_status = del_resp.status();
            let del_body = del_resp.text().await.unwrap_or_default();
            if !del_status.is_success() && del_status != reqwest::StatusCode::NOT_FOUND {
                return Err(EvalError::Runner(format!(
                    "Calcifer DELETE {del_url} returned {del_status}: {}",
                    extract_calcifer_error_message(&del_body)
                )));
            }

            let import_url = format!("{base_url}/v1/projects/{proj}/imports");
            let import_key = next_idempotency_key(&format!("import-{asset_name_owned}"));
            let import_req = CalciferProjectImport {
                source: sha256,
                name: Some(asset_name_owned),
                at: None,
                description: None,
                exact: true,
                moves: BTreeMap::new(),
                placed: BTreeMap::new(),
            };
            let import_resp = apply_calcifer_headers(
                http.post(&import_url).json(&import_req),
                token.as_deref(),
                Some(&import_key),
            )
            .send()
            .await
            .map_err(|e| {
                EvalError::Runner(format!("Calcifer POST {import_url} failed: {e}"))
            })?;
            let import_status = import_resp.status();
            let import_body = import_resp.text().await.unwrap_or_default();
            if !import_status.is_success() {
                return Err(EvalError::Runner(format!(
                    "Calcifer import POST {import_url} returned {import_status}: {}",
                    extract_calcifer_error_message(&import_body)
                )));
            }

            Ok(sha_ret)
        })
    }

    /// Delete a staged reference asset (e.g. `"ref1"`, `"ref2"`, `"ref3"`) from this Calcifer
    /// project (`DELETE /v1/projects/{id}/assets/{name}`), treating `404 Not Found` as already
    /// absent so cleanup is idempotent.
    pub fn delete_reference_asset(&self, asset_name: &str) -> Result<()> {
        let base_url = self.calcifer_url.clone();
        let proj = percent_encode_path_segment(&self.project_id);
        let asset_name_owned = asset_name.to_owned();
        let asset_seg = percent_encode_path_segment(asset_name);
        let token = self.bearer_token.clone();
        let timeout = Duration::from_secs(self.timeout_secs.max(30));

        run_calcifer_async(async move {
            let http = build_calcifer_http_client(timeout)?;
            let del_url = format!("{base_url}/v1/projects/{proj}/assets/{asset_seg}");
            let del_key = next_idempotency_key(&format!("del-{asset_name_owned}"));
            let del_resp =
                apply_calcifer_headers(http.delete(&del_url), token.as_deref(), Some(&del_key))
                    .send()
                    .await
                    .map_err(|e| {
                        EvalError::Runner(format!("Calcifer DELETE {del_url} failed: {e}"))
                    })?;
            let del_status = del_resp.status();
            let del_body = del_resp.text().await.unwrap_or_default();
            if !del_status.is_success() && del_status != reqwest::StatusCode::NOT_FOUND {
                return Err(EvalError::Runner(format!(
                    "Calcifer DELETE {del_url} returned {del_status}: {}",
                    extract_calcifer_error_message(&del_body)
                )));
            }
            Ok(())
        })
    }

    /// Create an Arm 3 project box (`pe_arm3`) with the draft prompt + `enhanced[model_key]`,
    /// verify real binder resolution via `GET /v1/projects/{id}/assets/{name}?call=true`, run it
    /// via `POST /v1/projects/{id}/runs`, poll for completion, download the rendered artifact via
    /// `GET /v1/projects/{id}/files/{filename}`, write normalized media to `out_media`, and
    /// persist `<item_id>.meta.json`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_arm3_box(
        &self,
        spec: &ModelSpec,
        item: &PromptExpanderItem,
        raw_prompt_for_box: &str,
        rewritten_prompt: &str,
        negative_prompt: Option<&str>,
        model_key: &str,
        expander_label: Option<String>,
        rewrite_latency_ms: Option<u64>,
        contracts: Option<PromptContractChecks>,
        seed: u64,
        cfg: &PromptExpanderConfig,
    ) -> Result<ArmOutcome> {
        self.render_arm3_box_scoped(
            spec,
            item,
            raw_prompt_for_box,
            rewritten_prompt,
            negative_prompt,
            model_key,
            expander_label,
            rewrite_latency_ms,
            contracts,
            seed,
            cfg,
            "pe_arm3",
            None,
        )
    }

    /// Create and render an Arm 3 project box under an explicit `box_name` (e.g. `"pe_arm3_<hash>"`)
    /// referencing item-scoped staged reference assets (`ref_slot_names`) so concurrent `--shard`
    /// runs sharing `--project-dir` never collide on project box or reference asset names.
    #[allow(clippy::too_many_arguments)]
    pub fn render_arm3_box_scoped(
        &self,
        spec: &ModelSpec,
        item: &PromptExpanderItem,
        raw_prompt_for_box: &str,
        rewritten_prompt: &str,
        negative_prompt: Option<&str>,
        model_key: &str,
        expander_label: Option<String>,
        rewrite_latency_ms: Option<u64>,
        contracts: Option<PromptContractChecks>,
        seed: u64,
        cfg: &PromptExpanderConfig,
        requested_box_name: &str,
        ref_slot_names: Option<&[String]>,
    ) -> Result<ArmOutcome> {
        self.render_arm3_box_scoped_with_rewriter(
            spec,
            item,
            raw_prompt_for_box,
            rewritten_prompt,
            negative_prompt,
            model_key,
            expander_label,
            rewrite_latency_ms,
            contracts,
            seed,
            cfg,
            requested_box_name,
            ref_slot_names,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_arm3_box_scoped_with_rewriter(
        &self,
        spec: &ModelSpec,
        item: &PromptExpanderItem,
        raw_prompt_for_box: &str,
        rewritten_prompt: &str,
        negative_prompt: Option<&str>,
        model_key: &str,
        expander_label: Option<String>,
        rewrite_latency_ms: Option<u64>,
        mut contracts: Option<PromptContractChecks>,
        seed: u64,
        cfg: &PromptExpanderConfig,
        requested_box_name: &str,
        ref_slot_names: Option<&[String]>,
        rewriter_name: Option<&str>,
    ) -> Result<ArmOutcome> {
        let is_video = spec.modality == ModelModality::Video;
        let ext = spec.output_extension();
        let out_dir = cfg
            .results_dir
            .join(&spec.name)
            .join(PromptExpanderArm::UniversalQwen4.as_str())
            .join(item.track.as_str());
        let out_media = out_dir.join(format!("{}.{ext}", item.id));
        let meta_path = out_dir.join(format!("{}.meta.json", item.id));
        let req_path = out_dir.join(format!("{}.request.json", item.id));

        let neg_sent = negative_prompt
            .map(str::trim)
            .filter(|s| !s.is_empty() && supports_negative_for_tool(&spec.target))
            .map(str::to_owned);

        let fields = build_calcifer_arm3_box_fields_with_ref_names(
            spec,
            item,
            raw_prompt_for_box,
            rewritten_prompt,
            neg_sent.as_deref(),
            model_key,
            seed,
            cfg.megapixels_override,
            ref_slot_names,
        )?;
        let req_box_name = requested_box_name.to_owned();
        let encoded_req_box = percent_encode_path_segment(&req_box_name);
        let new_asset = CalciferNewAsset {
            tool: spec.target.clone(),
            at: None,
            name: Some(req_box_name.clone()),
            fields,
            exact: false,
            kind: Some(if is_video { "video" } else { "image" }.to_owned()),
            reads: None,
            moves: BTreeMap::new(),
            placed: BTreeMap::new(),
        };

        fs::create_dir_all(&out_dir)?;
        fs::write(&req_path, serde_json::to_string_pretty(&new_asset)? + "\n")?;

        let base_url = self.calcifer_url.clone();
        let proj = percent_encode_path_segment(&self.project_id);
        let token = self.bearer_token.clone();
        let on: Vec<CalciferOn> = cfg
            .machine
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|m| CalciferOn::from(m.to_owned()))
            .into_iter()
            .collect();
        let timeout_secs = cfg.timeout_secs.max(1);
        let spec_owned = spec.clone();
        let item_owned = item.clone();
        let t0 = Instant::now();

        enum BoxPollOutcome {
            Done { filename: String, bytes: Vec<u8> },
            Failed { status: ArmRunStatus, error: String },
        }

        let (poll_res, binder_ref_bound) = run_calcifer_async(async move {
            let http = build_calcifer_http_client(Duration::from_secs(timeout_secs.clamp(30, 180)))?;
            let mut binder_ref_bound: Option<bool> = None;

            let del_url = format!("{base_url}/v1/projects/{proj}/assets/{encoded_req_box}");
            let del_key = next_idempotency_key(&format!("del-{req_box_name}"));
            let del_resp =
                apply_calcifer_headers(http.delete(&del_url), token.as_deref(), Some(&del_key))
                    .send()
                    .await
                    .map_err(|e| {
                        EvalError::Runner(format!("Calcifer DELETE {del_url} failed: {e}"))
                    })?;
            let del_status = del_resp.status();
            let del_body = del_resp.text().await.unwrap_or_default();
            if !del_status.is_success() && del_status != reqwest::StatusCode::NOT_FOUND {
                return Ok((
                    BoxPollOutcome::Failed {
                        status: ArmRunStatus::RenderFailed,
                        error: format!(
                            "Calcifer DELETE {del_url} returned {del_status}: {}",
                            extract_calcifer_error_message(&del_body)
                        ),
                    },
                    binder_ref_bound,
                ));
            }

            let assets_url = format!("{base_url}/v1/projects/{proj}/assets");
            let make_key = next_idempotency_key("make-arm3");
            let make_resp = apply_calcifer_headers(
                http.post(&assets_url).json(&new_asset),
                token.as_deref(),
                Some(&make_key),
            )
            .send()
            .await
            .map_err(|e| {
                EvalError::Runner(format!("Calcifer POST {assets_url} failed: {e}"))
            })?;
            let make_status = make_resp.status();
            let make_body = make_resp.text().await.unwrap_or_default();
            if !make_status.is_success() {
                return Ok((
                    BoxPollOutcome::Failed {
                        status: ArmRunStatus::RenderFailed,
                        error: format!(
                            "Calcifer POST {assets_url} returned {make_status}: {}",
                            extract_calcifer_error_message(&make_body)
                        ),
                    },
                    binder_ref_bound,
                ));
            }
            let made: CalciferAssetMade = serde_json::from_str(&make_body).map_err(|e| {
                EvalError::Runner(format!("invalid Calcifer AssetMade JSON: {e}"))
            })?;
            let box_name = made.name;
            let encoded_box = percent_encode_path_segment(&box_name);

            // Preflight real binder resolution (`binder.rs`) before kicking off GPU render.
            let bind_url = format!("{base_url}/v1/projects/{proj}/assets/{encoded_box}?call=true");
            let bind_resp =
                apply_calcifer_headers(http.get(&bind_url), token.as_deref(), None)
                    .send()
                    .await
                    .map_err(|e| {
                        EvalError::Runner(format!("Calcifer GET {bind_url} failed: {e}"))
                    })?;
            let bind_status = bind_resp.status();
            let bind_body = bind_resp.text().await.unwrap_or_default();
            if !bind_status.is_success() {
                return Ok((
                    BoxPollOutcome::Failed {
                        status: ArmRunStatus::RenderFailed,
                        error: format!(
                            "Calcifer binder check GET {bind_url} returned {bind_status}: {}",
                            extract_calcifer_error_message(&bind_body)
                        ),
                    },
                    binder_ref_bound,
                ));
            }
            let bind_av: CalciferAssetVersions = serde_json::from_str(&bind_body).map_err(|e| {
                EvalError::Runner(format!("invalid Calcifer AssetVersions JSON: {e}"))
            })?;
            let Some(ref bound_call) = bind_av.call else {
                let warn_msg = if bind_av.call_warnings.is_empty() {
                    "Calcifer binder returned no bound call payload".to_owned()
                } else {
                    bind_av.call_warnings.join("; ")
                };
                if item_owned.reference_path().is_some() {
                    binder_ref_bound = Some(false);
                }
                return Ok((
                    BoxPollOutcome::Failed {
                        status: ArmRunStatus::RenderFailed,
                        error: format!("Calcifer box `{box_name}` binder check failed: {warn_msg}"),
                    },
                    binder_ref_bound,
                ));
            };
            if let Err(reason) = verify_calcifer_bound_call(&spec_owned, &item_owned, bound_call) {
                binder_ref_bound = Some(false);
                return Ok((
                    BoxPollOutcome::Failed {
                        status: ArmRunStatus::RenderFailed,
                        error: format!(
                            "Calcifer box `{box_name}` binder preflight failed: {reason}"
                        ),
                    },
                    binder_ref_bound,
                ));
            }
            if item_owned.reference_path().is_some() {
                binder_ref_bound = Some(true);
            }

            let runs_url = format!("{base_url}/v1/projects/{proj}/runs");
            let run_key = next_idempotency_key("run-arm3");
            let run_req = build_arm_calcifer_runs_request(
                PromptExpanderArm::UniversalQwen4,
                vec![box_name.clone()],
                on,
            );
            let run_resp = apply_calcifer_headers(
                http.post(&runs_url).json(&run_req),
                token.as_deref(),
                Some(&run_key),
            )
            .send()
            .await
            .map_err(|e| EvalError::Runner(format!("Calcifer POST {runs_url} failed: {e}")))?;
            let run_status = run_resp.status();
            let run_body = run_resp.text().await.unwrap_or_default();
            if !run_status.is_success() {
                return Ok((
                    BoxPollOutcome::Failed {
                        status: ArmRunStatus::RenderFailed,
                        error: format!(
                            "Calcifer POST {runs_url} returned {run_status}: {}",
                            extract_calcifer_error_message(&run_body)
                        ),
                    },
                    binder_ref_bound,
                ));
            }
            let asked: CalciferRunsAsked = serde_json::from_str(&run_body).map_err(|e| {
                EvalError::Runner(format!("invalid Calcifer Asked JSON from {runs_url}: {e}"))
            })?;
            if let Some(ref board_err) = asked.board.ended.as_ref().and_then(|end| end.error.as_ref())
            {
                return Ok((
                    BoxPollOutcome::Failed {
                        status: ArmRunStatus::RenderFailed,
                        error: format!("Calcifer render error ({}): {}", board_err.code, board_err.message),
                    },
                    binder_ref_bound,
                ));
            }

            let poll_url = format!("{base_url}/v1/projects/{proj}/assets/{encoded_box}");
            let state_url = format!("{base_url}/v1/projects/{proj}");
            let deadline = Instant::now() + Duration::from_secs(timeout_secs);
            let mut idle_misses = 0u32;

            loop {
                let asset_resp =
                    apply_calcifer_headers(http.get(&poll_url), token.as_deref(), None)
                        .send()
                        .await
                        .map_err(|e| {
                            EvalError::Runner(format!("Calcifer GET {poll_url} failed: {e}"))
                        })?;
                let asset_status = asset_resp.status();
                let asset_body = asset_resp.text().await.unwrap_or_default();
                if !asset_status.is_success() {
                    return Ok((
                        BoxPollOutcome::Failed {
                            status: ArmRunStatus::RenderFailed,
                            error: format!(
                                "Calcifer GET {poll_url} returned {asset_status}: {}",
                                extract_calcifer_error_message(&asset_body)
                            ),
                        },
                        binder_ref_bound,
                    ));
                }
                let av: CalciferAssetVersions =
                    serde_json::from_str(&asset_body).map_err(|e| {
                        EvalError::Runner(format!("invalid Calcifer AssetVersions JSON: {e}"))
                    })?;

                if av.asset.versions > 0
                    && !av.asset.absent
                    && let Some(ref rel_path) = av.asset.path
                {
                    let filename = rel_path
                        .strip_prefix("files/")
                        .map(str::to_owned)
                        .or_else(|| {
                            Path::new(rel_path)
                                .file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                        })
                        .ok_or_else(|| {
                            EvalError::Runner(format!(
                                "Calcifer asset `{box_name}` missing file name in `{rel_path}`"
                            ))
                        })?;
                    let encoded_file = percent_encode_path_segment(&filename);
                    let file_url = format!("{base_url}/v1/projects/{proj}/files/{encoded_file}");
                    let dl_resp =
                        apply_calcifer_headers(http.get(&file_url), token.as_deref(), None)
                            .send()
                            .await
                            .map_err(|e| {
                                EvalError::Runner(format!("Calcifer GET {file_url} failed: {e}"))
                            })?;
                    let dl_status = dl_resp.status();
                    if !dl_status.is_success() {
                        let err_txt = dl_resp.text().await.unwrap_or_default();
                        return Ok((
                            BoxPollOutcome::Failed {
                                status: ArmRunStatus::RenderFailed,
                                error: format!(
                                    "Calcifer file download GET {file_url} returned {dl_status}: {}",
                                    extract_calcifer_error_message(&err_txt)
                                ),
                            },
                            binder_ref_bound,
                        ));
                    }
                    let dl_bytes = dl_resp
                        .bytes()
                        .await
                        .map_err(|e| {
                            EvalError::Runner(format!("failed reading {file_url}: {e}"))
                        })?
                        .to_vec();
                    return Ok((
                        BoxPollOutcome::Done {
                            filename,
                            bytes: dl_bytes,
                        },
                        binder_ref_bound,
                    ));
                }

                let still_running = av.asset.standing == CalciferStanding::Making
                    || !av.asset.making.is_empty()
                    || !av.asset.takes.is_empty();
                if let Some(ref err) = av.asset.failure
                    && !still_running
                {
                    return Ok((
                        BoxPollOutcome::Failed {
                            status: ArmRunStatus::RenderFailed,
                            error: format!("Calcifer render failed ({}): {}", err.code, err.message),
                        },
                        binder_ref_bound,
                    ));
                }
                if !still_running && av.asset.versions == 0 {
                    idle_misses = idle_misses.saturating_add(1);
                    if idle_misses >= 4
                        && let Ok(st_resp) =
                            apply_calcifer_headers(http.get(&state_url), token.as_deref(), None)
                                .send()
                                .await
                        && st_resp.status().is_success()
                        && let Ok(st_txt) = st_resp.text().await
                        && let Ok(st) = serde_json::from_str::<CalciferProjectState>(&st_txt)
                        && !st.busy
                        && st.queue.is_empty()
                    {
                        if let Some(unsent) = st.unsent.first() {
                            return Ok((
                                BoxPollOutcome::Failed {
                                    status: ArmRunStatus::RenderFailed,
                                    error: format!(
                                        "Calcifer could not send render ({}): {}",
                                        unsent.code, unsent.message
                                    ),
                                },
                                binder_ref_bound,
                            ));
                        }
                        if !asked.said.is_empty() {
                            let msgs: Vec<&str> =
                                asked.said.iter().map(|s| s.message.as_str()).collect();
                            return Ok((
                                BoxPollOutcome::Failed {
                                    status: ArmRunStatus::RenderFailed,
                                    error: format!("Calcifer render skipped: {}", msgs.join("; ")),
                                },
                                binder_ref_bound,
                            ));
                        }
                        return Ok((
                            BoxPollOutcome::Failed {
                                status: ArmRunStatus::NoOutput,
                                error: format!(
                                    "Calcifer box `{box_name}` became idle with 0 versions ({})",
                                    av.asset.status
                                ),
                            },
                            binder_ref_bound,
                        ));
                    }
                } else {
                    idle_misses = 0;
                }

                if Instant::now() >= deadline {
                    let cancel_url = format!("{base_url}/v1/projects/{proj}/cancel");
                    let cancel_key = next_idempotency_key("cancel-arm3");
                    let _ = apply_calcifer_headers(
                        http.post(&cancel_url).json(&json!({ "names": [box_name] })),
                        token.as_deref(),
                        Some(&cancel_key),
                    )
                    .send()
                    .await;
                    return Ok((
                        BoxPollOutcome::Failed {
                            status: ArmRunStatus::Timeout,
                            error: format!("Calcifer box render timed out after {timeout_secs}s"),
                        },
                        binder_ref_bound,
                    ));
                }

                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        })?;

        if let Some(ref mut c) = contracts
            && let Some(bound) = binder_ref_bound
        {
            c.binder_ref_bound = Some(bound);
            if !bound {
                c.mentions_preserved = false;
            }
        }

        let elapsed_s = round2(t0.elapsed().as_secs_f64());
        let mut status = ArmRunStatus::Ok;
        let mut output_size = None;
        let mut error = String::new();

        match poll_res {
            BoxPollOutcome::Done { filename, bytes } => {
                if is_video {
                    fs::write(&out_media, &bytes)?;
                    if !is_valid_video_file(&out_media) {
                        status = ArmRunStatus::NoOutput;
                        error = "downloaded Calcifer video failed container header check"
                            .to_owned();
                    } else {
                        output_size = probe_video_file(&out_media, 10)
                            .ok()
                            .flatten()
                            .map(|p| [p.width, p.height]);
                    }
                } else {
                    let dl_ext = Path::new(&filename)
                        .extension()
                        .and_then(|e| e.to_str())
                        .filter(|e| e.chars().all(|c| c.is_ascii_alphanumeric()))
                        .unwrap_or("png");
                    let tmp_dir = tempfile::Builder::new()
                        .prefix("cozy_eval_arm3_img_")
                        .tempdir()?;
                    let tmp_file = tmp_dir.path().join(format!("downloaded.{dl_ext}"));
                    fs::write(&tmp_file, &bytes)?;
                    let (w, h, rgb) = decode_image_file_rgb(&tmp_file)?;
                    write_image_rgb(&out_media, &rgb, w, h)?;
                    output_size = Some([w, h]);
                }
            }
            BoxPollOutcome::Failed {
                status: fail_st,
                error: err_msg,
            } => {
                status = fail_st;
                error = err_msg;
            }
        }

        let out_str = out_media.to_string_lossy().into_owned();
        let mut outcome = empty_arm_outcome(
            PromptExpanderArm::UniversalQwen4,
            status,
            rewritten_prompt.to_owned(),
            neg_sent,
            Some(rewritten_prompt.to_owned()),
            expander_label,
            rewrite_latency_ms,
            contracts,
            error,
        );
        outcome.render_elapsed_s = Some(elapsed_s);
        outcome.output_image = (status == ArmRunStatus::Ok && !is_video).then(|| out_str.clone());
        outcome.output_video = (status == ArmRunStatus::Ok && is_video).then_some(out_str);
        outcome.output_size = output_size;

        let rewriter_id = arm3_rewriter_identity(rewriter_name, Some(self));
        let key = arm_key(
            spec,
            item,
            PromptExpanderArm::UniversalQwen4,
            seed,
            cfg,
            rewriter_id.as_deref(),
        )?;
        crate::render_cache::save(
            &meta_path,
            &out_media,
            &key,
            &outcome,
            status == ArmRunStatus::Ok,
        )?;
        Ok(outcome)
    }
}

fn build_calcifer_http_client(timeout: Duration) -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .no_proxy()
        .timeout(timeout)
        .build()
        .map_err(|e| EvalError::Runner(format!("Calcifer HTTP client init failed: {e}")))
}

fn apply_calcifer_headers(
    mut builder: reqwest::RequestBuilder,
    bearer_token: Option<&str>,
    idempotency_key: Option<&str>,
) -> reqwest::RequestBuilder {
    builder = builder.header(CALCIFER_PROCESS_HEADER, std::process::id().to_string());
    if let Some(tok) = bearer_token.map(str::trim).filter(|s| !s.is_empty()) {
        builder = builder.bearer_auth(tok);
    }
    if let Some(key) = idempotency_key {
        builder = builder.header("idempotency-key", key);
    }
    builder
}

fn extract_calcifer_error_message(body: &str) -> String {
    if let Ok(val) = serde_json::from_str::<Value>(body)
        && let Some(msg) = val.get("message").and_then(Value::as_str)
    {
        return msg.to_owned();
    }
    truncate_chars(body.trim(), 300)
}

impl PromptRewriterBackend for CalciferRewriteHttpClient {
    fn name(&self) -> &str {
        &self.label
    }

    fn rewrite(&self, req: &RewriteCallRequest) -> Result<RewriteCallOutput> {
        let proj = percent_encode_path_segment(&self.project_id);
        let url = format!("{}/v1/projects/{proj}/rewrite", self.calcifer_url);
        let body = build_calcifer_rewrite_request_body(req);
        let timeout = Duration::from_secs(self.timeout_secs.max(1));
        let token = self.bearer_token.clone();
        let t0 = Instant::now();

        let raw_sse = run_calcifer_async(async move {
            let client = build_calcifer_http_client(timeout)?;
            let resp = apply_calcifer_headers(
                client
                    .post(&url)
                    .header(reqwest::header::ACCEPT, "text/event-stream")
                    .json(&body),
                token.as_deref(),
                None,
            )
            .send()
            .await
            .map_err(|e| {
                EvalError::Runner(format!("Calcifer rewrite POST {url} failed: {e}"))
            })?;
            let status = resp.status();
            if !status.is_success() {
                let text = resp.text().await.unwrap_or_default();
                return Err(EvalError::Runner(format!(
                    "Calcifer rewrite returned {status}: {}",
                    extract_calcifer_error_message(&text)
                )));
            }

            // Stream SSE chunks cleanly until Calcifer closes the response after `event: done` or `event: error`.
            let mut resp = resp;
            let mut raw = Vec::new();
            while let Some(chunk) = resp.chunk().await.map_err(|e| {
                EvalError::Runner(format!("failed streaming Calcifer rewrite SSE body: {e}"))
            })? {
                raw.extend_from_slice(&chunk);
            }
            Ok(String::from_utf8_lossy(&raw).into_owned())
        })?;

        let latency_ms = t0.elapsed().as_millis() as u64;
        let done = parse_calcifer_rewrite_sse_detailed(&raw_sse)?;
        let fallback_key = calcifer_model_key(&req.tool_target, req.model_override.as_deref());
        let resolved_profile = done.profile_id.unwrap_or_else(|| {
            infer_dry_run_profile_id(
                &req.tool_target,
                req.model_override.as_deref(),
                &req.model_tags,
                req.raw_prompt.to_ascii_lowercase().contains("<edit:"),
            )
        });
        Ok(RewriteCallOutput {
            rewritten_prompt: done.rewritten_prompt,
            negative_prompt: done.negative_prompt,
            latency_ms,
            profile_id: resolved_profile,
            model_key: done.model_key.unwrap_or(fallback_key),
            warnings: done.warnings,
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
    /// Native Strassen DINOv2-I subject preservation similarity (Track 3 Image-Reference / Edit).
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
    /// Additional resolved reference image paths (`ref2`, `ref3`, ...) for multi-reference items.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_reference_images: Vec<String>,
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
    /// Gated DINOv2-I subject preservation similarity (`VLM SC >= 8 && !vlm_cp` when judged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_dinov2_i: Option<f64>,
    /// Semantic compliance mean on `EvalTrack::ImageEdit` (`VLM SC`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gedit_g_sc: Option<f64>,
    /// Gated input-vs-output SSIM preservation on `EvalTrack::ImageEdit` (`VLM SC >= 8 && !vlm_cp`).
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

/// Per-track (`t2i`, `edit`, `ref`, `video`) 3-arm breakdown summary with Bradley-Terry Elo (95% CI),
/// per-track `best_arm` selection, and swap-agreement / position-bias diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackComparisonSummary {
    pub track: EvalTrack,
    pub items_total: usize,
    pub arm_stats: BTreeMap<String, ArmSummaryStats>,
    pub pairwise_matrix: BTreeMap<String, BTreeMap<String, PairwiseStats>>,
    pub elo_ratings: Vec<ArenaModelRating>,
    /// Winning arm selected specifically for this `(model, track)` slice (never global across tracks).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_arm: Option<String>,
    #[serde(default)]
    pub bias_diagnostics: ArenaBiasDiagnostics,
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
    /// Per-`(model, track)` winning arm map (`track -> arm_slug`), selecting independently per track.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub best_arm_by_track: BTreeMap<String, String>,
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
    #[serde(default)]
    pub bias_diagnostics: ArenaBiasDiagnostics,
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
            "SELF-JUDGE WARNING: VLM judge `{vlm_judge}` shares the Qwen4 family with Arm 3 rewriter `{rewriter_backend}`. Use an independent non-Qwen judge (`--vlm-url` with Gemini/Claude/GPT/Gemma-4) or dedicated scorers (`--dinov2-weights`) for unbiased conclusions."
        ));
    }
    None
}

fn summarize_arm(arm: PromptExpanderArm, outcomes: &[(EvalTrack, &ArmOutcome)]) -> ArmSummaryStats {
    let mut rendered = 0usize;
    let mut judged = 0usize;
    let mut scs = Vec::new();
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
    let mut dinov2_is = Vec::new();
    let mut gedit_scs = Vec::new();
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

    let any_vlm_judged = outcomes
        .iter()
        .any(|(_, o)| o.status != ArmRunStatus::NotApplicable && o.vlm.is_some());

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
            overalls.push(vlm.overall);
            if track == EvalTrack::ImageEdit && vlm.sc.is_finite() {
                gedit_scs.push(vlm.sc);
            }
            if vlm.copy_paste_detected {
                copy_paste_count += 1;
            }
        }
        let preservation_ok = passes_preservation_gate(o.vlm.as_ref(), any_vlm_judged);
        if track == EvalTrack::ImageEdit
            && preservation_ok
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
        if preservation_ok && let Some(di) = o.dinov2_i {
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
        mean_dinov2_i: mean_opt(&dinov2_is),
        gedit_g_sc: mean_opt(&gedit_scs).map(round2),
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

/// Select the best arm strictly for one `(model, track)` slice (by Bradley-Terry Elo when pairwise
/// matches exist, falling back to `mean_vlm_sc` when pairwise judging was skipped).
pub fn select_best_arm_for_track(
    arm_stats: &BTreeMap<String, ArmSummaryStats>,
    elo_ratings: &[ArenaModelRating],
) -> Option<String> {
    let has_matches = elo_ratings.iter().any(|r| r.total_matches > 0);
    if has_matches {
        return elo_ratings
            .iter()
            .filter(|r| r.total_matches > 0)
            .max_by(|a, b| {
                let sc_a = arm_stats
                    .get(&a.model)
                    .and_then(|s| s.mean_vlm_sc)
                    .unwrap_or(-1.0);
                let sc_b = arm_stats
                    .get(&b.model)
                    .and_then(|s| s.mean_vlm_sc)
                    .unwrap_or(-1.0);
                a.elo
                    .total_cmp(&b.elo)
                    .then_with(|| sc_a.total_cmp(&sc_b))
                    .then_with(|| a.win_rate.total_cmp(&b.win_rate))
                    .then_with(|| b.model.cmp(&a.model))
            })
            .map(|r| r.model.clone());
    }
    arm_stats
        .iter()
        .filter_map(|(arm, st)| st.mean_vlm_sc.map(|sc| (arm, sc)))
        .max_by(|(arm_a, sc_a), (arm_b, sc_b)| {
            sc_a.total_cmp(sc_b).then_with(|| arm_b.cmp(arm_a))
        })
        .map(|(arm, _)| arm.clone())
}

/// Minimum VLM SC margin (on the 0–10 scale) required before an arm ordering gap can be
/// declared [`OrderingVerdict::Confirmed`].
pub const MIN_CONFIRMED_VLM_SC_MARGIN: f64 = 0.25;

/// Minimum blind pairwise win rate required before an arm ordering gap can be declared
/// [`OrderingVerdict::Confirmed`].
pub const MIN_CONFIRMED_WIN_RATE: f64 = 0.55;

/// Minimum matched items (scored across all active arms) required before an arm ordering can be
/// declared [`OrderingVerdict::Confirmed`].
pub const MIN_CONFIRMED_PAIRED_ITEMS: usize = 5;

fn item_matched_for_arms(rec: &ItemComparisonRecord, has_official_pe: bool) -> bool {
    let a1_ok = rec.arm1_raw.status.has_media() && rec.arm1_raw.vlm.is_some();
    let a3_ok = rec.arm3_universal_qwen4.status.has_media() && rec.arm3_universal_qwen4.vlm.is_some();
    let a2_ok = !has_official_pe
        || (rec.arm2_official_pe.status.has_media() && rec.arm2_official_pe.vlm.is_some());
    a1_ok && a2_ok && a3_ok
}

fn summarize_matched_arms(
    recs: &[&ItemComparisonRecord],
    has_official_pe: bool,
) -> (BTreeMap<String, ArmSummaryStats>, usize) {
    let matched: Vec<&ItemComparisonRecord> = recs
        .iter()
        .copied()
        .filter(|r| item_matched_for_arms(r, has_official_pe))
        .collect();
    let a1: Vec<(EvalTrack, &ArmOutcome)> =
        matched.iter().map(|r| (r.track, &r.arm1_raw)).collect();
    let a2: Vec<(EvalTrack, &ArmOutcome)> = matched
        .iter()
        .map(|r| (r.track, &r.arm2_official_pe))
        .collect();
    let a3: Vec<(EvalTrack, &ArmOutcome)> = matched
        .iter()
        .map(|r| (r.track, &r.arm3_universal_qwen4))
        .collect();
    let mut stats = BTreeMap::new();
    stats.insert(
        PromptExpanderArm::Raw.as_str().to_owned(),
        summarize_arm(PromptExpanderArm::Raw, &a1),
    );
    if has_official_pe {
        stats.insert(
            PromptExpanderArm::OfficialPe.as_str().to_owned(),
            summarize_arm(PromptExpanderArm::OfficialPe, &a2),
        );
    }
    stats.insert(
        PromptExpanderArm::UniversalQwen4.as_str().to_owned(),
        summarize_arm(PromptExpanderArm::UniversalQwen4, &a3),
    );
    (stats, matched.len())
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
        let bias_diagnostics = compute_arena_bias_diagnostics(&track_matches);
        let (pairwise_matrix, elo_ratings) = build_arm_pairwise_matrix(&active_arms, &track_matches)?;
        // Rank arms strictly on the common matched items (never on each arm's own successes only).
        let (matched_stats, matched_count) = summarize_matched_arms(&recs, any_arm2);
        let best_arm = if matched_count > 0 || elo_ratings.iter().any(|r| r.total_matches > 0) {
            select_best_arm_for_track(&matched_stats, &elo_ratings)
        } else {
            None
        };
        out.insert(
            track.as_str().to_owned(),
            TrackComparisonSummary {
                track,
                items_total: recs.len(),
                arm_stats,
                pairwise_matrix,
                elo_ratings,
                best_arm,
                bias_diagnostics,
            },
        );
    }
    Ok(out)
}

#[allow(clippy::type_complexity)]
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
///
/// Requires:
/// - Matched-item arm statistics (arms compared on the same items, never on each arm's own
///   successes only),
/// - Non-trivial margin (`>= MIN_CONFIRMED_VLM_SC_MARGIN` = 0.25 SC, `>= MIN_CONFIRMED_WIN_RATE`
///   = 55% win rate),
/// - Minimum sample count (`>= MIN_CONFIRMED_PAIRED_ITEMS` = 5 matched items) before returning
///   [`OrderingVerdict::Confirmed`].
pub fn evaluate_ordering_verdict(
    has_official_pe: bool,
    arm_stats: &BTreeMap<String, ArmSummaryStats>,
    win_rate_3_vs_2: Option<f64>,
    win_rate_3_vs_1: Option<f64>,
    win_rate_2_vs_1: Option<f64>,
) -> (OrderingVerdict, String) {
    let a1 = arm_stats.get(PromptExpanderArm::Raw.as_str());
    let a2 = arm_stats.get(PromptExpanderArm::OfficialPe.as_str());
    let a3 = arm_stats.get(PromptExpanderArm::UniversalQwen4.as_str());

    let sc1 = a1.and_then(|s| s.mean_vlm_sc);
    let sc2 = a2.and_then(|s| s.mean_vlm_sc);
    let sc3 = a3.and_then(|s| s.mean_vlm_sc);

    let n1 = a1.map_or(0, |s| s.items_judged);
    let n2 = a2.map_or(0, |s| s.items_judged);
    let n3 = a3.map_or(0, |s| s.items_judged);
    let matched_judged = if has_official_pe {
        n1.min(n2).min(n3)
    } else {
        n1.min(n3)
    };
    let unmatched_coverage = if has_official_pe {
        n1 != n2 || n2 != n3
    } else {
        n1 != n3
    };
    let sufficient_sample = matched_judged >= MIN_CONFIRMED_PAIRED_ITEMS;

    let has_pointwise = sc1.is_some() && sc3.is_some() && (!has_official_pe || sc2.is_some());
    let has_pairwise = win_rate_3_vs_1.is_some()
        && (!has_official_pe || (win_rate_3_vs_2.is_some() && win_rate_2_vs_1.is_some()));

    if !has_pointwise && !has_pairwise {
        return (
            OrderingVerdict::Unjudged,
            "No matched VLM pointwise or pairwise scores recorded yet.".to_owned(),
        );
    }

    let cap_note = if unmatched_coverage {
        " [capped: unequal arm coverage]"
    } else if !sufficient_sample {
        " [capped: insufficient matched items for Confirmed]"
    } else {
        ""
    };

    if has_official_pe {
        let pw_confirmed = match (sc1, sc2, sc3) {
            (Some(v1), Some(v2), Some(v3)) => Some(
                (v3 - v2) >= MIN_CONFIRMED_VLM_SC_MARGIN
                    && (v2 - v1) >= MIN_CONFIRMED_VLM_SC_MARGIN,
            ),
            _ => None,
        };
        let pair_confirmed = match (win_rate_3_vs_2, win_rate_2_vs_1, win_rate_3_vs_1) {
            (Some(w32), Some(w21), Some(w31)) => Some(
                w32 >= MIN_CONFIRMED_WIN_RATE
                    && w21 >= MIN_CONFIRMED_WIN_RATE
                    && w31 >= MIN_CONFIRMED_WIN_RATE,
            ),
            _ => None,
        };
        let beats_raw = sc3.zip(sc1).is_some_and(|(v3, v1)| v3 > v1)
            || win_rate_3_vs_1.is_some_and(|w| w > 0.5);

        let raw_verdict = match (pw_confirmed, pair_confirmed) {
            (Some(true), Some(true)) | (Some(true), None) | (None, Some(true)) => {
                if sufficient_sample && !unmatched_coverage {
                    OrderingVerdict::Confirmed
                } else {
                    OrderingVerdict::Partial
                }
            }
            (Some(true), Some(false)) | (Some(false), Some(true)) => OrderingVerdict::Partial,
            _ if beats_raw => OrderingVerdict::Partial,
            _ => OrderingVerdict::Failed,
        };
        let notes = format!(
            "3-arm target `Arm 3 > Arm 2 > Arm 1` (matched n={matched_judged}, min_n={MIN_CONFIRMED_PAIRED_ITEMS}, min_margin={MIN_CONFIRMED_VLM_SC_MARGIN:.2}, min_wr={:.0}%): VLM SC [A1={}, A2={}, A3={}]; Pairwise WR [3v2={}, 3v1={}, 2v1={}].{cap_note}",
            MIN_CONFIRMED_WIN_RATE * 100.0,
            fmt_opt2(sc1),
            fmt_opt2(sc2),
            fmt_opt2(sc3),
            fmt_pct(win_rate_3_vs_2),
            fmt_pct(win_rate_3_vs_1),
            fmt_pct(win_rate_2_vs_1),
        );
        (raw_verdict, notes)
    } else {
        let pw_confirmed = sc3
            .zip(sc1)
            .map(|(v3, v1)| (v3 - v1) >= MIN_CONFIRMED_VLM_SC_MARGIN);
        let pair_confirmed = win_rate_3_vs_1.map(|w| w >= MIN_CONFIRMED_WIN_RATE);
        let beats_raw = sc3.zip(sc1).is_some_and(|(v3, v1)| v3 > v1)
            || win_rate_3_vs_1.is_some_and(|w| w > 0.5);

        let raw_verdict = match (pw_confirmed, pair_confirmed) {
            (Some(true), Some(true)) | (Some(true), None) | (None, Some(true)) => {
                if sufficient_sample && !unmatched_coverage {
                    OrderingVerdict::Confirmed
                } else {
                    OrderingVerdict::Partial
                }
            }
            (Some(true), Some(false)) | (Some(false), Some(true)) => OrderingVerdict::Partial,
            _ if beats_raw => OrderingVerdict::Partial,
            _ => OrderingVerdict::Failed,
        };
        let notes = format!(
            "2-arm target `Arm 3 > Arm 1` (no official PE; matched n={matched_judged}, min_n={MIN_CONFIRMED_PAIRED_ITEMS}, min_margin={MIN_CONFIRMED_VLM_SC_MARGIN:.2}, min_wr={:.0}%): VLM SC [A1={}, A3={}]; Pairwise WR [3v1={}].{cap_note}",
            MIN_CONFIRMED_WIN_RATE * 100.0,
            fmt_opt2(sc1),
            fmt_opt2(sc3),
            fmt_pct(win_rate_3_vs_1),
        );
        (raw_verdict, notes)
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
        let best_arm_by_track: BTreeMap<String, String> = model_by_track
            .iter()
            .filter_map(|(tk, ts)| ts.best_arm.as_ref().map(|arm| (tk.clone(), arm.clone())))
            .collect();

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
        let (matched_arm_stats, matched_count) = summarize_matched_arms(recs, has_official_pe);
        let arm3_dropped = arm_stats
            .get(PromptExpanderArm::UniversalQwen4.as_str())
            .map_or(0, |s| s.items_judged)
            < arm_stats
                .get(PromptExpanderArm::Raw.as_str())
                .map_or(0, |s| s.items_judged);
        let (mut ordering_verdict, mut ordering_notes) =
            evaluate_ordering_verdict(has_official_pe, &matched_arm_stats, wr_32, wr_31, wr_21);
        if arm3_dropped && ordering_verdict == OrderingVerdict::Confirmed {
            ordering_verdict = OrderingVerdict::Partial;
        }
        if matched_count < recs.len() {
            ordering_notes.push_str(&format!(
                " (evaluated strictly on {matched_count}/{} common matched items across active arms)",
                recs.len()
            ));
        }

        models.push(ModelComparisonSummary {
            model: model_name.clone(),
            target,
            has_official_pe,
            official_pe_label: official_pe.map(|p| p.checkpoint_label),
            arm_stats,
            pairwise_matrix,
            elo_ratings,
            by_track: model_by_track,
            best_arm_by_track,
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
    let bias_diagnostics = compute_arena_bias_diagnostics(&all_matches);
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
        let (pe_arm_stats, pe_matched_count) = summarize_matched_arms(&pe_records, true);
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
        let (mut pe_verdict, mut pe_notes) =
            evaluate_ordering_verdict(true, &pe_arm_stats, pe_32, pe_31, pe_21);
        let pe_arm3_judged = pe_records
            .iter()
            .filter(|r| r.arm3_universal_qwen4.vlm.is_some())
            .count();
        let pe_arm1_judged = pe_records.iter().filter(|r| r.arm1_raw.vlm.is_some()).count();
        if pe_arm3_judged < pe_arm1_judged && pe_verdict == OrderingVerdict::Confirmed {
            pe_verdict = OrderingVerdict::Partial;
        }
        if pe_matched_count < pe_records.len() {
            pe_notes.push_str(&format!(
                " (matched {pe_matched_count}/{} 3-arm items)",
                pe_records.len()
            ));
        }

        let has_2arm = records.iter().any(|r| !r.has_official_pe);
        if has_2arm {
            let (all_matched_stats, all_matched_count) =
                summarize_matched_arms(&all_rec_refs, false);
            let (mut all_3v1_verdict, all_3v1_notes) =
                evaluate_ordering_verdict(false, &all_matched_stats, None, ov_31, None);
            let all_a3 = overall_arm_stats
                .get(PromptExpanderArm::UniversalQwen4.as_str())
                .map_or(0, |s| s.items_judged);
            let all_a1 = overall_arm_stats
                .get(PromptExpanderArm::Raw.as_str())
                .map_or(0, |s| s.items_judged);
            if all_a3 < all_a1 && all_3v1_verdict == OrderingVerdict::Confirmed {
                all_3v1_verdict = OrderingVerdict::Partial;
            }
            let combined = match (pe_verdict, all_3v1_verdict) {
                (OrderingVerdict::Confirmed, OrderingVerdict::Confirmed | OrderingVerdict::Unjudged) => {
                    OrderingVerdict::Confirmed
                }
                (OrderingVerdict::Confirmed, OrderingVerdict::Partial | OrderingVerdict::Failed) => {
                    OrderingVerdict::Partial
                }
                (other, _) => other,
            };
            let notes = format!(
                "Matched 3-arm cohort: {pe_notes} All-records check (matched {all_matched_count}/{}): {all_3v1_notes}",
                all_rec_refs.len()
            );
            (combined, notes)
        } else {
            (pe_verdict, pe_notes)
        }
    } else {
        let (all_matched_stats, all_matched_count) = summarize_matched_arms(&all_rec_refs, false);
        let (mut verdict, mut notes) =
            evaluate_ordering_verdict(false, &all_matched_stats, ov_32, ov_31, ov_21);
        let all_a3 = overall_arm_stats
            .get(PromptExpanderArm::UniversalQwen4.as_str())
            .map_or(0, |s| s.items_judged);
        let all_a1 = overall_arm_stats
            .get(PromptExpanderArm::Raw.as_str())
            .map_or(0, |s| s.items_judged);
        if all_a3 < all_a1 && verdict == OrderingVerdict::Confirmed {
            verdict = OrderingVerdict::Partial;
        }
        if all_matched_count < all_rec_refs.len() {
            notes.push_str(&format!(
                " (evaluated strictly on {all_matched_count}/{} common matched items)",
                all_rec_refs.len()
            ));
        }
        (verdict, notes)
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
        bias_diagnostics,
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
    pub calcifer_client: Option<CalciferRewriteHttpClient>,
    pub git_sha: String,
    pub gpu_model: String,
}

impl Default for PromptExpanderConfig {
    fn default() -> Self {
        Self {
            cozy_bin: "cozy".to_owned(),
            project_dir: std::env::temp_dir().join(format!("cozy_eval_pe_p{}", std::process::id())),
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
            calcifer_client: None,
            git_sha: "unknown".to_owned(),
            gpu_model: "unknown".to_owned(),
        }
    }
}

/// Optional native Strassen objective metric scorers for Prompt-Expander benchmarking.
///
/// `dinov2` measures gated subject preservation on Edit / Ref tracks (`VLM SC >= 8 && !vlm_cp`).
#[derive(Default)]
pub struct PromptExpanderScorers<'a> {
    pub dinov2: Option<&'a NativeDinov2Scorer>,
}

/// Build the target-model request JSON payload for a specific `(model, item, arm)` with
/// MiniMax-H3 soundscape/music routing and optional `negative_prompt` injection for tools that
/// support it. Prompt-enhancer selection (`--no-enhance`, `--rewriter native`, `--rewriter qwen4`)
/// is passed via Calcifer CLI/API flags rather than retired model-side payload fields.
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

#[derive(Serialize)]
struct CanonicalArmRenderInput<'a> {
    spec: crate::render_cache::CanonicalModelRenderSpec<'a>,
    official_pe: Option<OfficialPeConfig>,
    item_id: &'a str,
    track: EvalTrack,
    category: &'a str,
    draft_prompt: &'a str,
    aspect_ratio: Option<&'a str>,
    duration_s: Option<u32>,
    expect_audio: bool,
    dialect_tags: &'a [String],
    references: Vec<crate::render_cache::CanonicalMediaRef>,
    arm: PromptExpanderArm,
    seed: u64,
    megapixels_override: Option<f32>,
    lane: Option<&'a str>,
}

pub(crate) fn arm3_rewriter_identity(
    rewriter_name: Option<&str>,
    calcifer_client: Option<&CalciferRewriteHttpClient>,
) -> Option<String> {
    match (rewriter_name, calcifer_client) {
        (Some(rw), Some(client)) => Some(format!(
            "rewriter={rw}|calcifer={}/projects/{}",
            client.calcifer_url, client.project_id
        )),
        (Some(rw), None) => Some(format!("rewriter={rw}")),
        (None, Some(client)) => Some(format!(
            "calcifer={}/projects/{}",
            client.calcifer_url, client.project_id
        )),
        (None, None) => None,
    }
}

pub(crate) fn arm_key(
    spec: &ModelSpec,
    item: &PromptExpanderItem,
    arm: PromptExpanderArm,
    seed: u64,
    cfg: &PromptExpanderConfig,
    rewriter_identity: Option<&str>,
) -> Result<crate::render_cache::ProvenanceKey> {
    let mut references = Vec::new();
    for (idx, rel) in item.all_reference_paths().into_iter().enumerate() {
        let resolved = cfg.datasets_dir.join(rel);
        references.push(crate::render_cache::media_ref(
            format!("ref{}", idx + 1),
            &resolved,
        )?);
    }
    let input_key = crate::render_cache::input_key(CanonicalArmRenderInput {
        spec: crate::render_cache::CanonicalModelRenderSpec::from(spec),
        official_pe: official_pe_for_model(&spec.name),
        item_id: &item.id,
        track: item.track,
        category: &item.category,
        draft_prompt: &item.draft_prompt,
        aspect_ratio: item.aspect_ratio.as_deref(),
        duration_s: item.duration_s,
        expect_audio: item.expect_audio,
        dialect_tags: &item.dialect_tags,
        references,
        arm,
        seed,
        megapixels_override: cfg.megapixels_override,
        lane: cfg.lane.as_deref(),
    })?;
    let arm3_identity = (arm == PromptExpanderArm::UniversalQwen4).then_some(rewriter_identity);
    let runtime_key = crate::render_cache::runtime_key((
        &cfg.git_sha,
        &cfg.machine,
        &cfg.cozy_bin,
        arm3_identity,
    ))?;
    Ok(crate::render_cache::ProvenanceKey {
        input_key,
        runtime_key,
    })
}

pub(crate) fn cached_arm(
    media: &Path,
    meta: &Path,
    key: &crate::render_cache::ProvenanceKey,
    video: bool,
    cfg: &PromptExpanderConfig,
) -> Result<Option<ArmOutcome>> {
    if cfg.dry_run || (cfg.overwrite && !cfg.score_only) || !media.is_file() {
        return Ok(None);
    }
    if let Some(mut cached) =
        crate::render_cache::load::<ArmOutcome>(meta, media, key, cfg.score_only)?
        && cached.status == ArmRunStatus::Ok
        && if video {
            is_valid_video_file(media)
        } else {
            is_valid_image_file(media)
        }
    {
        let path = media.to_string_lossy().into_owned();
        cached.status = ArmRunStatus::SkippedExisting;
        cached.output_image = (!video).then(|| path.clone());
        cached.output_video = video.then_some(path);
        reset_cached_scores_for_rescore(&mut cached);
        return Ok(Some(cached));
    }
    Ok(None)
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

    let key = if cfg.dry_run {
        None
    } else {
        Some(arm_key(spec, item, arm, seed, cfg, None)?)
    };
    if let Some(ref key) = key
        && let Some(cached) = cached_arm(&out_media, &meta_path, key, is_video, cfg)?
    {
        return Ok(cached);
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

    // Pass arm-specific Calcifer enhancer flags (`--no-enhance`, `--rewriter native`,
    // `--rewriter qwen4`) plus `--json` so `cozy run` streams NDJSON including
    // `run.completed -> run.result.prompt` while still downloading exported media into `-o`.
    let cmd = build_arm_cozy_command(
        &resolved_bin,
        spec,
        arm,
        &abs_req,
        tmp_export.path(),
        cfg.machine.as_deref(),
        cfg.lane.as_deref(),
    );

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

    let key = key.expect("non-dry-run arm always computes provenance key");
    crate::render_cache::save(&meta_path, &out_media, &key, &outcome, status == ArmRunStatus::Ok)?;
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

fn load_all_ref_rgbs(rec: &ItemComparisonRecord) -> Result<Vec<RgbImage>> {
    let mut out = Vec::new();
    if let Some(img) = load_ref_rgb(rec.reference_image.as_deref())? {
        out.push(img);
    }
    for extra_path in &rec.extra_reference_images {
        if let Some(img) = load_ref_rgb(Some(extra_path.as_str()))? {
            out.push(img);
        }
    }
    Ok(out)
}

fn score_arm_local(
    item: &PromptExpanderItem,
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
            outcome.copy_paste =
                compute_copy_paste_report(ref_img, &img, &CopyPasteConfig::default()).ok();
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
    references: &[RgbImage],
    first: &ArmOutcome,
    second: &ArmOutcome,
    anon_dir: &Path,
    tag: &str,
    cfg: &PromptExpanderConfig,
) -> Result<Option<VlmRequest>> {
    let mut images = Vec::new();
    let mut videos = Vec::new();
    for (idx, r) in references.iter().enumerate() {
        let id = if references.len() == 1 {
            "ref".to_owned()
        } else {
            format!("ref_{}", idx + 1)
        };
        images.push(VlmImage {
            id,
            image: resize_for_vlm(r, cfg.vlm_max_side)?,
        });
    }
    if is_video {
        for (slot, out) in [("cand_1", first), ("cand_2", second)] {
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
        }
    } else {
        let Some(img_a) = load_arm_rgb(first)? else {
            return Ok(None);
        };
        let Some(img_b) = load_arm_rgb(second)? else {
            return Ok(None);
        };
        let (norm_a, norm_b) = normalize_pair_for_arena(&img_a, &img_b, cfg.vlm_max_side)?;
        images.push(VlmImage {
            id: "cand_1".to_owned(),
            image: norm_a,
        });
        images.push(VlmImage {
            id: "cand_2".to_owned(),
            image: norm_b,
        });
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

    // 1. Batched Pointwise VLM Rubric (VIEScore SC / UnifiedReward / HPSv3 + component scores)
    for chunk in rendered_slots.chunks(chunk_size) {
        let mut active: Vec<(usize, PromptExpanderArm, OwnedVlmMedia, Vec<RgbImage>)> =
            Vec::with_capacity(chunk.len());
        for &(rec_idx, arm) in chunk {
            let rec = &records[rec_idx];
            let outcome = arm_ref(rec, arm);
            let ref_imgs = load_all_ref_rgbs(rec)?;
            if rec.track == EvalTrack::VideoGeneration {
                if let Some(ref vid_str) = outcome.output_video {
                    let vp = PathBuf::from(vid_str);
                    if vp.is_file() {
                        if judge.supports_native_video() {
                            active.push((rec_idx, arm, OwnedVlmMedia::VideoFile(vp), ref_imgs));
                        } else if let Ok(VideoExtractionOutcome::Extracted(data)) =
                            extract_video_data(&vp, &cfg.video_cfg)
                            && !data.keyframes.is_empty()
                        {
                            active.push((
                                rec_idx,
                                arm,
                                OwnedVlmMedia::VideoFrames(data.keyframes),
                                ref_imgs,
                            ));
                        }
                    }
                }
            } else if let Some(img) = load_arm_rgb(outcome)? {
                active.push((rec_idx, arm, OwnedVlmMedia::Image(img), ref_imgs));
            }
        }
        if active.is_empty() {
            continue;
        }
        let batch_items: Vec<VlmBatchItem<'_>> = active
            .iter()
            .map(|(rec_idx, _, media, ref_imgs)| VlmBatchItem {
                item: &metas[*rec_idx].eval_item_raw,
                media: match media {
                    OwnedVlmMedia::Image(img) => VlmBatchMedia::Image(img),
                    OwnedVlmMedia::VideoFrames(frames) => VlmBatchMedia::VideoFrames(frames),
                    OwnedVlmMedia::VideoFile(path) => VlmBatchMedia::VideoFile(path),
                },
                references: ref_imgs.iter().collect(),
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
                let ref_imgs = load_all_ref_rgbs(rec)?;
                let is_video = rec.track == EvalTrack::VideoGeneration;
                let prompt = build_pairwise_prompt_with_refs(
                    eval_item,
                    cfg.vlm_preset,
                    ref_imgs.len(),
                    is_video,
                );
                let out_a = arm_ref(rec, arm_a);
                let out_b = arm_ref(rec, arm_b);
                let Some(fwd) = build_pairwise_vlm_request(
                    backend,
                    &prompt,
                    is_video,
                    &ref_imgs,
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
                        &ref_imgs,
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
        if cfg.calcifer_client.is_none() {
            return Err(EvalError::Config(
                "Arm 3 live mode requires Calcifer (`cfg.calcifer_client`); pass `--calcifer-url` or run a local Calcifer daemon (`calcifer.lock`) rather than bypassing Calcifer.".into(),
            ));
        }
        ensure_isolated_project(&cfg.project_dir, &cfg.cozy_bin, false)?;
    }

    let mut records = Vec::new();
    let mut eval_metas: Vec<RecordEvalMeta<'_>> = Vec::new();
    let sheets_dir = cfg.out_dir.join("blind_sheets");

    // Purge any stale item-scoped project assets (`pe_arm3_<hash>`, `refN_<hash>`) belonging ONLY
    // to this shard's items (left over from an interrupted prior run) without touching assets owned
    // by concurrent `--shard` workers sharing `cfg.project_dir`.
    if !cfg.dry_run
        && !cfg.score_only
        && let Some(ref calcifer) = cfg.calcifer_client
    {
        let mut stale_assets = BTreeSet::new();
        for item in items {
            stale_assets.insert(scoped_arm3_box_name(&item.id));
            let ref_count = item.all_reference_paths().len();
            for slot_idx in 1..=ref_count {
                stale_assets.insert(scoped_ref_asset_name(&item.id, slot_idx));
            }
        }
        for asset_name in stale_assets {
            if let Err(err) = calcifer.delete_reference_asset(&asset_name) {
                eprintln!(
                    "warning: failed purging pre-existing project asset `{asset_name}`: {err}"
                );
            }
        }
    }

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
            let all_refs_resolved: Vec<(String, PathBuf)> = item
                .all_reference_paths()
                .into_iter()
                .enumerate()
                .map(|(idx, rel)| {
                    let p = Path::new(rel);
                    let full = if p.is_absolute() {
                        p.to_path_buf()
                    } else {
                        cfg.datasets_dir.join(p)
                    };
                    (scoped_ref_asset_name(&item.id, idx + 1), full)
                })
                .collect();
            let ref_path_resolved = all_refs_resolved.first().map(|(_, p)| p.clone());

            if !cfg.dry_run
                && let Some((slot_name, missing_path)) =
                    all_refs_resolved.iter().find(|(_, rp)| !rp.is_file())
            {
                if cfg.strict_refs {
                    return Err(EvalError::Manifest(format!(
                        "missing reference image `{slot_name}` for item `{}` at {} (pass --datasets-dir or --dataset)",
                        item.id,
                        missing_path.display()
                    )));
                }
                eprintln!(
                    "warning: skipping `{}` on `{}` — reference image `{slot_name}` missing at {}",
                    item.id,
                    spec.name,
                    missing_path.display()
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

            // --- Arm 3: Calcifer `POST /v1/projects/{id}/rewrite` + real project-box binder & run ---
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
            let has_refs = !all_refs_resolved.is_empty();
            let raw_prompt_for_calcifer = normalize_raw_prompt_for_model(spec, item);
            let dry_profile_id = infer_dry_run_profile_id(
                &spec.target,
                model_override.as_deref(),
                &model_tags,
                has_edit,
            );

            // Check if Arm 3 already has a cached rendered output + metadata so we avoid redundant
            // Calcifer rewrites and renders on resume or in `--score-only` mode.
            let arm3_out_dir = cfg
                .results_dir
                .join(&spec.name)
                .join(PromptExpanderArm::UniversalQwen4.as_str())
                .join(item.track.as_str());
            let arm3_media = arm3_out_dir.join(format!("{}.{}", item.id, spec.output_extension()));
            let arm3_meta = arm3_out_dir.join(format!("{}.meta.json", item.id));
            let arm3_rewriter_id = arm3_rewriter_identity(
                rewriter.map(PromptRewriterBackend::name),
                cfg.calcifer_client.as_ref(),
            );
            let arm3_key = if cfg.dry_run {
                None
            } else {
                Some(arm_key(
                    spec,
                    item,
                    PromptExpanderArm::UniversalQwen4,
                    seed,
                    cfg,
                    arm3_rewriter_id.as_deref(),
                )?)
            };
            let mut arm3 = if let Some(ref key) = arm3_key
                && let Some(cached) = cached_arm(
                    &arm3_media,
                    &arm3_meta,
                    key,
                    spec.modality == ModelModality::Video,
                    cfg,
                )?
            {
                cached
            } else if cfg.score_only {
                empty_arm_outcome(
                    PromptExpanderArm::UniversalQwen4,
                    ArmRunStatus::NoOutput,
                    raw_prompt_for_calcifer.clone(),
                    None,
                    None,
                    Some(format!("calcifer:{dry_profile_id}")),
                    None,
                    None,
                    format!("score-only: missing cached media at {}", arm3_media.display()),
                )
            } else if cfg.dry_run {
                let dry_label = format!("calcifer:{dry_profile_id}");
                execute_render_arm(
                    spec,
                    item,
                    PromptExpanderArm::UniversalQwen4,
                    &format!("[DRY-RUN REWRITE via {dry_profile_id}] {raw_prompt_for_calcifer}"),
                    None,
                    Some(format!("[DRY-RUN profile={dry_profile_id}]")),
                    Some(dry_label),
                    Some(0),
                    Some(check_prompt_contracts(
                        &raw_prompt_for_calcifer,
                        &raw_prompt_for_calcifer,
                        &dry_profile_id,
                        has_refs,
                    )),
                    seed,
                    cfg,
                )?
            } else if let Some(ref calcifer) = cfg.calcifer_client {
                let scoped_prompt_for_calcifer = scope_prompt_ref_mentions(
                    &raw_prompt_for_calcifer,
                    &item.id,
                    all_refs_resolved.len(),
                );
                let arm3_box_name = scoped_arm3_box_name(&item.id);
                let mut staged_ok: Result<()> = Ok(());
                let mut staged_slots: Vec<String> = Vec::with_capacity(all_refs_resolved.len());
                for (slot_name, rp) in &all_refs_resolved {
                    if !rp.is_file() {
                        continue;
                    }
                    match calcifer.stage_reference_asset(slot_name, rp, None) {
                        Ok(_sha) => {
                            staged_slots.push(slot_name.clone());
                        }
                        Err(e) => {
                            staged_ok = Err(e);
                            break;
                        }
                    }
                }

                let mut box_attempted = false;
                let arm3_outcome = if let Err(e) = staged_ok {
                    empty_arm_outcome(
                        PromptExpanderArm::UniversalQwen4,
                        ArmRunStatus::RewriteFailed,
                        String::new(),
                        None,
                        None,
                        Some(format!("calcifer:{dry_profile_id}")),
                        None,
                        None,
                        format!("failed staging project reference asset: {e}"),
                    )
                } else {
                    let rw_req = RewriteCallRequest {
                        tool_target: spec.target.clone(),
                        model_name: spec.name.clone(),
                        model_override: model_override.clone(),
                        model_tags,
                        prompt_field: resolve_prompt_field_for_box(spec).to_owned(),
                        raw_prompt: scoped_prompt_for_calcifer.clone(),
                        aspect_ratio: item.aspect_ratio.clone(),
                        reference_image: ref_path_resolved.clone(),
                        seed,
                    };
                    let rw_result = match rewriter {
                        Some(rw) => rw.rewrite(&rw_req),
                        None => calcifer.rewrite(&rw_req),
                    };
                    match rw_result {
                        Ok(out) => {
                            let contracts = check_prompt_contracts(
                                &scoped_prompt_for_calcifer,
                                &out.rewritten_prompt,
                                &out.profile_id,
                                has_refs,
                            );
                            let model_key = if out.model_key.trim().is_empty() {
                                calcifer_model_key(&spec.target, model_override.as_deref())
                            } else {
                                out.model_key.clone()
                            };
                            let expander_label = Some(format!("calcifer:{}", out.profile_id));
                            box_attempted = true;
                            match calcifer.render_arm3_box_scoped_with_rewriter(
                                spec,
                                item,
                                &scoped_prompt_for_calcifer,
                                &out.rewritten_prompt,
                                out.negative_prompt.as_deref(),
                                &model_key,
                                expander_label.clone(),
                                Some(out.latency_ms),
                                Some(contracts.clone()),
                                seed,
                                cfg,
                                &arm3_box_name,
                                Some(&staged_slots),
                                rewriter.map(PromptRewriterBackend::name),
                            ) {
                                Ok(outcome) => outcome,
                                Err(e) => empty_arm_outcome(
                                    PromptExpanderArm::UniversalQwen4,
                                    ArmRunStatus::RenderFailed,
                                    out.rewritten_prompt.clone(),
                                    out.negative_prompt,
                                    Some(out.rewritten_prompt),
                                    expander_label,
                                    Some(out.latency_ms),
                                    Some(contracts),
                                    format!("Calcifer box render failed: {e}"),
                                ),
                            }
                        }
                        Err(e) => empty_arm_outcome(
                            PromptExpanderArm::UniversalQwen4,
                            ArmRunStatus::RewriteFailed,
                            String::new(),
                            None,
                            None,
                            Some(format!("calcifer:{dry_profile_id}")),
                            None,
                            None,
                            e.to_string(),
                        ),
                    }
                };

                // Unstage the item-scoped Arm 3 box and every `refN_<hash>` project asset
                // unconditionally after Arm 3 finishes so concurrent `--shard` runs and subsequent
                // items stay completely isolated with zero lingering project boxes.
                if box_attempted
                    && let Err(err) = calcifer.delete_reference_asset(&arm3_box_name)
                {
                    eprintln!(
                        "warning: failed unstaging Arm 3 project box `{arm3_box_name}` after Arm 3: {err}"
                    );
                }
                for slot_name in staged_slots.iter().rev() {
                    if let Err(err) = calcifer.delete_reference_asset(slot_name) {
                        eprintln!(
                            "warning: failed unstaging project reference asset `{slot_name}` after Arm 3: {err}"
                        );
                    }
                }
                arm3_outcome
            } else {
                return Err(EvalError::Config(
                    "Arm 3 requires Calcifer (`--calcifer-url` or running Calcifer daemon in `calcifer.lock`)".into(),
                ));
            };

            // --- Local Native Strassen Scoring (Signal, Edit SSIM, DINOv2-I) ---
            if !cfg.dry_run {
                score_arm_local(item, ref_rgb.as_ref(), &mut arm1, scorers, cfg)?;
                if has_official_pe {
                    score_arm_local(item, ref_rgb.as_ref(), &mut arm2, scorers, cfg)?;
                }
                score_arm_local(item, ref_rgb.as_ref(), &mut arm3, scorers, cfg)?;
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

            let extra_reference_images: Vec<String> = all_refs_resolved
                .iter()
                .skip(1)
                .map(|(_, p)| p.to_string_lossy().into_owned())
                .collect();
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
                extra_reference_images,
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
    } else if cfg.dry_run {
        "dry-run"
    } else if let Some(rw) = rewriter {
        rw.name()
    } else if let Some(ref cal) = cfg.calcifer_client {
        cal.name()
    } else {
        "dry-run"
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
        format!(
            "- **Arena Swap Diagnostics:** agreement=`{:.1}%` (`{}/{}`) | pos1-bias=`{}` | pos2-bias=`{}` | one-sided-ties=`{}`",
            report.bias_diagnostics.swap_agreement_rate * 100.0,
            report.bias_diagnostics.swap_agreed_matches,
            report.bias_diagnostics.swap_evaluated_matches,
            report.bias_diagnostics.pos1_bias_count,
            report.bias_diagnostics.pos2_bias_count,
            report.bias_diagnostics.one_sided_tie_count,
        ),
        format!("- **Timestamp (UTC):** `{}`", report.timestamp_utc),
        String::new(),
        "## Overall Arm Summary".to_owned(),
        String::new(),
        "| Arm | Rendered | VLM SC | GenEval | DPG | Absence | OCR Exact / Word | Unsol Text | DINOv2-I (SC>=8) | Edit SC (Gated SSIM) | Mentions / Quotes / JSON | Latency | Copy-Paste |".to_owned(),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned(),
    ]);

    for arm in PromptExpanderArm::all() {
        if let Some(st) = report.overall_arm_stats.get(arm.as_str()) {
            let vlm_str = format!("**{}**", fmt_opt2(st.mean_vlm_sc));
            let ocr_str = format!(
                "{} / {}",
                fmt_pct(st.mean_ocr_exact),
                fmt_pct(st.mean_ocr_word_acc)
            );
            let gedit_str = format!(
                "{} ({})",
                fmt_opt2(st.gedit_g_sc),
                fmt_opt3(st.mean_edit_ssim)
            );
            let contracts_str = format!(
                "{} / {} / {}",
                fmt_pct(st.mention_preservation_rate),
                fmt_pct(st.quote_preservation_rate),
                fmt_pct(st.json_schema_valid_rate)
            );
            lines.push(format!(
                "| **{}** | {}/{} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                arm.short_label(),
                st.items_rendered,
                st.items_total,
                vlm_str,
                fmt_pct(st.mean_geneval_strict),
                fmt_pct(st.mean_dpg_score),
                fmt_pct(st.mean_absence_pass),
                ocr_str,
                fmt_pct(st.unsolicited_text_rate),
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
            let best_label = ts.best_arm.as_deref().unwrap_or("—");
            lines.push(format!(
                "### Track `{track_key}` ({} records | Best Arm: `{best_label}` | Swap Agreement: `{:.1}%`, pos1=`{}`, pos2=`{}`)",
                ts.items_total,
                ts.bias_diagnostics.swap_agreement_rate * 100.0,
                ts.bias_diagnostics.pos1_bias_count,
                ts.bias_diagnostics.pos2_bias_count,
            ));
            lines.push(String::new());
            lines.push("| Arm | Rendered | VLM SC | GenEval | DPG | Absence | OCR Exact | DINOv2-I (SC>=8) | Edit SC | Edit SSIM (SC>=8) | Mentions OK | Elo [95% CI] |".to_owned());
            lines.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned());
            for arm in PromptExpanderArm::all() {
                if let Some(st) = ts.arm_stats.get(arm.as_str()) {
                    let elo_str = ts
                        .elo_ratings
                        .iter()
                        .find(|r| r.model == arm.as_str())
                        .map(fmt_elo_ci)
                        .unwrap_or_else(|| "—".to_owned());
                    lines.push(format!(
                        "| **{}** | {}/{} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                        arm.short_label(),
                        st.items_rendered,
                        st.items_total,
                        fmt_opt2(st.mean_vlm_sc),
                        fmt_pct(st.mean_geneval_strict),
                        fmt_pct(st.mean_dpg_score),
                        fmt_pct(st.mean_absence_pass),
                        fmt_pct(st.mean_ocr_exact),
                        fmt_opt3(st.mean_dinov2_i),
                        fmt_opt2(st.gedit_g_sc),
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
    lines.push("| Model | Mode | Arm 1 SC | Arm 2 SC | Arm 3 SC | A3 GenEval | A3 DPG | A3 Absence | A3 OCR | A3 DINOv2-I (SC>=8) | A3 Edit SSIM (SC>=8) | 3v2 WR | 3v1 WR | 2v1 WR | Best Arm / Track | Arm 3 Latency | Verdict |".to_owned());
    lines.push("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|".to_owned());
    for m in &report.models {
        let s1 = m.arm_stats.get(PromptExpanderArm::Raw.as_str());
        let s2 = m.arm_stats.get(PromptExpanderArm::OfficialPe.as_str());
        let s3 = m.arm_stats.get(PromptExpanderArm::UniversalQwen4.as_str());
        let mode = if m.has_official_pe { "3-arm" } else { "2-arm" };
        let best_by_track = if m.best_arm_by_track.is_empty() {
            "—".to_owned()
        } else {
            m.best_arm_by_track
                .iter()
                .map(|(tk, arm)| format!("{tk}:{arm}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        lines.push(format!(
            "| `{}` | {} | {} | {} | **{}** | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | **{}** |",
            md_cell(&m.model),
            mode,
            fmt_opt2(s1.and_then(|s| s.mean_vlm_sc)),
            fmt_opt2(s2.and_then(|s| s.mean_vlm_sc)),
            fmt_opt2(s3.and_then(|s| s.mean_vlm_sc)),
            fmt_pct(s3.and_then(|s| s.mean_geneval_strict)),
            fmt_pct(s3.and_then(|s| s.mean_dpg_score)),
            fmt_pct(s3.and_then(|s| s.mean_absence_pass)),
            fmt_pct(s3.and_then(|s| s.mean_ocr_exact)),
            fmt_opt3(s3.and_then(|s| s.mean_dinov2_i)),
            fmt_opt3(s3.and_then(|s| s.mean_edit_ssim)),
            fmt_pct(m.win_rate_3_vs_2),
            fmt_pct(m.win_rate_3_vs_1),
            fmt_pct(m.win_rate_2_vs_1),
            md_cell(&best_by_track),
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
            "<span class=\"pill pill-score\">SC {:.1}</span>",
            vlm.sc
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
            let txt = if !c.mention_tokens_leaked.is_empty() {
                "Leaked &lt;tag&gt;!"
            } else if c.binder_ref_bound == Some(false) {
                "Binder Ref Dropped!"
            } else if c.mentions_preserved {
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
    html.push_str("<div class=\"panel reveal-only\"><h2>Overall 3-Arm Summary</h2><table><thead><tr>");
    html.push_str("<th>Arm</th><th>Rendered</th><th>VLM SC</th><th>GenEval</th><th>DPG</th><th>Absence</th><th>OCR Exact/Word</th><th>Unsol Text</th><th>DINOv2-I (SC&gt;=8)</th><th>Edit SC (Gated SSIM)</th><th>Mentions/Quotes/JSON</th><th>Latency</th><th>Copy-Paste</th>");
    html.push_str("</tr></thead><tbody>");
    for arm in PromptExpanderArm::all() {
        if let Some(st) = report.overall_arm_stats.get(arm.as_str()) {
            let vlm_s = fmt_opt2(st.mean_vlm_sc);
            let ocr_s = format!(
                "{} / {}",
                fmt_pct(st.mean_ocr_exact),
                fmt_pct(st.mean_ocr_word_acc)
            );
            let gedit_s = format!(
                "{} ({})",
                fmt_opt2(st.gedit_g_sc),
                fmt_opt3(st.mean_edit_ssim)
            );
            let contracts_s = format!(
                "{} / {} / {}",
                fmt_pct(st.mention_preservation_rate),
                fmt_pct(st.quote_preservation_rate),
                fmt_pct(st.json_schema_valid_rate)
            );
            html.push_str(&format!(
                "<tr><td><strong>{}</strong></td><td>{}/{}</td><td><strong>{}</strong></td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
                escape_html(arm.short_label()),
                st.items_rendered,
                st.items_total,
                escape_html(&vlm_s),
                escape_html(&fmt_pct(st.mean_geneval_strict)),
                escape_html(&fmt_pct(st.mean_dpg_score)),
                escape_html(&fmt_pct(st.mean_absence_pass)),
                escape_html(&ocr_s),
                escape_html(&fmt_pct(st.unsolicited_text_rate)),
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
            let best_label = ts.best_arm.as_deref().unwrap_or("—");
            html.push_str(&format!(
                "<h3>Track <code>{}</code> ({} records · Best Arm: <code>{}</code> · Swap Agreement: {:.1}%, pos1={}, pos2={})</h3><table><thead><tr>",
                escape_html(track_key),
                ts.items_total,
                escape_html(best_label),
                ts.bias_diagnostics.swap_agreement_rate * 100.0,
                ts.bias_diagnostics.pos1_bias_count,
                ts.bias_diagnostics.pos2_bias_count,
            ));
            html.push_str("<th>Arm</th><th>Rendered</th><th>VLM SC</th><th>GenEval</th><th>DPG</th><th>Absence</th><th>OCR Exact</th><th>DINOv2-I (SC&gt;=8)</th><th>Edit SC</th><th>Edit SSIM (SC&gt;=8)</th><th>Mentions OK</th><th>Elo [95% CI]</th>");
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
                        "<tr><td><strong>{}</strong></td><td>{}/{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
                        escape_html(arm.short_label()),
                        st.items_rendered,
                        st.items_total,
                        escape_html(&fmt_opt2(st.mean_vlm_sc)),
                        escape_html(&fmt_pct(st.mean_geneval_strict)),
                        escape_html(&fmt_pct(st.mean_dpg_score)),
                        escape_html(&fmt_pct(st.mean_absence_pass)),
                        escape_html(&fmt_pct(st.mean_ocr_exact)),
                        escape_html(&fmt_opt3(st.mean_dinov2_i)),
                        escape_html(&fmt_opt2(st.gedit_g_sc)),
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
    html.push_str("<th>Model</th><th>Mode</th><th>Official PE</th><th>Arm 1 SC</th><th>Arm 2 SC</th><th>Arm 3 SC</th><th>A3 GenEval</th><th>A3 DPG</th><th>A3 Absence</th><th>A3 OCR</th><th>A3 DINOv2 (SC&gt;=8)</th><th>3v2 WR</th><th>3v1 WR</th><th>2v1 WR</th><th>Best Arm / Track</th><th>Latency</th><th>Verdict</th>");
    html.push_str("</tr></thead><tbody>");
    for m in &report.models {
        let s1 = m.arm_stats.get(PromptExpanderArm::Raw.as_str());
        let s2 = m.arm_stats.get(PromptExpanderArm::OfficialPe.as_str());
        let s3 = m.arm_stats.get(PromptExpanderArm::UniversalQwen4.as_str());
        let best_by_track = if m.best_arm_by_track.is_empty() {
            "—".to_owned()
        } else {
            m.best_arm_by_track
                .iter()
                .map(|(tk, arm)| format!("{tk}:{arm}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        html.push_str(&format!(
            "<tr><td><strong>{}</strong></td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td><strong>{}</strong></td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td><span class=\"badge {}\">{}</span></td></tr>",
            escape_html(&m.model),
            if m.has_official_pe { "3-arm" } else { "2-arm" },
            escape_html(m.official_pe_label.as_deref().unwrap_or("—")),
            escape_html(&fmt_opt2(s1.and_then(|s| s.mean_vlm_sc))),
            escape_html(&fmt_opt2(s2.and_then(|s| s.mean_vlm_sc))),
            escape_html(&fmt_opt2(s3.and_then(|s| s.mean_vlm_sc))),
            escape_html(&fmt_pct(s3.and_then(|s| s.mean_geneval_strict))),
            escape_html(&fmt_pct(s3.and_then(|s| s.mean_dpg_score))),
            escape_html(&fmt_pct(s3.and_then(|s| s.mean_absence_pass))),
            escape_html(&fmt_pct(s3.and_then(|s| s.mean_ocr_exact))),
            escape_html(&fmt_opt3(s3.and_then(|s| s.mean_dinov2_i))),
            escape_html(&fmt_pct(m.win_rate_3_vs_2)),
            escape_html(&fmt_pct(m.win_rate_3_vs_1)),
            escape_html(&fmt_pct(m.win_rate_2_vs_1)),
            escape_html(&best_by_track),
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

    fn test_prompt_expander_corpus() -> PromptExpanderCorpus {
        let ref_asset = |rel: &str| {
            Some(ReferenceAsset {
                path: Some(rel.to_owned()),
                url: None,
                sha256: None,
                width: None,
                height: None,
            })
        };
        PromptExpanderCorpus {
            schema_version: PROMPT_EXPANDER_SCHEMA_VERSION,
            corpus_name: "test-pe-fixture".to_owned(),
            description: "Minimal inline unit-test fixture".to_owned(),
            items: vec![
                PromptExpanderItem {
                    id: "test_t2i_01".to_owned(),
                    track: EvalTrack::TextToImage,
                    category: "terse_draft".to_owned(),
                    draft_prompt: "rainy neon ramen alley at night".to_owned(),
                    intent_plain: "A rainy neon-lit ramen alley at night.".to_owned(),
                    reference: None,
                    extra_references: Vec::new(),
                    aspect_ratio: Some("1:1".to_owned()),
                    duration_s: None,
                    expect_audio: false,
                    seed: 4201,
                    is_human: false,
                    expect_scene_change: false,
                    expected_text: Vec::new(),
                    expected_checks: vec!["rainy alley".to_owned()],
                    dialect_tags: Vec::new(),
                    dpg_questions: Vec::new(),
                    geneval_constraints: Vec::new(),
                    absence_checks: Vec::new(),
                    forbid_unsolicited_text: false,
                },
                PromptExpanderItem {
                    id: "test_edit_01".to_owned(),
                    track: EvalTrack::ImageEdit,
                    category: "image_edit".to_owned(),
                    draft_prompt: "replace the background of <edit:ref1> with a sunset ocean beach"
                        .to_owned(),
                    intent_plain: "Keep subject and replace background with a sunset ocean beach."
                        .to_owned(),
                    reference: ref_asset("images/ref/sample.png"),
                    extra_references: Vec::new(),
                    aspect_ratio: Some("3:4".to_owned()),
                    duration_s: None,
                    expect_audio: false,
                    seed: 4213,
                    is_human: true,
                    expect_scene_change: true,
                    expected_text: Vec::new(),
                    expected_checks: vec!["sunset beach background".to_owned()],
                    dialect_tags: Vec::new(),
                    dpg_questions: Vec::new(),
                    geneval_constraints: Vec::new(),
                    absence_checks: Vec::new(),
                    forbid_unsolicited_text: false,
                },
                PromptExpanderItem {
                    id: "test_ref_01".to_owned(),
                    track: EvalTrack::ReferenceIdentity,
                    category: "portrait_identity".to_owned(),
                    draft_prompt: "<ref1> reading a book in a sunlit library".to_owned(),
                    intent_plain: "The reference subject reading a book in a sunlit library."
                        .to_owned(),
                    reference: ref_asset("images/ref/sample.png"),
                    extra_references: Vec::new(),
                    aspect_ratio: Some("3:4".to_owned()),
                    duration_s: None,
                    expect_audio: false,
                    seed: 4214,
                    is_human: true,
                    expect_scene_change: true,
                    expected_text: Vec::new(),
                    expected_checks: vec!["sunlit library".to_owned()],
                    dialect_tags: Vec::new(),
                    dpg_questions: Vec::new(),
                    geneval_constraints: Vec::new(),
                    absence_checks: Vec::new(),
                    forbid_unsolicited_text: false,
                },
                PromptExpanderItem {
                    id: "test_video_01".to_owned(),
                    track: EvalTrack::VideoGeneration,
                    category: "video_motion_audio".to_owned(),
                    draft_prompt: "<ref1> walking along a windy ocean cliff at golden hour"
                        .to_owned(),
                    intent_plain: "The reference subject walking along a windy cliff with waves."
                        .to_owned(),
                    reference: ref_asset("images/ref/sample.png"),
                    extra_references: Vec::new(),
                    aspect_ratio: Some("16:9".to_owned()),
                    duration_s: Some(5),
                    expect_audio: true,
                    seed: 4218,
                    is_human: true,
                    expect_scene_change: true,
                    expected_text: Vec::new(),
                    expected_checks: vec!["windy cliff motion".to_owned()],
                    dialect_tags: Vec::new(),
                    dpg_questions: Vec::new(),
                    geneval_constraints: Vec::new(),
                    absence_checks: Vec::new(),
                    forbid_unsolicited_text: false,
                },
            ],
        }
    }

    struct MockRewriter {
        response: String,
    }

    impl PromptRewriterBackend for MockRewriter {
        fn name(&self) -> &str {
            "mock-qwen4-35b"
        }

        fn rewrite(&self, req: &RewriteCallRequest) -> Result<RewriteCallOutput> {
            let profile_id = infer_dry_run_profile_id(
                &req.tool_target,
                req.model_override.as_deref(),
                &req.model_tags,
                req.raw_prompt.to_ascii_lowercase().contains("<edit:"),
            );
            Ok(RewriteCallOutput {
                rewritten_prompt: self.response.clone(),
                negative_prompt: None,
                latency_ms: 420,
                profile_id,
                model_key: calcifer_model_key(&req.tool_target, req.model_override.as_deref()),
                warnings: Vec::new(),
                raw_response: self.response.clone(),
            })
        }
    }

    #[test]
    fn corpus_validation_and_deterministic_sharding_work() {
        let corpus = test_prompt_expander_corpus();
        corpus.validate().expect("fixture corpus must validate");

        // Invalid shard specs rejected cleanly
        assert!(parse_shard_spec("0/4").is_err());
        assert!(parse_shard_spec("5/4").is_err());
        assert!(parse_shard_spec("1/0").is_err());
        assert!(parse_shard_spec("bad").is_err());

        // Deterministic sharding covers all 4 items with zero overlap
        let all_refs: Vec<&PromptExpanderItem> = corpus.items.iter().collect();
        let mut combined = Vec::new();
        for shard_idx in 1..=4 {
            let (s, t) = parse_shard_spec(&format!("{shard_idx}/4")).unwrap();
            let slice = apply_item_shard(&all_refs, Some((s, t)));
            assert_eq!(slice.len(), 1);
            combined.extend(slice.into_iter().map(|i| i.id.clone()));
        }
        assert_eq!(combined.len(), 4);
        let uniq: BTreeSet<_> = combined.into_iter().collect();
        assert_eq!(uniq.len(), 4);
    }

    #[test]
    fn lineage_inference_json_repair_negative_split_and_pony_prefix_work() {
        // 1. Authoritative `api::guides::infer_lineage` + EOF-brace repair on Fibo-2
        let fibo_profile = infer_dry_run_profile_id("fibo-2/generate", None, &[], false);
        assert_eq!(fibo_profile, "fibo-2");
        assert_eq!(
            infer_dry_run_profile_id("fibo-2/generate", None, &[], true),
            "fibo-2-edit"
        );
        assert_eq!(
            infer_dry_run_profile_id("flux-2/generate", None, &[], false),
            "flux-2"
        );
        assert_eq!(
            infer_dry_run_profile_id("flux-2/generate", None, &[], true),
            "flux-2-edit"
        );
        let repaired = clean_rewritten_prompt_for_profile(
            r#"{"short_description":"red mug on table","objects":[{"description":"mug"}]"#,
            Some(&fibo_profile),
        );
        assert!(serde_json::from_str::<Value>(&repaired).is_ok());

        // 2. Authoritative `supports_negative_for_tool` against `api::builtins`
        assert!(supports_negative_for_tool("fibo-2/generate"));
        assert!(!supports_negative_for_tool("fibo-2/image"));
        assert!(supports_negative_for_tool("hidream-o1/generate"));
        assert!(!supports_negative_for_tool("hidream-o1/generate_turbo"));
        assert!(supports_negative_for_tool("sdxl/generate"));
        assert!(!supports_negative_for_tool("qwen-image-2/generate"));
        assert!(!supports_negative_for_tool("flux-2/generate"));

        // 3. Pony V6 split POSITIVE / NEGATIVE + positive-prefix contract check
        let pony_profile = infer_dry_run_profile_id(
            "sdxl/generate",
            Some("purplesmartai/pony-diffusion-v6-xl@0.1.0"),
            &["dialect-pony".to_owned()],
            false,
        );
        assert_eq!(pony_profile, "dialect-pony");
        let (pos, neg) = parse_split_rewrite_output(
            "POSITIVE:\nscore_9, score_8_up, score_7_up, source_anime, 1girl, cyber samurai\n\nNEGATIVE:\nscore_6, score_5, score_4, worst quality, blurry",
            true,
            Some(&pony_profile),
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

        // 4. Self-judge detector flags Qwen4 judging Qwen4, stays silent for Gemma/Qwen3.6/Gemini
        assert!(detect_self_judge_warning("calcifer-rewrite:http://127.0.0.1:8881", "cozy-run:qwen4/ask@h100").is_some());
        assert!(detect_self_judge_warning("calcifer-rewrite:http://127.0.0.1:8881", "openai-http:google/gemma-4-31b-it").is_none());
        assert!(detect_self_judge_warning("calcifer-rewrite:http://127.0.0.1:8881", "cozy-run:qwen3.6/ask@h100").is_none());

        // 5. `pe-large-n` model preset contains flagship DiTs + Pony V6 & Illustrious (NEVER vanilla sdxl)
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
        // Owner decision (2026-12-18): official native prompt enhancers live in Calcifer and are
        // discovered authoritatively via `api::builtins::tool_of` / `native_rewriter` (never
        // injected as removed model-side `prompt_upsampling` / `magic_prompt` payload fields).
        for m in [
            "minimax-h3-image",
            "p-h3-image",
            "ideogram-4-6",
            "qwen-image-2",
            "qwen-image-2-turbo",
            "fibo-2",
            "fibo-2-turbo",
            "flux.3-klein",
            "flux-3-klein",
            "flux-3-klein-base",
            "ltx-2.5",
            "kandinsky-6",
            "hunyuan-image-3",
            "hunyuan-image-3-base",
        ] {
            let pe = official_pe_for_model(m)
                .unwrap_or_else(|| panic!("expected native official PE for {m}"));
            assert_eq!(pe.rewriter_id, "native", "wrong rewriter_id for {m}");
            assert!(
                !pe.checkpoint_label.trim().is_empty(),
                "missing checkpoint_label for {m}"
            );
            assert!(!pe.slots.is_empty(), "missing native rewriter slots for {m}");
            assert_eq!(official_pe_config_for(m), Some(pe));
        }
        // Models without a declared native PE (including MiniMax H3 video and SDXL) run 2-arm
        // Raw vs Qwen-4 mode.
        for m in [
            "minimax-h3",
            "minimax-h3/generate",
            "sdxl",
            "sdxl/image",
            "sdxl-pony",
            "flux-2",
            "flux-2-klein-4b",
            "flux-2-klein-9b",
            "moss-image",
            "anima",
            "ltx-2.5/retake",
            "kandinsky-6/upscale",
            "hunyuan-image-3/think",
        ] {
            assert!(
                official_pe_for_model(m).is_none(),
                "{m} should run in 2-arm mode (no native PE)"
            );
        }

        // Verify model request payloads NEVER inject retired `prompt_upsampling` / `magic_prompt`
        // fields while still preserving `negative_prompt` on tools that accept it.
        let catalog = prompt_expander_model_catalog();
        let fibo = catalog.iter().find(|m| m.name == "fibo-2").unwrap();
        let corpus = test_prompt_expander_corpus();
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
        for p in [&p1, &p2, &p3] {
            assert!(p.get("prompt_upsampling").is_none());
            assert!(p.get("magic_prompt").is_none());
        }
        assert_eq!(p3["negative_prompt"], json!("watermark, blurry text"));
    }

    #[test]
    fn arm_cli_args_calcifer_runs_and_native_capability_match_owner_decision_2026_12_18() {
        let catalog = prompt_expander_model_catalog();

        // Native-capable image tools vs 2-arm tools (MiniMax H3 video + SDXL).
        for (model_name, expect_native) in [
            ("minimax-h3-image", true),
            ("p-h3-image", true),
            ("ideogram-4-6", true),
            ("qwen-image-2", true),
            ("minimax-h3", false),
            ("sdxl", false),
        ] {
            let spec = catalog
                .iter()
                .find(|m| m.name == model_name)
                .unwrap_or_else(|| panic!("model `{model_name}` missing from catalog"));
            assert_eq!(
                official_pe_config_for(&spec.name).is_some(),
                expect_native,
                "native PE capability mismatch for `{model_name}`"
            );
            assert_eq!(
                official_pe_config_for(&spec.target).is_some(),
                expect_native,
                "native PE capability mismatch for target `{}`",
                spec.target
            );

            // Arm 1 (`arm1_raw`): `--no-enhance` on CLI, `no_enhance: true, rewriter: Some("off")` on CalciferRunsRequest.
            let cmd1 = build_arm_cozy_command(
                "cozy",
                spec,
                PromptExpanderArm::Raw,
                Path::new("/tmp/req.json"),
                Path::new("/tmp/out"),
                None,
                None,
            );
            assert!(
                cmd1.iter().any(|a| a == "--no-enhance"),
                "Arm 1 CLI for `{model_name}` must pass `--no-enhance`: {cmd1:?}"
            );
            assert!(
                !cmd1.iter().any(|a| a == "--rewriter"),
                "Arm 1 CLI for `{model_name}` must not pass `--rewriter`: {cmd1:?}"
            );
            let run1 = build_arm_calcifer_runs_request(
                PromptExpanderArm::Raw,
                vec!["box_1".to_owned()],
                Vec::new(),
            );
            assert!(run1.no_enhance);
            assert_eq!(run1.rewriter.as_deref(), Some("off"));

            // Arm 2 (`arm2_official_pe`): `--rewriter native` on CLI, `no_enhance: false, rewriter: Some("native")` on CalciferRunsRequest.
            let cmd2 = build_arm_cozy_command(
                "cozy",
                spec,
                PromptExpanderArm::OfficialPe,
                Path::new("/tmp/req.json"),
                Path::new("/tmp/out"),
                None,
                None,
            );
            assert!(
                cmd2.windows(2).any(|w| w == ["--rewriter", "native"]),
                "Arm 2 CLI for `{model_name}` must pass `--rewriter native`: {cmd2:?}"
            );
            assert!(!cmd2.iter().any(|a| a == "--no-enhance"));
            let run2 = build_arm_calcifer_runs_request(
                PromptExpanderArm::OfficialPe,
                vec!["box_1".to_owned()],
                Vec::new(),
            );
            assert!(!run2.no_enhance);
            assert_eq!(run2.rewriter.as_deref(), Some("native"));

            // Arm 3 (`arm3_universal_qwen4`): `--rewriter qwen4` on CLI, `no_enhance: false, rewriter: Some("qwen4")` on CalciferRunsRequest.
            let cmd3 = build_arm_cozy_command(
                "cozy",
                spec,
                PromptExpanderArm::UniversalQwen4,
                Path::new("/tmp/req.json"),
                Path::new("/tmp/out"),
                None,
                None,
            );
            assert!(
                cmd3.windows(2).any(|w| w == ["--rewriter", "qwen4"]),
                "Arm 3 CLI for `{model_name}` must pass `--rewriter qwen4`: {cmd3:?}"
            );
            assert!(!cmd3.iter().any(|a| a == "--no-enhance"));
            let run3 = build_arm_calcifer_runs_request(
                PromptExpanderArm::UniversalQwen4,
                vec!["box_1".to_owned()],
                Vec::new(),
            );
            assert!(!run3.no_enhance);
            assert_eq!(run3.rewriter.as_deref(), Some("qwen4"));
        }
    }

    #[test]
    fn contract_checks_verify_mentions_quotes_and_dialects() {
        // 1. Angle-bracket profiles (`minimax-h3`, `minimax-h3-edit`) enforce verbatim `<...>` tokens.
        assert!(profile_preserves_angle_mentions("minimax-h3"));
        assert!(profile_preserves_angle_mentions("minimax-h3-edit"));
        assert!(!profile_preserves_angle_mentions("qwen-image-2-edit"));
        assert!(!profile_preserves_angle_mentions("ideogram-4-6"));

        let raw = "change the jacket on <edit:ref1> with text \"PIXEL PALACE\"";
        let h3_good = "[Shot 1] Keep face of <EDIT:ref1> preserved, replace jacket, neon \"PIXEL PALACE\" sign\noverall_soundscape: Street breeze";
        let h3_ok = check_prompt_contracts(raw, h3_good, "minimax-h3-edit", true);
        assert!(h3_ok.mentions_preserved);
        assert!(h3_ok.mention_tokens_missing.is_empty());
        assert!(h3_ok.mention_tokens_leaked.is_empty());
        assert!(h3_ok.quoted_literals_preserved);

        let h3_bad = "[Shot 1] Keep face of <ref1> preserved, replace jacket, neon \"PIXAL PALACE\" sign";
        let h3_fail = check_prompt_contracts(raw, h3_bad, "minimax-h3-edit", true);
        assert!(!h3_fail.mentions_preserved);
        assert_eq!(h3_fail.mention_tokens_missing, vec!["<edit:ref1>".to_owned()]);
        assert!(!h3_fail.quoted_literals_preserved);
        assert_eq!(
            h3_fail.quoted_literals_missing,
            vec!["PIXEL PALACE".to_owned()]
        );

        // 2. `#4612` non-angle profiles (`qwen-image-2-edit`, `minimax-h3-image-edit`, `fibo-2-edit`,
        // `ideogram-4-6-edit`, `sdxl*`, etc.) strip `<...>` brackets cleanly and rely on `binder.rs`
        // to carry Original's references forward, while flagging any leaked raw `<...>` tokens.
        let qwen_good = "Keep the subject's face and framing in Image 1 preserved, replace jacket with crimson wool, neon \"PIXEL PALACE\" sign";
        let qwen_ok = check_prompt_contracts(raw, qwen_good, "qwen-image-2-edit", true);
        assert!(qwen_ok.mentions_preserved);
        assert!(qwen_ok.mention_tokens_missing.is_empty());
        assert!(qwen_ok.mention_tokens_leaked.is_empty());
        assert!(qwen_ok.quoted_literals_preserved);

        let qwen_leaked = "Keep <ref1> preserved while altering jacket";
        let qwen_bad = check_prompt_contracts(raw, qwen_leaked, "qwen-image-2-edit", true);
        assert!(!qwen_bad.mentions_preserved);
        assert!(qwen_bad.mention_tokens_missing.is_empty());
        assert_eq!(qwen_bad.mention_tokens_leaked, vec!["<ref1>".to_owned()]);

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

        let sse = ": keepalive\r\n\
                   event: delta\r\ndata: {\"delta\":\"hello \"}\r\n\r\n\
                   event: done\r\ndata: {\"text\":\"<think>ok</think>hello world\",\"prompt\":\"hello <edit:ref1> world\",\"negative_prompt\":\"blurry, watermark\",\"profile\":\"qwen-image-2-edit\",\"profile_label\":\"Qwen-Image 2.1 (Edit)\",\"model_key\":\"qwen-image-2/generate\",\"supports_negative\":false,\"warnings\":[\"check\"]}\r\n\r\n";
        let (txt, prof) = parse_calcifer_rewrite_sse(sse).unwrap();
        assert_eq!(txt, "hello <edit:ref1> world");
        assert_eq!(prof.as_deref(), Some("qwen-image-2-edit"));

        let detailed = parse_calcifer_rewrite_sse_detailed(sse).unwrap();
        assert_eq!(detailed.rewritten_prompt, "hello <edit:ref1> world");
        assert_eq!(detailed.negative_prompt.as_deref(), Some("blurry, watermark"));
        assert_eq!(detailed.model_key.as_deref(), Some("qwen-image-2/generate"));
        assert_eq!(detailed.profile_label.as_deref(), Some("Qwen-Image 2.1 (Edit)"));
        assert_eq!(detailed.supports_negative, Some(false));
        assert_eq!(detailed.warnings, vec!["check".to_owned()]);

        let err_sse = "event: error\ndata: {\"code\":\"vlm_down\",\"message\":\"backend offline\"}\n\n";
        assert!(parse_calcifer_rewrite_sse_detailed(err_sse).is_err());

        let (txt2, neg2, prof2) = parse_calcifer_rewrite_sse_full(sse).unwrap();
        assert_eq!(txt2, "hello <edit:ref1> world");
        assert_eq!(neg2.as_deref(), Some("blurry, watermark"));
        assert_eq!(prof2.as_deref(), Some("qwen-image-2-edit"));

        // Preserve canonical key order of `done.prompt` for Ideogram/Fibo-2 JSON instead of
        // re-parsing through BTreeMap-backed `serde_json::Map`.
        let ordered_json = r#"{"short_description":"mug","objects":[],"background_setting":"cafe"}"#;
        let ordered_sse = format!(
            "event: done\ndata: {{\"prompt\":{},\"profile\":\"fibo-2\"}}\n\n",
            serde_json::to_string(ordered_json).unwrap()
        );
        let parsed_ordered = parse_calcifer_rewrite_sse_detailed(&ordered_sse).unwrap();
        assert_eq!(parsed_ordered.rewritten_prompt, ordered_json);
    }

    #[test]
    fn calcifer_rewrite_request_box_fields_and_lock_helpers_work() {
        // 1. `POST /v1/projects/{id}/rewrite` request body includes `field` and `include_images: true`
        let req = RewriteCallRequest {
            tool_target: "qwen-image-2/generate".to_owned(),
            model_name: "qwen-image-2".to_owned(),
            model_override: None,
            model_tags: vec!["tag-a".to_owned()],
            prompt_field: "prompt".to_owned(),
            raw_prompt: "change coat on <edit:ref1> to crimson".to_owned(),
            aspect_ratio: Some("3:4".to_owned()),
            reference_image: Some(PathBuf::from("ref.png")),
            seed: 4214,
        };
        let rw_body = build_calcifer_rewrite_request_body(&req);
        assert_eq!(rw_body["tool"], json!("qwen-image-2/generate"));
        assert_eq!(rw_body["field"], json!("prompt"));
        assert_eq!(rw_body["mode"], json!("auto"));
        assert_eq!(rw_body["include_images"], json!(true));
        assert_eq!(rw_body["aspect_ratio"], json!("3:4"));
        assert_eq!(rw_body["rewriter"], json!("qwen4"));

        // 2. `calcifer_model_key` matches `crates/calcifer/src/rewrite.rs::model_key`
        assert_eq!(
            calcifer_model_key("_/qwen-image-2/generate@0.17.0", None),
            "qwen-image-2/generate"
        );
        assert_eq!(
            calcifer_model_key(
                "sdxl/generate",
                Some("purplesmartai/pony-diffusion-v6-xl@0.1.0"),
            ),
            "sdxl/generate@purplesmartai/pony-diffusion-v6-xl"
        );

        // 3. `build_calcifer_arm3_box_fields` populates Original prompt + `enhanced[model_key]` +
        // real binder slots (never host file paths) + disabled official PE flags.
        let catalog = prompt_expander_model_catalog();
        let corpus = test_prompt_expander_corpus();
        let edit_item = corpus
            .items
            .iter()
            .find(|i| i.id == "test_edit_01")
            .unwrap();
        let qwen = catalog.iter().find(|m| m.name == "qwen-image-2").unwrap();
        let qwen_fields = build_calcifer_arm3_box_fields(
            qwen,
            edit_item,
            &edit_item.draft_prompt,
            "Replace the background of <edit:ref1> with a sunset ocean beach.",
            None,
            "qwen-image-2/generate",
            4213,
            Some(2.0),
        )
        .unwrap();
        assert_eq!(qwen_fields["prompt"], json!(edit_item.draft_prompt));
        assert_eq!(
            qwen_fields["enhanced"]["qwen-image-2/generate"]["prompt"],
            json!("Replace the background of <edit:ref1> with a sunset ocean beach.")
        );
        assert_eq!(qwen_fields["rewriter"], json!("qwen4"));
        assert!(qwen_fields.get("prompt_upsampling").is_none());
        assert_eq!(qwen_fields["megapixels"], json!(2.0));

        // 4. `sdxl-pony` checkpoint override puts `models: {model: {ref}}` + `negative_prompt` inside `enhanced`
        let pony = catalog.iter().find(|m| m.name == "sdxl-pony").unwrap();
        let t2i_item = &corpus.items[0];
        let pony_key = calcifer_model_key(
            &pony.target,
            pony.model_overrides.get("model").map(String::as_str),
        );
        let pony_fields = build_calcifer_arm3_box_fields(
            pony,
            t2i_item,
            &t2i_item.draft_prompt,
            "score_9, score_8_up, score_7_up, cozy ramen alley",
            Some("score_6, score_5, blurry"),
            &pony_key,
            4201,
            None,
        )
        .unwrap();
        assert_eq!(
            pony_fields["models"]["model"]["ref"],
            json!("purplesmartai/pony-diffusion-v6-xl@0.1.0")
        );
        assert_eq!(
            pony_fields["enhanced"][&pony_key]["negative_prompt"],
            json!("score_6, score_5, blurry")
        );

        // 5. `hidream-o1` normalizes `<edit:ref1>` -> `<ref1>` and binds `<ref1>` via `pictures`
        let hidream = catalog.iter().find(|m| m.name == "hidream-o1").unwrap();
        let hidream_raw = normalize_raw_prompt_for_model(hidream, edit_item);
        assert!(hidream_raw.contains("<ref1>"));
        assert!(!hidream_raw.contains("<edit:ref1>"));
        let hidream_fields = build_calcifer_arm3_box_fields(
            hidream,
            edit_item,
            &hidream_raw,
            "Expanded <ref1> beach scene",
            Some("blurry"),
            "hidream-o1/generate",
            4213,
            None,
        )
        .unwrap();
        assert_eq!(
            hidream_fields["pictures"],
            json!([{ "name": "ref1", "image": "<ref1>" }])
        );

        // 6. `minimax-h3` splits visual / soundscape / music + sets `first_frame: "<ref1>"`
        let h3 = catalog.iter().find(|m| m.name == "minimax-h3").unwrap();
        let ref_video_item = corpus
            .items
            .iter()
            .find(|i| i.id == "test_video_01")
            .unwrap();
        let h3_fields = build_calcifer_arm3_box_fields(
            h3,
            ref_video_item,
            &ref_video_item.draft_prompt,
            "[Shot 1] <ref1> walks along cliff.\noverall_soundscape: Ocean waves\nnon_diegetic_music: Strings",
            None,
            "minimax-h3/generate",
            4218,
            None,
        )
        .unwrap();
        assert_eq!(h3_fields["summary"], json!(ref_video_item.draft_prompt));
        assert_eq!(
            h3_fields["enhanced"]["minimax-h3/generate"]["prompt"],
            json!("[Shot 1] <ref1> walks along cliff.\noverall_soundscape: Ocean waves\nnon_diegetic_music: Strings")
        );
        assert_eq!(h3_fields["beats"][0]["description"], json!(""));
        assert_eq!(h3_fields["beats"][0]["duration"], json!(5));
        assert_eq!(h3_fields["soundscape"], json!("Ocean waves"));
        assert_eq!(h3_fields["music"], json!("Strings"));
        assert_eq!(h3_fields["first_frame"], json!("<ref1>"));

        // 7. Lockfile discovery & URL percent-encoding / bearer-token resolution
        let holders = vec![CalciferHolder {
            address: "127.0.0.1:8881".parse().unwrap(),
            token: "secret-tok".to_owned(),
            pid: 99999,
            version: "0.29.0".to_owned(),
            started_at_ms: 0,
        }];
        assert_eq!(
            resolve_token_for_calcifer_url("http://localhost:8881/", None, &holders).as_deref(),
            Some("secret-tok")
        );
        assert_eq!(
            resolve_token_for_calcifer_url("http://127.0.0.1:8881", Some("override"), &holders)
                .as_deref(),
            Some("override")
        );
        assert!(resolve_token_for_calcifer_url("http://127.0.0.1:9999", None, &holders).is_none());
        assert_eq!(
            percent_encode_path_segment("/tmp/my proj"),
            "%2Ftmp%2Fmy%20proj"
        );
        let tmp_lock = tempfile::tempdir().unwrap();
        assert!(find_live_calcifer_holder_in_paths(&[tmp_lock.path().join("missing.lock")]).is_none());
    }

    struct MockHttpReq {
        method: String,
        target: String,
        headers: BTreeMap<String, String>,
        body: Vec<u8>,
    }

    type MockHandler =
        std::sync::Arc<dyn Fn(&MockHttpReq) -> (u16, &'static str, Vec<u8>) + Send + Sync>;

    struct LoopbackMockServer {
        url: String,
        addr: std::net::SocketAddr,
        stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl LoopbackMockServer {
        fn start(handler: MockHandler) -> Self {
            use std::io::{Read as _, Write as _};
            use std::net::{Shutdown, TcpListener};
            use std::sync::{
                Arc,
                atomic::{AtomicBool, Ordering as AtomicOrdering},
            };

            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let stop = Arc::new(AtomicBool::new(false));
            let stop_bg = Arc::clone(&stop);

            let handle = std::thread::spawn(move || {
                while let Ok((mut stream, _)) = listener.accept() {
                    if stop_bg.load(AtomicOrdering::Acquire) {
                        break;
                    }
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 4096];
                    let mut hdr_end = None;
                    while hdr_end.is_none() {
                        match stream.read(&mut chunk) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                buf.extend_from_slice(&chunk[..n]);
                                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                    hdr_end = Some(pos + 4);
                                }
                            }
                        }
                    }
                    let Some(end) = hdr_end else {
                        continue;
                    };
                    let hdr_text = String::from_utf8_lossy(&buf[..end]).into_owned();
                    let mut lines = hdr_text.split("\r\n");
                    let req_line = lines.next().unwrap_or_default();
                    let mut parts = req_line.split_whitespace();
                    let method = parts.next().unwrap_or_default().to_owned();
                    let target = parts.next().unwrap_or_default().to_owned();
                    let mut headers = BTreeMap::new();
                    for line in lines {
                        if let Some((k, v)) = line.split_once(':') {
                            headers.insert(
                                k.trim().to_ascii_lowercase(),
                                v.trim().to_owned(),
                            );
                        }
                    }
                    let content_len = headers
                        .get("content-length")
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(0);
                    while buf.len() < end + content_len {
                        match stream.read(&mut chunk) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => buf.extend_from_slice(&chunk[..n]),
                        }
                    }
                    let body = buf[end..buf.len().min(end + content_len)].to_vec();
                    let req = MockHttpReq {
                        method,
                        target,
                        headers,
                        body,
                    };
                    let (status, ctype, resp_body) = handler(&req);
                    let reason = match status {
                        200 => "OK",
                        201 => "Created",
                        404 => "Not Found",
                        _ => "Internal Server Error",
                    };
                    let head = format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        resp_body.len()
                    );
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(&resp_body);
                    let _ = stream.flush();
                    let _ = stream.shutdown(Shutdown::Both);
                }
            });

            Self {
                url: format!("http://{addr}"),
                addr,
                stop,
                handle: Some(handle),
            }
        }
    }

    impl Drop for LoopbackMockServer {
        fn drop(&mut self) {
            self.stop
                .store(true, std::sync::atomic::Ordering::Release);
            let _ = std::net::TcpStream::connect(self.addr);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    #[test]
    fn all_arms_check_score_only_provenance_and_keep_the_rendered_prompt() {
        let dir = tempfile::tempdir().unwrap();
        let model = prompt_expander_model_catalog().into_iter()
            .find(|spec| spec.name == "qwen-image-2").unwrap();
        let mut item = test_prompt_expander_corpus().items.into_iter()
            .find(|item| item.id == "test_edit_01").unwrap();
        item.reference.as_mut().unwrap().path = Some("ref.png".into());
        let media = dir.path().join("candidate.png");
        let meta = dir.path().join("candidate.meta.json");
        let reference = dir.path().join("ref.png");
        write_image_rgb(&media, &vec![127; 32 * 32 * 3], 32, 32).unwrap();
        let cfg = PromptExpanderConfig {
            datasets_dir: dir.path().to_owned(),
            score_only: true,
            ..Default::default()
        };
        for &arm in PromptExpanderArm::all() {
            fs::write(&reference, b"original").unwrap();
            let key = arm_key(&model, &item, arm, item.seed, &cfg, None).unwrap();
            let record = empty_arm_outcome(arm, ArmRunStatus::Ok,
                "prompt used for this render".into(), None, None, None, None, None, String::new());
            crate::render_cache::save(&meta, &media, &key, &record, true).unwrap();
            let hit = cached_arm(&media, &meta, &key, false, &cfg).unwrap().unwrap();
            assert_eq!(hit.prompt_sent, record.prompt_sent);
            assert_eq!(hit.arm, arm);
            assert_eq!(hit.status, ArmRunStatus::SkippedExisting);
            let other = arm_key(&model, &item, arm, item.seed + 1, &cfg, None).unwrap();
            assert!(cached_arm(&media, &meta, &other, false, &cfg).is_err());
            fs::write(&reference, b"changed").unwrap();
            let other = arm_key(&model, &item, arm, item.seed, &cfg, None).unwrap();
            assert!(cached_arm(&media, &meta, &other, false, &cfg).is_err());
            let live = PromptExpanderConfig { score_only: false, ..cfg.clone() };
            assert!(cached_arm(&media, &meta, &other, false, &live).unwrap().is_none());
        }
    }

    fn seed_control_arms(cfg: &PromptExpanderConfig, model: &ModelSpec, items: &[&PromptExpanderItem], png: &[u8]) {
        for item in items {
            for arm in [PromptExpanderArm::Raw, PromptExpanderArm::OfficialPe] {
                let media = cfg.results_dir.join(&model.name).join(arm.as_str())
                    .join(item.track.as_str()).join(format!("{}.png", item.id));
                fs::create_dir_all(media.parent().unwrap()).unwrap();
                fs::write(&media, png).unwrap();
                let key = arm_key(model, item, arm, item.seed, cfg, None).unwrap();
                let record = empty_arm_outcome(arm, ArmRunStatus::Ok, item.draft_prompt.clone(),
                    None, None, None, None, None, String::new());
                crate::render_cache::save(&media.with_extension("meta.json"), &media, &key, &record, true).unwrap();
            }
        }
    }

    #[test]
    fn calcifer_http_client_stages_rewrites_verifies_binder_and_recovers_from_errors() {
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicBool, Ordering as AtomicOrdering},
        };

        let dir = tempfile::tempdir().unwrap();
        let ref_png = dir.path().join("ref.png");
        let pixels: Vec<u8> = (0..(32 * 32 * 3)).map(|i| ((i * 37) % 251) as u8).collect();
        write_image_rgb(&ref_png, &pixels, 32, 32).unwrap();
        let ref_bytes = fs::read(&ref_png).unwrap();
        assert!(ref_bytes.len() >= 64);
        let ref_sha = format!("sha256:{}", hex::encode(Sha256::digest(&ref_bytes)));

        let catalog = prompt_expander_model_catalog();
        let qwen = catalog.iter().find(|m| m.name == "qwen-image-2").unwrap();
        let mut corpus = test_prompt_expander_corpus();
        let edit_item = corpus
            .items
            .iter_mut()
            .find(|i| i.id == "test_edit_01")
            .unwrap();

        edit_item.reference.as_mut().unwrap().path = Some("ref.png".into());
        let edit_item = &*edit_item;

        // 1. Happy path: stage ref1 -> /rewrite (Image 1 without `<edit:ref1>` under `#4612`) ->
        //    POST /assets (Original `<edit:ref1>` + `enhanced`) -> GET ?call=true binder preflight ->
        //    POST /runs -> GET /assets/pe_arm3 -> GET /files/rendered.png.
        let calls = Arc::new(Mutex::new(Vec::<String>::new()));
        let calls_srv = Arc::clone(&calls);
        let ref_sha_srv = ref_sha.clone();
        let ref_bytes_srv = ref_bytes.clone();
        let inject_bad_binder = Arc::new(AtomicBool::new(false));
        let bad_binder_srv = Arc::clone(&inject_bad_binder);
        let fail_first_import = Arc::new(AtomicBool::new(false));
        let fail_import_srv = Arc::clone(&fail_first_import);

        let srv = LoopbackMockServer::start(Arc::new(move |req: &MockHttpReq| {
            assert_eq!(
                req.headers.get("authorization").map(String::as_str),
                Some("Bearer test-tok")
            );
            assert!(req.headers.contains_key(CALCIFER_PROCESS_HEADER));
            calls_srv
                .lock()
                .unwrap()
                .push(format!("{} {}", req.method, req.target));

            if req.method == "GET"
                && let Some(asset) = req.target.strip_prefix("/v1/projects/proj_1/assets/")
            {
                if asset == "ref1" || asset.starts_with("ref1_") {
                    return (
                        404,
                        "application/json",
                        br#"{"code":"asset_unknown","message":"not staged"}"#.to_vec(),
                    );
                }
                if let Some(box_name) = asset.strip_suffix("?call=true")
                    && (box_name == "pe_arm3" || box_name.starts_with("pe_arm3_"))
                {
                    let role = if bad_binder_srv.load(AtomicOrdering::Acquire) {
                        "reference"
                    } else {
                        "edit"
                    };
                    let ref_key = box_name
                        .strip_prefix("pe_arm3_")
                        .map_or_else(|| "ref1".to_owned(), |h| format!("ref1_{h}"));
                    let av = json!({
                        "asset": {
                            "name": box_name,
                            "standing": "missing",
                            "kind": "image",
                            "noun": "version",
                            "versions": 0,
                            "status": "no version yet"
                        },
                        "versions": [],
                        "call": {
                            "prompt": {
                                "text": "Keep subject in Image 1 intact and replace the backdrop with a glowing sunset beach.",
                                "references": [{
                                    "key": ref_key,
                                    "type": "image",
                                    "file": ref_sha_srv,
                                    "role": role
                                }]
                            },
                            "prompt_upsampling": false
                        }
                    });
                    return (200, "application/json", av.to_string().into_bytes());
                }
                if asset == "pe_arm3" || asset.starts_with("pe_arm3_") {
                    let av = json!({
                        "asset": {
                            "name": asset,
                            "standing": "current",
                            "kind": "image",
                            "noun": "version",
                            "versions": 1,
                            "path": "files/rendered.png",
                            "status": "version 1"
                        },
                        "versions": []
                    });
                    return (200, "application/json", av.to_string().into_bytes());
                }
            }
            if req.method == "DELETE"
                && let Some(asset) = req.target.strip_prefix("/v1/projects/proj_1/assets/")
                && (asset == "ref1"
                    || asset.starts_with("ref1_")
                    || asset == "pe_arm3"
                    || asset.starts_with("pe_arm3_"))
            {
                return (
                    404,
                    "application/json",
                    br#"{"code":"asset_unknown","message":"not found"}"#.to_vec(),
                );
            }

            match (req.method.as_str(), req.target.as_str()) {
                ("PUT", p)
                    if p == format!("/v1/project-files/{ref_sha_srv}?project=proj_1").as_str() =>
                {
                    assert_eq!(req.body, ref_bytes_srv);
                    (
                        201,
                        "application/json",
                        format!(
                            "{{\"digest\":\"{ref_sha_srv}\",\"length\":{},\"media_type\":\"image/png\"}}",
                            ref_bytes_srv.len()
                        )
                        .into_bytes(),
                    )
                }
                ("POST", "/v1/projects/proj_1/imports") => {
                    if fail_import_srv.swap(false, AtomicOrdering::AcqRel) {
                        return (
                            500,
                            "application/json",
                            br#"{"code":"import_failed","message":"injected import failure"}"#
                                .to_vec(),
                        );
                    }
                    let body: Value = serde_json::from_slice(&req.body).unwrap();
                    let name = body["name"].as_str().unwrap();
                    assert_eq!(body["source"], json!(ref_sha_srv));
                    assert!(
                        name == "ref1" || name.starts_with("ref1_"),
                        "unexpected staged ref name: {name}"
                    );
                    assert_eq!(body["exact"], json!(true));
                    (
                        201,
                        "application/json",
                        format!(
                            "{{\"name\":\"{name}\",\"sha256\":\"{ref_sha_srv}\",\"field\":\"image\",\"path\":\"files/{name}.png\"}}"
                        )
                        .into_bytes(),
                    )
                }
                ("POST", "/v1/projects/proj_1/rewrite") => {
                    let body: Value = serde_json::from_slice(&req.body).unwrap();
                    assert_eq!(body["tool"], json!("qwen-image-2/generate"));
                    assert_eq!(body["field"], json!("prompt"));
                    assert_eq!(body["include_images"], json!(true));
                    let sse = "event: delta\ndata: {\"delta\":\"Keep subject in Image 1 \"}\n\n\
                               event: done\ndata: {\"prompt\":\"Keep subject in Image 1 intact and replace the backdrop with a glowing sunset beach.\",\"profile\":\"qwen-image-2-edit\",\"profile_label\":\"Qwen-Image 2.1 (Edit)\",\"model_key\":\"qwen-image-2/generate\",\"supports_negative\":false,\"warnings\":[]}\n\n";
                    (200, "text/event-stream", sse.as_bytes().to_vec())
                }
                ("POST", "/v1/projects/proj_1/assets") => {
                    let body: Value = serde_json::from_slice(&req.body).unwrap();
                    let box_name = body["name"].as_str().unwrap();
                    assert!(
                        box_name == "pe_arm3" || box_name.starts_with("pe_arm3_"),
                        "unexpected arm3 box name: {box_name}"
                    );
                    let expected_ref = box_name
                        .strip_prefix("pe_arm3_")
                        .map_or_else(|| "<edit:ref1>".to_owned(), |h| format!("<edit:ref1_{h}>"));
                    assert!(
                        body["fields"]["prompt"]
                            .as_str()
                            .unwrap()
                            .contains(&expected_ref),
                        "expected `{expected_ref}` in prompt, got: {}",
                        body["fields"]["prompt"]
                    );
                    assert_eq!(
                        body["fields"]["enhanced"]["qwen-image-2/generate"]["prompt"],
                        json!("Keep subject in Image 1 intact and replace the backdrop with a glowing sunset beach.")
                    );
                    (
                        201,
                        "application/json",
                        format!("{{\"name\":\"{box_name}\",\"etag\":\"etag-1\"}}").into_bytes(),
                    )
                }
                ("POST", "/v1/projects/proj_1/runs") => {
                    let body: Value = serde_json::from_slice(&req.body).unwrap();
                    assert_eq!(body["rewriter"], json!("qwen4"));
                    assert_eq!(body.get("no_enhance").and_then(Value::as_bool).unwrap_or(false), false);
                    let asked = json!({
                        "id": "proj_1",
                        "path": "/tmp/proj_1",
                        "board": { "seq": 1, "began_at_ms": 0 }
                    });
                    (200, "application/json", asked.to_string().into_bytes())
                }
                ("GET", "/v1/projects/proj_1/files/rendered.png") => {
                    (200, "image/png", ref_bytes_srv.clone())
                }
                _ => (
                    500,
                    "application/json",
                    format!(
                        "{{\"code\":\"unexpected\",\"message\":\"{} {}\"}}",
                        req.method, req.target
                    )
                    .into_bytes(),
                ),
            }
        }));

        let client = CalciferRewriteHttpClient::new(&srv.url, "proj_1").with_bearer_token("test-tok");
        let staged_sha = client.stage_reference_asset_ref1(&ref_png, None).unwrap();
        assert_eq!(staged_sha, ref_sha);
        // Cached SHA hit makes no extra HTTP requests.
        let calls_before_hit = calls.lock().unwrap().len();
        assert_eq!(
            client
                .stage_reference_asset_ref1(&ref_png, Some(&staged_sha))
                .unwrap(),
            ref_sha
        );
        assert_eq!(calls.lock().unwrap().len(), calls_before_hit);

        let rw_out = client
            .rewrite(&RewriteCallRequest {
                tool_target: qwen.target.clone(),
                model_name: qwen.name.clone(),
                model_override: None,
                model_tags: Vec::new(),
                prompt_field: resolve_prompt_field_for_box(qwen).to_owned(),
                raw_prompt: edit_item.draft_prompt.clone(),
                aspect_ratio: edit_item.aspect_ratio.clone(),
                reference_image: Some(ref_png.clone()),
                seed: edit_item.seed,
            })
            .unwrap();
        assert!(rw_out.rewritten_prompt.contains("Image 1"));
        let contracts = check_prompt_contracts(
            &edit_item.draft_prompt,
            &rw_out.rewritten_prompt,
            &rw_out.profile_id,
            true,
        );
        assert!(contracts.mentions_preserved);

        let results_dir = dir.path().join("results");
        let proj_dir = dir.path().join("proj");
        fs::create_dir_all(&proj_dir).unwrap();
        fs::write(proj_dir.join("project.db"), b"").unwrap();
        let cfg = PromptExpanderConfig {
            project_dir: proj_dir.clone(),
            datasets_dir: dir.path().to_path_buf(),
            results_dir: results_dir.clone(),
            out_dir: dir.path().join("out"),
            calcifer_client: Some(client.clone()),
            skip_pairwise: true,
            ..PromptExpanderConfig::default()
        };

        let ok_outcome = client
            .render_arm3_box(
                qwen,
                edit_item,
                &edit_item.draft_prompt,
                &rw_out.rewritten_prompt,
                None,
                &rw_out.model_key,
                Some(format!("calcifer:{}", rw_out.profile_id)),
                Some(rw_out.latency_ms),
                Some(contracts.clone()),
                edit_item.seed,
                &cfg,
            )
            .unwrap();
        assert_eq!(ok_outcome.status, ArmRunStatus::Ok);
        assert_eq!(ok_outcome.output_size, Some([32, 32]));
        let ok_contracts = ok_outcome.contracts.as_ref().unwrap();
        assert_eq!(ok_contracts.binder_ref_bound, Some(true));
        assert!(ok_contracts.mentions_preserved);

        // 2. Negative preflight: if `?call=true` drops `role: "edit"` on ImageEdit, abort BEFORE `POST /runs`.
        inject_bad_binder.store(true, AtomicOrdering::Release);
        let calls_before_bad = calls.lock().unwrap().len();
        let bad_outcome = client
            .render_arm3_box(
                qwen,
                edit_item,
                &edit_item.draft_prompt,
                &rw_out.rewritten_prompt,
                None,
                &rw_out.model_key,
                Some(format!("calcifer:{}", rw_out.profile_id)),
                Some(rw_out.latency_ms),
                Some(contracts),
                edit_item.seed,
                &cfg,
            )
            .unwrap();
        assert_eq!(bad_outcome.status, ArmRunStatus::RenderFailed);
        assert!(bad_outcome.error.contains("binder preflight failed"));
        assert_eq!(
            bad_outcome.contracts.as_ref().unwrap().binder_ref_bound,
            Some(false)
        );
        assert!(!bad_outcome.contracts.as_ref().unwrap().mentions_preserved);
        assert!(
            !calls.lock().unwrap()[calls_before_bad..]
                .iter()
                .any(|c| c == "POST /v1/projects/proj_1/runs")
        );
        inject_bad_binder.store(false, AtomicOrdering::Release);

        // 3. Benchmark loop resilience (P0 #2): failed `POST /imports` on item 1 must record
        // `RewriteFailed` (never abort via `?`), leave `last_staged_ref_sha == None`, and allow
        // item 2 to re-stage and complete cleanly.
        let mut item1 = edit_item.clone();
        item1.id = "pe_resilience_1".to_owned();
        item1.reference = Some(ReferenceAsset {
            path: Some("ref.png".to_owned()),
            url: None,
            sha256: None,
            width: None,
            height: None,
        });
        let mut item2 = edit_item.clone();
        item2.id = "pe_resilience_2".to_owned();
        item2.reference = Some(ReferenceAsset {
            path: Some("ref.png".to_owned()),
            url: None,
            sha256: None,
            width: None,
            height: None,
        });

        seed_control_arms(&cfg, qwen, &[&item1, &item2], &ref_bytes);
        let arm3_cached = results_dir
            .join(&qwen.name)
            .join(PromptExpanderArm::UniversalQwen4.as_str())
            .join(item1.track.as_str());
        if arm3_cached.exists() {
            fs::remove_dir_all(&arm3_cached).unwrap();
        }
        fail_first_import.store(true, AtomicOrdering::Release);
        let loop_cfg = PromptExpanderConfig {
            overwrite: false,
            ..cfg
        };
        let report = run_prompt_expander_benchmark_with_scorers::<
            CalciferRewriteHttpClient,
            crate::metrics::vlm_judge::CozyLlamaJudge,
        >(
            std::slice::from_ref(qwen),
            &[&item1, &item2],
            "loopback-resilience-test",
            None,
            None,
            &PromptExpanderScorers::default(),
            &loop_cfg,
        )
        .unwrap();
        assert_eq!(report.records.len(), 2);
        assert_eq!(
            report.records[0].arm3_universal_qwen4.status,
            ArmRunStatus::RewriteFailed
        );
        assert_eq!(report.records[1].arm3_universal_qwen4.status, ArmRunStatus::Ok);
    }

    #[test]
    fn multi_item_arm3_unstages_refs_and_prevents_cross_item_collision() {
        use std::sync::{Arc, Mutex};

        let dir = tempfile::tempdir().unwrap();
        let make_png = |name: &str, seed_byte: u8| -> (String, Vec<u8>, String) {
            let path = dir.path().join(name);
            let pixels: Vec<u8> = (0..(32 * 32 * 3))
                .map(|i| (((i * 29) + usize::from(seed_byte) * 17) % 251) as u8)
                .collect();
            write_image_rgb(&path, &pixels, 32, 32).unwrap();
            let bytes = fs::read(&path).unwrap();
            let sha = format!("sha256:{}", hex::encode(Sha256::digest(&bytes)));
            (name.to_owned(), bytes, sha)
        };
        let (img_a_rel, img_a_bytes, sha_a) = make_png("item1_ref1.png", 1);
        let (img_b_rel, _img_b_bytes, sha_b) = make_png("item1_ref2.png", 2);
        let (img_c_rel, _img_c_bytes, sha_c) = make_png("item1_ref3.png", 3);
        let (img_d_rel, _img_d_bytes, sha_d) = make_png("item2_ref1.png", 4);
        let (img_e_rel, _img_e_bytes, sha_e) = make_png("item3_ref1.png", 5);
        let (img_f_rel, _img_f_bytes, sha_f) = make_png("item3_ref2.png", 6);

        let catalog = prompt_expander_model_catalog();
        let qwen = catalog.iter().find(|m| m.name == "qwen-image-2").unwrap();
        let corpus = test_prompt_expander_corpus();
        let base_edit = corpus
            .items
            .iter()
            .find(|i| i.id == "test_edit_01")
            .unwrap();
        let mk_ref = |rel: &str| ReferenceAsset {
            path: Some(rel.to_owned()),
            url: None,
            sha256: None,
            width: None,
            height: None,
        };

        // Item 1: 3 refs (`ref1_<h1>`, `ref2_<h1>`, `ref3_<h1>`).
        let mut item1 = base_edit.clone();
        item1.id = "collision_item_1".to_owned();
        item1.draft_prompt =
            "edit <edit:ref1> using style from <ref2> and lighting from <ref3>".to_owned();
        item1.reference = Some(mk_ref(&img_a_rel));
        item1.extra_references = vec![mk_ref(&img_b_rel), mk_ref(&img_c_rel)];

        // Item 2: 1 ref (`ref1_<h2>` = img_d, DIFFERENT SHA and DIFFERENT scoped name from item1!).
        let mut item2 = base_edit.clone();
        item2.id = "collision_item_2".to_owned();
        item2.draft_prompt = "replace background of <edit:ref1> with snowy mountains".to_owned();
        item2.reference = Some(mk_ref(&img_d_rel));
        item2.extra_references = Vec::new();

        // Item 3: 2 refs where `ref2_<h3>` import fails (partial staging must still unstage `ref1_<h3>`).
        let mut item3 = base_edit.clone();
        item3.id = "collision_item_3".to_owned();
        item3.draft_prompt = "blend <edit:ref1> with <ref2>".to_owned();
        item3.reference = Some(mk_ref(&img_e_rel));
        item3.extra_references = vec![mk_ref(&img_f_rel)];

        let r1_1 = scoped_ref_asset_name(&item1.id, 1);
        let r2_1 = scoped_ref_asset_name(&item1.id, 2);
        let r3_1 = scoped_ref_asset_name(&item1.id, 3);
        let box_1 = scoped_arm3_box_name(&item1.id);
        let r1_2 = scoped_ref_asset_name(&item2.id, 1);
        let box_2 = scoped_arm3_box_name(&item2.id);
        let r1_3 = scoped_ref_asset_name(&item3.id, 1);
        let box_3 = scoped_arm3_box_name(&item3.id);

        // Distinct items must produce disjoint Calcifer-valid (`[a-z0-9_]`) asset & box names.
        for name in [&r1_1, &r2_1, &r3_1, &box_1, &r1_2, &box_2, &r1_3, &box_3] {
            assert!(
                !name.is_empty()
                    && name
                        .chars()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'),
                "scoped Calcifer asset name `{name}` must use only [a-z0-9_]"
            );
        }
        assert_ne!(r1_1, r1_2);
        assert_ne!(r1_2, r1_3);
        assert_ne!(r1_1, r1_3);
        assert_ne!(box_1, box_2);

        // Scoped box field construction binds `pictures` & `first_frame` to the scoped asset names.
        let hidream = catalog.iter().find(|m| m.name == "hidream-o1").unwrap();
        let scoped_slots_1 = vec![r1_1.clone(), r2_1.clone(), r3_1.clone()];
        let hidream_scoped_fields = build_calcifer_arm3_box_fields_with_ref_names(
            hidream,
            &item1,
            &scope_prompt_ref_mentions(
                &normalize_raw_prompt_for_model(hidream, &item1),
                &item1.id,
                3,
            ),
            "Expanded prompt",
            None,
            "hidream-o1/generate",
            42,
            None,
            Some(&scoped_slots_1),
        )
        .unwrap();
        assert_eq!(
            hidream_scoped_fields["pictures"],
            json!([
                { "name": r1_1, "image": format!("<{r1_1}>") },
                { "name": r2_1, "image": format!("<{r2_1}>") },
                { "name": r3_1, "image": format!("<{r3_1}>") },
            ])
        );

        // Pre-populate:
        // - Stale boxes belonging to THIS shard's items (from a simulated prior crashed run), AND
        // - Active boxes belonging to a CONCURRENT sibling `--shard` worker (must NEVER be touched!).
        let other_shard_ref = "ref1_other999".to_owned();
        let other_shard_box = "pe_arm3_other999".to_owned();
        let mut initial_assets = BTreeMap::new();
        initial_assets.insert(r1_1.clone(), "sha256:stale_prior_1".to_owned());
        initial_assets.insert(r2_1.clone(), "sha256:stale_prior_2".to_owned());
        initial_assets.insert(r3_1.clone(), "sha256:stale_prior_3".to_owned());
        initial_assets.insert(box_1.clone(), "box:stale_arm3_1".to_owned());
        initial_assets.insert(other_shard_ref.clone(), "sha256:concurrent_shard_ref".to_owned());
        initial_assets.insert(other_shard_box.clone(), "box:concurrent_shard_arm3".to_owned());
        let live_assets = Arc::new(Mutex::new(initial_assets));
        let rewrite_snapshots = Arc::new(Mutex::new(Vec::<BTreeMap<String, String>>::new()));
        let rewrite_prompts = Arc::new(Mutex::new(Vec::<String>::new()));
        let asset_prompts = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
        let assets_at_first_import = Arc::new(Mutex::new(Vec::<BTreeMap<String, String>>::new()));

        let live_srv = Arc::clone(&live_assets);
        let rw_snaps_srv = Arc::clone(&rewrite_snapshots);
        let rw_prompts_srv = Arc::clone(&rewrite_prompts);
        let asset_prompts_srv = Arc::clone(&asset_prompts);
        let import_snaps_srv = Arc::clone(&assets_at_first_import);
        let rendered_png_srv = img_a_bytes.clone();
        let sha_f_srv = sha_f.clone();

        let srv = LoopbackMockServer::start(Arc::new(move |req: &MockHttpReq| {
            let mut assets = live_srv.lock().unwrap();
            if req.method == "GET"
                && let Some(asset) = req.target.strip_prefix("/v1/projects/proj_iso/assets/")
            {
                if asset.starts_with("ref") {
                    if let Some(sha) = assets.get(asset) {
                        let av = json!({
                            "asset": {
                                "name": asset,
                                "standing": "current",
                                "kind": "image",
                                "noun": "version",
                                "versions": 1,
                                "sha256": sha,
                                "absent": false,
                                "status": "version 1"
                            },
                            "versions": []
                        });
                        return (200, "application/json", av.to_string().into_bytes());
                    }
                    return (
                        404,
                        "application/json",
                        br#"{"code":"asset_unknown","message":"not found"}"#.to_vec(),
                    );
                }
                if let Some(box_name) = asset.strip_suffix("?call=true")
                    && let Some(suffix) = box_name.strip_prefix("pe_arm3_")
                {
                    let ref1_key = format!("ref1_{suffix}");
                    let ref1_sha = assets.get(&ref1_key).cloned().unwrap_or_default();
                    let av = json!({
                        "asset": {
                            "name": box_name,
                            "standing": "missing",
                            "kind": "image",
                            "noun": "version",
                            "versions": 0,
                            "status": "no version yet"
                        },
                        "versions": [],
                        "call": {
                            "prompt": {
                                "text": "Keep subject in Image 1 intact and apply requested edit.",
                                "references": [{
                                    "key": ref1_key,
                                    "type": "image",
                                    "file": ref1_sha,
                                    "role": "edit"
                                }]
                            },
                            "prompt_upsampling": false
                        }
                    });
                    return (200, "application/json", av.to_string().into_bytes());
                }
                if asset.starts_with("pe_arm3_") {
                    let av = json!({
                        "asset": {
                            "name": asset,
                            "standing": "current",
                            "kind": "image",
                            "noun": "version",
                            "versions": 1,
                            "path": "files/rendered.png",
                            "status": "version 1"
                        },
                        "versions": []
                    });
                    return (200, "application/json", av.to_string().into_bytes());
                }
            }
            if req.method == "DELETE"
                && let Some(name) = req.target.strip_prefix("/v1/projects/proj_iso/assets/")
            {
                return if assets.remove(name).is_some() {
                    (200, "application/json", br#"{"deleted":true}"#.to_vec())
                } else {
                    (
                        404,
                        "application/json",
                        br#"{"code":"asset_unknown","message":"not found"}"#.to_vec(),
                    )
                };
            }
            if req.method == "PUT"
                && req.target.starts_with("/v1/project-files/sha256:")
                && req.target.ends_with("?project=proj_iso")
            {
                let digest = req
                    .target
                    .trim_start_matches("/v1/project-files/")
                    .trim_end_matches("?project=proj_iso");
                return (
                    201,
                    "application/json",
                    format!(
                        "{{\"digest\":\"{digest}\",\"length\":{},\"media_type\":\"image/png\"}}",
                        req.body.len()
                    )
                    .into_bytes(),
                );
            }

            match (req.method.as_str(), req.target.as_str()) {
                ("POST", "/v1/projects/proj_iso/imports") => {
                    let body: Value = serde_json::from_slice(&req.body).unwrap();
                    let name = body["name"].as_str().unwrap().to_owned();
                    let source = body["source"].as_str().unwrap().to_owned();
                    if name.starts_with("ref1_") {
                        import_snaps_srv.lock().unwrap().push(assets.clone());
                    }
                    if source == sha_f_srv {
                        return (
                            500,
                            "application/json",
                            br#"{"code":"import_failed","message":"injected ref2 failure"}"#
                                .to_vec(),
                        );
                    }
                    assets.insert(name.clone(), source.clone());
                    (
                        201,
                        "application/json",
                        format!(
                            "{{\"name\":\"{name}\",\"sha256\":\"{source}\",\"field\":\"image\",\"path\":\"files/{name}.png\"}}"
                        )
                        .into_bytes(),
                    )
                }
                ("POST", "/v1/projects/proj_iso/rewrite") => {
                    let body: Value = serde_json::from_slice(&req.body).unwrap();
                    rw_prompts_srv
                        .lock()
                        .unwrap()
                        .push(body["prompt"].as_str().unwrap().to_owned());
                    rw_snaps_srv.lock().unwrap().push(assets.clone());
                    let sse = "event: done\ndata: {\"prompt\":\"Keep subject in Image 1 intact and apply requested edit.\",\"profile\":\"qwen-image-2-edit\",\"profile_label\":\"Qwen-Image 2.1 (Edit)\",\"model_key\":\"qwen-image-2/generate\",\"supports_negative\":false,\"warnings\":[]}\n\n";
                    (200, "text/event-stream", sse.as_bytes().to_vec())
                }
                ("POST", "/v1/projects/proj_iso/assets") => {
                    let body: Value = serde_json::from_slice(&req.body).unwrap();
                    let box_name = body["name"].as_str().unwrap().to_owned();
                    let box_prompt = body["fields"]["prompt"].as_str().unwrap().to_owned();
                    asset_prompts_srv
                        .lock()
                        .unwrap()
                        .push((box_name.clone(), box_prompt));
                    assets.insert(box_name.clone(), "box:active".to_owned());
                    (
                        201,
                        "application/json",
                        format!("{{\"name\":\"{box_name}\",\"etag\":\"etag-1\"}}").into_bytes(),
                    )
                }
                ("POST", "/v1/projects/proj_iso/runs") => (
                    200,
                    "application/json",
                    json!({
                        "id": "proj_iso",
                        "path": "/tmp/proj_iso",
                        "board": { "seq": 1, "began_at_ms": 0 }
                    })
                    .to_string()
                    .into_bytes(),
                ),
                ("GET", "/v1/projects/proj_iso/files/rendered.png") => {
                    (200, "image/png", rendered_png_srv.clone())
                }
                _ => (
                    500,
                    "application/json",
                    format!(
                        "{{\"code\":\"unexpected\",\"message\":\"{} {}\"}}",
                        req.method, req.target
                    )
                    .into_bytes(),
                ),
            }
        }));

        let results_dir = dir.path().join("results");
        let proj_dir = dir.path().join("proj");
        fs::create_dir_all(&proj_dir).unwrap();
        fs::write(proj_dir.join("project.db"), b"").unwrap();
        let client = CalciferRewriteHttpClient::new(&srv.url, "proj_iso");
        let cfg = PromptExpanderConfig {
            project_dir: proj_dir,
            datasets_dir: dir.path().to_path_buf(),
            results_dir,
            out_dir: dir.path().join("out"),
            calcifer_client: Some(client),
            overwrite: false,
            skip_pairwise: true,
            ..PromptExpanderConfig::default()
        };

        seed_control_arms(&cfg, qwen, &[&item1, &item2, &item3], &img_a_bytes);
        let report = run_prompt_expander_benchmark_with_scorers::<
            CalciferRewriteHttpClient,
            crate::metrics::vlm_judge::CozyLlamaJudge,
        >(
            std::slice::from_ref(qwen),
            &[&item1, &item2, &item3],
            "ref-collision-isolation-test",
            None,
            None,
            &PromptExpanderScorers::default(),
            &cfg,
        )
        .unwrap();

        assert_eq!(report.records.len(), 3);
        assert_eq!(report.records[0].arm3_universal_qwen4.status, ArmRunStatus::Ok);
        assert_eq!(report.records[1].arm3_universal_qwen4.status, ArmRunStatus::Ok);
        assert_eq!(
            report.records[2].arm3_universal_qwen4.status,
            ArmRunStatus::RewriteFailed
        );

        let untouched_other_shard = BTreeMap::from([
            (other_shard_ref.clone(), "sha256:concurrent_shard_ref".to_owned()),
            (other_shard_box.clone(), "box:concurrent_shard_arm3".to_owned()),
        ]);

        // 1. Before every single item's `ref1_<h>` import (including item 1 after pre-loop purge,
        //    item 2 after item 1's 3-ref Arm 3, and item 3 after item 2's Arm 3), the project
        //    MUST contain ZERO lingering assets from THIS shard while leaving the concurrent
        //    sibling shard's assets completely untouched.
        let import_snaps = assets_at_first_import.lock().unwrap();
        assert_eq!(import_snaps.len(), 3);
        for (idx, snap) in import_snaps.iter().enumerate() {
            assert_eq!(
                *snap,
                untouched_other_shard,
                "item {} saw unexpected project assets before scoped ref1 import: {snap:?}",
                idx + 1
            );
        }

        // 2. During rewrite: item 1 saw disjoint `{r1_1: sha_a, r2_1: sha_b, r3_1: sha_c}` and
        //    item 2 saw ONLY `{r1_2: sha_d}` (plus the untouched sibling shard's assets).
        let rw_snaps = rewrite_snapshots.lock().unwrap();
        assert_eq!(rw_snaps.len(), 2);
        let mut expected_snap_0 = untouched_other_shard.clone();
        expected_snap_0.insert(r1_1.clone(), sha_a);
        expected_snap_0.insert(r2_1.clone(), sha_b);
        expected_snap_0.insert(r3_1.clone(), sha_c);
        assert_eq!(rw_snaps[0], expected_snap_0);

        let mut expected_snap_1 = untouched_other_shard.clone();
        expected_snap_1.insert(r1_2.clone(), sha_d);
        assert_eq!(rw_snaps[1], expected_snap_1);

        // 3. Prompts sent to BOTH `/rewrite` and `/assets` carried the exact item-scoped tokens.
        let rw_prompts = rewrite_prompts.lock().unwrap();
        assert_eq!(rw_prompts.len(), 2);
        assert!(rw_prompts[0].contains(&format!("<edit:{r1_1}>")));
        assert!(rw_prompts[0].contains(&format!("<{r2_1}>")));
        assert!(rw_prompts[0].contains(&format!("<{r3_1}>")));
        assert!(rw_prompts[1].contains(&format!("<edit:{r1_2}>")));

        let box_prompts = asset_prompts.lock().unwrap();
        assert_eq!(box_prompts.len(), 2);
        assert_eq!(box_prompts[0].0, box_1);
        assert!(box_prompts[0].1.contains(&format!("<edit:{r1_1}>")));
        assert_eq!(box_prompts[1].0, box_2);
        assert!(box_prompts[1].1.contains(&format!("<edit:{r1_2}>")));

        // 4. Even after item 3's partial staging failure (`ref1_<h3>` ok, `ref2_<h3>` failed),
        //    all of THIS shard's assets (`ref1_<h3>`, `pe_arm3_<h>`) were unstaged cleanly and
        //    ONLY the sibling shard's untouched assets remain.
        assert_eq!(
            *live_assets.lock().unwrap(),
            untouched_other_shard,
            "stale assets from this shard remained after completion (sha_e={sha_e}, r1_3={r1_3})"
        );
    }

    #[test]
    fn ordering_verdict_and_html_markdown_render_deterministically() {
        let make_arm = |arm: PromptExpanderArm, sc: f64, lat: Option<u64>| ArmOutcome {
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
                pq: None,
                overall: sc,
                copy_paste_detected: false,
                rationale: "clean render".to_owned(),
                raw_response: String::new(),
            }),
            vlm_components: BTreeMap::new(),
            ocr: None,
            geneval: None,
            dpg: None,
            absence: None,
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

        let recs: Vec<ItemComparisonRecord> = (0..MIN_CONFIRMED_PAIRED_ITEMS)
            .map(|idx| {
                let item_id = format!("pe_terse_{:02}_ramen_shop", idx + 1);
                let mut m32_i = m32.clone();
                m32_i.item_id = item_id.clone();
                let mut m31_i = m31.clone();
                m31_i.item_id = item_id.clone();
                let mut m21_i = m21.clone();
                m21_i.item_id = item_id.clone();
                ItemComparisonRecord {
                    model: "qwen-image-2".to_owned(),
                    target: "qwen-image-2/generate".to_owned(),
                    item_id: item_id.clone(),
                    track: EvalTrack::TextToImage,
                    category: "terse_draft".to_owned(),
                    seed: 4201 + idx as u64,
                    raw_draft: "rainy tokyo ramen alley".to_owned(),
                    intent_plain: "rainy tokyo ramen alley".to_owned(),
                    reference_image: None,
                    extra_reference_images: Vec::new(),
                    has_official_pe: true,
                    arm1_raw: make_arm(PromptExpanderArm::Raw, 6.5, None),
                    arm2_official_pe: make_arm(PromptExpanderArm::OfficialPe, 8.0, None),
                    arm3_universal_qwen4: make_arm(PromptExpanderArm::UniversalQwen4, 9.2, Some(380)),
                    blind_mapping: deterministic_blind_order(
                        4201 + idx as u64,
                        "qwen-image-2",
                        &item_id,
                        true,
                    ),
                    blind_strip_path: None,
                    pairwise_matches: vec![m32_i, m31_i, m21_i],
                }
            })
            .collect();

        let report = build_prompt_expander_report(
            "cozy-prompt-expander-bench-v1",
            "abc1234",
            "h100-pod",
            "H100",
            "cozy-run:qwen4/ask",
            "cozy-run:qwen4/ask@h100-pod",
            VlmRubricPreset::VieScore,
            true,
            recs,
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
        let corpus = test_prompt_expander_corpus();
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
        // SDXL / Pony / Illustrious do not support instruction-based ImageEdit and must skip edit items cleanly.
        assert!(
            !report
                .records
                .iter()
                .any(|r| r.model == "sdxl-pony" && r.track == EvalTrack::ImageEdit),
            "sdxl-pony must skip ImageEdit items"
        );
        assert!(
            report
                .records
                .iter()
                .any(|r| r.model == "sdxl-pony" && r.track == EvalTrack::TextToImage)
        );
        assert!(
            report
                .records
                .iter()
                .any(|r| r.model == "sdxl-pony" && r.track == EvalTrack::ReferenceIdentity)
        );
        assert!(
            report
                .records
                .iter()
                .any(|r| r.model == "qwen-image-2" && r.track == EvalTrack::ImageEdit)
        );
        for spec in catalog
            .iter()
            .filter(|m| m.name == "sdxl" || m.name.starts_with("sdxl-"))
        {
            assert!(
                !spec.supports_edit,
                "SDXL model `{}` must not support ImageEdit",
                spec.name
            );
        }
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
                pq: None,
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

        // 3-arm PE model (5 matched items): Arm 3 (8.5) > Arm 2 (8.2) > Arm 1 (7.0)
        let pe_recs: Vec<ItemComparisonRecord> = (0..MIN_CONFIRMED_PAIRED_ITEMS)
            .map(|idx| {
                let item_id = format!("pe_terse_{:02}_ramen_shop", idx + 1);
                ItemComparisonRecord {
                    model: "qwen-image-2".to_owned(),
                    target: "qwen-image-2/generate".to_owned(),
                    item_id: item_id.clone(),
                    track: EvalTrack::TextToImage,
                    category: "terse_draft".to_owned(),
                    seed: 4201 + idx as u64,
                    raw_draft: "rainy tokyo ramen alley".to_owned(),
                    intent_plain: "rainy tokyo ramen alley".to_owned(),
                    reference_image: None,
                    extra_reference_images: Vec::new(),
                    has_official_pe: true,
                    arm1_raw: make_arm(PromptExpanderArm::Raw, 7.0),
                    arm2_official_pe: make_arm(PromptExpanderArm::OfficialPe, 8.2),
                    arm3_universal_qwen4: make_arm(PromptExpanderArm::UniversalQwen4, 8.5),
                    blind_mapping: deterministic_blind_order(
                        4201 + idx as u64,
                        "qwen-image-2",
                        &item_id,
                        true,
                    ),
                    blind_strip_path: None,
                    pairwise_matches: vec![
                        make_win(
                            &item_id,
                            PromptExpanderArm::UniversalQwen4,
                            PromptExpanderArm::OfficialPe,
                        ),
                        make_win(
                            &item_id,
                            PromptExpanderArm::UniversalQwen4,
                            PromptExpanderArm::Raw,
                        ),
                        make_win(
                            &item_id,
                            PromptExpanderArm::OfficialPe,
                            PromptExpanderArm::Raw,
                        ),
                    ],
                }
            })
            .collect();

        // 2-arm non-PE model (5 matched items): Arm 3 (6.8) > Arm 1 (5.5).
        // Naive pooled mean for Arm 3 would be (8.5 + 6.8) / 2 = 7.65 < Arm 2 (8.2)!
        let two_arm_recs: Vec<ItemComparisonRecord> = (0..MIN_CONFIRMED_PAIRED_ITEMS)
            .map(|idx| {
                let item_id = format!("pe_sdxl_{:02}_cyber_samurai", idx + 1);
                ItemComparisonRecord {
                    model: "sdxl-pony".to_owned(),
                    target: "sdxl/generate".to_owned(),
                    item_id: item_id.clone(),
                    track: EvalTrack::TextToImage,
                    category: "sdxl_dialect".to_owned(),
                    seed: 4219 + idx as u64,
                    raw_draft: "cyberpunk fox samurai".to_owned(),
                    intent_plain: "cyberpunk fox samurai".to_owned(),
                    reference_image: None,
                    extra_reference_images: Vec::new(),
                    has_official_pe: false,
                    arm1_raw: make_arm(PromptExpanderArm::Raw, 5.5),
                    arm2_official_pe: ArmOutcome::not_applicable(
                        PromptExpanderArm::OfficialPe,
                        "no official PE",
                    ),
                    arm3_universal_qwen4: make_arm(PromptExpanderArm::UniversalQwen4, 6.8),
                    blind_mapping: deterministic_blind_order(
                        4219 + idx as u64,
                        "sdxl-pony",
                        &item_id,
                        false,
                    ),
                    blind_strip_path: None,
                    pairwise_matches: vec![make_win(
                        &item_id,
                        PromptExpanderArm::UniversalQwen4,
                        PromptExpanderArm::Raw,
                    )],
                }
            })
            .collect();

        let mut combined_recs = pe_recs.clone();
        combined_recs.extend(two_arm_recs);
        let report = build_prompt_expander_report(
            "cozy-prompt-expander-bench-v1",
            "abc1234",
            "h100-pod",
            "H100",
            "cozy-run:qwen4/ask",
            "cozy-run:qwen4/ask@h100-pod",
            VlmRubricPreset::VieScore,
            true,
            combined_recs,
        )
        .unwrap();

        assert_eq!(
            report.overall_ordering_verdict,
            OrderingVerdict::Confirmed,
            "mixed 3-arm (8.5>8.2>7.0) + 2-arm (6.8>5.5) must be CONFIRMED, got notes: {}",
            report.overall_ordering_notes
        );

        // Guard: if 2-arm cohort regresses so overall Arm 3 <= Arm 1, overall must NOT be Confirmed.
        let regressed_2arm_recs: Vec<ItemComparisonRecord> = (0..MIN_CONFIRMED_PAIRED_ITEMS)
            .map(|idx| {
                let item_id = format!("pe_sdxl_{:02}_cyber_samurai", idx + 1);
                ItemComparisonRecord {
                    model: "sdxl-pony".to_owned(),
                    target: "sdxl/generate".to_owned(),
                    item_id: item_id.clone(),
                    track: EvalTrack::TextToImage,
                    category: "sdxl_dialect".to_owned(),
                    seed: 4219 + idx as u64,
                    raw_draft: "cyberpunk fox samurai".to_owned(),
                    intent_plain: "cyberpunk fox samurai".to_owned(),
                    reference_image: None,
                    extra_reference_images: Vec::new(),
                    has_official_pe: false,
                    arm1_raw: make_arm(PromptExpanderArm::Raw, 8.0),
                    arm2_official_pe: ArmOutcome::not_applicable(
                        PromptExpanderArm::OfficialPe,
                        "no official PE",
                    ),
                    arm3_universal_qwen4: make_arm(PromptExpanderArm::UniversalQwen4, 4.0),
                    blind_mapping: deterministic_blind_order(
                        4219 + idx as u64,
                        "sdxl-pony",
                        &item_id,
                        false,
                    ),
                    blind_strip_path: None,
                    pairwise_matches: vec![make_win(
                        &item_id,
                        PromptExpanderArm::Raw,
                        PromptExpanderArm::UniversalQwen4,
                    )],
                }
            })
            .collect();
        let mut regressed_recs = pe_recs;
        regressed_recs.extend(regressed_2arm_recs);
        let regressed_report = build_prompt_expander_report(
            "cozy-prompt-expander-bench-v1",
            "abc1234",
            "h100-pod",
            "H100",
            "cozy-run:qwen4/ask",
            "cozy-run:qwen4/ask@h100-pod",
            VlmRubricPreset::VieScore,
            true,
            regressed_recs,
        )
        .unwrap();
        assert_eq!(regressed_report.overall_ordering_verdict, OrderingVerdict::Partial);
    }

    #[test]
    fn arm_ranking_compares_matched_items_and_rejects_tiny_gap_confirmed() {
        let make_arm = |arm: PromptExpanderArm, sc: Option<f64>, status: ArmRunStatus| ArmOutcome {
            arm,
            status,
            prompt_sent: format!("prompt {arm}"),
            negative_prompt_sent: None,
            expanded_prompt: None,
            expander_label: None,
            rewrite_latency_ms: None,
            render_elapsed_s: Some(1.0),
            output_image: status.has_media().then(|| format!("out/{}.png", arm.as_str())),
            output_video: None,
            output_size: Some([512, 512]),
            contracts: None,
            signal: None,
            copy_paste: None,
            video: None,
            vlm: sc.map(|v| VieScore {
                sc: v,
                pq: None,
                overall: v,
                copy_paste_detected: false,
                rationale: "ok".to_owned(),
                raw_response: String::new(),
            }),
            vlm_components: BTreeMap::new(),
            ocr: None,
            geneval: None,
            dpg: None,
            absence: None,
            dinov2_i: None,
            error: String::new(),
        };

        // 1. Tiny positive gap (+0.05 SC on 5 items) must NOT be Confirmed.
        let tiny_gap_recs: Vec<ItemComparisonRecord> = (0..MIN_CONFIRMED_PAIRED_ITEMS)
            .map(|i| ItemComparisonRecord {
                model: "sdxl-pony".to_owned(),
                target: "sdxl/generate".to_owned(),
                item_id: format!("tiny_{i}"),
                track: EvalTrack::TextToImage,
                category: "sdxl_dialect".to_owned(),
                seed: 100 + i as u64,
                raw_draft: "fox".to_owned(),
                intent_plain: "fox".to_owned(),
                reference_image: None,
                extra_reference_images: Vec::new(),
                has_official_pe: false,
                arm1_raw: make_arm(PromptExpanderArm::Raw, Some(7.00), ArmRunStatus::Ok),
                arm2_official_pe: ArmOutcome::not_applicable(PromptExpanderArm::OfficialPe, "none"),
                arm3_universal_qwen4: make_arm(
                    PromptExpanderArm::UniversalQwen4,
                    Some(7.05),
                    ArmRunStatus::Ok,
                ),
                blind_mapping: deterministic_blind_order(100 + i as u64, "sdxl-pony", &format!("tiny_{i}"), false),
                blind_strip_path: None,
                pairwise_matches: Vec::new(),
            })
            .collect();
        let tiny_report = build_prompt_expander_report(
            "corpus",
            "sha",
            "m",
            "gpu",
            "rw",
            "judge",
            VlmRubricPreset::VieScore,
            true,
            tiny_gap_recs,
        )
        .unwrap();
        assert_ne!(
            tiny_report.overall_ordering_verdict,
            OrderingVerdict::Confirmed,
            "tiny +0.05 SC gap must not be Confirmed"
        );

        // 2. Unmatched successes: Arm 3 fails on 5 hard items where Arm 1 scores 5.0,
        // and loses on the 5 easy items (Arm 1 = 9.0, Arm 3 = 8.0).
        // Naive per-arm averages would rank Arm 3 (8.0) > Arm 1 (7.0)!
        // Matched-item comparison MUST see Arm 1 (9.0) > Arm 3 (8.0) and FAIL Arm 3.
        let mut unmatched_recs = Vec::new();
        for i in 0..5 {
            unmatched_recs.push(ItemComparisonRecord {
                model: "sdxl-pony".to_owned(),
                target: "sdxl/generate".to_owned(),
                item_id: format!("hard_{i}"),
                track: EvalTrack::TextToImage,
                category: "hard".to_owned(),
                seed: 200 + i as u64,
                raw_draft: "hard".to_owned(),
                intent_plain: "hard".to_owned(),
                reference_image: None,
                extra_reference_images: Vec::new(),
                has_official_pe: false,
                arm1_raw: make_arm(PromptExpanderArm::Raw, Some(5.0), ArmRunStatus::Ok),
                arm2_official_pe: ArmOutcome::not_applicable(PromptExpanderArm::OfficialPe, "none"),
                arm3_universal_qwen4: make_arm(
                    PromptExpanderArm::UniversalQwen4,
                    None,
                    ArmRunStatus::RenderFailed,
                ),
                blind_mapping: deterministic_blind_order(200 + i as u64, "sdxl-pony", &format!("hard_{i}"), false),
                blind_strip_path: None,
                pairwise_matches: Vec::new(),
            });
            unmatched_recs.push(ItemComparisonRecord {
                model: "sdxl-pony".to_owned(),
                target: "sdxl/generate".to_owned(),
                item_id: format!("easy_{i}"),
                track: EvalTrack::TextToImage,
                category: "easy".to_owned(),
                seed: 300 + i as u64,
                raw_draft: "easy".to_owned(),
                intent_plain: "easy".to_owned(),
                reference_image: None,
                extra_reference_images: Vec::new(),
                has_official_pe: false,
                arm1_raw: make_arm(PromptExpanderArm::Raw, Some(9.0), ArmRunStatus::Ok),
                arm2_official_pe: ArmOutcome::not_applicable(PromptExpanderArm::OfficialPe, "none"),
                arm3_universal_qwen4: make_arm(
                    PromptExpanderArm::UniversalQwen4,
                    Some(8.0),
                    ArmRunStatus::Ok,
                ),
                blind_mapping: deterministic_blind_order(300 + i as u64, "sdxl-pony", &format!("easy_{i}"), false),
                blind_strip_path: None,
                pairwise_matches: Vec::new(),
            });
        }
        let unmatched_report = build_prompt_expander_report(
            "corpus",
            "sha",
            "m",
            "gpu",
            "rw",
            "judge",
            VlmRubricPreset::VieScore,
            true,
            unmatched_recs,
        )
        .unwrap();
        assert_eq!(unmatched_report.overall_ordering_verdict, OrderingVerdict::Failed);
        assert_eq!(
            unmatched_report.models[0].best_arm_by_track.get("t2i").map(String::as_str),
            Some("arm1_raw"),
            "matched-item track winner must be arm1_raw (9.0 vs 8.0), not arm3_universal_qwen4"
        );
    }
}
