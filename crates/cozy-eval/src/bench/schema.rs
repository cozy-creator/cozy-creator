//! Core data types, 7-GPU target matrix, TensorHub dataset suite resolution, model specs,
//! kernel dispatch telemetry, normalized `cozy-eval` quality scores, and cache records.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::manifest::{
    BenchmarkSuite, EvalItem, EvalTrack, ModelModality, ModelSpec, PromptStyle, ReferenceAsset,
    canonical_model_name, default_model_catalog, discover_calcifer_base_and_token,
    pull_hub_dataset_via_calcifer, verify_suite_references_inner,
};
use crate::runner::bind_reference_tags;
use crate::{EvalError, Result};

/// Default TensorHub benchmark suite dataset (`suite.json` + reference assets).
pub const DEFAULT_BENCH_DATASET: &str = "fidika/cozy-bench-suite@1.0.0";

/// Target GPU specification in the Cozy benchmark matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct GpuProfile {
    /// Canonical GPU SKU slug (e.g. `"b200"`, `"h100-sxm5-80gb"`, `"rtx-5090"`).
    pub id: &'static str,
    /// Short display label for tables and report cards.
    pub name: &'static str,
    /// CUDA SM architecture string (e.g. `"sm_100"`, `"sm_90"`, `"sm_120"`, `"sm_89"`, `"sm_86"`).
    pub arch: &'static str,
    /// On-board VRAM in GiB.
    pub vram_gib: u32,
    /// Ordered `cozy machine rent` GPU SKU candidates (primary + fallbacks).
    pub rent_candidates: &'static [&'static str],
    /// Whether this GPU natively supports FP8 tensor-core paths (`sm_89+`).
    pub supports_fp8: bool,
    /// Whether ComfyUI is tried with its low-memory settings where VRAM runs out (12–16 GiB cards).
    pub lowvram_retry: bool,
    /// Whether this SKU is part of the mandatory 7-GPU release qualification matrix.
    pub in_target_matrix: bool,
}

/// Canonical GPU profiles covering all 7 required target GPUs (datacenter: `B200`, `H100`;
/// top 5 consumer GPUs: `RTX 5090`, `RTX 4090`, `RTX 5070 Ti`, `RTX 3090`, `RTX 3060`) plus
/// `RTX PRO 6000`.
pub const GPU_PROFILES: &[GpuProfile] = &[
    GpuProfile {
        id: "b200",
        name: "B200",
        arch: "sm_100",
        vram_gib: 180,
        rent_candidates: &["b200", "b200-sxm", "b200-pcie"],
        supports_fp8: true,
        lowvram_retry: false,
        in_target_matrix: true,
    },
    GpuProfile {
        id: "h100-sxm5-80gb",
        name: "H100",
        arch: "sm_90",
        vram_gib: 80,
        rent_candidates: &["h100-sxm5-80gb", "h100-nvl", "h100-pcie"],
        supports_fp8: true,
        lowvram_retry: false,
        in_target_matrix: true,
    },
    GpuProfile {
        id: "rtx-5090",
        name: "RTX 5090",
        arch: "sm_120",
        vram_gib: 32,
        rent_candidates: &["rtx-5090"],
        supports_fp8: true,
        lowvram_retry: false,
        in_target_matrix: true,
    },
    GpuProfile {
        id: "rtx-4090",
        name: "RTX 4090",
        arch: "sm_89",
        vram_gib: 24,
        rent_candidates: &["rtx-4090"],
        supports_fp8: true,
        lowvram_retry: false,
        in_target_matrix: true,
    },
    GpuProfile {
        id: "rtx-5070-ti",
        name: "RTX 5070 Ti",
        arch: "sm_120",
        vram_gib: 16,
        rent_candidates: &["rtx-5070-ti"],
        supports_fp8: true,
        lowvram_retry: true,
        in_target_matrix: true,
    },
    GpuProfile {
        id: "rtx-3090",
        name: "RTX 3090",
        arch: "sm_86",
        vram_gib: 24,
        rent_candidates: &["rtx-3090"],
        supports_fp8: false,
        lowvram_retry: false,
        in_target_matrix: true,
    },
    GpuProfile {
        id: "rtx-3060",
        name: "RTX 3060",
        arch: "sm_86",
        vram_gib: 12,
        rent_candidates: &["rtx-3060"],
        supports_fp8: false,
        lowvram_retry: true,
        in_target_matrix: true,
    },
    GpuProfile {
        id: "rtx-pro-6000",
        name: "RTX PRO 6000",
        arch: "sm_120",
        vram_gib: 96,
        rent_candidates: &["rtx-pro-6000", "rtx-pro-6000-wk", "rtx-pro-6000-maxq"],
        supports_fp8: true,
        lowvram_retry: false,
        in_target_matrix: false,
    },
];

/// Canonical IDs of the 7 mandatory target GPUs (datacenter: `b200`, `h100-sxm5-80gb`;
/// top 5 consumer GPUs: `rtx-5090`, `rtx-4090`, `rtx-5070-ti`, `rtx-3090`, `rtx-3060`).
pub const TARGET_GPU_IDS: &[&str] = &[
    "b200",
    "h100-sxm5-80gb",
    "rtx-5090",
    "rtx-4090",
    "rtx-5070-ti",
    "rtx-3090",
    "rtx-3060",
];

/// Look up a [`GpuProfile`] by canonical ID, fallback rent slug, or human display name.
pub fn gpu_profile(id_or_alias: &str) -> Option<&'static GpuProfile> {
    let norm = normalize_gpu_id(id_or_alias);
    GPU_PROFILES.iter().find(|p| p.id == norm)
}

/// Normalize a raw GPU label or rent SKU into a canonical [`GpuProfile::id`].
pub fn normalize_gpu_id(raw: &str) -> String {
    let lowered = raw.trim().to_ascii_lowercase().replace(['_', ' '], "-");
    match lowered.as_str() {
        "b200" | "b200-sxm" | "b200-pcie" | "nvidia-b200" => "b200".to_owned(),
        "h100" | "h100-sxm" | "h100-sxm5" | "h100-sxm5-80gb" | "h100-nvl" | "h100-pcie"
        | "h100-80gb" | "nvidia-h100" => "h100-sxm5-80gb".to_owned(),
        "rtx-5090" | "5090" | "rtx5090" | "geforce-rtx-5090" => "rtx-5090".to_owned(),
        "rtx-4090" | "4090" | "rtx4090" | "geforce-rtx-4090" => "rtx-4090".to_owned(),
        "rtx-5070-ti" | "5070-ti" | "5070ti" | "rtx5070ti" | "geforce-rtx-5070-ti" => {
            "rtx-5070-ti".to_owned()
        }
        "rtx-3090" | "3090" | "rtx3090" | "geforce-rtx-3090" | "nvidia-geforce-rtx-3090"
        | "rtx-3090-24gb" => "rtx-3090".to_owned(),
        "rtx-3060" | "3060" | "rtx3060" | "geforce-rtx-3060" | "rtx-3060-12gb" => {
            "rtx-3060".to_owned()
        }
        "rtx-pro-6000"
        | "pro-6000"
        | "rtx-pro-6000-wk"
        | "rtx-pro-6000-maxq"
        | "rtx-pro-6000-blackwell" => "rtx-pro-6000".to_owned(),
        other => {
            if other.contains("b200") {
                "b200".to_owned()
            } else if other.contains("h100") {
                "h100-sxm5-80gb".to_owned()
            } else if other.contains("5070-ti") || other.contains("5070ti") {
                "rtx-5070-ti".to_owned()
            } else if other.contains("5090") {
                "rtx-5090".to_owned()
            } else if other.contains("4090") {
                "rtx-4090".to_owned()
            } else if other.contains("3090") {
                "rtx-3090".to_owned()
            } else if other.contains("3060") {
                "rtx-3060".to_owned()
            } else if other.contains("pro-6000") {
                "rtx-pro-6000".to_owned()
            } else {
                other.to_owned()
            }
        }
    }
}

/// Canonical reference exact attention kernel ID used as the quality & speedup baseline.
pub const EXACT_REF_KERNEL_ID: &str = "cudnn";

/// Minimum luminance SSIM expected when comparing an exact kernel (`is_lossy == false`) against
/// the `cudnn` reference baseline; lower values flag unexpected numerical drift.
pub const EXACT_KERNEL_MIN_SSIM: f64 = 0.995;

/// Minimum luminance SSIM vs exact `cudnn` reference required for a lossy kernel to pass the
/// quality floor for Data-Driven Winner selection.
pub const LOSSY_QUALITY_FLOOR_SSIM: f64 = 0.85;

/// Minimum VIEScore Overall delta (`candidate - cudnn_ref`) required for a lossy kernel to pass
/// the quality floor when VLM judging is enabled.
pub const LOSSY_QUALITY_FLOOR_VIE_DELTA: f64 = -0.3;

/// Kernel setting specification swept across GPUs and models in `cozy-eval bench kernel-sweep`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct KernelSettingSpec {
    /// Canonical kernel setting identifier (e.g. `"cudnn"`, `"flash-attention"`, `"fp16-accum"`, `"int8-mma"`).
    pub id: &'static str,
    /// Human-readable display label shown in tables and reports.
    pub label: &'static str,
    /// Explicit CLI value passed via `cozy run --attention-kernel <kernel>` (zero env vars).
    pub cli_attention_kernel: Option<&'static str>,
    /// Optional explicit CLI profile pin (`--attention-kernel profile=<profile>`).
    pub cli_profile: Option<&'static str>,
    /// Whether this kernel performs lossy/quantized computation (must be quality-scored vs `cudnn`).
    pub is_lossy: bool,
    /// Supported CUDA SM architectures (`"sm_80"`, `"sm_86"`, `"sm_89"`, `"sm_90"`, `"sm_100"`, `"sm_120"`).
    pub supported_arches: &'static [&'static str],
    /// Concise technical notes surfaced in CLI summaries and Tab 5.
    pub notes: &'static str,
}

impl KernelSettingSpec {
    /// Whether this kernel setting is supported on the given CUDA SM arch string (e.g. `"sm_120"`).
    pub fn supports_arch(&self, arch: &str) -> bool {
        let norm = arch.trim().to_ascii_lowercase();
        self.supported_arches
            .iter()
            .any(|a| a.eq_ignore_ascii_case(&norm))
    }

    /// Resolve the explicit `--attention-kernel` CLI pin argument for this setting (zero env vars).
    pub fn cli_pin_arg(&self) -> Option<String> {
        if let Some(k) = self.cli_attention_kernel {
            Some(k.to_owned())
        } else {
            self.cli_profile.map(|p| format!("profile={p}"))
        }
    }

    /// Strassen telemetry kernel names that satisfy this kernel setting pin.
    pub fn expected_observed_tokens(&self) -> &'static [&'static str] {
        match self.id {
            "cudnn" => &["cudnn", "cudnn-gqa", "cudnn-causal"],
            "flash-attention" => &["flash-attention", "flash-attention-scalar"],
            "fp16-accum" => &["fp16-accum"],
            "int8-mma" => &["int8-mma"],
            "block-sparse-int8-mma" => &["block-sparse-int8-mma"],
            "int8-fp8-wgmma" => &["int8-fp8-wgmma"],
            "fp8-tcgen05" => &["fp8-tcgen05"],
            "block-sparse-int8-fp8-wgmma" => &["block-sparse-int8-fp8-wgmma"],
            "block-sparse-fp8-tcgen05" => &["block-sparse-fp8-tcgen05"],
            _ => &[],
        }
    }
}

/// Canonical catalog of exact and lossy attention kernel settings benchmarked for speed × quality.
pub const KERNEL_SETTINGS: &[KernelSettingSpec] = &[
    // Exact kernels (`is_lossy: false`)
    KernelSettingSpec {
        id: "cudnn",
        label: "cuDNN 9 (Exact Ref)",
        cli_attention_kernel: Some("cudnn"),
        cli_profile: None,
        is_lossy: false,
        supported_arches: &["sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120"],
        notes: "Reference exact BF16/FP16 cuDNN 9 attention baseline",
    },
    KernelSettingSpec {
        id: "flash-attention",
        label: "FlashAttention-2 (Exact)",
        cli_attention_kernel: Some("flash-attention"),
        cli_profile: None,
        is_lossy: false,
        supported_arches: &["sm_80", "sm_86", "sm_89", "sm_120"],
        notes: "Exact FlashAttention-2 MMA attention kernel",
    },
    KernelSettingSpec {
        id: "fp16-accum",
        label: "FP16-Accum (Exact GeForce)",
        cli_attention_kernel: Some("fp16-accum"),
        cli_profile: None,
        is_lossy: false,
        supported_arches: &["sm_86", "sm_89", "sm_120"],
        notes: "Exact GeForce FP16-accum FlashAttention",
    },
    // Lossy / quantized kernels (`is_lossy: true` — quality-gated vs `cudnn`)
    KernelSettingSpec {
        id: "int8-mma",
        label: "INT8 MMA (Lossy)",
        cli_attention_kernel: Some("int8-mma"),
        cli_profile: None,
        is_lossy: true,
        supported_arches: &["sm_80", "sm_86", "sm_89", "sm_120"],
        notes: "Quantized INT8 dense attention (lossy; quality-scored vs cudnn)",
    },
    KernelSettingSpec {
        id: "block-sparse-int8-mma",
        label: "Block-Sparse INT8 MMA (Lossy · H3 Video)",
        cli_attention_kernel: Some("block-sparse-int8-mma"),
        cli_profile: None,
        is_lossy: true,
        supported_arches: &["sm_80", "sm_86", "sm_89", "sm_120"],
        notes: "Block-sparse INT8 MMA attention for H3 video (lossy; quality-scored vs cudnn)",
    },
    KernelSettingSpec {
        id: "int8-fp8-wgmma",
        label: "INT8+FP8 WGMMA (Lossy)",
        cli_attention_kernel: Some("int8-fp8-wgmma"),
        cli_profile: None,
        is_lossy: true,
        supported_arches: &["sm_90"],
        notes: "Hopper sm_90 WGMMA INT8 QK^T + FP8 PV quantized attention (lossy)",
    },
    KernelSettingSpec {
        id: "fp8-tcgen05",
        label: "FP8 tcgen05 (Lossy)",
        cli_attention_kernel: Some("fp8-tcgen05"),
        cli_profile: None,
        is_lossy: true,
        supported_arches: &["sm_100", "sm_103"],
        notes: "Blackwell tcgen05 Hadamard-FP8 dense attention (lossy)",
    },
    KernelSettingSpec {
        id: "block-sparse-int8-fp8-wgmma",
        label: "Block-Sparse WGMMA (Lossy · H3 Video)",
        cli_attention_kernel: Some("block-sparse-int8-fp8-wgmma"),
        cli_profile: None,
        is_lossy: true,
        supported_arches: &["sm_90"],
        notes: "Hopper sm_90 WGMMA block-sparse attention for H3 video (lossy)",
    },
    KernelSettingSpec {
        id: "block-sparse-fp8-tcgen05",
        label: "Block-Sparse FP8 tcgen05 (Lossy · H3 Video)",
        cli_attention_kernel: Some("block-sparse-fp8-tcgen05"),
        cli_profile: None,
        is_lossy: true,
        supported_arches: &["sm_100", "sm_103"],
        notes: "Blackwell sm_100/sm_103 tcgen05 block-sparse FP8 attention for H3 video (lossy)",
    },
];

/// Normalize a raw kernel setting ID (`_`/whitespace -> `-`, lowercase).
pub fn normalize_kernel_setting_id(raw: &str) -> String {
    raw.trim().to_ascii_lowercase().replace(['_', ' '], "-")
}

/// Look up a [`KernelSettingSpec`] by canonical ID or underscore/case variant.
pub fn find_kernel_setting(id: &str) -> Option<&'static KernelSettingSpec> {
    let norm = normalize_kernel_setting_id(id);
    KERNEL_SETTINGS.iter().find(|k| k.id == norm)
}

/// Return all [`KERNEL_SETTINGS`] supported on `arch` (e.g. `"sm_86"`, `"sm_89"`, `"sm_90"`,
/// `"sm_100"`, `"sm_120"`), preserving canonical order (`cudnn` exact reference first).
pub fn kernel_settings_for_arch(arch: &str) -> Vec<&'static KernelSettingSpec> {
    KERNEL_SETTINGS
        .iter()
        .filter(|k| k.supports_arch(arch))
        .collect()
}

/// A benchmark prompt case (image or video) with optional references, OCR targets, and sizing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptCase {
    /// Stable case slug (`"t2i"`, `"poster"`, `"edit"`, `"multi_char"`, `"same_subject"`, `"h3_turbo_15s"`, ...).
    pub id: String,
    /// Human-readable title displayed in reports.
    pub title: String,
    /// Task category (`"t2i"`, `"ocr"`, `"edit"`, `"multi_ref"`, `"character_sheet"`, `"video"`).
    pub category: String,
    /// Output media kind (`"image"` or `"video"`).
    #[serde(default = "default_media_kind")]
    pub media_kind: String,
    /// Original user prompt (sent verbatim for `raw` arm, or rewritten for `official`/`qwen4`).
    pub prompt: String,
    /// Optional Cozy-formatted prompt with `<edit:ref1>` / `<ref1>` tags (defaults to `prompt`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cozy_prompt: Option<String>,
    /// Local reference image/video paths (absolute or relative to suite file).
    #[serde(default)]
    pub ref_paths: Vec<String>,
    /// Role for each reference (`"edit"` or `"ref"`).
    #[serde(default)]
    pub ref_roles: Vec<String>,
    /// Default RNG seed.
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Optional target width in pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    /// Optional target height in pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// Optional aspect ratio string (e.g. `"1:1"`, `"3:2"`, `"2:3"`, `"16:9"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<String>,
    /// Optional video clip duration in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_s: Option<f32>,
    /// Whether generated video is expected to contain an audio stream.
    #[serde(default)]
    pub expect_audio: bool,
    /// Whether the scene centers on human face identity (enables FaceID evaluation).
    #[serde(default)]
    pub is_human: bool,
    /// Whether an edit/reference scene intentionally transforms background/lighting.
    #[serde(default)]
    pub expect_scene_change: bool,
    /// Exact text strings expected to appear in the output (for OCR grading).
    #[serde(default)]
    pub expected_text: Vec<String>,
    /// Optional desired/expected output image paths to grade generated outputs against
    /// (resolved relative to the suite or materialized dataset directory).
    #[serde(
        default,
        alias = "target_paths",
        alias = "desired_outputs",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub expected_outputs: Vec<String>,
    /// The item of a public dataset this case was read from, with what its graders ask.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item: Option<EvalItem>,
}

fn default_media_kind() -> String {
    "image".to_owned()
}

fn default_seed() -> u64 {
    42
}

impl PromptCase {
    /// A public dataset's item as a case: its words and pictures as `cozy-eval run` sends them.
    fn from_dataset_item(mut item: EvalItem, dataset_dir: &Path) -> Result<Self> {
        if item.video_path().is_some() {
            return Err(EvalError::Manifest(format!("item `{}` starts from a video, which `cozy-eval run` takes and the bench doesn't", item.id)));
        }
        let at = |path: &str| dataset_dir.join(path).to_string_lossy().into_owned();
        for asset in item.reference.iter_mut().chain(&mut item.extra_references) {
            asset.path = asset.path.as_deref().map(at);
        }
        item.input_image = item.input_image.as_deref().map(at);
        let ref_paths: Vec<String> = item.all_reference_paths().into_iter().map(str::to_owned).collect();
        let prompt = item.effective_prompt_plain().to_owned();
        let sent = bind_reference_tags(&item.prompt, ref_paths.len(), item.track == EvalTrack::ImageEdit, false);
        Ok(Self {
            id: item.id.clone(),
            title: item.id.clone(),
            category: item.category.clone(),
            media_kind: item.track.modality().as_str().to_owned(),
            cozy_prompt: (sent != prompt).then_some(sent),
            prompt,
            ref_paths,
            ref_roles: Vec::new(),
            seed: item.seed.unwrap_or_else(default_seed),
            width: None,
            height: None,
            aspect_ratio: item.aspect_ratio.clone(),
            duration_s: item.duration_s.map(|seconds| seconds as f32),
            expect_audio: item.expect_audio,
            is_human: item.is_human,
            expect_scene_change: item.expect_scene_change,
            expected_text: item.expected_text.clone(),
            expected_outputs: Vec::new(),
            item: Some(item),
        })
    }

    /// The runner and the image copy guard must agree on which inputs require an edit.
    pub(crate) fn is_edit_reference(&self, index: usize) -> bool {
        (index == 0 && self.eval_track() == EvalTrack::ImageEdit)
            || self.ref_roles.get(index).is_some_and(|role| role.eq_ignore_ascii_case("edit"))
    }

    pub(crate) fn edit_roles(&self) -> Vec<bool> {
        (0..self.ref_paths.len()).map(|i| self.is_edit_reference(i)).collect()
    }

    /// Map this case's category/media kind to the canonical [`EvalTrack`] used by `cozy-eval`.
    pub fn eval_track(&self) -> EvalTrack {
        if let Some(item) = &self.item {
            return item.track;
        }
        if self.media_kind.eq_ignore_ascii_case("video")
            || self.category.eq_ignore_ascii_case("video")
        {
            EvalTrack::VideoGeneration
        } else if self.category.eq_ignore_ascii_case("edit") {
            EvalTrack::ImageEdit
        } else if !self.ref_paths.is_empty()
            || matches!(
                self.category.as_str(),
                "ref" | "multi_ref" | "character_sheet"
            )
        {
            EvalTrack::ReferenceIdentity
        } else {
            EvalTrack::TextToImage
        }
    }

    /// Convert into an [`EvalItem`] so `cozy-eval`'s VLM / OCR / FaceID / SSIM scorers can run directly.
    pub fn to_eval_item(&self) -> EvalItem {
        if let Some(item) = &self.item {
            return item.clone();
        }
        let track = self.eval_track();
        let primary_ref = self.ref_paths.first().map(|p| ReferenceAsset {
            path: Some(p.clone()),
            url: None,
            sha256: None,
            width: None,
            height: None,
        });
        let extra_references: Vec<ReferenceAsset> = self
            .ref_paths
            .iter()
            .skip(1)
            .map(|p| ReferenceAsset {
                path: Some(p.clone()),
                url: None,
                sha256: None,
                width: None,
                height: None,
            })
            .collect();
        EvalItem {
            id: self.id.clone(),
            track,
            category: self.category.clone(),
            prompt: self.prompt.clone(),
            prompt_plain: self.prompt.clone(),
            reference: primary_ref,
            extra_references,
            input_image: None,
            input_video: None,
            aspect_ratio: self.aspect_ratio.clone(),
            duration_s: self.duration_s.map(|d| d.round().max(0.0) as u32),
            expect_audio: self.expect_audio,
            audio_prompt: None,
            seed: Some(self.seed),
            is_human: self.is_human,
            expect_scene_change: self.expect_scene_change,
            diagnostic_priority: true,
            expected_checks: Vec::new(),
            dpg_questions: Vec::new(),
            vqa_questions: Vec::new(),
            expected_text: self.expected_text.clone(),
            geneval_constraints: Vec::new(),
            source_dataset: "cozy-bench".to_owned(),
            source_id: self.id.clone(),
        }
    }
    /// Whether this case's category or prompt tags require at least one input reference image.
    pub fn requires_references(&self) -> bool {
        if let Some(item) = &self.item {
            return item.track == EvalTrack::ImageEdit || !self.ref_paths.is_empty();
        }
        let base_prompt = self.cozy_prompt.as_deref().unwrap_or(&self.prompt);
        matches!(
            self.category.to_ascii_lowercase().as_str(),
            "edit" | "ref" | "multi_ref" | "character_sheet"
        ) || base_prompt.contains("<ref1>")
            || base_prompt.contains("<edit:ref1>")
    }
}

/// Load a prompt suite from JSON (accepts a JSON array of [`PromptCase`], `{ "cases": [...] }`,
/// or `{ "items": [...] }`), or a public dataset's manifest ([`BenchmarkSuite`], whose items each name
/// their track). Relative `ref_paths` and `expected_outputs` are resolved against the suite file's
/// parent directory.
pub fn load_prompt_suite(path: &Path) -> Result<Vec<PromptCase>> {
    load_prompt_suite_inner(path, true)
}

fn load_prompt_suite_inner(path: &Path, allow_absolute_paths: bool) -> Result<Vec<PromptCase>> {
    let raw = fs::read_to_string(path)?;
    let val: Value = serde_json::from_str(&raw)?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    if val.pointer("/items/0/track").is_some() {
        let suite = BenchmarkSuite::load_from_path(path)?;
        verify_suite_references_inner(&suite, base_dir, allow_absolute_paths)?;
        return suite.items.into_iter().map(|item| PromptCase::from_dataset_item(item, base_dir)).collect();
    }
    let mut cases: Vec<PromptCase> = if val.is_array() {
        serde_json::from_value(val)?
    } else if let Some(arr) = val.get("cases") {
        serde_json::from_value(arr.clone())?
    } else if let Some(arr) = val.get("items") {
        serde_json::from_value(arr.clone())?
    } else {
        return Err(EvalError::Config(format!(
            "unsupported prompt suite JSON at {} (expected array or object with `cases`/`items`)",
            path.display()
        )));
    };
    let resolve_list = |case_id: &str, field: &str, list: &mut [String]| -> Result<()> {
        for raw_path in list.iter_mut() {
            let p = Path::new(raw_path.as_str());
            if p.is_absolute() {
                if !allow_absolute_paths {
                    return Err(EvalError::Manifest(format!(
                        "case `{case_id}` has absolute {field} path `{raw_path}` inside a dataset suite"
                    )));
                }
            } else {
                if !allow_absolute_paths {
                    api::hub::datasets::validate_dataset_path(raw_path).map_err(|e| {
                        EvalError::Manifest(format!(
                            "case `{case_id}` has unsafe path for {field} `{raw_path}`: {e}"
                        ))
                    })?;
                }
                *raw_path = base_dir.join(p).to_string_lossy().into_owned();
            }
        }
        Ok(())
    };
    for case in &mut cases {
        resolve_list(&case.id, "ref_paths", &mut case.ref_paths)?;
        resolve_list(&case.id, "expected_outputs", &mut case.expected_outputs)?;
    }
    Ok(cases)
}

/// Verify that all declared `ref_paths` and `expected_outputs` exist on disk and that any
/// edit/reference case supplies at least one reference path.
pub fn validate_prompt_suite_assets(cases: &[PromptCase]) -> Result<()> {
    for case in cases {
        if case.requires_references() && case.ref_paths.is_empty() {
            return Err(EvalError::Manifest(format!(
                "case `{}` (category `{}`) requires reference images, but `ref_paths` is empty",
                case.id, case.category
            )));
        }
        for rp in &case.ref_paths {
            if !Path::new(rp).is_file() {
                return Err(EvalError::Manifest(format!(
                    "case `{}` reference image missing on disk: `{rp}`",
                    case.id
                )));
            }
        }
        for ep in &case.expected_outputs {
            if !Path::new(ep).is_file() {
                return Err(EvalError::Manifest(format!(
                    "case `{}` expected output image missing on disk: `{ep}`",
                    case.id
                )));
            }
        }
    }
    Ok(())
}

/// Pull and materialize a TensorHub benchmark suite dataset (`<org>/<name>[@<rev>]`) via
/// Calcifer, load `suite.json` (or `manifest.json`, or `suite_override`), resolve relative
/// `ref_paths` and `expected_outputs` against the materialized snapshot directory, and verify
/// every referenced file exists on disk.
pub async fn resolve_hub_bench_suite_with_calcifer(
    base_url: &str,
    token: Option<&str>,
    cas: &api::hub::datasets::LocalDatasetCas,
    spec: &str,
    suite_override: Option<&Path>,
) -> Result<(Vec<PromptCase>, PathBuf, api::hub::datasets::PullResult)> {
    let pulled = pull_hub_dataset_via_calcifer(base_url, token, cas, spec).await?;
    let mat_dir = pulled.materialized_dir.clone();
    let cases = match suite_override {
        Some(path) => load_prompt_suite_inner(path, true)?,
        None => {
            let suite_json = mat_dir.join("suite.json");
            let manifest_json = mat_dir.join("manifest.json");
            if suite_json.is_file() {
                load_prompt_suite_inner(&suite_json, false)?
            } else if manifest_json.is_file() {
                load_prompt_suite_inner(&manifest_json, false)?
            } else {
                return Err(EvalError::Manifest(format!(
                    "dataset `{spec}` contains neither `suite.json` nor `manifest.json` at {}; publish a suite manifest with the dataset or pass `--suite <path.json>`",
                    mat_dir.display()
                )));
            }
        }
    };
    validate_prompt_suite_assets(&cases)?;
    Ok((cases, mat_dir, pulled))
}

/// Synchronous CLI entrypoint wrapping [`resolve_hub_bench_suite_with_calcifer`] via local
/// Calcifer (`calcifer.lock.holder`) and the default local dataset CAS.
pub fn resolve_hub_bench_suite(
    spec: &str,
    suite_override: Option<&Path>,
) -> Result<(Vec<PromptCase>, PathBuf, api::hub::datasets::PullResult)> {
    let (base_url, token) = discover_calcifer_base_and_token()?;
    let cas = api::hub::datasets::LocalDatasetCas::default_cache();
    let rt = tokio::runtime::Runtime::new()
        .map_err(|e| EvalError::Config(format!("failed to create async runtime: {e}")))?;
    rt.block_on(resolve_hub_bench_suite_with_calcifer(
        &base_url,
        token.as_deref(),
        &cas,
        spec,
        suite_override,
    ))
}

/// Model benchmark specification mapping a canonical model ID to Cozy CLI targets, fal.ai endpoints,
/// Prompt Enhancer capabilities, and ComfyUI workload cells.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelBenchSpec {
    /// Canonical benchmark model slug.
    pub id: String,
    /// Human-readable display name.
    pub display_name: String,
    /// Primary output media kind (`"image"`, `"video"`, or `"text"`).
    pub media_kind: String,
    /// Cozy CLI target for text-to-image / text-to-video (e.g. `"qwen-image-2/image"`).
    pub cozy_target: String,
    /// Optional Cozy CLI target for edit / image-reference runs (defaults to `cozy_target`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cozy_edit_target: Option<String>,
    /// Optional fal.ai endpoint for T2I / T2V.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fal_t2i_endpoint: Option<String>,
    /// Optional fal.ai endpoint for edit / reference cases.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fal_edit_endpoint: Option<String>,
    /// Whether this model supports Cozy's Qwen-4 custom prompt rewriter.
    #[serde(default = "default_true")]
    pub supports_qwen4_pe: bool,
    /// ComfyUI benchmark cell IDs associated with this model.
    #[serde(default)]
    pub comfyui_cells: Vec<String>,
    /// Prompt cases supported by this model (`t2i`, `poster`, `edit`, `multi_char`, `same_subject`, `h3_turbo_15s`, ...).
    #[serde(default)]
    pub supported_cases: Vec<String>,
    /// Default step count (if fixed/known).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_steps: Option<u32>,
    /// Default extra Cozy request JSON fields (e.g. `{"turbo": true}`).
    #[serde(default)]
    pub extra_cozy_fields: BTreeMap<String, Value>,
    /// Minimum VRAM (GiB) to run comfortably without severe offload.
    #[serde(default = "default_min_vram")]
    pub min_vram_gib: u32,
    /// Matched Cozy execution/precision lane (`"fp8"`, `"int8"`, `"bf16"`) used for apples-to-apples
    /// ComfyUI parity when `--lane` is not explicitly overridden.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_lane: Option<String>,
    /// Matched ComfyUI weight dtype (`"fp8_e4m3fn"`, `"int8_convrot"`, `"bf16"`) paired with
    /// [`Self::target_lane`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comfy_weight_dtype: Option<String>,
    /// Extra per-model ComfyUI runner flags enforcing recipe parity (e.g. official SDXL 4K
    /// HiDiffusion blocks/schedule instead of `ApplyRAUNetSimple` `SDXL_ultra`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub comfy_recipe_flags: Vec<String>,
    /// Optional precision / parity note surfaced in the Cozy vs ComfyUI tab.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision_note: Option<String>,
}

fn default_true() -> bool {
    true
}

fn default_min_vram() -> u32 {
    12
}

impl ModelBenchSpec {
    /// Resolve the Cozy target for a given prompt case.
    pub fn cozy_target_for_case(&self, case: &PromptCase) -> &str {
        if !case.ref_paths.is_empty()
            && let Some(ref edit) = self.cozy_edit_target
        {
            return edit.as_str();
        }
        self.cozy_target.as_str()
    }

    /// Whether the tool that runs `case` declares a prompt enhancer of its own, which is the `official` arm.
    pub fn has_official_pe(&self, case: &PromptCase) -> bool {
        api::builtins::tool_of(self.cozy_target_for_case(case)).is_some_and(|tool| tool.native_rewriter.is_some())
    }

    /// Resolve the fal.ai endpoint for a given prompt case.
    pub fn fal_endpoint_for_case(&self, case: &PromptCase) -> Option<&str> {
        if !case.ref_paths.is_empty() {
            self.fal_edit_endpoint.as_deref()
        } else {
            self.fal_t2i_endpoint.as_deref()
        }
    }

    /// Whether this model runs `case`: one of the bench's own by its ID, a public dataset's item as the catalog says.
    pub fn supports_case(&self, case: &PromptCase) -> bool {
        match &case.item {
            Some(item) => catalog().iter().any(|spec| spec.name == self.id && spec.supports_item(item)),
            None => self.supported_cases.contains(&case.id),
        }
    }

    /// Whether this model has a verified ComfyUI recipe for `case_id` (requires both general
    /// case support and explicit membership in `comfyui_cells`).
    pub fn supports_comfyui_case(&self, case_id: &str) -> bool {
        self.supported_cases.iter().any(|c| c == case_id) && self.comfyui_cells.iter().any(|c| c == case_id)
    }

    /// Resolve the matched Cozy `--lane` for `gpu_sku` (falling back from `fp8` to `bf16` on
    /// non-FP8 GPUs such as RTX 3060 `sm_86`).
    pub fn resolved_cozy_lane(&self, gpu_sku: Option<&str>) -> Option<String> {
        let lane = self.target_lane.as_deref()?;
        let non_fp8 = gpu_sku
            .and_then(gpu_profile)
            .is_some_and(|p| !p.supports_fp8);
        if non_fp8 && lane.eq_ignore_ascii_case("fp8") {
            Some("bf16".to_owned())
        } else {
            Some(lane.to_owned())
        }
    }

    /// Resolve the matched ComfyUI `(weight_dtype, extra_cli_flags, fallback_applied)` for `gpu_sku`.
    pub fn resolved_comfy_precision(&self, gpu_sku: &str) -> (Option<String>, Vec<String>, bool) {
        let non_fp8 = gpu_profile(gpu_sku).is_some_and(|p| !p.supports_fp8);
        let mut flags = Vec::new();
        let mut fallback_applied = false;
        let effective_dtype = match self.comfy_weight_dtype.as_deref() {
            Some(dt) if non_fp8 && dt.to_ascii_lowercase().starts_with("fp8") => {
                fallback_applied = true;
                flags.push("--force-fp16".to_owned());
                flags.push("--weight-dtype bf16".to_owned());
                Some("bf16".to_owned())
            }
            Some(dt) => {
                if non_fp8 {
                    flags.push("--force-fp16".to_owned());
                }
                flags.push(format!("--weight-dtype {dt}"));
                if dt.to_ascii_lowercase().starts_with("fp8") {
                    flags.push("--fast fp8_matrix_mult".to_owned());
                }
                Some(dt.to_owned())
            }
            None => {
                if non_fp8 {
                    flags.push("--force-fp16".to_owned());
                    Some("fp16".to_owned())
                } else {
                    None
                }
            }
        };
        flags.extend(self.comfy_recipe_flags.iter().cloned());
        (effective_dtype, flags, fallback_applied)
    }
}

/// Data-only external oracle & benchmark harness overlay loaded from `oracles.json`
/// (Fal endpoints, ComfyUI cells, matched precision lanes, expected step schedules, VRAM hints).
#[derive(Debug, Clone, Default, Deserialize)]
struct BenchOracleOverlay {
    #[serde(default)]
    cozy_target: Option<String>,
    #[serde(default)]
    cozy_edit_target: Option<String>,
    #[serde(default)]
    fal_t2i_endpoint: Option<String>,
    #[serde(default)]
    fal_edit_endpoint: Option<String>,
    #[serde(default)]
    comfyui_cells: Vec<String>,
    #[serde(default)]
    supported_cases: Option<Vec<String>>,
    #[serde(default)]
    default_steps: Option<u32>,
    #[serde(default)]
    extra_cozy_fields: BTreeMap<String, Value>,
    #[serde(default)]
    min_vram_gib: Option<u32>,
    #[serde(default)]
    target_lane: Option<String>,
    #[serde(default)]
    comfy_weight_dtype: Option<String>,
    #[serde(default)]
    comfy_recipe_flags: Vec<String>,
    #[serde(default)]
    precision_note: Option<String>,
}

const ORACLES_JSON: &str = include_str!("oracles.json");

fn oracle_overlays() -> &'static BTreeMap<String, BenchOracleOverlay> {
    static OVERLAYS: OnceLock<BTreeMap<String, BenchOracleOverlay>> = OnceLock::new();
    OVERLAYS.get_or_init(|| {
        serde_json::from_str(ORACLES_JSON).expect("embedded bench/oracles.json must be valid JSON")
    })
}

fn catalog() -> &'static [ModelSpec] {
    static CATALOG: OnceLock<Vec<ModelSpec>> = OnceLock::new();
    CATALOG.get_or_init(default_model_catalog)
}

/// Built-in catalog of all active servable benchmark models, projected directly from
/// [`crate::manifest::default_model_catalog`] (`api::builtins`) and merged with data-only
/// external Fal / ComfyUI oracle overlays from `bench/oracles.json`.
pub fn default_model_specs() -> Vec<ModelBenchSpec> {
    let overlays = oracle_overlays();
    let all_five = || {
        vec![
            "t2i".to_owned(),
            "poster".to_owned(),
            "edit".to_owned(),
            "multi_char".to_owned(),
            "same_subject".to_owned(),
        ]
    };

    catalog()
        .iter()
        .filter(|spec| spec.primary)
        .cloned()
        .map(|spec| {
            let overlay = overlays.get(&spec.name).cloned().unwrap_or_default();
            let display_name = api::builtins::find(&spec.name)
                .map(|b| b.title())
                .unwrap_or_else(|| spec.name.clone());
            let cozy_target = overlay.cozy_target.unwrap_or_else(|| spec.target.clone());
            let cozy_edit_target = overlay.cozy_edit_target.or_else(|| {
                (spec.supports_edit && spec.modality == ModelModality::Image)
                    .then(|| cozy_target.clone())
            });
            let supports_qwen4_pe =
                spec.prompt_style == PromptStyle::Field && spec.modality != ModelModality::Text;
            let supported_cases = overlay.supported_cases.unwrap_or_else(|| match spec.modality {
                ModelModality::Image if spec.prompt_style == PromptStyle::Field => {
                    if spec.supports_edit {
                        all_five()
                    } else {
                        vec!["t2i".to_owned(), "poster".to_owned()]
                    }
                }
                ModelModality::Image => vec![spec.name.clone()],
                ModelModality::Video => vec![spec.name.clone()],
                ModelModality::Text => vec!["ask".to_owned(), "caption".to_owned()],
            });
            let mut extra_cozy_fields = spec.extra_inputs;
            extra_cozy_fields.extend(overlay.extra_cozy_fields);

            ModelBenchSpec {
                id: spec.name,
                display_name,
                media_kind: spec.modality.as_str().to_owned(),
                cozy_target,
                cozy_edit_target,
                fal_t2i_endpoint: overlay.fal_t2i_endpoint,
                fal_edit_endpoint: overlay.fal_edit_endpoint,
                supports_qwen4_pe,
                comfyui_cells: overlay.comfyui_cells,
                supported_cases,
                default_steps: overlay.default_steps,
                extra_cozy_fields,
                min_vram_gib: overlay.min_vram_gib.unwrap_or(12),
                target_lane: overlay.target_lane,
                comfy_weight_dtype: overlay.comfy_weight_dtype,
                comfy_recipe_flags: overlay.comfy_recipe_flags,
                precision_note: overlay.precision_note,
            }
        })
        .collect()
}

/// Find a [`ModelBenchSpec`] by canonical ID or any `api::builtins` alias (e.g. `"flux-3-klein"`,
/// `"qwen-4"`).
pub fn find_model_spec(id: &str) -> Option<ModelBenchSpec> {
    let norm = id.trim().to_ascii_lowercase();
    let canonical = canonical_model_name(id);
    default_model_specs()
        .into_iter()
        .find(|m| m.id == norm || m.id == canonical)
}

/// Kernel dispatch, StepGraph, Varena residency, and timing telemetry extracted from
/// `cozy run show <id> --full --json`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct KernelTelemetry {
    /// Applied attention backend names (e.g. `["flash_attn_3", "sage_attn"]`).
    #[serde(default)]
    pub attention_applied: Vec<String>,
    /// Selected attention kernel call counts (`kernel -> count`).
    #[serde(default)]
    pub attention_selected: BTreeMap<String, u64>,
    /// Attention fallback reasons and counts (`reason -> count`).
    #[serde(default)]
    pub attention_fallback: BTreeMap<String, u64>,
    /// Selected GEMM kernel counts (`kernel -> count`).
    #[serde(default)]
    pub gemm_selected: BTreeMap<String, u64>,
    /// CUDA StepGraph counters (`captured`, `replayed`, `eager_drops`, etc.).
    #[serde(default)]
    pub step_graph: BTreeMap<String, Value>,
    /// Varena memory / residency telemetry counters.
    #[serde(default)]
    pub varena: BTreeMap<String, Value>,
    /// Per-stage wall times in milliseconds.
    #[serde(default)]
    pub stages_ms: BTreeMap<String, f64>,
    /// Per-step latencies in milliseconds.
    #[serde(default)]
    pub step_ms: Vec<f64>,
    /// Peak VRAM usage in MiB, if reported.
    #[serde(default)]
    pub peak_vram_mib: Option<f64>,
    /// Whether thermal or power throttling was detected.
    #[serde(default)]
    pub throttled: Option<bool>,
    /// Runtime warnings captured during execution.
    #[serde(default)]
    pub warnings: Vec<String>,
    /// `true` if kernel/runtime observability fields were actually populated on this build.
    #[serde(default)]
    pub observability_complete: bool,
}

impl KernelTelemetry {
    /// Extract [`KernelTelemetry`] from the JSON printed by `cozy run show <id> --full --json`.
    pub fn extract_from_run_show(root: &Value) -> Self {
        let mut tel = Self::default();
        // Current run-show uses per-device driver observations. Take the
        // highest device peak. Peaks on different GPUs may occur at different times.
        tel.peak_vram_mib = root.pointer("/measurements/memory/driver")
            .and_then(Value::as_array)
            .and_then(|devices| devices.iter()
                .filter_map(|d| d.get("peak_bytes")?.as_u64())
                .filter(|&bytes| bytes != 0)
                .max())
            .map(|bytes| bytes as f64 / 1048576.0);
        let stages = root.pointer("/measurements/attribution/stages").and_then(Value::as_object);
        tel.stages_ms = stages.into_iter().flatten().filter_map(|(name, stage)| Some((name.clone(), stage["total_ms"].as_f64()?))).collect();
        let sources: Vec<&Value> = [
            Some(root),
            root.get("telemetry"),
            root.get("strassen_telemetry"),
            root.get("diagnostics"),
            root.get("metrics"),
            root.get("execution"),
            root.get("run"),
            root.get("run").and_then(|r| r.get("telemetry")),
            root.get("run").and_then(|r| r.get("strassen_telemetry")),
            root.get("run").and_then(|r| r.get("execution")),
            root.get("result").and_then(|r| r.get("telemetry")),
            root.get("result").and_then(|r| r.get("strassen_telemetry")),
            root.get("result").and_then(|r| r.get("execution")),
        ]
        .into_iter()
        .flatten()
        .collect();

        for src in &sources {
            if let Some(arr) = src.get("attention_applied").and_then(Value::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str()
                        && !tel.attention_applied.iter().any(|x| x == s)
                    {
                        tel.attention_applied.push(s.to_owned());
                    }
                }
            } else if src
                .get("attention_applied")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                && !tel.attention_applied.iter().any(|x| x == "applied")
            {
                tel.attention_applied.push("applied".to_owned());
            }

            if let Some(obj) = src.get("attention_selected").and_then(Value::as_object) {
                for (k, v) in obj {
                    if let Some(n) = v.as_u64() {
                        *tel.attention_selected.entry(k.clone()).or_insert(0) += n;
                    }
                }
            }
            // Also accept `strassen_telemetry.attention` as `{kernel: count}` or `[kernel, ...]`.
            if let Some(attn_val) = src.get("attention") {
                if let Some(obj) = attn_val.as_object() {
                    if let Some(kernels) = obj.get("kernels").and_then(Value::as_array) {
                        for kobj in kernels {
                            if let Some(kname) = kobj.get("kernel").and_then(Value::as_str) {
                                let served = kobj
                                    .get("served")
                                    .and_then(Value::as_bool)
                                    .unwrap_or_else(|| {
                                        kobj.get("state").and_then(Value::as_str) == Some("served")
                                    });
                                let count = kobj
                                    .get("calls")
                                    .and_then(Value::as_u64)
                                    .or_else(|| {
                                        kobj.get("detail")
                                            .and_then(Value::as_str)
                                            .and_then(parse_leading_u64)
                                    })
                                    .unwrap_or(1);
                                if served {
                                    let entry =
                                        tel.attention_selected.entry(kname.to_owned()).or_insert(0);
                                    if *entry == 0 {
                                        *entry = count;
                                    }
                                } else if kobj.get("state").and_then(Value::as_str)
                                    == Some("fallback")
                                {
                                    let entry =
                                        tel.attention_fallback.entry(kname.to_owned()).or_insert(0);
                                    if *entry == 0 {
                                        *entry = count;
                                    }
                                }
                            }
                        }
                    } else {
                        for (k, v) in obj {
                            if let Some(n) = v.as_u64() {
                                let entry = tel.attention_selected.entry(k.clone()).or_insert(0);
                                if *entry == 0 {
                                    *entry = n;
                                }
                            }
                        }
                    }
                } else if let Some(arr) = attn_val.as_array() {
                    for item in arr {
                        if let Some(s) = item.as_str() {
                            let entry = tel.attention_selected.entry(s.to_owned()).or_insert(0);
                            if *entry == 0 {
                                *entry = 1;
                            }
                        }
                    }
                }
            }
            if let Some(obj) = src.get("attention_fallback").and_then(Value::as_object) {
                for (k, v) in obj {
                    if let Some(n) = v.as_u64() {
                        *tel.attention_fallback.entry(k.clone()).or_insert(0) += n;
                    }
                }
            }
            if let Some(obj) = src.get("gemm_selected").and_then(Value::as_object) {
                for (k, v) in obj {
                    if let Some(n) = v.as_u64() {
                        *tel.gemm_selected.entry(k.clone()).or_insert(0) += n;
                    }
                }
            }
            if let Some(obj) = src.get("step_graph").and_then(Value::as_object) {
                for (k, v) in obj {
                    tel.step_graph.insert(k.clone(), v.clone());
                }
            }
            if let Some(obj) = src.get("varena").and_then(Value::as_object) {
                for (k, v) in obj {
                    tel.varena.insert(k.clone(), v.clone());
                }
            }
            if let Some(obj) = src.get("stages_ms").and_then(Value::as_object) {
                for (k, v) in obj {
                    if let Some(ms) = v.as_f64() {
                        tel.stages_ms.insert(k.clone(), ms);
                    }
                }
            }
            if let Some(arr) = src.get("step_ms").and_then(Value::as_array) {
                for item in arr {
                    if let Some(ms) = item.as_f64()
                        && ms > 0.0
                    {
                        tel.step_ms.push(ms);
                    }
                }
            }
            if tel.peak_vram_mib.is_none() {
                tel.peak_vram_mib = src
                    .get("peak_vram_mib")
                    .and_then(Value::as_f64)
                    .or_else(|| {
                        src.get("peak_vram_bytes")
                            .or_else(|| src.get("peak_allocated_bytes"))
                            .and_then(Value::as_f64)
                            .map(|b| (b / (1024.0 * 1024.0) * 10.0).round() / 10.0)
                    })
                    .or_else(|| {
                        src.get("peak_vram_gib")
                            .and_then(Value::as_f64)
                            .map(|g| (g * 1024.0 * 10.0).round() / 10.0)
                    });
            }
            if tel.throttled.is_none() {
                tel.throttled = src.get("throttled").and_then(Value::as_bool);
            }
            if let Some(arr) = src.get("warnings").and_then(Value::as_array) {
                for item in arr {
                    if let Some(w) = item.as_str()
                        && !tel.warnings.iter().any(|x| x == w)
                    {
                        tel.warnings.push(w.to_owned());
                    }
                }
            }

            // Parse `observations` emitted by Strassen/cozy-runtime (`attention.selected`,
            // `attention.fallback`, `gemm.selected`, `kernel.step_graph`, `kernel.varena`).
            if let Some(obs_arr) = src.get("observations").and_then(Value::as_array) {
                ingest_observations_array(obs_arr, &mut tel);
            }

            // Parse `execution.gpus[].attention.kernels[]` emitted by cozy-runtime frames.
            if let Some(gpus) = src.get("gpus").and_then(Value::as_array) {
                for gpu in gpus {
                    if let Some(kernels) = gpu
                        .get("attention")
                        .and_then(|a| a.get("kernels"))
                        .and_then(Value::as_array)
                    {
                        for kobj in kernels {
                            let Some(kname) = kobj.get("kernel").and_then(Value::as_str) else {
                                continue;
                            };
                            let count = kobj
                                .get("calls")
                                .and_then(Value::as_u64)
                                .or_else(|| {
                                    kobj.get("detail")
                                        .and_then(Value::as_str)
                                        .and_then(parse_leading_u64)
                                })
                                .unwrap_or(1);
                            let served = kobj
                                .get("served")
                                .and_then(Value::as_bool)
                                .unwrap_or_else(|| {
                                    kobj.get("state").and_then(Value::as_str) == Some("served")
                                });
                            if served {
                                let entry =
                                    tel.attention_selected.entry(kname.to_owned()).or_insert(0);
                                if *entry == 0 {
                                    *entry = count;
                                }
                            } else if kobj.get("state").and_then(Value::as_str) == Some("fallback")
                            {
                                let entry =
                                    tel.attention_fallback.entry(kname.to_owned()).or_insert(0);
                                if *entry == 0 {
                                    *entry = count;
                                }
                            }
                        }
                    }
                }
            }

            // Parse `residency.{notes, graphs}` emitted by cozy-runtime frames.
            if let Some(res) = src.get("residency").and_then(Value::as_object) {
                if tel.varena.is_empty()
                    && let Some(notes) = res.get("notes").and_then(Value::as_object)
                {
                    for (k, v) in notes {
                        tel.varena.insert(k.clone(), v.clone());
                    }
                }
                if tel.step_graph.is_empty()
                    && let Some(graphs) = res.get("graphs").and_then(Value::as_object)
                {
                    for (k, v) in graphs {
                        tel.step_graph.insert(k.clone(), v.clone());
                    }
                }
            }

            // Parse `logs` entries for engine warnings (e.g. `"attention pin <k> was never applied"`).
            if let Some(logs) = src.get("logs").and_then(Value::as_array) {
                for entry in logs {
                    let level = entry
                        .get("level")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let text = entry
                        .get("text")
                        .or_else(|| entry.get("message"))
                        .and_then(Value::as_str)
                        .or_else(|| entry.as_str());
                    if let Some(t) = text
                        && (level.eq_ignore_ascii_case("warning")
                            || level.eq_ignore_ascii_case("warn")
                            || t.contains("was never applied"))
                        && !tel.warnings.iter().any(|x| x == t)
                    {
                        tel.warnings.push(t.to_owned());
                    }
                }
            }
        }

        // Also scan event / measurement arrays if present in `--full --json`.
        if let Some(events) = root.get("events").and_then(Value::as_array) {
            for ev in events {
                if let Some(ms) = ev.get("step_ms").and_then(Value::as_f64)
                    && ms > 0.0
                {
                    tel.step_ms.push(ms);
                }
                if let Some(stage) = ev.get("stage").and_then(Value::as_str)
                    && let Some(ms) = ev.get("duration_ms").and_then(Value::as_f64)
                {
                    tel.stages_ms.insert(stage.to_owned(), ms);
                }
            }
        }

        tel.observability_complete = !tel.attention_applied.is_empty()
            || !tel.attention_selected.is_empty()
            || !tel.gemm_selected.is_empty()
            || !tel.step_graph.is_empty()
            || !tel.varena.is_empty()
            || tel.peak_vram_mib.is_some();

        tel
    }

    /// Return the distinct observed attention kernel names recorded in Strassen telemetry.
    pub fn observed_attention_kernels(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .attention_selected
            .iter()
            .filter(|(_, count)| **count > 0)
            .map(|(k, _)| k.clone())
            .collect();
        for name in &self.attention_applied {
            if name != "applied" && !out.iter().any(|x| x == name) {
                out.push(name.clone());
            }
        }
        out
    }

    /// Verify that the run receipt's Strassen telemetry confirms the requested [`KernelSettingSpec`]
    /// was actually applied/dispatched.
    pub fn pin_matches_setting(&self, setting: &KernelSettingSpec) -> bool {
        if self
            .warnings
            .iter()
            .any(|w| w.to_ascii_lowercase().contains("was never applied"))
        {
            return false;
        }
        let expected = setting.expected_observed_tokens();
        let observed = self.observed_attention_kernels();
        if !observed.is_empty() {
            return observed.iter().any(|raw| {
                let norm = normalize_kernel_setting_id(raw);
                norm == setting.id || expected.iter().any(|tok| *tok == norm)
            });
        }
        // Fallback for runtimes that only emit boolean `attention_applied: true` without
        // per-kernel counts.
        self.attention_applied.iter().any(|x| x == "applied")
    }

    /// Inspect telemetry for kernel fallbacks, StepGraph eager drops, throttling, or warnings.
    pub fn alerts(&self) -> Vec<String> {
        let mut out = Vec::new();
        if !self.attention_fallback.is_empty() {
            let summary: Vec<String> = self
                .attention_fallback
                .iter()
                .map(|(k, v)| format!("{k}×{v}"))
                .collect();
            out.push(format!("Attention fallback: {}", summary.join(", ")));
        }
        if let Some(drops) = self
            .step_graph
            .get("eager_drops")
            .or_else(|| self.step_graph.get("fallbacks"))
            .or_else(|| self.step_graph.get("capture_fallbacks"))
            .and_then(Value::as_u64)
            && drops > 0
        {
            out.push(format!("StepGraph eager drops: {drops}"));
        }
        if self.throttled == Some(true) {
            out.push("GPU throttling detected during run".to_owned());
        }
        for w in &self.warnings {
            out.push(format!("Warning: {w}"));
        }
        out
    }
}

fn parse_leading_u64(s: &str) -> Option<u64> {
    let digits: String = s
        .trim()
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse::<u64>().ok()
    }
}

fn ingest_observations_array(obs_arr: &[Value], tel: &mut KernelTelemetry) {
    for obs in obs_arr {
        let Some(name) = obs.get("name").and_then(Value::as_str) else {
            continue;
        };
        let fields = obs.get("fields").and_then(Value::as_object);
        match name {
            "attention.selected" => {
                let kernel = fields
                    .and_then(|f| f.get("served").and_then(Value::as_str))
                    .or_else(|| obs.get("value").and_then(Value::as_str));
                let calls = fields
                    .and_then(|f| f.get("calls").and_then(Value::as_u64))
                    .unwrap_or(1);
                if let Some(k) = kernel {
                    *tel.attention_selected.entry(k.to_owned()).or_insert(0) += calls;
                }
            }
            "attention.fallback" => {
                let reason = fields
                    .and_then(|f| f.get("reason").and_then(Value::as_str))
                    .or_else(|| obs.get("value").and_then(Value::as_str));
                let calls = fields
                    .and_then(|f| f.get("calls").and_then(Value::as_u64))
                    .unwrap_or(1);
                if let Some(r) = reason {
                    *tel.attention_fallback.entry(r.to_owned()).or_insert(0) += calls;
                }
            }
            "gemm.selected" => {
                let kernel = fields
                    .and_then(|f| f.get("served").and_then(Value::as_str))
                    .or_else(|| obs.get("value").and_then(Value::as_str));
                let calls = fields
                    .and_then(|f| f.get("calls").and_then(Value::as_u64))
                    .unwrap_or(1);
                if let Some(k) = kernel {
                    *tel.gemm_selected.entry(k.to_owned()).or_insert(0) += calls;
                }
            }
            "kernel.step_graph" => {
                if let Some(f) = fields {
                    for (k, v) in f {
                        if k != "component" {
                            tel.step_graph.insert(k.clone(), v.clone());
                        }
                    }
                }
            }
            "kernel.varena" => {
                if let Some(f) = fields {
                    let key = f
                        .get("gpu")
                        .and_then(Value::as_i64)
                        .map(|g| format!("varena_gpu_{g}"))
                        .unwrap_or_else(|| "varena".to_owned());
                    tel.varena.insert(key, Value::Object(f.clone()));
                }
            }
            _ => {}
        }
    }
}

/// Paired structural & semantic quality comparison of a benchmarked kernel setting against the
/// exact `cudnn9` reference output on the same `(gpu_sku, model, case_id)`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct KernelRefComparison {
    /// Exact reference kernel ID (typically `"cudnn9"`).
    pub ref_kernel: String,
    /// Reference record's `cache_key`.
    pub ref_cache_key: String,
    /// Reference output SHA-256.
    pub ref_output_sha256: String,
    /// Candidate output SHA-256.
    pub cand_output_sha256: String,
    /// Wang et al. (2004) luminance windowed SSIM vs exact `cudnn9` reference (`[-1, 1]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssim: Option<f64>,
    /// 5-scale luminance MS-SSIM vs exact `cudnn9` reference (`[0, 1]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ms_ssim: Option<f64>,
    /// Peak signal-to-noise ratio in dB vs exact `cudnn9` reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psnr_db: Option<f64>,
    /// Number of paired video keyframes compared (`None` for image outputs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_keyframes_compared: Option<usize>,
    /// Candidate VIEScore SC minus exact `cudnn9` reference VIEScore SC.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub viescore_sc_delta: Option<f64>,
    /// Candidate VIEScore PQ minus exact `cudnn9` reference VIEScore PQ.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub viescore_pq_delta: Option<f64>,
    /// Candidate VIEScore Overall minus exact `cudnn9` reference VIEScore Overall.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub viescore_o_delta: Option<f64>,
    /// Candidate OCR exact match accuracy minus exact `cudnn9` reference OCR exact accuracy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ocr_exact_delta: Option<f64>,
    /// Candidate OCR fuzzy similarity minus exact `cudnn9` reference OCR fuzzy similarity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ocr_fuzzy_delta: Option<f64>,
    /// `true` if this is an exact kernel (`is_lossy == false`) whose SSIM vs `cudnn9` fell
    /// below [`EXACT_KERNEL_MIN_SSIM`] (`0.995`), or whose output is invalid where the
    /// reference's is valid.
    #[serde(default)]
    pub exact_drift_flagged: bool,
    /// The candidate is blank, copies its input, or lost a face the reference kept.
    #[serde(default)]
    pub candidate_invalid: bool,
    /// Missing evidence or invalid outputs keep diagnostics visible without implying qualification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incomplete_reason: Option<String>,
    /// Comparable lossy pair with structural and semantic evidence.
    #[serde(default)]
    pub meets_quality_floor: bool,
}

/// Normalized quality evaluation score produced by `cozy-eval` for a cached output blob.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BenchEvalScore {
    /// VIEScore Semantic Consistency (0–10).
    #[serde(default)]
    pub viescore_sc: Option<f64>,
    /// VIEScore Perceptual Quality (0–10, optional preset).
    #[serde(default)]
    pub viescore_pq: Option<f64>,
    /// VIEScore Overall score (0–10).
    #[serde(default)]
    pub viescore_o: Option<f64>,
    /// Concise VLM judge rationale.
    #[serde(default)]
    pub vlm_rationale: Option<String>,
    /// Native Strassen YuNet+ArcFace identity cosine similarity (`[-1, 1]`).
    #[serde(default)]
    pub face_id: Option<f64>,
    /// Fraction of sampled video keyframes with a detected face (`[0, 1]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_detection_coverage: Option<f64>,
    /// Normalized frame-to-frame luminance-flux video motion amplitude (`[0, 1]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_motion_amplitude: Option<f64>,
    /// Native Strassen CLIP-I similarity (`[-1, 1]`).
    #[serde(default)]
    pub clip_i: Option<f64>,
    /// Native Strassen DINOv2-I subject similarity (`[-1, 1]`).
    #[serde(default)]
    pub dinov2_i: Option<f64>,
    /// Luminance windowed SSIM against primary reference.
    #[serde(default)]
    pub ssim: Option<f64>,
    /// 5-scale MS-SSIM against primary reference.
    #[serde(default)]
    pub ms_ssim: Option<f64>,
    /// PSNR (dB) against primary reference.
    #[serde(default)]
    pub psnr_db: Option<f64>,
    /// Luminance windowed SSIM against desired/expected output image (`expected_outputs`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_ssim: Option<f64>,
    /// 5-scale MS-SSIM against desired/expected output image (`expected_outputs`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_ms_ssim: Option<f64>,
    /// PSNR (dB) against desired/expected output image (`expected_outputs`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_psnr: Option<f64>,
    /// GenEval item score: 1 when the judge finds every object, count, colour and place asked for, else 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geneval: Option<f64>,
    /// DPG-Bench item score: the share of its questions the judge answers as expected (`[0, 1]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dpg: Option<f64>,
    /// Exact OCR phrase match fraction (`[0, 1]`).
    #[serde(default)]
    pub ocr_exact: Option<f64>,
    /// Normalized Levenshtein OCR similarity (`[0, 1]`).
    #[serde(default)]
    pub ocr_fuzzy: Option<f64>,
    /// Raw extracted OCR text.
    #[serde(default)]
    pub ocr_text: Option<String>,
    /// Direct pixel equality for a case requiring an edit or scene change.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub verbatim_input_copy: bool,
    /// A copy detected by pixel equality or suspected by the optional VLM.
    #[serde(default)]
    pub copy_paste_detected: Option<bool>,
    /// Failure flags raised by `cozy-eval` (e.g. `"degenerate_signal"`, `"copy_paste_detected"`).
    #[serde(default)]
    pub failure_flags: Vec<String>,
    /// Optional Bradley-Terry Arena Elo rating.
    #[serde(default)]
    pub arena_elo: Option<f64>,
}

/// Content-addressed benchmark receipt stored in `<cache-dir>/{fal,cozy,comfyui}/<cache_key>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CacheRecord {
    /// Execution arm (`"fal"`, `"raw"`, `"official"`, `"qwen4"`, `"comfyui"`).
    #[serde(default)]
    pub arm: String,
    /// Canonical content-addressed cache key (`<prefix>-<24hex>`).
    pub cache_key: String,
    /// Benchmark prompt/workload case ID.
    pub case_id: String,
    /// Cold-start latency in seconds, if measured.
    #[serde(default)]
    pub cold_s: Option<f64>,
    /// ComfyUI environment fingerprint (`comfyui_sha`, `custom_nodes`, `comfy_kitchen`, `torch`, `flags`).
    #[serde(default)]
    pub comfy_fingerprint: BTreeMap<String, Value>,
    /// Cozy SemVer version label (e.g. `"0.29.0-rc.1"`, `"0.29.0-rc.1+d3a30e9e"`, `"0.29.0"`).
    #[serde(default)]
    pub cozy_version: Option<String>,
    /// UTC creation timestamp (ISO-8601 / RFC 3339).
    #[serde(default)]
    pub created_at: String,
    /// Error message if status is non-`"ok"`.
    #[serde(default)]
    pub error: Option<String>,
    /// Engine execution duration in seconds (excluding queue/network settlement).
    #[serde(default)]
    pub execution_s: Option<f64>,
    /// fal.ai endpoint path, if `track == "fal"`.
    #[serde(default)]
    pub fal_endpoint: Option<String>,
    /// Canonical GPU SKU slug (`"b200"`, `"h100-sxm5-80gb"`, etc.).
    #[serde(default)]
    pub gpu_sku: Option<String>,
    /// How much of the GPU's memory the run could use, in bytes; `None` for all of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_memory_limit: Option<u64>,
    /// Output image/video height in pixels.
    #[serde(default)]
    pub height: Option<u32>,
    /// Optional explicit kernel setting pin ID (e.g. `"cudnn"`, `"flash-attention"`, `"int8-mma"`,
    /// `"int8-fp8-wgmma"`). `None` for default unpinned runs; `Some(...)` for kernel-sweep runs so
    /// cached entries never overwrite default runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel_setting: Option<String>,
    /// Precision/execution lane (`"fp8"`, `"int8"`, `"bf16"`, etc.).
    #[serde(default)]
    pub lane: Option<String>,
    /// Output media kind (`"image"` or `"video"`).
    #[serde(default = "default_media_kind")]
    pub media_kind: String,
    /// Arbitrary auxiliary metadata.
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
    /// Canonical model ID.
    pub model: String,
    /// Human-readable notes (seeding provenance, OOM retry flags, etc.).
    #[serde(default)]
    pub notes: String,
    /// Relative path inside cache dir to stored media blob (`"blobs/<sha256>.<ext>"`).
    #[serde(default)]
    pub output_blob: Option<String>,
    /// Hex SHA-256 of the output media bytes.
    #[serde(default)]
    pub output_sha256: Option<String>,
    /// Reported precision string (e.g. `"int8_conv_rot"`, `"fp8"`, `"bf16"`).
    #[serde(default)]
    pub precision: Option<String>,
    /// Original user prompt before any prompt enhancer.
    #[serde(default)]
    pub prompt_original: String,
    /// Exact prompt sent to the model (after Official or Qwen-4 PE, if enabled).
    #[serde(default)]
    pub prompt_sent: String,
    /// Reference asset paths used for this run.
    #[serde(default)]
    pub ref_paths: Vec<String>,
    /// SHA-256 digests of reference assets.
    #[serde(default)]
    pub ref_sha256s: Vec<String>,
    /// Prompt rewrite latency in seconds, if a prompt enhancer ran.
    #[serde(default)]
    pub rewrite_s: Option<f64>,
    /// Cozy run ID (`"run-..."`) when executed through Cozy.
    #[serde(default)]
    pub run_id: Option<String>,
    /// RNG seed used.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Record provenance (`"live"`, `"seed:v010"`, etc.).
    #[serde(default = "default_source")]
    pub source: String,
    /// Outcome status (`"ok"`, `"failed"`, `"gone_410"`, `"unavailable"`, `"oom"`).
    #[serde(default = "default_status")]
    pub status: String,
    /// Inference step count.
    #[serde(default)]
    pub steps: Option<u32>,
    /// Kernel dispatch and memory residency telemetry.
    #[serde(default)]
    pub telemetry: KernelTelemetry,
    /// Cache track (`"fal"`, `"cozy"`, `"comfyui"`).
    pub track: String,
    /// End-to-end wall time in seconds.
    #[serde(default)]
    pub wall_s: Option<f64>,
    /// Median warm-run time in seconds.
    #[serde(default)]
    pub warm_median_s: Option<f64>,
    /// Individual warm-run durations in seconds.
    #[serde(default)]
    pub warm_times_s: Vec<f64>,
    /// Output image/video width in pixels.
    #[serde(default)]
    pub width: Option<u32>,
    /// Cozy worker/engine build string or git SHA.
    #[serde(default)]
    pub worker_sha: Option<String>,
}

fn default_source() -> String {
    "live".to_owned()
}

fn default_status() -> String {
    "ok".to_owned()
}

impl CacheRecord {
    /// Boolean-only receipts cannot identify the requested kernel.
    pub fn verified_pin(&self) -> bool {
        let Some(spec) = self.kernel_setting.as_deref().and_then(find_kernel_setting) else {
            return false;
        };
        self.gpu_sku
            .as_deref()
            .and_then(gpu_profile)
            .is_some_and(|g| spec.supports_arch(g.arch))
            && self.telemetry.observability_complete
            && !self.telemetry.observed_attention_kernels().is_empty()
            && self.telemetry.pin_matches_setting(spec)
            && !self
                .telemetry
                .warnings
                .iter()
                .any(|w| w.to_ascii_lowercase().contains("unapplied_pin"))
            && self
                .metadata
                .get("unapplied_pin")
                .is_none_or(|v| v.as_bool() == Some(false))
    }

    /// For kernel selection only the requested attention kernel may differ.
    pub fn matches_kernel_reference(&self, r: &Self) -> bool {
        self.verified_pin()
            && r.verified_pin()
            && r.kernel_setting
                .as_deref()
                .map(normalize_kernel_setting_id)
                .as_deref()
                == Some(EXACT_REF_KERNEL_ID)
            && self.status == "ok"
            && r.status == "ok"
            && self.source == "live"
            && r.source == "live"
            && self.track == "cozy"
            && r.track == "cozy"
            && self
                .cozy_version
                .as_deref()
                .is_some_and(|v| !matches!(v.trim(), "" | "current" | "unknown" | "none"))
            && self.cozy_version == r.cozy_version
            && self
                .worker_sha
                .as_deref()
                .is_some_and(|v| v.len() >= 7 && v.bytes().all(|b| b.is_ascii_hexdigit()))
            && self.worker_sha == r.worker_sha
            && self.gpu_sku == r.gpu_sku
            && self.model == r.model
            && self.case_id == r.case_id
            && self.arm == r.arm
            && self.media_kind == r.media_kind
            && !self.prompt_sent.is_empty()
            && self.prompt_sent == r.prompt_sent
            && self.prompt_original == r.prompt_original
            && self.ref_sha256s == r.ref_sha256s
            && self.metadata.get("edit_roles") == r.metadata.get("edit_roles")
            && self.ref_paths.len() == self.ref_sha256s.len()
            && r.ref_paths.len() == r.ref_sha256s.len()
            && self
                .ref_sha256s
                .iter()
                .all(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            && self.seed.is_some()
            && self.seed == r.seed
            && self.width == r.width
            && self.height == r.height
            && self.steps == r.steps
            && self.metadata.get("observed_steps") == r.metadata.get("observed_steps")
            && self.lane == r.lane
            && self.precision == r.precision
    }

    /// The reference fixes one leaderboard clock for all contenders. Never
    /// substitute wall time for missing execution time, or cold for warm.
    pub fn kernel_time_against(&self, r: &Self) -> Option<f64> {
        if !self.matches_kernel_reference(r) {
            return None;
        }
        let t = if r.execution_s.is_some() {
            let count = |row: &Self| {
                row.metadata
                    .get("warm_exec_times_s")
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len)
            };
            if count(self) != count(r) {
                return None;
            }
            self.execution_s
        } else if r.warm_median_s.is_some() {
            if self.warm_times_s.len() != r.warm_times_s.len() {
                return None;
            }
            self.warm_median_s
        } else if self.warm_median_s.is_none() {
            self.wall_s
        } else {
            None
        };
        t.filter(|v| v.is_finite() && *v > 0.0)
    }

    /// Primary representative latency in seconds: prefers `warm_median_s`, then `wall_s`,
    /// then `execution_s`.
    pub fn primary_time_s(&self) -> Option<f64> {
        self.warm_median_s.or(self.wall_s).or(self.execution_s)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedSemVer<'a> {
    major: u64,
    minor: u64,
    patch: u64,
    prerelease: Option<Vec<&'a str>>,
}

fn parse_semver(raw: &str) -> Option<ParsedSemVer<'_>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Strip optional leading `rc/` and/or `v` prefix for comparison.
    let s = trimmed
        .strip_prefix("rc/")
        .or_else(|| trimmed.strip_prefix("RC/"))
        .unwrap_or(trimmed);
    let s = s
        .strip_prefix('v')
        .or_else(|| s.strip_prefix('V'))
        .unwrap_or(s);

    // Strip optional `+build` metadata (ignored for SemVer precedence).
    let core_and_pre = match s.split_once('+') {
        Some((before, build)) => {
            if build.is_empty() {
                return None;
            }
            before
        }
        None => s,
    };

    // Split optional `-prerelease`.
    let (core, pre_str) = match core_and_pre.split_once('-') {
        Some((before, pre)) => {
            if pre.is_empty() {
                return None;
            }
            (before, Some(pre))
        }
        None => (core_and_pre, None),
    };

    let mut parts = core.split('.');
    let major_s = parts.next()?;
    let minor_s = parts.next()?;
    let patch_s = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    if major_s.is_empty()
        || minor_s.is_empty()
        || patch_s.is_empty()
        || !major_s.bytes().all(|b| b.is_ascii_digit())
        || !minor_s.bytes().all(|b| b.is_ascii_digit())
        || !patch_s.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let major = major_s.parse::<u64>().ok()?;
    let minor = minor_s.parse::<u64>().ok()?;
    let patch = patch_s.parse::<u64>().ok()?;

    let prerelease = match pre_str {
        Some(pre) => {
            let idents: Vec<&str> = pre.split('.').collect();
            if idents.iter().any(|id| id.is_empty()) {
                return None;
            }
            Some(idents)
        }
        None => None,
    };

    Some(ParsedSemVer {
        major,
        minor,
        patch,
        prerelease,
    })
}

fn compare_ascii_numeric_str(a: &str, b: &str) -> std::cmp::Ordering {
    let a_trim = a.trim_start_matches('0');
    let b_trim = b.trim_start_matches('0');
    a_trim.len().cmp(&b_trim.len()).then_with(|| a_trim.cmp(b_trim))
}

/// Compare two version labels using SemVer 2.0.0 precedence (`major.minor.patch[-pre][+build]`),
/// stripping optional leading `rc/` and/or `v` prefixes.
///
/// - `major.minor.patch` compare numerically.
/// - Releases sort higher than prereleases (`0.29.0 > 0.29.0-rc.10 > 0.29.0-rc.2 > 0.29.0-rc.1 > 0.29.0-dev`).
/// - Dot-separated prerelease identifiers compare numerically when both are pure ASCII digits,
///   otherwise lexicographically, with numeric identifiers sorting lower than non-numeric
///   identifiers (SemVer 2.0.0 §11.4).
/// - Build metadata (`+...`) does not affect SemVer precedence; equal-precedence strings tie-break
///   deterministically by raw string order.
/// - Non-SemVer strings sort before valid SemVer strings lexicographically so legacy labels never panic.
pub fn compare_semver_versions(a: &str, b: &str) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (parse_semver(a), parse_semver(b)) {
        (Some(pa), Some(pb)) => {
            let core_ord = (pa.major, pa.minor, pa.patch).cmp(&(pb.major, pb.minor, pb.patch));
            if core_ord != Ordering::Equal {
                return core_ord;
            }
            let pre_ord = match (&pa.prerelease, &pb.prerelease) {
                (None, None) => Ordering::Equal,
                (None, Some(_)) => Ordering::Greater,
                (Some(_), None) => Ordering::Less,
                (Some(ida), Some(idb)) => {
                    let mut ord = Ordering::Equal;
                    for (ia, ib) in ida.iter().zip(idb.iter()) {
                        let a_num = ia.bytes().all(|c| c.is_ascii_digit());
                        let b_num = ib.bytes().all(|c| c.is_ascii_digit());
                        let item_ord = match (a_num, b_num) {
                            (true, true) => compare_ascii_numeric_str(ia, ib),
                            (true, false) => Ordering::Less,
                            (false, true) => Ordering::Greater,
                            (false, false) => ia.cmp(ib),
                        };
                        if item_ord != Ordering::Equal {
                            ord = item_ord;
                            break;
                        }
                    }
                    if ord == Ordering::Equal {
                        ida.len().cmp(&idb.len())
                    } else {
                        ord
                    }
                }
            };
            pre_ord.then_with(|| a.cmp(b))
        }
        (Some(_), None) => Ordering::Greater,
        (None, Some(_)) => Ordering::Less,
        (None, None) => a.cmp(b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use api::hub::datasets::{DatasetTree, DatasetTreeFile, LocalDatasetCas};
    use serde_json::json;
    use sha2::{Digest as _, Sha256};
    use std::io::{BufRead as _, Read as _, Write as _};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn resolve_hub_bench_suite_pulls_refs_and_expected_outputs_and_caches_locally() {
        let ref1 = b"SYNTHETIC-REF-ONE";
        let ref2a = b"SYNTHETIC-REF-TWO-A";
        let ref2b = b"SYNTHETIC-REF-TWO-B";
        let desired = b"SYNTHETIC-DESIRED-OUTPUT";
        let sha = |b: &[u8]| hex::encode(Sha256::digest(b));

        let suite_json = serde_json::to_vec_pretty(&json!({
            "cases": [
                {
                    "id": "t2i",
                    "title": "T2I with desired output",
                    "category": "t2i",
                    "prompt": "synthetic t2i prompt",
                    "expected_outputs": ["targets/t2i_expected.png"]
                },
                {
                    "id": "edit",
                    "title": "1-Ref Edit",
                    "category": "edit",
                    "prompt": "edit input image",
                    "cozy_prompt": "edit <edit:ref1>",
                    "ref_paths": ["refs/edit_ref.jpg"],
                    "ref_roles": ["edit"]
                },
                {
                    "id": "multi_char",
                    "title": "2-Ref Multi",
                    "category": "multi_ref",
                    "prompt": "combine subjects",
                    "cozy_prompt": "combine <ref1> and <ref2>",
                    "ref_paths": ["refs/multi_1.jpg", "refs/multi_2.jpg"],
                    "ref_roles": ["ref", "ref"]
                }
            ]
        }))
        .unwrap();

        let entries: Vec<(&str, &[u8], &str)> = vec![
            ("suite.json", &suite_json, "application/json"),
            ("targets/t2i_expected.png", desired, "image/png"),
            ("refs/edit_ref.jpg", ref1, "image/jpeg"),
            ("refs/multi_1.jpg", ref2a, "image/jpeg"),
            ("refs/multi_2.jpg", ref2b, "image/jpeg"),
        ];

        let mut files = BTreeMap::new();
        let mut blobs = BTreeMap::new();
        let mut total_bytes = 0u64;
        for (rel, bytes, mt) in &entries {
            let digest = sha(bytes);
            files.insert(
                (*rel).to_owned(),
                DatasetTreeFile {
                    sha256: digest.clone(),
                    length: bytes.len() as i64,
                    media_type: Some((*mt).to_owned()),
                },
            );
            blobs.insert(digest, bytes.to_vec());
            total_bytes += bytes.len() as u64;
        }
        let tree = DatasetTree::new(files);
        let (tree_sha, _) = tree.digest_and_bytes().unwrap();

        let blob_gets = Arc::new(AtomicUsize::new(0));
        let blob_gets_srv = Arc::clone(&blob_gets);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let tree_sha_srv = tree_sha.clone();
        let tree_srv = tree.clone();
        let total_files = entries.len();

        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut stream = stream;
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                    continue;
                }
                let mut content_len = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':')
                        && k.eq_ignore_ascii_case("content-length")
                    {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
                if content_len > 0 {
                    let mut discard = vec![0u8; content_len];
                    let _ = reader.read_exact(&mut discard);
                }
                let mut parts = req_line.split_whitespace();
                let method = parts.next().unwrap_or("");
                let path = parts.next().unwrap_or("");
                let (status, content_type, body) =
                    if method == "POST" && path == "/v1/datasets/acme/bench-suite/pull" {
                        let body = serde_json::to_vec(&json!({
                            "dataset": "acme/bench-suite",
                            "release": "1.0.0",
                            "snapshot": format!("sha256:{tree_sha_srv}"),
                            "snapshot_sha256": tree_sha_srv,
                            "tree": tree_srv,
                            "total_files": total_files,
                            "total_bytes": total_bytes,
                            "downloaded_objects": total_files,
                            "downloaded_bytes": total_bytes,
                            "cached_objects": 0,
                        }))
                        .unwrap();
                        ("200 OK", "application/json", body)
                    } else if method == "GET" && path.starts_with("/v1/datasets/blobs/") {
                        blob_gets_srv.fetch_add(1, Ordering::SeqCst);
                        let digest = path.trim_start_matches("/v1/datasets/blobs/");
                        if let Some(bytes) = blobs.get(digest) {
                            ("200 OK", "application/octet-stream", bytes.clone())
                        } else {
                            ("404 Not Found", "text/plain", b"not found".to_vec())
                        }
                    } else {
                        ("404 Not Found", "text/plain", b"unknown route".to_vec())
                    };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.write_all(&body);
            }
        });

        let cache_dir = tempfile::tempdir().unwrap();
        let cas = LocalDatasetCas::new(cache_dir.path());
        let (cases, mat_dir, pulled) = resolve_hub_bench_suite_with_calcifer(
            &origin,
            None,
            &cas,
            "acme/bench-suite@1.0.0",
            None,
        )
        .await
        .unwrap();

        assert_eq!(pulled.dataset, "acme/bench-suite");
        assert_eq!(cases.len(), 3);
        assert_eq!(blob_gets.load(Ordering::SeqCst), entries.len());

        let t2i = cases.iter().find(|c| c.id == "t2i").unwrap();
        assert_eq!(t2i.expected_outputs.len(), 1);
        let desired_path = Path::new(&t2i.expected_outputs[0]);
        assert!(desired_path.starts_with(&mat_dir));
        assert!(desired_path.is_file());
        assert_eq!(sha(&fs::read(desired_path).unwrap()), sha(desired));

        let edit = cases.iter().find(|c| c.id == "edit").unwrap();
        assert_eq!(edit.ref_paths.len(), 1);
        assert!(Path::new(&edit.ref_paths[0]).is_file());
        assert_eq!(sha(&fs::read(&edit.ref_paths[0]).unwrap()), sha(ref1));

        let multi = cases.iter().find(|c| c.id == "multi_char").unwrap();
        assert_eq!(multi.ref_paths.len(), 2);
        assert_eq!(sha(&fs::read(&multi.ref_paths[0]).unwrap()), sha(ref2a));
        assert_eq!(sha(&fs::read(&multi.ref_paths[1]).unwrap()), sha(ref2b));

        // Second pull must reuse verified local materialized files with zero HTTP blob fetches.
        let (cases2, _, _) = resolve_hub_bench_suite_with_calcifer(
            &origin,
            None,
            &cas,
            "acme/bench-suite@1.0.0",
            None,
        )
        .await
        .unwrap();
        assert_eq!(cases2.len(), 3);
        assert_eq!(blob_gets.load(Ordering::SeqCst), entries.len());
    }

    #[test]
    fn validate_prompt_suite_assets_fails_fast_on_missing_ref_or_expected_output() {
        let missing_ref = PromptCase {
            id: "edit".to_owned(),
            title: "Edit".to_owned(),
            category: "edit".to_owned(),
            media_kind: "image".to_owned(),
            prompt: "edit <edit:ref1>".to_owned(),
            cozy_prompt: None,
            ref_paths: Vec::new(),
            ref_roles: Vec::new(),
            seed: 42,
            width: None,
            height: None,
            aspect_ratio: None,
            duration_s: None,
            expect_audio: false,
            is_human: false,
            expect_scene_change: true,
            expected_text: Vec::new(),
            expected_outputs: Vec::new(),
            item: None,
        };
        assert!(validate_prompt_suite_assets(&[missing_ref]).is_err());

        let missing_expected = PromptCase {
            id: "t2i".to_owned(),
            title: "T2I".to_owned(),
            category: "t2i".to_owned(),
            media_kind: "image".to_owned(),
            prompt: "a test scene".to_owned(),
            cozy_prompt: None,
            ref_paths: Vec::new(),
            ref_roles: Vec::new(),
            seed: 42,
            width: None,
            height: None,
            aspect_ratio: None,
            duration_s: None,
            expect_audio: false,
            is_human: false,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_outputs: vec!["/nonexistent/desired_output.png".to_owned()],
            item: None,
        };
        assert!(validate_prompt_suite_assets(&[missing_expected]).is_err());
    }

    #[test]
    fn compare_semver_versions_follows_semver_2_0_0_precedence_and_build_metadata() {
        let mut versions = vec![
            "0.29.0",
            "0.29.0-rc.10",
            "0.29.0-rc.2+abcd1234",
            "0.29.0-rc.1+d3a30e9e",
            "0.29.0-rc.1",
            "0.29.0-dev+g11111111",
            "0.29.0-dev+edbeb60e",
            "v0.28.0",
            "v0.1.0",
            "legacy-unversioned",
        ];
        versions.sort_by(|a, b| compare_semver_versions(a, b));
        assert_eq!(
            versions,
            vec![
                "legacy-unversioned",
                "v0.1.0",
                "v0.28.0",
                "0.29.0-dev+edbeb60e",
                "0.29.0-dev+g11111111",
                "0.29.0-rc.1",
                "0.29.0-rc.1+d3a30e9e",
                "0.29.0-rc.2+abcd1234",
                "0.29.0-rc.10",
                "0.29.0",
            ]
        );

        // SemVer 2.0.0 §11.4: numeric prerelease < non-numeric, shorter < longer prefix.
        assert_eq!(
            compare_semver_versions("0.29.0-1", "0.29.0-alpha"),
            std::cmp::Ordering::Less
        );
        assert_eq!(
            compare_semver_versions("0.29.0-rc", "0.29.0-rc.1"),
            std::cmp::Ordering::Less
        );
        // Optional `v` and `rc/` prefixes strip cleanly.
        assert_eq!(
            compare_semver_versions("v0.29.0-rc.1", "0.29.0-rc.2"),
            std::cmp::Ordering::Less
        );
        assert_eq!(
            compare_semver_versions("0.29.0-rc.2", "rc/0.29.0"),
            std::cmp::Ordering::Less
        );
        // Exact owner-refinement sequence: dev+<sha> < rc.1+<sha> < rc.2+<sha> < release.
        assert_eq!(
            compare_semver_versions("0.29.0-dev+edbeb60e", "0.29.0-rc.1+d3a30e9e"),
            std::cmp::Ordering::Less
        );
        assert_eq!(
            compare_semver_versions("0.29.0-rc.1+d3a30e9e", "0.29.0-rc.2+abcd1234"),
            std::cmp::Ordering::Less
        );
        assert_eq!(
            compare_semver_versions("0.29.0-rc.2+abcd1234", "0.29.0"),
            std::cmp::Ordering::Less
        );
    }

    #[test]
    fn the_official_arm_is_for_models_with_an_enhancer_of_their_own() {
        let mut case: PromptCase = serde_json::from_str(r#"{"id": "a", "title": "a", "category": "t2i", "prompt": "a mug"}"#).unwrap();
        for reference in [vec![], vec!["ref.png".to_owned()]] {
            case.ref_paths = reference;
            let mut with: Vec<String> = default_model_specs()
                .into_iter()
                .filter(|spec| spec.has_official_pe(&case))
                .map(|spec| spec.id)
                .collect();
            with.sort();
            assert_eq!(
                with,
                ["flux.3-klein", "minimax-h3-image", "p-h3-image", "qwen-image-2"]
            );
        }
    }
}
