//! Core data types, 7-GPU target matrix, canonical benchmark prompts, model specs,
//! kernel dispatch telemetry, normalized `cozy-eval` quality scores, and cache records.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::manifest::{EvalItem, EvalTrack, ReferenceAsset};
use crate::{EvalError, Result};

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
    /// Whether ComfyUI should retry with `--lowvram` / `--novram` on VRAM OOM (12–16 GiB cards).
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
        other => other.to_owned(),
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
}

fn default_media_kind() -> String {
    "image".to_owned()
}

fn default_seed() -> u64 {
    42
}

impl PromptCase {
    /// Map this case's category/media kind to the canonical [`EvalTrack`] used by `cozy-eval`.
    pub fn eval_track(&self) -> EvalTrack {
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
}

/// Built-in canonical benchmark suite: 5 hard image scenes + `h3_turbo_15s` video+audio scene.
///
/// When `refs_dir` is `Some(dir)`, reference image paths resolve under `dir`; when `None`,
/// reference paths are left empty so callers must pass `--refs-dir` or `--suite` explicitly
/// instead of pointing at a hardcoded home directory (LE-6).
pub fn default_prompt_cases(refs_dir: Option<&Path>) -> Vec<PromptCase> {
    let ref_path = |file: &str| -> Vec<String> {
        refs_dir
            .map(|dir| vec![dir.join(file).to_string_lossy().into_owned()])
            .unwrap_or_default()
    };
    let ref_paths_two = |a: &str, b: &str| -> Vec<String> {
        refs_dir
            .map(|dir| {
                vec![
                    dir.join(a).to_string_lossy().into_owned(),
                    dir.join(b).to_string_lossy().into_owned(),
                ]
            })
            .unwrap_or_default()
    };
    vec![
        PromptCase {
            id: "t2i".to_owned(),
            title: "Attic Clockmaker Mirror & 3-Legged Cat".to_owned(),
            category: "t2i".to_owned(),
            media_kind: "image".to_owned(),
            prompt: "Low three-quarter editorial photograph inside a cramped attic workshop: on the left, a left-handed elderly Japanese clockmaker wearing brass flip-down jeweler's loupes over round spectacles carefully tightens a tiny copper gear inside a translucent hand-blown glass-bellied mechanical octopus resting on a scarred oak workbench scattered with watch springs; on the right edge of the bench, an angled antique brass hand-mirror clearly reflects a sleeping three-legged calico cat curled atop a stack of forest-green clothbound ledgers behind the camera. Harsh warm 2700K gooseneck desk-lamp rim light from above-left collides with cold blue twilight snow-light through a frosted dormer window on the right; crisp glass caustics, authentic skin texture, 35mm film grain, no text.".to_owned(),
            cozy_prompt: None,
            ref_paths: Vec::new(),
            ref_roles: Vec::new(),
            seed: 42,
            width: Some(1024),
            height: Some(1024),
            aspect_ratio: Some("1:1".to_owned()),
            duration_s: None,
            expect_audio: false,
            is_human: true,
            expect_scene_change: false,
            expected_text: Vec::new(),
        },
        PromptCase {
            id: "poster".to_owned(),
            title: "Kyoto Observatory Woodblock Poster (OCR)".to_owned(),
            category: "ocr".to_owned(),
            media_kind: "image".to_owned(),
            prompt: "Bold 1970s Swiss-Constructivist woodblock travel poster on textured cream rag paper in deep indigo, vermilion red, and ochre ink. Top headline in heavy condensed uppercase sans-serif: \"NOCTURNE 04\". Centered geometric composition of a stark total lunar eclipse ring directly above a stepped brutalist observatory telescope tower framed by diagonal radar gridlines. Beneath the tower in crisp medium uppercase: \"KYOTO OBSERVATORY\", and on a smaller line below: \"19.11.1974 · ¥850\". In the bottom-right corner, a small 12-degree rotated vermilion rectangular stamp badge reading exactly \"ENTRY GATE B\". Crisp ink registration, subtle woodgrain texture, strictly those exact words and zero extra text.".to_owned(),
            cozy_prompt: None,
            ref_paths: Vec::new(),
            ref_roles: Vec::new(),
            seed: 42,
            width: Some(1024),
            height: Some(1024),
            aspect_ratio: Some("1:1".to_owned()),
            duration_s: None,
            expect_audio: false,
            is_human: false,
            expect_scene_change: false,
            expected_text: vec![
                "NOCTURNE 04".to_owned(),
                "KYOTO OBSERVATORY".to_owned(),
                "19.11.1974 · ¥850".to_owned(),
                "ENTRY GATE B".to_owned(),
            ],
        },
        PromptCase {
            id: "edit".to_owned(),
            title: "Rain-Streaked Night Portrait Beard Shave (1-Ref Edit)".to_owned(),
            category: "edit".to_owned(),
            media_kind: "image".to_owned(),
            prompt: "Edit the input image: cleanly shave his entire beard and mustache completely off so his jawline and chin are smooth bare skin; change his expression to an intense furrowed-brow side glance looking sharply to the left with tense lips; replace his white t-shirt with a rain-damp charcoal wool peacoat with upturned collar; and transform the lighting and setting to a dark rain-streaked night street with harsh cyan and amber wet windshield neon reflections across his wet face and coat. Keep his exact facial identity, eyes, nose, and hair unchanged.".to_owned(),
            cozy_prompt: Some("Edit <edit:ref1>: cleanly shave his entire beard and mustache completely off so his jawline and chin are smooth bare skin; change his expression to an intense furrowed-brow side glance looking sharply to the left with tense lips; replace his white t-shirt with a rain-damp charcoal wool peacoat with upturned collar; and transform the lighting and setting to a dark rain-streaked night street with harsh cyan and amber wet windshield neon reflections across his wet face and coat. Keep his exact facial identity, eyes, nose, and hair unchanged.".to_owned()),
            ref_paths: ref_path("gedit_ps_human_ccffdca80bf93b14a3533eb46829300f_ref1.jpg"),
            ref_roles: vec!["edit".to_owned()],
            seed: 42,
            width: Some(1248),
            height: Some(832),
            aspect_ratio: Some("3:2".to_owned()),
            duration_s: None,
            expect_audio: false,
            is_human: true,
            expect_scene_change: true,
            expected_text: Vec::new(),
        },
        PromptCase {
            id: "multi_char".to_owned(),
            title: "Tokyo Arcade Claw Machine (2-Ref Multi-Character)".to_owned(),
            category: "multi_ref".to_owned(),
            media_kind: "image".to_owned(),
            prompt: "Dynamic low-angle 28mm wide candid photograph inside a crowded Tokyo arcade at night, crouching side-by-side on a rain-slicked checkered floor in front of a glowing magenta-and-cyan glass UFO claw machine packed with capsule plushies: the young man from <image1>, wearing a worn mustard canvas utility jacket over a dark knit top, leans forward intently pointing her finger at a yellow plush inside the glass, while the blonde toddler from <image2> in his crisp white collared shirt presses both palms curiously against the glass looking upward at the descending metal claw. Harsh mixed neon rim light, wet floor reflections, shallow depth of field. Preserve both subjects' exact faces, hair, and identities unchanged.".to_owned(),
            cozy_prompt: Some("Dynamic low-angle 28mm wide candid photograph inside a crowded Tokyo arcade at night, crouching side-by-side on a rain-slicked checkered floor in front of a glowing magenta-and-cyan glass UFO claw machine packed with capsule plushies: the young man from <ref1>, wearing a worn mustard canvas utility jacket over a dark knit top, leans forward intently pointing his finger at a yellow plush inside the glass, while the blonde toddler from <ref2> in his crisp white collared shirt presses both palms curiously against the glass looking upward at the descending metal claw. Harsh mixed neon rim light, wet floor reflections, shallow depth of field. Preserve both subjects' exact faces, hair, and identities unchanged.".to_owned()),
            ref_paths: ref_paths_two(
                "oc_multi_character_0103_ref1.jpg",
                "oc_multi_character_0103_ref2.jpg",
            ),
            ref_roles: vec!["ref".to_owned(), "ref".to_owned()],
            seed: 42,
            width: Some(832),
            height: Some(1248),
            aspect_ratio: Some("2:3".to_owned()),
            duration_s: None,
            expect_audio: false,
            is_human: true,
            expect_scene_change: true,
            expected_text: Vec::new(),
        },
        PromptCase {
            id: "same_subject".to_owned(),
            title: "5-View Character Turnaround & Expressions (1-Ref)".to_owned(),
            category: "character_sheet".to_owned(),
            media_kind: "image".to_owned(),
            prompt: "Realistic natural studio photography character turnaround and expression reference sheet of the exact same person from the input image on a completely empty plain seamless white studio background, evenly lit with soft diffused neutral daylight. Uncluttered single-frame layout: on the left, a full-body standing neutral front view from head to shoes in plain dark fitted athletic basics; in the center, a full-body standing neutral back view showing hair and silhouette from behind; stacked vertically on the right, three tight facial expression close-ups of the same person showing (top) a furious angry scowl with deeply furrowed brows, (middle) a deadpan serious neutral gaze, and (bottom) a confident lopsided smirk. Crisp 85mm studio realism, consistent identity across all five views, strictly ZERO text labels, ZERO borders, and ZERO captions.".to_owned(),
            cozy_prompt: Some("Realistic natural studio photography character turnaround and expression reference sheet of the exact same person from <ref1> on a completely empty plain seamless white studio background, evenly lit with soft diffused neutral daylight. Uncluttered single-frame layout: on the left, a full-body standing neutral front view from head to shoes in plain dark fitted athletic basics; in the center, a full-body standing neutral back view showing hair and silhouette from behind; stacked vertically on the right, three tight facial expression close-ups of the same person showing (top) a furious angry scowl with deeply furrowed brows, (middle) a deadpan serious neutral gaze, and (bottom) a confident lopsided smirk. Crisp 85mm studio realism, consistent identity across all five views, strictly ZERO text labels, ZERO borders, and ZERO captions.".to_owned()),
            ref_paths: ref_path("oc_single_character_0001_ref1.jpg"),
            ref_roles: vec!["ref".to_owned()],
            seed: 42,
            width: Some(896),
            height: Some(1200),
            aspect_ratio: Some("3:4".to_owned()),
            duration_s: None,
            expect_audio: false,
            is_human: true,
            expect_scene_change: true,
            expected_text: Vec::new(),
        },
        PromptCase {
            id: "h3_turbo_15s".to_owned(),
            title: "MiniMax H3 Turbo 15s Rainy Izakaya Video+Audio".to_owned(),
            category: "video".to_owned(),
            media_kind: "video".to_owned(),
            prompt: "Cinematic handheld 35mm tracking shot down a narrow rain-soaked Kyoto back-alley at night: red paper lanterns sway gently in the breeze outside a warm timber izakaya while steam rises from an outdoor oden counter; a chef ladles simmering broth into a ceramic bowl as rain patters audibly on corrugated awnings, distant wooden clacks and soft muffled jazz drift through the sliding door.".to_owned(),
            cozy_prompt: None,
            ref_paths: Vec::new(),
            ref_roles: Vec::new(),
            seed: 42,
            width: Some(1280),
            height: Some(720),
            aspect_ratio: Some("16:9".to_owned()),
            duration_s: Some(15.0),
            expect_audio: true,
            is_human: true,
            expect_scene_change: false,
            expected_text: Vec::new(),
        },
    ]
}

/// Load a custom prompt suite from JSON (accepts a JSON array of [`PromptCase`], `{ "cases": [...] }`,
/// or `{ "items": [...] }`). Relative `ref_paths` are resolved against the suite file's parent dir.
pub fn load_prompt_suite(path: &Path) -> Result<Vec<PromptCase>> {
    let raw = fs::read_to_string(path)?;
    let val: Value = serde_json::from_str(&raw)?;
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
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    for case in &mut cases {
        for ref_path in &mut case.ref_paths {
            let p = Path::new(ref_path);
            if !p.is_absolute() {
                *ref_path = base_dir.join(p).to_string_lossy().into_owned();
            }
        }
    }
    Ok(cases)
}

/// Model benchmark specification mapping a canonical model ID to Cozy CLI targets, fal.ai endpoints,
/// Prompt Enhancer capabilities, and ComfyUI workload cells.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelBenchSpec {
    /// Canonical benchmark model slug.
    pub id: String,
    /// Human-readable display name.
    pub display_name: String,
    /// Primary output media kind (`"image"` or `"video"`).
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
    /// Whether this model has a dedicated Official / Native prompt expander.
    #[serde(default)]
    pub supports_official_pe: bool,
    /// Optional Official PE request flag (`"prompt_upsampling"`, `"magic_prompt"`, `"native_rewriter"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub official_pe_mode: Option<String>,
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

    /// Resolve the fal.ai endpoint for a given prompt case.
    pub fn fal_endpoint_for_case(&self, case: &PromptCase) -> Option<&str> {
        if !case.ref_paths.is_empty() {
            self.fal_edit_endpoint.as_deref()
        } else {
            self.fal_t2i_endpoint.as_deref()
        }
    }

    /// Whether this model supports the given case ID.
    pub fn supports_case(&self, case_id: &str) -> bool {
        self.supported_cases.iter().any(|c| c == case_id)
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

/// Canonical fallback reference image paths for built-in edit / reference cases when caller
/// supplies an explicit `v010_dir` or `refs_dir` (LE-6: never falls back to hardcoded paths).
pub fn fallback_ref_paths_for_case(
    case_id: &str,
    v010_dir: Option<&Path>,
    refs_dir: Option<&Path>,
) -> Vec<String> {
    if let Some(case) = default_prompt_cases(refs_dir)
        .into_iter()
        .find(|c| c.id == case_id)
        && !case.ref_paths.is_empty()
    {
        return case.ref_paths;
    }
    match (case_id, v010_dir) {
        ("perf_fibo2_turbo_ref_edit" | "fibo2_edit", Some(base)) => {
            vec![
                base.join("perf/fixtures/ref_portrait.jpg")
                    .to_string_lossy()
                    .into_owned(),
            ]
        }
        _ => Vec::new(),
    }
}

/// Built-in catalog of all 14 benchmark models (`qwen-image-2`, `fibo-2`, `fibo-2-turbo`,
/// `minimax-h3-image`, `ideogram-4-6`, `flux-2`, `flux.3-klein`, `krea-2`, `hunyuan-image-3`,
/// `moss-image`, `p-h3-image`, `sdxl`, `minimax-h3`, `relay-vsr`).
pub fn default_model_specs() -> Vec<ModelBenchSpec> {
    let all_five = || {
        vec![
            "t2i".to_owned(),
            "poster".to_owned(),
            "edit".to_owned(),
            "multi_char".to_owned(),
            "same_subject".to_owned(),
        ]
    };
    let t2i_only = || vec!["t2i".to_owned(), "poster".to_owned()];

    let mut fibo_dev_fields = BTreeMap::new();
    fibo_dev_fields.insert("turbo".to_owned(), Value::Bool(false));

    let mut fibo_turbo_fields = BTreeMap::new();
    fibo_turbo_fields.insert("turbo".to_owned(), Value::Bool(true));

    let mut flux2_turbo_fields = BTreeMap::new();
    flux2_turbo_fields.insert("turbo".to_owned(), Value::Bool(true));

    let mut minimax_h3_fields = BTreeMap::new();
    minimax_h3_fields.insert("turbo".to_owned(), Value::Bool(true));

    vec![
        ModelBenchSpec {
            id: "qwen-image-2".to_owned(),
            display_name: "Qwen Image 2".to_owned(),
            media_kind: "image".to_owned(),
            cozy_target: "qwen-image-2/image".to_owned(),
            cozy_edit_target: Some("qwen-image-2/image".to_owned()),
            fal_t2i_endpoint: Some("fal-ai/qwen-image-2/text-to-image".to_owned()),
            fal_edit_endpoint: Some("fal-ai/qwen-image-2/edit".to_owned()),
            supports_official_pe: false,
            official_pe_mode: None,
            supports_qwen4_pe: true,
            comfyui_cells: vec!["t2i".to_owned(), "edit".to_owned()],
            supported_cases: all_five(),
            default_steps: Some(40),
            extra_cozy_fields: BTreeMap::new(),
            min_vram_gib: 16,
            target_lane: Some("int8".to_owned()),
            comfy_weight_dtype: Some("int8_convrot".to_owned()),
            comfy_recipe_flags: Vec::new(),
            precision_note: None,
        },
        ModelBenchSpec {
            id: "fibo-2".to_owned(),
            display_name: "Fibo 2".to_owned(),
            media_kind: "image".to_owned(),
            cozy_target: "fibo-2/image".to_owned(),
            cozy_edit_target: Some("fibo-2/image".to_owned()),
            fal_t2i_endpoint: Some("bria/fibo-2/generate".to_owned()),
            fal_edit_endpoint: Some("bria/fibo-2/edit".to_owned()),
            supports_official_pe: true,
            official_pe_mode: Some("native".to_owned()),
            supports_qwen4_pe: true,
            comfyui_cells: vec!["perf_fibo2_turbo_t2i".to_owned(), "perf_fibo2_turbo_ref_edit".to_owned()],
            supported_cases: all_five(),
            default_steps: Some(50),
            extra_cozy_fields: fibo_dev_fields,
            min_vram_gib: 16,
            target_lane: Some("int8".to_owned()),
            comfy_weight_dtype: Some("int8_convrot".to_owned()),
            comfy_recipe_flags: Vec::new(),
            precision_note: None,
        },
        ModelBenchSpec {
            id: "fibo-2-turbo".to_owned(),
            display_name: "Fibo-2 Turbo".to_owned(),
            media_kind: "image".to_owned(),
            cozy_target: "fibo-2/image".to_owned(),
            cozy_edit_target: Some("fibo-2/image".to_owned()),
            fal_t2i_endpoint: Some("bria/fibo-2/generate".to_owned()),
            fal_edit_endpoint: Some("bria/fibo-2/edit".to_owned()),
            supports_official_pe: true,
            official_pe_mode: Some("native".to_owned()),
            supports_qwen4_pe: true,
            comfyui_cells: vec![
                "perf_fibo2_turbo_t2i".to_owned(),
                "perf_fibo2_turbo_ref_edit".to_owned(),
            ],
            supported_cases: all_five(),
            default_steps: Some(8),
            extra_cozy_fields: fibo_turbo_fields,
            min_vram_gib: 12,
            target_lane: Some("int8".to_owned()),
            comfy_weight_dtype: Some("int8_convrot".to_owned()),
            comfy_recipe_flags: Vec::new(),
            precision_note: None,
        },
        ModelBenchSpec {
            id: "minimax-h3-image".to_owned(),
            display_name: "MiniMax H3 Image".to_owned(),
            media_kind: "image".to_owned(),
            cozy_target: "minimax-h3-image/generate".to_owned(),
            cozy_edit_target: Some("minimax-h3-image/generate".to_owned()),
            fal_t2i_endpoint: Some("minimax/h3-image/text-to-image".to_owned()),
            fal_edit_endpoint: Some("minimax/h3-image/edit".to_owned()),
            supports_official_pe: false,
            official_pe_mode: None,
            supports_qwen4_pe: true,
            comfyui_cells: vec!["t2i".to_owned()],
            supported_cases: all_five(),
            default_steps: Some(6),
            extra_cozy_fields: BTreeMap::new(),
            min_vram_gib: 16,
            target_lane: None,
            comfy_weight_dtype: None,
            comfy_recipe_flags: Vec::new(),
            precision_note: None,
        },
        ModelBenchSpec {
            id: "ideogram-4-6".to_owned(),
            display_name: "Ideogram 4.6".to_owned(),
            media_kind: "image".to_owned(),
            cozy_target: "ideogram-4-6/image".to_owned(),
            cozy_edit_target: Some("ideogram-4-6/image".to_owned()),
            fal_t2i_endpoint: Some("ideogram/v4.6".to_owned()),
            fal_edit_endpoint: Some("ideogram/v4.6/edit".to_owned()),
            supports_official_pe: true,
            official_pe_mode: Some("magic_prompt".to_owned()),
            supports_qwen4_pe: true,
            comfyui_cells: vec!["perf_ideogram_4_6".to_owned()],
            supported_cases: all_five(),
            default_steps: Some(28),
            extra_cozy_fields: BTreeMap::new(),
            min_vram_gib: 16,
            target_lane: Some("int8".to_owned()),
            comfy_weight_dtype: Some("int8_convrot".to_owned()),
            comfy_recipe_flags: Vec::new(),
            precision_note: None,
        },
        ModelBenchSpec {
            id: "flux-2".to_owned(),
            display_name: "FLUX.2 Dev".to_owned(),
            media_kind: "image".to_owned(),
            cozy_target: "flux-2/image".to_owned(),
            cozy_edit_target: Some("flux-2/image".to_owned()),
            fal_t2i_endpoint: Some("fal-ai/flux-2/klein/9b".to_owned()),
            fal_edit_endpoint: Some("fal-ai/flux-2/klein/9b/edit".to_owned()),
            supports_official_pe: true,
            official_pe_mode: Some("prompt_upsampling".to_owned()),
            supports_qwen4_pe: true,
            comfyui_cells: vec!["perf_flux2_dev_turbo".to_owned()],
            supported_cases: all_five(),
            default_steps: Some(8),
            extra_cozy_fields: flux2_turbo_fields,
            min_vram_gib: 16,
            target_lane: Some("fp8".to_owned()),
            comfy_weight_dtype: Some("fp8_e4m3fn".to_owned()),
            comfy_recipe_flags: Vec::new(),
            precision_note: Some(
                "Matched FP8 (`fp8` / `fp8_e4m3fn`, `bf16` fallback on sm_86); seeded v0.1.0 compared Cozy `int8_conv_rot` vs ComfyUI `flux2_dev_fp8mixed`".to_owned(),
            ),
        },
        ModelBenchSpec {
            id: "flux.3-klein".to_owned(),
            display_name: "FLUX.3 Klein".to_owned(),
            media_kind: "image".to_owned(),
            cozy_target: "flux.3-klein/image".to_owned(),
            cozy_edit_target: Some("flux.3-klein/image".to_owned()),
            fal_t2i_endpoint: Some("blackforestlabs/flux-3/klein/text-to-image".to_owned()),
            fal_edit_endpoint: Some("blackforestlabs/flux-3/klein/edit-image".to_owned()),
            supports_official_pe: true,
            official_pe_mode: Some("prompt_upsampling".to_owned()),
            supports_qwen4_pe: true,
            comfyui_cells: vec!["t2i".to_owned()],
            supported_cases: all_five(),
            default_steps: Some(4),
            extra_cozy_fields: BTreeMap::new(),
            min_vram_gib: 12,
            target_lane: None,
            comfy_weight_dtype: None,
            comfy_recipe_flags: Vec::new(),
            precision_note: None,
        },
        ModelBenchSpec {
            id: "krea-2".to_owned(),
            display_name: "Krea 2".to_owned(),
            media_kind: "image".to_owned(),
            cozy_target: "krea-2/image".to_owned(),
            cozy_edit_target: Some("krea-2/image".to_owned()),
            fal_t2i_endpoint: Some("fal-ai/krea-2/turbo".to_owned()),
            fal_edit_endpoint: None,
            supports_official_pe: false,
            official_pe_mode: None,
            supports_qwen4_pe: true,
            comfyui_cells: vec!["t2i".to_owned()],
            supported_cases: t2i_only(),
            default_steps: Some(8),
            extra_cozy_fields: BTreeMap::new(),
            min_vram_gib: 12,
            target_lane: Some("int8".to_owned()),
            comfy_weight_dtype: Some("int8_convrot".to_owned()),
            comfy_recipe_flags: Vec::new(),
            precision_note: None,
        },
        ModelBenchSpec {
            id: "hunyuan-image-3".to_owned(),
            display_name: "Hunyuan Image 3".to_owned(),
            media_kind: "image".to_owned(),
            cozy_target: "hunyuan-image-3/image".to_owned(),
            cozy_edit_target: None,
            fal_t2i_endpoint: Some("fal-ai/hunyuan-image/v3/text-to-image".to_owned()),
            fal_edit_endpoint: None,
            supports_official_pe: true,
            official_pe_mode: Some("native".to_owned()),
            supports_qwen4_pe: true,
            comfyui_cells: vec!["t2i".to_owned()],
            supported_cases: t2i_only(),
            default_steps: Some(50),
            extra_cozy_fields: BTreeMap::new(),
            min_vram_gib: 80,
            target_lane: Some("bf16".to_owned()),
            comfy_weight_dtype: Some("bf16".to_owned()),
            comfy_recipe_flags: Vec::new(),
            precision_note: Some("80 GB class model".to_owned()),
        },
        ModelBenchSpec {
            id: "moss-image".to_owned(),
            display_name: "MOSS-Image SFT".to_owned(),
            media_kind: "image".to_owned(),
            cozy_target: "moss-image/image".to_owned(),
            cozy_edit_target: Some("moss-image/image".to_owned()),
            fal_t2i_endpoint: None,
            fal_edit_endpoint: None,
            supports_official_pe: false,
            official_pe_mode: None,
            supports_qwen4_pe: true,
            comfyui_cells: vec!["perf_moss_image_sft".to_owned()],
            supported_cases: all_five(),
            default_steps: Some(28),
            extra_cozy_fields: BTreeMap::new(),
            min_vram_gib: 24,
            target_lane: Some("int8".to_owned()),
            comfy_weight_dtype: Some("int8_convrot".to_owned()),
            comfy_recipe_flags: Vec::new(),
            precision_note: None,
        },
        ModelBenchSpec {
            id: "p-h3-image".to_owned(),
            display_name: "P-H3-Image".to_owned(),
            media_kind: "image".to_owned(),
            cozy_target: "p-h3-image/generate".to_owned(),
            cozy_edit_target: Some("p-h3-image/generate".to_owned()),
            fal_t2i_endpoint: None,
            fal_edit_endpoint: None,
            supports_official_pe: false,
            official_pe_mode: None,
            supports_qwen4_pe: true,
            comfyui_cells: vec!["perf_p_h3_image".to_owned()],
            supported_cases: vec!["t2i".to_owned(), "poster".to_owned(), "perf_p_h3_image".to_owned()],
            default_steps: Some(6),
            extra_cozy_fields: BTreeMap::new(),
            min_vram_gib: 16,
            target_lane: Some("int8".to_owned()),
            comfy_weight_dtype: Some("int8_convrot".to_owned()),
            comfy_recipe_flags: Vec::new(),
            precision_note: None,
        },
        ModelBenchSpec {
            id: "sdxl".to_owned(),
            display_name: "SDXL 4096² HiDiffusion".to_owned(),
            media_kind: "image".to_owned(),
            cozy_target: "sdxl/image".to_owned(),
            cozy_edit_target: None,
            fal_t2i_endpoint: Some("fal-ai/fast-sdxl".to_owned()),
            fal_edit_endpoint: None,
            supports_official_pe: false,
            official_pe_mode: None,
            supports_qwen4_pe: true,
            comfyui_cells: vec!["perf_sdxl_4k_hidiffusion".to_owned()],
            supported_cases: vec!["t2i".to_owned(), "poster".to_owned(), "perf_sdxl_4k_hidiffusion".to_owned()],
            default_steps: Some(30),
            extra_cozy_fields: BTreeMap::new(),
            min_vram_gib: 12,
            target_lane: Some("bf16".to_owned()),
            comfy_weight_dtype: Some("bf16".to_owned()),
            comfy_recipe_flags: vec!["--hidiffusion-recipe official-sdxl-4k".to_owned()],
            precision_note: Some(
                "4096² HiDiffusion BF16 (official blocks in=6/out=2 + ca=4/4, T2=0.30/T1=0.70, DDIM eta=1.0); seeded v0.1.0 ComfyUI used broken jankhidiffusion SDXL_ultra (in=3/out=5) + euler_ancestral + fp8".to_owned(),
            ),
        },
        ModelBenchSpec {
            id: "minimax-h3".to_owned(),
            display_name: "MiniMax H3 Turbo 15s".to_owned(),
            media_kind: "video".to_owned(),
            cozy_target: "minimax-h3/generate".to_owned(),
            cozy_edit_target: None,
            fal_t2i_endpoint: Some("fal-ai/minimax/hailuo-02/standard/text-to-video".to_owned()),
            fal_edit_endpoint: None,
            supports_official_pe: false,
            official_pe_mode: None,
            supports_qwen4_pe: true,
            comfyui_cells: vec!["perf_minimax_h3_turbo_15s".to_owned(), "h3_turbo_15s".to_owned()],
            supported_cases: vec!["h3_turbo_15s".to_owned(), "perf_minimax_h3_turbo_15s".to_owned()],
            default_steps: None,
            extra_cozy_fields: minimax_h3_fields,
            min_vram_gib: 24,
            target_lane: None,
            comfy_weight_dtype: None,
            comfy_recipe_flags: Vec::new(),
            precision_note: None,
        },
        ModelBenchSpec {
            id: "relay-vsr".to_owned(),
            display_name: "RelayVSR INT8".to_owned(),
            media_kind: "video".to_owned(),
            cozy_target: "relayvsr/upscale".to_owned(),
            cozy_edit_target: None,
            fal_t2i_endpoint: None,
            fal_edit_endpoint: None,
            supports_official_pe: false,
            official_pe_mode: None,
            supports_qwen4_pe: false,
            comfyui_cells: vec!["perf_relay_vsr".to_owned()],
            supported_cases: vec!["perf_relay_vsr".to_owned()],
            default_steps: None,
            extra_cozy_fields: BTreeMap::new(),
            min_vram_gib: 12,
            target_lane: Some("int8".to_owned()),
            comfy_weight_dtype: Some("int8_convrot".to_owned()),
            comfy_recipe_flags: Vec::new(),
            precision_note: Some("INT8 video super-resolution".to_owned()),
        },
    ]
}

/// Find a [`ModelBenchSpec`] by canonical ID or common alias.
pub fn find_model_spec(id: &str) -> Option<ModelBenchSpec> {
    let norm = id.trim().to_ascii_lowercase();
    default_model_specs().into_iter().find(|m| {
        m.id == norm
            || (norm == "flux-3-klein" && m.id == "flux.3-klein")
            || (norm == "relayvsr" && m.id == "relay-vsr")
    })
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
    /// below [`EXACT_KERNEL_MIN_SSIM`] (`0.995`).
    #[serde(default)]
    pub exact_drift_flagged: bool,
    /// `true` if this kernel meets the quality floor (`SSIM >= 0.85` and, when VIEScore is
    /// present, `VIEScore O delta >= -0.3`).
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
    /// Exact OCR phrase match fraction (`[0, 1]`).
    #[serde(default)]
    pub ocr_exact: Option<f64>,
    /// Normalized Levenshtein OCR similarity (`[0, 1]`).
    #[serde(default)]
    pub ocr_fuzzy: Option<f64>,
    /// Raw extracted OCR text.
    #[serde(default)]
    pub ocr_text: Option<String>,
    /// Whether the VLM judge detected verbatim-copy / ignored-edit collapse.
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
    /// Cozy version label (e.g. `"v0.1.0"`, `"v0.1.0-perf"`, `"rc/0.29.0"`).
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
    /// Primary representative latency in seconds: prefers `warm_median_s`, then `wall_s`,
    /// then `execution_s`.
    pub fn primary_time_s(&self) -> Option<f64> {
        self.warm_median_s.or(self.wall_s).or(self.execution_s)
    }
}
