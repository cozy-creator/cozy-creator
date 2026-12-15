//! Kandinsky 6.0 configuration, variant detection (Lite 3B & Pro 29B, Base SFT & PiFlow Distill),
//! canvas/audio geometry helpers, and [`DitArchitecture`] implementation.

use serde::{Deserialize, Serialize};
use strassen::internal::graph::{BlockGraphSpec, BlockKernelOp};
use strassen::internal::models::{BlockGroupKind, BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor};
use strassen::QuantLane;
use tensorfs::format::Component;

use crate::{Kandinsky6Error, Result};

/// Primary Diffusers / TensorFS component name for the Kandinsky 6.0 CrossDiT denoiser.
pub const KANDINSKY6_TRANSFORMER_COMPONENT: &str = "transformer";
/// Video VAE (`AutoencoderKLHunyuanVideo`) component name.
pub const KANDINSKY6_VAE_COMPONENT: &str = "vae";
/// Audio Mel-VAE (`MMAudioVAE`) component name.
pub const KANDINSKY6_AUDIO_VAE_COMPONENT: &str = "audio_vae";
/// Audio BigVGAN v2 44.1 kHz vocoder (`MMAudioVocoder`) component name.
pub const KANDINSKY6_VOCODER_COMPONENT: &str = "vocoder";
/// Primary Qwen2.5-VL-7B text encoder component name.
pub const KANDINSKY6_TEXT_ENCODER_COMPONENT: &str = "text_encoder";
/// Secondary CLIP ViT-L/14 pooled text encoder component name.
pub const KANDINSKY6_TEXT_ENCODER_2_COMPONENT: &str = "text_encoder_2";

/// Default video framerate (24 fps).
pub const KANDINSKY6_FPS: f64 = 24.0;
/// Default 5s video canvas width (multiple of 16: VAE 8x * patch 2x).
pub const KANDINSKY6_DEFAULT_WIDTH: u32 = 864;
/// Default 5s video canvas height (multiple of 16: VAE 8x * patch 2x).
pub const KANDINSKY6_DEFAULT_HEIGHT: u32 = 480;
/// Default 5s video pixel frame count (`(31 - 1) * 4 + 1 = 121`).
pub const KANDINSKY6_DEFAULT_FRAMES: u32 = 121;
/// Spatial pixel alignment required by HunyuanVideo VAE (8x) * CrossDiT patch (2x).
pub const KANDINSKY6_SPATIAL_STRIDE: u32 = 16;
/// Video VAE spatial compression ratio.
pub const KANDINSKY6_VAE_SPATIAL_STRIDE: u32 = 8;
/// Video VAE temporal compression ratio.
pub const KANDINSKY6_VAE_TEMPORAL_STRIDE: u32 = 4;
/// Canonical HunyuanVideo VAE scaling factor.
pub const KANDINSKY6_VIDEO_VAE_SCALING_FACTOR: f64 = 0.476_986;

/// Audio sample rate (44.1 kHz mono).
pub const KANDINSKY6_AUDIO_SAMPLE_RATE: u32 = 44_100;
/// Total audio downsample factor: 2 (MMAudio Mel-VAE) * 512 (BigVGAN v2) = 1024 samples/latent frame.
pub const KANDINSKY6_AUDIO_DOWNSAMPLE_FACTOR: usize = 1024;
/// Base SFT checkpoint `audio_vae.scaling_factor`.
pub const KANDINSKY6_AUDIO_VAE_SCALING_BASE: f64 = 0.5302;
/// PiFlow Distilled checkpoint `audio_vae.scaling_factor`.
pub const KANDINSKY6_AUDIO_VAE_SCALING_DISTILL: f64 = 0.417;

/// Default base SFT inference steps (FlowMatch Euler).
pub const KANDINSKY6_BASE_DEFAULT_STEPS: usize = 50;
/// Default base SFT classifier-free guidance scale.
pub const KANDINSKY6_BASE_DEFAULT_CFG: f32 = 5.0;
/// Default PiFlow distilled inference steps (CFG-free).
pub const KANDINSKY6_DISTILL_DEFAULT_STEPS: usize = 10;
/// Default PiFlow distilled CFG scale (no CFG).
pub const KANDINSKY6_DISTILL_DEFAULT_CFG: f32 = 1.0;
/// Default PiFlow grid points (`out_visual_dim = 160 = 16 * 10`, `out_audio_dim = 400 = 40 * 10`).
pub const KANDINSKY6_PIFLOW_N_GRID: usize = 10;
/// Default flow-matching time shift.
pub const KANDINSKY6_DEFAULT_SHIFT: f64 = 5.0;
/// Default Qwen2.5-VL max active text tokens (after cropping the 129-token system prefix).
pub const KANDINSKY6_TEXT_MAX_LEN: usize = 1024;
/// Exact system-prompt token prefix cropped from Qwen2.5-VL hidden states.
pub const KANDINSKY6_QWEN_CROP_START: usize = 129;

/// Exact tensor count of Kandinsky 6.0 Lite 3B CrossDiT (`32` fused + `2+2` text + `39` shared).
pub const KANDINSKY6_LITE_TENSOR_COUNT: usize = 2399;
/// Exact tensor count of Kandinsky 6.0 Pro 29B CrossDiT (`60` fused + `4+4` text + `39` shared).
pub const KANDINSKY6_PRO_TENSOR_COUNT: usize = 4471;

/// Model checkpoint variant of Kandinsky 6.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Kandinsky6Variant {
    /// Lite 3B Base SFT (`50` steps, CFG `5.0`, `audio_vae.scaling_factor = 0.5302`).
    Lite,
    /// Lite 3B PiFlow Distill (`10` steps, CFG `1.0`, `n_grid = 10`, `audio_vae.scaling_factor = 0.417`).
    LiteDistill,
    /// Pro 29B Base SFT (`50` steps, CFG `5.0`, `audio_vae.scaling_factor = 0.5302`).
    Pro,
    /// Pro 29B PiFlow Distill (`10` steps, CFG `1.0`, `n_grid = 10`, `audio_vae.scaling_factor = 0.417`).
    ProDistill,
}

impl Kandinsky6Variant {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lite => "kandinsky-6-lite",
            Self::LiteDistill => "kandinsky-6-lite-distill",
            Self::Pro => "kandinsky-6-pro",
            Self::ProDistill => "kandinsky-6-pro-distill",
        }
    }

    pub const fn is_distill(self) -> bool {
        matches!(self, Self::LiteDistill | Self::ProDistill)
    }

    pub const fn is_pro(self) -> bool {
        matches!(self, Self::Pro | Self::ProDistill)
    }

    pub const fn default_steps(self) -> usize {
        if self.is_distill() {
            KANDINSKY6_DISTILL_DEFAULT_STEPS
        } else {
            KANDINSKY6_BASE_DEFAULT_STEPS
        }
    }

    pub const fn default_guidance(self) -> f32 {
        if self.is_distill() {
            KANDINSKY6_DISTILL_DEFAULT_CFG
        } else {
            KANDINSKY6_BASE_DEFAULT_CFG
        }
    }

    pub const fn default_audio_vae_scaling_factor(self) -> f64 {
        if self.is_distill() {
            KANDINSKY6_AUDIO_VAE_SCALING_DISTILL
        } else {
            KANDINSKY6_AUDIO_VAE_SCALING_BASE
        }
    }
}

/// Complete architectural configuration for Kandinsky 6.0 `DiffusionTransformer3D` CrossDiT.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Kandinsky6Config {
    pub variant: Kandinsky6Variant,
    pub model_dim: usize,
    pub ff_dim: usize,
    pub time_dim: usize,
    pub axes_dims: [usize; 3],
    pub model_dim_a: usize,
    pub ff_dim_a: usize,
    pub time_dim_a: usize,
    pub axes_dims_a: [usize; 3],
    pub audio_freqs_scaling: f64,
    pub num_text_blocks: usize,
    pub num_visual_blocks: usize,
    pub patch_size: [usize; 3],
    pub scale_factor: [f64; 3],
    pub in_visual_dim: usize,
    pub out_visual_dim: usize,
    pub in_audio_dim: usize,
    pub out_audio_dim: usize,
    pub in_text_dim: usize,
    pub in_text_dim2: usize,
    pub visual_cond: bool,
    pub is_multimodal: bool,
    pub ca_rope: bool,
    pub cross_gates: bool,
    pub fix_modulation: bool,
    pub text_token_padding: bool,
    pub visual_token_type_num_embeddings: usize,
    /// `None` for Base SFT (`out_visual_dim = 16`, `out_audio_dim = 40`),
    /// `Some(10)` for PiFlow Distill (`out_visual_dim = 160`, `out_audio_dim = 400`).
    pub piflow_n_grid: Option<usize>,
    /// Per-checkpoint audio VAE scaling factor (`0.5302` base vs `0.417` PiFlow distill).
    pub audio_vae_scaling_factor: f64,
}

impl Default for Kandinsky6Config {
    fn default() -> Self {
        Self::lite_distill()
    }
}

impl Kandinsky6Config {
    /// Canonical Kandinsky 6.0 Lite 3B Base SFT (`50` steps, CFG `5.0`, 2,399 tensors).
    pub fn lite_base() -> Self {
        Self {
            variant: Kandinsky6Variant::Lite,
            model_dim: 1792,
            ff_dim: 7168,
            time_dim: 512,
            axes_dims: [16, 24, 24],
            model_dim_a: 896,
            ff_dim_a: 3584,
            time_dim_a: 512,
            axes_dims_a: [16, 24, 24],
            audio_freqs_scaling: 0.144,
            num_text_blocks: 2,
            num_visual_blocks: 32,
            patch_size: [1, 2, 2],
            scale_factor: [1.0, 2.0, 2.0],
            in_visual_dim: 16,
            out_visual_dim: 16,
            in_audio_dim: 40,
            out_audio_dim: 40,
            in_text_dim: 3584,
            in_text_dim2: 768,
            visual_cond: true,
            is_multimodal: true,
            ca_rope: true,
            cross_gates: true,
            fix_modulation: true,
            text_token_padding: true,
            visual_token_type_num_embeddings: 2,
            piflow_n_grid: None,
            audio_vae_scaling_factor: KANDINSKY6_AUDIO_VAE_SCALING_BASE,
        }
    }

    /// Canonical Kandinsky 6.0 Lite 3B PiFlow Distill (`10` steps, CFG `1.0`, `n_grid=10`, 2,399 tensors).
    pub fn lite_distill() -> Self {
        Self {
            variant: Kandinsky6Variant::LiteDistill,
            out_visual_dim: 16 * KANDINSKY6_PIFLOW_N_GRID,
            out_audio_dim: 40 * KANDINSKY6_PIFLOW_N_GRID,
            piflow_n_grid: Some(KANDINSKY6_PIFLOW_N_GRID),
            audio_vae_scaling_factor: KANDINSKY6_AUDIO_VAE_SCALING_DISTILL,
            ..Self::lite_base()
        }
    }

    /// Canonical Kandinsky 6.0 Pro 29B Base SFT (`50` steps, CFG `5.0`, 4,471 tensors).
    pub fn pro_base() -> Self {
        Self {
            variant: Kandinsky6Variant::Pro,
            model_dim: 4096,
            ff_dim: 16384,
            time_dim: 1024,
            axes_dims: [32, 48, 48],
            model_dim_a: 2048,
            ff_dim_a: 7168,
            time_dim_a: 1024,
            axes_dims_a: [32, 48, 48],
            audio_freqs_scaling: 0.144,
            num_text_blocks: 4,
            num_visual_blocks: 60,
            patch_size: [1, 2, 2],
            scale_factor: [1.0, 2.0, 2.0],
            in_visual_dim: 16,
            out_visual_dim: 16,
            in_audio_dim: 40,
            out_audio_dim: 40,
            in_text_dim: 3584,
            in_text_dim2: 768,
            visual_cond: true,
            is_multimodal: true,
            ca_rope: true,
            cross_gates: true,
            fix_modulation: true,
            text_token_padding: true,
            visual_token_type_num_embeddings: 2,
            piflow_n_grid: None,
            audio_vae_scaling_factor: KANDINSKY6_AUDIO_VAE_SCALING_BASE,
        }
    }

    /// Canonical Kandinsky 6.0 Pro 29B PiFlow Distill (`10` steps, CFG `1.0`, `n_grid=10`, 4,471 tensors).
    pub fn pro_distill() -> Self {
        Self {
            variant: Kandinsky6Variant::ProDistill,
            out_visual_dim: 16 * KANDINSKY6_PIFLOW_N_GRID,
            out_audio_dim: 40 * KANDINSKY6_PIFLOW_N_GRID,
            piflow_n_grid: Some(KANDINSKY6_PIFLOW_N_GRID),
            audio_vae_scaling_factor: KANDINSKY6_AUDIO_VAE_SCALING_DISTILL,
            ..Self::pro_base()
        }
    }

    /// Tiny synthetic CrossDiT configuration for fast CPU unit tests (preserves exact asymmetry
    /// `model_dim != model_dim_a`, swapped `cross_gates`, double-norm `OutLayerAudio`, and optional
    /// PiFlow grid reshape).
    pub fn tiny_for_test(piflow: bool) -> Self {
        let n_grid = if piflow { 4 } else { 1 };
        Self {
            variant: if piflow {
                Kandinsky6Variant::LiteDistill
            } else {
                Kandinsky6Variant::Lite
            },
            model_dim: 32,
            ff_dim: 64,
            time_dim: 16,
            axes_dims: [4, 6, 6],
            model_dim_a: 16,
            ff_dim_a: 32,
            time_dim_a: 16,
            axes_dims_a: [4, 6, 6],
            audio_freqs_scaling: 0.144,
            num_text_blocks: 1,
            num_visual_blocks: 2,
            patch_size: [1, 2, 2],
            scale_factor: [1.0, 2.0, 2.0],
            in_visual_dim: 4,
            out_visual_dim: 4 * n_grid,
            in_audio_dim: 8,
            out_audio_dim: 8 * n_grid,
            in_text_dim: 24,
            in_text_dim2: 12,
            visual_cond: true,
            is_multimodal: true,
            ca_rope: true,
            cross_gates: true,
            fix_modulation: true,
            text_token_padding: true,
            visual_token_type_num_embeddings: 2,
            piflow_n_grid: if piflow { Some(n_grid) } else { None },
            audio_vae_scaling_factor: if piflow {
                KANDINSKY6_AUDIO_VAE_SCALING_DISTILL
            } else {
                KANDINSKY6_AUDIO_VAE_SCALING_BASE
            },
        }
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.axes_dims.iter().sum()
    }

    #[inline]
    pub fn head_dim_a(&self) -> usize {
        self.axes_dims_a.iter().sum()
    }

    #[inline]
    pub fn num_heads(&self) -> usize {
        self.model_dim / self.head_dim().max(1)
    }

    #[inline]
    pub fn num_heads_a(&self) -> usize {
        self.model_dim_a / self.head_dim_a().max(1)
    }

    /// Raw input channels per visual voxel before patching (`2 * in_visual_dim + 1 = 33` when `visual_cond=true`).
    #[inline]
    pub fn visual_input_channels(&self) -> usize {
        if self.visual_cond {
            2 * self.in_visual_dim + 1
        } else {
            self.in_visual_dim
        }
    }

    /// Flattened patch input dimension fed into `visual_embeddings.in_layer` (`4 * 33 = 132`).
    #[inline]
    pub fn visual_patch_in_dim(&self) -> usize {
        self.patch_size.iter().product::<usize>() * self.visual_input_channels()
    }

    /// Flattened patch output dimension emitted by `out_layer.out_layer` (`4 * out_visual_dim`).
    #[inline]
    pub fn visual_patch_out_dim(&self) -> usize {
        self.patch_size.iter().product::<usize>() * self.out_visual_dim
    }

    /// Per-step single-grid output channels for video (`out_visual_dim / n_grid`).
    #[inline]
    pub fn base_out_visual_dim(&self) -> usize {
        let g = self.piflow_n_grid.unwrap_or(1);
        self.out_visual_dim / g
    }

    /// Per-step single-grid output channels for audio (`out_audio_dim / n_grid`).
    #[inline]
    pub fn base_out_audio_dim(&self) -> usize {
        let g = self.piflow_n_grid.unwrap_or(1);
        self.out_audio_dim / g
    }

    /// Modulation output width for `va_modulation`: `2 * D_v + D_a` when `cross_gates=true`, else `3 * D_v`.
    #[inline]
    pub fn va_modulation_out_dim(&self) -> usize {
        if self.cross_gates {
            2 * self.model_dim + self.model_dim_a
        } else {
            3 * self.model_dim
        }
    }

    /// Modulation output width for `av_modulation`: `2 * D_a + D_v` when `cross_gates=true`, else `3 * D_a`.
    #[inline]
    pub fn av_modulation_out_dim(&self) -> usize {
        if self.cross_gates {
            2 * self.model_dim_a + self.model_dim
        } else {
            3 * self.model_dim_a
        }
    }

    #[inline]
    pub fn is_piflow(&self) -> bool {
        self.piflow_n_grid.is_some_and(|g| g >= 2)
    }

    /// Validate all structural invariants loudly.
    pub fn validate(&self) -> Result<()> {
        let hd = self.head_dim();
        let hda = self.head_dim_a();
        if hd == 0 || !hd.is_multiple_of(2) || self.model_dim == 0 || !self.model_dim.is_multiple_of(hd) {
            return Err(Kandinsky6Error::Config(format!(
                "model_dim ({}) must be a positive multiple of even head_dim ({hd})",
                self.model_dim
            )));
        }
        if hda == 0 || !hda.is_multiple_of(2) || self.model_dim_a == 0 || !self.model_dim_a.is_multiple_of(hda) {
            return Err(Kandinsky6Error::Config(format!(
                "model_dim_a ({}) must be a positive multiple of even head_dim_a ({hda})",
                self.model_dim_a
            )));
        }
        for &d in self.axes_dims.iter().chain(self.axes_dims_a.iter()) {
            if d == 0 || !d.is_multiple_of(2) {
                return Err(Kandinsky6Error::Config(format!(
                    "all RoPE axes_dims must be even and positive, got {:?} / {:?}",
                    self.axes_dims, self.axes_dims_a
                )));
            }
        }
        if self.patch_size.contains(&0) {
            return Err(Kandinsky6Error::Config(format!(
                "patch_size must be positive, got {:?}",
                self.patch_size
            )));
        }
        if self.num_visual_blocks == 0 {
            return Err(Kandinsky6Error::Config(
                "num_visual_blocks must be >= 1".into(),
            ));
        }
        if let Some(g) = self.piflow_n_grid {
            if g < 2 {
                return Err(Kandinsky6Error::Config(format!(
                    "piflow_n_grid must be >= 2 when set, got {g}"
                )));
            }
            if !self.out_visual_dim.is_multiple_of(g) || !self.out_audio_dim.is_multiple_of(g) {
                return Err(Kandinsky6Error::Config(format!(
                    "out_visual_dim ({}) and out_audio_dim ({}) must be divisible by piflow_n_grid ({g})",
                    self.out_visual_dim, self.out_audio_dim
                )));
            }
        }
        if !self.audio_vae_scaling_factor.is_finite() || self.audio_vae_scaling_factor <= 0.0 {
            return Err(Kandinsky6Error::Config(format!(
                "audio_vae_scaling_factor must be finite positive, got {}",
                self.audio_vae_scaling_factor
            )));
        }
        Ok(())
    }

    /// Infer [`Kandinsky6Config`] from a TensorFS `transformer` [`Component`].
    pub fn from_component(component: &Component) -> Result<Self> {
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));

        let get_usize = |k: &str| json.get(k).and_then(serde_json::Value::as_u64).map(|v| v as usize);
        let get_f64 = |k: &str| json.get(k).and_then(serde_json::Value::as_f64);
        let get_bool = |k: &str| json.get(k).and_then(serde_json::Value::as_bool);

        // Determine Lite vs Pro and Base vs Distill from config or tensor shapes.
        let model_dim = get_usize("model_dim").or_else(|| {
            component
                .tensors
                .iter()
                .find(|t| t.key == "visual_embeddings.in_layer.weight")
                .and_then(|t| t.shape.first().copied())
                .map(|v| v as usize)
        });
        let out_visual_patch = component
            .tensors
            .iter()
            .find(|t| t.key == "out_layer.out_layer.weight")
            .and_then(|t| t.shape.first().copied())
            .map(|v| v as usize);
        let out_visual_dim_cfg = get_usize("out_visual_dim");
        let in_visual_dim_cfg = get_usize("in_visual_dim").unwrap_or(16);

        let is_pro = model_dim.is_some_and(|d| d >= 3072)
            || component
                .tensors
                .iter()
                .any(|t| t.key.starts_with("visual_transformer_blocks.32."));
        let is_distill = out_visual_dim_cfg.is_some_and(|d| d > in_visual_dim_cfg)
            || out_visual_patch.is_some_and(|p| p >= 4 * in_visual_dim_cfg * 2);

        let mut cfg = match (is_pro, is_distill) {
            (false, false) => Self::lite_base(),
            (false, true) => Self::lite_distill(),
            (true, false) => Self::pro_base(),
            (true, true) => Self::pro_distill(),
        };

        if let Some(v) = model_dim {
            cfg.model_dim = v;
        }
        if let Some(v) = get_usize("ff_dim") {
            cfg.ff_dim = v;
        }
        if let Some(v) = get_usize("time_dim") {
            cfg.time_dim = v;
        }
        if let Some(v) = get_usize("model_dim_a") {
            cfg.model_dim_a = v;
        }
        if let Some(v) = get_usize("ff_dim_a") {
            cfg.ff_dim_a = v;
        }
        if let Some(v) = get_usize("time_dim_a") {
            cfg.time_dim_a = v;
        }
        if let Some(v) = get_f64("audio_freqs_scaling") {
            cfg.audio_freqs_scaling = v;
        }
        if let Some(v) = get_usize("num_text_blocks") {
            cfg.num_text_blocks = v;
        }
        if let Some(v) = get_usize("num_visual_blocks") {
            cfg.num_visual_blocks = v;
        }
        if let Some(v) = get_usize("in_visual_dim") {
            cfg.in_visual_dim = v;
        }
        if let Some(v) = out_visual_dim_cfg {
            cfg.out_visual_dim = v;
        }
        if let Some(v) = get_usize("in_audio_dim") {
            cfg.in_audio_dim = v;
        }
        if let Some(v) = get_usize("out_audio_dim") {
            cfg.out_audio_dim = v;
        }
        if let Some(v) = get_usize("in_text_dim") {
            cfg.in_text_dim = v;
        }
        if let Some(v) = get_usize("in_text_dim2") {
            cfg.in_text_dim2 = v;
        }
        if let Some(v) = get_bool("visual_cond") {
            cfg.visual_cond = v;
        }
        if let Some(v) = get_bool("is_multimodal") {
            cfg.is_multimodal = v;
        }
        if let Some(v) = get_bool("ca_rope") {
            cfg.ca_rope = v;
        }
        if let Some(v) = get_bool("cross_gates") {
            cfg.cross_gates = v;
        }
        if let Some(v) = get_bool("fix_modulation") {
            cfg.fix_modulation = v;
        }
        if let Some(v) = get_bool("text_token_padding") {
            cfg.text_token_padding = v;
        }
        if let Some(v) = get_usize("visual_token_type_num_embeddings") {
            cfg.visual_token_type_num_embeddings = v;
        }
        if let Some(arr) = json.get("axes_dims").and_then(serde_json::Value::as_array)
            && arr.len() == 3
            && let (Some(a), Some(b), Some(c)) = (arr[0].as_u64(), arr[1].as_u64(), arr[2].as_u64())
        {
            cfg.axes_dims = [a as usize, b as usize, c as usize];
        }
        if let Some(arr) = json.get("axes_dims_a").and_then(serde_json::Value::as_array)
            && arr.len() == 3
            && let (Some(a), Some(b), Some(c)) = (arr[0].as_u64(), arr[1].as_u64(), arr[2].as_u64())
        {
            cfg.axes_dims_a = [a as usize, b as usize, c as usize];
        }
        if let Some(arr) = json.get("patch_size").and_then(serde_json::Value::as_array)
            && arr.len() == 3
            && let (Some(a), Some(b), Some(c)) = (arr[0].as_u64(), arr[1].as_u64(), arr[2].as_u64())
        {
            cfg.patch_size = [a as usize, b as usize, c as usize];
        }
        if let Some(arr) = json.get("scale_factor").and_then(serde_json::Value::as_array)
            && arr.len() == 3
            && let (Some(a), Some(b), Some(c)) = (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
        {
            cfg.scale_factor = [a, b, c];
        }

        // Resolve PiFlow n_grid from out_visual_dim / in_visual_dim ratio.
        if cfg.out_visual_dim > cfg.in_visual_dim
            && cfg.out_visual_dim.is_multiple_of(cfg.in_visual_dim)
        {
            cfg.piflow_n_grid = Some(cfg.out_visual_dim / cfg.in_visual_dim);
            cfg.audio_vae_scaling_factor = KANDINSKY6_AUDIO_VAE_SCALING_DISTILL;
        } else {
            cfg.piflow_n_grid = None;
            cfg.audio_vae_scaling_factor = KANDINSKY6_AUDIO_VAE_SCALING_BASE;
        }

        cfg.validate()?;
        Ok(cfg)
    }

    /// Generate the exact expected tensor manifest for `transformer` matching upstream safetensors 1:1.
    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        let mut out = Vec::with_capacity(
            39 + self.num_text_blocks * 28 + self.num_visual_blocks * 72,
        );
        let push = |out: &mut Vec<ExpectedTensor>, key: String, shape: Vec<u64>, quantizable: bool| {
            out.push(ExpectedTensor {
                key,
                shape,
                quantizable,
                optional: false,
            });
        };

        let dv = self.model_dim as u64;
        let ffv = self.ff_dim as u64;
        let tv = self.time_dim as u64;
        let hdv = self.head_dim() as u64;
        let da = self.model_dim_a as u64;
        let ffa = self.ff_dim_a as u64;
        let ta = self.time_dim_a as u64;
        let hda = self.head_dim_a() as u64;
        let t1 = self.in_text_dim as u64;
        let t2 = self.in_text_dim2 as u64;

        // Shared non-block heads (39 tensors).
        push(&mut out, "visual_embeddings.in_layer.weight".into(), vec![dv, self.visual_patch_in_dim() as u64], false);
        push(&mut out, "visual_embeddings.in_layer.bias".into(), vec![dv], false);
        if self.visual_token_type_num_embeddings > 0 {
            push(&mut out, "visual_token_type_embeddings.weight".into(), vec![self.visual_token_type_num_embeddings as u64, dv], false);
        }
        push(&mut out, "audio_embeddings.in_layer.weight".into(), vec![da, self.in_audio_dim as u64], false);
        push(&mut out, "audio_embeddings.in_layer.bias".into(), vec![da], false);
        push(&mut out, "audio_embeddings.norm.weight".into(), vec![da], false);
        push(&mut out, "audio_embeddings.norm.bias".into(), vec![da], false);

        for (prefix, d, td) in [("video", dv, tv), ("audio", da, ta)] {
            push(&mut out, format!("{prefix}_time_embeddings.timestep_embedder.linear_1.weight"), vec![td, d], false);
            push(&mut out, format!("{prefix}_time_embeddings.timestep_embedder.linear_1.bias"), vec![td], false);
            push(&mut out, format!("{prefix}_time_embeddings.timestep_embedder.linear_2.weight"), vec![td, td], false);
            push(&mut out, format!("{prefix}_time_embeddings.timestep_embedder.linear_2.bias"), vec![td], false);

            push(&mut out, format!("{prefix}_text_embeddings.in_layer.weight"), vec![d, t1], false);
            push(&mut out, format!("{prefix}_text_embeddings.in_layer.bias"), vec![d], false);
            push(&mut out, format!("{prefix}_text_embeddings.norm.weight"), vec![d], false);
            push(&mut out, format!("{prefix}_text_embeddings.norm.bias"), vec![d], false);

            push(&mut out, format!("{prefix}_pooled_text_embeddings.in_layer.weight"), vec![td, t2], false);
            push(&mut out, format!("{prefix}_pooled_text_embeddings.in_layer.bias"), vec![td], false);
            push(&mut out, format!("{prefix}_pooled_text_embeddings.norm.weight"), vec![td], false);
            push(&mut out, format!("{prefix}_pooled_text_embeddings.norm.bias"), vec![td], false);
        }

        // Output layers
        push(&mut out, "out_layer.modulation.out_layer.weight".into(), vec![2 * dv, tv], false);
        push(&mut out, "out_layer.modulation.out_layer.bias".into(), vec![2 * dv], false);
        push(&mut out, "out_layer.out_layer.weight".into(), vec![self.visual_patch_out_dim() as u64, dv], false);
        push(&mut out, "out_layer.out_layer.bias".into(), vec![self.visual_patch_out_dim() as u64], false);

        push(&mut out, "audio_out_layer.modulation.out_layer.weight".into(), vec![2 * da, ta], false);
        push(&mut out, "audio_out_layer.modulation.out_layer.bias".into(), vec![2 * da], false);
        push(&mut out, "audio_out_layer.out_layer.weight".into(), vec![self.out_audio_dim as u64, da], false);
        push(&mut out, "audio_out_layer.out_layer.bias".into(), vec![self.out_audio_dim as u64], false);

        // Text transformer blocks (14 tensors each).
        for (prefix, d, ff, td, hd) in [("video", dv, ffv, tv, hdv), ("audio", da, ffa, ta, hda)] {
            for i in 0..self.num_text_blocks {
                let p = format!("{prefix}_text_transformer_blocks.{i}");
                push(&mut out, format!("{p}.text_modulation.out_layer.weight"), vec![6 * d, td], false);
                push(&mut out, format!("{p}.text_modulation.out_layer.bias"), vec![6 * d], false);
                push(&mut out, format!("{p}.attn.to_query.weight"), vec![d, d], true);
                push(&mut out, format!("{p}.attn.to_query.bias"), vec![d], false);
                push(&mut out, format!("{p}.attn.to_key.weight"), vec![d, d], true);
                push(&mut out, format!("{p}.attn.to_key.bias"), vec![d], false);
                push(&mut out, format!("{p}.attn.to_value.weight"), vec![d, d], true);
                push(&mut out, format!("{p}.attn.to_value.bias"), vec![d], false);
                push(&mut out, format!("{p}.attn.query_norm.weight"), vec![hd], false);
                push(&mut out, format!("{p}.attn.key_norm.weight"), vec![hd], false);
                push(&mut out, format!("{p}.attn.out_layer.weight"), vec![d, d], true);
                push(&mut out, format!("{p}.attn.out_layer.bias"), vec![d], false);
                push(&mut out, format!("{p}.feed_forward.net.0.proj.weight"), vec![ff, d], true);
                push(&mut out, format!("{p}.feed_forward.net.2.weight"), vec![d, ff], true);
            }
        }

        // Fused visual+audio decoder blocks (72 tensors each).
        let va_mod_out = self.va_modulation_out_dim() as u64;
        let av_mod_out = self.av_modulation_out_dim() as u64;
        for i in 0..self.num_visual_blocks {
            let p = format!("visual_transformer_blocks.{i}");
            for (sub, d, ff, td, hd) in [
                ("video_dec_block", dv, ffv, tv, hdv),
                ("audio_dec_block", da, ffa, ta, hda),
            ] {
                let sp = format!("{p}.{sub}");
                push(&mut out, format!("{sp}.visual_modulation.out_layer.weight"), vec![9 * d, td], false);
                push(&mut out, format!("{sp}.visual_modulation.out_layer.bias"), vec![9 * d], false);
                for attn_name in ["self_attention", "cross_attention"] {
                    let ap = format!("{sp}.{attn_name}");
                    push(&mut out, format!("{ap}.to_query.weight"), vec![d, d], true);
                    push(&mut out, format!("{ap}.to_query.bias"), vec![d], false);
                    push(&mut out, format!("{ap}.to_key.weight"), vec![d, d], true);
                    push(&mut out, format!("{ap}.to_key.bias"), vec![d], false);
                    push(&mut out, format!("{ap}.to_value.weight"), vec![d, d], true);
                    push(&mut out, format!("{ap}.to_value.bias"), vec![d], false);
                    push(&mut out, format!("{ap}.query_norm.weight"), vec![hd], false);
                    push(&mut out, format!("{ap}.key_norm.weight"), vec![hd], false);
                    push(&mut out, format!("{ap}.out_layer.weight"), vec![d, d], true);
                    push(&mut out, format!("{ap}.out_layer.bias"), vec![d], false);
                }
                push(&mut out, format!("{sp}.feed_forward.net.0.proj.weight"), vec![ff, d], true);
                push(&mut out, format!("{sp}.feed_forward.net.2.weight"), vec![d, ff], true);
            }

            // Cross-modal va_cross_attention (Q=dv, KV=da -> dv)
            let va = format!("{p}.va_cross_attention");
            push(&mut out, format!("{va}.to_query.weight"), vec![dv, dv], true);
            push(&mut out, format!("{va}.to_query.bias"), vec![dv], false);
            push(&mut out, format!("{va}.to_key.weight"), vec![dv, da], true);
            push(&mut out, format!("{va}.to_key.bias"), vec![dv], false);
            push(&mut out, format!("{va}.to_value.weight"), vec![dv, da], true);
            push(&mut out, format!("{va}.to_value.bias"), vec![dv], false);
            push(&mut out, format!("{va}.query_norm.weight"), vec![hdv], false);
            push(&mut out, format!("{va}.key_norm.weight"), vec![hdv], false);
            push(&mut out, format!("{va}.out_layer.weight"), vec![dv, dv], true);
            push(&mut out, format!("{va}.out_layer.bias"), vec![dv], false);
            push(&mut out, format!("{p}.va_modulation.out_layer.weight"), vec![va_mod_out, tv], false);
            push(&mut out, format!("{p}.va_modulation.out_layer.bias"), vec![va_mod_out], false);

            // Cross-modal av_cross_attention (Q=da, KV=dv -> da)
            let av = format!("{p}.av_cross_attention");
            push(&mut out, format!("{av}.to_query.weight"), vec![da, da], true);
            push(&mut out, format!("{av}.to_query.bias"), vec![da], false);
            push(&mut out, format!("{av}.to_key.weight"), vec![da, dv], true);
            push(&mut out, format!("{av}.to_key.bias"), vec![da], false);
            push(&mut out, format!("{av}.to_value.weight"), vec![da, dv], true);
            push(&mut out, format!("{av}.to_value.bias"), vec![da], false);
            push(&mut out, format!("{av}.query_norm.weight"), vec![hda], false);
            push(&mut out, format!("{av}.key_norm.weight"), vec![hda], false);
            push(&mut out, format!("{av}.out_layer.weight"), vec![da, da], true);
            push(&mut out, format!("{av}.out_layer.bias"), vec![da], false);
            push(&mut out, format!("{p}.av_modulation.out_layer.weight"), vec![av_mod_out, ta], false);
            push(&mut out, format!("{p}.av_modulation.out_layer.bias"), vec![av_mod_out], false);
        }

        out
    }
}

/// Snap pixel frame count up to `4 * k + 1` (minimum `5`, e.g. `121` for 5s @ 24 fps).
#[inline]
pub fn snap_video_frames(frames: u32) -> u32 {
    let clamped = frames.max(5);
    let rem = (clamped - 1) % KANDINSKY6_VAE_TEMPORAL_STRIDE;
    if rem == 0 {
        clamped
    } else {
        clamped + (KANDINSKY6_VAE_TEMPORAL_STRIDE - rem)
    }
}

/// Convert pixel frames (`4 * k + 1`) to video latent frames (`k + 1`, e.g. `121 -> 31`).
#[inline]
pub fn video_latent_frames(pixel_frames: u32) -> usize {
    let snapped = snap_video_frames(pixel_frames);
    ((snapped - 1) / KANDINSKY6_VAE_TEMPORAL_STRIDE + 1) as usize
}

/// Compute exact Kandinsky 6.0 audio latent frame count from video latent frames and FPS:
/// `ceil(((T_lat - 1) * 4 + 1) / fps * (44100 / 1024))` (`31 @ 24 fps -> 218`).
#[inline]
pub fn audio_latent_frames(latent_frames: usize, fps: f64) -> usize {
    let pixel_frames = (latent_frames.saturating_sub(1)) * (KANDINSKY6_VAE_TEMPORAL_STRIDE as usize) + 1;
    let duration_s = (pixel_frames as f64) / fps.max(1.0);
    let rate = (KANDINSKY6_AUDIO_SAMPLE_RATE as f64) / (KANDINSKY6_AUDIO_DOWNSAMPLE_FACTOR as f64);
    (duration_s * rate).ceil().max(1.0) as usize
}

/// Structural heuristic identifying a Kandinsky 6.0 `Kandinsky6Transformer3DModel` component.
pub fn looks_like_kandinsky6_component(component: &Component) -> bool {
    if matches!(
        component.class.name.as_str(),
        "Kandinsky6Transformer3DModel" | "DiffusionTransformer3D" | "PiFlowDiffusionTransformer3D"
    ) {
        return true;
    }
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
    has("visual_embeddings.in_layer.weight")
        && has("audio_embeddings.in_layer.weight")
        && has("visual_transformer_blocks.0.va_cross_attention.to_query.weight")
        && has("visual_transformer_blocks.0.av_cross_attention.to_query.weight")
}

/// High-level model descriptor implementing [`DitArchitecture`] for `cozy-runtime` dispatch.
#[derive(Debug, Clone)]
pub struct Kandinsky6Model {
    pub config: Kandinsky6Config,
}

impl Kandinsky6Model {
    pub fn new(config: Kandinsky6Config) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        let config = Kandinsky6Config::from_component(component)?;
        Self::new(config)
    }
}

impl DitArchitecture for Kandinsky6Model {
    fn family(&self) -> &'static str {
        "kandinsky-6"
    }

    fn variant_name(&self) -> String {
        self.config.variant.as_str().to_owned()
    }

    fn component_name(&self) -> &'static str {
        KANDINSKY6_TRANSFORMER_COMPONENT
    }

    fn class_names(&self) -> &'static [&'static str] {
        &[
            "Kandinsky6Transformer3DModel",
            "Kandinsky6TI2VAPipeline",
            "DiffusionTransformer3D",
            "PiFlowDiffusionTransformer3D",
        ]
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.config.expected_tensors()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        let all = self.expected_tensors();
        let mut pinned_keys = Vec::new();
        let mut block_keys: Vec<Vec<String>> = vec![Vec::new(); self.config.num_visual_blocks];

        for t in all {
            if let Some(rest) = t.key.strip_prefix("visual_transformer_blocks.")
                && let Some((idx_str, _)) = rest.split_once('.')
                && let Ok(idx) = idx_str.parse::<usize>()
                && idx < block_keys.len()
            {
                block_keys[idx].push(t.key);
                continue;
            }
            pinned_keys.push(t.key);
        }

        let mut groups = Vec::with_capacity(1 + self.config.num_visual_blocks);
        groups.push(BlockGroupSpec {
            name: "pinned_shared".into(),
            kind: BlockGroupKind::PinnedShared,
            tensor_keys: pinned_keys,
        });
        for (i, keys) in block_keys.into_iter().enumerate() {
            groups.push(BlockGroupSpec {
                name: format!("visual_transformer_blocks.{i}"),
                kind: BlockGroupKind::StreamedBlock,
                tensor_keys: keys,
            });
        }
        groups
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        let lat_frames = video_latent_frames(geom.frames.max(5)) as u64;
        let hp = ((geom.height.max(KANDINSKY6_SPATIAL_STRIDE)) / KANDINSKY6_SPATIAL_STRIDE) as u64;
        let wp = ((geom.width.max(KANDINSKY6_SPATIAL_STRIDE)) / KANDINSKY6_SPATIAL_STRIDE) as u64;
        let vis_tokens = lat_frames * hp * wp * (geom.batch.max(1) as u64);
        let aud_tokens = (audio_latent_frames(lat_frames as usize, KANDINSKY6_FPS) as u64)
            * (geom.batch.max(1) as u64);
        let d_v = self.config.model_dim as u64;
        let d_a = self.config.model_dim_a as u64;
        // ~10x working buffers in BF16 (2 bytes) for Q/K/V/MLP/residual + audio stream.
        (vis_tokens * d_v * 20 + aud_tokens * d_a * 20).max(64 * 1024 * 1024)
    }

    fn default_schedule(&self, _geom: &DenoiseGeometry, steps: usize, turbo: bool) -> Vec<f64> {
        let effective_steps = if steps == 0 {
            if turbo || self.config.is_piflow() {
                KANDINSKY6_DISTILL_DEFAULT_STEPS
            } else {
                KANDINSKY6_BASE_DEFAULT_STEPS
            }
        } else {
            steps
        };
        if self.config.is_piflow() {
            crate::scheduler::PiflowScheduler::default_kandinsky6()
                .sigmas(effective_steps)
        } else {
            crate::scheduler::FlowMatchEulerScheduler::default_kandinsky6()
                .sigmas(effective_steps)
        }
    }

    fn block_graph_spec(
        &self,
        block_index: usize,
        geom: &DenoiseGeometry,
        lane: QuantLane,
    ) -> BlockGraphSpec {
        let lat_frames = video_latent_frames(geom.frames.max(5));
        let hp = (geom.height.max(KANDINSKY6_SPATIAL_STRIDE) / KANDINSKY6_SPATIAL_STRIDE) as usize;
        let wp = (geom.width.max(KANDINSKY6_SPATIAL_STRIDE) / KANDINSKY6_SPATIAL_STRIDE) as usize;
        let vis_tokens = lat_frames * hp * wp;
        let aud_tokens = audio_latent_frames(lat_frames, KANDINSKY6_FPS);
        let dv = self.config.model_dim;
        let da = self.config.model_dim_a;
        let ffv = self.config.ff_dim;
        let ffa = self.config.ff_dim_a;
        let p = format!("visual_transformer_blocks.{block_index}");

        let lin = |label: &str, suf: &str, inf: usize, outf: usize| BlockKernelOp::Linear {
            label: label.into(),
            weight_key: format!("{p}.{suf}"),
            in_features: inf,
            out_features: outf,
            lane,
        };

        let ops = vec![
            lin("video_sa.q", "video_dec_block.self_attention.to_query.weight", dv, dv),
            lin("video_sa.k", "video_dec_block.self_attention.to_key.weight", dv, dv),
            lin("video_sa.v", "video_dec_block.self_attention.to_value.weight", dv, dv),
            BlockKernelOp::Attention {
                label: "video_sa".into(),
                seq_len: vis_tokens,
                heads: self.config.num_heads(),
                head_dim: self.config.head_dim(),
            },
            lin("video_sa.out", "video_dec_block.self_attention.out_layer.weight", dv, dv),
            lin("audio_sa.q", "audio_dec_block.self_attention.to_query.weight", da, da),
            lin("audio_sa.k", "audio_dec_block.self_attention.to_key.weight", da, da),
            lin("audio_sa.v", "audio_dec_block.self_attention.to_value.weight", da, da),
            BlockKernelOp::Attention {
                label: "audio_sa".into(),
                seq_len: aud_tokens,
                heads: self.config.num_heads_a(),
                head_dim: self.config.head_dim_a(),
            },
            lin("audio_sa.out", "audio_dec_block.self_attention.out_layer.weight", da, da),
            lin("va_ca.q", "va_cross_attention.to_query.weight", dv, dv),
            lin("va_ca.k", "va_cross_attention.to_key.weight", da, dv),
            lin("va_ca.v", "va_cross_attention.to_value.weight", da, dv),
            BlockKernelOp::Attention {
                label: "va_ca".into(),
                seq_len: vis_tokens,
                heads: self.config.num_heads(),
                head_dim: self.config.head_dim(),
            },
            lin("va_ca.out", "va_cross_attention.out_layer.weight", dv, dv),
            lin("av_ca.q", "av_cross_attention.to_query.weight", da, da),
            lin("av_ca.k", "av_cross_attention.to_key.weight", dv, da),
            lin("av_ca.v", "av_cross_attention.to_value.weight", dv, da),
            BlockKernelOp::Attention {
                label: "av_ca".into(),
                seq_len: aud_tokens,
                heads: self.config.num_heads_a(),
                head_dim: self.config.head_dim_a(),
            },
            lin("av_ca.out", "av_cross_attention.out_layer.weight", da, da),
            lin("video_ff.up", "video_dec_block.feed_forward.net.0.proj.weight", dv, ffv),
            lin("video_ff.down", "video_dec_block.feed_forward.net.2.weight", ffv, dv),
            lin("audio_ff.up", "audio_dec_block.feed_forward.net.0.proj.weight", da, ffa),
            lin("audio_ff.down", "audio_dec_block.feed_forward.net.2.weight", ffa, da),
        ];

        let block_prefix = format!("{p}.");
        let region_bytes: u64 = self
            .expected_tensors()
            .into_iter()
            .filter(|t| t.key.starts_with(&block_prefix))
            .map(|t| {
                let elems: u64 = t.shape.iter().map(|&d| d as u64).product();
                if t.quantizable {
                    match lane {
                        QuantLane::Bf16 | QuantLane::Fp16 => elems.saturating_mul(2),
                        QuantLane::Fp8Rowwise
                        | QuantLane::Fp8Tensorwise
                        | QuantLane::Int8ConvRot => elems,
                        QuantLane::Nvfp4 | QuantLane::SvdqNvfp4 | QuantLane::W4A8ConvRot => {
                            elems.div_ceil(2)
                        }
                        _ => elems.saturating_mul(2),
                    }
                } else {
                    elems.saturating_mul(2)
                }
            })
            .sum::<u64>()
            .max(256);
        BlockGraphSpec {
            block_index,
            name: p,
            region_bytes,
            estimated_ms: 0.0,
            ops,
        }
    }
}
