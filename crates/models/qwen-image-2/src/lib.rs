//! Qwen-Image 2.1 (`QwenImage21Transformer2DModel`) 4 MP DiT built cleanly on `strassen` v1.
//!
//! Architecture (`Qwen-Image 2.1`, bijective with `crates/tensorfs/families/qwen-image-2.json`):
//! - 32 uniform MMDiT blocks (`transformer_blocks.0..31`, 9 tensors each = 288) + 9 pinned
//!   non-block tensors = **297** tensors total, declared once via [`WeightLoader`].
//! - Hidden dim `4096` (`32 × 128`), SwiGLU MLP `12288`, `GateMode::Tanh` residuals, zero biases.
//! - Interleaved 3-axis M-RoPE `(frame, height, width)` with `axes_dims_rope = [16, 56, 56]`.
//! - Step-0 prefix KV-cache extraction + Steps `1..N-1` `KvCacheOp::StaticPrefix` with `StepGraph`.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod keep;
pub mod pdd;
pub mod runner;
pub mod vae;

pub use keep::{
    KEEP_ALIGNED_GAIN, KEEP_BLUR_SIGMA, KEEP_CHANGED_DELTA_E, KEEP_GLOBAL_FRACTION,
    KEEP_GLOBAL_SHIFT, KEEP_GROW_FRACTION, KEEP_MAX_UPSCALE, KEEP_MEASURE_SIDE, KEEP_MIN_STILL,
    KEEP_RATIO_TOLERANCE, KEEP_STILL_DELTA_E, KEEP_TRANSPARENT_THRESHOLD, KeepUnchangedConfig,
    Kept, SourceImage, is_transparent, keep_unchanged, keep_unchanged_and_postprocess,
    keep_unchanged_with_config,
};
pub use pdd::{
    BoundPddOutputHeads, FunAccPddOverlay, PddOutputHeads, PeftLoraConfig, QWEN2_FUN_ACC_DEFAULT_REF,
    QWEN2_FUN_ACC_LORA_RANK, QWEN2_FUN_ACC_SITE_COUNT, QWEN2_PDD_HEADS_KEY,
    QWEN2_PDD_PROJ_OUT_SHAPE, QWEN2_RESTORE_LORA_DEFAULT_REF, Qwen2AdapterStack, Qwen2LoraSiteSpec,
    RestoreLoraOverlay, build_synthetic_qwen2_lora, pdd_euler_step_f32_in_place,
    qwen2_lora_site_map, qwen2_lora_sites,
};
pub use vae::{
    DecodedImage, PixelFormat, QWEN_IMAGE_RGB_EXPECTED_VAE_TENSORS, QWEN_IMAGE_RGB_LATENTS_MEAN,
    QWEN_IMAGE_RGB_LATENTS_STD, QWEN2_VAE_ALPHA_NOISE_BAND, QWEN2_VAE_DEFAULT_STRIP_BUDGET_BYTES,
    QWEN2_VAE_RMS_NORM_EPS, QWEN2_VAE_TRANSPARENT_FRACTION_THRESHOLD, QwenImage21Vae,
    QwenImage21VaeConfig, QwenImageVaeVariant, RowStripConfig, avg_down_3d_lone_frame,
    denormalize_latents_nchw, dup_up_3d_lone_frame, normalize_latents_nchw, pack_latents,
    postprocess_decoded_nchw_f32, postprocess_decoded_tensor, preprocess_rgba8_to_nchw_f32,
    unpack_latents, validate_vae_dtype,
};

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};
use strassen::graph::{
    BlockGraphSpec, ResidencyMode, ScheduleVerification, StreamingPlanSummary, VmmBudget,
    build_block_stream_schedule, verify_multi_step_schedule,
};
use strassen::kernels::{BlockKernelOp, QuantLane};
use strassen::models::{BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor, ModelFamily};
use strassen::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits, quantize_bf16};
use strassen::v1::weights::{WeightLoader, WeightManifest};
use tensorfs::format::Component;

pub const QWEN2_VAE_SCALE_FACTOR: u32 = 16;
pub const QWEN2_SIZE_MULTIPLE: u32 = 32;
pub const QWEN2_IMG_TOKENS_PER_SLOT: usize = 4;
pub const QWEN2_ROPE_THETA: f64 = 10000.0;
pub const QWEN2_ROPE_AXES_DIMS: [usize; 3] = [16, 56, 56];
pub const QWEN2_ROPE_POS_POSITIONS: usize = 8192;
pub const QWEN2_ROPE_NEG_POSITIONS: usize = 1024;
pub const QWEN2_DEFAULT_STEPS: usize = 40;
pub const QWEN2_NORM_EPS: f32 = 1e-6;
pub const QWEN2_TIMESTEP_TIME_FACTOR: f64 = 1000.0;
pub const QWEN2_TIMESTEP_MAX_PERIOD: f64 = 10000.0;
pub const QWEN2_EXPECTED_TRANSFORMER_TENSORS: usize = 297;
pub const QWEN2_EXPECTED_VAE_TENSORS: usize = 238;
pub const QWEN2_FUN_ACC_SIGMAS: [f64; 5] = [
    1.0,
    0.916_986_703_872_680_7,
    0.786_157_906_055_450_4,
    0.549_490_988_254_547_1,
    0.0,
];
pub const QWEN2_TARGET_GPU_TIERS_GIB: [f64; 6] = [6.0, 8.0, 24.0, 32.0, 141.0, 180.0];

#[allow(clippy::approx_constant)]
pub const QWEN2_VAE_LATENTS_MEAN: [f32; 64] = [
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722, 1.8873, -1.7177, -0.6510,
    0.2732, 0.7562, -0.6163, -1.0277, 3.8363, 2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391,
    -1.4249, 1.8464, -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955, -0.0342,
    -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376, -1.0914, -1.9435, -0.2784, -1.3680,
    0.4809, -0.4433, 0.3764, 0.5729, -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162,
    1.8505, 0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
];

pub const QWEN2_VAE_LATENTS_STD: [f32; 64] = [
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910, 3.0785, 3.6500, 3.9308, 3.0904,
    2.8778, 3.7675, 3.7320, 5.0756, 3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467, 3.9037, 3.2947, 5.0770, 3.5075,
    3.2700, 3.4767, 2.8063, 5.1125, 3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959, 3.8747, 3.7608, 3.5735, 3.1490,
    3.7662, 3.6746, 3.4563, 3.8161,
];

#[derive(Debug, thiserror::Error)]
pub enum QwenImage2Error {
    #[error("invalid Qwen-Image 2.1 configuration: {0}")]
    Config(String),
    #[error("invalid Qwen-Image 2.1 layout / M-RoPE input: {0}")]
    Layout(String),
    #[error("invalid PDD turbo plan: {0}")]
    Pdd(String),
    #[error("VAE output integrity failure: {0}")]
    OutputIntegrity(String),
    #[error("executor error: {0}")]
    Executor(#[from] strassen::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, QwenImage2Error>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum QwenImage2Variant {
    Base21,
    Custom,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QwenImage2Config {
    pub variant: QwenImage2Variant,
    pub patch_size: u64,
    pub in_channels: u64,
    pub out_channels: u64,
    pub num_layers: usize,
    pub num_attention_heads: u64,
    pub attention_head_dim: u64,
    pub context_in_dim: u64,
    pub timestep_embed_dim: u64,
    pub mlp_ratio: u64,
    pub axes_dims_rope: [usize; 3],
    pub eps: f32,
    pub causal_condition: bool,
}

impl QwenImage2Config {
    pub fn base_21() -> Self {
        Self {
            variant: QwenImage2Variant::Base21,
            patch_size: 1,
            in_channels: 64,
            out_channels: 64,
            num_layers: 32,
            num_attention_heads: 32,
            attention_head_dim: 128,
            context_in_dim: 4096,
            timestep_embed_dim: 256,
            mlp_ratio: 3,
            axes_dims_rope: QWEN2_ROPE_AXES_DIMS,
            eps: QWEN2_NORM_EPS,
            causal_condition: true,
        }
    }

    #[inline]
    pub fn hidden_dim(&self) -> u64 {
        self.num_attention_heads * self.attention_head_dim
    }

    #[inline]
    pub fn mlp_hidden_dim(&self) -> u64 {
        self.hidden_dim() * self.mlp_ratio
    }

    #[inline]
    pub fn packed_in_channels(&self) -> u64 {
        self.in_channels * self.patch_size * self.patch_size
    }

    #[inline]
    pub fn packed_out_channels(&self) -> u64 {
        self.out_channels * self.patch_size * self.patch_size
    }

    fn matches_architecture(&self, other: &Self) -> bool {
        self.patch_size == other.patch_size
            && self.in_channels == other.in_channels
            && self.out_channels == other.out_channels
            && self.num_layers == other.num_layers
            && self.num_attention_heads == other.num_attention_heads
            && self.attention_head_dim == other.attention_head_dim
            && self.context_in_dim == other.context_in_dim
            && self.timestep_embed_dim == other.timestep_embed_dim
            && self.mlp_ratio == other.mlp_ratio
            && self.axes_dims_rope == other.axes_dims_rope
            && self.causal_condition == other.causal_condition
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::base_21();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));

        let get_u64 = |k: &str| json.get(k).and_then(serde_json::Value::as_u64);
        let get_bool = |k: &str| json.get(k).and_then(serde_json::Value::as_bool);
        let get_f64 = |k: &str| json.get(k).and_then(serde_json::Value::as_f64);

        let (mut max_blk, mut img_h, mut img_c, mut out_c) = (None, None, None, None);
        let (mut txt_c, mut t_c, mut hd_norm, mut ratio_out) = (None, None, None, None);

        for t in &component.tensors {
            if let Some(rest) = t.key.strip_prefix("transformer_blocks.")
                && let Some((idx_s, _)) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                max_blk = Some(max_blk.map_or(idx, |m: usize| m.max(idx)));
            }
            match t.key.as_str() {
                "img_in.weight" if t.shape.len() == 2 => {
                    img_h = Some(t.shape[0]);
                    img_c = Some(t.shape[1]);
                }
                "proj_out.weight" if t.shape.len() == 2 => out_c = Some(t.shape[0]),
                "txt_in.in_layer.weight" if t.shape.len() == 2 => txt_c = Some(t.shape[1]),
                "time_text_embed.timestep_embedder.linear_1.weight" if t.shape.len() == 2 => {
                    t_c = Some(t.shape[1]);
                }
                "transformer_blocks.0.attn.norm_q.weight" if t.shape.len() == 1 => {
                    hd_norm = Some(t.shape[0]);
                }
                "transformer_blocks.0.img_mlp.out.weight"
                    if t.shape.len() == 2
                        && t.shape[0] > 0
                        && t.shape[1].is_multiple_of(t.shape[0]) =>
                {
                    ratio_out = Some(t.shape[1] / t.shape[0]);
                }
                _ => {}
            }
        }

        if let Some(v) = get_u64("patch_size") {
            cfg.patch_size = v;
        }
        let p2 = cfg.patch_size.saturating_mul(cfg.patch_size).max(1);
        if let Some(v) = get_u64("in_channels") {
            cfg.in_channels = v;
        } else if let Some(ch) = img_c {
            cfg.in_channels = ch / p2;
        }
        if let Some(v) = get_u64("out_channels") {
            cfg.out_channels = v;
        } else if let Some(ch) = out_c {
            cfg.out_channels = ch / p2;
        } else {
            cfg.out_channels = cfg.in_channels;
        }
        if let Some(v) = get_u64("context_in_dim").or(txt_c) {
            cfg.context_in_dim = v;
        }
        if let Some(v) = t_c {
            cfg.timestep_embed_dim = v;
        }
        if let Some(v) = get_u64("attention_head_dim").or(hd_norm) {
            cfg.attention_head_dim = v;
        }
        if let Some(v) = get_u64("num_attention_heads") {
            cfg.num_attention_heads = v;
        } else if let Some(hidden) = img_h {
            if cfg.attention_head_dim == 0 || !hidden.is_multiple_of(cfg.attention_head_dim) {
                return Err(QwenImage2Error::Config(format!(
                    "img_in hidden_dim ({hidden}) is not divisible by attention_head_dim ({})",
                    cfg.attention_head_dim
                )));
            }
            cfg.num_attention_heads = hidden / cfg.attention_head_dim;
        }
        if let Some(v) = get_u64("num_layers") {
            cfg.num_layers = v as usize;
        } else if let Some(m) = max_blk {
            cfg.num_layers = m + 1;
        }
        if let Some(v) = get_u64("mlp_ratio").or(ratio_out) {
            cfg.mlp_ratio = v;
        }
        if let Some(axes) = json.get("axes_dims_rope").and_then(serde_json::Value::as_array)
            && axes.len() == 3
            && let (Some(a0), Some(a1), Some(a2)) =
                (axes[0].as_u64(), axes[1].as_u64(), axes[2].as_u64())
        {
            cfg.axes_dims_rope = [a0 as usize, a1 as usize, a2 as usize];
        }
        if let Some(eps) = get_f64("eps") {
            cfg.eps = eps as f32;
        }
        if let Some(cc) = get_bool("causal_condition") {
            cfg.causal_condition = cc;
        }
        if cfg.num_layers == 0 || cfg.hidden_dim() == 0 || cfg.attention_head_dim == 0 {
            return Err(QwenImage2Error::Config(
                "invalid QwenImage21Transformer2DModel dimensions in checkpoint".into(),
            ));
        }
        let rope_sum: usize = cfg.axes_dims_rope.iter().sum();
        if rope_sum as u64 != cfg.attention_head_dim && json.get("axes_dims_rope").is_none() {
            let hd = cfg.attention_head_dim as usize;
            if hd.is_multiple_of(2) {
                let f = ((hd / 8) & !1).max(2);
                let rem = hd.saturating_sub(f);
                let h = (rem / 2) & !1;
                cfg.axes_dims_rope = [f, h, rem.saturating_sub(h)];
            }
        }
        cfg.variant = if cfg.matches_architecture(&Self::base_21()) {
            QwenImage2Variant::Base21
        } else {
            QwenImage2Variant::Custom
        };
        Ok(cfg)
    }
}

pub fn looks_like_qwen_image_2_component(component: &Component) -> bool {
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
    has("img_in.weight")
        && has("modulation.1.weight")
        && has("txt_in.text_norm.weight")
        && has("transformer_blocks.0.img_mlp.gate_layer.weight")
}

pub fn qwen2_tensor_lane(checkpoint_lane: QuantLane, key: &str) -> QuantLane {
    let is_block_linear = key.starts_with("transformer_blocks.")
        && (key.ends_with(".attn.to_q.weight")
            || key.ends_with(".attn.to_k.weight")
            || key.ends_with(".attn.to_v.weight")
            || key.ends_with(".attn.to_out.0.weight")
            || key.ends_with(".img_mlp.gate_layer.weight")
            || key.ends_with(".img_mlp.proj.weight")
            || key.ends_with(".img_mlp.out.weight"));
    if is_block_linear {
        checkpoint_lane
    } else {
        QuantLane::Bf16
    }
}

/// Qwen-Image 2.1 DiT model topology (single source of truth via [`WeightLoader::manifest`]).
#[derive(Debug, Clone)]
pub struct QwenImage2Model {
    pub config: QwenImage2Config,
}

impl QwenImage2Model {
    pub fn new(config: QwenImage2Config) -> Self {
        Self { config }
    }

    pub fn base_21() -> Self {
        Self::new(QwenImage2Config::base_21())
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        Ok(Self::new(QwenImage2Config::from_component(component)?))
    }

    /// Single-source-of-truth weight manifest derived directly from `QwenImage2Weights::load`.
    pub fn manifest(&self) -> WeightManifest {
        let loader = WeightLoader::manifest();
        runner::QwenImage2Weights::load(&self.config, &loader)
            .expect("valid QwenImage2Config manifest");
        loader.finish_manifest()
    }

    pub fn estimate_activation_bytes_for_seq(&self, batch: u32, total_seq_tokens: usize) -> u64 {
        let s = total_seq_tokens as u64;
        let b = u64::from(batch.max(1));
        let d = self.config.hidden_dim();
        let ff = self.config.mlp_hidden_dim();
        let tokens = b * s;
        tokens * (2 * d) * 2 + (tokens * (4 * d) * 2).max(tokens * (2 * ff) * 2) + 48 * 1024 * 1024
    }

    pub fn estimated_block_bytes(&self, lane: QuantLane) -> u64 {
        let num: u64 = match lane {
            QuantLane::Bf16 | QuantLane::Fp16 => 200,
            QuantLane::Int8ConvRot | QuantLane::Fp8Rowwise | QuantLane::Fp8Tensorwise => 102,
            QuantLane::W4A8ConvRot | QuantLane::Nvfp4 | QuantLane::SvdqNvfp4 => 56,
        };
        let manifest = self.manifest();
        manifest
            .weights
            .iter()
            .filter(|w| w.group == "transformer_blocks.0")
            .map(|w| {
                let elems = w.shape.numel().unwrap_or(0) as u64;
                let b = if w.quantizable {
                    (elems * num).div_ceil(100)
                } else {
                    elems * 2
                };
                (b + 255) & !255
            })
            .sum()
    }

    pub fn pinned_bf16_bytes(&self) -> u64 {
        self.manifest().pinned_bytes()
    }
}

impl DitArchitecture for QwenImage2Model {
    fn family(&self) -> ModelFamily {
        ModelFamily::QwenImage2
    }

    fn variant_name(&self) -> String {
        match self.config.variant {
            QwenImage2Variant::Base21 => "qwen-image-2.1".into(),
            QwenImage2Variant::Custom => format!(
                "qwen-image-2.1-custom-{}l-h{}",
                self.config.num_layers,
                self.config.hidden_dim()
            ),
        }
    }

    fn component_name(&self) -> &'static str {
        "transformer"
    }

    fn class_names(&self) -> &'static [&'static str] {
        &["QwenImage21Transformer2DModel"]
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.manifest().to_expected_tensors()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.manifest().to_block_group_specs()
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        self.estimate_activation_bytes_for_seq(
            geom.batch,
            geom.total_sequence_tokens(QWEN2_VAE_SCALE_FACTOR),
        )
    }

    fn default_schedule(&self, geom: &DenoiseGeometry, steps: usize, turbo: bool) -> Vec<f64> {
        if turbo {
            QWEN2_FUN_ACC_SIGMAS.to_vec()
        } else {
            build_qwen2_schedule(
                &QwenImage2SchedulerConfig::base_21(),
                steps.max(1),
                geom.latent_tokens(QWEN2_VAE_SCALE_FACTOR),
            )
        }
    }

    fn block_graph_spec(
        &self,
        block_index: usize,
        geom: &DenoiseGeometry,
        lane: QuantLane,
    ) -> BlockGraphSpec {
        let d = self.config.hidden_dim() as usize;
        let ff = self.config.mlp_hidden_dim() as usize;
        let heads = self.config.num_attention_heads as usize;
        let head_dim = self.config.attention_head_dim as usize;
        let seq_len = geom.total_sequence_tokens(QWEN2_VAE_SCALE_FACTOR);
        let p = format!("transformer_blocks.{block_index}");
        let fused = !matches!(lane, QuantLane::Bf16 | QuantLane::Fp16);
        let lin_lane = qwen2_tensor_lane(lane, &format!("{p}.attn.to_q.weight"));
        let lin = |label: &str, suf: &str, inf: usize, outf: usize| BlockKernelOp::Linear {
            label: label.into(),
            weight_key: format!("{p}.{suf}"),
            in_features: inf,
            out_features: outf,
            lane: lin_lane,
        };
        BlockGraphSpec {
            block_index,
            name: p.clone(),
            region_bytes: self.estimated_block_bytes(lane),
            estimated_ms: if seq_len > 8192 { 18.0 } else { 4.5 },
            ops: vec![
                BlockKernelOp::ModulatedNorm {
                    label: "img_norm1_scale".into(),
                    hidden_dim: d,
                    fused_with_quant: fused,
                },
                lin("attn_q", "attn.to_q.weight", d, d),
                lin("attn_k", "attn.to_k.weight", d, d),
                lin("attn_v", "attn.to_v.weight", d, d),
                BlockKernelOp::QkRmsNormRope {
                    label: "qk_rms_mrope".into(),
                    heads,
                    head_dim,
                    interleaved: true,
                },
                BlockKernelOp::Attention {
                    label: "cached_or_block_causal_sdpa".into(),
                    heads,
                    head_dim,
                    seq_len,
                },
                lin("attn_out", "attn.to_out.0.weight", d, d),
                BlockKernelOp::ModulatedNorm {
                    label: "img_norm2_scale".into(),
                    hidden_dim: d,
                    fused_with_quant: fused,
                },
                lin("mlp_gate", "img_mlp.gate_layer.weight", d, ff),
                lin("mlp_proj", "img_mlp.proj.weight", d, ff),
                BlockKernelOp::GatedMlpResidual {
                    label: "img_swiglu_tanh_res".into(),
                    hidden_dim: d,
                    ff_dim: ff,
                },
                lin("mlp_out", "img_mlp.out.weight", ff, d),
            ],
        }
    }
}

// ============================================================================
// Interleaved 3-Axis M-RoPE & Block-Causal Token Metadata
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixSegment {
    pub start: usize,
    pub end: usize,
    pub is_text: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenMetadata {
    pub image_ids: Vec<i32>,
    pub target_token_mask: Vec<bool>,
    pub prefix_len: usize,
    pub prefix_segments: Vec<PrefixSegment>,
}

pub fn expand_image_pad_mask(vlm_img_mask: &[bool]) -> Vec<bool> {
    let mut expanded = Vec::with_capacity(vlm_img_mask.len() * 2);
    for &is_img in vlm_img_mask {
        if is_img {
            expanded.extend([true; QWEN2_IMG_TOKENS_PER_SLOT]);
        } else {
            expanded.push(false);
        }
    }
    expanded
}

pub fn build_token_metadata(
    expanded_image_mask: &[bool],
    img_shapes: &[(u32, u32, u32)],
) -> Result<TokenMetadata> {
    if img_shapes.is_empty() {
        return Err(QwenImage2Error::Layout(
            "img_shapes must contain at least the target image".into(),
        ));
    }
    let image_positions: Vec<usize> = expanded_image_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| b.then_some(i))
        .collect();
    let block_lengths: Vec<usize> = img_shapes
        .iter()
        .map(|&(f, h, w)| (f as usize) * (h as usize) * (w as usize))
        .collect();
    let total_img: usize = block_lengths.iter().sum();
    if total_img != image_positions.len() {
        return Err(QwenImage2Error::Layout(format!(
            "img_shapes accounts for {total_img} image tokens, but expanded_image_mask marks {}",
            image_positions.len()
        )));
    }
    let seq_len = expanded_image_mask.len();
    let mut image_ids = vec![-1_i32; seq_len];
    let mut cursor = 0usize;
    for (block_id, &len) in block_lengths.iter().enumerate() {
        for &tok_idx in &image_positions[cursor..cursor + len] {
            image_ids[tok_idx] = block_id as i32;
        }
        cursor += len;
    }
    let target_len = *block_lengths.last().unwrap_or(&0);
    let mut target_token_mask = vec![false; seq_len];
    for &tok_idx in &image_positions[image_positions.len() - target_len..] {
        target_token_mask[tok_idx] = true;
    }
    let prefix_len = target_token_mask.iter().filter(|&&b| !b).count();
    let mut prefix_segments = Vec::new();
    if prefix_len > 0 {
        let mut start = 0usize;
        for idx in 1..=prefix_len {
            if idx == prefix_len || image_ids[idx] != image_ids[start] {
                prefix_segments.push(PrefixSegment {
                    start,
                    end: idx,
                    is_text: image_ids[start] < 0,
                });
                start = idx;
            }
        }
    }
    Ok(TokenMetadata {
        image_ids,
        target_token_mask,
        prefix_len,
        prefix_segments,
    })
}

pub fn build_qwen2_rope_ids(
    img_shapes: &[(u32, u32, u32)],
    expanded_image_mask: &[bool],
) -> Result<Vec<[i32; 3]>> {
    let total_len = expanded_image_mask.len();
    let mut frame_index = Vec::with_capacity(total_len);
    let mut img_h = Vec::new();
    let mut img_w = Vec::new();
    let (mut cursor, mut position) = (0usize, 0i32);

    for &(_f, h, w) in img_shapes {
        let block_start = expanded_image_mask[cursor..]
            .iter()
            .position(|&b| b)
            .map(|rel| cursor + rel)
            .ok_or_else(|| {
                QwenImage2Error::Layout(format!(
                    "expected image block ({h}x{w}) at or after token {cursor}, none found"
                ))
            })?;
        let text_len = block_start - cursor;
        for k in 0..text_len {
            frame_index.push(position + k as i32);
        }
        position += text_len as i32;
        let block_tokens = (h as usize) * (w as usize);
        if block_start + block_tokens > total_len {
            return Err(QwenImage2Error::Layout(format!(
                "image block ({h}x{w}) overflows expanded_image_mask (len {total_len})"
            )));
        }
        frame_index.resize(frame_index.len() + block_tokens, position);
        position += h.max(w) as i32;
        cursor = block_start + block_tokens;

        let (h_i, w_i) = (h as i32, w as i32);
        for r in -(h_i - h_i / 2)..(h_i / 2) {
            for c in -(w_i - w_i / 2)..(w_i / 2) {
                img_h.push(r);
                img_w.push(c);
            }
        }
    }
    for k in 0..(total_len - cursor) {
        frame_index.push(position + k as i32);
    }
    let img_count = expanded_image_mask.iter().filter(|&&b| b).count();
    if frame_index.len() != total_len || img_count != img_h.len() {
        return Err(QwenImage2Error::Layout(
            "expanded_image_mask and img_shapes length mismatch".into(),
        ));
    }

    let mut coords = Vec::with_capacity(total_len);
    let mut ic = 0usize;
    for (tok, &is_img) in expanded_image_mask.iter().enumerate() {
        let f = frame_index[tok];
        let coord = if is_img {
            let c = [f, img_h[ic], img_w[ic]];
            ic += 1;
            c
        } else {
            [f, f, f]
        };
        for v in coord {
            if v >= QWEN2_ROPE_POS_POSITIONS as i32 || v < -(QWEN2_ROPE_NEG_POSITIONS as i32) {
                return Err(QwenImage2Error::Layout(format!(
                    "token {tok} index {v} out of QwenImage21Rope bounds [-{QWEN2_ROPE_NEG_POSITIONS}, {QWEN2_ROPE_POS_POSITIONS})"
                )));
            }
        }
        coords.push(coord);
    }
    Ok(coords)
}

pub fn build_qwen2_rope_tables(
    coords: &[[i32; 3]],
    axes_dims: [usize; 3],
    theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let half_dim: usize = axes_dims.iter().sum::<usize>() / 2;
    let mut cos_table = Vec::with_capacity(coords.len() * half_dim);
    let mut sin_table = Vec::with_capacity(coords.len() * half_dim);
    let axis_freqs: Vec<Vec<f64>> = axes_dims
        .iter()
        .map(|&dim| {
            (0..dim / 2)
                .map(|j| 1.0 / theta.powf(f64::from((2 * j) as f32 / (dim as f32))))
                .collect()
        })
        .collect();
    for &[f, h, w] in coords {
        for (p, freqs) in [f64::from(f), f64::from(h), f64::from(w)]
            .into_iter()
            .zip(&axis_freqs)
        {
            for &omega in freqs {
                let a = p * omega;
                cos_table.push(a.cos() as f32);
                sin_table.push(a.sin() as f32);
            }
        }
    }
    (cos_table, sin_table)
}

pub fn build_t2i_layout_and_rope(
    txt_tokens: usize,
    rows: u32,
    cols: u32,
    axes_dims: [usize; 3],
) -> Result<(TokenMetadata, Vec<f32>, Vec<f32>)> {
    let img_tokens = (rows as usize) * (cols as usize);
    let mut expanded = vec![false; txt_tokens];
    expanded.resize(txt_tokens + img_tokens, true);
    let shapes = [(1u32, rows, cols)];
    let meta = build_token_metadata(&expanded, &shapes)?;
    let coords = build_qwen2_rope_ids(&shapes, &expanded)?;
    let (cos, sin) = build_qwen2_rope_tables(&coords, axes_dims, QWEN2_ROPE_THETA);
    Ok((meta, cos, sin))
}

/// One contiguous source slice used to assemble the interleaved `[prefix_len, D]` hidden state
/// without host round-trips (`nn::cat` over text and reference-image runs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrefixScatterRun {
    /// Contiguous rows of `txt_in(prompt_embeds)[src_start..src_start + len]`.
    Text { src_start: usize, len: usize },
    /// Contiguous rows of `img_in(reference_latents)[src_start..src_start + len]`.
    ReferenceImage { src_start: usize, len: usize },
}

/// Complete `[prefix; target]` sequence layout derived once per request (mirrors
/// `packages/qwen-image-2/qwen_image_2/_prepared.py::{_Layout, _Joint}`).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen2JointLayout {
    pub expanded_image_mask: Vec<bool>,
    pub token_metadata: TokenMetadata,
    pub prefix_runs: Vec<PrefixScatterRun>,
    pub total_len: usize,
    pub prefix_len: usize,
    pub target_len: usize,
    pub reference_tokens: usize,
    /// Per-token key validity mask over `0..total_len` when `encoder_hidden_states_mask` is
    /// provided (`true` for all image tokens and valid text tokens, `false` for padded text).
    pub key_valid: Option<Vec<bool>>,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
}

/// Derive the interleaved `[prefix; target]` sequence layout, scatter runs, optional padded-prompt
/// `key_valid` mask, and 3-axis M-RoPE tables once per request.
pub fn build_joint_layout(
    prompt_len: usize,
    target_grid: (u32, u32),
    reference_grids: &[(u32, u32)],
    image_pad_mask: Option<&[bool]>,
    encoder_hidden_states_mask: Option<&[bool]>,
    axes_dims: [usize; 3],
) -> Result<Qwen2JointLayout> {
    let target_len = (target_grid.0 as usize) * (target_grid.1 as usize);
    if target_len == 0 || !target_len.is_multiple_of(QWEN2_IMG_TOKENS_PER_SLOT) {
        return Err(QwenImage2Error::Layout(format!(
            "target latent grid {:?} ({target_len} tokens) must be a non-zero multiple of {QWEN2_IMG_TOKENS_PER_SLOT}",
            target_grid
        )));
    }
    let mut reference_tokens = 0usize;
    for &(rh, rw) in reference_grids {
        let rt = (rh as usize) * (rw as usize);
        if rt == 0 || !rt.is_multiple_of(QWEN2_IMG_TOKENS_PER_SLOT) {
            return Err(QwenImage2Error::Layout(format!(
                "reference latent grid ({rh}, {rw}) ({rt} tokens) must be a non-zero multiple of {QWEN2_IMG_TOKENS_PER_SLOT}"
            )));
        }
        reference_tokens = reference_tokens.checked_add(rt).ok_or_else(|| {
            QwenImage2Error::Layout("reference token count overflow".into())
        })?;
    }

    let slots: Vec<bool> = match image_pad_mask {
        Some(mask) => {
            if mask.len() != prompt_len {
                return Err(QwenImage2Error::Layout(format!(
                    "image_pad_mask length ({}) != prompt_embeds length ({prompt_len})",
                    mask.len()
                )));
            }
            let ref_slots = mask.iter().filter(|&&b| b).count();
            if ref_slots * QWEN2_IMG_TOKENS_PER_SLOT != reference_tokens {
                return Err(QwenImage2Error::Layout(format!(
                    "image_pad_mask marks {} reference image tokens ({ref_slots} slots × {QWEN2_IMG_TOKENS_PER_SLOT}), but reference_grids has {reference_tokens} tokens",
                    ref_slots * QWEN2_IMG_TOKENS_PER_SLOT
                )));
            }
            mask.to_vec()
        }
        None => {
            if reference_tokens != 0 {
                return Err(QwenImage2Error::Layout(format!(
                    "reference_grids has {reference_tokens} tokens but image_pad_mask was omitted"
                )));
            }
            vec![false; prompt_len]
        }
    };

    if let Some(txt_mask) = encoder_hidden_states_mask
        && txt_mask.len() != prompt_len
    {
        return Err(QwenImage2Error::Layout(format!(
            "encoder_hidden_states_mask length ({}) != prompt_embeds length ({prompt_len})",
            txt_mask.len()
        )));
    }

    let mut img_mask = Vec::with_capacity(slots.len() + target_len / QWEN2_IMG_TOKENS_PER_SLOT);
    img_mask.extend_from_slice(&slots);
    img_mask.resize(slots.len() + target_len / QWEN2_IMG_TOKENS_PER_SLOT, true);

    let expanded = expand_image_pad_mask(&img_mask);
    let mut img_shapes: Vec<(u32, u32, u32)> = reference_grids
        .iter()
        .map(|&(h, w)| (1u32, h, w))
        .collect();
    img_shapes.push((1u32, target_grid.0, target_grid.1));

    let token_metadata = build_token_metadata(&expanded, &img_shapes)?;
    let total_len = expanded.len();
    let prefix_len = token_metadata.prefix_len;
    if prefix_len + target_len != total_len
        || token_metadata.target_token_mask[..prefix_len].iter().any(|&b| b)
        || token_metadata.target_token_mask[prefix_len..].iter().any(|&b| !b)
    {
        return Err(QwenImage2Error::Layout(
            "target image tokens must form a contiguous trailing block after prefix".into(),
        ));
    }

    // Build contiguous prefix scatter runs from `slots`.
    let mut prefix_runs = Vec::new();
    let mut i = 0usize;
    let mut ref_cursor = 0usize;
    while i < slots.len() {
        let is_img = slots[i];
        let start = i;
        while i < slots.len() && slots[i] == is_img {
            i += 1;
        }
        let run_slots = i - start;
        if is_img {
            let len = run_slots * QWEN2_IMG_TOKENS_PER_SLOT;
            prefix_runs.push(PrefixScatterRun::ReferenceImage {
                src_start: ref_cursor,
                len,
            });
            ref_cursor += len;
        } else {
            prefix_runs.push(PrefixScatterRun::Text {
                src_start: start,
                len: run_slots,
            });
        }
    }
    debug_assert_eq!(ref_cursor, reference_tokens);

    let key_valid = encoder_hidden_states_mask.map(|text_mask| {
        let mut kv = vec![true; total_len];
        let mut exp_pos = 0usize;
        for (slot_idx, &is_img) in slots.iter().enumerate() {
            if is_img {
                exp_pos += QWEN2_IMG_TOKENS_PER_SLOT;
            } else {
                kv[exp_pos] = text_mask[slot_idx];
                exp_pos += 1;
            }
        }
        kv
    });

    let coords = build_qwen2_rope_ids(&img_shapes, &expanded)?;
    let (rope_cos, rope_sin) = build_qwen2_rope_tables(&coords, axes_dims, QWEN2_ROPE_THETA);

    Ok(Qwen2JointLayout {
        expanded_image_mask: expanded,
        token_metadata,
        prefix_runs,
        total_len,
        prefix_len,
        target_len,
        reference_tokens,
        key_valid,
        rope_cos,
        rope_sin,
    })
}

/// Truncate a flow-matching sigma schedule `[s_0, ..., s_{N-1}, 0.0]` for img2img `strength` in
/// `0.0..=1.0`, returning `(first_step_index, truncated_sigmas)`.
///
/// Matches `packages/qwen-image-2/qwen_image_2/model.py`:
/// - `first = max((sigmas[:-1] > strength).sum() - 1, 0)`
/// - `sigmas[first] = min(sigmas[first], strength)`
pub fn truncate_img2img_schedule(sigmas: &[f64], strength: f64) -> Result<(usize, Vec<f64>)> {
    if sigmas.len() < 2 {
        return Err(QwenImage2Error::Config(format!(
            "sigma schedule must have at least 2 entries, got {}",
            sigmas.len()
        )));
    }
    if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
        return Err(QwenImage2Error::Config(format!(
            "img2img strength must be finite and in [0.0, 1.0], got {strength}"
        )));
    }
    let above = sigmas[..sigmas.len() - 1]
        .iter()
        .filter(|&&s| s > strength)
        .count();
    let first = above.saturating_sub(1);
    let mut out = sigmas[first..].to_vec();
    out[0] = out[0].min(strength);
    Ok((first, out))
}

/// Blend clean VAE `start` latents with initial noise at `sigma` in FP32 and round back to BF16:
/// `((1 - sigma) * start.float() + sigma * noise.float()).to(bf16)`.
pub fn blend_img2img_start_bf16(
    start_bf16: &[u8],
    noise_bf16: &[u8],
    sigma: f64,
) -> Result<Vec<u8>> {
    if start_bf16.len() != noise_bf16.len() || !start_bf16.len().is_multiple_of(2) {
        return Err(QwenImage2Error::Config(format!(
            "img2img start ({} B) and noise ({} B) must have equal even BF16 byte lengths",
            start_bf16.len(),
            noise_bf16.len()
        )));
    }
    let s = sigma as f32;
    let inv = 1.0 - s;
    let mut out = Vec::with_capacity(start_bf16.len());
    for (&sb, &nb) in start_bf16
        .as_chunks::<2>()
        .0
        .iter()
        .zip(noise_bf16.as_chunks::<2>().0.iter())
    {
        let sv = bf16_bits_to_f32(u16::from_le_bytes(sb));
        let nv = bf16_bits_to_f32(u16::from_le_bytes(nb));
        let mixed = inv * sv + s * nv;
        out.extend_from_slice(&f32_to_bf16_bits(mixed).to_le_bytes());
    }
    Ok(out)
}

// ============================================================================
// Shifted Flow-Matching Scheduler & Fun Acc 4-Step PDD Turbo
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeShiftType {
    Exponential,
    Linear,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QwenImage2SchedulerConfig {
    pub num_train_timesteps: f64,
    pub base_image_seq_len: usize,
    pub max_image_seq_len: usize,
    pub base_shift: f64,
    pub max_shift: f64,
    pub use_dynamic_shifting: bool,
    pub shift: f64,
    pub shift_terminal: Option<f64>,
    pub time_shift_type: TimeShiftType,
}

impl QwenImage2SchedulerConfig {
    pub fn base_21() -> Self {
        Self {
            num_train_timesteps: 1000.0,
            base_image_seq_len: 256,
            max_image_seq_len: 8192,
            base_shift: 0.5,
            max_shift: 0.9,
            use_dynamic_shifting: true,
            shift: 1.0,
            shift_terminal: Some(0.02),
            time_shift_type: TimeShiftType::Exponential,
        }
    }

    pub fn fun_acc_turbo() -> Self {
        Self {
            use_dynamic_shifting: false,
            shift: 1.0,
            shift_terminal: None,
            ..Self::base_21()
        }
    }
}

pub fn calculate_shift(
    image_seq_len: usize,
    base_seq_len: usize,
    max_seq_len: usize,
    base_shift: f64,
    max_shift: f64,
) -> f64 {
    let m = (max_shift - base_shift) / ((max_seq_len as f64) - (base_seq_len as f64));
    let b = base_shift - m * (base_seq_len as f64);
    (image_seq_len as f64) * m + b
}

pub fn stretch_shift_to_terminal(sigmas: &mut [f64], shift_terminal: f64) {
    let Some(&last) = sigmas.last() else { return };
    let scale = (1.0 - last) / (1.0 - shift_terminal);
    if scale == 0.0 || !scale.is_finite() {
        return;
    }
    for s in sigmas.iter_mut() {
        *s = 1.0 - ((1.0 - *s) / scale);
    }
}

pub fn build_qwen2_schedule(
    cfg: &QwenImage2SchedulerConfig,
    steps: usize,
    image_seq_len: usize,
) -> Vec<f64> {
    let n = steps.max(1);
    let mut sigmas: Vec<f64> = if n == 1 {
        vec![1.0]
    } else {
        let end = 1.0 / (n as f64);
        (0..n)
            .map(|i| 1.0 + (end - 1.0) * (i as f64) / ((n - 1) as f64))
            .collect()
    };
    if cfg.use_dynamic_shifting {
        let mu = calculate_shift(
            image_seq_len,
            cfg.base_image_seq_len,
            cfg.max_image_seq_len,
            cfg.base_shift,
            cfg.max_shift,
        );
        let factor = match cfg.time_shift_type {
            TimeShiftType::Exponential => mu.exp(),
            TimeShiftType::Linear => mu,
        };
        for s in &mut sigmas {
            *s = if *s <= 0.0 {
                0.0
            } else if *s >= 1.0 {
                1.0
            } else {
                factor / (factor + (1.0 / *s - 1.0))
            };
        }
    } else if (cfg.shift - 1.0).abs() > f64::EPSILON {
        for s in &mut sigmas {
            *s = (cfg.shift * *s) / (1.0 + (cfg.shift - 1.0) * *s);
        }
    }
    if let Some(terminal) = cfg.shift_terminal {
        stretch_shift_to_terminal(&mut sigmas, terminal);
    }
    let mut out: Vec<f64> = sigmas.into_iter().map(|s| f64::from(s as f32)).collect();
    out.push(0.0);
    out
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PddPlan {
    pub steps: usize,
    pub sigmas: Vec<f64>,
    pub heads_shape: [usize; 3],
}

impl PddPlan {
    pub fn fun_acc_default() -> Self {
        Self {
            steps: 4,
            sigmas: QWEN2_FUN_ACC_SIGMAS.to_vec(),
            heads_shape: [4, 64, 4096],
        }
    }
}

pub fn read_pdd_plan(raw_json: &[u8]) -> Result<PddPlan> {
    #[derive(Deserialize)]
    struct RawPdd {
        pdd_num_steps: usize,
        #[serde(default = "default_one")]
        pdd_block_size: usize,
        pdd_sigmas: Vec<f64>,
    }
    fn default_one() -> usize {
        1
    }
    let parsed: RawPdd = serde_json::from_slice(raw_json)?;
    if parsed.pdd_num_steps == 0
        || parsed.pdd_sigmas.len() != parsed.pdd_num_steps + 1
        || parsed.pdd_block_size != 1
    {
        return Err(QwenImage2Error::Pdd(format!(
            "pdd_config.json has {} sigmas for {} steps (block_size={})",
            parsed.pdd_sigmas.len(),
            parsed.pdd_num_steps,
            parsed.pdd_block_size
        )));
    }
    Ok(PddPlan {
        steps: parsed.pdd_num_steps,
        sigmas: parsed.pdd_sigmas,
        heads_shape: [parsed.pdd_num_steps, 64, 4096],
    })
}

#[inline]
pub fn qwen2_model_timestep(sigma: f64) -> f32 {
    let t_bf16 = quantize_bf16((sigma * QWEN2_TIMESTEP_TIME_FACTOR) as f32);
    quantize_bf16(t_bf16 / (QWEN2_TIMESTEP_TIME_FACTOR as f32))
}

pub fn euler_step_qwen2(
    sample: &mut [f32],
    model_output: &[f32],
    sigma: f64,
    sigma_next: f64,
    round_bf16: bool,
) {
    assert_eq!(sample.len(), model_output.len());
    let dt = (sigma_next - sigma) as f32;
    for (x, &v) in sample.iter_mut().zip(model_output.iter()) {
        let next = *x + dt * v;
        *x = if round_bf16 { quantize_bf16(next) } else { next };
    }
}

// ============================================================================
// Prefix KV-Cache Spec, 16x VAE Metadata, and VMM Tier Planning
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefixKvPlacement {
    GpuResident,
    HostOffloaded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixKvCacheSpec {
    pub num_layers: usize,
    pub prefix_len: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub elem_bytes: usize,
    pub per_layer_bytes: u64,
    pub total_bytes: u64,
    pub placement: PrefixKvPlacement,
}

impl PrefixKvCacheSpec {
    pub fn for_config(
        cfg: &QwenImage2Config,
        prefix_len: usize,
        vram_limit_bytes: Option<u64>,
    ) -> Self {
        let elem_bytes = 2usize;
        let per_layer_bytes = 2u64
            * (prefix_len as u64)
            * cfg.num_attention_heads
            * cfg.attention_head_dim
            * (elem_bytes as u64);
        let total_bytes = per_layer_bytes * (cfg.num_layers as u64);
        let placement = match vram_limit_bytes {
            Some(cap) if cap <= 10 * 1024 * 1024 * 1024 => PrefixKvPlacement::HostOffloaded,
            _ if total_bytes > 512 * 1024 * 1024 => PrefixKvPlacement::HostOffloaded,
            _ => PrefixKvPlacement::GpuResident,
        };
        Self {
            num_layers: cfg.num_layers,
            prefix_len,
            num_heads: cfg.num_attention_heads as usize,
            head_dim: cfg.attention_head_dim as usize,
            elem_bytes,
            per_layer_bytes,
            total_bytes,
            placement,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QwenImage2VaeMetadata {
    pub class_name: String,
    pub z_dim: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub base_dim: usize,
    pub decoder_base_dim: usize,
    pub dim_mult: Vec<usize>,
    pub num_res_blocks: usize,
    pub spatial_scale_factor: u32,
    pub temporal_scale_factor: u32,
    pub preferred_cuda_dtype: String,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl Default for QwenImage2VaeMetadata {
    fn default() -> Self {
        Self {
            class_name: "AutoencoderKLQwenImage21".into(),
            z_dim: 64,
            in_channels: 4,
            out_channels: 4,
            base_dim: 96,
            decoder_base_dim: 144,
            dim_mult: vec![1, 2, 4, 8, 8],
            num_res_blocks: 2,
            spatial_scale_factor: QWEN2_VAE_SCALE_FACTOR,
            temporal_scale_factor: 8,
            preferred_cuda_dtype: "bf16".into(),
            latents_mean: QWEN2_VAE_LATENTS_MEAN.to_vec(),
            latents_std: QWEN2_VAE_LATENTS_STD.to_vec(),
        }
    }
}

impl QwenImage2VaeMetadata {
    #[inline]
    pub fn normalize(&self, channel: usize, z: f32) -> f32 {
        (z - self.latents_mean[channel]) / self.latents_std[channel]
    }

    #[inline]
    pub fn denormalize(&self, channel: usize, z: f32) -> f32 {
        z * self.latents_std[channel] + self.latents_mean[channel]
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaeRowStripStage {
    pub name: String,
    pub in_channels: usize,
    pub out_channels: usize,
    pub in_height: u32,
    pub in_width: u32,
    pub out_height: u32,
    pub out_width: u32,
    pub halo_rows: u32,
    pub spatial_scale: u32,
    pub strip_rows: u32,
    pub strip_count: u32,
    pub peak_strip_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaeRowStripPlan {
    pub canvas_width: u32,
    pub canvas_height: u32,
    pub latent_width: u32,
    pub latent_height: u32,
    pub strip_budget_bytes: u64,
    pub stages: Vec<VaeRowStripStage>,
}

impl VaeRowStripPlan {
    pub fn for_canvas(width: u32, height: u32, strip_budget_bytes: u64) -> Result<Self> {
        if width == 0
            || height == 0
            || !width.is_multiple_of(QWEN2_VAE_SCALE_FACTOR)
            || !height.is_multiple_of(QWEN2_VAE_SCALE_FACTOR)
        {
            return Err(QwenImage2Error::Config(format!(
                "VAE canvas ({width}x{height}) must be non-zero multiples of {QWEN2_VAE_SCALE_FACTOR}"
            )));
        }
        let meta = QwenImage2VaeMetadata::default();
        let (lat_h, lat_w) = (height / QWEN2_VAE_SCALE_FACTOR, width / QWEN2_VAE_SCALE_FACTOR);
        let budget = strip_budget_bytes.max(16 * 1024 * 1024);
        let make_stage = |name: String, in_c: usize, out_c: usize, in_h: u32, in_w: u32, halo: u32, scale: u32| {
            let bpr = (in_w as u64) * ((in_c + out_c * (scale as usize) * (scale as usize) * 2) as u64) * 2;
            let strip_rows = ((budget / bpr.max(1)).clamp(4, in_h as u64) as u32).min(in_h).max(1);
            VaeRowStripStage {
                name,
                in_channels: in_c,
                out_channels: out_c,
                in_height: in_h,
                in_width: in_w,
                out_height: in_h * scale,
                out_width: in_w * scale,
                halo_rows: halo,
                spatial_scale: scale,
                strip_rows,
                strip_count: in_h.div_ceil(strip_rows),
                peak_strip_bytes: ((strip_rows + 2 * halo).min(in_h) as u64) * bpr,
            }
        };
        let dec = [8, 8, 4, 2, 1].map(|m| meta.decoder_base_dim * m);
        let mut stages = vec![make_stage("mid_block".into(), dec[0], dec[0], lat_h, lat_w, 2, 1)];
        let (mut ch, mut cw) = (lat_h, lat_w);
        for i in 0..4 {
            stages.push(make_stage(format!("up_blocks.{i}.resnets"), dec[i], dec[i + 1], ch, cw, 2, 1));
            stages.push(make_stage(format!("up_blocks.{i}.upsampler"), dec[i + 1], dec[i + 1], ch, cw, 1, 2));
            ch *= 2;
            cw *= 2;
        }
        stages.push(make_stage("conv_out".into(), meta.decoder_base_dim, meta.out_channels, ch, cw, 1, 1));
        Ok(Self {
            canvas_width: width,
            canvas_height: height,
            latent_width: lat_w,
            latent_height: lat_h,
            strip_budget_bytes: budget,
            stages,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VmmTierPlan {
    pub vram_gib: f64,
    pub lane: QuantLane,
    pub width: u32,
    pub height: u32,
    pub mode: ResidencyMode,
    pub pinned_bytes: u64,
    pub activation_bytes: u64,
    pub max_block_bytes: u64,
    pub budget: VmmBudget,
    pub summary: StreamingPlanSummary,
    pub verification: ScheduleVerification,
}

pub fn plan_vmm_for_vram_gib(
    model: &QwenImage2Model,
    vram_gib: f64,
    geom: &DenoiseGeometry,
    lane: QuantLane,
) -> Result<VmmTierPlan> {
    let cap_bytes = (vram_gib * 1024.0 * 1024.0 * 1024.0) as u64;
    let pinned_bytes = model.pinned_bf16_bytes();
    let activation_bytes = model.estimate_activation_bytes(geom);
    let budget = VmmBudget::new(cap_bytes, pinned_bytes, activation_bytes)?;
    let block_specs: Vec<BlockGraphSpec> = (0..model.config.num_layers)
        .map(|i| model.block_graph_spec(i, geom, lane))
        .collect();
    let max_block_bytes = block_specs.iter().map(|b| b.region_bytes).max().unwrap_or(0);
    let schedule = build_block_stream_schedule(&block_specs, &budget)?;
    let verification = verify_multi_step_schedule(&schedule, &block_specs, &budget, 3)?;
    Ok(VmmTierPlan {
        vram_gib,
        lane,
        width: geom.width,
        height: geom.height,
        mode: schedule.mode,
        pinned_bytes,
        activation_bytes,
        max_block_bytes,
        budget,
        summary: schedule.summary(),
        verification,
    })
}

pub fn plan_vmm_matrix(
    model: &QwenImage2Model,
    geom: &DenoiseGeometry,
    lane: QuantLane,
) -> Result<Vec<VmmTierPlan>> {
    QWEN2_TARGET_GPU_TIERS_GIB
        .iter()
        .map(|&gib| plan_vmm_for_vram_gib(model, gib, geom, lane))
        .collect()
}

// ============================================================================
// Exact Host Reference Helpers (Timesteps, ZeroCenterRMSNorm, GELU, Tanh, Causal SDPA)
// ============================================================================

pub fn timestep_sinusoidal_bf16(values: &[f32], dim: usize) -> Vec<u8> {
    let half = dim / 2;
    let neg_log = -(QWEN2_TIMESTEP_MAX_PERIOD.ln());
    let freqs: Vec<f32> = (0..half)
        .map(|i| ((neg_log * (i as f64) / (half as f64)).exp()) as f32)
        .collect();
    let mut out = Vec::with_capacity(values.len() * dim * 2);
    for &v in values {
        let scaled = (QWEN2_TIMESTEP_TIME_FACTOR as f32) * v;
        for &freq in &freqs {
            out.extend_from_slice(&f32_to_bf16_bits((scaled * freq).cos()).to_le_bytes());
        }
        for &freq in &freqs {
            out.extend_from_slice(&f32_to_bf16_bits((scaled * freq).sin()).to_le_bytes());
        }
        if !dim.is_multiple_of(2) {
            out.extend_from_slice(&0u16.to_le_bytes());
        }
    }
    out
}

pub fn zero_center_rms_norm_bf16(
    x_bf16: &[u8],
    weight_bf16: &[u8],
    rows: usize,
    dim: usize,
    eps: f32,
) -> Vec<u8> {
    assert_eq!(x_bf16.len(), rows * dim * 2);
    assert_eq!(weight_bf16.len(), dim * 2);
    let w1: Vec<f32> = weight_bf16
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16_bits_to_f32(u16::from_le_bytes(c)) + 1.0)
        .collect();
    let mut out = Vec::with_capacity(x_bf16.len());
    let x_chunks = x_bf16.as_chunks::<2>().0;
    for r in 0..rows {
        let row = &x_chunks[r * dim..(r + 1) * dim];
        let sum_sq: f32 = row
            .iter()
            .map(|&c| {
                let v = bf16_bits_to_f32(u16::from_le_bytes(c));
                v * v
            })
            .sum();
        let rrms = 1.0 / (sum_sq / (dim as f32) + eps).sqrt();
        for (c, &b) in row.iter().enumerate() {
            let v = bf16_bits_to_f32(u16::from_le_bytes(b));
            out.extend_from_slice(&f32_to_bf16_bits(v * rrms * w1[c]).to_le_bytes());
        }
    }
    out
}

pub fn gelu_tanh_bf16(buf: &mut [u8]) {
    let k = (2.0_f64 / PI).sqrt() as f32;
    for chunk in buf.as_chunks_mut::<2>().0 {
        let x = bf16_bits_to_f32(u16::from_le_bytes(*chunk));
        let y = 0.5 * x * (1.0 + (k * (x + 0.044_715 * x * x * x)).tanh());
        *chunk = f32_to_bf16_bits(y).to_le_bytes();
    }
}

pub fn tanh_bf16_inplace(buf: &mut [u8]) {
    for chunk in buf.as_chunks_mut::<2>().0 {
        let x = bf16_bits_to_f32(u16::from_le_bytes(*chunk));
        *chunk = f32_to_bf16_bits(x.tanh()).to_le_bytes();
    }
}

pub fn causal_sdpa_segment_bf16(
    q_bf16: &[u8],
    k_bf16: &[u8],
    v_bf16: &[u8],
    start: usize,
    end: usize,
    heads: usize,
    head_dim: usize,
) -> Vec<u8> {
    block_causal_sdpa_segment_bf16(
        q_bf16, k_bf16, v_bf16, start, end, end, heads, head_dim, true, None,
    )
}

/// Exact BF16 segment SDPA (accumulated in F32) supporting:
/// - **Causal text segments** (`is_causal = true`): query `start + q_rel` attends to keys
///   `0..=(start + q_rel)` (masked by `key_valid` when present).
/// - **Bidirectional image / target segments** (`is_causal = false`): every query in
///   `start..end` attends to keys `0..key_end` (masked by `key_valid` when present).
#[allow(clippy::too_many_arguments)]
pub fn block_causal_sdpa_segment_bf16(
    q_bf16: &[u8],
    k_bf16: &[u8],
    v_bf16: &[u8],
    start: usize,
    end: usize,
    key_end: usize,
    heads: usize,
    head_dim: usize,
    is_causal: bool,
    key_valid: Option<&[bool]>,
) -> Vec<u8> {
    let seg_len = end.saturating_sub(start);
    let stride = heads * head_dim;
    let decode = |raw: &[u8], rows: usize| -> Vec<f32> {
        raw[..rows * stride * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_bits_to_f32(u16::from_le_bytes(c)))
            .collect()
    };
    let qf = decode(q_bf16, end);
    let kf = decode(k_bf16, key_end);
    let vf = decode(v_bf16, key_end);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0u8; seg_len * stride * 2];
    let mut scores = vec![f32::NEG_INFINITY; key_end];
    let mut acc = vec![0.0_f32; head_dim];

    for q_rel in 0..seg_len {
        let k_limit = if is_causal {
            (start + q_rel + 1).min(key_end)
        } else {
            key_end
        };
        for h in 0..heads {
            let qr = &qf[(start + q_rel) * stride + h * head_dim..][..head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for (kp, slot) in scores.iter_mut().enumerate().take(k_limit) {
                if let Some(kv) = key_valid
                    && !kv[kp]
                {
                    *slot = f32::NEG_INFINITY;
                    continue;
                }
                let kr = &kf[kp * stride + h * head_dim..][..head_dim];
                let s: f32 = qr.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>() * scale;
                *slot = s;
                max_s = max_s.max(s);
            }
            acc.fill(0.0);
            if max_s.is_finite() {
                let mut denom = 0.0_f32;
                for s in scores.iter_mut().take(k_limit) {
                    if s.is_finite() {
                        *s = (*s - max_s).exp();
                        denom += *s;
                    } else {
                        *s = 0.0;
                    }
                }
                let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                for (kp, &p) in scores.iter().enumerate().take(k_limit) {
                    if p == 0.0 {
                        continue;
                    }
                    let w = p * inv;
                    let vr = &vf[kp * stride + h * head_dim..][..head_dim];
                    for (a, &v) in acc.iter_mut().zip(vr) {
                        *a += w * v;
                    }
                }
            }
            let base = (q_rel * stride + h * head_dim) * 2;
            for (d, &val) in acc.iter().enumerate() {
                out[base + d * 2..base + d * 2 + 2]
                    .copy_from_slice(&f32_to_bf16_bits(val).to_le_bytes());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn qwen2_keys_and_shapes_match_tensorfs_family_100_percent() {
        let family_json: serde_json::Value =
            serde_json::from_str(include_str!("../../../tensorfs/families/qwen-image-2.json"))
                .expect("valid qwen-image-2.json family spec");
        let keys_arr = family_json["components"]["transformer"]["keys"]
            .as_array()
            .expect("transformer keys array");

        let mut canonical: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        for entry in keys_arr {
            let pair = entry.as_array().expect("key/shape pair");
            let name = pair[0].as_str().expect("key string").to_owned();
            let shape: Vec<u64> = pair[1]
                .as_array()
                .expect("shape array")
                .iter()
                .map(|v| v.as_u64().expect("dim u64"))
                .collect();
            canonical.insert(name, shape);
        }

        let model = QwenImage2Model::base_21();
        let expected = model.expected_tensors();
        assert_eq!(expected.len(), QWEN2_EXPECTED_TRANSFORMER_TENSORS);
        assert_eq!(canonical.len(), expected.len());
        let rust_map: BTreeMap<String, Vec<u64>> =
            expected.into_iter().map(|t| (t.key, t.shape)).collect();
        assert_eq!(rust_map, canonical);

        let groups = model.block_groups();
        assert_eq!(groups.len(), 1 + 32);
        let grouped_count: usize = groups.iter().map(|g| g.tensor_keys.len()).sum();
        assert_eq!(grouped_count, QWEN2_EXPECTED_TRANSFORMER_TENSORS);
    }

    #[test]
    fn vae_metadata_matches_tensorfs_family_spec() {
        let family_json: serde_json::Value =
            serde_json::from_str(include_str!("../../../tensorfs/families/qwen-image-2.json"))
                .expect("valid qwen-image-2.json");
        let vae = &family_json["components"]["vae"];
        assert_eq!(vae["class"].as_str(), Some("AutoencoderKLQwenImage21"));
        let keys = vae["keys"].as_array().expect("vae keys");
        assert_eq!(keys.len(), QWEN2_EXPECTED_VAE_TENSORS);

        let meta = QwenImage2VaeMetadata::default();
        assert_eq!(meta.z_dim, 64);
        assert_eq!(meta.latents_mean.len(), 64);
        assert_eq!(meta.latents_std.len(), 64);
        assert_eq!(meta.preferred_cuda_dtype, "bf16");

        let map: BTreeMap<&str, Vec<u64>> = keys
            .iter()
            .map(|entry| {
                let p = entry.as_array().unwrap();
                (
                    p[0].as_str().unwrap(),
                    p[1].as_array().unwrap().iter().map(|d| d.as_u64().unwrap()).collect(),
                )
            })
            .collect();
        assert_eq!(map["decoder.conv_in.weight"], vec![1152, 64, 3, 3]);
        assert_eq!(map["decoder.conv_out.weight"], vec![4, 144, 3, 3]);
        assert_eq!(map["post_quant_conv.weight"], vec![64, 64, 1, 1]);
        assert_eq!(map["quant_conv.weight"], vec![128, 128, 1, 1]);

        for c in 0..64 {
            let orig = 1.25_f32 - (c as f32) * 0.03;
            assert!((meta.denormalize(c, meta.normalize(c, orig)) - orig).abs() < 1e-4);
        }

        let plan_4mp = VaeRowStripPlan::for_canvas(2048, 2048, 256 * 1024 * 1024).unwrap();
        assert_eq!(plan_4mp.latent_width, 128);
        assert_eq!(plan_4mp.latent_height, 128);
        assert_eq!(plan_4mp.stages.len(), 10);
        assert_eq!(plan_4mp.stages.last().unwrap().out_width, 2048);
        assert_eq!(plan_4mp.stages.last().unwrap().out_height, 2048);
    }

    #[test]
    fn quantize_policy_matches_packages_qwen_image_2_rules() {
        for lane in [
            QuantLane::Bf16,
            QuantLane::Int8ConvRot,
            QuantLane::W4A8ConvRot,
            QuantLane::Nvfp4,
            QuantLane::SvdqNvfp4,
        ] {
            for pinned in [
                "img_in.weight",
                "txt_in.in_layer.weight",
                "txt_in.out_layer.weight",
                "txt_in.text_norm.weight",
                "modulation.1.weight",
                "time_text_embed.timestep_embedder.linear_1.weight",
                "time_text_embed.timestep_embedder.linear_2.weight",
                "norm_out.linear.weight",
                "proj_out.weight",
                "transformer_blocks.0.attn.norm_q.weight",
                "transformer_blocks.31.attn.norm_k.weight",
            ] {
                assert_eq!(qwen2_tensor_lane(lane, pinned), QuantLane::Bf16);
            }
            for suffix in [
                "attn.to_q.weight",
                "attn.to_k.weight",
                "attn.to_v.weight",
                "attn.to_out.0.weight",
                "img_mlp.gate_layer.weight",
                "img_mlp.proj.weight",
                "img_mlp.out.weight",
            ] {
                assert_eq!(qwen2_tensor_lane(lane, &format!("transformer_blocks.17.{suffix}")), lane);
            }
        }
    }

    #[test]
    fn from_component_infers_base_and_custom_order_independently() {
        use tensorfs::format::{Body, ClassRef, Config, Dtype, Location, Tensor};

        let build_comp = |cfg: &QwenImage2Config, reverse: bool| -> Component {
            let model = QwenImage2Model::new(cfg.clone());
            let mut tensors: Vec<Tensor> = model
                .expected_tensors()
                .into_iter()
                .map(|exp| Tensor {
                    key: exp.key,
                    dtype: Dtype::BF16,
                    shape: exp.shape,
                    body: Body::Data(Location { chunk: 0, offset: 0, length: 0 }),
                })
                .collect();
            if reverse {
                tensors.reverse();
            }
            Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.41.0", "QwenImage21Transformer2DModel"),
                config: Config::new(),
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            }
        };

        let tiny = QwenImage2Config {
            variant: QwenImage2Variant::Custom,
            patch_size: 1,
            in_channels: 64,
            out_channels: 64,
            num_layers: 2,
            num_attention_heads: 4,
            attention_head_dim: 32,
            context_in_dim: 128,
            timestep_embed_dim: 256,
            mlp_ratio: 3,
            axes_dims_rope: [4, 14, 14],
            eps: 1e-6,
            causal_condition: true,
        };

        for expected in [QwenImage2Config::base_21(), tiny] {
            for reversed in [false, true] {
                let comp = build_comp(&expected, reversed);
                assert!(looks_like_qwen_image_2_component(&comp));
                let inferred = QwenImage2Config::from_component(&comp).unwrap();
                assert_eq!(inferred.num_layers, expected.num_layers);
                assert_eq!(inferred.num_attention_heads, expected.num_attention_heads);
                assert_eq!(inferred.attention_head_dim, expected.attention_head_dim);
                assert_eq!(inferred.context_in_dim, expected.context_in_dim);
                assert_eq!(inferred.in_channels, expected.in_channels);
                assert_eq!(inferred.out_channels, expected.out_channels);
                assert_eq!(inferred.variant, expected.variant);
            }
        }
    }

    #[test]
    fn interleaved_mrope_ids_and_tables_match_diffusers_qwenimage21() {
        let expanded = expand_image_pad_mask(&[false, false, true, false, true, true]);
        assert_eq!(expanded.len(), 2 + 4 + 1 + 8);
        let shapes = [(1, 2, 2), (1, 2, 4)];
        let meta = build_token_metadata(&expanded, &shapes).unwrap();
        assert_eq!(meta.prefix_len, 7);
        assert_eq!(
            meta.prefix_segments,
            vec![
                PrefixSegment { start: 0, end: 2, is_text: true },
                PrefixSegment { start: 2, end: 6, is_text: false },
                PrefixSegment { start: 6, end: 7, is_text: true },
            ]
        );
        assert_eq!(meta.image_ids, vec![-1, -1, 0, 0, 0, 0, -1, 1, 1, 1, 1, 1, 1, 1, 1]);

        let ids = build_qwen2_rope_ids(&shapes, &expanded).unwrap();
        assert_eq!(ids[0], [0, 0, 0]);
        assert_eq!(ids[1], [1, 1, 1]);
        assert_eq!(ids[2], [2, -1, -1]);
        assert_eq!(ids[3], [2, -1, 0]);
        assert_eq!(ids[4], [2, 0, -1]);
        assert_eq!(ids[5], [2, 0, 0]);
        assert_eq!(ids[6], [4, 4, 4]);
        assert_eq!(ids[7], [5, -1, -2]);
        assert_eq!(ids[10], [5, -1, 1]);
        assert_eq!(ids[14], [5, 0, 1]);

        let (cos, sin) = build_qwen2_rope_tables(&ids, QWEN2_ROPE_AXES_DIMS, QWEN2_ROPE_THETA);
        assert_eq!(cos.len(), ids.len() * 64);
        assert_eq!(sin.len(), ids.len() * 64);
        for (&c, &s) in cos.iter().zip(sin.iter()) {
            assert!((c * c + s * s - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn scheduler_40_step_turbo_pdd_and_euler_match_reference() {
        let cfg = QwenImage2SchedulerConfig::base_21();
        let s_1mp = build_qwen2_schedule(&cfg, 40, 4096);
        let s_4mp = build_qwen2_schedule(&cfg, 40, 16384);
        assert_eq!(s_1mp.len(), 41);
        assert_eq!(s_4mp.len(), 41);
        assert_eq!(s_1mp[0], 1.0);
        assert_eq!(*s_1mp.last().unwrap(), 0.0);
        assert!((s_1mp[39] - 0.02).abs() < 1e-6);
        assert!((s_4mp[39] - 0.02).abs() < 1e-6);
        assert!(s_4mp[20] > s_1mp[20]);
        for w in s_4mp.windows(2) {
            assert!(w[0] > w[1] && w[1].is_finite());
        }

        let pdd_json = br#"{"pdd_num_steps":4,"pdd_block_size":1,"pdd_sigmas":[1.0,0.9169867038726807,0.7861579060554504,0.5494909882545471,0.0]}"#;
        let plan = read_pdd_plan(pdd_json).unwrap();
        assert_eq!(plan.steps, 4);
        assert_eq!(plan.sigmas, QWEN2_FUN_ACC_SIGMAS);

        let x0 = [0.5_f32, -1.25, 0.75, 2.0];
        let x1 = [-0.5_f32, 0.25, -0.75, 0.0];
        let v: Vec<f32> = x1.iter().zip(x0.iter()).map(|(a, b)| a - b).collect();
        let mut x = x1.to_vec();
        for w in s_4mp.windows(2) {
            euler_step_qwen2(&mut x, &v, w[0], w[1], false);
        }
        for i in 0..x0.len() {
            assert!((x[i] - x0[i]).abs() < 1e-4);
        }
    }

    #[test]
    fn vmm_decomposition_passes_across_6g_to_180g_for_1mp_and_4mp() {
        let model = QwenImage2Model::base_21();
        let geom_1mp = DenoiseGeometry {
            width: 1024,
            height: 1024,
            frames: 1,
            batch: 1,
            text_tokens: 128,
            reference_tokens: 0,
        };
        let geom_4mp = DenoiseGeometry {
            width: 2048,
            height: 2048,
            frames: 1,
            batch: 1,
            text_tokens: 128,
            reference_tokens: 0,
        };
        for (label, geom) in [("1MP", &geom_1mp), ("4MP", &geom_4mp)] {
            for lane in [QuantLane::Bf16, QuantLane::Int8ConvRot, QuantLane::Nvfp4] {
                let plans = plan_vmm_matrix(&model, geom, lane).unwrap();
                assert_eq!(plans.len(), 6);
                for p in &plans {
                    assert!(
                        p.verification.zero_budget_overflow
                            && p.verification.zero_use_before_ready
                            && p.verification.wddm_safe,
                        "{label} {lane:?} @ {:.0} GiB failed: {:?}",
                        p.vram_gib,
                        p.verification
                    );
                }
                assert_eq!(plans[2].mode, ResidencyMode::FullResident);
                if lane == QuantLane::Bf16 {
                    assert_eq!(plans[0].mode, ResidencyMode::DoubleBufferedStreaming);
                }
            }
        }
    }

    #[test]
    fn zero_center_rmsnorm_gelu_tanh_and_causal_sdpa_are_exact() {
        let to_bf16 = |vals: &[f32]| -> Vec<u8> {
            vals.iter()
                .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                .collect()
        };
        let from_bf16 = |raw: &[u8]| -> Vec<f32> {
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_bits_to_f32(u16::from_le_bytes(c)))
                .collect()
        };
        let x = to_bf16(&[3.0, 4.0, 0.0, 0.0]);
        let w = to_bf16(&[0.0, 0.0, 0.0, 0.0]);
        let y = from_bf16(&zero_center_rms_norm_bf16(&x, &w, 1, 4, 1e-6));
        assert!((y[0] - 1.2).abs() < 0.02);
        assert!((y[1] - 1.6).abs() < 0.02);

        let mut g = to_bf16(&[0.0, 1.0, -1.0]);
        gelu_tanh_bf16(&mut g);
        let gv = from_bf16(&g);
        assert_eq!(gv[0], 0.0);
        assert!((gv[1] - 0.8412).abs() < 0.01);
        assert!((gv[2] - (-0.1588)).abs() < 0.01);

        let q = to_bf16(&[1.0, 0.0, 1.0, 0.0]);
        let k = to_bf16(&[1.0, 0.0, 10.0, 0.0]);
        let v = to_bf16(&[2.0, -3.0, 100.0, 100.0]);
        let out = from_bf16(&causal_sdpa_segment_bf16(&q, &k, &v, 0, 2, 1, 2));
        assert!((out[0] - 2.0).abs() < 0.02);
        assert!((out[1] - (-3.0)).abs() < 0.02);
        assert!(out[2] > 50.0);
    }
}
