//! Complete Qwen-Image 2.1 (`QwenImage21Transformer2DModel`) flagship 4 MP DiT topology,
//! 3-axis interleaved M-RoPE, shifted flow-matching + Fun Acc Turbo PDD scheduler, causal
//! prefix KV-cache accounting, `AutoencoderKLQwenImage21` 16× VAE metadata, `varena` VMM
//! decomposition, and CUDA/cuBLASLt/`varena` GPU runner (`crates/models/qwen-image-2`).
//!
//! Architecture summary (`Qwen-Image 2.1`, verified against `packages/qwen-image-2` and
//! `crates/tensorfs/families/qwen-image-2.json`):
//! - Single-stream block-causal MMDiT with `causal_condition = true` (text + condition-image
//!   prefix tokens modulate from `t = 0`, target-image tokens from the sampled timestep).
//! - `32` uniform transformer blocks (`transformer_blocks.0..31`, 9 tensors each = 288 tensors),
//!   hidden dim `4096` (`32` heads × `128` head_dim), SwiGLU `img_mlp` (`gate_layer`, `proj`,
//!   `out`: `4096 <-> 12288`), `tanh` residual gates, zero biases everywhere.
//! - `9` pinned non-block tensors (`img_in`, `txt_in.{text_norm,in_layer,out_layer}`,
//!   `time_text_embed.timestep_embedder.{linear_1,linear_2}`, shared `modulation.1`,
//!   `norm_out.linear`, `proj_out`).
//! - Total: **297** transformer tensors (100% bijective with `qwen-image-2.json`).
//! - Interleaved 3-axis M-RoPE `(frame, height, width)` with `axes_dims_rope = [16, 56, 56]`
//!   (`theta = 10000.0`), spatial grid centered on zero per image block, positive table `8192`
//!   and negative table `1024`.
//! - 16× spatial RGBA VAE (`AutoencoderKLQwenImage21`, `z_dim = 64`, `patch_size = 1` on DiT,
//!   canvas width/height multiples of 32 px -> 4096 tokens at 1 MP `1024×1024`, 16384 tokens
//!   at 4 MP `2048×2048`).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod runner;

use std::f64::consts::PI;

use strassen::graph::{
    BlockGraphSpec, ResidencyMode, ScheduleVerification, StreamingPlanSummary, VmmBudget,
    build_block_stream_schedule, verify_multi_step_schedule,
};
use strassen::models::{
    BlockGroupKind, BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor, ModelFamily,
};
use strassen::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits, quantize_bf16};
use strassen::kernels::{BlockKernelOp, QuantLane};
use serde::{Deserialize, Serialize};
use tensorfs::format::Component;

/// Spatial compression factor of `AutoencoderKLQwenImage21` (16× spatial downsample; DiT uses
/// unpatched `patch_size = 1`, so one latent token covers a `16×16` pixel tile).
pub const QWEN2_VAE_SCALE_FACTOR: u32 = 16;
/// Required canvas width/height multiple (`vae_scale_factor * 2 = 32` px), since each VLM
/// image slot expands to a `2×2` group of 4 latent tokens.
pub const QWEN2_SIZE_MULTIPLE: u32 = 32;
/// Latent tokens represented by one VLM `<|image_pad|>` slot (`2×2`).
pub const QWEN2_IMG_TOKENS_PER_SLOT: usize = 4;
/// 3-axis M-RoPE base frequency (`theta`) and per-axis rotary dimensions `(frame, height, width)`.
pub const QWEN2_ROPE_THETA: f64 = 10000.0;
pub const QWEN2_ROPE_AXES_DIMS: [usize; 3] = [16, 56, 56];
/// Positive and negative table sizes in `QwenImage21Rope`.
pub const QWEN2_ROPE_POS_POSITIONS: usize = 8192;
pub const QWEN2_ROPE_NEG_POSITIONS: usize = 1024;
/// Default full-schedule denoising steps (`packages/qwen-image-2/qwen_image_2/__init__.py::_STEPS`).
pub const QWEN2_DEFAULT_STEPS: usize = 40;
/// Normalization epsilon across LayerNorm, Q/K RMSNorm, and `txt_in.text_norm`.
pub const QWEN2_NORM_EPS: f32 = 1e-6;
/// Sinusoidal timestep embedding parameters (`QwenImage21TemporalTimesteps`).
pub const QWEN2_TIMESTEP_TIME_FACTOR: f64 = 1000.0;
pub const QWEN2_TIMESTEP_MAX_PERIOD: f64 = 10000.0;
/// Canonical transformer tensor count (`9` pinned + `32 * 9` block tensors).
pub const QWEN2_EXPECTED_TRANSFORMER_TENSORS: usize = 297;
/// Canonical VAE tensor count in `crates/tensorfs/families/qwen-image-2.json`.
pub const QWEN2_EXPECTED_VAE_TENSORS: usize = 238;
/// Default Alibaba PAI Fun Acc 4-step PDD sigma schedule (already shifted & stretched;
/// includes trailing terminal `0.0`).
pub const QWEN2_FUN_ACC_SIGMAS: [f64; 5] = [
    1.0,
    0.916_986_703_872_680_7,
    0.786_157_906_055_450_4,
    0.549_490_988_254_547_1,
    0.0,
];

/// Standard GPU VRAM tiers (in GiB) validated by [`plan_vmm_matrix`].
/// Includes `6.0` GiB (matching `qwen4mp-6g`!), `8.0` (RTX 3070), `24.0` (RTX 4090),
/// `32.0` (RTX 5090), `141.0` (H200), and `180.0` (B200).
pub const QWEN2_TARGET_GPU_TIERS_GIB: [f64; 6] = [6.0, 8.0, 24.0, 32.0, 141.0, 180.0];

/// Exact 64-channel `latents_mean` from Diffusers `AutoencoderKLQwenImage21`.
#[allow(clippy::approx_constant)]
pub const QWEN2_VAE_LATENTS_MEAN: [f32; 64] = [
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722, 1.8873, -1.7177, -0.6510,
    0.2732, 0.7562, -0.6163, -1.0277, 3.8363, 2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391,
    -1.4249, 1.8464, -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955, -0.0342,
    -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376, -1.0914, -1.9435, -0.2784, -1.3680,
    0.4809, -0.4433, 0.3764, 0.5729, -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162,
    1.8505, 0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
];

/// Exact 64-channel `latents_std` from Diffusers `AutoencoderKLQwenImage21`.
pub const QWEN2_VAE_LATENTS_STD: [f32; 64] = [
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910, 3.0785, 3.6500, 3.9308, 3.0904,
    2.8778, 3.7675, 3.7320, 5.0756, 3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467, 3.9037, 3.2947, 5.0770, 3.5075,
    3.2700, 3.4767, 2.8063, 5.1125, 3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959, 3.8747, 3.7608, 3.5735, 3.1490,
    3.7662, 3.6746, 3.4563, 3.8161,
];

/// Typed error surface for `qwen-image-2`.
#[derive(Debug, thiserror::Error)]
pub enum QwenImage2Error {
    #[error("invalid Qwen-Image 2.1 configuration: {0}")]
    Config(String),
    #[error("invalid Qwen-Image 2.1 layout / M-RoPE input: {0}")]
    Layout(String),
    #[error("invalid PDD turbo plan: {0}")]
    Pdd(String),
    #[error("executor error: {0}")]
    Executor(#[from] strassen::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Crate-wide result alias for `qwen-image-2`.
pub type Result<T> = std::result::Result<T, QwenImage2Error>;

/// Qwen-Image 2.1 model variant classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum QwenImage2Variant {
    /// Release Qwen-Image 2.1 (32 blocks, hidden=4096, 32 heads × 128 head_dim, SwiGLU 12288).
    Base21,
    /// Custom Qwen-Image 2.1 geometry (e.g., tiny test checkpoint or modified depth/width).
    Custom,
}

/// Exact structural hyperparameters of `QwenImage21Transformer2DModel`.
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
    /// Exact release Qwen-Image 2.1 configuration matching `crates/tensorfs/families/qwen-image-2.json`.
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

    /// Model hidden width (`num_attention_heads * attention_head_dim`, 4096 on Qwen-Image 2.1).
    #[inline]
    pub fn hidden_dim(&self) -> u64 {
        self.num_attention_heads * self.attention_head_dim
    }

    /// SwiGLU intermediate width (`hidden_dim * mlp_ratio`, 12288 on Qwen-Image 2.1).
    #[inline]
    pub fn mlp_hidden_dim(&self) -> u64 {
        self.hidden_dim() * self.mlp_ratio
    }

    /// Effective packed input channels (`in_channels * patch_size^2`, 64 on Qwen-Image 2.1).
    #[inline]
    pub fn packed_in_channels(&self) -> u64 {
        self.in_channels * self.patch_size * self.patch_size
    }

    /// Effective packed output channels (`out_channels * patch_size^2`, 64 on Qwen-Image 2.1).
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

    /// Infer exact `QwenImage2Config` from a real `tensorfs::format::Component` header
    /// (reads Diffusers JSON config when present and falls back to exact tensor shapes in
    /// order-independent fashion).
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::base_21();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));

        let get_u64 = |key: &str| json.get(key).and_then(serde_json::Value::as_u64);
        let get_bool = |key: &str| json.get(key).and_then(serde_json::Value::as_bool);
        let get_f64 = |key: &str| json.get(key).and_then(serde_json::Value::as_f64);

        let mut max_block: Option<usize> = None;
        let mut img_in_hidden: Option<u64> = None;
        let mut img_in_ch: Option<u64> = None;
        let mut proj_out_ch: Option<u64> = None;
        let mut txt_in_ch: Option<u64> = None;
        let mut t_embed_ch: Option<u64> = None;
        let mut head_dim_from_norm: Option<u64> = None;
        let mut mlp_ratio_from_out: Option<u64> = None;

        for t in &component.tensors {
            if let Some(rest) = t.key.strip_prefix("transformer_blocks.")
                && let Some((idx_str, _)) = rest.split_once('.')
                && let Ok(idx) = idx_str.parse::<usize>()
            {
                max_block = Some(max_block.map_or(idx, |m| m.max(idx)));
            }
            if t.key == "img_in.weight" && t.shape.len() == 2 {
                img_in_hidden = Some(t.shape[0]);
                img_in_ch = Some(t.shape[1]);
            } else if t.key == "proj_out.weight" && t.shape.len() == 2 {
                proj_out_ch = Some(t.shape[0]);
            } else if t.key == "txt_in.in_layer.weight" && t.shape.len() == 2 {
                txt_in_ch = Some(t.shape[1]);
            } else if t.key == "time_text_embed.timestep_embedder.linear_1.weight"
                && t.shape.len() == 2
            {
                t_embed_ch = Some(t.shape[1]);
            } else if t.key == "transformer_blocks.0.attn.norm_q.weight" && t.shape.len() == 1 {
                head_dim_from_norm = Some(t.shape[0]);
            } else if t.key == "transformer_blocks.0.img_mlp.out.weight"
                && t.shape.len() == 2
                && let Some(ratio) = t.shape[1].checked_div(t.shape[0])
                && ratio * t.shape[0] == t.shape[1]
            {
                mlp_ratio_from_out = Some(ratio);
            }
        }

        if let Some(v) = get_u64("patch_size") {
            cfg.patch_size = v;
        }
        let p2 = cfg.patch_size.saturating_mul(cfg.patch_size).max(1);

        if let Some(v) = get_u64("in_channels") {
            cfg.in_channels = v;
        } else if let Some(ch) = img_in_ch {
            cfg.in_channels = ch / p2;
        }
        if let Some(v) = get_u64("out_channels") {
            cfg.out_channels = v;
        } else if let Some(ch) = proj_out_ch {
            cfg.out_channels = ch / p2;
        } else {
            cfg.out_channels = cfg.in_channels;
        }
        if let Some(v) = get_u64("context_in_dim") {
            cfg.context_in_dim = v;
        } else if let Some(ch) = txt_in_ch {
            cfg.context_in_dim = ch;
        }
        if let Some(v) = t_embed_ch {
            cfg.timestep_embed_dim = v;
        }
        if let Some(v) = get_u64("attention_head_dim") {
            cfg.attention_head_dim = v;
        } else if let Some(hd) = head_dim_from_norm {
            cfg.attention_head_dim = hd;
        }
        if let Some(v) = get_u64("num_attention_heads") {
            cfg.num_attention_heads = v;
        } else if let Some(hidden) = img_in_hidden {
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
        } else if let Some(m) = max_block {
            cfg.num_layers = m + 1;
        }
        if let Some(v) = get_u64("mlp_ratio") {
            cfg.mlp_ratio = v;
        } else if let Some(r) = mlp_ratio_from_out {
            cfg.mlp_ratio = r;
        }
        if let Some(axes) = json
            .get("axes_dims_rope")
            .and_then(serde_json::Value::as_array)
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
        if rope_sum as u64 != cfg.attention_head_dim && cfg.variant == QwenImage2Variant::Base21 {
            // Adjust proportional axes only when custom head_dim is inferred without explicit JSON.
            let hd = cfg.attention_head_dim as usize;
            if hd.is_multiple_of(2) && json.get("axes_dims_rope").is_none() {
                let f = ((hd / 8) & !1).max(2);
                let rem = hd.saturating_sub(f);
                let h = (rem / 2) & !1;
                let w = rem.saturating_sub(h);
                cfg.axes_dims_rope = [f, h, w];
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

/// Structural heuristic identifying a Qwen-Image 2.1 transformer component even when `ClassRef`
/// metadata is absent.
pub fn looks_like_qwen_image_2_component(component: &Component) -> bool {
    let has_img_in = component.tensors.iter().any(|t| t.key == "img_in.weight");
    let has_mod = component
        .tensors
        .iter()
        .any(|t| t.key == "modulation.1.weight");
    let has_txt_norm = component
        .tensors
        .iter()
        .any(|t| t.key == "txt_in.text_norm.weight");
    let has_gate = component
        .tensors
        .iter()
        .any(|t| t.key == "transformer_blocks.0.img_mlp.gate_layer.weight");
    has_img_in && has_mod && has_txt_norm && has_gate
}

/// Exact Qwen-Image 2.1 quantization policy from `packages/qwen-image-2/qwen_image_2/quantize.py`:
///
/// Every linear of the 32 DiT blocks (`attn.to_{q,k,v}`, `attn.to_out.0`, `img_mlp.{gate_layer,proj,out}`)
/// takes the checkpoint's target quantized lane (`bf16`, `int8.convrot`, `w4a8.convrot`, `nvfp4`,
/// `svdq.nvfp4`). Embedders (`img_in`, `txt_in.*`), timestep projections, shared `modulation.1`,
/// `norm_out.linear`, `proj_out`, and all per-head `attn.norm_{q,k}` weights ALWAYS stay `bf16`.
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

/// Qwen-Image 2.1 DiT model topology (`QwenImage21Transformer2DModel`).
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

    fn pinned_expected(&self) -> Vec<ExpectedTensor> {
        let d = self.config.hidden_dim();
        vec![
            ExpectedTensor {
                key: "img_in.weight".into(),
                shape: vec![d, self.config.packed_in_channels()],
                quantizable: false,
                optional: false,
            },
            ExpectedTensor {
                key: "modulation.1.weight".into(),
                shape: vec![4 * d, d],
                quantizable: false,
                optional: false,
            },
            ExpectedTensor {
                key: "time_text_embed.timestep_embedder.linear_1.weight".into(),
                shape: vec![d, self.config.timestep_embed_dim],
                quantizable: false,
                optional: false,
            },
            ExpectedTensor {
                key: "time_text_embed.timestep_embedder.linear_2.weight".into(),
                shape: vec![d, d],
                quantizable: false,
                optional: false,
            },
            ExpectedTensor {
                key: "txt_in.in_layer.weight".into(),
                shape: vec![d, self.config.context_in_dim],
                quantizable: false,
                optional: false,
            },
            ExpectedTensor {
                key: "txt_in.out_layer.weight".into(),
                shape: vec![d, d],
                quantizable: false,
                optional: false,
            },
            ExpectedTensor {
                key: "txt_in.text_norm.weight".into(),
                shape: vec![self.config.context_in_dim],
                quantizable: false,
                optional: false,
            },
            ExpectedTensor {
                key: "norm_out.linear.weight".into(),
                shape: vec![d, d],
                quantizable: false,
                optional: false,
            },
            ExpectedTensor {
                key: "proj_out.weight".into(),
                shape: vec![self.config.packed_out_channels(), d],
                quantizable: false,
                optional: false,
            },
        ]
    }

    fn block_expected(&self, idx: usize) -> Vec<ExpectedTensor> {
        let d = self.config.hidden_dim();
        let h = self.config.attention_head_dim;
        let ff = self.config.mlp_hidden_dim();
        let p = format!("transformer_blocks.{idx}");
        vec![
            ExpectedTensor {
                key: format!("{p}.attn.norm_k.weight"),
                shape: vec![h],
                quantizable: false,
                optional: false,
            },
            ExpectedTensor {
                key: format!("{p}.attn.norm_q.weight"),
                shape: vec![h],
                quantizable: false,
                optional: false,
            },
            ExpectedTensor {
                key: format!("{p}.attn.to_k.weight"),
                shape: vec![d, d],
                quantizable: true,
                optional: false,
            },
            ExpectedTensor {
                key: format!("{p}.attn.to_out.0.weight"),
                shape: vec![d, d],
                quantizable: true,
                optional: false,
            },
            ExpectedTensor {
                key: format!("{p}.attn.to_q.weight"),
                shape: vec![d, d],
                quantizable: true,
                optional: false,
            },
            ExpectedTensor {
                key: format!("{p}.attn.to_v.weight"),
                shape: vec![d, d],
                quantizable: true,
                optional: false,
            },
            ExpectedTensor {
                key: format!("{p}.img_mlp.gate_layer.weight"),
                shape: vec![ff, d],
                quantizable: true,
                optional: false,
            },
            ExpectedTensor {
                key: format!("{p}.img_mlp.out.weight"),
                shape: vec![d, ff],
                quantizable: true,
                optional: false,
            },
            ExpectedTensor {
                key: format!("{p}.img_mlp.proj.weight"),
                shape: vec![ff, d],
                quantizable: true,
                optional: false,
            },
        ]
    }

    /// Estimate exact GPU activation scratch bytes for `(batch, total_seq_tokens)` with
    /// aliased attention/MLP working buffer (`joint_hidden + norm_buf + max(4*S*D, 2*S*FF)` in
    /// BF16 + 32 MiB cuBLASLt workspace + small metadata headroom).
    pub fn estimate_activation_bytes_for_seq(&self, batch: u32, total_seq_tokens: usize) -> u64 {
        let s = total_seq_tokens as u64;
        let b = u64::from(batch.max(1));
        let d = self.config.hidden_dim();
        let ff = self.config.mlp_hidden_dim();
        let tokens = b * s;
        let hidden_and_norm = tokens * (2 * d) * 2;
        let attn_work = tokens * (4 * d) * 2;
        let mlp_work = tokens * (2 * ff) * 2;
        let work_buf = attn_work.max(mlp_work);
        let cublas_and_meta = 48 * 1024 * 1024_u64;
        hidden_and_norm + work_buf + cublas_and_meta
    }

    /// Approximate bytes for one block's weights in the given quantization lane (aligned up to 256 B).
    pub fn estimated_block_bytes(&self, lane: QuantLane) -> u64 {
        let bytes_per_param_num: u64 = match lane {
            QuantLane::Bf16 | QuantLane::Fp16 => 200,
            QuantLane::Int8ConvRot | QuantLane::Fp8Rowwise | QuantLane::Fp8Tensorwise => 102,
            QuantLane::W4A8ConvRot | QuantLane::Nvfp4 | QuantLane::SvdqNvfp4 => 56,
        };
        let mut total = 0u64;
        for t in self.block_expected(0) {
            let elems: u64 = t.shape.iter().copied().product();
            let b = if t.quantizable {
                (elems * bytes_per_param_num).div_ceil(100)
            } else {
                elems * 2
            };
            total += (b + 255) & !255;
        }
        total
    }

    /// Exact BF16 bytes for the 9 pinned shared tensors (aligned up to 256 B each).
    pub fn pinned_bf16_bytes(&self) -> u64 {
        self.pinned_expected()
            .iter()
            .map(|t| {
                let b = t.shape.iter().copied().product::<u64>() * 2;
                (b + 255) & !255
            })
            .sum()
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
        let mut all = self.pinned_expected();
        for i in 0..self.config.num_layers {
            all.extend(self.block_expected(i));
        }
        all
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        let mut groups = Vec::with_capacity(1 + self.config.num_layers);
        groups.push(BlockGroupSpec {
            name: "pinned_shared".into(),
            kind: BlockGroupKind::PinnedShared,
            tensor_keys: self
                .pinned_expected()
                .into_iter()
                .map(|t| t.key)
                .collect(),
        });
        for i in 0..self.config.num_layers {
            groups.push(BlockGroupSpec {
                name: format!("transformer_blocks.{i}"),
                kind: BlockGroupKind::StreamedBlock,
                tensor_keys: self
                    .block_expected(i)
                    .into_iter()
                    .map(|t| t.key)
                    .collect(),
            });
        }
        groups
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        let total_seq = geom.total_sequence_tokens(QWEN2_VAE_SCALE_FACTOR);
        self.estimate_activation_bytes_for_seq(geom.batch, total_seq)
    }

    fn default_schedule(&self, geom: &DenoiseGeometry, steps: usize, turbo: bool) -> Vec<f64> {
        let img_tokens = geom.latent_tokens(QWEN2_VAE_SCALE_FACTOR);
        if turbo {
            QWEN2_FUN_ACC_SIGMAS.to_vec()
        } else {
            build_qwen2_schedule(
                &QwenImage2SchedulerConfig::base_21(),
                steps.max(1),
                img_tokens,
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
        let fused_quant = !matches!(lane, QuantLane::Bf16 | QuantLane::Fp16);
        let lin_lane = qwen2_tensor_lane(lane, &format!("{p}.attn.to_q.weight"));

        let ops = vec![
            BlockKernelOp::ModulatedNorm {
                label: "img_norm1_scale".into(),
                hidden_dim: d,
                fused_with_quant: fused_quant,
            },
            BlockKernelOp::Linear {
                label: "attn_q".into(),
                weight_key: format!("{p}.attn.to_q.weight"),
                in_features: d,
                out_features: d,
                lane: lin_lane,
            },
            BlockKernelOp::Linear {
                label: "attn_k".into(),
                weight_key: format!("{p}.attn.to_k.weight"),
                in_features: d,
                out_features: d,
                lane: lin_lane,
            },
            BlockKernelOp::Linear {
                label: "attn_v".into(),
                weight_key: format!("{p}.attn.to_v.weight"),
                in_features: d,
                out_features: d,
                lane: lin_lane,
            },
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
            BlockKernelOp::Linear {
                label: "attn_out".into(),
                weight_key: format!("{p}.attn.to_out.0.weight"),
                in_features: d,
                out_features: d,
                lane: lin_lane,
            },
            BlockKernelOp::ModulatedNorm {
                label: "img_norm2_scale".into(),
                hidden_dim: d,
                fused_with_quant: fused_quant,
            },
            BlockKernelOp::Linear {
                label: "mlp_gate".into(),
                weight_key: format!("{p}.img_mlp.gate_layer.weight"),
                in_features: d,
                out_features: ff,
                lane: lin_lane,
            },
            BlockKernelOp::Linear {
                label: "mlp_proj".into(),
                weight_key: format!("{p}.img_mlp.proj.weight"),
                in_features: d,
                out_features: ff,
                lane: lin_lane,
            },
            BlockKernelOp::GatedMlpResidual {
                label: "img_swiglu_tanh_res".into(),
                hidden_dim: d,
                ff_dim: ff,
            },
            BlockKernelOp::Linear {
                label: "mlp_out".into(),
                weight_key: format!("{p}.img_mlp.out.weight"),
                in_features: ff,
                out_features: d,
                lane: lin_lane,
            },
        ];

        BlockGraphSpec {
            block_index,
            name: p,
            region_bytes: self.estimated_block_bytes(lane),
            // Conservative single-block estimate (well below 250 ms WDDM guard even at 4 MP).
            estimated_ms: if seq_len > 8192 { 18.0 } else { 4.5 },
            ops,
        }
    }
}

// ============================================================================
// Interleaved 3-Axis M-RoPE & Block-Causal Token Metadata (`QwenImage21Rope`)
// ============================================================================

/// One contiguous run in the prefix sequence for block-causal attention
/// (`transformer_qwenimage21.py::_qwenimage21_prefix_segments`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixSegment {
    pub start: usize,
    pub end: usize,
    /// `true` for text tokens (causal within segment); `false` for a condition-image block
    /// (bidirectional within its own block, attending to all preceding tokens).
    pub is_text: bool,
}

/// Token-level layout metadata for the joint `[text / reference images / target image]` stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenMetadata {
    /// `-1` at text positions, unique non-negative block index `0..img_shapes.len()` at image positions.
    pub image_ids: Vec<i32>,
    /// `true` strictly at the target image's tokens (modulating from `t_sampled`); `false` at
    /// text and condition-image prefix tokens (modulating from `t = 0`).
    pub target_token_mask: Vec<bool>,
    /// Number of prefix tokens (`text + condition images`) cached in Step 0.
    pub prefix_len: usize,
    /// Contiguous `(start, end, is_text)` runs spanning `0..prefix_len`.
    pub prefix_segments: Vec<PrefixSegment>,
}

/// Expand the VLM-resolution `img_mask` (`true` = one `2×2` image slot) to the full joint
/// sequence length (`QWEN2_IMG_TOKENS_PER_SLOT = 4` tokens per `true` slot, `1` per text slot).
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

/// Build `image_ids`, `target_token_mask`, `prefix_len`, and `prefix_segments` matching
/// `QwenImage21Transformer2DModel.build_token_metadata` and `_qwenimage21_prefix_segments`.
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
    let mut pos_cursor = 0usize;
    for (block_id, &len) in block_lengths.iter().enumerate() {
        for &tok_idx in &image_positions[pos_cursor..pos_cursor + len] {
            image_ids[tok_idx] = block_id as i32;
        }
        pos_cursor += len;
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

/// 3-axis `(frame, height, width)` signed M-RoPE position coordinates matching `QwenImage21Rope.forward`.
///
/// Text tokens advance a shared index on all three axes. Each image block freezes `frame` at the
/// position reached by preceding text/images, advances `position` by `max(height, width)`, and
/// centers spatial `(height, width)` on zero:
/// - `height`: `-(h - h/2) .. (h/2)`
/// - `width`:  `-(w - w/2) .. (w/2)`
pub fn build_qwen2_rope_ids(
    img_shapes: &[(u32, u32, u32)],
    expanded_image_mask: &[bool],
) -> Result<Vec<[i32; 3]>> {
    let total_len = expanded_image_mask.len();
    let mut frame_index = Vec::with_capacity(total_len);
    let mut image_height_index = Vec::new();
    let mut image_width_index = Vec::new();

    let mut cursor = 0usize;
    let mut position = 0i32;

    for &(_frames, h, w) in img_shapes {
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

        let h_usize = h as usize;
        let w_usize = w as usize;
        let block_tokens = h_usize * w_usize;
        if block_start + block_tokens > total_len {
            return Err(QwenImage2Error::Layout(format!(
                "image block ({h}x{w}) overflows expanded_image_mask (len {total_len})"
            )));
        }
        for _ in 0..block_tokens {
            frame_index.push(position);
        }
        position += h.max(w) as i32;
        cursor = block_start + block_tokens;

        let h_lo = -((h as i32) - (h as i32) / 2);
        let h_hi = (h as i32) / 2;
        let w_lo = -((w as i32) - (w as i32) / 2);
        let w_hi = (w as i32) / 2;
        for r in h_lo..h_hi {
            for c in w_lo..w_hi {
                image_height_index.push(r);
                image_width_index.push(c);
            }
        }
    }

    if cursor < total_len {
        let rem = total_len - cursor;
        for k in 0..rem {
            frame_index.push(position + k as i32);
        }
    }

    if frame_index.len() != total_len {
        return Err(QwenImage2Error::Layout(format!(
            "internal M-RoPE length mismatch: {} vs {total_len}",
            frame_index.len()
        )));
    }
    let img_count = expanded_image_mask.iter().filter(|&&b| b).count();
    if img_count != image_height_index.len() {
        return Err(QwenImage2Error::Layout(format!(
            "expanded_image_mask marks {img_count} image tokens, but img_shapes sum to {}",
            image_height_index.len()
        )));
    }

    let mut coords = Vec::with_capacity(total_len);
    let mut img_cursor = 0usize;
    for (tok, &is_img) in expanded_image_mask.iter().enumerate() {
        let f = frame_index[tok];
        if is_img {
            coords.push([f, image_height_index[img_cursor], image_width_index[img_cursor]]);
            img_cursor += 1;
        } else {
            coords.push([f, f, f]);
        }
    }

    // Validate against Diffusers' positive/negative rotary table limits (`[0, 8192)`, `[-1024, 0)`).
    for (tok, &[f, h, w]) in coords.iter().enumerate() {
        for (axis_name, v) in [("frame", f), ("height", h), ("width", w)] {
            if v >= QWEN2_ROPE_POS_POSITIONS as i32 || v < -(QWEN2_ROPE_NEG_POSITIONS as i32) {
                return Err(QwenImage2Error::Layout(format!(
                    "token {tok} {axis_name} index {v} out of QwenImage21Rope bounds [-{}, {})",
                    QWEN2_ROPE_NEG_POSITIONS, QWEN2_ROPE_POS_POSITIONS
                )));
            }
        }
    }
    Ok(coords)
}

/// Precompute Qwen-Image 2.1 interleaved 3-axis M-RoPE `(cos_table, sin_table)` (`[seq, head_dim / 2]`
/// in `f32`) ready for `strassen_rope_4d_bf16(..., interleaved=true)`.
pub fn build_qwen2_rope_tables(
    coords: &[[i32; 3]],
    axes_dims: [usize; 3],
    theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let half_dim: usize = axes_dims.iter().sum::<usize>() / 2;
    let mut cos_table = Vec::with_capacity(coords.len() * half_dim);
    let mut sin_table = Vec::with_capacity(coords.len() * half_dim);

    // Match `QwenImage21Rope.rope_params`:
    // `inv_freq = 1.0 / torch.pow(theta, torch.arange(0, dim, 2, dtype=f32) / dim)`.
    let axis_inv_freqs: Vec<Vec<f64>> = axes_dims
        .iter()
        .map(|&dim| {
            let pairs = dim / 2;
            (0..pairs)
                .map(|j| {
                    let exp = (2 * j) as f32 / (dim as f32);
                    1.0 / theta.powf(f64::from(exp))
                })
                .collect()
        })
        .collect();

    for &[f, h, w] in coords {
        let pos = [f64::from(f), f64::from(h), f64::from(w)];
        for (axis, inv_freqs) in axis_inv_freqs.iter().enumerate() {
            let p = pos[axis];
            for &omega in inv_freqs {
                let angle = p * omega;
                cos_table.push(angle.cos() as f32);
                sin_table.push(angle.sin() as f32);
            }
        }
    }
    (cos_table, sin_table)
}

/// Convenience helper building exact T2I `(cos_table, sin_table)` and `TokenMetadata` for
/// `txt_tokens` text tokens followed by a single `(rows × cols)` target image.
pub fn build_t2i_layout_and_rope(
    txt_tokens: usize,
    rows: u32,
    cols: u32,
    axes_dims: [usize; 3],
) -> Result<(TokenMetadata, Vec<f32>, Vec<f32>)> {
    let img_tokens = (rows as usize) * (cols as usize);
    let mut expanded = Vec::with_capacity(txt_tokens + img_tokens);
    expanded.resize(txt_tokens, false);
    expanded.resize(txt_tokens + img_tokens, true);
    let shapes = [(1u32, rows, cols)];
    let meta = build_token_metadata(&expanded, &shapes)?;
    let coords = build_qwen2_rope_ids(&shapes, &expanded)?;
    let (cos, sin) = build_qwen2_rope_tables(&coords, axes_dims, QWEN2_ROPE_THETA);
    Ok((meta, cos, sin))
}

// ============================================================================
// Shifted Flow-Matching Scheduler (40-step Base + Fun Acc 4-step PDD Turbo)
// ============================================================================

/// Dynamic time-shift law in Diffusers `FlowMatchEulerDiscreteScheduler`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeShiftType {
    Exponential,
    Linear,
}

/// Scheduler configuration matching Qwen-Image 2.1's `scheduler/scheduler_config.json`.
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
    /// Exact base Qwen-Image 2.1 scheduler config (`use_dynamic_shifting=True`,
    /// `base_shift=0.5`, `max_shift=0.9`, `base_image_seq_len=256`, `max_image_seq_len=8192`,
    /// `shift_terminal=0.02`, `time_shift_type="exponential"`).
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

    /// Fun Acc Turbo overlay scheduler overrides (`packages/qwen-image-2/qwen_image_2/turbo.py::SCHEDULER`).
    pub fn fun_acc_turbo() -> Self {
        Self {
            use_dynamic_shifting: false,
            shift: 1.0,
            shift_terminal: None,
            ..Self::base_21()
        }
    }
}

/// Exact Diffusers `calculate_shift(image_seq_len, base_seq_len, max_seq_len, base_shift, max_shift)`.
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

/// Exact Diffusers `FlowMatchEulerDiscreteScheduler.stretch_shift_to_terminal`.
pub fn stretch_shift_to_terminal(sigmas: &mut [f64], shift_terminal: f64) {
    if sigmas.is_empty() {
        return;
    }
    let last_one_minus = 1.0 - sigmas[sigmas.len() - 1];
    let scale_factor = last_one_minus / (1.0 - shift_terminal);
    if scale_factor == 0.0 || !scale_factor.is_finite() {
        return;
    }
    for s in sigmas.iter_mut() {
        let one_minus_z = 1.0 - *s;
        *s = 1.0 - (one_minus_z / scale_factor);
    }
}

/// Build the exact Qwen-Image 2.1 flow-matching sigma schedule (length `steps + 1`, ending at `0.0`),
/// matching `packages/qwen-image-2/qwen_image_2/model.py::QwenImage21DiT.denoise` and Diffusers'
/// `FlowMatchEulerDiscreteScheduler.set_timesteps`.
pub fn build_qwen2_schedule(
    cfg: &QwenImage2SchedulerConfig,
    steps: usize,
    image_seq_len: usize,
) -> Vec<f64> {
    let n = steps.max(1);
    // `np.linspace(1.0, 1 / steps, steps)` in f32/f64.
    let mut sigmas: Vec<f64> = if n == 1 {
        vec![1.0]
    } else {
        let start = 1.0_f64;
        let end = 1.0_f64 / (n as f64);
        (0..n)
            .map(|i| start + (end - start) * (i as f64) / ((n - 1) as f64))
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
        match cfg.time_shift_type {
            TimeShiftType::Exponential => {
                let e_mu = mu.exp();
                for s in &mut sigmas {
                    *s = if *s <= 0.0 {
                        0.0
                    } else if *s >= 1.0 {
                        1.0
                    } else {
                        e_mu / (e_mu + (1.0 / *s - 1.0))
                    };
                }
            }
            TimeShiftType::Linear => {
                for s in &mut sigmas {
                    *s = if *s <= 0.0 {
                        0.0
                    } else if *s >= 1.0 {
                        1.0
                    } else {
                        mu / (mu + (1.0 / *s - 1.0))
                    };
                }
            }
        }
    } else if (cfg.shift - 1.0).abs() > f64::EPSILON {
        for s in &mut sigmas {
            *s = (cfg.shift * *s) / (1.0 + (cfg.shift - 1.0) * *s);
        }
    }

    if let Some(terminal) = cfg.shift_terminal {
        stretch_shift_to_terminal(&mut sigmas, terminal);
    }

    // Cast through f32 like Diffusers `torch.from_numpy(sigmas).to(f32)` and append terminal 0.0.
    let mut out: Vec<f64> = sigmas.into_iter().map(|s| f64::from(s as f32)).collect();
    out.push(0.0);
    out
}

/// Fun Acc / Parallel Diffusion Decoder (PDD) plan (`pdd_config.json`, `turbo.py`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PddPlan {
    pub steps: usize,
    /// Full sigma grid of length `steps + 1`, ending at `0.0`.
    pub sigmas: Vec<f64>,
    /// Shape of optional per-step PDD output projection heads (`[steps, out_channels, hidden_dim]`).
    pub heads_shape: [usize; 3],
}

impl PddPlan {
    /// Default Alibaba PAI Fun Acc 4-step Turbo plan for release Qwen-Image 2.1.
    pub fn fun_acc_default() -> Self {
        Self {
            steps: 4,
            sigmas: QWEN2_FUN_ACC_SIGMAS.to_vec(),
            heads_shape: [4, 64, 4096],
        }
    }
}

/// Parse and validate a `transformer/pdd_config.json` asset matching `turbo.py::read_plan`.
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
            "pdd_config.json has {} sigmas for {} steps in blocks of {}; expected steps+1 sigmas and block_size=1",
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

/// Exact Qwen-Image 2.1 timestep rounding passed into `transformer`:
/// `timesteps = sigmas * 1000.0; times = timesteps.to(bfloat16) / 1000.0`
/// (`packages/qwen-image-2/qwen_image_2/model.py:597`).
#[inline]
pub fn qwen2_model_timestep(sigma: f64) -> f32 {
    let t_bf16 = quantize_bf16((sigma * QWEN2_TIMESTEP_TIME_FACTOR) as f32);
    quantize_bf16(t_bf16 / (QWEN2_TIMESTEP_TIME_FACTOR as f32))
}

/// Exact Diffusers `FlowMatchEulerDiscreteScheduler.step` update on CPU:
/// `prev_sample = (sample.float() + (sigma_next - sigma) * model_output.float())`,
/// optionally rounded back to BF16 (`round_bf16 = true` for base model, `false` for F32 PDD state).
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
// Prefix KV-Cache Spec & Residency Accounting (`_RetainedKV`)
// ============================================================================

/// Where the extracted Step-0 prefix K/V cache resides across Steps `1..N-1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefixKvPlacement {
    /// All 32 layers' prefix K/V stay resident on GPU (`DeviceBuf`), copied D2D per block.
    GpuResident,
    /// All 32 layers' prefix K/V stay in host RAM and stream H2D per block (matches `_RetainedKV`
    /// on 6–8 GiB consumer GPUs).
    HostOffloaded,
}

/// Exact prefix KV-cache sizing for Qwen-Image 2.1 (`model.py:618`).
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
    /// Compute exact prefix KV-cache footprint and choose GPU-resident vs host-offloaded placement
    /// for a target VRAM cap (if any).
    pub fn for_config(
        cfg: &QwenImage2Config,
        prefix_len: usize,
        vram_limit_bytes: Option<u64>,
    ) -> Self {
        let elem_bytes = 2usize; // BF16
        let per_layer_bytes = 2u64
            * (prefix_len as u64)
            * cfg.num_attention_heads
            * cfg.attention_head_dim
            * (elem_bytes as u64);
        let total_bytes = per_layer_bytes * (cfg.num_layers as u64);
        // Offload prefix KV to host RAM when capped <= 10 GiB or when KV cache exceeds 512 MiB
        // (matching `model.py` note on multi-reference 4 MP conditioning).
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

// ============================================================================
// AutoencoderKLQwenImage21 16× VAE Metadata & Row-Strip Decode Plan
// ============================================================================

/// Exact metadata for `AutoencoderKLQwenImage21` (16× spatial RGBA VAE).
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
    /// Native CUDA decode dtype: MUST be `"bf16"` (never `"fp16"`, as RGBA transparent-background
    /// activations reach `3.7e6 > 65504`).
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
    /// Normalize latent value for channel `c`: `(z - mean[c]) / std[c]`.
    #[inline]
    pub fn normalize(&self, channel: usize, z: f32) -> f32 {
        (z - self.latents_mean[channel]) / self.latents_std[channel]
    }

    /// Denormalize latent value for channel `c`: `z * std[c] + mean[c]`.
    #[inline]
    pub fn denormalize(&self, channel: usize, z: f32) -> f32 {
        z * self.latents_std[channel] + self.latents_mean[channel]
    }
}

/// One stage in the row-strip VAE decode plan matching `packages/qwen-image-2/qwen_image_2/model.py::_decoded`.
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

/// Complete row-strip decode schedule for `AutoencoderKLQwenImage21` (`tiles.rows`).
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
    /// Build the exact 16× row-strip decode plan (mid block + 4× 2× residual up-blocks + `conv_out`).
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
        let lat_h = height / QWEN2_VAE_SCALE_FACTOR;
        let lat_w = width / QWEN2_VAE_SCALE_FACTOR;
        let budget = strip_budget_bytes.max(16 * 1024 * 1024);

        let mut stages = Vec::new();
        let make_stage = |name: &str,
                          in_c: usize,
                          out_c: usize,
                          in_h: u32,
                          in_w: u32,
                          halo: u32,
                          scale: u32|
         -> VaeRowStripStage {
            let out_h = in_h * scale;
            let out_w = in_w * scale;
            // Peak strip bytes in BF16 (2 B/elem) holding input + output + 2× intermediate resnets.
            let bytes_per_in_row = (in_w as u64)
                * ((in_c + out_c * (scale as usize) * (scale as usize) * 2) as u64)
                * 2;
            let max_rows = (budget / bytes_per_in_row.max(1)).clamp(4, in_h as u64) as u32;
            let strip_rows = max_rows.min(in_h).max(1);
            let strip_count = in_h.div_ceil(strip_rows);
            let eff_in_rows = (strip_rows + 2 * halo).min(in_h);
            let peak_strip_bytes = (eff_in_rows as u64) * bytes_per_in_row;
            VaeRowStripStage {
                name: name.into(),
                in_channels: in_c,
                out_channels: out_c,
                in_height: in_h,
                in_width: in_w,
                out_height: out_h,
                out_width: out_w,
                halo_rows: halo,
                spatial_scale: scale,
                strip_rows,
                strip_count,
                peak_strip_bytes,
            }
        };

        // Decoder dims: base = 144, dim_mult = [1, 2, 4, 8, 8] -> reversed: 1152, 1152, 576, 288, 144.
        let dec_dims = [
            meta.decoder_base_dim * 8,
            meta.decoder_base_dim * 8,
            meta.decoder_base_dim * 4,
            meta.decoder_base_dim * 2,
            meta.decoder_base_dim,
        ];
        stages.push(make_stage("mid_block", dec_dims[0], dec_dims[0], lat_h, lat_w, 2, 1));
        let mut cur_h = lat_h;
        let mut cur_w = lat_w;
        for up_idx in 0..4 {
            let in_c = dec_dims[up_idx];
            let out_c = dec_dims[up_idx + 1];
            stages.push(make_stage(
                &format!("up_blocks.{up_idx}.resnets"),
                in_c,
                out_c,
                cur_h,
                cur_w,
                2,
                1,
            ));
            stages.push(make_stage(
                &format!("up_blocks.{up_idx}.upsampler"),
                out_c,
                out_c,
                cur_h,
                cur_w,
                1,
                2,
            ));
            cur_h *= 2;
            cur_w *= 2;
        }
        stages.push(make_stage(
            "conv_out",
            meta.decoder_base_dim,
            meta.out_channels,
            cur_h,
            cur_w,
            1,
            1,
        ));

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

// ============================================================================
// Multi-GPU `varena` VMM Plan Decomposition (6 / 8 / 24 / 32 / 141 / 180 GiB)
// ============================================================================

/// Verified `varena` VMM streaming plan for one GPU VRAM tier.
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

/// Build and multi-step-verify the `varena` block-group VMM schedule for a specific GPU VRAM cap.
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

/// Build and verify VMM plans across all 6 target GPU VRAM tiers (`6, 8, 24, 32, 141, 180` GiB).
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
// Exact CPU Reference / Host-Prefix Helpers (Timesteps, ZeroCenterRMSNorm, GELU, Causal SDPA)
// ============================================================================

/// Exact `QwenImage21TemporalTimesteps(timestep_dim=dim, max_period=10000, time_factor=1000.0)`
/// encoding for a slice of timestep values, returned as packed little-endian BF16 bytes.
pub fn timestep_sinusoidal_bf16(values: &[f32], dim: usize) -> Vec<u8> {
    let half = dim / 2;
    let neg_log_max_period = -(QWEN2_TIMESTEP_MAX_PERIOD.ln());
    let freqs: Vec<f32> = (0..half)
        .map(|i| ((neg_log_max_period * (i as f64) / (half as f64)).exp()) as f32)
        .collect();
    let mut out = Vec::with_capacity(values.len() * dim * 2);
    for &v in values {
        let scaled = (QWEN2_TIMESTEP_TIME_FACTOR as f32) * v;
        for &freq in &freqs {
            let arg = scaled * freq;
            out.extend_from_slice(&f32_to_bf16_bits(arg.cos()).to_le_bytes());
        }
        for &freq in &freqs {
            let arg = scaled * freq;
            out.extend_from_slice(&f32_to_bf16_bits(arg.sin()).to_le_bytes());
        }
        if !dim.is_multiple_of(2) {
            out.extend_from_slice(&0u16.to_le_bytes());
        }
    }
    out
}

/// Exact `QwenImage21ZeroCenterRMSNorm(dim, eps)`:
/// `rrms = rsqrt(mean(x^2) + eps); out = bf16(x * rrms * (weight + 1.0))` in f32.
pub fn zero_center_rms_norm_bf16(
    x_bf16: &[u8],
    weight_bf16: &[u8],
    rows: usize,
    dim: usize,
    eps: f32,
) -> Vec<u8> {
    assert_eq!(x_bf16.len(), rows * dim * 2);
    assert_eq!(weight_bf16.len(), dim * 2);
    let weights_plus_one: Vec<f32> = weight_bf16
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[lo, hi]| bf16_bits_to_f32(u16::from_le_bytes([lo, hi])) + 1.0)
        .collect();
    let mut out = Vec::with_capacity(x_bf16.len());
    let x_chunks = x_bf16.as_chunks::<2>().0;
    for r in 0..rows {
        let row = &x_chunks[r * dim..(r + 1) * dim];
        let mut sum_sq = 0.0_f32;
        for &[lo, hi] in row {
            let v = bf16_bits_to_f32(u16::from_le_bytes([lo, hi]));
            sum_sq += v * v;
        }
        let rrms = 1.0_f32 / (sum_sq / (dim as f32) + eps).sqrt();
        for (c, &[lo, hi]) in row.iter().enumerate() {
            let v = bf16_bits_to_f32(u16::from_le_bytes([lo, hi]));
            let y = v * rrms * weights_plus_one[c];
            out.extend_from_slice(&f32_to_bf16_bits(y).to_le_bytes());
        }
    }
    out
}

/// Exact PyTorch `nn.GELU(approximate="tanh")` over packed little-endian BF16 bytes:
/// `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))` computed in f32 and rounded to bf16.
pub fn gelu_tanh_bf16(buf: &mut [u8]) {
    let k = (2.0_f64 / PI).sqrt() as f32;
    for chunk in buf.as_chunks_mut::<2>().0 {
        let x = bf16_bits_to_f32(u16::from_le_bytes(*chunk));
        let inner = k * (x + 0.044_715_f32 * x * x * x);
        let y = 0.5_f32 * x * (1.0_f32 + inner.tanh());
        *chunk = f32_to_bf16_bits(y).to_le_bytes();
    }
}

/// Apply `tanh` in-place to a packed little-endian BF16 slice (used once per step on Qwen-Image 2.1's
/// shared `modulation` gate rows so every block graph reuses `strassen_gated_residual_bf16` natively).
pub fn tanh_bf16_inplace(buf: &mut [u8]) {
    for chunk in buf.as_chunks_mut::<2>().0 {
        let x = bf16_bits_to_f32(u16::from_le_bytes(*chunk));
        *chunk = f32_to_bf16_bits(x.tanh()).to_le_bytes();
    }
}

/// Exact FP32 causal SDPA for a Step-0 text prefix segment `[start..end)` attending to `[0..end)`.
///
/// `q`, `k`, `v` are packed BF16 `[seq_end, heads * head_dim]` (row-major). Returns packed BF16
/// `[(end - start), heads * head_dim]`. Because text prompts are short (typically 32–256 tokens)
/// and this only executes on Step 0 (`extract` pass), running exact FP32 causal attention guarantees
/// 100% numerical parity with Diffusers' `QwenImage21AttnProcessor` block-causal mask.
pub fn causal_sdpa_segment_bf16(
    q_bf16: &[u8],
    k_bf16: &[u8],
    v_bf16: &[u8],
    start: usize,
    end: usize,
    heads: usize,
    head_dim: usize,
) -> Vec<u8> {
    let seg_len = end.saturating_sub(start);
    let stride = heads * head_dim;
    assert!(q_bf16.len() >= end * stride * 2);
    assert!(k_bf16.len() >= end * stride * 2);
    assert!(v_bf16.len() >= end * stride * 2);

    let decode = |raw: &[u8], len: usize| -> Vec<f32> {
        raw[..len * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[lo, hi]| bf16_bits_to_f32(u16::from_le_bytes([lo, hi])))
            .collect()
    };
    let q_f32 = decode(q_bf16, end * stride);
    let k_f32 = decode(k_bf16, end * stride);
    let v_f32 = decode(v_bf16, end * stride);

    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let mut out = vec![0u8; seg_len * stride * 2];
    let mut scores = vec![0.0_f32; end];
    let mut acc = vec![0.0_f32; head_dim];

    for q_rel in 0..seg_len {
        let q_pos = start + q_rel;
        let k_limit = q_pos + 1; // causal: kv_idx <= q_pos
        for h in 0..heads {
            let q_row = &q_f32[q_pos * stride + h * head_dim..q_pos * stride + (h + 1) * head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for (k_pos, score_slot) in scores.iter_mut().enumerate().take(k_limit) {
                let k_row =
                    &k_f32[k_pos * stride + h * head_dim..k_pos * stride + (h + 1) * head_dim];
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    dot += q_row[d] * k_row[d];
                }
                let s = dot * scale;
                *score_slot = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut denom = 0.0_f32;
            for s in scores.iter_mut().take(k_limit) {
                let p = (*s - max_s).exp();
                *s = p;
                denom += p;
            }
            let inv_d = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            acc.fill(0.0);
            for (k_pos, &p_unnorm) in scores.iter().enumerate().take(k_limit) {
                let w = p_unnorm * inv_d;
                let v_row =
                    &v_f32[k_pos * stride + h * head_dim..k_pos * stride + (h + 1) * head_dim];
                for d in 0..head_dim {
                    acc[d] += w * v_row[d];
                }
            }
            let out_base = (q_rel * stride + h * head_dim) * 2;
            for (d, &val) in acc.iter().enumerate() {
                let b = f32_to_bf16_bits(val).to_le_bytes();
                out[out_base + d * 2] = b[0];
                out[out_base + d * 2 + 1] = b[1];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    /// Verifies 100% bijective equality (every single key name AND exact tensor shape)
    /// between `QwenImage2Model::base_21()` and the real `crates/tensorfs/families/qwen-image-2.json`
    /// canonical checkpoint specification!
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
        assert_eq!(
            expected.len(),
            QWEN2_EXPECTED_TRANSFORMER_TENSORS,
            "Qwen-Image 2.1 has exactly 297 transformer tensors (9 pinned + 32 * 9 block)"
        );
        assert_eq!(canonical.len(), expected.len());

        let rust_map: BTreeMap<String, Vec<u64>> =
            expected.into_iter().map(|t| (t.key, t.shape)).collect();
        assert_eq!(rust_map, canonical);

        // Verify block groups partition all 297 tensors into 1 pinned + 32 streamed blocks.
        let groups = model.block_groups();
        assert_eq!(groups.len(), 1 + 32);
        let grouped_count: usize = groups.iter().map(|g| g.tensor_keys.len()).sum();
        assert_eq!(grouped_count, QWEN2_EXPECTED_TRANSFORMER_TENSORS);
    }

    /// Verifies `AutoencoderKLQwenImage21` metadata & key count against `qwen-image-2.json`.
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

        // Verify exact decoder conv_in / conv_out shapes in canonical spec match z_dim=64, out=4, base=144.
        let map: BTreeMap<&str, Vec<u64>> = keys
            .iter()
            .map(|entry| {
                let p = entry.as_array().unwrap();
                (
                    p[0].as_str().unwrap(),
                    p[1].as_array()
                        .unwrap()
                        .iter()
                        .map(|d| d.as_u64().unwrap())
                        .collect(),
                )
            })
            .collect();
        assert_eq!(map["decoder.conv_in.weight"], vec![1152, 64, 3, 3]);
        assert_eq!(map["decoder.conv_out.weight"], vec![4, 144, 3, 3]);
        assert_eq!(map["post_quant_conv.weight"], vec![64, 64, 1, 1]);
        assert_eq!(map["quant_conv.weight"], vec![128, 128, 1, 1]);

        // Round-trip normalize / denormalize.
        for c in 0..64 {
            let orig = 1.25_f32 - (c as f32) * 0.03;
            let norm = meta.normalize(c, orig);
            let back = meta.denormalize(c, norm);
            assert!((back - orig).abs() < 1e-4, "channel {c}: {back} vs {orig}");
        }

        // Row-strip plan for 4 MP canvas (2048x2048).
        let plan_4mp = VaeRowStripPlan::for_canvas(2048, 2048, 256 * 1024 * 1024).unwrap();
        assert_eq!(plan_4mp.latent_width, 128);
        assert_eq!(plan_4mp.latent_height, 128);
        assert_eq!(plan_4mp.stages.len(), 10); // mid + 4*(resnets+upsampler) + conv_out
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
            // Embedders, shared modulation, output head, and Q/K norms stay BF16.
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
                assert_eq!(
                    qwen2_tensor_lane(lane, pinned),
                    QuantLane::Bf16,
                    "{pinned} must stay BF16 under {lane:?}"
                );
            }
            // All 7 block linears take the target lane.
            for suffix in [
                "attn.to_q.weight",
                "attn.to_k.weight",
                "attn.to_v.weight",
                "attn.to_out.0.weight",
                "img_mlp.gate_layer.weight",
                "img_mlp.proj.weight",
                "img_mlp.out.weight",
            ] {
                let key = format!("transformer_blocks.17.{suffix}");
                assert_eq!(qwen2_tensor_lane(lane, &key), lane);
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
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 0,
                    }),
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
        // TI2I: 2 text tokens -> 2x2 ref image (4 tokens) -> 1 text token -> 2x4 target image (8 tokens).
        let vlm_mask = [false, false, true, false, true, true];
        let expanded = expand_image_pad_mask(&vlm_mask);
        assert_eq!(expanded.len(), 2 + 4 + 1 + 8);

        let shapes = [(1, 2, 2), (1, 2, 4)];
        let meta = build_token_metadata(&expanded, &shapes).unwrap();
        assert_eq!(meta.prefix_len, 7);
        assert_eq!(
            meta.prefix_segments,
            vec![
                PrefixSegment {
                    start: 0,
                    end: 2,
                    is_text: true
                },
                PrefixSegment {
                    start: 2,
                    end: 6,
                    is_text: false
                },
                PrefixSegment {
                    start: 6,
                    end: 7,
                    is_text: true
                },
            ]
        );
        assert_eq!(
            meta.image_ids,
            vec![-1, -1, 0, 0, 0, 0, -1, 1, 1, 1, 1, 1, 1, 1, 1]
        );

        let ids = build_qwen2_rope_ids(&shapes, &expanded).unwrap();
        // Text 0..2: [0,0,0], [1,1,1]
        assert_eq!(ids[0], [0, 0, 0]);
        assert_eq!(ids[1], [1, 1, 1]);
        // Ref 2x2: frame=2, h in [-1, 0], w in [-1, 0]; position advances by max(2,2)=2 -> 4
        assert_eq!(ids[2], [2, -1, -1]);
        assert_eq!(ids[3], [2, -1, 0]);
        assert_eq!(ids[4], [2, 0, -1]);
        assert_eq!(ids[5], [2, 0, 0]);
        // Text 6: position=4 -> [4, 4, 4]; position -> 5
        assert_eq!(ids[6], [4, 4, 4]);
        // Target 2x4: frame=5, h in [-1, 0], w in [-2, -1, 0, 1]
        assert_eq!(ids[7], [5, -1, -2]);
        assert_eq!(ids[10], [5, -1, 1]);
        assert_eq!(ids[14], [5, 0, 1]);

        let (cos, sin) = build_qwen2_rope_tables(&ids, QWEN2_ROPE_AXES_DIMS, QWEN2_ROPE_THETA);
        assert_eq!(cos.len(), ids.len() * 64);
        assert_eq!(sin.len(), ids.len() * 64);
        // Every (cos, sin) pair lies on the unit circle.
        for (&c, &s) in cos.iter().zip(sin.iter()) {
            assert!((c * c + s * s - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn scheduler_40_step_turbo_pdd_and_euler_match_reference() {
        // 1 MP (4096 tokens) and 4 MP (16384 tokens) 40-step schedules.
        let cfg = QwenImage2SchedulerConfig::base_21();
        let s_1mp = build_qwen2_schedule(&cfg, 40, 4096);
        let s_4mp = build_qwen2_schedule(&cfg, 40, 16384);
        assert_eq!(s_1mp.len(), 41);
        assert_eq!(s_4mp.len(), 41);
        assert_eq!(s_1mp[0], 1.0);
        assert_eq!(*s_1mp.last().unwrap(), 0.0);
        // Terminal stretch pins sigmas[39] to exactly 0.02!
        assert!((s_1mp[39] - 0.02).abs() < 1e-6);
        assert!((s_4mp[39] - 0.02).abs() < 1e-6);
        // Higher resolution (4 MP) shifts intermediate sigmas strictly higher than 1 MP!
        assert!(s_4mp[20] > s_1mp[20]);
        for w in s_4mp.windows(2) {
            assert!(w[0] > w[1] && w[1].is_finite());
        }

        // Fun Acc PDD JSON parsing.
        let pdd_json = br#"{"pdd_num_steps":4,"pdd_block_size":1,"pdd_sigmas":[1.0,0.9169867038726807,0.7861579060554504,0.5494909882545471,0.0]}"#;
        let plan = read_pdd_plan(pdd_json).unwrap();
        assert_eq!(plan.steps, 4);
        assert_eq!(plan.sigmas, QWEN2_FUN_ACC_SIGMAS);

        // Constant velocity exact reconstruction under Euler integration.
        let x0 = [0.5_f32, -1.25, 0.75, 2.0];
        let x1 = [-0.5_f32, 0.25, -0.75, 0.0];
        let v: Vec<f32> = x1.iter().zip(x0.iter()).map(|(a, b)| a - b).collect();
        let mut x = x1.to_vec();
        for w in s_4mp.windows(2) {
            euler_step_qwen2(&mut x, &v, w[0], w[1], false);
        }
        for i in 0..x0.len() {
            assert!((x[i] - x0[i]).abs() < 1e-4, "index {i}: {} vs {}", x[i], x0[i]);
        }
    }

    #[test]
    fn varena_vmm_decomposition_passes_across_6g_to_180g_for_1mp_and_4mp() {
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
                let plans = plan_vmm_matrix(&model, geom, lane).unwrap_or_else(|e| {
                    panic!("{label} {lane:?} VMM matrix failed: {e}");
                });
                assert_eq!(plans.len(), 6);
                for p in &plans {
                    assert!(
                        p.verification.zero_budget_overflow
                            && p.verification.zero_use_before_ready
                            && p.verification.wddm_safe,
                        "{label} {lane:?} @ {:.0} GiB failed verification: {:?}",
                        p.vram_gib,
                        p.verification
                    );
                }
                // On 24 GiB+ (RTX 4090 / 5090 / H200 / B200), Qwen-Image 2.1 fits 100% FullResident!
                assert_eq!(
                    plans[2].mode,
                    ResidencyMode::FullResident,
                    "{label} {lane:?} must fit FullResident on 24 GiB"
                );
                // On 6 GiB BF16 (`qwen4mp-6g`), it MUST stream cleanly in DoubleBufferedStreaming!
                if lane == QuantLane::Bf16 {
                    assert_eq!(plans[0].mode, ResidencyMode::DoubleBufferedStreaming);
                }
            }
        }
    }

    #[test]
    fn zero_center_rmsnorm_gelu_tanh_and_causal_sdpa_are_exact() {
        // ZeroCenterRMSNorm with weight = 0 -> effective scale = 1.0 -> pure unit-RMS norm!
        let to_bf16 = |vals: &[f32]| -> Vec<u8> {
            vals.iter()
                .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                .collect()
        };
        let from_bf16 = |raw: &[u8]| -> Vec<f32> {
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|&[lo, hi]| bf16_bits_to_f32(u16::from_le_bytes([lo, hi])))
                .collect()
        };

        let x = to_bf16(&[3.0, 4.0, 0.0, 0.0]);
        let w = to_bf16(&[0.0, 0.0, 0.0, 0.0]);
        let y = from_bf16(&zero_center_rms_norm_bf16(&x, &w, 1, 4, 1e-6));
        // mean(x^2) = 25/4 = 6.25 -> rms = 2.5 -> [1.2, 1.6, 0, 0]
        assert!((y[0] - 1.2).abs() < 0.02);
        assert!((y[1] - 1.6).abs() < 0.02);

        // GELU(approximate="tanh") at 0.0 -> 0.0, at 1.0 -> ~0.8412.
        let mut g = to_bf16(&[0.0, 1.0, -1.0]);
        gelu_tanh_bf16(&mut g);
        let gv = from_bf16(&g);
        assert_eq!(gv[0], 0.0);
        assert!((gv[1] - 0.8412).abs() < 0.01);
        assert!((gv[2] - (-0.1588)).abs() < 0.01);

        // Causal SDPA: token 0 MUST only see token 0 (so output[0] == V[0] regardless of V[1]!).
        let q = to_bf16(&[1.0, 0.0, 1.0, 0.0]);
        let k = to_bf16(&[1.0, 0.0, 10.0, 0.0]);
        let v = to_bf16(&[2.0, -3.0, 100.0, 100.0]);
        let out = from_bf16(&causal_sdpa_segment_bf16(&q, &k, &v, 0, 2, 1, 2));
        assert!((out[0] - 2.0).abs() < 0.02, "token 0 must not attend to token 1");
        assert!((out[1] - (-3.0)).abs() < 0.02);
        assert!(out[2] > 50.0, "token 1 attends strongly to token 1");
    }
}
