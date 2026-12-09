//! Complete LTX-2.5 22B asymmetric dual-stream audio-video DiT (`LTX2VideoTransformer3DModel`),
//! matching `packages/ltx-2.5/ltx_2_5/{model,frames,quantize}.py`, Diffusers 0.43.0
//! `transformer_ltx2.py`, and `crates/tensorfs/families/ltx-2-5.json` 100% accurately.
//!
//! Architecture summary (`LTX-2.5 22B` — Distilled & Dev):
//! - **Video stream**: hidden dim `4096` (`32` heads × `128` head_dim), GELU-tanh FFN `16384`
//!   (`ff_bias = false`), gated attention (`to_gate_logits` `[32, 4096]`), 9-param AdaLN-Single
//!   (`scale_shift_table [9, 4096]`) + 2-param prompt AdaLN (`prompt_scale_shift_table [2, 4096]`),
//!   optional `keyframes_abs_pos_embedding [1, 4096]`.
//! - **Audio stream**: hidden dim `2048` (`32` heads × `64` head_dim), GELU-tanh FFN `8192`
//!   (`audio_ff_bias = true`), gated attention (`to_gate_logits` `[32, 2048]`), 9-param AdaLN-Single
//!   (`audio_scale_shift_table [9, 2048]`) + 2-param prompt AdaLN (`audio_prompt_scale_shift_table [2, 2048]`).
//! - **Bidirectional AV cross-modal attention**: `audio_to_video_attn` (`Q=video[4096] -> 2048`,
//!   `KV=audio[2048]`, `32 × 64`, `out -> 4096`) and `video_to_audio_attn` (`Q=audio[2048]`,
//!   `KV=video[4096] -> 2048`, `32 × 64`, `out -> 2048`), with 5-param per-block cross-modal
//!   scale/shift/gate tables (`video_a2v_cross_attn_scale_shift_table [5, 4096]`,
//!   `audio_a2v_cross_attn_scale_shift_table [5, 2048]`).
//! - **Block count & tensor manifest**: `48` dual-stream blocks (`transformer_blocks.0..47`,
//!   `84` tensors each = `4032` tensors) + `59` pinned shared tensors = **`4091` tensors total**.
//! - **RoPE**: 3D fractional video split RoPE `(t, h, w)` with causal offset `1`, 1D fractional
//!   audio split RoPE (`25` latents/sec), and 1D temporal cross-modal split RoPE (`dim = 2048`),
//!   all computed in IEEE `f64` (`theta = 10000.0`).
//! - **Per-frame modulation (`se-173`)**: video modulation runs once per latent frame (`F` rows
//!   instead of `F * H * W` tokens), eliminating multi-GiB per-token modulation blowup on I2V/Retake.

#![deny(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod runner;

use ember_dit::graph::{
    BlockGraphSpec, BlockStreamSchedule, ScheduleVerification, VmmBudget,
    build_block_stream_schedule, verify_schedule,
};
use ember_dit::models::{
    BlockGroupKind, BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor, ModelFamily,
};
use ember_dit::scheduler::rational_time_shift;
use ember_kernels::{BlockKernelOp, QuantLane};
use serde::{Deserialize, Serialize};
use tensorfs::format::Component;

/// Default LTX-2.5 playback frame rate (`packages/ltx-2.5/ltx_2_5/model.py::FPS`).
pub const LTX25_FPS: f64 = 24.0;
/// Video VAE temporal stride (causal `8k + 1` pixel frames -> `k + 1` latent frames).
pub const LTX25_VAE_TEMPORAL_STRIDE: u32 = 8;
/// Video VAE spatial stride (pixels per latent pixel; patch size = 1).
pub const LTX25_VAE_SPATIAL_STRIDE: u32 = 32;
/// Audio VAE internal sample rate in Hz.
pub const LTX25_AUDIO_SAMPLE_RATE: u32 = 16_000;
/// Audio VAE mel hop length in samples.
pub const LTX25_AUDIO_HOP_LENGTH: u32 = 160;
/// Audio VAE temporal compression stride (`16000 / 160 / 4 = 25` audio latents/sec).
pub const LTX25_AUDIO_TEMPORAL_STRIDE: u32 = 4;
/// Audio latent frames per second (`25.0`).
pub const LTX25_AUDIO_LATENTS_PER_SEC: f64 = 25.0;
/// Default LTX-2.5 RoPE base frequency (`theta`).
pub const LTX25_ROPE_THETA: f64 = 10_000.0;
/// Causal temporal offset for first-frame single-pixel-frame VAE compression.
pub const LTX25_CAUSAL_OFFSET: u32 = 1;
/// Timestep scale multiplier passed to sinusoidal embeddings (`sigma * 1000.0`).
pub const LTX25_TIMESTEP_SCALE: f64 = 1000.0;
/// Exact 8-step distilled stage-1 sigma schedule (`packages/ltx-2.5/ltx_2_5/model.py::SIGMAS`).
pub const LTX25_DISTILLED_SIGMAS: [f64; 8] = [
    1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875,
];
/// Exact 3-step distilled stage-2 spatial refinement sigmas (`SIGMAS[-3:]`).
pub const LTX25_REFINE_SIGMAS: [f64; 3] = [0.909375, 0.725, 0.421875];
/// Ancestral noise seed offset for retake/extend stage 1 (`ANCESTRAL_NOISE_SEED_OFFSET`).
pub const LTX25_ANCESTRAL_SEED_OFFSET: u64 = 10_000;
/// Canonical tensor count of the LTX-2.5 22B transformer component (`59 + 48 * 84 = 4091`).
pub const LTX25_TRANSFORMER_TENSOR_COUNT: usize = 4091;
/// Number of pinned shared non-block tensors in LTX-2.5 22B.
pub const LTX25_PINNED_TENSOR_COUNT: usize = 59;
/// Number of tensors per dual-stream audio-video transformer block.
pub const LTX25_TENSORS_PER_BLOCK: usize = 84;
/// Standard GPU VRAM tiers (in GiB) validated for `varena` block-group decomposition.
pub const LTX25_GPU_TIERS_GIB: [f64; 6] = [6.0, 8.0, 24.0, 32.0, 141.0, 180.0];

/// Typed error surface for `ltx-2-5`.
#[derive(Debug, thiserror::Error)]
pub enum Ltx25Error {
    #[error("invalid LTX-2.5 configuration: {0}")]
    Config(String),
    #[error("invalid LTX-2.5 latent grid: {0}")]
    Grid(String),
    #[error("ember-dit error: {0}")]
    Dit(#[from] ember_dit::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Crate-wide result alias for `ltx-2-5`.
pub type Result<T> = std::result::Result<T, Ltx25Error>;

/// Expected tensor declaration in an LTX-2.5 `cozytensors/1` transformer component.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ltx25ExpectedTensor {
    pub key: String,
    pub shape: Vec<u64>,
    pub quantizable: bool,
    pub optional: bool,
}

/// Whether a weight group stays permanently resident or streams per-block via `varena` VMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ltx25BlockGroupKind {
    PinnedShared,
    StreamedBlock,
}

/// Logical grouping of LTX-2.5 tensors into a `varena` `Region`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ltx25BlockGroup {
    pub name: String,
    pub kind: Ltx25BlockGroupKind,
    pub tensor_keys: Vec<String>,
}

/// RoPE packing convention (`LTX-2.5` uses `"split"`; legacy LTX-2.0 used `"interleaved"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ltx25RopeType {
    Split,
    Interleaved,
}

/// LTX-2.5 checkpoint variant classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Ltx25Variant {
    /// Canonical LTX-2.5 22B Audio-Video DiT (48 layers, 4096 video / 2048 audio, 4091 tensors).
    Ltx25_22B,
    /// Custom LTX-2.x-compatible geometry inferred directly from component config/tensors.
    Custom,
}

/// Exact structural hyperparameters of an `LTX2VideoTransformer3DModel` (Diffusers 0.43.0).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ltx25Config {
    pub variant: Ltx25Variant,
    // Video stream
    pub in_channels: u64,
    pub out_channels: u64,
    pub patch_size: u32,
    pub patch_size_t: u32,
    pub num_attention_heads: u64,
    pub attention_head_dim: u64,
    pub cross_attention_dim: u64,
    pub vae_scale_factors: [u32; 3],
    pub pos_embed_max_pos: u32,
    pub base_height: u32,
    pub base_width: u32,
    pub gated_attn: bool,
    pub cross_attn_mod: bool,
    pub ff_bias: bool,
    // Audio stream
    pub audio_in_channels: u64,
    pub audio_out_channels: u64,
    pub audio_patch_size: u32,
    pub audio_patch_size_t: u32,
    pub audio_num_attention_heads: u64,
    pub audio_attention_head_dim: u64,
    pub audio_cross_attention_dim: u64,
    pub audio_scale_factor: u32,
    pub audio_pos_embed_max_pos: u32,
    pub audio_sampling_rate: u32,
    pub audio_hop_length: u32,
    pub audio_gated_attn: bool,
    pub audio_cross_attn_mod: bool,
    pub audio_ff_bias: bool,
    // Shared
    pub num_layers: usize,
    pub timestep_embed_dim: u64,
    pub mlp_ratio: u64,
    pub attention_bias: bool,
    pub attention_out_bias: bool,
    pub rope_theta: f64,
    pub rope_double_precision: bool,
    pub causal_offset: u32,
    pub timestep_scale_multiplier: f64,
    pub cross_attn_timestep_scale_multiplier: f64,
    pub rope_type: Ltx25RopeType,
    pub use_prompt_embeddings: bool,
    pub use_prompt_adaln_single: bool,
    pub use_keyframes_abs_pos_embedding: bool,
    pub norm_eps: f32,
}

impl Ltx25Config {
    /// Exact LTX-2.5 22B configuration matching `crates/tensorfs/families/ltx-2-5.json`
    /// and Diffusers `get_ltx2_transformer_config("2.5")`.
    pub fn ltx25_22b() -> Self {
        Self {
            variant: Ltx25Variant::Ltx25_22B,
            in_channels: 128,
            out_channels: 128,
            patch_size: 1,
            patch_size_t: 1,
            num_attention_heads: 32,
            attention_head_dim: 128,
            cross_attention_dim: 4096,
            vae_scale_factors: [8, 32, 32],
            pos_embed_max_pos: 20,
            base_height: 2048,
            base_width: 2048,
            gated_attn: true,
            cross_attn_mod: true,
            ff_bias: false,
            audio_in_channels: 128,
            audio_out_channels: 128,
            audio_patch_size: 1,
            audio_patch_size_t: 1,
            audio_num_attention_heads: 32,
            audio_attention_head_dim: 64,
            audio_cross_attention_dim: 2048,
            audio_scale_factor: 4,
            audio_pos_embed_max_pos: 20,
            audio_sampling_rate: 16_000,
            audio_hop_length: 160,
            audio_gated_attn: true,
            audio_cross_attn_mod: true,
            audio_ff_bias: true,
            num_layers: 48,
            timestep_embed_dim: 256,
            mlp_ratio: 4,
            attention_bias: true,
            attention_out_bias: true,
            rope_theta: LTX25_ROPE_THETA,
            rope_double_precision: true,
            causal_offset: LTX25_CAUSAL_OFFSET,
            timestep_scale_multiplier: LTX25_TIMESTEP_SCALE,
            cross_attn_timestep_scale_multiplier: LTX25_TIMESTEP_SCALE,
            rope_type: Ltx25RopeType::Split,
            use_prompt_embeddings: false,
            use_prompt_adaln_single: true,
            use_keyframes_abs_pos_embedding: true,
            norm_eps: 1e-6,
        }
    }

    /// Video stream hidden dimension (`num_attention_heads * attention_head_dim`, `4096` on 22B).
    #[inline]
    pub fn video_dim(&self) -> u64 {
        self.num_attention_heads * self.attention_head_dim
    }

    /// Audio stream hidden dimension (`audio_num_attention_heads * audio_attention_head_dim`, `2048` on 22B).
    #[inline]
    pub fn audio_dim(&self) -> u64 {
        self.audio_num_attention_heads * self.audio_attention_head_dim
    }

    /// Video FFN intermediate dimension (`video_dim * mlp_ratio`, `16384` on 22B).
    #[inline]
    pub fn video_ff_dim(&self) -> u64 {
        self.video_dim() * self.mlp_ratio
    }

    /// Audio FFN intermediate dimension (`audio_dim * mlp_ratio`, `8192` on 22B).
    #[inline]
    pub fn audio_ff_dim(&self) -> u64 {
        self.audio_dim() * self.mlp_ratio
    }

    /// Video AdaLN-Single parameter count (`9` when `cross_attn_mod`, else `6`).
    #[inline]
    pub fn video_mod_params(&self) -> u64 {
        if self.cross_attn_mod { 9 } else { 6 }
    }

    /// Audio AdaLN-Single parameter count (`9` when `audio_cross_attn_mod`, else `6`).
    #[inline]
    pub fn audio_mod_params(&self) -> u64 {
        if self.audio_cross_attn_mod { 9 } else { 6 }
    }

    /// Whether prompt cross-attention modulation tables exist (`cross_attn_mod || audio_cross_attn_mod`).
    #[inline]
    pub fn prompt_modulation(&self) -> bool {
        self.cross_attn_mod || self.audio_cross_attn_mod
    }

    /// Cross-attention gate timestep scale factor (`cross_attn_timestep_scale_multiplier / timestep_scale_multiplier`).
    #[inline]
    pub fn cross_attn_gate_scale_factor(&self) -> f64 {
        if self.timestep_scale_multiplier == 0.0 {
            1.0
        } else {
            self.cross_attn_timestep_scale_multiplier / self.timestep_scale_multiplier
        }
    }

    fn matches_22b_architecture(&self) -> bool {
        let canon = Self::ltx25_22b();
        self.in_channels == canon.in_channels
            && self.out_channels == canon.out_channels
            && self.num_attention_heads == canon.num_attention_heads
            && self.attention_head_dim == canon.attention_head_dim
            && self.cross_attention_dim == canon.cross_attention_dim
            && self.audio_in_channels == canon.audio_in_channels
            && self.audio_out_channels == canon.audio_out_channels
            && self.audio_num_attention_heads == canon.audio_num_attention_heads
            && self.audio_attention_head_dim == canon.audio_attention_head_dim
            && self.audio_cross_attention_dim == canon.audio_cross_attention_dim
            && self.num_layers == canon.num_layers
            && self.gated_attn == canon.gated_attn
            && self.cross_attn_mod == canon.cross_attn_mod
            && self.audio_gated_attn == canon.audio_gated_attn
            && self.audio_cross_attn_mod == canon.audio_cross_attn_mod
            && self.ff_bias == canon.ff_bias
            && self.audio_ff_bias == canon.audio_ff_bias
            && self.use_prompt_adaln_single == canon.use_prompt_adaln_single
            && self.use_keyframes_abs_pos_embedding == canon.use_keyframes_abs_pos_embedding
    }

    /// Infer exact `Ltx25Config` from a real `tensorfs::format::Component` (reads Diffusers
    /// JSON `config` when present and reconciles against exact tensor shapes regardless of order).
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::ltx25_22b();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));

        let get_u64 = |key: &str| json.get(key).and_then(serde_json::Value::as_u64);
        let get_f64 = |key: &str| json.get(key).and_then(serde_json::Value::as_f64);
        let get_bool = |key: &str| json.get(key).and_then(serde_json::Value::as_bool);
        let get_str = |key: &str| json.get(key).and_then(serde_json::Value::as_str);

        let mut max_block: Option<usize> = None;
        let mut proj_in_video_dim: Option<u64> = None;
        let mut proj_in_audio_dim: Option<u64> = None;
        let mut video_gate_heads: Option<u64> = None;
        let mut audio_gate_heads: Option<u64> = None;
        let mut has_ff_bias = false;
        let mut has_audio_ff_bias = false;
        let mut has_prompt_adaln = false;
        let mut has_keyframes_emb = false;
        let mut has_video_gate = false;
        let mut has_audio_gate = false;
        let mut video_table_rows: Option<u64> = None;
        let mut audio_table_rows: Option<u64> = None;
        let mut proj_out_c: Option<u64> = None;
        let mut audio_proj_out_c: Option<u64> = None;

        for t in &component.tensors {
            if let Some(rest) = t.key.strip_prefix("transformer_blocks.")
                && let Some((idx_str, _)) = rest.split_once('.')
                && let Ok(idx) = idx_str.parse::<usize>()
            {
                max_block = Some(max_block.map_or(idx, |m| m.max(idx)));
            }
            match t.key.as_str() {
                "proj_in.weight" if t.shape.len() == 2 => {
                    proj_in_video_dim = Some(t.shape[0]);
                    cfg.in_channels = t.shape[1];
                    cfg.out_channels = t.shape[1];
                }
                "proj_out.weight" if t.shape.len() == 2 => {
                    proj_out_c = Some(t.shape[0]);
                }
                "audio_proj_in.weight" if t.shape.len() == 2 => {
                    proj_in_audio_dim = Some(t.shape[0]);
                    cfg.audio_in_channels = t.shape[1];
                    cfg.audio_out_channels = t.shape[1];
                }
                "audio_proj_out.weight" if t.shape.len() == 2 => {
                    audio_proj_out_c = Some(t.shape[0]);
                }
                "time_embed.emb.timestep_embedder.linear_1.weight" if t.shape.len() == 2 => {
                    cfg.timestep_embed_dim = t.shape[1];
                }
                "prompt_adaln.linear.weight" => {
                    has_prompt_adaln = true;
                }
                "keyframes_abs_pos_embedding" => {
                    has_keyframes_emb = true;
                }
                "transformer_blocks.0.attn1.to_gate_logits.weight" if t.shape.len() == 2 => {
                    has_video_gate = true;
                    video_gate_heads = Some(t.shape[0]);
                }
                "transformer_blocks.0.audio_attn1.to_gate_logits.weight" if t.shape.len() == 2 => {
                    has_audio_gate = true;
                    audio_gate_heads = Some(t.shape[0]);
                }
                "transformer_blocks.0.attn2.to_k.weight" if t.shape.len() == 2 => {
                    cfg.cross_attention_dim = t.shape[1];
                }
                "transformer_blocks.0.audio_attn2.to_k.weight" if t.shape.len() == 2 => {
                    cfg.audio_cross_attention_dim = t.shape[1];
                }
                "transformer_blocks.0.scale_shift_table" if t.shape.len() == 2 => {
                    video_table_rows = Some(t.shape[0]);
                }
                "transformer_blocks.0.audio_scale_shift_table" if t.shape.len() == 2 => {
                    audio_table_rows = Some(t.shape[0]);
                }
                "transformer_blocks.0.ff.net.0.proj.weight" if t.shape.len() == 2 => {
                    if let Some(ratio) = t.shape[0].checked_div(t.shape[1])
                        && ratio * t.shape[1] == t.shape[0]
                    {
                        cfg.mlp_ratio = ratio;
                    }
                }
                "transformer_blocks.0.ff.net.0.proj.bias" => {
                    has_ff_bias = true;
                }
                "transformer_blocks.0.audio_ff.net.0.proj.bias" => {
                    has_audio_ff_bias = true;
                }
                _ => {}
            }
        }

        if let Some(v) = get_u64("in_channels") {
            cfg.in_channels = v;
        }
        if let Some(v) = get_u64("out_channels") {
            cfg.out_channels = v;
        } else if let Some(v) = proj_out_c {
            cfg.out_channels = v;
        }
        if let Some(v) = get_u64("audio_in_channels") {
            cfg.audio_in_channels = v;
        }
        if let Some(v) = get_u64("audio_out_channels") {
            cfg.audio_out_channels = v;
        } else if let Some(v) = audio_proj_out_c {
            cfg.audio_out_channels = v;
        }
        if let Some(v) = get_u64("patch_size") {
            cfg.patch_size = v as u32;
        }
        if let Some(v) = get_u64("patch_size_t") {
            cfg.patch_size_t = v as u32;
        }
        if let Some(v) = get_u64("audio_patch_size") {
            cfg.audio_patch_size = v as u32;
        }
        if let Some(v) = get_u64("audio_patch_size_t") {
            cfg.audio_patch_size_t = v as u32;
        }
        if let Some(v) = get_u64("num_attention_heads") {
            cfg.num_attention_heads = v;
        } else if let Some(h) = video_gate_heads {
            cfg.num_attention_heads = h;
        }
        if let Some(v) = get_u64("attention_head_dim") {
            cfg.attention_head_dim = v;
        } else if let Some(vdim) = proj_in_video_dim {
            if cfg.num_attention_heads == 0 || vdim % cfg.num_attention_heads != 0 {
                return Err(Ltx25Error::Config(format!(
                    "video proj_in dim ({vdim}) not divisible by num_attention_heads ({})",
                    cfg.num_attention_heads
                )));
            }
            cfg.attention_head_dim = vdim / cfg.num_attention_heads;
        }
        if let Some(v) = get_u64("audio_num_attention_heads") {
            cfg.audio_num_attention_heads = v;
        } else if let Some(h) = audio_gate_heads {
            cfg.audio_num_attention_heads = h;
        }
        if let Some(v) = get_u64("audio_attention_head_dim") {
            cfg.audio_attention_head_dim = v;
        } else if let Some(adim) = proj_in_audio_dim {
            if cfg.audio_num_attention_heads == 0 || adim % cfg.audio_num_attention_heads != 0 {
                return Err(Ltx25Error::Config(format!(
                    "audio proj_in dim ({adim}) not divisible by audio_num_attention_heads ({})",
                    cfg.audio_num_attention_heads
                )));
            }
            cfg.audio_attention_head_dim = adim / cfg.audio_num_attention_heads;
        }
        if let Some(v) = get_u64("cross_attention_dim") {
            cfg.cross_attention_dim = v;
        }
        if let Some(v) = get_u64("audio_cross_attention_dim") {
            cfg.audio_cross_attention_dim = v;
        }
        if let Some(v) = get_u64("num_layers") {
            cfg.num_layers = v as usize;
        } else if let Some(m) = max_block {
            cfg.num_layers = m + 1;
        }
        if let Some(v) = get_u64("pos_embed_max_pos") {
            cfg.pos_embed_max_pos = v as u32;
        }
        if let Some(v) = get_u64("audio_pos_embed_max_pos") {
            cfg.audio_pos_embed_max_pos = v as u32;
        }
        if let Some(v) = get_u64("base_height") {
            cfg.base_height = v as u32;
        }
        if let Some(v) = get_u64("base_width") {
            cfg.base_width = v as u32;
        }
        if let Some(v) = get_u64("audio_sampling_rate") {
            cfg.audio_sampling_rate = v as u32;
        }
        if let Some(v) = get_u64("audio_hop_length") {
            cfg.audio_hop_length = v as u32;
        }
        if let Some(v) = get_u64("audio_scale_factor") {
            cfg.audio_scale_factor = v as u32;
        }
        if let Some(v) = get_u64("causal_offset") {
            cfg.causal_offset = v as u32;
        }
        if let Some(v) = get_f64("rope_theta") {
            cfg.rope_theta = v;
        }
        if let Some(v) = get_f64("timestep_scale_multiplier") {
            cfg.timestep_scale_multiplier = v;
        }
        if let Some(v) = get_f64("cross_attn_timestep_scale_multiplier") {
            cfg.cross_attn_timestep_scale_multiplier = v;
        }
        if let Some(v) = get_f64("norm_eps") {
            cfg.norm_eps = v as f32;
        }
        if let Some(arr) = json
            .get("vae_scale_factors")
            .and_then(serde_json::Value::as_array)
            && arr.len() == 3
            && let (Some(t), Some(h), Some(w)) = (
                arr[0].as_u64(),
                arr[1].as_u64(),
                arr[2].as_u64(),
            )
        {
            cfg.vae_scale_factors = [t as u32, h as u32, w as u32];
        }
        if let Some(s) = get_str("rope_type") {
            cfg.rope_type = match s {
                "split" => Ltx25RopeType::Split,
                "interleaved" => Ltx25RopeType::Interleaved,
                other => {
                    return Err(Ltx25Error::Config(format!(
                        "unsupported LTX-2.5 rope_type {other:?}"
                    )));
                }
            };
        }
        if let Some(v) = get_bool("gated_attn") {
            cfg.gated_attn = v;
        } else if !component.tensors.is_empty() {
            cfg.gated_attn = has_video_gate;
        }
        if let Some(v) = get_bool("audio_gated_attn") {
            cfg.audio_gated_attn = v;
        } else if !component.tensors.is_empty() {
            cfg.audio_gated_attn = has_audio_gate;
        }
        if let Some(v) = get_bool("cross_attn_mod") {
            cfg.cross_attn_mod = v;
        } else if let Some(rows) = video_table_rows {
            cfg.cross_attn_mod = rows >= 9;
        }
        if let Some(v) = get_bool("audio_cross_attn_mod") {
            cfg.audio_cross_attn_mod = v;
        } else if let Some(rows) = audio_table_rows {
            cfg.audio_cross_attn_mod = rows >= 9;
        }
        if let Some(v) = get_bool("ff_bias") {
            cfg.ff_bias = v;
        } else if !component.tensors.is_empty() {
            cfg.ff_bias = has_ff_bias;
        }
        if let Some(v) = get_bool("audio_ff_bias") {
            cfg.audio_ff_bias = v;
        } else if !component.tensors.is_empty() {
            cfg.audio_ff_bias = has_audio_ff_bias;
        }
        if let Some(v) = get_bool("use_prompt_adaln_single") {
            cfg.use_prompt_adaln_single = v;
        } else if !component.tensors.is_empty() {
            cfg.use_prompt_adaln_single = has_prompt_adaln;
        }
        if let Some(v) = get_bool("use_keyframes_abs_pos_embedding") {
            cfg.use_keyframes_abs_pos_embedding = v;
        } else if !component.tensors.is_empty() {
            cfg.use_keyframes_abs_pos_embedding = has_keyframes_emb;
        }
        if let Some(v) = get_bool("use_prompt_embeddings") {
            cfg.use_prompt_embeddings = v;
        }
        if let Some(v) = get_bool("rope_double_precision") {
            cfg.rope_double_precision = v;
        }

        if cfg.num_layers == 0 || cfg.video_dim() == 0 || cfg.audio_dim() == 0 {
            return Err(Ltx25Error::Config(
                "invalid LTX2VideoTransformer3DModel dimensions in checkpoint".into(),
            ));
        }

        cfg.variant = if cfg.matches_22b_architecture() {
            Ltx25Variant::Ltx25_22B
        } else {
            Ltx25Variant::Custom
        };
        Ok(cfg)
    }
}

/// Quick structural heuristic identifying an LTX-2.5 dual-stream audio-video transformer component.
pub fn looks_like_ltx25_component(component: &Component) -> bool {
    let has_audio_proj = component
        .tensors
        .iter()
        .any(|t| t.key == "audio_proj_in.weight");
    let has_a2v = component
        .tensors
        .iter()
        .any(|t| t.key == "transformer_blocks.0.audio_to_video_attn.to_q.weight");
    let has_v2a = component
        .tensors
        .iter()
        .any(|t| t.key == "transformer_blocks.0.video_to_audio_attn.to_q.weight");
    has_audio_proj && has_a2v && has_v2a
}

/// Exact LTX-2.5 quantization policy from `packages/ltx-2.5/ltx_2_5/quantize.py`:
///
/// Quantizes the 48 blocks' 6 attention projections (`to_q`, `to_k`, `to_v`, `to_out.0`) and
/// both feed-forwards (`ff.net.0.proj`, `ff.net.2`, `audio_ff.net.0.proj`, `audio_ff.net.2`).
/// Attention gates (`to_gate_logits`), QK RMSNorms, biases, scale-shift tables, patch/output
/// projections, keyframe embeddings, and all timestep/AdaLN embedders stay in `bf16`.
pub fn ltx25_tensor_lane(checkpoint_lane: QuantLane, key: &str) -> QuantLane {
    if !is_quantizable_ltx25_key(key) {
        return QuantLane::Bf16;
    }
    checkpoint_lane
}

/// Returns `true` iff `key` is in `packages/ltx-2.5/ltx_2_5/quantize.py`'s quantized include set.
pub fn is_quantizable_ltx25_key(key: &str) -> bool {
    let Some(rest) = key.strip_prefix("transformer_blocks.") else {
        return false;
    };
    let Some((_, suffix)) = rest.split_once('.') else {
        return false;
    };
    suffix.ends_with(".to_q.weight")
        || suffix.ends_with(".to_k.weight")
        || suffix.ends_with(".to_v.weight")
        || suffix.ends_with(".to_out.0.weight")
        || suffix == "ff.net.0.proj.weight"
        || suffix == "ff.net.2.weight"
        || suffix == "audio_ff.net.0.proj.weight"
        || suffix == "audio_ff.net.2.weight"
}

// ============================================================================
// Latent Grid Geometry (T2V / I2V / Retake)
// ============================================================================

/// Validated video + audio latent grid dimensions for LTX-2.5.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Ltx25LatentGrid {
    pub pixel_frames: u32,
    pub pixel_height: u32,
    pub pixel_width: u32,
    pub fps: f64,
    pub latent_frames: usize,
    pub latent_height: usize,
    pub latent_width: usize,
    pub audio_latent_frames: usize,
}

impl Ltx25LatentGrid {
    /// Validate and construct the exact causal `(F, H, W)` video + `L_audio` audio latent grid.
    ///
    /// Rules matching `packages/ltx-2.5/ltx_2_5/model.py` and Diffusers `LTX2Pipeline`:
    /// - `pixel_frames` must be `8k + 1` (`>= 1`).
    /// - `pixel_height` and `pixel_width` must be non-zero multiples of `32`.
    /// - `audio_latent_frames = round((pixel_frames / fps) * 16000 / 160 / 4) = round(pixel_frames / fps * 25)`.
    pub fn from_pixels(
        pixel_frames: u32,
        pixel_height: u32,
        pixel_width: u32,
        fps: f64,
    ) -> Result<Self> {
        if pixel_frames == 0 || !(pixel_frames - 1).is_multiple_of(LTX25_VAE_TEMPORAL_STRIDE) {
            return Err(Ltx25Error::Grid(format!(
                "pixel_frames ({pixel_frames}) must satisfy 8k + 1 (e.g. 9, 25, 49, 121, 241)"
            )));
        }
        if pixel_height == 0
            || pixel_width == 0
            || !pixel_height.is_multiple_of(LTX25_VAE_SPATIAL_STRIDE)
            || !pixel_width.is_multiple_of(LTX25_VAE_SPATIAL_STRIDE)
        {
            return Err(Ltx25Error::Grid(format!(
                "pixel_height ({pixel_height}) and pixel_width ({pixel_width}) must be non-zero multiples of {LTX25_VAE_SPATIAL_STRIDE}"
            )));
        }
        if !fps.is_finite() || fps <= 0.0 {
            return Err(Ltx25Error::Grid(format!("fps ({fps}) must be positive")));
        }
        let latent_frames = ((pixel_frames - 1) / LTX25_VAE_TEMPORAL_STRIDE + 1) as usize;
        let latent_height = (pixel_height / LTX25_VAE_SPATIAL_STRIDE) as usize;
        let latent_width = (pixel_width / LTX25_VAE_SPATIAL_STRIDE) as usize;
        let audio_latent_frames = audio_latent_frame_count(pixel_frames, fps).max(1);
        Ok(Self {
            pixel_frames,
            pixel_height,
            pixel_width,
            fps,
            latent_frames,
            latent_height,
            latent_width,
            audio_latent_frames,
        })
    }

    /// Snap an arbitrary requested frame count up to the nearest causal `8k + 1` grid point.
    pub fn snap_frames_up(frames: u32) -> u32 {
        let f = frames.max(1);
        let rem = (f - 1) % LTX25_VAE_TEMPORAL_STRIDE;
        if rem == 0 {
            f
        } else {
            f + (LTX25_VAE_TEMPORAL_STRIDE - rem)
        }
    }

    /// Spatial tokens per single latent frame (`latent_height * latent_width`).
    #[inline]
    pub fn tokens_per_frame(&self) -> usize {
        self.latent_height * self.latent_width
    }

    /// Total video tokens (`latent_frames * latent_height * latent_width`).
    #[inline]
    pub fn video_tokens(&self) -> usize {
        self.latent_frames * self.tokens_per_frame()
    }

    /// Total audio tokens (`audio_latent_frames`).
    #[inline]
    pub fn audio_tokens(&self) -> usize {
        self.audio_latent_frames
    }
}

/// Exact audio latent length formula from `packages/ltx-2.5/ltx_2_5/model.py`:
/// `round((pixel_frames / fps) * 16000 / 160 / 4)`.
pub fn audio_latent_frame_count(pixel_frames: u32, fps: f64) -> usize {
    let raw = (f64::from(pixel_frames) / fps) * LTX25_AUDIO_LATENTS_PER_SEC;
    raw.round().max(1.0) as usize
}

// ============================================================================
// Exact 3D Fractional Video RoPE + 1D Audio RoPE + 1D Cross-Modal RoPE
// ============================================================================

/// Per-token spatiotemporal patch bounds `[[t_start, t_end], [h_start, h_end], [w_start, w_end]]`
/// (time in seconds, height/width in pixel coordinates), matching
/// `LTX2AudioVideoRotaryPosEmbed.prepare_video_coords`.
pub fn prepare_video_coords(
    cfg: &Ltx25Config,
    num_frames: usize,
    height: usize,
    width: usize,
    fps: f64,
) -> Vec<[[f64; 2]; 3]> {
    let pt = cfg.patch_size_t as usize;
    let ps = cfg.patch_size as usize;
    let st = f64::from(cfg.vae_scale_factors[0]);
    let sh = f64::from(cfg.vae_scale_factors[1]);
    let sw = f64::from(cfg.vae_scale_factors[2]);
    let causal = f64::from(cfg.causal_offset);

    let nf = num_frames.div_ceil(pt);
    let nh = height.div_ceil(ps);
    let nw = width.div_ceil(ps);
    let mut coords = Vec::with_capacity(nf * nh * nw);

    for f_idx in (0..num_frames).step_by(pt) {
        let t0 = ((f_idx as f64 * st + causal - st).max(0.0)) / fps;
        let t1 = ((((f_idx + pt) as f64) * st + causal - st).max(0.0)) / fps;
        for h_idx in (0..height).step_by(ps) {
            let h0 = (h_idx as f64) * sh;
            let h1 = ((h_idx + ps) as f64) * sh;
            for w_idx in (0..width).step_by(ps) {
                let w0 = (w_idx as f64) * sw;
                let w1 = ((w_idx + ps) as f64) * sw;
                coords.push([[t0, t1], [h0, h1], [w0, w1]]);
            }
        }
    }
    coords
}

/// Per-token audio temporal bounds `[start_s, end_s]` in seconds, matching
/// `LTX2AudioVideoRotaryPosEmbed.prepare_audio_coords`.
pub fn prepare_audio_coords(
    cfg: &Ltx25Config,
    audio_num_frames: usize,
    shift: usize,
) -> Vec<[f64; 2]> {
    let pt = cfg.audio_patch_size_t as usize;
    let scale = f64::from(cfg.audio_scale_factor);
    let causal = f64::from(cfg.causal_offset);
    let hop_over_sr = f64::from(cfg.audio_hop_length) / f64::from(cfg.audio_sampling_rate);

    let mut coords = Vec::with_capacity(audio_num_frames.div_ceil(pt));
    for f_idx in (shift..(shift + audio_num_frames)).step_by(pt) {
        let start_mel = ((f_idx as f64) * scale + causal - scale).max(0.0);
        let end_mel = (((f_idx + pt) as f64) * scale + causal - scale).max(0.0);
        coords.push([start_mel * hop_over_sr, end_mel * hop_over_sr]);
    }
    coords
}

/// Compute LTX-2.5 split-RoPE `(cos, sin)` tables of length `seq * (dim / 2)` (layout
/// `[seq, heads, head_dim / 2]`, `f32`) from midpoint coordinates and per-axis max positions,
/// matching `LTX2AudioVideoRotaryPosEmbed.forward(..., rope_type="split")` exactly.
fn build_split_rope_from_midpoints(
    midpoints: &[Vec<f64>],
    max_positions: &[f64],
    dim: usize,
    theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let num_pos_dims = max_positions.len();
    let num_rope_elems = num_pos_dims * 2;
    let steps = dim / num_rope_elems;
    let expected_freqs = dim / 2;
    let current_freqs = steps * num_pos_dims;
    let pad_size = expected_freqs - current_freqs;

    // Exact `torch.pow(theta, torch.linspace(0.0, 1.0, steps, dtype=float64)) * pi / 2.0` -> f32.
    let base_freqs: Vec<f32> = (0..steps)
        .map(|i| {
            let lin = if steps <= 1 {
                0.0
            } else {
                (i as f64) / ((steps - 1) as f64)
            };
            let omega = theta.powf(lin) * std::f64::consts::FRAC_PI_2;
            omega as f32
        })
        .collect();

    let seq = midpoints.len();
    let mut cos_table = Vec::with_capacity(seq * expected_freqs);
    let mut sin_table = Vec::with_capacity(seq * expected_freqs);

    for pos in midpoints {
        // Leading padding when `dim % (2 * num_pos_dims) != 0` (e.g. `4096 % 6 == 4 -> pad_size = 2`).
        for _ in 0..pad_size {
            cos_table.push(1.0_f32);
            sin_table.push(0.0_f32);
        }
        // `freqs = (grid.unsqueeze(-1) * 2 - 1) * base_freqs` then `transpose(-1, -2).flatten(2)`:
        // outer loop over frequency index `k in 0..steps`, inner loop over axis `a in 0..num_pos_dims`.
        for &omega in &base_freqs {
            for (axis, &max_p) in max_positions.iter().enumerate() {
                let frac = (pos[axis] / max_p) as f32;
                let angle = (frac * 2.0 - 1.0) * omega;
                cos_table.push(angle.cos());
                sin_table.push(angle.sin());
            }
        }
    }
    (cos_table, sin_table)
}

/// Precompute exact LTX-2.5 3D fractional video self-attention split-RoPE `(cos, sin)` tables
/// (`[num_video_tokens, num_attention_heads, attention_head_dim / 2]` in `f32`).
pub fn build_video_rope_tables(
    cfg: &Ltx25Config,
    num_frames: usize,
    height: usize,
    width: usize,
    fps: f64,
) -> (Vec<f32>, Vec<f32>) {
    let coords = prepare_video_coords(cfg, num_frames, height, width, fps);
    let mids: Vec<Vec<f64>> = coords
        .iter()
        .map(|c| {
            vec![
                (c[0][0] + c[0][1]) * 0.5,
                (c[1][0] + c[1][1]) * 0.5,
                (c[2][0] + c[2][1]) * 0.5,
            ]
        })
        .collect();
    let max_pos = [
        f64::from(cfg.pos_embed_max_pos),
        f64::from(cfg.base_height),
        f64::from(cfg.base_width),
    ];
    build_split_rope_from_midpoints(&mids, &max_pos, cfg.video_dim() as usize, cfg.rope_theta)
}

/// Precompute exact LTX-2.5 1D audio self-attention split-RoPE `(cos, sin)` tables
/// (`[audio_num_frames, audio_num_attention_heads, audio_attention_head_dim / 2]` in `f32`).
pub fn build_audio_rope_tables(
    cfg: &Ltx25Config,
    audio_num_frames: usize,
) -> (Vec<f32>, Vec<f32>) {
    let coords = prepare_audio_coords(cfg, audio_num_frames, 0);
    let mids: Vec<Vec<f64>> = coords.iter().map(|c| vec![(c[0] + c[1]) * 0.5]).collect();
    let max_pos = [f64::from(cfg.audio_pos_embed_max_pos)];
    build_split_rope_from_midpoints(&mids, &max_pos, cfg.audio_dim() as usize, cfg.rope_theta)
}

/// Precompute exact LTX-2.5 1D temporal-only cross-modal video RoPE `(cos, sin)` tables
/// (`dim = audio_cross_attention_dim = 2048`, layout `[num_video_tokens, 32, 32]` in `f32`).
pub fn build_cross_attn_video_rope_tables(
    cfg: &Ltx25Config,
    num_frames: usize,
    height: usize,
    width: usize,
    fps: f64,
) -> (Vec<f32>, Vec<f32>) {
    let coords = prepare_video_coords(cfg, num_frames, height, width, fps);
    let mids: Vec<Vec<f64>> = coords
        .iter()
        .map(|c| vec![(c[0][0] + c[0][1]) * 0.5])
        .collect();
    let max_pos = [f64::from(
        cfg.pos_embed_max_pos.max(cfg.audio_pos_embed_max_pos),
    )];
    build_split_rope_from_midpoints(
        &mids,
        &max_pos,
        cfg.audio_cross_attention_dim as usize,
        cfg.rope_theta,
    )
}

/// Precompute exact LTX-2.5 1D temporal cross-modal audio RoPE `(cos, sin)` tables
/// (`dim = audio_cross_attention_dim = 2048`, layout `[audio_num_frames, 32, 32]` in `f32`).
pub fn build_cross_attn_audio_rope_tables(
    cfg: &Ltx25Config,
    audio_num_frames: usize,
) -> (Vec<f32>, Vec<f32>) {
    let coords = prepare_audio_coords(cfg, audio_num_frames, 0);
    let mids: Vec<Vec<f64>> = coords.iter().map(|c| vec![(c[0] + c[1]) * 0.5]).collect();
    let max_pos = [f64::from(
        cfg.pos_embed_max_pos.max(cfg.audio_pos_embed_max_pos),
    )];
    build_split_rope_from_midpoints(
        &mids,
        &max_pos,
        cfg.audio_cross_attention_dim as usize,
        cfg.rope_theta,
    )
}

// ============================================================================
// Per-Frame Modulation Schedule Builder (`se-173`) & Retake Temporal Masks
// ============================================================================

/// Per-frame video modulation schedule (`packages/ltx-2.5/ltx_2_5/frames.py`, `se-173`).
///
/// Instead of materializing `[1, F*H*W, 9*4096]` (8.86 GiB at 20 s 1080p), LTX-2.5 runs
/// `time_embed` on either `1` row (uniform T2V) or `F` rows (per-frame I2V/Retake) and indexes
/// row `token / rows_per_frame` inside every AdaLN and gated-residual kernel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerFrameModulationPlan {
    /// Number of modulation rows (`1` for uniform T2V, `latent_frames` for I2V / Retake).
    pub mod_rows: usize,
    /// `0` for uniform broadcast across all tokens, or `latent_height * latent_width` for per-frame.
    pub rows_per_frame: usize,
    /// Scaled timestep per modulation row (`sigma * 1000.0 * frame_mask[f]`).
    pub frame_timesteps: Vec<f32>,
    /// Global video sigma passed to `prompt_adaln` & `av_cross_attn_audio_*` (`sigma * 1000.0 * max_mask`).
    pub video_sigma: f32,
    /// Global audio sigma passed to `audio_prompt_adaln` & `av_cross_attn_video_*` (`sigma * 1000.0 * max_mask`).
    pub audio_sigma: f32,
    /// Whether latent frame 0 tokens receive `keyframes_abs_pos_embedding`.
    pub mark_first_frame_keyframe: bool,
}

impl PerFrameModulationPlan {
    /// Uniform T2V plan: single modulation row shared by all video tokens.
    pub fn uniform_t2v(sigma: f64, timestep_scale: f64) -> Self {
        let t = (sigma * timestep_scale) as f32;
        Self {
            mod_rows: 1,
            rows_per_frame: 0,
            frame_timesteps: vec![t],
            video_sigma: t,
            audio_sigma: t,
            mark_first_frame_keyframe: false,
        }
    }

    /// Image-to-video plan (`se-173`): frame 0 is held clean (`t = 0.0`), frames `1..F` denoise
    /// at `sigma * 1000.0`, with `rows_per_frame = H * W` (`F` rows total).
    pub fn image_to_video(grid: &Ltx25LatentGrid, sigma: f64, timestep_scale: f64) -> Self {
        let t = (sigma * timestep_scale) as f32;
        let mut frame_timesteps = vec![t; grid.latent_frames];
        if let Some(first) = frame_timesteps.first_mut() {
            *first = 0.0;
        }
        let max_v = if grid.latent_frames > 1 { t } else { 0.0 };
        Self {
            mod_rows: grid.latent_frames,
            rows_per_frame: grid.tokens_per_frame(),
            frame_timesteps,
            video_sigma: max_v,
            audio_sigma: t,
            mark_first_frame_keyframe: true,
        }
    }

    /// Retake / Extend canvas plan (`packages/ltx-2.5/ltx_2_5/model.py::canvas`):
    /// every latent frame whose temporal interval overlaps `video_span` is denoised (`mask = 1`),
    /// held frames stay clean (`t = 0`), and frame 0 is marked for `keyframes_abs_pos_embedding`.
    pub fn retake(
        cfg: &Ltx25Config,
        grid: &Ltx25LatentGrid,
        video_span: Option<(f64, f64)>,
        audio_span: Option<(f64, f64)>,
        sigma: f64,
    ) -> Self {
        let v_frame_mask = retake_video_frame_mask(cfg, grid, video_span);
        let a_mask = retake_audio_mask(cfg, grid.audio_latent_frames, audio_span);
        let t = (sigma * cfg.timestep_scale_multiplier) as f32;
        let frame_timesteps: Vec<f32> = v_frame_mask.iter().map(|&m| t * m).collect();
        let max_v = v_frame_mask.iter().copied().fold(0.0_f32, f32::max);
        let max_a = a_mask.iter().copied().fold(0.0_f32, f32::max);
        Self {
            mod_rows: grid.latent_frames,
            rows_per_frame: grid.tokens_per_frame(),
            frame_timesteps,
            video_sigma: t * max_v,
            audio_sigma: t * max_a,
            mark_first_frame_keyframe: true,
        }
    }

    /// Memory savings ratio vs naive per-token modulation (`F*H*W / mod_rows`).
    pub fn memory_reduction_factor(&self, total_video_tokens: usize) -> f64 {
        if self.mod_rows == 0 {
            1.0
        } else {
            (total_video_tokens as f64) / (self.mod_rows as f64)
        }
    }
}

/// Exact `packages/ltx-2.5/ltx_2_5/model.py::_inside` per-frame video mask (`[latent_frames]`):
/// `1.0` for latent frames whose `[t_start, t_end)` meets `span` strictly (`t_end > start + 1e-4 && t_start < end - 1e-4`).
pub fn retake_video_frame_mask(
    cfg: &Ltx25Config,
    grid: &Ltx25LatentGrid,
    span: Option<(f64, f64)>,
) -> Vec<f32> {
    let Some((start, end)) = span else {
        return vec![0.0; grid.latent_frames];
    };
    let coords = prepare_video_coords(cfg, grid.latent_frames, 1, 1, grid.fps);
    coords
        .into_iter()
        .map(|c| {
            let [t0, t1] = c[0];
            if t1 > start + 1e-4 && t0 < end - 1e-4 {
                1.0
            } else {
                0.0
            }
        })
        .collect()
}

/// Exact `packages/ltx-2.5/ltx_2_5/model.py::_inside` per-token audio mask (`[audio_latent_frames]`).
pub fn retake_audio_mask(
    cfg: &Ltx25Config,
    audio_num_frames: usize,
    span: Option<(f64, f64)>,
) -> Vec<f32> {
    let Some((start, end)) = span else {
        return vec![0.0; audio_num_frames];
    };
    let coords = prepare_audio_coords(cfg, audio_num_frames, 0);
    coords
        .into_iter()
        .map(|[t0, t1]| {
            if t1 > start + 1e-4 && t0 < end - 1e-4 {
                1.0
            } else {
                0.0
            }
        })
        .collect()
}

// ============================================================================
// Scheduler, Masked Euler / Ancestral Step, and CFG + STG + Modality Guidance
// ============================================================================

/// Supported LTX-2.5 sigma schedules (distilled stage-1, distilled refine, full/dev rectified flow).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Ltx25ScheduleKind {
    /// 8-step distilled stage 1 (`SIGMAS` + terminal `0.0`).
    DistilledStage1,
    /// 3-step distilled stage 2 spatial refinement (`REFINE_SIGMAS` + terminal `0.0`).
    DistilledRefine,
    /// Full/dev rectified-flow shifted linear schedule (`steps` intervals + terminal `0.0`).
    FullRectified { steps: usize, shift: f64 },
    /// Explicit sigma values (terminal `0.0` appended if absent).
    Custom { sigmas: Vec<f64> },
}

/// Build an LTX-2.5 sigma schedule terminating at `0.0` (length `steps + 1`).
pub fn build_ltx25_schedule(kind: &Ltx25ScheduleKind) -> Vec<f64> {
    match kind {
        Ltx25ScheduleKind::DistilledStage1 => LTX25_DISTILLED_SIGMAS
            .iter()
            .copied()
            .chain(std::iter::once(0.0))
            .collect(),
        Ltx25ScheduleKind::DistilledRefine => LTX25_REFINE_SIGMAS
            .iter()
            .copied()
            .chain(std::iter::once(0.0))
            .collect(),
        Ltx25ScheduleKind::FullRectified { steps, shift } => {
            let n = (*steps).max(1);
            (0..=n)
                .map(|i| {
                    let t = 1.0 - (i as f64) / (n as f64);
                    rational_time_shift(*shift, t)
                })
                .collect()
        }
        Ltx25ScheduleKind::Custom { sigmas } => {
            let mut out = sigmas.clone();
            if out.last().copied() != Some(0.0) {
                out.push(0.0);
            }
            out
        }
    }
}

/// Exact `packages/ltx-2.5/ltx_2_5/model.py::_step`: rectified-flow Euler (`eta == 0.0`) or
/// variance-preserving ancestral Euler (`eta > 0.0`) on masked tokens, holding unmasked tokens
/// at `clean`.
///
/// When `noise` is `Some(z)` and `eta > 0.0` and `next_sigma > 0.0`, applies exact variance-preserving
/// renoising to `next_sigma` using `z`.
#[allow(clippy::too_many_arguments)]
pub fn ltx25_euler_step_masked(
    sample: &mut [f32],
    velocity: &[f32],
    clean: &[f32],
    mask: &[f32],
    sigma: f64,
    next_sigma: f64,
    eta: f64,
    noise: Option<&[f32]>,
) {
    assert_eq!(sample.len(), velocity.len());
    assert_eq!(sample.len(), clean.len());
    assert_eq!(sample.len(), mask.len());
    if let Some(z) = noise {
        assert_eq!(sample.len(), z.len());
    }

    let s = sigma as f32;
    if next_sigma <= 0.0 {
        for i in 0..sample.len() {
            let m = mask[i];
            if m == 0.0 {
                sample[i] = clean[i];
            } else {
                let denoised = sample[i] - velocity[i] * s;
                sample[i] = clean[i] + m * (denoised - clean[i]);
            }
        }
        return;
    }

    let down = next_sigma * (1.0 + (next_sigma / sigma - 1.0) * eta);
    let ratio = (down / sigma) as f32;
    let one_minus_ratio = (1.0 - down / sigma) as f32;
    let (scale_kept, renoise_sigma) = if eta > 0.0 {
        let kept = 1.0 - next_sigma;
        let lowered = 1.0 - down;
        let rn = (next_sigma * next_sigma
            - down * down * kept * kept / (lowered * lowered))
            .max(0.0)
            .sqrt();
        ((kept / lowered) as f32, rn as f32)
    } else {
        (1.0_f32, 0.0_f32)
    };

    for i in 0..sample.len() {
        let m = mask[i];
        if m == 0.0 {
            sample[i] = clean[i];
            continue;
        }
        let denoised = clean[i] + m * ((sample[i] - velocity[i] * s) - clean[i]);
        let stepped = ratio * sample[i] + one_minus_ratio * denoised;
        if eta > 0.0
            && let Some(z) = noise
        {
            let renoised = scale_kept * stepped + z[i] * renoise_sigma;
            sample[i] = clean[i] + m * (renoised - clean[i]);
        } else {
            sample[i] = stepped;
        }
    }
}

/// Guidance configuration for LTX-2.5 Dev / Full CFG + Spatio-Temporal Guidance (STG) + Modality Guidance.
/// On LTX-2.5 Distilled, all scales default to `1.0` / `0.0` (single conditional pass, zero extra passes).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Ltx25GuidanceConfig {
    pub video_cfg_scale: f32,
    pub audio_cfg_scale: f32,
    pub video_stg_scale: f32,
    pub audio_stg_scale: f32,
    pub video_modality_scale: f32,
    pub audio_modality_scale: f32,
}

impl Ltx25GuidanceConfig {
    /// Distilled LTX-2.5 defaults (single conditional forward pass).
    pub fn distilled() -> Self {
        Self {
            video_cfg_scale: 1.0,
            audio_cfg_scale: 1.0,
            video_stg_scale: 0.0,
            audio_stg_scale: 0.0,
            video_modality_scale: 1.0,
            audio_modality_scale: 1.0,
        }
    }

    /// Standard Dev / Full LTX-2.5 guidance defaults.
    pub fn dev_default() -> Self {
        Self {
            video_cfg_scale: 3.0,
            audio_cfg_scale: 7.0,
            video_stg_scale: 1.0,
            audio_stg_scale: 0.0,
            video_modality_scale: 3.0,
            audio_modality_scale: 3.0,
        }
    }

    pub fn needs_uncond_pass(&self) -> bool {
        (self.video_cfg_scale - 1.0).abs() > 1e-6 || (self.audio_cfg_scale - 1.0).abs() > 1e-6
    }

    pub fn needs_stg_pass(&self) -> bool {
        self.video_stg_scale.abs() > 1e-6 || self.audio_stg_scale.abs() > 1e-6
    }

    pub fn needs_modality_pass(&self) -> bool {
        (self.video_modality_scale - 1.0).abs() > 1e-6
            || (self.audio_modality_scale - 1.0).abs() > 1e-6
    }
}

/// Combine conditional, unconditional (CFG), perturbed (STG), and isolated-modality velocities:
/// `out = cond + (cfg - 1) * (cond - uncond) + stg * (cond - stg_pred) + (modality - 1) * (cond - isolated)`.
#[allow(clippy::too_many_arguments)]
pub fn combine_ltx25_guidance(
    cond: &[f32],
    uncond: Option<&[f32]>,
    stg_pred: Option<&[f32]>,
    isolated_pred: Option<&[f32]>,
    cfg_scale: f32,
    stg_scale: f32,
    modality_scale: f32,
    out: &mut [f32],
) {
    assert_eq!(cond.len(), out.len());
    for i in 0..cond.len() {
        let c = cond[i];
        let mut v = c;
        if let Some(u) = uncond {
            v += (cfg_scale - 1.0) * (c - u[i]);
        }
        if let Some(s) = stg_pred {
            v += stg_scale * (c - s[i]);
        }
        if let Some(iso) = isolated_pred {
            v += (modality_scale - 1.0) * (c - iso[i]);
        }
        out[i] = v;
    }
}

// ============================================================================
// LTX-2.5 Architecture Model, Tensor Manifest (4091), and `varena` Tier Plan
// ============================================================================

/// Per-block kernel capture plan for one dual-stream audio-video LTX-2.5 block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ltx25BlockPlan {
    pub block_index: usize,
    pub name: String,
    pub estimated_ms: f64,
    pub ops: Vec<BlockKernelOp>,
}

/// Verified `varena` VMM streaming summary for a target GPU VRAM tier (6/8/24/32/141/180 GiB).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ltx25TierPlan {
    pub tier_gib: f64,
    pub lane: QuantLane,
    pub pinned_bytes: u64,
    pub block_count: usize,
    pub max_block_bytes: u64,
    pub total_weight_bytes: u64,
    pub activation_bytes: u64,
    pub budget: VmmBudget,
    pub schedule: BlockStreamSchedule,
    pub verification: ScheduleVerification,
}

/// Complete LTX-2.5 Audio-Video DiT topology (`LTX2VideoTransformer3DModel`).
#[derive(Debug, Clone)]
pub struct Ltx25Model {
    pub config: Ltx25Config,
}

impl Ltx25Model {
    pub fn new(config: Ltx25Config) -> Self {
        Self { config }
    }

    pub fn ltx25_22b() -> Self {
        Self::new(Ltx25Config::ltx25_22b())
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        Ok(Self::new(Ltx25Config::from_component(component)?))
    }

    pub fn variant_name(&self) -> String {
        match self.config.variant {
            Ltx25Variant::Ltx25_22B => "ltx-2.5-22b".into(),
            Ltx25Variant::Custom => format!(
                "ltx-2.5-custom-{}l-v{}-a{}",
                self.config.num_layers,
                self.config.video_dim(),
                self.config.audio_dim(),
            ),
        }
    }

    pub fn component_name(&self) -> &'static str {
        "transformer"
    }

    pub fn class_names(&self) -> &'static [&'static str] {
        &["LTX2VideoTransformer3DModel"]
    }

    fn push_adaln_single(
        out: &mut Vec<Ltx25ExpectedTensor>,
        prefix: &str,
        dim: u64,
        t_dim: u64,
        num_mod_params: u64,
    ) {
        out.push(Ltx25ExpectedTensor {
            key: format!("{prefix}.emb.timestep_embedder.linear_1.bias"),
            shape: vec![dim],
            quantizable: false,
            optional: false,
        });
        out.push(Ltx25ExpectedTensor {
            key: format!("{prefix}.emb.timestep_embedder.linear_1.weight"),
            shape: vec![dim, t_dim],
            quantizable: false,
            optional: false,
        });
        out.push(Ltx25ExpectedTensor {
            key: format!("{prefix}.emb.timestep_embedder.linear_2.bias"),
            shape: vec![dim],
            quantizable: false,
            optional: false,
        });
        out.push(Ltx25ExpectedTensor {
            key: format!("{prefix}.emb.timestep_embedder.linear_2.weight"),
            shape: vec![dim, dim],
            quantizable: false,
            optional: false,
        });
        out.push(Ltx25ExpectedTensor {
            key: format!("{prefix}.linear.bias"),
            shape: vec![num_mod_params * dim],
            quantizable: false,
            optional: false,
        });
        out.push(Ltx25ExpectedTensor {
            key: format!("{prefix}.linear.weight"),
            shape: vec![num_mod_params * dim, dim],
            quantizable: false,
            optional: false,
        });
    }

    fn pinned_expected(&self) -> Vec<Ltx25ExpectedTensor> {
        let vd = self.config.video_dim();
        let ad = self.config.audio_dim();
        let td = self.config.timestep_embed_dim;
        let mut out = Vec::with_capacity(LTX25_PINNED_TENSOR_COUNT);

        // Input projections
        out.push(Ltx25ExpectedTensor {
            key: "proj_in.bias".into(),
            shape: vec![vd],
            quantizable: false,
            optional: false,
        });
        out.push(Ltx25ExpectedTensor {
            key: "proj_in.weight".into(),
            shape: vec![vd, self.config.in_channels],
            quantizable: false,
            optional: false,
        });
        out.push(Ltx25ExpectedTensor {
            key: "audio_proj_in.bias".into(),
            shape: vec![ad],
            quantizable: false,
            optional: false,
        });
        out.push(Ltx25ExpectedTensor {
            key: "audio_proj_in.weight".into(),
            shape: vec![ad, self.config.audio_in_channels],
            quantizable: false,
            optional: false,
        });

        if self.config.use_keyframes_abs_pos_embedding {
            out.push(Ltx25ExpectedTensor {
                key: "keyframes_abs_pos_embedding".into(),
                shape: vec![1, vd],
                quantizable: false,
                optional: false,
            });
        }

        // Global timestep & modulation embedders
        Self::push_adaln_single(
            &mut out,
            "time_embed",
            vd,
            td,
            self.config.video_mod_params(),
        );
        Self::push_adaln_single(
            &mut out,
            "audio_time_embed",
            ad,
            td,
            self.config.audio_mod_params(),
        );
        if self.config.prompt_modulation() && self.config.use_prompt_adaln_single {
            Self::push_adaln_single(&mut out, "prompt_adaln", vd, td, 2);
            Self::push_adaln_single(&mut out, "audio_prompt_adaln", ad, td, 2);
        }
        Self::push_adaln_single(&mut out, "av_cross_attn_video_scale_shift", vd, td, 4);
        Self::push_adaln_single(&mut out, "av_cross_attn_video_a2v_gate", vd, td, 1);
        Self::push_adaln_single(&mut out, "av_cross_attn_audio_scale_shift", ad, td, 4);
        Self::push_adaln_single(&mut out, "av_cross_attn_audio_v2a_gate", ad, td, 1);

        // Final output tables & projections
        out.push(Ltx25ExpectedTensor {
            key: "scale_shift_table".into(),
            shape: vec![2, vd],
            quantizable: false,
            optional: false,
        });
        out.push(Ltx25ExpectedTensor {
            key: "audio_scale_shift_table".into(),
            shape: vec![2, ad],
            quantizable: false,
            optional: false,
        });
        out.push(Ltx25ExpectedTensor {
            key: "proj_out.bias".into(),
            shape: vec![self.config.out_channels],
            quantizable: false,
            optional: false,
        });
        out.push(Ltx25ExpectedTensor {
            key: "proj_out.weight".into(),
            shape: vec![self.config.out_channels, vd],
            quantizable: false,
            optional: false,
        });
        out.push(Ltx25ExpectedTensor {
            key: "audio_proj_out.bias".into(),
            shape: vec![self.config.audio_out_channels],
            quantizable: false,
            optional: false,
        });
        out.push(Ltx25ExpectedTensor {
            key: "audio_proj_out.weight".into(),
            shape: vec![self.config.audio_out_channels, ad],
            quantizable: false,
            optional: false,
        });
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn push_attention(
        out: &mut Vec<Ltx25ExpectedTensor>,
        prefix: &str,
        query_dim: u64,
        kv_dim: u64,
        inner_dim: u64,
        heads: u64,
        bias: bool,
        out_bias: bool,
        gated: bool,
    ) {
        out.push(Ltx25ExpectedTensor {
            key: format!("{prefix}.norm_k.weight"),
            shape: vec![inner_dim],
            quantizable: false,
            optional: false,
        });
        out.push(Ltx25ExpectedTensor {
            key: format!("{prefix}.norm_q.weight"),
            shape: vec![inner_dim],
            quantizable: false,
            optional: false,
        });
        if gated {
            out.push(Ltx25ExpectedTensor {
                key: format!("{prefix}.to_gate_logits.bias"),
                shape: vec![heads],
                quantizable: false,
                optional: false,
            });
            out.push(Ltx25ExpectedTensor {
                key: format!("{prefix}.to_gate_logits.weight"),
                shape: vec![heads, query_dim],
                quantizable: false,
                optional: false,
            });
        }
        for (proj, in_d) in [("to_q", query_dim), ("to_k", kv_dim), ("to_v", kv_dim)] {
            if bias {
                out.push(Ltx25ExpectedTensor {
                    key: format!("{prefix}.{proj}.bias"),
                    shape: vec![inner_dim],
                    quantizable: false,
                    optional: false,
                });
            }
            out.push(Ltx25ExpectedTensor {
                key: format!("{prefix}.{proj}.weight"),
                shape: vec![inner_dim, in_d],
                quantizable: true,
                optional: false,
            });
        }
        if out_bias {
            out.push(Ltx25ExpectedTensor {
                key: format!("{prefix}.to_out.0.bias"),
                shape: vec![query_dim],
                quantizable: false,
                optional: false,
            });
        }
        out.push(Ltx25ExpectedTensor {
            key: format!("{prefix}.to_out.0.weight"),
            shape: vec![query_dim, inner_dim],
            quantizable: true,
            optional: false,
        });
    }

    fn block_expected(&self, idx: usize) -> Vec<Ltx25ExpectedTensor> {
        let vd = self.config.video_dim();
        let ad = self.config.audio_dim();
        let v_heads = self.config.num_attention_heads;
        let a_heads = self.config.audio_num_attention_heads;
        let v_ff = self.config.video_ff_dim();
        let a_ff = self.config.audio_ff_dim();
        let bias = self.config.attention_bias;
        let out_bias = self.config.attention_out_bias;
        let p = format!("transformer_blocks.{idx}");
        let mut out = Vec::with_capacity(LTX25_TENSORS_PER_BLOCK);

        // 1. Video & Audio Self-Attention
        Self::push_attention(
            &mut out,
            &format!("{p}.attn1"),
            vd,
            vd,
            vd,
            v_heads,
            bias,
            out_bias,
            self.config.gated_attn,
        );
        Self::push_attention(
            &mut out,
            &format!("{p}.audio_attn1"),
            ad,
            ad,
            ad,
            a_heads,
            bias,
            out_bias,
            self.config.audio_gated_attn,
        );

        // 2. Video & Audio Prompt Cross-Attention
        Self::push_attention(
            &mut out,
            &format!("{p}.attn2"),
            vd,
            self.config.cross_attention_dim,
            vd,
            v_heads,
            bias,
            out_bias,
            self.config.gated_attn,
        );
        Self::push_attention(
            &mut out,
            &format!("{p}.audio_attn2"),
            ad,
            self.config.audio_cross_attention_dim,
            ad,
            a_heads,
            bias,
            out_bias,
            self.config.audio_gated_attn,
        );

        // 3. Bidirectional Audio<->Video Cross-Modal Attention (both operate at inner_dim = ad = 2048)
        Self::push_attention(
            &mut out,
            &format!("{p}.audio_to_video_attn"),
            vd,
            ad,
            ad,
            a_heads,
            bias,
            out_bias,
            self.config.gated_attn,
        );
        Self::push_attention(
            &mut out,
            &format!("{p}.video_to_audio_attn"),
            ad,
            vd,
            ad,
            a_heads,
            bias,
            out_bias,
            self.config.audio_gated_attn,
        );

        // 4. Feedforward networks
        if self.config.ff_bias {
            out.push(Ltx25ExpectedTensor {
                key: format!("{p}.ff.net.0.proj.bias"),
                shape: vec![v_ff],
                quantizable: false,
                optional: false,
            });
        }
        out.push(Ltx25ExpectedTensor {
            key: format!("{p}.ff.net.0.proj.weight"),
            shape: vec![v_ff, vd],
            quantizable: true,
            optional: false,
        });
        if self.config.ff_bias {
            out.push(Ltx25ExpectedTensor {
                key: format!("{p}.ff.net.2.bias"),
                shape: vec![vd],
                quantizable: false,
                optional: false,
            });
        }
        out.push(Ltx25ExpectedTensor {
            key: format!("{p}.ff.net.2.weight"),
            shape: vec![vd, v_ff],
            quantizable: true,
            optional: false,
        });

        if self.config.audio_ff_bias {
            out.push(Ltx25ExpectedTensor {
                key: format!("{p}.audio_ff.net.0.proj.bias"),
                shape: vec![a_ff],
                quantizable: false,
                optional: false,
            });
        }
        out.push(Ltx25ExpectedTensor {
            key: format!("{p}.audio_ff.net.0.proj.weight"),
            shape: vec![a_ff, ad],
            quantizable: true,
            optional: false,
        });
        if self.config.audio_ff_bias {
            out.push(Ltx25ExpectedTensor {
                key: format!("{p}.audio_ff.net.2.bias"),
                shape: vec![ad],
                quantizable: false,
                optional: false,
            });
        }
        out.push(Ltx25ExpectedTensor {
            key: format!("{p}.audio_ff.net.2.weight"),
            shape: vec![ad, a_ff],
            quantizable: true,
            optional: false,
        });

        // 5. Per-layer modulation tables
        out.push(Ltx25ExpectedTensor {
            key: format!("{p}.scale_shift_table"),
            shape: vec![self.config.video_mod_params(), vd],
            quantizable: false,
            optional: false,
        });
        out.push(Ltx25ExpectedTensor {
            key: format!("{p}.audio_scale_shift_table"),
            shape: vec![self.config.audio_mod_params(), ad],
            quantizable: false,
            optional: false,
        });
        if self.config.prompt_modulation() {
            out.push(Ltx25ExpectedTensor {
                key: format!("{p}.prompt_scale_shift_table"),
                shape: vec![2, vd],
                quantizable: false,
                optional: false,
            });
            out.push(Ltx25ExpectedTensor {
                key: format!("{p}.audio_prompt_scale_shift_table"),
                shape: vec![2, ad],
                quantizable: false,
                optional: false,
            });
        }
        out.push(Ltx25ExpectedTensor {
            key: format!("{p}.video_a2v_cross_attn_scale_shift_table"),
            shape: vec![5, vd],
            quantizable: false,
            optional: false,
        });
        out.push(Ltx25ExpectedTensor {
            key: format!("{p}.audio_a2v_cross_attn_scale_shift_table"),
            shape: vec![5, ad],
            quantizable: false,
            optional: false,
        });
        out
    }

    /// Every expected tensor key and exact logical shape in the LTX-2.5 transformer component (`4091` on 22B).
    pub fn expected_tensors(&self) -> Vec<Ltx25ExpectedTensor> {
        let mut all = self.pinned_expected();
        for i in 0..self.config.num_layers {
            all.extend(self.block_expected(i));
        }
        all
    }

    /// Partition of all `4091` tensors into `1` pinned shared region + `48` streamed per-block regions.
    pub fn block_groups(&self) -> Vec<Ltx25BlockGroup> {
        let mut groups = Vec::with_capacity(1 + self.config.num_layers);
        groups.push(Ltx25BlockGroup {
            name: "pinned_shared".into(),
            kind: Ltx25BlockGroupKind::PinnedShared,
            tensor_keys: self
                .pinned_expected()
                .into_iter()
                .map(|t| t.key)
                .collect(),
        });
        for i in 0..self.config.num_layers {
            groups.push(Ltx25BlockGroup {
                name: format!("transformer_blocks.{i}"),
                kind: Ltx25BlockGroupKind::StreamedBlock,
                tensor_keys: self
                    .block_expected(i)
                    .into_iter()
                    .map(|t| t.key)
                    .collect(),
            });
        }
        groups
    }

    /// Estimate peak working activation + attention + per-frame modulation scratch bytes
    /// for `(batch, video_tokens, audio_tokens, text_tokens, mod_frames)`.
    pub fn estimate_activation_bytes_av(
        &self,
        batch: u32,
        video_tokens: usize,
        audio_tokens: usize,
        text_tokens: usize,
        mod_frames: usize,
    ) -> u64 {
        let b = u64::from(batch.max(1));
        let tv = video_tokens as u64;
        let ta = audio_tokens as u64;
        let tt = text_tokens as u64;
        let mf = (mod_frames.max(1)) as u64;
        let vd = self.config.video_dim();
        let ad = self.config.audio_dim();
        let v_ff = self.config.video_ff_dim();

        // Video hidden + norm + Q/K/V/Attn + FFN scratch (aliased across sub-ops) in BF16:
        //   hidden (1x) + norm (1x) + tmp (1x) + qkv_attn (4x) + ffn_mid (v_ff) -> ~ (7*vd + v_ff) * 2
        // Audio hidden + norm + Q/K/V/Attn + text embeds + per-frame modulation + RoPE + 32 MiB cuBLAS workspace.
        let video_bufs = b * tv * (7 * vd + v_ff) * 2;
        let audio_bufs = b * ta * (7 * ad + self.config.audio_ff_dim()) * 2;
        let text_bufs = b * tt * (vd + ad) * 2 * 2;
        let per_frame_mod = b * mf * (9 * vd + 9 * ad) * 2 * 2;
        let rope_and_ws =
            (tv * (vd / 2 + ad / 2) + ta * ad) * 4 * 2 + 32 * 1024 * 1024_u64;
        video_bufs + audio_bufs + text_bufs + per_frame_mod + rope_and_ws
    }

    /// Estimate stored bytes per block and pinned shared region for a given `QuantLane`.
    pub fn estimate_region_bytes_for_lane(&self, lane: QuantLane) -> (u64, u64) {
        let tensor_bytes = |t: &Ltx25ExpectedTensor| -> u64 {
            let elems: u64 = t.shape.iter().copied().product();
            let effective_lane = ltx25_tensor_lane(lane, &t.key);
            let raw = match effective_lane {
                QuantLane::Bf16 | QuantLane::Fp16 => elems * 2,
                QuantLane::Int8ConvRot | QuantLane::Fp8Rowwise | QuantLane::Fp8Tensorwise => {
                    elems + t.shape.first().copied().unwrap_or(1) * 4
                }
                QuantLane::Nvfp4 | QuantLane::SvdqNvfp4 | QuantLane::W4A8ConvRot => {
                    elems / 2 + (elems / 16) + t.shape.first().copied().unwrap_or(1) * 4
                }
            };
            (raw + 255) & !255
        };
        let pinned_bytes: u64 = self.pinned_expected().iter().map(tensor_bytes).sum();
        let block_bytes: u64 = self.block_expected(0).iter().map(tensor_bytes).sum();
        (pinned_bytes, block_bytes)
    }

    /// Build the ordered kernel capture plan for dual-stream audio-video block `block_index`.
    pub fn block_kernel_plan(
        &self,
        block_index: usize,
        video_tokens: usize,
        audio_tokens: usize,
        lane: QuantLane,
    ) -> Ltx25BlockPlan {
        let vd = self.config.video_dim() as usize;
        let ad = self.config.audio_dim() as usize;
        let v_ff = self.config.video_ff_dim() as usize;
        let a_ff = self.config.audio_ff_dim() as usize;
        let v_heads = self.config.num_attention_heads as usize;
        let v_hd = self.config.attention_head_dim as usize;
        let a_heads = self.config.audio_num_attention_heads as usize;
        let a_hd = self.config.audio_attention_head_dim as usize;
        let p = format!("transformer_blocks.{block_index}");
        let fused_quant = !matches!(lane, QuantLane::Bf16 | QuantLane::Fp16);

        let lin = |label: &str, suffix: &str, in_f: usize, out_f: usize| {
            let key = format!("{p}.{suffix}");
            let eff_lane = ltx25_tensor_lane(lane, &key);
            BlockKernelOp::Linear {
                label: label.into(),
                weight_key: key,
                in_features: in_f,
                out_features: out_f,
                lane: eff_lane,
            }
        };

        let ops = vec![
            // 1.1 Video self-attention
            BlockKernelOp::ModulatedNorm {
                label: "video_rms_adaln_attn1".into(),
                hidden_dim: vd,
                fused_with_quant: fused_quant,
            },
            lin("video_attn1_q", "attn1.to_q.weight", vd, vd),
            lin("video_attn1_k", "attn1.to_k.weight", vd, vd),
            lin("video_attn1_v", "attn1.to_v.weight", vd, vd),
            BlockKernelOp::QkRmsNormRope {
                label: "video_attn1_qk_rms_split_rope".into(),
                heads: v_heads,
                head_dim: v_hd,
                interleaved: false,
            },
            BlockKernelOp::Attention {
                label: "video_self_attn".into(),
                heads: v_heads,
                head_dim: v_hd,
                seq_len: video_tokens,
            },
            lin("video_attn1_out", "attn1.to_out.0.weight", vd, vd),
            // 1.2 Audio self-attention
            BlockKernelOp::ModulatedNorm {
                label: "audio_rms_adaln_attn1".into(),
                hidden_dim: ad,
                fused_with_quant: fused_quant,
            },
            lin("audio_attn1_q", "audio_attn1.to_q.weight", ad, ad),
            lin("audio_attn1_k", "audio_attn1.to_k.weight", ad, ad),
            lin("audio_attn1_v", "audio_attn1.to_v.weight", ad, ad),
            BlockKernelOp::QkRmsNormRope {
                label: "audio_attn1_qk_rms_split_rope".into(),
                heads: a_heads,
                head_dim: a_hd,
                interleaved: false,
            },
            BlockKernelOp::Attention {
                label: "audio_self_attn".into(),
                heads: a_heads,
                head_dim: a_hd,
                seq_len: audio_tokens,
            },
            lin("audio_attn1_out", "audio_attn1.to_out.0.weight", ad, ad),
            // 2.1 Video-Text cross-attention
            BlockKernelOp::ModulatedNorm {
                label: "video_rms_adaln_attn2".into(),
                hidden_dim: vd,
                fused_with_quant: fused_quant,
            },
            lin("video_attn2_q", "attn2.to_q.weight", vd, vd),
            lin(
                "video_attn2_k",
                "attn2.to_k.weight",
                self.config.cross_attention_dim as usize,
                vd,
            ),
            lin(
                "video_attn2_v",
                "attn2.to_v.weight",
                self.config.cross_attention_dim as usize,
                vd,
            ),
            BlockKernelOp::Attention {
                label: "video_text_cross_attn".into(),
                heads: v_heads,
                head_dim: v_hd,
                seq_len: video_tokens,
            },
            lin("video_attn2_out", "attn2.to_out.0.weight", vd, vd),
            // 2.2 Audio-Text cross-attention
            BlockKernelOp::ModulatedNorm {
                label: "audio_rms_adaln_attn2".into(),
                hidden_dim: ad,
                fused_with_quant: fused_quant,
            },
            lin("audio_attn2_q", "audio_attn2.to_q.weight", ad, ad),
            lin(
                "audio_attn2_k",
                "audio_attn2.to_k.weight",
                self.config.audio_cross_attention_dim as usize,
                ad,
            ),
            lin(
                "audio_attn2_v",
                "audio_attn2.to_v.weight",
                self.config.audio_cross_attention_dim as usize,
                ad,
            ),
            BlockKernelOp::Attention {
                label: "audio_text_cross_attn".into(),
                heads: a_heads,
                head_dim: a_hd,
                seq_len: audio_tokens,
            },
            lin("audio_attn2_out", "audio_attn2.to_out.0.weight", ad, ad),
            // 3. Bidirectional AV cross-modal attention (a2v + v2a)
            lin("a2v_q", "audio_to_video_attn.to_q.weight", vd, ad),
            lin("a2v_k", "audio_to_video_attn.to_k.weight", ad, ad),
            lin("a2v_v", "audio_to_video_attn.to_v.weight", ad, ad),
            BlockKernelOp::Attention {
                label: "audio_to_video_attn".into(),
                heads: a_heads,
                head_dim: a_hd,
                seq_len: video_tokens,
            },
            lin("a2v_out", "audio_to_video_attn.to_out.0.weight", ad, vd),
            lin("v2a_q", "video_to_audio_attn.to_q.weight", ad, ad),
            lin("v2a_k", "video_to_audio_attn.to_k.weight", vd, ad),
            lin("v2a_v", "video_to_audio_attn.to_v.weight", vd, ad),
            BlockKernelOp::Attention {
                label: "video_to_audio_attn".into(),
                heads: a_heads,
                head_dim: a_hd,
                seq_len: audio_tokens,
            },
            lin("v2a_out", "video_to_audio_attn.to_out.0.weight", ad, ad),
            // 4. Video & Audio GELU-tanh Feedforward
            BlockKernelOp::ModulatedNorm {
                label: "video_rms_adaln_ff".into(),
                hidden_dim: vd,
                fused_with_quant: fused_quant,
            },
            lin("video_ff_in", "ff.net.0.proj.weight", vd, v_ff),
            BlockKernelOp::GatedMlpResidual {
                label: "video_gelu_ff".into(),
                hidden_dim: vd,
                ff_dim: v_ff,
            },
            lin("video_ff_out", "ff.net.2.weight", v_ff, vd),
            BlockKernelOp::ModulatedNorm {
                label: "audio_rms_adaln_ff".into(),
                hidden_dim: ad,
                fused_with_quant: fused_quant,
            },
            lin("audio_ff_in", "audio_ff.net.0.proj.weight", ad, a_ff),
            BlockKernelOp::GatedMlpResidual {
                label: "audio_gelu_ff".into(),
                hidden_dim: ad,
                ff_dim: a_ff,
            },
            lin("audio_ff_out", "audio_ff.net.2.weight", a_ff, ad),
        ];

        Ltx25BlockPlan {
            block_index,
            name: p,
            estimated_ms: 9.0,
            ops,
        }
    }

    /// Build and verify an explicit `varena` VMM streaming schedule for a target GPU VRAM tier
    /// (`6 / 8 / 24 / 32 / 141 / 180 GiB`), workload grid, and quantization lane.
    pub fn plan_for_vram_tier(
        &self,
        vram_gib: f64,
        grid: &Ltx25LatentGrid,
        text_tokens: usize,
        lane: QuantLane,
    ) -> Result<Ltx25TierPlan> {
        let capacity_bytes = (vram_gib * 1024.0 * 1024.0 * 1024.0) as u64;
        let (pinned_bytes, block_bytes) = self.estimate_region_bytes_for_lane(lane);
        let activation_bytes = self.estimate_activation_bytes_av(
            1,
            grid.video_tokens(),
            grid.audio_tokens(),
            text_tokens,
            grid.latent_frames,
        );
        let budget = VmmBudget::new(capacity_bytes, pinned_bytes, activation_bytes)?;
        let specs: Vec<BlockGraphSpec> = (0..self.config.num_layers)
            .map(|idx| {
                let plan =
                    self.block_kernel_plan(idx, grid.video_tokens(), grid.audio_tokens(), lane);
                BlockGraphSpec {
                    block_index: plan.block_index,
                    name: plan.name,
                    region_bytes: block_bytes,
                    estimated_ms: plan.estimated_ms,
                    ops: plan.ops,
                }
            })
            .collect();
        let schedule = build_block_stream_schedule(&specs, &budget)?;
        let verification = verify_schedule(&schedule, &specs, &budget)?;
        Ok(Ltx25TierPlan {
            tier_gib: vram_gib,
            lane,
            pinned_bytes,
            block_count: self.config.num_layers,
            max_block_bytes: block_bytes,
            total_weight_bytes: pinned_bytes + block_bytes * (self.config.num_layers as u64),
            activation_bytes,
            budget,
            schedule,
            verification,
        })
    }
}

impl DitArchitecture for Ltx25Model {
    fn family(&self) -> ModelFamily {
        ModelFamily::Ltx25
    }

    fn variant_name(&self) -> String {
        Ltx25Model::variant_name(self)
    }

    fn component_name(&self) -> &'static str {
        Ltx25Model::component_name(self)
    }

    fn class_names(&self) -> &'static [&'static str] {
        Ltx25Model::class_names(self)
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        Ltx25Model::expected_tensors(self)
            .into_iter()
            .map(|t| ExpectedTensor {
                key: t.key,
                shape: t.shape,
                quantizable: t.quantizable,
                optional: t.optional,
            })
            .collect()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        Ltx25Model::block_groups(self)
            .into_iter()
            .map(|g| BlockGroupSpec {
                name: g.name,
                kind: match g.kind {
                    Ltx25BlockGroupKind::PinnedShared => BlockGroupKind::PinnedShared,
                    Ltx25BlockGroupKind::StreamedBlock => BlockGroupKind::StreamedBlock,
                },
                tensor_keys: g.tensor_keys,
            })
            .collect()
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        let pixel_frames = Ltx25LatentGrid::snap_frames_up(geom.frames.max(1));
        let lat_f = ((pixel_frames - 1) / LTX25_VAE_TEMPORAL_STRIDE + 1) as usize;
        let lat_h = (geom.height / LTX25_VAE_SPATIAL_STRIDE).max(1) as usize;
        let lat_w = (geom.width / LTX25_VAE_SPATIAL_STRIDE).max(1) as usize;
        let video_tokens = lat_f * lat_h * lat_w;
        let audio_tokens = audio_latent_frame_count(pixel_frames, LTX25_FPS);
        self.estimate_activation_bytes_av(
            geom.batch,
            video_tokens,
            audio_tokens,
            geom.text_tokens as usize,
            lat_f,
        )
    }

    fn default_schedule(&self, _geom: &DenoiseGeometry, steps: usize, turbo: bool) -> Vec<f64> {
        if turbo {
            build_ltx25_schedule(&Ltx25ScheduleKind::DistilledStage1)
        } else {
            build_ltx25_schedule(&Ltx25ScheduleKind::FullRectified { steps, shift: 1.0 })
        }
    }

    fn block_graph_spec(
        &self,
        block_index: usize,
        geom: &DenoiseGeometry,
        lane: QuantLane,
    ) -> BlockGraphSpec {
        let pixel_frames = Ltx25LatentGrid::snap_frames_up(geom.frames.max(1));
        let lat_f = ((pixel_frames - 1) / LTX25_VAE_TEMPORAL_STRIDE + 1) as usize;
        let lat_h = (geom.height / LTX25_VAE_SPATIAL_STRIDE).max(1) as usize;
        let lat_w = (geom.width / LTX25_VAE_SPATIAL_STRIDE).max(1) as usize;
        let video_tokens = lat_f * lat_h * lat_w;
        let audio_tokens = audio_latent_frame_count(pixel_frames, LTX25_FPS);
        let plan = self.block_kernel_plan(block_index, video_tokens, audio_tokens, lane);
        BlockGraphSpec {
            block_index: plan.block_index,
            name: plan.name,
            region_bytes: 0,
            estimated_ms: plan.estimated_ms,
            ops: plan.ops,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use ember_dit::graph::ResidencyMode;
    use tensorfs::format::{Body, ClassRef, Config, Dtype, Location, Tensor};

    use super::*;

    /// Verifies 100% bijective equality (every single key name AND exact tensor shape across
    /// all 4,091 tensors) between `Ltx25Model::ltx25_22b()` and the real
    /// `crates/tensorfs/families/ltx-2-5.json` canonical checkpoint specification!
    #[test]
    fn ltx25_22b_keys_and_shapes_match_tensorfs_family_100_percent() {
        let family_json: serde_json::Value =
            serde_json::from_str(include_str!("../../../tensorfs/families/ltx-2-5.json"))
                .expect("valid ltx-2-5.json family spec");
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

        let model = Ltx25Model::ltx25_22b();
        let expected = model.expected_tensors();
        assert_eq!(
            expected.len(),
            LTX25_TRANSFORMER_TENSOR_COUNT,
            "LTX-2.5 22B has exactly 4091 transformer tensors (59 pinned + 48 * 84 blocks)"
        );
        assert_eq!(canonical.len(), expected.len());

        let rust_map: BTreeMap<String, Vec<u64>> = expected
            .into_iter()
            .map(|t| (t.key, t.shape))
            .collect();
        assert_eq!(rust_map, canonical);

        // Verify block groups partition all 4091 tensors cleanly into 1 pinned + 48 streamed blocks.
        let groups = model.block_groups();
        assert_eq!(groups.len(), 1 + 48);
        assert_eq!(groups[0].tensor_keys.len(), LTX25_PINNED_TENSOR_COUNT);
        for g in &groups[1..] {
            assert_eq!(g.tensor_keys.len(), LTX25_TENSORS_PER_BLOCK);
        }
        let grouped_count: usize = groups.iter().map(|g| g.tensor_keys.len()).sum();
        assert_eq!(grouped_count, LTX25_TRANSFORMER_TENSOR_COUNT);
    }

    #[test]
    fn from_component_infers_ltx25_22b_regardless_of_tensor_order() {
        let model = Ltx25Model::ltx25_22b();
        let base_tensors: Vec<Tensor> = model
            .expected_tensors()
            .into_iter()
            .map(|exp| {
                let len = Dtype::BF16.byte_len(&exp.shape).unwrap();
                Tensor {
                    key: exp.key,
                    dtype: Dtype::BF16,
                    shape: exp.shape,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: len,
                    }),
                }
            })
            .collect();

        for reversed in [false, true] {
            let mut tensors = base_tensors.clone();
            if reversed {
                tensors.reverse();
            }
            let comp = Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.43.0", "LTX2VideoTransformer3DModel"),
                config: Config::new(),
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            };
            assert!(looks_like_ltx25_component(&comp));
            let inferred = Ltx25Config::from_component(&comp).unwrap();
            assert_eq!(inferred, Ltx25Config::ltx25_22b());
        }
    }

    #[test]
    fn quantization_policy_matches_packages_ltx25_quantize_py() {
        // Pinned embedders, tables, proj_in/out always stay BF16.
        for pinned in [
            "proj_in.weight",
            "audio_proj_in.weight",
            "proj_out.weight",
            "audio_proj_out.weight",
            "time_embed.linear.weight",
            "av_cross_attn_video_scale_shift.linear.weight",
            "keyframes_abs_pos_embedding",
            "scale_shift_table",
        ] {
            assert_eq!(
                ltx25_tensor_lane(QuantLane::Int8ConvRot, pinned),
                QuantLane::Bf16
            );
            assert_eq!(ltx25_tensor_lane(QuantLane::Nvfp4, pinned), QuantLane::Bf16);
        }

        // Non-quantized block tensors (gates, norms, biases, tables) stay BF16.
        for keep_bf16 in [
            "transformer_blocks.0.attn1.to_gate_logits.weight",
            "transformer_blocks.0.attn1.to_q.bias",
            "transformer_blocks.0.attn1.norm_q.weight",
            "transformer_blocks.0.audio_attn1.norm_k.weight",
            "transformer_blocks.0.scale_shift_table",
            "transformer_blocks.0.video_a2v_cross_attn_scale_shift_table",
            "transformer_blocks.0.audio_ff.net.0.proj.bias",
        ] {
            assert_eq!(
                ltx25_tensor_lane(QuantLane::Int8ConvRot, keep_bf16),
                QuantLane::Bf16
            );
            assert_eq!(
                ltx25_tensor_lane(QuantLane::Fp8Rowwise, keep_bf16),
                QuantLane::Bf16
            );
        }

        // Quantized block linears follow checkpoint lane (`int8.convrot`, `fp8.rowwise`, `nvfp4`).
        for quant in [
            "transformer_blocks.12.attn1.to_q.weight",
            "transformer_blocks.12.attn2.to_out.0.weight",
            "transformer_blocks.12.audio_attn1.to_k.weight",
            "transformer_blocks.12.audio_attn2.to_v.weight",
            "transformer_blocks.12.audio_to_video_attn.to_q.weight",
            "transformer_blocks.12.video_to_audio_attn.to_out.0.weight",
            "transformer_blocks.12.ff.net.0.proj.weight",
            "transformer_blocks.12.ff.net.2.weight",
            "transformer_blocks.12.audio_ff.net.0.proj.weight",
            "transformer_blocks.12.audio_ff.net.2.weight",
        ] {
            assert_eq!(
                ltx25_tensor_lane(QuantLane::Int8ConvRot, quant),
                QuantLane::Int8ConvRot
            );
            assert_eq!(
                ltx25_tensor_lane(QuantLane::Fp8Rowwise, quant),
                QuantLane::Fp8Rowwise
            );
            assert_eq!(ltx25_tensor_lane(QuantLane::Nvfp4, quant), QuantLane::Nvfp4);
        }

        // Exactly 28 quantized matrices per block = 1344 across 48 blocks.
        let model = Ltx25Model::ltx25_22b();
        let q_count = model
            .expected_tensors()
            .iter()
            .filter(|t| is_quantizable_ltx25_key(&t.key))
            .count();
        assert_eq!(q_count, 48 * 28);
    }

    #[test]
    fn video_and_audio_rope_match_diffusers_fractional_causal_math() {
        let cfg = Ltx25Config::ltx25_22b();
        // Causal first frame spans [0, 1/24] s; second latent frame spans [1/24, 9/24] s.
        let v_coords = prepare_video_coords(&cfg, 2, 2, 2, 24.0);
        assert_eq!(v_coords.len(), 8);
        assert!((v_coords[0][0][0] - 0.0).abs() < 1e-12);
        assert!((v_coords[0][0][1] - 1.0 / 24.0).abs() < 1e-12);
        assert!((v_coords[4][0][0] - 1.0 / 24.0).abs() < 1e-12);
        assert!((v_coords[4][0][1] - 9.0 / 24.0).abs() < 1e-12);
        // Spatial pixel bounds: stride 32.
        assert_eq!(v_coords[0][1], [0.0, 32.0]);
        assert_eq!(v_coords[1][2], [32.0, 64.0]);

        // Video split RoPE: dim=4096 -> expected_freqs=2048, pad_size=2 leading (cos=1, sin=0).
        let (v_cos, v_sin) = build_video_rope_tables(&cfg, 2, 2, 2, 24.0);
        assert_eq!(v_cos.len(), 8 * 2048);
        assert_eq!(v_sin.len(), 8 * 2048);
        assert_eq!(v_cos[0], 1.0);
        assert_eq!(v_cos[1], 1.0);
        assert_eq!(v_sin[0], 0.0);
        assert_eq!(v_sin[1], 0.0);
        assert!(v_cos.iter().all(|v| v.is_finite()));
        assert!(v_sin.iter().all(|v| v.is_finite()));

        // Audio coords: scale=4, causal=1, hop/sr=0.01 -> frame 0 is [0.0, 0.01], frame 1 is [0.01, 0.05].
        let a_coords = prepare_audio_coords(&cfg, 3, 0);
        assert!((a_coords[0][0] - 0.0).abs() < 1e-12);
        assert!((a_coords[0][1] - 0.01).abs() < 1e-12);
        assert!((a_coords[1][0] - 0.01).abs() < 1e-12);
        assert!((a_coords[1][1] - 0.05).abs() < 1e-12);

        let (a_cos, a_sin) = build_audio_rope_tables(&cfg, 3);
        assert_eq!(a_cos.len(), 3 * 1024);
        assert_eq!(a_sin.len(), 3 * 1024);

        // Cross-modal RoPE: 1D temporal at dim=2048 -> 1024 freqs/token.
        let (ca_v_cos, _) = build_cross_attn_video_rope_tables(&cfg, 2, 2, 2, 24.0);
        let (ca_a_cos, _) = build_cross_attn_audio_rope_tables(&cfg, 3);
        assert_eq!(ca_v_cos.len(), 8 * 1024);
        assert_eq!(ca_a_cos.len(), 3 * 1024);
    }

    #[test]
    fn per_frame_modulation_and_retake_masks_match_se173() {
        let cfg = Ltx25Config::ltx25_22b();
        // 5 seconds at 24 fps = 121 pixel frames -> 16 latent frames, 704x1280 -> 22x40 = 880 tokens/frame.
        let grid = Ltx25LatentGrid::from_pixels(121, 704, 1280, 24.0).unwrap();
        assert_eq!(grid.latent_frames, 16);
        assert_eq!(grid.tokens_per_frame(), 880);
        assert_eq!(grid.video_tokens(), 14_080);
        assert_eq!(grid.audio_latent_frames, 126);

        let i2v = PerFrameModulationPlan::image_to_video(&grid, 0.975, 1000.0);
        assert_eq!(i2v.mod_rows, 16);
        assert_eq!(i2v.rows_per_frame, 880);
        assert_eq!(i2v.frame_timesteps[0], 0.0);
        assert!((i2v.frame_timesteps[1] - 975.0).abs() < 1e-4);
        assert!(i2v.mark_first_frame_keyframe);
        assert!((i2v.memory_reduction_factor(grid.video_tokens()) - 880.0).abs() < 1e-6);

        // Retake span [1.0, 2.0) s holds frames outside [1.0, 2.0) clean (t=0) and denoises inside.
        let retake = PerFrameModulationPlan::retake(&cfg, &grid, Some((1.0, 2.0)), Some((1.0, 2.0)), 1.0);
        assert_eq!(retake.frame_timesteps[0], 0.0);
        assert!(retake.frame_timesteps.contains(&1000.0));
        assert_eq!(retake.video_sigma, 1000.0);
        assert_eq!(retake.audio_sigma, 1000.0);
    }

    #[test]
    fn distilled_scheduler_masked_euler_and_guidance_math() {
        let s1 = build_ltx25_schedule(&Ltx25ScheduleKind::DistilledStage1);
        assert_eq!(s1.len(), 9);
        assert_eq!(s1[0], 1.0);
        assert_eq!(*s1.last().unwrap(), 0.0);
        for w in s1.windows(2) {
            assert!(w[0] > w[1]);
        }

        let refine = build_ltx25_schedule(&Ltx25ScheduleKind::DistilledRefine);
        assert_eq!(refine, vec![0.909375, 0.725, 0.421875, 0.0]);

        // Masked Euler holds index 0 at `clean[0]` and integrates index 1 to `x0`.
        let clean = [42.0_f32, 0.25];
        let x1 = [42.0_f32, -0.75];
        let velocity = [999.0_f32, x1[1] - clean[1]];
        let mask = [0.0_f32, 1.0];
        let mut x = x1;
        for w in s1.windows(2) {
            ltx25_euler_step_masked(&mut x, &velocity, &clean, &mask, w[0], w[1], 0.0, None);
        }
        assert_eq!(x[0], 42.0);
        assert!((x[1] - clean[1]).abs() < 1e-5);

        // CFG + STG + modality guidance blend.
        let cond = [2.0_f32, -1.0];
        let uncond = [1.0_f32, 0.0];
        let stg = [1.5_f32, -0.5];
        let iso = [1.0_f32, -1.0];
        let mut out = [0.0_f32; 2];
        combine_ltx25_guidance(&cond, Some(&uncond), Some(&stg), Some(&iso), 3.0, 1.0, 3.0, &mut out);
        // i=0: 2 + 2*(1) + 1*(0.5) + 2*(1) = 6.5
        // i=1: -1 + 2*(-1) + 1*(-0.5) + 2*(0) = -3.5
        assert!((out[0] - 6.5).abs() < 1e-6);
        assert!((out[1] - (-3.5)).abs() < 1e-6);
    }

    #[test]
    fn varena_block_group_decomposition_verifies_across_all_gpu_tiers() {
        let model = Ltx25Model::ltx25_22b();
        // Half-res stage-1 2s clip (512x320, 49 frames -> 7x10x16 = 1120 video tokens, 51 audio tokens).
        let grid = Ltx25LatentGrid::from_pixels(49, 320, 512, 24.0).unwrap();

        for &tier_gib in &LTX25_GPU_TIERS_GIB {
            // Consumer 6/8 GiB tiers stream cleanly with `int8.convrot` (~470 MiB/block);
            // 24/32/141/180 GiB tiers verify cleanly even in `bf16` (~910 MiB/block)!
            let lane = if tier_gib <= 8.0 {
                QuantLane::Int8ConvRot
            } else {
                QuantLane::Bf16
            };
            let plan = model
                .plan_for_vram_tier(tier_gib, &grid, 128, lane)
                .unwrap_or_else(|e| panic!("tier {tier_gib} GiB ({lane:?}) failed: {e}"));
            assert!(plan.verification.zero_budget_overflow);
            assert!(plan.verification.zero_use_before_ready);
            assert!(plan.verification.wddm_safe);
            assert_eq!(plan.verification.blocks_launched, 48);
            if tier_gib >= 141.0 {
                assert_eq!(plan.schedule.mode, ResidencyMode::FullResident);
            } else if tier_gib <= 24.0 {
                assert_ne!(plan.schedule.mode, ResidencyMode::FullResident);
            }
        }
    }
}
