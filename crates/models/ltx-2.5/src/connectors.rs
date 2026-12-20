//! LTX-2.5 262-tensor text connector stack (`LTX2TextConnectors`: `video_connector` +
//! `audio_connector`) built cleanly on `strassen::v1` (`#![forbid(unsafe_code)]`).
//!
//! Architecture (bijective 262/262 with `crates/tensorfs/families/ltx-2-5.json` and Diffusers
//! `LTX2TextConnectors`):
//! - Per-token, per-layer RMSNorm across `caption_channels` (`3840`) on the stacked 49-layer
//!   Gemma 4 hidden states (`[B, L, 3840, 49]` / `[B, L, 188160]`), masking padded positions to
//!   zero, and modality rescaling by `sqrt(hidden_dim / caption_channels)`.
//! - Non-quantized per-modality input projections (`video_text_proj_in [4096, 188160]` + bias,
//!   `audio_text_proj_in [2048, 188160]` + bias).
//! - Exact Diffusers `_replace_padded_with_learnable_registers`: packs valid tokens (`mask == true`)
//!   to the front in relative order and fills trailing positions `num_valid..L` from tiled
//!   `learnable_registers` (`[128, 4096]` / `[128, 2048]`) indexed by absolute sequence position
//!   `pos % num_registers`, setting the updated attention mask to all-valid.
//! - `video_connector`: 8 self-attention + GELU-tanh FFN blocks (`32 × 128 = 4096`, full-width
//!   QK-RMSNorm, 1D fractional split-half per-head RoPE, per-head `2 * sigmoid(to_gate_logits)`
//!   gating, `ff 4096 -> 16384 -> 4096`) + weightless final `RMSNorm`.
//! - `audio_connector`: 8 self-attention + GELU-tanh FFN blocks (`32 × 64 = 2048`, full-width
//!   QK-RMSNorm, 1D fractional split-half per-head RoPE, per-head `2 * sigmoid(to_gate_logits)`
//!   gating, `ff 2048 -> 8192 -> 2048`) + weightless final `RMSNorm`.
//! - Quantization policy (`QuantPolicy` supporting `int8.convrot` / `fp8.rowwise`) matches
//!   `packages/ltx-2.5/ltx_2_5/quantize.py`: exactly the `96` block linear weights (`to_q/k/v`,
//!   `to_out.0`, `ff.net.0.proj`, `ff.net.2`) are quantizable; input projections, learnable
//!   registers, attention gate logits, QK norms, and all biases remain BF16.

use serde::{Deserialize, Serialize};
use strassen::QuantLane;
use strassen::ctx::StepCtx;
use strassen::nn::{
    AdalnTable, AttnSpec, Attention, Linear, LinearPrologue, RMSNorm, RopeLayout, RopeTable,
    UlyssesMode, add_in_place, contiguous, copy_into, scale_in_place, to_dtype, to_layout,
};
use strassen::tensor::{DType, Layout, Tensor};
use strassen::weights::{
    PinnedModule, StreamedBlocks, WeightLoader, WeightManifest, WeightTensor,
};
use tensorfs::format::Component;

use crate::{LTX25_ROPE_THETA, Ltx25Error, Ltx25ExpectedTensor, Ltx25RopeType, Result};

pub const LTX25_CONNECTORS_TENSOR_COUNT: usize = 262;
pub const LTX25_CONNECTORS_PINNED_TENSOR_COUNT: usize = 6;
pub const LTX25_CONNECTOR_TENSORS_PER_BLOCK: usize = 16;
pub const LTX25_CONNECTORS_QUANTIZABLE_TENSOR_COUNT: usize = 96;
pub const LTX25_CONNECTORS_CAPTION_CHANNELS: usize = 3840;
pub const LTX25_CONNECTORS_TEXT_PROJ_IN_FACTOR: usize = 49;
pub const LTX25_CONNECTORS_DEFAULT_ROPE_BASE_SEQ_LEN: usize = 4096;
pub const LTX25_CONNECTORS_DEFAULT_LEARNABLE_REGISTERS: usize = 128;

// ============================================================================
// Configuration & Quantization Policy
// ============================================================================

/// Configuration for LTX-2.5 `LTX2TextConnectors` (`video_connector` + `audio_connector`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ltx25ConnectorsConfig {
    pub caption_channels: usize,
    pub text_proj_in_factor: usize,
    pub per_modality_projections: bool,
    pub proj_bias: bool,
    pub video_hidden_dim: usize,
    pub audio_hidden_dim: usize,
    pub video_connector_num_attention_heads: usize,
    pub video_connector_attention_head_dim: usize,
    pub video_connector_num_layers: usize,
    pub video_connector_num_learnable_registers: Option<usize>,
    pub video_gated_attn: bool,
    pub audio_connector_num_attention_heads: usize,
    pub audio_connector_attention_head_dim: usize,
    pub audio_connector_num_layers: usize,
    pub audio_connector_num_learnable_registers: Option<usize>,
    pub audio_gated_attn: bool,
    pub connector_rope_base_seq_len: usize,
    pub rope_theta: f64,
    pub rope_double_precision: bool,
    pub causal_temporal_positioning: bool,
    pub rope_type: Ltx25RopeType,
    pub mlp_ratio: usize,
    pub norm_eps: f32,
}

impl Ltx25ConnectorsConfig {
    /// Canonical LTX-2.5 262-tensor `LTX2TextConnectors` configuration (bijective with
    /// `crates/tensorfs/families/ltx-2-5.json` and `lightricks/ltx-2.5` `connectors/config.json`).
    pub fn ltx25() -> Self {
        Self {
            caption_channels: LTX25_CONNECTORS_CAPTION_CHANNELS,
            text_proj_in_factor: LTX25_CONNECTORS_TEXT_PROJ_IN_FACTOR,
            per_modality_projections: true,
            proj_bias: true,
            video_hidden_dim: 4096,
            audio_hidden_dim: 2048,
            video_connector_num_attention_heads: 32,
            video_connector_attention_head_dim: 128,
            video_connector_num_layers: 8,
            video_connector_num_learnable_registers: Some(
                LTX25_CONNECTORS_DEFAULT_LEARNABLE_REGISTERS,
            ),
            video_gated_attn: true,
            audio_connector_num_attention_heads: 32,
            audio_connector_attention_head_dim: 64,
            audio_connector_num_layers: 8,
            audio_connector_num_learnable_registers: Some(
                LTX25_CONNECTORS_DEFAULT_LEARNABLE_REGISTERS,
            ),
            audio_gated_attn: true,
            connector_rope_base_seq_len: LTX25_CONNECTORS_DEFAULT_ROPE_BASE_SEQ_LEN,
            rope_theta: LTX25_ROPE_THETA,
            rope_double_precision: true,
            causal_temporal_positioning: false,
            rope_type: Ltx25RopeType::Split,
            mlp_ratio: 4,
            norm_eps: 1e-6,
        }
    }

    #[inline]
    pub fn text_encoder_dim(&self) -> usize {
        self.caption_channels * self.text_proj_in_factor
    }

    #[inline]
    pub fn video_dim(&self) -> usize {
        self.video_connector_num_attention_heads * self.video_connector_attention_head_dim
    }

    #[inline]
    pub fn audio_dim(&self) -> usize {
        self.audio_connector_num_attention_heads * self.audio_connector_attention_head_dim
    }

    #[inline]
    pub fn video_ff_dim(&self) -> usize {
        self.video_dim() * self.mlp_ratio
    }

    #[inline]
    pub fn audio_ff_dim(&self) -> usize {
        self.audio_dim() * self.mlp_ratio
    }

    /// Validate all connector dimensions and invariants.
    pub fn validate(&self) -> Result<()> {
        if !self.per_modality_projections {
            return Err(Ltx25Error::Config(
                "Ltx25TextConnectors requires per_modality_projections=true (LTX-2.5)".into(),
            ));
        }
        if self.caption_channels == 0 || self.text_proj_in_factor == 0 {
            return Err(Ltx25Error::Config(format!(
                "caption_channels ({}) and text_proj_in_factor ({}) must be > 0",
                self.caption_channels, self.text_proj_in_factor
            )));
        }
        if self.caption_channels.checked_mul(self.text_proj_in_factor).is_none() {
            return Err(Ltx25Error::Config("text_encoder_dim overflow".into()));
        }
        if self.video_connector_num_attention_heads == 0
            || self.video_connector_attention_head_dim == 0
            || !self.video_connector_attention_head_dim.is_multiple_of(2)
        {
            return Err(Ltx25Error::Config(format!(
                "video connector requires positive heads ({}) and positive even head_dim ({})",
                self.video_connector_num_attention_heads, self.video_connector_attention_head_dim
            )));
        }
        if self.audio_connector_num_attention_heads == 0
            || self.audio_connector_attention_head_dim == 0
            || !self.audio_connector_attention_head_dim.is_multiple_of(2)
        {
            return Err(Ltx25Error::Config(format!(
                "audio connector requires positive heads ({}) and positive even head_dim ({})",
                self.audio_connector_num_attention_heads, self.audio_connector_attention_head_dim
            )));
        }
        if self.video_hidden_dim != self.video_dim() {
            return Err(Ltx25Error::Config(format!(
                "video_hidden_dim ({}) must equal video heads * head_dim ({})",
                self.video_hidden_dim,
                self.video_dim()
            )));
        }
        if self.audio_hidden_dim != self.audio_dim() {
            return Err(Ltx25Error::Config(format!(
                "audio_hidden_dim ({}) must equal audio heads * head_dim ({})",
                self.audio_hidden_dim,
                self.audio_dim()
            )));
        }
        if let Some(r) = self.video_connector_num_learnable_registers
            && r == 0
        {
            return Err(Ltx25Error::Config(
                "video_connector_num_learnable_registers must be >= 1 when present".into(),
            ));
        }
        if let Some(r) = self.audio_connector_num_learnable_registers
            && r == 0
        {
            return Err(Ltx25Error::Config(
                "audio_connector_num_learnable_registers must be >= 1 when present".into(),
            ));
        }
        if self.connector_rope_base_seq_len == 0 {
            return Err(Ltx25Error::Config(
                "connector_rope_base_seq_len must be >= 1".into(),
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(Ltx25Error::Config(format!(
                "rope_theta must be positive and finite, got {}",
                self.rope_theta
            )));
        }
        if self.mlp_ratio == 0 {
            return Err(Ltx25Error::Config("mlp_ratio must be >= 1".into()));
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(Ltx25Error::Config(format!(
                "norm_eps must be positive and finite, got {}",
                self.norm_eps
            )));
        }
        Ok(())
    }

    /// Infer configuration from a `tensorfs` `connectors` [`Component`] (reading embedded JSON
    /// config first, and falling back to tensor key/shape inspection when config is empty).
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::ltx25();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        let get_usize = |k: &str| {
            json.get(k)
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
        };
        let get_f64 = |k: &str| json.get(k).and_then(serde_json::Value::as_f64);
        let get_bool = |k: &str| json.get(k).and_then(serde_json::Value::as_bool);

        let mut max_v_blk: Option<usize> = None;
        let mut max_a_blk: Option<usize> = None;
        let mut v_dim: Option<usize> = None;
        let mut a_dim: Option<usize> = None;
        let mut text_dim: Option<usize> = None;
        let mut v_heads: Option<usize> = None;
        let mut a_heads: Option<usize> = None;
        let mut v_ff: Option<usize> = None;
        let mut v_regs: Option<usize> = None;
        let mut a_regs: Option<usize> = None;
        let mut saw_proj_bias = false;
        let mut saw_v_gate = false;
        let mut saw_a_gate = false;

        for t in &component.tensors {
            if let Some(rest) = t.key.strip_prefix("video_connector.transformer_blocks.")
                && let Some((idx_s, _)) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                max_v_blk = Some(max_v_blk.map_or(idx, |m| m.max(idx)));
            }
            if let Some(rest) = t.key.strip_prefix("audio_connector.transformer_blocks.")
                && let Some((idx_s, _)) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                max_a_blk = Some(max_a_blk.map_or(idx, |m| m.max(idx)));
            }
            match t.key.as_str() {
                "video_text_proj_in.weight" if t.shape.len() == 2 => {
                    v_dim = usize::try_from(t.shape[0]).ok();
                    text_dim = usize::try_from(t.shape[1]).ok();
                }
                "video_text_proj_in.bias" | "audio_text_proj_in.bias" => {
                    saw_proj_bias = true;
                }
                "audio_text_proj_in.weight" if t.shape.len() == 2 => {
                    a_dim = usize::try_from(t.shape[0]).ok();
                    if text_dim.is_none() {
                        text_dim = usize::try_from(t.shape[1]).ok();
                    }
                }
                "video_connector.learnable_registers" if t.shape.len() == 2 => {
                    v_regs = usize::try_from(t.shape[0]).ok();
                    if v_dim.is_none() {
                        v_dim = usize::try_from(t.shape[1]).ok();
                    }
                }
                "audio_connector.learnable_registers" if t.shape.len() == 2 => {
                    a_regs = usize::try_from(t.shape[0]).ok();
                    if a_dim.is_none() {
                        a_dim = usize::try_from(t.shape[1]).ok();
                    }
                }
                "video_connector.transformer_blocks.0.attn1.to_gate_logits.weight"
                    if t.shape.len() == 2 =>
                {
                    v_heads = usize::try_from(t.shape[0]).ok();
                    saw_v_gate = true;
                }
                "audio_connector.transformer_blocks.0.attn1.to_gate_logits.weight"
                    if t.shape.len() == 2 =>
                {
                    a_heads = usize::try_from(t.shape[0]).ok();
                    saw_a_gate = true;
                }
                "video_connector.transformer_blocks.0.ff.net.0.proj.weight"
                    if t.shape.len() == 2 =>
                {
                    v_ff = usize::try_from(t.shape[0]).ok();
                }
                _ => {}
            }
        }

        if let Some(v) = get_usize("caption_channels") {
            cfg.caption_channels = v;
        }
        if let Some(v) = get_usize("text_proj_in_factor") {
            cfg.text_proj_in_factor = v;
        } else if let Some(td) = text_dim
            && td.is_multiple_of(cfg.caption_channels)
        {
            cfg.text_proj_in_factor = td / cfg.caption_channels;
        }
        if let Some(v) = get_bool("per_modality_projections") {
            cfg.per_modality_projections = v;
        }
        if let Some(v) = get_bool("proj_bias") {
            cfg.proj_bias = v;
        } else if !component.tensors.is_empty() {
            cfg.proj_bias = saw_proj_bias;
        }

        if let Some(v) = get_usize("video_hidden_dim").or(v_dim) {
            cfg.video_hidden_dim = v;
        }
        if let Some(v) = get_usize("audio_hidden_dim").or(a_dim) {
            cfg.audio_hidden_dim = v;
        }
        if let Some(v) = get_usize("video_connector_num_attention_heads").or(v_heads) {
            cfg.video_connector_num_attention_heads = v;
        }
        if let Some(v) = get_usize("video_connector_attention_head_dim") {
            cfg.video_connector_attention_head_dim = v;
        } else if cfg.video_connector_num_attention_heads > 0
            && cfg.video_hidden_dim.is_multiple_of(cfg.video_connector_num_attention_heads)
        {
            cfg.video_connector_attention_head_dim =
                cfg.video_hidden_dim / cfg.video_connector_num_attention_heads;
        }
        if let Some(v) = get_usize("audio_connector_num_attention_heads").or(a_heads) {
            cfg.audio_connector_num_attention_heads = v;
        }
        if let Some(v) = get_usize("audio_connector_attention_head_dim") {
            cfg.audio_connector_attention_head_dim = v;
        } else if cfg.audio_connector_num_attention_heads > 0
            && cfg.audio_hidden_dim.is_multiple_of(cfg.audio_connector_num_attention_heads)
        {
            cfg.audio_connector_attention_head_dim =
                cfg.audio_hidden_dim / cfg.audio_connector_num_attention_heads;
        }
        if let Some(v) = get_usize("video_connector_num_layers").or_else(|| max_v_blk.map(|m| m + 1))
        {
            cfg.video_connector_num_layers = v;
        }
        if let Some(v) = get_usize("audio_connector_num_layers").or_else(|| max_a_blk.map(|m| m + 1))
        {
            cfg.audio_connector_num_layers = v;
        }
        if let Some(raw) = json.get("video_connector_num_learnable_registers") {
            cfg.video_connector_num_learnable_registers = if raw.is_null() {
                None
            } else {
                raw.as_u64().and_then(|v| usize::try_from(v).ok())
            };
        } else if !component.tensors.is_empty() {
            cfg.video_connector_num_learnable_registers = v_regs;
        }
        if let Some(raw) = json.get("audio_connector_num_learnable_registers") {
            cfg.audio_connector_num_learnable_registers = if raw.is_null() {
                None
            } else {
                raw.as_u64().and_then(|v| usize::try_from(v).ok())
            };
        } else if !component.tensors.is_empty() {
            cfg.audio_connector_num_learnable_registers = a_regs;
        }
        if let Some(v) = get_bool("video_gated_attn") {
            cfg.video_gated_attn = v;
        } else if !component.tensors.is_empty() {
            cfg.video_gated_attn = saw_v_gate;
        }
        if let Some(v) = get_bool("audio_gated_attn") {
            cfg.audio_gated_attn = v;
        } else if !component.tensors.is_empty() {
            cfg.audio_gated_attn = saw_a_gate;
        }
        if let Some(v) = get_usize("connector_rope_base_seq_len") {
            cfg.connector_rope_base_seq_len = v;
        }
        if let Some(v) = get_f64("rope_theta") {
            cfg.rope_theta = v;
        }
        if let Some(v) = get_bool("rope_double_precision") {
            cfg.rope_double_precision = v;
        }
        if let Some(v) = get_bool("causal_temporal_positioning") {
            cfg.causal_temporal_positioning = v;
        }
        if let Some(s) = json.get("rope_type").and_then(serde_json::Value::as_str) {
            cfg.rope_type = match s {
                "split" => Ltx25RopeType::Split,
                "interleaved" => Ltx25RopeType::Interleaved,
                other => {
                    return Err(Ltx25Error::Config(format!(
                        "unsupported LTX-2.5 connector rope_type {other:?}"
                    )));
                }
            };
        }
        if let Some(ff) = v_ff
            && cfg.video_hidden_dim > 0
            && ff.is_multiple_of(cfg.video_hidden_dim)
        {
            cfg.mlp_ratio = ff / cfg.video_hidden_dim;
        }
        if let Some(eps) = get_f64("norm_eps") {
            cfg.norm_eps = eps as f32;
        }

        cfg.validate()?;
        Ok(cfg)
    }

    /// Single-source-of-truth weight manifest derived directly from [`Ltx25TextConnectors::load`].
    pub fn manifest(&self) -> Result<WeightManifest> {
        let loader = WeightLoader::manifest();
        let _ = Ltx25TextConnectors::load(self.clone(), &loader)?;
        Ok(loader.finish_manifest())
    }

    /// Expected tensors derived from [`Self::manifest`].
    pub fn expected_tensors(&self) -> Result<Vec<Ltx25ExpectedTensor>> {
        Ok(self
            .manifest()?
            .to_expected_tensors()
            .into_iter()
            .map(|t| Ltx25ExpectedTensor {
                key: t.key,
                shape: t.shape,
                quantizable: t.quantizable,
                optional: t.optional,
            })
            .collect())
    }
}

/// Detect whether a `tensorfs` [`Component`] represents an LTX-2.5 `LTX2TextConnectors` stack.
pub fn looks_like_ltx25_connectors_component(component: &Component) -> bool {
    if component.class.name == "LTX2TextConnectors" {
        return true;
    }
    let has_v_proj = component
        .tensors
        .iter()
        .any(|t| t.key == "video_text_proj_in.weight");
    let has_a_proj = component
        .tensors
        .iter()
        .any(|t| t.key == "audio_text_proj_in.weight");
    let has_v_blk = component
        .tensors
        .iter()
        .any(|t| t.key.starts_with("video_connector.transformer_blocks.0."));
    let has_a_blk = component
        .tensors
        .iter()
        .any(|t| t.key.starts_with("audio_connector.transformer_blocks.0."));
    has_v_proj && has_a_proj && has_v_blk && has_a_blk
}

/// Exact quantization eligibility predicate for `connectors` weights, matching
/// `packages/ltx-2.5/ltx_2_5/quantize.py` (`INT8` / `FP8` recipes):
/// - Included (`96` tensors): `*_connector.transformer_blocks.*.attn1.to_{q,k,v}.weight`,
///   `*_connector.transformer_blocks.*.attn1.to_out.0.weight`,
///   `*_connector.transformer_blocks.*.ff.net.0.proj.weight`, and
///   `*_connector.transformer_blocks.*.ff.net.2.weight`.
/// - Excluded (kept BF16): `video_text_proj_in.*`, `audio_text_proj_in.*`, `learnable_registers`,
///   `to_gate_logits.*`, `norm_q.weight`, `norm_k.weight`, and all biases.
pub fn is_quantizable_ltx25_connector_key(key: &str) -> bool {
    let in_block = key.starts_with("video_connector.transformer_blocks.")
        || key.starts_with("audio_connector.transformer_blocks.");
    if !in_block {
        return false;
    }
    key.ends_with(".attn1.to_q.weight")
        || key.ends_with(".attn1.to_k.weight")
        || key.ends_with(".attn1.to_v.weight")
        || key.ends_with(".attn1.to_out.0.weight")
        || key.ends_with(".ff.net.0.proj.weight")
        || key.ends_with(".ff.net.2.weight")
}

/// Effective [`QuantLane`] for a `connectors` tensor key under `requested_lane`.
pub fn ltx25_connector_tensor_lane(requested_lane: QuantLane, key: &str) -> QuantLane {
    if is_quantizable_ltx25_connector_key(key) {
        requested_lane
    } else {
        QuantLane::Bf16
    }
}

// ============================================================================
// 1D Connector RoPE & Learnable Register Packing
// ============================================================================

/// Build 1D fractional RoPE `(cos, sin)` tables matching Diffusers `LTX2RotaryPosEmbed1d`:
/// - `grid[t] = (t as f32) / (base_seq_len as f32)`
/// - `omega[i] = (theta.powf(i / (steps - 1)) * pi / 2)` (`steps = dim / 2`, computed in `f64`
///   when `double_precision == true`, then cast to `f32`)
/// - `angle[t, i] = (grid[t] * 2.0 - 1.0) * omega[i]`
///
/// Returned flat buffers have length `seq_len * (dim / 2)`, row-major `[seq_len, heads, head_dim / 2]`.
pub fn build_connector_1d_rope_tables(
    seq_len: usize,
    dim: usize,
    base_seq_len: usize,
    theta: f64,
    double_precision: bool,
) -> (Vec<f32>, Vec<f32>) {
    debug_assert!(dim > 0 && dim.is_multiple_of(2));
    debug_assert!(base_seq_len > 0);
    let steps = dim / 2;
    let base_freqs: Vec<f32> = (0..steps)
        .map(|i| {
            if double_precision {
                let lin = if steps <= 1 {
                    0.0_f64
                } else {
                    (i as f64) / ((steps - 1) as f64)
                };
                (theta.powf(lin) * std::f64::consts::FRAC_PI_2) as f32
            } else {
                let lin = if steps <= 1 {
                    0.0_f32
                } else {
                    (i as f32) / ((steps - 1) as f32)
                };
                (theta as f32).powf(lin) * std::f32::consts::FRAC_PI_2
            }
        })
        .collect();

    let mut cos_table = Vec::with_capacity(seq_len * steps);
    let mut sin_table = Vec::with_capacity(seq_len * steps);
    let inv_base = 1.0_f32 / (base_seq_len as f32);
    for t in 0..seq_len {
        let grid = (t as f32) * inv_base;
        let scaled = grid * 2.0_f32 - 1.0_f32;
        for &omega in &base_freqs {
            let angle = scaled * omega;
            cos_table.push(angle.cos());
            sin_table.push(angle.sin());
        }
    }
    (cos_table, sin_table)
}

fn build_connector_rope(
    ctx: &StepCtx,
    cfg: &Ltx25ConnectorsConfig,
    seq_len: usize,
    heads: usize,
    head_dim: usize,
) -> Result<RopeTable> {
    let layout = match cfg.rope_type {
        Ltx25RopeType::Split => RopeLayout::SplitHalf,
        Ltx25RopeType::Interleaved => RopeLayout::Interleaved,
    };
    if ctx.engine().is_dry_run() {
        let cos = ctx.alloc_persistent([seq_len, heads, head_dim / 2], DType::F32)?;
        let sin = ctx.alloc_persistent([seq_len, heads, head_dim / 2], DType::F32)?;
        return Ok(RopeTable::from_cos_sin(cos, sin, head_dim, layout)?);
    }
    let dim = heads * head_dim;
    let (cos_vals, sin_vals) = build_connector_1d_rope_tables(
        seq_len,
        dim,
        cfg.connector_rope_base_seq_len,
        cfg.rope_theta,
        cfg.rope_double_precision,
    );
    let cos = ctx.from_host_f32(&cos_vals, [seq_len, heads, head_dim / 2])?;
    let sin = ctx.from_host_f32(&sin_vals, [seq_len, heads, head_dim / 2])?;
    Ok(RopeTable::from_cos_sin(cos, sin, head_dim, layout)?)
}

/// Replace padded positions (`attention_mask == false`) with tiled `learnable_registers` into
/// caller-provided `out` (`[B, L, D]`), matching Diffusers `LTX2ConnectorTransformer1d`
/// (`_replace_padded_with_learnable_registers`) bit-for-bit:
///
/// 1. Valid tokens (`true`) are packed to the front of each sequence preserving their relative
///    order (identical to stable `argsort(1 - binary_mask)`).
/// 2. Trailing slots `num_valid..L` are filled from the tiled register sequence indexed by
///    **absolute** sequence position `pos % num_registers` (matching `torch.where` over the
///    pre-tiled `[L, D]` register buffer).
/// 3. Returns the updated all-`true` binary attention mask of length `B * L`.
pub fn replace_padded_with_learnable_registers_into(
    ctx: &StepCtx,
    hidden_states: &Tensor,
    learnable_registers: &Tensor,
    attention_mask: &[bool],
    out: &mut Tensor,
) -> Result<Vec<bool>> {
    hidden_states.validate_live()?;
    learnable_registers.validate_live()?;
    out.validate_live()?;

    if hidden_states.ndim() != 3 {
        return Err(Ltx25Error::Config(format!(
            "replace_padded_with_learnable_registers expects 3D [B, L, D] hidden_states, got {:?}",
            hidden_states.shape()
        )));
    }
    if learnable_registers.ndim() != 2 {
        return Err(Ltx25Error::Config(format!(
            "replace_padded_with_learnable_registers expects 2D [R, D] learnable_registers, got {:?}",
            learnable_registers.shape()
        )));
    }
    let (batch, seq_len, dim) = (
        hidden_states.dim(0)?,
        hidden_states.dim(1)?,
        hidden_states.dim(2)?,
    );
    let (num_registers, reg_dim) = (learnable_registers.dim(0)?, learnable_registers.dim(1)?);
    if reg_dim != dim {
        return Err(Ltx25Error::Config(format!(
            "learnable_registers dim ({reg_dim}) != hidden_states dim ({dim})"
        )));
    }
    if num_registers == 0 || !seq_len.is_multiple_of(num_registers) {
        return Err(Ltx25Error::Config(format!(
            "hidden_states seq_len ({seq_len}) must be divisible by num_learnable_registers ({num_registers})"
        )));
    }
    if attention_mask.len() != batch * seq_len {
        return Err(Ltx25Error::Config(format!(
            "attention_mask length ({}) != batch * seq_len ({})",
            attention_mask.len(),
            batch * seq_len
        )));
    }
    if out.shape() != [batch, seq_len, dim] || out.dtype() != hidden_states.dtype() {
        return Err(Ltx25Error::Config(format!(
            "replace_padded_with_learnable_registers output mismatch: expected [{batch}, {seq_len}, {dim}] ({}), got {:?} ({})",
            hidden_states.dtype(),
            out.shape(),
            out.dtype()
        )));
    }

    ctx.scope(|s| {
        let h_c = contiguous(s, hidden_states)?;
        let regs_typed = if learnable_registers.dtype() == h_c.dtype() {
            contiguous(s, learnable_registers)?
        } else {
            to_dtype(s, learnable_registers, h_c.dtype())?
        };

        for b in 0..batch {
            let mask_b = &attention_mask[b * seq_len..(b + 1) * seq_len];
            let h_b = h_c.narrow(0, b, 1)?.squeeze(0)?;
            let out_b = out.narrow(0, b, 1)?.squeeze(0)?;

            // 1. Pack contiguous runs of valid tokens to the front in original relative order.
            let mut dst_pos = 0usize;
            let mut src_pos = 0usize;
            while src_pos < seq_len {
                if !mask_b[src_pos] {
                    src_pos += 1;
                    continue;
                }
                let run_start = src_pos;
                while src_pos < seq_len && mask_b[src_pos] {
                    src_pos += 1;
                }
                let run_len = src_pos - run_start;
                let src_slice = h_b.narrow(0, run_start, run_len)?;
                let mut dst_slice = out_b.narrow(0, dst_pos, run_len)?;
                copy_into(s, &src_slice, &mut dst_slice)?;
                dst_pos += run_len;
            }

            // 2. Fill trailing slots `num_valid..seq_len` from tiled registers at absolute
            //    position `pos % num_registers`.
            let mut pos = dst_pos;
            while pos < seq_len {
                let reg_off = pos % num_registers;
                let chunk = (num_registers - reg_off).min(seq_len - pos);
                let src_slice = regs_typed.narrow(0, reg_off, chunk)?;
                let mut dst_slice = out_b.narrow(0, pos, chunk)?;
                copy_into(s, &src_slice, &mut dst_slice)?;
                pos += chunk;
            }
        }
        Ok(())
    })?;

    Ok(vec![true; batch * seq_len])
}

/// Allocating variant of [`replace_padded_with_learnable_registers_into`] backed by
/// [`StepCtx::scoped_out`] so all scratch intermediates rewind cleanly.
pub fn replace_padded_with_learnable_registers(
    ctx: &StepCtx,
    hidden_states: &Tensor,
    learnable_registers: &Tensor,
    attention_mask: &[bool],
) -> Result<(Tensor, Vec<bool>)> {
    hidden_states.validate_live()?;
    if hidden_states.ndim() != 3 {
        return Err(Ltx25Error::Config(format!(
            "replace_padded_with_learnable_registers expects 3D [B, L, D] hidden_states, got {:?}",
            hidden_states.shape()
        )));
    }
    let mut updated_mask = Vec::new();
    let mut err_slot: Option<Ltx25Error> = None;
    let packed = ctx.scoped_out(hidden_states.dim_vec(), hidden_states.dtype(), |s, out| {
        match replace_padded_with_learnable_registers_into(
            s,
            hidden_states,
            learnable_registers,
            attention_mask,
            out,
        ) {
            Ok(mask) => {
                updated_mask = mask;
                Ok(())
            }
            Err(e) => {
                err_slot = Some(e);
                Err(strassen::Error::Config(
                    "replace_padded_with_learnable_registers failed".into(),
                ))
            }
        }
    });
    match packed {
        Ok(tensor) => Ok((tensor, updated_mask)),
        Err(e) => Err(err_slot.unwrap_or(Ltx25Error::Dit(e))),
    }
}

/// Materialize a `[R, D]` `learnable_registers` [`WeightTensor`] into a live scratch [`Tensor`]
/// across all loader modes (`from_host_bytes_map`, `synthetic`, `from_checkpoint`, live CUDA).
fn materialize_registers(ctx: &StepCtx, registers: &WeightTensor) -> strassen::Result<Tensor> {
    let num_regs = registers.shape[0];
    let dim = registers.shape[1];
    let tbl = AdalnTable {
        table: registers.clone(),
        num_rows: 1,
        num_params: num_regs,
        dim,
    };
    tbl.add_to_temb(ctx, None, 1)?.view([num_regs, dim])
}

// ============================================================================
// Declarative Connector Modules (`LTX2TextConnectors`, 262 Tensors)
// ============================================================================

/// Pinned shared connector weights (`6` tensors for LTX-2.5):
/// - `video_text_proj_in.{weight, bias}` (`[4096, 188160]`, `[4096]`, non-quantized)
/// - `audio_text_proj_in.{weight, bias}` (`[2048, 188160]`, `[2048]`, non-quantized)
/// - `video_connector.learnable_registers` (`[128, 4096]`)
/// - `audio_connector.learnable_registers` (`[128, 2048]`)
#[derive(Debug, Clone)]
pub struct Ltx25ConnectorsPinned {
    pub video_text_proj_in: Linear,
    pub audio_text_proj_in: Linear,
    pub video_learnable_registers: Option<WeightTensor>,
    pub audio_learnable_registers: Option<WeightTensor>,
}

/// One 1D connector self-attention sub-layer (`attn1`, 12 tensors with gating).
#[derive(Debug, Clone)]
pub struct Ltx25ConnectorAttn {
    pub norm_q: RMSNorm,
    pub norm_k: RMSNorm,
    pub to_q: Linear,
    pub to_k: Linear,
    pub to_v: Linear,
    pub to_out: Linear,
    pub to_gate_logits: Option<Linear>,
    pub attn: Attention,
    pub inner_dim: usize,
}

impl Ltx25ConnectorAttn {
    fn load(
        loader: &WeightLoader,
        heads: usize,
        head_dim: usize,
        gated: bool,
        eps: f32,
    ) -> strassen::Result<Self> {
        let p = loader.pp("attn1");
        let inner = heads * head_dim;
        let norm_q = p.rms_norm("norm_q", inner, eps)?;
        let norm_k = p.rms_norm("norm_k", inner, eps)?;
        let to_q = p.linear_bias("to_q", inner, inner)?;
        let to_k = p.linear_bias("to_k", inner, inner)?;
        let to_v = p.linear_bias("to_v", inner, inner)?;
        let to_out = p.linear_bias("to_out.0", inner, inner)?;
        let to_gate_logits = if gated {
            Some(p.linear_bias_no_quant("to_gate_logits", inner, heads)?)
        } else {
            None
        };
        Ok(Self {
            norm_q,
            norm_k,
            to_q,
            to_k,
            to_v,
            to_out,
            to_gate_logits,
            attn: Attention::new(heads, head_dim),
            inner_dim: inner,
        })
    }

    /// Execute self-attention on `[B, L, D]` with full-width QK-RMSNorm, 1D RoPE, and optional
    /// per-head `2 * sigmoid(to_gate_logits)` gating, reclaiming all QKV intermediates via
    /// [`StepCtx::scoped_out`].
    pub fn forward(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        rope: &RopeTable,
        layer_idx: usize,
    ) -> strassen::Result<Tensor> {
        x.validate_live()?;
        if x.ndim() != 3 {
            return Err(strassen::Error::Config(format!(
                "Ltx25ConnectorAttn expects 3D [B, L, D] input, got {:?}",
                x.shape()
            )));
        }
        let (batch, seq_len, dim) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        if dim != self.inner_dim {
            return Err(strassen::Error::Config(format!(
                "Ltx25ConnectorAttn input dim {dim} != configured inner_dim {}",
                self.inner_dim
            )));
        }
        let (h, hd) = (self.attn.heads, self.attn.head_dim);

        ctx.scoped_out([batch, seq_len, self.inner_dim], x.dtype(), |s, out| {
            let gate_logits = match &self.to_gate_logits {
                Some(g) => Some(g.forward(s, x)?),
                None => None,
            };
            let prep = Linear::prepare_int8_input(s, x, &[&self.to_q, &self.to_k, &self.to_v])?;
            let mut q = self
                .to_q
                .forward_prepared(s, &prep)?
                .view([batch, seq_len, h, hd])?;
            let mut k = self
                .to_k
                .forward_prepared(s, &prep)?
                .view([batch, seq_len, h, hd])?;
            let v = self
                .to_v
                .forward_prepared(s, &prep)?
                .view([batch, seq_len, h, hd])?;

            rope.apply_qk_in_place(s, &mut q, &mut k, Some(&self.norm_q), Some(&self.norm_k))?;

            let mut spec = AttnSpec::new()
                .with_layer(layer_idx)
                .with_ulysses(UlyssesMode::Disabled);
            if let Some(ref gl) = gate_logits {
                spec = spec.with_head_gate(gl);
            }
            let attn_out = self
                .attn
                .forward(s, &q, &k, &v, spec)?
                .view([batch, seq_len, self.inner_dim])?;
            self.to_out.forward_into(s, &attn_out, out)
        })
    }
}

/// One 1D connector transformer block (`LTX2TransformerBlock1d`, 16 tensors with gating).
#[derive(Debug, Clone)]
pub struct Ltx25ConnectorBlock {
    pub attn1: Ltx25ConnectorAttn,
    pub ff_in: Linear,
    pub ff_out: Linear,
    pub dim: usize,
    pub eps: f32,
}

impl Ltx25ConnectorBlock {
    fn load(
        loader: &WeightLoader,
        heads: usize,
        head_dim: usize,
        mlp_ratio: usize,
        gated: bool,
        eps: f32,
    ) -> strassen::Result<Self> {
        let dim = heads * head_dim;
        let ff_dim = dim * mlp_ratio;
        let attn1 = Ltx25ConnectorAttn::load(loader, heads, head_dim, gated, eps)?;
        let ff_in = loader.linear_bias("ff.net.0.proj", dim, ff_dim)?;
        let ff_out = loader.linear_bias("ff.net.2", ff_dim, dim)?;
        Ok(Self {
            attn1,
            ff_in,
            ff_out,
            dim,
            eps,
        })
    }

    /// Execute one connector block in-place on `hidden_states` (`[B, L, D]`), reclaiming all
    /// attention and FFN scratch intermediates via lexical scopes.
    pub fn forward_in_place(
        &self,
        ctx: &StepCtx,
        hidden_states: &mut Tensor,
        rope: &RopeTable,
        layer_idx: usize,
    ) -> strassen::Result<()> {
        let norm = RMSNorm::no_affine(self.dim, self.eps);
        // 1. Pre-norm self-attention + residual
        ctx.scope(|s| {
            let norm_h = norm.forward(s, hidden_states)?;
            let attn_out = self.attn1.forward(s, &norm_h, rope, layer_idx)?;
            add_in_place(s, hidden_states, &attn_out)
        })?;
        // 2. Pre-norm GELU-tanh FFN + residual (fused GeluTanh prologue on ff_out)
        ctx.scope(|s| {
            let norm_h = norm.forward(s, hidden_states)?;
            let h_pre = self.ff_in.forward(s, &norm_h)?;
            let ff_out = self
                .ff_out
                .forward_with_prologue(s, &h_pre, LinearPrologue::GeluTanh)?;
            add_in_place(s, hidden_states, &ff_out)
        })
    }

    /// Execute one connector block into a freshly allocated output tensor using
    /// [`StepCtx::scoped_out`] so all block intermediates rewind cleanly on exit.
    pub fn forward(
        &self,
        ctx: &StepCtx,
        hidden_states: &Tensor,
        rope: &RopeTable,
        layer_idx: usize,
    ) -> strassen::Result<Tensor> {
        hidden_states.validate_live()?;
        ctx.scoped_out(hidden_states.dim_vec(), hidden_states.dtype(), |s, out| {
            copy_into(s, hidden_states, out)?;
            self.forward_in_place(s, out, rope, layer_idx)
        })
    }
}

/// Output produced by [`Ltx25TextConnectors::forward`].
#[derive(Debug, Clone)]
pub struct Ltx25ConnectorOutput {
    /// Video conditioning embeddings `[B, L, video_dim]` (`4096` for LTX-2.5).
    pub video_embeds: Tensor,
    /// Audio conditioning embeddings `[B, L, audio_dim]` (`2048` for LTX-2.5).
    pub audio_embeds: Tensor,
    /// Multiplicative binary attention mask `[B * L]` (`true` for all tokens when learnable
    /// registers replace padded slots).
    pub attention_mask: Vec<bool>,
}

/// Complete 262-tensor LTX-2.5 `LTX2TextConnectors` (`video_connector` + `audio_connector`)
/// with declarative single-source-of-truth [`WeightLoader`] loading and `StreamedBlocks`.
#[derive(Debug)]
pub struct Ltx25TextConnectors {
    pub config: Ltx25ConnectorsConfig,
    pub pinned: PinnedModule<Ltx25ConnectorsPinned>,
    pub video_blocks: StreamedBlocks<Ltx25ConnectorBlock>,
    pub audio_blocks: StreamedBlocks<Ltx25ConnectorBlock>,
    pub manifest: WeightManifest,
}

impl Ltx25TextConnectors {
    /// Load `LTX2TextConnectors` declaratively from `loader` (`manifest`, `synthetic`,
    /// `from_host_bytes_map`, `from_checkpoint`, or live CUDA `from_checkpoint_live`).
    pub fn load(config: Ltx25ConnectorsConfig, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let text_dim = config.text_encoder_dim();
        let v_dim = config.video_dim();
        let a_dim = config.audio_dim();
        let v_heads = config.video_connector_num_attention_heads;
        let v_hd = config.video_connector_attention_head_dim;
        let a_heads = config.audio_connector_num_attention_heads;
        let a_hd = config.audio_connector_attention_head_dim;
        let mlp_ratio = config.mlp_ratio;
        let eps = config.norm_eps;

        let pinned = loader.pinned_group("connectors_pinned", |l| {
            let video_text_proj_in = if config.proj_bias {
                l.linear_bias_no_quant("video_text_proj_in", text_dim, v_dim)?
            } else {
                l.linear_no_quant("video_text_proj_in", text_dim, v_dim)?
            };
            let audio_text_proj_in = if config.proj_bias {
                l.linear_bias_no_quant("audio_text_proj_in", text_dim, a_dim)?
            } else {
                l.linear_no_quant("audio_text_proj_in", text_dim, a_dim)?
            };
            let video_learnable_registers = match config.video_connector_num_learnable_registers {
                Some(r) => Some(l.tensor("video_connector.learnable_registers", [r, v_dim])?),
                None => None,
            };
            let audio_learnable_registers = match config.audio_connector_num_learnable_registers {
                Some(r) => Some(l.tensor("audio_connector.learnable_registers", [r, a_dim])?),
                None => None,
            };
            Ok(Ltx25ConnectorsPinned {
                video_text_proj_in,
                audio_text_proj_in,
                video_learnable_registers,
                audio_learnable_registers,
            })
        })?;

        let video_blocks = loader.streamed_blocks(
            config.video_connector_num_layers,
            |i| format!("video_connector.transformer_blocks.{i}"),
            |i, l| {
                let p = l.pp(format!("video_connector.transformer_blocks.{i}"));
                Ltx25ConnectorBlock::load(&p, v_heads, v_hd, mlp_ratio, config.video_gated_attn, eps)
            },
        )?;

        let audio_blocks = loader
            .streamed_blocks(
                config.audio_connector_num_layers,
                |i| format!("audio_connector.transformer_blocks.{i}"),
                |i, l| {
                    let p = l.pp(format!("audio_connector.transformer_blocks.{i}"));
                    Ltx25ConnectorBlock::load(
                        &p,
                        a_heads,
                        a_hd,
                        mlp_ratio,
                        config.audio_gated_attn,
                        eps,
                    )
                },
            )?
            .with_phase_id(1);

        let manifest = loader.finish_manifest();
        Ok(Self {
            config,
            pinned,
            video_blocks,
            audio_blocks,
            manifest,
        })
    }

    #[inline]
    pub fn manifest(&self) -> &WeightManifest {
        &self.manifest
    }

    /// Execute the full LTX-2.5 text connector forward pass:
    ///
    /// - `text_encoder_hidden_states`: raw stacked Gemma hidden states of shape
    ///   `[B, L, caption_channels, text_proj_in_factor]`, `[B, L, text_encoder_dim]`, or
    ///   `[L, text_encoder_dim]` (`B = 1`).
    /// - `attention_mask`: multiplicative binary mask of length `B * L` (`true` = valid token,
    ///   `false` = padded token).
    ///
    /// Returns [`Ltx25ConnectorOutput`] with `video_embeds [B, L, video_dim]`,
    /// `audio_embeds [B, L, audio_dim]`, and updated `attention_mask` (`B * L`, all `true` when
    /// learnable registers are enabled). Only `video_embeds` and `audio_embeds` remain allocated
    /// in `ctx`'s scratch arena on return; all block and projection intermediates are reclaimed.
    pub fn forward(
        &mut self,
        ctx: &mut StepCtx,
        text_encoder_hidden_states: &Tensor,
        attention_mask: &[bool],
    ) -> Result<Ltx25ConnectorOutput> {
        text_encoder_hidden_states.validate_live()?;
        let cap_c = self.config.caption_channels;
        let factor = self.config.text_proj_in_factor;
        let text_dim = self.config.text_encoder_dim();
        let v_dim = self.config.video_dim();
        let a_dim = self.config.audio_dim();
        let eps = self.config.norm_eps;
        let dtype = text_encoder_hidden_states.dtype();

        let (batch, seq_len) = match text_encoder_hidden_states.ndim() {
            4 => {
                let (b, l, c, f) = (
                    text_encoder_hidden_states.dim(0)?,
                    text_encoder_hidden_states.dim(1)?,
                    text_encoder_hidden_states.dim(2)?,
                    text_encoder_hidden_states.dim(3)?,
                );
                if c != cap_c || f != factor {
                    return Err(Ltx25Error::Config(format!(
                        "expected 4D text_encoder_hidden_states [B, L, {cap_c}, {factor}], got [{b}, {l}, {c}, {f}]"
                    )));
                }
                (b, l)
            }
            3 => {
                let (b, l, d) = (
                    text_encoder_hidden_states.dim(0)?,
                    text_encoder_hidden_states.dim(1)?,
                    text_encoder_hidden_states.dim(2)?,
                );
                if d != text_dim {
                    return Err(Ltx25Error::Config(format!(
                        "expected 3D text_encoder_hidden_states [B, L, {text_dim}], got [{b}, {l}, {d}]"
                    )));
                }
                (b, l)
            }
            2 => {
                let (l, d) = (
                    text_encoder_hidden_states.dim(0)?,
                    text_encoder_hidden_states.dim(1)?,
                );
                if d != text_dim {
                    return Err(Ltx25Error::Config(format!(
                        "expected 2D text_encoder_hidden_states [L, {text_dim}], got [{l}, {d}]"
                    )));
                }
                (1, l)
            }
            r => {
                return Err(Ltx25Error::Config(format!(
                    "Ltx25TextConnectors expects 2D, 3D, or 4D text_encoder_hidden_states, got rank {r}"
                )));
            }
        };

        if batch == 0 || seq_len == 0 {
            return Err(Ltx25Error::Config(format!(
                "Ltx25TextConnectors requires non-empty batch ({batch}) and seq_len ({seq_len})"
            )));
        }
        let total_tokens = batch * seq_len;
        if attention_mask.len() != total_tokens {
            return Err(Ltx25Error::Config(format!(
                "attention_mask length ({}) != batch * seq_len ({total_tokens})",
                attention_mask.len()
            )));
        }
        let has_padding = attention_mask.iter().any(|&valid| !valid);
        for (name, regs_opt) in [
            ("video_connector", self.config.video_connector_num_learnable_registers),
            ("audio_connector", self.config.audio_connector_num_learnable_registers),
        ] {
            match regs_opt {
                Some(r) => {
                    if !seq_len.is_multiple_of(r) {
                        return Err(Ltx25Error::Config(format!(
                            "{name} seq_len ({seq_len}) must be divisible by num_learnable_registers ({r})"
                        )));
                    }
                }
                None if has_padding => {
                    return Err(Ltx25Error::Config(format!(
                        "{name} received padded tokens (attention_mask contains false) without learnable_registers"
                    )));
                }
                None => {}
            }
        }

        // Allocate ONLY the two final output tensors in the parent scratch frame.
        let mut video_out = ctx.alloc([batch, seq_len, v_dim], dtype)?;
        let mut audio_out = ctx.alloc([batch, seq_len, a_dim], dtype)?;

        // Stage 1: Per-token per-layer RMSNorm + mask-zeroing + modality rescaling +
        // `video_text_proj_in` / `audio_text_proj_in` (chunked O(chunk) scratch) +
        // learnable-register packing.
        let mut updated_mask = attention_mask.to_vec();
        ctx.scope_mut(|s| {
            self.pinned.with_pinned(s, |p| {
                let x_c = contiguous(s, text_encoder_hidden_states)?;
                let x_4d = x_c.view([total_tokens, cap_c, factor, 1])?;
                let rms_c = RMSNorm::no_affine(cap_c, eps);
                let video_scale = (self.config.video_hidden_dim as f64 / cap_c as f64).sqrt() as f32;
                let audio_scale = (self.config.audio_hidden_dim as f64 / cap_c as f64).sqrt() as f32;

                let zero_row = if has_padding {
                    Some(match dtype {
                        DType::Bf16 => s.from_host_bf16(&vec![0u8; text_dim * 2], [1, text_dim])?,
                        DType::F32 => s.from_host_f32(&vec![0.0_f32; text_dim], [1, text_dim])?,
                        other => {
                            return Err(strassen::Error::Unsupported(format!(
                                "Ltx25TextConnectors requires BF16 or F32 activations, got {other}"
                            )));
                        }
                    })
                } else {
                    None
                };

                let bytes_per_row = text_dim
                    .saturating_mul(dtype.byte_size())
                    .saturating_mul(4)
                    .max(1);
                let chunk_rows = s
                    .recommended_chunk_rows(bytes_per_row)
                    .clamp(1, 64)
                    .min(total_tokens);
                let video_out_2d = video_out.view([total_tokens, v_dim])?;
                let audio_out_2d = audio_out.view([total_tokens, a_dim])?;

                s.chunked(total_tokens, chunk_rows, |c, range| {
                    let chunk_len = range.len();
                    let x_chunk = x_4d
                        .narrow(0, range.start, chunk_len)?
                        .with_layout(Layout::Nchw);
                    // Permute [chunk, C, F, 1] -> [chunk, F, 1, C] so RMSNorm reduces across
                    // `caption_channels` independently per token and per Gemma layer.
                    let x_nhwc = to_layout(c, &x_chunk, Layout::Nhwc)?;
                    let norm_nhwc = rms_c.forward(c, &x_nhwc)?;
                    let mut norm_flat =
                        to_layout(c, &norm_nhwc.with_layout(Layout::Nhwc), Layout::Nchw)?
                            .view([chunk_len, text_dim])?;

                    if let Some(ref zrow) = zero_row {
                        for local_idx in 0..chunk_len {
                            if !attention_mask[range.start + local_idx] {
                                let mut row = norm_flat.narrow(0, local_idx, 1)?;
                                copy_into(c, zrow, &mut row)?;
                            }
                        }
                    }

                    // Video projection: `video_text_proj_in(norm * sqrt(video_dim / caption_channels))`
                    let mut v_in = c.alloc([chunk_len, text_dim], dtype)?;
                    copy_into(c, &norm_flat, &mut v_in)?;
                    scale_in_place(c, &mut v_in, video_scale)?;
                    let mut v_dst = video_out_2d.narrow(0, range.start, chunk_len)?;
                    p.video_text_proj_in.forward_into(c, &v_in, &mut v_dst)?;

                    // Audio projection: `audio_text_proj_in(norm * sqrt(audio_dim / caption_channels))`
                    scale_in_place(c, &mut norm_flat, audio_scale)?;
                    let mut a_dst = audio_out_2d.narrow(0, range.start, chunk_len)?;
                    p.audio_text_proj_in.forward_into(c, &norm_flat, &mut a_dst)
                })?;

                // Replace padded positions with learnable registers for both connectors while
                // `pinned` is resident, then release the pin before streaming the 16 blocks.
                if let Some(ref v_regs_w) = p.video_learnable_registers {
                    s.scope(|rs| {
                        let mut v_proj_copy = rs.alloc([batch, seq_len, v_dim], dtype)?;
                        copy_into(rs, &video_out, &mut v_proj_copy)?;
                        let v_regs = materialize_registers(rs, v_regs_w)?;
                        updated_mask = replace_padded_with_learnable_registers_into(
                            rs,
                            &v_proj_copy,
                            &v_regs,
                            attention_mask,
                            &mut video_out,
                        )
                        .map_err(|e| strassen::Error::Config(e.to_string()))?;
                        Ok(())
                    })?;
                }
                if let Some(ref a_regs_w) = p.audio_learnable_registers {
                    s.scope(|rs| {
                        let mut a_proj_copy = rs.alloc([batch, seq_len, a_dim], dtype)?;
                        copy_into(rs, &audio_out, &mut a_proj_copy)?;
                        let a_regs = materialize_registers(rs, a_regs_w)?;
                        let _ = replace_padded_with_learnable_registers_into(
                            rs,
                            &a_proj_copy,
                            &a_regs,
                            attention_mask,
                            &mut audio_out,
                        )
                        .map_err(|e| strassen::Error::Config(e.to_string()))?;
                        Ok(())
                    })?;
                }
                Ok(())
            })
        })?;

        let _plan_guard = ctx.engine().denoise_plan_guard();

        // Stage 2: Video connector 1D transformer blocks + final weightless RMSNorm.
        ctx.scope_mut(|s| {
            let v_rope = build_connector_rope(
                s,
                &self.config,
                seq_len,
                self.config.video_connector_num_attention_heads,
                self.config.video_connector_attention_head_dim,
            )
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
            self.video_blocks
                .for_each(s, None, |bctx, idx, block| {
                    block.forward_in_place(bctx, &mut video_out, &v_rope, idx)
                })?;
            s.scope(|ns| {
                let normed = RMSNorm::no_affine(v_dim, eps).forward(ns, &video_out)?;
                copy_into(ns, &normed, &mut video_out)
            })
        })?;

        // Stage 3: Audio connector 1D transformer blocks + final weightless RMSNorm.
        ctx.scope_mut(|s| {
            let a_rope = build_connector_rope(
                s,
                &self.config,
                seq_len,
                self.config.audio_connector_num_attention_heads,
                self.config.audio_connector_attention_head_dim,
            )
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
            self.audio_blocks
                .for_each(s, None, |bctx, idx, block| {
                    block.forward_in_place(bctx, &mut audio_out, &a_rope, idx)
                })?;
            s.scope(|ns| {
                let normed = RMSNorm::no_affine(a_dim, eps).forward(ns, &audio_out)?;
                copy_into(ns, &normed, &mut audio_out)
            })
        })?;

        Ok(Ltx25ConnectorOutput {
            video_embeds: video_out,
            audio_embeds: audio_out,
            attention_mask: updated_mask,
        })
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use strassen::SmArch;
    use strassen::diffusion::f32_to_bf16_bits;
    use strassen::adapter::QuantPolicy;
    use strassen::ctx::align_up_256;
    use strassen::engine::Engine;
    use strassen::weights::CheckpointSpec;
    use tensorfs::format::{Body, ClassRef, Config, Dtype, Location, Tensor as TfsTensor};

    use super::*;

    fn encode_bf16(values: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for &v in values {
            bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        bytes
    }

    fn tiny_connectors_config(num_layers: usize) -> Ltx25ConnectorsConfig {
        Ltx25ConnectorsConfig {
            caption_channels: 8,
            text_proj_in_factor: 3,
            per_modality_projections: true,
            proj_bias: true,
            video_hidden_dim: 16,
            audio_hidden_dim: 8,
            video_connector_num_attention_heads: 2,
            video_connector_attention_head_dim: 8,
            video_connector_num_layers: num_layers,
            video_connector_num_learnable_registers: Some(4),
            video_gated_attn: true,
            audio_connector_num_attention_heads: 2,
            audio_connector_attention_head_dim: 4,
            audio_connector_num_layers: num_layers,
            audio_connector_num_learnable_registers: Some(4),
            audio_gated_attn: true,
            connector_rope_base_seq_len: 32,
            rope_theta: 10_000.0,
            rope_double_precision: true,
            causal_temporal_positioning: false,
            rope_type: Ltx25RopeType::Split,
            mlp_ratio: 2,
            norm_eps: 1e-6,
        }
    }

    #[test]
    fn ltx25_connectors_keys_and_shapes_match_tensorfs_family_262_of_262() {
        let family_json: serde_json::Value =
            serde_json::from_str(include_str!("../../../tensorfs-tools/families/ltx-2-5.json"))
                .expect("valid ltx-2-5.json family spec");
        let keys_arr = family_json["components"]["connectors"]["keys"]
            .as_array()
            .expect("connectors keys array");

        let mut canonical: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        for entry in keys_arr {
            let pair = entry.as_array().unwrap();
            let name = pair[0].as_str().unwrap().to_owned();
            let shape: Vec<u64> = pair[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect();
            canonical.insert(name, shape);
        }

        let cfg = Ltx25ConnectorsConfig::ltx25();
        let manifest = cfg.manifest().expect("valid LTX-2.5 connectors manifest");
        assert_eq!(manifest.weights.len(), LTX25_CONNECTORS_TENSOR_COUNT);
        assert_eq!(canonical.len(), LTX25_CONNECTORS_TENSOR_COUNT);

        let rust_map: BTreeMap<String, Vec<u64>> = manifest
            .weights
            .iter()
            .map(|w| (w.key.clone(), w.shape.to_u64_vec()))
            .collect();
        assert_eq!(rust_map, canonical);

        // Verify group decomposition: 1 pinned (6 tensors) + 8 video blocks (16 each) + 8 audio blocks (16 each).
        assert_eq!(manifest.groups.len(), 1 + 8 + 8);
        assert_eq!(manifest.groups[0].name, "connectors_pinned");
        assert_eq!(
            manifest.groups[0].weights.len(),
            LTX25_CONNECTORS_PINNED_TENSOR_COUNT
        );
        for blk in &manifest.groups[1..] {
            assert_eq!(blk.weights.len(), LTX25_CONNECTOR_TENSORS_PER_BLOCK);
        }
        let grouped_total: usize = manifest.groups.iter().map(|g| g.weights.len()).sum();
        assert_eq!(grouped_total, LTX25_CONNECTORS_TENSOR_COUNT);
    }

    #[test]
    fn ltx25_connectors_from_component_infers_262_tensor_config_regardless_of_order() {
        let expected = Ltx25ConnectorsConfig::ltx25().expected_tensors().unwrap();
        let base_tensors: Vec<TfsTensor> = expected
            .into_iter()
            .map(|exp| TfsTensor {
                key: exp.key,
                dtype: Dtype::BF16,
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: Dtype::BF16.byte_len(&exp.shape).unwrap(),
                }),
                shape: exp.shape,
            })
            .collect();
        for reversed in [false, true] {
            let mut tensors = base_tensors.clone();
            if reversed {
                tensors.reverse();
            }
            let comp = Component {
                name: "connectors".into(),
                class: ClassRef::new("diffusers", "0.43.0", "LTX2TextConnectors"),
                config: Config::new(),
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            };
            assert!(looks_like_ltx25_connectors_component(&comp));
            assert_eq!(
                Ltx25ConnectorsConfig::from_component(&comp).unwrap(),
                Ltx25ConnectorsConfig::ltx25()
            );
        }
    }

    #[test]
    fn ltx25_connectors_quant_policy_matches_packages_quantize_py() {
        let cfg = Ltx25ConnectorsConfig::ltx25();
        let manifest = cfg.manifest().unwrap();

        let quantizable_count = manifest.weights.iter().filter(|w| w.quantizable).count();
        assert_eq!(quantizable_count, LTX25_CONNECTORS_QUANTIZABLE_TENSOR_COUNT);

        for w in &manifest.weights {
            assert_eq!(
                w.quantizable,
                is_quantizable_ltx25_connector_key(&w.key),
                "quantizable mismatch for key {}",
                w.key
            );
        }

        // Verify CheckpointSpec + QuantPolicy resolves int8.convrot and fp8.rowwise strictly on
        // the 96 eligible block linear weights and preserves BF16 on projections/registers/gates/norms/biases.
        let all_keys: Vec<String> = manifest.weights.iter().map(|w| w.key.clone()).collect();
        for (policy, expected_lane) in [
            (QuantPolicy::force_int8(), QuantLane::Int8ConvRot),
            (QuantPolicy::force_fp8(), QuantLane::Fp8Rowwise),
        ] {
            let spec = CheckpointSpec::from_keys("connectors", all_keys.clone());
            let loader = WeightLoader::from_checkpoint(spec, policy);
            let model = Ltx25TextConnectors::load(cfg.clone(), &loader).unwrap();
            let mut quant_resolved = 0usize;
            for w in &model.manifest().weights {
                assert_eq!(
                    w.lane,
                    ltx25_connector_tensor_lane(expected_lane, &w.key),
                    "lane mismatch for key {}",
                    w.key
                );
                if w.lane == expected_lane {
                    quant_resolved += 1;
                }
            }
            assert_eq!(quant_resolved, LTX25_CONNECTORS_QUANTIZABLE_TENSOR_COUNT);
        }
    }

    #[test]
    fn replace_padded_with_learnable_registers_exact_diffusers_order() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 1 << 20).unwrap();

        // seq_len = 8, num_registers = 4, dim = 2.
        // Registers R0..R3 have distinct values 100..103 so we verify absolute-position indexing:
        // tiled registers = [R0, R1, R2, R3, R0, R1, R2, R3].
        let reg_vals: Vec<f32> = vec![
            100.0, -100.0, // R0 (pos 0, 4)
            101.0, -101.0, // R1 (pos 1, 5)
            102.0, -102.0, // R2 (pos 2, 6)
            103.0, -103.0, // R3 (pos 3, 7)
        ];
        let regs = ctx.from_host_f32(&reg_vals, [4, 2]).unwrap();

        // Batch = 2:
        // - batch 0: left-padded `[F, F, F, T, T, T, T, T]` (5 valid tokens at 3..8)
        //   Expected packed order:
        //   pos 0..5 = H[0, 3..8],
        //   pos 5 = R[5 % 4] = R1 (101), pos 6 = R[6 % 4] = R2 (102), pos 7 = R[7 % 4] = R3 (103)!
        // - batch 1: non-contiguous `[F, T, F, T, T, F, T, F]` (4 valid tokens at 1, 3, 4, 6)
        //   Expected packed order:
        //   pos 0..4 = [H[1,1], H[1,3], H[1,4], H[1,6]],
        //   pos 4..8 = [R[4%4]=R0, R[5%4]=R1, R[6%4]=R2, R[7%4]=R3]!
        let mut h_vals = Vec::with_capacity(2 * 8 * 2);
        for b in 0..2 {
            for t in 0..8 {
                let tag = (b * 10 + t) as f32;
                h_vals.push(tag);
                h_vals.push(tag + 0.5);
            }
        }
        let hidden = ctx.from_host_f32(&h_vals, [2, 8, 2]).unwrap();
        let mask = vec![
            false, false, false, true, true, true, true, true, // batch 0 (left-padded)
            false, true, false, true, true, false, true, false, // batch 1 (non-contiguous)
        ];

        let cursor_before = ctx.scratch().cursor();
        let (packed, updated_mask) =
            replace_padded_with_learnable_registers(&ctx, &hidden, &regs, &mask).unwrap();
        assert_eq!(packed.shape(), &[2, 8, 2]);
        assert_eq!(updated_mask, vec![true; 16]);
        // Only the output tensor remains allocated in scratch.
        assert_eq!(
            ctx.scratch().cursor(),
            cursor_before + align_up_256(packed.byte_len())
        );

        let out = ctx.to_host_f32(&packed).unwrap();
        let expected_b0: [(f32, f32); 8] = [
            (3.0, 3.5),
            (4.0, 4.5),
            (5.0, 5.5),
            (6.0, 6.5),
            (7.0, 7.5),
            (101.0, -101.0), // R1 (abs pos 5 % 4 == 1)
            (102.0, -102.0), // R2 (abs pos 6 % 4 == 2)
            (103.0, -103.0), // R3 (abs pos 7 % 4 == 3)
        ];
        let expected_b1: [(f32, f32); 8] = [
            (11.0, 11.5),
            (13.0, 13.5),
            (14.0, 14.5),
            (16.0, 16.5),
            (100.0, -100.0), // R0 (abs pos 4 % 4 == 0)
            (101.0, -101.0), // R1 (abs pos 5 % 4 == 1)
            (102.0, -102.0), // R2 (abs pos 6 % 4 == 2)
            (103.0, -103.0), // R3 (abs pos 7 % 4 == 3)
        ];
        for (t, &(e0, e1)) in expected_b0.iter().enumerate() {
            assert_eq!((out[t * 2], out[t * 2 + 1]), (e0, e1), "batch 0 pos {t}");
        }
        for (t, &(e0, e1)) in expected_b1.iter().enumerate() {
            let base = 16 + t * 2;
            assert_eq!((out[base], out[base + 1]), (e0, e1), "batch 1 pos {t}");
        }

        // All-padded edge case -> pure tiled registers [R0, R1, R2, R3, R0, R1, R2, R3].
        let single_h = ctx.from_host_f32(&h_vals[..16], [1, 8, 2]).unwrap();
        let (all_reg, all_reg_mask) =
            replace_padded_with_learnable_registers(&ctx, &single_h, &regs, &[false; 8]).unwrap();
        assert_eq!(all_reg_mask, vec![true; 8]);
        let all_reg_vals = ctx.to_host_f32(&all_reg).unwrap();
        assert_eq!(&all_reg_vals[..8], reg_vals.as_slice());
        assert_eq!(&all_reg_vals[8..], reg_vals.as_slice());

        // Indivisible seq_len must fail loudly.
        let bad_h = ctx.from_host_f32(&[0.0; 12], [1, 6, 2]).unwrap();
        assert!(
            replace_padded_with_learnable_registers(&ctx, &bad_h, &regs, &[true; 6]).is_err()
        );
    }

    #[test]
    fn connector_1d_rope_matches_diffusers_math() {
        let (cos, sin) = build_connector_1d_rope_tables(17, 16, 32, 10_000.0, true);
        let steps = 8;
        assert_eq!(cos.len(), 17 * steps);
        assert_eq!(sin.len(), 17 * steps);

        // At pos = 16 = base_seq_len / 2: grid = 0.5 -> (grid * 2 - 1) == 0 -> cos == 1, sin == 0.
        for i in 0..steps {
            let idx = 16 * steps + i;
            assert!((cos[idx] - 1.0).abs() < 1e-6);
            assert!(sin[idx].abs() < 1e-6);
        }
        // At pos = 0: grid = 0 -> scaled = -1 -> angle[0] = -pi/2 -> cos == 0, sin == -1.
        assert!(cos[0].abs() < 1e-6);
        assert!((sin[0] + 1.0).abs() < 1e-6);
        assert!(cos.iter().all(|v| v.is_finite()) && sin.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn tiny_connectors_forward_shapes_per_layer_norm_gating_and_scratch_cleanliness() {
        let cfg = tiny_connectors_config(2);
        let engine = Engine::cpu(SmArch::Sm89);
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 4 << 20).unwrap();
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
        let mut connectors = Ltx25TextConnectors::load(cfg.clone(), &loader).unwrap();

        let (batch, seq_len, cap_c, factor) = (2usize, 8usize, cfg.caption_channels, cfg.text_proj_in_factor);
        let text_dim = cfg.text_encoder_dim();
        let mut raw = vec![0.0_f32; batch * seq_len * text_dim];
        for (i, v) in raw.iter_mut().enumerate() {
            *v = ((i % 29) as f32 - 14.0) * 0.13 + 0.07;
        }
        let mask = vec![
            false, false, true, true, true, true, true, true, // batch 0 left-padded (2 pads)
            false, false, false, false, true, true, true, true, // batch 1 left-padded (4 pads)
        ];

        // 1. Verify forward pass shapes, updated mask, finiteness, and exact scratch cursor cleanliness.
        let x_3d = ctx.from_host_f32_as_bf16(&raw, [batch, seq_len, text_dim]).unwrap();
        let cursor_before = ctx.scratch().cursor();
        let out_3d = connectors.forward(&mut ctx, &x_3d, &mask).unwrap();
        assert_eq!(out_3d.video_embeds.shape(), &[batch, seq_len, cfg.video_dim()]);
        assert_eq!(out_3d.audio_embeds.shape(), &[batch, seq_len, cfg.audio_dim()]);
        assert_eq!(out_3d.attention_mask, vec![true; batch * seq_len]);

        let expected_cursor = cursor_before
            + align_up_256(out_3d.video_embeds.byte_len())
            + align_up_256(out_3d.audio_embeds.byte_len());
        assert_eq!(
            ctx.scratch().cursor(),
            expected_cursor,
            "connector forward must leave ONLY video_embeds + audio_embeds in scratch"
        );

        let v_vals_3d = ctx.to_host_f32(&out_3d.video_embeds).unwrap();
        let a_vals_3d = ctx.to_host_f32(&out_3d.audio_embeds).unwrap();
        assert!(v_vals_3d.iter().all(|v| v.is_finite()));
        assert!(a_vals_3d.iter().all(|v| v.is_finite()));

        // 2. 4D [B, L, caption_channels, text_proj_in_factor] input produces bit-identical results.
        let x_4d = ctx
            .from_host_f32_as_bf16(&raw, [batch, seq_len, cap_c, factor])
            .unwrap();
        let out_4d = connectors.forward(&mut ctx, &x_4d, &mask).unwrap();
        assert_eq!(ctx.to_host_f32(&out_4d.video_embeds).unwrap(), v_vals_3d);
        assert_eq!(ctx.to_host_f32(&out_4d.audio_embeds).unwrap(), a_vals_3d);

        // 3. Padded token invariance + per-layer RMSNorm invariance:
        //    - Perturbing padded positions must have ZERO effect on outputs.
        //    - Scaling layer 0 of a valid token by a positive constant (16.0x) must keep per-layer
        //      RMSNorm invariant (proving normalization is over `caption_channels` per layer, not
        //      flattened across all layers!).
        let mut raw_perturbed = raw.clone();
        // Corrupt padded token (batch=0, t=0) massively.
        raw_perturbed[..text_dim].fill(9999.0);
        // Scale layer 0 of valid token (batch=0, t=2) by 16.0x (exact power of 2 in BF16).
        let tok_base = 2 * text_dim;
        for c in 0..cap_c {
            raw_perturbed[tok_base + c * factor] *= 16.0;
        }
        let x_pert = ctx
            .from_host_f32_as_bf16(&raw_perturbed, [batch, seq_len, text_dim])
            .unwrap();
        let out_pert = connectors.forward(&mut ctx, &x_pert, &mask).unwrap();
        let v_pert = ctx.to_host_f32(&out_pert.video_embeds).unwrap();
        let a_pert = ctx.to_host_f32(&out_pert.audio_embeds).unwrap();
        for (a, b) in v_vals_3d.iter().zip(v_pert.iter()) {
            assert!(
                (a - b).abs() < 2e-2,
                "video output drifted under padded-token / per-layer scale invariance: {a} vs {b}"
            );
        }
        for (a, b) in a_vals_3d.iter().zip(a_pert.iter()) {
            assert!(
                (a - b).abs() < 2e-2,
                "audio output drifted under padded-token / per-layer scale invariance: {a} vs {b}"
            );
        }
    }

    #[test]
    fn connector_block_per_head_2x_sigmoid_gating_exact_math() {
        // Verify exact `2 * sigmoid(to_gate_logits)` gating on `Ltx25ConnectorBlock`:
        // - Construct a 1-block tiny connector with `to_gate_logits.weight = 0`, `ff = 0`,
        //   `to_out.0.weight = I`, `to_out.0.bias = 0`, `to_v.weight = I`, `to_v.bias = 0`.
        // - Compare `gate_bias = -20.0` (gate ≈ 0 -> output == input residual),
        //   `gate_bias = 0.0` (gate == 1.0 -> output == input + attn),
        //   and `gate_bias = +20.0` (gate ≈ 2.0 -> output == input + 2 * attn)!
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 2 << 20).unwrap();
        let (heads, head_dim, seq_len) = (2usize, 4usize, 4usize);
        let dim = heads * head_dim;
        let ff_dim = dim * 2;

        let run_with_gate_bias = |gate_bias: f32| -> Vec<f32> {
            let mut map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
            let mut eye = vec![0.0_f32; dim * dim];
            for i in 0..dim {
                eye[i * dim + i] = 1.0;
            }
            map.insert("attn1.norm_q.weight".into(), encode_bf16(&vec![1.0; dim]));
            map.insert("attn1.norm_k.weight".into(), encode_bf16(&vec![1.0; dim]));
            map.insert("attn1.to_q.weight".into(), encode_bf16(&eye));
            map.insert("attn1.to_q.bias".into(), encode_bf16(&vec![0.0; dim]));
            map.insert("attn1.to_k.weight".into(), encode_bf16(&eye));
            map.insert("attn1.to_k.bias".into(), encode_bf16(&vec![0.0; dim]));
            map.insert("attn1.to_v.weight".into(), encode_bf16(&eye));
            map.insert("attn1.to_v.bias".into(), encode_bf16(&vec![0.0; dim]));
            map.insert("attn1.to_out.0.weight".into(), encode_bf16(&eye));
            map.insert("attn1.to_out.0.bias".into(), encode_bf16(&vec![0.0; dim]));
            map.insert(
                "attn1.to_gate_logits.weight".into(),
                encode_bf16(&vec![0.0; heads * dim]),
            );
            map.insert(
                "attn1.to_gate_logits.bias".into(),
                encode_bf16(&vec![gate_bias; heads]),
            );
            map.insert(
                "ff.net.0.proj.weight".into(),
                encode_bf16(&vec![0.0; ff_dim * dim]),
            );
            map.insert(
                "ff.net.0.proj.bias".into(),
                encode_bf16(&vec![0.0; ff_dim]),
            );
            map.insert(
                "ff.net.2.weight".into(),
                encode_bf16(&vec![0.0; dim * ff_dim]),
            );
            map.insert("ff.net.2.bias".into(), encode_bf16(&vec![0.0; dim]));

            let loader = WeightLoader::from_host_bytes_map(map, 1);
            let block = Ltx25ConnectorBlock::load(&loader, heads, head_dim, 2, true, 1e-6).unwrap();
            let rope_cfg = tiny_connectors_config(1);
            let rope = build_connector_rope(&ctx, &rope_cfg, seq_len, heads, head_dim).unwrap();
            let input_vals: Vec<f32> = (0..seq_len * dim)
                .map(|i| ((i % 7) as f32 - 3.0) * 0.25 + 0.1)
                .collect();
            let x = ctx.from_host_f32(&input_vals, [1, seq_len, dim]).unwrap();
            let cursor_before = ctx.scratch().cursor();
            let y = block.forward(&ctx, &x, &rope, 0).unwrap();
            assert_eq!(
                ctx.scratch().cursor(),
                cursor_before + align_up_256(y.byte_len()),
                "block scoped_out must reclaim all inner scratch"
            );
            ctx.to_host_f32(&y).unwrap()
        };

        let x_in: Vec<f32> = (0..seq_len * dim)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.25 + 0.1)
            .collect();
        let y_zero = run_with_gate_bias(-20.0);
        let y_one = run_with_gate_bias(0.0);
        let y_two = run_with_gate_bias(20.0);

        let mut max_attn_delta = 0.0_f32;
        for i in 0..x_in.len() {
            // gate ≈ 0 -> output == input residual
            assert!(
                (y_zero[i] - x_in[i]).abs() < 1e-5,
                "gate=-20 should suppress attention at idx {i}: {} vs {}",
                y_zero[i],
                x_in[i]
            );
            // gate == 1 vs gate == 2 -> (y_two - x) == 2 * (y_one - x)
            let d1 = y_one[i] - x_in[i];
            let d2 = y_two[i] - x_in[i];
            max_attn_delta = max_attn_delta.max(d1.abs());
            assert!(
                (d2 - 2.0 * d1).abs() < 1e-4,
                "gate=+20 must double attention delta at idx {i}: d1={d1}, d2={d2}"
            );
        }
        assert!(
            max_attn_delta > 0.05,
            "attention delta should be non-trivial (got {max_attn_delta})"
        );
    }

    #[test]
    fn connectors_end_to_end_registers_modality_scale_and_final_rmsnorm_parity() {
        // 0-layer connector isolates: per_token_rms_norm -> mask zero -> sqrt(dim / caption_channels)
        // -> proj_in -> _replace_padded_with_learnable_registers (reading real host_bytes!) -> final RMSNorm.
        let cfg = tiny_connectors_config(0);
        let engine = Engine::cpu(SmArch::Sm89);
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 2 << 20).unwrap();

        let cap_c = cfg.caption_channels; // 8
        let factor = cfg.text_proj_in_factor; // 3
        let text_dim = cfg.text_encoder_dim(); // 24
        let v_dim = cfg.video_dim(); // 16
        let a_dim = cfg.audio_dim(); // 8

        let mut map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        // video_text_proj_in: W = 0, bias = [1, 2, ..., 16] so valid tokens project to exact bias.
        let v_bias: Vec<f32> = (1..=v_dim).map(|i| i as f32).collect();
        let a_bias: Vec<f32> = (1..=a_dim).map(|i| -(i as f32)).collect();
        // Distinct host learnable registers: R[r] = [10*(r+1), 10*(r+1)+1, ...]
        let mut v_regs = vec![0.0_f32; 4 * v_dim];
        for r in 0..4 {
            for d in 0..v_dim {
                v_regs[r * v_dim + d] = (r as f32 + 1.0) * 10.0 + (d as f32) * 0.25;
            }
        }
        let mut a_regs = vec![0.0_f32; 4 * a_dim];
        for r in 0..4 {
            for d in 0..a_dim {
                a_regs[r * a_dim + d] = (r as f32 + 1.0) * 20.0 + (d as f32) * 0.5;
            }
        }
        map.insert(
            "video_text_proj_in.weight".into(),
            encode_bf16(&vec![0.0; v_dim * text_dim]),
        );
        map.insert("video_text_proj_in.bias".into(), encode_bf16(&v_bias));
        map.insert(
            "audio_text_proj_in.weight".into(),
            encode_bf16(&vec![0.0; a_dim * text_dim]),
        );
        map.insert("audio_text_proj_in.bias".into(), encode_bf16(&a_bias));
        map.insert(
            "video_connector.learnable_registers".into(),
            encode_bf16(&v_regs),
        );
        map.insert(
            "audio_connector.learnable_registers".into(),
            encode_bf16(&a_regs),
        );

        let loader = WeightLoader::from_host_bytes_map(map, 0);
        let mut connectors = Ltx25TextConnectors::load(cfg, &loader).unwrap();

        let x = ctx
            .from_host_f32(&vec![1.0_f32; 8 * cap_c * factor], [1, 8, cap_c, factor])
            .unwrap();
        // Left-padded: 3 padded, 5 valid -> packed positions 0..5 get valid tokens (proj bias),
        // positions 5, 6, 7 get R[5%4]=R1, R[6%4]=R2, R[7%4]=R3, then weightless RMSNorm!
        let mask = [false, false, false, true, true, true, true, true];
        let out = connectors.forward(&mut ctx, &x, &mask).unwrap();
        assert_eq!(out.attention_mask, vec![true; 8]);

        let rms_norm_ref = |row: &[f32]| -> Vec<f32> {
            let ms = row.iter().map(|v| v * v).sum::<f32>() / (row.len() as f32);
            let inv = 1.0 / (ms + 1e-6_f32).sqrt();
            row.iter().map(|v| v * inv).collect()
        };

        let v_out = ctx.to_host_f32(&out.video_embeds).unwrap();
        let a_out = ctx.to_host_f32(&out.audio_embeds).unwrap();

        let expected_v_valid = rms_norm_ref(&v_bias);
        let expected_a_valid = rms_norm_ref(&a_bias);
        for t in 0..5 {
            for d in 0..v_dim {
                assert!(
                    (v_out[t * v_dim + d] - expected_v_valid[d]).abs() < 1e-3,
                    "valid video token {t} dim {d}"
                );
            }
            for d in 0..a_dim {
                assert!(
                    (a_out[t * a_dim + d] - expected_a_valid[d]).abs() < 1e-3,
                    "valid audio token {t} dim {d}"
                );
            }
        }
        for t in 5..8 {
            let r = t % 4; // 1, 2, 3 (absolute position indexing)
            let expected_v_reg = rms_norm_ref(&v_regs[r * v_dim..(r + 1) * v_dim]);
            let expected_a_reg = rms_norm_ref(&a_regs[r * a_dim..(r + 1) * a_dim]);
            for d in 0..v_dim {
                assert!(
                    (v_out[t * v_dim + d] - expected_v_reg[d]).abs() < 1e-2,
                    "register video token {t} (R{r}) dim {d}: got {}, expected {}",
                    v_out[t * v_dim + d],
                    expected_v_reg[d]
                );
            }
            for d in 0..a_dim {
                assert!(
                    (a_out[t * a_dim + d] - expected_a_reg[d]).abs() < 1e-2,
                    "register audio token {t} (R{r}) dim {d}: got {}, expected {}",
                    a_out[t * a_dim + d],
                    expected_a_reg[d]
                );
            }
        }
    }

    #[test]
    fn from_component_parses_real_ltx25_connectors_json_config() {
        let json_cfg: serde_json::Value = serde_json::json!({
            "audio_connector_attention_head_dim": 64,
            "audio_connector_num_attention_heads": 32,
            "audio_connector_num_layers": 8,
            "audio_connector_num_learnable_registers": 128,
            "audio_gated_attn": true,
            "audio_hidden_dim": 2048,
            "caption_channels": 3840,
            "causal_temporal_positioning": false,
            "connector_rope_base_seq_len": 4096,
            "per_modality_projections": true,
            "proj_bias": true,
            "rope_double_precision": true,
            "rope_theta": 10000.0,
            "rope_type": "split",
            "text_proj_in_factor": 49,
            "video_connector_attention_head_dim": 128,
            "video_connector_num_attention_heads": 32,
            "video_connector_num_layers": 8,
            "video_connector_num_learnable_registers": 128,
            "video_gated_attn": true,
            "video_hidden_dim": 4096
        });
        let config_map: Config = serde_json::from_value(json_cfg).unwrap();
        let comp = Component {
            name: "connectors".into(),
            class: ClassRef::new("diffusers", "0.40.0.dev0", "LTX2TextConnectors"),
            config: config_map,
            tensors: Vec::new(),
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert!(looks_like_ltx25_connectors_component(&comp));
        assert_eq!(
            Ltx25ConnectorsConfig::from_component(&comp).unwrap(),
            Ltx25ConnectorsConfig::ltx25()
        );
    }
}
