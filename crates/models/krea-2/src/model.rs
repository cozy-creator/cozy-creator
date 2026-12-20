//! Krea 2 430-tensor `Krea2Transformer2DModel` (`TextFusion`, 28 GQA gated DiT blocks,
//! zero-centered RMSNorm, 6-param modulation in `(prescale, preshift, pregate, postscale,
//! postshift, postgate)` order, 3D interleaved RoPE `(32, 48, 48)` `theta = 1000.0`,
//! optional `RowBias`, `sigmoid_mul` output gate, SwiGLU FFN, `img_in.modules_to_save`
//! channel-concat control override, `LoraSet` + `StepGraph` integration) on `strassen::v1`.

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::graph::{StepGraph, geometry_hash};
use strassen::nn::{
    self, AttnSpec, Attention, Linear, RMSNorm, RopeLayout, RopeTable,
};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightTensor};
use strassen::{Error, Result};
use strassen::diffusion::{SinusoidalTimestepConfig, sinusoidal_timestep_embedding_f32};

use crate::config::{Krea2BuiltinAdapter, Krea2Config};

/// Krea 2 conditioning / adapter execution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Krea2ControlMode {
    /// Base text-to-image generation (`img_in` `[dim, 64]`, no control stream).
    #[default]
    Base,
    /// Built-in Krea 2 adapter / control LoRA (`edit`, `depth`, `pose`, `lineart`, `inpaint`).
    Builtin(Krea2BuiltinAdapter),
}

impl Krea2ControlMode {
    /// Numeric discriminator included in `StepGraph` `geometry_hash`.
    #[inline]
    pub const fn mode_id(self) -> usize {
        match self {
            Self::Base => 0,
            Self::Builtin(adapter) => adapter.mode_id(),
        }
    }
}

/// One rectangular query-key additive attention logit bias range (`Krea2RowBias`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowBiasRange {
    pub q_start: usize,
    pub q_end: usize,
    pub k_start: usize,
    pub k_end: usize,
    pub bias: f32,
}

/// Helper constructors for additive attention logit biases passed via [`AttnSpec::with_row_bias`].
pub struct Krea2RowBias;

impl Krea2RowBias {
    /// Build a `[seq_q, seq_k]` F32 additive attention bias tensor initialized to `0.0` with
    /// each [`RowBiasRange`] added onto `[q_start..q_end, k_start..k_end]`.
    pub fn from_ranges(
        ctx: &StepCtx,
        seq_q: usize,
        seq_k: usize,
        ranges: &[RowBiasRange],
    ) -> Result<Tensor> {
        if seq_q == 0 || seq_k == 0 {
            return Err(Error::Config(format!(
                "Krea2RowBias requires non-zero seq_q ({seq_q}) and seq_k ({seq_k})"
            )));
        }
        let mut vals = vec![0.0f32; seq_q * seq_k];
        for (idx, r) in ranges.iter().enumerate() {
            if r.q_start > r.q_end || r.q_end > seq_q || r.k_start > r.k_end || r.k_end > seq_k {
                return Err(Error::Config(format!(
                    "Krea2RowBias range[{idx}] ({}..{}, {}..{}) out of bounds for [{seq_q}, {seq_k}]",
                    r.q_start, r.q_end, r.k_start, r.k_end
                )));
            }
            if r.bias.is_nan() {
                return Err(Error::Config(format!(
                    "Krea2RowBias range[{idx}] bias must not be NaN"
                )));
            }
            for q in r.q_start..r.q_end {
                let row = &mut vals[q * seq_k..(q + 1) * seq_k];
                for cell in &mut row[r.k_start..r.k_end] {
                    *cell += r.bias;
                }
            }
        }
        ctx.from_host_f32(&vals, [seq_q, seq_k])
    }

    /// Build a 1D `[text_valid.len() + image_tokens]` F32 key-padding bias matching Diffusers'
    /// `encoder_attention_mask`: valid keys receive `0.0`, masked-out text keys receive `-inf`.
    pub fn from_key_valid_mask(
        ctx: &StepCtx,
        text_valid: &[bool],
        image_tokens: usize,
    ) -> Result<Tensor> {
        let total = text_valid
            .len()
            .checked_add(image_tokens)
            .ok_or_else(|| Error::Config("Krea2RowBias key mask length overflow".into()))?;
        if total == 0 {
            return Err(Error::Config(
                "Krea2RowBias::from_key_valid_mask requires total length > 0".into(),
            ));
        }
        let mut vals = vec![0.0f32; total];
        for (i, &valid) in text_valid.iter().enumerate() {
            if !valid {
                vals[i] = f32::NEG_INFINITY;
            }
        }
        ctx.from_host_f32(&vals, [total])
    }
}

/// One reference image's RoPE grid geometry, sequence placement, and attention logit boost inside
/// Krea 2's single-stream sequence (`[text | before_refs | target | after_refs]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Krea2RefSpec {
    /// Patch grid height (`h / 16`).
    pub grid_h: usize,
    /// Patch grid width (`w / 16`).
    pub grid_w: usize,
    /// RoPE frame coordinate (`1.0`, `2.0`, ...).
    pub frame: f32,
    /// Row origin offset in patch tokens (fractional centered origin for Identity Edit's `fit`).
    pub origin_row: f32,
    /// Column origin offset in patch tokens (`target_grid_w as f32` for Identity Edit's `beside`).
    pub origin_col: f32,
    /// `true` places reference tokens BEFORE target (`conradlocke/identity-edit` `Branch.before`);
    /// `false` places reference tokens AFTER target (`ai-toolkit` `Branch.after`).
    pub before_target: bool,
    /// Multiplicative attention boost on target query rows over this reference's keys
    /// (`2.0` -> `+ln(2.0)` additive logit bias for Identity Edit's person reference; `1.0` = neutral).
    pub boost: f32,
}

impl Krea2RefSpec {
    /// Identity Edit (`Branch.before`) reference spec placed before target at `(frame, origin_row, origin_col)`.
    pub fn before(
        grid_h: usize,
        grid_w: usize,
        frame: f32,
        origin_row: f32,
        origin_col: f32,
        boost: f32,
    ) -> Self {
        Self {
            grid_h,
            grid_w,
            frame,
            origin_row,
            origin_col,
            before_target: true,
            boost,
        }
    }

    /// ai-toolkit (`Branch.after`) reference spec placed after target at `(frame, 0.0, 0.0)`.
    pub fn after(grid_h: usize, grid_w: usize, frame: f32) -> Self {
        Self {
            grid_h,
            grid_w,
            frame,
            origin_row: 0.0,
            origin_col: 0.0,
            before_target: false,
            boost: 1.0,
        }
    }

    /// Token count (`grid_h * grid_w`), rejecting zero dims or overflow.
    pub fn tokens(&self) -> Result<usize> {
        if self.grid_h == 0 || self.grid_w == 0 {
            return Err(Error::Config(format!(
                "Krea2RefSpec grid ({}, {}) must be positive",
                self.grid_h, self.grid_w
            )));
        }
        self.grid_h
            .checked_mul(self.grid_w)
            .ok_or_else(|| Error::Config("Krea2RefSpec grid_h * grid_w overflow".into()))
    }

    /// Deterministic integer tuple for `StepGraph` geometry hashing and cache keys.
    pub fn cache_key(&self) -> (usize, usize, u32, u32, u32, bool, u32) {
        let canon = |v: f32| if v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() };
        (
            self.grid_h,
            self.grid_w,
            canon(self.frame),
            canon(self.origin_row),
            canon(self.origin_col),
            self.before_target,
            canon(self.boost),
        )
    }
}

/// One contiguous query-row segment with an optional 1D `[S_k]` additive attention logit bias,
/// avoiding dense `[S_q, S_k]` allocation on 2 MP+ sequences (exact match with `krea_2/model.py::RowBias`).
#[derive(Debug, Clone)]
pub struct Krea2RowBiasSegment {
    pub q_start: usize,
    pub q_end: usize,
    /// Optional 1D `[S_k]` F32 additive logit bias applied to query rows `q_start..q_end`.
    pub bias_1d: Option<Tensor>,
}

/// Optional per-forward conditioning inputs for [`Krea2Transformer2DModel`].
#[derive(Debug, Default)]
pub struct Krea2ForwardConditioning<'a> {
    /// Active generation / control mode (included in `StepGraph` `geometry_hash`).
    pub mode: Krea2ControlMode,
    /// Optional channel-concat control latents `[B, S_img, ctrl_c]` (e.g. `depth` `64` ch ->
    /// `128` ch projected through `img_in.modules_to_save [6144, 128]`).
    pub channel_control: Option<&'a Tensor>,
    /// Optional sequence-concatenated reference image latents `[B, S_ref, in_channels]`
    /// (all `before_target` references followed by all `after_target` references).
    pub ref_latents: Option<&'a Tensor>,
    /// Patch grid `(grid_h, grid_w)` for each concatenated reference image in `ref_latents`.
    /// Used directly when `ref_specs` is empty (legacy after-target `(t = i + 1, 0, 0)` behavior).
    pub ref_grid_shapes: Vec<(usize, usize)>,
    /// Detailed per-reference placement, RoPE origin, and `ref_boost` metadata matching
    /// `krea_2/adapters.py` (`before` target for Identity Edit, `after` target for ai-toolkit controls).
    /// When empty, defaults to `ref_grid_shapes` placed after target with `origin = (0, 0)` and `boost = 1.0`.
    pub ref_specs: Vec<Krea2RefSpec>,
    /// When `true` and `after` references are present, `after` query rows receive `-inf` attention
    /// bias over `[0 .. target_end]` so they attend only among themselves (ai-toolkit `kv_cache`).
    pub isolate_after_refs: bool,
    /// When `true` and `after` references are present, `after` tokens receive `t = 0.0` adaLN
    /// modulation while `[text, before, target]` receive the step's noisy `t` modulation.
    pub after_refs_zero_timestep: bool,
    /// Optional additive attention logit bias for DiT self-attention (`AttnSpec::with_row_bias`).
    ///
    /// Under CFG with equal positive and negative text lengths (`pos_text_len == neg_text_len`),
    /// this bias is shared across both branches unless [`Self::neg_row_bias`] is explicitly set.
    /// When `pos_text_len != neg_text_len`, callers must provide [`Self::neg_row_bias`] explicitly.
    pub row_bias: Option<&'a Tensor>,
    /// Optional negative-branch additive attention logit bias for DiT self-attention under CFG.
    pub neg_row_bias: Option<&'a Tensor>,
    /// Optional additive attention logit bias for `text_fusion.refiner_blocks`.
    ///
    /// Under CFG with `pos_text_len != neg_text_len`, callers must provide
    /// [`Self::neg_text_row_bias`] explicitly when `text_row_bias` is set.
    pub text_row_bias: Option<&'a Tensor>,
    /// Optional negative-branch additive attention logit bias for `text_fusion.refiner_blocks` under CFG.
    pub neg_text_row_bias: Option<&'a Tensor>,
    /// Current denoising step index (forwarded into `AttnSpec::with_step`).
    pub step_idx: usize,
    /// Total denoising step count (forwarded into `AttnSpec::with_total_steps`).
    pub total_steps: usize,
}

impl<'a> Krea2ForwardConditioning<'a> {
    pub fn base() -> Self {
        Self::default()
    }

    pub fn with_mode(mut self, mode: Krea2ControlMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn with_builtin(mut self, adapter: Krea2BuiltinAdapter) -> Self {
        self.mode = Krea2ControlMode::Builtin(adapter);
        self
    }

    pub fn with_channel_control(mut self, control: &'a Tensor) -> Self {
        self.channel_control = Some(control);
        self
    }

    pub fn with_ref_latents(
        mut self,
        ref_latents: &'a Tensor,
        ref_grid_shapes: Vec<(usize, usize)>,
    ) -> Self {
        self.ref_latents = Some(ref_latents);
        self.ref_grid_shapes = ref_grid_shapes;
        self
    }

    pub fn with_ref_specs(mut self, ref_specs: Vec<Krea2RefSpec>) -> Self {
        self.ref_grid_shapes = ref_specs.iter().map(|s| (s.grid_h, s.grid_w)).collect();
        self.ref_specs = ref_specs;
        self
    }

    pub fn with_isolated_after_refs(mut self, isolated: bool, zero_timestep: bool) -> Self {
        self.isolate_after_refs = isolated;
        self.after_refs_zero_timestep = zero_timestep;
        self
    }

    /// Resolve effective per-reference specs: explicit `ref_specs` when provided, otherwise
    /// legacy after-target specs synthesized from `ref_grid_shapes`.
    pub fn resolved_ref_specs(&self) -> Vec<Krea2RefSpec> {
        if !self.ref_specs.is_empty() {
            return self.ref_specs.clone();
        }
        self.ref_grid_shapes
            .iter()
            .enumerate()
            .map(|(i, &(gh, gw))| Krea2RefSpec::after(gh, gw, (i + 1) as f32))
            .collect()
    }

    pub fn with_row_bias(mut self, row_bias: &'a Tensor) -> Self {
        self.row_bias = Some(row_bias);
        self
    }

    pub fn with_neg_row_bias(mut self, neg_row_bias: &'a Tensor) -> Self {
        self.neg_row_bias = Some(neg_row_bias);
        self
    }

    pub fn with_text_row_bias(mut self, text_row_bias: &'a Tensor) -> Self {
        self.text_row_bias = Some(text_row_bias);
        self
    }

    pub fn with_neg_text_row_bias(mut self, neg_text_row_bias: &'a Tensor) -> Self {
        self.neg_text_row_bias = Some(neg_text_row_bias);
        self
    }

    pub fn with_step(mut self, step_idx: usize, total_steps: usize) -> Self {
        self.step_idx = step_idx;
        self.total_steps = total_steps;
        self
    }
}

/// Widened `img_in.modules_to_save` projection (`[dim, control_in_channels]` + `[dim]` bias)
/// carried by channel-concat control LoRAs such as `depth` (`[6144, 128]`).
#[derive(Debug, Clone)]
pub struct Krea2ImgInOverride {
    pub adapter: Krea2BuiltinAdapter,
    pub control_in_channels: usize,
    pub linear: Linear,
}

impl Krea2ImgInOverride {
    /// Load `img_in.modules_to_save.{weight,bias}` via [`WeightLoader`] into a pinned module.
    pub fn load(
        adapter: Krea2BuiltinAdapter,
        control_in_channels: usize,
        dim: usize,
        loader: &WeightLoader,
    ) -> Result<PinnedModule<Self>> {
        if !adapter.supports_img_in_modules_to_save() {
            return Err(Error::Config(format!(
                "built-in adapter {:?} does not support img_in.modules_to_save channel-concat override",
                adapter.as_str()
            )));
        }
        if control_in_channels == 0 || dim == 0 {
            return Err(Error::Config(format!(
                "Krea2ImgInOverride requires positive control_in_channels ({control_in_channels}) and dim ({dim})"
            )));
        }
        let group_name = format!("img_in_override_{}", adapter.as_str());
        loader.pinned_group(&group_name, |g| {
            let linear = g
                .pp("img_in")
                .linear_bias_no_quant("modules_to_save", control_in_channels, dim)?;
            Ok(Self {
                adapter,
                control_in_channels,
                linear,
            })
        })
    }
}

/// Compute exact Krea 2 cos-first sinusoidal timestep embeddings (`[B, embed_dim]` in FP32).
///
/// Matches `Krea2TimestepEmbedding.forward`:
/// `freqs[i] = exp(-ln(10000) * i / (embed_dim / 2))`,
/// `args = (t * 1000.0) * freqs[i]`, `emb = [cos(args), sin(args)]`.
pub fn sinusoidal_timestep_emb_f32(timesteps: &[f32], embed_dim: usize) -> Result<Vec<f32>> {
    if timesteps.is_empty() {
        return Err(Error::Config(
            "sinusoidal_timestep_emb_f32 requires at least one timestep".into(),
        ));
    }
    sinusoidal_timestep_embedding_f32(
        timesteps,
        embed_dim,
        SinusoidalTimestepConfig::scaled_1000_f64(),
    )
}

/// Build Krea 2 3D `(t, h, w)` position IDs for `[text | before_refs... | target_image | after_refs...]`.
///
/// - Text tokens: `(0, 0, 0)`.
/// - `before_target` references (Identity Edit `Branch.before`): `(spec.frame, y + origin_row, x + origin_col)`.
/// - Target image tokens (`grid_h * grid_w`): `(0, y, x)`.
/// - `after_target` references (ai-toolkit `Branch.after`): `(spec.frame, y + origin_row, x + origin_col)`.
pub fn krea2_position_ids_with_specs(
    text_seq_len: usize,
    grid_h: usize,
    grid_w: usize,
    ref_specs: &[Krea2RefSpec],
) -> Result<Vec<Vec<f32>>> {
    if grid_h == 0 || grid_w == 0 {
        return Err(Error::Config(format!(
            "krea2_position_ids requires positive grid_h ({grid_h}) and grid_w ({grid_w})"
        )));
    }
    let img_tokens = grid_h
        .checked_mul(grid_w)
        .ok_or_else(|| Error::Config("krea2_position_ids grid_h * grid_w overflow".into()))?;
    let mut seen_after = false;
    let mut ref_tokens = 0usize;
    for (idx, spec) in ref_specs.iter().enumerate() {
        if spec.before_target {
            if seen_after {
                return Err(Error::Config(format!(
                    "Krea2RefSpec[{idx}] has before_target=true after an after-target reference; all before_target refs must precede after_target refs"
                )));
            }
        } else {
            seen_after = true;
        }
        let n = spec.tokens()?;
        ref_tokens = ref_tokens
            .checked_add(n)
            .ok_or_else(|| Error::Config("krea2_position_ids total token overflow".into()))?;
    }
    let total = text_seq_len
        .checked_add(img_tokens)
        .and_then(|v| v.checked_add(ref_tokens))
        .ok_or_else(|| Error::Config("krea2_position_ids total length overflow".into()))?;

    let mut positions = Vec::with_capacity(total);
    for _ in 0..text_seq_len {
        positions.push(vec![0.0, 0.0, 0.0]);
    }
    for spec in ref_specs.iter().filter(|s| s.before_target) {
        for y in 0..spec.grid_h {
            for x in 0..spec.grid_w {
                positions.push(vec![
                    spec.frame,
                    y as f32 + spec.origin_row,
                    x as f32 + spec.origin_col,
                ]);
            }
        }
    }
    for y in 0..grid_h {
        for x in 0..grid_w {
            positions.push(vec![0.0, y as f32, x as f32]);
        }
    }
    for spec in ref_specs.iter().filter(|s| !s.before_target) {
        for y in 0..spec.grid_h {
            for x in 0..spec.grid_w {
                positions.push(vec![
                    spec.frame,
                    y as f32 + spec.origin_row,
                    x as f32 + spec.origin_col,
                ]);
            }
        }
    }
    Ok(positions)
}

/// Build Krea 2 3D `(t, h, w)` position IDs for `[text, target_image, ref_images...]`.
///
/// - Text tokens: `(0, 0, 0)`.
/// - Target image tokens (`grid_h * grid_w`): `(0, y, x)`.
/// - Reference image `r` (`ref_grid_shapes[r] = (rh, rw)`): `(r + 1, y, x)`.
pub fn krea2_position_ids(
    text_seq_len: usize,
    grid_h: usize,
    grid_w: usize,
    ref_grid_shapes: &[(usize, usize)],
) -> Result<Vec<Vec<f32>>> {
    let specs: Vec<Krea2RefSpec> = ref_grid_shapes
        .iter()
        .enumerate()
        .map(|(i, &(rh, rw))| Krea2RefSpec::after(rh, rw, (i + 1) as f32))
        .collect();
    krea2_position_ids_with_specs(text_seq_len, grid_h, grid_w, &specs)
}

/// Build Krea 2's 3D interleaved [`RopeTable`] (`axes_dims_rope = [32, 48, 48]`, `theta = 1000.0`)
/// using explicit [`Krea2RefSpec`] placement and fractional RoPE origins.
pub fn build_krea2_rope_with_specs(
    ctx: &StepCtx,
    config: &Krea2Config,
    text_seq_len: usize,
    grid_h: usize,
    grid_w: usize,
    ref_specs: &[Krea2RefSpec],
) -> Result<RopeTable> {
    config.validate()?;
    let positions = krea2_position_ids_with_specs(text_seq_len, grid_h, grid_w, ref_specs)?;
    RopeTable::from_nd_axes(
        ctx,
        &positions,
        &config.axes_dims_rope,
        config.rope_theta,
        RopeLayout::Interleaved,
    )
}

/// Build Krea 2's 3D interleaved [`RopeTable`] (`axes_dims_rope = [32, 48, 48]`, `theta = 1000.0`).
pub fn build_krea2_rope(
    ctx: &StepCtx,
    config: &Krea2Config,
    text_seq_len: usize,
    grid_h: usize,
    grid_w: usize,
    ref_grid_shapes: &[(usize, usize)],
) -> Result<RopeTable> {
    config.validate()?;
    let positions = krea2_position_ids(text_seq_len, grid_h, grid_w, ref_grid_shapes)?;
    RopeTable::from_nd_axes(
        ctx,
        &positions,
        &config.axes_dims_rope,
        config.rope_theta,
        RopeLayout::Interleaved,
    )
}

/// Krea 2 gated multi-head / grouped-query self-attention with zero-centered QK-RMSNorm
/// and elementwise `sigmoid(to_gate(x))` output gate.
#[derive(Debug, Clone)]
pub struct Krea2Attention {
    pub to_q: Linear,
    pub to_k: Linear,
    pub to_v: Linear,
    pub to_gate: Linear,
    pub to_out: Linear,
    pub norm_q: RMSNorm,
    pub norm_k: RMSNorm,
    pub attn: Attention,
    pub dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
}

impl Krea2Attention {
    fn load(
        loader: &WeightLoader,
        dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        eps: f32,
        quantizable: bool,
    ) -> Result<Self> {
        let kv_dim = num_kv_heads * head_dim;
        let attn = Attention::gqa(num_heads, num_kv_heads, head_dim)?;
        let load_lin = |l: &WeightLoader, name: &str, inf: usize, outf: usize| {
            if quantizable {
                l.linear(name, inf, outf)
            } else {
                l.linear_no_quant(name, inf, outf)
            }
        };
        Ok(Self {
            to_q: load_lin(loader, "to_q", dim, dim)?,
            to_k: load_lin(loader, "to_k", dim, kv_dim)?,
            to_v: load_lin(loader, "to_v", dim, kv_dim)?,
            to_gate: load_lin(loader, "to_gate", dim, dim)?,
            to_out: load_lin(&loader.pp("to_out"), "0", dim, dim)?,
            norm_q: loader.rms_norm_zero_center("norm_q", head_dim, eps)?,
            norm_k: loader.rms_norm_zero_center("norm_k", head_dim, eps)?,
            attn,
            dim,
            num_heads,
            num_kv_heads,
            head_dim,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        rope: Option<&RopeTable>,
        row_bias: Option<&Tensor>,
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
    ) -> Result<Tensor> {
        self.forward_with_segments(ctx, x, rope, row_bias, &[], layer_idx, step_idx, total_steps)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_segments(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        rope: Option<&RopeTable>,
        row_bias: Option<&Tensor>,
        bias_segments: &[Krea2RowBiasSegment],
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
    ) -> Result<Tensor> {
        let (b, seq, d) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        if d != self.dim {
            return Err(Error::Config(format!(
                "Krea2Attention input last dim {d} != configured dim {}",
                self.dim
            )));
        }
        ctx.scoped_out([b, seq, self.dim], x.dtype(), |s, out| {
            let prep = Linear::prepare_int8_input(
                s,
                x,
                &[&self.to_q, &self.to_k, &self.to_v, &self.to_gate],
            )?;
            let q_lin = self.to_q.forward_prepared(s, &prep)?;
            let k_lin = self.to_k.forward_prepared(s, &prep)?;
            let v_lin = self.to_v.forward_prepared(s, &prep)?;
            let gate = self.to_gate.forward_prepared(s, &prep)?;

            let q_4d = q_lin.view([b, seq, self.num_heads, self.head_dim])?;
            let k_4d = k_lin.view([b, seq, self.num_kv_heads, self.head_dim])?;
            let v_4d = v_lin.view([b, seq, self.num_kv_heads, self.head_dim])?;

            // Zero-centered QK-RMSNorm `(1 + w)` applied before RoPE (required for CUDA
            // fused RoPE compatibility since `RopeTable` forbids fused zero_center norms).
            let mut q = self.norm_q.forward(s, &q_4d)?;
            let mut k = self.norm_k.forward(s, &k_4d)?;

            if let Some(r) = rope {
                r.apply_qk_in_place(s, &mut q, &mut k, None, None)?;
            }

            let attn_4d = if row_bias.is_none() && !bias_segments.is_empty() {
                let mut seg_outs: Vec<Tensor> = Vec::with_capacity(bias_segments.len());
                for seg in bias_segments {
                    let seg_len = seg.q_end.saturating_sub(seg.q_start);
                    if seg_len == 0 {
                        continue;
                    }
                    let q_seg = nn::contiguous(s, &q.narrow(1, seg.q_start, seg_len)?)?;
                    let mut spec = AttnSpec::new()
                        .with_layer(layer_idx)
                        .with_step(step_idx)
                        .with_total_steps(total_steps);
                    if let Some(ref b1d) = seg.bias_1d {
                        spec = spec.with_row_bias(b1d);
                    }
                    seg_outs.push(self.attn.forward(s, &q_seg, &k, &v_4d, spec)?);
                }
                if seg_outs.len() == 1 {
                    seg_outs.pop().expect("len == 1")
                } else {
                    let refs: Vec<&Tensor> = seg_outs.iter().collect();
                    nn::cat(s, &refs, 1)?
                }
            } else {
                let mut spec = AttnSpec::new()
                    .with_layer(layer_idx)
                    .with_step(step_idx)
                    .with_total_steps(total_steps);
                if let Some(bias) = row_bias {
                    spec = spec.with_row_bias(bias);
                }

                // Native cuDNN 9 GQA on CUDA (zero KV expansion) with transparent fallback in Attention.
                self.attn.forward(s, &q, &k, &v_4d, spec)?
            };

            let attn_flat = attn_4d.view([b, seq, self.dim])?;
            let gated = nn::sigmoid_mul(s, &attn_flat, &gate)?;
            self.to_out.forward_into(s, &gated, out)
        })
    }
}

/// Krea 2 SwiGLU feed-forward network (`down(silu(gate(x)) * up(x))`).
#[derive(Debug, Clone)]
pub struct Krea2SwiGLU {
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
    pub dim: usize,
    pub intermediate: usize,
}

impl Krea2SwiGLU {
    fn load(
        loader: &WeightLoader,
        dim: usize,
        intermediate: usize,
        quantizable: bool,
    ) -> Result<Self> {
        let load_lin = |name: &str, inf: usize, outf: usize| {
            if quantizable {
                loader.linear(name, inf, outf)
            } else {
                loader.linear_no_quant(name, inf, outf)
            }
        };
        Ok(Self {
            gate: load_lin("gate", dim, intermediate)?,
            up: load_lin("up", dim, intermediate)?,
            down: load_lin("down", intermediate, dim)?,
            dim,
            intermediate,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, seq, d) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        if d != self.dim {
            return Err(Error::Config(format!(
                "Krea2SwiGLU input last dim {d} != configured dim {}",
                self.dim
            )));
        }
        ctx.scoped_out([b, seq, self.dim], x.dtype(), |s, out| {
            let prep = Linear::prepare_int8_input(s, x, &[&self.gate, &self.up])?;
            let g = self.gate.forward_prepared(s, &prep)?;
            let u = self.up.forward_prepared(s, &prep)?;
            self.down.forward_swiglu_split_into(s, &g, &u, out)
        })
    }
}

/// Pre-norm transformer block used inside [`Krea2TextFusion`] (no RoPE, no timestep modulation).
#[derive(Debug, Clone)]
pub struct Krea2TextFusionBlock {
    pub norm1: RMSNorm,
    pub norm2: RMSNorm,
    pub attn: Krea2Attention,
    pub ff: Krea2SwiGLU,
}

impl Krea2TextFusionBlock {
    fn load(
        loader: &WeightLoader,
        dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        intermediate: usize,
        eps: f32,
    ) -> Result<Self> {
        Ok(Self {
            norm1: loader.rms_norm_zero_center("norm1", dim, eps)?,
            norm2: loader.rms_norm_zero_center("norm2", dim, eps)?,
            attn: Krea2Attention::load(
                &loader.pp("attn"),
                dim,
                num_heads,
                num_kv_heads,
                head_dim,
                eps,
                false,
            )?,
            ff: Krea2SwiGLU::load(&loader.pp("ff"), dim, intermediate, false)?,
        })
    }

    pub fn forward_in_place(
        &self,
        ctx: &StepCtx,
        x: &mut Tensor,
        row_bias: Option<&Tensor>,
        layer_idx: usize,
    ) -> Result<()> {
        ctx.scope(|s| {
            let n1 = self.norm1.forward(s, x)?;
            let a = self.attn.forward(s, &n1, None, row_bias, layer_idx, 0, 1)?;
            nn::add_in_place(s, x, &a)?;
            let n2 = self.norm2.forward(s, x)?;
            let f = self.ff.forward(s, &n2)?;
            nn::add_in_place(s, x, &f)
        })
    }
}

/// Krea 2 multi-layer text fusion module (`2` layerwise blocks + `projector [1, 12]` +
/// `2` refiner blocks = 49 tensors).
#[derive(Debug, Clone)]
pub struct Krea2TextFusion {
    pub layerwise_blocks: Vec<Krea2TextFusionBlock>,
    pub projector: Linear,
    pub refiner_blocks: Vec<Krea2TextFusionBlock>,
    pub num_text_layers: usize,
    pub text_dim: usize,
}

impl Krea2TextFusion {
    fn load(loader: &WeightLoader, cfg: &Krea2Config) -> Result<Self> {
        let thd = cfg.text_head_dim();
        let mut layerwise_blocks = Vec::with_capacity(cfg.num_layerwise_text_blocks);
        for i in 0..cfg.num_layerwise_text_blocks {
            layerwise_blocks.push(Krea2TextFusionBlock::load(
                &loader.pp(format!("layerwise_blocks.{i}")),
                cfg.text_dim,
                cfg.text_num_heads,
                cfg.text_num_kv_heads,
                thd,
                cfg.text_intermediate,
                cfg.eps,
            )?);
        }
        let projector = loader.linear_no_quant("projector", cfg.text_num_layers, 1)?;
        let mut refiner_blocks = Vec::with_capacity(cfg.num_refiner_text_blocks);
        for i in 0..cfg.num_refiner_text_blocks {
            refiner_blocks.push(Krea2TextFusionBlock::load(
                &loader.pp(format!("refiner_blocks.{i}")),
                cfg.text_dim,
                cfg.text_num_heads,
                cfg.text_num_kv_heads,
                thd,
                cfg.text_intermediate,
                cfg.eps,
            )?);
        }
        Ok(Self {
            layerwise_blocks,
            projector,
            refiner_blocks,
            num_text_layers: cfg.text_num_layers,
            text_dim: cfg.text_dim,
        })
    }

    /// Fuse `[B, S_txt, num_text_layers, text_dim]` tapped Qwen3-VL-4B hidden states into
    /// `[B, S_txt, text_dim]`.
    pub fn forward(
        &self,
        ctx: &StepCtx,
        encoder_hidden_states: &Tensor,
        text_row_bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        encoder_hidden_states.validate_live()?;
        if encoder_hidden_states.ndim() != 4 {
            return Err(Error::Config(format!(
                "Krea2TextFusion expects 4D [B, S_txt, num_text_layers, text_dim], got {:?}",
                encoder_hidden_states.shape()
            )));
        }
        let (b, seq_len, layers, dim) = (
            encoder_hidden_states.dim(0)?,
            encoder_hidden_states.dim(1)?,
            encoder_hidden_states.dim(2)?,
            encoder_hidden_states.dim(3)?,
        );
        if b == 0 || seq_len == 0 {
            return Err(Error::Config(format!(
                "Krea2TextFusion requires non-zero batch ({b}) and text_seq_len ({seq_len})"
            )));
        }
        if layers != self.num_text_layers || dim != self.text_dim {
            return Err(Error::Config(format!(
                "Krea2TextFusion shape mismatch: got [B={b}, S={seq_len}, L={layers}, D={dim}], expected L={}, D={}",
                self.num_text_layers, self.text_dim
            )));
        }

        ctx.scoped_out([b, seq_len, dim], encoder_hidden_states.dtype(), |s, out| {
            // 1. Layerwise attention across the tapped-layer axis for each token independently.
            let x_c = nn::contiguous(s, encoder_hidden_states)?;
            let mut lw = s.alloc([b * seq_len, layers, dim], x_c.dtype())?;
            nn::copy_into(s, &x_c.view([b * seq_len, layers, dim])?, &mut lw)?;
            for (idx, blk) in self.layerwise_blocks.iter().enumerate() {
                blk.forward_in_place(s, &mut lw, None, idx)?;
            }

            // 2. Collapse tapped-layer axis via `projector` (`[1, num_text_layers]` -> squeeze).
            let lw_4d = lw.view([b, seq_len, layers, dim])?;
            let lw_perm = nn::contiguous(s, &lw_4d.permute(&[0, 1, 3, 2])?)?;
            let proj = self.projector.forward(s, &lw_perm)?;
            let mut refined = s.alloc([b, seq_len, dim], proj.dtype())?;
            nn::copy_into(s, &proj.squeeze(-1)?, &mut refined)?;

            // 3. Sequence-level refiner blocks across `S_txt`.
            for (idx, blk) in self.refiner_blocks.iter().enumerate() {
                blk.forward_in_place(s, &mut refined, text_row_bias, idx)?;
            }

            nn::copy_into(s, &refined, out)
        })
    }
}

/// Projects fused text features `[B, S_txt, text_dim]` into DiT width `[B, S_txt, dim]` (`txt_in`).
#[derive(Debug, Clone)]
pub struct Krea2TextProjection {
    pub norm: RMSNorm,
    pub linear_1: Linear,
    pub linear_2: Linear,
    pub text_dim: usize,
    pub dim: usize,
}

impl Krea2TextProjection {
    fn load(loader: &WeightLoader, text_dim: usize, dim: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            norm: loader.rms_norm_zero_center("norm", text_dim, eps)?,
            linear_1: loader.linear_bias_no_quant("linear_1", text_dim, dim)?,
            linear_2: loader.linear_bias_no_quant("linear_2", dim, dim)?,
            text_dim,
            dim,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, seq, d) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        if d != self.text_dim {
            return Err(Error::Config(format!(
                "Krea2TextProjection input last dim {d} != text_dim {}",
                self.text_dim
            )));
        }
        ctx.scoped_out([b, seq, self.dim], x.dtype(), |s, out| {
            let n = self.norm.forward(s, x)?;
            let h1 = self.linear_1.forward(s, &n)?;
            let act = nn::gelu_tanh(s, &h1)?;
            self.linear_2.forward_into(s, &act, out)
        })
    }
}

/// Sinusoidal flow-time embedding (cos-first, `t * 1000`) + 2-layer GeLU-tanh MLP (`time_embed`).
#[derive(Debug, Clone)]
pub struct Krea2TimestepEmbedding {
    pub linear_1: Linear,
    pub linear_2: Linear,
    pub embed_dim: usize,
    pub dim: usize,
}

impl Krea2TimestepEmbedding {
    fn load(loader: &WeightLoader, embed_dim: usize, dim: usize) -> Result<Self> {
        Ok(Self {
            linear_1: loader.linear_bias_no_quant("linear_1", embed_dim, dim)?,
            linear_2: loader.linear_bias_no_quant("linear_2", dim, dim)?,
            embed_dim,
            dim,
        })
    }

    /// Compute `[B, 1, dim]` timestep embedding from flow times `timesteps` in `[0, 1]`.
    pub fn forward(&self, ctx: &StepCtx, timesteps: &[f32], dtype: DType) -> Result<Tensor> {
        let batch = timesteps.len();
        let sin_f32 = sinusoidal_timestep_emb_f32(timesteps, self.embed_dim)?;
        ctx.scoped_out([batch, 1, self.dim], dtype, |s, out| {
            let emb = match dtype {
                DType::Bf16 => s.from_host_f32_as_bf16(&sin_f32, [batch, 1, self.embed_dim])?,
                DType::F32 => s.from_host_f32(&sin_f32, [batch, 1, self.embed_dim])?,
                other => {
                    return Err(Error::Config(format!(
                        "Krea2TimestepEmbedding requires BF16 or F32 activations, got {other}"
                    )));
                }
            };
            let h1 = self.linear_1.forward(s, &emb)?;
            let act = nn::gelu_tanh(s, &h1)?;
            self.linear_2.forward_into(s, &act, out)
        })
    }
}

/// Final adaptive zero-centered RMSNorm and velocity projection (`final_layer`).
#[derive(Debug, Clone)]
pub struct Krea2FinalLayer {
    pub scale_shift_table: WeightTensor,
    pub norm: RMSNorm,
    pub linear: Linear,
    pub dim: usize,
    pub out_channels: usize,
}

impl Krea2FinalLayer {
    fn load(loader: &WeightLoader, dim: usize, out_channels: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            scale_shift_table: loader.tensor("scale_shift_table", [2, dim])?,
            norm: loader.rms_norm_zero_center("norm", dim, eps)?,
            linear: loader.linear_bias_no_quant("linear", dim, out_channels)?,
            dim,
            out_channels,
        })
    }

    /// Apply `(1 + scale) * zero_center_rmsnorm(x) + shift` (`scale = row 0`, `shift = row 1`)
    /// then linear velocity projection `[B, S_img, out_channels]`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor, temb: &Tensor) -> Result<Tensor> {
        let (b, seq, d) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        if d != self.dim {
            return Err(Error::Config(format!(
                "Krea2FinalLayer input last dim {d} != configured dim {}",
                self.dim
            )));
        }
        ctx.scoped_out([b, seq, self.out_channels], x.dtype(), |s, out| {
            let table_t = self.scale_shift_table.as_tensor();
            let (scale, shift) = if b == 1 {
                let temb_1 = nn::contiguous(s, &temb.view([1, self.dim])?)?;
                let mut m = nn::cat(s, &[&temb_1, &temb_1], 0)?;
                nn::add_in_place(s, &mut m, table_t)?;
                (m.narrow(0, 0, 1)?, m.narrow(0, 1, 1)?)
            } else {
                let temb_3d = nn::contiguous(s, &temb.view([b, 1, self.dim])?)?;
                let mut m = nn::cat(s, &[&temb_3d, &temb_3d], 1)?;
                let t_u = table_t.unsqueeze(0)?;
                let t_rep = nn::cat(s, &vec![&t_u; b], 0)?;
                nn::add_in_place(s, &mut m, &t_rep)?;
                let sc = nn::contiguous(s, &m.narrow(1, 0, 1)?)?.view([b, self.dim])?;
                let sh = nn::contiguous(s, &m.narrow(1, 1, 1)?)?.view([b, self.dim])?;
                (sc, sh)
            };
            // `RMSNorm::forward_adaln(ctx, x, shift, scale)` computes `(1 + scale) * norm(x) + shift`.
            let modulated = self.norm.forward_adaln(s, x, &shift, &scale)?;
            self.linear.forward_into(s, &modulated, out)
        })
    }
}

/// Pinned shared Krea 2 modules (66 tensors total for canonical Krea 2).
#[derive(Debug, Clone)]
pub struct Krea2Pinned {
    pub img_in: Linear,
    pub time_embed: Krea2TimestepEmbedding,
    pub time_mod_proj: Linear,
    pub text_fusion: Krea2TextFusion,
    pub txt_in: Krea2TextProjection,
    pub final_layer: Krea2FinalLayer,
}

/// One single-stream GQA gated DiT block (`transformer_blocks.{i}`, 13 tensors each).
///
/// Exact 6-parameter modulation order: `(prescale, preshift, pregate, postscale, postshift, postgate)`.
#[derive(Debug, Clone)]
pub struct Krea2TransformerBlock {
    pub scale_shift_table: WeightTensor,
    pub norm1: RMSNorm,
    pub norm2: RMSNorm,
    pub attn: Krea2Attention,
    pub ff: Krea2SwiGLU,
    pub dim: usize,
}

impl Krea2TransformerBlock {
    fn load(loader: &WeightLoader, cfg: &Krea2Config) -> Result<Self> {
        Ok(Self {
            scale_shift_table: loader.tensor("scale_shift_table", [6, cfg.dim])?,
            norm1: loader.rms_norm_zero_center("norm1", cfg.dim, cfg.eps)?,
            norm2: loader.rms_norm_zero_center("norm2", cfg.dim, cfg.eps)?,
            attn: Krea2Attention::load(
                &loader.pp("attn"),
                cfg.dim,
                cfg.num_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                cfg.eps,
                true,
            )?,
            ff: Krea2SwiGLU::load(&loader.pp("ff"), cfg.dim, cfg.intermediate, true)?,
            dim: cfg.dim,
        })
    }

    /// Compute the 6 modulation slices `(prescale, preshift, pregate, postscale, postshift, postgate)`
    /// in exact Krea 2 order (scale BEFORE shift!).
    fn unpack_modulation(
        &self,
        ctx: &StepCtx,
        temb_mod: &Tensor,
        batch: usize,
    ) -> Result<[Tensor; 6]> {
        let table_t = self.scale_shift_table.as_tensor();
        if batch == 1 {
            let mut m = ctx.alloc([6, self.dim], temb_mod.dtype())?;
            nn::copy_into(ctx, &temb_mod.view([6, self.dim])?, &mut m)?;
            nn::add_in_place(ctx, &mut m, table_t)?;
            Ok([
                m.narrow(0, 0, 1)?, // 0: prescale
                m.narrow(0, 1, 1)?, // 1: preshift
                m.narrow(0, 2, 1)?, // 2: pregate
                m.narrow(0, 3, 1)?, // 3: postscale
                m.narrow(0, 4, 1)?, // 4: postshift
                m.narrow(0, 5, 1)?, // 5: postgate
            ])
        } else {
            let mut m = ctx.alloc([batch, 6, self.dim], temb_mod.dtype())?;
            nn::copy_into(ctx, &temb_mod.view([batch, 6, self.dim])?, &mut m)?;
            let t_u = table_t.unsqueeze(0)?;
            let t_rep = nn::cat(ctx, &vec![&t_u; batch], 0)?;
            nn::add_in_place(ctx, &mut m, &t_rep)?;
            let mut rows = Vec::with_capacity(6);
            for idx in 0..6 {
                rows.push(nn::contiguous(ctx, &m.narrow(1, idx, 1)?)?.view([batch, self.dim])?);
            }
            let arr: [Tensor; 6] = rows
                .try_into()
                .map_err(|_| Error::Config("expected 6 modulation vectors".into()))?;
            Ok(arr)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_split_adaln(
        ctx: &StepCtx,
        norm: &RMSNorm,
        hidden: &Tensor,
        split_idx: usize,
        shift_main: &Tensor,
        scale_main: &Tensor,
        shift_zero: &Tensor,
        scale_zero: &Tensor,
    ) -> Result<Tensor> {
        let seq = hidden.dim(1)?;
        let main_in = nn::contiguous(ctx, &hidden.narrow(1, 0, split_idx)?)?;
        let zero_in = nn::contiguous(ctx, &hidden.narrow(1, split_idx, seq - split_idx)?)?;
        let main_out = norm.forward_adaln(ctx, &main_in, shift_main, scale_main)?;
        let zero_out = norm.forward_adaln(ctx, &zero_in, shift_zero, scale_zero)?;
        nn::cat(ctx, &[&main_out, &zero_out], 1)
    }

    fn apply_split_gate_residual_in_place(
        ctx: &StepCtx,
        hidden: &mut Tensor,
        residual: &Tensor,
        split_idx: usize,
        gate_main: &Tensor,
        gate_zero: &Tensor,
    ) -> Result<()> {
        let seq = hidden.dim(1)?;
        let mut main_h = nn::contiguous(ctx, &hidden.narrow(1, 0, split_idx)?)?;
        let main_r = nn::contiguous(ctx, &residual.narrow(1, 0, split_idx)?)?;
        nn::gate_residual_in_place(ctx, &mut main_h, &main_r, Some(gate_main))?;

        let mut zero_h = nn::contiguous(ctx, &hidden.narrow(1, split_idx, seq - split_idx)?)?;
        let zero_r = nn::contiguous(ctx, &residual.narrow(1, split_idx, seq - split_idx)?)?;
        nn::gate_residual_in_place(ctx, &mut zero_h, &zero_r, Some(gate_zero))?;

        let merged = nn::cat(ctx, &[&main_h, &zero_h], 1)?;
        nn::copy_into(ctx, &merged, hidden)
    }

    /// Execute one Krea 2 DiT block in-place on `hidden` (`[B, S_total, D]`), wrapped in a lexical
    /// scratch scope so `StepGraph` cursor alignment (`cursor_end == cursor_start`) always holds.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_in_place(
        &self,
        ctx: &StepCtx,
        hidden: &mut Tensor,
        temb_mod: &Tensor,
        rope: &RopeTable,
        row_bias: Option<&Tensor>,
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
    ) -> Result<()> {
        self.forward_in_place_ex(
            ctx,
            hidden,
            temb_mod,
            None,
            rope,
            row_bias,
            &[],
            layer_idx,
            step_idx,
            total_steps,
        )
    }

    /// Extended Krea 2 DiT block execution supporting segmented 1D [`Krea2RowBiasSegment`] attention
    /// bias (`ref_boost` / isolated `after` tokens) and optional split `t = 0.0` adaLN modulation
    /// for ai-toolkit `after` tokens starting at `split_idx`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_in_place_ex(
        &self,
        ctx: &StepCtx,
        hidden: &mut Tensor,
        temb_mod: &Tensor,
        split_zero_mod: Option<(usize, &Tensor)>,
        rope: &RopeTable,
        row_bias: Option<&Tensor>,
        bias_segments: &[Krea2RowBiasSegment],
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
    ) -> Result<()> {
        let batch = hidden.dim(0)?;
        let seq = hidden.dim(1)?;
        ctx.scope(|s| {
            let [prescale, preshift, pregate, postscale, postshift, postgate] =
                self.unpack_modulation(s, temb_mod, batch)?;

            if let Some((split_idx, temb_mod_zero)) = split_zero_mod
                && split_idx > 0
                && split_idx < seq
            {
                let [
                    z_prescale,
                    z_preshift,
                    z_pregate,
                    z_postscale,
                    z_postshift,
                    z_postgate,
                ] = self.unpack_modulation(s, temb_mod_zero, batch)?;

                let h1 = Self::apply_split_adaln(
                    s,
                    &self.norm1,
                    hidden,
                    split_idx,
                    &preshift,
                    &prescale,
                    &z_preshift,
                    &z_prescale,
                )?;
                let attn_out = self.attn.forward_with_segments(
                    s,
                    &h1,
                    Some(rope),
                    row_bias,
                    bias_segments,
                    layer_idx,
                    step_idx,
                    total_steps,
                )?;
                Self::apply_split_gate_residual_in_place(
                    s,
                    hidden,
                    &attn_out,
                    split_idx,
                    &pregate,
                    &z_pregate,
                )?;

                let h2 = Self::apply_split_adaln(
                    s,
                    &self.norm2,
                    hidden,
                    split_idx,
                    &postshift,
                    &postscale,
                    &z_postshift,
                    &z_postscale,
                )?;
                let ff_out = self.ff.forward(s, &h2)?;
                Self::apply_split_gate_residual_in_place(
                    s,
                    hidden,
                    &ff_out,
                    split_idx,
                    &postgate,
                    &z_postgate,
                )
            } else {
                // Attention sub-block: `h += pregate * attn((1 + prescale) * norm1(h) + preshift)`
                let h1 = self.norm1.forward_adaln(s, hidden, &preshift, &prescale)?;
                let attn_out = self.attn.forward_with_segments(
                    s,
                    &h1,
                    Some(rope),
                    row_bias,
                    bias_segments,
                    layer_idx,
                    step_idx,
                    total_steps,
                )?;
                nn::gate_residual_in_place(s, hidden, &attn_out, Some(&pregate))?;

                // SwiGLU FFN sub-block: `h += postgate * ff((1 + postscale) * norm2(h) + postshift)`
                let h2 = self.norm2.forward_adaln(s, hidden, &postshift, &postscale)?;
                let ff_out = self.ff.forward(s, &h2)?;
                nn::gate_residual_in_place(s, hidden, &ff_out, Some(&postgate))
            }
        })
    }
}

/// Upload a 1D F32 slice into the deterministic scratch arena (`StorageRef::Scratch`) so CUDA
/// `StepGraph` replay always binds the exact same scratch-arena VA across steps (never a transient
/// `StorageRef::Persistent` device buffer that would be freed at step end).
fn upload_f32_to_scratch(ctx: &StepCtx, vals: &[f32]) -> Result<Tensor> {
    let mut buf = ctx.alloc([vals.len()], DType::F32)?;
    let host = Tensor::from_host_f32(vals, [vals.len()])?;
    nn::copy_into(ctx, &host, &mut buf)?;
    Ok(buf)
}

/// Build memory-efficient segmented 1D `[total_seq]` attention logit biases matching
/// `krea_2/model.py::RowBias`:
/// - Target query rows receive `+ln(boost)` over each boosted reference's keys (`ref_boost = 2.0`
///   for Identity Edit person references).
/// - Isolated `after` query rows receive `-inf` over `[0 .. target_end]` so they attend only among
///   themselves (ai-toolkit `kv_cache`).
/// - Adjacent unbiased query ranges are merged into a single `None` segment; returns empty when no
///   boost or isolation is active.
/// - Every `bias_1d` tensor is allocated in `StorageRef::Scratch` (never `StorageRef::Persistent`)
///   for CUDA `StepGraph` VA stability across steps.
pub(crate) fn build_branch_bias_segments(
    ctx: &StepCtx,
    text_seq_len: usize,
    img_seq_len: usize,
    specs: &[Krea2RefSpec],
    isolate_after_refs: bool,
) -> Result<Vec<Krea2RowBiasSegment>> {
    let mut at = text_seq_len;
    let mut boosts: Vec<(usize, usize, f32)> = Vec::with_capacity(specs.len());
    for spec in specs.iter().filter(|s| s.before_target) {
        let n = spec.tokens()?;
        boosts.push((at, at + n, spec.boost));
        at += n;
    }
    let target_start = at;
    let target_end = target_start + img_seq_len;
    at = target_end;
    let mut has_after = false;
    for spec in specs.iter().filter(|s| !s.before_target) {
        has_after = true;
        let n = spec.tokens()?;
        boosts.push((at, at + n, spec.boost));
        at += n;
    }
    let total_seq = at;

    let isolated = isolate_after_refs && has_after;
    let has_boost = boosts.iter().any(|&(_, _, b)| (b - 1.0).abs() > 1e-6);
    if !isolated && !has_boost {
        return Ok(Vec::new());
    }

    let boosted = if has_boost {
        let mut vals = vec![0.0f32; total_seq];
        for (start, end, boost) in &boosts {
            if (boost - 1.0).abs() > 1e-6 {
                let log_b = boost.max(1e-4).ln();
                for v in &mut vals[*start..*end] {
                    *v = log_b;
                }
            }
        }
        Some(upload_f32_to_scratch(ctx, &vals)?)
    } else {
        None
    };

    let blind = if isolated {
        let mut vals = vec![0.0f32; total_seq];
        for v in &mut vals[..target_end] {
            *v = f32::NEG_INFINITY;
        }
        Some(upload_f32_to_scratch(ctx, &vals)?)
    } else {
        None
    };

    let raw = [
        (0usize, target_start, None),
        (target_start, target_end, boosted),
        (target_end, total_seq, blind),
    ];
    let mut merged: Vec<Krea2RowBiasSegment> = Vec::with_capacity(3);
    for (q_start, q_end, bias_1d) in raw {
        if q_end <= q_start {
            continue;
        }
        if bias_1d.is_none()
            && let Some(prev) = merged.last_mut()
            && prev.bias_1d.is_none()
        {
            prev.q_end = q_end;
            continue;
        }
        merged.push(Krea2RowBiasSegment {
            q_start,
            q_end,
            bias_1d,
        });
    }
    Ok(merged)
}

/// Complete 430-tensor `Krea2Transformer2DModel` (`1` pinned shared group + `28` streamed blocks
/// + optional `img_in.modules_to_save` control override).
pub struct Krea2Transformer2DModel {
    pub config: Krea2Config,
    pub pinned: PinnedModule<Krea2Pinned>,
    pub blocks: StreamedBlocks<Krea2TransformerBlock>,
    pub img_in_override: Option<PinnedModule<Krea2ImgInOverride>>,
    /// Dominant weight quantization lane observed at load time (used for attention policy).
    pub dominant_lane: strassen::QuantLane,
}

impl Krea2Transformer2DModel {
    /// Load (or dry-run manifest) all 430 canonical Krea 2 transformer tensors via [`WeightLoader`].
    pub fn load(config: &Krea2Config, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let d = config.dim;
        let eps = config.eps;

        let pinned = loader.pinned_group("pinned_shared", |g| {
            Ok(Krea2Pinned {
                img_in: g.linear_bias_no_quant("img_in", config.in_channels, d)?,
                time_embed: Krea2TimestepEmbedding::load(
                    &g.pp("time_embed"),
                    config.timestep_embed_dim,
                    d,
                )?,
                time_mod_proj: g.linear_bias_no_quant("time_mod_proj", d, 6 * d)?,
                text_fusion: Krea2TextFusion::load(&g.pp("text_fusion"), config)?,
                txt_in: Krea2TextProjection::load(&g.pp("txt_in"), config.text_dim, d, eps)?,
                final_layer: Krea2FinalLayer::load(
                    &g.pp("final_layer"),
                    d,
                    config.out_channels,
                    eps,
                )?,
            })
        })?;

        let blocks = loader.streamed_blocks(
            config.num_layers,
            |i| format!("transformer_blocks.{i}"),
            |i, g| Krea2TransformerBlock::load(&g.pp(format!("transformer_blocks.{i}")), config),
        )?;

        Ok(Self {
            config: config.clone(),
            pinned,
            blocks,
            img_in_override: None,
            dominant_lane: loader.dominant_lane(),
        })
    }

    /// Suspend VMM streaming plans before yielding at a `StepYieldGate` boundary.
    pub fn suspend_vmm_plans(&mut self) {
        self.blocks.deactivate_plan();
    }

    /// Resume VMM streaming plans after returning from a `StepYieldGate` pause.
    pub fn resume_vmm_plans(
        &mut self,
        loras: &std::sync::Arc<strassen::adapter::LoraSet>,
        allow_plan_activate: bool,
    ) -> Result<()> {
        self.blocks.resume_plan(loras, allow_plan_activate)
    }

    /// Attach a widened `img_in.modules_to_save` control override (e.g. `depth` `[6144, 128]`).
    pub fn with_img_in_override(
        mut self,
        override_mod: PinnedModule<Krea2ImgInOverride>,
    ) -> Result<Self> {
        self.set_img_in_override(Some(override_mod))?;
        Ok(self)
    }

    /// Replace or clear the active `img_in.modules_to_save` control override.
    pub fn set_img_in_override(
        &mut self,
        override_mod: Option<PinnedModule<Krea2ImgInOverride>>,
    ) -> Result<()> {
        if let Some(ref ov) = override_mod
            && ov.linear.out_features != self.config.dim
        {
            return Err(Error::Config(format!(
                "img_in.modules_to_save out_features ({}) != model dim ({})",
                ov.linear.out_features, self.config.dim
            )));
        }
        self.img_in_override = override_mod;
        Ok(())
    }

    /// Run step-invariant `text_fusion` followed by `txt_in` on tapped Qwen3-VL-4B states
    /// `[B, S_txt, text_num_layers, text_dim] -> [B, S_txt, dim]`.
    pub fn fuse_text(
        &self,
        ctx: &StepCtx,
        encoder_hidden_states: &Tensor,
        text_row_bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.pinned.with_pinned(ctx, |p| {
            let (b, seq_len) = (encoder_hidden_states.dim(0)?, encoder_hidden_states.dim(1)?);
            ctx.scoped_out([b, seq_len, self.config.dim], encoder_hidden_states.dtype(), |s, out| {
                let fused = p.text_fusion.forward(s, encoder_hidden_states, text_row_bias)?;
                let projected = p.txt_in.forward(s, &fused)?;
                nn::copy_into(s, &projected, out)
            })
        })
    }

    /// Compute the full `StepGraph` geometry hash covering scratch arena identity, batch,
    /// positive/negative sequence lengths, channel mode, built-in adapter mode,
    /// `img_in.modules_to_save`, `row_bias` / `neg_row_bias` shapes, and active `LoraSet`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_geometry_hash(
        &self,
        ctx: &StepCtx,
        batch: usize,
        text_seq_len: usize,
        neg_text_seq_len: usize,
        img_seq_len: usize,
        ref_seq_len: usize,
        eff_in_channels: usize,
        cond: &Krea2ForwardConditioning<'_>,
        effective_neg_row_bias: Option<&Tensor>,
    ) -> u64 {
        let ov_channels = self
            .img_in_override
            .as_ref()
            .map_or(0, |ov| ov.control_in_channels);
        let ov_adapter = self
            .img_in_override
            .as_ref()
            .map_or(0, |ov| ov.adapter.mode_id());
        let attn_fp = {
            const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
            const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
            let repr = format!("{:?}", ctx.attn_policy());
            let mut h = FNV_OFFSET;
            for &b in repr.as_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(FNV_PRIME);
            }
            h
        };
        let lora_fp = ctx.loras().fingerprint();
        let arena_id = ctx.scratch().arena_id();
        let resolved_specs = cond.resolved_ref_specs();
        let mut dims = Vec::with_capacity(40 + resolved_specs.len() * 7);
        dims.extend_from_slice(&[
            (arena_id & 0xffff_ffff) as usize,
            (arena_id >> 32) as usize,
            batch,
            text_seq_len,
            neg_text_seq_len,
            img_seq_len,
            ref_seq_len,
            self.config.dim,
            eff_in_channels,
            cond.mode.mode_id(),
            usize::from(cond.channel_control.is_some()),
            usize::from(cond.isolate_after_refs),
            usize::from(cond.after_refs_zero_timestep),
            ov_channels,
            ov_adapter,
            ctx.loras().len(),
            (lora_fp & 0xffff_ffff) as usize,
            (lora_fp >> 32) as usize,
            (attn_fp & 0xffff_ffff) as usize,
            (attn_fp >> 32) as usize,
            resolved_specs.len(),
        ]);
        for spec in &resolved_specs {
            let (gh, gw, fb, orb, ocb, before, bb) = spec.cache_key();
            dims.extend_from_slice(&[
                gh,
                gw,
                fb as usize,
                orb as usize,
                ocb as usize,
                usize::from(before),
                bb as usize,
            ]);
        }
        match cond.row_bias {
            Some(rb) => {
                let fp = rb.storage_va_fingerprint();
                dims.push(1);
                dims.push((fp & 0xffff_ffff) as usize);
                dims.push((fp >> 32) as usize);
                dims.push(rb.ndim());
                dims.extend_from_slice(rb.shape());
            }
            None => dims.push(0),
        }
        match effective_neg_row_bias {
            Some(nrb) => {
                let fp = nrb.storage_va_fingerprint();
                dims.push(1);
                dims.push((fp & 0xffff_ffff) as usize);
                dims.push((fp >> 32) as usize);
                dims.push(nrb.ndim());
                dims.extend_from_slice(nrb.shape());
            }
            None => dims.push(0),
        }
        geometry_hash(&dims)
    }

    /// Execute one DiT forward pass using pre-fused text embeddings `[B, S_txt, dim]` and a
    /// precomputed 3D [`RopeTable`]. Returns predicted velocity `[B, S_img, out_channels]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_fused_text(
        &mut self,
        ctx: &mut StepCtx,
        latents: &Tensor,
        fused_text: &Tensor,
        timesteps: &[f32],
        rope: &RopeTable,
        cond: &Krea2ForwardConditioning<'_>,
        graph: Option<&mut StepGraph>,
    ) -> Result<Tensor> {
        latents.validate_live()?;
        if latents.ndim() != 3 {
            return Err(Error::Config(format!(
                "Krea2Transformer2DModel expects 3D latents, got {:?}",
                latents.shape()
            )));
        }
        let mut out = ctx.alloc(
            [latents.dim(0)?, latents.dim(1)?, self.config.out_channels],
            latents.dtype(),
        )?;
        self.forward_with_fused_text_into(
            ctx, latents, fused_text, timesteps, rope, cond, graph, &mut out,
        )?;
        Ok(out)
    }

    /// Execute one single-branch DiT forward pass directly into caller-provided `out`
    /// (`[B, S_img, out_channels]`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_fused_text_into(
        &mut self,
        ctx: &mut StepCtx,
        latents: &Tensor,
        fused_text: &Tensor,
        timesteps: &[f32],
        rope: &RopeTable,
        cond: &Krea2ForwardConditioning<'_>,
        graph: Option<&mut StepGraph>,
        out: &mut Tensor,
    ) -> Result<()> {
        self.forward_cfg_with_fused_text_into(
            ctx,
            latents,
            fused_text,
            None,
            timesteps,
            rope,
            None,
            cond,
            graph,
            out,
            None,
        )
    }

    /// Execute positive (and optional negative CFG) branches through every streamed DiT block
    /// inside a **single** `blocks.for_each_with_geometry` pass and a **single** [`StepGraph`].
    ///
    /// Running both CFG branches per block inside one `StepGraph` pass avoids CUDA Graph slot
    /// collisions on `Engine::graph_slot_for(block_id, phase_id, seg_idx)` and streams each
    /// transformer block once per step instead of twice under CFG.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_cfg_with_fused_text_into(
        &mut self,
        ctx: &mut StepCtx,
        latents: &Tensor,
        fused_pos: &Tensor,
        fused_neg: Option<&Tensor>,
        timesteps: &[f32],
        rope_pos: &RopeTable,
        rope_neg: Option<&RopeTable>,
        cond: &Krea2ForwardConditioning<'_>,
        graph: Option<&mut StepGraph>,
        v_cond_out: &mut Tensor,
        v_uncond_out: Option<&mut Tensor>,
    ) -> Result<()> {
        latents.validate_live()?;
        fused_pos.validate_live()?;
        v_cond_out.validate_live()?;
        if latents.ndim() != 3 || fused_pos.ndim() != 3 {
            return Err(Error::Config(format!(
                "Krea2Transformer2DModel expects 3D latents and fused_text, got latents={:?}, fused_text={:?}",
                latents.shape(),
                fused_pos.shape()
            )));
        }
        let (b, img_seq_len, lat_c) = (latents.dim(0)?, latents.dim(1)?, latents.dim(2)?);
        let (tb, text_seq_len, td) = (fused_pos.dim(0)?, fused_pos.dim(1)?, fused_pos.dim(2)?);
        if b == 0 || img_seq_len == 0 || text_seq_len == 0 {
            return Err(Error::Config(format!(
                "Krea2Transformer2DModel requires positive batch ({b}), img_seq_len ({img_seq_len}), and text_seq_len ({text_seq_len})"
            )));
        }
        if tb != b || td != self.config.dim {
            return Err(Error::Config(format!(
                "Krea2Transformer2DModel fused_text shape {:?} incompatible with batch={b}, dim={}",
                fused_pos.shape(),
                self.config.dim
            )));
        }
        if timesteps.len() != b {
            return Err(Error::Config(format!(
                "Krea2Transformer2DModel timesteps len {} != batch {b}",
                timesteps.len()
            )));
        }
        if latents.dtype() != fused_pos.dtype() {
            return Err(Error::Config(format!(
                "Krea2Transformer2DModel dtype mismatch: latents={}, fused_text={}",
                latents.dtype(),
                fused_pos.dtype()
            )));
        }
        let expected_out = [b, img_seq_len, self.config.out_channels];
        if v_cond_out.shape() != expected_out || v_cond_out.dtype() != latents.dtype() {
            return Err(Error::Config(format!(
                "Krea2Transformer2DModel out buffer {:?} ({}) != expected {expected_out:?} ({})",
                v_cond_out.shape(),
                v_cond_out.dtype(),
                latents.dtype()
            )));
        }

        let (neg_text_seq_len, effective_neg_rope, effective_neg_row_bias) = match fused_neg {
            Some(neg) => {
                neg.validate_live()?;
                if neg.ndim() != 3 {
                    return Err(Error::Config(format!(
                        "Krea2Transformer2DModel expects 3D fused_neg, got {:?}",
                        neg.shape()
                    )));
                }
                let (nb, nseq, nd) = (neg.dim(0)?, neg.dim(1)?, neg.dim(2)?);
                if nb != b || nseq == 0 || nd != self.config.dim || neg.dtype() != latents.dtype() {
                    return Err(Error::Config(format!(
                        "Krea2Transformer2DModel fused_neg shape {:?} ({}) incompatible with [B={b}, >0, D={}] ({})",
                        neg.shape(),
                        neg.dtype(),
                        self.config.dim,
                        latents.dtype()
                    )));
                }
                let Some(ref u_out) = v_uncond_out else {
                    return Err(Error::Config(
                        "Krea2Transformer2DModel CFG negative branch requires v_uncond_out buffer"
                            .into(),
                    ));
                };
                u_out.validate_live()?;
                if u_out.shape() != expected_out || u_out.dtype() != latents.dtype() {
                    return Err(Error::Config(format!(
                        "Krea2Transformer2DModel v_uncond_out {:?} ({}) != expected {expected_out:?} ({})",
                        u_out.shape(),
                        u_out.dtype(),
                        latents.dtype()
                    )));
                }
                let eff_neg_bias = match (cond.neg_row_bias, cond.row_bias) {
                    (Some(nbias), _) => {
                        nbias.validate_live()?;
                        Some(nbias)
                    }
                    (None, Some(pbias)) if nseq == text_seq_len => Some(pbias),
                    (None, Some(_)) => {
                        return Err(Error::Config(format!(
                            "Krea2 CFG with row_bias and mismatched text lengths (pos={text_seq_len}, neg={nseq}) requires explicit cond.neg_row_bias"
                        )));
                    }
                    (None, None) => None,
                };
                (nseq, Some(rope_neg.unwrap_or(rope_pos)), eff_neg_bias)
            }
            None => (0, None, None),
        };

        // Resolve image input projection (`img_in` vs widened `img_in.modules_to_save`).
        let (use_override, eff_in_channels) = match cond.channel_control {
            Some(ctrl) => {
                ctrl.validate_live()?;
                if ctrl.ndim() != 3
                    || ctrl.dim(0)? != b
                    || ctrl.dim(1)? != img_seq_len
                    || ctrl.dtype() != latents.dtype()
                {
                    return Err(Error::Config(format!(
                        "Krea2 channel_control shape {:?} ({}) incompatible with latents {:?} ({})",
                        ctrl.shape(),
                        ctrl.dtype(),
                        latents.shape(),
                        latents.dtype()
                    )));
                }
                if lat_c != self.config.in_channels {
                    return Err(Error::Config(format!(
                        "Krea2 latents channels {lat_c} != config.in_channels {}",
                        self.config.in_channels
                    )));
                }
                let ctrl_c = ctrl.dim(2)?;
                let total_c = lat_c
                    .checked_add(ctrl_c)
                    .ok_or_else(|| Error::Config("channel_control channel sum overflow".into()))?;
                let ov = self.img_in_override.as_ref().ok_or_else(|| {
                    Error::Config(format!(
                        "channel_control ({ctrl_c} ch) requires an attached img_in.modules_to_save override ([{}, {total_c}])",
                        self.config.dim
                    ))
                })?;
                if ov.control_in_channels != total_c {
                    return Err(Error::Config(format!(
                        "img_in.modules_to_save expects {} input channels, got latents ({lat_c}) + control ({ctrl_c}) = {total_c}",
                        ov.control_in_channels
                    )));
                }
                (true, total_c)
            }
            None => {
                if lat_c == self.config.in_channels {
                    (false, lat_c)
                } else if let Some(ref ov) = self.img_in_override
                    && lat_c == ov.control_in_channels
                {
                    (true, lat_c)
                } else {
                    return Err(Error::Config(format!(
                        "Krea2 latents channels {lat_c} != config.in_channels {} (and does not match any attached img_in.modules_to_save override)",
                        self.config.in_channels
                    )));
                }
            }
        };

        // Validate optional sequence-concatenated reference latents and matching `ref_specs` /
        // `ref_grid_shapes`. All `before_target` references MUST precede `after_target` references
        // so `ref_latents` splits cleanly into `[0..before_seq_len]` and `[before_seq_len..rlen]`.
        let specs = cond.resolved_ref_specs();
        let (ref_seq_len, before_seq_len, after_seq_len) = if let Some(ref_lat) = cond.ref_latents {
            ref_lat.validate_live()?;
            if ref_lat.ndim() != 3
                || ref_lat.dim(0)? != b
                || ref_lat.dim(2)? != self.config.in_channels
                || ref_lat.dtype() != latents.dtype()
            {
                return Err(Error::Config(format!(
                    "Krea2 ref_latents shape {:?} ({}) incompatible with [B={b}, *, C={}] ({})",
                    ref_lat.shape(),
                    ref_lat.dtype(),
                    self.config.in_channels,
                    latents.dtype()
                )));
            }
            let rlen = ref_lat.dim(1)?;
            if rlen == 0 {
                return Err(Error::Config(
                    "Krea2 ref_latents sequence length must be > 0 when ref_latents is Some".into(),
                ));
            }
            if specs.is_empty() {
                return Err(Error::Config(
                    "Krea2 ref_latents requires non-empty cond.ref_specs or cond.ref_grid_shapes summing to ref_seq_len".into(),
                ));
            }
            let mut seen_after = false;
            let mut before_total = 0usize;
            let mut after_total = 0usize;
            for (idx, spec) in specs.iter().enumerate() {
                if !spec.frame.is_finite()
                    || !spec.origin_row.is_finite()
                    || !spec.origin_col.is_finite()
                    || !spec.boost.is_finite()
                    || spec.boost <= 0.0
                {
                    return Err(Error::Config(format!(
                        "Krea2 ref_specs[{idx}] has non-finite coordinate or non-positive boost: {spec:?}"
                    )));
                }
                let n = spec.tokens()?;
                if spec.before_target {
                    if seen_after {
                        return Err(Error::Config(
                            "Krea2 ref_specs must place all before_target specs before after_target specs"
                                .into(),
                        ));
                    }
                    before_total = before_total.checked_add(n).ok_or_else(|| {
                        Error::Config("Krea2 before ref_specs sum overflow".into())
                    })?;
                } else {
                    seen_after = true;
                    after_total = after_total.checked_add(n).ok_or_else(|| {
                        Error::Config("Krea2 after ref_specs sum overflow".into())
                    })?;
                }
            }
            let grid_total = before_total
                .checked_add(after_total)
                .ok_or_else(|| Error::Config("Krea2 ref_specs sum overflow".into()))?;
            if grid_total != rlen {
                return Err(Error::Config(format!(
                    "Krea2 ref_specs total tokens ({grid_total}) != ref_latents seq_len ({rlen})"
                )));
            }
            (rlen, before_total, after_total)
        } else {
            if !specs.is_empty() {
                return Err(Error::Config(
                    "Krea2 cond.ref_specs/ref_grid_shapes must be empty when cond.ref_latents is None"
                        .into(),
                ));
            }
            (0, 0, 0)
        };

        let total_pos_seq = text_seq_len + img_seq_len + ref_seq_len;
        if rope_pos.seq_len() < total_pos_seq {
            return Err(Error::Config(format!(
                "Krea2 RopeTable seq_len {} < combined sequence length {total_pos_seq} (text={text_seq_len}, img={img_seq_len}, ref={ref_seq_len})",
                rope_pos.seq_len()
            )));
        }
        if let Some(r_neg) = effective_neg_rope {
            let total_neg_seq = neg_text_seq_len + img_seq_len + ref_seq_len;
            if r_neg.seq_len() < total_neg_seq {
                return Err(Error::Config(format!(
                    "Krea2 negative RopeTable seq_len {} < combined sequence length {total_neg_seq} (neg_text={neg_text_seq_len}, img={img_seq_len}, ref={ref_seq_len})",
                    r_neg.seq_len()
                )));
            }
        }

        let base_geom_hash = self.compute_geometry_hash(
            ctx,
            b,
            text_seq_len,
            neg_text_seq_len,
            img_seq_len,
            ref_seq_len,
            eff_in_channels,
            cond,
            effective_neg_row_bias,
        );
        // Mix persistent RoPE table VAs into the StepGraph geometry hash so a warm StepGraph can
        // never replay freed RoPE pointers across invocations.
        let rp_cos = rope_pos.cos().storage_va_fingerprint();
        let rp_sin = rope_pos.sin().storage_va_fingerprint();
        let (rn_cos, rn_sin) = effective_neg_rope.map_or((0u64, 0u64), |r| {
            (
                r.cos().storage_va_fingerprint(),
                r.sin().storage_va_fingerprint(),
            )
        });
        let geom_hash = geometry_hash(&[
            (base_geom_hash & 0xffff_ffff) as usize,
            (base_geom_hash >> 32) as usize,
            (rp_cos & 0xffff_ffff) as usize,
            (rp_cos >> 32) as usize,
            (rp_sin & 0xffff_ffff) as usize,
            (rp_sin >> 32) as usize,
            (rn_cos & 0xffff_ffff) as usize,
            (rn_cos >> 32) as usize,
            (rn_sin & 0xffff_ffff) as usize,
            (rn_sin >> 32) as usize,
        ]);
        let dtype = latents.dtype();

        ctx.scope_mut(|s| {
            // 1. Timestep embedding & shared 6-param modulation vector (shared across CFG branches).
            let need_zero_mod = after_seq_len > 0 && cond.after_refs_zero_timestep;
            let (temb, temb_mod, temb_mod_zero) = self.pinned.with_pinned(s, |p| {
                let temb = p.time_embed.forward(s, timesteps, dtype)?;
                let temb_act = nn::gelu_tanh(s, &temb)?;
                let temb_mod = p.time_mod_proj.forward(s, &temb_act)?;
                let temb_mod_zero = if need_zero_mod {
                    let zero_ts = vec![0.0f32; b];
                    let t0 = p.time_embed.forward(s, &zero_ts, dtype)?;
                    let t0_act = nn::gelu_tanh(s, &t0)?;
                    Some(p.time_mod_proj.forward(s, &t0_act)?)
                } else {
                    None
                };
                Ok((temb, temb_mod, temb_mod_zero))
            })?;

            // 2. Project image latents once (shared across CFG branches).
            let img_proj = if use_override {
                let ov = self
                    .img_in_override
                    .as_ref()
                    .expect("validated img_in_override");
                match cond.channel_control {
                    Some(ctrl) => {
                        let concat = nn::cat(s, &[latents, ctrl], -1)?;
                        ov.with_pinned(s, |m| m.linear.forward(s, &concat))?
                    }
                    None => ov.with_pinned(s, |m| m.linear.forward(s, latents))?,
                }
            } else {
                self.pinned.with_pinned(s, |p| p.img_in.forward(s, latents))?
            };

            let (before_proj, after_proj) = if let Some(ref_lat) = cond.ref_latents {
                let ref_proj = self
                    .pinned
                    .with_pinned(s, |p| p.img_in.forward(s, ref_lat))?;
                match (before_seq_len > 0, after_seq_len > 0) {
                    (true, false) => (Some(ref_proj), None),
                    (false, true) => (None, Some(ref_proj)),
                    (true, true) => (
                        Some(nn::contiguous(s, &ref_proj.narrow(1, 0, before_seq_len)?)?),
                        Some(nn::contiguous(
                            s,
                            &ref_proj.narrow(1, before_seq_len, after_seq_len)?,
                        )?),
                    ),
                    (false, false) => (None, None),
                }
            } else {
                (None, None)
            };

            // 3. Build single-stream `[text, before_refs?, target, after_refs?]` sequence(s).
            let mut pos_parts: Vec<&Tensor> = Vec::with_capacity(4);
            pos_parts.push(fused_pos);
            if let Some(ref bp) = before_proj {
                pos_parts.push(bp);
            }
            pos_parts.push(&img_proj);
            if let Some(ref ap) = after_proj {
                pos_parts.push(ap);
            }
            let mut hidden_pos = nn::cat(s, &pos_parts, 1)?;

            let mut hidden_neg = match fused_neg {
                Some(f_neg) => {
                    let mut neg_parts: Vec<&Tensor> = Vec::with_capacity(4);
                    neg_parts.push(f_neg);
                    if let Some(ref bp) = before_proj {
                        neg_parts.push(bp);
                    }
                    neg_parts.push(&img_proj);
                    if let Some(ref ap) = after_proj {
                        neg_parts.push(ap);
                    }
                    Some(nn::cat(s, &neg_parts, 1)?)
                }
                None => None,
            };

            // Build segmented 1D row biases (`ref_boost` / isolated `after` tokens) when no
            // caller-supplied explicit `row_bias` overrides them.
            let pos_bias_segments = if cond.row_bias.is_none() {
                build_branch_bias_segments(
                    s,
                    text_seq_len,
                    img_seq_len,
                    &specs,
                    cond.isolate_after_refs,
                )?
            } else {
                Vec::new()
            };
            let neg_bias_segments = if fused_neg.is_some() && effective_neg_row_bias.is_none() {
                build_branch_bias_segments(
                    s,
                    neg_text_seq_len,
                    img_seq_len,
                    &specs,
                    cond.isolate_after_refs,
                )?
            } else {
                Vec::new()
            };

            let pos_target_start = text_seq_len + before_seq_len;
            let neg_target_start = neg_text_seq_len + before_seq_len;
            let pos_split_zero = temb_mod_zero
                .as_ref()
                .map(|z| (pos_target_start + img_seq_len, z));
            let neg_split_zero = temb_mod_zero
                .as_ref()
                .map(|z| (neg_target_start + img_seq_len, z));

            // 4. Stream through all 28 GQA gated DiT blocks ONCE per step (both CFG branches in turn).
            let step_idx = cond.step_idx;
            let total_steps = cond.total_steps.max(1);
            let pos_row_bias = cond.row_bias;
            self.blocks
                .for_each_with_geometry(s, geom_hash, graph, |c, idx, blk| {
                    blk.forward_in_place_ex(
                        c,
                        &mut hidden_pos,
                        &temb_mod,
                        pos_split_zero,
                        rope_pos,
                        pos_row_bias,
                        &pos_bias_segments,
                        idx,
                        step_idx,
                        total_steps,
                    )?;
                    if let (Some(hn), Some(r_neg)) = (hidden_neg.as_mut(), effective_neg_rope) {
                        blk.forward_in_place_ex(
                            c,
                            hn,
                            &temb_mod,
                            neg_split_zero,
                            r_neg,
                            effective_neg_row_bias,
                            &neg_bias_segments,
                            idx,
                            step_idx,
                            total_steps,
                        )?;
                    }
                    Ok(())
                })?;

            // 5. Slice target image tokens (`[text, before_refs, TARGET, after_refs]`) and run
            //    `final_layer` for positive (and optional negative) branch.
            let img_hidden_pos =
                nn::contiguous(s, &hidden_pos.narrow(1, pos_target_start, img_seq_len)?)?;
            let vel_pos = self
                .pinned
                .with_pinned(s, |p| p.final_layer.forward(s, &img_hidden_pos, &temb))?;
            nn::copy_into(s, &vel_pos, v_cond_out)?;

            if let (Some(hn), Some(u_out)) = (hidden_neg.as_ref(), v_uncond_out) {
                let img_hidden_neg =
                    nn::contiguous(s, &hn.narrow(1, neg_target_start, img_seq_len)?)?;
                let vel_neg = self
                    .pinned
                    .with_pinned(s, |p| p.final_layer.forward(s, &img_hidden_neg, &temb))?;
                nn::copy_into(s, &vel_neg, u_out)?;
            }
            Ok(())
        })
    }

    /// End-to-end transformer forward pass from raw tapped Qwen3-VL-4B hidden states
    /// `[B, S_txt, text_num_layers, text_dim]` and packed image latents `[B, grid_h * grid_w, C]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        ctx: &mut StepCtx,
        latents: &Tensor,
        encoder_hidden_states: &Tensor,
        timesteps: &[f32],
        grid_h: usize,
        grid_w: usize,
        cond: &Krea2ForwardConditioning<'_>,
        graph: Option<&mut StepGraph>,
    ) -> Result<Tensor> {
        let img_seq_len = latents.dim(1)?;
        let expected_img = grid_h
            .checked_mul(grid_w)
            .ok_or_else(|| Error::Config("grid_h * grid_w overflow".into()))?;
        if img_seq_len != expected_img {
            return Err(Error::Config(format!(
                "Krea2Transformer2DModel latents seq_len {img_seq_len} != grid_h ({grid_h}) * grid_w ({grid_w}) = {expected_img}"
            )));
        }
        let text_seq_len = encoder_hidden_states.dim(1)?;
        let b = latents.dim(0)?;
        let out_c = self.config.out_channels;
        let dtype = latents.dtype();
        let mut out = ctx.alloc([b, img_seq_len, out_c], dtype)?;
        let specs = cond.resolved_ref_specs();
        ctx.scope_mut(|s| {
            let fused = self.fuse_text(s, encoder_hidden_states, cond.text_row_bias)?;
            let rope = build_krea2_rope_with_specs(
                s,
                &self.config,
                text_seq_len,
                grid_h,
                grid_w,
                &specs,
            )?;
            let vel =
                self.forward_with_fused_text(s, latents, &fused, timesteps, &rope, cond, graph)?;
            nn::copy_into(s, &vel, &mut out)
        })?;
        Ok(out)
    }

    /// Execute one real values-free Krea 2 forward step on `Engine::dry_run` (`cr-415`).
    pub fn dry_run_step(
        cfg: &Krea2Config,
        ctx: &mut StepCtx,
        geom: &strassen::DenoiseGeometry,
        loader: &WeightLoader,
    ) -> Result<()> {
        let b = geom.batch.max(1) as usize;
        let stride = crate::config::KREA2_PIXEL_STRIDE.max(1);
        let grid_h = (geom.height.div_ceil(stride) as usize).max(1);
        let grid_w = (geom.width.div_ceil(stride) as usize).max(1);
        let img_tokens = grid_h * grid_w;
        let txt_tokens = (geom.text_tokens as usize).max(1);
        let mut dit = Self::load(cfg, loader)?;
        let latents = ctx.alloc_persistent([b, img_tokens, cfg.in_channels], DType::Bf16)?;
        let text = ctx.alloc_persistent(
            [b, txt_tokens, cfg.text_num_layers, cfg.text_dim],
            DType::Bf16,
        )?;
        let ref_tokens = geom.reference_tokens as usize;
        let (ref_lat, ref_grid) = if ref_tokens > 0 {
            let side = (ref_tokens as f64).sqrt().floor().max(1.0) as usize;
            let cols = ref_tokens.div_ceil(side);
            (
                Some(ctx.alloc_persistent([b, side * cols, cfg.in_channels], DType::Bf16)?),
                vec![(side, cols)],
            )
        } else {
            (None, Vec::new())
        };
        let cond = Krea2ForwardConditioning {
            ref_latents: ref_lat.as_ref(),
            ref_grid_shapes: ref_grid,
            ..Krea2ForwardConditioning::default()
        };
        let timesteps = vec![0.5_f32; b];
        let _ = dit.forward(ctx, &latents, &text, &timesteps, grid_h, grid_w, &cond, None)?;
        Ok(())
    }
}
