//! Krea 2 430-tensor `Krea2Transformer2DModel` (`TextFusion`, 28 GQA gated DiT blocks,
//! zero-centered RMSNorm, 6-param modulation in `(prescale, preshift, pregate, postscale,
//! postshift, postgate)` order, 3D interleaved RoPE `(32, 48, 48)` `theta = 1000.0`,
//! optional `RowBias`, `sigmoid_mul` output gate, SwiGLU FFN, `img_in.modules_to_save`
//! channel-concat control override, `LoraSet` + `StepGraph` integration) on `strassen::v1`.

use serde::{Deserialize, Serialize};
use strassen::v1::ctx::StepCtx;
use strassen::v1::graph::{StepGraph, geometry_hash};
use strassen::v1::nn::{
    self, AttnSpec, Attention, Linear, RMSNorm, RopeLayout, RopeTable,
};
use strassen::v1::tensor::{DType, Tensor};
use strassen::v1::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightTensor};
use strassen::{Error, Result};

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

/// Optional per-forward conditioning inputs for [`Krea2Transformer2DModel`].
#[derive(Debug, Default)]
pub struct Krea2ForwardConditioning<'a> {
    /// Active generation / control mode (included in `StepGraph` `geometry_hash`).
    pub mode: Krea2ControlMode,
    /// Optional channel-concat control latents `[B, S_img, ctrl_c]` (e.g. `depth` `64` ch ->
    /// `128` ch projected through `img_in.modules_to_save [6144, 128]`).
    pub channel_control: Option<&'a Tensor>,
    /// Optional sequence-concatenated reference image latents `[B, S_ref, in_channels]`
    /// (e.g. `edit`, `pose`, `lineart`, `inpaint` reference tokens with `t >= 1` 3D RoPE).
    pub ref_latents: Option<&'a Tensor>,
    /// Patch grid `(grid_h, grid_w)` for each concatenated reference image in `ref_latents`.
    pub ref_grid_shapes: Vec<(usize, usize)>,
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
    if embed_dim == 0 || !embed_dim.is_multiple_of(2) {
        return Err(Error::Config(format!(
            "sinusoidal_timestep_emb_f32 requires positive even embed_dim, got {embed_dim}"
        )));
    }
    let half = embed_dim / 2;
    let log_max = 10_000.0f64.ln();
    let freqs: Vec<f64> = (0..half)
        .map(|i| (-log_max * (i as f64) / (half as f64)).exp())
        .collect();
    let mut out = Vec::with_capacity(timesteps.len() * embed_dim);
    for &t in timesteps {
        if !t.is_finite() {
            return Err(Error::Config(format!(
                "Krea 2 timestep must be finite, got {t}"
            )));
        }
        let scaled = f64::from(t) * 1000.0;
        for &f in &freqs {
            out.push((scaled * f).cos() as f32);
        }
        for &f in &freqs {
            out.push((scaled * f).sin() as f32);
        }
    }
    Ok(out)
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
    if grid_h == 0 || grid_w == 0 {
        return Err(Error::Config(format!(
            "krea2_position_ids requires positive grid_h ({grid_h}) and grid_w ({grid_w})"
        )));
    }
    let img_tokens = grid_h
        .checked_mul(grid_w)
        .ok_or_else(|| Error::Config("krea2_position_ids grid_h * grid_w overflow".into()))?;
    let mut ref_tokens = 0usize;
    for &(rh, rw) in ref_grid_shapes {
        if rh == 0 || rw == 0 {
            return Err(Error::Config(format!(
                "krea2_position_ids reference grid ({rh}, {rw}) must be positive"
            )));
        }
        let n = rh
            .checked_mul(rw)
            .ok_or_else(|| Error::Config("krea2_position_ids reference grid overflow".into()))?;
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
    for y in 0..grid_h {
        for x in 0..grid_w {
            positions.push(vec![0.0, y as f32, x as f32]);
        }
    }
    for (ref_idx, &(rh, rw)) in ref_grid_shapes.iter().enumerate() {
        let t_coord = (ref_idx + 1) as f32;
        for y in 0..rh {
            for x in 0..rw {
                positions.push(vec![t_coord, y as f32, x as f32]);
            }
        }
    }
    Ok(positions)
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

/// Expand `[B, S, H_kv, D]` K/V heads to `[B, S, H, D]` via GPU-native `unsqueeze + cat + view`
/// (`repeat_interleave(H / H_kv, dim=2)`), used on CUDA where sidecar SDPA expects `H_kv == H`.
fn expand_gqa_kv(ctx: &StepCtx, x: &Tensor, num_heads: usize) -> Result<Tensor> {
    let (b, seq, kv_heads, head_dim) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    if kv_heads == num_heads {
        return Ok(x.clone());
    }
    let groups = num_heads / kv_heads;
    let x_u = x.unsqueeze(3)?;
    let refs: Vec<&Tensor> = vec![&x_u; groups];
    let repeated = nn::cat(ctx, &refs, 3)?;
    repeated.view([b, seq, num_heads, head_dim])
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
        let (b, seq, d) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        if d != self.dim {
            return Err(Error::Config(format!(
                "Krea2Attention input last dim {d} != configured dim {}",
                self.dim
            )));
        }
        ctx.scoped_out([b, seq, self.dim], x.dtype(), |s, out| {
            let q_lin = self.to_q.forward(s, x)?;
            let k_lin = self.to_k.forward(s, x)?;
            let v_lin = self.to_v.forward(s, x)?;
            let gate = self.to_gate.forward(s, x)?;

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

            let mut spec = AttnSpec::new()
                .with_layer(layer_idx)
                .with_step(step_idx)
                .with_total_steps(total_steps);
            if let Some(bias) = row_bias {
                spec = spec.with_row_bias(bias);
            }

            let attn_4d = if s.engine().is_cuda() && self.num_kv_heads != self.num_heads {
                let k_exp = expand_gqa_kv(s, &k, self.num_heads)?;
                let v_exp = expand_gqa_kv(s, &v_4d, self.num_heads)?;
                Attention::new(self.num_heads, self.head_dim)
                    .forward(s, &q, &k_exp, &v_exp, spec)?
            } else {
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
            let g = self.gate.forward(s, x)?;
            let u = self.up.forward(s, x)?;
            let act = nn::swiglu_split(s, &g, &u)?;
            self.down.forward_into(s, &act, out)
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
        let batch = hidden.dim(0)?;
        ctx.scope(|s| {
            let [prescale, preshift, pregate, postscale, postshift, postgate] =
                self.unpack_modulation(s, temb_mod, batch)?;

            // Attention sub-block: `h += pregate * attn((1 + prescale) * norm1(h) + preshift)`
            let h1 = self.norm1.forward_adaln(s, hidden, &preshift, &prescale)?;
            let attn_out =
                self.attn
                    .forward(s, &h1, Some(rope), row_bias, layer_idx, step_idx, total_steps)?;
            nn::gate_residual_in_place(s, hidden, &attn_out, Some(&pregate))?;

            // SwiGLU FFN sub-block: `h += postgate * ff((1 + postscale) * norm2(h) + postshift)`
            let h2 = self.norm2.forward_adaln(s, hidden, &postshift, &postscale)?;
            let ff_out = self.ff.forward(s, &h2)?;
            nn::gate_residual_in_place(s, hidden, &ff_out, Some(&postgate))
        })
    }
}

/// Deterministic fingerprint of active runtime `LoraSet` adapters for `StepGraph` invalidation.
fn lora_set_fingerprint(ctx: &StepCtx) -> usize {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = OFFSET_BASIS;
    let adapters = ctx.loras().adapters();
    for b in (adapters.len() as u64).to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(PRIME);
    }
    for ad in adapters {
        for &b in ad.name.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(PRIME);
        }
        for b in ad.strength.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(PRIME);
        }
        for b in (ad.len() as u64).to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(PRIME);
        }
    }
    h as usize
}

/// Complete 430-tensor `Krea2Transformer2DModel` (`1` pinned shared group + `28` streamed blocks
/// + optional `img_in.modules_to_save` control override).
pub struct Krea2Transformer2DModel {
    pub config: Krea2Config,
    pub pinned: PinnedModule<Krea2Pinned>,
    pub blocks: StreamedBlocks<Krea2TransformerBlock>,
    pub img_in_override: Option<PinnedModule<Krea2ImgInOverride>>,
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
        })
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
        let arena_id = ctx.scratch().arena_id();
        let mut dims = Vec::with_capacity(28);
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
            ov_channels,
            ov_adapter,
            ctx.loras().len(),
            lora_set_fingerprint(ctx),
        ]);
        match cond.row_bias {
            Some(rb) => {
                dims.push(1);
                dims.push(rb.ndim());
                dims.extend_from_slice(rb.shape());
            }
            None => dims.push(0),
        }
        match effective_neg_row_bias {
            Some(nrb) => {
                dims.push(1);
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

        // Validate optional sequence-concatenated reference latents and matching `ref_grid_shapes`.
        let ref_seq_len = if let Some(ref_lat) = cond.ref_latents {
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
            if cond.ref_grid_shapes.is_empty() {
                return Err(Error::Config(
                    "Krea2 ref_latents requires non-empty cond.ref_grid_shapes summing to ref_seq_len".into(),
                ));
            }
            let mut grid_total = 0usize;
            for &(rh, rw) in &cond.ref_grid_shapes {
                if rh == 0 || rw == 0 {
                    return Err(Error::Config(format!(
                        "Krea2 ref_grid_shapes entry ({rh}, {rw}) must be positive"
                    )));
                }
                let n = rh.checked_mul(rw).ok_or_else(|| {
                    Error::Config("Krea2 ref_grid_shapes product overflow".into())
                })?;
                grid_total = grid_total.checked_add(n).ok_or_else(|| {
                    Error::Config("Krea2 ref_grid_shapes sum overflow".into())
                })?;
            }
            if grid_total != rlen {
                return Err(Error::Config(format!(
                    "Krea2 ref_grid_shapes total tokens ({grid_total}) != ref_latents seq_len ({rlen})"
                )));
            }
            rlen
        } else {
            if !cond.ref_grid_shapes.is_empty() {
                return Err(Error::Config(
                    "Krea2 cond.ref_grid_shapes must be empty when cond.ref_latents is None".into(),
                ));
            }
            0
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

        let geom_hash = self.compute_geometry_hash(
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
        let dtype = latents.dtype();

        ctx.scope_mut(|s| {
            // 1. Timestep embedding & shared 6-param modulation vector (shared across CFG branches).
            let (temb, temb_mod) = self.pinned.with_pinned(s, |p| {
                let temb = p.time_embed.forward(s, timesteps, dtype)?;
                let temb_act = nn::gelu_tanh(s, &temb)?;
                let temb_mod = p.time_mod_proj.forward(s, &temb_act)?;
                Ok((temb, temb_mod))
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

            let ref_proj = if let Some(ref_lat) = cond.ref_latents {
                Some(
                    self.pinned
                        .with_pinned(s, |p| p.img_in.forward(s, ref_lat))?,
                )
            } else {
                None
            };

            // 3. Build single-stream `[text, image, ref?]` sequence(s).
            let mut hidden_pos = match &ref_proj {
                Some(rp) => nn::cat(s, &[fused_pos, &img_proj, rp], 1)?,
                None => nn::cat(s, &[fused_pos, &img_proj], 1)?,
            };
            let mut hidden_neg = match fused_neg {
                Some(f_neg) => Some(match &ref_proj {
                    Some(rp) => nn::cat(s, &[f_neg, &img_proj, rp], 1)?,
                    None => nn::cat(s, &[f_neg, &img_proj], 1)?,
                }),
                None => None,
            };

            // 4. Stream through all 28 GQA gated DiT blocks ONCE per step (both CFG branches in turn).
            let step_idx = cond.step_idx;
            let total_steps = cond.total_steps.max(1);
            let pos_row_bias = cond.row_bias;
            self.blocks
                .for_each_with_geometry(s, geom_hash, graph, |c, idx, blk| {
                    blk.forward_in_place(
                        c,
                        &mut hidden_pos,
                        &temb_mod,
                        rope_pos,
                        pos_row_bias,
                        idx,
                        step_idx,
                        total_steps,
                    )?;
                    if let (Some(hn), Some(r_neg)) = (hidden_neg.as_mut(), effective_neg_rope) {
                        blk.forward_in_place(
                            c,
                            hn,
                            &temb_mod,
                            r_neg,
                            effective_neg_row_bias,
                            idx,
                            step_idx,
                            total_steps,
                        )?;
                    }
                    Ok(())
                })?;

            // 5. Slice image tokens and run `final_layer` for positive (and optional negative) branch.
            let img_hidden_pos =
                nn::contiguous(s, &hidden_pos.narrow(1, text_seq_len, img_seq_len)?)?;
            let vel_pos = self
                .pinned
                .with_pinned(s, |p| p.final_layer.forward(s, &img_hidden_pos, &temb))?;
            nn::copy_into(s, &vel_pos, v_cond_out)?;

            if let (Some(hn), Some(u_out)) = (hidden_neg.as_ref(), v_uncond_out) {
                let img_hidden_neg =
                    nn::contiguous(s, &hn.narrow(1, neg_text_seq_len, img_seq_len)?)?;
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
        ctx.scope_mut(|s| {
            let fused = self.fuse_text(s, encoder_hidden_states, cond.text_row_bias)?;
            let rope = build_krea2_rope(
                s,
                &self.config,
                text_seq_len,
                grid_h,
                grid_w,
                &cond.ref_grid_shapes,
            )?;
            let vel =
                self.forward_with_fused_text(s, latents, &fused, timesteps, &rope, cond, graph)?;
            nn::copy_into(s, &vel, &mut out)
        })?;
        Ok(out)
    }
}
