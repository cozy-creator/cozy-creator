//! Pure Krea 2 430-tensor `Krea2Transformer2DModel` mathematics (`TextFusion`, 28 GQA gated DiT
//! blocks, zero-centered RMSNorm `(1 + w)`, 6-parameter modulation in `(prescale, preshift,
//! pregate, postscale, postshift, postgate)` order, 3D interleaved RoPE `(32, 48, 48)`
//! `theta = 1000.0`, Identity Edit `before` references + `ref_boost`, ai-toolkit `after` isolated
//! zero-timestep references, and widened `img_in.modules_to_save` channel-concat override)
//! authored directly on `strassen::author::Net`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use strassen::DType;
use strassen::author::{
    AuthorResult, MemoryWeightResolver, Net, Value, WeightMeta, WeightResolver, encode_f32_slice,
};
use strassen::diffusion::{SinusoidalTimestepConfig, sinusoidal_timestep_embedding_f32};
use strassen::exec::{
    AttentionMask, AttentionParams, LiveExecBackend, OpGraph, OpKind, TensorDesc, WeightEncoding,
};
use strassen::kernels::QuantLane;
use strassen::models::{BlockGroupKind, BlockGroupSpec, ExpectedTensor};
use strassen::{Error, Result};

use crate::config::{Krea2BuiltinAdapter, Krea2Config, krea2_tensor_lane};

// ============================================================================
// Domain Conditioning Types, 2x2 Latent Patching, 3D RoPE & Timestep Sinusoid
// ============================================================================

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
    /// Numeric discriminator for adapter / plan cache keys.
    #[inline]
    pub const fn mode_id(self) -> usize {
        match self {
            Self::Base => 0,
            Self::Builtin(adapter) => adapter.mode_id(),
        }
    }
}

/// One rectangular query-key additive attention logit bias range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowBiasRange {
    pub q_start: usize,
    pub q_end: usize,
    pub k_start: usize,
    pub k_end: usize,
    pub bias: f32,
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

    /// Deterministic integer tuple for plan/RoPE cache keys.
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

/// Concrete sequence, boost, and control-override geometry for one recorded Krea 2 step graph.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Krea2StepSpec {
    pub img_tokens: usize,
    pub text_tokens: usize,
    pub before_ref_tokens: usize,
    pub after_ref_tokens: usize,
    /// When `Some(c)`, target image projection uses `override:img_in.modules_to_save` (`[dim, c]`).
    pub control_in_channels: Option<usize>,
    /// Separate channel-concat control input channel width (`0` when absent or pre-concatenated).
    pub channel_control_channels: usize,
    /// Boosted key spans `(k_start, k_end, boost_bits)` applied to target query rows.
    pub target_boosts: Vec<(usize, usize, u32)>,
    /// When `true` and `after_ref_tokens > 0`, `after` query rows attend strictly among themselves.
    pub isolate_after_refs: bool,
    /// When `true` and `after_ref_tokens > 0`, `after` tokens use `t = 0.0` adaLN modulation.
    pub after_refs_zero_timestep: bool,
}

impl Krea2StepSpec {
    /// Base T2I step geometry (no references, no channel control override).
    pub fn base(img_tokens: usize, text_tokens: usize) -> Self {
        Self {
            img_tokens,
            text_tokens,
            before_ref_tokens: 0,
            after_ref_tokens: 0,
            control_in_channels: None,
            channel_control_channels: 0,
            target_boosts: Vec::new(),
            isolate_after_refs: false,
            after_refs_zero_timestep: false,
        }
    }

    /// Derive exact step geometry (including `before`/`after` token counts and boosted key spans)
    /// from `(img_tokens, text_tokens, ref_specs)`.
    pub fn from_ref_specs(
        img_tokens: usize,
        text_tokens: usize,
        ref_specs: &[Krea2RefSpec],
        isolate_after_refs: bool,
        after_refs_zero_timestep: bool,
    ) -> Result<Self> {
        let mut seen_after = false;
        let mut before_total = 0usize;
        let mut after_total = 0usize;
        for (idx, spec) in ref_specs.iter().enumerate() {
            if !spec.frame.is_finite()
                || !spec.origin_row.is_finite()
                || !spec.origin_col.is_finite()
                || !spec.boost.is_finite()
                || spec.boost <= 0.0
            {
                return Err(Error::Config(format!(
                    "Krea2RefSpec[{idx}] has non-finite coordinate or non-positive boost: {spec:?}"
                )));
            }
            let n = spec.tokens()?;
            if spec.before_target {
                if seen_after {
                    return Err(Error::Config(
                        "Krea2RefSpec must place all before_target specs before after_target specs"
                            .into(),
                    ));
                }
                before_total = before_total
                    .checked_add(n)
                    .ok_or_else(|| Error::Config("Krea2 before_ref_tokens overflow".into()))?;
            } else {
                seen_after = true;
                after_total = after_total
                    .checked_add(n)
                    .ok_or_else(|| Error::Config("Krea2 after_ref_tokens overflow".into()))?;
            }
        }

        let mut target_boosts = Vec::new();
        let mut cursor = text_tokens;
        for spec in ref_specs.iter().filter(|s| s.before_target) {
            let n = spec.tokens()?;
            if (spec.boost - 1.0).abs() > 1e-6 {
                target_boosts.push((cursor, cursor + n, spec.boost.to_bits()));
            }
            cursor += n;
        }
        cursor += img_tokens;
        for spec in ref_specs.iter().filter(|s| !s.before_target) {
            let n = spec.tokens()?;
            if (spec.boost - 1.0).abs() > 1e-6 {
                target_boosts.push((cursor, cursor + n, spec.boost.to_bits()));
            }
            cursor += n;
        }

        Ok(Self {
            img_tokens,
            text_tokens,
            before_ref_tokens: before_total,
            after_ref_tokens: after_total,
            control_in_channels: None,
            channel_control_channels: 0,
            target_boosts,
            isolate_after_refs: isolate_after_refs && after_total > 0,
            after_refs_zero_timestep: after_refs_zero_timestep && after_total > 0,
        })
    }

    #[inline]
    pub fn total_ref_tokens(&self) -> usize {
        self.before_ref_tokens + self.after_ref_tokens
    }

    #[inline]
    pub fn total_seq_len(&self) -> usize {
        self.text_tokens + self.before_ref_tokens + self.img_tokens + self.after_ref_tokens
    }

    #[inline]
    pub fn target_start(&self) -> usize {
        self.text_tokens + self.before_ref_tokens
    }

    #[inline]
    pub fn target_end(&self) -> usize {
        self.target_start() + self.img_tokens
    }

    /// True when every boosted reference has an exact small integer multiplier `2..=8` (e.g.
    /// Identity Edit `KREA2_EDIT_REF_BOOST = 2.0`), enabling zero-overhead FlashAttention via
    /// exact KV span duplication instead of dense `[S_q, S_k]` logit materialization.
    pub fn boosts_are_exact_small_ints(&self) -> bool {
        self.target_boosts.iter().all(|&(_, _, bits)| {
            let b = f32::from_bits(bits);
            let r = b.round();
            (b - r).abs() < 1e-6 && (2.0..=8.0).contains(&r)
        })
    }

    /// True when recording requires an explicit `[1, 1, 1, total_seq]` F32 `target_row_bias` input
    /// (arbitrary non-integer boost factor).
    pub fn needs_target_row_bias_input(&self) -> bool {
        !self.target_boosts.is_empty() && !self.boosts_are_exact_small_ints()
    }

    /// Build `[total_seq]` F32 additive logit bias (`+ln(boost)` on boosted spans, `0.0` elsewhere).
    pub fn build_target_row_bias_f32(&self) -> Vec<f32> {
        let mut vals = vec![0.0_f32; self.total_seq_len()];
        for &(start, end, bits) in &self.target_boosts {
            let log_b = f32::from_bits(bits).max(1e-4).ln();
            for v in &mut vals[start..end] {
                *v += log_b;
            }
        }
        vals
    }
}

/// Pack `[B, C, H_lat, W_lat]` NCHW FP32 VAE latents into Krea 2 DiT patch tokens
/// `[B, (H_lat / p) * (W_lat / p), C * p * p]` (`p = 2` -> `16` ch to `64` ch).
pub fn pack_krea2_latents_f32(
    z_nchw: &[f32],
    batch: usize,
    channels: usize,
    h_lat: usize,
    w_lat: usize,
    patch_size: usize,
) -> Result<Vec<f32>> {
    if batch == 0 || channels == 0 || patch_size == 0 {
        return Err(Error::Config(format!(
            "pack_krea2_latents_f32 requires positive batch ({batch}), channels ({channels}), and patch_size ({patch_size})"
        )));
    }
    if h_lat == 0 || w_lat == 0 || !h_lat.is_multiple_of(patch_size) || !w_lat.is_multiple_of(patch_size) {
        return Err(Error::Config(format!(
            "pack_krea2_latents_f32 spatial dims ({h_lat}, {w_lat}) must be non-zero multiples of patch_size {patch_size}"
        )));
    }
    let expected = batch * channels * h_lat * w_lat;
    if z_nchw.len() != expected {
        return Err(Error::Config(format!(
            "pack_krea2_latents_f32 len {} != expected {expected}",
            z_nchw.len()
        )));
    }
    let rows = h_lat / patch_size;
    let cols = w_lat / patch_size;
    let p2 = patch_size * patch_size;
    let packed_c = channels * p2;
    let mut out = vec![0.0_f32; expected];
    for b in 0..batch {
        for r in 0..rows {
            for col in 0..cols {
                let tok = (b * rows + r) * cols + col;
                let dst_base = tok * packed_c;
                for c in 0..channels {
                    for dr in 0..patch_size {
                        let y = r * patch_size + dr;
                        for dc in 0..patch_size {
                            let x = col * patch_size + dc;
                            let src_idx = ((b * channels + c) * h_lat + y) * w_lat + x;
                            let dst_idx = dst_base + (c * patch_size + dr) * patch_size + dc;
                            out[dst_idx] = z_nchw[src_idx];
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Unpack Krea 2 DiT patch tokens `[B, grid_h * grid_w, C * p * p]` into NCHW FP32 VAE latents
/// `[B, C, grid_h * p, grid_w * p]`. Exact inverse of [`pack_krea2_latents_f32`].
pub fn unpack_krea2_latents_f32(
    packed: &[f32],
    batch: usize,
    grid_h: usize,
    grid_w: usize,
    channels: usize,
    patch_size: usize,
) -> Result<Vec<f32>> {
    if batch == 0 || channels == 0 || grid_h == 0 || grid_w == 0 || patch_size == 0 {
        return Err(Error::Config(format!(
            "unpack_krea2_latents_f32 requires positive batch ({batch}), channels ({channels}), grid ({grid_h}x{grid_w}), and patch_size ({patch_size})"
        )));
    }
    let p2 = patch_size * patch_size;
    let packed_c = channels * p2;
    let h_lat = grid_h * patch_size;
    let w_lat = grid_w * patch_size;
    let expected = batch * grid_h * grid_w * packed_c;
    if packed.len() != expected {
        return Err(Error::Config(format!(
            "unpack_krea2_latents_f32 len {} != expected {expected}",
            packed.len()
        )));
    }
    let mut out = vec![0.0_f32; expected];
    for b in 0..batch {
        for r in 0..grid_h {
            for col in 0..grid_w {
                let tok = (b * grid_h + r) * grid_w + col;
                let src_base = tok * packed_c;
                for c in 0..channels {
                    for dr in 0..patch_size {
                        let y = r * patch_size + dr;
                        for dc in 0..patch_size {
                            let x = col * patch_size + dc;
                            let src_idx = src_base + (c * patch_size + dr) * patch_size + dc;
                            let dst_idx = ((b * channels + c) * h_lat + y) * w_lat + x;
                            out[dst_idx] = packed[src_idx];
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Compute exact Krea 2 cos-first sinusoidal timestep embeddings (`[B, embed_dim]` in FP32).
pub fn sinusoidal_timestep_emb_f32(timesteps: &[f32], embed_dim: usize) -> Result<Vec<f32>> {
    if timesteps.is_empty() {
        return Err(Error::Config(
            "sinusoidal_timestep_emb_f32 requires at least one timestep".into(),
        ));
    }
    sinusoidal_timestep_embedding_f32(timesteps, embed_dim, SinusoidalTimestepConfig::scaled_1000_f64())
}

/// Compute and encode a single Krea 2 sinusoidal timestep embedding `[1, 1, embed_dim]` into `dtype`.
pub fn sinusoidal_timestep_bytes(value: f32, embed_dim: usize, dtype: DType) -> Result<Vec<u8>> {
    let vals = sinusoidal_timestep_emb_f32(&[value], embed_dim)?;
    encode_f32_slice(&vals, dtype).map_err(|e| Error::Config(e.to_string()))
}

/// Build Krea 2 3D `(t, h, w)` position IDs for `[text | before_refs... | target_image | after_refs...]`.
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

/// Exact FP32 `[seq, head_dim / 2]` `(cos, sin)` tables matching `RopeTable::from_nd_axes` for
/// Krea 2's 3D interleaved RoPE (`axes_dims = [32, 48, 48]`, `theta = 1000.0`).
pub fn compute_krea2_rope_tables_f32(
    positions: &[Vec<f32>],
    axes_dims: &[usize; 3],
    theta: f64,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if !theta.is_finite() || theta <= 0.0 {
        return Err(Error::Config(format!(
            "3D RoPE theta ({theta}) must be finite and positive"
        )));
    }
    for (ax, &d) in axes_dims.iter().enumerate() {
        if d == 0 || !d.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "3D RoPE axis {ax} dim ({d}) must be even and non-zero"
            )));
        }
    }
    let half = axes_dims.iter().sum::<usize>() / 2;
    let freqs: Vec<Vec<f64>> = axes_dims
        .iter()
        .map(|&d| {
            (0..d / 2)
                .map(|i| 1.0 / theta.powf((2 * i) as f64 / (d as f64)))
                .collect()
        })
        .collect();
    let mut cos_vals = Vec::with_capacity(positions.len() * half);
    let mut sin_vals = Vec::with_capacity(positions.len() * half);
    for (tok, pos) in positions.iter().enumerate() {
        if pos.len() != 3 {
            return Err(Error::Config(format!(
                "3D RoPE token {tok} has {} coords != 3",
                pos.len()
            )));
        }
        for (ax, &coord) in pos.iter().enumerate() {
            let p = f64::from(coord);
            for &freq in &freqs[ax] {
                let a = p * freq;
                cos_vals.push(a.cos() as f32);
                sin_vals.push(a.sin() as f32);
            }
        }
    }
    Ok((cos_vals, sin_vals))
}

/// Compute and encode FP32 `(cos_bytes, sin_bytes)` ready for `LiveExecBackend` graph inputs.
pub fn encode_krea2_rope_tables_f32(
    positions: &[Vec<f32>],
    axes_dims: &[usize; 3],
    theta: f64,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let (cos, sin) = compute_krea2_rope_tables_f32(positions, axes_dims, theta)?;
    Ok((
        encode_f32_slice(&cos, DType::F32).map_err(|e| Error::Config(e.to_string()))?,
        encode_f32_slice(&sin, DType::F32).map_err(|e| Error::Config(e.to_string()))?,
    ))
}

// ============================================================================
// Pure Krea 2 Forward Mathematics on `strassen::author::Net`
// ============================================================================

/// Replicate `val` along `axis` `count` times via O(log2(count)) `concat`.
fn repeat_axis<'p>(net: &Net<'p>, val: Value<'p>, axis: usize, count: usize) -> AuthorResult<Value<'p>> {
    if count <= 1 {
        return Ok(val);
    }
    let (mut parts, mut cur, mut rem) = (Vec::new(), val, count);
    while rem > 0 {
        if rem & 1 == 1 {
            parts.push(cur);
        }
        rem >>= 1;
        if rem > 0 {
            cur = net.concat(&[cur, cur], axis)?;
        }
    }
    if parts.len() == 1 {
        Ok(parts[0])
    } else {
        net.concat(&parts, axis)
    }
}

/// Multiply any tensor `x` of shape `[..., D]` by a 1D/row vector `vec` (`[D]` or `[1, D]`)
/// along its last dimension using one `mul_spatial_gate` kernel (zero broadcast copies!).
fn mul_last_dim<'p>(net: &Net<'p>, x: Value<'p>, vec: Value<'p>) -> AuthorResult<Value<'p>> {
    let shape = net.shape(x)?;
    let dim = *shape.last().expect("rank >= 1");
    let rows: usize = shape[..shape.len() - 1].iter().product();
    let x4 = net.reshape(x, [1, rows, 1, dim])?;
    let v4 = net.reshape(vec, [1, 1, 1, dim])?;
    let out = net.mul_spatial_gate(x4, v4)?;
    net.reshape(out, shape)
}

/// Add a `[1, D]` vector to every row of `x` (`[..., D]`) via O(log2(rows)) broadcast.
fn add_last_dim<'p>(net: &Net<'p>, x: Value<'p>, vec: Value<'p>) -> AuthorResult<Value<'p>> {
    let shape = net.shape(x)?;
    let dim = *shape.last().expect("rank >= 1");
    let rows: usize = shape[..shape.len() - 1].iter().product();
    let v_row = net.reshape(vec, [1, dim])?;
    let v_rep = net.reshape(repeat_axis(net, v_row, 0, rows)?, shape)?;
    net.add(x, v_rep)
}

/// Zero-centered RMSNorm: `out = (1 + weight) * rms_norm_unweighted(x, eps)`.
fn zero_centered_rms_norm<'p>(
    net: &Net<'p>,
    name: &str,
    x: Value<'p>,
    eps: f32,
) -> AuthorResult<Value<'p>> {
    let desc = net.desc(x)?;
    let dim = *desc.shape.last().expect("rank >= 1");
    let normed = net.rms_norm(name, x, eps)?;
    let w = net.weight_tensor(&format!("{name}.weight"), &[dim], desc.dtype)?;
    let scaled = mul_last_dim(net, normed, w)?;
    net.add(normed, scaled)
}

/// Zero-centered RMSNorm + AdaLN modulation: `((1 + w) * rms_norm(x, eps)) * (1 + scale) + shift`.
fn zero_centered_rmsnorm_adaln<'p>(
    net: &Net<'p>,
    name: &str,
    x: Value<'p>,
    shift: Value<'p>,
    scale: Value<'p>,
    eps: f32,
) -> AuthorResult<Value<'p>> {
    let normed = zero_centered_rms_norm(net, name, x, eps)?;
    let scaled = net.add(normed, mul_last_dim(net, normed, scale)?)?;
    add_last_dim(net, scaled, shift)
}

/// Expand GQA K/V `[B, S, kv_heads, hd]` -> `[B, S, heads, hd]` when `kv_heads != heads` so both
/// CPU and CUDA FlashAttention/cuDNN execute identical grouped-query attention.
fn expand_gqa_kv<'p>(
    net: &Net<'p>,
    kv: Value<'p>,
    heads: usize,
    kv_heads: usize,
) -> AuthorResult<Value<'p>> {
    if heads == kv_heads {
        return Ok(kv);
    }
    let shape = net.shape(kv)?;
    let (b, seq, hd) = (shape[0], shape[1], shape[3]);
    let repeat = heads / kv_heads;
    let kv5 = net.reshape(kv, [b, seq, kv_heads, 1, hd])?;
    let rep = repeat_axis(net, kv5, 3, repeat)?;
    net.reshape(rep, [b, seq, heads, hd])
}

/// Exact FP32 query-tiled SDPA with additive 1D `[1, 1, 1, S_k]` key logit bias (used only for
/// arbitrary non-integer `ref_boost` factors; integer boosts like `2.0` use FlashAttention directly).
fn biased_sdpa_f32<'p>(
    net: &Net<'p>,
    q: Value<'p>,
    k: Value<'p>,
    v: Value<'p>,
    bias_1d: Value<'p>,
    head_dim: usize,
) -> AuthorResult<Value<'p>> {
    const Q_TILE: usize = 256;
    let q_desc = net.desc(q)?;
    let k_desc = net.desc(k)?;
    let (b, sq, heads, hd) = (q_desc.shape[0], q_desc.shape[1], q_desc.shape[2], q_desc.shape[3]);
    let scale = 1.0_f32 / (head_dim as f32).sqrt();

    let q_f32 = if q_desc.dtype == DType::F32 { q } else { net.cast(q, DType::F32)? };
    let k_f32 = if k_desc.dtype == DType::F32 { k } else { net.cast(k, DType::F32)? };
    let v_f32 = if net.dtype(v)? == DType::F32 { v } else { net.cast(v, DType::F32)? };

    let q_bh = net.permute(q_f32, &[0, 2, 1, 3])?;
    let k_bh = net.permute(k_f32, &[0, 2, 1, 3])?;
    let v_bht = net.permute(v_f32, &[0, 2, 3, 1])?;

    let mut tiles = Vec::with_capacity(sq.div_ceil(Q_TILE));
    let mut off = 0usize;
    while off < sq {
        let len = (sq - off).min(Q_TILE);
        let qt = if off == 0 && len == sq {
            q_bh
        } else {
            net.slice(q_bh, 2, off, len)?
        };
        let scores = net.scale(net.bmm_nt(qt, k_bh)?, scale)?;
        let bias_b = repeat_axis(net, bias_1d, 0, b)?;
        let bias_bh = repeat_axis(net, bias_b, 1, heads)?;
        let bias_full = repeat_axis(net, bias_bh, 2, len)?;
        let biased = net.add(scores, bias_full)?;
        let probs = net.scale_softmax_rows(biased, None)?;
        tiles.push(net.bmm_nt(probs, v_bht)?);
        off += len;
    }
    let out_bh = if tiles.len() == 1 {
        tiles[0]
    } else {
        net.concat(&tiles, 2)?
    };
    let out_bshd = net.permute(out_bh, &[0, 2, 1, 3])?;
    let out_typed = if q_desc.dtype == DType::F32 {
        out_bshd
    } else {
        net.cast(out_bshd, q_desc.dtype)?
    };
    debug_assert_eq!(net.shape(out_typed)?, vec![b, sq, heads, hd]);
    Ok(out_typed)
}

#[allow(clippy::too_many_arguments)]
fn krea2_attention<'p>(
    attn: &Net<'p>,
    x: Value<'p>,
    rope: Option<(Value<'p>, Value<'p>)>,
    step_spec: Option<&Krea2StepSpec>,
    target_row_bias: Option<Value<'p>>,
    dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    eps: f32,
    rope_theta: f32,
) -> AuthorResult<Value<'p>> {
    let shape = attn.shape(x)?;
    let (b, seq) = (shape[0], shape[1]);
    let kv_dim = num_kv_heads * head_dim;

    let q_raw = attn.reshape(attn.linear("to_q", x, dim)?, [b, seq, num_heads, head_dim])?;
    let k_raw = attn.reshape(attn.linear("to_k", x, kv_dim)?, [b, seq, num_kv_heads, head_dim])?;
    let v_raw = attn.reshape(attn.linear("to_v", x, kv_dim)?, [b, seq, num_kv_heads, head_dim])?;
    let gate = attn.linear("to_gate", x, dim)?;

    let mut q = zero_centered_rms_norm(attn, "norm_q", q_raw, eps)?;
    let mut k = zero_centered_rms_norm(attn, "norm_k", k_raw, eps)?;
    if let Some((cos, sin)) = rope {
        q = attn.rope(q, cos, sin, true, rope_theta)?;
        k = attn.rope(k, cos, sin, true, rope_theta)?;
    }

    let k_exp = expand_gqa_kv(attn, k, num_heads, num_kv_heads)?;
    let v_exp = expand_gqa_kv(attn, v_raw, num_heads, num_kv_heads)?;
    let dense_params = AttentionParams {
        heads: num_heads,
        kv_heads: num_heads,
        head_dim,
        mask: AttentionMask::Dense,
        scale: None,
    };

    let attended = match step_spec {
        Some(spec) if !spec.target_boosts.is_empty() || spec.isolate_after_refs => {
            let target_start = spec.target_start();
            let target_end = spec.target_end();
            let total_seq = spec.total_seq_len();
            let mut segs = Vec::with_capacity(3);

            if spec.target_boosts.is_empty() {
                // Only `isolate_after_refs` is active: `[0..target_end]` attends to all keys,
                // `[target_end..total_seq]` attends strictly among itself.
                let q_main = attn.slice(q, 1, 0, target_end)?;
                segs.push(attn.attention(q_main, k_exp, v_exp, dense_params.clone())?);
            } else {
                if target_start > 0 {
                    let q_pre = attn.slice(q, 1, 0, target_start)?;
                    segs.push(attn.attention(q_pre, k_exp, v_exp, dense_params.clone())?);
                }
                let q_tgt = attn.slice(q, 1, target_start, spec.img_tokens)?;
                let out_tgt = if spec.boosts_are_exact_small_ints() {
                    // Exact FlashAttention identity: duplicating boosted KV spans `(boost - 1)`
                    // extra times multiplies their softmax weights by `boost` (`+ln(boost)` logits)!
                    let mut k_parts = vec![k_exp];
                    let mut v_parts = vec![v_exp];
                    for &(ks, ke, bits) in &spec.target_boosts {
                        let extra = (f32::from_bits(bits).round() as usize).saturating_sub(1);
                        let ks_slice = attn.slice(k_exp, 1, ks, ke - ks)?;
                        let vs_slice = attn.slice(v_exp, 1, ks, ke - ks)?;
                        for _ in 0..extra {
                            k_parts.push(ks_slice);
                            v_parts.push(vs_slice);
                        }
                    }
                    let k_boosted = attn.concat(&k_parts, 1)?;
                    let v_boosted = attn.concat(&v_parts, 1)?;
                    attn.attention(q_tgt, k_boosted, v_boosted, dense_params.clone())?
                } else {
                    let bias_1d = target_row_bias.expect("non-integer boost requires target_row_bias");
                    biased_sdpa_f32(attn, q_tgt, k_exp, v_exp, bias_1d, head_dim)?
                };
                segs.push(out_tgt);
            }

            if target_end < total_seq {
                let after_len = total_seq - target_end;
                let q_after = attn.slice(q, 1, target_end, after_len)?;
                if spec.isolate_after_refs {
                    let k_after = attn.slice(k_exp, 1, target_end, after_len)?;
                    let v_after = attn.slice(v_exp, 1, target_end, after_len)?;
                    segs.push(attn.attention(q_after, k_after, v_after, dense_params)?);
                } else {
                    segs.push(attn.attention(q_after, k_exp, v_exp, dense_params)?);
                }
            }
            if segs.len() == 1 {
                segs[0]
            } else {
                attn.concat(&segs, 1)?
            }
        }
        _ => attn.attention(q, k_exp, v_exp, dense_params)?,
    };

    let attn_flat = attn.reshape(attended, [b, seq, dim])?;
    let gated = attn.mul(attn_flat, attn.sigmoid(gate)?)?;
    attn.sub("to_out").linear("0", gated, dim)
}

fn krea2_swiglu<'p>(ff: &Net<'p>, x: Value<'p>, dim: usize, intermediate: usize) -> AuthorResult<Value<'p>> {
    let g = ff.linear("gate", x, intermediate)?;
    let u = ff.linear("up", x, intermediate)?;
    let act = ff.silu_mul(g, u)?;
    ff.linear("down", act, dim)
}

fn krea2_text_fusion_block<'p>(
    blk: &Net<'p>,
    x: Value<'p>,
    cfg: &Krea2Config,
) -> AuthorResult<Value<'p>> {
    let n1 = zero_centered_rms_norm(blk, "norm1", x, cfg.eps)?;
    let a = krea2_attention(
        &blk.sub("attn"),
        n1,
        None,
        None,
        None,
        cfg.text_dim,
        cfg.text_num_heads,
        cfg.text_num_kv_heads,
        cfg.text_head_dim(),
        cfg.eps,
        cfg.rope_theta as f32,
    )?;
    let h = blk.add(x, a)?;
    let n2 = zero_centered_rms_norm(blk, "norm2", h, cfg.eps)?;
    let f = krea2_swiglu(&blk.sub("ff"), n2, cfg.text_dim, cfg.text_intermediate)?;
    blk.add(h, f)
}

/// Step-invariant Krea 2 `text_fusion` + `txt_in` forward:
/// `[1, S_txt, text_num_layers, text_dim] -> [1, S_txt, dim]`.
pub fn krea2_text_fusion_forward<'p>(
    net: &Net<'p>,
    cfg: &Krea2Config,
    encoder_hidden_states: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let shape = net.shape(encoder_hidden_states)?;
    let (b, seq_len, layers, tdim) = (shape[0], shape[1], shape[2], shape[3]);
    let tf = net.sub("text_fusion");

    // 1. Per-token layerwise fusion across the tapped Qwen3-VL layer axis.
    let mut lw = tf.reshape(encoder_hidden_states, [b * seq_len, layers, tdim])?;
    for i in 0..cfg.num_layerwise_text_blocks {
        lw = krea2_text_fusion_block(&tf.sub(format!("layerwise_blocks.{i}")), lw, cfg)?;
    }

    // 2. Collapse tapped-layer axis via zero-bias `projector [1, text_num_layers]`.
    let lw_4d = tf.reshape(lw, [b, seq_len, layers, tdim])?;
    let lw_perm = tf.permute(lw_4d, &[0, 1, 3, 2])?;
    let proj = tf.linear("projector", lw_perm, 1)?;
    let mut refined = tf.reshape(proj, [b, seq_len, tdim])?;

    // 3. Sequence-level refiner blocks across `S_txt`.
    for i in 0..cfg.num_refiner_text_blocks {
        refined = krea2_text_fusion_block(&tf.sub(format!("refiner_blocks.{i}")), refined, cfg)?;
    }

    // 4. `txt_in` projection (`zero_centered_rms_norm -> linear_1 -> gelu_tanh -> linear_2`).
    let txt_in = net.sub("txt_in");
    let n = zero_centered_rms_norm(&txt_in, "norm", refined, cfg.eps)?;
    let h1 = txt_in.linear_bias("linear_1", n, cfg.dim)?;
    let act = txt_in.gelu(h1)?;
    txt_in.linear_bias("linear_2", act, cfg.dim)
}

struct BlockMod6<'p> {
    prescale: Value<'p>,
    preshift: Value<'p>,
    pregate: Value<'p>,
    postscale: Value<'p>,
    postshift: Value<'p>,
    postgate: Value<'p>,
}

fn unpack_block_mod6<'p>(
    blk: &Net<'p>,
    temb_mod: Value<'p>,
    table: Value<'p>,
) -> AuthorResult<BlockMod6<'p>> {
    let m = blk.add(temb_mod, table)?;
    Ok(BlockMod6 {
        prescale: blk.slice(m, 0, 0, 1)?,
        preshift: blk.slice(m, 0, 1, 1)?,
        pregate: blk.slice(m, 0, 2, 1)?,
        postscale: blk.slice(m, 0, 3, 1)?,
        postshift: blk.slice(m, 0, 4, 1)?,
        postgate: blk.slice(m, 0, 5, 1)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn split_zero_adaln<'p>(
    blk: &Net<'p>,
    norm_name: &str,
    hidden: Value<'p>,
    split_idx: usize,
    shift_main: Value<'p>,
    scale_main: Value<'p>,
    shift_zero: Value<'p>,
    scale_zero: Value<'p>,
    eps: f32,
) -> AuthorResult<Value<'p>> {
    let seq = blk.shape(hidden)?[1];
    let normed = zero_centered_rms_norm(blk, norm_name, hidden, eps)?;
    let main_n = blk.slice(normed, 1, 0, split_idx)?;
    let zero_n = blk.slice(normed, 1, split_idx, seq - split_idx)?;
    let main_m = add_last_dim(blk, blk.add(main_n, mul_last_dim(blk, main_n, scale_main)?)?, shift_main)?;
    let zero_m = add_last_dim(blk, blk.add(zero_n, mul_last_dim(blk, zero_n, scale_zero)?)?, shift_zero)?;
    blk.concat(&[main_m, zero_m], 1)
}

fn split_zero_gate_add<'p>(
    blk: &Net<'p>,
    hidden: Value<'p>,
    residual: Value<'p>,
    split_idx: usize,
    gate_main: Value<'p>,
    gate_zero: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let seq = blk.shape(hidden)?[1];
    let main_h = blk.slice(hidden, 1, 0, split_idx)?;
    let zero_h = blk.slice(hidden, 1, split_idx, seq - split_idx)?;
    let main_r = blk.slice(residual, 1, 0, split_idx)?;
    let zero_r = blk.slice(residual, 1, split_idx, seq - split_idx)?;
    let main_out = blk.add(main_h, mul_last_dim(blk, main_r, gate_main)?)?;
    let zero_out = blk.add(zero_h, mul_last_dim(blk, zero_r, gate_zero)?)?;
    blk.concat(&[main_out, zero_out], 1)
}

#[allow(clippy::too_many_arguments)]
fn krea2_dit_block<'p>(
    blk: &Net<'p>,
    hidden: Value<'p>,
    temb_mod: Value<'p>,
    temb_mod_zero: Option<Value<'p>>,
    cos: Value<'p>,
    sin: Value<'p>,
    spec: &Krea2StepSpec,
    target_row_bias: Option<Value<'p>>,
    cfg: &Krea2Config,
) -> AuthorResult<Value<'p>> {
    let dtype = blk.dtype(hidden)?;
    let table = blk.weight_tensor("scale_shift_table", &[6, cfg.dim], dtype)?;
    let m = unpack_block_mod6(blk, temb_mod, table)?;
    let split_idx = spec.target_end();
    let total_seq = spec.total_seq_len();

    if let Some(t0_mod) = temb_mod_zero
        && split_idx > 0
        && split_idx < total_seq
    {
        let zm = unpack_block_mod6(blk, t0_mod, table)?;
        let h1 = split_zero_adaln(
            blk, "norm1", hidden, split_idx, m.preshift, m.prescale, zm.preshift, zm.prescale, cfg.eps,
        )?;
        let attn_out = krea2_attention(
            &blk.sub("attn"), h1, Some((cos, sin)), Some(spec), target_row_bias,
            cfg.dim, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, cfg.eps, cfg.rope_theta as f32,
        )?;
        let mid = split_zero_gate_add(blk, hidden, attn_out, split_idx, m.pregate, zm.pregate)?;
        let h2 = split_zero_adaln(
            blk, "norm2", mid, split_idx, m.postshift, m.postscale, zm.postshift, zm.postscale, cfg.eps,
        )?;
        let ff_out = krea2_swiglu(&blk.sub("ff"), h2, cfg.dim, cfg.intermediate)?;
        split_zero_gate_add(blk, mid, ff_out, split_idx, m.postgate, zm.postgate)
    } else {
        let h1 = zero_centered_rmsnorm_adaln(blk, "norm1", hidden, m.preshift, m.prescale, cfg.eps)?;
        let attn_out = krea2_attention(
            &blk.sub("attn"), h1, Some((cos, sin)), Some(spec), target_row_bias,
            cfg.dim, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, cfg.eps, cfg.rope_theta as f32,
        )?;
        let mid = blk.add(hidden, mul_last_dim(blk, attn_out, m.pregate)?)?;
        let h2 = zero_centered_rmsnorm_adaln(blk, "norm2", mid, m.postshift, m.postscale, cfg.eps)?;
        let ff_out = krea2_swiglu(&blk.sub("ff"), h2, cfg.dim, cfg.intermediate)?;
        blk.add(mid, mul_last_dim(blk, ff_out, m.postgate)?)
    }
}

fn embed_krea2_timestep<'p>(
    net: &Net<'p>,
    t_sin: Value<'p>,
    dim: usize,
) -> AuthorResult<(Value<'p>, Value<'p>)> {
    let te = net.sub("time_embed");
    let h1 = te.linear_bias("linear_1", t_sin, dim)?;
    let temb = te.linear_bias("linear_2", te.gelu(h1)?, dim)?;
    let temb_mod_3d = net.linear_bias("time_mod_proj", net.gelu(temb)?, 6 * dim)?;
    let temb_mod = net.reshape(temb_mod_3d, [6, dim])?;
    Ok((temb, temb_mod))
}

/// Per-step Krea 2 DiT forward pass using pre-fused text `[1, S_txt, dim]` and precomputed 3D RoPE.
#[allow(clippy::too_many_arguments)]
pub fn krea2_step_forward<'p>(
    net: &Net<'p>,
    cfg: &Krea2Config,
    spec: &Krea2StepSpec,
    latent: Value<'p>,
    fused_text: Value<'p>,
    t_sin: Value<'p>,
    cos: Value<'p>,
    sin: Value<'p>,
    t_zero_sin: Option<Value<'p>>,
    channel_control: Option<Value<'p>>,
    ref_latents: Option<Value<'p>>,
    target_row_bias: Option<Value<'p>>,
) -> AuthorResult<Value<'p>> {
    let d = cfg.dim;
    let dtype = net.dtype(latent)?;

    // 1. Timestep embedding & 6-param modulation.
    let (temb, temb_mod) = embed_krea2_timestep(net, t_sin, d)?;
    let temb_mod_zero = match t_zero_sin {
        Some(t0) => Some(embed_krea2_timestep(net, t0, d)?.1),
        None => None,
    };

    // 2. Target image projection (`img_in` or widened `override:img_in.modules_to_save`).
    let img_proj = if spec.control_in_channels.is_some() {
        let img_in_val = match channel_control {
            Some(ctrl) => net.concat(&[latent, ctrl], 2)?,
            None => latent,
        };
        net.slot("override")?
            .sub("img_in")
            .linear_bias("modules_to_save", img_in_val, d)?
    } else {
        net.linear_bias("img_in", latent, d)?
    };

    // 3. Optional reference latents projected with base `img_in`, split into `before` / `after`.
    let (before_proj, after_proj) = match ref_latents {
        Some(rl) => {
            let rp = net.linear_bias("img_in", rl, d)?;
            match (spec.before_ref_tokens > 0, spec.after_ref_tokens > 0) {
                (true, false) => (Some(rp), None),
                (false, true) => (None, Some(rp)),
                (true, true) => (
                    Some(net.slice(rp, 1, 0, spec.before_ref_tokens)?),
                    Some(net.slice(rp, 1, spec.before_ref_tokens, spec.after_ref_tokens)?),
                ),
                (false, false) => (None, None),
            }
        }
        None => (None, None),
    };

    // 4. Single-stream sequence `[text | before_refs? | target | after_refs?]`.
    let mut parts = Vec::with_capacity(4);
    parts.push(fused_text);
    if let Some(bp) = before_proj {
        parts.push(bp);
    }
    parts.push(img_proj);
    if let Some(ap) = after_proj {
        parts.push(ap);
    }
    let mut hidden = net.concat(&parts, 1)?;

    // 5. 28 streamed GQA gated DiT blocks (`transformer_blocks.0..27`).
    for idx in 0..cfg.num_layers {
        hidden = net.block(idx, "transformer_blocks", |blk| {
            krea2_dit_block(blk, hidden, temb_mod, temb_mod_zero, cos, sin, spec, target_row_bias, cfg)
        })?;
    }

    // 6. Final layer on target image tokens (`scale = row 0`, `shift = row 1`).
    let img_hidden = net.slice(hidden, 1, spec.target_start(), spec.img_tokens)?;
    let fl = net.sub("final_layer");
    let fl_table = fl.weight_tensor("scale_shift_table", &[2, d], dtype)?;
    let temb_row = fl.reshape(temb, [1, d])?;
    let fl_mod = fl.add(fl.concat(&[temb_row, temb_row], 0)?, fl_table)?;
    let fl_scale = fl.slice(fl_mod, 0, 0, 1)?;
    let fl_shift = fl.slice(fl_mod, 0, 1, 1)?;
    let modulated = zero_centered_rmsnorm_adaln(&fl, "norm", img_hidden, fl_shift, fl_scale, cfg.eps)?;
    fl.linear_bias("linear", modulated, cfg.out_channels)
}

/// Complete single-recording Krea 2 forward (`text_fusion` + `txt_in` + `krea2_step_forward`),
/// used for single-source 430-tensor manifest derivation and end-to-end parity verification.
#[allow(clippy::too_many_arguments)]
pub fn krea2_full_forward<'p>(
    net: &Net<'p>,
    cfg: &Krea2Config,
    spec: &Krea2StepSpec,
    latent: Value<'p>,
    encoder_hidden_states: Value<'p>,
    t_sin: Value<'p>,
    cos: Value<'p>,
    sin: Value<'p>,
    t_zero_sin: Option<Value<'p>>,
    channel_control: Option<Value<'p>>,
    ref_latents: Option<Value<'p>>,
    target_row_bias: Option<Value<'p>>,
) -> AuthorResult<Value<'p>> {
    let fused_text = krea2_text_fusion_forward(net, cfg, encoder_hidden_states)?;
    krea2_step_forward(
        net, cfg, spec, latent, fused_text, t_sin, cos, sin, t_zero_sin, channel_control,
        ref_latents, target_row_bias,
    )
}

// ============================================================================
// Graph Recorders, Single-Source 430-Tensor Manifest Derivation & Synthetics
// ============================================================================

/// Record [`krea2_text_fusion_forward`] into an immutable [`OpGraph`].
pub fn record_krea2_text_fusion_graph(
    cfg: &Krea2Config,
    text_tokens: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [(
        "encoder_hidden_states",
        TensorDesc::contiguous(vec![1, text_tokens, cfg.text_num_layers, cfg.text_dim], dtype),
    )];
    Net::record(&descs, resolver, |net, ins| {
        krea2_text_fusion_forward(net, cfg, ins[0])
    })
}

/// Record [`krea2_step_forward`] into an immutable [`OpGraph`].
pub fn record_krea2_step_graph(
    cfg: &Krea2Config,
    spec: &Krea2StepSpec,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let lat_c = if spec.channel_control_channels > 0 {
        cfg.in_channels
    } else {
        spec.control_in_channels.unwrap_or(cfg.in_channels)
    };
    let (total_seq, half_hd) = (spec.total_seq_len(), cfg.head_dim / 2);
    let mut descs = vec![
        ("latent", TensorDesc::contiguous(vec![1, spec.img_tokens, lat_c], dtype)),
        ("fused_text", TensorDesc::contiguous(vec![1, spec.text_tokens, cfg.dim], dtype)),
        ("t_sin", TensorDesc::contiguous(vec![1, 1, cfg.timestep_embed_dim], dtype)),
        ("cos", TensorDesc::contiguous(vec![total_seq, half_hd], DType::F32)),
        ("sin", TensorDesc::contiguous(vec![total_seq, half_hd], DType::F32)),
    ];
    if spec.after_refs_zero_timestep {
        descs.push(("t_zero_sin", TensorDesc::contiguous(vec![1, 1, cfg.timestep_embed_dim], dtype)));
    }
    if spec.channel_control_channels > 0 {
        descs.push((
            "channel_control",
            TensorDesc::contiguous(vec![1, spec.img_tokens, spec.channel_control_channels], dtype),
        ));
    }
    let total_refs = spec.total_ref_tokens();
    if total_refs > 0 {
        descs.push(("ref_latents", TensorDesc::contiguous(vec![1, total_refs, cfg.in_channels], dtype)));
    }
    if spec.needs_target_row_bias_input() {
        descs.push(("target_row_bias", TensorDesc::contiguous(vec![1, 1, 1, total_seq], DType::F32)));
    }

    Net::record(&descs, resolver, |net, ins| {
        let mut cursor = 5usize;
        let t_zero = spec.after_refs_zero_timestep.then(|| { let v = ins[cursor]; cursor += 1; v });
        let ch_ctrl = (spec.channel_control_channels > 0).then(|| { let v = ins[cursor]; cursor += 1; v });
        let ref_lat = (total_refs > 0).then(|| { let v = ins[cursor]; cursor += 1; v });
        let row_bias = spec.needs_target_row_bias_input().then(|| ins[cursor]);
        krea2_step_forward(
            net, cfg, spec, ins[0], ins[1], ins[2], ins[3], ins[4], t_zero, ch_ctrl, ref_lat, row_bias,
        )
    })
}

/// Record [`krea2_full_forward`] into an immutable [`OpGraph`].
pub fn record_krea2_full_graph(
    cfg: &Krea2Config,
    spec: &Krea2StepSpec,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let lat_c = if spec.channel_control_channels > 0 {
        cfg.in_channels
    } else {
        spec.control_in_channels.unwrap_or(cfg.in_channels)
    };
    let (total_seq, half_hd) = (spec.total_seq_len(), cfg.head_dim / 2);
    let mut descs = vec![
        ("latent", TensorDesc::contiguous(vec![1, spec.img_tokens, lat_c], dtype)),
        (
            "encoder_hidden_states",
            TensorDesc::contiguous(vec![1, spec.text_tokens, cfg.text_num_layers, cfg.text_dim], dtype),
        ),
        ("t_sin", TensorDesc::contiguous(vec![1, 1, cfg.timestep_embed_dim], dtype)),
        ("cos", TensorDesc::contiguous(vec![total_seq, half_hd], DType::F32)),
        ("sin", TensorDesc::contiguous(vec![total_seq, half_hd], DType::F32)),
    ];
    if spec.after_refs_zero_timestep {
        descs.push(("t_zero_sin", TensorDesc::contiguous(vec![1, 1, cfg.timestep_embed_dim], dtype)));
    }
    if spec.channel_control_channels > 0 {
        descs.push((
            "channel_control",
            TensorDesc::contiguous(vec![1, spec.img_tokens, spec.channel_control_channels], dtype),
        ));
    }
    let total_refs = spec.total_ref_tokens();
    if total_refs > 0 {
        descs.push(("ref_latents", TensorDesc::contiguous(vec![1, total_refs, cfg.in_channels], dtype)));
    }
    if spec.needs_target_row_bias_input() {
        descs.push(("target_row_bias", TensorDesc::contiguous(vec![1, 1, 1, total_seq], DType::F32)));
    }

    Net::record(&descs, resolver, |net, ins| {
        let mut cursor = 5usize;
        let t_zero = spec.after_refs_zero_timestep.then(|| { let v = ins[cursor]; cursor += 1; v });
        let ch_ctrl = (spec.channel_control_channels > 0).then(|| { let v = ins[cursor]; cursor += 1; v });
        let ref_lat = (total_refs > 0).then(|| { let v = ins[cursor]; cursor += 1; v });
        let row_bias = spec.needs_target_row_bias_input().then(|| ins[cursor]);
        krea2_full_forward(
            net, cfg, spec, ins[0], ins[1], ins[2], ins[3], ins[4], t_zero, ch_ctrl, ref_lat, row_bias,
        )
    })
}

struct ManifestProbeResolver;
impl WeightResolver for ManifestProbeResolver {
    fn resolve(&self, _slot: &str, _key: &str) -> AuthorResult<WeightMeta> {
        Ok(WeightMeta::new(2, WeightEncoding::Bf16))
    }
    fn contains(&self, _slot: &str, _key: &str) -> bool {
        true
    }
}

/// Derive exact `(ExpectedTensor, BlockGroupSpec)` (430 tensors: 66 pinned + 28 × 13 streamed)
/// directly from ONE recording of [`krea2_full_forward`].
pub fn derive_manifest_from_author_forward(
    cfg: &Krea2Config,
) -> Result<(Vec<ExpectedTensor>, Vec<BlockGroupSpec>)> {
    cfg.validate()?;
    let spec = Krea2StepSpec::base(1, 1);
    let graph = record_krea2_full_graph(cfg, &spec, DType::Bf16, &ManifestProbeResolver)
        .map_err(|e| Error::Config(e.to_string()))?;

    let (mut shapes, mut keys, mut seen) = (BTreeMap::new(), Vec::new(), BTreeSet::new());
    let mut record = |key: &str, shape: Vec<u64>| {
        if seen.insert(key.to_owned()) {
            keys.push(key.to_owned());
            shapes.insert(key.to_owned(), shape);
        }
    };
    for node in &graph.nodes {
        match &node.op {
            OpKind::Linear { in_features, out_features, weight, bias } => {
                record(&weight.key, vec![*out_features as u64, *in_features as u64]);
                if let Some(b) = bias {
                    record(&b.key, vec![*out_features as u64]);
                }
            }
            OpKind::WeightConst { weight } => {
                let desc = graph.value_desc(node.outputs[0]).expect("WeightConst output desc");
                let shape: Vec<u64> = desc.shape.iter().map(|&d| d as u64).collect();
                record(&weight.key, shape);
            }
            _ => {}
        }
    }

    let expected_tensors = keys
        .into_iter()
        .map(|key| ExpectedTensor {
            shape: shapes.remove(&key).expect("shape recorded"),
            quantizable: krea2_tensor_lane(QuantLane::Int8ConvRot, &key) != QuantLane::Bf16,
            optional: false,
            key,
        })
        .collect();

    let mut block_groups = Vec::with_capacity(1 + graph.blocks.len());
    block_groups.push(BlockGroupSpec {
        name: "pinned_shared".to_owned(),
        kind: BlockGroupKind::PinnedShared,
        tensor_keys: graph.pinned_weights.iter().map(|w| w.key.clone()).collect(),
        stage_only: false,
    });
    for blk in &graph.blocks {
        block_groups.push(BlockGroupSpec {
            name: blk.name.strip_prefix("model:").unwrap_or(&blk.name).to_owned(),
            kind: BlockGroupKind::StreamedBlock,
            tensor_keys: blk.weights.iter().map(|w| w.key.clone()).collect(),
            stage_only: false,
        });
    }
    Ok((expected_tensors, block_groups))
}

/// Deterministic synthetic weight values for one declared tensor index/key.
pub(crate) fn synthetic_tensor_values(key: &str, t_idx: usize, numel: usize, seed: u64) -> Vec<f32> {
    let is_zero_center_norm = key.contains(".norm") && key.ends_with(".weight");
    (0..numel)
        .map(|i| {
            let h = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add((t_idx as u64 + 1).wrapping_mul(1442695040888963407))
                .wrapping_add((i as u64).wrapping_mul(2654435761));
            let centered = (((h >> 16) % 199) as f32 - 99.0) * 0.0025;
            if is_zero_center_norm {
                centered * 0.4
            } else {
                centered
            }
        })
        .collect()
}

/// Populate deterministic synthetic weights for [`krea2_full_forward`] into `resolver` + `backend`.
pub fn populate_synthetic_krea2_weights(
    cfg: &Krea2Config,
    seed: u64,
    dtype: DType,
    backend: &mut LiveExecBackend,
) -> Result<MemoryWeightResolver> {
    let (tensors, _) = derive_manifest_from_author_forward(cfg)?;
    let encoding = match dtype {
        DType::F32 => WeightEncoding::F32,
        DType::Fp16 => WeightEncoding::F16,
        DType::Bf16 => WeightEncoding::Bf16,
        other => return Err(Error::Config(format!("unsupported synthetic dtype {other}"))),
    };
    let mut resolver = MemoryWeightResolver::new();
    for (t_idx, exp) in tensors.iter().enumerate() {
        let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
        let vals = synthetic_tensor_values(&exp.key, t_idx, shape.iter().product(), seed);
        resolver
            .insert_shaped("model", &exp.key, shape, encoding)
            .map_err(|e| Error::Config(e.to_string()))?;
        let bytes = encode_f32_slice(&vals, dtype).map_err(|e| Error::Config(e.to_string()))?;
        backend.insert_weight_bytes("model", &exp.key, bytes);
    }
    Ok(resolver)
}
