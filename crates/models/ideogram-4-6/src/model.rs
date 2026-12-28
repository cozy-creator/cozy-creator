//! Pure Ideogram 4.6 dev DiT mathematics (9.282B params; 529 canonical Diffusers split tensors
//! or 461 Comfy fused tensors) authored strictly on `strassen::prelude::*` (`Ops<'g>`, `Value<'g>`,
//! `Mod`, `Norm::rms`, `Norm::LAYER`, `Rows::PerBatch`, `GateMode::Tanh`, `DenseAttention`).
//!
//! Uses fused IEEE-754 F32 AdaLN (`blk.modulate`), exact IEEE-754 F32 tanh residual gating
//! (`blk.gate_residual(..., GateMode::Tanh)`), consecutive Q/K/V and SwiGLU projections for
//! INT8 Hadamard-quantize reuse, in-graph `WeightConst` modality indicators, on-device F32
//! 2×2 output denorm/unpatchify & 4×4 reference norm/patchify, and single-source manifest
//! derivation via `derive_manifest_from_graph`.

#![forbid(unsafe_code)]

#[cfg(test)]
use strassen::author::{ProbeWeightResolver, WeightResolver, derive_manifest_from_graph};
use strassen::diffusion::quantize_bf16;
#[cfg(test)]
use strassen::exec::OpGraph;
#[cfg(test)]
use strassen::manifest::WeightManifest;
use strassen::prelude::*;

#[cfg(test)]
use crate::config::is_quantizable_block_linear;
use crate::config::{
    IDEOGRAM46_IMAGE_POSITION_OFFSET, IDEOGRAM46_LATENT_SCALE, IDEOGRAM46_LATENT_SHIFT,
    IDEOGRAM46_PATCH_SIZE, IDEOGRAM46_REF_IN_CHANNELS, IDEOGRAM46_REF_PATCH_SIZE,
    IDEOGRAM46_VAE_CHANNELS, Ideogram46Config,
};

// ============================================================================
// Timestep Sinusoid & FP64 Interleaved 3D MRoPE Position IDs / Tables
// ============================================================================

/// Compute sin-first sinusoidal timestep embedding in FP32 matching `modeling_ideogram4_6.py:221-232`.
///
/// NOTE: Unlike `sinusoidal_timestep_embedding_f32` (which uses cos-first and denominator `half`),
/// Ideogram 4.6 uses **sin-first** `[sin, cos]` and denominator **`half - 1`**
/// (`ln(1e4) / (half - 1)`), with `t` scaled by `1e4` for `input_range = (0.0, 1.0)`.
pub fn ideogram46_sinusoidal_embedding_f32(t_unit: &[f32], dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let step = (10_000.0_f64.ln() / half.saturating_sub(1).max(1) as f64) as f32;
    let freqs: Vec<f32> = (0..half).map(|k| (k as f32 * -step).exp()).collect();
    let mut out = vec![0.0_f32; t_unit.len() * dim];
    for (row, &t) in out.chunks_exact_mut(dim.max(1)).zip(t_unit) {
        for (k, &freq) in freqs.iter().enumerate() {
            (row[k], row[half + k]) = (1e4 * t * freq).sin_cos();
        }
    }
    out
}

/// Build a `[1, dim]` sinusoidal timestep [`HostTensor`] in `dtype` (usually `DType::Bf16`).
///
/// The original gives its model `t` in the weights' type (`t = t.to(param_dtype)`, `modeling_ideogram4_6.py:358`). In BF16
/// that moves the later times by up to 0.002, which `1e4` makes 20 radians. The sampler's own times stay exact, as there.
pub fn ideogram46_sinusoidal_host_tensor(
    t_unit: f32,
    dim: usize,
    dtype: DType,
) -> Result<HostTensor> {
    let t = if dtype == DType::Bf16 { quantize_bf16(t_unit) } else { t_unit };
    let vals = ideogram46_sinusoidal_embedding_f32(&[t], dim);
    HostTensor::from_f32_as(&vals, [1, dim], dtype)
}

/// Build `(t, h, w)` position IDs for reference image grids anchored at `start_position = num_text`,
/// matching `pipeline_ideogram4_6.py::_reference_position_ids`.
pub fn ideogram46_reference_position_ids(
    ref_grids: &[(usize, usize)],
    start_position: i64,
) -> Vec<[i64; 3]> {
    if ref_grids.is_empty() {
        return Vec::new();
    }
    let total: usize = ref_grids.iter().map(|&(gh, gw)| gh * gw).sum();
    let mut positions = Vec::with_capacity(total);
    let mut next_start: i64 = 0;
    let mut min_coord = i64::MAX;

    for &(grid_h, grid_w) in ref_grids {
        let offset = next_start + 1;
        for r in 0..grid_h {
            for c in 0..grid_w {
                let p = [offset, (r as i64) + offset, (c as i64) + offset];
                min_coord = min_coord.min(p[0]).min(p[1]).min(p[2]);
                positions.push(p);
            }
        }
        next_start = offset + (grid_h.max(grid_w) as i64);
    }

    let shift = start_position - min_coord;
    for p in &mut positions {
        p[0] += shift;
        p[1] += shift;
        p[2] += shift;
    }
    positions
}

/// Build `(t, h, w)` position IDs for output image tokens (`grid_h x grid_w` row-major),
/// offset by `IDEOGRAM46_IMAGE_POSITION_OFFSET = 65536`.
pub fn ideogram46_output_position_ids(grid_h: usize, grid_w: usize) -> Vec<[i64; 3]> {
    let mut out = Vec::with_capacity(grid_h * grid_w);
    let off = IDEOGRAM46_IMAGE_POSITION_OFFSET;
    for r in 0..grid_h {
        for c in 0..grid_w {
            out.push([off, (r as i64) + off, (c as i64) + off]);
        }
    }
    out
}

/// Build the full single-stream `(t, h, w)` position ID sequence for
/// `[text (num_text) | ref_1..ref_k | output_image (grid_h * grid_w)]`.
pub fn ideogram46_sequence_position_ids(
    num_text: usize,
    ref_grids: &[(usize, usize)],
    grid_h: usize,
    grid_w: usize,
) -> Vec<[i64; 3]> {
    let ref_pos = ideogram46_reference_position_ids(ref_grids, num_text as i64);
    let img_pos = ideogram46_output_position_ids(grid_h, grid_w);
    let mut pos = Vec::with_capacity(num_text + ref_pos.len() + img_pos.len());
    for i in 0..num_text {
        let ii = i as i64;
        pos.push([ii, ii, ii]);
    }
    pos.extend(ref_pos);
    pos.extend(img_pos);
    pos
}

/// Compute exact FP64 interleaved 3D MRoPE `(cos, sin)` tables (`[seq_len, head_dim / 2]` FP32),
/// matching `modeling_ideogram4_6.py::Ideogram4_6MRoPE`.
///
/// Computed strictly in **FP64** (never BF16!) because output image positions start at `65536`:
/// - `inv_freq[i] = 1.0 / rope_theta.powf((2 * i) / head_dim)` for `i in 0..half`
/// - `freqs[0..half] = pos_t * inv_freq[0..half]`
/// - H-axis overwrites `idx = 1 + 3*k` for `k in 0..mrope_section[1]` (indices `1, 4, ..., 58`)
/// - W-axis overwrites `idx = 2 + 3*k` for `k in 0..mrope_section[2]` (indices `2, 5, ..., 59`)
/// - T-axis keeps `0, 3, ..., 57` AND `60..half`.
pub fn ideogram46_compute_mrope_cos_sin(
    positions: &[[i64; 3]],
    head_dim: usize,
    rope_theta: f64,
    mrope_section: [usize; 3],
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0_f64 / rope_theta.powf(((2 * i) as f64) / (head_dim as f64)))
        .collect();

    let seq_len = positions.len();
    let mut cos = vec![0.0_f32; seq_len * half];
    let mut sin = vec![0.0_f32; seq_len * half];
    let mut angles = vec![0.0_f64; half];

    for (s, &[pt, ph, pw]) in positions.iter().enumerate() {
        let base = s * half;
        let (pt_f, ph_f, pw_f) = (pt as f64, ph as f64, pw as f64);

        for i in 0..half {
            angles[i] = pt_f * inv_freq[i];
        }
        for k in 0..mrope_section[1] {
            let idx = 1 + 3 * k;
            if idx < half {
                angles[idx] = ph_f * inv_freq[idx];
            }
        }
        for k in 0..mrope_section[2] {
            let idx = 2 + 3 * k;
            if idx < half {
                angles[idx] = pw_f * inv_freq[idx];
            }
        }
        for i in 0..half {
            cos[base + i] = angles[i].cos() as f32;
            sin[base + i] = angles[i].sin() as f32;
        }
    }
    (cos, sin)
}

/// Build FP32 `(cos, sin)` [`HostTensor`] pair (`[seq_len, head_dim / 2]`) ready for `req.import`.
pub fn ideogram46_rope_host_tensors(
    cfg: &Ideogram46Config,
    positions: &[[i64; 3]],
) -> Result<(HostTensor, HostTensor)> {
    let half = cfg.head_dim() / 2;
    let (cos, sin) = ideogram46_compute_mrope_cos_sin(
        positions,
        cfg.head_dim(),
        cfg.rope_theta,
        cfg.mrope_section,
    );
    Ok((
        HostTensor::from_f32(&cos, [positions.len(), half])?,
        HostTensor::from_f32(&sin, [positions.len(), half])?,
    ))
}

// ============================================================================
// Latent Patchification / Normalization (On-Device `Ops` + Scalar CPU Reference)
// ============================================================================

/// Build the tiny `[1, 128]` FP32 `(shift, scale, inv_scale)` [`HostTensor`] constants backing
/// [`ideogram46_tokens_to_latent_nchw_ops`] and [`ideogram46_latent_nchw_to_ref_tokens_ops`].
pub fn ideogram46_latent_norm_host_tensors() -> Result<(HostTensor, HostTensor, HostTensor)> {
    let inv_scale: Vec<f32> = IDEOGRAM46_LATENT_SCALE.iter().map(|&s| 1.0 / s).collect();
    Ok((
        HostTensor::from_f32(&IDEOGRAM46_LATENT_SHIFT, [1, 128])?,
        HostTensor::from_f32(&IDEOGRAM46_LATENT_SCALE, [1, 128])?,
        HostTensor::from_f32(&inv_scale, [1, 128])?,
    ))
}

/// Denormalize Ideogram 4.6 output tokens (`[1, grid_h * grid_w, 128]` or `[grid_h * grid_w, 128]`
/// in `(ph=2, pw=2, C=32)` order) in strict FP32 and unpatchify directly to raw Flux2 KL VAE
/// latent NCHW `[1, 32, grid_h * 2, grid_w * 2]` in `DType::F32` (ZERO Flux2 BN round-trip and
/// ZERO BF16 mantissa crushing before FP16 VAE decode).
pub fn ideogram46_tokens_to_latent_nchw_ops<'g>(
    ops: &Ops<'g>,
    tokens: Value<'g>,
    shift: Value<'g>,
    scale: Value<'g>,
    grid_h: usize,
    grid_w: usize,
) -> Result<Value<'g>> {
    let p = IDEOGRAM46_PATCH_SIZE;
    let c_ae = IDEOGRAM46_VAE_CHANNELS;
    let packed_c = p * p * c_ae; // 128
    let num_tok = grid_h * grid_w;
    let t_shape = ops.shape(tokens)?;
    let valid_shape =
        t_shape.as_slice() == [1, num_tok, packed_c] || t_shape.as_slice() == [num_tok, packed_c];
    if !valid_shape || grid_h == 0 || grid_w == 0 {
        return Err(AuthorError::InvalidShape {
            op: "ideogram46_tokens_to_latent_nchw_ops".into(),
            detail: format!(
                "expected [1, {num_tok}, {packed_c}] or [{num_tok}, {packed_c}], got {t_shape:?}"
            ),
        });
    }
    let flat = ops.reshape(tokens, [num_tok, packed_c])?;
    let f32_tok = if ops.dtype(flat)? == DType::F32 {
        flat
    } else {
        ops.cast(flat, DType::F32)?
    };
    let sc = ops.expand(scale, &[num_tok, packed_c])?;
    let sh = ops.expand(shift, &[num_tok, packed_c])?;
    let denorm = ops.add(ops.mul(f32_tok, sc)?, sh)?;
    let r5 = ops.reshape(denorm, [grid_h, grid_w, p, p, c_ae])?;
    let p5 = ops.permute(r5, &[4, 0, 2, 1, 3])?;
    ops.reshape(p5, [1, c_ae, grid_h * p, grid_w * p])
}

/// Normalize raw Flux2 KL VAE latent NCHW `[1, 32, grid_h * 2, grid_w * 2]` in strict FP32
/// using Ideogram 4.6's 2×2 `(ph=2, pw=2, C=32)` `LATENT_SHIFT`/`LATENT_SCALE` and pack into
/// output-space FP32 tokens `[1, grid_h * grid_w, 128]` (exact inverse of
/// [`ideogram46_tokens_to_latent_nchw_ops`], providing same-grid `z_src` for `cr-767` RegionE).
pub(crate) fn ideogram46_latent_nchw_to_output_tokens_ops<'g>(
    ops: &Ops<'g>,
    raw_nchw: Value<'g>,
    shift: Value<'g>,
    inv_scale: Value<'g>,
) -> Result<Value<'g>> {
    let c_ae = IDEOGRAM46_VAE_CHANNELS;
    let p2 = IDEOGRAM46_PATCH_SIZE; // 2
    let shape = ops.shape(raw_nchw)?;
    let &[1, c, h_lat, w_lat] = shape.as_slice() else {
        return Err(AuthorError::InvalidShape {
            op: "ideogram46_latent_nchw_to_output_tokens_ops".into(),
            detail: format!("expected [1, {c_ae}, H_lat, W_lat], got {shape:?}"),
        });
    };
    if c != c_ae || h_lat == 0 || w_lat == 0 || !h_lat.is_multiple_of(p2) || !w_lat.is_multiple_of(p2)
    {
        return Err(AuthorError::InvalidShape {
            op: "ideogram46_latent_nchw_to_output_tokens_ops".into(),
            detail: format!(
                "expected [1, {c_ae}, H_lat, W_lat] with H_lat/W_lat positive multiples of {p2}, got {shape:?}"
            ),
        });
    }
    let f32_nchw = if ops.dtype(raw_nchw)? == DType::F32 {
        raw_nchw
    } else {
        ops.cast(raw_nchw, DType::F32)?
    };
    let (h2, w2) = (h_lat / p2, w_lat / p2);
    let n2 = h2 * w2;
    let packed2_c = p2 * p2 * c_ae; // 128
    let r6 = ops.reshape(f32_nchw, [1, c_ae, h2, p2, w2, p2])?;
    let p6 = ops.permute(r6, &[0, 2, 4, 3, 5, 1])?;
    let packed2 = ops.reshape(p6, [n2, packed2_c])?;
    let sh = ops.expand(shift, &[n2, packed2_c])?;
    let isc = ops.expand(inv_scale, &[n2, packed2_c])?;
    let normed2 = ops.mul(ops.subtract(packed2, sh)?, isc)?;
    ops.reshape(normed2, [1, n2, packed2_c])
}

/// Normalize raw Flux2 KL VAE posterior mean NCHW `[1, 32, latent_h, latent_w]` in strict FP32
/// using Ideogram 4.6's tiled 2×2 `(ph2, pw2, C=32)` `LATENT_SHIFT`/`LATENT_SCALE`, then pack
/// into 4×4 `(ph4, pw4, C=32)` BF16 reference tokens `[1, (latent_h/4) * (latent_w/4), 512]`.
pub fn ideogram46_latent_nchw_to_ref_tokens_ops<'g>(
    ops: &Ops<'g>,
    raw_nchw: Value<'g>,
    shift: Value<'g>,
    inv_scale: Value<'g>,
) -> Result<Value<'g>> {
    let c_ae = IDEOGRAM46_VAE_CHANNELS;
    let p2 = IDEOGRAM46_PATCH_SIZE; // 2
    let p4 = IDEOGRAM46_REF_PATCH_SIZE; // 4
    let shape = ops.shape(raw_nchw)?;
    let &[1, c, h_lat, w_lat] = shape.as_slice() else {
        return Err(AuthorError::InvalidShape {
            op: "ideogram46_latent_nchw_to_ref_tokens_ops".into(),
            detail: format!("expected [1, {c_ae}, H_lat, W_lat], got {shape:?}"),
        });
    };
    if c != c_ae || h_lat == 0 || w_lat == 0 || !h_lat.is_multiple_of(p4) || !w_lat.is_multiple_of(p4)
    {
        return Err(AuthorError::InvalidShape {
            op: "ideogram46_latent_nchw_to_ref_tokens_ops".into(),
            detail: format!(
                "expected [1, {c_ae}, H_lat, W_lat] with H_lat/W_lat positive multiples of {p4}, got {shape:?}"
            ),
        });
    }
    let f32_nchw = if ops.dtype(raw_nchw)? == DType::F32 {
        raw_nchw
    } else {
        ops.cast(raw_nchw, DType::F32)?
    };
    let (h2, w2) = (h_lat / p2, w_lat / p2);
    let n2 = h2 * w2;
    let packed2_c = p2 * p2 * c_ae; // 128

    // Step 1: Pack into 2x2 `(ph2, pw2, C)` and normalize in FP32.
    let r6 = ops.reshape(f32_nchw, [1, c_ae, h2, p2, w2, p2])?;
    let p6 = ops.permute(r6, &[0, 2, 4, 3, 5, 1])?;
    let packed2 = ops.reshape(p6, [n2, packed2_c])?;
    let sh = ops.expand(shift, &[n2, packed2_c])?;
    let isc = ops.expand(inv_scale, &[n2, packed2_c])?;
    let normed2 = ops.mul(ops.subtract(packed2, sh)?, isc)?;

    // Step 2: Unpack to `[h_lat, w_lat, C]`, then pack into 4x4 `(ph4, pw4, C)` `[1, gh*gw, 512]`.
    let u5 = ops.reshape(normed2, [h2, w2, p2, p2, c_ae])?;
    let up5 = ops.permute(u5, &[0, 2, 1, 3, 4])?;
    let hwc = ops.reshape(up5, [h_lat, w_lat, c_ae])?;
    let (gh, gw) = (h_lat / p4, w_lat / p4);
    let g5 = ops.reshape(hwc, [gh, p4, gw, p4, c_ae])?;
    let gp5 = ops.permute(g5, &[0, 2, 1, 3, 4])?;
    let ref_f32 = ops.reshape(gp5, [1, gh * gw, IDEOGRAM46_REF_IN_CHANNELS])?;
    ops.cast(ref_f32, DType::Bf16)
}

/// Scalar CPU reference denormalization + 2×2 `(ph, pw, C=32)` unpatchify to raw NCHW
/// `[1, 32, grid_h * 2, grid_w * 2]`.
pub fn ideogram46_unpatchify_denorm_f32(
    tokens_f32: &[f32],
    grid_h: usize,
    grid_w: usize,
) -> strassen::Result<Vec<f32>> {
    let p = IDEOGRAM46_PATCH_SIZE;
    let c_ae = IDEOGRAM46_VAE_CHANNELS;
    let packed_c = p * p * c_ae;
    let expected = grid_h * grid_w * packed_c;
    if tokens_f32.len() != expected {
        return Err(strassen::Error::Config(format!(
            "ideogram46_unpatchify_denorm_f32 length {} != expected {expected} ([{grid_h}x{grid_w}, {packed_c}])",
            tokens_f32.len()
        )));
    }
    let (h_lat, w_lat) = (grid_h * p, grid_w * p);
    let mut nchw = vec![0.0_f32; c_ae * h_lat * w_lat];
    for r in 0..grid_h {
        for col in 0..grid_w {
            let tok_base = (r * grid_w + col) * packed_c;
            for ph in 0..p {
                for pw in 0..p {
                    let slot_base = (ph * p + pw) * c_ae;
                    let (y, x) = (r * p + ph, col * p + pw);
                    for c in 0..c_ae {
                        let slot = slot_base + c;
                        nchw[(c * h_lat + y) * w_lat + x] = tokens_f32[tok_base + slot]
                            * IDEOGRAM46_LATENT_SCALE[slot]
                            + IDEOGRAM46_LATENT_SHIFT[slot];
                    }
                }
            }
        }
    }
    Ok(nchw)
}

/// Scalar CPU reference 2×2 normalization + 4×4 `(ph4, pw4, C=32)` reference patchification.
pub fn ideogram46_patchify_ref_norm_f32(
    raw_nchw_f32: &[f32],
    latent_h: usize,
    latent_w: usize,
) -> strassen::Result<(Vec<f32>, usize, usize)> {
    let c_ae = IDEOGRAM46_VAE_CHANNELS;
    let p_norm = IDEOGRAM46_PATCH_SIZE;
    let p_ref = IDEOGRAM46_REF_PATCH_SIZE;
    if latent_h == 0
        || latent_w == 0
        || !latent_h.is_multiple_of(p_ref)
        || !latent_w.is_multiple_of(p_ref)
    {
        return Err(strassen::Error::Config(format!(
            "ideogram46_patchify_ref_norm_f32 latent ({latent_h}x{latent_w}) must be positive multiples of {p_ref}"
        )));
    }
    let expected = c_ae * latent_h * latent_w;
    if raw_nchw_f32.len() != expected {
        return Err(strassen::Error::Config(format!(
            "ideogram46_patchify_ref_norm_f32 length {} != expected {expected}",
            raw_nchw_f32.len()
        )));
    }
    let (grid_h, grid_w) = (latent_h / p_ref, latent_w / p_ref);
    let mut out = vec![0.0_f32; grid_h * grid_w * IDEOGRAM46_REF_IN_CHANNELS];
    for r in 0..grid_h {
        for col in 0..grid_w {
            let tok_base = (r * grid_w + col) * IDEOGRAM46_REF_IN_CHANNELS;
            for ph in 0..p_ref {
                let y = r * p_ref + ph;
                let ny = y % p_norm;
                for pw in 0..p_ref {
                    let x = col * p_ref + pw;
                    let nx = x % p_norm;
                    let norm_base = (ny * p_norm + nx) * c_ae;
                    let out_base = tok_base + (ph * p_ref + pw) * c_ae;
                    for c in 0..c_ae {
                        let raw = raw_nchw_f32[(c * latent_h + y) * latent_w + x];
                        let nslot = norm_base + c;
                        out[out_base + c] =
                            (raw - IDEOGRAM46_LATENT_SHIFT[nslot]) / IDEOGRAM46_LATENT_SCALE[nslot];
                    }
                }
            }
        }
    }
    Ok((out, grid_h, grid_w))
}

// ============================================================================
// Pure Ideogram 4.6 DiT Forward Mathematics on `strassen::prelude::Ops`
// ============================================================================

fn normalize_rank3<'g>(ops: &Ops<'g>, x: Value<'g>, label: &str) -> Result<Value<'g>> {
    match ops.shape(x)?.as_slice() {
        &[s, d] => ops.reshape(x, [1, s, d]),
        &[_, _, _] => Ok(x),
        other => Err(AuthorError::InvalidShape {
            op: label.to_owned(),
            detail: format!("expected [S, D] or [B, S, D], got {other:?}"),
        }),
    }
}

fn expand_indicator<'g>(
    ops: &Ops<'g>,
    img_row: Value<'g>,
    ref_row: Value<'g>,
    b: usize,
    seq: usize,
    d: usize,
) -> Result<Value<'g>> {
    let sum = ops.reshape(ops.add(img_row, ref_row)?, [1, 1, d])?;
    ops.expand(sum, &[b, seq, d])
}

/// Precompute timestep-independent conditioning tokens (`[B, num_text + num_ref, emb_dim]`) with
/// per-modality indicator embeddings added directly from checkpoint weights:
/// - `text_ind = embed_image_indicator[0] + reference_latent_indicator[0]`
/// - `ref_ind  = embed_image_indicator[0] + reference_latent_indicator[1]`
///
/// Running this graph ONCE before denoising keeps `llm_cond_proj.weight` (`[4608, 53248]` ~468 MiB)
/// completely outside the per-step `pinned_shared` working set under a 6 GiB VRAM cap.
pub fn ideogram46_conditioning_forward<'g>(
    ops: &Ops<'g>,
    cfg: &Ideogram46Config,
    llm_features: Option<Value<'g>>,
    ref_latents: Option<Value<'g>>,
) -> Result<Value<'g>> {
    let d = cfg.emb_dim;
    let first = llm_features.or(ref_latents).ok_or_else(|| AuthorError::InvalidOp {
        op: "ideogram46_conditioning_forward".into(),
        detail: "requires at least one of llm_features or ref_latents".into(),
    })?;
    let act_dtype = ops.dtype(first)?;
    let img_tbl = ops.weight_tensor("embed_image_indicator.weight", &[2, d], act_dtype)?;
    let ref_tbl = ops.weight_tensor("reference_latent_indicator.weight", &[2, d], act_dtype)?;
    let img0 = ops.slice(img_tbl, 0, 0, 1)?;

    let txt_part = if let Some(raw_llm) = llm_features {
        let llm = normalize_rank3(ops, raw_llm, "ideogram46_llm_features")?;
        let shape = ops.shape(llm)?;
        let (b, num_text) = (shape[0], shape[1]);
        let normed = ops.rms_norm_weighted("llm_cond_norm", llm, cfg.llm_norm_eps)?;
        let proj = ops.linear_bias("llm_cond_proj", normed, d)?;
        let ref0 = ops.slice(ref_tbl, 0, 0, 1)?;
        let tag = expand_indicator(ops, img0, ref0, b, num_text, d)?;
        Some(ops.add(proj, tag)?)
    } else {
        None
    };

    let ref_part = if let Some(raw_refs) = ref_latents {
        let refs = normalize_rank3(ops, raw_refs, "ideogram46_ref_latents")?;
        let shape = ops.shape(refs)?;
        let (b, num_ref) = (shape[0], shape[1]);
        let proj = ops.linear_bias("ref_latent_proj", refs, d)?;
        let ref1 = ops.slice(ref_tbl, 0, 1, 1)?;
        let tag = expand_indicator(ops, img0, ref1, b, num_ref, d)?;
        Some(ops.add(proj, tag)?)
    } else {
        None
    };

    match (txt_part, ref_part) {
        (Some(t), Some(r)) => ops.concat(&[t, r], 1),
        (Some(t), None) => Ok(t),
        (None, Some(r)) => Ok(r),
        (None, None) => unreachable!("checked above"),
    }
}

/// One Ideogram 4.6 single-stream transformer block (`layers.{idx}`) with optional frozen
/// background KV (`kv_bg`, for pruned steps) or post-RoPE background KV capture
/// (`capture_bg = Some((cond_len, frozen_img_indices))`, for transition / mid-schedule refresh):
/// - `adaln_modulation (adaln_dim -> 4*D, bias)` -> `(scale_msa, gate_msa, scale_mlp, gate_mlp)`
/// - Fused F32 sandwich RMSNorm + `(1 + scale)` via `blk.modulate(..., Norm::rms(Plain(...)))`
/// - Consecutive split (`to_q/k/v` + `to_out.0`) OR fused (`qkv` + `o`) QKV with per-head Q/K
///   RMSNorm + `SplitHalf` 3D MRoPE (`interleaved = false`) + `DenseAttention::apply`
/// - Exact F32 `tanh(gate)` residual gating (`blk.gate_residual(..., GateMode::Tanh)`)
/// - Bias-free SwiGLU (`w2(silu(w1(x)) * w3(x))`) with post-norm `ffn_norm2`.
#[allow(clippy::too_many_arguments)]
fn ideogram46_block_inner<'g>(
    blk: &Ops<'g>,
    x: Value<'g>,
    adaln_input: Value<'g>,
    cos: Value<'g>,
    sin: Value<'g>,
    kv_bg: Option<(Value<'g>, Value<'g>)>,
    capture_bg: Option<(usize, Value<'g>)>,
    layer: usize,
    attention: &DenseAttention,
    cfg: &Ideogram46Config,
) -> Result<(Value<'g>, Option<(Value<'g>, Value<'g>)>)> {
    let x_shape = blk.shape(x)?;
    let (b, seq, d) = (x_shape[0], x_shape[1], cfg.emb_dim);
    let (heads, hd, ff) = (cfg.num_heads, cfg.head_dim(), cfg.intermediate_size);

    let mod_raw = blk.linear_bias("adaln_modulation", adaln_input, 4 * d)?;
    let scale_msa = blk.slice(mod_raw, 1, 0, d)?;
    let gate_msa = blk.slice(mod_raw, 1, d, d)?;
    let scale_mlp = blk.slice(mod_raw, 1, 2 * d, d)?;
    let gate_mlp = blk.slice(mod_raw, 1, 3 * d, d)?;

    // 1. Self-attention with fused F32 sandwich RMSNorm + exact F32 tanh residual gate.
    let attn_in = blk.modulate(
        x,
        &Mod {
            shift: None,
            scale: scale_msa,
            rows: Rows::PerBatch,
        },
        Norm::rms(NormWeight::Plain("attention_norm1")),
        cfg.norm_eps,
    )?;

    let attn = blk.sub("attention");
    let (q_lin, k_lin, v_lin) = if cfg.fused_qkv {
        let qkv = attn.linear("qkv", attn_in, 3 * d)?;
        (
            attn.slice(qkv, 2, 0, d)?,
            attn.slice(qkv, 2, d, d)?,
            attn.slice(qkv, 2, 2 * d, d)?,
        )
    } else {
        (
            attn.linear("to_q", attn_in, d)?,
            attn.linear("to_k", attn_in, d)?,
            attn.linear("to_v", attn_in, d)?,
        )
    };
    let (q_raw, k_raw, v_raw) = (
        attn.reshape(q_lin, [b, seq, heads, hd])?,
        attn.reshape(k_lin, [b, seq, heads, hd])?,
        attn.reshape(v_lin, [b, seq, heads, hd])?,
    );
    let (q, k) =
        attn.qk_norm_rope_named(q_raw, k_raw, cos, sin, "norm_q", "norm_k", cfg.norm_eps, false)?;
    let captured_bg = match capture_bg {
        Some((cond_len, frozen_idx)) => {
            let num_img = seq.checked_sub(cond_len).ok_or_else(|| AuthorError::InvalidShape {
                op: "ideogram46_block_capture_bg_kv".into(),
                detail: format!("cond_len ({cond_len}) exceeds sequence length ({seq})"),
            })?;
            let k_img = attn.slice(k, 1, cond_len, num_img)?;
            let v_img = attn.slice(v_raw, 1, cond_len, num_img)?;
            let k_bg = attn.gather_rows(k_img, frozen_idx, 1)?;
            let v_bg = attn.gather_rows(v_img, frozen_idx, 1)?;
            Some((k_bg, v_bg))
        }
        None => None,
    };
    let attended = match kv_bg {
        Some((k_bg, v_bg)) if attn.shape(k_bg)?[1] > 0 => {
            attention.apply(&attn, layer, q, &[(k, v_raw), (k_bg, v_bg)])?
        }
        _ => attention.apply(&attn, layer, q, &[(k, v_raw)])?,
    };
    let attn_flat = attn.reshape(attended, [b, seq, d])?;
    let attn_out = if cfg.fused_qkv {
        attn.linear("o", attn_flat, d)?
    } else {
        attn.sub("to_out").linear("0", attn_flat, d)?
    };
    let attn_post = blk.rms_norm_weighted("attention_norm2", attn_out, cfg.norm_eps)?;
    let x_mid = blk.gate_residual(x, attn_post, gate_msa, Rows::PerBatch, GateMode::Tanh)?;

    // 2. SwiGLU FFN with fused F32 sandwich RMSNorm + exact F32 tanh residual gate.
    let ffn_in = blk.modulate(
        x_mid,
        &Mod {
            shift: None,
            scale: scale_mlp,
            rows: Rows::PerBatch,
        },
        Norm::rms(NormWeight::Plain("ffn_norm1")),
        cfg.norm_eps,
    )?;
    let ff_net = blk.sub("feed_forward");
    let w1 = ff_net.linear("w1", ffn_in, ff)?;
    let w3 = ff_net.linear("w3", ffn_in, ff)?;
    let ffn_out = ff_net.linear("w2", ff_net.silu_mul(w1, w3)?, d)?;
    let ffn_post = blk.rms_norm_weighted("ffn_norm2", ffn_out, cfg.norm_eps)?;
    let x_out = blk.gate_residual(x_mid, ffn_post, gate_mlp, Rows::PerBatch, GateMode::Tanh)?;
    Ok((x_out, captured_bg))
}

/// Final projection with **double `silu`** (`modeling_ideogram4_6.py:256-266, 381, 405`):
/// `scale = final_layer.adaln_modulation(silu(adaln_input))` followed by fused F32
/// `linear(LayerNorm(no_affine, 1e-6)(h_img) * (1 + scale))`.
pub fn ideogram46_final_layer_forward<'g>(
    ops: &Ops<'g>,
    cfg: &Ideogram46Config,
    h_img: Value<'g>,
    adaln_input: Value<'g>,
) -> Result<Value<'g>> {
    let fl = ops.sub("final_layer");
    let c_silu = fl.silu(adaln_input)?;
    let scale = fl.linear_bias("adaln_modulation", c_silu, cfg.emb_dim)?;
    let modulated = fl.modulate(
        h_img,
        &Mod {
            shift: None,
            scale,
            rows: Rows::PerBatch,
        },
        Norm::LAYER,
        cfg.final_norm_eps,
    )?;
    fl.linear_bias("linear", modulated, cfg.in_channels)
}

/// Per-step Ideogram 4.6 input + timestep prologue returning `[x0, adaln_input]`, where
/// `x0: [B, cond_len + num_img, D]` and `adaln_input: [B, adaln_dim]`.
pub(crate) fn ideogram46_step_embed<'g>(
    ops: &Ops<'g>,
    cfg: &Ideogram46Config,
    image_tokens: Value<'g>,
    cond_tokens: Value<'g>,
    t_sin: Value<'g>,
) -> Result<Vec<Value<'g>>> {
    let act_dtype = ops.dtype(cond_tokens)?;
    let img_in = if ops.dtype(image_tokens)? == act_dtype {
        image_tokens
    } else {
        ops.cast(image_tokens, act_dtype)?
    };
    let img_shape = ops.shape(img_in)?;
    let (b, num_img) = (img_shape[0], img_shape[1]);
    let d = cfg.emb_dim;

    let te = ops.sub("t_embedding");
    let t_h = te.silu(te.linear_bias("mlp_in", t_sin, d)?)?;
    let t_cond = te.linear_bias("mlp_out", t_h, d)?;
    let adaln_input = ops.silu(ops.linear_bias("adaln_proj", t_cond, cfg.adaln_dim)?)?;

    let img_tbl = ops.weight_tensor("embed_image_indicator.weight", &[2, d], act_dtype)?;
    let ref_tbl = ops.weight_tensor("reference_latent_indicator.weight", &[2, d], act_dtype)?;
    let img1 = ops.slice(img_tbl, 0, 1, 1)?;
    let ref0 = ops.slice(ref_tbl, 0, 0, 1)?;
    let img_tag = expand_indicator(ops, img1, ref0, b, num_img, d)?;
    let img_proj = ops.add(ops.linear_bias("input_proj", img_in, d)?, img_tag)?;

    let x0 = ops.concat(&[cond_tokens, img_proj], 1)?;
    Ok(vec![x0, adaln_input])
}

/// Single-block full-canvas Ideogram 4.6 pass capturing post-RoPE frozen background `(k_bg, v_bg)`
/// at `frozen_img_indices: [N_frozen] I32` (indexed within the image tail starting at `cond_len`)
/// for `cr-767` RegionE transition and mid-schedule refresh steps. Returns `[x_next, k_bg, v_bg]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ideogram46_step_block_capture_bg_kv<'g>(
    ops: &Ops<'g>,
    idx: usize,
    x: Value<'g>,
    adaln_input: Value<'g>,
    cos: Value<'g>,
    sin: Value<'g>,
    cond_len: usize,
    frozen_img_indices: Value<'g>,
    attention: &DenseAttention,
    cfg: &Ideogram46Config,
) -> Result<Vec<Value<'g>>> {
    ops.block(idx, "layers", |blk| {
        let (x_next, captured) = ideogram46_block_inner(
            blk,
            x,
            adaln_input,
            cos,
            sin,
            None,
            Some((cond_len, frozen_img_indices)),
            idx,
            attention,
            cfg,
        )?;
        let (k_bg, v_bg) = captured.expect("capture_bg always returns (k_bg, v_bg)");
        Ok(vec![x_next, k_bg, v_bg])
    })
}

/// Final projection fused with Ideogram 4.6's exact FP32 increasing-time Euler velocity update
/// `x_f32_prev + v_pred_f32 * dt_f32` (`dt = t_next - t > 0`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ideogram46_step_out_and_euler<'g>(
    ops: &Ops<'g>,
    cfg: &Ideogram46Config,
    x_f32_prev: Value<'g>,
    h_seq: Value<'g>,
    cond_len: usize,
    adaln_input: Value<'g>,
    dt_f32: Value<'g>,
) -> Result<Value<'g>> {
    let num_img = ops.shape(x_f32_prev)?[1];
    let h_img = ops.slice(h_seq, 1, cond_len, num_img)?;
    let v_pred = ideogram46_final_layer_forward(ops, cfg, h_img, adaln_input)?;
    let v_f32 = if ops.dtype(v_pred)? == DType::F32 {
        v_pred
    } else {
        ops.cast(v_pred, DType::F32)?
    };
    let delta = ops.scale_by(v_f32, dt_f32)?;
    ops.add(x_f32_prev, delta)
}

/// Per-step Ideogram 4.6 denoising forward consuming precomputed `cond_tokens` (`[B, cond_len, D]`):
/// timestep MLP + `adaln_proj` + `input_proj` + output indicator (`img[1] + ref[0]`) +
/// 34 single-stream blocks + double-SiLU final head.
#[allow(clippy::too_many_arguments)]
pub fn ideogram46_step_forward<'g>(
    ops: &Ops<'g>,
    cfg: &Ideogram46Config,
    image_tokens: Value<'g>,
    cond_tokens: Value<'g>,
    t_sin: Value<'g>,
    cos: Value<'g>,
    sin: Value<'g>,
    attention: &DenseAttention,
) -> Result<Value<'g>> {
    ideogram46_step_forward_with_bg_kv(
        ops,
        cfg,
        image_tokens,
        cond_tokens,
        t_sin,
        cos,
        sin,
        &[],
        attention,
    )
}

/// Whole-graph RegionE pruned Ideogram 4.6 denoising step executing Q/K/V, AdaLN, and SwiGLU FFN
/// ONLY on `[cond_tokens | active_img_tokens]` (`cond_len + K_bucket` rows) while attending over
/// `[K_cond, K_active, K_bg_frozen]` and `[V_cond, V_active, V_bg_frozen]` at every block
/// (`cr-767`). When `bg_kv` is empty, records the exact bit-identical full-canvas step graph.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ideogram46_step_forward_with_bg_kv<'g>(
    ops: &Ops<'g>,
    cfg: &Ideogram46Config,
    image_tokens: Value<'g>,
    cond_tokens: Value<'g>,
    t_sin: Value<'g>,
    cos: Value<'g>,
    sin: Value<'g>,
    bg_kv: &[(Value<'g>, Value<'g>)],
    attention: &DenseAttention,
) -> Result<Value<'g>> {
    if !bg_kv.is_empty() && bg_kv.len() != cfg.num_layers {
        return Err(AuthorError::InvalidShape {
            op: "ideogram46_step_forward_with_bg_kv".into(),
            detail: format!(
                "bg_kv len ({}) must be 0 or match num_layers ({})",
                bg_kv.len(),
                cfg.num_layers
            ),
        });
    }
    let cond_len = ops.shape(cond_tokens)?[1];
    let num_img = ops.shape(image_tokens)?[1];
    let embedded = ideogram46_step_embed(ops, cfg, image_tokens, cond_tokens, t_sin)?;
    let (mut x, adaln_input) = (embedded[0], embedded[1]);
    for idx in 0..cfg.num_layers {
        let kv_bg = bg_kv.get(idx).copied();
        x = ops.block(idx, "layers", |blk| {
            ideogram46_block_inner(blk, x, adaln_input, cos, sin, kv_bg, None, idx, attention, cfg)
                .map(|(h, _)| h)
        })?;
    }
    let h_img = ops.slice(x, 1, cond_len, num_img)?;
    ideogram46_final_layer_forward(ops, cfg, h_img, adaln_input)
}

/// Complete single-recording Ideogram 4.6 forward combining conditioning projection and step pass.
#[allow(clippy::too_many_arguments)]
pub fn ideogram46_full_forward<'g>(
    ops: &Ops<'g>,
    cfg: &Ideogram46Config,
    image_tokens: Value<'g>,
    llm_features: Option<Value<'g>>,
    ref_latents: Option<Value<'g>>,
    t_sin: Value<'g>,
    cos: Value<'g>,
    sin: Value<'g>,
    attention: &DenseAttention,
) -> Result<Value<'g>> {
    let cond = ideogram46_conditioning_forward(ops, cfg, llm_features, ref_latents)?;
    ideogram46_step_forward(ops, cfg, image_tokens, cond, t_sin, cos, sin, attention)
}

// ============================================================================
// Graph Recorders & Single-Source-of-Truth Manifest Derivation
// ============================================================================

/// Record [`ideogram46_step_forward`] into an immutable [`OpGraph`].
#[cfg(test)]
pub fn record_ideogram46_step_graph(
    cfg: &Ideogram46Config,
    batch: usize,
    cond_len: usize,
    num_img: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> Result<OpGraph> {
    let half_hd = cfg.head_dim() / 2;
    let total_seq = cond_len + num_img;
    let attention = DenseAttention::from_policy(strassen::adapter::AttentionPolicy::default());
    let descs = [
        ("image_tokens", TensorDesc::contiguous(vec![batch, num_img, cfg.in_channels], dtype)),
        ("cond_tokens", TensorDesc::contiguous(vec![batch, cond_len, cfg.emb_dim], dtype)),
        ("t_sin", TensorDesc::contiguous(vec![batch, cfg.emb_dim], dtype)),
        ("cos", TensorDesc::contiguous(vec![total_seq, half_hd], DType::F32)),
        ("sin", TensorDesc::contiguous(vec![total_seq, half_hd], DType::F32)),
    ];
    Ops::record(&descs, resolver, |ops, ins| {
        ideogram46_step_forward(ops, cfg, ins[0], ins[1], ins[2], ins[3], ins[4], &attention)
    })
}

/// Record [`ideogram46_full_forward`] into an immutable [`OpGraph`].
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn record_ideogram46_full_graph(
    cfg: &Ideogram46Config,
    batch: usize,
    num_text: usize,
    num_ref: usize,
    num_img: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> Result<OpGraph> {
    let half_hd = cfg.head_dim() / 2;
    let total_seq = num_text + num_ref + num_img;
    let attention = DenseAttention::from_policy(strassen::adapter::AttentionPolicy::default());
    let mut descs = vec![
        ("image_tokens", TensorDesc::contiguous(vec![batch, num_img, cfg.in_channels], dtype)),
        ("t_sin", TensorDesc::contiguous(vec![batch, cfg.emb_dim], dtype)),
        ("cos", TensorDesc::contiguous(vec![total_seq, half_hd], DType::F32)),
        ("sin", TensorDesc::contiguous(vec![total_seq, half_hd], DType::F32)),
    ];
    if num_text > 0 {
        descs.push((
            "llm_features",
            TensorDesc::contiguous(vec![batch, num_text, cfg.llm_features_dim], dtype),
        ));
    }
    if num_ref > 0 {
        descs.push((
            "ref_latents",
            TensorDesc::contiguous(vec![batch, num_ref, cfg.ref_in_channels], dtype),
        ));
    }
    Ops::record(&descs, resolver, |ops, ins| {
        let mut cursor = 4usize;
        let llm = (num_text > 0).then(|| {
            let v = ins[cursor];
            cursor += 1;
            v
        });
        let refs = (num_ref > 0).then(|| ins[cursor]);
        ideogram46_full_forward(ops, cfg, ins[0], llm, refs, ins[1], ins[2], ins[3], &attention)
    })
}

/// Derive Ideogram 4.6's canonical [`WeightManifest`] (`529` split or `461` fused tensors +
/// `1 + 34` block groups) directly from ONE recording of [`ideogram46_full_forward`].
#[cfg(test)]
pub fn derive_manifest_from_author_forward(
    cfg: &Ideogram46Config,
) -> strassen::Result<WeightManifest> {
    cfg.validate()?;
    let graph = record_ideogram46_full_graph(cfg, 1, 1, 1, 1, DType::Bf16, &ProbeWeightResolver)
        .map_err(|e| strassen::Error::Config(e.to_string()))?;
    derive_manifest_from_graph(&graph, is_quantizable_block_linear)
        .map_err(|e| strassen::Error::Config(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use strassen::Engine;
    use strassen::SmArch;
    use strassen::author::{MemoryWeightResolver, decode_f32_slice, encode_f32_slice};
    use strassen::exec::executor::execute_plan;
    use strassen::exec::planner::compile_plan_ladder_prepared;
    use strassen::exec::{
        ExecError, ExecTarget, HardwareBudget, LiveExecBackend, WeightByteSource, WeightEncoding,
        bind_cuda_plan, verify_schedule,
    };
    use tensorfs::format::{ClassRef, Component, Config};

    #[derive(Default)]
    struct MemWeightSource(BTreeMap<String, Vec<u8>>);

    impl MemWeightSource {
        fn insert_bytes(&mut self, _slot: &str, key: &str, bytes: Vec<u8>) {
            self.0.insert(key.to_owned(), bytes);
        }
        fn get_bytes(&self, _slot: &str, key: &str) -> Option<&[u8]> {
            self.0.get(key).map(Vec::as_slice)
        }
    }

    impl WeightByteSource for MemWeightSource {
        fn load_weight_bytes(&self, _slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
            self.0.get(key).cloned().ok_or_else(|| ExecError::MissingWeight {
                slot: "model".into(),
                key: key.to_owned(),
            })
        }
    }

    use crate::config::{
        IDEOGRAM46_DEFAULT_ALPHA, IDEOGRAM46_DEFAULT_MU, IDEOGRAM46_DEFAULT_STD,
        IDEOGRAM46_EXPECTED_TRANSFORMER_FUSED_TENSORS, IDEOGRAM46_EXPECTED_TRANSFORMER_TENSORS,
        Ideogram46Variant, ideogram46_format_prompt, snap_reference_size, snapped_reference_tokens,
        v4_6_turbo_12_timesteps,
    };

    fn tiny_cfg(fused_qkv: bool) -> Ideogram46Config {
        Ideogram46Config {
            variant: Ideogram46Variant::Custom,
            emb_dim: 16,
            num_layers: 2,
            num_heads: 2,
            intermediate_size: 32,
            adaln_dim: 8,
            in_channels: 8,
            ref_in_channels: 12,
            llm_features_dim: 24,
            rope_theta: 5_000_000.0,
            mrope_section: [2, 1, 1],
            norm_eps: 1e-5,
            llm_norm_eps: 1e-6,
            final_norm_eps: 1e-6,
            fused_qkv,
        }
    }

    fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn build_synthetic_weights(
        cfg: &Ideogram46Config,
        seed: u64,
        dtype: DType,
    ) -> (MemoryWeightResolver, Arc<MemWeightSource>) {
        let manifest = derive_manifest_from_author_forward(cfg).unwrap();
        let enc = match dtype {
            DType::F32 => WeightEncoding::F32,
            DType::Bf16 => WeightEncoding::Bf16,
            other => panic!("unsupported test dtype {other}"),
        };
        let mut resolver = MemoryWeightResolver::new();
        let mut src = MemWeightSource::default();
        for (i, w) in manifest.weights.iter().enumerate() {
            let shape: Vec<usize> = w.shape.to_u64_vec().into_iter().map(|d| d as usize).collect();
            let numel: usize = shape.iter().product();
            let vals = if w.key.contains("norm") && w.key.ends_with(".weight") {
                vec![1.0_f32; numel]
            } else {
                det_f32(seed ^ (i as u64).wrapping_mul(0x517c_c1b7), numel, 0.15)
            };
            let bytes = encode_f32_slice(&vals, dtype).unwrap();
            resolver.insert_shaped("model", &w.key, shape, enc).unwrap();
            src.insert_bytes("model", &w.key, bytes);
        }
        (resolver, Arc::new(src))
    }

    fn run_cpu_graph(
        graph: &OpGraph,
        src: Arc<MemWeightSource>,
        ordered_inputs: Vec<Vec<u8>>,
    ) -> Vec<f32> {
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let ladder =
            compile_plan_ladder_prepared(graph, ExecTarget::CpuRef, &budget, |_, _| Ok(1 << 20))
                .unwrap();
        let plan = ladder.primary().unwrap();
        let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm90));
        backend.bind_weight_source(src);
        let mut inputs = BTreeMap::new();
        for (&id, bytes) in graph.inputs.iter().zip(ordered_inputs) {
            inputs.insert(id, bytes);
        }
        let out = execute_plan(graph, plan, &mut backend, &inputs).unwrap();
        let out_id = graph.outputs[0];
        let desc = graph.value_desc(out_id).unwrap();
        decode_f32_slice(&out.outputs[&out_id], desc.dtype).unwrap()
    }

    /// On a card that has 160 MiB less than a 6 GB card says it has (cr-741): 4 MP from four references.
    #[test]
    fn a_step_gets_through_on_a_card_with_less_than_it_says() {
        let cfg = Ideogram46Config::dev();
        let mut r = MemoryWeightResolver::new();
        for t in derive_manifest_from_author_forward(&cfg).unwrap().weights {
            let shape: Vec<usize> = t.shape.to_u64_vec().into_iter().map(|d| d as usize).collect();
            let enc = if t.quantizable { strassen::exec::WeightEncoding::Int8 } else { strassen::exec::WeightEncoding::Bf16 };
            r.insert_shaped("model", &t.key, shape, enc).unwrap();
        }
        let step = record_ideogram46_step_graph(&cfg, 1, 512 + 4 * 4_096, 16_384, DType::Bf16, &r).unwrap();
        assert!(strassen::exec::finer::gets_through(&step, 5_003 << 20, (5_003 - 160) << 20, false, |_, _| 1 << 20).is_some());
    }

    #[test]
    fn manifest_counts_block_groups_and_real_diffusers_config_json() {
        let dev = Ideogram46Config::dev();
        let m_split = derive_manifest_from_author_forward(&dev).unwrap();
        assert_eq!(m_split.weights.len(), IDEOGRAM46_EXPECTED_TRANSFORMER_TENSORS);
        assert_eq!(m_split.groups.len(), 1 + dev.num_layers);
        assert_eq!(
            m_split.weights.iter().filter(|w| w.quantizable).count(),
            dev.num_layers * 7
        );

        let fused = Ideogram46Config::dev_fused();
        let m_fused = derive_manifest_from_author_forward(&fused).unwrap();
        assert_eq!(m_fused.weights.len(), IDEOGRAM46_EXPECTED_TRANSFORMER_FUSED_TENSORS);
        assert_eq!(m_fused.groups.len(), 1 + fused.num_layers);
        assert_eq!(
            m_fused.weights.iter().filter(|w| w.quantizable).count(),
            fused.num_layers * 5
        );

        // Exact `config` payload from live `ideogram-ai/ideogram-4-6-dev@0.1.0` on TensorHub.
        let config: Config = serde_json::from_value(serde_json::json!({
            "_class_name": "Ideogram46Transformer2DModel",
            "adaln_dim": 512,
            "attention_head_dim": 256,
            "in_channels": 128,
            "intermediate_size": 12288,
            "llm_features_dim": 53248,
            "mrope_section": [24, 20, 20],
            "norm_eps": 0.00001,
            "num_attention_heads": 18,
            "num_layers": 34,
            "ref_in_channels": 512,
            "rope_theta": 5000000
        }))
        .unwrap();
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("diffusers", "0.40.0.dev0", "Ideogram46Transformer2DModel"),
            config,
            tensors: Vec::new(),
            assets: BTreeMap::new(),
            config_file: None,
        };
        let parsed = Ideogram46Config::from_config(&comp).unwrap();
        assert_eq!(parsed, dev);
    }

    #[test]
    fn sinusoidal_mrope_fp64_schedule_and_prompt_template_invariants() {
        // Sin-first with denominator `half - 1` and `1e4` scaling.
        let emb = ideogram46_sinusoidal_embedding_f32(&[0.5], 6);
        let half = 3;
        let step = (10_000.0_f64).ln() / ((half - 1) as f64);
        for k in 0..half {
            let angle = 1e4_f64 * 0.5 * (-(k as f64) * step).exp();
            assert!((emb[k] - angle.sin() as f32).abs() < 1e-6);
            assert!((emb[half + k] - angle.cos() as f32).abs() < 1e-6);
        }

        // FP64 MRoPE at 65536 offset: H overwrites `1 + 3k`, W overwrites `2 + 3k`, T keeps rest.
        let pos = ideogram46_sequence_position_ids(3, &[(2, 2)], 2, 2);
        assert_eq!(pos[0], [0, 0, 0]);
        assert_eq!(pos[3], [3, 3, 3]); // ref_0 (0, 0) shifted to start_position = 3
        assert_eq!(pos[7], [65536, 65536, 65536]); // output (0, 0)
        assert_eq!(pos[10], [65536, 65537, 65537]); // output (1, 1)
        let (cos, sin) = ideogram46_compute_mrope_cos_sin(&pos, 256, 5_000_000.0, [24, 20, 20]);
        let half = 128;
        let inv1 = 1.0_f64 / 5_000_000.0_f64.powf(2.0 / 256.0);
        let want_angle_h = 65537.0_f64 * inv1;
        assert!((cos[10 * half + 1] - want_angle_h.cos() as f32).abs() < 1e-5);
        assert!((sin[10 * half + 1] - want_angle_h.sin() as f32).abs() < 1e-5);

        // Logit-normal V4_6_TURBO_12 monotonically increasing flow times (noise -> clean).
        let ts = v4_6_turbo_12_timesteps(
            1024, 1024, 12, IDEOGRAM46_DEFAULT_MU, IDEOGRAM46_DEFAULT_STD, IDEOGRAM46_DEFAULT_ALPHA,
        );
        // `get_schedule_for_resolution((1024, 1024), known_mean=1.25, std=2.25, alpha=0.25)` over `make_step_intervals(12)`,
        // from the last interval to the first.
        let original = [
            0.000_123_394_58, 0.008_939_369_6, 0.022_460_688, 0.042_526_3, 0.071_378_15, 0.112_043_32, 0.168_461_06,
            0.245_434_9, 0.348_091_87, 0.480_267_35, 0.641_096_1, 0.819_825_1, 0.999_447_23_f32,
        ];
        assert_eq!(ts.len(), original.len());
        assert!(ts.iter().zip(original).all(|(t, original)| (t - original).abs() < 1e-6), "{ts:?}");

        // The model is shown 0.2454349 as BF16 has it, 0.24511719: `_sinusoidal_embedding(1e4 * t, 4608)`.
        let shown = ideogram46_sinusoidal_host_tensor(ts[7], 4608, DType::F32).unwrap().to_f32().unwrap();
        let rounded = ideogram46_sinusoidal_host_tensor(ts[7], 4608, DType::Bf16).unwrap().to_f32().unwrap();
        for (k, original) in [(0, 0.666_575), (100, -0.134_62), (1000, 0.810_411), (2304, 0.745_438), (3000, 0.738_804_f32)] {
            assert!((rounded[k] - original).abs() < 0.005, "{k}: {}", rounded[k]);
        }
        assert!((shown[100] - rounded[100]).abs() > 0.1, "BF16 changes nothing here");

        // T2I includes assistant generation prompt; I2I omits it.
        assert!(ideogram46_format_prompt("cat", false).ends_with("<|im_start|>assistant\n"));
        assert!(ideogram46_format_prompt("cat", true).ends_with("<|im_end|>\n"));

        // 4x4 reference snapping up to 16 MP (4096x4096 -> 16384 tokens).
        assert_eq!(snap_reference_size(4096, 4096), (4096, 4096));
        assert_eq!(snapped_reference_tokens(4096, 4096), 16_384);
        assert_eq!(snap_reference_size(8192, 8192), (4096, 4096));
    }

    #[test]
    fn split_vs_fused_and_precomputed_conditioning_match_full_forward_and_double_silu() {
        let cfg_split = tiny_cfg(false);
        let cfg_fused = tiny_cfg(true);
        let (res_s, src_s) = build_synthetic_weights(&cfg_split, 101, DType::F32);

        // Build fused weights strictly equivalent to split weights.
        let mut res_f = MemoryWeightResolver::new();
        let mut src_f = MemWeightSource::default();
        let manifest_s = derive_manifest_from_author_forward(&cfg_split).unwrap();
        for w in &manifest_s.weights {
            if w.key.contains(".attention.to_q.")
                || w.key.contains(".attention.to_k.")
                || w.key.contains(".attention.to_v.")
            {
                continue;
            }
            let shape: Vec<usize> = w.shape.to_u64_vec().into_iter().map(|d| d as usize).collect();
            let raw = src_s.get_bytes("model", &w.key).unwrap().to_vec();
            let dst_key = w.key.replace(".attention.to_out.0.weight", ".attention.o.weight");
            res_f.insert_shaped("model", &dst_key, shape, WeightEncoding::F32).unwrap();
            src_f.insert_bytes("model", &dst_key, raw);
        }
        for l in 0..cfg_split.num_layers {
            let mut qkv = Vec::new();
            for p in ["to_q", "to_k", "to_v"] {
                qkv.extend_from_slice(
                    src_s.get_bytes("model", &format!("layers.{l}.attention.{p}.weight")).unwrap(),
                );
            }
            let key = format!("layers.{l}.attention.qkv.weight");
            res_f
                .insert_shaped("model", &key, vec![3 * cfg_split.emb_dim, cfg_split.emb_dim], WeightEncoding::F32)
                .unwrap();
            src_f.insert_bytes("model", &key, qkv);
        }
        let src_f = Arc::new(src_f);

        let (num_text, num_ref, num_img) = (2, 2, 4);
        let pos = ideogram46_sequence_position_ids(num_text, &[(1, 2)], 2, 2);
        let (cos_ht, sin_ht) = ideogram46_rope_host_tensors(&cfg_split, &pos).unwrap();
        let img_b = encode_f32_slice(&det_f32(1, num_img * cfg_split.in_channels, 0.5), DType::F32).unwrap();
        let t_b = encode_f32_slice(&ideogram46_sinusoidal_embedding_f32(&[0.37], cfg_split.emb_dim), DType::F32).unwrap();
        let llm_b = encode_f32_slice(&det_f32(2, num_text * cfg_split.llm_features_dim, 0.5), DType::F32).unwrap();
        let ref_b = encode_f32_slice(&det_f32(3, num_ref * cfg_split.ref_in_channels, 0.5), DType::F32).unwrap();

        let g_full_s =
            record_ideogram46_full_graph(&cfg_split, 1, num_text, num_ref, num_img, DType::F32, &res_s).unwrap();
        let g_full_f =
            record_ideogram46_full_graph(&cfg_fused, 1, num_text, num_ref, num_img, DType::F32, &res_f).unwrap();
        let ins_full = vec![
            img_b.clone(),
            t_b.clone(),
            cos_ht.bytes().to_vec(),
            sin_ht.bytes().to_vec(),
            llm_b.clone(),
            ref_b.clone(),
        ];
        let y_split = run_cpu_graph(&g_full_s, Arc::clone(&src_s), ins_full.clone());
        let y_fused = run_cpu_graph(&g_full_f, src_f, ins_full);
        let max_sf = y_split.iter().zip(&y_fused).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        assert!(max_sf < 1e-5, "split vs fused max diff {max_sf}");

        // Split conditioning + step graphs must match monolithic full forward.
        let g_cond = Ops::record(
            &[
                ("llm", TensorDesc::contiguous([1, num_text, cfg_split.llm_features_dim], DType::F32)),
                ("ref", TensorDesc::contiguous([1, num_ref, cfg_split.ref_in_channels], DType::F32)),
            ],
            &res_s,
            |ops, ins| ideogram46_conditioning_forward(ops, &cfg_split, Some(ins[0]), Some(ins[1])),
        )
        .unwrap();
        let cond_f32 = run_cpu_graph(&g_cond, Arc::clone(&src_s), vec![llm_b, ref_b]);
        let g_step = record_ideogram46_step_graph(
            &cfg_split, 1, num_text + num_ref, num_img, DType::F32, &res_s,
        )
        .unwrap();
        let y_step = run_cpu_graph(
            &g_step,
            src_s,
            vec![
                img_b,
                encode_f32_slice(&cond_f32, DType::F32).unwrap(),
                t_b,
                cos_ht.bytes().to_vec(),
                sin_ht.bytes().to_vec(),
            ],
        );
        let max_cs = y_split.iter().zip(&y_step).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        assert!(max_cs < 1e-6, "precomputed conditioning + step max diff {max_cs}");
    }

    #[test]
    fn on_device_latent_ops_match_scalar_reference() {
        let (sh_ht, sc_ht, isc_ht) = ideogram46_latent_norm_host_tensors().unwrap();
        let empty = MemoryWeightResolver::new();
        let empty_src = Arc::new(MemWeightSource::default());

        // 2x2 output denorm + unpatchify (`2x3` grid -> `[1, 32, 4, 6]`).
        let (gh, gw) = (2usize, 3usize);
        let toks = det_f32(77, gh * gw * 128, 1.0);
        let ref_nchw = ideogram46_unpatchify_denorm_f32(&toks, gh, gw).unwrap();
        let g_out = Ops::record(
            &[
                ("tok", TensorDesc::contiguous([1, gh * gw, 128], DType::F32)),
                ("sh", TensorDesc::contiguous([1, 128], DType::F32)),
                ("sc", TensorDesc::contiguous([1, 128], DType::F32)),
            ],
            &empty,
            |ops, ins| ideogram46_tokens_to_latent_nchw_ops(ops, ins[0], ins[1], ins[2], gh, gw),
        )
        .unwrap();
        let got_nchw = run_cpu_graph(
            &g_out,
            Arc::clone(&empty_src),
            vec![
                encode_f32_slice(&toks, DType::F32).unwrap(),
                sh_ht.bytes().to_vec(),
                sc_ht.bytes().to_vec(),
            ],
        );
        let max_out = ref_nchw.iter().zip(&got_nchw).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        assert!(max_out < 0.03, "2x2 unpatchify BF16 round-trip max diff {max_out}");

        // 4x4 ref norm + patchify (`[1, 32, 8, 12]` -> `[1, 6, 512]`).
        let (lh, lw) = (8usize, 12usize);
        let raw_lat = det_f32(88, 32 * lh * lw, 1.0);
        let (ref_toks, rgh, rgw) = ideogram46_patchify_ref_norm_f32(&raw_lat, lh, lw).unwrap();
        assert_eq!((rgh, rgw), (2, 3));
        let g_ref = Ops::record(
            &[
                ("raw", TensorDesc::contiguous([1, 32, lh, lw], DType::Bf16)),
                ("sh", TensorDesc::contiguous([1, 128], DType::F32)),
                ("isc", TensorDesc::contiguous([1, 128], DType::F32)),
            ],
            &empty,
            |ops, ins| ideogram46_latent_nchw_to_ref_tokens_ops(ops, ins[0], ins[1], ins[2]),
        )
        .unwrap();
        let got_ref = run_cpu_graph(
            &g_ref,
            Arc::clone(&empty_src),
            vec![
                encode_f32_slice(&raw_lat, DType::Bf16).unwrap(),
                sh_ht.bytes().to_vec(),
                isc_ht.bytes().to_vec(),
            ],
        );
        let max_ref = ref_toks.iter().zip(&got_ref).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        assert!(max_ref < 0.03, "4x4 ref patchify BF16 round-trip max diff {max_ref}");

        // Exact FP32 round-trip: output_tokens -> raw_nchw -> output_tokens (`z_src` for RegionE).
        let g_zsrc = Ops::record(
            &[
                ("raw", TensorDesc::contiguous([1, 32, gh * 2, gw * 2], DType::F32)),
                ("sh", TensorDesc::contiguous([1, 128], DType::F32)),
                ("isc", TensorDesc::contiguous([1, 128], DType::F32)),
            ],
            &empty,
            |ops, ins| ideogram46_latent_nchw_to_output_tokens_ops(ops, ins[0], ins[1], ins[2]),
        )
        .unwrap();
        let got_toks = run_cpu_graph(
            &g_zsrc,
            empty_src,
            vec![
                encode_f32_slice(&got_nchw, DType::F32).unwrap(),
                sh_ht.bytes().to_vec(),
                isc_ht.bytes().to_vec(),
            ],
        );
        let max_rt = toks.iter().zip(&got_toks).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        assert!(max_rt < 1e-5, "output_tokens <-> raw_nchw FP32 round-trip max diff {max_rt}");
    }

    #[test]
    fn regione_capture_and_pruned_step_with_bg_kv_match_full_canvas_exact_on_active_tokens() {
        for fused_qkv in [false, true] {
            let cfg = tiny_cfg(fused_qkv);
            let (resolver, src) = build_synthetic_weights(&cfg, 2026 ^ u64::from(fused_qkv), DType::F32);
            let attention = DenseAttention::from_policy(strassen::adapter::AttentionPolicy::default());

            let (cond_len, num_img) = (3usize, 6usize);
            let active_idx: Vec<i32> = vec![1, 4];
            let frozen_idx: Vec<i32> = vec![0, 2, 3, 5];
            let mut active_seq_idx: Vec<i32> = (0..cond_len as i32).collect();
            active_seq_idx.extend(active_idx.iter().map(|&a| cond_len as i32 + a));

            let pos = ideogram46_sequence_position_ids(1, &[(1, 2)], 2, 3);
            let (cos_ht, sin_ht) = ideogram46_rope_host_tensors(&cfg, &pos).unwrap();
            let half_hd = cfg.head_dim() / 2;
            let img_vals = det_f32(11, num_img * cfg.in_channels, 0.5);
            let cond_vals = det_f32(22, cond_len * cfg.emb_dim, 0.5);
            let t_vals = ideogram46_sinusoidal_embedding_f32(&[0.245], cfg.emb_dim);

            let img_b = encode_f32_slice(&img_vals, DType::F32).unwrap();
            let cond_b = encode_f32_slice(&cond_vals, DType::F32).unwrap();
            let t_b = encode_f32_slice(&t_vals, DType::F32).unwrap();

            // 1. Reference full-canvas step.
            let g_full = record_ideogram46_step_graph(&cfg, 1, cond_len, num_img, DType::F32, &resolver).unwrap();
            let v_full = run_cpu_graph(
                &g_full,
                Arc::clone(&src),
                vec![
                    img_b.clone(),
                    cond_b.clone(),
                    t_b.clone(),
                    cos_ht.bytes().to_vec(),
                    sin_ht.bytes().to_vec(),
                ],
            );

            // 2. Capture step (`embed` + L x `ideogram46_step_block_capture_bg_kv`) capturing exact bg_kv.
            let g_cap = Ops::record_multi(
                &[
                    ("img", TensorDesc::contiguous([1, num_img, cfg.in_channels], DType::F32)),
                    ("cond", TensorDesc::contiguous([1, cond_len, cfg.emb_dim], DType::F32)),
                    ("t_sin", TensorDesc::contiguous([1, cfg.emb_dim], DType::F32)),
                    ("cos", TensorDesc::contiguous([cond_len + num_img, half_hd], DType::F32)),
                    ("sin", TensorDesc::contiguous([cond_len + num_img, half_hd], DType::F32)),
                    ("frozen_idx", TensorDesc::contiguous([frozen_idx.len()], DType::I32)),
                ],
                &resolver,
                |ops, ins| {
                    let emb = ideogram46_step_embed(ops, &cfg, ins[0], ins[1], ins[2])?;
                    let (mut x, adaln) = (emb[0], emb[1]);
                    let mut outs = Vec::with_capacity(1 + 2 * cfg.num_layers);
                    for idx in 0..cfg.num_layers {
                        let bo = ideogram46_step_block_capture_bg_kv(
                            ops, idx, x, adaln, ins[3], ins[4], cond_len, ins[5], &attention, &cfg,
                        )?;
                        x = bo[0];
                        outs.push(bo[1]);
                        outs.push(bo[2]);
                    }
                    let h_img = ops.slice(x, 1, cond_len, num_img)?;
                    let v = ideogram46_final_layer_forward(ops, &cfg, h_img, adaln)?;
                    outs.insert(0, v);
                    Ok(outs)
                },
            )
            .unwrap();
            let budget = HardwareBudget {
                usable_vram_bytes: 1 << 30,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 25.0,
                steps: 1,
                block_compute_ms_hint: 1.0,
            };
            let ladder = compile_plan_ladder_prepared(&g_cap, ExecTarget::CpuRef, &budget, |_, _| Ok(1 << 20)).unwrap();
            let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm90));
            let src_dyn: Arc<dyn WeightByteSource> = src.clone();
            backend.bind_weight_source(src_dyn);
            let frozen_idx_bytes: Vec<u8> = frozen_idx.iter().flat_map(|v| v.to_le_bytes()).collect();
            let cap_in_bytes = [
                img_b,
                cond_b.clone(),
                t_b.clone(),
                cos_ht.bytes().to_vec(),
                sin_ht.bytes().to_vec(),
                frozen_idx_bytes,
            ];
            let cap_inputs: BTreeMap<_, _> = g_cap.inputs.iter().copied().zip(cap_in_bytes).collect();
            let cap_out = execute_plan(&g_cap, ladder.primary().unwrap(), &mut backend, &cap_inputs).unwrap();
            let v_cap = decode_f32_slice(&cap_out.outputs[&g_cap.outputs[0]], DType::F32).unwrap();
            let max_cap = v_full.iter().zip(&v_cap).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
            assert!(max_cap < 1e-5, "fused={fused_qkv} capture step mismatch {max_cap}");

            // 3. Pruned step on active tokens only + captured bg_kv MUST match full-canvas active slice!
            let active_img_vals: Vec<f32> = active_idx
                .iter()
                .flat_map(|&a| {
                    let off = (a as usize) * cfg.in_channels;
                    img_vals[off..off + cfg.in_channels].iter().copied()
                })
                .collect();
            let cos_f32 = cos_ht.to_f32().unwrap();
            let sin_f32 = sin_ht.to_f32().unwrap();
            let cos_act: Vec<f32> = active_seq_idx
                .iter()
                .flat_map(|&s| {
                    let off = (s as usize) * half_hd;
                    cos_f32[off..off + half_hd].iter().copied()
                })
                .collect();
            let sin_act: Vec<f32> = active_seq_idx
                .iter()
                .flat_map(|&s| {
                    let off = (s as usize) * half_hd;
                    sin_f32[off..off + half_hd].iter().copied()
                })
                .collect();

            let kv_desc = TensorDesc::contiguous([1, frozen_idx.len(), cfg.num_heads, cfg.head_dim()], DType::F32);
            let mut p_descs = vec![
                ("img".to_owned(), TensorDesc::contiguous([1, active_idx.len(), cfg.in_channels], DType::F32)),
                ("cond".to_owned(), TensorDesc::contiguous([1, cond_len, cfg.emb_dim], DType::F32)),
                ("t_sin".to_owned(), TensorDesc::contiguous([1, cfg.emb_dim], DType::F32)),
                ("cos".to_owned(), TensorDesc::contiguous([active_seq_idx.len(), half_hd], DType::F32)),
                ("sin".to_owned(), TensorDesc::contiguous([active_seq_idx.len(), half_hd], DType::F32)),
            ];
            for i in 0..(2 * cfg.num_layers) {
                p_descs.push((format!("bg{i}"), kv_desc.clone()));
            }
            let p_refs: Vec<(&str, TensorDesc)> = p_descs.iter().map(|(n, d)| (n.as_str(), d.clone())).collect();
            let g_pruned = Ops::record(&p_refs, &resolver, |ops, ins| {
                let bg_pairs: Vec<_> = ins[5..].chunks_exact(2).map(|c| (c[0], c[1])).collect();
                ideogram46_step_forward_with_bg_kv(
                    ops, &cfg, ins[0], ins[1], ins[2], ins[3], ins[4], &bg_pairs, &attention,
                )
            })
            .unwrap();
            let mut p_inputs = vec![
                encode_f32_slice(&active_img_vals, DType::F32).unwrap(),
                cond_b,
                t_b,
                encode_f32_slice(&cos_act, DType::F32).unwrap(),
                encode_f32_slice(&sin_act, DType::F32).unwrap(),
            ];
            for out_id in &g_cap.outputs[1..] {
                p_inputs.push(cap_out.outputs[out_id].clone());
            }
            let v_pruned = run_cpu_graph(&g_pruned, Arc::clone(&src), p_inputs);
            for (k, &a) in active_idx.iter().enumerate() {
                let want = &v_full[(a as usize) * cfg.in_channels..(a as usize + 1) * cfg.in_channels];
                let got = &v_pruned[k * cfg.in_channels..(k + 1) * cfg.in_channels];
                let diff = want.iter().zip(got).map(|(x, y)| (x - y).abs()).fold(0.0_f32, f32::max);
                assert!(diff < 1e-5, "fused={fused_qkv} pruned active token {a} max diff {diff}");
            }
        }
    }

    #[test]
    fn full_9b_sm120_binds_cleanly_in_bf16_and_int8_under_6gib_vram_cap() {
        let cfg = Ideogram46Config::dev();
        let manifest = derive_manifest_from_author_forward(&cfg).unwrap();
        let six_gib: u64 = 6 * 1024 * 1024 * 1024;
        let budget = HardwareBudget {
            usable_vram_bytes: six_gib,
            vram_cap_bytes: Some(six_gib),
            pcie_h2d_gbps: 25.0,
            steps: 12,
            block_compute_ms_hint: 10.0,
        };
        // 4 MP output (2048x2048 -> 16384 tokens) + 512 text + 4 MP 4x4 ref (4096 tokens) = 20992 seq.
        let (cond_len, num_img) = (512 + 4096, 16384);
        for use_int8 in [false, true] {
            let mut r = MemoryWeightResolver::new();
            for w in &manifest.weights {
                let shape: Vec<usize> =
                    w.shape.to_u64_vec().into_iter().map(|d| d as usize).collect();
                let enc = if use_int8 && w.quantizable {
                    WeightEncoding::Int8
                } else {
                    WeightEncoding::Bf16
                };
                r.insert_shaped("model", &w.key, shape, enc).unwrap();
            }
            let g_step =
                record_ideogram46_step_graph(&cfg, 1, cond_len, num_img, DType::Bf16, &r).unwrap();
            let ladder =
                compile_plan_ladder_prepared(&g_step, ExecTarget::Sm120, &budget, |_, _| {
                    Ok(1 << 20)
                })
                .unwrap();
            let floor = ladder.least_bytes().unwrap();
            assert!(
                floor < six_gib,
                "Ideogram 4.6 9.3B (use_int8={use_int8}) step floor {floor} exceeds 6 GiB cap"
            );
            for plan in ladder.plans().unwrap() {
                verify_schedule(&g_step, plan).unwrap();
                bind_cuda_plan(&g_step, plan).unwrap();
            }
        }
    }
}
