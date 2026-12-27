//! Pure FLUX.3 Image Klein DiT mathematics (`Flux3Transformer2DModel`, 359/357 zero-bias tensors,
//! 43 uniform parallel blocks) authored strictly on `strassen::prelude::*` (`Ops<'g>`, `Value<'g>`,
//! `Mod`, `Norm::LAYER`, `Rows`, `Attn`, `NdRope`).
//!
//! Uses exact F32 AdaLN (`ops.modulate`), exact F32 gated residuals (`ops.gate_residual`),
//! zero-copy `Rows::PerBatch` modulation for mode blocks, single-op `ops.expand` modulation for
//! multi-segment single blocks, consecutive Q/K/V projections for INT8 Hadamard-quantize reuse,
//! and single-source manifest derivation via `derive_manifest_from_graph`.

#![forbid(unsafe_code)]

use strassen::adapter::has_outlier_key_gain;
use strassen::author::{
    CheckpointWeightStore, ProbeWeightResolver, WeightResolver, derive_manifest_from_graph,
};
use strassen::diffusion::{SinusoidalTimestepConfig, sinusoidal_timestep_embedding_bf16};
use strassen::exec::OpGraph;
use strassen::manifest::WeightManifest;
use strassen::prelude::*;

use crate::config::{FLUX3_IMAGE_ROPE_SCALE, Flux3KleinConfig, is_quantizable_block_linear};

/// FLUX.3 Klein 4D RoPE position IDs `(0, scale * r, scale * c, 0)` for the target image grid.
fn flux3_image_positions(rows: u32, cols: u32, scale: f32) -> Vec<[f32; 4]> {
    let mut ids = Vec::with_capacity((rows as usize) * (cols as usize));
    for r in 0..rows {
        let h = (r as f32) * scale;
        for c in 0..cols {
            let w = (c as f32) * scale;
            ids.push([0.0, h, w, 0.0]);
        }
    }
    ids
}

/// FLUX.3 Klein 4D RoPE position IDs `(0, scale * (r + row_off), scale * (c + col_off), -(1 + ref_idx))`.
fn flux3_reference_positions_with_offset(
    rows: u32,
    cols: u32,
    row_offset: u32,
    col_offset: u32,
    ref_idx: usize,
    scale: f32,
) -> Vec<[f32; 4]> {
    let layer = -((1 + ref_idx) as f32);
    let mut ids = Vec::with_capacity((rows as usize) * (cols as usize));
    for r in 0..rows {
        let h = ((r + row_offset) as f32) * scale;
        for c in 0..cols {
            let w = ((c + col_offset) as f32) * scale;
            ids.push([0.0, h, w, layer]);
        }
    }
    ids
}

/// FLUX.3 Klein 4D RoPE position IDs `(0, scale * (y + row_off), scale * (x + col_off), -(1 + ref_idx))`
/// for spatially compressed reference tokens (`cr-612`), preserving exact integer coords for kept
/// 1×1 patches and exact `(y + 0.5, x + 0.5)` centroids for 2×2 pooled patches.
fn flux3_reference_positions_compressed_with_offset(
    coords_yx: &[(f32, f32)],
    row_offset: u32,
    col_offset: u32,
    ref_idx: usize,
    scale: f32,
) -> Vec<[f32; 4]> {
    let layer = -((1 + ref_idx) as f32);
    let (ro, co) = (row_offset as f32, col_offset as f32);
    coords_yx
        .iter()
        .map(|&(y, x)| [0.0, (y + ro) * scale, (x + co) * scale, layer])
        .collect()
}

/// FLUX.3 Klein 4D RoPE position IDs `(0, 0, 0, k)` for text tokens.
fn flux3_text_positions(length: usize) -> Vec<[f32; 4]> {
    (0..length).map(|k| [0.0, 0.0, 0.0, k as f32]).collect()
}

/// FLUX.3 Klein joint 4D RoPE coordinates in `[image, text, ref_0, ref_1, ...]` order where each
/// reference entry is `(rows, cols, row_offset, col_offset)`.
pub fn flux3_4d_positions_with_offsets(
    img_rows: u32,
    img_cols: u32,
    txt_tokens: usize,
    ref_specs: &[(u32, u32, u32, u32)],
    scale: f32,
) -> Vec<Vec<f32>> {
    flux3_4d_positions_with_compressed_refs(img_rows, img_cols, txt_tokens, ref_specs, None, scale)
        .expect("uncompressed flux3_4d_positions_with_offsets is infallible")
}

/// FLUX.3 Klein joint 4D RoPE coordinates supporting optional per-reference spatially compressed
/// `(y, x)` coordinates from `strassen::diffusion::spatial_prune` (`cr-612`). Target image and
/// text positions remain bit-for-bit identical; compressed references use exact continuous
/// `(y, x) * scale` coordinates with zero quantized rounding.
pub fn flux3_4d_positions_with_compressed_refs(
    img_rows: u32,
    img_cols: u32,
    txt_tokens: usize,
    ref_specs: &[(u32, u32, u32, u32)],
    ref_compressed_coords: Option<&[CompressedRefCoords]>,
    scale: f32,
) -> Result<Vec<Vec<f32>>> {
    if let Some(comp) = ref_compressed_coords
        && comp.len() != ref_specs.len()
    {
        return Err(AuthorError::InvalidShape {
            op: "flux3_4d_positions_with_compressed_refs".into(),
            detail: format!(
                "ref_compressed_coords len ({}) != ref_specs len ({})",
                comp.len(),
                ref_specs.len()
            ),
        });
    }
    let mut ref_total = 0usize;
    for (idx, &(r, c, _, _)) in ref_specs.iter().enumerate() {
        let orig = (r as usize).saturating_mul(c as usize);
        let emitted = match ref_compressed_coords.and_then(|s| s[idx].as_deref()) {
            Some(coords) => {
                if coords.is_empty() || coords.len() > orig {
                    return Err(AuthorError::InvalidShape {
                        op: "flux3_4d_positions_with_compressed_refs".into(),
                        detail: format!(
                            "compressed ref {idx} token count {} out of range 1..={orig}",
                            coords.len()
                        ),
                    });
                }
                let (rf, cf) = (r as f32, c as f32);
                for &(y, x) in coords {
                    if !y.is_finite() || !x.is_finite() || y < 0.0 || x < 0.0 || y >= rf || x >= cf
                    {
                        return Err(AuthorError::InvalidShape {
                            op: "flux3_4d_positions_with_compressed_refs".into(),
                            detail: format!(
                                "compressed ref {idx} coord ({y}, {x}) out of [0, {r})×[0, {c})"
                            ),
                        });
                    }
                }
                coords.len()
            }
            None => orig,
        };
        ref_total = ref_total.saturating_add(emitted);
    }
    let mut positions =
        Vec::with_capacity((img_rows as usize) * (img_cols as usize) + txt_tokens + ref_total);
    for p in flux3_image_positions(img_rows, img_cols, scale) {
        positions.push(p.to_vec());
    }
    for p in flux3_text_positions(txt_tokens) {
        positions.push(p.to_vec());
    }
    for (idx, &(r, c, ro, co)) in ref_specs.iter().enumerate() {
        if let Some(coords_yx) = ref_compressed_coords.and_then(|s| s[idx].as_deref()) {
            for p in flux3_reference_positions_compressed_with_offset(coords_yx, ro, co, idx, scale)
            {
                positions.push(p.to_vec());
            }
        } else {
            for p in flux3_reference_positions_with_offset(r, c, ro, co, idx, scale) {
                positions.push(p.to_vec());
            }
        }
    }
    Ok(positions)
}

/// Exact 4D interleaved RoPE `(cos, sin)` tables in `[image, text, ref_0, ref_1, ...]` order
/// where each reference entry is `(rows, cols, row_offset, col_offset)`.
pub fn flux3_rope_tables_with_offsets(
    img_rows: u32,
    img_cols: u32,
    txt_tokens: usize,
    ref_specs: &[(u32, u32, u32, u32)],
    cfg: &Flux3KleinConfig,
) -> Result<NdRopeTables> {
    flux3_rope_tables_with_compressed_refs(img_rows, img_cols, txt_tokens, ref_specs, None, cfg)
}

/// Exact 4D interleaved RoPE `(cos, sin)` tables supporting optional per-reference spatially
/// compressed `(y, x)` coordinates from `strassen::diffusion::spatial_prune` (`cr-612`).
pub fn flux3_rope_tables_with_compressed_refs(
    img_rows: u32,
    img_cols: u32,
    txt_tokens: usize,
    ref_specs: &[(u32, u32, u32, u32)],
    ref_compressed_coords: Option<&[CompressedRefCoords]>,
    cfg: &Flux3KleinConfig,
) -> Result<NdRopeTables> {
    let axes = cfg.axes_dims_rope.map(|d| RopeAxisSpec::new(d, cfg.rope_theta));
    let coords = flux3_4d_positions_with_compressed_refs(
        img_rows,
        img_cols,
        txt_tokens,
        ref_specs,
        ref_compressed_coords,
        FLUX3_IMAGE_ROPE_SCALE,
    )?;
    NdRope::tables(&axes, &coords, RopeLayout::Interleaved)
}

/// Exact 4D interleaved RoPE `(cos, sin)` tables in `[image, text, ref_0, ref_1, ...]` order.
pub fn flux3_rope_tables(
    img_rows: u32,
    img_cols: u32,
    txt_tokens: usize,
    ref_grids: &[(u32, u32)],
    cfg: &Flux3KleinConfig,
) -> Result<NdRopeTables> {
    let specs: Vec<(u32, u32, u32, u32)> = ref_grids.iter().map(|&(r, c)| (r, c, 0, 0)).collect();
    flux3_rope_tables_with_offsets(img_rows, img_cols, txt_tokens, &specs, cfg)
}

/// Diffusers `Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0)` as `[1, dim]` BF16 [`HostTensor`].
pub fn timestep_sinusoidal_host_tensor(value: f32, dim: usize) -> Result<HostTensor> {
    let bf16 = sinusoidal_timestep_embedding_bf16(&[value], dim, SinusoidalTimestepConfig::scaled_1000_bf16_f64())?;
    HostTensor::from_raw(TensorDesc::contiguous(vec![1, dim], DType::Bf16), bf16)
}

#[derive(Clone, Copy)]
struct ModTriple<'g> { shift: Value<'g>, scale: Value<'g>, gate: Value<'g>, rows: Rows<'g> }

fn slice_mod<'g>(ops: &Ops<'g>, mod_row: Value<'g>, d: usize) -> Result<ModTriple<'g>> {
    Ok(ModTriple {
        shift: ops.slice(mod_row, 1, 0, d)?, scale: ops.slice(mod_row, 1, d, d)?,
        gate: ops.slice(mod_row, 1, 2 * d, d)?, rows: Rows::PerBatch,
    })
}

fn expand_mod<'g>(ops: &Ops<'g>, mod_row: Value<'g>, d: usize, seq: usize) -> Result<ModTriple<'g>> {
    let m = slice_mod(ops, mod_row, d)?;
    Ok(ModTriple {
        shift: ops.expand(m.shift, &[seq, d])?, scale: ops.expand(m.scale, &[seq, d])?,
        gate: ops.expand(m.gate, &[seq, d])?, rows: Rows::Full,
    })
}

fn concat_mods<'g>(ops: &Ops<'g>, triples: &[ModTriple<'g>]) -> Result<ModTriple<'g>> {
    if triples.len() == 1 { return Ok(triples[0]); }
    let (sh, sc, gt): (Vec<_>, Vec<_>, Vec<_>) = (
        triples.iter().map(|t| t.shift).collect(),
        triples.iter().map(|t| t.scale).collect(),
        triples.iter().map(|t| t.gate).collect(),
    );
    Ok(ModTriple { shift: ops.concat(&sh, 0)?, scale: ops.concat(&sc, 0)?, gate: ops.concat(&gt, 0)?, rows: Rows::Full })
}

fn normalize_text_2d<'g>(ops: &Ops<'g>, text_embeds: Value<'g>) -> Result<Value<'g>> {
    match ops.shape(text_embeds)?.as_slice() {
        &[1, s, d] => ops.reshape(text_embeds, [s, d]),
        &[_, _] => Ok(text_embeds),
        other => Err(AuthorError::InvalidShape { op: "flux3_klein_text_embeds".into(), detail: format!("expected [S, D] or [1, S, D], got {other:?}") }),
    }
}

fn embed_timestep<'g>(ops: &Ops<'g>, t_sin: Value<'g>, t_target_sin: Option<Value<'g>>, d: usize) -> Result<Value<'g>> {
    let ts = ops.sub("timestep_embedder");
    let mut temb = ts.linear("linear_2", ts.silu(ts.linear("linear_1", t_sin, d)?)?, d)?;
    if let Some(t_target) = t_target_sin {
        let tt = ops.sub("target_timestep_embedder");
        temb = ops.add(temb, tt.linear("linear_2", tt.silu(tt.linear("linear_1", t_target, d)?)?, d)?)?;
    }
    ops.silu(temb)
}

/// Per-block KV cache execution mode for [`klein_parallel_block_kv`].
#[derive(Clone, Copy)]
enum KleinBlockKvMode<'g> {
    None,
    /// Full `[img, txt, (refs)]` sequence; captures post-RoPE `(K_prefix, V_prefix)` at
    /// `[:, prefix_start..prefix_start + prefix_len, :, :]`.
    Capture { prefix_start: usize, prefix_len: usize },
    /// Live `img` tokens ONLY (`[batch * img_tokens, D]`), attending over `[k_prefix, k_live]`
    /// via [`DenseAttention::apply_with_kv_prefix`].
    Reuse { k_prefix: Value<'g>, v_prefix: Value<'g> },
}

/// Uniform FLUX.3 Klein parallel block (`KleinBlock`, 8 zero-bias weights):
/// exact F32 AdaLN (`ops.modulate`), consecutive Q/K/V linears (enabling 1× INT8 Hadamard-quantize
/// reuse across Q/K/V), FP32 Q/K RMSNorm + 4D interleaved RoPE, parallel SwiGLU (`gate_first=true`),
/// and exact F32 gated residual (`ops.gate_residual`), with optional 3-tier KV cache capture/reuse.
#[allow(clippy::too_many_arguments)]
fn klein_parallel_block_kv<'g>(
    blk: &Ops<'g>, x: Value<'g>, mod3: ModTriple<'g>, cos: Value<'g>, sin: Value<'g>,
    batch: usize, layer: usize, attention: &DenseAttention, cfg: &Flux3KleinConfig,
    kv_mode: KleinBlockKvMode<'g>,
) -> Result<(Value<'g>, Option<(Value<'g>, Value<'g>)>)> {
    let total_rows = blk.shape(x)?[0];
    let seq = total_rows / batch;
    let (d, h, hd, ff) = (cfg.dim, cfg.num_heads, cfg.head_dim, cfg.ff_inner_dim());
    let adaln = Mod { shift: Some(mod3.shift), scale: mod3.scale, rows: mod3.rows };
    let normed = if matches!(mod3.rows, Rows::PerBatch) {
        blk.reshape(blk.modulate(blk.reshape(x, [batch, seq, d])?, &adaln, Norm::LAYER, cfg.eps)?, [total_rows, d])?
    } else {
        blk.modulate(x, &adaln, Norm::LAYER, cfg.eps)?
    };
    let attn = blk.sub("attn");
    let (q_lin, k_lin, v_lin) = (attn.linear("to_q", normed, d)?, attn.linear("to_k", normed, d)?, attn.linear("to_v", normed, d)?);
    let ffn = blk.sub("ff");
    let h_ff = ffn.linear("linear_in", normed, 2 * ff)?;
    let ff_out = ffn.linear("linear_out", ffn.silu_mul(ffn.slice(h_ff, 1, 0, ff)?, ffn.slice(h_ff, 1, ff, ff)?)?, d)?;
    let (q, k, v) = (attn.reshape(q_lin, [batch, seq, h, hd])?, attn.reshape(k_lin, [batch, seq, h, hd])?, attn.reshape(v_lin, [batch, seq, h, hd])?);
    let (q, k) = attn.qk_norm_rope(q, k, cos, sin, cfg.eps)?;
    let (attended, captured_kv) = match kv_mode {
        KleinBlockKvMode::None => (attention.apply(&attn, layer, q, &[(k, v)])?, None),
        KleinBlockKvMode::Capture { prefix_start, prefix_len } => {
            let k_pref = attn.slice(k, 1, prefix_start, prefix_len)?;
            let v_pref = attn.slice(v, 1, prefix_start, prefix_len)?;
            let out = attention.apply(&attn, layer, q, &[(k, v)])?;
            (out, Some((k_pref, v_pref)))
        }
        KleinBlockKvMode::Reuse { k_prefix, v_prefix } => {
            let out = attention.apply_with_kv_prefix(&attn, layer, q, Some((k_prefix, v_prefix)), (k, v))?;
            (out, None)
        }
    };
    let combined = blk.add(attn.sub("to_out").linear("0", attn.reshape(attended, [total_rows, d])?, d)?, ff_out)?;
    let out = if matches!(mod3.rows, Rows::PerBatch) {
        blk.reshape(blk.gate_residual(blk.reshape(x, [batch, seq, d])?, blk.reshape(combined, [batch, seq, d])?, mod3.gate, mod3.rows, GateMode::Linear)?, [total_rows, d])?
    } else {
        blk.gate_residual(x, combined, mod3.gate, mod3.rows, GateMode::Linear)?
    };
    Ok((out, captured_kv))
}

#[allow(clippy::too_many_arguments)]
fn klein_parallel_block<'g>(
    blk: &Ops<'g>, x: Value<'g>, mod3: ModTriple<'g>, cos: Value<'g>, sin: Value<'g>,
    batch: usize, layer: usize, attention: &DenseAttention, cfg: &Flux3KleinConfig,
) -> Result<Value<'g>> {
    klein_parallel_block_kv(blk, x, mod3, cos, sin, batch, layer, attention, cfg, KleinBlockKvMode::None).map(|(o, _)| o)
}

/// Mode-specific early block stream in FLUX.3 Klein (`cr-709`).
///
/// Matches upstream BFL `comfy_attention.config`:
/// - `mode_blocks.image` participates in the request's `DenseAttention` policy with disjoint
///   layer IDs `0..num_mode_blocks` (block `0` and any detected QK-norm outlier always exact).
/// - `mode_blocks.image_cond` and `txt_mode_blocks` ALWAYS run exact 16-bit attention
///   (`DenseAttention::default()`), protecting `txt_mode_blocks.*` and `mode_blocks.image_cond.*`
///   (including known QK-norm outlier `mode_blocks.image_cond.1`) from lossy `Int8Mma`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KleinModeStream {
    Image,
    ImageCond,
    Text,
}

impl KleinModeStream {
    const fn collection(self) -> &'static str {
        match self {
            Self::Image => "mode_blocks.image",
            Self::ImageCond => "mode_blocks.image_cond",
            Self::Text => "txt_mode_blocks",
        }
    }
}

/// Disjoint attention layer ID for `mode_blocks.image.{local_idx}` (`0..num_mode_blocks`).
#[inline]
pub const fn flux3_image_mode_layer_id(local_idx: usize) -> usize {
    local_idx
}

/// Disjoint attention layer ID for `single_transformer_blocks.{local_idx}` (`num_mode_blocks..`).
#[inline]
pub const fn flux3_single_block_layer_id(cfg: &Flux3KleinConfig, local_idx: usize) -> usize {
    cfg.num_mode_blocks + local_idx
}

/// Inspect `attn.{norm_q,norm_k}.weight` across `mode_blocks.image` (`0..num_mode_blocks`) and
/// `single_transformer_blocks` (`num_mode_blocks..`) via [`has_outlier_key_gain`] to find every
/// QK-norm outlier block (such as `single_transformer_blocks.23`), always protecting block `0` of
/// BOTH streams (`0` and `num_mode_blocks`) so no previously exact block drops to 8-bit (`cr-709`).
///
/// (`txt_mode_blocks.*` and `mode_blocks.image_cond.*`, including `mode_blocks.image_cond.1`,
/// unconditionally run exact 16-bit attention via `DenseAttention::default()`.)
pub fn detect_flux3_klein_outlier_qk_layers_with(
    mut read_f32: impl FnMut(&str) -> Option<Vec<f32>>,
    cfg: &Flux3KleinConfig,
) -> Vec<usize> {
    let mut layers = Vec::new();
    if cfg.num_mode_blocks > 0 {
        layers.push(flux3_image_mode_layer_id(0));
    }
    for i in 1..cfg.num_mode_blocks {
        let is_outlier = ["norm_q", "norm_k"].iter().any(|norm| {
            let key = format!("mode_blocks.image.{i}.attn.{norm}.weight");
            read_f32(&key).is_some_and(|vals| has_outlier_key_gain(&vals))
        });
        if is_outlier {
            layers.push(flux3_image_mode_layer_id(i));
        }
    }
    if cfg.num_single_blocks > 0 {
        layers.push(flux3_single_block_layer_id(cfg, 0));
    }
    for i in 1..cfg.num_single_blocks {
        let is_outlier = ["norm_q", "norm_k"].iter().any(|norm| {
            let key = format!("single_transformer_blocks.{i}.attn.{norm}.weight");
            read_f32(&key).is_some_and(|vals| has_outlier_key_gain(&vals))
        });
        if is_outlier {
            layers.push(flux3_single_block_layer_id(cfg, i));
        }
    }
    layers.sort_unstable();
    layers.dedup();
    layers
}

/// Mount-time wrapper around [`detect_flux3_klein_outlier_qk_layers_with`] reading weights
/// directly from [`CheckpointWeightStore::read_f32`].
pub fn detect_flux3_klein_outlier_qk_layers(
    store: &CheckpointWeightStore,
    slot: &str,
    cfg: &Flux3KleinConfig,
) -> Vec<usize> {
    detect_flux3_klein_outlier_qk_layers_with(|key| store.read_f32(slot, key).ok(), cfg)
}

#[allow(clippy::too_many_arguments)]
fn run_mode_blocks<'g>(
    ops: &Ops<'g>, stream: KleinModeStream, mut h: Value<'g>, mod_row: Value<'g>,
    cos: Value<'g>, sin: Value<'g>, attention: &DenseAttention, cfg: &Flux3KleinConfig,
) -> Result<Value<'g>> {
    let mod3 = slice_mod(ops, mod_row, cfg.dim)?;
    let collection = stream.collection();
    let exact = DenseAttention::default();
    let active_attn = match stream {
        KleinModeStream::Image => attention,
        KleinModeStream::ImageCond | KleinModeStream::Text => &exact,
    };
    for idx in 0..cfg.num_mode_blocks {
        let layer_id = flux3_image_mode_layer_id(idx);
        h = ops.block(idx, collection, |blk| klein_parallel_block(blk, h, mod3, cos, sin, 1, layer_id, active_attn, cfg))?;
    }
    Ok(h)
}

fn build_joint_inputs<'g>(
    ops: &Ops<'g>, img_h: Value<'g>, txt_h: Value<'g>, ref_pair: Option<(Value<'g>, Value<'g>)>,
    single_mod_img: Value<'g>, single_mod_txt: Value<'g>, d: usize,
) -> Result<(Value<'g>, ModTriple<'g>)> {
    let (img_m, txt_m) = (expand_mod(ops, single_mod_img, d, ops.shape(img_h)?[0])?, expand_mod(ops, single_mod_txt, d, ops.shape(txt_h)?[0])?);
    if let Some((ref_h, single_mod_ref)) = ref_pair {
        let ref_m = expand_mod(ops, single_mod_ref, d, ops.shape(ref_h)?[0])?;
        Ok((ops.concat(&[img_h, txt_h, ref_h], 0)?, concat_mods(ops, &[img_m, txt_m, ref_m])?))
    } else {
        Ok((ops.concat(&[img_h, txt_h], 0)?, concat_mods(ops, &[img_m, txt_m])?))
    }
}

#[allow(clippy::too_many_arguments)]
fn run_joint_blocks_and_head<'g>(
    ops: &Ops<'g>, img_h: Value<'g>, txt_h: Value<'g>, ref_pair: Option<(Value<'g>, Value<'g>)>,
    single_mod_img: Value<'g>, single_mod_txt: Value<'g>, mod_final: Value<'g>,
    cos_joint: Value<'g>, sin_joint: Value<'g>, attention: &DenseAttention, cfg: &Flux3KleinConfig,
) -> Result<Value<'g>> {
    let (d, img_tokens) = (cfg.dim, ops.shape(img_h)?[0]);
    let (mut joint, joint_mod) = build_joint_inputs(ops, img_h, txt_h, ref_pair, single_mod_img, single_mod_txt, d)?;
    for idx in 0..cfg.num_single_blocks {
        let layer_id = flux3_single_block_layer_id(cfg, idx);
        joint = ops.block(idx, "single_transformer_blocks", |blk| {
            klein_parallel_block(blk, joint, joint_mod, cos_joint, sin_joint, 1, layer_id, attention, cfg)
        })?;
    }
    let target_img = ops.reshape(ops.slice(joint, 0, 0, img_tokens)?, [1, img_tokens, d])?;
    let final_mod = Mod { scale: ops.slice(mod_final, 1, 0, d)?, shift: Some(ops.slice(mod_final, 1, d, d)?), rows: Rows::PerBatch };
    ops.linear("proj_out", ops.reshape(ops.modulate(target_img, &final_mod, Norm::LAYER, cfg.eps)?, [img_tokens, d])?, cfg.out_channels)
}

/// Pre-project `[S, joint_attention_dim]` text encoder hidden states once via `context_embedder`
/// (`[S, dim]`) so multi-step distilled (`flow_map`) denoising does not re-read 126 MB of
/// `context_embedder` weights on every step.
pub fn flux3_klein_project_text<'g>(
    ops: &Ops<'g>, cfg: &Flux3KleinConfig, text_embeds: Value<'g>,
) -> Result<Value<'g>> {
    ops.linear("context_embedder", normalize_text_2d(ops, text_embeds)?, cfg.dim)
}

#[allow(clippy::too_many_arguments)]
pub fn flux3_klein_forward<'g>(
    ops: &Ops<'g>, cfg: &Flux3KleinConfig, latent: Value<'g>, text_embeds: Value<'g>,
    t_sin: Value<'g>, t_zero_sin: Value<'g>, cos_joint: Value<'g>, sin_joint: Value<'g>,
    t_target_sin: Option<Value<'g>>, ref_latents: Option<Value<'g>>, attention: &DenseAttention,
) -> Result<Value<'g>> {
    let txt_in = flux3_klein_project_text(ops, cfg, text_embeds)?;
    flux3_klein_forward_preprojected(ops, cfg, latent, txt_in, t_sin, t_zero_sin, cos_joint, sin_joint, t_target_sin, ref_latents, attention)
}

#[allow(clippy::too_many_arguments)]
pub fn flux3_klein_forward_preprojected<'g>(
    ops: &Ops<'g>, cfg: &Flux3KleinConfig, latent: Value<'g>, txt_in: Value<'g>,
    t_sin: Value<'g>, t_zero_sin: Value<'g>, cos_joint: Value<'g>, sin_joint: Value<'g>,
    t_target_sin: Option<Value<'g>>, ref_latents: Option<Value<'g>>, attention: &DenseAttention,
) -> Result<Value<'g>> {
    let d = cfg.dim;
    let (img_tokens, txt_tokens) = (ops.shape(latent)?[0], ops.shape(txt_in)?[0]);

    let img_act = embed_timestep(ops, t_sin, t_target_sin, d)?;
    let early_mod_img = ops.sub("early_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let single_mod_img = ops.sub("single_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let mod_final = ops.sub("norm_out").linear("linear", img_act, 2 * d)?;
    let img_in = ops.sub("x_embedders").linear("image", latent, d)?;

    let cond_act = embed_timestep(ops, t_zero_sin, t_target_sin, d)?;
    let early_mod_txt = ops.sub("early_stream_modulations.txt").linear("linear", cond_act, 3 * d)?;
    let single_mod_txt = ops.sub("single_stream_modulations.txt").linear("linear", cond_act, 3 * d)?;

    let ref_pre = match ref_latents {
        Some(rl) => Some((
            ops.sub("x_embedders").linear("image_cond", rl, d)?,
            ops.sub("early_stream_modulations.image_cond").linear("linear", cond_act, 3 * d)?,
            ops.sub("single_stream_modulations.image_cond").linear("linear", cond_act, 3 * d)?,
            ops.shape(rl)?[0],
        )),
        None => None,
    };

    let img_h = run_mode_blocks(ops, KleinModeStream::Image, img_in, early_mod_img, ops.slice(cos_joint, 0, 0, img_tokens)?, ops.slice(sin_joint, 0, 0, img_tokens)?, attention, cfg)?;
    let ref_pair = match ref_pre {
        Some((ref_in, em, sm, rt)) => {
            let s = img_tokens + txt_tokens;
            Some((run_mode_blocks(ops, KleinModeStream::ImageCond, ref_in, em, ops.slice(cos_joint, 0, s, rt)?, ops.slice(sin_joint, 0, s, rt)?, attention, cfg)?, sm))
        }
        None => None,
    };
    let txt_h = run_mode_blocks(ops, KleinModeStream::Text, txt_in, early_mod_txt, ops.slice(cos_joint, 0, img_tokens, txt_tokens)?, ops.slice(sin_joint, 0, img_tokens, txt_tokens)?, attention, cfg)?;
    run_joint_blocks_and_head(ops, img_h, txt_h, ref_pair, single_mod_img, single_mod_txt, mod_final, cos_joint, sin_joint, attention, cfg)
}

#[allow(clippy::too_many_arguments)]
pub fn flux3_klein_conditions_forward<'g>(
    ops: &Ops<'g>, cfg: &Flux3KleinConfig, t_zero_sin: Value<'g>, text_embeds: Value<'g>,
    cos_txt: Value<'g>, sin_txt: Value<'g>, ref_inputs: Option<(Value<'g>, Value<'g>, Value<'g>)>, attention: &DenseAttention,
) -> Result<Vec<Value<'g>>> {
    let d = cfg.dim;
    let cond_act = embed_timestep(ops, t_zero_sin, None, d)?;
    let early_mod_txt = ops.sub("early_stream_modulations.txt").linear("linear", cond_act, 3 * d)?;
    let single_mod_txt = ops.sub("single_stream_modulations.txt").linear("linear", cond_act, 3 * d)?;
    let txt_in = flux3_klein_project_text(ops, cfg, text_embeds)?;
    let ref_out = match ref_inputs {
        Some((rl, cr, sr)) => {
            let em = ops.sub("early_stream_modulations.image_cond").linear("linear", cond_act, 3 * d)?;
            let sm = ops.sub("single_stream_modulations.image_cond").linear("linear", cond_act, 3 * d)?;
            Some((run_mode_blocks(ops, KleinModeStream::ImageCond, ops.sub("x_embedders").linear("image_cond", rl, d)?, em, cr, sr, attention, cfg)?, sm))
        }
        None => None,
    };
    let mut outs = vec![run_mode_blocks(ops, KleinModeStream::Text, txt_in, early_mod_txt, cos_txt, sin_txt, attention, cfg)?, single_mod_txt];
    if let Some((rh, sm)) = ref_out { outs.extend([rh, sm]); }
    Ok(outs)
}

/// Per-step target image prologue (`x_embedders.image` + `mode_blocks.image` + image/final
/// AdaLN modulations) returning `[img_h, single_mod_img, mod_final]` for FLUX.3 Klein Base
/// (`cfg.flow_map == false`) per-block 3-tier [`strassen::KvCache`] denoising (`cr-612`).
///
/// Only valid for Base (`flow_map == false`) where `[txt, refs]` share a strictly step-invariant
/// `cond_act(t_zero, None)`; Distilled (`flow_map == true`) varies `t_target_sin = sigma_next` on
/// every step for both `txt` and `refs`, so `KvCache` is intentionally disabled there.
#[allow(clippy::too_many_arguments)]
pub fn flux3_klein_step_image_prologue<'g>(
    ops: &Ops<'g>,
    cfg: &Flux3KleinConfig,
    latent: Value<'g>,
    t_sin: Value<'g>,
    cos_img: Value<'g>,
    sin_img: Value<'g>,
    attention: &DenseAttention,
) -> Result<Vec<Value<'g>>> {
    let d = cfg.dim;
    let x_bf16 = if ops.dtype(latent)? == DType::Bf16 {
        latent
    } else {
        ops.cast(latent, DType::Bf16)?
    };
    let img_act = embed_timestep(ops, t_sin, None, d)?;
    let early_mod_img = ops.sub("early_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let single_mod_img = ops.sub("single_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let mod_final = ops.sub("norm_out").linear("linear", img_act, 2 * d)?;
    let img_in = ops.sub("x_embedders").linear("image", x_bf16, d)?;
    let img_h = run_mode_blocks(ops, KleinModeStream::Image, img_in, early_mod_img, cos_img, sin_img, attention, cfg)?;
    Ok(vec![img_h, single_mod_img, mod_final])
}

/// Single-block capture pass for `single_transformer_blocks.{idx}` over full `[img, txt, (refs)]`
/// (either `batch = 1` or batched `batch = 2` CFG when `neg_mod_txt` is `Some`), capturing
/// post-RoPE `[batch, txt_tokens + ref_tokens, H, HD]` `(k_prefix, v_prefix)` into 3-tier
/// [`strassen::KvCache`] (`cr-612`).
///
/// Modulation is expanded from compact `[1, 3 * D]` rows inside the block so Strassen Pass E
/// streams modulation rows directly without materializing full `[seq, D]` buffers.
#[allow(clippy::too_many_arguments)]
pub fn flux3_klein_single_block_capture<'g>(
    ops: &Ops<'g>,
    cfg: &Flux3KleinConfig,
    idx: usize,
    joint: Value<'g>,
    single_mod_img: Value<'g>,
    single_mod_txt: Value<'g>,
    single_mod_ref: Option<Value<'g>>,
    neg_mod_txt: Option<Value<'g>>,
    cos_joint: Value<'g>,
    sin_joint: Value<'g>,
    img_tokens: usize,
    txt_tokens: usize,
    ref_tokens: usize,
    capture_kv: bool,
    attention: &DenseAttention,
) -> Result<Vec<Value<'g>>> {
    let d = cfg.dim;
    let build_branch_mod = |txt_m_row: Value<'g>| -> Result<ModTriple<'g>> {
        let img_m = expand_mod(ops, single_mod_img, d, img_tokens)?;
        let txt_m = expand_mod(ops, txt_m_row, d, txt_tokens)?;
        if let Some(ref_m_row) = single_mod_ref && ref_tokens > 0 {
            let ref_m = expand_mod(ops, ref_m_row, d, ref_tokens)?;
            concat_mods(ops, &[img_m, txt_m, ref_m])
        } else {
            concat_mods(ops, &[img_m, txt_m])
        }
    };
    let (batch, joint_mod) = if let Some(neg_m_row) = neg_mod_txt {
        let cond_m = build_branch_mod(single_mod_txt)?;
        let uncond_m = build_branch_mod(neg_m_row)?;
        (2usize, concat_mods(ops, &[cond_m, uncond_m])?)
    } else {
        (1usize, build_branch_mod(single_mod_txt)?)
    };
    let prefix_len = txt_tokens + ref_tokens;
    let kv_mode = if capture_kv && prefix_len > 0 {
        KleinBlockKvMode::Capture {
            prefix_start: img_tokens,
            prefix_len,
        }
    } else {
        KleinBlockKvMode::None
    };
    let layer_id = flux3_single_block_layer_id(cfg, idx);
    let (next_joint, kv_opt) = ops.block(idx, "single_transformer_blocks", |blk| {
        klein_parallel_block_kv(
            blk, joint, joint_mod, cos_joint, sin_joint, batch, layer_id, attention, cfg, kv_mode,
        )
    })?;
    if let Some((k_p, v_p)) = kv_opt {
        Ok(vec![next_joint, k_p, v_p])
    } else {
        Ok(vec![next_joint])
    }
}

/// Single-block cached reuse pass for `single_transformer_blocks.{idx}` running ONLY live target
/// image tokens (`[batch * img_tokens, D]`) attending over `[k_prefix, k_live]` streamed from
/// 3-tier [`strassen::KvCache`] via [`DenseAttention::apply_with_kv_prefix`] (`cr-612`).
///
/// Uses zero-copy `Rows::PerBatch` modulation and skips all `[txt, refs]` QKV + FFN projections.
#[allow(clippy::too_many_arguments)]
pub fn flux3_klein_single_block_reuse<'g>(
    ops: &Ops<'g>,
    cfg: &Flux3KleinConfig,
    idx: usize,
    img_h: Value<'g>,
    single_mod_img: Value<'g>,
    cos_img: Value<'g>,
    sin_img: Value<'g>,
    kv_prefix: (Value<'g>, Value<'g>),
    batch: usize,
    attention: &DenseAttention,
) -> Result<Value<'g>> {
    let d = cfg.dim;
    let mut mod3 = slice_mod(ops, single_mod_img, d)?;
    if batch > 1 {
        mod3.shift = ops.expand(mod3.shift, &[batch, d])?;
        mod3.scale = ops.expand(mod3.scale, &[batch, d])?;
        mod3.gate = ops.expand(mod3.gate, &[batch, d])?;
    }
    let layer_id = flux3_single_block_layer_id(cfg, idx);
    ops.block(idx, "single_transformer_blocks", |blk| {
        klein_parallel_block_kv(
            blk,
            img_h,
            mod3,
            cos_img,
            sin_img,
            batch,
            layer_id,
            attention,
            cfg,
            KleinBlockKvMode::Reuse {
                k_prefix: kv_prefix.0,
                v_prefix: kv_prefix.1,
            },
        )
        .map(|(out, _)| out)
    })
}

/// Final `norm_out` + `proj_out` velocity head for single (`batch = 1`) or batched (`batch = 2`)
/// target image hidden states `[batch * img_tokens, D]` -> `[batch * img_tokens, out_channels]`.
pub fn flux3_klein_project_head<'g>(
    ops: &Ops<'g>,
    cfg: &Flux3KleinConfig,
    img_hidden: Value<'g>,
    mod_final: Value<'g>,
    img_tokens: usize,
    batch: usize,
) -> Result<Value<'g>> {
    let d = cfg.dim;
    let img_3d = ops.reshape(img_hidden, [batch, img_tokens, d])?;
    let scale = if batch > 1 {
        ops.expand(ops.slice(mod_final, 1, 0, d)?, &[batch, d])?
    } else {
        ops.slice(mod_final, 1, 0, d)?
    };
    let shift = if batch > 1 {
        ops.expand(ops.slice(mod_final, 1, d, d)?, &[batch, d])?
    } else {
        ops.slice(mod_final, 1, d, d)?
    };
    let final_mod = Mod {
        scale,
        shift: Some(shift),
        rows: Rows::PerBatch,
    };
    ops.linear(
        "proj_out",
        ops.reshape(ops.modulate(img_3d, &final_mod, Norm::LAYER, cfg.eps)?, [batch * img_tokens, d])?,
        cfg.out_channels,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn flux3_klein_cached_step_forward<'g>(
    ops: &Ops<'g>, cfg: &Flux3KleinConfig, latent: Value<'g>, t_sin: Value<'g>,
    txt_hidden: Value<'g>, single_mod_txt: Value<'g>, cos_joint: Value<'g>, sin_joint: Value<'g>,
    ref_cached: Option<(Value<'g>, Value<'g>)>, neg_branch: Option<(Value<'g>, Value<'g>, Value<'g>, Value<'g>, f32)>,
    attention: &DenseAttention,
) -> Result<Value<'g>> {
    let (d, img_tokens) = (cfg.dim, ops.shape(latent)?[0]);
    let img_act = embed_timestep(ops, t_sin, None, d)?;
    let early_mod_img = ops.sub("early_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let single_mod_img = ops.sub("single_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let mod_final = ops.sub("norm_out").linear("linear", img_act, 2 * d)?;
    let img_in = ops.sub("x_embedders").linear("image", latent, d)?;
    let img_h = run_mode_blocks(ops, KleinModeStream::Image, img_in, early_mod_img, ops.slice(cos_joint, 0, 0, img_tokens)?, ops.slice(sin_joint, 0, 0, img_tokens)?, attention, cfg)?;

    let Some((neg_txt, neg_mod_txt, cos_neg, sin_neg, guidance)) = neg_branch else {
        return run_joint_blocks_and_head(ops, img_h, txt_hidden, ref_cached, single_mod_img, single_mod_txt, mod_final, cos_joint, sin_joint, attention, cfg);
    };
    let (cond_v, uncond_v) = if ops.shape(txt_hidden)?[0] == ops.shape(neg_txt)?[0] {
        let (cond_j, cond_m) = build_joint_inputs(ops, img_h, txt_hidden, ref_cached, single_mod_img, single_mod_txt, d)?;
        let (uncond_j, uncond_m) = build_joint_inputs(ops, img_h, neg_txt, ref_cached, single_mod_img, neg_mod_txt, d)?;
        let joint_seq = ops.shape(cond_j)?[0];
        let mut joint2 = ops.concat(&[cond_j, uncond_j], 0)?;
        let joint_mod2 = concat_mods(ops, &[cond_m, uncond_m])?;
        for idx in 0..cfg.num_single_blocks {
            let layer_id = flux3_single_block_layer_id(cfg, idx);
            joint2 = ops.block(idx, "single_transformer_blocks", |blk| klein_parallel_block(blk, joint2, joint_mod2, cos_joint, sin_joint, 2, layer_id, attention, cfg))?;
        }
        let both_img = ops.reshape(ops.concat(&[ops.slice(joint2, 0, 0, img_tokens)?, ops.slice(joint2, 0, joint_seq, img_tokens)?], 0)?, [2, img_tokens, d])?;
        let final_mod = Mod {
            scale: ops.expand(ops.slice(mod_final, 1, 0, d)?, &[2, d])?,
            shift: Some(ops.expand(ops.slice(mod_final, 1, d, d)?, &[2, d])?),
            rows: Rows::PerBatch,
        };
        let both_v = ops.linear("proj_out", ops.reshape(ops.modulate(both_img, &final_mod, Norm::LAYER, cfg.eps)?, [2 * img_tokens, d])?, cfg.out_channels)?;
        (ops.slice(both_v, 0, 0, img_tokens)?, ops.slice(both_v, 0, img_tokens, img_tokens)?)
    } else {
        (
            run_joint_blocks_and_head(ops, img_h, txt_hidden, ref_cached, single_mod_img, single_mod_txt, mod_final, cos_joint, sin_joint, attention, cfg)?,
            run_joint_blocks_and_head(ops, img_h, neg_txt, ref_cached, single_mod_img, neg_mod_txt, mod_final, cos_neg, sin_neg, attention, cfg)?,
        )
    };
    let (c32, u32) = (ops.cast(cond_v, DType::F32)?, ops.cast(uncond_v, DType::F32)?);
    ops.add(u32, ops.scale(ops.subtract(c32, u32)?, guidance)?)
}

/// Batched/sequential CFG velocity prediction pair `(cond, uncond)` for [`Request::sample`]
/// with [`Guided<T>`] (`Branches<(txt_hidden, single_mod_txt, cos_joint, sin_joint, ref_cached)>`).
///
/// Shares the single `mode_blocks.image` forward across both branches and runs `single_transformer_blocks`
/// as one batched `B = 2` pass whenever `cond` and `uncond` token lengths match (zero speed regression
/// vs the handwritten CFG loop; `Request::sample` applies on-device F32 CFG guidance).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn flux3_klein_cached_step_pair<'g>(
    ops: &Ops<'g>,
    cfg: &Flux3KleinConfig,
    latent: Value<'g>,
    t_sin: Value<'g>,
    branches: Branches<(Value<'g>, Value<'g>, Value<'g>, Value<'g>, Option<(Value<'g>, Value<'g>)>)>,
    attention: &DenseAttention,
) -> Result<Preds<'g>> {
    let (d, img_tokens) = (cfg.dim, ops.shape(latent)?[0]);
    let (txt_hidden, single_mod_txt, cos_joint, sin_joint, ref_cached) = branches.cond;
    let (neg_txt, neg_mod_txt, cos_neg, sin_neg, neg_ref_cached) = branches.uncond;

    let img_act = embed_timestep(ops, t_sin, None, d)?;
    let early_mod_img = ops.sub("early_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let single_mod_img = ops.sub("single_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let mod_final = ops.sub("norm_out").linear("linear", img_act, 2 * d)?;
    let img_in = ops.sub("x_embedders").linear("image", latent, d)?;
    let img_h = run_mode_blocks(
        ops,
        KleinModeStream::Image,
        img_in,
        early_mod_img,
        ops.slice(cos_joint, 0, 0, img_tokens)?,
        ops.slice(sin_joint, 0, 0, img_tokens)?,
        attention,
        cfg,
    )?;

    if ops.shape(txt_hidden)?[0] == ops.shape(neg_txt)?[0] {
        let (cond_j, cond_m) = build_joint_inputs(ops, img_h, txt_hidden, ref_cached, single_mod_img, single_mod_txt, d)?;
        let (uncond_j, uncond_m) = build_joint_inputs(ops, img_h, neg_txt, neg_ref_cached, single_mod_img, neg_mod_txt, d)?;
        let joint_seq = ops.shape(cond_j)?[0];
        let mut joint2 = ops.concat(&[cond_j, uncond_j], 0)?;
        let joint_mod2 = concat_mods(ops, &[cond_m, uncond_m])?;
        for idx in 0..cfg.num_single_blocks {
            let layer_id = flux3_single_block_layer_id(cfg, idx);
            joint2 = ops.block(idx, "single_transformer_blocks", |blk| {
                klein_parallel_block(blk, joint2, joint_mod2, cos_joint, sin_joint, 2, layer_id, attention, cfg)
            })?;
        }
        let both_img = ops.reshape(
            ops.concat(&[ops.slice(joint2, 0, 0, img_tokens)?, ops.slice(joint2, 0, joint_seq, img_tokens)?], 0)?,
            [2, img_tokens, d],
        )?;
        let final_mod = Mod {
            scale: ops.expand(ops.slice(mod_final, 1, 0, d)?, &[2, d])?,
            shift: Some(ops.expand(ops.slice(mod_final, 1, d, d)?, &[2, d])?),
            rows: Rows::PerBatch,
        };
        let both_v = ops.linear(
            "proj_out",
            ops.reshape(ops.modulate(both_img, &final_mod, Norm::LAYER, cfg.eps)?, [2 * img_tokens, d])?,
            cfg.out_channels,
        )?;
        let cond_v = ops.slice(both_v, 0, 0, img_tokens)?;
        let uncond_v = ops.slice(both_v, 0, img_tokens, img_tokens)?;
        Ok(Preds::joint(cond_v, uncond_v))
    } else {
        let cond_v = run_joint_blocks_and_head(ops, img_h, txt_hidden, ref_cached, single_mod_img, single_mod_txt, mod_final, cos_joint, sin_joint, attention, cfg)?;
        let uncond_v = run_joint_blocks_and_head(ops, img_h, neg_txt, neg_ref_cached, single_mod_img, neg_mod_txt, mod_final, cos_neg, sin_neg, attention, cfg)?;
        Ok(Preds::joint(cond_v, uncond_v))
    }
}

fn record_manifest_graph(cfg: &Flux3KleinConfig, resolver: &dyn WeightResolver) -> Result<OpGraph> {
    record_graph(cfg, resolver, [1, 1, 1])
}

/// One step with that many image, text and reference tokens.
fn record_graph(cfg: &Flux3KleinConfig, resolver: &dyn WeightResolver, [img, txt, refs]: [usize; 3]) -> Result<OpGraph> {
    let half_hd = cfg.head_dim / 2;
    let mut descs = vec![
        ("latent", TensorDesc::contiguous(vec![img, cfg.in_channels], DType::Bf16)),
        ("text_embeds", TensorDesc::contiguous(vec![txt, cfg.joint_attention_dim], DType::Bf16)),
        ("t_sin", TensorDesc::contiguous(vec![1, cfg.timestep_channels], DType::Bf16)),
        ("t_zero_sin", TensorDesc::contiguous(vec![1, cfg.timestep_channels], DType::Bf16)),
        ("cos_joint", TensorDesc::contiguous(vec![img + txt + refs, half_hd], DType::F32)),
        ("sin_joint", TensorDesc::contiguous(vec![img + txt + refs, half_hd], DType::F32)),
    ];
    if cfg.flow_map {
        descs.push(("t_target_sin", TensorDesc::contiguous(vec![1, cfg.timestep_channels], DType::Bf16)));
    }
    if refs > 0 {
        descs.push(("ref_latents", TensorDesc::contiguous(vec![refs, cfg.cond_in_channels], DType::Bf16)));
    }
    Ops::record(&descs, resolver, |ops, ins| {
        let (t_target, ref_lat) = if cfg.flow_map { (Some(ins[6]), ins.get(7).copied()) } else { (None, ins.get(6).copied()) };
        flux3_klein_forward(ops, cfg, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], t_target, ref_lat, &DenseAttention::default())
    })
}

/// Derive [`WeightManifest`] directly from ONE recording of [`flux3_klein_forward`].
pub fn derive_manifest_from_author_forward(
    cfg: &Flux3KleinConfig,
) -> strassen::Result<WeightManifest> {
    cfg.validate()?;
    let graph = record_manifest_graph(cfg, &ProbeWeightResolver)
        .map_err(|e| strassen::Error::Config(e.to_string()))?;
    derive_manifest_from_graph(&graph, is_quantizable_block_linear)
        .map_err(|e| strassen::Error::Config(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use strassen::author::MemoryWeightResolver;
    use strassen::exec::{
        ExecTarget, HardwareBudget, WeightEncoding, bind_cuda_plan, compile_plan_ladder_prepared,
    };

    #[test]
    fn flux3_klein_forward_binds_cleanly_on_sm120_bf16_and_int8() {
        let cfg = Flux3KleinConfig {
            dim: 256, num_heads: 2, head_dim: 128, mlp_ratio: 1.0,
            in_channels: 128, cond_in_channels: 128, out_channels: 128,
            joint_attention_dim: 256, timestep_channels: 256,
            num_mode_blocks: 1, num_single_blocks: 1, eps: 1e-6,
            rope_theta: 10_000.0, axes_dims_rope: [32, 32, 32, 32], flow_map: true,
        };
        let manifest = derive_manifest_from_author_forward(&cfg).unwrap();
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30, vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0,
        };
        for use_int8 in [false, true] {
            let mut r = MemoryWeightResolver::new();
            for t in &manifest.weights {
                let shape: Vec<usize> = t.shape.to_u64_vec().into_iter().map(|d| d as usize).collect();
                let enc = if use_int8 && t.quantizable { WeightEncoding::Int8 } else { WeightEncoding::Bf16 };
                r.insert_shaped("model", &t.key, shape, enc).unwrap();
            }
            let g = record_manifest_graph(&cfg, &r).unwrap();
            let ladder = compile_plan_ladder_prepared(&g, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 20)).unwrap();
            for plan in ladder.plans().unwrap() {
                bind_cuda_plan(&g, plan).unwrap();
            }
        }
    }

    /// Shift, scale and gate of the single blocks are cut out of one small value, which has to stay until the last
    /// block for none of the three to be written out for every token.
    #[test]
    fn a_step_at_its_real_width_writes_no_modulation_out() {
        let cfg = Flux3KleinConfig::distilled();
        let mut r = MemoryWeightResolver::new();
        for t in derive_manifest_from_author_forward(&cfg).unwrap().weights {
            let shape: Vec<usize> = t.shape.to_u64_vec().into_iter().map(|d| d as usize).collect();
            let enc = if t.quantizable { WeightEncoding::Int8 } else { WeightEncoding::Bf16 };
            r.insert_shaped("model", &t.key, shape, enc).unwrap();
        }
        let budget = HardwareBudget {
            usable_vram_bytes: 64 << 30, vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0, steps: 4, block_compute_ms_hint: 10.0,
        };
        let streamed = [[1024, 512, 0], [4096, 512, 0], [1024, 512, 1024], [4096, 512, 1024]].map(|tokens| {
            let g = record_graph(&cfg, &r, tokens).unwrap();
            let ladder = compile_plan_ladder_prepared(&g, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 20)).unwrap();
            ladder.primary().unwrap().segment_opts.iter().map(|s| s.plan.segmented_broadcast.len()).sum::<usize>()
        });
        assert_eq!(streamed, [3; 4]);
    }

    /// 4 MP from five references, with the attention in groups of heads as where a step doesn't fit whole (cr-619): every plan
    /// there is passes the checks it gets before it runs, though its blocks share shift, scale and gate. And each norm is
    /// merged with the projections in 8 bits that read it, as in the whole, or the picture would be another one.
    #[test]
    fn a_step_in_groups_of_heads_is_planned_as_the_whole() {
        use strassen::exec::planner::{PlanSearchPolicy, compile_plan_ladder_prepared_with_policy};
        let cfg = Flux3KleinConfig { num_mode_blocks: 2, num_single_blocks: 3, ..Flux3KleinConfig::distilled() };
        let mut r = MemoryWeightResolver::new();
        for t in derive_manifest_from_author_forward(&cfg).unwrap().weights {
            let shape: Vec<usize> = t.shape.to_u64_vec().into_iter().map(|d| d as usize).collect();
            let enc = if t.quantizable { WeightEncoding::Int8 } else { WeightEncoding::Bf16 };
            r.insert_shaped("model", &t.key, shape, enc).unwrap();
        }
        // The merged norms of every plan within `usable`, and the least any of them needs.
        let plans = |graph: &OpGraph, tight, usable| {
            let budget = HardwareBudget { usable_vram_bytes: usable, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 4, block_compute_ms_hint: 10.0 };
            let policy = PlanSearchPolicy { tight, ..PlanSearchPolicy::default() };
            let ladder = compile_plan_ladder_prepared_with_policy(graph, ExecTarget::Sm89, &budget, policy, |_, _| Ok(1 << 20)).unwrap();
            let merged = |plan: &strassen::exec::planner::CompiledPlan| {
                strassen::exec::check::verify_schedule(graph, plan).unwrap();
                bind_cuda_plan(graph, plan).unwrap();
                plan.segment_opts.iter().map(|segment| segment.plan.fused_mod_quant.len()).sum::<usize>()
            };
            (ladder.plans().unwrap().into_iter().map(merged).collect::<Vec<_>>(), ladder.least_bytes().unwrap())
        };
        let whole = record_graph(&cfg, &r, [16_384, 2_048, 5 * 4_096]).unwrap();
        let in_the_whole = plans(&whole, false, 64 << 30).0[0];
        assert_eq!(in_the_whole, 3 * 2 + 3, "one norm for each block: picture, text and references, and those of all three");
        for groups in [2, 8] {
            let cut = strassen::exec::heads::in_groups(&whole, groups).unwrap();
            let (all, least) = plans(&cut, true, 64 << 30);
            // 4 times by rows for each group, and once more for the MLP that reads it too. The text's two blocks are too short to cut.
            for merged in all.into_iter().chain(plans(&cut, true, least).0) {
                assert_eq!(merged, in_the_whole + (2 * 2 + 3) * 4 * groups);
            }
        }
    }

    #[test]
    fn flux3_compressed_ref_rope_preserves_exact_1x1_centroid_half_and_target_invariance() {
        let cfg = Flux3KleinConfig::distilled();
        let full = flux3_rope_tables(2, 4, 3, &[(4, 4)], &cfg).unwrap();
        let comp_coords = vec![Some(vec![(0.0_f32, 0.0_f32), (0.5_f32, 2.5_f32), (3.0_f32, 2.0_f32)])];
        let comp = flux3_rope_tables_with_compressed_refs(
            2,
            4,
            3,
            &[(4, 4, 0, 0)],
            Some(&comp_coords),
            &cfg,
        )
        .unwrap();
        let half = cfg.head_dim / 2;
        fn rope_row<'a>(t: &'a NdRopeTables, tok: usize, half: usize) -> (&'a [f32], &'a [f32]) {
            (
                &t.cos_f32[tok * half..(tok + 1) * half],
                &t.sin_f32[tok * half..(tok + 1) * half],
            )
        }
        // Target image tokens `[0..8)` and text tokens `[8..11)` MUST be bit-exact invariant!
        for tok in 0..11 {
            assert_eq!(rope_row(&comp, tok, half), rope_row(&full, tok, half), "token {tok} must be invariant");
        }
        // Kept 1×1 ref patches `(0, 0)` and `(3, 2)` MUST match unpruned rows bit-for-bit!
        assert_eq!(rope_row(&comp, 11, half), rope_row(&full, 11, half));
        assert_eq!(rope_row(&comp, 13, half), rope_row(&full, 11 + 3 * 4 + 2, half));
        // Pooled 2×2 centroid `(0.5, 2.5)` -> `[0.0, 0.5 * 0.5, 2.5 * 0.5, -1.0]`.
        let axes = cfg.axes_dims_rope.map(|d| RopeAxisSpec::new(d, cfg.rope_theta));
        let expected_mid = NdRope::tables(
            &axes,
            &[[0.0_f32, 0.5 * FLUX3_IMAGE_ROPE_SCALE, 2.5 * FLUX3_IMAGE_ROPE_SCALE, -1.0]],
            RopeLayout::Interleaved,
        )
        .unwrap();
        assert_eq!(rope_row(&comp, 12, half), rope_row(&expected_mid, 0, half));
    }

    #[test]
    fn flux3_klein_attention_routing_protects_cond_txt_stream0_and_qk_outliers() {
        use std::collections::BTreeSet;
        use strassen::adapter::{AttentionBackend, AttentionPolicy};
        use strassen::exec::{OpKind, OperandQuant};

        // 1. Disjoint layer IDs across `mode_blocks.image` (`0..5`) and
        //    `single_transformer_blocks` (`5..33`).
        let full_cfg = Flux3KleinConfig::distilled();
        let mut seen = BTreeSet::new();
        for i in 0..full_cfg.num_mode_blocks {
            assert!(seen.insert(flux3_image_mode_layer_id(i)));
        }
        for i in 0..full_cfg.num_single_blocks {
            assert!(seen.insert(flux3_single_block_layer_id(&full_cfg, i)));
        }
        assert_eq!(seen.len(), full_cfg.num_mode_blocks + full_cfg.num_single_blocks);
        assert_eq!(flux3_single_block_layer_id(&full_cfg, 0), 5);
        assert_eq!(flux3_single_block_layer_id(&full_cfg, 23), 28);

        // 2. QK-norm outlier scanner ALWAYS protects block 0 of BOTH streams (`0` and `5`) even on
        //    flat weights, AND detects `single_transformer_blocks.23` (`28`) / `mode_blocks.image.*`.
        let flat = vec![1.0_f32; 128];
        assert_eq!(
            detect_flux3_klein_outlier_qk_layers_with(|_| Some(flat.clone()), &full_cfg),
            vec![0, 5]
        );
        let mut spiked_k = vec![1.0_f32; 128];
        spiked_k[7] = 4.0;
        let mut spiked_q = vec![1.0_f32; 128];
        spiked_q[3] = 3.9;
        let detected = detect_flux3_klein_outlier_qk_layers_with(
            |key| match key {
                "single_transformer_blocks.23.attn.norm_k.weight" => Some(spiked_k.clone()),
                "mode_blocks.image.2.attn.norm_q.weight" => Some(spiked_q.clone()),
                _ => Some(flat.clone()),
            },
            &full_cfg,
        );
        assert_eq!(detected, vec![0, 2, 5, 28]);

        // 3. Under `Int8Mma` (`min_seq_len = 0`), verify exact routing across ALL 4 stacks:
        //    - ALL `txt_mode_blocks.*` -> exact 16-bit (matching BFL upstream)
        //    - ALL `mode_blocks.image_cond.*` (incl. `.1`) -> exact 16-bit (matching BFL upstream)
        //    - `mode_blocks.image.0` -> exact; `mode_blocks.image.1..` -> Int8Mma (unless outlier)
        //    - `single_transformer_blocks.0` -> exact (no #6112 regression!);
        //      detected outlier `single_transformer_blocks.2` -> exact;
        //      non-outlier `single_transformer_blocks.{1,3}` -> Int8Mma.
        let tiny_cfg = Flux3KleinConfig {
            dim: 256, num_heads: 2, head_dim: 128, mlp_ratio: 1.0,
            in_channels: 128, cond_in_channels: 128, out_channels: 128,
            joint_attention_dim: 256, timestep_channels: 256,
            num_mode_blocks: 3, num_single_blocks: 4, eps: 1e-6,
            rope_theta: 10_000.0, axes_dims_rope: [32, 32, 32, 32], flow_map: false,
        };
        let mut r = MemoryWeightResolver::new();
        for t in derive_manifest_from_author_forward(&tiny_cfg).unwrap().weights {
            let shape: Vec<usize> = t.shape.to_u64_vec().into_iter().map(|d| d as usize).collect();
            r.insert_shaped("model", &t.key, shape, WeightEncoding::Bf16).unwrap();
        }
        let outliers = detect_flux3_klein_outlier_qk_layers_with(
            |key| match key {
                "single_transformer_blocks.2.attn.norm_k.weight" => Some(spiked_k.clone()),
                _ => Some(flat.clone()),
            },
            &tiny_cfg,
        );
        assert_eq!(outliers, vec![0, 3, 5]);
        let int8_pol = AttentionPolicy::auto()
            .with_backend(AttentionBackend::Int8Mma)
            .with_min_seq_len(0);
        let attention = DenseAttention::from_policy(int8_pol).with_outlier_layers(outliers);

        let half_hd = tiny_cfg.head_dim / 2;
        let descs = vec![
            ("latent", TensorDesc::contiguous(vec![128, tiny_cfg.in_channels], DType::Bf16)),
            ("text_embeds", TensorDesc::contiguous(vec![128, tiny_cfg.joint_attention_dim], DType::Bf16)),
            ("t_sin", TensorDesc::contiguous(vec![1, tiny_cfg.timestep_channels], DType::Bf16)),
            ("t_zero_sin", TensorDesc::contiguous(vec![1, tiny_cfg.timestep_channels], DType::Bf16)),
            ("cos_joint", TensorDesc::contiguous(vec![384, half_hd], DType::F32)),
            ("sin_joint", TensorDesc::contiguous(vec![384, half_hd], DType::F32)),
            ("ref_latents", TensorDesc::contiguous(vec![128, tiny_cfg.cond_in_channels], DType::Bf16)),
        ];
        let g = Ops::record(&descs, &r, |ops, v| {
            flux3_klein_forward(ops, &tiny_cfg, v[0], v[1], v[2], v[3], v[4], v[5], None, Some(v[6]), &attention)
        })
        .unwrap();

        let mut checked = 0usize;
        for node in &g.nodes {
            if matches!(node.op, OpKind::Attention(_)) {
                let is_exact = !node.precision.allowed_operand_quant.contains(OperandQuant::Int8);
                let should_be_exact = node.name.starts_with("txt_mode_blocks.")
                    || node.name.starts_with("mode_blocks.image_cond.")
                    || node.name.starts_with("mode_blocks.image.0.")
                    || node.name.starts_with("single_transformer_blocks.0.")
                    || node.name.starts_with("single_transformer_blocks.2.");
                assert_eq!(
                    is_exact, should_be_exact,
                    "attention node {}: expected exact={should_be_exact}, got exact={is_exact}",
                    node.name
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 3 * 3 + 4);
    }
}
