//! Pure FLUX.3 Image Klein DiT mathematics (`Flux3Transformer2DModel`, 359/357 zero-bias tensors,
//! 43 uniform parallel blocks) authored strictly on `strassen::prelude::*` (`Ops<'g>`, `Value<'g>`,
//! `Mod`, `Norm::LAYER`, `Rows`, `Attn`, `NdRope`).
//!
//! Uses exact F32 AdaLN (`ops.modulate`), exact F32 gated residuals (`ops.gate_residual`),
//! zero-copy `Rows::PerBatch` modulation for mode blocks, single-op `ops.expand` modulation for
//! multi-segment single blocks, consecutive Q/K/V projections for INT8 Hadamard-quantize reuse,
//! and single-source manifest derivation via `derive_manifest_from_graph`.

#![forbid(unsafe_code)]

#[cfg(test)]
use strassen::author::WeightResolver;
use strassen::author::{ProbeWeightResolver, derive_manifest_from_graph};
use strassen::diffusion::{SinusoidalTimestepConfig, sinusoidal_timestep_embedding_bf16};
#[cfg(test)]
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

fn expand_mod<'g>(ops: &Ops<'g>, m: ModTriple<'g>, d: usize, seq: usize) -> Result<ModTriple<'g>> {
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

/// Uniform FLUX.3 Klein parallel block (`KleinBlock`, 8 zero-bias weights):
/// exact F32 AdaLN (`ops.modulate`), consecutive Q/K/V linears (enabling 1× INT8 Hadamard-quantize
/// reuse across Q/K/V), FP32 Q/K RMSNorm + 4D interleaved RoPE, parallel SwiGLU (`gate_first=true`),
/// and exact F32 gated residual (`ops.gate_residual`).
#[allow(clippy::too_many_arguments)]
fn klein_parallel_block<'g>(
    blk: &Ops<'g>, x: Value<'g>, mod3: ModTriple<'g>, cos: Value<'g>, sin: Value<'g>,
    batch: usize, layer: usize, attention: &DenseAttention, cfg: &Flux3KleinConfig,
) -> Result<Value<'g>> {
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
    let attended = attention.apply(&attn, layer, q, &[(k, v)])?;
    let combined = blk.add(attn.sub("to_out").linear("0", attn.reshape(attended, [total_rows, d])?, d)?, ff_out)?;
    if matches!(mod3.rows, Rows::PerBatch) {
        blk.reshape(blk.gate_residual(blk.reshape(x, [batch, seq, d])?, blk.reshape(combined, [batch, seq, d])?, mod3.gate, mod3.rows, GateMode::Linear)?, [total_rows, d])
    } else {
        blk.gate_residual(x, combined, mod3.gate, mod3.rows, GateMode::Linear)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_mode_blocks<'g>(
    ops: &Ops<'g>, collection: &str, mut h: Value<'g>, mod_row: Value<'g>,
    cos: Value<'g>, sin: Value<'g>, attention: &DenseAttention, cfg: &Flux3KleinConfig,
) -> Result<Value<'g>> {
    let mod3 = slice_mod(ops, mod_row, cfg.dim)?;
    for idx in 0..cfg.num_mode_blocks {
        h = ops.block(idx, collection, |blk| klein_parallel_block(blk, h, mod3, cos, sin, 1, idx, attention, cfg))?;
    }
    Ok(h)
}

/// What one pass reads beside the picture: its text, its references, and the positions of all of it.
#[derive(Clone, Copy)]
struct Pass<'g> {
    txt_h: Value<'g>,
    single_mod_txt: Value<'g>,
    ref_pair: Option<(Value<'g>, Value<'g>)>,
    cos: Value<'g>,
    sin: Value<'g>,
}

/// The joint blocks and the head for each of `passes`, such as with the prompt and with the negative one. `together` they're one
/// batch, for which their texts have to be equally long. Otherwise one pass's attention is there at a time, which needs far less
/// memory. Either way all passes go through a block before the next one, so its weights are read once.
fn run_joint_blocks_and_head<'g, const N: usize>(
    ops: &Ops<'g>, img_h: Value<'g>, single_mod_img: Value<'g>, mod_final: Value<'g>, passes: [Pass<'g>; N], together: bool,
    attention: &DenseAttention, cfg: &Flux3KleinConfig,
) -> Result<[Value<'g>; N]> {
    let (d, img_tokens) = (cfg.dim, ops.shape(img_h)?[0]);
    let batch = if together { N } else { 1 };
    let mut joints = Vec::with_capacity(N);
    for passes in passes.chunks(batch) {
        // The picture, the text and the references of each pass, each with one shift, scale and gate for all of its rows.
        let parts = passes.iter().flat_map(|pass| [Some((img_h, single_mod_img)), Some((pass.txt_h, pass.single_mod_txt)), pass.ref_pair]);
        let parts = parts.flatten().collect::<Vec<_>>();
        let rows = parts.iter().map(|&(h, _)| h).collect::<Vec<_>>();
        let mods = parts.iter().map(|&(h, row)| Ok((slice_mod(ops, row, d)?, ops.shape(h)?[0]))).collect::<Result<Vec<_>>>()?;
        joints.push((ops.concat(&rows, 0)?, mods, passes[0]));
    }
    for idx in 0..cfg.num_single_blocks {
        ops.block(idx, "single_transformer_blocks", |blk| {
            for (h, mods, pass) in &mut joints {
                // Spread over the rows here and not once for all blocks, or they'd take room on the card throughout.
                let spread = mods.iter().map(|&(one, rows)| expand_mod(blk, one, d, rows)).collect::<Result<Vec<_>>>()?;
                *h = klein_parallel_block(blk, *h, concat_mods(blk, &spread)?, pass.cos, pass.sin, batch, idx, attention, cfg)?;
            }
            Ok(())
        })?;
    }
    // Passes with equally long texts share the last product, together or not: a matrix product rounds by how many rows it has, and
    // this one's rounding is what a picture differs by (cr-733).
    let alike = passes.iter().all(|pass| ops.shape(pass.txt_h).ok() == ops.shape(passes[0].txt_h).ok());
    let mut targets = Vec::with_capacity(N);
    for at in 0..N {
        let h = joints[at / batch].0;
        targets.push(ops.slice(h, 0, ops.shape(h)?[0] / batch * (at % batch), img_tokens)?);
    }
    let [scale, shift] = [ops.slice(mod_final, 1, 0, d)?, ops.slice(mod_final, 1, d, d)?];
    let mut out = [img_h; N];
    for (out, targets) in out.chunks_mut(if alike { N } else { 1 }).zip(targets.chunks(if alike { N } else { 1 })) {
        let n = targets.len();
        let (rows, scale, shift) = match targets {
            &[one] => (one, scale, shift),
            _ => (ops.concat(targets, 0)?, ops.expand(scale, &[n, d])?, ops.expand(shift, &[n, d])?),
        };
        let mods = Mod { scale, shift: Some(shift), rows: Rows::PerBatch };
        let rows = ops.reshape(ops.modulate(ops.reshape(rows, [n, img_tokens, d])?, &mods, Norm::LAYER, cfg.eps)?, [n * img_tokens, d])?;
        let made = ops.linear("proj_out", rows, cfg.out_channels)?;
        for (at, out) in out.iter_mut().enumerate() {
            *out = if n == 1 { made } else { ops.slice(made, 0, at * img_tokens, img_tokens)? };
        }
    }
    Ok(out)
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

    let img_h = run_mode_blocks(ops, "mode_blocks.image", img_in, early_mod_img, ops.slice(cos_joint, 0, 0, img_tokens)?, ops.slice(sin_joint, 0, 0, img_tokens)?, attention, cfg)?;
    let ref_pair = match ref_pre {
        Some((ref_in, em, sm, rt)) => {
            let s = img_tokens + txt_tokens;
            Some((run_mode_blocks(ops, "mode_blocks.image_cond", ref_in, em, ops.slice(cos_joint, 0, s, rt)?, ops.slice(sin_joint, 0, s, rt)?, attention, cfg)?, sm))
        }
        None => None,
    };
    let txt_h = run_mode_blocks(ops, "txt_mode_blocks", txt_in, early_mod_txt, ops.slice(cos_joint, 0, img_tokens, txt_tokens)?, ops.slice(sin_joint, 0, img_tokens, txt_tokens)?, attention, cfg)?;
    let pass = Pass { txt_h, single_mod_txt, ref_pair, cos: cos_joint, sin: sin_joint };
    let [v] = run_joint_blocks_and_head(ops, img_h, single_mod_img, mod_final, [pass], false, attention, cfg)?;
    Ok(v)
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
            Some((run_mode_blocks(ops, "mode_blocks.image_cond", ops.sub("x_embedders").linear("image_cond", rl, d)?, em, cr, sr, attention, cfg)?, sm))
        }
        None => None,
    };
    let mut outs = vec![run_mode_blocks(ops, "txt_mode_blocks", txt_in, early_mod_txt, cos_txt, sin_txt, attention, cfg)?, single_mod_txt];
    if let Some((rh, sm)) = ref_out { outs.extend([rh, sm]); }
    Ok(outs)
}

#[allow(clippy::too_many_arguments)]
pub fn flux3_klein_cached_step_forward<'g>(
    ops: &Ops<'g>, cfg: &Flux3KleinConfig, latent: Value<'g>, t_sin: Value<'g>,
    txt_hidden: Value<'g>, single_mod_txt: Value<'g>, cos_joint: Value<'g>, sin_joint: Value<'g>,
    ref_cached: Option<(Value<'g>, Value<'g>)>, attention: &DenseAttention,
) -> Result<Value<'g>> {
    let (d, img_tokens) = (cfg.dim, ops.shape(latent)?[0]);
    let img_act = embed_timestep(ops, t_sin, None, d)?;
    let early_mod_img = ops.sub("early_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let single_mod_img = ops.sub("single_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let mod_final = ops.sub("norm_out").linear("linear", img_act, 2 * d)?;
    let img_in = ops.sub("x_embedders").linear("image", latent, d)?;
    let img_h = run_mode_blocks(ops, "mode_blocks.image", img_in, early_mod_img, ops.slice(cos_joint, 0, 0, img_tokens)?, ops.slice(sin_joint, 0, 0, img_tokens)?, attention, cfg)?;
    let pass = Pass { txt_h: txt_hidden, single_mod_txt, ref_pair: ref_cached, cos: cos_joint, sin: sin_joint };
    let [v] = run_joint_blocks_and_head(ops, img_h, single_mod_img, mod_final, [pass], false, attention, cfg)?;
    Ok(v)
}

/// The predictions with the prompt and with the negative one for [`Request::sample`] with [`Guided<T>`]
/// (`Branches<(txt_hidden, single_mod_txt, cos_joint, sin_joint, ref_cached)>`). Both share `mode_blocks.image`. `together` as in
/// [`run_joint_blocks_and_head`].
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn flux3_klein_cached_step_pair<'g>(
    ops: &Ops<'g>,
    cfg: &Flux3KleinConfig,
    latent: Value<'g>,
    t_sin: Value<'g>,
    branches: Branches<(Value<'g>, Value<'g>, Value<'g>, Value<'g>, Option<(Value<'g>, Value<'g>)>)>,
    together: bool,
    attention: &DenseAttention,
) -> Result<Preds<'g>> {
    let (d, img_tokens) = (cfg.dim, ops.shape(latent)?[0]);
    let passes = [branches.cond, branches.uncond].map(|(txt_h, single_mod_txt, cos, sin, ref_pair)| Pass { txt_h, single_mod_txt, ref_pair, cos, sin });
    let (cos_joint, sin_joint) = (passes[0].cos, passes[0].sin);

    let img_act = embed_timestep(ops, t_sin, None, d)?;
    let early_mod_img = ops.sub("early_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let single_mod_img = ops.sub("single_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let mod_final = ops.sub("norm_out").linear("linear", img_act, 2 * d)?;
    let img_in = ops.sub("x_embedders").linear("image", latent, d)?;
    let img_h = run_mode_blocks(
        ops,
        "mode_blocks.image",
        img_in,
        early_mod_img,
        ops.slice(cos_joint, 0, 0, img_tokens)?,
        ops.slice(sin_joint, 0, 0, img_tokens)?,
        attention,
        cfg,
    )?;

    let [cond_v, uncond_v] = run_joint_blocks_and_head(ops, img_h, single_mod_img, mod_final, passes, together, attention, cfg)?;
    Ok(Preds::joint(cond_v, uncond_v))
}

fn klein_step_input_descs(
    cfg: &Flux3KleinConfig,
    [img, txt, refs]: [usize; 3],
) -> Vec<(&'static str, TensorDesc)> {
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
    descs
}

#[cfg(test)]
fn record_manifest_graph(cfg: &Flux3KleinConfig, resolver: &dyn WeightResolver) -> Result<OpGraph> {
    record_graph(cfg, resolver, [1, 1, 1])
}

/// One step with that many image, text and reference tokens.
#[cfg(test)]
fn record_graph(cfg: &Flux3KleinConfig, resolver: &dyn WeightResolver, counts: [usize; 3]) -> Result<OpGraph> {
    let descs = klein_step_input_descs(cfg, counts);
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
    let descs = klein_step_input_descs(cfg, [1, 1, 1]);
    let graph = Ops::record(&descs, &ProbeWeightResolver, |ops, ins| {
        let (t_target, ref_lat) = if cfg.flow_map { (Some(ins[6]), ins.get(7).copied()) } else { (None, ins.get(6).copied()) };
        flux3_klein_forward(ops, cfg, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], t_target, ref_lat, &DenseAttention::default())
    })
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
    fn flux3_klein_forward_binds_cleanly_on_sm120_bf16_int8_and_w4a8() {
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
            steps: 1,
        };
        for encoding in [WeightEncoding::Bf16, WeightEncoding::Int8, WeightEncoding::W4a8] {
            let mut r = MemoryWeightResolver::new();
            for t in &manifest.weights {
                let shape: Vec<usize> = t.shape.to_u64_vec().into_iter().map(|d| d as usize).collect();
                let enc = if t.quantizable { encoding } else { WeightEncoding::Bf16 };
                r.insert_shaped("model", &t.key, shape, enc).unwrap();
            }
            let g = record_manifest_graph(&cfg, &r).unwrap();
            let ladder = compile_plan_ladder_prepared(&g, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 20)).unwrap();
            for plan in ladder.plans().unwrap() {
                bind_cuda_plan(&g, plan).unwrap();
            }
        }
    }

    /// Shift, scale and gate of the single blocks are cut out of one small value and spread in each block, and none of the
    /// three is written out for every token.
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
            steps: 4,
        };
        let streamed = [[1024, 512, 0], [4096, 512, 0], [1024, 512, 1024], [4096, 512, 1024]].map(|tokens| {
            let g = record_graph(&cfg, &r, tokens).unwrap();
            let ladder = compile_plan_ladder_prepared(&g, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 20)).unwrap();
            ladder.primary().unwrap().segment_opts.iter().map(|s| s.plan.segmented_broadcast.len()).sum::<usize>()
        });
        assert_eq!(streamed, [3 * cfg.num_single_blocks; 4]);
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
            let budget = HardwareBudget { usable_vram_bytes: usable, vram_cap_bytes: None, steps: 4 };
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

    /// 4 MP from five references on a card with room for all by the count, that then has less (cr-780): the next plans merge the same
    /// norms with the projections in 8 bits, or the picture would be another one. Only the last resort merges none.
    #[test]
    fn plans_for_less_room_merge_what_the_largest_does() {
        let cfg = Flux3KleinConfig::distilled();
        let mut r = MemoryWeightResolver::new();
        for t in derive_manifest_from_author_forward(&cfg).unwrap().weights {
            let shape: Vec<usize> = t.shape.to_u64_vec().into_iter().map(|d| d as usize).collect();
            let enc = if t.quantizable { WeightEncoding::Int8 } else { WeightEncoding::Bf16 };
            r.insert_shaped("model", &t.key, shape, enc).unwrap();
        }
        let step = record_graph(&cfg, &r, [16_384, 512, 5 * 4_096]).unwrap();
        let budget = HardwareBudget { usable_vram_bytes: 64 << 30, vram_cap_bytes: None, steps: 4 };
        let ladder = compile_plan_ladder_prepared(&step, ExecTarget::Sm89, &budget, |_, _| Ok(1 << 20)).unwrap();
        let plans = ladder.plans().unwrap();
        let merged = plans.iter().map(|plan| plan.segment_opts.iter().map(|segment| segment.plan.fused_mod_quant.len()).sum::<usize>()).collect::<Vec<_>>();
        let peaks = plans.iter().map(|plan| plan.peak_total_vram_bytes >> 20).collect::<Vec<_>>();
        eprintln!("merged norms {merged:?}, MiB {peaks:?}");
        let (last, others) = merged.split_last().unwrap();
        assert!(others.len() > cfg.num_single_blocks && others.iter().all(|&count| count == others[0] && count > 0) && *last == 0);
        assert!(peaks.windows(2).all(|pair| pair[1] < pair[0]));

        // A single block stays on the card in every plan: it would need as much room to come and go.
        let one = record_graph(&Flux3KleinConfig { num_mode_blocks: 0, num_single_blocks: 1, ..cfg }, &r, [1_024, 512, 0]).unwrap();
        let ladder = compile_plan_ladder_prepared(&one, ExecTarget::Sm89, &budget, |_, _| Ok(1 << 20)).unwrap();
        let plans = ladder.plans().unwrap();
        assert!(one.blocks.len() == 1 && plans.len() >= 2 && plans.iter().all(|plan| plan.streamed_blocks.is_empty()));
    }

    #[test]
    fn plans_at_cards() {
        let cfg = Flux3KleinConfig::distilled();
        let mut r = MemoryWeightResolver::new();
        for t in derive_manifest_from_author_forward(&cfg).unwrap().weights {
            let shape: Vec<usize> = t.shape.to_u64_vec().into_iter().map(|d| d as usize).collect();
            let enc = if t.quantizable { WeightEncoding::Int8 } else { WeightEncoding::Bf16 };
            r.insert_shaped("model", &t.key, shape, enc).unwrap();
        }
        for (what, rows) in [("1 MP", [4_096, 512, 0]), ("1 MP, 1 reference", [4_096, 512, 4_096]), ("4 MP", [16_384, 512, 0]), ("4 MP, 5 references", [16_384, 512, 5 * 4_096])] {
            strassen::exec::finer::at_cards(&format!("Klein {what}"), &record_graph(&cfg, &r, rows).unwrap(), strassen::exec::ExecTarget::Sm89, |_, _| 1 << 20);
        }
    }

    /// On a card that has 160 MiB less than it says, where the count leaves the whole step nothing to spare (cr-741): 4 MP from
    /// five references then goes in groups of heads.
    #[test]
    fn a_step_gets_through_on_a_card_with_less_than_it_says() {
        use strassen::exec::finer::gets_through;
        let cfg = Flux3KleinConfig { num_mode_blocks: 2, num_single_blocks: 3, ..Flux3KleinConfig::distilled() };
        let mut r = MemoryWeightResolver::new();
        for t in derive_manifest_from_author_forward(&cfg).unwrap().weights {
            let shape: Vec<usize> = t.shape.to_u64_vec().into_iter().map(|d| d as usize).collect();
            let enc = if t.quantizable { WeightEncoding::Int8 } else { WeightEncoding::Bf16 };
            r.insert_shaped("model", &t.key, shape, enc).unwrap();
        }
        let step = record_graph(&cfg, &r, [16_384, 512, 5 * 4_096]).unwrap();
        let whole = gets_through(&step, u64::MAX, u64::MAX, false, |_, _| 1 << 20).unwrap();
        let there = whole - (160 << 20);
        assert!(gets_through(&step, whole, there, false, |_, _| 1 << 20).unwrap() <= there);
    }

    /// 4 MP from five references with Klein Base (cr-733): beside what one pass needs, both need no more than the rows of the
    /// one that waits, whether the two texts are as long as each other or not. And each block's weights are read once.
    #[test]
    fn a_second_pass_needs_its_rows_and_little_more() {
        use strassen::exec::planner::{PlanSearchPolicy, compile_plan_ladder_prepared_with_policy};
        let cfg = Flux3KleinConfig { num_mode_blocks: 2, num_single_blocks: 3, ..Flux3KleinConfig::base() };
        let mut r = MemoryWeightResolver::new();
        for t in derive_manifest_from_author_forward(&cfg).unwrap().weights {
            let shape: Vec<usize> = t.shape.to_u64_vec().into_iter().map(|d| d as usize).collect();
            let enc = if t.quantizable { WeightEncoding::Int8 } else { WeightEncoding::Bf16 };
            r.insert_shaped("model", &t.key, shape, enc).unwrap();
        }
        let (img, refs) = (16_384, 5 * 4_096);
        let step = |texts: &[usize], together: bool| {
            let half = cfg.head_dim / 2;
            let bf16 = |rows, wide| TensorDesc::contiguous(vec![rows, wide], DType::Bf16);
            let mut descs = vec![("latent", bf16(img, cfg.in_channels)), ("t_sin", bf16(1, cfg.timestep_channels)), ("refs", bf16(refs, cfg.dim)), ("mod_refs", bf16(1, 3 * cfg.dim))];
            for (names, &txt) in [["txt", "mod_txt", "cos", "sin"], ["neg", "mod_neg", "cos_neg", "sin_neg"]].iter().zip(texts) {
                let positions = || TensorDesc::contiguous(vec![img + txt + refs, half], DType::F32);
                descs.extend([(names[0], bf16(txt, cfg.dim)), (names[1], bf16(1, 3 * cfg.dim)), (names[2], positions()), (names[3], positions())]);
            }
            Ops::record(&descs, &r, |ops, ins| {
                let refs = Some((ins[2], ins[3]));
                let pass = |at: usize| (ins[at], ins[at + 1], ins[at + 2], ins[at + 3], refs);
                if texts.len() == 1 {
                    let (txt, mod_txt, cos, sin, refs) = pass(4);
                    return flux3_klein_cached_step_forward(ops, &cfg, ins[0], ins[1], txt, mod_txt, cos, sin, refs, &DenseAttention::default());
                }
                let both = flux3_klein_cached_step_pair(ops, &cfg, ins[0], ins[1], Branches { cond: pass(4), uncond: pass(8) }, together, &DenseAttention::default())?;
                ops.concat(&[both.cond, both.uncond.unwrap()], 0)
            })
            .unwrap()
        };
        let plans = |graph: &OpGraph, tight| {
            let budget = HardwareBudget { usable_vram_bytes: 64 << 30, vram_cap_bytes: None, steps: 4 };
            let policy = PlanSearchPolicy { tight, ..PlanSearchPolicy::default() };
            compile_plan_ladder_prepared_with_policy(graph, ExecTarget::Sm89, &budget, policy, |_, _| Ok(1 << 20)).unwrap()
        };
        // Shift, scale and gate of each block, spread where they're used and not written out.
        for texts in [&[512][..], &[512, 512], &[512, 77]] {
            let ladder = plans(&step(texts, false), false);
            let spread = ladder.primary().unwrap().segment_opts.iter().map(|segment| segment.plan.segmented_broadcast.len()).sum::<usize>();
            assert_eq!(spread, 3 * cfg.num_single_blocks * texts.len(), "{texts:?}");
        }
        let least = |graph: &OpGraph, tight| plans(graph, tight).least_bytes().unwrap();
        let waits = ((img + 512 + refs) * cfg.dim * 2) as u64;
        let needs = [1, 2, 4, 8].map(|groups| {
            let needs = [&[512][..], &[512, 512], &[512, 77]].map(|texts| {
                let graph = step(texts, false);
                assert_eq!(graph.blocks.iter().filter(|block| block.name.contains("single_transformer_blocks")).count(), 3);
                match groups {
                    1 => least(&graph, false),
                    _ => least(&strassen::exec::heads::in_groups(&graph, groups).unwrap(), true),
                }
            });
            eprintln!("in {groups} groups: {:?} MiB for one pass, two, and two with texts of other lengths; {} wait", needs.map(|bytes| bytes >> 20), waits >> 20);
            needs
        });
        for [one, same, other] in needs {
            assert!(same.max(other) <= one + 2 * waits, "{same} and {other} for both, {one} for one");
        }
        // Together they need more, in groups of heads too. The model asks before.
        let batch = step(&[512, 512], true);
        let together = [least(&batch, false), least(&strassen::exec::heads::in_groups(&batch, 8).unwrap(), true)];
        eprintln!("together {} MiB, {} in 8 groups", together[0] >> 20, together[1] >> 20);
        assert!(together[0] > together[1] && together[1] > needs[3][1] + 2 * waits);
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
}
