//! Pure FLUX.3 Image Klein DiT mathematics (`Flux3Transformer2DModel`, 359/357 zero-bias tensors,
//! 43 uniform parallel blocks) authored strictly on `strassen::prelude::*` (`Ops<'g>`, `Value<'g>`,
//! `Mod`, `Norm::LAYER`, `Rows`, `Attn`, `NdRope`).
//!
//! Uses exact F32 AdaLN (`ops.modulate`), exact F32 gated residuals (`ops.gate_residual`),
//! zero-copy `Rows::PerBatch` modulation for mode blocks, single-op `ops.expand` modulation for
//! multi-segment single blocks, consecutive Q/K/V projections for INT8 Hadamard-quantize reuse,
//! and single-source manifest derivation via `derive_manifest_from_graph`.

#![forbid(unsafe_code)]

use strassen::author::{ProbeWeightResolver, WeightResolver, derive_manifest_from_graph};
use strassen::diffusion::{SinusoidalTimestepConfig, sinusoidal_timestep_embedding_bf16};
use strassen::exec::{OpGraph, OperandQuantMask, PrecisionReq};
use strassen::kernels::QuantLane;
use strassen::models::{BlockGroupSpec, ExpectedTensor};
use strassen::prelude::*;
use strassen_components::rope::flux3_4d_positions;

use crate::config::{FLUX3_IMAGE_ROPE_SCALE, Flux3KleinConfig, flux3_klein_tensor_lane};

/// Exact 4D interleaved RoPE `(cos, sin)` tables in `[image, text, ref_0, ref_1, ...]` order.
pub fn flux3_rope_tables(
    img_rows: u32,
    img_cols: u32,
    txt_tokens: usize,
    ref_grids: &[(u32, u32)],
    cfg: &Flux3KleinConfig,
) -> Result<NdRopeTables> {
    let axes = cfg.axes_dims_rope.map(|d| RopeAxisSpec::new(d, cfg.rope_theta));
    let coords = flux3_4d_positions(img_rows, img_cols, txt_tokens, ref_grids, FLUX3_IMAGE_ROPE_SCALE);
    NdRope::tables(&axes, &coords, RopeLayout::Interleaved)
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

/// Per-request FLUX.3 Klein attention dispatch policy resolved independently of weight precision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KleinAttnPolicy {
    pub use_int8: bool,
    pub min_seq_len: usize,
    pub exact_layers: Vec<usize>,
}

impl KleinAttnPolicy {
    /// Strict exact 16-bit attention on every block (`flash_attention_bf16`, FP32 accumulation).
    pub const fn exact() -> Self {
        Self {
            use_int8: false,
            min_seq_len: usize::MAX,
            exact_layers: Vec::new(),
        }
    }

    /// Explicit INT8 attention on all blocks with `seq >= 128` (`attention_int8_mma`).
    pub const fn int8_all() -> Self {
        Self {
            use_int8: true,
            min_seq_len: 128,
            exact_layers: Vec::new(),
        }
    }

    #[inline]
    pub fn should_use_int8(&self, block_idx: usize, seq: usize) -> bool {
        self.use_int8 && seq >= self.min_seq_len && !self.exact_layers.contains(&block_idx)
    }
}

/// Uniform FLUX.3 Klein parallel block (`KleinBlock`, 8 zero-bias weights):
/// exact F32 AdaLN (`ops.modulate`), consecutive Q/K/V linears (enabling 1× INT8 Hadamard-quantize
/// reuse across Q/K/V), FP32 Q/K RMSNorm + 4D interleaved RoPE, parallel SwiGLU (`gate_first=true`),
/// and exact F32 gated residual (`ops.gate_residual`).
#[allow(clippy::too_many_arguments)]
fn klein_parallel_block<'g>(
    blk: &Ops<'g>, x: Value<'g>, mod3: ModTriple<'g>, cos: Value<'g>, sin: Value<'g>,
    batch: usize, block_idx: usize, attn_policy: &KleinAttnPolicy, cfg: &Flux3KleinConfig,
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
    let attended = if attn_policy.should_use_int8(block_idx, seq) {
        let mut attn_p = Attn::new(h, h, hd);
        attn_p.approx = Approx::MayApproximate { protect_layers: false, protect_steps: false };
        attn.with_precision(PrecisionReq::exact_dense().with_operand_quant(OperandQuantMask::INT8)).attention(q, &[(k, v)], &attn_p)?
    } else {
        attn.attention(q, &[(k, v)], &Attn::new(h, h, hd))?
    };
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
    cos: Value<'g>, sin: Value<'g>, attn_policy: &KleinAttnPolicy, cfg: &Flux3KleinConfig,
) -> Result<Value<'g>> {
    let mod3 = slice_mod(ops, mod_row, cfg.dim)?;
    for idx in 0..cfg.num_mode_blocks {
        h = ops.block(idx, collection, |blk| klein_parallel_block(blk, h, mod3, cos, sin, 1, idx, attn_policy, cfg))?;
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
    cos_joint: Value<'g>, sin_joint: Value<'g>, attn_policy: &KleinAttnPolicy, cfg: &Flux3KleinConfig,
) -> Result<Value<'g>> {
    let (d, img_tokens) = (cfg.dim, ops.shape(img_h)?[0]);
    let (mut joint, joint_mod) = build_joint_inputs(ops, img_h, txt_h, ref_pair, single_mod_img, single_mod_txt, d)?;
    for idx in 0..cfg.num_single_blocks {
        joint = ops.block(idx, "single_transformer_blocks", |blk| {
            klein_parallel_block(blk, joint, joint_mod, cos_joint, sin_joint, 1, idx, attn_policy, cfg)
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
    t_target_sin: Option<Value<'g>>, ref_latents: Option<Value<'g>>, attn_policy: &KleinAttnPolicy,
) -> Result<Value<'g>> {
    let txt_in = flux3_klein_project_text(ops, cfg, text_embeds)?;
    flux3_klein_forward_preprojected(ops, cfg, latent, txt_in, t_sin, t_zero_sin, cos_joint, sin_joint, t_target_sin, ref_latents, attn_policy)
}

#[allow(clippy::too_many_arguments)]
pub fn flux3_klein_forward_preprojected<'g>(
    ops: &Ops<'g>, cfg: &Flux3KleinConfig, latent: Value<'g>, txt_in: Value<'g>,
    t_sin: Value<'g>, t_zero_sin: Value<'g>, cos_joint: Value<'g>, sin_joint: Value<'g>,
    t_target_sin: Option<Value<'g>>, ref_latents: Option<Value<'g>>, attn_policy: &KleinAttnPolicy,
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

    let img_h = run_mode_blocks(ops, "mode_blocks.image", img_in, early_mod_img, ops.slice(cos_joint, 0, 0, img_tokens)?, ops.slice(sin_joint, 0, 0, img_tokens)?, attn_policy, cfg)?;
    let ref_pair = match ref_pre {
        Some((ref_in, em, sm, rt)) => {
            let s = img_tokens + txt_tokens;
            Some((run_mode_blocks(ops, "mode_blocks.image_cond", ref_in, em, ops.slice(cos_joint, 0, s, rt)?, ops.slice(sin_joint, 0, s, rt)?, attn_policy, cfg)?, sm))
        }
        None => None,
    };
    let txt_h = run_mode_blocks(ops, "txt_mode_blocks", txt_in, early_mod_txt, ops.slice(cos_joint, 0, img_tokens, txt_tokens)?, ops.slice(sin_joint, 0, img_tokens, txt_tokens)?, attn_policy, cfg)?;
    run_joint_blocks_and_head(ops, img_h, txt_h, ref_pair, single_mod_img, single_mod_txt, mod_final, cos_joint, sin_joint, attn_policy, cfg)
}

#[allow(clippy::too_many_arguments)]
pub fn flux3_klein_conditions_forward<'g>(
    ops: &Ops<'g>, cfg: &Flux3KleinConfig, t_zero_sin: Value<'g>, text_embeds: Value<'g>,
    cos_txt: Value<'g>, sin_txt: Value<'g>, ref_inputs: Option<(Value<'g>, Value<'g>, Value<'g>)>, attn_policy: &KleinAttnPolicy,
) -> Result<Vec<Value<'g>>> {
    let d = cfg.dim;
    let text_embeds = normalize_text_2d(ops, text_embeds)?;
    let cond_act = embed_timestep(ops, t_zero_sin, None, d)?;
    let early_mod_txt = ops.sub("early_stream_modulations.txt").linear("linear", cond_act, 3 * d)?;
    let single_mod_txt = ops.sub("single_stream_modulations.txt").linear("linear", cond_act, 3 * d)?;
    let txt_in = ops.linear("context_embedder", text_embeds, d)?;
    let ref_out = match ref_inputs {
        Some((rl, cr, sr)) => {
            let em = ops.sub("early_stream_modulations.image_cond").linear("linear", cond_act, 3 * d)?;
            let sm = ops.sub("single_stream_modulations.image_cond").linear("linear", cond_act, 3 * d)?;
            Some((run_mode_blocks(ops, "mode_blocks.image_cond", ops.sub("x_embedders").linear("image_cond", rl, d)?, em, cr, sr, attn_policy, cfg)?, sm))
        }
        None => None,
    };
    let mut outs = vec![run_mode_blocks(ops, "txt_mode_blocks", txt_in, early_mod_txt, cos_txt, sin_txt, attn_policy, cfg)?, single_mod_txt];
    if let Some((rh, sm)) = ref_out { outs.extend([rh, sm]); }
    Ok(outs)
}

#[allow(clippy::too_many_arguments)]
pub fn flux3_klein_cached_step_forward<'g>(
    ops: &Ops<'g>, cfg: &Flux3KleinConfig, latent: Value<'g>, t_sin: Value<'g>,
    txt_hidden: Value<'g>, single_mod_txt: Value<'g>, cos_joint: Value<'g>, sin_joint: Value<'g>,
    ref_cached: Option<(Value<'g>, Value<'g>)>, neg_branch: Option<(Value<'g>, Value<'g>, Value<'g>, Value<'g>, f32)>,
    attn_policy: &KleinAttnPolicy,
) -> Result<Value<'g>> {
    let (d, img_tokens) = (cfg.dim, ops.shape(latent)?[0]);
    let img_act = embed_timestep(ops, t_sin, None, d)?;
    let early_mod_img = ops.sub("early_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let single_mod_img = ops.sub("single_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let mod_final = ops.sub("norm_out").linear("linear", img_act, 2 * d)?;
    let img_in = ops.sub("x_embedders").linear("image", latent, d)?;
    let img_h = run_mode_blocks(ops, "mode_blocks.image", img_in, early_mod_img, ops.slice(cos_joint, 0, 0, img_tokens)?, ops.slice(sin_joint, 0, 0, img_tokens)?, attn_policy, cfg)?;

    let Some((neg_txt, neg_mod_txt, cos_neg, sin_neg, guidance)) = neg_branch else {
        return run_joint_blocks_and_head(ops, img_h, txt_hidden, ref_cached, single_mod_img, single_mod_txt, mod_final, cos_joint, sin_joint, attn_policy, cfg);
    };
    let (cond_v, uncond_v) = if ops.shape(txt_hidden)?[0] == ops.shape(neg_txt)?[0] {
        let (cond_j, cond_m) = build_joint_inputs(ops, img_h, txt_hidden, ref_cached, single_mod_img, single_mod_txt, d)?;
        let (uncond_j, uncond_m) = build_joint_inputs(ops, img_h, neg_txt, ref_cached, single_mod_img, neg_mod_txt, d)?;
        let joint_seq = ops.shape(cond_j)?[0];
        let mut joint2 = ops.concat(&[cond_j, uncond_j], 0)?;
        let joint_mod2 = concat_mods(ops, &[cond_m, uncond_m])?;
        for idx in 0..cfg.num_single_blocks {
            joint2 = ops.block(idx, "single_transformer_blocks", |blk| klein_parallel_block(blk, joint2, joint_mod2, cos_joint, sin_joint, 2, idx, attn_policy, cfg))?;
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
            run_joint_blocks_and_head(ops, img_h, txt_hidden, ref_cached, single_mod_img, single_mod_txt, mod_final, cos_joint, sin_joint, attn_policy, cfg)?,
            run_joint_blocks_and_head(ops, img_h, neg_txt, ref_cached, single_mod_img, neg_mod_txt, mod_final, cos_neg, sin_neg, attn_policy, cfg)?,
        )
    };
    let (c32, u32) = (ops.cast(cond_v, DType::F32)?, ops.cast(uncond_v, DType::F32)?);
    ops.add(u32, ops.scale(ops.subtract(c32, u32)?, guidance)?)
}

fn record_manifest_graph(cfg: &Flux3KleinConfig, resolver: &dyn WeightResolver) -> Result<OpGraph> {
    let half_hd = cfg.head_dim / 2;
    let mut descs = vec![
        ("latent", TensorDesc::contiguous(vec![1, cfg.in_channels], DType::Bf16)),
        ("text_embeds", TensorDesc::contiguous(vec![1, cfg.joint_attention_dim], DType::Bf16)),
        ("t_sin", TensorDesc::contiguous(vec![1, cfg.timestep_channels], DType::Bf16)),
        ("t_zero_sin", TensorDesc::contiguous(vec![1, cfg.timestep_channels], DType::Bf16)),
        ("cos_joint", TensorDesc::contiguous(vec![3, half_hd], DType::F32)),
        ("sin_joint", TensorDesc::contiguous(vec![3, half_hd], DType::F32)),
    ];
    if cfg.flow_map {
        descs.push(("t_target_sin", TensorDesc::contiguous(vec![1, cfg.timestep_channels], DType::Bf16)));
    }
    descs.push(("ref_latents", TensorDesc::contiguous(vec![1, cfg.cond_in_channels], DType::Bf16)));
    let exact_policy = KleinAttnPolicy::exact();
    Ops::record(&descs, resolver, |ops, ins| {
        let (t_target, ref_lat) = if cfg.flow_map { (Some(ins[6]), Some(ins[7])) } else { (None, Some(ins[6])) };
        flux3_klein_forward(ops, cfg, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], t_target, ref_lat, &exact_policy)
    })
}

/// Derive `(ExpectedTensor, BlockGroupSpec)` directly from ONE recording of [`flux3_klein_forward`].
pub fn derive_manifest_from_author_forward(
    cfg: &Flux3KleinConfig,
) -> strassen::Result<(Vec<ExpectedTensor>, Vec<BlockGroupSpec>)> {
    cfg.validate()?;
    let graph = record_manifest_graph(cfg, &ProbeWeightResolver)
        .map_err(|e| strassen::Error::Config(e.to_string()))?;
    let manifest = derive_manifest_from_graph(&graph, |key| {
        flux3_klein_tensor_lane(QuantLane::Int8ConvRot, key) != QuantLane::Bf16
    })
    .map_err(|e| strassen::Error::Config(e.to_string()))?;
    Ok((manifest.to_expected_tensors(), manifest.to_block_group_specs()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use strassen::author::MemoryWeightResolver;
    use strassen::exec::{
        ExecTarget, HardwareBudget, WeightEncoding, bind_cuda_plan, compile_plan_ladder_prepared,
    };

    fn tiny_cfg(flow_map: bool) -> Flux3KleinConfig {
        Flux3KleinConfig {
            dim: 256, num_heads: 2, head_dim: 128, mlp_ratio: 1.0,
            in_channels: 128, cond_in_channels: 128, out_channels: 128,
            joint_attention_dim: 256, timestep_channels: 256,
            num_mode_blocks: 2, num_single_blocks: 2, eps: 1e-6,
            rope_theta: 10_000.0, axes_dims_rope: [32, 32, 32, 32], flow_map,
        }
    }

    fn int8_resolver(cfg: &Flux3KleinConfig) -> MemoryWeightResolver {
        let (tensors, _) = derive_manifest_from_author_forward(cfg).unwrap();
        let mut r = MemoryWeightResolver::new();
        for t in &tensors {
            let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            let enc = if t.quantizable { WeightEncoding::Int8 } else { WeightEncoding::Bf16 };
            r.insert_shaped("model", &t.key, shape, enc).unwrap();
        }
        r
    }

    fn planned_attention_kernels(
        cfg: &Flux3KleinConfig,
        resolver: &MemoryWeightResolver,
        img_tokens: usize,
        policy: &KleinAttnPolicy,
    ) -> BTreeSet<String> {
        let half_hd = cfg.head_dim / 2;
        let txt_tokens = 16usize;
        let total = img_tokens + txt_tokens;
        let descs = vec![
            ("latent", TensorDesc::contiguous(vec![img_tokens, cfg.in_channels], DType::Bf16)),
            ("text_embeds", TensorDesc::contiguous(vec![txt_tokens, cfg.joint_attention_dim], DType::Bf16)),
            ("t_sin", TensorDesc::contiguous(vec![1, cfg.timestep_channels], DType::Bf16)),
            ("t_zero_sin", TensorDesc::contiguous(vec![1, cfg.timestep_channels], DType::Bf16)),
            ("cos_joint", TensorDesc::contiguous(vec![total, half_hd], DType::F32)),
            ("sin_joint", TensorDesc::contiguous(vec![total, half_hd], DType::F32)),
            ("t_target_sin", TensorDesc::contiguous(vec![1, cfg.timestep_channels], DType::Bf16)),
        ];
        let g = Ops::record(&descs, resolver, |ops, ins| {
            flux3_klein_forward(ops, cfg, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], Some(ins[6]), None, policy)
        })
        .unwrap();
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30, vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0,
        };
        let ladder = compile_plan_ladder_prepared(&g, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 20)).unwrap();
        let plan = ladder.primary().unwrap();
        bind_cuda_plan(&g, plan).unwrap();
        plan.arena
            .kernel_choices
            .iter()
            .filter(|c| matches!(c.op_tag, strassen::exec::OpTag::Attention))
            .map(|c| c.kernel_id.clone())
            .collect()
    }

    #[test]
    fn flux3_klein_forward_binds_cleanly_on_sm120_bf16_and_int8() {
        let cfg = tiny_cfg(true);
        let (tensors, _) = derive_manifest_from_author_forward(&cfg).unwrap();
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30, vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0,
        };
        for use_int8 in [false, true] {
            let mut r = MemoryWeightResolver::new();
            for t in &tensors {
                let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
                let enc = if use_int8 && t.quantizable { WeightEncoding::Int8 } else { WeightEncoding::Bf16 };
                r.insert_shaped("model", &t.key, shape, enc).unwrap();
            }
            let g = record_manifest_graph(&cfg, &r).unwrap();
            let ladder = compile_plan_ladder_prepared(&g, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 20)).unwrap();
            for plan in &ladder.plans {
                bind_cuda_plan(&g, plan).unwrap();
            }
        }
    }

    #[test]
    fn s4_identical_int8_weights_honor_exact_flash_quality_and_int8_attention_policies() {
        let cfg = tiny_cfg(true);
        let r = int8_resolver(&cfg);

        // 1. Exact / FlashAttention policy on INT8 weights MUST dispatch ONLY `flash_attention_bf16`
        //    (zero `attention_int8_mma`).
        let exact_kernels = planned_attention_kernels(&cfg, &r, 256, &KleinAttnPolicy::exact());
        assert!(exact_kernels.contains("flash_attention_bf16"), "got {exact_kernels:?}");
        assert!(!exact_kernels.contains("attention_int8_mma"), "exact must not use INT8 attn: {exact_kernels:?}");

        // 2. Explicit INT8 policy on INT8 weights dispatches `attention_int8_mma` for seq >= 128
        //    (and keeps short 16-token text mode blocks on exact `flash_attention_bf16`).
        let int8_kernels = planned_attention_kernels(&cfg, &r, 256, &KleinAttnPolicy::int8_all());
        assert!(int8_kernels.contains("attention_int8_mma"), "explicit INT8 must dispatch attention_int8_mma: {int8_kernels:?}");

        // 3. Quality auto policy with block-0 protection (`exact_layers = [0]`, `min_seq_len = 256`)
        //    dispatches BOTH exact 16-bit (block 0) and INT8 (block 1+).
        let quality_policy = KleinAttnPolicy {
            use_int8: true,
            min_seq_len: 256,
            exact_layers: vec![0],
        };
        let quality_kernels = planned_attention_kernels(&cfg, &r, 256, &quality_policy);
        assert!(quality_kernels.contains("flash_attention_bf16"), "block 0 must stay exact: {quality_kernels:?}");
        assert!(quality_kernels.contains("attention_int8_mma"), "block 1+ must use INT8: {quality_kernels:?}");
    }

    #[test]
    fn rope_4d_positions_and_tables_match_bfl_half_step_and_multi_ref_layout() {
        let coords = flux3_4d_positions(2, 3, 2, &[(1, 1), (1, 1)], FLUX3_IMAGE_ROPE_SCALE);
        assert_eq!(coords.len(), 6 + 2 + 1 + 1);
        // Image rows: half-step Y/X coordinates with T=0, L=0.
        assert_eq!(coords[0], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(coords[1], [0.0, 0.0, 0.5, 0.0]);
        assert_eq!(coords[2], [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(coords[3], [0.0, 0.5, 0.0, 0.0]);
        // Text tokens immediately follow image tokens with L=0, 1, ...
        assert_eq!(coords[6], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(coords[7], [0.0, 0.0, 0.0, 1.0]);
        // Multi-reference tokens follow text with negative L=(-1, -2, ...).
        assert_eq!(coords[8], [0.0, 0.0, 0.0, -1.0]);
        assert_eq!(coords[9], [0.0, 0.0, 0.0, -2.0]);

        let cfg = tiny_cfg(true);
        let tbl = flux3_rope_tables(2, 3, 2, &[(1, 1), (1, 1)], &cfg).unwrap();
        let cos = tbl.cos_host_tensor(DType::F32).unwrap();
        let sin = tbl.sin_host_tensor(DType::F32).unwrap();
        assert_eq!(cos.desc().shape, vec![10, cfg.head_dim / 2]);
        assert_eq!(sin.desc().shape, vec![10, cfg.head_dim / 2]);
    }
}
