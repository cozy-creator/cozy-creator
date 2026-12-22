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
use strassen::exec::OpGraph;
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
struct ModTriple<'g> {
    shift: Value<'g>,
    scale: Value<'g>,
    gate: Value<'g>,
    rows: Rows<'g>,
}

fn slice_mod<'g>(ops: &Ops<'g>, mod_row: Value<'g>, d: usize) -> Result<ModTriple<'g>> {
    Ok(ModTriple {
        shift: ops.slice(mod_row, 1, 0, d)?,
        scale: ops.slice(mod_row, 1, d, d)?,
        gate: ops.slice(mod_row, 1, 2 * d, d)?,
        rows: Rows::PerBatch,
    })
}

fn expand_mod<'g>(ops: &Ops<'g>, mod_row: Value<'g>, d: usize, seq: usize) -> Result<ModTriple<'g>> {
    let m = slice_mod(ops, mod_row, d)?;
    Ok(ModTriple {
        shift: ops.expand(m.shift, &[seq, d])?,
        scale: ops.expand(m.scale, &[seq, d])?,
        gate: ops.expand(m.gate, &[seq, d])?,
        rows: Rows::Full,
    })
}

fn concat_mods<'g>(ops: &Ops<'g>, triples: &[ModTriple<'g>]) -> Result<ModTriple<'g>> {
    if triples.len() == 1 {
        return Ok(triples[0]);
    }
    let shifts: Vec<_> = triples.iter().map(|t| t.shift).collect();
    let scales: Vec<_> = triples.iter().map(|t| t.scale).collect();
    let gates: Vec<_> = triples.iter().map(|t| t.gate).collect();
    Ok(ModTriple {
        shift: ops.concat(&shifts, 0)?,
        scale: ops.concat(&scales, 0)?,
        gate: ops.concat(&gates, 0)?,
        rows: Rows::Full,
    })
}

fn normalize_text_2d<'g>(ops: &Ops<'g>, text_embeds: Value<'g>) -> Result<Value<'g>> {
    let shape = ops.shape(text_embeds)?;
    match shape.as_slice() {
        &[1, s, d] => ops.reshape(text_embeds, [s, d]),
        &[_, _] => Ok(text_embeds),
        other => Err(AuthorError::InvalidShape {
            op: "flux3_klein_text_embeds".into(),
            detail: format!("expected [S, D] or [1, S, D] text_embeds, got {other:?}"),
        }),
    }
}

fn embed_timestep<'g>(
    ops: &Ops<'g>,
    t_sin: Value<'g>,
    t_target_sin: Option<Value<'g>>,
    d: usize,
) -> Result<Value<'g>> {
    let ts = ops.sub("timestep_embedder");
    let mut temb = ts.linear("linear_2", ts.silu(ts.linear("linear_1", t_sin, d)?)?, d)?;
    if let Some(t_target) = t_target_sin {
        let tt = ops.sub("target_timestep_embedder");
        let target = tt.linear("linear_2", tt.silu(tt.linear("linear_1", t_target, d)?)?, d)?;
        temb = ops.add(temb, target)?;
    }
    ops.silu(temb)
}

/// Uniform FLUX.3 Klein parallel block (`KleinBlock`, 8 zero-bias weights):
/// exact F32 AdaLN (`ops.modulate`), consecutive Q/K/V linears (enabling 1× INT8 Hadamard-quantize
/// reuse across Q/K/V), FP32 Q/K RMSNorm + 4D interleaved RoPE, parallel SwiGLU (`gate_first=true`),
/// and exact F32 gated residual (`ops.gate_residual`).
fn klein_parallel_block<'g>(
    blk: &Ops<'g>,
    x: Value<'g>,
    mod3: ModTriple<'g>,
    cos: Value<'g>,
    sin: Value<'g>,
    cfg: &Flux3KleinConfig,
) -> Result<Value<'g>> {
    let seq = blk.shape(x)?[0];
    let (d, h, hd, ff) = (cfg.dim, cfg.num_heads, cfg.head_dim, cfg.ff_inner_dim());
    let adaln = Mod { shift: Some(mod3.shift), scale: mod3.scale, rows: mod3.rows };
    let normed = if matches!(mod3.rows, Rows::PerBatch) {
        let x3 = blk.reshape(x, [1, seq, d])?;
        blk.reshape(blk.modulate(x3, &adaln, Norm::LAYER, cfg.eps)?, [seq, d])?
    } else {
        blk.modulate(x, &adaln, Norm::LAYER, cfg.eps)?
    };

    let attn = blk.sub("attn");
    // Emit to_q, to_k, to_v, and ff.linear_in back-to-back on `normed` so INT8/FP8 Hadamard
    // activation quantization runs 1× instead of 4× per block across all 43 blocks!
    let q_lin = attn.linear("to_q", normed, d)?;
    let k_lin = attn.linear("to_k", normed, d)?;
    let v_lin = attn.linear("to_v", normed, d)?;
    let ffn = blk.sub("ff");
    let h_ff = ffn.linear("linear_in", normed, 2 * ff)?;
    let ff_act = ffn.silu_mul(ffn.slice(h_ff, 1, 0, ff)?, ffn.slice(h_ff, 1, ff, ff)?)?;
    let ff_out = ffn.linear("linear_out", ff_act, d)?;

    let q = attn.reshape(q_lin, [1, seq, h, hd])?;
    let k = attn.reshape(k_lin, [1, seq, h, hd])?;
    let v = attn.reshape(v_lin, [1, seq, h, hd])?;
    let (q, k) = attn.qk_norm_rope(q, k, cos, sin, cfg.eps)?;
    let attended = attn.attention(q, &[(k, v)], &Attn::new(h, h, hd))?;
    let attn_out = attn.sub("to_out").linear("0", attn.reshape(attended, [seq, d])?, d)?;

    let combined = blk.add(attn_out, ff_out)?;
    if matches!(mod3.rows, Rows::PerBatch) {
        let out3 = blk.gate_residual(
            blk.reshape(x, [1, seq, d])?,
            blk.reshape(combined, [1, seq, d])?,
            mod3.gate,
            mod3.rows,
            GateMode::Linear,
        )?;
        blk.reshape(out3, [seq, d])
    } else {
        blk.gate_residual(x, combined, mod3.gate, mod3.rows, GateMode::Linear)
    }
}

fn run_mode_blocks<'g>(
    ops: &Ops<'g>,
    collection: &str,
    mut h: Value<'g>,
    mod_row: Value<'g>,
    cos: Value<'g>,
    sin: Value<'g>,
    cfg: &Flux3KleinConfig,
) -> Result<Value<'g>> {
    let mod3 = slice_mod(ops, mod_row, cfg.dim)?;
    for idx in 0..cfg.num_mode_blocks {
        h = ops.block(idx, collection, |blk| klein_parallel_block(blk, h, mod3, cos, sin, cfg))?;
    }
    Ok(h)
}

#[allow(clippy::too_many_arguments)]
fn run_joint_blocks_and_head<'g>(
    ops: &Ops<'g>,
    img_h: Value<'g>,
    txt_h: Value<'g>,
    ref_pair: Option<(Value<'g>, Value<'g>)>,
    single_mod_img: Value<'g>,
    single_mod_txt: Value<'g>,
    mod_final: Value<'g>,
    cos_joint: Value<'g>,
    sin_joint: Value<'g>,
    cfg: &Flux3KleinConfig,
) -> Result<Value<'g>> {
    let d = cfg.dim;
    let img_tokens = ops.shape(img_h)?[0];
    let txt_tokens = ops.shape(txt_h)?[0];
    let img_m = expand_mod(ops, single_mod_img, d, img_tokens)?;
    let txt_m = expand_mod(ops, single_mod_txt, d, txt_tokens)?;

    let (mut joint, joint_mod) = if let Some((ref_h, single_mod_ref)) = ref_pair {
        let ref_m = expand_mod(ops, single_mod_ref, d, ops.shape(ref_h)?[0])?;
        (ops.concat(&[img_h, txt_h, ref_h], 0)?, concat_mods(ops, &[img_m, txt_m, ref_m])?)
    } else {
        (ops.concat(&[img_h, txt_h], 0)?, concat_mods(ops, &[img_m, txt_m])?)
    };

    for idx in 0..cfg.num_single_blocks {
        joint = ops.block(idx, "single_transformer_blocks", |blk| {
            klein_parallel_block(blk, joint, joint_mod, cos_joint, sin_joint, cfg)
        })?;
    }

    // Diffusers `AdaLayerNormContinuous` order is `(scale, shift)`.
    let target_img = ops.reshape(ops.slice(joint, 0, 0, img_tokens)?, [1, img_tokens, d])?;
    let final_mod = Mod {
        scale: ops.slice(mod_final, 1, 0, d)?,
        shift: Some(ops.slice(mod_final, 1, d, d)?),
        rows: Rows::PerBatch,
    };
    let modulated = ops.reshape(ops.modulate(target_img, &final_mod, Norm::LAYER, cfg.eps)?, [img_tokens, d])?;
    ops.linear("proj_out", modulated, cfg.out_channels)
}

/// Complete single-recording FLUX.3 Klein DiT forward (`mode_blocks.image`, optional
/// `mode_blocks.image_cond`, `txt_mode_blocks`, `single_transformer_blocks`, and final head).
#[allow(clippy::too_many_arguments)]
pub fn flux3_klein_forward<'g>(
    ops: &Ops<'g>,
    cfg: &Flux3KleinConfig,
    latent: Value<'g>,
    text_embeds: Value<'g>,
    t_sin: Value<'g>,
    t_zero_sin: Value<'g>,
    cos_joint: Value<'g>,
    sin_joint: Value<'g>,
    t_target_sin: Option<Value<'g>>,
    ref_latents: Option<Value<'g>>,
) -> Result<Value<'g>> {
    let d = cfg.dim;
    let text_embeds = normalize_text_2d(ops, text_embeds)?;
    let img_tokens = ops.shape(latent)?[0];
    let txt_tokens = ops.shape(text_embeds)?[0];

    let img_act = embed_timestep(ops, t_sin, t_target_sin, d)?;
    let early_mod_img = ops.sub("early_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let single_mod_img = ops.sub("single_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let mod_final = ops.sub("norm_out").linear("linear", img_act, 2 * d)?;
    let img_in = ops.sub("x_embedders").linear("image", latent, d)?;

    let cond_act = embed_timestep(ops, t_zero_sin, t_target_sin, d)?;
    let early_mod_txt = ops.sub("early_stream_modulations.txt").linear("linear", cond_act, 3 * d)?;
    let single_mod_txt = ops.sub("single_stream_modulations.txt").linear("linear", cond_act, 3 * d)?;
    let txt_in = ops.linear("context_embedder", text_embeds, d)?;

    let ref_pre = match ref_latents {
        Some(ref_lat) => Some((
            ops.sub("x_embedders").linear("image_cond", ref_lat, d)?,
            ops.sub("early_stream_modulations.image_cond").linear("linear", cond_act, 3 * d)?,
            ops.sub("single_stream_modulations.image_cond").linear("linear", cond_act, 3 * d)?,
            ops.shape(ref_lat)?[0],
        )),
        None => None,
    };

    let img_h = run_mode_blocks(
        ops, "mode_blocks.image", img_in, early_mod_img,
        ops.slice(cos_joint, 0, 0, img_tokens)?,
        ops.slice(sin_joint, 0, 0, img_tokens)?,
        cfg,
    )?;
    let ref_pair = match ref_pre {
        Some((ref_in, early_mod_ref, single_mod_ref, ref_tokens)) => {
            let start = img_tokens + txt_tokens;
            let ref_h = run_mode_blocks(
                ops, "mode_blocks.image_cond", ref_in, early_mod_ref,
                ops.slice(cos_joint, 0, start, ref_tokens)?,
                ops.slice(sin_joint, 0, start, ref_tokens)?,
                cfg,
            )?;
            Some((ref_h, single_mod_ref))
        }
        None => None,
    };
    let txt_h = run_mode_blocks(
        ops, "txt_mode_blocks", txt_in, early_mod_txt,
        ops.slice(cos_joint, 0, img_tokens, txt_tokens)?,
        ops.slice(sin_joint, 0, img_tokens, txt_tokens)?,
        cfg,
    )?;

    run_joint_blocks_and_head(
        ops, img_h, txt_h, ref_pair, single_mod_img, single_mod_txt, mod_final, cos_joint, sin_joint, cfg,
    )
}

/// Base (`flow_map = false`) condition-caching precompute pass at `t = 0.0`.
#[allow(clippy::too_many_arguments)]
pub fn flux3_klein_conditions_forward<'g>(
    ops: &Ops<'g>,
    cfg: &Flux3KleinConfig,
    t_zero_sin: Value<'g>,
    text_embeds: Value<'g>,
    cos_txt: Value<'g>,
    sin_txt: Value<'g>,
    ref_inputs: Option<(Value<'g>, Value<'g>, Value<'g>)>,
) -> Result<Vec<Value<'g>>> {
    let d = cfg.dim;
    let text_embeds = normalize_text_2d(ops, text_embeds)?;
    let cond_act = embed_timestep(ops, t_zero_sin, None, d)?;
    let early_mod_txt = ops.sub("early_stream_modulations.txt").linear("linear", cond_act, 3 * d)?;
    let single_mod_txt = ops.sub("single_stream_modulations.txt").linear("linear", cond_act, 3 * d)?;
    let txt_in = ops.linear("context_embedder", text_embeds, d)?;

    let ref_out = match ref_inputs {
        Some((ref_lat, cos_ref, sin_ref)) => {
            let early_mod_ref = ops.sub("early_stream_modulations.image_cond").linear("linear", cond_act, 3 * d)?;
            let single_mod_ref = ops.sub("single_stream_modulations.image_cond").linear("linear", cond_act, 3 * d)?;
            let ref_in = ops.sub("x_embedders").linear("image_cond", ref_lat, d)?;
            let ref_h = run_mode_blocks(ops, "mode_blocks.image_cond", ref_in, early_mod_ref, cos_ref, sin_ref, cfg)?;
            Some((ref_h, single_mod_ref))
        }
        None => None,
    };
    let txt_h = run_mode_blocks(ops, "txt_mode_blocks", txt_in, early_mod_txt, cos_txt, sin_txt, cfg)?;

    let mut outs = vec![txt_h, single_mod_txt];
    if let Some((ref_h, single_mod_ref)) = ref_out {
        outs.extend([ref_h, single_mod_ref]);
    }
    Ok(outs)
}

/// Base (`flow_map = false`) cached-condition denoising step forward (`mode_blocks.image` +
/// `single_transformer_blocks` + head).
#[allow(clippy::too_many_arguments)]
pub fn flux3_klein_cached_step_forward<'g>(
    ops: &Ops<'g>,
    cfg: &Flux3KleinConfig,
    latent: Value<'g>,
    t_sin: Value<'g>,
    txt_hidden: Value<'g>,
    single_mod_txt: Value<'g>,
    cos_joint: Value<'g>,
    sin_joint: Value<'g>,
    ref_cached: Option<(Value<'g>, Value<'g>)>,
) -> Result<Value<'g>> {
    let d = cfg.dim;
    let img_tokens = ops.shape(latent)?[0];
    let img_act = embed_timestep(ops, t_sin, None, d)?;
    let early_mod_img = ops.sub("early_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let single_mod_img = ops.sub("single_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let mod_final = ops.sub("norm_out").linear("linear", img_act, 2 * d)?;
    let img_in = ops.sub("x_embedders").linear("image", latent, d)?;
    let img_h = run_mode_blocks(
        ops, "mode_blocks.image", img_in, early_mod_img,
        ops.slice(cos_joint, 0, 0, img_tokens)?,
        ops.slice(sin_joint, 0, 0, img_tokens)?,
        cfg,
    )?;
    run_joint_blocks_and_head(
        ops, img_h, txt_hidden, ref_cached, single_mod_img, single_mod_txt, mod_final, cos_joint, sin_joint, cfg,
    )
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
    Ops::record(&descs, resolver, |ops, ins| {
        let (t_target, ref_lat) = if cfg.flow_map { (Some(ins[6]), Some(ins[7])) } else { (None, Some(ins[6])) };
        flux3_klein_forward(ops, cfg, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], t_target, ref_lat)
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
}
