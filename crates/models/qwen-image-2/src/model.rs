//! Pure stateless `strassen::prelude::Ops<'g>` forward passes for Qwen-Image 2.1
//! (`QwenImage21Transformer2DModel`), whose prompt and references leave their keys and values in a
//! `strassen::KvCache` for the steps (`cr-612`).
//!
//! Zero runtime plumbing:
//! - [`forward_prefix`] and [`forward_step`] are one computation each, for a card that holds all keys
//!   and values.
//! - The blocks they're made of (`forward_prefix_block`, `forward_step_block`, ...) also run one by one,
//!   with one layer's keys and values on the card at a time.
//! - AdaLN modulation & tanh residual gating run in exact F32 registers via fused
//!   `adaln_layer_norm_bf16` / `fused_tanh_gate_residual_bf16`, Q/K/V and MLP gate/up linears
//!   are emitted back-to-back to share a single `int8_rotate_quantize` FWHT256 pass, and the
//!   297-tensor manifest is derived directly by recording the per-block graphs.

#![forbid(unsafe_code)]

#[cfg(test)]
use strassen::author::{WeightMeta, WeightResolver, derive_manifest_from_graphs};
#[cfg(test)]
use strassen::exec::WeightEncoding;
#[cfg(test)]
use strassen::manifest::WeightManifest;
use strassen::prelude::*;
use strassen_model::PDD_SLOT;

#[cfg(test)]
use crate::is_quantizable_block_linear;
use crate::{PrefixScatterRun, PrefixSegment, QWEN2_ROPE_THETA, QwenImage2Config};

#[derive(Clone, Copy)]
pub struct BlockMods<'g> {
    scale1: Value<'g>,
    gate1: Value<'g>,
    scale2: Value<'g>,
    gate2: Value<'g>,
}

fn compute_mods_flat<'g>(
    ops: &Ops<'g>,
    t_sin: Value<'g>,
    cfg: &QwenImage2Config,
    include_norm_out: bool,
) -> AuthorResult<(Value<'g>, Option<Value<'g>>)> {
    let d = cfg.hidden_dim() as usize;
    let te = ops.sub("time_text_embed.timestep_embedder");
    let t1 = ops.silu(te.linear("linear_1", t_sin, d)?)?;
    let t2 = ops.silu(te.linear("linear_2", t1, d)?)?;
    let mods_flat = ops.sub("modulation").linear("1", t2, 4 * d)?;
    let norm_out_scale = include_norm_out
        .then(|| ops.sub("norm_out").linear("linear", t2, d))
        .transpose()?;
    Ok((mods_flat, norm_out_scale))
}

/// What every block reads of the `mods_flat` that [`forward_prefix_embed`] and [`forward_step_embed`] return.
pub fn slice_block_mods<'g>(
    ops: &Ops<'g>,
    mods_flat: Value<'g>,
    cfg: &QwenImage2Config,
) -> AuthorResult<BlockMods<'g>> {
    let d = cfg.hidden_dim() as usize;
    Ok(BlockMods {
        scale1: ops.slice(mods_flat, 1, 0, d)?,
        gate1: ops.slice(mods_flat, 1, d, d)?,
        scale2: ops.slice(mods_flat, 1, 2 * d, d)?,
        gate2: ops.slice(mods_flat, 1, 3 * d, d)?,
    })
}

fn block_qkv_rope<'g>(
    blk: &Ops<'g>,
    h: Value<'g>,
    mods: BlockMods<'g>,
    cos: Value<'g>,
    sin: Value<'g>,
    seq_len: usize,
    cfg: &QwenImage2Config,
) -> AuthorResult<(Value<'g>, Value<'g>, Value<'g>)> {
    let (d, heads, hd, eps) = (
        cfg.hidden_dim() as usize,
        cfg.num_attention_heads as usize,
        cfg.attention_head_dim as usize,
        cfg.eps,
    );
    let n1 = blk.modulate(
        h,
        &Mod {
            shift: None,
            scale: mods.scale1,
            rows: Rows::PerBatch,
        },
        Norm::LAYER,
        eps,
    )?;
    let attn = blk.sub("attn");
    // Emit Q/K/V linears back-to-back on `n1` so `LiveExecBackend` quantizes `n1` once.
    let q_flat = attn.linear("to_q", n1, d)?;
    let k_flat = attn.linear("to_k", n1, d)?;
    let v_flat = attn.linear("to_v", n1, d)?;
    let q = blk.reshape(q_flat, [1, seq_len, heads, hd])?;
    let k = blk.reshape(k_flat, [1, seq_len, heads, hd])?;
    let v = blk.reshape(v_flat, [1, seq_len, heads, hd])?;
    let (q, k) = attn.qk_norm_rope_named(q, k, cos, sin, "norm_q", "norm_k", eps, true)?;
    Ok((q, k, v))
}

fn block_kv_rope<'g>(
    blk: &Ops<'g>,
    h: Value<'g>,
    mods: BlockMods<'g>,
    cos: Value<'g>,
    sin: Value<'g>,
    seq_len: usize,
    cfg: &QwenImage2Config,
) -> AuthorResult<(Value<'g>, Value<'g>)> {
    let (d, heads, hd, eps) = (
        cfg.hidden_dim() as usize,
        cfg.num_attention_heads as usize,
        cfg.attention_head_dim as usize,
        cfg.eps,
    );
    let n1 = blk.modulate(
        h,
        &Mod {
            shift: None,
            scale: mods.scale1,
            rows: Rows::PerBatch,
        },
        Norm::LAYER,
        eps,
    )?;
    let attn = blk.sub("attn");
    // Emit K/V linears back-to-back on `n1` so `LiveExecBackend` quantizes `n1` once while
    // skipping unused `to_q`, `norm_q`, and Q RoPE on the final prefix block.
    let k_flat = attn.linear("to_k", n1, d)?;
    let v_flat = attn.linear("to_v", n1, d)?;
    let k = blk.reshape(k_flat, [1, seq_len, heads, hd])?;
    let v = blk.reshape(v_flat, [1, seq_len, heads, hd])?;
    let k_normed = attn.rms_norm_weighted("norm_k", k, eps)?;
    let k_rope = blk.rope(k_normed, cos, sin, true, QWEN2_ROPE_THETA as f32)?;
    Ok((k_rope, v))
}

fn block_out_and_mlp<'g>(
    blk: &Ops<'g>,
    h: Value<'g>,
    attn_out: Value<'g>,
    mods: BlockMods<'g>,
    seq_len: usize,
    cfg: &QwenImage2Config,
) -> AuthorResult<Value<'g>> {
    let (d, ff, eps) = (
        cfg.hidden_dim() as usize,
        cfg.mlp_hidden_dim() as usize,
        cfg.eps,
    );
    let attn_flat = blk.reshape(attn_out, [1, seq_len, d])?;
    let proj = blk.sub("attn.to_out").linear("0", attn_flat, d)?;
    let h_mid = blk.gate_residual(h, proj, mods.gate1, Rows::PerBatch, GateMode::Tanh)?;
    let n2 = blk.modulate(
        h_mid,
        &Mod {
            shift: None,
            scale: mods.scale2,
            rows: Rows::PerBatch,
        },
        Norm::LAYER,
        eps,
    )?;
    let mlp = blk.sub("img_mlp");
    // Emit gate_layer + proj back-to-back on `n2` so `LiveExecBackend` quantizes `n2` once.
    let gate = mlp.linear("gate_layer", n2, ff)?;
    let up = mlp.linear("proj", n2, ff)?;
    let act = blk.silu_mul(gate, up)?;
    let mlp_out = mlp.linear("out", act, d)?;
    blk.gate_residual(h_mid, mlp_out, mods.gate2, Rows::PerBatch, GateMode::Tanh)
}

/// Step-invariant prefix embedding + timestep modulation prologue.
///
/// Returns `[h0, mods_flat]` where `h0: [1, prefix_len, D]` (BF16) and `mods_flat: [1, 4 * D]`
/// (BF16), read by every [`forward_prefix_block`] through [`slice_block_mods`].
pub fn forward_prefix_embed<'g>(
    ops: &Ops<'g>,
    prompt_embeds: Value<'g>,
    ref_latents: Option<Value<'g>>,
    t_zero_sin: Value<'g>,
    prefix_runs: &[PrefixScatterRun],
    cfg: &QwenImage2Config,
) -> AuthorResult<Vec<Value<'g>>> {
    let (d, eps) = (cfg.hidden_dim() as usize, cfg.eps);

    let p_shape = ops.shape(prompt_embeds)?;
    let (prompt_len, ctx_dim) = match p_shape.as_slice() {
        &[s, c] => (s, c),
        &[1, s, c] => (s, c),
        other => {
            return Err(AuthorError::InvalidShape {
                op: "forward_prefix_embed".into(),
                detail: format!("expected prompt_embeds [S, C] or [1, S, C], got {other:?}"),
            });
        }
    };
    let mut prompt_3d = if p_shape.len() == 2 {
        ops.reshape(prompt_embeds, [1, prompt_len, ctx_dim])?
    } else {
        prompt_embeds
    };
    if ops.dtype(prompt_3d)? != DType::Bf16 {
        prompt_3d = ops.cast(prompt_3d, DType::Bf16)?;
    }

    let (mods_flat, _) = compute_mods_flat(ops, t_zero_sin, cfg, false)?;

    // Exact zero-center RMSNorm: (x / rms) * (1 + w) = rms_norm(x) + rms_norm_weighted(x, w).
    let txt = ops.sub("txt_in");
    let txt_normed = txt.add(
        txt.rms_norm("text_norm_unit", prompt_3d, eps)?,
        txt.rms_norm_weighted("text_norm", prompt_3d, eps)?,
    )?;
    let txt_proj = txt.linear(
        "out_layer",
        txt.gelu(txt.linear("in_layer", txt_normed, d)?)?,
        d,
    )?;
    let ref_proj = ref_latents
        .map(|xr| {
            let xr_bf16 = if ops.dtype(xr)? == DType::Bf16 {
                xr
            } else {
                ops.cast(xr, DType::Bf16)?
            };
            ops.linear("img_in", xr_bf16, d)
        })
        .transpose()?;

    let h0 = if prefix_runs.len() == 1
        && matches!(prefix_runs[0], PrefixScatterRun::Text { src_start: 0, len } if len == prompt_len)
    {
        txt_proj
    } else {
        let mut slices = Vec::with_capacity(prefix_runs.len());
        for &run in prefix_runs {
            match run {
                PrefixScatterRun::Text { src_start, len } => {
                    slices.push(ops.slice(txt_proj, 1, src_start, len)?);
                }
                PrefixScatterRun::ReferenceImage { src_start, len } => {
                    let rp = ref_proj.ok_or_else(|| AuthorError::InvalidOp {
                        op: "forward_prefix_embed".into(),
                        detail: "reference scatter run requires ref_latents input".into(),
                    })?;
                    slices.push(ops.slice(rp, 1, src_start, len)?);
                }
            }
        }
        ops.concat(&slices, 1)?
    };
    Ok(vec![h0, mods_flat])
}

/// Single-block block-causal prefix encoder emitting `(k_prefix, v_prefix)` for layer `idx`
/// (and `h_next` when `compute_next_h == true`, skipping the unused final-layer attention + MLP
/// when `idx + 1 == cfg.num_layers`).
///
/// Preserves exact Qwen-Image 2.1 block-causal prefix semantics: causal (`Causal::BottomRight`)
/// for text segments and bidirectional (`Causal::None`) within each reference image segment over
/// `[0..seg.end)`.
///
/// Returns `[h_next, k_prefix, v_prefix]` when `compute_next_h == true`, or `[k_prefix, v_prefix]`
/// when `compute_next_h == false`.
#[allow(clippy::too_many_arguments)]
pub fn forward_prefix_block<'g>(
    ops: &Ops<'g>,
    idx: usize,
    h: Value<'g>,
    mods: BlockMods<'g>,
    cos_prefix: Value<'g>,
    sin_prefix: Value<'g>,
    prefix_segments: &[PrefixSegment],
    compute_next_h: bool,
    cfg: &QwenImage2Config,
) -> AuthorResult<Vec<Value<'g>>> {
    let (heads, hd) = (
        cfg.num_attention_heads as usize,
        cfg.attention_head_dim as usize,
    );
    let prefix_len = ops.shape(h)?[1];

    ops.block(idx, "transformer_blocks", |blk| {
        if !compute_next_h {
            let (k, v) = block_kv_rope(blk, h, mods, cos_prefix, sin_prefix, prefix_len, cfg)?;
            return Ok(vec![k, v]);
        }
        let (q, k, v) = block_qkv_rope(blk, h, mods, cos_prefix, sin_prefix, prefix_len, cfg)?;

        let mut seg_outs = Vec::with_capacity(prefix_segments.len());
        for &seg in prefix_segments {
            let seg_len = seg.end.saturating_sub(seg.start);
            if seg_len == 0 {
                continue;
            }
            let q_seg = if seg.start == 0 && seg_len == prefix_len {
                q
            } else {
                blk.slice(q, 1, seg.start, seg_len)?
            };
            let (k_seg, v_seg) = if seg.end == prefix_len {
                (k, v)
            } else {
                (blk.slice(k, 1, 0, seg.end)?, blk.slice(v, 1, 0, seg.end)?)
            };
            let mut attn = Attn::new(heads, heads, hd);
            attn.causal = if seg.is_text {
                Causal::BottomRight
            } else {
                Causal::None
            };
            seg_outs.push(blk.attention(q_seg, &[(k_seg, v_seg)], &attn)?);
        }
        let attn_p = if seg_outs.len() == 1 {
            seg_outs[0]
        } else {
            blk.concat(&seg_outs, 1)?
        };
        let h_next = block_out_and_mlp(blk, h, attn_p, mods, prefix_len, cfg)?;
        Ok(vec![h_next, k, v])
    })
}

/// All of the step-invariant pass as one computation. Returns `[k_0, v_0, k_1, v_1, ...]`.
#[allow(clippy::too_many_arguments)]
pub fn forward_prefix<'g>(
    ops: &Ops<'g>,
    prompt_embeds: Value<'g>,
    ref_latents: Option<Value<'g>>,
    t_zero_sin: Value<'g>,
    cos_prefix: Value<'g>,
    sin_prefix: Value<'g>,
    prefix_runs: &[PrefixScatterRun],
    prefix_segments: &[PrefixSegment],
    cfg: &QwenImage2Config,
) -> AuthorResult<Vec<Value<'g>>> {
    let embedded = forward_prefix_embed(ops, prompt_embeds, ref_latents, t_zero_sin, prefix_runs, cfg)?;
    let (mut h, mods) = (embedded[0], slice_block_mods(ops, embedded[1], cfg)?);
    let mut kv = Vec::with_capacity(2 * cfg.num_layers);
    for idx in 0..cfg.num_layers {
        let made = forward_prefix_block(ops, idx, h, mods, cos_prefix, sin_prefix, prefix_segments, true, cfg)?;
        h = made[0];
        kv.extend_from_slice(&made[1..]);
    }
    Ok(kv)
}

/// Per-step target latent embedding + timestep modulation prologue.
///
/// Returns `[h0, mods_flat, norm_out_scale]` where `h0: [1, target_len, D]`,
/// `mods_flat: [1, 4 * D]`, and `norm_out_scale: [1, D]` (all BF16).
pub fn forward_step_embed<'g>(
    ops: &Ops<'g>,
    latents: Value<'g>,
    t_sin: Value<'g>,
    cfg: &QwenImage2Config,
) -> AuthorResult<Vec<Value<'g>>> {
    let d = cfg.hidden_dim() as usize;
    let x_bf16 = if ops.dtype(latents)? == DType::Bf16 {
        latents
    } else {
        ops.cast(latents, DType::Bf16)?
    };
    let (mods_flat, norm_out_scale) = compute_mods_flat(ops, t_sin, cfg, true)?;
    let norm_out_scale = norm_out_scale.expect("include_norm_out = true");
    let h0 = ops.linear("img_in", x_bf16, d)?;
    Ok(vec![h0, mods_flat, norm_out_scale])
}

/// Single-block target denoising pass consuming layer `idx`'s `(k_prefix, v_prefix)` streamed
/// from 3-tier [`strassen::KvCache`] via [`DenseAttention::apply_with_kv_prefix`].
#[allow(clippy::too_many_arguments)]
pub fn forward_step_block<'g>(
    ops: &Ops<'g>,
    idx: usize,
    h: Value<'g>,
    mods: BlockMods<'g>,
    cos_target: Value<'g>,
    sin_target: Value<'g>,
    kv_prefix: Option<(Value<'g>, Value<'g>)>,
    cfg: &QwenImage2Config,
    attention: &DenseAttention,
) -> AuthorResult<Value<'g>> {
    let target_len = ops.shape(h)?[1];
    ops.block(idx, "transformer_blocks", |blk| {
        let (q, k, v) = block_qkv_rope(blk, h, mods, cos_target, sin_target, target_len, cfg)?;
        let attn = attention.apply_with_kv_prefix(blk, idx, q, kv_prefix, (k, v))?;
        block_out_and_mlp(blk, h, attn, mods, target_len, cfg)
    })
}

/// Per-step output projection (`proj_out` or Fun-Acc PDD head `pdd:pdd_head.{step}`) to the velocity.
pub fn forward_step_out<'g>(
    ops: &Ops<'g>,
    h: Value<'g>,
    norm_out_scale: Value<'g>,
    cfg: &QwenImage2Config,
    pdd_step: Option<usize>,
) -> AuthorResult<Value<'g>> {
    let (out_c, eps) = (cfg.packed_out_channels() as usize, cfg.eps);
    let out_mod = Mod {
        shift: None,
        scale: norm_out_scale,
        rows: Rows::PerBatch,
    };
    match pdd_step {
        Some(step) => ops.slot(PDD_SLOT)?.modulate_linear(
            &format!("pdd_head.{step}"),
            h,
            &out_mod,
            Norm::LAYER,
            eps,
            out_c,
        ),
        None => ops.modulate_linear("proj_out", h, &out_mod, Norm::LAYER, eps, out_c),
    }
}

/// [`forward_step_out`] fused with the exact FP32 Euler velocity update `latents_f32 + v_pred_f32 * dt_f32`.
pub fn forward_step_out_and_euler<'g>(
    ops: &Ops<'g>,
    latents_f32: Value<'g>,
    h: Value<'g>,
    norm_out_scale: Value<'g>,
    dt_f32: Value<'g>,
    cfg: &QwenImage2Config,
    pdd_step: Option<usize>,
) -> AuthorResult<Value<'g>> {
    let v_pred = forward_step_out(ops, h, norm_out_scale, cfg, pdd_step)?;
    let v_f32 = if ops.dtype(v_pred)? == DType::F32 {
        v_pred
    } else {
        ops.cast(v_pred, DType::F32)?
    };
    let delta = ops.scale_by(v_f32, dt_f32)?;
    ops.add(latents_f32, delta)
}

/// All of a denoising step as one computation, from each block's `(k_prefix, v_prefix)` to the velocity.
#[allow(clippy::too_many_arguments)]
pub fn forward_step<'g>(
    ops: &Ops<'g>,
    latents: Value<'g>,
    t_sin: Value<'g>,
    cos_target: Value<'g>,
    sin_target: Value<'g>,
    prefix_kv: &[(Value<'g>, Value<'g>)],
    cfg: &QwenImage2Config,
    pdd_step: Option<usize>,
    attention: &DenseAttention,
) -> AuthorResult<Value<'g>> {
    let embedded = forward_step_embed(ops, latents, t_sin, cfg)?;
    let (mut h, mods) = (embedded[0], slice_block_mods(ops, embedded[1], cfg)?);
    for idx in 0..cfg.num_layers {
        let kv = prefix_kv.get(idx).copied();
        h = forward_step_block(ops, idx, h, mods, cos_target, sin_target, kv, cfg, attention)?;
    }
    forward_step_out(ops, h, embedded[2], cfg, pdd_step)
}

#[cfg(test)]
struct Qwen2ManifestProbe;

#[cfg(test)]
impl WeightResolver for Qwen2ManifestProbe {
    fn resolve(&self, _slot: &str, _key: &str) -> AuthorResult<WeightMeta> {
        Ok(WeightMeta::new(2, WeightEncoding::Bf16))
    }

    fn contains(&self, _slot: &str, key: &str) -> bool {
        !key.ends_with(".bias")
    }
}

/// Derive the canonical 297-tensor [`WeightManifest`] directly from recording the per-block
/// prefix and step forward passes via [`derive_manifest_from_graphs`].
#[cfg(test)]
pub(crate) fn derive_manifest(cfg: &QwenImage2Config) -> AuthorResult<WeightManifest> {
    let (d, heads, hd, in_c, ctx_c, t_c) = (
        cfg.hidden_dim() as usize,
        cfg.num_attention_heads as usize,
        cfg.attention_head_dim as usize,
        cfg.packed_in_channels() as usize,
        cfg.context_in_dim as usize,
        cfg.timestep_embed_dim as usize,
    );
    let probe = Qwen2ManifestProbe;
    let mut graphs = Vec::with_capacity(3 + cfg.num_layers * 2);

    let pe_descs = [
        ("p", TensorDesc::contiguous(vec![1, 2, ctx_c], DType::Bf16)),
        ("t0", TensorDesc::contiguous(vec![1, t_c], DType::Bf16)),
    ];
    graphs.push(Ops::record_multi(&pe_descs, &probe, |ops, i| {
        forward_prefix_embed(
            ops,
            i[0],
            None,
            i[1],
            &[PrefixScatterRun::Text {
                src_start: 0,
                len: 2,
            }],
            cfg,
        )
    })?);

    let pb_descs = [
        ("h", TensorDesc::contiguous(vec![1, 2, d], DType::Bf16)),
        ("m", TensorDesc::contiguous(vec![1, 4 * d], DType::Bf16)),
        ("cp", TensorDesc::contiguous(vec![2, hd / 2], DType::F32)),
        ("sp", TensorDesc::contiguous(vec![2, hd / 2], DType::F32)),
    ];
    let segs = [PrefixSegment {
        start: 0,
        end: 2,
        is_text: true,
    }];
    for idx in 0..cfg.num_layers {
        let compute_next_h = idx + 1 < cfg.num_layers;
        graphs.push(Ops::record_multi(&pb_descs, &probe, |ops, i| {
            forward_prefix_block(ops, idx, i[0], slice_block_mods(ops, i[1], cfg)?, i[2], i[3], &segs, compute_next_h, cfg)
        })?);
    }

    let se_descs = [
        ("x", TensorDesc::contiguous(vec![1, 2, in_c], DType::F32)),
        ("t", TensorDesc::contiguous(vec![1, t_c], DType::Bf16)),
    ];
    graphs.push(Ops::record_multi(&se_descs, &probe, |ops, i| {
        forward_step_embed(ops, i[0], i[1], cfg)
    })?);

    let sb_descs = [
        ("h", TensorDesc::contiguous(vec![1, 2, d], DType::Bf16)),
        ("m", TensorDesc::contiguous(vec![1, 4 * d], DType::Bf16)),
        ("ct", TensorDesc::contiguous(vec![2, hd / 2], DType::F32)),
        ("st", TensorDesc::contiguous(vec![2, hd / 2], DType::F32)),
        ("kp", TensorDesc::contiguous(vec![1, 2, heads, hd], DType::Bf16)),
        ("vp", TensorDesc::contiguous(vec![1, 2, heads, hd], DType::Bf16)),
    ];
    let attn = DenseAttention::default();
    for idx in 0..cfg.num_layers {
        graphs.push(Ops::record(&sb_descs, &probe, |ops, i| {
            forward_step_block(ops, idx, i[0], slice_block_mods(ops, i[1], cfg)?, i[2], i[3], Some((i[4], i[5])), cfg, &attn)
        })?);
    }

    let out_descs = [
        ("x", TensorDesc::contiguous(vec![1, 2, in_c], DType::F32)),
        ("h", TensorDesc::contiguous(vec![1, 2, d], DType::Bf16)),
        ("nos", TensorDesc::contiguous(vec![1, d], DType::Bf16)),
        ("dt", TensorDesc::contiguous(vec![1], DType::F32)),
    ];
    graphs.push(Ops::record(&out_descs, &probe, |ops, i| {
        forward_step_out_and_euler(ops, i[0], i[1], i[2], i[3], cfg, None)
    })?);

    let refs: Vec<&_> = graphs.iter().collect();
    derive_manifest_from_graphs(&refs, Some(WeightSlot::DEFAULT), is_quantizable_block_linear)
}
