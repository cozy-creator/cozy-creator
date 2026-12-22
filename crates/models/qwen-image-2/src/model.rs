//! Pure stateless `strassen::prelude::Ops<'g>` forward passes for Qwen-Image 2.1
//! (`QwenImage21Transformer2DModel`).
//!
//! Zero runtime plumbing: all per-layer `(k_prefix, v_prefix)` stay 100% on device across
//! denoising steps, AdaLN modulation & tanh residual gating run in exact F32 (`ops.modulate`,
//! `ops.gate_residual`, `ops.modulate_linear`), and the 297-tensor manifest is derived directly
//! by recording `forward_prefix` + `forward_step`.

#![forbid(unsafe_code)]

use strassen::author::{WeightMeta, WeightResolver, derive_manifest_from_graphs};
use strassen::exec::{
    AttentionMask, AttentionParams, OperandQuantMask, PrecisionReq, StateKind, WeightEncoding,
};
use strassen::kernels::QuantLane;
use strassen::prelude::*;
use strassen::weights::WeightManifest;

use crate::pdd::QWEN2_PDD_SLOT;
use crate::{PrefixScatterRun, PrefixSegment, QwenImage2Config, qwen2_tensor_lane};

#[derive(Clone, Copy)]
struct BlockMods<'g> {
    scale1: Value<'g>,
    gate1: Value<'g>,
    scale2: Value<'g>,
    gate2: Value<'g>,
    norm_out_scale: Option<Value<'g>>,
}

fn compute_mods<'g>(
    ops: &Ops<'g>,
    t_sin: Value<'g>,
    cfg: &QwenImage2Config,
    include_norm_out: bool,
) -> AuthorResult<BlockMods<'g>> {
    let d = cfg.hidden_dim() as usize;
    let te = ops.sub("time_text_embed.timestep_embedder");
    let t1 = ops.silu(te.linear("linear_1", t_sin, d)?)?;
    let t2 = ops.silu(te.linear("linear_2", t1, d)?)?;
    let mods = ops.sub("modulation").linear("1", t2, 4 * d)?;
    Ok(BlockMods {
        scale1: ops.slice(mods, 1, 0, d)?,
        gate1: ops.slice(mods, 1, d, d)?,
        scale2: ops.slice(mods, 1, 2 * d, d)?,
        gate2: ops.slice(mods, 1, 3 * d, d)?,
        norm_out_scale: include_norm_out
            .then(|| ops.sub("norm_out").linear("linear", t2, d))
            .transpose()?,
    })
}

#[allow(clippy::too_many_arguments)]
fn block_qkv_rope<'g>(
    blk: &Ops<'g>,
    h: Value<'g>,
    zero_shift: Value<'g>,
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
    let n1 = blk.modulate(h, zero_shift, mods.scale1, eps, NormKind::LayerNorm)?;
    let attn = blk.sub("attn");
    let q = blk.reshape(attn.linear("to_q", n1, d)?, [1, seq_len, heads, hd])?;
    let k = blk.reshape(attn.linear("to_k", n1, d)?, [1, seq_len, heads, hd])?;
    let v = blk.reshape(attn.linear("to_v", n1, d)?, [1, seq_len, heads, hd])?;
    let (q, k) = attn.qk_norm_rope_named(q, k, cos, sin, "norm_q", "norm_k", eps, true)?;
    Ok((q, k, v))
}

fn block_out_and_mlp<'g>(
    blk: &Ops<'g>,
    h: Value<'g>,
    attn_out: Value<'g>,
    zero_shift: Value<'g>,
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
    let h_mid = blk.gate_residual(h, proj, mods.gate1, GateMode::Tanh)?;
    let n2 = blk.modulate(h_mid, zero_shift, mods.scale2, eps, NormKind::LayerNorm)?;
    let mlp = blk.sub("img_mlp");
    let act = blk.silu_mul(
        mlp.linear("gate_layer", n2, ff)?,
        mlp.linear("proj", n2, ff)?,
    )?;
    let mlp_out = mlp.linear("out", act, d)?;
    blk.gate_residual(h_mid, mlp_out, mods.gate2, GateMode::Tanh)
}

/// Step-invariant block-causal prefix pass producing per-layer `(k_prefix, v_prefix)` states
/// (`[k_0, v_0, ..., k_{L-1}, v_{L-1}]`) kept 100% on device across all denoising steps.
#[allow(clippy::too_many_arguments)]
pub fn forward_prefix<'g>(
    ops: &Ops<'g>,
    prompt_embeds: Value<'g>,
    ref_latents: Option<Value<'g>>,
    t_zero_sin: Value<'g>,
    cos_prefix: Value<'g>,
    sin_prefix: Value<'g>,
    zero_shift: Value<'g>,
    prefix_runs: &[PrefixScatterRun],
    prefix_segments: &[PrefixSegment],
    cfg: &QwenImage2Config,
) -> AuthorResult<Vec<Value<'g>>> {
    let (d, heads, hd, eps) = (
        cfg.hidden_dim() as usize,
        cfg.num_attention_heads as usize,
        cfg.attention_head_dim as usize,
        cfg.eps,
    );

    let p_shape = ops.shape(prompt_embeds)?;
    let (prompt_len, ctx_dim) = match p_shape.as_slice() {
        &[s, c] => (s, c),
        &[1, s, c] => (s, c),
        other => {
            return Err(AuthorError::InvalidShape {
                op: "forward_prefix".into(),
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

    let mods = compute_mods(ops, t_zero_sin, cfg, false)?;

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

    let mut h = if prefix_runs.len() == 1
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
                        op: "forward_prefix".into(),
                        detail: "reference scatter run requires ref_latents input".into(),
                    })?;
                    slices.push(ops.slice(rp, 1, src_start, len)?);
                }
            }
        }
        ops.concat(&slices, 1)?
    };

    let prefix_len = ops.shape(h)?[1];
    let mut kv_outputs = Vec::with_capacity(cfg.num_layers * 2);

    for idx in 0..cfg.num_layers {
        let (h_next, k_out, v_out) = ops.block(idx, "transformer_blocks", |blk| {
            let (q, k, v) = block_qkv_rope(
                blk, h, zero_shift, mods, cos_prefix, sin_prefix, prefix_len, cfg,
            )?;
            let k_state = blk.declare_state(
                format!("prefix_k.{idx}"),
                StateKind::PrefixReuse,
                blk.desc(k)?,
            );
            let v_state = blk.declare_state(
                format!("prefix_v.{idx}"),
                StateKind::PrefixReuse,
                blk.desc(v)?,
            );
            let (k_out, _) = blk.state_out("prefix_k", k, k_state)?;
            let (v_out, _) = blk.state_out("prefix_v", v, v_state)?;

            let mut seg_outs = Vec::with_capacity(prefix_segments.len());
            for (seg_i, &seg) in prefix_segments.iter().enumerate() {
                let seg_len = seg.end.saturating_sub(seg.start);
                if seg_len == 0 {
                    continue;
                }
                let mask = if seg.is_text {
                    AttentionMask::Causal
                } else {
                    AttentionMask::Dense
                };
                seg_outs.push(blk.attention_with_state(
                    &format!("prefix_attn_{seg_i}"),
                    blk.slice(q, 1, seg.start, seg_len)?,
                    blk.slice(k_out, 1, 0, seg.end)?,
                    blk.slice(v_out, 1, 0, seg.end)?,
                    AttentionParams {
                        heads,
                        kv_heads: heads,
                        head_dim: hd,
                        mask,
                        scale: None,
                    },
                    &[k_state, v_state],
                    &[],
                )?);
            }
            let attn_p = if seg_outs.len() == 1 {
                seg_outs[0]
            } else {
                blk.concat(&seg_outs, 1)?
            };
            let h_next = block_out_and_mlp(blk, h, attn_p, zero_shift, mods, prefix_len, cfg)?;
            Ok((h_next, k_out, v_out))
        })?;
        h = h_next;
        kv_outputs.push(k_out);
        kv_outputs.push(v_out);
    }
    Ok(kv_outputs)
}

/// Per-step target denoising pass consuming device-resident `prefix_kv` (`2 * num_layers` tensors)
/// and projecting through base `proj_out` or Fun-Acc PDD per-step head `pdd:pdd_head.{step}`.
#[allow(clippy::too_many_arguments)]
pub fn forward_step<'g>(
    ops: &Ops<'g>,
    latents: Value<'g>,
    t_sin: Value<'g>,
    cos_target: Value<'g>,
    sin_target: Value<'g>,
    zero_shift: Value<'g>,
    prefix_kv: &[Value<'g>],
    cfg: &QwenImage2Config,
    pdd_step: Option<usize>,
    use_int8_attn: bool,
    exact_attn_layers: &[usize],
) -> AuthorResult<Value<'g>> {
    if prefix_kv.len() != cfg.num_layers * 2 {
        return Err(AuthorError::InvalidShape {
            op: "forward_step".into(),
            detail: format!(
                "expected {} prefix_kv tensors, got {}",
                cfg.num_layers * 2,
                prefix_kv.len()
            ),
        });
    }
    let (d, heads, hd, out_c, eps) = (
        cfg.hidden_dim() as usize,
        cfg.num_attention_heads as usize,
        cfg.attention_head_dim as usize,
        cfg.packed_out_channels() as usize,
        cfg.eps,
    );
    let x_bf16 = if ops.dtype(latents)? == DType::Bf16 {
        latents
    } else {
        ops.cast(latents, DType::Bf16)?
    };
    let mods = compute_mods(ops, t_sin, cfg, true)?;
    let mut h = ops.linear("img_in", x_bf16, d)?;
    let target_len = ops.shape(h)?[1];

    for idx in 0..cfg.num_layers {
        let (k_prefix, v_prefix) = (prefix_kv[2 * idx], prefix_kv[2 * idx + 1]);
        h = ops.block(idx, "transformer_blocks", |blk| {
            let k_state = blk.declare_state(
                format!("prefix_k.{idx}"),
                StateKind::PrefixReuse,
                blk.desc(k_prefix)?,
            );
            let v_state = blk.declare_state(
                format!("prefix_v.{idx}"),
                StateKind::PrefixReuse,
                blk.desc(v_prefix)?,
            );
            let _ = (blk.state_in(k_state)?, blk.state_in(v_state)?);
            let (q, k, v) = block_qkv_rope(
                blk, h, zero_shift, mods, cos_target, sin_target, target_len, cfg,
            )?;
            let k_cat = blk.concat(&[k_prefix, k], 1)?;
            let v_cat = blk.concat(&[v_prefix, v], 1)?;
            let attn_params = AttentionParams {
                heads,
                kv_heads: heads,
                head_dim: hd,
                mask: AttentionMask::Dense,
                scale: None,
            };
            let attn = if use_int8_attn && !exact_attn_layers.contains(&idx) {
                blk.with_precision(
                    PrecisionReq::exact_dense().with_operand_quant(OperandQuantMask::INT8),
                )
                .attention_with_state(
                    "attn",
                    q,
                    k_cat,
                    v_cat,
                    attn_params,
                    &[k_state, v_state],
                    &[],
                )?
            } else {
                blk.attention_with_state(
                    "attn",
                    q,
                    k_cat,
                    v_cat,
                    attn_params,
                    &[k_state, v_state],
                    &[],
                )?
            };
            block_out_and_mlp(blk, h, attn, zero_shift, mods, target_len, cfg)
        })?;
    }

    let norm_out_scale = mods.norm_out_scale.expect("include_norm_out = true");
    match pdd_step {
        Some(step) => ops.slot(QWEN2_PDD_SLOT)?.modulate_linear(
            h,
            zero_shift,
            norm_out_scale,
            &format!("pdd_head.{step}"),
            out_c,
            eps,
        ),
        None => ops.modulate_linear(h, zero_shift, norm_out_scale, "proj_out", out_c, eps),
    }
}

struct Qwen2ManifestProbe;

impl WeightResolver for Qwen2ManifestProbe {
    fn resolve(&self, _slot: &str, _key: &str) -> AuthorResult<WeightMeta> {
        Ok(WeightMeta::new(2, WeightEncoding::Bf16))
    }

    fn contains(&self, _slot: &str, key: &str) -> bool {
        !key.ends_with(".bias")
    }
}

/// Derive the canonical 297-tensor [`WeightManifest`] directly from recording [`forward_prefix`]
/// and [`forward_step`] via [`derive_manifest_from_graphs`].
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
    let p_descs = [
        ("p", TensorDesc::contiguous(vec![1, 2, ctx_c], DType::Bf16)),
        ("t0", TensorDesc::contiguous(vec![1, t_c], DType::Bf16)),
        ("cp", TensorDesc::contiguous(vec![2, hd / 2], DType::F32)),
        ("sp", TensorDesc::contiguous(vec![2, hd / 2], DType::F32)),
        ("zs", TensorDesc::contiguous(vec![1, d], DType::Bf16)),
    ];
    let prefix_g = Ops::record_multi(&p_descs, &probe, |ops, i| {
        forward_prefix(
            ops,
            i[0],
            None,
            i[1],
            i[2],
            i[3],
            i[4],
            &[PrefixScatterRun::Text {
                src_start: 0,
                len: 2,
            }],
            &[PrefixSegment {
                start: 0,
                end: 2,
                is_text: true,
            }],
            cfg,
        )
    })?;

    let mut s_names: Vec<String> = vec![
        "x".into(),
        "t".into(),
        "ct".into(),
        "st".into(),
        "zs".into(),
    ];
    let mut s_descs = vec![
        TensorDesc::contiguous(vec![1, 2, in_c], DType::F32),
        TensorDesc::contiguous(vec![1, t_c], DType::Bf16),
        TensorDesc::contiguous(vec![2, hd / 2], DType::F32),
        TensorDesc::contiguous(vec![2, hd / 2], DType::F32),
        TensorDesc::contiguous(vec![1, d], DType::Bf16),
    ];
    for idx in 0..cfg.num_layers {
        s_names.push(format!("k{idx}"));
        s_descs.push(TensorDesc::contiguous(vec![1, 2, heads, hd], DType::Bf16));
        s_names.push(format!("v{idx}"));
        s_descs.push(TensorDesc::contiguous(vec![1, 2, heads, hd], DType::Bf16));
    }
    let s_pairs: Vec<(&str, TensorDesc)> =
        s_names.iter().map(String::as_str).zip(s_descs).collect();
    let step_g = Ops::record(&s_pairs, &probe, |ops, i| {
        forward_step(
            ops,
            i[0],
            i[1],
            i[2],
            i[3],
            i[4],
            &i[5..],
            cfg,
            None,
            false,
            &[],
        )
    })?;

    derive_manifest_from_graphs(&[&prefix_g, &step_g], Some(WeightSlot::DEFAULT), |k| {
        qwen2_tensor_lane(QuantLane::Int8ConvRot, k) != QuantLane::Bf16
    })
}
