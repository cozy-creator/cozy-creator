//! Pure stateless `strassen::prelude::Ops<'g>` forward passes for Qwen-Image 2.1
//! (`QwenImage21Transformer2DModel`).
//!
//! Zero runtime plumbing: all per-layer `(k_prefix, v_prefix)` stay 100% on device across
//! denoising steps, AdaLN modulation & tanh residual gating run in exact F32 registers via
//! fused `adaln_layer_norm_bf16` / `fused_tanh_gate_residual_bf16`, Q/K/V and MLP gate/up
//! linears are emitted back-to-back to share a single `int8_rotate_quantize` FWHT256 pass,
//! and the 297-tensor manifest is derived directly by recording `forward_prefix` + `forward_step`.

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
use crate::{PrefixScatterRun, PrefixSegment, QwenImage2Config};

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

/// Step-invariant block-causal prefix pass producing per-layer `(k_prefix, v_prefix)` tensors
/// (`[k_0, v_0, ..., k_{L-1}, v_{L-1}]`) kept 100% on device across all denoising steps.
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
            Ok((h_next, k, v))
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
    prefix_kv: &[Value<'g>],
    cfg: &QwenImage2Config,
    pdd_step: Option<usize>,
    attention: &DenseAttention,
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
    let (d, out_c, eps) = (
        cfg.hidden_dim() as usize,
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
            let (q, k, v) = block_qkv_rope(blk, h, mods, cos_target, sin_target, target_len, cfg)?;
            let attn = attention.apply(blk, idx, q, &[(k_prefix, v_prefix), (k, v)])?;
            block_out_and_mlp(blk, h, attn, mods, target_len, cfg)
        })?;
    }

    let norm_out_scale = mods.norm_out_scale.expect("include_norm_out = true");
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

/// Derive the canonical 297-tensor [`WeightManifest`] directly from recording [`forward_prefix`]
/// and [`forward_step`] via [`derive_manifest_from_graphs`].
#[cfg(test)]
pub(crate) fn derive_manifest(cfg: &QwenImage2Config) -> AuthorResult<WeightManifest> {
    let (heads, hd, in_c, ctx_c, t_c) = (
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
    ];
    let prefix_g = Ops::record_multi(&p_descs, &probe, |ops, i| {
        forward_prefix(
            ops,
            i[0],
            None,
            i[1],
            i[2],
            i[3],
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

    let mut s_names: Vec<String> = vec!["x".into(), "t".into(), "ct".into(), "st".into()];
    let mut s_descs = vec![
        TensorDesc::contiguous(vec![1, 2, in_c], DType::F32),
        TensorDesc::contiguous(vec![1, t_c], DType::Bf16),
        TensorDesc::contiguous(vec![2, hd / 2], DType::F32),
        TensorDesc::contiguous(vec![2, hd / 2], DType::F32),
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
        forward_step(ops, i[0], i[1], i[2], i[3], &i[4..], cfg, None, &DenseAttention::default())
    })?;

    derive_manifest_from_graphs(
        &[&prefix_g, &step_g],
        Some(WeightSlot::DEFAULT),
        is_quantizable_block_linear,
    )
}

/// The least that [`forward_prefix`] over `prefix` tokens and [`forward_step`] over `target` take beside weights: all keys
/// and values, and what one block's MLP holds as it multiplies its gate. INT8 weights take 1.5 rows more, but nobody has
/// chosen the weights yet.
pub fn least_bytes(prefix: usize, target: usize, cfg: &QwenImage2Config) -> u64 {
    let row = 2 * cfg.hidden_dim() as usize;
    (2 * cfg.num_layers * row * prefix + 10 * row * prefix.max(target)) as u64
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use strassen::exec::graph::{OpGraph, OpKind};
    use strassen::exec::{CompiledPlan, ExecTarget, allocate_arena, plan_residency_ladder, resolve_workspaces, select_kernels_for_graph, verify_schedule};
    use strassen::HardwareBudget;

    use super::*;
    use crate::build_joint_layout;

    /// The model's weights, with the blocks' linear layers in one encoding.
    struct Blocks(BTreeMap<String, Vec<usize>>, WeightEncoding);

    impl WeightResolver for Blocks {
        fn resolve(&self, _slot: &str, key: &str) -> AuthorResult<WeightMeta> {
            let encoding = if is_quantizable_block_linear(key) { self.1 } else { WeightEncoding::Bf16 };
            WeightMeta::from_shape(self.0[key].clone(), encoding)
        }

        fn contains(&self, _slot: &str, key: &str) -> bool {
            self.0.contains_key(key)
        }
    }

    /// The plans for `graph` on a card with `room` bytes, the largest first.
    fn plans(graph: &OpGraph, room: u64) -> Vec<CompiledPlan> {
        let budget = HardwareBudget {
            usable_vram_bytes: room,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let mut choices = select_kernels_for_graph(graph, ExecTarget::Sm120).unwrap();
        // The rows of a linear layer quantized to INT8.
        let quantized = |node: &strassen::exec::graph::OpNode| match &node.op {
            OpKind::Linear { .. } => graph.value_desc(node.inputs[0]).unwrap().numel().unwrap() as u64,
            _ => 0,
        };
        resolve_workspaces(graph, &mut choices, |node, choice| {
            Ok(if choice.kernel_id == "gemm_int8_mma" { quantized(node) } else { 0 })
        })
        .unwrap();
        let ladder = plan_residency_ladder(graph, &allocate_arena(graph, &choices).unwrap(), &budget).unwrap();
        for plan in &ladder.plans {
            verify_schedule(graph, plan).unwrap();
        }
        ladder.plans
    }

    /// The least of the card's memory that a run of `graph` takes beside `kept` bytes, and how much of it are weights.
    fn need(graph: &OpGraph, kept: u64) -> (u64, u64) {
        let least = plans(graph, 1 << 42).iter().map(|plan| plan.peak_total_vram_bytes).min().unwrap();
        let bytes = |weights: &[strassen::exec::graph::WeightRef]| weights.iter().map(|w| w.bytes).sum::<u64>();
        let block = graph.blocks.iter().map(|block| bytes(&block.weights)).max().unwrap();
        (least + kept, bytes(&graph.pinned_weights) + block)
    }

    /// The pass over a prompt with references, one step, and the bytes of the references' keys and values.
    fn graphs(blocks: WeightEncoding, megapixels: u32, references: usize) -> (OpGraph, OpGraph, u64, u64) {
        let cfg = QwenImage2Config::base_21();
        let shapes = derive_manifest(&cfg).unwrap().weights.into_iter();
        let shapes = shapes.map(|t| (t.key, t.shape.to_u64_vec().iter().map(|&n| n as usize).collect()));
        let weights = Blocks(shapes.collect(), blocks);
        let side = (f64::from(megapixels << 20).sqrt() / 32.0).round() as u32 * 2;
        let grids: Vec<(u32, u32)> = (0..references).map(|i| if i == 0 { (side, side) } else { (64, 64) }).collect();
        // Four tokens of a picture take one place in the text.
        let refs = grids.iter().map(|&(h, w)| (h * w) as usize).sum::<usize>();
        let mut pads = vec![false; 100];
        for &(h, w) in &grids {
            pads.extend(vec![true; (h * w / 4) as usize]);
            pads.push(false);
        }
        let text = pads.len();
        let joint =
            build_joint_layout(text, (side, side), &grids, Some(&pads), false, cfg.axes_dims_rope).unwrap();
        let (prefix, target) = (joint.prefix_len, joint.target_len);
        assert_eq!(prefix, 100 + references + refs);
        let bf16 = |shape: &[usize]| TensorDesc::contiguous(shape.to_vec(), DType::Bf16);
        let f32 = |shape: &[usize]| TensorDesc::contiguous(shape.to_vec(), DType::F32);
        let (hd, t_c) = (cfg.attention_head_dim as usize, cfg.timestep_embed_dim as usize);
        let (heads, in_c) = (cfg.num_attention_heads as usize, cfg.packed_in_channels() as usize);
        let inputs = [
            ("p", bf16(&[1, text, cfg.context_in_dim as usize])),
            ("r", bf16(&[1, refs, in_c])),
            ("t0", bf16(&[1, t_c])),
            ("cp", f32(&[prefix, hd / 2])),
            ("sp", f32(&[prefix, hd / 2])),
        ];
        let pass = Ops::record_multi(&inputs, &weights, |ops, i| {
            let (runs, segments) = (&joint.prefix_runs, &joint.token_metadata.prefix_segments);
            forward_prefix(ops, i[0], Some(i[1]), i[2], i[3], i[4], runs, segments, &cfg)
        })
        .unwrap();
        let mut inputs = vec![
            ("x".to_owned(), f32(&[1, target, in_c])),
            ("t".to_owned(), bf16(&[1, t_c])),
            ("ct".to_owned(), f32(&[target, hd / 2])),
            ("st".to_owned(), f32(&[target, hd / 2])),
        ];
        inputs.extend((0..2 * cfg.num_layers).map(|i| (format!("kv{i}"), bf16(&[1, prefix, heads, hd]))));
        let inputs: Vec<(&str, TensorDesc)> = inputs.iter().map(|(name, desc)| (name.as_str(), desc.clone())).collect();
        let step = Ops::record(&inputs, &weights, |ops, i| {
            forward_step(ops, i[0], i[1], i[2], i[3], &i[4..], &cfg, None, &DenseAttention::default())
        })
        .unwrap();
        let kv = 2 * cfg.num_layers * prefix * heads * hd * 2;
        (pass, step, kv as u64, least_bytes(prefix, target, &cfg))
    }

    #[test]
    fn a_references_keys_and_values_are_held_once() {
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        println!("GiB a card must have free: the pass over the references, and a step");
        for blocks in [WeightEncoding::Int8, WeightEncoding::Bf16] {
            for (references, megapixels) in (1..=4).flat_map(|n| [1, 2, 4, 16].map(|mp| (n, mp))) {
                let (pass, step, kv, least) = graphs(blocks, megapixels, references);
                let ((pass_twice, _), (step_twice, _)) = (need(&pass, kv), need(&step, kv));
                let made: BTreeSet<_> = pass.outputs.iter().copied().collect();
                let read: BTreeSet<_> = step.inputs[4..].iter().copied().collect();
                let ((pass, weights), (step, _)) = (need(&pass.with_leaving(made), kv), need(&step.with_in_place(read), kv));
                let least = least + weights;
                println!(
                    "{blocks:?}, {references} references at {megapixels} MP: held twice {:.2} and {:.2}, once {:.2} and {:.2}; keys and values {:.2}, the check asks for {:.2}",
                    gib(pass_twice), gib(step_twice), gib(pass), gib(step), gib(kv), gib(least),
                );
                // But for a block's own.
                assert!(pass_twice - pass > kv / 10 * 9 && step_twice - step > kv / 10 * 9);
                // What is refused can't run, and little is let in that can't.
                let need = pass.max(step);
                assert!(least <= need && least > need / 100 * 95);
            }
        }
    }

    #[test]
    fn plans_leave_room_for_the_keys_and_values_beside_them() {
        const MIB: u64 = 1 << 20;
        let pages = |bytes: u64| bytes.next_multiple_of(2 * MIB);
        // What a plan takes, with each resident weight in pages of its own.
        let taken = |graph: &OpGraph, plan: &CompiledPlan| {
            let pinned = &graph.blocks[..plan.pinned_prefix_blocks];
            let weights = pinned.iter().flat_map(|block| &block.weights).chain(&graph.pinned_weights);
            let counted = pinned.iter().map(|block| pages(block.staged_weight_bytes().unwrap())).sum::<u64>();
            plan.peak_total_vram_bytes + weights.map(|w| pages(w.bytes)).sum::<u64>()
                - counted
                - pages(graph.pinned_weight_bytes)
        };
        let same = |some: &[CompiledPlan], others: &[CompiledPlan]| {
            let rungs = |plans: &[CompiledPlan]| -> Vec<_> {
                plans.iter().map(|plan| (plan.residency_mode, plan.peak_total_vram_bytes)).collect()
            };
            rungs(some) == rungs(others)
        };
        // What plans get of a limit of 8 and of 6 GiB, and of a whole card of 24 GB.
        for (megapixels, room, roomy) in [(1, 7776 * MIB, false), (1, 5728 * MIB, false), (4, 22488 * MIB, true)] {
            let (pass, step, ..) = graphs(WeightEncoding::Int8, megapixels, 1);
            let made = pass.outputs.iter().copied().collect();
            let read: BTreeSet<_> = step.inputs[4..].iter().copied().collect();
            let kv = read.iter().map(|&val| pages(step.value_desc(val).unwrap().byte_len().unwrap())).sum::<u64>();
            for graph in [pass.with_leaving(made), step.with_in_place(read)] {
                let aware = graph.clone().with_room_beside();
                let (before, after) = (plans(&graph, room), plans(&aware, room));
                let [old, new] = [&before, &after].map(|plans| taken(&graph, &plans[0]) + kv);
                println!(
                    "{megapixels} MP, {} MiB, {} of them beside: {:?} takes {}, {:?} takes {}",
                    room / MIB, kv / MIB, before[0].residency_mode, old / MIB, after[0].residency_mode, new / MIB,
                );
                assert_eq!(aware.beside, kv);
                assert!(new <= room);
                assert_eq!((old <= room, same(&before, &after)), (roomy, roomy));
                // The smallest plan stays, also where they leave no room for it.
                let [least, last] = [&before, &after].map(|plans| plans.last().unwrap().peak_total_vram_bytes);
                assert_eq!(least, last);
                assert!(same(&plans(&aware, least + kv / 2), &plans(&graph, least + kv / 2)));
            }
        }
    }
}
