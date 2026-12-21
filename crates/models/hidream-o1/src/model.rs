//! HiDream-O1-Image pure Qwen3-VL Unified Transformer mathematics authored cleanly on
//! `strassen::author::Net`.
//!
//! One single forward definition ([`hidream_prefix_forward`] + [`hidream_denoise_forward`] +
//! [`crate::vision::vision_forward`]) drives:
//! - Exact `758`-key [`WeightManifest`] & `39`-group bijection (`embed_tokens` + `visual` +
//!   `denoise_heads` + `36` decoder layers, skipping unused `lm_head.weight`),
//! - Eager recording-time weight & shape validation,
//! - Kernel selection, liveness arena planning, 4-regime residency planning, schedule verification,
//! - Live CPU & CUDA execution via `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.

use std::collections::BTreeMap;

use strassen::author::{AuthorError, AuthorResult, Net, Value, WeightMeta, WeightResolver};
use strassen::diffusion::f32_to_bf16_bits;
use strassen::exec::{
    AttentionMask, AttentionParams, OpGraph, OpKind, StateKind, TensorDesc, WeightEncoding,
};
use strassen::models::BlockGroupKind;
use strassen::tensor::DimVec;
use strassen::weights::{BlockGroupManifest, ExpectedWeight, WeightManifest};
use strassen::{DType, QuantLane};

use crate::config::{HiDreamO1Config, hidream_o1_tensor_quantizable};
use crate::vision::record_vision_graph;

/// Compute HiDream's sinusoidal timestep embedding (`cos` first, then `sin`, scaled by `1000`)
/// matching `packages/hidream-o1/hidream_o1/model.py::TimestepEmbedder.forward`.
pub fn sinusoidal_timestep_bf16(timestep_frequencies: usize, t_input: f32) -> Vec<u8> {
    let half = timestep_frequencies / 2;
    let log_10000 = 10000.0_f64.ln();
    let scaled = f64::from(t_input) * 1000.0;
    let mut cos_vals = Vec::with_capacity(half);
    let mut sin_vals = Vec::with_capacity(half);
    for i in 0..half {
        let freq = (-log_10000 * (i as f64) / (half as f64)).exp();
        let arg = (scaled * freq) as f32;
        cos_vals.push(arg.cos());
        sin_vals.push(arg.sin());
    }
    let mut out = Vec::with_capacity(timestep_frequencies * 2);
    for v in cos_vals.into_iter().chain(sin_vals) {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

/// Expand grouped-query KV tensor `[B, S, kv_heads, hd]` -> `[B, S, heads, hd]` via pure 5D
/// reshape + axis-3 concat (`head / groups == kv_head`), guaranteeing bit-identical GQA semantics
/// across CPU and CUDA SDPA backends while keeping cached prefix KV compact at `kv_heads`.
fn expand_gqa_kv<'p>(
    net: &Net<'p>,
    kv: Value<'p>,
    heads: usize,
    kv_heads: usize,
    hd: usize,
) -> AuthorResult<Value<'p>> {
    if heads == kv_heads {
        return Ok(kv);
    }
    if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Err(AuthorError::InvalidShape {
            op: "expand_gqa_kv".to_owned(),
            detail: format!("heads={heads} not divisible by kv_heads={kv_heads}"),
        });
    }
    let shape = net.shape(kv)?;
    let (b, seq) = (shape[0], shape[1]);
    let groups = heads / kv_heads;
    let kv5 = net.reshape(kv, [b, seq, kv_heads, 1, hd])?;
    let reps = vec![kv5; groups];
    let expanded = net.concat(&reps, 3)?;
    net.reshape(expanded, [b, seq, heads, hd])
}

/// Add `[1, N_vis, D]` DeepStack visual features into `[1, S, D]` hidden states at contiguous
/// sorted `<|image_pad|>` runs `(dst_start, len)` using pure graph `slice` + `add` + `concat`.
fn scatter_add_vision_runs<'p>(
    net: &Net<'p>,
    h: Value<'p>,
    vis: Value<'p>,
    runs: &[(usize, usize)],
) -> AuthorResult<Value<'p>> {
    if runs.is_empty() {
        return Ok(h);
    }
    let h_shape = net.shape(h)?;
    let vis_shape = net.shape(vis)?;
    let seq_len = h_shape[1];
    let total_run_len: usize = runs.iter().map(|&(_, len)| len).sum();
    if total_run_len != vis_shape[1] {
        return Err(AuthorError::InvalidShape {
            op: "scatter_add_vision_runs".to_owned(),
            detail: format!(
                "image_pad total length ({total_run_len}) != vision tokens ({})",
                vis_shape[1]
            ),
        });
    }

    let mut parts = Vec::with_capacity(runs.len() * 2 + 1);
    let mut cursor = 0usize;
    let mut src_off = 0usize;
    for &(dst_start, len) in runs {
        if dst_start < cursor || dst_start + len > seq_len {
            return Err(AuthorError::InvalidShape {
                op: "scatter_add_vision_runs".to_owned(),
                detail: format!(
                    "run ({dst_start}, {len}) out of bounds or unsorted for seq_len={seq_len}"
                ),
            });
        }
        if dst_start > cursor {
            parts.push(net.slice(h, 1, cursor, dst_start - cursor)?);
        }
        if len > 0 {
            let h_seg = net.slice(h, 1, dst_start, len)?;
            let v_seg = net.slice(vis, 1, src_off, len)?;
            parts.push(net.add(h_seg, v_seg)?);
            src_off += len;
        }
        cursor = dst_start + len;
    }
    if cursor < seq_len {
        parts.push(net.slice(h, 1, cursor, seq_len - cursor)?);
    }
    if parts.len() == 1 {
        Ok(parts[0])
    } else {
        net.concat(&parts, 1)
    }
}

/// Shared Qwen3-VL decoder layer output projection + SwiGLU MLP residual block.
fn hidream_layer_out_and_mlp<'p>(
    blk: &Net<'p>,
    h: Value<'p>,
    attn_out: Value<'p>,
    seq: usize,
    cfg: &HiDreamO1Config,
) -> AuthorResult<Value<'p>> {
    let d = cfg.text.hidden_size;
    let q_dim = cfg.text.q_dim();
    let ff = cfg.text.intermediate_size;
    let eps = cfg.text.rms_norm_eps;

    let attn_flat = blk.reshape(attn_out, [1, seq, q_dim])?;
    let o = blk.sub("self_attn").linear("o_proj", attn_flat, d)?;
    let h = blk.add(h, o)?;

    let x2 = blk.rms_norm_weighted("post_attention_layernorm", h, eps)?;
    let mlp = blk.sub("mlp");
    let gate = mlp.linear("gate_proj", x2, ff)?;
    let up = mlp.linear("up_proj", x2, ff)?;
    let act = mlp.silu_mul(gate, up)?;
    let down = mlp.linear("down_proj", act, d)?;
    blk.add(h, down)
}

/// Stage 1: causal prefix forward pass extracting per-layer compact `StateOut(prefix_kv)`
/// (`[1, prefix_len, kv_heads, hd]`) and adding optional DeepStack visual features after decoder
/// layers `0..deepstack_features.len()`.
///
/// Returns `[k_0, v_0, ..., k_{L-1}, v_{L-1}]`.
pub fn hidream_prefix_forward<'p>(
    net: &Net<'p>,
    h_init: Value<'p>,
    cos_prefix: Value<'p>,
    sin_prefix: Value<'p>,
    deepstack_features: &[Value<'p>],
    image_pad_runs: &[(usize, usize)],
    cfg: &HiDreamO1Config,
) -> AuthorResult<Vec<Value<'p>>> {
    let heads = cfg.text.num_attention_heads;
    let kv_heads = cfg.text.num_key_value_heads;
    let hd = cfg.text.head_dim;
    let q_dim = cfg.text.q_dim();
    let kv_dim = cfg.text.kv_dim();
    let eps = cfg.text.rms_norm_eps;
    let prefix_len = net.shape(h_init)?[1];

    let lm = net.sub("model.language_model");
    let mut h = h_init;
    let mut kv_outputs = Vec::with_capacity(cfg.text.num_hidden_layers * 2);

    for idx in 0..cfg.text.num_hidden_layers {
        let (h_next, k_out, v_out) = lm.block(idx, "layers", |blk| {
            let x = blk.rms_norm_weighted("input_layernorm", h, eps)?;
            let sa = blk.sub("self_attn");
            let q = sa.reshape(sa.linear("q_proj", x, q_dim)?, [1, prefix_len, heads, hd])?;
            let k = sa.reshape(sa.linear("k_proj", x, kv_dim)?, [1, prefix_len, kv_heads, hd])?;
            let v = sa.reshape(sa.linear("v_proj", x, kv_dim)?, [1, prefix_len, kv_heads, hd])?;

            let (q, k) =
                sa.qk_norm_rope_named(q, k, cos_prefix, sin_prefix, "q_norm", "k_norm", eps, false)?;

            let k_state =
                blk.declare_state(format!("prefix_k.{idx}"), StateKind::PrefixReuse, blk.desc(k)?);
            let v_state =
                blk.declare_state(format!("prefix_v.{idx}"), StateKind::PrefixReuse, blk.desc(v)?);
            let (k_out, _) = blk.state_out("prefix_k", k, k_state)?;
            let (v_out, _) = blk.state_out("prefix_v", v, v_state)?;

            let k_attn = expand_gqa_kv(&sa, k_out, heads, kv_heads, hd)?;
            let v_attn = expand_gqa_kv(&sa, v_out, heads, kv_heads, hd)?;
            let attn_out = sa.attention_with_state(
                "attn",
                q,
                k_attn,
                v_attn,
                AttentionParams {
                    heads,
                    kv_heads: heads,
                    head_dim: hd,
                    mask: AttentionMask::Causal,
                    scale: None,
                },
                &[k_state, v_state],
                &[],
            )?;
            let h_next = hidream_layer_out_and_mlp(blk, h, attn_out, prefix_len, cfg)?;
            Ok((h_next, k_out, v_out))
        })?;
        h = if idx < deepstack_features.len() && !image_pad_runs.is_empty() {
            scatter_add_vision_runs(net, h_next, deepstack_features[idx], image_pad_runs)?
        } else {
            h_next
        };
        kv_outputs.push(k_out);
        kv_outputs.push(v_out);
    }

    Ok(kv_outputs)
}

/// Stage 2: non-causal pixel-space denoising step consuming per-layer `StateIn(prefix_kv)` and
/// predicting `x0` `[1, n_target, patch_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn hidream_denoise_forward<'p>(
    net: &Net<'p>,
    z: Value<'p>,
    t_sin: Value<'p>,
    cos_denoise: Value<'p>,
    sin_denoise: Value<'p>,
    refs: Option<Value<'p>>,
    k_prefixes: &[Value<'p>],
    v_prefixes: &[Value<'p>],
    cfg: &HiDreamO1Config,
) -> AuthorResult<Value<'p>> {
    let d = cfg.text.hidden_size;
    let heads = cfg.text.num_attention_heads;
    let kv_heads = cfg.text.num_key_value_heads;
    let hd = cfg.text.head_dim;
    let q_dim = cfg.text.q_dim();
    let kv_dim = cfg.text.kv_dim();
    let eps = cfg.text.rms_norm_eps;
    let patch_dim = cfg.patch_dim();
    let n_target = net.shape(z)?[1];

    // Pinned denoise heads: `t_embedder1.mlp.{0,2}` + `x_embedder.{proj1,proj2}`.
    let t_mlp = net.sub("model.t_embedder1.mlp");
    let t1 = net.silu(t_mlp.linear_bias("0", t_sin, d)?)?;
    let t_emb = net.reshape(t_mlp.linear_bias("2", t1, d)?, [1, 1, d])?;

    let x_in = match refs {
        Some(r) => net.concat(&[z, r], 1)?,
        None => z,
    };
    let x_sub = net.sub("model.x_embedder");
    let x_h1 = x_sub.linear("proj1", x_in, cfg.x_bottleneck_dim)?;
    let x_emb = x_sub.linear_bias("proj2", x_h1, d)?;

    let mut h = net.concat(&[t_emb, x_emb], 1)?;
    let denoise_seq = net.shape(h)?[1];

    let lm = net.sub("model.language_model");
    for idx in 0..cfg.text.num_hidden_layers {
        let (k_prefix, v_prefix) = (k_prefixes[idx], v_prefixes[idx]);
        h = lm.block(idx, "layers", |blk| {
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

            let x = blk.rms_norm_weighted("input_layernorm", h, eps)?;
            let sa = blk.sub("self_attn");
            let q = sa.reshape(sa.linear("q_proj", x, q_dim)?, [1, denoise_seq, heads, hd])?;
            let k = sa.reshape(sa.linear("k_proj", x, kv_dim)?, [1, denoise_seq, kv_heads, hd])?;
            let v = sa.reshape(sa.linear("v_proj", x, kv_dim)?, [1, denoise_seq, kv_heads, hd])?;

            let (q, k) = sa.qk_norm_rope_named(
                q,
                k,
                cos_denoise,
                sin_denoise,
                "q_norm",
                "k_norm",
                eps,
                false,
            )?;

            let k_full = expand_gqa_kv(&sa, sa.concat(&[k_prefix, k], 1)?, heads, kv_heads, hd)?;
            let v_full = expand_gqa_kv(&sa, sa.concat(&[v_prefix, v], 1)?, heads, kv_heads, hd)?;
            let attn_out = sa.attention_with_state(
                "attn",
                q,
                k_full,
                v_full,
                AttentionParams {
                    heads,
                    kv_heads: heads,
                    head_dim: hd,
                    mask: AttentionMask::Dense,
                    scale: None,
                },
                &[k_state, v_state],
                &[],
            )?;
            hidream_layer_out_and_mlp(blk, h, attn_out, denoise_seq, cfg)
        })?;
    }

    // Final RMSNorm + pixel linear head strictly over target slice `h[:, 1..1 + n_target]`.
    let h_target = net.slice(h, 1, 1, n_target)?;
    let normed = lm.rms_norm_weighted("norm", h_target, eps)?;
    net.sub("model.final_layer2")
        .linear_bias("linear", normed, patch_dim)
}

// ============================================================================
// Graph Recording & Single-Source-of-Truth Manifest Derivation (`758` keys)
// ============================================================================

/// Record [`hidream_prefix_forward`] into an immutable [`OpGraph`].
///
/// Input order: `[h_init, cos_prefix, sin_prefix, deepstack_0, ...]`.
/// Output order: `[prefix_k_0, prefix_v_0, ..., prefix_k_{L-1}, prefix_v_{L-1}]`.
pub fn record_prefix_graph(
    cfg: &HiDreamO1Config,
    prefix_len: usize,
    image_pad_runs: &[(usize, usize)],
    deepstack_count: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let d = cfg.text.hidden_size;
    let hd = cfg.text.head_dim;
    let mut names: Vec<String> = vec![
        "h_init".into(),
        "cos_prefix".into(),
        "sin_prefix".into(),
    ];
    let mut descs_owned: Vec<TensorDesc> = vec![
        TensorDesc::contiguous(vec![1, prefix_len, d], dtype),
        TensorDesc::contiguous(vec![prefix_len, hd / 2], DType::F32),
        TensorDesc::contiguous(vec![prefix_len, hd / 2], DType::F32),
    ];

    let n_vis: usize = image_pad_runs.iter().map(|&(_, len)| len).sum();
    let active_ds = if n_vis > 0 { deepstack_count } else { 0 };
    for i in 0..active_ds {
        names.push(format!("deepstack_{i}"));
        descs_owned.push(TensorDesc::contiguous(vec![1, n_vis, d], dtype));
    }

    let descs: Vec<(&str, TensorDesc)> = names
        .iter()
        .map(String::as_str)
        .zip(descs_owned)
        .collect();
    Net::record_multi(&descs, resolver, |net, ins| {
        let ds_slice = &ins[3..3 + active_ds];
        hidream_prefix_forward(net, ins[0], ins[1], ins[2], ds_slice, image_pad_runs, cfg)
    })
}

/// Record [`hidream_denoise_forward`] into an immutable [`OpGraph`].
///
/// Input order:
/// `[z, t_sin, cos_denoise, sin_denoise, (refs if n_refs > 0), prefix_k_0, prefix_v_0, ...]`.
pub fn record_denoise_graph(
    cfg: &HiDreamO1Config,
    prefix_len: usize,
    n_target: usize,
    n_refs: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let patch_dim = cfg.patch_dim();
    let kv_heads = cfg.text.num_key_value_heads;
    let hd = cfg.text.head_dim;
    let denoise_seq = 1 + n_target + n_refs;

    let mut names: Vec<String> = vec![
        "z".into(),
        "t_sin".into(),
        "cos_denoise".into(),
        "sin_denoise".into(),
    ];
    let mut descs_owned: Vec<TensorDesc> = vec![
        TensorDesc::contiguous(vec![1, n_target, patch_dim], dtype),
        TensorDesc::contiguous(vec![1, cfg.timestep_frequencies], dtype),
        TensorDesc::contiguous(vec![denoise_seq, hd / 2], DType::F32),
        TensorDesc::contiguous(vec![denoise_seq, hd / 2], DType::F32),
    ];
    if n_refs > 0 {
        names.push("refs".into());
        descs_owned.push(TensorDesc::contiguous(vec![1, n_refs, patch_dim], dtype));
    }
    let kv_start = names.len();
    for idx in 0..cfg.text.num_hidden_layers {
        names.push(format!("prefix_k_{idx}"));
        descs_owned.push(TensorDesc::contiguous(
            vec![1, prefix_len, kv_heads, hd],
            dtype,
        ));
        names.push(format!("prefix_v_{idx}"));
        descs_owned.push(TensorDesc::contiguous(
            vec![1, prefix_len, kv_heads, hd],
            dtype,
        ));
    }

    let descs: Vec<(&str, TensorDesc)> = names
        .iter()
        .map(String::as_str)
        .zip(descs_owned)
        .collect();
    Net::record(&descs, resolver, |net, ins| {
        let refs = (n_refs > 0).then(|| ins[4]);
        let k_prefixes: Vec<Value<'_>> = (0..cfg.text.num_hidden_layers)
            .map(|i| ins[kv_start + 2 * i])
            .collect();
        let v_prefixes: Vec<Value<'_>> = (0..cfg.text.num_hidden_layers)
            .map(|i| ins[kv_start + 2 * i + 1])
            .collect();
        hidream_denoise_forward(
            net,
            ins[0],
            ins[1],
            ins[2],
            ins[3],
            refs,
            &k_prefixes,
            &v_prefixes,
            cfg,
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

fn collect_graph_weights(
    graph: &OpGraph,
    forced_group: Option<&str>,
    seen: &mut BTreeMap<String, (Vec<usize>, String)>,
) {
    let block_names: BTreeMap<_, String> = graph
        .blocks
        .iter()
        .map(|b| {
            let trimmed = b
                .name
                .strip_prefix("model:model.")
                .or_else(|| b.name.strip_prefix("model:"))
                .unwrap_or(&b.name)
                .to_owned();
            (b.id, trimmed)
        })
        .collect();

    for node in &graph.nodes {
        let group = match forced_group {
            Some(g) => g.to_owned(),
            None => node
                .block
                .and_then(|bid| block_names.get(&bid).cloned())
                .unwrap_or_else(|| "denoise_heads".to_owned()),
        };
        match &node.op {
            OpKind::Linear {
                in_features,
                out_features,
                weight,
                bias,
            } => {
                seen.entry(weight.key.clone())
                    .or_insert_with(|| (vec![*out_features, *in_features], group.clone()));
                if let Some(b) = bias {
                    seen.entry(b.key.clone())
                        .or_insert_with(|| (vec![*out_features], group));
                }
            }
            OpKind::LayerNorm { weight, bias, .. } => {
                let dim = graph
                    .value_desc(node.inputs[0])
                    .and_then(|d| d.shape.last().copied())
                    .unwrap_or(0);
                if let Some(w) = weight {
                    seen.entry(w.key.clone())
                        .or_insert_with(|| (vec![dim], group.clone()));
                }
                if let Some(b) = bias {
                    seen.entry(b.key.clone())
                        .or_insert_with(|| (vec![dim], group));
                }
            }
            OpKind::RmsNorm {
                weight: Some(w), ..
            } => {
                let dim = graph
                    .value_desc(node.inputs[0])
                    .and_then(|d| d.shape.last().copied())
                    .unwrap_or(0);
                seen.entry(w.key.clone())
                    .or_insert_with(|| (vec![dim], group));
            }
            OpKind::QkNormRope {
                head_dim,
                q_weight,
                k_weight,
                ..
            } => {
                seen.entry(q_weight.key.clone())
                    .or_insert_with(|| (vec![*head_dim], group.clone()));
                seen.entry(k_weight.key.clone())
                    .or_insert_with(|| (vec![*head_dim], group));
            }
            _ => {}
        }
    }
}

/// Derive the exact `758`-key [`WeightManifest`] directly from recording our single
/// `strassen::author::Net` forwards ([`record_vision_graph`] + [`record_denoise_graph`]) plus
/// the two host-side lookup tables (`embed_tokens.weight` and `visual.pos_embed.weight`).
pub fn derive_hidream_manifest(cfg: &HiDreamO1Config) -> AuthorResult<WeightManifest> {
    let probe = ManifestProbeResolver;
    let m = cfg.vision.spatial_merge_size;
    let vis_graph = record_vision_graph(&cfg.vision, &[(1, m, m)], DType::Bf16, &probe)?;
    let denoise_graph = record_denoise_graph(cfg, 2, 2, 0, DType::Bf16, &probe)?;

    let mut seen: BTreeMap<String, (Vec<usize>, String)> = BTreeMap::new();
    // Host-side lookup tables (never uploaded as GPU compute graph weights).
    seen.insert(
        "model.language_model.embed_tokens.weight".to_owned(),
        (
            vec![cfg.text.vocab_size, cfg.text.hidden_size],
            "embed_tokens".to_owned(),
        ),
    );
    seen.insert(
        "model.visual.pos_embed.weight".to_owned(),
        (
            vec![cfg.vision.num_position_embeddings, cfg.vision.hidden_size],
            "visual".to_owned(),
        ),
    );

    collect_graph_weights(&vis_graph, Some("visual"), &mut seen);
    // Restore exact 5D Conv3d checkpoint shape `[1152, 3, 2, 16, 16]` for `patch_embed.proj.weight`.
    if let Some((sh, _)) = seen.get_mut("model.visual.patch_embed.proj.weight") {
        *sh = vec![
            cfg.vision.hidden_size,
            cfg.vision.in_channels,
            cfg.vision.temporal_patch_size,
            cfg.vision.patch_size,
            cfg.vision.patch_size,
        ];
    }

    collect_graph_weights(&denoise_graph, None, &mut seen);

    let mut group_order = Vec::with_capacity(3 + cfg.text.num_hidden_layers);
    group_order.push(("embed_tokens".to_owned(), BlockGroupKind::PinnedShared, true));
    group_order.push(("visual".to_owned(), BlockGroupKind::PinnedShared, true));
    group_order.push((
        "denoise_heads".to_owned(),
        BlockGroupKind::PinnedShared,
        false,
    ));
    for i in 0..cfg.text.num_hidden_layers {
        group_order.push((
            format!("language_model.layers.{i}"),
            BlockGroupKind::StreamedBlock,
            false,
        ));
    }

    let mut weights = Vec::with_capacity(seen.len());
    let mut groups = Vec::with_capacity(group_order.len());
    for (group_name, kind, stage_only) in group_order {
        let mut g_keys = Vec::new();
        let mut logical_sum = 0u64;
        let mut aligned_sum = 0u64;
        for (key, (shape, grp)) in &seen {
            if grp != &group_name {
                continue;
            }
            let dim_vec = DimVec::from_slice(shape).map_err(AuthorError::Strassen)?;
            let logical_bytes = (shape.iter().product::<usize>() as u64) * 2;
            let aligned_bytes = (logical_bytes + 255) & !255;
            weights.push(ExpectedWeight {
                key: key.clone(),
                shape: dim_vec,
                dtype: DType::Bf16,
                quantizable: hidream_o1_tensor_quantizable(key),
                optional: false,
                group: group_name.clone(),
                sub_phase: None,
                logical_bytes,
                lora_target: key.strip_suffix(".weight").map(str::to_owned),
                lane: QuantLane::Bf16,
            });
            g_keys.push(key.clone());
            logical_sum += logical_bytes;
            aligned_sum += aligned_bytes;
        }
        groups.push(BlockGroupManifest {
            name: group_name,
            kind,
            weights: g_keys,
            sub_phases: Vec::new(),
            logical_bytes: logical_sum,
            aligned_bytes: aligned_sum,
            stage_only,
        });
    }

    Ok(WeightManifest { weights, groups })
}
