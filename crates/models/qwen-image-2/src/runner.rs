//! Thin `strassen::author::Net` + `strassen::exec::CudaExecBackend` (`LiveExecBackend`) +
//! `OomStepDownRunner` implementation of Qwen-Image 2.1 (`1Q` flagship pilot).
//!
//! Zero duplicated runtime, memory, KV-placement, streaming, or graph-capture policy:
//! - ONE recorded `Net` topology (`forward_timestep` + `forward_prefix` + `forward_step`) drives
//!   manifest derivation, shape validation, kernel selection, liveness arena planning, 4-regime
//!   residency planning (`FullResident` / `PartialResidentPin` / `FullDoubleBuffered` / `SingleSlot`),
//!   two-stream schedule verification, and live CPU/CUDA execution.
//! - Compiled `PlanLadder`s, `CudaExecBackend` CUDA Graphs, and step-invariant prefix KV states
//!   persist across warm invocations on the session.
//! - Zero manual `10 GiB` / `24 GiB` / `512 MiB` KV placement heuristics, zero `StreamedBlocks`,
//!   zero `StepGraph`, zero `reclaim_own_vmm_weights`, zero `#[cfg(feature = "cuda")]`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use strassen::adapter::LoraSet;
use strassen::author::{
    AuthorError, AuthorResult, MemoryWeightResolver, Net, Value, WeightMeta, WeightResolver,
    WeightSlot, decode_f32_slice, encode_f32_slice,
};
use strassen::ctx::StepCtx;
use strassen::diffusion::f32_to_bf16_bits;
use strassen::engine::Engine;
use strassen::exec::{
    AttentionMask, AttentionParams, CudaExecBackend, ExecBackend, ExecError, ExecOutput,
    GraphFingerprint, HardwareBudget, LiveBackendConfig, LiveBackendStats, OomStepDownRunner,
    OpGraph, OpKind, PlanLadder, ResidencyMode, StateKind, StepDownAttempt, StepDownOutcome,
    StepDownReceipt, TensorDesc, ValId, WeightByteSource, WeightEncoding,
};
use strassen::model::RunCallbacks;
use strassen::models::BlockGroupKind;
use strassen::tensor::DimVec;
use strassen::weights::{BlockGroupManifest, ExpectedWeight, WeightManifest};
use strassen::{DType, QuantLane, StepYieldGate};
use strassen_components::vae::qwen_image::{
    DecodedImage, QwenImage21Vae, RowStripConfig, postprocess_decoded_nchw_f32,
    preprocess_rgba8_to_nchw_f32,
};
use tensorfs::format::{Body, Dtype as CozyDtype};
use tensorfs::sha256::hex_digest;
use tensorfs::store::Checkpoint;

use crate::SourceImage;
use crate::pdd::{PddOutputHeads, Qwen2AdapterStack};
use crate::{
    PrefixScatterRun, PrefixSegment, QWEN2_SIZE_MULTIPLE, QWEN2_VAE_SCALE_FACTOR,
    QwenImage2Config, QwenImage2Error, QwenImage2Model, Result, build_joint_layout,
    qwen2_model_timestep, qwen2_tensor_lane, timestep_sinusoidal_bf16,
};

const CANCELLED_DURING_H2D_CONTEXT: &str = "weight_h2d_cancelled";
const MAX_CACHED_PREFIX_ENTRIES: usize = 4;
const MODULATE_LINEAR_CUDA_WORKSPACE_LIMIT_BYTES: usize = 32 * 1024 * 1024;
const DEFAULT_FALLBACK_VRAM_BYTES: u64 = 24 * 1024 * 1024 * 1024;

// ============================================================================
// Multi-Slot Adapter Descriptor & Single-Source-of-Truth `Net` Forwards
// ============================================================================

#[derive(Debug, Clone)]
pub(crate) struct NetLoraTarget {
    pub(crate) slot: String,
    pub(crate) a_key: String,
    pub(crate) b_key: String,
    pub(crate) rank: usize,
    pub(crate) effective_scale: f32,
}

#[derive(Debug, Clone, Default)]
pub struct ActiveNetAdapters {
    pub(crate) by_module: BTreeMap<String, Vec<NetLoraTarget>>,
    /// Modules with a DoRA delta: every adapter on them is baked into one weight in this slot.
    pub(crate) baked: BTreeMap<String, String>,
    pub(crate) pdd_slot: Option<String>,
    pub(crate) pdd_steps: usize,
}

/// Per-stream modulation tensors handed into `forward_prefix` / `forward_step`.
#[derive(Debug, Clone, Copy)]
pub struct BlockModValues<'p> {
    pub one_plus_scale1: Value<'p>,
    pub tanh_gate1: Value<'p>,
    pub one_plus_scale2: Value<'p>,
    pub tanh_gate2: Value<'p>,
}

fn linear_with_loras<'p>(
    net: &Net<'p>,
    name: &str,
    x: Value<'p>,
    out_features: usize,
    adapters: &ActiveNetAdapters,
) -> AuthorResult<Value<'p>> {
    let module_path = if net.current_prefix().is_empty() {
        name.to_owned()
    } else {
        format!("{}.{name}", net.current_prefix())
    };
    if let Some(slot) = adapters.baked.get(&module_path) {
        return net.slot(slot)?.linear(&module_path, x, out_features);
    }
    let mut y = net.linear(name, x, out_features)?;
    if let Some(deltas) = adapters.by_module.get(&module_path) {
        for d in deltas {
            let lora = net.slot(&d.slot)?;
            let h = lora.linear(&d.a_key, x, d.rank)?;
            let up = lora.linear(&d.b_key, h, out_features)?;
            y = net.add(y, net.scale(up, d.effective_scale)?)?;
        }
    }
    Ok(y)
}

#[allow(clippy::too_many_arguments)]
fn qwen2_block_qkv_rope<'p>(
    blk: &Net<'p>,
    h: Value<'p>,
    mods: BlockModValues<'p>,
    cos: Value<'p>,
    sin: Value<'p>,
    seq_len: usize,
    cfg: &QwenImage2Config,
    adapters: &ActiveNetAdapters,
) -> AuthorResult<(Value<'p>, Value<'p>, Value<'p>)> {
    let (d, heads, hd, eps) = (
        cfg.hidden_dim() as usize,
        cfg.num_attention_heads as usize,
        cfg.attention_head_dim as usize,
        cfg.eps,
    );
    let attn = blk.sub("attn");
    let n1 = blk.mul(blk.layer_norm("ln1", h, eps, false)?, mods.one_plus_scale1)?;
    let q = blk.reshape(linear_with_loras(&attn, "to_q", n1, d, adapters)?, [1, seq_len, heads, hd])?;
    let k = blk.reshape(linear_with_loras(&attn, "to_k", n1, d, adapters)?, [1, seq_len, heads, hd])?;
    let v = blk.reshape(linear_with_loras(&attn, "to_v", n1, d, adapters)?, [1, seq_len, heads, hd])?;
    let (q, k) = attn.qk_norm_rope_named(q, k, cos, sin, "norm_q", "norm_k", eps, true)?;
    Ok((q, k, v))
}

fn qwen2_block_out_and_mlp<'p>(
    blk: &Net<'p>,
    h: Value<'p>,
    attn_out: Value<'p>,
    mods: BlockModValues<'p>,
    seq_len: usize,
    cfg: &QwenImage2Config,
    adapters: &ActiveNetAdapters,
) -> AuthorResult<Value<'p>> {
    let (d, ff, eps) = (cfg.hidden_dim() as usize, cfg.mlp_hidden_dim() as usize, cfg.eps);
    let attn_flat = blk.reshape(attn_out, [1, seq_len, d])?;
    let proj = linear_with_loras(&blk.sub("attn.to_out"), "0", attn_flat, d, adapters)?;
    let h_mid = blk.add(h, blk.mul(proj, mods.tanh_gate1)?)?;
    let mlp = blk.sub("img_mlp");
    let n2 = blk.mul(blk.layer_norm("ln2", h_mid, eps, false)?, mods.one_plus_scale2)?;
    let gate = linear_with_loras(&mlp, "gate_layer", n2, ff, adapters)?;
    let up = linear_with_loras(&mlp, "proj", n2, ff, adapters)?;
    let act = blk.silu_mul(gate, up)?;
    let mlp_out = linear_with_loras(&mlp, "out", act, d, adapters)?;
    blk.add(h_mid, blk.mul(mlp_out, mods.tanh_gate2)?)
}

/// Timestep MLP + modulation + output-norm projection (`[2, timestep_embed_dim]` -> `[2, 4*D]`, `[2, D]`).
pub fn forward_timestep<'p>(
    net: &Net<'p>,
    t_sin: Value<'p>,
    cfg: &QwenImage2Config,
    adapters: &ActiveNetAdapters,
) -> AuthorResult<Vec<Value<'p>>> {
    let d = cfg.hidden_dim() as usize;
    let te = net.sub("time_text_embed.timestep_embedder");
    let t1 = net.silu(linear_with_loras(&te, "linear_1", t_sin, d, adapters)?)?;
    let t2 = net.silu(linear_with_loras(&te, "linear_2", t1, d, adapters)?)?;
    let mods = linear_with_loras(&net.sub("modulation"), "1", t2, 4 * d, adapters)?;
    let norm_out = linear_with_loras(&net.sub("norm_out"), "linear", t2, d, adapters)?;
    Ok(vec![mods, norm_out])
}

/// Step-invariant prefix-causal dual-stream text+reference forward pass producing per-layer
/// `StateOut(prefix_kv)` (`[k_0, v_0, ..., k_{L-1}, v_{L-1}]`) reused across all denoising steps.
#[allow(clippy::too_many_arguments)]
pub fn forward_prefix<'p>(
    net: &Net<'p>,
    prompt_embeds: Value<'p>,
    ref_latents: Option<Value<'p>>,
    cos_prefix: Value<'p>,
    sin_prefix: Value<'p>,
    mods: BlockModValues<'p>,
    prefix_runs: &[PrefixScatterRun],
    prefix_segments: &[PrefixSegment],
    cfg: &QwenImage2Config,
    adapters: &ActiveNetAdapters,
) -> AuthorResult<Vec<Value<'p>>> {
    let (d, heads, hd, eps) = (
        cfg.hidden_dim() as usize,
        cfg.num_attention_heads as usize,
        cfg.attention_head_dim as usize,
        cfg.eps,
    );

    // Exact zero-center RMSNorm: (x / rms) * (1 + w) = rms_norm(x) + rms_norm_weighted(x, w).
    let txt = net.sub("txt_in");
    let txt_normed = txt.add(
        txt.rms_norm("text_norm_unit", prompt_embeds, eps)?,
        txt.rms_norm_weighted("text_norm", prompt_embeds, eps)?,
    )?;
    let txt_h1 = linear_with_loras(&txt, "in_layer", txt_normed, d, adapters)?;
    let txt_proj = linear_with_loras(&txt, "out_layer", txt.gelu(txt_h1)?, d, adapters)?;
    let ref_proj = match ref_latents {
        Some(xr) => Some(linear_with_loras(net, "img_in", xr, d, adapters)?),
        None => None,
    };

    let prompt_len = net.shape(prompt_embeds)?[1];
    let mut h = if prefix_runs.len() == 1
        && matches!(prefix_runs[0], PrefixScatterRun::Text { src_start: 0, len } if len == prompt_len)
    {
        txt_proj
    } else {
        let mut slices = Vec::with_capacity(prefix_runs.len());
        for &run in prefix_runs {
            match run {
                PrefixScatterRun::Text { src_start, len } => {
                    slices.push(net.slice(txt_proj, 1, src_start, len)?);
                }
                PrefixScatterRun::ReferenceImage { src_start, len } => {
                    let rp = ref_proj.ok_or_else(|| AuthorError::InvalidOp {
                        op: "forward_prefix".to_owned(),
                        detail: "reference scatter run requires ref_latents input".to_owned(),
                    })?;
                    slices.push(net.slice(rp, 1, src_start, len)?);
                }
            }
        }
        net.concat(&slices, 1)?
    };

    let prefix_len = net.shape(h)?[1];
    let mut kv_outputs = Vec::with_capacity(cfg.num_layers * 2);

    for idx in 0..cfg.num_layers {
        let (h_next, k_out, v_out) = net.block(idx, "transformer_blocks", |blk| {
            let (q, k, v) = qwen2_block_qkv_rope(blk, h, mods, cos_prefix, sin_prefix, prefix_len, cfg, adapters)?;
            let k_state = blk.declare_state(format!("prefix_k.{idx}"), StateKind::PrefixReuse, blk.desc(k)?);
            let v_state = blk.declare_state(format!("prefix_v.{idx}"), StateKind::PrefixReuse, blk.desc(v)?);
            let (k_out, _) = blk.state_out("prefix_k", k, k_state)?;
            let (v_out, _) = blk.state_out("prefix_v", v, v_state)?;

            let mut seg_outs = Vec::with_capacity(prefix_segments.len());
            for (seg_i, &seg) in prefix_segments.iter().enumerate() {
                let seg_len = seg.end.saturating_sub(seg.start);
                if seg_len == 0 {
                    continue;
                }
                let mask = if seg.is_text { AttentionMask::Causal } else { AttentionMask::Dense };
                let out_seg = blk.attention_with_state(
                    &format!("prefix_attn_{seg_i}"),
                    blk.slice(q, 1, seg.start, seg_len)?,
                    blk.slice(k_out, 1, 0, seg.end)?,
                    blk.slice(v_out, 1, 0, seg.end)?,
                    AttentionParams { heads, kv_heads: heads, head_dim: hd, mask, scale: None },
                    &[k_state, v_state],
                    &[],
                )?;
                seg_outs.push(out_seg);
            }
            let attn_p = if seg_outs.len() == 1 { seg_outs[0] } else { blk.concat(&seg_outs, 1)? };
            let h_next = qwen2_block_out_and_mlp(blk, h, attn_p, mods, prefix_len, cfg, adapters)?;
            Ok((h_next, k_out, v_out))
        })?;
        h = h_next;
        kv_outputs.push(k_out);
        kv_outputs.push(v_out);
    }
    Ok(kv_outputs)
}

/// Per-step target denoising pass consuming `StateIn(prefix_kv)` for every layer `0..num_layers`.
#[allow(clippy::too_many_arguments)]
pub fn forward_step<'p>(
    net: &Net<'p>,
    latents: Value<'p>,
    cos_target: Value<'p>,
    sin_target: Value<'p>,
    zero_shift: Value<'p>,
    mods: BlockModValues<'p>,
    norm_out_scale: Value<'p>,
    one_plus_norm_out_scale: Value<'p>,
    k_prefixes: &[Value<'p>],
    v_prefixes: &[Value<'p>],
    cfg: &QwenImage2Config,
    pdd_step: Option<usize>,
    adapters: &ActiveNetAdapters,
) -> AuthorResult<Value<'p>> {
    let (d, heads, hd, out_c, eps) = (
        cfg.hidden_dim() as usize,
        cfg.num_attention_heads as usize,
        cfg.attention_head_dim as usize,
        cfg.packed_out_channels() as usize,
        cfg.eps,
    );
    let mut h = linear_with_loras(net, "img_in", latents, d, adapters)?;
    let target_len = net.shape(h)?[1];

    for idx in 0..cfg.num_layers {
        let (k_prefix, v_prefix) = (k_prefixes[idx], v_prefixes[idx]);
        h = net.block(idx, "transformer_blocks", |blk| {
            let k_state = blk.declare_state(format!("prefix_k.{idx}"), StateKind::PrefixReuse, blk.desc(k_prefix)?);
            let v_state = blk.declare_state(format!("prefix_v.{idx}"), StateKind::PrefixReuse, blk.desc(v_prefix)?);
            let _ = (blk.state_in(k_state)?, blk.state_in(v_state)?);
            let (q, k, v) = qwen2_block_qkv_rope(blk, h, mods, cos_target, sin_target, target_len, cfg, adapters)?;
            let attn = blk.attention_with_state(
                "attn",
                q,
                blk.concat(&[k_prefix, k], 1)?,
                blk.concat(&[v_prefix, v], 1)?,
                AttentionParams { heads, kv_heads: heads, head_dim: hd, mask: AttentionMask::Dense, scale: None },
                &[k_state, v_state],
                &[],
            )?;
            qwen2_block_out_and_mlp(blk, h, attn, mods, target_len, cfg, adapters)
        })?;
    }

    let h_bytes = target_len.saturating_mul(d).saturating_mul(net.dtype(h)?.byte_size());
    let use_fused_modulate = h_bytes <= MODULATE_LINEAR_CUDA_WORKSPACE_LIMIT_BYTES;
    match (pdd_step, adapters.pdd_slot.as_deref()) {
        (Some(step), Some(pdd_slot)) => {
            let pdd_net = net.slot(pdd_slot)?;
            let head_name = format!("pdd_head.{step}");
            if use_fused_modulate {
                pdd_net.modulate_linear(h, zero_shift, norm_out_scale, &head_name, out_c, eps)
            } else {
                let normed = net.mul(net.layer_norm("norm_out_ln", h, eps, false)?, one_plus_norm_out_scale)?;
                pdd_net.linear(&head_name, normed, out_c)
            }
        }
        _ => {
            if use_fused_modulate {
                net.modulate_linear(h, zero_shift, norm_out_scale, "proj_out", out_c, eps)
            } else {
                let normed = net.mul(net.layer_norm("norm_out_ln", h, eps, false)?, one_plus_norm_out_scale)?;
                net.linear("proj_out", normed, out_c)
            }
        }
    }
}

// ============================================================================
// Graph Recording & Single-Source-of-Truth Manifest Derivation
// ============================================================================

fn record_timestep_graph(
    cfg: &QwenImage2Config,
    dtype: DType,
    adapters: &ActiveNetAdapters,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [("t_sin", TensorDesc::contiguous(vec![2, cfg.timestep_embed_dim as usize], dtype))];
    Net::record_multi(&descs, resolver, |net, ins| forward_timestep(net, ins[0], cfg, adapters))
}

#[allow(clippy::too_many_arguments)]
fn record_prefix_graph(
    cfg: &QwenImage2Config,
    prompt_len: usize,
    prefix_len: usize,
    ref_tokens: usize,
    prefix_runs: &[PrefixScatterRun],
    prefix_segments: &[PrefixSegment],
    dtype: DType,
    adapters: &ActiveNetAdapters,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let (d, hd, in_c, ctx_c) = (
        cfg.hidden_dim() as usize,
        cfg.attention_head_dim as usize,
        cfg.packed_in_channels() as usize,
        cfg.context_in_dim as usize,
    );
    let mut descs = vec![
        ("prompt_embeds", TensorDesc::contiguous(vec![1, prompt_len, ctx_c], dtype)),
        ("cos_prefix", TensorDesc::contiguous(vec![prefix_len, hd / 2], DType::F32)),
        ("sin_prefix", TensorDesc::contiguous(vec![prefix_len, hd / 2], DType::F32)),
        ("one_plus_scale1_p", TensorDesc::contiguous(vec![1, prefix_len, d], dtype)),
        ("tanh_gate1_p", TensorDesc::contiguous(vec![1, prefix_len, d], dtype)),
        ("one_plus_scale2_p", TensorDesc::contiguous(vec![1, prefix_len, d], dtype)),
        ("tanh_gate2_p", TensorDesc::contiguous(vec![1, prefix_len, d], dtype)),
    ];
    if ref_tokens > 0 {
        descs.push(("ref_latents", TensorDesc::contiguous(vec![1, ref_tokens, in_c], dtype)));
    }
    Net::record_multi(&descs, resolver, |net, ins| {
        let mods = BlockModValues {
            one_plus_scale1: ins[3],
            tanh_gate1: ins[4],
            one_plus_scale2: ins[5],
            tanh_gate2: ins[6],
        };
        forward_prefix(
            net,
            ins[0],
            (ref_tokens > 0).then(|| ins[7]),
            ins[1],
            ins[2],
            mods,
            prefix_runs,
            prefix_segments,
            cfg,
            adapters,
        )
    })
}

fn record_step_graph(
    cfg: &QwenImage2Config,
    prefix_len: usize,
    target_len: usize,
    dtype: DType,
    pdd_step: Option<usize>,
    adapters: &ActiveNetAdapters,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let (d, heads, hd, in_c) = (
        cfg.hidden_dim() as usize,
        cfg.num_attention_heads as usize,
        cfg.attention_head_dim as usize,
        cfg.packed_in_channels() as usize,
    );
    let mut names: Vec<String> = vec![
        "latents".into(),
        "cos_target".into(),
        "sin_target".into(),
        "zero_shift".into(),
        "one_plus_scale1_t".into(),
        "tanh_gate1_t".into(),
        "one_plus_scale2_t".into(),
        "tanh_gate2_t".into(),
        "norm_out_scale".into(),
        "one_plus_norm_out_scale".into(),
    ];
    let mut descs_owned: Vec<TensorDesc> = vec![
        TensorDesc::contiguous(vec![1, target_len, in_c], dtype),
        TensorDesc::contiguous(vec![target_len, hd / 2], DType::F32),
        TensorDesc::contiguous(vec![target_len, hd / 2], DType::F32),
        TensorDesc::contiguous(vec![1, d], dtype),
        TensorDesc::contiguous(vec![1, target_len, d], dtype),
        TensorDesc::contiguous(vec![1, target_len, d], dtype),
        TensorDesc::contiguous(vec![1, target_len, d], dtype),
        TensorDesc::contiguous(vec![1, target_len, d], dtype),
        TensorDesc::contiguous(vec![1, d], dtype),
        TensorDesc::contiguous(vec![1, target_len, d], dtype),
    ];
    for idx in 0..cfg.num_layers {
        names.push(format!("prefix_k_{idx}"));
        descs_owned.push(TensorDesc::contiguous(vec![1, prefix_len, heads, hd], dtype));
        names.push(format!("prefix_v_{idx}"));
        descs_owned.push(TensorDesc::contiguous(vec![1, prefix_len, heads, hd], dtype));
    }
    let descs: Vec<(&str, TensorDesc)> = names.iter().map(String::as_str).zip(descs_owned).collect();

    Net::record(&descs, resolver, |net, ins| {
        let mods = BlockModValues {
            one_plus_scale1: ins[4],
            tanh_gate1: ins[5],
            one_plus_scale2: ins[6],
            tanh_gate2: ins[7],
        };
        let k_prefixes: Vec<Value<'_>> = (0..cfg.num_layers).map(|i| ins[10 + 2 * i]).collect();
        let v_prefixes: Vec<Value<'_>> = (0..cfg.num_layers).map(|i| ins[10 + 2 * i + 1]).collect();
        forward_step(
            net,
            ins[0],
            ins[1],
            ins[2],
            ins[3],
            mods,
            ins[8],
            ins[9],
            &k_prefixes,
            &v_prefixes,
            cfg,
            pdd_step,
            adapters,
        )
    })
}

/// Derive the exact 297-tensor [`WeightManifest`] directly from recording our single
/// `strassen::author::Net` forwards (`forward_timestep` + `forward_prefix` + `forward_step`).
pub(crate) fn derive_manifest(cfg: &QwenImage2Config) -> AuthorResult<WeightManifest> {
    struct ProbeResolver;
    impl WeightResolver for ProbeResolver {
        fn resolve(&self, _slot: &str, _key: &str) -> AuthorResult<WeightMeta> {
            Ok(WeightMeta::new(0, WeightEncoding::Bf16))
        }
    }
    let (empty, probe) = (ActiveNetAdapters::default(), ProbeResolver);
    let graphs = [
        record_timestep_graph(cfg, DType::Bf16, &empty, &probe)?,
        record_prefix_graph(
            cfg,
            2,
            2,
            0,
            &[PrefixScatterRun::Text { src_start: 0, len: 2 }],
            &[PrefixSegment { start: 0, end: 2, is_text: true }],
            DType::Bf16,
            &empty,
            &probe,
        )?,
        record_step_graph(cfg, 2, 2, DType::Bf16, None, &empty, &probe)?,
    ];

    let mut seen: BTreeMap<String, (Vec<usize>, String)> = BTreeMap::new();
    for graph in &graphs {
        let block_names: BTreeMap<_, String> = graph
            .blocks
            .iter()
            .map(|b| (b.id, b.name.strip_prefix("model:").unwrap_or(&b.name).to_owned()))
            .collect();
        for node in &graph.nodes {
            let group = node
                .block
                .and_then(|bid| block_names.get(&bid).cloned())
                .unwrap_or_else(|| "pinned_shared".to_owned());
            match &node.op {
                OpKind::Linear { in_features, out_features, weight, .. }
                | OpKind::ModulateLinear { in_features, out_features, weight, .. } => {
                    seen.entry(weight.key.clone())
                        .or_insert_with(|| (vec![*out_features, *in_features], group));
                }
                OpKind::RmsNorm { weight: Some(w), .. } => {
                    let dim = graph.value_desc(node.inputs[0]).and_then(|d| d.shape.last().copied()).unwrap_or(0);
                    seen.entry(w.key.clone()).or_insert_with(|| (vec![dim], group));
                }
                OpKind::QkNormRope { head_dim, q_weight, k_weight, .. } => {
                    seen.entry(q_weight.key.clone()).or_insert_with(|| (vec![*head_dim], group.clone()));
                    seen.entry(k_weight.key.clone()).or_insert_with(|| (vec![*head_dim], group));
                }
                _ => {}
            }
        }
    }

    let mut group_order = Vec::with_capacity(1 + cfg.num_layers);
    group_order.push(("pinned_shared".to_owned(), BlockGroupKind::PinnedShared));
    for i in 0..cfg.num_layers {
        group_order.push((format!("transformer_blocks.{i}"), BlockGroupKind::StreamedBlock));
    }

    let mut weights = Vec::with_capacity(seen.len());
    let mut groups = Vec::with_capacity(group_order.len());
    for (group_name, kind) in group_order {
        let (mut g_keys, mut logical_sum, mut aligned_sum) = (Vec::new(), 0u64, 0u64);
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
                quantizable: qwen2_tensor_lane(QuantLane::Int8ConvRot, key) != QuantLane::Bf16,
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
            stage_only: false,
        });
    }
    Ok(WeightManifest { weights, groups })
}

// ============================================================================
// Shared Checkpoint + Synthetic + Adapter `WeightResolver` / `WeightByteSource`
// ============================================================================

/// Shared read-only weight metadata (`WeightResolver`) and byte provider (`WeightByteSource`)
/// backing `CudaExecBackend` for both live TensorFS checkpoints and deterministic synthetic models.
pub struct Qwen2WeightStore {
    checkpoint: Option<Arc<Checkpoint>>,
    checkpoint_key_map: BTreeMap<String, String>,
    resolver: RwLock<MemoryWeightResolver>,
    bytes: RwLock<BTreeMap<(String, String), Vec<u8>>>,
    dora: RwLock<Option<DoraBake>>,
    cancel_token: RwLock<Arc<AtomicBool>>,
    h2d_load_calls: AtomicU64,
    #[cfg(test)]
    cancel_on_block_h2d: RwLock<Option<usize>>,
}

impl Qwen2WeightStore {
    pub fn from_checkpoint(ck: Arc<Checkpoint>) -> Result<(QwenImage2Config, QuantLane, Self)> {
        let comp = ck.component("transformer").map_err(|e| {
            QwenImage2Error::Config(format!("checkpoint missing `transformer` component: {e}"))
        })?;
        let cfg = QwenImage2Config::from_component(comp)?;
        let mut resolver = MemoryWeightResolver::new().with_strict_slots(true);
        let mut key_map = BTreeMap::new();
        let mut dominant_lane = QuantLane::Bf16;

        for t in &comp.tensors {
            let canon = strassen::weights::canonical_component_tensor_key(comp, &t.key).into_owned();
            let (bytes, encoding, lane) = match &t.body {
                Body::Data(loc) => match t.dtype {
                    CozyDtype::F32 => (loc.length, WeightEncoding::F32, QuantLane::Bf16),
                    CozyDtype::F16 => (loc.length, WeightEncoding::F16, QuantLane::Fp16),
                    CozyDtype::BF16 => (loc.length, WeightEncoding::Bf16, QuantLane::Bf16),
                    _ => continue,
                },
                Body::Encoded { encoding, parts } => {
                    let len = parts.iter().fold(0u64, |a, p| a.saturating_add(p.length));
                    let s = encoding.scheme.to_ascii_lowercase();
                    if s.contains("nvfp4") || s.contains("fp4") {
                        (len, WeightEncoding::NvFp4, QuantLane::Nvfp4)
                    } else if s.contains("fp8") {
                        (len, WeightEncoding::Fp8, QuantLane::Fp8Rowwise)
                    } else if s.contains("int8") || s.contains("w4a8") {
                        (len, WeightEncoding::Int8, QuantLane::Int8ConvRot)
                    } else {
                        (len, WeightEncoding::Bf16, QuantLane::Bf16)
                    }
                }
            };
            if lane != QuantLane::Bf16 && canon.starts_with("transformer_blocks.") {
                dominant_lane = lane;
            }
            let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            if resolver
                .insert_shaped(WeightSlot::DEFAULT, &canon, shape, encoding)
                .is_err()
            {
                resolver.insert(WeightSlot::DEFAULT, &canon, bytes, encoding);
            }
            key_map.insert(canon, t.key.clone());
        }

        Ok((
            cfg,
            dominant_lane,
            Self {
                checkpoint: Some(ck),
                checkpoint_key_map: key_map,
                resolver: RwLock::new(resolver),
                bytes: RwLock::new(BTreeMap::new()),
                dora: RwLock::new(None),
                cancel_token: RwLock::new(Arc::new(AtomicBool::new(false))),
                h2d_load_calls: AtomicU64::new(0),
                #[cfg(test)]
                cancel_on_block_h2d: RwLock::new(None),
            },
        ))
    }

    pub fn synthetic(cfg: &QwenImage2Config, seed: u64) -> Result<Self> {
        let manifest = QwenImage2Model::new(cfg.clone()).manifest();
        let mut resolver = MemoryWeightResolver::new().with_strict_slots(true);
        let mut bytes = BTreeMap::new();
        let mut state = seed ^ 0xA076_1D64_78BD_642F;
        let mut next_u64 = || -> u64 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };

        for w in &manifest.weights {
            let shape = w.shape.as_slice().to_vec();
            let numel: usize = shape.iter().product();
            let raw = if w.key.ends_with(".norm_q.weight") || w.key.ends_with(".norm_k.weight") {
                encode_f32_slice(&vec![1.0_f32; numel], DType::Bf16)
                    .map_err(|e| QwenImage2Error::Config(e.to_string()))?
            } else {
                let scale = 1.5 / (shape.last().copied().unwrap_or(1).max(1) as f32).sqrt();
                let mut buf = Vec::with_capacity(numel * 2);
                for _ in 0..numel {
                    let u = ((next_u64() >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                    buf.extend_from_slice(&f32_to_bf16_bits(u * scale).to_le_bytes());
                }
                buf
            };
            resolver
                .insert_bf16(WeightSlot::DEFAULT, &w.key, shape)
                .map_err(|e| QwenImage2Error::Config(e.to_string()))?;
            bytes.insert((WeightSlot::DEFAULT.to_owned(), w.key.clone()), raw);
        }

        Ok(Self {
            checkpoint: None,
            checkpoint_key_map: BTreeMap::new(),
            resolver: RwLock::new(resolver),
            bytes: RwLock::new(bytes),
            dora: RwLock::new(None),
            cancel_token: RwLock::new(Arc::new(AtomicBool::new(false))),
            h2d_load_calls: AtomicU64::new(0),
            #[cfg(test)]
            cancel_on_block_h2d: RwLock::new(None),
        })
    }

    pub(crate) fn install_adapters(
        &self,
        stack: &Qwen2AdapterStack,
        generation: u64,
    ) -> Result<ActiveNetAdapters> {
        let dora_modules: BTreeSet<&str> = stack
            .ordered_adapters()
            .into_iter()
            .filter(|a| a.strength != 0.0)
            .flat_map(|a| a.target_modules().filter(move |t| a.get(t).is_some_and(|l| l.dora_magnitude.is_some())))
            .collect();
        let mut dora_shapes = Vec::with_capacity(dora_modules.len());
        for &module in &dora_modules {
            let key = format!("{module}.weight");
            let (shape, _) = dense_base_weight(self, &key).map_err(QwenImage2Error::Pdd)?;
            dora_shapes.push((module, key, shape));
        }
        let mut bytes_guard = self.bytes.write().expect("weight bytes lock");
        bytes_guard.retain(|(slot, _), _| slot == WeightSlot::DEFAULT);
        let mut res_guard = self.resolver.write().expect("weight resolver lock");
        let mut active = ActiveNetAdapters::default();

        let dora_slot = format!("dora_{generation}");
        for (module, key, shape) in dora_shapes {
            res_guard
                .insert_bf16(&dora_slot, &key, shape)
                .map_err(|e| QwenImage2Error::Pdd(e.to_string()))?;
            active.baked.insert(module.to_owned(), dora_slot.clone());
        }

        for (adapter_idx, adapter) in stack.ordered_adapters().into_iter().enumerate() {
            if adapter.strength == 0.0 {
                continue;
            }
            let slot = format!("lora_{generation}_{adapter_idx}");
            for target in adapter.target_modules() {
                if dora_modules.contains(target) {
                    continue;
                }
                let Some(layer) = adapter.get(target) else { continue };
                let eff_scale = adapter.strength * layer.alpha / (layer.rank.max(1) as f32);
                let (a_name, b_name) = (format!("{target}.lora_A"), format!("{target}.lora_B"));
                let (a_w, b_w) = (format!("{a_name}.weight"), format!("{b_name}.weight"));
                let a_bytes = encode_f32_slice(&layer.down, DType::Bf16)
                    .map_err(|e| QwenImage2Error::Pdd(e.to_string()))?;
                let b_bytes = encode_f32_slice(&layer.up, DType::Bf16)
                    .map_err(|e| QwenImage2Error::Pdd(e.to_string()))?;
                res_guard
                    .insert_bf16(&slot, &a_w, vec![layer.rank, layer.in_features])
                    .map_err(|e| QwenImage2Error::Pdd(e.to_string()))?;
                res_guard
                    .insert_bf16(&slot, &b_w, vec![layer.out_features, layer.rank])
                    .map_err(|e| QwenImage2Error::Pdd(e.to_string()))?;
                bytes_guard.insert((slot.clone(), a_w), a_bytes);
                bytes_guard.insert((slot.clone(), b_w), b_bytes);
                active.by_module.entry(target.to_owned()).or_default().push(NetLoraTarget {
                    slot: slot.clone(),
                    a_key: a_name,
                    b_key: b_name,
                    rank: layer.rank,
                    effective_scale: eff_scale,
                });
            }
        }

        if let Some(heads) = stack.pdd_heads() {
            let pdd_slot = format!("pdd_{generation}");
            for step in 0..heads.steps {
                let key = format!("pdd_head.{step}.weight");
                res_guard
                    .insert_bf16(&pdd_slot, &key, vec![heads.out_channels, heads.hidden_dim])
                    .map_err(|e| QwenImage2Error::Pdd(e.to_string()))?;
                bytes_guard.insert((pdd_slot.clone(), key), heads.head_bf16_bytes(step)?);
            }
            active.pdd_slot = Some(pdd_slot);
            active.pdd_steps = heads.steps;
        }
        *self.dora.write().expect("dora lock") = (!dora_modules.is_empty())
            .then(|| DoraBake { slot: dora_slot, loras: stack.compose_lora_set() });
        Ok(active)
    }

    /// Bake every adapter on `key`'s module into its base weight (f64 accumulation, DoRA row
    /// magnitudes applied in stack order) when `slot` is the active DoRA slot.
    fn dora_baked_bytes(&self, slot: &str, key: &str) -> std::result::Result<Option<Vec<u8>>, ExecError> {
        let loras = match self.dora.read().expect("dora lock").as_ref() {
            Some(bake) if bake.slot == slot => Arc::clone(&bake.loras),
            _ => return Ok(None),
        };
        let fail = |detail: String| ExecError::Backend { context: format!("DoRA bake {slot}:{key}"), detail };
        let module = key.strip_suffix(".weight").ok_or_else(|| fail("not a `.weight` key".into()))?;
        let (shape, dtype) = dense_base_weight(self, key).map_err(fail)?;
        let raw = match self.bytes.read().expect("bytes lock").get(&(WeightSlot::DEFAULT.to_owned(), key.to_owned())) {
            Some(raw) => raw.clone(),
            None => {
                let ck = self.checkpoint.as_ref().ok_or_else(|| fail("no base weight bytes".into()))?;
                let actual = self.checkpoint_key_map.get(key).map(String::as_str).unwrap_or(key);
                // A dense tensor's stored bytes: `dense_base_weight` refused every encoded lane.
                ck.read("transformer", actual).map_err(|e| fail(e.to_string()))?
            }
        };
        let base = decode_f32_slice(&raw, dtype).map_err(|e| fail(e.to_string()))?;
        let baked = loras.bake_f32_weight(module, &base, shape[0], shape[1]).map_err(|e| fail(e.to_string()))?;
        encode_f32_slice(&baked, DType::Bf16).map(Some).map_err(|e| fail(e.to_string()))
    }

    pub(crate) fn install_pdd_heads_slot(
        &self,
        heads: &PddOutputHeads,
        slot: &str,
    ) -> Result<()> {
        let mut bytes_guard = self.bytes.write().expect("weight bytes lock");
        let mut res_guard = self.resolver.write().expect("weight resolver lock");
        for step in 0..heads.steps {
            let key = format!("pdd_head.{step}.weight");
            res_guard
                .insert_bf16(slot, &key, vec![heads.out_channels, heads.hidden_dim])
                .map_err(|e| QwenImage2Error::Pdd(e.to_string()))?;
            bytes_guard.insert((slot.to_owned(), key), heads.head_bf16_bytes(step)?);
        }
        Ok(())
    }

    pub fn set_cancel_token(&self, token: Arc<AtomicBool>) {
        *self.cancel_token.write().expect("cancel token lock") = token;
    }

    pub fn h2d_load_calls(&self) -> u64 {
        self.h2d_load_calls.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn arm_cancel_on_block_h2d(&self, block_idx: Option<usize>) {
        *self.cancel_on_block_h2d.write().expect("cancel hook lock") = block_idx;
    }
}

/// Adapter stack baked into the weights of the modules a DoRA adapter targets. DoRA rescales
/// each output row of `W + sBA` to a learned magnitude, which a low-rank side branch cannot
/// express, so these modules are served whole from `slot`, as the v1 `LoraSet` bake did.
struct DoraBake {
    slot: String,
    loras: Arc<LoraSet>,
}

/// Shape and dtype of the dense base weight a DoRA bake reads. DoRA's magnitude normalises rows
/// of `W + sBA`, which needs `W`'s values: a quantized (int8, fp8, nvfp4) weight is refused rather
/// than decoded, and its plain LoRAs keep running as runtime low-rank branches.
fn dense_base_weight(store: &Qwen2WeightStore, key: &str) -> std::result::Result<(Vec<usize>, DType), String> {
    let meta = store.resolve(WeightSlot::DEFAULT, key).map_err(|e| format!("DoRA base weight {key:?}: {e}"))?;
    let dtype = match meta.encoding {
        WeightEncoding::Bf16 => DType::Bf16,
        WeightEncoding::F16 => DType::Fp16,
        WeightEncoding::F32 => DType::F32,
        other => {
            return Err(format!(
                "a DoRA adapter on quantized weight '{key}' ({other}) is not supported yet; use the bf16 lane"
            ));
        }
    };
    match meta.shape {
        Some(shape) if shape.len() == 2 => Ok((shape, dtype)),
        other => Err(format!("DoRA base weight {key:?} is not 2D: {other:?}")),
    }
}

impl WeightResolver for Qwen2WeightStore {
    fn resolve(&self, slot: &str, key: &str) -> AuthorResult<WeightMeta> {
        self.resolver.read().expect("resolver lock").resolve(slot, key)
    }
    fn contains(&self, slot: &str, key: &str) -> bool {
        self.resolver.read().expect("resolver lock").contains(slot, key)
    }
    fn has_slot(&self, slot: &str) -> bool {
        self.resolver.read().expect("resolver lock").has_slot(slot)
    }
}

impl WeightByteSource for Qwen2WeightStore {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        self.h2d_load_calls.fetch_add(1, Ordering::Relaxed);
        #[cfg(test)]
        if let Some(blk_idx) = *self.cancel_on_block_h2d.read().expect("cancel hook lock")
            && key.starts_with(&format!("transformer_blocks.{blk_idx}."))
        {
            self.cancel_token.read().expect("cancel lock").store(true, Ordering::Release);
        }
        if self.cancel_token.read().expect("cancel lock").load(Ordering::Acquire) {
            return Err(ExecError::Backend {
                context: CANCELLED_DURING_H2D_CONTEXT.to_owned(),
                detail: format!("request cancelled during H2D copy of {slot}:{key}"),
            });
        }
        if let Some(raw) = self.bytes.read().expect("bytes lock").get(&(slot.to_owned(), key.to_owned())) {
            return Ok(raw.clone());
        }
        if let Some(baked) = self.dora_baked_bytes(slot, key)? {
            return Ok(baked);
        }
        if slot == WeightSlot::DEFAULT
            && let Some(ref ck) = self.checkpoint
        {
            let actual = self.checkpoint_key_map.get(key).map(String::as_str).unwrap_or(key);
            return ck.read("transformer", actual).map_err(|e| ExecError::Backend {
                context: format!("checkpoint read {slot}:{key}"),
                detail: e.to_string(),
            });
        }
        Err(ExecError::MissingWeight { slot: slot.to_owned(), key: key.to_owned() })
    }
}

// ============================================================================
// Content-Addressed Prefix KV Cache Key (Prompt + Ordered References + Adapters)
// ============================================================================

/// Content-addressed key authorizing reuse of step-invariant prefix K/V state across steps and
/// warm requests (`design/strassen-model-cutover.md` & `PLANNER-RESPONSE.md` §2 `1Q`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrefixCacheKey {
    pub prompt_digest: String,
    pub reference_digests: Vec<(String, u32, u32)>,
    pub layout_digest: String,
    pub model_version: String,
    pub adapter_version: String,
    pub numerical_policy: String,
}

impl PrefixCacheKey {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        prompt_embeds_bytes: &[u8],
        prompt_tokens: usize,
        reference_latents_bytes: Option<&[u8]>,
        reference_grids: &[(u32, u32)],
        in_channels: usize,
        elem_bytes: usize,
        layout_runs: &[PrefixScatterRun],
        layout_segments: &[PrefixSegment],
        prefix_rope_cos: &[f32],
        prefix_rope_sin: &[f32],
        model_version: &str,
        adapter_version: &str,
        numerical_policy: &str,
    ) -> Self {
        let mut p_buf = Vec::with_capacity(8 + prompt_embeds_bytes.len());
        p_buf.extend_from_slice(&(prompt_tokens as u64).to_le_bytes());
        p_buf.extend_from_slice(prompt_embeds_bytes);

        let mut reference_digests = Vec::with_capacity(reference_grids.len());
        if let Some(raw_refs) = reference_latents_bytes {
            let mut offset = 0usize;
            for &(rh, rw) in reference_grids {
                let end = offset
                    .saturating_add((rh as usize) * (rw as usize) * in_channels * elem_bytes)
                    .min(raw_refs.len());
                reference_digests.push((hex_digest(&raw_refs[offset..end]), rh, rw));
                offset = end;
            }
        }

        let mut l_buf = Vec::new();
        for run in layout_runs {
            let (tag, s, len) = match *run {
                PrefixScatterRun::Text { src_start, len } => (0u8, src_start, len),
                PrefixScatterRun::ReferenceImage { src_start, len } => (1u8, src_start, len),
            };
            l_buf.push(tag);
            l_buf.extend_from_slice(&(s as u64).to_le_bytes());
            l_buf.extend_from_slice(&(len as u64).to_le_bytes());
        }
        for seg in layout_segments {
            l_buf.push(u8::from(seg.is_text));
            l_buf.extend_from_slice(&(seg.start as u64).to_le_bytes());
            l_buf.extend_from_slice(&(seg.end as u64).to_le_bytes());
        }
        for &v in prefix_rope_cos.iter().chain(prefix_rope_sin.iter()) {
            l_buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }

        Self {
            prompt_digest: hex_digest(&p_buf),
            reference_digests,
            layout_digest: hex_digest(&l_buf),
            model_version: model_version.to_owned(),
            adapter_version: adapter_version.to_owned(),
            numerical_policy: numerical_policy.to_owned(),
        }
    }

    #[cfg(test)]
    pub(crate) fn without_reference_digests(&self) -> Self {
        let mut bad = self.clone();
        bad.reference_digests.clear();
        bad
    }
}

#[derive(Debug, Clone)]
struct CachedPrefixKv {
    k_layers: Vec<Vec<u8>>,
    v_layers: Vec<Vec<u8>>,
}

// ============================================================================
// Pipeline Options, Hooks, Execution Receipt & Warm `QwenImage2Pipeline`
// ============================================================================

#[derive(Debug, Clone, Default)]
pub struct Qwen2DenoiseOptions<'a> {
    pub reference_latents_bf16: Option<&'a [u8]>,
    pub reference_grids: &'a [(u32, u32)],
    pub image_pad_mask: Option<&'a [bool]>,
    pub encoder_hidden_states_mask: Option<&'a [bool]>,
    pub pdd_heads: Option<&'a PddOutputHeads>,
    pub bypass_prefix_cache: bool,
    pub hw_budget_override: Option<HardwareBudget>,
}

pub type EncodedReferences = (Vec<(u32, u32)>, Vec<u8>);

#[derive(Default)]
pub struct Qwen2DenoiseHooks<'a> {
    pub yield_gate: Option<&'a Arc<StepYieldGate>>,
    pub cancel_flag: Option<&'a AtomicBool>,
    pub on_step0_velocity: Option<&'a mut dyn FnMut(Vec<f32>, usize, usize)>,
    pub on_final_latents: Option<&'a mut dyn FnMut(Vec<f32>, usize, usize)>,
}

#[derive(Debug, Clone)]
pub struct Qwen2DenoiseReceipt {
    pub steps_completed: usize,
    pub prefix_computations: u64,
    pub prefix_cache_hit: bool,
    pub prefix_key: PrefixCacheKey,
    pub plan_cache_hits: u64,
    pub residency_modes: Vec<ResidencyMode>,
    pub step_downs_total: usize,
    pub total_allocations_during_run: u64,
    pub peak_verified_arena_bytes: u64,
    pub planned_peak_vram_bytes: u64,
    pub per_step_ms: Vec<f64>,
    pub per_step_latents_f32: Vec<Vec<f32>>,
}

/// End-to-end Qwen-Image 2.1 pipeline built cleanly on `strassen::author::Net` +
/// `strassen::exec::CudaExecBackend` (`LiveExecBackend`) + `OomStepDownRunner`.
pub struct QwenImage2Pipeline {
    engine: Arc<Engine>,
    config: QwenImage2Config,
    model_version: String,
    store: Arc<Qwen2WeightStore>,
    backend: CudaExecBackend,
    timestep_backend: CudaExecBackend,
    plan_cache: BTreeMap<(GraphFingerprint, u64), PlanLadder>,
    prefix_cache: Vec<(PrefixCacheKey, CachedPrefixKv)>,
    vae: Option<Arc<QwenImage21Vae>>,
    adapters: Qwen2AdapterStack,
    net_adapters: ActiveNetAdapters,
    adapter_generation: u64,
    hw_budget: HardwareBudget,
    scratch_bytes: usize,
}

impl QwenImage2Pipeline {
    pub fn from_weight_store(
        engine: Arc<Engine>,
        config: QwenImage2Config,
        model_version: impl Into<String>,
        store: Arc<Qwen2WeightStore>,
        use_graphs: bool,
        hw_budget: HardwareBudget,
    ) -> Self {
        let weight_src: Arc<dyn WeightByteSource> = store.clone();
        let mut backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig { enable_cuda_graphs: use_graphs, oom_limit_bytes: None },
        );
        backend.bind_weight_source(Arc::clone(&weight_src));
        let mut timestep_backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig { enable_cuda_graphs: false, oom_limit_bytes: None },
        );
        timestep_backend.bind_weight_source(weight_src);

        Self {
            engine,
            config,
            model_version: model_version.into(),
            store,
            backend,
            timestep_backend,
            plan_cache: BTreeMap::new(),
            prefix_cache: Vec::new(),
            vae: None,
            adapters: Qwen2AdapterStack::empty(),
            net_adapters: ActiveNetAdapters::default(),
            adapter_generation: 0,
            hw_budget,
            scratch_bytes: 64 * 1024 * 1024,
        }
    }

    pub fn from_checkpoint(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
        use_graphs: bool,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        let sha = checkpoint.id().sha256.clone();
        let (cfg, _lane, store) = Qwen2WeightStore::from_checkpoint(checkpoint)?;
        Ok(Self::from_weight_store(engine, cfg, sha, Arc::new(store), use_graphs, hw_budget))
    }

    pub fn synthetic(
        engine: Arc<Engine>,
        config: QwenImage2Config,
        _lane: QuantLane,
        seed: u64,
        use_graphs: bool,
    ) -> Result<Self> {
        let store = Arc::new(Qwen2WeightStore::synthetic(&config, seed)?);
        let hw_budget = default_hw_budget(&engine, None, None);
        Ok(Self::from_weight_store(
            engine,
            config,
            format!("synthetic:{seed}"),
            store,
            use_graphs,
            hw_budget,
        ))
    }

    #[inline] pub fn config(&self) -> &QwenImage2Config { &self.config }
    #[inline] pub fn vae(&self) -> Option<&Arc<QwenImage21Vae>> { self.vae.as_ref() }
    #[inline] pub fn adapters(&self) -> &Qwen2AdapterStack { &self.adapters }
    #[inline] pub fn backend(&self) -> &CudaExecBackend { &self.backend }
    #[inline] pub fn backend_mut(&mut self) -> &mut CudaExecBackend { &mut self.backend }
    #[inline] pub fn backend_stats(&self) -> &LiveBackendStats { self.backend.stats() }
    #[inline] pub fn weight_store(&self) -> &Arc<Qwen2WeightStore> { &self.store }

    pub fn with_hw_budget(mut self, hw_budget: HardwareBudget) -> Self {
        self.hw_budget = hw_budget;
        self
    }
    pub fn set_hw_budget(&mut self, hw_budget: HardwareBudget) {
        self.hw_budget = hw_budget;
    }
    pub fn with_scratch_bytes(mut self, bytes: usize) -> Self {
        self.scratch_bytes = bytes;
        self
    }
    pub fn with_vae(mut self, vae: Arc<QwenImage21Vae>) -> Self {
        self.vae = Some(vae);
        self
    }
    pub fn with_adapters(mut self, adapters: Qwen2AdapterStack) -> Result<Self> {
        self.set_adapters(adapters)?;
        Ok(self)
    }
    pub fn set_adapters(&mut self, adapters: Qwen2AdapterStack) -> Result<()> {
        self.adapter_generation = self.adapter_generation.wrapping_add(1);
        self.net_adapters = self.store.install_adapters(&adapters, self.adapter_generation)?;
        self.adapters = adapters;
        Ok(())
    }
    pub fn take_adapter_stack(&mut self) -> Qwen2AdapterStack {
        std::mem::take(&mut self.adapters)
    }
    pub fn drain_ephemeral(&mut self) {
        self.backend.drain_and_release_ephemeral();
        self.timestep_backend.drain_and_release_ephemeral();
    }

    pub fn encode_reference_images_with_strip_cfg(
        &self,
        images: &[&SourceImage],
        strip_cfg: Option<&RowStripConfig>,
    ) -> Result<EncodedReferences> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            QwenImage2Error::Config("QwenImage2Pipeline has no wired QwenImage21Vae".into())
        })?;
        let scale = vae.config.spatial_scale_factor();
        let ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.scratch_bytes)?;
        let (mut grids, mut concat_bf16) = (Vec::with_capacity(images.len()), Vec::new());
        for img in images {
            let (w, h) = (img.width as u32, img.height as u32);
            if w == 0 || h == 0 || !w.is_multiple_of(scale) || !h.is_multiple_of(scale) {
                return Err(QwenImage2Error::Config(format!(
                    "reference image ({w}x{h}) must be non-zero multiples of VAE scale {scale}"
                )));
            }
            let nchw_f32 = preprocess_rgba8_to_nchw_f32(&source_to_rgba8_bytes(img), img.width, img.height)?;
            let nchw_bf16 = encode_f32_slice(&nchw_f32, DType::Bf16)
                .map_err(|e| QwenImage2Error::Config(e.to_string()))?;
            let bytes = ctx.scope(|s| {
                let pixels = s.from_host_bf16(&nchw_bf16, [1, vae.config.in_channels, img.height, img.width])?;
                vae.encode_and_pack_with_strip_cfg(s, &pixels, strip_cfg)?.to_host_bytes(s)
            })?;
            concat_bf16.extend_from_slice(&bytes);
            grids.push((h / scale, w / scale));
        }
        Ok((grids, concat_bf16))
    }

    pub fn encode_reference_images(&self, images: &[&SourceImage]) -> Result<EncodedReferences> {
        self.encode_reference_images_with_strip_cfg(images, None)
    }

    pub fn decode_latents_f32(
        &self,
        latents_f32: &[f32],
        width: u32,
        height: u32,
        strip_cfg: Option<&RowStripConfig>,
    ) -> Result<(DecodedImage, Vec<f32>)> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            QwenImage2Error::Config("QwenImage2Pipeline has no wired QwenImage21Vae".into())
        })?;
        let (out_c, z_dim) = (vae.config.out_channels, vae.config.z_dim);
        if z_dim == 0 || !latents_f32.len().is_multiple_of(z_dim) {
            return Err(QwenImage2Error::Config(format!(
                "latent len {} not divisible by VAE z_dim {z_dim}",
                latents_f32.len()
            )));
        }
        let tokens = latents_f32.len() / z_dim;
        let lat_bf16 = encode_f32_slice(latents_f32, DType::Bf16)
            .map_err(|e| QwenImage2Error::Config(e.to_string()))?;
        let ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.scratch_bytes)?;
        let raw_f32 = ctx.scope(|s| {
            let lat_tensor = s.from_host_bf16(&lat_bf16, [1, tokens, z_dim])?;
            vae.unpack_and_decode(s, &lat_tensor, width, height, strip_cfg)?.to_host_f32(s)
        })?;
        Ok((postprocess_decoded_nchw_f32(&raw_f32, out_c, height as usize, width as usize)?, raw_f32))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn denoise(
        &mut self,
        latents_bf16: &[u8],
        prompt_embeds_bf16: &[u8],
        width: u32,
        height: u32,
        txt_tokens: usize,
        sigmas: &[f64],
        cb: &mut dyn RunCallbacks,
    ) -> strassen::Result<(Vec<f32>, Qwen2DenoiseReceipt)> {
        self.denoise_with_options_and_hooks(
            latents_bf16,
            prompt_embeds_bf16,
            width,
            height,
            txt_tokens,
            sigmas,
            &Qwen2DenoiseOptions::default(),
            &mut Qwen2DenoiseHooks::default(),
            cb,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn denoise_with_options_and_hooks(
        &mut self,
        latents_bf16: &[u8],
        prompt_embeds_bf16: &[u8],
        width: u32,
        height: u32,
        prompt_tokens: usize,
        sigmas: &[f64],
        opts: &Qwen2DenoiseOptions<'_>,
        hooks: &mut Qwen2DenoiseHooks<'_>,
        cb: &mut dyn RunCallbacks,
    ) -> strassen::Result<(Vec<f32>, Qwen2DenoiseReceipt)> {
        let (rows, cols) = validate_canvas_dimensions(width, height)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let target_len = (rows as usize) * (cols as usize);
        let cfg = self.config.clone();
        let (d, in_c, out_c, t_c, half_hd) = (
            cfg.hidden_dim() as usize,
            cfg.packed_in_channels() as usize,
            cfg.packed_out_channels() as usize,
            cfg.timestep_embed_dim as usize,
            (cfg.attention_head_dim as usize) / 2,
        );
        if sigmas.len() < 2 {
            return Err(strassen::Error::Config(format!(
                "sigma schedule must have at least 2 entries, got {}",
                sigmas.len()
            )));
        }
        let num_steps = sigmas.len() - 1;

        let active_pdd = opts.pdd_heads.or_else(|| self.adapters.pdd_heads());
        if let Some(h) = active_pdd
            && (h.steps < num_steps || h.out_channels != out_c || h.hidden_dim != d)
        {
            return Err(strassen::Error::Config(format!(
                "PDD heads [{}, {}, {}] incompatible with {num_steps} steps / [{out_c}, {d}]",
                h.steps, h.out_channels, h.hidden_dim
            )));
        }
        let mut effective_adapters = self.net_adapters.clone();
        if let Some(opt_heads) = opts.pdd_heads {
            let opt_slot = format!("pdd_opt_{}", opt_heads.content_digest());
            if !self.store.has_slot(&opt_slot) {
                self.store
                    .install_pdd_heads_slot(opt_heads, &opt_slot)
                    .map_err(|e| strassen::Error::Config(e.to_string()))?;
            }
            effective_adapters.pdd_slot = Some(opt_slot);
            effective_adapters.pdd_steps = opt_heads.steps;
        }
        let use_pdd_heads = active_pdd.is_some() && effective_adapters.pdd_slot.is_some();

        let layout = build_joint_layout(
            prompt_tokens,
            (rows, cols),
            opts.reference_grids,
            opts.image_pad_mask,
            opts.encoder_hidden_states_mask,
            cfg.axes_dims_rope,
        )
        .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let prefix_len = layout.prefix_len;
        if layout.reference_tokens > 0 {
            let expected = layout.reference_tokens * in_c * 2;
            let got = opts.reference_latents_bf16.map_or(0, <[u8]>::len);
            if got != expected {
                return Err(strassen::Error::Config(format!(
                    "reference_latents_bf16 has {got} B, expected {expected} B"
                )));
            }
        }

        let cancel_token = cb.cancel_token();
        self.store.set_cancel_token(Arc::clone(&cancel_token));
        let check_cancelled = || -> strassen::Result<()> {
            if cancel_token.load(Ordering::Acquire)
                || hooks.cancel_flag.is_some_and(|f| f.load(Ordering::Acquire))
            {
                Err(strassen::Error::Cancelled)
            } else {
                Ok(())
            }
        };
        check_cancelled()?;

        let mut latents_f32 = decode_f32_slice(latents_bf16, DType::Bf16).map_err(map_author_err)?;
        if latents_f32.len() != target_len * in_c {
            return Err(strassen::Error::Config(format!(
                "latents_bf16 len {} != [{target_len}, {in_c}]",
                latents_f32.len()
            )));
        }

        let mut hw_budget = opts.hw_budget_override.unwrap_or(self.hw_budget);
        hw_budget.steps = num_steps;

        let prefix_rope_len = prefix_len * half_hd;
        let (prefix_cos, target_cos) = layout.rope_cos.split_at(prefix_rope_len);
        let (prefix_sin, target_sin) = layout.rope_sin.split_at(prefix_rope_len);
        let target_cos_bytes = encode_f32_slice(target_cos, DType::F32).map_err(map_author_err)?;
        let target_sin_bytes = encode_f32_slice(target_sin, DType::F32).map_err(map_author_err)?;
        let zero_shift_bytes = vec![0u8; d * DType::Bf16.byte_size()];

        let prefix_key = PrefixCacheKey::build(
            prompt_embeds_bf16,
            prompt_tokens,
            opts.reference_latents_bf16,
            opts.reference_grids,
            in_c,
            DType::Bf16.byte_size(),
            &layout.prefix_runs,
            &layout.token_metadata.prefix_segments,
            prefix_cos,
            prefix_sin,
            &self.model_version,
            &self.adapters.version_digest(),
            &format!("bf16:{}", self.backend.target()),
        );

        let timestep_graph =
            record_timestep_graph(&cfg, DType::Bf16, &effective_adapters, self.store.as_ref())
                .map_err(map_author_err)?;
        let timestep_ladder =
            strassen::author::compile_plan_for(&timestep_graph, &self.timestep_backend, &hw_budget)
                .map_err(|e| strassen::Error::Schedule(e.to_string()))?;

        let mut cached_prefix = (!opts.bypass_prefix_cache)
            .then(|| self.lookup_prefix_cache(&prefix_key))
            .flatten();
        let prefix_cache_hit = cached_prefix.is_some();

        let base_step_graph = (!use_pdd_heads)
            .then(|| {
                record_step_graph(
                    &cfg,
                    prefix_len,
                    target_len,
                    DType::Bf16,
                    None,
                    &effective_adapters,
                    self.store.as_ref(),
                )
            })
            .transpose()
            .map_err(map_author_err)?;

        let (mut plan_cache_hits, mut step_downs_total, mut total_allocs) = (0u64, 0usize, 0u64);
        let (mut peak_verified_arena, mut planned_peak_vram, mut prefix_computations) = (0u64, 0u64, 0u64);
        let mut residency_modes = Vec::with_capacity(num_steps + 1);
        let mut per_step_ms = Vec::with_capacity(num_steps);
        let mut per_step_latents_f32 = Vec::with_capacity(num_steps);
        let _yield_loop_guard = hooks.yield_gate.map(|g| g.enter_loop());

        for (step_idx, win) in sigmas.windows(2).enumerate() {
            check_cancelled()?;
            let step_t0 = Instant::now();
            let (sigma, sigma_next) = (win[0], win[1]);
            let dt = (sigma_next - sigma) as f32;

            // Compute target (`sigma`) + prefix (`0.0`) modulations via `timestep_backend`.
            let step_mod = {
                let mut ins = BTreeMap::new();
                ins.insert(
                    timestep_graph.inputs[0],
                    timestep_sinusoidal_bf16(&[qwen2_model_timestep(sigma), 0.0], t_c),
                );
                let (out, _) = OomStepDownRunner::run(
                    &timestep_graph,
                    &timestep_ladder,
                    &mut self.timestep_backend,
                    &ins,
                )
                .map_err(map_exec_err)?;
                let mods_f32 = decode_f32_slice(&out.outputs[&timestep_graph.outputs[0]], DType::Bf16)
                    .map_err(map_author_err)?;
                let norm_f32 = decode_f32_slice(&out.outputs[&timestep_graph.outputs[1]], DType::Bf16)
                    .map_err(map_author_err)?;
                StepModHost::from_flat(&mods_f32, &norm_f32, d)
            };

            // 1. Compute prefix K/V once on miss (or every step when bypassing prefix cache).
            if cached_prefix.is_none() || opts.bypass_prefix_cache {
                check_cancelled()?;
                let prefix_graph = record_prefix_graph(
                    &cfg,
                    prompt_tokens,
                    prefix_len,
                    layout.reference_tokens,
                    &layout.prefix_runs,
                    &layout.token_metadata.prefix_segments,
                    DType::Bf16,
                    &effective_adapters,
                    self.store.as_ref(),
                )
                .map_err(map_author_err)?;
                let (ladder, hit) = self.get_or_compile_ladder(&prefix_graph, &hw_budget)?;
                plan_cache_hits += u64::from(hit);

                let mut p_inputs = BTreeMap::from([
                    (prefix_graph.inputs[0], prompt_embeds_bf16.to_vec()),
                    (prefix_graph.inputs[1], encode_f32_slice(prefix_cos, DType::F32).map_err(map_author_err)?),
                    (prefix_graph.inputs[2], encode_f32_slice(prefix_sin, DType::F32).map_err(map_author_err)?),
                    (prefix_graph.inputs[3], repeat_row_bf16(&step_mod.one_plus_scale1_p, prefix_len)),
                    (prefix_graph.inputs[4], repeat_row_bf16(&step_mod.tanh_gate1_p, prefix_len)),
                    (prefix_graph.inputs[5], repeat_row_bf16(&step_mod.one_plus_scale2_p, prefix_len)),
                    (prefix_graph.inputs[6], repeat_row_bf16(&step_mod.tanh_gate2_p, prefix_len)),
                ]);
                if layout.reference_tokens > 0 {
                    p_inputs.insert(
                        prefix_graph.inputs[7],
                        opts.reference_latents_bf16.expect("validated refs").to_vec(),
                    );
                }

                let (p_out, p_rec) =
                    self.execute_graph_with_step_down(&prefix_graph, &ladder, &p_inputs, false)?;
                check_cancelled()?;
                prefix_computations += 1;
                residency_modes.push(p_rec.winning_mode);
                step_downs_total += p_rec.step_downs;
                total_allocs = total_allocs.saturating_add(p_out.allocations_during_run);
                peak_verified_arena = peak_verified_arena.max(p_out.check_receipt.peak_verified_arena_bytes);
                if let Some(p) = ladder.plans.get(p_rec.winning_tier_index) {
                    planned_peak_vram = planned_peak_vram.max(p.peak_total_vram_bytes);
                }

                let entry = CachedPrefixKv {
                    k_layers: (0..cfg.num_layers).map(|i| p_out.outputs[&prefix_graph.outputs[2 * i]].clone()).collect(),
                    v_layers: (0..cfg.num_layers).map(|i| p_out.outputs[&prefix_graph.outputs[2 * i + 1]].clone()).collect(),
                };
                if !opts.bypass_prefix_cache {
                    self.insert_prefix_cache(prefix_key.clone(), entry.clone());
                }
                cached_prefix = Some(entry);
            }

            let prefix_kv = cached_prefix.as_ref().expect("prefix KV populated");

            // 2. Execute `forward_step` consuming `StateIn(prefix_kv)` with persisted plans & CUDA graphs!
            let step_graph_owned;
            let step_graph: &OpGraph = match base_step_graph {
                Some(ref g) => g,
                None => {
                    step_graph_owned = record_step_graph(
                        &cfg,
                        prefix_len,
                        target_len,
                        DType::Bf16,
                        Some(step_idx),
                        &effective_adapters,
                        self.store.as_ref(),
                    )
                    .map_err(map_author_err)?;
                    &step_graph_owned
                }
            };
            let (step_ladder, hit) = self.get_or_compile_ladder(step_graph, &hw_budget)?;
            plan_cache_hits += u64::from(hit);

            let mut s_inputs = BTreeMap::from([
                (step_graph.inputs[0], encode_f32_slice(&latents_f32, DType::Bf16).map_err(map_author_err)?),
                (step_graph.inputs[1], target_cos_bytes.clone()),
                (step_graph.inputs[2], target_sin_bytes.clone()),
                (step_graph.inputs[3], zero_shift_bytes.clone()),
                (step_graph.inputs[4], repeat_row_bf16(&step_mod.one_plus_scale1_t, target_len)),
                (step_graph.inputs[5], repeat_row_bf16(&step_mod.tanh_gate1_t, target_len)),
                (step_graph.inputs[6], repeat_row_bf16(&step_mod.one_plus_scale2_t, target_len)),
                (step_graph.inputs[7], repeat_row_bf16(&step_mod.tanh_gate2_t, target_len)),
                (step_graph.inputs[8], encode_f32_slice(&step_mod.norm_out_scale, DType::Bf16).map_err(map_author_err)?),
                (step_graph.inputs[9], repeat_row_bf16(&step_mod.one_plus_norm_out_scale, target_len)),
            ]);
            for idx in 0..cfg.num_layers {
                s_inputs.insert(step_graph.inputs[10 + 2 * idx], prefix_kv.k_layers[idx].clone());
                s_inputs.insert(step_graph.inputs[10 + 2 * idx + 1], prefix_kv.v_layers[idx].clone());
            }

            let (s_out, s_rec) =
                self.execute_graph_with_step_down(step_graph, &step_ladder, &s_inputs, true)?;
            check_cancelled()?;
            residency_modes.push(s_rec.winning_mode);
            step_downs_total += s_rec.step_downs;
            total_allocs = total_allocs.saturating_add(s_out.allocations_during_run);
            peak_verified_arena = peak_verified_arena.max(s_out.check_receipt.peak_verified_arena_bytes);
            if let Some(p) = step_ladder.plans.get(s_rec.winning_tier_index) {
                planned_peak_vram = planned_peak_vram.max(p.peak_total_vram_bytes);
            }

            let pred_f32 = decode_f32_slice(&s_out.outputs[&step_graph.outputs[0]], DType::Bf16)
                .map_err(map_author_err)?;
            if step_idx == 0
                && let Some(tap_v0) = hooks.on_step0_velocity.as_deref_mut()
            {
                tap_v0(pred_f32.clone(), target_len, out_c);
            }
            for (x, &v) in latents_f32.iter_mut().zip(pred_f32.iter()) {
                *x += dt * v;
            }
            per_step_latents_f32.push(latents_f32.clone());
            per_step_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);
            cb.on_progress(step_idx + 1, num_steps, sigma);

            if step_idx + 1 < num_steps
                && let Some(gate) = hooks.yield_gate
            {
                gate.maybe_yield_at_step_boundary_with(
                    step_idx,
                    hooks.cancel_flag,
                    &mut self.backend,
                    |b| {
                        b.drain_and_release_ephemeral();
                        Ok(0)
                    },
                    |_b| Ok(()),
                )?;
            }
        }

        if let Some(tap_lat) = hooks.on_final_latents.as_deref_mut() {
            tap_lat(latents_f32.clone(), target_len, in_c);
        }

        Ok((
            latents_f32,
            Qwen2DenoiseReceipt {
                steps_completed: num_steps,
                prefix_computations,
                prefix_cache_hit,
                prefix_key,
                plan_cache_hits,
                residency_modes,
                step_downs_total,
                total_allocations_during_run: total_allocs,
                peak_verified_arena_bytes: peak_verified_arena,
                planned_peak_vram_bytes: planned_peak_vram,
                per_step_ms,
                per_step_latents_f32,
            },
        ))
    }

    fn get_or_compile_ladder(
        &mut self,
        graph: &OpGraph,
        hw_budget: &HardwareBudget,
    ) -> strassen::Result<(PlanLadder, bool)> {
        let key = (graph.fingerprint, hw_budget.effective_cap_bytes());
        if let Some(ladder) = self.plan_cache.get(&key) {
            return Ok((ladder.clone(), true));
        }
        let ladder = strassen::author::compile_plan_for(graph, &self.backend, hw_budget)
            .map_err(|e| strassen::Error::Schedule(e.to_string()))?;
        self.plan_cache.insert(key, ladder.clone());
        Ok((ladder, false))
    }

    fn execute_graph_with_step_down(
        &mut self,
        graph: &OpGraph,
        ladder: &PlanLadder,
        inputs: &BTreeMap<ValId, Vec<u8>>,
        allow_graph_capture: bool,
    ) -> strassen::Result<(ExecOutput, StepDownReceipt)> {
        if allow_graph_capture
            && self.backend.config().enable_cuda_graphs
            && self.backend.engine().is_cuda()
            && let Some(primary) = ladder.primary()
            && primary.residency_mode == ResidencyMode::FullResident
        {
            return match self.backend.execute_plan_with_graph_capture(graph, primary, inputs) {
                Ok(out) => Ok((
                    out,
                    StepDownReceipt {
                        winning_tier_index: 0,
                        winning_mode: primary.residency_mode,
                        step_downs: 0,
                        attempts: vec![StepDownAttempt {
                            tier_index: 0,
                            residency_mode: primary.residency_mode,
                            peak_total_vram_bytes: primary.peak_total_vram_bytes,
                            outcome: StepDownOutcome::Succeeded,
                        }],
                    },
                )),
                Err(oom @ ExecError::OutOfMemory { .. }) => {
                    self.backend.drain_and_release_ephemeral();
                    if ladder.plans.len() <= 1 {
                        return Err(map_exec_err(oom));
                    }
                    let remaining = PlanLadder {
                        plans: ladder.plans[1..].to_vec(),
                        ..ladder.clone()
                    };
                    let (out, mut sub) =
                        OomStepDownRunner::run(graph, &remaining, &mut self.backend, inputs)
                            .map_err(map_exec_err)?;
                    sub.winning_tier_index += 1;
                    sub.step_downs += 1;
                    Ok((out, sub))
                }
                Err(other) => {
                    self.backend.drain_and_release_ephemeral();
                    Err(map_exec_err(other))
                }
            };
        }
        OomStepDownRunner::run(graph, ladder, &mut self.backend, inputs).map_err(map_exec_err)
    }

    fn lookup_prefix_cache(&mut self, key: &PrefixCacheKey) -> Option<CachedPrefixKv> {
        let pos = self.prefix_cache.iter().position(|(k, _)| k == key)?;
        let entry = self.prefix_cache.remove(pos);
        let val = entry.1.clone();
        self.prefix_cache.push(entry);
        Some(val)
    }

    fn insert_prefix_cache(&mut self, key: PrefixCacheKey, val: CachedPrefixKv) {
        if let Some(pos) = self.prefix_cache.iter().position(|(k, _)| k == &key) {
            self.prefix_cache.remove(pos);
        }
        if self.prefix_cache.len() >= MAX_CACHED_PREFIX_ENTRIES {
            self.prefix_cache.remove(0);
        }
        self.prefix_cache.push((key, val));
    }
}

// ============================================================================
// Pure Helpers
// ============================================================================

struct StepModHost {
    one_plus_scale1_t: Vec<f32>,
    tanh_gate1_t: Vec<f32>,
    one_plus_scale2_t: Vec<f32>,
    tanh_gate2_t: Vec<f32>,
    one_plus_scale1_p: Vec<f32>,
    tanh_gate1_p: Vec<f32>,
    one_plus_scale2_p: Vec<f32>,
    tanh_gate2_p: Vec<f32>,
    norm_out_scale: Vec<f32>,
    one_plus_norm_out_scale: Vec<f32>,
}

impl StepModHost {
    fn from_flat(mods: &[f32], norm_out: &[f32], d: usize) -> Self {
        let (r0, r1, n0) = (&mods[..4 * d], &mods[4 * d..8 * d], &norm_out[..d]);
        Self {
            one_plus_scale1_t: r0[0..d].iter().map(|&v| 1.0 + v).collect(),
            tanh_gate1_t: r0[d..2 * d].iter().map(|&v| v.tanh()).collect(),
            one_plus_scale2_t: r0[2 * d..3 * d].iter().map(|&v| 1.0 + v).collect(),
            tanh_gate2_t: r0[3 * d..4 * d].iter().map(|&v| v.tanh()).collect(),
            one_plus_scale1_p: r1[0..d].iter().map(|&v| 1.0 + v).collect(),
            tanh_gate1_p: r1[d..2 * d].iter().map(|&v| v.tanh()).collect(),
            one_plus_scale2_p: r1[2 * d..3 * d].iter().map(|&v| 1.0 + v).collect(),
            tanh_gate2_p: r1[3 * d..4 * d].iter().map(|&v| v.tanh()).collect(),
            norm_out_scale: n0.to_vec(),
            one_plus_norm_out_scale: n0.iter().map(|&v| 1.0 + v).collect(),
        }
    }
}

fn repeat_row_bf16(row: &[f32], seq_len: usize) -> Vec<u8> {
    let row_bytes: Vec<u8> = row.iter().flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes()).collect();
    let mut out = Vec::with_capacity(row_bytes.len() * seq_len);
    for _ in 0..seq_len {
        out.extend_from_slice(&row_bytes);
    }
    out
}

pub(crate) fn default_hw_budget(
    engine: &Engine,
    usable_hint: Option<u64>,
    cap_hint: Option<u64>,
) -> HardwareBudget {
    HardwareBudget {
        usable_vram_bytes: usable_hint
            .filter(|&b| b > 0)
            .or_else(|| engine.mem_info().map(|(_, total)| total))
            .unwrap_or(DEFAULT_FALLBACK_VRAM_BYTES),
        vram_cap_bytes: cap_hint,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 5.0,
    }
}

fn map_exec_err(err: ExecError) -> strassen::Error {
    match err {
        ExecError::OutOfMemory { location, requested_bytes, available_bytes } => {
            strassen::Error::OutOfMemory(format!(
                "{location}: requested {requested_bytes} B > available {available_bytes} B"
            ))
        }
        ExecError::LadderExhausted { attempted, last_error } => {
            strassen::Error::OutOfMemory(format!("all {attempted} plan ladder tiers exhausted: {last_error}"))
        }
        ExecError::Backend { context, .. } if context == CANCELLED_DURING_H2D_CONTEXT => {
            strassen::Error::Cancelled
        }
        other => strassen::Error::Runtime(other.to_string()),
    }
}

fn map_author_err(err: AuthorError) -> strassen::Error {
    match err {
        AuthorError::Cancelled => strassen::Error::Cancelled,
        AuthorError::Exec(e) => map_exec_err(e),
        AuthorError::Strassen(e) => e,
        other => strassen::Error::Runtime(other.to_string()),
    }
}

fn source_to_rgba8_bytes(img: &SourceImage) -> Vec<u8> {
    if img.channels == 4 {
        return img.pixels.clone();
    }
    let mut out = Vec::with_capacity(img.width * img.height * 4);
    for px in img.pixels.as_chunks::<3>().0 {
        out.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    out
}

pub fn validate_canvas_dimensions(width: u32, height: u32) -> Result<(u32, u32)> {
    if width == 0
        || height == 0
        || !width.is_multiple_of(QWEN2_SIZE_MULTIPLE)
        || !height.is_multiple_of(QWEN2_SIZE_MULTIPLE)
    {
        return Err(QwenImage2Error::Config(format!(
            "width ({width}) and height ({height}) must be non-zero multiples of {QWEN2_SIZE_MULTIPLE}"
        )));
    }
    Ok((height / QWEN2_VAE_SCALE_FACTOR, width / QWEN2_VAE_SCALE_FACTOR))
}

// ============================================================================
// `1Q` Pilot Proof Suite & Domain Parity Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use strassen::SmArch;
    use strassen::exec::VMM_PAGE_GRANULARITY_BYTES;
    use strassen::model::NoopCallbacks;
    use strassen::weights::WeightLoader;
    use strassen_components::fixture::deterministic_bf16_vec_xor as deterministic_bf16_vec;

    use super::*;
    use crate::{
        QWEN2_FUN_ACC_SIGMAS, QwenImage2SchedulerConfig, QwenImage2Variant,
        block_causal_sdpa_segment_bf16, build_qwen2_schedule,
    };

    fn mini_qwen2_config(num_layers: usize) -> QwenImage2Config {
        QwenImage2Config {
            variant: QwenImage2Variant::Custom,
            patch_size: 1,
            in_channels: 8,
            out_channels: 8,
            num_layers,
            num_attention_heads: 2,
            attention_head_dim: 16,
            context_in_dim: 32,
            timestep_embed_dim: 16,
            mlp_ratio: 2,
            axes_dims_rope: [4, 6, 6],
            eps: 1e-6,
            causal_condition: true,
        }
    }

    #[test]
    fn validate_canvas_dimensions_enforces_multiple_of_32() {
        assert_eq!(validate_canvas_dimensions(1024, 1024).unwrap(), (64, 64));
        assert_eq!(validate_canvas_dimensions(2048, 2048).unwrap(), (128, 128));
        assert!(validate_canvas_dimensions(1008, 1024).is_err());
        assert!(validate_canvas_dimensions(0, 1024).is_err());
    }

    /// 1Q Proof Test (a): 2-step T2I with prefix reuse (`StateOut` -> `StateIn`), bit-equal
    /// per-step latents vs uncached execution, 0 recomputation on step 2, and warm 0 B pinned reuse.
    #[test]
    fn qwen2_1q_a_two_step_t2i_prefix_reuse_bit_equal_to_uncached() {
        let cfg = mini_qwen2_config(2);
        let manifest = QwenImage2Model::new(cfg.clone()).manifest();
        assert_eq!(manifest.weights.len(), 9 + 2 * 9);
        assert_eq!(manifest.groups.len(), 1 + 2);

        let engine = Engine::cpu(SmArch::Sm120);
        let (rows, cols) = validate_canvas_dimensions(32, 32).unwrap();
        let img_tokens = (rows as usize) * (cols as usize);
        let latents_bf16 = deterministic_bf16_vec(123, img_tokens * 8, 0.8);
        let prompt_bf16 = deterministic_bf16_vec(456, 8 * 32, 0.25);
        let sigmas = build_qwen2_schedule(&QwenImage2SchedulerConfig::base_21(), 2, img_tokens);

        let mut pipe_cached = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 77, true).unwrap();
        let mut cb = NoopCallbacks::new();
        let (lat_cached, rec_cached) = pipe_cached
            .denoise(&latents_bf16, &prompt_bf16, 32, 32, 8, &sigmas, &mut cb)
            .unwrap();
        assert_eq!(rec_cached.steps_completed, 2);
        assert_eq!(rec_cached.prefix_computations, 1, "step 2 must NOT recompute prefix");
        assert!(!rec_cached.prefix_cache_hit);
        assert_eq!(rec_cached.total_allocations_during_run, 0);
        assert!(lat_cached.iter().all(|v| v.is_finite()));

        // Uncached baseline recomputes prefix on EVERY step (`prefix_computations == 2`).
        let mut pipe_uncached = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg, QuantLane::Bf16, 77, true).unwrap();
        let (lat_uncached, rec_uncached) = pipe_uncached
            .denoise_with_options_and_hooks(
                &latents_bf16,
                &prompt_bf16,
                32,
                32,
                8,
                &sigmas,
                &Qwen2DenoiseOptions { bypass_prefix_cache: true, ..Default::default() },
                &mut Qwen2DenoiseHooks::default(),
                &mut cb,
            )
            .unwrap();
        assert_eq!(rec_uncached.prefix_computations, 2);
        assert_eq!(rec_cached.per_step_latents_f32, rec_uncached.per_step_latents_f32);
        assert_eq!(lat_cached, lat_uncached);

        // Warm second run hits BOTH prefix cache AND persisted PlanLadder cache with 0 B pinned upload!
        let pinned_after_cold = pipe_cached.backend_stats().pinned_bytes_uploaded_total;
        let (lat_warm, rec_warm) = pipe_cached
            .denoise(&latents_bf16, &prompt_bf16, 32, 32, 8, &sigmas, &mut cb)
            .unwrap();
        assert!(rec_warm.prefix_cache_hit);
        assert_eq!(rec_warm.prefix_computations, 0);
        assert!(rec_warm.plan_cache_hits >= 2);
        assert_eq!(pipe_cached.backend_stats().pinned_bytes_uploaded_total, pinned_after_cold);
        assert_eq!(pipe_cached.backend_stats().pinned_bytes_uploaded_last_run, 0);
        assert_eq!(lat_warm, lat_cached);
    }

    /// 1Q Proof Test (b): Edit with references — same digest hits, changed digest misses,
    /// swapped two-reference order `[A, B]` vs `[B, A]` misses, and negative control dropping
    /// reference digest from the key is caught as stale reuse!
    #[test]
    fn qwen2_1q_b_edit_reference_digest_order_sensitivity_and_negative_control() {
        let cfg = mini_qwen2_config(2);
        let engine = Engine::cpu(SmArch::Sm120);
        let sigmas = [1.0, 0.5, 0.0];
        let lat_init = deterministic_bf16_vec(202, 4 * 8, 0.7);
        let ref_a = deterministic_bf16_vec(301, 4 * 8, 0.6);
        let ref_b = deterministic_bf16_vec(302, 4 * 8, 0.6);
        let mut pipe = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 42, true).unwrap();
        let mut cb = NoopCallbacks::new();

        // Single reference: hit, changed miss, and negative control dropping reference_digests.
        let mask_1 = [false, false, true, false];
        let prompt_1 = deterministic_bf16_vec(201, mask_1.len() * 32, 0.3);
        let grids_1 = [(2u32, 2u32)];
        let mut run_1 = |p: &mut QwenImage2Pipeline, r: &[u8], bypass: bool| {
            p.denoise_with_options_and_hooks(
                &lat_init,
                &prompt_1,
                32,
                32,
                mask_1.len(),
                &sigmas,
                &Qwen2DenoiseOptions {
                    reference_latents_bf16: Some(r),
                    reference_grids: &grids_1,
                    image_pad_mask: Some(&mask_1),
                    bypass_prefix_cache: bypass,
                    ..Default::default()
                },
                &mut Qwen2DenoiseHooks::default(),
                &mut cb,
            )
            .unwrap()
        };
        let (out_a1, rec_a1) = run_1(&mut pipe, &ref_a, false);
        assert!(!rec_a1.prefix_cache_hit);
        let (out_a2, rec_a2) = run_1(&mut pipe, &ref_a, false);
        assert!(rec_a2.prefix_cache_hit);
        assert_eq!(out_a2, out_a1);
        let (out_b, rec_b) = run_1(&mut pipe, &ref_b, false);
        assert!(!rec_b.prefix_cache_hit);
        assert_ne!(out_b, out_a1);
        assert_ne!(rec_a1.prefix_key, rec_b.prefix_key);
        // Negative control: dropping reference_digests causes stale collision between ref_a & ref_b!
        assert_eq!(
            rec_a1.prefix_key.without_reference_digests(),
            rec_b.prefix_key.without_reference_digests()
        );

        // Two distinct references: `[A, B]` repeated hits; swapped `[B, A]` misses & differs!
        let mask_2 = [false, false, true, false, true, false];
        let prompt_2 = deterministic_bf16_vec(203, mask_2.len() * 32, 0.3);
        let grids_2 = [(2u32, 2u32), (2u32, 2u32)];
        let refs_ab: Vec<u8> = ref_a.iter().chain(ref_b.iter()).copied().collect();
        let refs_ba: Vec<u8> = ref_b.iter().chain(ref_a.iter()).copied().collect();
        let mut run_2 = |p: &mut QwenImage2Pipeline, r: &[u8], bypass: bool| {
            p.denoise_with_options_and_hooks(
                &lat_init,
                &prompt_2,
                32,
                32,
                mask_2.len(),
                &sigmas,
                &Qwen2DenoiseOptions {
                    reference_latents_bf16: Some(r),
                    reference_grids: &grids_2,
                    image_pad_mask: Some(&mask_2),
                    bypass_prefix_cache: bypass,
                    ..Default::default()
                },
                &mut Qwen2DenoiseHooks::default(),
                &mut cb,
            )
            .unwrap()
        };
        let (out_ab1, rec_ab1) = run_2(&mut pipe, &refs_ab, false);
        assert!(!rec_ab1.prefix_cache_hit);
        let (out_ab2, rec_ab2) = run_2(&mut pipe, &refs_ab, false);
        assert!(rec_ab2.prefix_cache_hit);
        assert_eq!(out_ab2, out_ab1);
        let (out_ba, rec_ba) = run_2(&mut pipe, &refs_ba, false);
        assert!(!rec_ba.prefix_cache_hit, "swapping [A, B] -> [B, A] MUST miss prefix cache");
        assert_ne!(out_ba, out_ab1);
        let mut fresh = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg, QuantLane::Bf16, 42, true).unwrap();
        assert_eq!(out_ba, run_2(&mut fresh, &refs_ba, true).0);

        // Verify reference image segment is bidirectional while text segment is strictly causal.
        let to_bf16 = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes()).collect()
        };
        let from_bf16 = |raw: &[u8]| -> Vec<f32> {
            raw.as_chunks::<2>().0.iter().map(|&c| strassen::diffusion::bf16_bits_to_f32(u16::from_le_bytes(c))).collect()
        };
        let q = to_bf16(&[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        let k = to_bf16(&[0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0, 0.0]);
        let v = to_bf16(&[1.0, 0.0, 99.0, 0.0, 2.0, 0.0, 77.0, 0.0]);
        assert!((from_bf16(&block_causal_sdpa_segment_bf16(&q, &k, &v, 0, 2, 2, 1, 2, true))[0] - 1.0).abs() < 0.05);
        assert!(from_bf16(&block_causal_sdpa_segment_bf16(&q, &k, &v, 2, 4, 4, 1, 2, false))[0] > 50.0);
    }

    /// 1Q Proof Test (c): Mid-copy cancellation during H2D copy drains all slots cleanly and
    /// the next request on the same pipeline succeeds bit-equal to a fresh run!
    #[test]
    fn qwen2_1q_c_mid_copy_cancellation_drains_cleanly_and_next_request_bit_equal() {
        let cfg = mini_qwen2_config(4);
        let engine = Engine::cpu(SmArch::Sm120);
        let latents_bf16 = deterministic_bf16_vec(501, 4 * 8, 0.7);
        let prompt_bf16 = deterministic_bf16_vec(502, 6 * 32, 0.25);
        let sigmas = [1.0, 0.5, 0.0];
        let tight_budget = HardwareBudget {
            usable_vram_bytes: 5 * VMM_PAGE_GRANULARITY_BYTES, // 10 MiB -> PartialResidentPin(1, 2)
            vram_cap_bytes: Some(5 * VMM_PAGE_GRANULARITY_BYTES),
            pcie_h2d_gbps: 25.0,
            steps: 2,
            block_compute_ms_hint: 5.0,
        };

        let mut pipe = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 88, false)
            .unwrap()
            .with_hw_budget(tight_budget);
        pipe.weight_store().arm_cancel_on_block_h2d(Some(2));
        let mut cb = NoopCallbacks::new();
        let err = pipe
            .denoise(&latents_bf16, &prompt_bf16, 32, 32, 6, &sigmas, &mut cb)
            .expect_err("mid-H2D cancellation must abort");
        assert!(matches!(err, strassen::Error::Cancelled));
        assert!(pipe.backend_stats().streamed_bytes_h2d_total > 0);
        assert!(pipe.backend_stats().drain_count >= 1);
        assert_eq!(pipe.backend().resident_pinned_weight_count(), 0);

        pipe.weight_store().arm_cancel_on_block_h2d(None);
        let mut cb_next = NoopCallbacks::new();
        let (lat_recovered, rec) = pipe
            .denoise(&latents_bf16, &prompt_bf16, 32, 32, 6, &sigmas, &mut cb_next)
            .unwrap();
        assert_eq!(rec.total_allocations_during_run, 0);
        assert!(rec.residency_modes.iter().all(|m| matches!(
            m,
            ResidencyMode::PartialResidentPin { pinned_prefix_blocks: 1, tail_ring_slots: 2 }
        )));

        let mut fresh = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg, QuantLane::Bf16, 88, false)
            .unwrap()
            .with_hw_budget(tight_budget);
        let (lat_fresh, _) = fresh
            .denoise(&latents_bf16, &prompt_bf16, 32, 32, 6, &sigmas, &mut cb_next)
            .unwrap();
        assert_eq!(lat_recovered, lat_fresh);
    }

    /// 1Q Proof Test (d): Measured peak <= planned total, zero unplanned allocations after Ready
    /// (with negative control), and OOM step-down FullResident -> PartialResidentPin bit-identical!
    #[test]
    fn qwen2_1q_d_memory_peak_zero_allocs_and_oom_stepdown_full_to_partial_resident_bit_equal() {
        let cfg = mini_qwen2_config(4);
        let engine = Engine::cpu(SmArch::Sm120);
        let latents_bf16 = deterministic_bf16_vec(601, 4 * 8, 0.7);
        let prompt_bf16 = deterministic_bf16_vec(602, 6 * 32, 0.25);
        let sigmas = [1.0, 0.5, 0.0];
        let open_budget = HardwareBudget {
            usable_vram_bytes: 64 * 1024 * 1024,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 2,
            block_compute_ms_hint: 5.0,
        };

        let mut pipe_full = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 99, false)
            .unwrap()
            .with_hw_budget(open_budget);
        let mut cb = NoopCallbacks::new();
        let (lat_full, rec_full) = pipe_full
            .denoise(&latents_bf16, &prompt_bf16, 32, 32, 6, &sigmas, &mut cb)
            .unwrap();
        assert!(rec_full.residency_modes.iter().all(|&m| m == ResidencyMode::FullResident));
        assert_eq!(rec_full.total_allocations_during_run, 0);
        assert!(rec_full.peak_verified_arena_bytes <= rec_full.planned_peak_vram_bytes);

        let mut pipe_oom = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 99, false)
            .unwrap()
            .with_hw_budget(open_budget);
        pipe_oom.backend_mut().config_mut().oom_limit_bytes = Some(5 * VMM_PAGE_GRANULARITY_BYTES);
        let (lat_oom, rec_oom) = pipe_oom
            .denoise(&latents_bf16, &prompt_bf16, 32, 32, 6, &sigmas, &mut cb)
            .unwrap();
        assert!(rec_oom.step_downs_total >= 2);
        assert!(pipe_oom.backend_stats().drain_count >= 1);
        assert_eq!(rec_oom.total_allocations_during_run, 0);
        assert!(rec_oom.peak_verified_arena_bytes <= rec_oom.planned_peak_vram_bytes);
        assert!(rec_oom.planned_peak_vram_bytes <= 5 * VMM_PAGE_GRANULARITY_BYTES);
        assert!(rec_oom.residency_modes.iter().all(|m| matches!(
            m,
            ResidencyMode::PartialResidentPin { pinned_prefix_blocks: 1, tail_ring_slots: 2 }
        )));
        assert_eq!(lat_oom, lat_full);

        // Negative control: injecting an unplanned allocation after Ready MUST fail!
        let mut pipe_neg = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg, QuantLane::Bf16, 99, false)
            .unwrap()
            .with_hw_budget(open_budget);
        pipe_neg.backend_mut().inject_unplanned_alloc_at_node = Some(strassen::exec::NodeId(0));
        let err = pipe_neg
            .denoise(&latents_bf16, &prompt_bf16, 32, 32, 6, &sigmas, &mut cb)
            .expect_err("unplanned allocation must fail");
        assert!(err.to_string().contains("unplanned allocation"), "unexpected: {err}");
    }

    /// DoRA rescales each output row of `W + sBA` to a learned magnitude. The port ran DoRA
    /// adapters as plain LoRA, so a DoRA run equalled the magnitude-free run. It must instead
    /// equal a model whose base weight was baked offline by the v1 `LoraSet`.
    #[test]
    fn dora_adapter_applies_row_magnitudes_like_an_offline_bake() {
        use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta};

        let cfg = mini_qwen2_config(2);
        let engine = Engine::cpu(SmArch::Sm120);
        let d = cfg.hidden_dim() as usize;
        let target = "transformer_blocks.0.attn.to_q";
        let rank = 2usize;
        let down: Vec<f32> = (0..rank * d).map(|i| (i as f32 * 0.37).sin() * 0.2).collect();
        let up: Vec<f32> = (0..d * rank).map(|i| (i as f32 * 0.23).cos() * 0.2).collect();
        let magnitude: Vec<f32> = (0..d).map(|o| 0.5 + (o % 5) as f32).collect();
        let stack = |mag: Option<Vec<f32>>| {
            let format = if mag.is_some() { LoraFormat::Dora } else { LoraFormat::StandardLora };
            let layer = LoraLayerDelta::new(target, d, d, rank, 2.0, down.clone(), up.clone(), mag, format).unwrap();
            Qwen2AdapterStack::empty().with_caller_lora(LoraAdapter::from_layers("fix", format, 0.8, vec![layer]))
        };
        let latents = deterministic_bf16_vec(811, 4 * 8, 0.7);
        let prompt = deterministic_bf16_vec(812, 6 * 32, 0.25);
        let run = |pipe: &mut QwenImage2Pipeline| {
            pipe.denoise(&latents, &prompt, 32, 32, 6, &[1.0, 0.5, 0.0], &mut NoopCallbacks::new()).unwrap().0
        };
        let fresh = || QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 31, false).unwrap();

        let dora = stack(Some(magnitude));
        let lat_dora = run(&mut fresh().with_adapters(dora.clone()).unwrap());
        let lat_lora = run(&mut fresh().with_adapters(stack(None)).unwrap());

        let mut baked = fresh();
        {
            let key = (WeightSlot::DEFAULT.to_owned(), format!("{target}.weight"));
            let mut bytes = baked.weight_store().bytes.write().unwrap();
            let base = decode_f32_slice(&bytes[&key], DType::Bf16).unwrap();
            let w = dora.compose_lora_set().bake_f32_weight(target, &base, d, d).unwrap();
            bytes.insert(key, encode_f32_slice(&w, DType::Bf16).unwrap());
        }
        let lat_baked = run(&mut baked);

        assert_eq!(lat_dora, lat_baked, "DoRA must run as the baked m * (W + sBA) / ||W + sBA||");
        assert_ne!(lat_dora, lat_lora, "dropping the DoRA magnitudes must change the image");
    }

    /// On a quantized lane the base weight's bytes are its packed parts, not its values, so a
    /// DoRA bake cannot read them: DoRA there is refused with a typed error, never decoded or
    /// dropped. A plain LoRA on the same int8 weight still runs as a runtime low-rank branch.
    #[test]
    fn dora_on_a_quantized_weight_is_refused_and_plain_lora_still_runs() {
        use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta};
        use tensorfs::format::{Body, ClassRef, Component, Dtype, Encoding, Header, Metadata, Part, Tensor};
        use tensorfs::store::Store;

        let module = "transformer_blocks.0.attn.to_q";
        let (n, k) = (256usize, 256usize);
        let mut chunk = vec![3u8; n * k];
        chunk.extend((0..n).flat_map(|_| 0.01f32.to_le_bytes()));
        let part = |role: &str, dtype, shape: Vec<u64>, offset: usize, length: usize| Part {
            role: role.into(),
            dtype,
            shape,
            chunk: 0,
            offset: offset as u64,
            length: length as u64,
        };
        let tensor = Tensor {
            key: format!("{module}.weight"),
            dtype: Dtype::BF16,
            shape: vec![n as u64, k as u64],
            body: Body::Encoded {
                encoding: Encoding::int8_convrot(256),
                parts: vec![
                    part("weight", Dtype::I8, vec![n as u64, k as u64], 0, n * k),
                    part("scale", Dtype::F32, vec![n as u64], n * k, n * 4),
                ],
            },
        };
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let chunks = vec![store.put_bytes(&chunk).unwrap()];
        let class = ClassRef::new("qwen2", "1", "Dit");
        let comp = Component { name: "transformer".into(), class, tensors: vec![tensor], ..Default::default() };
        let header = Header::new(chunks, None, vec![comp], Metadata::new()).unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = Arc::new(store.checkpoint_by_digest(&header_ref.sha256).unwrap());
        let (_, lane, weights) = Qwen2WeightStore::from_checkpoint(ck).unwrap();
        assert_eq!(lane, QuantLane::Int8ConvRot);

        let stack = |mag: Option<Vec<f32>>| {
            let format = if mag.is_some() { LoraFormat::Dora } else { LoraFormat::StandardLora };
            let layer = LoraLayerDelta::new(module, k, n, 1, 1.0, vec![0.01; k], vec![0.01; n], mag, format).unwrap();
            Qwen2AdapterStack::empty().with_caller_lora(LoraAdapter::from_layers("fix", format, 1.0, vec![layer]))
        };
        let err = weights.install_adapters(&stack(Some(vec![1.0; n])), 1).unwrap_err();
        assert!(matches!(err, QwenImage2Error::Pdd(ref m) if m.contains("quantized weight")), "{err}");

        let lora = weights.install_adapters(&stack(None), 2).unwrap();
        assert!(lora.baked.is_empty());
        assert_eq!(lora.by_module[module].len(), 1);
    }

    #[test]
    fn fun_acc_pdd_stacked_loras_e2e() {
        let cfg = mini_qwen2_config(2);
        let engine = Engine::cpu(SmArch::Sm89);
        let (in_c, d) = (cfg.packed_in_channels() as usize, cfg.hidden_dim() as usize);

        let fun_acc = crate::pdd::FunAccPddOverlay::synthetic(&cfg, 2, 2.0, 1.0, 901).unwrap();
        let restore_raw = strassen::adapter::LoraAdapter::from_layers(
            "restore",
            strassen::adapter::LoraFormat::StandardLora,
            0.75,
            vec![
                strassen::adapter::LoraLayerDelta::new(
                    "transformer_blocks.0.attn.to_q", d, d, 2, 2.0, vec![0.05; 2 * d], vec![0.05; d * 2], None, strassen::adapter::LoraFormat::StandardLora,
                ).unwrap(),
                strassen::adapter::LoraLayerDelta::new(
                    "proj_out", d, in_c, 2, 2.0, vec![0.05; 2 * d], vec![0.05; in_c * 2], None, strassen::adapter::LoraFormat::StandardLora,
                ).unwrap(),
            ],
        );
        let restore = crate::pdd::RestoreLoraOverlay::from_adapter_filtered(
            crate::pdd::QWEN2_RESTORE_LORA_DEFAULT_REF,
            restore_raw,
            &cfg,
        ).unwrap();
        assert_eq!(restore.unfit, vec!["proj_out".to_owned()]);

        let caller = strassen::adapter::LoraAdapter::from_layers(
            "caller",
            strassen::adapter::LoraFormat::StandardLora,
            0.5,
            vec![
                strassen::adapter::LoraLayerDelta::new(
                    "transformer_blocks.1.img_mlp.out",
                    cfg.mlp_hidden_dim() as usize, d, 2, 2.0,
                    vec![0.04; 2 * cfg.mlp_hidden_dim() as usize], vec![0.04; d * 2], None,
                    strassen::adapter::LoraFormat::StandardLora,
                ).unwrap(),
            ],
        );
        let stack = Qwen2AdapterStack::empty()
            .with_turbo(fun_acc)
            .with_restore(restore)
            .with_caller_lora(caller);
        assert_eq!(stack.compose_lora_set().len(), 3);

        let mut pipe_pdd = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 55, true)
            .unwrap()
            .with_adapters(stack)
            .unwrap();
        let mut pipe_base = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg, QuantLane::Bf16, 55, true).unwrap();
        let noise_bf16 = deterministic_bf16_vec(701, 4 * in_c, 0.8);
        let prompt_bf16 = deterministic_bf16_vec(703, 6 * 32, 0.25);
        let mut cb = NoopCallbacks::new();

        let (v_pdd, rec_pdd) = pipe_pdd
            .denoise(&noise_bf16, &prompt_bf16, 32, 32, 6, &QWEN2_FUN_ACC_SIGMAS, &mut cb)
            .unwrap();
        assert_eq!(rec_pdd.steps_completed, 4);
        assert_eq!(rec_pdd.total_allocations_during_run, 0);
        let (v_base, _) = pipe_base
            .denoise(&noise_bf16, &prompt_bf16, 32, 32, 6, &QWEN2_FUN_ACC_SIGMAS, &mut cb)
            .unwrap();
        assert!(v_pdd.iter().all(|v| v.is_finite()));
        assert_ne!(v_pdd, v_base);
    }

    #[test]
    fn wired_qwen_image_21_vae_encode_row_strips_denoise_and_decode() {
        use strassen_components::vae::qwen_image::{QwenImage21VaeConfig, QwenImageVaeVariant};

        let engine = Engine::cpu(SmArch::Sm89);
        let vae_cfg = QwenImage21VaeConfig {
            variant: QwenImageVaeVariant::Custom,
            in_channels: 4,
            out_channels: 4,
            z_dim: 8,
            base_dim: 8,
            decoder_base_dim: 8,
            dim_mult: vec![1, 2, 2],
            num_res_blocks: 1,
            temperal_downsample: vec![false, false],
            is_residual: true,
            conv_weights_2d: true,
            patch_size: None,
            norm_eps: crate::QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: vec![0.0; 8],
            latents_std: vec![1.0; 8],
        };
        let vae = Arc::new(QwenImage21Vae::load(vae_cfg, &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 33)).unwrap());
        let mut pipe = QwenImage2Pipeline::synthetic(Arc::clone(&engine), mini_qwen2_config(2), QuantLane::Bf16, 44, false)
            .unwrap()
            .with_scratch_bytes(8 * 1024 * 1024)
            .with_vae(vae);

        let src = SourceImage::rgb8(8, 8, (0..8 * 8 * 3).map(|i| ((i * 37) % 251) as u8).collect()).unwrap();
        let (ref_grids, ref_latents) = pipe.encode_reference_images(&[&src]).unwrap();
        assert_eq!(ref_grids, vec![(2, 2)]);
        assert_eq!(ref_latents.len(), 4 * 8 * 2);

        let strip_cfg = RowStripConfig { max_strip_rows: Some(2), ..RowStripConfig::default() };
        assert_eq!(pipe.encode_reference_images_with_strip_cfg(&[&src], Some(&strip_cfg)).unwrap(), (ref_grids.clone(), ref_latents.clone()));

        let mut cb = NoopCallbacks::new();
        let (lat, _) = pipe
            .denoise_with_options_and_hooks(
                &deterministic_bf16_vec(55, 4 * 8, 0.5),
                &deterministic_bf16_vec(56, 3 * 32, 0.2),
                32,
                32,
                3,
                &[1.0, 0.5, 0.0],
                &Qwen2DenoiseOptions {
                    reference_latents_bf16: Some(&ref_latents),
                    reference_grids: &ref_grids,
                    image_pad_mask: Some(&[false, true, false]),
                    ..Default::default()
                },
                &mut Qwen2DenoiseHooks::default(),
                &mut cb,
            )
            .unwrap();
        let (decoded, _) = pipe.decode_latents_f32(&lat, 8, 8, None).unwrap();
        assert_eq!((decoded.width, decoded.height), (8, 8));
    }
}
