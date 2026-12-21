//! Pure FLUX.2 DiT mathematics (`Flux2Transformer2DModel`: `[dev]`, `[klein] 9B`, `[klein] 4B`)
//! authored directly on `strassen::author::Net`.
//!
//! One single forward definition ([`flux2_forward`]) drives:
//! - Weight binding validation & [`crate::Flux2Model`] (`DitArchitecture`) manifest/block-group
//!   derivation (exact 331/331 `[dev]`, 233/233 `[klein] 9B`, 169/169 `[klein] 4B` bijection),
//! - Kernel selection, liveness arena layout, 4-regime residency planning, schedule verification,
//! - Live CPU & CUDA execution via `strassen::exec::CudaExecBackend` + `OomStepDownRunner`,
//! - Direct diffusion loop execution via [`run_flux2_diffusion_loop`] (`strassen::author::run_diffusion_loop`).

use std::collections::{BTreeMap, BTreeSet};

use strassen::DType;
use strassen::author::{
    AuthorError, AuthorResult, DiffusionOutcome, DiffusionRunConfig, MemoryWeightResolver, Net,
    Value, WeightMeta, WeightResolver, encode_f32_slice, run_diffusion_loop,
};
use strassen::exec::{
    AttentionMask, AttentionParams, CudaExecBackend, ExecBackend, OpGraph, OpKind, TensorDesc,
    WeightEncoding,
};
use strassen::model::RunCallbacks;
use strassen::models::{BlockGroupKind, BlockGroupSpec, ExpectedTensor};

use crate::config::{FLUX2_NORM_EPS, Flux2Config, flux2_tensor_is_quantizable};
use crate::embed::timestep_sinusoidal_bytes;

// ============================================================================
// Pure FLUX.2 Forward Mathematics on `strassen::author::Net`
// ============================================================================

/// Replicate a `[1, D]` row `count` times along axis 0 via O(log2(count)) `concat` so every
/// elementwise op operates on exact matching `[count, D]` operands on both CPU and CUDA.
fn broadcast_rows<'p>(net: &Net<'p>, row: Value<'p>, count: usize) -> AuthorResult<Value<'p>> {
    if count <= 1 {
        return Ok(row);
    }
    let (mut parts, mut cur, mut rem) = (Vec::new(), row, count);
    while rem > 0 {
        if rem & 1 == 1 {
            parts.push(cur);
        }
        rem >>= 1;
        if rem > 0 {
            cur = net.concat(&[cur, cur], 0)?;
        }
    }
    if parts.len() == 1 {
        Ok(parts[0])
    } else {
        net.concat(&parts, 0)
    }
}

/// Affine-less LayerNorm modulated by `(shift, scale)` slices from `mod_row` (`[1, K * D]`):
/// `LN_no_affine(x) * (1 + scale) + shift`.
#[allow(clippy::too_many_arguments)]
fn ln_modulate<'p>(
    net: &Net<'p>,
    norm_name: &str,
    x: Value<'p>,
    mod_row: Value<'p>,
    shift_offset: usize,
    scale_offset: usize,
    d: usize,
    seq: usize,
) -> AuthorResult<Value<'p>> {
    let shift = broadcast_rows(net, net.slice(mod_row, 1, shift_offset, d)?, seq)?;
    let scale = broadcast_rows(net, net.slice(mod_row, 1, scale_offset, d)?, seq)?;
    let ln = net.layer_norm(norm_name, x, FLUX2_NORM_EPS, false)?;
    net.add(net.add(ln, net.mul(ln, scale)?)?, shift)
}

/// FLUX.2 double-stream MMDiT block (`transformer_blocks.{i}`, 16 zero-bias weights).
#[allow(clippy::too_many_arguments)]
fn flux2_double_block<'p>(
    blk: &Net<'p>,
    txt: Value<'p>,
    img: Value<'p>,
    mod_img: Value<'p>,
    mod_txt: Value<'p>,
    cos_txt: Value<'p>,
    sin_txt: Value<'p>,
    cos_img: Value<'p>,
    sin_img: Value<'p>,
    cfg: &Flux2Config,
) -> AuthorResult<(Value<'p>, Value<'p>)> {
    let d = cfg.hidden_dim() as usize;
    let h = cfg.num_attention_heads as usize;
    let hd = cfg.attention_head_dim as usize;
    let ff = cfg.ff_inner_dim() as usize;
    let txt_tokens = blk.shape(txt)?[0];
    let img_tokens = blk.shape(img)?[0];
    let s_total = txt_tokens + img_tokens;

    let attn = blk.sub("attn");

    // Image QKV + fused per-head QK-RMSNorm + 4D interleaved RoPE.
    let img_mod1 = ln_modulate(blk, "img_norm1", img, mod_img, 0, d, d, img_tokens)?;
    let iq = attn.reshape(attn.linear("to_q", img_mod1, d)?, [1, img_tokens, h, hd])?;
    let ik = attn.reshape(attn.linear("to_k", img_mod1, d)?, [1, img_tokens, h, hd])?;
    let iv = attn.reshape(attn.linear("to_v", img_mod1, d)?, [1, img_tokens, h, hd])?;
    let (iq, ik) =
        attn.qk_norm_rope_named(iq, ik, cos_img, sin_img, "norm_q", "norm_k", FLUX2_NORM_EPS, true)?;

    // Text QKV + fused per-head QK-RMSNorm + 4D interleaved RoPE.
    let txt_mod1 = ln_modulate(blk, "txt_norm1", txt, mod_txt, 0, d, d, txt_tokens)?;
    let tq = attn.reshape(attn.linear("add_q_proj", txt_mod1, d)?, [1, txt_tokens, h, hd])?;
    let tk = attn.reshape(attn.linear("add_k_proj", txt_mod1, d)?, [1, txt_tokens, h, hd])?;
    let tv = attn.reshape(attn.linear("add_v_proj", txt_mod1, d)?, [1, txt_tokens, h, hd])?;
    let (tq, tk) = attn.qk_norm_rope_named(
        tq,
        tk,
        cos_txt,
        sin_txt,
        "norm_added_q",
        "norm_added_k",
        FLUX2_NORM_EPS,
        true,
    )?;

    // Joint attention strictly in FLUX.2 `[txt; img]` sequence order.
    let q_j = attn.concat(&[tq, iq], 1)?;
    let k_j = attn.concat(&[tk, ik], 1)?;
    let v_j = attn.concat(&[tv, iv], 1)?;
    let attended = attn.attention(
        q_j,
        k_j,
        v_j,
        AttentionParams {
            heads: h,
            kv_heads: h,
            head_dim: hd,
            mask: AttentionMask::Dense,
            scale: None,
        },
    )?;
    let attn_flat = attn.reshape(attended, [s_total, d])?;
    let attn_txt = attn.slice(attn_flat, 0, 0, txt_tokens)?;
    let attn_img = attn.slice(attn_flat, 0, txt_tokens, img_tokens)?;

    let img_out = attn.sub("to_out").linear("0", attn_img, d)?;
    let txt_out = attn.linear("to_add_out", attn_txt, d)?;
    let img_gate_msa = broadcast_rows(blk, blk.slice(mod_img, 1, 2 * d, d)?, img_tokens)?;
    let txt_gate_msa = broadcast_rows(blk, blk.slice(mod_txt, 1, 2 * d, d)?, txt_tokens)?;
    let img = blk.add(img, blk.mul(img_gate_msa, img_out)?)?;
    let txt = blk.add(txt, blk.mul(txt_gate_msa, txt_out)?)?;

    // Image SwiGLU MLP (`gate_first = true`).
    let img_mod2 = ln_modulate(blk, "img_norm2", img, mod_img, 3 * d, 4 * d, d, img_tokens)?;
    let ff_img = blk.sub("ff");
    let h_img = ff_img.linear("linear_in", img_mod2, 2 * ff)?;
    let act_img = ff_img.silu_mul(ff_img.slice(h_img, 1, 0, ff)?, ff_img.slice(h_img, 1, ff, ff)?)?;
    let mlp_img = ff_img.linear("linear_out", act_img, d)?;
    let img_gate_mlp = broadcast_rows(blk, blk.slice(mod_img, 1, 5 * d, d)?, img_tokens)?;
    let img = blk.add(img, blk.mul(img_gate_mlp, mlp_img)?)?;

    // Text SwiGLU MLP (`gate_first = true`).
    let txt_mod2 = ln_modulate(blk, "txt_norm2", txt, mod_txt, 3 * d, 4 * d, d, txt_tokens)?;
    let ff_ctx = blk.sub("ff_context");
    let h_txt = ff_ctx.linear("linear_in", txt_mod2, 2 * ff)?;
    let act_txt = ff_ctx.silu_mul(ff_ctx.slice(h_txt, 1, 0, ff)?, ff_ctx.slice(h_txt, 1, ff, ff)?)?;
    let mlp_txt = ff_ctx.linear("linear_out", act_txt, d)?;
    let txt_gate_mlp = broadcast_rows(blk, blk.slice(mod_txt, 1, 5 * d, d)?, txt_tokens)?;
    let txt = blk.add(txt, blk.mul(txt_gate_mlp, mlp_txt)?)?;

    Ok((txt, img))
}

/// FLUX.2 single-stream fused QKV+MLP block (`single_transformer_blocks.{i}`, 4 zero-bias weights).
fn flux2_single_block<'p>(
    blk: &Net<'p>,
    joint: Value<'p>,
    mod_single: Value<'p>,
    cos_joint: Value<'p>,
    sin_joint: Value<'p>,
    cfg: &Flux2Config,
) -> AuthorResult<Value<'p>> {
    let d = cfg.hidden_dim() as usize;
    let h = cfg.num_attention_heads as usize;
    let hd = cfg.attention_head_dim as usize;
    let ff = cfg.ff_inner_dim() as usize;
    let s_total = blk.shape(joint)?[0];

    let normed = ln_modulate(blk, "norm", joint, mod_single, 0, d, d, s_total)?;
    let attn = blk.sub("attn");
    let qkv_mlp = attn.linear("to_qkv_mlp_proj", normed, 3 * d + 2 * ff)?;

    let q = attn.reshape(attn.slice(qkv_mlp, 1, 0, d)?, [1, s_total, h, hd])?;
    let k = attn.reshape(attn.slice(qkv_mlp, 1, d, d)?, [1, s_total, h, hd])?;
    let v = attn.reshape(attn.slice(qkv_mlp, 1, 2 * d, d)?, [1, s_total, h, hd])?;
    let (q, k) = attn.qk_norm_rope(q, k, cos_joint, sin_joint, FLUX2_NORM_EPS)?;
    let attended = attn.attention(
        q,
        k,
        v,
        AttentionParams {
            heads: h,
            kv_heads: h,
            head_dim: hd,
            mask: AttentionMask::Dense,
            scale: None,
        },
    )?;
    let attn_flat = attn.reshape(attended, [s_total, d])?;

    let mlp_gate = blk.slice(qkv_mlp, 1, 3 * d, ff)?;
    let mlp_up = blk.slice(qkv_mlp, 1, 3 * d + ff, ff)?;
    let mlp_act = blk.silu_mul(mlp_gate, mlp_up)?;
    let concat = blk.concat(&[attn_flat, mlp_act], 1)?;

    let proj = attn.linear("to_out", concat, d)?;
    let gate = broadcast_rows(blk, blk.slice(mod_single, 1, 2 * d, d)?, s_total)?;
    blk.add(joint, blk.mul(gate, proj)?)
}

/// Complete single-recording FLUX.2 DiT forward predicting velocity strictly for the target
/// image slice (`[target_img_tokens, out_channels]`) while leaving optional reference tokens frozen.
#[allow(clippy::too_many_arguments)]
pub fn flux2_forward<'p>(
    net: &Net<'p>,
    cfg: &Flux2Config,
    latent: Value<'p>,
    text_embeds: Value<'p>,
    t_sin: Value<'p>,
    g_sin: Option<Value<'p>>,
    cos_joint: Value<'p>,
    sin_joint: Value<'p>,
    ref_latents: Option<Value<'p>>,
) -> AuthorResult<Value<'p>> {
    let d = cfg.hidden_dim() as usize;
    let target_img_tokens = net.shape(latent)?[0];
    let txt_tokens = net.shape(text_embeds)?[0];

    // 1. Pinned shared time + optional guidance embedder and AdaLN modulation projections.
    let tg = net.sub("time_guidance_embed");
    let ts = tg.sub("timestep_embedder");
    let mut temb = ts.linear("linear_2", ts.silu(ts.linear("linear_1", t_sin, d)?)?, d)?;
    if let Some(g_val) = g_sin {
        let ge = tg.sub("guidance_embedder");
        let g_emb = ge.linear("linear_2", ge.silu(ge.linear("linear_1", g_val, d)?)?, d)?;
        temb = net.add(temb, g_emb)?;
    }
    let temb_silu = net.silu(temb)?;

    let mod_img = net.sub("double_stream_modulation_img").linear("linear", temb_silu, 6 * d)?;
    let mod_txt = net.sub("double_stream_modulation_txt").linear("linear", temb_silu, 6 * d)?;
    let mod_single = net.sub("single_stream_modulation").linear("linear", temb_silu, 3 * d)?;
    let mod_final = net.sub("norm_out").linear("linear", temb_silu, 2 * d)?;

    let mut txt = net.linear("context_embedder", text_embeds, d)?;
    let target_img_h = net.linear("x_embedder", latent, d)?;
    let mut img = match ref_latents {
        Some(ref_lat) => {
            let ref_h = net.linear("x_embedder", ref_lat, d)?;
            net.concat(&[target_img_h, ref_h], 0)?
        }
        None => target_img_h,
    };
    let total_img_tokens = net.shape(img)?[0];

    let cos_txt = net.slice(cos_joint, 0, 0, txt_tokens)?;
    let sin_txt = net.slice(sin_joint, 0, 0, txt_tokens)?;
    let cos_img = net.slice(cos_joint, 0, txt_tokens, total_img_tokens)?;
    let sin_img = net.slice(sin_joint, 0, txt_tokens, total_img_tokens)?;

    // 2. Double-stream MMDiT blocks (`transformer_blocks.0..num_layers`).
    for idx in 0..cfg.num_layers {
        let (next_txt, next_img) = net.block(idx, "transformer_blocks", |blk| {
            flux2_double_block(blk, txt, img, mod_img, mod_txt, cos_txt, sin_txt, cos_img, sin_img, cfg)
        })?;
        txt = next_txt;
        img = next_img;
    }

    // 3. Single-stream fused QKV+MLP blocks (`single_transformer_blocks.0..num_single_layers`).
    let mut joint = net.concat(&[txt, img], 0)?;
    for idx in 0..cfg.num_single_layers {
        joint = net.block(idx, "single_transformer_blocks", |blk| {
            flux2_single_block(blk, joint, mod_single, cos_joint, sin_joint, cfg)
        })?;
    }

    // 4. Final head strictly over target slice `[txt_tokens .. txt_tokens + target_img_tokens]`.
    //    Diffusers `AdaLayerNormContinuous` order is `(scale, shift)`.
    let target_img = net.slice(joint, 0, txt_tokens, target_img_tokens)?;
    let modulated = ln_modulate(net, "norm_out_ln", target_img, mod_final, d, 0, d, target_img_tokens)?;
    net.linear("proj_out", modulated, cfg.out_channels as usize)
}

// ============================================================================
// Graph Recording, Single-Source Manifest Derivation & Synthetic Weights
// ============================================================================

/// Record [`flux2_forward`] into an immutable [`OpGraph`].
///
/// Input order:
/// `[latent, text_embeds, t_sin, (g_sin if use_guidance), cos_joint, sin_joint, (ref_latents if ref_tokens > 0)]`.
pub fn record_flux2_graph(
    cfg: &Flux2Config,
    img_tokens: usize,
    txt_tokens: usize,
    ref_tokens: usize,
    use_guidance: bool,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let s_total = txt_tokens + img_tokens + ref_tokens;
    let half_hd = (cfg.attention_head_dim as usize) / 2;
    let td = cfg.timestep_embed_dim as usize;
    let mut descs = vec![
        ("latent", TensorDesc::contiguous(vec![img_tokens, cfg.in_channels as usize], dtype)),
        ("text_embeds", TensorDesc::contiguous(vec![txt_tokens, cfg.joint_attention_dim as usize], dtype)),
        ("t_sin", TensorDesc::contiguous(vec![1, td], dtype)),
    ];
    if use_guidance {
        descs.push(("g_sin", TensorDesc::contiguous(vec![1, td], dtype)));
    }
    descs.push(("cos_joint", TensorDesc::contiguous(vec![s_total, half_hd], DType::F32)));
    descs.push(("sin_joint", TensorDesc::contiguous(vec![s_total, half_hd], DType::F32)));
    if ref_tokens > 0 {
        descs.push(("ref_latents", TensorDesc::contiguous(vec![ref_tokens, cfg.in_channels as usize], dtype)));
    }
    Net::record(&descs, resolver, |net, ins| {
        let mut cur = 3usize;
        let g_sin = use_guidance.then(|| {
            let v = ins[cur];
            cur += 1;
            v
        });
        let cos_joint = ins[cur];
        let sin_joint = ins[cur + 1];
        cur += 2;
        let ref_lat = (ref_tokens > 0).then(|| ins[cur]);
        flux2_forward(net, cfg, ins[0], ins[1], ins[2], g_sin, cos_joint, sin_joint, ref_lat)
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

/// Derive `(ExpectedTensor, BlockGroupSpec)` directly from ONE recording of [`flux2_forward`].
pub fn derive_manifest_from_author_forward(
    cfg: &Flux2Config,
) -> strassen::Result<(Vec<ExpectedTensor>, Vec<BlockGroupSpec>)> {
    cfg.validate()?;
    let graph = record_flux2_graph(
        cfg,
        1,
        1,
        0,
        cfg.guidance_embeds,
        DType::Bf16,
        &ManifestProbeResolver,
    )
    .map_err(|e| strassen::Error::Config(e.to_string()))?;

    let (mut shapes, mut keys, mut seen) = (BTreeMap::new(), Vec::new(), BTreeSet::new());
    let mut record = |key: &str, shape: Vec<u64>| {
        if seen.insert(key.to_owned()) {
            keys.push(key.to_owned());
            shapes.insert(key.to_owned(), shape);
        }
    };
    for node in &graph.nodes {
        match &node.op {
            OpKind::Linear { in_features, out_features, weight, .. } => {
                record(&weight.key, vec![*out_features as u64, *in_features as u64]);
            }
            OpKind::QkNormRope { head_dim, q_weight, k_weight, .. } => {
                record(&q_weight.key, vec![*head_dim as u64]);
                record(&k_weight.key, vec![*head_dim as u64]);
            }
            _ => {}
        }
    }

    let expected_tensors = keys
        .into_iter()
        .map(|key| ExpectedTensor {
            shape: shapes.remove(&key).expect("shape recorded"),
            quantizable: flux2_tensor_is_quantizable(&key),
            optional: false,
            key,
        })
        .collect();

    let mut block_groups = Vec::with_capacity(1 + graph.blocks.len());
    block_groups.push(BlockGroupSpec {
        name: "pinned_shared".to_owned(),
        kind: BlockGroupKind::PinnedShared,
        tensor_keys: graph.pinned_weights.iter().map(|w| w.key.clone()).collect(),
        stage_only: false,
    });
    for blk in &graph.blocks {
        block_groups.push(BlockGroupSpec {
            name: blk.name.strip_prefix("model:").unwrap_or(&blk.name).to_owned(),
            kind: BlockGroupKind::StreamedBlock,
            tensor_keys: blk.weights.iter().map(|w| w.key.clone()).collect(),
            stage_only: false,
        });
    }
    Ok((expected_tensors, block_groups))
}

/// Deterministic synthetic weight values for one declared tensor index/key.
pub(crate) fn synthetic_tensor_values(key: &str, t_idx: usize, numel: usize, seed: u64) -> Vec<f32> {
    let is_norm = key.contains(".norm_");
    (0..numel)
        .map(|i| {
            if is_norm {
                1.0 + (((seed as usize + t_idx * 17 + i * 7) % 19) as f32 - 9.0) * 0.01
            } else {
                let h = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add((t_idx as u64 + 1).wrapping_mul(1442695040888963407))
                    .wrapping_add((i as u64).wrapping_mul(2654435761));
                (((h >> 16) % 199) as f32 - 99.0) * 0.0025
            }
        })
        .collect()
}

/// Populate deterministic synthetic weights for [`flux2_forward`] into `resolver` + `backend`.
pub fn populate_synthetic_flux2_weights(
    cfg: &Flux2Config,
    seed: u64,
    dtype: DType,
    backend: &mut CudaExecBackend,
) -> strassen::Result<MemoryWeightResolver> {
    let (tensors, _) = derive_manifest_from_author_forward(cfg)?;
    let encoding = match dtype {
        DType::F32 => WeightEncoding::F32,
        DType::Fp16 => WeightEncoding::F16,
        DType::Bf16 => WeightEncoding::Bf16,
        other => return Err(strassen::Error::Config(format!("unsupported synthetic dtype {other}"))),
    };
    let mut resolver = MemoryWeightResolver::new();
    for (t_idx, exp) in tensors.iter().enumerate() {
        let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
        let vals = synthetic_tensor_values(&exp.key, t_idx, shape.iter().product(), seed);
        resolver
            .insert_shaped("model", &exp.key, shape, encoding)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let bytes = encode_f32_slice(&vals, dtype).map_err(|e| strassen::Error::Config(e.to_string()))?;
        backend.insert_weight_bytes("model", &exp.key, bytes);
    }
    Ok(resolver)
}

/// Execute a complete FLUX.2 denoising trajectory via [`strassen::author::run_diffusion_loop`],
/// supporting `[dev]` embedded guidance, `[klein]` distilled, `[klein]` Base 2-pass CFG
/// (`CfgMode::Sequential`), optional multi-reference latents, OOM step-down, and cancellation.
#[allow(clippy::too_many_arguments)]
pub fn run_flux2_diffusion_loop<B: ExecBackend>(
    cfg: &Flux2Config,
    run_cfg: &DiffusionRunConfig,
    txt_tokens: usize,
    text_embeds_bytes: &[u8],
    text_embeds_uncond_bytes: Option<&[u8]>,
    embedded_guidance: Option<f32>,
    cos_joint_bytes: &[u8],
    sin_joint_bytes: &[u8],
    ref_latents_bytes: Option<(usize, &[u8])>,
    resolver: &dyn WeightResolver,
    backend: &mut B,
    callbacks: &mut dyn RunCallbacks,
) -> AuthorResult<DiffusionOutcome> {
    let dtype = run_cfg.dtype;
    let img_tokens = *run_cfg.latent_shape.first().ok_or_else(|| AuthorError::InvalidShape {
        op: "run_flux2_diffusion_loop".to_owned(),
        detail: "latent_shape must be [img_tokens, in_channels]".to_owned(),
    })?;
    let ref_tokens = ref_latents_bytes.map_or(0, |(n, _)| n);
    let s_total = txt_tokens + img_tokens + ref_tokens;
    let half_hd = (cfg.attention_head_dim as usize) / 2;
    let td = cfg.timestep_embed_dim as usize;
    let use_guidance = cfg.guidance_embeds && embedded_guidance.is_some();

    let g_sin_bytes = if let Some(g) = embedded_guidance.filter(|_| use_guidance) {
        Some(timestep_sinusoidal_bytes(g, td, dtype).map_err(AuthorError::Strassen)?)
    } else {
        None
    };

    let mut extra_descs = vec![
        ("text_embeds", TensorDesc::contiguous(vec![txt_tokens, cfg.joint_attention_dim as usize], dtype)),
        ("t_sin", TensorDesc::contiguous(vec![1, td], dtype)),
    ];
    if use_guidance {
        extra_descs.push(("g_sin", TensorDesc::contiguous(vec![1, td], dtype)));
    }
    extra_descs.push(("cos_joint", TensorDesc::contiguous(vec![s_total, half_hd], DType::F32)));
    extra_descs.push(("sin_joint", TensorDesc::contiguous(vec![s_total, half_hd], DType::F32)));
    if ref_tokens > 0 {
        extra_descs.push((
            "ref_latents",
            TensorDesc::contiguous(vec![ref_tokens, cfg.in_channels as usize], dtype),
        ));
    }

    run_diffusion_loop(
        &extra_descs,
        run_cfg,
        resolver,
        backend,
        callbacks,
        |net, ins| {
            let mut cur = 3usize;
            let g_val = use_guidance.then(|| {
                let v = ins[cur];
                cur += 1;
                v
            });
            let cos_v = ins[cur];
            let sin_v = ins[cur + 1];
            cur += 2;
            let ref_v = (ref_tokens > 0).then(|| ins[cur]);
            flux2_forward(net, cfg, ins[0], ins[1], ins[2], g_val, cos_v, sin_v, ref_v)
        },
        |step, extra_ids| {
            let mut map = BTreeMap::new();
            let txt_bytes = if step.is_uncond_pass {
                text_embeds_uncond_bytes.ok_or_else(|| AuthorError::InvalidOp {
                    op: "run_flux2_diffusion_loop".to_owned(),
                    detail: "CfgMode::Sequential requires text_embeds_uncond_bytes".to_owned(),
                })?
            } else {
                text_embeds_bytes
            };
            map.insert(extra_ids[0], txt_bytes.to_vec());
            let t_bytes =
                timestep_sinusoidal_bytes(step.sigma as f32, td, dtype).map_err(AuthorError::Strassen)?;
            map.insert(extra_ids[1], t_bytes);
            let mut cur = 2usize;
            if let Some(ref gb) = g_sin_bytes {
                map.insert(extra_ids[cur], gb.clone());
                cur += 1;
            }
            map.insert(extra_ids[cur], cos_joint_bytes.to_vec());
            map.insert(extra_ids[cur + 1], sin_joint_bytes.to_vec());
            cur += 2;
            if let Some((_, rb)) = ref_latents_bytes {
                map.insert(extra_ids[cur], rb.to_vec());
            }
            Ok(map)
        },
    )
}
