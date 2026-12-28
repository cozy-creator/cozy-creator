//! `WanVSR` (834-tensor one-step distilled Wan2.2-TI2V-5B keyframe denoiser) on
//! `strassen::prelude::*` `Ops<'g>` + `Request<'r>`.
//!
//! Converts a 4× bilinearly upsampled frame `[B, 3, H, W]` in `[-1, 1]` and Gaussian noise
//! `[B, 48, H/16, W/16]` into a 48-channel keyframe latent `[B, 48, H/16, W/16]` in a single
//! rectified-flow step (`t = 1000.0`, `latent = noise - velocity`), attending to the last
//! `ring_keyframes` (`4`) keyframes through an unrotated KV ring cache (automatically switching
//! between GPU-resident and host-streamed block-by-block KV storage based on `vram_budget_bytes`)
//! and fused shifted-inward `Ops::window_attention_3d`.

use std::collections::HashMap;

use strassen::author::rope::{NdRope, NdRopeTables, RopeAxisSpec, RopeLayout};
use strassen::prelude::*;

use crate::config::{WAN_COMPONENT_NAME, WAN_LQ_UNSHUFFLE_FACTOR, WanVsrConfig};

/// CUDA VMM physical allocation granularity (`2 MiB`) used when estimating persistent ring KV cost.
const WAN_VMM_PAGE_BYTES: u64 = 2 * 1024 * 1024;
/// Threshold above which the persistent GPU memory pool allocates dedicated 2 MiB-aligned VMM ranges.
const WAN_VMM_LARGE_ALLOC_THRESHOLD: u64 = 1024 * 1024;

/// Storage residency mode for [`WanKvRing`]'s `context`-slot unrotated KV ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WanKvRingStorageMode {
    /// Retain all `context` ring slots as device [`Tensor<'r>`]s and execute all `num_layers`
    /// blocks in one fused graph (`req.compute_many`).
    GpuResident,
    /// Execute `WanVSR` block by block and keep the earlier keyframes in a [`KvCache`], in RAM as far as it has room. Kept are
    /// the rows before each block, half as much as its `(K, V)`, which it makes anew.
    HostStreamed,
}

#[inline]
fn align_wan_persistent_tensor_bytes(logical_bytes: u64) -> u64 {
    if logical_bytes > WAN_VMM_LARGE_ALLOC_THRESHOLD {
        logical_bytes
            .div_ceil(WAN_VMM_PAGE_BYTES)
            .saturating_mul(WAN_VMM_PAGE_BYTES)
    } else {
        logical_bytes
    }
}

/// Estimated persistent GPU VRAM bytes for ONE `WanVSR` ring slot (`num_layers × 2` `(K, V)`
/// tensors, accounting for 2 MiB VMM alignment on `> 1 MiB` persistent allocations).
pub fn wan_keyframe_kv_slot_bytes(
    cfg: &WanVsrConfig,
    batch: usize,
    ph: usize,
    pw: usize,
    dtype: DType,
) -> u64 {
    let seq_len = (ph as u64).saturating_mul(pw as u64);
    let tensor_logical = (batch as u64)
        .saturating_mul(seq_len)
        .saturating_mul(cfg.num_heads as u64)
        .saturating_mul(cfg.head_dim as u64)
        .saturating_mul(dtype.byte_size() as u64);
    let tensor_phys = align_wan_persistent_tensor_bytes(tensor_logical);
    (cfg.num_layers as u64)
        .saturating_mul(2)
        .saturating_mul(tensor_phys)
}

/// Total persistent GPU VRAM bytes required by a fully GPU-resident `context`-slot ring.
pub fn wan_keyframe_gpu_ring_bytes(
    cfg: &WanVsrConfig,
    context: usize,
    batch: usize,
    ph: usize,
    pw: usize,
    dtype: DType,
) -> u64 {
    (context as u64).saturating_mul(wan_keyframe_kv_slot_bytes(cfg, batch, ph, pw, dtype))
}

/// Choose [`WanKvRingStorageMode::HostStreamed`] whenever keeping all `context` ring KV slots
/// resident on GPU would exceed one third of `vram_budget_bytes` (guaranteeing zero OOM under
/// 6 GiB VRAM caps and at 4K resolutions while keeping full GPU speed on ample VRAM).
pub fn select_wan_kv_ring_storage_mode(
    cfg: &WanVsrConfig,
    context: usize,
    batch: usize,
    ph: usize,
    pw: usize,
    dtype: DType,
    vram_budget_bytes: u64,
) -> WanKvRingStorageMode {
    if vram_budget_bytes == 0 {
        return WanKvRingStorageMode::GpuResident;
    }
    let ring_bytes = wan_keyframe_gpu_ring_bytes(cfg, context, batch, ph, pw, dtype);
    if ring_bytes > vram_budget_bytes / 3 {
        WanKvRingStorageMode::HostStreamed
    } else {
        WanKvRingStorageMode::GpuResident
    }
}

/// Build `WanVSR`'s 3D interleaved RoPE `(cos, sin)` tables (`spans = [44, 42, 42]`,
/// `theta = 10000.0`) for `frames`, `0..height`, `0..width`.
pub fn build_wan_rope(
    rope_spans: [usize; 3],
    height: usize,
    width: usize,
    frames: &[usize],
) -> AuthorResult<NdRopeTables> {
    let axes = [
        RopeAxisSpec::new(rope_spans[0], 10_000.0),
        RopeAxisSpec::new(rope_spans[1], 10_000.0),
        RopeAxisSpec::new(rope_spans[2], 10_000.0),
    ];
    let mut coords = Vec::with_capacity(frames.len() * height * width);
    for &t in frames {
        let tf = t as f32;
        for y in 0..height {
            let yf = y as f32;
            for x in 0..width {
                coords.push([tf, yf, x as f32]);
            }
        }
    }
    NdRope::tables(&axes, &coords, RopeLayout::Interleaved)
}

/// Precomputed static prompt cross-attention `(K, V)` and AdaLN modulation vectors for all
/// `WanVSR` blocks (`prompt_embeds` and `fixed_timestep = 1000.0` are invariant across keyframes).
#[derive(Debug, Clone)]
pub struct WanStaticPromptState<'r> {
    pub batch: usize,
    pub dtype: DType,
    /// Output head modulation `[1, 2, dim]` (`concat(temb, temb) + scale_shift_table`).
    pub out_mod2: Tensor<'r>,
    /// Per-layer cross-attention `(k, v)` tensors (`[B, text_tokens, heads, head_dim]`).
    pub cross_kv: Vec<(Tensor<'r>, Tensor<'r>)>,
    /// Per-layer AdaLN modulation tables (`[1, 6, dim]`).
    pub block_mod6: Vec<Tensor<'r>>,
}

/// Unrotated key/value ring cache holding up to `context` (`4`) recent keyframes across all
/// `WanVSR` transformer layers in upstream slot order (`slot = f % context`), plus cached device
/// RoPE tables to skip redundant H2D transfers on warm keyframes.
#[derive(Debug)]
pub struct WanKvRing<'r> {
    context: usize,
    count: usize,
    storage_mode: WanKvRingStorageMode,
    /// `gpu_slots[slot][block_idx] = (k, v)` when `storage_mode == GpuResident`.
    gpu_slots: Vec<Vec<(Tensor<'r>, Tensor<'r>)>>,
    /// The keyframes before the current one when `storage_mode == HostStreamed`, see [`Self::layer`].
    pub(crate) in_ram: Option<KvCache<'r>>,
    /// Those of its layers that RAM has no room for.
    pub(crate) on_card: HashMap<usize, (Tensor<'r>, Tensor<'r>)>,
    /// Cached device RoPE `(cos, sin)` keyed by `(ph, pw, frames)`.
    rope_cache: HashMap<(usize, usize, Vec<usize>), (Tensor<'r>, Tensor<'r>)>,
}

impl<'r> WanKvRing<'r> {
    /// Create a fresh ring retaining at most `context` keyframes (current included).
    pub fn new(req: &mut Request<'r>, cfg: &WanVsrConfig, storage_mode: WanKvRingStorageMode) -> AuthorResult<Self> {
        let context = cfg.ring_keyframes;
        if context == 0 {
            return Err(AuthorError::InvalidOp {
                op: "WanKvRing::new".into(),
                detail: "context must be >= 1".into(),
            });
        }
        let streamed = context > 1 && storage_mode == WanKvRingStorageMode::HostStreamed;
        Ok(Self {
            context,
            count: 0,
            storage_mode,
            gpu_slots: Vec::with_capacity(context),
            in_ram: streamed.then(|| req.create_kv_cache(Self::places(cfg))).transpose()?,
            on_card: HashMap::new(),
            rope_cache: HashMap::new(),
        })
    }

    pub(crate) fn places(cfg: &WanVsrConfig) -> KvCacheConfig {
        KvCacheConfig::new((cfg.ring_keyframes - 1) * cfg.num_layers).with_policy(KvResidencyPolicy::ForceHost)
    }

    /// Every layer has to be kept, as none can be made anew: what has no room in RAM stays on the card.
    fn keep(&mut self, layer: usize, first: Tensor<'r>, second: Tensor<'r>) -> AuthorResult<()> {
        let Some(in_ram) = &mut self.in_ram else { return Ok(()) };
        match in_ram.write_layer(layer, &first, &second) {
            Ok(_) => {
                self.on_card.remove(&layer);
            }
            Err(err) if err.is_oom() => {
                in_ram.clear_layer(layer)?;
                self.on_card.insert(layer, (first, second));
            }
            Err(err) => return Err(err),
        }
        Ok(())
    }

    fn kept(&mut self, layer: usize) -> AuthorResult<(Tensor<'r>, Tensor<'r>)> {
        match self.on_card.get(&layer) {
            Some(halves) => Ok(halves.clone()),
            None => self.in_ram.as_mut().expect("earlier keyframes").read_layer(layer),
        }
    }

    #[inline]
    pub fn context(&self) -> usize {
        self.context
    }

    #[inline]
    pub fn count(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn storage_mode(&self) -> WanKvRingStorageMode {
        self.storage_mode
    }

    /// Global keyframe indices participating in attention for the keyframe currently being
    /// generated (in exact upstream slot order `0..min(f + 1, context)`).
    pub fn slots(&self) -> Vec<usize> {
        let f = self.count;
        let len = (f + 1).min(self.context);
        (0..len)
            .map(|slot| f - ((f - slot) % self.context))
            .collect()
    }

    /// The place of block `block` of `keyframe`. A block reads its `context - 1` earlier keyframes, then the current
    /// one takes the place of the oldest, which none reads again.
    fn layer(&self, keyframe: usize, block: usize, blocks: usize) -> usize {
        keyframe % (self.context - 1) * blocks + block
    }

    async fn get_or_import_rope(
        &mut self,
        req: &mut Request<'r>,
        rope_spans: [usize; 3],
        ph: usize,
        pw: usize,
        frames: &[usize],
    ) -> AuthorResult<(Tensor<'r>, Tensor<'r>)> {
        let key = (ph, pw, frames.to_vec());
        if let Some((cos, sin)) = self.rope_cache.get(&key) {
            return Ok((cos.clone(), sin.clone()));
        }
        let tables = build_wan_rope(rope_spans, ph, pw, frames)?;
        let cos = req.import(tables.cos_host_tensor(DType::F32)?).await?;
        let sin = req.import(tables.sin_host_tensor(DType::F32)?).await?;
        // Bound cache growth in host-streamed mode so only active window depths stay on device.
        if self.storage_mode == WanKvRingStorageMode::HostStreamed && self.rope_cache.len() >= 8 {
            self.rope_cache.clear();
        }
        self.rope_cache.insert(key, (cos.clone(), sin.clone()));
        Ok((cos, sin))
    }
}

/// Record `WanVSR`'s static prompt cross-attention `(K, V)` (in `dtype`) and FP32 AdaLN
/// modulation tables (`time_embedder`, `time_proj`, `scale_shift_table`, and `temb + table` all
/// kept strictly in `DType::F32` matching upstream `_keep_in_fp32_modules`).
pub(crate) fn wan_static_prompt_ops<'g>(
    wan: &Ops<'g>,
    steps_v: Value<'g>,
    cfg: &WanVsrConfig,
    batch: usize,
    dtype: DType,
) -> AuthorResult<Vec<Value<'g>>> {
    let num_layers = cfg.num_layers;
    let dim = cfg.dim;
    let heads = cfg.num_heads;
    let head_dim = cfg.head_dim;
    let text_tokens = cfg.text_tokens;
    let text_dim = cfg.text_dim;
    let eps = cfg.eps;

    let steps_f32 = if wan.dtype(steps_v)? == DType::F32 {
        steps_v
    } else {
        wan.cast(steps_v, DType::F32)?
    };
    let ce = wan.sub("condition_embedder");
    let te = ce.sub("time_embedder");
    let h = te.silu(te.linear_bias("linear_1", steps_f32, dim)?)?;
    let temb = te.linear_bias("linear_2", h, dim)?;
    let proj_flat = ce.linear_bias("time_proj", ce.silu(temb)?, 6 * dim)?;
    let projected = ce.reshape(proj_flat, [1, 6, dim])?;

    let prompt = wan.weight_tensor_cast("prompt_embeds", &[1, text_tokens, text_dim], dtype)?;
    let txe = ce.sub("text_embedder");
    let tx_h = txe.gelu(txe.linear_bias("linear_1", prompt, dim)?)?;
    let text_1 = txe.linear_bias("linear_2", tx_h, dim)?;
    let text_b = if batch == 1 {
        text_1
    } else {
        wan.expand(text_1, &[batch, text_tokens, dim])?
    };

    let out_table = wan.weight_tensor_cast("scale_shift_table", &[1, 2, dim], DType::F32)?;
    let out_mod2 = wan.add(wan.concat(&[temb, temb], 1)?, out_table)?;

    let mut results = Vec::with_capacity(1 + num_layers * 3);
    results.push(out_mod2);
    for i in 0..num_layers {
        let (ck, cv, mod6) = wan.block(i, "blocks", |b| {
            let a2 = b.sub("attn2");
            let ck = a2.reshape(
                a2.rms_norm_weighted("norm_k", a2.linear_bias("to_k", text_b, dim)?, eps)?,
                [batch, text_tokens, heads, head_dim],
            )?;
            let cv = a2.reshape(
                a2.linear_bias("to_v", text_b, dim)?,
                [batch, text_tokens, heads, head_dim],
            )?;
            let tbl = b.weight_tensor_cast("scale_shift_table", &[1, 6, dim], DType::F32)?;
            let mod6 = b.add(projected, tbl)?;
            Ok((ck, cv, mod6))
        })?;
        results.push(ck);
        results.push(cv);
        results.push(mod6);
    }
    Ok(results)
}

/// Compute `WanVSR`'s static prompt cross-attention `(K, V)` and per-block FP32 AdaLN modulations
/// ONCE per video stream (`fixed_timestep = 1000.0`, `prompt_embeds` constant).
pub async fn wan_precompute_static_prompt<'r>(
    req: &mut Request<'r>,
    cfg: &WanVsrConfig,
    batch: usize,
    dtype: DType,
) -> AuthorResult<WanStaticPromptState<'r>> {
    cfg.validate().map_err(AuthorError::Strassen)?;
    let half = cfg.freq_dim / 2;
    let ln_10000 = 10_000.0_f64.ln();
    let mut steps_f32 = vec![0.0f32; cfg.freq_dim];
    for i in 0..half {
        let exp_val = (-ln_10000 * (i as f64) / (half as f64)).exp();
        let angle = cfg.fixed_timestep * exp_val;
        // `flip_sin_to_cos`: cosine half first, sine half second.
        steps_f32[i] = angle.cos() as f32;
        steps_f32[half + i] = angle.sin() as f32;
    }
    let steps_t = req
        .import(HostTensor::from_f32(&steps_f32, [1, 1, cfg.freq_dim])?)
        .await?;

    let num_layers = cfg.num_layers;
    let cfg_c = cfg.clone();

    // `wan_precompute_static_prompt` depends only on the checkpoint's static `prompt_embeds`,
    // `scale_shift_table`s, and constant `t = 1000.0`, so `.reusable()` caches all 30 blocks'
    // prompt cross-attention `(K, V)` and FP32 AdaLN tables across warm requests.
    let outs = req
        .reusable()
        .compute_many(&steps_t, move |ops, steps_v| {
            let wan = ops.slot(WAN_COMPONENT_NAME)?;
            wan_static_prompt_ops(&wan, steps_v, &cfg_c, batch, dtype)
        })
        .await?;

    let mut it = outs.into_iter();
    let out_mod2 = it.next().ok_or_else(|| AuthorError::InvalidOp {
        op: "wan_precompute_static_prompt".into(),
        detail: "missing out_mod2 output".into(),
    })?;
    let mut cross_kv = Vec::with_capacity(num_layers);
    let mut block_mod6 = Vec::with_capacity(num_layers);
    for _ in 0..num_layers {
        let ck = it.next().expect("cross k");
        let cv = it.next().expect("cross v");
        let mod6 = it.next().expect("block mod6");
        cross_kv.push((ck, cv));
        block_mod6.push(mod6);
    }
    Ok(WanStaticPromptState {
        batch,
        dtype,
        out_mod2,
        cross_kv,
        block_mod6,
    })
}

/// `WanLqProj` + `patch_embedding` input embedding graph on `slot("wan")`:
/// `upsampled [B, 3, h4, w4]` + `noise [B, in_ch, lh, lw]` (FP32 or matching `upsampled`) -> `[B, ph*pw, dim]`.
pub(crate) fn wan_input_embed_ops<'g>(
    wan: &Ops<'g>,
    upsampled: Value<'g>,
    noise: Value<'g>,
    cfg: &WanVsrConfig,
    batch: usize,
    lh: usize,
    lw: usize,
    ph: usize,
    pw: usize,
) -> AuthorResult<Value<'g>> {
    let dim = cfg.dim;
    let seq = ph * pw;
    let [pt, patch_h, patch_w] = cfg.patch_size;
    let x_dtype = wan.dtype(upsampled)?;

    // 1. 3D patch_embedding on noise `[B, in_ch, 1, lh, lw]` -> `[B, ph*pw, dim]`.
    let noise_in = if wan.dtype(noise)? == x_dtype {
        noise
    } else {
        wan.cast(noise, x_dtype)?
    };
    let noise_5d = wan.reshape(noise_in, [batch, cfg.in_channels, 1, lh, lw])?;
    let patched = wan.conv3d(
        "patch_embedding",
        noise_5d,
        dim,
        [pt, patch_h, patch_w],
        [pt, patch_h, patch_w],
        [0, 0, 0],
    )?;
    let patched_tokens = wan.permute(wan.reshape(patched, [batch, dim, seq])?, &[0, 2, 1])?;

    // 2. `lq_proj`: pixel_unshuffle_2d(16) -> conv1(1x1) -> RMSNorm2d -> silu -> conv2(3x3,s2,p1) -> RMSNorm2d -> silu -> out_proj.
    let lq = wan.sub("lq_proj");
    let r = WAN_LQ_UNSHUFFLE_FACTOR;
    let unshuf_c = 3 * r * r;
    let unshuf = lq.reshape(
        lq.permute(lq.reshape(upsampled, [batch, 3, lh, r, lw, r])?, &[0, 1, 3, 5, 2, 4])?,
        [batch, unshuf_c, lh, lw],
    )?;
    let c1 = cfg.lq_proj_hidden_dim1;
    let x = lq.conv2d("conv1", unshuf, c1, [1, 1], [1, 1], [0, 0])?;
    let x = lq.permute(
        lq.rms_norm_with_weight("norm1", "norm1.weight", &[c1, 1, 1], lq.permute(x, &[0, 2, 3, 1])?, cfg.eps, false)?,
        &[0, 3, 1, 2],
    )?;
    let x = lq.silu(x)?;

    let c2 = cfg.lq_proj_hidden_dim2;
    let x = lq.conv2d("conv2", x, c2, [3, 3], [2, 2], [1, 1])?;
    let x = lq.permute(
        lq.rms_norm_with_weight("norm2", "norm2.weight", &[c2, 1, 1], lq.permute(x, &[0, 2, 3, 1])?, cfg.eps, false)?,
        &[0, 3, 1, 2],
    )?;
    let x = lq.silu(x)?;
    let flat = lq.permute(lq.reshape(x, [batch, c2, seq])?, &[0, 2, 1])?;
    let lq_tokens = lq.linear_bias("out_proj", flat, dim)?;

    wan.add(patched_tokens, lq_tokens)
}

/// What a block reads of an earlier keyframe.
#[derive(Clone, Copy)]
pub(crate) enum Earlier<'g> {
    /// Its unrotated keys and values.
    KeysValues(Value<'g>, Value<'g>),
    /// The rows before the block, in two halves, as a [`KvCache`] keeps pairs.
    Rows([Value<'g>; 2]),
}

/// The rows `x` before a block as [`Earlier::Rows`].
fn wan_halves_ops<'g>(ops: &Ops<'g>, x: Value<'g>, cfg: &WanVsrConfig, batch: usize, seq: usize) -> AuthorResult<[Value<'g>; 2]> {
    let x = ops.reshape(x, [batch, 2, seq * cfg.dim / 2])?;
    Ok([ops.slice(x, 1, 0, 1)?, ops.slice(x, 1, 1, 1)?])
}

/// One `WanVSR` transformer block (`blocks.{block_idx}`), shared identically by both
/// `GpuResident` (all-blocks graph) and `HostStreamed` (per-block graph) execution modes.
///
/// Returns `(x_out, k_cur_unrotated, v_cur_unrotated)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn wan_block_ops<'g>(
    wan: &Ops<'g>,
    block_idx: usize,
    x: Value<'g>,
    mod6: Value<'g>,
    cross_k: Value<'g>,
    cross_v: Value<'g>,
    prior_slots: &[(usize, Earlier<'g>)],
    num_slots: usize,
    write_slot: usize,
    q_cos: Value<'g>,
    q_sin: Value<'g>,
    k_cos: Value<'g>,
    k_sin: Value<'g>,
    cfg: &WanVsrConfig,
    batch: usize,
    ph: usize,
    pw: usize,
) -> AuthorResult<(Value<'g>, Value<'g>, Value<'g>)> {
    let dim = cfg.dim;
    let heads = cfg.num_heads;
    let head_dim = cfg.head_dim;
    let seq = ph * pw;
    let eps = cfg.eps;
    let eff_wh = cfg.window_size[0].min(ph);
    let eff_ww = cfg.window_size[1].min(pw);

    wan.block(block_idx, "blocks", |b| {
        let mod_vec = |idx: usize| -> AuthorResult<Value<'g>> {
            let v = b.reshape(b.slice(mod6, 1, idx, 1)?, [1, dim])?;
            if batch == 1 {
                Ok(v)
            } else {
                b.expand(v, &[batch, dim])
            }
        };
        let shift = mod_vec(0)?;
        let scale = mod_vec(1)?;
        let gate = mod_vec(2)?;
        let c_shift = mod_vec(3)?;
        let c_scale = mod_vec(4)?;
        let c_gate = mod_vec(5)?;

        // 1. Self-attention with AdaLN LayerNorm + QK-RMSNorm + unrotated ring KV + 3D RoPE + NA3D window attn.
        let modulated = |x| {
            b.modulate(
                x,
                &Mod {
                    shift: Some(shift),
                    scale,
                    rows: Rows::PerBatch,
                },
                Norm::LAYER,
                eps,
            )
        };
        let h1 = modulated(x)?;
        let a1 = b.sub("attn1");
        let keys_values = |h1| -> AuthorResult<(Value<'g>, Value<'g>)> {
            let k = a1.rms_norm_weighted("norm_k", a1.linear_bias("to_k", h1, dim)?, eps)?;
            let v = a1.linear_bias("to_v", h1, dim)?;
            let shape = [batch, seq, heads, head_dim];
            Ok((a1.reshape(k, shape)?, a1.reshape(v, shape)?))
        };
        let q = a1.reshape(
            a1.rms_norm_weighted("norm_q", a1.linear_bias("to_q", h1, dim)?, eps)?,
            [batch, seq, heads, head_dim],
        )?;
        let (k_cur, v_cur) = keys_values(h1)?;

        let (k_all, v_all) = if num_slots == 1 {
            (k_cur, v_cur)
        } else {
            let mut k_parts = Vec::with_capacity(num_slots);
            let mut v_parts = Vec::with_capacity(num_slots);
            for slot_idx in 0..num_slots {
                if slot_idx == write_slot {
                    k_parts.push(k_cur);
                    v_parts.push(v_cur);
                } else {
                    let (_, earlier) = prior_slots
                        .iter()
                        .find(|&&(s, _)| s == slot_idx)
                        .copied()
                        .ok_or_else(|| AuthorError::InvalidOp {
                            op: "wan_block_ops".into(),
                            detail: format!("missing prior ring slot {slot_idx} for block {block_idx}"),
                        })?;
                    let (rk, rv) = match earlier {
                        Earlier::KeysValues(k, v) => (k, v),
                        Earlier::Rows(halves) => {
                            keys_values(modulated(b.reshape(b.concat(&halves, 1)?, [batch, seq, dim])?)?)?
                        }
                    };
                    k_parts.push(rk);
                    v_parts.push(rv);
                }
            }
            (a1.concat(&k_parts, 1)?, a1.concat(&v_parts, 1)?)
        };

        let q_rot = a1.rope(q, q_cos, q_sin, true, 10_000.0)?;
        let k_rot = a1.rope(k_all, k_cos, k_sin, true, 10_000.0)?;
        let y_self = if eff_wh == ph && eff_ww == pw {
            a1.attention(q_rot, &[(k_rot, v_all)], &Attn::new(heads, heads, head_dim))?
        } else {
            a1.window_attention_3d(
                q_rot,
                k_rot,
                v_all,
                1,
                num_slots,
                ph,
                pw,
                &[[eff_wh, eff_ww]],
                num_slots,
                true,
                None,
            )?
        };
        let attn1_out = a1
            .sub("to_out")
            .linear_bias("0", a1.reshape(y_self, [batch, seq, dim])?, dim)?;
        let x = b.gate_residual(x, attn1_out, gate, Rows::PerBatch, GateMode::Linear)?;

        // 2. Dense cross-attention against precomputed static prompt K/V.
        let h2 = b.layer_norm("norm2", x, eps, true)?;
        let a2 = b.sub("attn2");
        let q_cross = a2.reshape(
            a2.rms_norm_weighted("norm_q", a2.linear_bias("to_q", h2, dim)?, eps)?,
            [batch, seq, heads, head_dim],
        )?;
        let y_cross = a2.attention(
            q_cross,
            &[(cross_k, cross_v)],
            &Attn::new(heads, heads, head_dim),
        )?;
        let attn2_out = a2
            .sub("to_out")
            .linear_bias("0", a2.reshape(y_cross, [batch, seq, dim])?, dim)?;
        let x = b.add(x, attn2_out)?;

        // 3. Modulated GELU(tanh) FFN.
        let h3 = b.modulate(
            x,
            &Mod {
                shift: Some(c_shift),
                scale: c_scale,
                rows: Rows::PerBatch,
            },
            Norm::LAYER,
            eps,
        )?;
        let net = b.sub("ffn").sub("net");
        let ff_h = net.gelu(net.sub("0").linear_bias("proj", h3, cfg.ffn_dim)?)?;
        let ff_out = net.linear_bias("2", ff_h, dim)?;
        let x = b.gate_residual(x, ff_out, c_gate, Rows::PerBatch, GateMode::Linear)?;

        Ok((x, k_cur, v_cur))
    })
}

/// Final AdaLN output modulation, unpatchify, and FP32 one-step rectified-flow update
/// (`frame_latents - model_pred.float()` -> `x_dtype`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn wan_output_head_ops<'g>(
    wan: &Ops<'g>,
    x: Value<'g>,
    out_mod2: Value<'g>,
    noise: Value<'g>,
    cfg: &WanVsrConfig,
    batch: usize,
    lh: usize,
    lw: usize,
    ph: usize,
    pw: usize,
) -> AuthorResult<Value<'g>> {
    let dim = cfg.dim;
    let [_, patch_h, patch_w] = cfg.patch_size;
    let proj_out_dim = cfg.proj_out_dim().map_err(AuthorError::Strassen)?;
    let x_dtype = wan.dtype(x)?;

    let out_shift = wan.reshape(wan.slice(out_mod2, 1, 0, 1)?, [1, dim])?;
    let out_scale = wan.reshape(wan.slice(out_mod2, 1, 1, 1)?, [1, dim])?;
    let (out_shift, out_scale) = if batch == 1 {
        (out_shift, out_scale)
    } else {
        (
            wan.expand(out_shift, &[batch, dim])?,
            wan.expand(out_scale, &[batch, dim])?,
        )
    };
    let h_out = wan.modulate(
        x,
        &Mod {
            shift: Some(out_shift),
            scale: out_scale,
            rows: Rows::PerBatch,
        },
        Norm::LAYER,
        cfg.eps,
    )?;
    let proj = wan.linear_bias("proj_out", h_out, proj_out_dim)?;
    let unpatched = wan.permute(
        wan.reshape(proj, [batch, ph, pw, patch_h, patch_w, cfg.out_channels])?,
        &[0, 5, 1, 3, 2, 4],
    )?;
    let velocity = wan.reshape(unpatched, [batch, cfg.out_channels, lh, lw])?;
    // One-step rectified flow at t = 1000.0 (sigma = 1.0) in FP32: latent = noise.float() - velocity.float().
    let noise_f32 = if wan.dtype(noise)? == DType::F32 {
        noise
    } else {
        wan.cast(noise, DType::F32)?
    };
    let vel_f32 = if wan.dtype(velocity)? == DType::F32 {
        velocity
    } else {
        wan.cast(velocity, DType::F32)?
    };
    let latent_f32 = wan.subtract(noise_f32, vel_f32)?;
    if x_dtype == DType::F32 {
        Ok(latent_f32)
    } else {
        wan.cast(latent_f32, x_dtype)
    }
}

/// Run one-step distilled `WanVSR` inference for a single keyframe:
///
/// - `upsampled`: 4× bilinearly upsampled RGB frame `[B, 3, H, W]` in `[-1, 1]`
///   (`H, W` positive multiples of `32`).
/// - `noise`: Gaussian noise `[B, in_channels, H/16, W/16]` in `DType::F32` (or matching
///   `upsampled.dtype()`; rectified-flow `noise - velocity` always runs in `DType::F32`).
/// - `ring`: mutable 4-keyframe unrotated KV ring cache updated in-place.
///
/// Returns denoised keyframe latent `[B, out_channels, H/16, W/16]`.
pub async fn wan_keyframe_forward<'r>(
    req: &mut Request<'r>,
    cfg: &WanVsrConfig,
    static_state: &WanStaticPromptState<'r>,
    upsampled: &Tensor<'r>,
    noise: &Tensor<'r>,
    ring: &mut WanKvRing<'r>,
) -> AuthorResult<Tensor<'r>> {
    req.check_cancelled()?;
    cfg.validate().map_err(AuthorError::Strassen)?;
    let up_shape = upsampled.shape();
    let n_shape = noise.shape();
    if up_shape.len() != 4 || n_shape.len() != 4 {
        return Err(AuthorError::InvalidShape {
            op: "wan_keyframe_forward".into(),
            detail: format!("expects 4D upsampled and noise, got {up_shape:?} and {n_shape:?}"),
        });
    }
    let [batch, c_img, h_img, w_img] = [up_shape[0], up_shape[1], up_shape[2], up_shape[3]];
    let [bn, c_noise, lh, lw] = [n_shape[0], n_shape[1], n_shape[2], n_shape[3]];
    if batch == 0
        || bn != batch
        || c_img != 3
        || c_noise != cfg.in_channels
        || h_img == 0
        || w_img == 0
        || !h_img.is_multiple_of(WAN_LQ_UNSHUFFLE_FACTOR)
        || !w_img.is_multiple_of(WAN_LQ_UNSHUFFLE_FACTOR)
        || lh != h_img / WAN_LQ_UNSHUFFLE_FACTOR
        || lw != w_img / WAN_LQ_UNSHUFFLE_FACTOR
    {
        return Err(AuthorError::InvalidShape {
            op: "wan_keyframe_forward".into(),
            detail: format!(
                "incompatible upsampled={up_shape:?} and noise={n_shape:?} for in_channels={}",
                cfg.in_channels
            ),
        });
    }
    let [_, patch_h, patch_w] = cfg.patch_size;
    if !lh.is_multiple_of(patch_h) || !lw.is_multiple_of(patch_w) {
        return Err(AuthorError::InvalidShape {
            op: "wan_keyframe_forward".into(),
            detail: format!(
                "latent ({lh}, {lw}) not divisible by patch_size ({patch_h}, {patch_w})"
            ),
        });
    }
    let ph = lh / patch_h;
    let pw = lw / patch_w;

    let f = ring.count();
    let slots = ring.slots();
    let num_slots = slots.len();
    let write_slot = f % ring.context();
    let origin = f.saturating_sub(cfg.temporal_rope_training_frames.saturating_sub(1));
    let q_rel = f - origin;
    let k_frames: Vec<usize> = slots
        .iter()
        .map(|&s| {
            s.checked_sub(origin).ok_or_else(|| AuthorError::InvalidOp {
                op: "wan_keyframe_forward".into(),
                detail: format!(
                    "ring slot frame {s} precedes temporal RoPE origin {origin} (context {} > training_frames {})",
                    ring.context(),
                    cfg.temporal_rope_training_frames
                ),
            })
        })
        .collect::<AuthorResult<Vec<_>>>()?;

    let (q_cos, q_sin) = ring
        .get_or_import_rope(req, cfg.rope_spans, ph, pw, &[q_rel])
        .await?;
    let (k_cos, k_sin) = ring
        .get_or_import_rope(req, cfg.rope_spans, ph, pw, &k_frames)
        .await?;

    let prior_slot_indices: Vec<usize> = (0..num_slots).filter(|&s| s != write_slot).collect();
    let num_layers = cfg.num_layers;

    match ring.storage_mode() {
        WanKvRingStorageMode::GpuResident => {
            // Collect per-layer cross K/V, mod6, and prior ring K/V tensors for one fused call.
            let mut flat_cross: Vec<Tensor<'r>> = Vec::with_capacity(num_layers * 3);
            for i in 0..num_layers {
                flat_cross.push(static_state.cross_kv[i].0.clone());
                flat_cross.push(static_state.cross_kv[i].1.clone());
                flat_cross.push(static_state.block_mod6[i].clone());
            }
            let mut flat_prior: Vec<Tensor<'r>> =
                Vec::with_capacity(num_layers * prior_slot_indices.len() * 2);
            for i in 0..num_layers {
                for &s_idx in &prior_slot_indices {
                    let (ref rk, ref rv) = ring.gpu_slots[s_idx][i];
                    flat_prior.push(rk.clone());
                    flat_prior.push(rv.clone());
                }
            }
            // Drop stale VRAM tensors in `write_slot` before recording the next keyframe.
            if ring.gpu_slots.len() > write_slot {
                ring.gpu_slots[write_slot].clear();
            }
            let cfg_c = cfg.clone();
            let prior_indices_c = prior_slot_indices.clone();
            let inputs = (
                upsampled.clone(),
                noise.clone(),
                static_state.out_mod2.clone(),
                (q_cos, q_sin),
                (k_cos, k_sin),
                flat_cross,
                flat_prior,
            );
            let outs = req
                .compute_many(&inputs, move |ops, vals| {
                    let (up_v, n_v, out_mod_v, (qc, qs), (kc, ks), cross_vs, prior_vs) = vals;
                    let wan = ops.slot(WAN_COMPONENT_NAME)?;
                    let mut x =
                        wan_input_embed_ops(&wan, up_v, n_v, &cfg_c, batch, lh, lw, ph, pw)?;
                    let mut results = Vec::with_capacity(1 + num_layers * 2);
                    results.push(x); // placeholder for latent at index 0
                    let n_prior = prior_indices_c.len();
                    let mut slot_buf = Vec::with_capacity(n_prior);
                    for i in 0..num_layers {
                        let ck = cross_vs[i * 3];
                        let cv = cross_vs[i * 3 + 1];
                        let mod6 = cross_vs[i * 3 + 2];
                        slot_buf.clear();
                        let base = i * n_prior * 2;
                        for (j, &s_idx) in prior_indices_c.iter().enumerate() {
                            slot_buf.push((s_idx, Earlier::KeysValues(prior_vs[base + j * 2], prior_vs[base + j * 2 + 1])));
                        }
                        let (x_next, k_cur, v_cur) = wan_block_ops(
                            &wan,
                            i,
                            x,
                            mod6,
                            ck,
                            cv,
                            &slot_buf,
                            num_slots,
                            write_slot,
                            qc,
                            qs,
                            kc,
                            ks,
                            &cfg_c,
                            batch,
                            ph,
                            pw,
                        )?;
                        x = x_next;
                        results.push(k_cur);
                        results.push(v_cur);
                    }
                    let latent = wan_output_head_ops(
                        &wan, x, out_mod_v, n_v, &cfg_c, batch, lh, lw, ph, pw,
                    )?;
                    results[0] = latent;
                    Ok(results)
                })
                .await?;

            let mut it = outs.into_iter();
            let latent = it.next().expect("latent output");
            if ring.context() > 1 {
                let mut new_slot = Vec::with_capacity(num_layers);
                for _ in 0..num_layers {
                    new_slot.push((it.next().expect("k_cur"), it.next().expect("v_cur")));
                }
                if ring.gpu_slots.len() <= write_slot {
                    ring.gpu_slots.push(new_slot);
                } else {
                    ring.gpu_slots[write_slot] = new_slot;
                }
            }
            ring.count += 1;
            Ok(latent)
        }
        WanKvRingStorageMode::HostStreamed => {
            // 1. Input embed (`patch_embedding` + `lq_proj`).
            let cfg_c = cfg.clone();
            let embed_in = (upsampled.clone(), noise.clone());
            let mut x = req
                .compute(&embed_in, move |ops, (up_v, n_v)| {
                    let wan = ops.slot(WAN_COMPONENT_NAME)?;
                    wan_input_embed_ops(&wan, up_v, n_v, &cfg_c, batch, lh, lw, ph, pw)
                })
                .await?;

            // 2. Block by block: read what is kept of block `i`'s earlier keyframes, run it, and keep the rows before it.
            for i in 0..num_layers {
                req.check_cancelled()?;
                let mut prior_dev = Vec::with_capacity(prior_slot_indices.len() * 2);
                for &s_idx in &prior_slot_indices {
                    let layer = ring.layer(slots[s_idx], i, num_layers);
                    let (first, second) = ring.kept(layer)?;
                    prior_dev.extend([first, second]);
                }
                let cfg_b = cfg.clone();
                let prior_indices_b = prior_slot_indices.clone();
                let blk_in = (
                    x,
                    static_state.block_mod6[i].clone(),
                    (static_state.cross_kv[i].0.clone(), static_state.cross_kv[i].1.clone()),
                    (q_cos.clone(), q_sin.clone()),
                    (k_cos.clone(), k_sin.clone()),
                    prior_dev,
                );
                let mut blk_outs = req
                    .compute_many(&blk_in, move |ops, vals| {
                        let (xv, mod6_v, (ck, cv), (qc, qs), (kc, ks), p_vs) = vals;
                        let wan = ops.slot(WAN_COMPONENT_NAME)?;
                        let slot_buf: Vec<(usize, Earlier<'_>)> = prior_indices_b
                            .iter()
                            .enumerate()
                            .map(|(j, &s_idx)| (s_idx, Earlier::Rows([p_vs[j * 2], p_vs[j * 2 + 1]])))
                            .collect();
                        let [first, second] = wan_halves_ops(&wan, xv, &cfg_b, batch, ph * pw)?;
                        let (x_next, _, _) = wan_block_ops(
                            &wan,
                            i,
                            xv,
                            mod6_v,
                            ck,
                            cv,
                            &slot_buf,
                            num_slots,
                            write_slot,
                            qc,
                            qs,
                            kc,
                            ks,
                            &cfg_b,
                            batch,
                            ph,
                            pw,
                        )?;
                        Ok(vec![x_next, first, second])
                    })
                    .await?;
                let second = blk_outs.pop().expect("rows");
                let first = blk_outs.pop().expect("rows");
                x = blk_outs.pop().expect("x_next");
                if ring.context() > 1 {
                    let layer = ring.layer(f, i, num_layers);
                    ring.keep(layer, first, second)?;
                }
            }

            // 3. Final output head (`norm_out` + `proj_out` + unpatchify + `noise - velocity`).
            let cfg_out = cfg.clone();
            let head_in = (x, static_state.out_mod2.clone(), noise.clone());
            let latent = req
                .compute(&head_in, move |ops, (xv, out_mod_v, n_v)| {
                    let wan = ops.slot(WAN_COMPONENT_NAME)?;
                    wan_output_head_ops(&wan, xv, out_mod_v, n_v, &cfg_out, batch, lh, lw, ph, pw)
                })
                .await?;

            ring.count += 1;
            Ok(latent)
        }
    }
}
