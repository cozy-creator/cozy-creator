//! `FlashVSR` (200-tensor 32M-parameter GQA streaming decoder) authored cleanly on
//! `strassen::author::Net` + `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.
//!
//! Upscales each low-resolution frame `[B, 3, H, W]` (`H, W` multiples of 4) by 4× as a predicted
//! residual over bicubic interpolation (`bicubic_4x(frame) + pixel_shuffle_2d(residual, 16)`),
//! attending locally via half-open truncated 2D GQA [`local_attention_net`] to two endpoint
//! keyframe [`FlashCondition`]s and up to `history_frames` (`1`) prior decoded frames
//! ([`FlashHistory`]).
//!
//! Every recorded `OpGraph` stays strictly inside `strassen::exec::cuda_bind`'s `kernel_domain`
//! with zero `StepCtx`, zero `StepGraph`, zero `Permute`, zero `PixelShuffle`, zero `WeightConst`,
//! and zero `#[cfg(feature = "cuda")]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;
use strassen::author::{
    AuthorError, AuthorResult, MemoryWeightResolver, Net, Value, WeightMeta, WeightResolver,
    WeightSlot, compile_plan_for, decode_f32_slice, encode_f32_slice,
};
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ExecBackend, ExecError, HardwareBudget, LiveBackendConfig, LiveBackendStats,
    OpGraph, OpKind, PlanError, PlanLadder, ResidencyMode, TensorDesc, ValId, WeightByteSource,
    WeightEncoding,
};
use strassen::tensor::{DType, Layout};
use strassen::weights::WeightLoader;
use strassen::{Error, Result, SmArch};
use tensorfs::format::Dtype as CozyDtype;
use tensorfs::store::Checkpoint;

use crate::attention::{
    SpatialWindow, broadcast_1d_to_bnd, compute_3d_grid_rope_cos_sin, local_attention_net,
};
use crate::config::{FLASH_ENCODER_SCALE, FlashVsrConfig};
use crate::wan_vsr::{
    default_hw_budget, encoding_for_dtype, execute_plan_with_stepdown, map_author_err,
    map_exec_err, map_plan_err, nchw_to_bnd_f32,
};

static NEXT_FLASH_CONDITION_ID: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Pure Host-Byte Condition & History State (`0 B` Persistent GPU VRAM)
// ============================================================================

/// One keyframe latent primed through every `FlashVSR` block: normalized, unrotated
/// `(k_bytes, v_bytes)` (`[B, H*W, kv_heads, head_dim]` in `act_dtype`) per block.
#[derive(Debug, Clone)]
pub struct FlashCondition {
    id: u64,
    kv: Vec<(Vec<u8>, Vec<u8>)>,
    height: usize,
    width: usize,
    act_dtype: DType,
}

impl FlashCondition {
    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Number of transformer layers stored in this condition.
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.kv.len()
    }

    /// Spatial latent grid height (`H_lr / 4`).
    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Spatial latent grid width (`W_lr / 4`).
    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Working dtype of stored K/V bytes.
    #[inline]
    pub fn act_dtype(&self) -> DType {
        self.act_dtype
    }

    /// Borrow unrotated `(k_bytes, v_bytes)` for block `idx`.
    pub fn kv(&self, idx: usize) -> Result<(&[u8], &[u8])> {
        self.kv
            .get(idx)
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .ok_or_else(|| Error::Config(format!("FlashCondition missing block {idx}")))
    }
}

/// Previous decoded frame(s)' normalized, unrotated `(k_bytes, v_bytes)` per `FlashVSR` block
/// (`[B, frames * H * W, kv_heads, head_dim]`), empty at the start of every streaming window.
#[derive(Debug, Clone, Default)]
pub struct FlashHistory {
    kv: Vec<(Vec<u8>, Vec<u8>)>,
    frames: usize,
    height: usize,
    width: usize,
}

impl FlashHistory {
    /// Empty history used at the beginning of each streaming window.
    pub fn empty() -> Self {
        Self::default()
    }

    /// True when no prior video frame is stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.frames == 0 || self.kv.is_empty()
    }

    /// Number of historical frames stored (`0` or `1` in canonical `FlashVSR`).
    #[inline]
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Spatial grid `(height, width)` of stored history tokens.
    #[inline]
    pub fn grid(&self) -> (usize, usize) {
        (self.height, self.width)
    }

    /// Borrow unrotated `(k_bytes, v_bytes)` for block `idx`.
    pub fn kv(&self, idx: usize) -> Result<(&[u8], &[u8])> {
        self.kv
            .get(idx)
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .ok_or_else(|| Error::Config(format!("FlashHistory missing block {idx}")))
    }
}

/// Build `FlashVSR`'s 3D interleaved RoPE `(cos, sin)` tables (`spans = [16, 24, 24]`,
/// `theta = 10000.0`) for signed temporal frame indices `frames` (e.g. `[0]`, `[0, 0, -1, 0]`).
pub fn build_flash_rope_cos_sin(
    rope_spans: [usize; 3],
    theta: f64,
    height: usize,
    width: usize,
    frames: &[isize],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let frames_f32: Vec<f32> = frames.iter().map(|&t| t as f32).collect();
    compute_3d_grid_rope_cos_sin(rope_spans, theta, height, width, &frames_f32)
}

// ============================================================================
// Pure-Rust Keys Bicubic 4× + Direct PixelShuffle Residual Head
// ============================================================================

#[inline]
fn bicubic_keys_weight_f32(x: f32) -> f32 {
    let ax = x.abs();
    if ax <= 1.0 {
        ((1.25 * ax - 2.25) * ax) * ax + 1.0
    } else if ax < 2.0 {
        ((-0.75 * ax + 3.75) * ax - 6.0) * ax + 3.0
    } else {
        0.0
    }
}

/// Rayon-parallelized separable f32 bicubic resize (`align_corners = false`, Keys `a = -0.75`,
/// matching PyTorch `F.interpolate(..., mode="bicubic", align_corners=False)`).
pub(crate) fn resize_bicubic_chw_f32_par(
    src: &[f32],
    channels: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> Vec<f32> {
    let build_taps = |in_len: usize, out_len: usize| -> Vec<([usize; 4], [f32; 4])> {
        let max_i = (in_len - 1) as isize;
        (0..out_len)
            .map(|o| {
                let s = ((o as f32) + 0.5) * (in_len as f32) / (out_len as f32) - 0.5;
                let base = s.floor() as isize;
                let t = s - (base as f32);
                let idx = [
                    (base - 1).clamp(0, max_i) as usize,
                    base.clamp(0, max_i) as usize,
                    (base + 1).clamp(0, max_i) as usize,
                    (base + 2).clamp(0, max_i) as usize,
                ];
                let w = [
                    bicubic_keys_weight_f32(t + 1.0),
                    bicubic_keys_weight_f32(t),
                    bicubic_keys_weight_f32(1.0 - t),
                    bicubic_keys_weight_f32(2.0 - t),
                ];
                (idx, w)
            })
            .collect()
    };
    let x_taps = build_taps(in_w, out_w);
    let y_taps = build_taps(in_h, out_h);

    let in_plane = in_h * in_w;
    let tmp_plane = in_h * out_w;
    let mut tmp = vec![0.0_f32; channels * tmp_plane];
    tmp.par_chunks_mut(out_w)
        .enumerate()
        .for_each(|(global_row, dst_row)| {
            let c = global_row / in_h;
            let y = global_row % in_h;
            let src_row = &src[c * in_plane + y * in_w..c * in_plane + (y + 1) * in_w];
            for (ox, slot) in dst_row.iter_mut().enumerate() {
                let (ix, wx) = x_taps[ox];
                *slot = src_row[ix[0]] * wx[0]
                    + src_row[ix[1]] * wx[1]
                    + src_row[ix[2]] * wx[2]
                    + src_row[ix[3]] * wx[3];
            }
        });

    let out_plane = out_h * out_w;
    let mut out = vec![0.0_f32; channels * out_plane];
    out.par_chunks_mut(out_w)
        .enumerate()
        .for_each(|(global_row, dst_row)| {
            let c = global_row / out_h;
            let oy = global_row % out_h;
            let (iy, wy) = y_taps[oy];
            let base = c * tmp_plane;
            let r0 = &tmp[base + iy[0] * out_w..base + (iy[0] + 1) * out_w];
            let r1 = &tmp[base + iy[1] * out_w..base + (iy[1] + 1) * out_w];
            let r2 = &tmp[base + iy[2] * out_w..base + (iy[2] + 1) * out_w];
            let r3 = &tmp[base + iy[3] * out_w..base + (iy[3] + 1) * out_w];
            for (ox, slot) in dst_row.iter_mut().enumerate() {
                *slot = r0[ox] * wy[0] + r1[ox] * wy[1] + r2[ox] * wy[2] + r3[ox] * wy[3];
            }
        });
    out
}

/// Directly pixel-shuffle `res_tok_f32` (`[B, th*tw, 3 * shuffle^2]`) and add to bicubic 4×
/// of `frame_f32` (`[B, 3, h, w]`), returning `[B, 3, h * scale, w * scale]` NCHW FP32.
#[allow(clippy::too_many_arguments)]
fn fuse_bicubic_and_residual_shuffle_f32(
    frame_f32: &[f32],
    res_tok_f32: &[f32],
    batch: usize,
    h: usize,
    w: usize,
    th: usize,
    tw: usize,
    scale: usize,
    shuffle: usize,
) -> Vec<f32> {
    let out_h = h * scale;
    let out_w = w * scale;
    let res_channels = 3 * shuffle * shuffle;
    let in_frame_elems = 3 * h * w;
    let out_frame_elems = 3 * out_h * out_w;
    let mut out = vec![0.0_f32; batch * out_frame_elems];

    for b in 0..batch {
        let f_in = &frame_f32[b * in_frame_elems..(b + 1) * in_frame_elems];
        let mut bicubic = resize_bicubic_chw_f32_par(f_in, 3, h, w, out_h, out_w);
        let tok_base_b = b * th * tw * res_channels;
        for c in 0..3 {
            let plane_off = c * out_h * out_w;
            let ch_off = c * shuffle * shuffle;
            for ty in 0..th {
                for tx in 0..tw {
                    let tok = &res_tok_f32
                        [tok_base_b + (ty * tw + tx) * res_channels + ch_off..];
                    for dy in 0..shuffle {
                        let oy = ty * shuffle + dy;
                        let dst_row = plane_off + oy * out_w + tx * shuffle;
                        let src_row = dy * shuffle;
                        for dx in 0..shuffle {
                            bicubic[dst_row + dx] += tok[src_row + dx];
                        }
                    }
                }
            }
        }
        out[b * out_frame_elems..(b + 1) * out_frame_elems].copy_from_slice(&bicubic);
    }
    out
}

// ============================================================================
// Pure `strassen::author::Net` Subgraphs (100% Inside `cuda_bind.rs`)
// ============================================================================

/// `lr_encoder` conv stack (`layers.{0, 2, 4}` with `silu` + `layers.6` 1×1 conv, NCHW).
pub fn record_flash_lr_conv_graph(
    cfg: &FlashVsrConfig,
    batch: usize,
    h: usize,
    w: usize,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let [c0, c1, c2] = cfg.encoder_channels;
    let descs = [(
        "frame",
        TensorDesc::new(vec![batch, 3, h, w], act_dtype, Layout::Nchw),
    )];
    Net::record(&descs, resolver, |net, ins| {
        let layers = net.sub("lr_encoder").sub("layers");
        let h0 = layers.silu(layers.conv2d("0", ins[0], c0, [3, 3], [2, 2], [1, 1])?)?;
        let h2 = layers.silu(layers.conv2d("2", h0, c1, [3, 3], [2, 2], [1, 1])?)?;
        let h4 = layers.silu(layers.conv2d("4", h2, c2, [3, 3], [1, 1], [1, 1])?)?;
        layers.conv2d("6", h4, cfg.dim, [1, 1], [1, 1], [0, 0])
    })
}

/// `condition_encoder.projection` (1×1 conv NCHW).
pub fn record_flash_cond_conv_graph(
    cfg: &FlashVsrConfig,
    batch: usize,
    h: usize,
    w: usize,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [(
        "latent",
        TensorDesc::new(vec![batch, cfg.condition_channels, h, w], act_dtype, Layout::Nchw),
    )];
    Net::record(&descs, resolver, |net, ins| {
        net.sub("condition_encoder")
            .conv2d("projection", ins[0], cfg.dim, [1, 1], [1, 1], [0, 0])
    })
}

/// Core computation of one `FlashBlock` (`backbone.blocks.{idx}`).
#[allow(clippy::too_many_arguments)]
fn flash_block_core<'p>(
    blk: &Net<'p>,
    cfg: &FlashVsrConfig,
    x: Value<'p>,
    is_condition: bool,
    decode_kv: Option<(Value<'p>, Value<'p>, Value<'p>, Value<'p>, Option<(Value<'p>, Value<'p>)>)>,
    q_cos: Value<'p>,
    q_sin: Value<'p>,
    k_cos: Value<'p>,
    k_sin: Value<'p>,
    h: usize,
    w: usize,
    windows: &[SpatialWindow],
    next_hist_frames: usize,
    use_macro_tiling: bool,
) -> AuthorResult<(Value<'p>, Option<(Value<'p>, Value<'p>)>)> {
    let shape = blk.shape(x)?;
    let (b, n, dim) = (shape[0], shape[1], shape[2]);
    let kv_dim = cfg.kv_dim().map_err(|e| AuthorError::InvalidOp {
        op: "flash_block".to_owned(),
        detail: e.to_string(),
    })?;

    let h_norm = blk.rms_norm_weighted("attention_norm", x, cfg.norm_eps)?;
    let a = blk.sub("attention");
    let q = a.reshape(
        a.linear_bias("query", h_norm, dim)?,
        [b, n, cfg.heads, cfg.head_dim],
    )?;
    let (k_name, v_name) = if is_condition {
        ("condition_key", "condition_value")
    } else {
        ("key", "value")
    };
    let k_raw = a.reshape(
        a.linear_bias(k_name, h_norm, kv_dim)?,
        [b, n, cfg.kv_heads, cfg.head_dim],
    )?;
    let v_raw = a.reshape(
        a.linear_bias(v_name, h_norm, kv_dim)?,
        [b, n, cfg.kv_heads, cfg.head_dim],
    )?;
    let k_cur = a.rms_norm_weighted("key_norm", k_raw, cfg.norm_eps)?;
    let v_cur = a.rms_norm_weighted("value_norm", v_raw, cfg.norm_eps)?;

    let (saved_kv, k_all_unrot, v_all) = if is_condition {
        (Some((k_cur, v_cur)), k_cur, v_cur)
    } else {
        let (sk, sv, ek, ev, hist_opt) = decode_kv.ok_or_else(|| AuthorError::InvalidOp {
            op: "flash_block".to_owned(),
            detail: "video decode block missing endpoint condition K/V".to_owned(),
        })?;
        let (k_vid, v_vid) = match hist_opt {
            Some((hk, hv)) => (a.concat(&[hk, k_cur], 1)?, a.concat(&[hv, v_cur], 1)?),
            None => (k_cur, v_cur),
        };
        let next_hist = if next_hist_frames > 0 {
            let keep_tokens = next_hist_frames * n;
            let vid_len = a.shape(k_vid)?[1];
            let start_tok = vid_len - keep_tokens;
            let kh = if start_tok == 0 && keep_tokens == vid_len {
                k_vid
            } else {
                a.slice(k_vid, 1, start_tok, keep_tokens)?
            };
            let vh = if start_tok == 0 && keep_tokens == vid_len {
                v_vid
            } else {
                a.slice(v_vid, 1, start_tok, keep_tokens)?
            };
            Some((kh, vh))
        } else {
            None
        };
        let k_all = a.concat(&[sk, ek, k_vid], 1)?;
        let v_all = a.concat(&[sv, ev, v_vid], 1)?;
        (next_hist, k_all, v_all)
    };

    let q_rot = a.rope(q, q_cos, q_sin, true, cfg.rope_theta as f32)?;
    let k_rot = a.rope(k_all_unrot, k_cos, k_sin, true, cfg.rope_theta as f32)?;
    let y = local_attention_net(&a, q_rot, k_rot, v_all, h, w, windows, use_macro_tiling)?;
    let attn_out = a.linear_bias("output", a.reshape(y, [b, n, dim])?, dim)?;
    let x = blk.add(x, attn_out)?;

    let ff_in = blk.rms_norm_weighted("feed_forward_norm", x, cfg.norm_eps)?;
    let ff = blk.sub("feed_forward");
    let gu = ff.linear("gate_up_proj", ff_in, 2 * cfg.hidden)?;
    let gate = ff.slice(gu, 2, 0, cfg.hidden)?;
    let up = ff.slice(gu, 2, cfg.hidden, cfg.hidden)?;
    let act = ff.silu_mul(gate, up)?;
    let ff_out = ff.linear("down", act, dim)?;
    let x_next = blk.add(x, ff_out)?;
    Ok((x_next, saved_kv))
}

/// Record ONE multi-output `OpGraph` priming `condition_encoder.norm` + `condition_type_embedding`
/// + ALL `depth` (`10`) `FlashBlock`s, returning `[k_0, v_0, ..., k_{D-1}, v_{D-1}]`.
#[allow(clippy::too_many_arguments)]
pub fn record_flash_condition_blocks_graph(
    cfg: &FlashVsrConfig,
    batch: usize,
    h: usize,
    w: usize,
    act_dtype: DType,
    use_macro_tiling: bool,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let n = h * w;
    let half_hd = cfg.head_dim / 2;
    let descs = [
        ("proj_nhwc", TensorDesc::contiguous(vec![batch, n, cfg.dim], act_dtype)),
        ("cond_type_emb", TensorDesc::contiguous(vec![1, cfg.dim], act_dtype)),
        ("cos", TensorDesc::contiguous(vec![n, half_hd], DType::F32)),
        ("sin", TensorDesc::contiguous(vec![n, half_hd], DType::F32)),
    ];
    let windows = [cfg.cond_window];
    Net::record_multi(&descs, resolver, |net, ins| {
        let normed = net
            .sub("condition_encoder")
            .rms_norm_weighted("norm", ins[0], cfg.norm_eps)?;
        let type_b = broadcast_1d_to_bnd(net, ins[1], batch, n)?;
        let mut x = net.add(normed, type_b)?;
        let mut outs = Vec::with_capacity(cfg.depth * 2);
        for idx in 0..cfg.depth {
            let cur_x = x;
            let (next_x, saved) = net.block(idx, "backbone.blocks", |blk| {
                flash_block_core(
                    blk, cfg, cur_x, true, None, ins[2], ins[3], ins[2], ins[3], h, w, &windows, 0,
                    use_macro_tiling,
                )
            })?;
            x = next_x;
            let (k, v) = saved.expect("condition block saves k,v");
            outs.push(k);
            outs.push(v);
        }
        Ok(outs)
    })
}

/// Record ONE multi-output `OpGraph` decoding `lr_encoder.norm` + `video_type_embedding` +
/// ALL `depth` (`10`) `FlashBlock`s + `spatial_head` + `residual_projection`, returning
/// `[res_tok, next_hist_k_0, next_hist_v_0, ...]`.
#[allow(clippy::too_many_arguments)]
pub fn record_flash_decode_blocks_and_head_graph(
    cfg: &FlashVsrConfig,
    batch: usize,
    th: usize,
    tw: usize,
    hist_frames: usize,
    act_dtype: DType,
    use_macro_tiling: bool,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let n = th * tw;
    let half_hd = cfg.head_dim / 2;
    let total_planes = 2 + hist_frames + 1;
    let next_hist_frames = (hist_frames + 1).min(cfg.history_frames);
    let res_channels = cfg.residual_out_channels().map_err(|e| AuthorError::InvalidOp {
        op: "flash_decode".to_owned(),
        detail: e.to_string(),
    })?;

    let mut windows = Vec::with_capacity(total_planes);
    windows.push(cfg.cond_window);
    windows.push(cfg.cond_window);
    for _ in 0..=hist_frames {
        windows.push(cfg.video_window);
    }

    let mut descs = vec![
        ("lr_nhwc", TensorDesc::contiguous(vec![batch, n, cfg.dim], act_dtype)),
        ("vid_type_emb", TensorDesc::contiguous(vec![1, cfg.dim], act_dtype)),
        ("q_cos", TensorDesc::contiguous(vec![n, half_hd], DType::F32)),
        ("q_sin", TensorDesc::contiguous(vec![n, half_hd], DType::F32)),
        ("k_cos", TensorDesc::contiguous(vec![total_planes * n, half_hd], DType::F32)),
        ("k_sin", TensorDesc::contiguous(vec![total_planes * n, half_hd], DType::F32)),
    ];
    for _ in 0..cfg.depth {
        descs.push((
            "start_k",
            TensorDesc::contiguous(vec![batch, n, cfg.kv_heads, cfg.head_dim], act_dtype),
        ));
        descs.push((
            "start_v",
            TensorDesc::contiguous(vec![batch, n, cfg.kv_heads, cfg.head_dim], act_dtype),
        ));
        descs.push((
            "end_k",
            TensorDesc::contiguous(vec![batch, n, cfg.kv_heads, cfg.head_dim], act_dtype),
        ));
        descs.push((
            "end_v",
            TensorDesc::contiguous(vec![batch, n, cfg.kv_heads, cfg.head_dim], act_dtype),
        ));
        if hist_frames > 0 {
            descs.push((
                "hist_k",
                TensorDesc::contiguous(
                    vec![batch, hist_frames * n, cfg.kv_heads, cfg.head_dim],
                    act_dtype,
                ),
            ));
            descs.push((
                "hist_v",
                TensorDesc::contiguous(
                    vec![batch, hist_frames * n, cfg.kv_heads, cfg.head_dim],
                    act_dtype,
                ),
            ));
        }
    }

    let per_block_ins = if hist_frames > 0 { 6 } else { 4 };
    Net::record_multi(&descs, resolver, |net, ins| {
        let normed = net
            .sub("lr_encoder")
            .rms_norm_weighted("norm", ins[0], cfg.norm_eps)?;
        let type_b = broadcast_1d_to_bnd(net, ins[1], batch, n)?;
        let mut x = net.add(normed, type_b)?;
        let mut hist_outs = Vec::with_capacity(if next_hist_frames > 0 {
            cfg.depth * 2
        } else {
            0
        });

        for idx in 0..cfg.depth {
            let base = 6 + idx * per_block_ins;
            let hist_opt = if hist_frames > 0 {
                Some((ins[base + 4], ins[base + 5]))
            } else {
                None
            };
            let cur_x = x;
            let (next_x, saved_hist) = net.block(idx, "backbone.blocks", |blk| {
                flash_block_core(
                    blk,
                    cfg,
                    cur_x,
                    false,
                    Some((ins[base], ins[base + 1], ins[base + 2], ins[base + 3], hist_opt)),
                    ins[2],
                    ins[3],
                    ins[4],
                    ins[5],
                    th,
                    tw,
                    &windows,
                    next_hist_frames,
                    use_macro_tiling,
                )
            })?;
            x = next_x;
            if let Some((hk, hv)) = saved_hist {
                hist_outs.push(hk);
                hist_outs.push(hv);
            }
        }

        let sp = net.silu(
            net.sub("spatial_head")
                .linear_bias("0", x, cfg.spatial_head_dim)?,
        )?;
        let res_tok = net.linear_bias("residual_projection", sp, res_channels)?;
        let mut outs = Vec::with_capacity(1 + hist_outs.len());
        outs.push(res_tok);
        outs.extend(hist_outs);
        Ok(outs)
    })
}

/// Per-block fallback graph for `FlashVSR::condition` under tight VRAM caps.
#[allow(clippy::too_many_arguments)]
fn record_flash_cond_single_block_graph(
    cfg: &FlashVsrConfig,
    block_idx: usize,
    batch: usize,
    h: usize,
    w: usize,
    act_dtype: DType,
    use_macro_tiling: bool,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let n = h * w;
    let half_hd = cfg.head_dim / 2;
    let windows = [cfg.cond_window];
    let mut descs = vec![
        ("x", TensorDesc::contiguous(vec![batch, n, cfg.dim], act_dtype)),
        ("cos", TensorDesc::contiguous(vec![n, half_hd], DType::F32)),
        ("sin", TensorDesc::contiguous(vec![n, half_hd], DType::F32)),
    ];
    if block_idx == 0 {
        descs.push(("cond_type_emb", TensorDesc::contiguous(vec![1, cfg.dim], act_dtype)));
    }
    Net::record_multi(&descs, resolver, |net, ins| {
        let x0 = if block_idx == 0 {
            let normed = net
                .sub("condition_encoder")
                .rms_norm_weighted("norm", ins[0], cfg.norm_eps)?;
            let tb = broadcast_1d_to_bnd(net, ins[3], batch, n)?;
            net.add(normed, tb)?
        } else {
            ins[0]
        };
        let (x_next, saved) = net.block(block_idx, "backbone.blocks", |blk| {
            flash_block_core(
                blk, cfg, x0, true, None, ins[1], ins[2], ins[1], ins[2], h, w, &windows, 0,
                use_macro_tiling,
            )
        })?;
        let (k, v) = saved.expect("condition block saves k,v");
        Ok(vec![x_next, k, v])
    })
}

/// Per-block fallback graph for `FlashVSR::decode` under tight VRAM caps.
#[allow(clippy::too_many_arguments)]
fn record_flash_decode_single_block_graph(
    cfg: &FlashVsrConfig,
    block_idx: usize,
    batch: usize,
    th: usize,
    tw: usize,
    hist_frames: usize,
    act_dtype: DType,
    use_macro_tiling: bool,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let n = th * tw;
    let half_hd = cfg.head_dim / 2;
    let total_planes = 2 + hist_frames + 1;
    let next_hist_frames = (hist_frames + 1).min(cfg.history_frames);
    let mut windows = Vec::with_capacity(total_planes);
    windows.push(cfg.cond_window);
    windows.push(cfg.cond_window);
    for _ in 0..=hist_frames {
        windows.push(cfg.video_window);
    }

    let mut descs = vec![
        ("x", TensorDesc::contiguous(vec![batch, n, cfg.dim], act_dtype)),
        ("q_cos", TensorDesc::contiguous(vec![n, half_hd], DType::F32)),
        ("q_sin", TensorDesc::contiguous(vec![n, half_hd], DType::F32)),
        ("k_cos", TensorDesc::contiguous(vec![total_planes * n, half_hd], DType::F32)),
        ("k_sin", TensorDesc::contiguous(vec![total_planes * n, half_hd], DType::F32)),
        ("sk", TensorDesc::contiguous(vec![batch, n, cfg.kv_heads, cfg.head_dim], act_dtype)),
        ("sv", TensorDesc::contiguous(vec![batch, n, cfg.kv_heads, cfg.head_dim], act_dtype)),
        ("ek", TensorDesc::contiguous(vec![batch, n, cfg.kv_heads, cfg.head_dim], act_dtype)),
        ("ev", TensorDesc::contiguous(vec![batch, n, cfg.kv_heads, cfg.head_dim], act_dtype)),
    ];
    if hist_frames > 0 {
        descs.push((
            "hk",
            TensorDesc::contiguous(vec![batch, hist_frames * n, cfg.kv_heads, cfg.head_dim], act_dtype),
        ));
        descs.push((
            "hv",
            TensorDesc::contiguous(vec![batch, hist_frames * n, cfg.kv_heads, cfg.head_dim], act_dtype),
        ));
    }
    if block_idx == 0 {
        descs.push(("vid_type_emb", TensorDesc::contiguous(vec![1, cfg.dim], act_dtype)));
    }
    Net::record_multi(&descs, resolver, |net, ins| {
        let mut cursor = 9usize;
        let hist_opt = if hist_frames > 0 {
            let pair = Some((ins[cursor], ins[cursor + 1]));
            cursor += 2;
            pair
        } else {
            None
        };
        let x0 = if block_idx == 0 {
            let normed = net
                .sub("lr_encoder")
                .rms_norm_weighted("norm", ins[0], cfg.norm_eps)?;
            let tb = broadcast_1d_to_bnd(net, ins[cursor], batch, n)?;
            net.add(normed, tb)?
        } else {
            ins[0]
        };
        let (x_next, saved) = net.block(block_idx, "backbone.blocks", |blk| {
            flash_block_core(
                blk,
                cfg,
                x0,
                false,
                Some((ins[5], ins[6], ins[7], ins[8], hist_opt)),
                ins[1],
                ins[2],
                ins[3],
                ins[4],
                th,
                tw,
                &windows,
                next_hist_frames,
                use_macro_tiling,
            )
        })?;
        let mut outs = vec![x_next];
        if let Some((hk, hv)) = saved {
            outs.push(hk);
            outs.push(hv);
        }
        Ok(outs)
    })
}

fn record_flash_head_graph(
    cfg: &FlashVsrConfig,
    batch: usize,
    n: usize,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let res_channels = cfg.residual_out_channels().map_err(|e| AuthorError::InvalidOp {
        op: "flash_head".to_owned(),
        detail: e.to_string(),
    })?;
    let descs = [("x", TensorDesc::contiguous(vec![batch, n, cfg.dim], act_dtype))];
    Net::record(&descs, resolver, |net, ins| {
        let sp = net.silu(
            net.sub("spatial_head")
                .linear_bias("0", ins[0], cfg.spatial_head_dim)?,
        )?;
        net.linear_bias("residual_projection", sp, res_channels)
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

/// Derive the exact `(shared_tensors, per_block_tensors)` (`20` shared + `10 × 18` = `200` tensors)
/// directly from our single-source-of-truth `strassen::author::Net` recordings.
#[allow(clippy::type_complexity)]
pub fn derive_flash_manifest_from_author_forward(
    cfg: &FlashVsrConfig,
) -> Result<(Vec<(String, Vec<usize>)>, Vec<Vec<(String, Vec<usize>)>>)> {
    cfg.validate()?;
    let probe = ManifestProbeResolver;
    let res_channels = cfg.residual_out_channels()?;

    let g_lr = record_flash_lr_conv_graph(cfg, 1, 8, 8, DType::Bf16, &probe)
        .map_err(map_author_err)?;
    let g_cc = record_flash_cond_conv_graph(cfg, 1, 2, 2, DType::Bf16, &probe)
        .map_err(map_author_err)?;
    let g_cond = record_flash_condition_blocks_graph(cfg, 1, 2, 2, DType::Bf16, false, &probe)
        .map_err(map_author_err)?;
    let g_dec = record_flash_decode_blocks_and_head_graph(cfg, 1, 2, 2, 0, DType::Bf16, false, &probe)
        .map_err(map_author_err)?;

    let mut shared: Vec<(String, Vec<usize>)> = Vec::new();
    let mut blocks: Vec<Vec<(String, Vec<usize>)>> = vec![Vec::new(); cfg.depth];
    let mut seen: BTreeSet<String> = BTreeSet::new();

    let mut push_key = |key: &str, shape: Vec<usize>| {
        if !seen.insert(key.to_owned()) {
            return;
        }
        if let Some(rest) = key.strip_prefix("backbone.blocks.")
            && let Some((idx_str, _)) = rest.split_once('.')
            && let Ok(idx) = idx_str.parse::<usize>()
            && idx < cfg.depth
        {
            blocks[idx].push((key.to_owned(), shape));
        } else {
            shared.push((key.to_owned(), shape));
        }
    };

    for graph in [&g_lr, &g_cc, &g_cond, &g_dec] {
        for node in &graph.nodes {
            match &node.op {
                OpKind::Linear {
                    in_features,
                    out_features,
                    weight,
                    bias,
                } => {
                    push_key(&weight.key, vec![*out_features, *in_features]);
                    if let Some(b) = bias {
                        push_key(&b.key, vec![*out_features]);
                    }
                }
                OpKind::Conv2d {
                    in_channels,
                    out_channels,
                    kernel,
                    groups,
                    weight,
                    bias,
                    ..
                } => {
                    push_key(
                        &weight.key,
                        vec![*out_channels, in_channels / groups, kernel[0], kernel[1]],
                    );
                    if let Some(b) = bias {
                        push_key(&b.key, vec![*out_channels]);
                    }
                }
                OpKind::RmsNorm {
                    weight: Some(w), ..
                } => {
                    let dim = graph
                        .value_desc(node.inputs[0])
                        .and_then(|d| d.shape.last().copied())
                        .unwrap_or(0);
                    push_key(&w.key, vec![dim]);
                }
                _ => {}
            }
        }
    }

    // Host-passed type embeddings and training-only direct-RGB head (exact 200/200 bijection).
    push_key("video_type_embedding", vec![1, 1, cfg.dim]);
    push_key("condition_type_embedding", vec![1, 1, cfg.dim]);
    push_key(
        "condition_rgb_projection.weight",
        vec![res_channels, cfg.spatial_head_dim],
    );
    push_key("condition_rgb_projection.bias", vec![res_channels]);

    Ok((shared, blocks))
}

// ============================================================================
// Unified On-Demand Checkpoint / In-Memory Weight Source & `FlashVsr` Runner
// ============================================================================

enum FlashBaseStore {
    Checkpoint {
        checkpoint: Arc<Checkpoint>,
        component: String,
        dtypes: BTreeMap<String, DType>,
    },
    Memory(BTreeMap<String, Vec<u8>>),
    Synthetic {
        shapes: BTreeMap<String, Vec<usize>>,
        indices: BTreeMap<String, usize>,
        seed: u64,
    },
}

struct FlashWeightSource {
    store: FlashBaseStore,
    target_dtype: DType,
}

impl WeightByteSource for FlashWeightSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        match &self.store {
            FlashBaseStore::Checkpoint {
                checkpoint,
                component,
                dtypes,
            } => {
                let raw = checkpoint.read(component, key).map_err(|e| ExecError::Backend {
                    context: format!("checkpoint.read({component}/{key})"),
                    detail: e.to_string(),
                })?;
                let src_dt = dtypes.get(key).copied().unwrap_or(DType::Bf16);
                if src_dt == self.target_dtype {
                    Ok(raw)
                } else {
                    let vals = decode_f32_slice(&raw, src_dt).map_err(|e| ExecError::Backend {
                        context: format!("flash decode {key}"),
                        detail: e.to_string(),
                    })?;
                    encode_f32_slice(&vals, self.target_dtype).map_err(|e| ExecError::Backend {
                        context: format!("flash encode {key}"),
                        detail: e.to_string(),
                    })
                }
            }
            FlashBaseStore::Memory(map) => {
                let raw = map.get(key).ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?;
                Ok(raw.clone())
            }
            FlashBaseStore::Synthetic {
                shapes,
                indices,
                seed,
            } => {
                let shape = shapes.get(key).ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?;
                let t_idx = indices.get(key).copied().unwrap_or(0);
                let numel: usize = shape.iter().product();
                let vals = synthetic_flash_values(key, t_idx, numel, *seed);
                encode_f32_slice(&vals, self.target_dtype).map_err(|e| ExecError::Backend {
                    context: format!("flash synthetic {key}"),
                    detail: e.to_string(),
                })
            }
        }
    }
}

fn synthetic_flash_values(key: &str, t_idx: usize, numel: usize, seed: u64) -> Vec<f32> {
    let is_norm = key.ends_with("_norm.weight") || key.ends_with(".norm.weight");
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

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum FlashPlanKey {
    LrConv {
        batch: usize,
        h: usize,
        w: usize,
    },
    CondConv {
        batch: usize,
        h: usize,
        w: usize,
    },
    ConditionAll {
        batch: usize,
        h: usize,
        w: usize,
    },
    ConditionBlock {
        block_idx: usize,
        batch: usize,
        h: usize,
        w: usize,
    },
    DecodeAll {
        batch: usize,
        th: usize,
        tw: usize,
        hist_frames: usize,
    },
    DecodeBlock {
        block_idx: usize,
        batch: usize,
        th: usize,
        tw: usize,
        hist_frames: usize,
    },
    Head {
        batch: usize,
        n: usize,
    },
}

#[derive(Clone, Copy)]
enum FlashBackendSlot {
    Decode,
    Condition,
    Aux,
}

impl FlashPlanKey {
    fn backend_slot(&self) -> FlashBackendSlot {
        match self {
            Self::DecodeAll { .. } | Self::DecodeBlock { .. } | Self::Head { .. } => {
                FlashBackendSlot::Decode
            }
            Self::ConditionAll { .. } | Self::ConditionBlock { .. } => FlashBackendSlot::Condition,
            Self::LrConv { .. } | Self::CondConv { .. } => FlashBackendSlot::Aux,
        }
    }
}

/// Complete 200-tensor `FlashVSR` streaming decoder backed by `strassen::exec::CudaExecBackend` +
/// `OomStepDownRunner` + cached `PlanLadder`s.
pub struct FlashVsr {
    pub config: FlashVsrConfig,
    act_dtype: DType,
    use_macro_tiling: bool,
    hw_budget: HardwareBudget,
    resolver: MemoryWeightResolver,
    /// Dedicated backend for video-frame decoding (`DecodeAll` / `DecodeBlock` / `Head`) so
    /// pinned decoder weights stay 100% resident across all frames and warm invokes.
    decode_backend: CudaExecBackend,
    /// Separate backend for keyframe conditioning (`ConditionAll` / `ConditionBlock`) so
    /// priming new window endpoints never evicts `decode_backend`'s pinned weights.
    cond_backend: CudaExecBackend,
    /// Separate backend for lightweight conv encoders (`LrConv` / `CondConv`).
    aux_backend: CudaExecBackend,
    plan_cache: HashMap<FlashPlanKey, (OpGraph, PlanLadder)>,
    video_type_emb_bytes: Vec<u8>,
    cond_type_emb_bytes: Vec<u8>,
    last_residency_modes: Vec<ResidencyMode>,
    last_step_downs: usize,
    plan_cache_hits: u64,
    plan_cache_misses: u64,
}

impl std::fmt::Debug for FlashVsr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlashVsr")
            .field("config", &self.config)
            .field("act_dtype", &self.act_dtype)
            .field("cached_plans", &self.plan_cache.len())
            .finish()
    }
}

impl FlashVsr {
    /// Load `FlashVSR` via a `WeightLoader` (exact 200 tensors in 1 pinned `flash_shared` +
    /// 10 `backbone.blocks.{i}` groups).
    pub fn load(loader: &WeightLoader, config: &FlashVsrConfig) -> Result<Self> {
        let engine = Engine::cpu(SmArch::Sm120);
        Self::load_on_engine(engine, loader, config, DType::F32)
    }

    /// Load `FlashVSR` bound to a concrete [`Engine`] and working activation `act_dtype`.
    pub fn load_on_engine(
        engine: Arc<Engine>,
        loader: &WeightLoader,
        config: &FlashVsrConfig,
        act_dtype: DType,
    ) -> Result<Self> {
        config.validate()?;
        let (shared_list, blocks_list) = derive_flash_manifest_from_author_forward(config)?;

        let mut all_shapes: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut all_indices: BTreeMap<String, usize> = BTreeMap::new();
        let mut host_map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        let mut has_any_host = false;
        let mut t_counter = 0usize;

        let shared_reg = loader.pinned_group("flash_shared", |l| {
            let mut out = Vec::with_capacity(shared_list.len());
            for (key, shape) in &shared_list {
                let wt = l.tensor_dtype(key, shape.as_slice(), DType::Bf16)?;
                out.push((key.clone(), shape.clone(), wt));
            }
            Ok(out)
        })?;
        for (key, shape, wt) in shared_reg.iter() {
            all_shapes.insert(key.clone(), shape.clone());
            all_indices.insert(key.clone(), t_counter);
            t_counter += 1;
            if let Some(vals) = wt.host_f32() {
                has_any_host = true;
                host_map.insert(
                    key.clone(),
                    encode_f32_slice(&vals, act_dtype).map_err(map_author_err)?,
                );
            }
        }

        let blocks_reg = loader.streamed_blocks(
            config.depth,
            |i| format!("backbone.blocks.{i}"),
            |i, l| {
                let mut out = Vec::with_capacity(blocks_list[i].len());
                for (key, shape) in &blocks_list[i] {
                    let wt = l.tensor_dtype(key, shape.as_slice(), DType::Bf16)?;
                    out.push((key.clone(), shape.clone(), wt));
                }
                Ok(out)
            },
        )?;
        for i in 0..blocks_reg.len() {
            let blk_vec = blocks_reg.get(i).expect("registered flash block");
            for (key, shape, wt) in blk_vec {
                all_shapes.insert(key.clone(), shape.clone());
                all_indices.insert(key.clone(), t_counter);
                t_counter += 1;
                if let Some(vals) = wt.host_f32() {
                    has_any_host = true;
                    host_map.insert(
                        key.clone(),
                        encode_f32_slice(&vals, act_dtype).map_err(map_author_err)?,
                    );
                }
            }
        }

        let synth_seed = loader.synthetic_seed().unwrap_or(0);
        let store = if has_any_host {
            for (key, shape) in &all_shapes {
                if !host_map.contains_key(key) {
                    let idx = all_indices.get(key).copied().unwrap_or(0);
                    let vals = synthetic_flash_values(key, idx, shape.iter().product(), synth_seed);
                    host_map.insert(
                        key.clone(),
                        encode_f32_slice(&vals, act_dtype).map_err(map_author_err)?,
                    );
                }
            }
            FlashBaseStore::Memory(host_map)
        } else {
            FlashBaseStore::Synthetic {
                shapes: all_shapes.clone(),
                indices: all_indices,
                seed: synth_seed,
            }
        };

        Self::from_store(engine, config.clone(), all_shapes, store, act_dtype)
    }

    /// Load directly from a live TensorFS [`Checkpoint`] component (`"flash"`).
    pub fn from_checkpoint(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        act_dtype: DType,
    ) -> Result<Self> {
        let comp = checkpoint
            .component(component)
            .map_err(|e| Error::Weights(format!("checkpoint missing `{component}` component: {e}")))?;
        let config = FlashVsrConfig::from_component(comp)?;
        let (shared_list, blocks_list) = derive_flash_manifest_from_author_forward(&config)?;

        let mut dtypes = BTreeMap::new();
        for t in &comp.tensors {
            let dt = match t.dtype {
                CozyDtype::F32 => DType::F32,
                CozyDtype::F16 => DType::Fp16,
                _ => DType::Bf16,
            };
            dtypes.insert(t.key.clone(), dt);
        }

        let mut shapes = BTreeMap::new();
        for (k, s) in shared_list
            .into_iter()
            .chain(blocks_list.into_iter().flatten())
        {
            if !dtypes.contains_key(&k) {
                return Err(Error::Weights(format!(
                    "FlashVSR component `{component}` missing required tensor `{k}`"
                )));
            }
            shapes.insert(k, s);
        }

        let store = FlashBaseStore::Checkpoint {
            checkpoint,
            component: component.to_owned(),
            dtypes,
        };
        Self::from_store(engine, config, shapes, store, act_dtype)
    }

    /// Construct a deterministic synthetic `FlashVsr` instance for offline & parity testing.
    pub fn synthetic(
        engine: Arc<Engine>,
        config: &FlashVsrConfig,
        seed: u64,
        act_dtype: DType,
    ) -> Result<Self> {
        config.validate()?;
        let (shared_list, blocks_list) = derive_flash_manifest_from_author_forward(config)?;
        let mut shapes = BTreeMap::new();
        let mut indices = BTreeMap::new();
        for (idx, (k, s)) in shared_list
            .into_iter()
            .chain(blocks_list.into_iter().flatten())
            .enumerate()
        {
            shapes.insert(k.clone(), s);
            indices.insert(k, idx);
        }
        Self::from_store(
            engine,
            config.clone(),
            shapes.clone(),
            FlashBaseStore::Synthetic {
                shapes,
                indices,
                seed,
            },
            act_dtype,
        )
    }

    fn from_store(
        engine: Arc<Engine>,
        config: FlashVsrConfig,
        shapes: BTreeMap<String, Vec<usize>>,
        store: FlashBaseStore,
        act_dtype: DType,
    ) -> Result<Self> {
        let encoding = encoding_for_dtype(act_dtype)?;
        let mut resolver = MemoryWeightResolver::new();
        for (key, shape) in &shapes {
            resolver
                .insert_shaped(WeightSlot::DEFAULT, key, shape.clone(), encoding)
                .map_err(map_author_err)?;
        }

        let source = Arc::new(FlashWeightSource {
            store,
            target_dtype: act_dtype,
        });
        let video_type_emb_bytes = source
            .load_weight_bytes(WeightSlot::DEFAULT, "video_type_embedding")
            .map_err(map_exec_err)?;
        let cond_type_emb_bytes = source
            .load_weight_bytes(WeightSlot::DEFAULT, "condition_type_embedding")
            .map_err(map_exec_err)?;

        let use_macro_tiling = engine.is_cuda();
        let hw_budget = default_hw_budget(&engine, None);
        let mut decode_backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig {
                enable_cuda_graphs: use_macro_tiling,
                oom_limit_bytes: None,
            },
        );
        decode_backend.bind_weight_source(Arc::clone(&source) as Arc<dyn WeightByteSource>);
        let mut cond_backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig {
                enable_cuda_graphs: use_macro_tiling,
                oom_limit_bytes: None,
            },
        );
        cond_backend.bind_weight_source(Arc::clone(&source) as Arc<dyn WeightByteSource>);
        let mut aux_backend = CudaExecBackend::with_config(
            engine,
            LiveBackendConfig {
                enable_cuda_graphs: false,
                oom_limit_bytes: None,
            },
        );
        aux_backend.bind_weight_source(Arc::clone(&source) as Arc<dyn WeightByteSource>);

        Ok(Self {
            config,
            act_dtype,
            use_macro_tiling,
            hw_budget,
            resolver,
            decode_backend,
            cond_backend,
            aux_backend,
            plan_cache: HashMap::new(),
            video_type_emb_bytes,
            cond_type_emb_bytes,
            last_residency_modes: Vec::new(),
            last_step_downs: 0,
            plan_cache_hits: 0,
            plan_cache_misses: 0,
        })
    }

    pub fn build_resolver(&self) -> MemoryWeightResolver {
        self.resolver.clone()
    }

    pub fn with_hw_budget(mut self, hw_budget: HardwareBudget) -> Self {
        self.hw_budget = hw_budget;
        self.plan_cache.clear();
        self
    }

    pub fn set_oom_limit_bytes(&mut self, limit: Option<u64>) {
        self.decode_backend.config_mut().oom_limit_bytes = limit;
    }

    pub fn drain_ephemeral(&mut self) {
        self.decode_backend.drain_and_release_ephemeral();
        self.cond_backend.drain_and_release_ephemeral();
        self.aux_backend.drain_and_release_ephemeral();
    }

    pub fn backend_stats(&self) -> &LiveBackendStats {
        self.decode_backend.stats()
    }

    #[inline]
    pub fn last_residency_modes(&self) -> &[ResidencyMode] {
        &self.last_residency_modes
    }

    #[inline]
    pub fn last_step_downs(&self) -> usize {
        self.last_step_downs
    }

    #[inline]
    pub fn cached_plan_count(&self) -> usize {
        self.plan_cache.len()
    }

    #[inline]
    pub fn plan_cache_hits(&self) -> u64 {
        self.plan_cache_hits
    }

    #[inline]
    pub fn plan_cache_misses(&self) -> u64 {
        self.plan_cache_misses
    }

    #[inline]
    pub fn act_dtype(&self) -> DType {
        self.act_dtype
    }

    fn run_cached_multi(
        &mut self,
        key: FlashPlanKey,
        record_fn: impl FnOnce(&MemoryWeightResolver, DType) -> AuthorResult<OpGraph>,
        input_payloads: Vec<Vec<u8>>,
        allow_graph_capture: bool,
    ) -> std::result::Result<Vec<Vec<u8>>, FlashRunErr> {
        let slot = key.backend_slot();
        if self.plan_cache.contains_key(&key) {
            self.plan_cache_hits = self.plan_cache_hits.saturating_add(1);
        } else {
            self.plan_cache_misses = self.plan_cache_misses.saturating_add(1);
            let graph = record_fn(&self.resolver, self.act_dtype)
                .map_err(|e| FlashRunErr::Other(map_author_err(e)))?;
            let backend = match slot {
                FlashBackendSlot::Decode => &self.decode_backend,
                FlashBackendSlot::Condition => &self.cond_backend,
                FlashBackendSlot::Aux => &self.aux_backend,
            };
            let ladder =
                compile_plan_for(&graph, backend, &self.hw_budget).map_err(|e| match e {
                    PlanError::InfeasibleFloor { .. } => FlashRunErr::NeedPerBlock(map_plan_err(e)),
                    other => FlashRunErr::Other(map_plan_err(other)),
                })?;
            self.plan_cache.insert(key.clone(), (graph, ladder));
        }

        let (graph, ladder) = self.plan_cache.get(&key).expect("plan just cached");
        if graph.inputs.len() != input_payloads.len() {
            return Err(FlashRunErr::Other(Error::Config(format!(
                "FlashVSR graph input count mismatch: expected {}, got {}",
                graph.inputs.len(),
                input_payloads.len()
            ))));
        }
        let mut inputs: BTreeMap<ValId, Vec<u8>> = BTreeMap::new();
        for (&val_id, bytes) in graph.inputs.iter().zip(input_payloads.into_iter()) {
            inputs.insert(val_id, bytes);
        }

        let backend = match slot {
            FlashBackendSlot::Decode => &mut self.decode_backend,
            FlashBackendSlot::Condition => &mut self.cond_backend,
            FlashBackendSlot::Aux => &mut self.aux_backend,
        };
        let (exec_out, receipt) = execute_plan_with_stepdown(
            backend,
            graph,
            ladder,
            &inputs,
            allow_graph_capture,
        )
        .map_err(|e| match e {
            ExecError::LadderExhausted { .. } | ExecError::OutOfMemory { .. } => {
                FlashRunErr::NeedPerBlock(map_exec_err(e))
            }
            other => FlashRunErr::Other(map_exec_err(other)),
        })?;

        self.last_residency_modes.push(receipt.winning_mode);
        self.last_step_downs = self.last_step_downs.saturating_add(receipt.step_downs);
        let mut outs = Vec::with_capacity(graph.outputs.len());
        for &out_id in &graph.outputs {
            let bytes = exec_out.outputs.get(&out_id).cloned().ok_or_else(|| {
                FlashRunErr::Other(Error::Kernel(format!("FlashVSR missing output {out_id}")))
            })?;
            outs.push(bytes);
        }
        Ok(outs)
    }

    /// Prime one keyframe latent `[B, condition_channels, h, w]` through all `FlashVSR` blocks,
    /// returning its normalized, unrotated [`FlashCondition`] K/V pairs.
    pub fn condition(
        &mut self,
        latent_nchw_f32: &[f32],
        shape: [usize; 4],
    ) -> Result<FlashCondition> {
        let [batch, c, h, w] = shape;
        if batch == 0 || h == 0 || w == 0 {
            return Err(Error::Config(format!(
                "FlashVsr::condition requires positive batch/height/width, got {shape:?}"
            )));
        }
        if c != self.config.condition_channels {
            return Err(Error::Config(format!(
                "FlashVsr::condition latent channels {c} != configured {}",
                self.config.condition_channels
            )));
        }
        if latent_nchw_f32.len() != batch * c * h * w {
            return Err(Error::Config(format!(
                "FlashVsr::condition len {} != shape {shape:?}",
                latent_nchw_f32.len()
            )));
        }

        self.last_residency_modes.clear();
        self.last_step_downs = 0;

        let cfg = self.config.clone();
        let use_macro = self.use_macro_tiling;
        let lat_bytes = encode_f32_slice(latent_nchw_f32, self.act_dtype).map_err(map_author_err)?;
        let conv_outs = self
            .run_cached_multi(
                FlashPlanKey::CondConv { batch, h, w },
                |res, dt| record_flash_cond_conv_graph(&cfg, batch, h, w, dt, res),
                vec![lat_bytes],
                false,
            )
            .map_err(FlashRunErr::into_err)?;
        let conv_f32 = decode_f32_slice(&conv_outs[0], self.act_dtype).map_err(map_author_err)?;
        let proj_nhwc = nchw_to_bnd_f32(&conv_f32, batch, cfg.dim, h * w);
        let proj_bytes = encode_f32_slice(&proj_nhwc, self.act_dtype).map_err(map_author_err)?;

        let (cos_f32, sin_f32) =
            build_flash_rope_cos_sin(cfg.rope_spans, cfg.rope_theta, h, w, &[0])?;
        let cos_bytes = encode_f32_slice(&cos_f32, DType::F32).map_err(map_author_err)?;
        let sin_bytes = encode_f32_slice(&sin_f32, DType::F32).map_err(map_author_err)?;

        let cond_kv = match self.run_cached_multi(
            FlashPlanKey::ConditionAll { batch, h, w },
            |res, dt| {
                record_flash_condition_blocks_graph(&cfg, batch, h, w, dt, use_macro, res)
            },
            vec![
                proj_bytes.clone(),
                self.cond_type_emb_bytes.clone(),
                cos_bytes.clone(),
                sin_bytes.clone(),
            ],
            true,
        ) {
            Ok(outs) => {
                let mut kv = Vec::with_capacity(cfg.depth);
                let mut it = outs.into_iter();
                for _ in 0..cfg.depth {
                    kv.push((it.next().expect("k"), it.next().expect("v")));
                }
                kv
            }
            Err(FlashRunErr::NeedPerBlock(_)) => {
                self.cond_backend.drain_and_release_ephemeral();
                let mut x_bytes = proj_bytes;
                let mut kv = Vec::with_capacity(cfg.depth);
                for idx in 0..cfg.depth {
                    let mut payloads = vec![x_bytes, cos_bytes.clone(), sin_bytes.clone()];
                    if idx == 0 {
                        payloads.push(self.cond_type_emb_bytes.clone());
                    }
                    let mut outs = self
                        .run_cached_multi(
                            FlashPlanKey::ConditionBlock {
                                block_idx: idx,
                                batch,
                                h,
                                w,
                            },
                            |res, dt| {
                                record_flash_cond_single_block_graph(
                                    &cfg, idx, batch, h, w, dt, use_macro, res,
                                )
                            },
                            payloads,
                            true,
                        )
                        .map_err(FlashRunErr::into_err)?;
                    let v = outs.pop().expect("v");
                    let k = outs.pop().expect("k");
                    x_bytes = outs.pop().expect("x_next");
                    kv.push((k, v));
                }
                kv
            }
            Err(err) => return Err(err.into_err()),
        };

        Ok(FlashCondition {
            id: NEXT_FLASH_CONDITION_ID.fetch_add(1, Ordering::Relaxed),
            kv: cond_kv,
            height: h,
            width: w,
            act_dtype: self.act_dtype,
        })
    }

    /// Upscale one low-resolution frame `[B, 3, H, W]` (`H, W` positive multiples of 4) by
    /// `upscale_factor` (`4×`), conditioned on endpoint keyframes `(start, end)` and previous
    /// frame `history`.
    ///
    /// Returns `(upscaled_4x_nchw_f32 [B, 3, 4*H, 4*W], next_history)`.
    pub fn decode(
        &mut self,
        frame_nchw_f32: &[f32],
        shape: [usize; 4],
        start: &FlashCondition,
        end: &FlashCondition,
        history: &FlashHistory,
    ) -> Result<(Vec<f32>, FlashHistory)> {
        let [batch, c, h, w] = shape;
        if batch == 0 || c != 3 {
            return Err(Error::Config(format!(
                "FlashVsr::decode expects [B>=1, 3, H, W] frame, got {shape:?}"
            )));
        }
        if frame_nchw_f32.len() != batch * c * h * w {
            return Err(Error::Config(format!(
                "FlashVsr::decode frame len {} != shape {shape:?}",
                frame_nchw_f32.len()
            )));
        }
        if h == 0
            || w == 0
            || !h.is_multiple_of(FLASH_ENCODER_SCALE)
            || !w.is_multiple_of(FLASH_ENCODER_SCALE)
        {
            return Err(Error::Config(format!(
                "FlashVsr::decode frame spatial dims ({h}, {w}) must be positive multiples of {FLASH_ENCODER_SCALE}"
            )));
        }
        let th = h / FLASH_ENCODER_SCALE;
        let tw = w / FLASH_ENCODER_SCALE;
        let n = th * tw;
        if start.num_blocks() != self.config.depth
            || end.num_blocks() != self.config.depth
            || start.height() != th
            || start.width() != tw
            || end.height() != th
            || end.width() != tw
        {
            return Err(Error::Config(format!(
                "FlashVsr::decode condition mismatch: expected depth={} grid=({th},{tw})",
                self.config.depth
            )));
        }
        if !history.is_empty()
            && (history.kv.len() != self.config.depth || history.grid() != (th, tw))
        {
            return Err(Error::Config(format!(
                "FlashVsr::decode history mismatch: expected depth={} grid=({th},{tw})",
                self.config.depth
            )));
        }

        self.last_residency_modes.clear();
        self.last_step_downs = 0;

        let cfg = self.config.clone();
        let use_macro = self.use_macro_tiling;
        let hist_frames = history.frames();
        let next_hist_frames = (hist_frames + 1).min(cfg.history_frames);

        // 1. LR encoder conv stack (`layers.{0, 2, 4, 6}` NCHW -> NHWC).
        let frame_bytes = encode_f32_slice(frame_nchw_f32, self.act_dtype).map_err(map_author_err)?;
        let lr_outs = self
            .run_cached_multi(
                FlashPlanKey::LrConv { batch, h, w },
                |res, dt| record_flash_lr_conv_graph(&cfg, batch, h, w, dt, res),
                vec![frame_bytes],
                false,
            )
            .map_err(FlashRunErr::into_err)?;
        let lr_f32 = decode_f32_slice(&lr_outs[0], self.act_dtype).map_err(map_author_err)?;
        let lr_nhwc = nchw_to_bnd_f32(&lr_f32, batch, cfg.dim, n);
        let lr_nhwc_bytes = encode_f32_slice(&lr_nhwc, self.act_dtype).map_err(map_author_err)?;

        // 2. Build 3D RoPE tables: q at `[0]`; k at `[0, 0, -hist_frames, ..., -1, 0]`.
        let (q_cos_f32, q_sin_f32) =
            build_flash_rope_cos_sin(cfg.rope_spans, cfg.rope_theta, th, tw, &[0])?;
        let mut k_indices = Vec::with_capacity(2 + hist_frames + 1);
        k_indices.push(0);
        k_indices.push(0);
        for t in -(hist_frames as isize)..=0 {
            k_indices.push(t);
        }
        let (k_cos_f32, k_sin_f32) =
            build_flash_rope_cos_sin(cfg.rope_spans, cfg.rope_theta, th, tw, &k_indices)?;
        let q_cos_bytes = encode_f32_slice(&q_cos_f32, DType::F32).map_err(map_author_err)?;
        let q_sin_bytes = encode_f32_slice(&q_sin_f32, DType::F32).map_err(map_author_err)?;
        let k_cos_bytes = encode_f32_slice(&k_cos_f32, DType::F32).map_err(map_author_err)?;
        let k_sin_bytes = encode_f32_slice(&k_sin_f32, DType::F32).map_err(map_author_err)?;

        // 3. Run ONE fused 10-block + head `OpGraph` (with automatic per-block fallback under tight VRAM).
        let mut payloads = vec![
            lr_nhwc_bytes.clone(),
            self.video_type_emb_bytes.clone(),
            q_cos_bytes.clone(),
            q_sin_bytes.clone(),
            k_cos_bytes.clone(),
            k_sin_bytes.clone(),
        ];
        for idx in 0..cfg.depth {
            let (sk, sv) = start.kv(idx)?;
            let (ek, ev) = end.kv(idx)?;
            payloads.push(sk.to_vec());
            payloads.push(sv.to_vec());
            payloads.push(ek.to_vec());
            payloads.push(ev.to_vec());
            if hist_frames > 0 {
                let (hk, hv) = history.kv(idx)?;
                payloads.push(hk.to_vec());
                payloads.push(hv.to_vec());
            }
        }

        let (res_tok_bytes, made_hist) = match self.run_cached_multi(
            FlashPlanKey::DecodeAll {
                batch,
                th,
                tw,
                hist_frames,
            },
            |res, dt| {
                record_flash_decode_blocks_and_head_graph(
                    &cfg, batch, th, tw, hist_frames, dt, use_macro, res,
                )
            },
            payloads,
            true,
        ) {
            Ok(mut outs) => {
                let res_tok = outs.remove(0);
                let mut h_kv = Vec::with_capacity(if next_hist_frames > 0 { cfg.depth } else { 0 });
                if next_hist_frames > 0 {
                    let mut it = outs.into_iter();
                    for _ in 0..cfg.depth {
                        h_kv.push((it.next().expect("hk"), it.next().expect("hv")));
                    }
                }
                (res_tok, h_kv)
            }
            Err(FlashRunErr::NeedPerBlock(_)) => {
                self.decode_backend.drain_and_release_ephemeral();
                let mut x_bytes = lr_nhwc_bytes;
                let mut h_kv = Vec::with_capacity(if next_hist_frames > 0 { cfg.depth } else { 0 });
                for idx in 0..cfg.depth {
                    let (sk, sv) = start.kv(idx)?;
                    let (ek, ev) = end.kv(idx)?;
                    let mut bp = vec![
                        x_bytes,
                        q_cos_bytes.clone(),
                        q_sin_bytes.clone(),
                        k_cos_bytes.clone(),
                        k_sin_bytes.clone(),
                        sk.to_vec(),
                        sv.to_vec(),
                        ek.to_vec(),
                        ev.to_vec(),
                    ];
                    if hist_frames > 0 {
                        let (hk, hv) = history.kv(idx)?;
                        bp.push(hk.to_vec());
                        bp.push(hv.to_vec());
                    }
                    if idx == 0 {
                        bp.push(self.video_type_emb_bytes.clone());
                    }
                    let mut outs = self
                        .run_cached_multi(
                            FlashPlanKey::DecodeBlock {
                                block_idx: idx,
                                batch,
                                th,
                                tw,
                                hist_frames,
                            },
                            |res, dt| {
                                record_flash_decode_single_block_graph(
                                    &cfg, idx, batch, th, tw, hist_frames, dt, use_macro, res,
                                )
                            },
                            bp,
                            true,
                        )
                        .map_err(FlashRunErr::into_err)?;
                    x_bytes = outs.remove(0);
                    if next_hist_frames > 0 {
                        let hk = outs.remove(0);
                        let hv = outs.remove(0);
                        h_kv.push((hk, hv));
                    }
                }
                let head_outs = self
                    .run_cached_multi(
                        FlashPlanKey::Head { batch, n },
                        |res, dt| record_flash_head_graph(&cfg, batch, n, dt, res),
                        vec![x_bytes],
                        false,
                    )
                    .map_err(FlashRunErr::into_err)?;
                (head_outs[0].clone(), h_kv)
            }
            Err(err) => return Err(err.into_err()),
        };

        // 4. Residual output head: bicubic_4x(frame) + pixel_shuffle_2d(residual, 16).
        let res_tok_f32 =
            decode_f32_slice(&res_tok_bytes, self.act_dtype).map_err(map_author_err)?;
        let shuffle = cfg.shuffle_factor()?;
        let upscaled_f32 = fuse_bicubic_and_residual_shuffle_f32(
            frame_nchw_f32,
            &res_tok_f32,
            batch,
            h,
            w,
            th,
            tw,
            cfg.upscale_factor,
            shuffle,
        );

        let next_history = if next_hist_frames > 0 {
            FlashHistory {
                kv: made_hist,
                frames: next_hist_frames,
                height: th,
                width: tw,
            }
        } else {
            FlashHistory::empty()
        };

        Ok((upscaled_f32, next_history))
    }
}

enum FlashRunErr {
    NeedPerBlock(Error),
    Other(Error),
}

impl FlashRunErr {
    fn into_err(self) -> Error {
        match self {
            Self::NeedPerBlock(e) | Self::Other(e) => e,
        }
    }
}
