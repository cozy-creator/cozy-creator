//! `FlashVSR` (200-tensor 32M-parameter GQA streaming decoder) on `strassen::prelude::*`
//! `Ops<'g>` + `Request<'r>`.
//!
//! Upscales each low-resolution frame `[B, 3, H, W]` (`H, W` multiples of 4) by `4×` as a
//! predicted residual over Keys (`a = -0.75`) bicubic interpolation
//! (`interpolate_2d_bicubic(frame, 4×) + pixel_shuffle_2d(residual, 16)`), attending locally via
//! half-open truncated 2D GQA `Ops::window_attention_3d` (`clamp = false`) to two endpoint
//! keyframe [`FlashCondition`]s and up to `history_frames` (`1`) prior decoded frames
//! ([`FlashHistory`]).

use std::collections::HashMap;

use strassen::author::rope::{NdRope, NdRopeTables, RopeAxisSpec, RopeLayout};
use strassen::prelude::*;

use crate::config::{
    FLASH_COMPONENT_NAME, FLASH_ENCODER_SCALE, FlashVsrConfig, SpatialWindow,
};

/// One keyframe latent primed through every `FlashVSR` block: unrotated normalized `(k, v)`
/// tensors (`[B, H*W, kv_heads, head_dim]`) stored flat as `[k_0, v_0, ..., k_{D-1}, v_{D-1}]`.
#[derive(Debug, Clone)]
pub struct FlashCondition<'r> {
    pub kv: Vec<Tensor<'r>>,
    pub height: usize,
    pub width: usize,
}

impl<'r> FlashCondition<'r> {
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.kv.len() / 2
    }
}

/// Previous decoded frame(s)' normalized, unrotated `(k, v)` per `FlashVSR` block
/// (`[B, frames * H * W, kv_heads, head_dim]`), empty at the start of every streaming window.
#[derive(Debug, Clone, Default)]
pub struct FlashHistory<'r> {
    pub kv: Vec<Tensor<'r>>,
    pub frames: usize,
    pub height: usize,
    pub width: usize,
}

impl<'r> FlashHistory<'r> {
    pub fn empty() -> Self {
        Self::default()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.frames == 0 || self.kv.is_empty()
    }
}

/// Per-stream cached device RoPE tables for `FlashVSR` (at most 3 entries: `[0]`, `[0, 0, 0]`,
/// `[0, 0, -1, 0]`) so steady-state frame decoding does zero RoPE CPU trig or H2D uploads.
#[derive(Debug, Default)]
pub struct FlashRopeCache<'r> {
    entries: HashMap<(usize, usize, Vec<isize>), (Tensor<'r>, Tensor<'r>)>,
}

impl<'r> FlashRopeCache<'r> {
    pub fn new() -> Self {
        Self::default()
    }

    async fn get_or_import(
        &mut self,
        req: &mut Request<'r>,
        cfg: &FlashVsrConfig,
        height: usize,
        width: usize,
        frames: &[isize],
    ) -> AuthorResult<(Tensor<'r>, Tensor<'r>)> {
        let key = (height, width, frames.to_vec());
        if let Some((cos, sin)) = self.entries.get(&key) {
            return Ok((cos.clone(), sin.clone()));
        }
        let tables = build_flash_rope(cfg.rope_spans, cfg.rope_theta, height, width, frames)?;
        let cos = req.import(tables.cos_host_tensor(DType::F32)?).await?;
        let sin = req.import(tables.sin_host_tensor(DType::F32)?).await?;
        self.entries.insert(key, (cos.clone(), sin.clone()));
        Ok((cos, sin))
    }
}

/// Build `FlashVSR`'s 3D interleaved RoPE `(cos, sin)` tables (`spans = [16, 24, 24]`,
/// `theta = 10000.0`) for signed temporal frame indices `frames` and spatial `(0..h, 0..w)`.
pub fn build_flash_rope(
    rope_spans: [usize; 3],
    theta: f64,
    height: usize,
    width: usize,
    frames: &[isize],
) -> AuthorResult<NdRopeTables> {
    let axes = [
        RopeAxisSpec::new(rope_spans[0], theta),
        RopeAxisSpec::new(rope_spans[1], theta),
        RopeAxisSpec::new(rope_spans[2], theta),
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

/// Half-open truncated 2D GQA local attention (dispatches native dense `Ops::attention` when
/// every plane's window covers the entire spatial grid, else `Ops::window_attention_3d` with
/// `clamp = false`).
#[allow(clippy::too_many_arguments)]
fn flash_local_attn_ops<'g>(
    ops: &Ops<'g>,
    q: Value<'g>,
    k: Value<'g>,
    v: Value<'g>,
    h: usize,
    w: usize,
    windows: &[SpatialWindow],
    cfg: &FlashVsrConfig,
) -> AuthorResult<Value<'g>> {
    let planes = windows.len();
    if windows.iter().all(|&[wh, ww]| wh / 2 >= h && ww / 2 >= w) {
        ops.attention(q, &[(k, v)], &Attn::new(cfg.heads, cfg.kv_heads, cfg.head_dim))
    } else {
        ops.window_attention_3d(q, k, v, 1, planes, h, w, windows, planes, false, None)
    }
}

/// Bias-free SwiGLU feed-forward block (`gate_up_proj` + `down` with `gate_first = true`).
fn flash_swiglu_ops<'g>(b: &Ops<'g>, x: Value<'g>, cfg: &FlashVsrConfig) -> AuthorResult<Value<'g>> {
    let ff = b.sub("feed_forward");
    let gu = ff.linear("gate_up_proj", x, 2 * cfg.hidden)?;
    ff.swiglu_linear("down", gu, true, cfg.dim, BiasMode::None)
}

/// Prime one keyframe latent `[B, condition_channels, h, w]` through all `FlashVSR` blocks,
/// returning its unrotated normalized [`FlashCondition`] K/V pairs via one reusable graph call.
pub async fn flash_condition_forward<'r>(
    req: &mut Request<'r>,
    cfg: &FlashVsrConfig,
    latent: &Tensor<'r>,
    rope_cache: &mut FlashRopeCache<'r>,
) -> AuthorResult<FlashCondition<'r>> {
    req.check_cancelled()?;
    cfg.validate().map_err(AuthorError::Strassen)?;
    let shape = latent.shape();
    if shape.len() != 4 {
        return Err(AuthorError::InvalidShape {
            op: "flash_condition_forward".into(),
            detail: format!("expects 4D [B, C, H, W] latent, got {shape:?}"),
        });
    }
    let [batch, c, h, w] = [shape[0], shape[1], shape[2], shape[3]];
    if batch == 0 || h == 0 || w == 0 || c != cfg.condition_channels {
        return Err(AuthorError::InvalidShape {
            op: "flash_condition_forward".into(),
            detail: format!(
                "invalid latent shape {shape:?} for condition_channels={}",
                cfg.condition_channels
            ),
        });
    }
    let dtype = latent.dtype();
    let (cos, sin) = rope_cache.get_or_import(req, cfg, h, w, &[0]).await?;
    let cfg_c = cfg.clone();
    let inputs = (latent.clone(), cos, sin);

    let kv = req
        .reusable()
        .compute_many(&inputs, move |ops, (lat_v, cos_v, sin_v)| {
            let fl = ops.slot(FLASH_COMPONENT_NAME)?;
            let dim = cfg_c.dim;
            let kv_dim = cfg_c.kv_dim().map_err(AuthorError::Strassen)?;
            let tokens = h * w;
            let eps = cfg_c.norm_eps;
            let theta = cfg_c.rope_theta as f32;

            let ce = fl.sub("condition_encoder");
            let proj = ce.conv2d("projection", lat_v, dim, [1, 1], [1, 1], [0, 0])?;
            let flat = ce.permute(ce.reshape(proj, [batch, dim, tokens])?, &[0, 2, 1])?;
            let encoded = ce.rms_norm_weighted("norm", flat, eps)?;
            let type_emb =
                fl.weight_tensor_cast("condition_type_embedding", &[1, 1, dim], dtype)?;
            let mut x = fl.add(encoded, fl.expand(type_emb, &[batch, tokens, dim])?)?;

            let cond_windows = [cfg_c.cond_window];
            let mut cond_kv = Vec::with_capacity(cfg_c.depth * 2);
            for i in 0..cfg_c.depth {
                let (x_next, k_unrot, v_unrot) = fl.block(i, "backbone.blocks", |b| {
                    let h_norm = b.rms_norm_weighted("attention_norm", x, eps)?;
                    let a = b.sub("attention");
                    // FlashVSR applies per-head RMSNorm to K and V only (NO Q-norm!).
                    let q = a.reshape(
                        a.linear_bias("query", h_norm, dim)?,
                        [batch, tokens, cfg_c.heads, cfg_c.head_dim],
                    )?;
                    let k = a.rms_norm_weighted(
                        "key_norm",
                        a.reshape(
                            a.linear_bias("condition_key", h_norm, kv_dim)?,
                            [batch, tokens, cfg_c.kv_heads, cfg_c.head_dim],
                        )?,
                        eps,
                    )?;
                    let v = a.rms_norm_weighted(
                        "value_norm",
                        a.reshape(
                            a.linear_bias("condition_value", h_norm, kv_dim)?,
                            [batch, tokens, cfg_c.kv_heads, cfg_c.head_dim],
                        )?,
                        eps,
                    )?;
                    let q_rot = a.rope(q, cos_v, sin_v, true, theta)?;
                    let k_rot = a.rope(k, cos_v, sin_v, true, theta)?;
                    let y = flash_local_attn_ops(&a, q_rot, k_rot, v, h, w, &cond_windows, &cfg_c)?;
                    let attn_out = a.linear_bias("output", a.reshape(y, [batch, tokens, dim])?, dim)?;
                    let x = b.add(x, attn_out)?;
                    let ff_in = b.rms_norm_weighted("feed_forward_norm", x, eps)?;
                    let ff_out = flash_swiglu_ops(b, ff_in, &cfg_c)?;
                    let x = b.add(x, ff_out)?;
                    Ok((x, k, v))
                })?;
                x = x_next;
                cond_kv.push(k_unrot);
                cond_kv.push(v_unrot);
            }
            Ok(cond_kv)
        })
        .await?;

    Ok(FlashCondition {
        kv,
        height: h,
        width: w,
    })
}

/// Optional GPU output-head finishing mode for [`flash_decode_forward`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashDecodeOutputMode {
    /// Skip the output head completely (used when re-decoding a window's start frame solely to
    /// seed `FlashHistory` for subsequent windows).
    HistoryOnly,
    /// Return raw padded 4× NCHW `[B, 3, 4*H, 4*W]`.
    Raw4xNchw,
    /// Crop to `[1, 3, crop_h, crop_w]`, optionally GPU-bicubic resize to `(fit_h, fit_w)` when
    /// `fit_w >= crop_w`, and return interleaved HWC `[1, fit_h, fit_w, 3]` ready for direct
    /// BF16->RGB8 LUT packing.
    CropBicubicHwc {
        crop_h: usize,
        crop_w: usize,
        fit_h: usize,
        fit_w: usize,
    },
    /// Crop to `[1, 3, crop_h, crop_w]` NCHW (for host Rayon area downscaling when `fit_w < crop_w`).
    CropOnlyNchw { crop_h: usize, crop_w: usize },
}

/// Upscale one low-resolution padded frame `[B, 3, H, W]` (`H, W` positive multiples of 4) by
/// `upscale_factor` (`4×`), conditioned on endpoint keyframes `(start, end)` and previous frame
/// `history`, returning `(Option<output_tensor>, next_history)` in ONE reusable graph call.
#[allow(clippy::too_many_arguments)]
pub async fn flash_decode_forward<'r>(
    req: &mut Request<'r>,
    cfg: &FlashVsrConfig,
    frame: &Tensor<'r>,
    start: &FlashCondition<'r>,
    end: &FlashCondition<'r>,
    history: &FlashHistory<'r>,
    output_mode: FlashDecodeOutputMode,
    rope_cache: &mut FlashRopeCache<'r>,
) -> AuthorResult<(Option<Tensor<'r>>, FlashHistory<'r>)> {
    req.check_cancelled()?;
    cfg.validate().map_err(AuthorError::Strassen)?;
    let shape = frame.shape();
    if shape.len() != 4 {
        return Err(AuthorError::InvalidShape {
            op: "flash_decode_forward".into(),
            detail: format!("expects 4D [B, 3, H, W] frame, got {shape:?}"),
        });
    }
    let [batch, c, h, w] = [shape[0], shape[1], shape[2], shape[3]];
    if batch == 0
        || c != 3
        || h == 0
        || w == 0
        || !h.is_multiple_of(FLASH_ENCODER_SCALE)
        || !w.is_multiple_of(FLASH_ENCODER_SCALE)
    {
        return Err(AuthorError::InvalidShape {
            op: "flash_decode_forward".into(),
            detail: format!(
                "frame shape {shape:?} must be [B>=1, 3, H, W] with H,W multiples of {FLASH_ENCODER_SCALE}"
            ),
        });
    }
    let th = h / FLASH_ENCODER_SCALE;
    let tw = w / FLASH_ENCODER_SCALE;
    if start.num_blocks() != cfg.depth
        || end.num_blocks() != cfg.depth
        || start.height != th
        || start.width != tw
        || end.height != th
        || end.width != tw
    {
        return Err(AuthorError::InvalidShape {
            op: "flash_decode_forward".into(),
            detail: format!("condition mismatch: expected depth={} grid=({th},{tw})", cfg.depth),
        });
    }
    let hist_frames = history.frames;
    if !history.is_empty()
        && (history.kv.len() != cfg.depth * 2 || history.height != th || history.width != tw)
    {
        return Err(AuthorError::InvalidShape {
            op: "flash_decode_forward".into(),
            detail: format!("history mismatch for depth={} grid=({th},{tw})", cfg.depth),
        });
    }

    let dtype = frame.dtype();
    let (q_cos, q_sin) = rope_cache.get_or_import(req, cfg, th, tw, &[0]).await?;
    let mut k_frame_indices = Vec::with_capacity(2 + hist_frames + 1);
    k_frame_indices.push(0);
    k_frame_indices.push(0);
    for t in -(hist_frames as isize)..=0 {
        k_frame_indices.push(t);
    }
    let (k_cos, k_sin) = rope_cache
        .get_or_import(req, cfg, th, tw, &k_frame_indices)
        .await?;

    let next_hist_frames = (hist_frames + 1).min(cfg.history_frames);
    let has_out_tensor = output_mode != FlashDecodeOutputMode::HistoryOnly;
    let cfg_c = cfg.clone();

    let inputs = (
        frame.clone(),
        q_cos,
        q_sin,
        k_cos,
        k_sin,
        start.kv.clone(),
        end.kv.clone(),
        history.kv.clone(),
    );

    let outs = req
        .reusable()
        .compute_many(&inputs, move |ops, vals| {
            let (frame_v, qc, qs, kc, ks, start_vs, end_vs, hist_vs) = vals;
            let fl = ops.slot(FLASH_COMPONENT_NAME)?;
            let dim = cfg_c.dim;
            let kv_dim = cfg_c.kv_dim().map_err(AuthorError::Strassen)?;
            let tokens = th * tw;
            let eps = cfg_c.norm_eps;
            let theta = cfg_c.rope_theta as f32;
            let [c0, c1, c2] = cfg_c.encoder_channels;

            // 1. `lr_encoder`: 3×3(s2) -> silu -> 3×3(s2) -> silu -> 3×3(s1) -> silu -> 1×1 -> norm + video_type_embedding.
            let lr = fl.sub("lr_encoder");
            let layers = lr.sub("layers");
            let e = layers.silu(layers.conv2d("0", frame_v, c0, [3, 3], [2, 2], [1, 1])?)?;
            let e = layers.silu(layers.conv2d("2", e, c1, [3, 3], [2, 2], [1, 1])?)?;
            let e = layers.silu(layers.conv2d("4", e, c2, [3, 3], [1, 1], [1, 1])?)?;
            let e = layers.conv2d("6", e, dim, [1, 1], [1, 1], [0, 0])?;
            let flat = lr.permute(lr.reshape(e, [batch, dim, tokens])?, &[0, 2, 1])?;
            let encoded = lr.rms_norm_weighted("norm", flat, eps)?;
            let type_emb = fl.weight_tensor_cast("video_type_embedding", &[1, 1, dim], dtype)?;
            let mut x = fl.add(encoded, fl.expand(type_emb, &[batch, tokens, dim])?)?;

            // 2. Transformer backbone blocks with half-open local GQA attention.
            let mut windows = Vec::with_capacity(2 + hist_frames + 1);
            windows.push(cfg_c.cond_window);
            windows.push(cfg_c.cond_window);
            for _ in 0..=hist_frames {
                windows.push(cfg_c.video_window);
            }

            let mut results = Vec::with_capacity(
                usize::from(has_out_tensor) + if next_hist_frames > 0 { cfg_c.depth * 2 } else { 0 },
            );
            if has_out_tensor {
                results.push(x); // placeholder for upscaled frame at index 0
            }

            for i in 0..cfg_c.depth {
                let (x_next, next_hk, next_hv) = fl.block(i, "backbone.blocks", |b| {
                    let h_norm = b.rms_norm_weighted("attention_norm", x, eps)?;
                    let a = b.sub("attention");
                    let q = a.reshape(
                        a.linear_bias("query", h_norm, dim)?,
                        [batch, tokens, cfg_c.heads, cfg_c.head_dim],
                    )?;
                    let k_cur = a.rms_norm_weighted(
                        "key_norm",
                        a.reshape(
                            a.linear_bias("key", h_norm, kv_dim)?,
                            [batch, tokens, cfg_c.kv_heads, cfg_c.head_dim],
                        )?,
                        eps,
                    )?;
                    let v_cur = a.rms_norm_weighted(
                        "value_norm",
                        a.reshape(
                            a.linear_bias("value", h_norm, kv_dim)?,
                            [batch, tokens, cfg_c.kv_heads, cfg_c.head_dim],
                        )?,
                        eps,
                    )?;

                    let (k_vid, v_vid) = if hist_frames > 0 {
                        (
                            a.concat(&[hist_vs[i * 2], k_cur], 1)?,
                            a.concat(&[hist_vs[i * 2 + 1], v_cur], 1)?,
                        )
                    } else {
                        (k_cur, v_cur)
                    };

                    let next_hist = if next_hist_frames == 0 {
                        None
                    } else if next_hist_frames == 1 {
                        // Fast path: 1-frame history is directly the current frame's unrotated (k, v).
                        Some((k_cur, v_cur))
                    } else {
                        let keep_tokens = next_hist_frames * tokens;
                        let vid_len = (hist_frames + 1) * tokens;
                        let start_tok = vid_len - keep_tokens;
                        Some((
                            a.slice(k_vid, 1, start_tok, keep_tokens)?,
                            a.slice(v_vid, 1, start_tok, keep_tokens)?,
                        ))
                    };

                    let k_all = a.concat(&[start_vs[i * 2], end_vs[i * 2], k_vid], 1)?;
                    let v_all = a.concat(&[start_vs[i * 2 + 1], end_vs[i * 2 + 1], v_vid], 1)?;

                    let q_rot = a.rope(q, qc, qs, true, theta)?;
                    let k_rot = a.rope(k_all, kc, ks, true, theta)?;
                    let y = flash_local_attn_ops(&a, q_rot, k_rot, v_all, th, tw, &windows, &cfg_c)?;
                    let attn_out = a.linear_bias("output", a.reshape(y, [batch, tokens, dim])?, dim)?;
                    let x = b.add(x, attn_out)?;

                    let ff_in = b.rms_norm_weighted("feed_forward_norm", x, eps)?;
                    let ff_out = flash_swiglu_ops(b, ff_in, &cfg_c)?;
                    let x = b.add(x, ff_out)?;
                    Ok((x, next_hist.map(|(k, _)| k), next_hist.map(|(_, v)| v)))
                })?;
                x = x_next;
                if let (Some(hk), Some(hv)) = (next_hk, next_hv) {
                    results.push(hk);
                    results.push(hv);
                }
            }

            // 3. Optional residual output head (`bicubic_4x(frame) + pixel_shuffle_2d(residual, 16)`).
            if has_out_tensor {
                let scale = cfg_c.upscale_factor;
                let shuffle = cfg_c.shuffle_factor().map_err(AuthorError::Strassen)?;
                let res_ch = cfg_c.residual_out_channels().map_err(AuthorError::Strassen)?;
                let out_h = h * scale;
                let out_w = w * scale;

                let sp = fl.silu(fl.sub("spatial_head").linear_bias("0", x, cfg_c.spatial_head_dim)?)?;
                let res_tok = fl.linear_bias("residual_projection", sp, res_ch)?;
                let res_nchw = fl.reshape(
                    fl.permute(res_tok, &[0, 2, 1])?,
                    [batch, res_ch, th, tw],
                )?;
                let residual = fl.pixel_shuffle_2d(res_nchw, shuffle)?;
                let bicubic = fl.interpolate_2d_bicubic(frame_v, out_h, out_w, false)?;
                let upscaled = fl.add(bicubic, residual)?;

                let out_val = match output_mode {
                    FlashDecodeOutputMode::HistoryOnly => unreachable!(),
                    FlashDecodeOutputMode::Raw4xNchw => upscaled,
                    FlashDecodeOutputMode::CropOnlyNchw { crop_h, crop_w } => {
                        let c = if crop_h < out_h {
                            fl.slice(upscaled, 2, 0, crop_h)?
                        } else {
                            upscaled
                        };
                        if crop_w < out_w {
                            fl.slice(c, 3, 0, crop_w)?
                        } else {
                            c
                        }
                    }
                    FlashDecodeOutputMode::CropBicubicHwc {
                        crop_h,
                        crop_w,
                        fit_h,
                        fit_w,
                    } => {
                        let c = if crop_h < out_h {
                            fl.slice(upscaled, 2, 0, crop_h)?
                        } else {
                            upscaled
                        };
                        let c = if crop_w < out_w {
                            fl.slice(c, 3, 0, crop_w)?
                        } else {
                            c
                        };
                        let fitted = if fit_h != crop_h || fit_w != crop_w {
                            fl.interpolate_2d_bicubic(c, fit_h, fit_w, false)?
                        } else {
                            c
                        };
                        fl.permute(fitted, &[0, 2, 3, 1])?
                    }
                };
                results[0] = out_val;
            }
            Ok(results)
        })
        .await?;

    let mut it = outs.into_iter();
    let out_tensor = if has_out_tensor {
        Some(it.next().expect("decoded frame output"))
    } else {
        None
    };
    let next_history = if next_hist_frames > 0 {
        FlashHistory {
            kv: it.collect(),
            frames: next_hist_frames,
            height: th,
            width: tw,
        }
    } else {
        FlashHistory::empty()
    };
    Ok((out_tensor, next_history))
}
