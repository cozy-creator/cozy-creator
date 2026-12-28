//! `NaDiT` (SeedVR2 7B Native-Resolution Diffusion Transformer, 1128 tensors) on
//! `strassen::prelude::*` `Ops<'g>` + `Request<'r>`.
//!
//! Matches upstream `ByteDance-Seed/SeedVR` `NaDiT` + `NaMMSRTransformerBlock` + `NaSwinAttention`
//! + `AdaSingle` + `NaRotaryEmbedding3d` verbatim:
//! - Sinusoidal timestep embedding (`flip_sin_to_cos = false`, `downscale_freq_shift = 0`) -> 3-MLP
//!   producing channel-major `[1, D, 2, 3]` AdaSingle base tables (`t = 1000.0`).
//! - 36 `mmdit_sr` dual-stream (`vid` + `txt`) blocks with `RMSNorm(eps=1e-5, affine=false)`,
//!   `AdaSingle` modulation `(scaleA + scaleB) * norm(x) + (shiftA + shiftB)`, `NaSwinAttention`
//!   alternating `720pwin_by_size_bysize` (even blocks) and `720pswin_by_size_bysize` (odd blocks),
//!   per-window F32 axial pixel RoPE (`linspace(1, 128, 10) * pi`, interleaved on first 60 of 128
//!   dims), and GELU(tanh) 4× MLPs.
//! - Block-by-block graph execution so all 36 blocks stream effortlessly under a 6 GiB VRAM cap.
//! - Temporal piece splitting (`PIECE = 131072` 2×2 patch tokens) + 1-step Euler lerp (`x_0 = noise - v`).

use strassen::prelude::*;

use crate::config::{
    CONDITIONING_COMPONENT_NAME, DIT_COMPONENT_NAME, SEEDVR2_DIT_MAX_PIECE_TOKENS,
    SEEDVR2_FIXED_TIMESTEP, SeedVr2DitConfig,
};

/// Precomputed static timestep & text conditioning tensors (`t = 1000.0`), cached across warm
/// requests via `.reusable()`.
#[derive(Debug, Clone)]
pub struct DitStaticState<'r> {
    /// Projected positive text conditioning `[1, text_tokens, txt_dim]`.
    pub txt_embed: Tensor<'r>,
    /// Unpacked AdaSingle base tables `[2, 3, vid_dim]`:
    /// `[0, 0..3]` = `(attn_shift_a, attn_scale_a - 1, attn_gate_a)`,
    /// `[1, 0..3]` = `(mlp_shift_a,  mlp_scale_a - 1,  mlp_gate_a)`.
    pub emb_mod: Tensor<'r>,
}

/// Precomputed length-sorted window permutation, inverse scatter permutation, equal-length runs,
/// and per-window F32 axial pixel RoPE `(cos, sin)` tables for one `(T, H, W)` patch grid.
#[derive(Debug, Clone)]
pub struct WindowPlan {
    /// Row gather order from flat `[T*H*W]` into length-sorted windows `[L]`.
    pub fwd_rows: Vec<i32>,
    /// Inverse row gather order from length-sorted windows `[L]` back to flat `[T*H*W]`.
    pub inv_rows: Vec<i32>,
    /// Consecutive equal-length window runs `(count, window_tokens)`.
    pub runs: Vec<(usize, usize)>,
    /// Total number of windows (`sum of count`).
    pub total_windows: usize,
    /// Per-token interleaved RoPE cosine table `[L, head_dim / 2]` (`F32`).
    pub cos_f32: Vec<f32>,
    /// Per-token interleaved RoPE sine table `[L, head_dim / 2]` (`F32`).
    pub sin_f32: Vec<f32>,
}

/// Upstream `make_720Pwindows_bysize` / `make_shifted_720Pwindows_bysize` (`window.py`),
/// returning `((t0..t1), (h0..h1), (w0..w1))` slices in exact `(iw, ih, it)` order.
pub fn compute_720p_windows(
    size: [usize; 3],
    num_windows: [usize; 3],
    shifted: bool,
) -> Vec<[(usize, usize); 3]> {
    let [t, h, w] = size;
    let [r_nt, r_nh, r_nw] = num_windows;
    let scale = ((45.0_f64 * 80.0_f64) / ((h * w).max(1) as f64)).sqrt();
    let resized_h = (h as f64 * scale).round_ties_even().max(1.0) as usize;
    let resized_w = (w as f64 * scale).round_ties_even().max(1.0) as usize;
    let wh = resized_h.div_ceil(r_nh.max(1)).max(1);
    let ww = resized_w.div_ceil(r_nw.max(1)).max(1);
    let wt = t.min(30).div_ceil(r_nt.max(1)).max(1);

    let mut out = Vec::new();
    if !shifted {
        let nt = t.div_ceil(wt);
        let nh = h.div_ceil(wh);
        let nw = w.div_ceil(ww);
        for iw in 0..nw {
            let w0 = iw * ww;
            let w1 = ((iw + 1) * ww).min(w);
            if w1 <= w0 {
                continue;
            }
            for ih in 0..nh {
                let h0 = ih * wh;
                let h1 = ((ih + 1) * wh).min(h);
                if h1 <= h0 {
                    continue;
                }
                for it in 0..nt {
                    let t0 = it * wt;
                    let t1 = ((it + 1) * wt).min(t);
                    if t1 <= t0 {
                        continue;
                    }
                    out.push([(t0, t1), (h0, h1), (w0, w1)]);
                }
            }
        }
    } else {
        let st = if wt < t { 0.5_f64 } else { 0.0_f64 };
        let sh = if wh < h { 0.5_f64 } else { 0.0_f64 };
        let sw = if ww < w { 0.5_f64 } else { 0.0_f64 };
        let nt_base = ((t as f64 - st) / wt as f64).ceil() as usize;
        let nh_base = ((h as f64 - sh) / wh as f64).ceil() as usize;
        let nw_base = ((w as f64 - sw) / ww as f64).ceil() as usize;
        let nt = if st > 0.0 { nt_base + 1 } else { 1 };
        let nh = if sh > 0.0 { nh_base + 1 } else { 1 };
        let nw = if sw > 0.0 { nw_base + 1 } else { 1 };

        let span = |idx: usize, shift: f64, step: usize, limit: usize| -> (usize, usize) {
            let a = (((idx as f64) - shift) * step as f64).trunc() as isize;
            let b = (((idx as f64) - shift + 1.0) * step as f64).trunc() as isize;
            (a.max(0) as usize, (b.min(limit as isize)).max(0) as usize)
        };
        for iw in 0..nw {
            let (w0, w1) = span(iw, sw, ww, w);
            if w1 <= w0 {
                continue;
            }
            for ih in 0..nh {
                let (h0, h1) = span(ih, sh, wh, h);
                if h1 <= h0 {
                    continue;
                }
                for it in 0..nt {
                    let (t0, t1) = span(it, st, wt, t);
                    if t1 <= t0 {
                        continue;
                    }
                    out.push([(t0, t1), (h0, h1), (w0, w1)]);
                }
            }
        }
    }
    out
}

/// Build the exact length-sorted [`WindowPlan`] and per-window F32 axial pixel RoPE tables
/// matching `NaSwinAttention` + `NaRotaryEmbedding3d` (`mmsr_block.py`, `rope.py`).
pub fn build_window_plan(
    size: [usize; 3],
    cfg: &SeedVr2DitConfig,
    shifted: bool,
) -> WindowPlan {
    let [t, h, w] = size;
    let total_tokens = t * h * w;
    let raw_windows = compute_720p_windows(size, cfg.window, shifted);

    // Collect each window's flat token indices & (wt, wh, ww) shape.
    struct Win {
        shape: [usize; 3],
        rows: Vec<i32>,
    }
    let mut wins: Vec<Win> = Vec::with_capacity(raw_windows.len());
    for [(t0, t1), (h0, h1), (w0, w1)] in raw_windows {
        let wt = t1 - t0;
        let wh = h1 - h0;
        let ww = w1 - w0;
        let mut rows = Vec::with_capacity(wt * wh * ww);
        for ti in t0..t1 {
            for hi in h0..h1 {
                let row_base = (ti * h + hi) * w;
                for wi in w0..w1 {
                    rows.push((row_base + wi) as i32);
                }
            }
        }
        wins.push(Win {
            shape: [wt, wh, ww],
            rows,
        });
    }

    // Stable sort by window token count matching Python `sorted(range(len), key=lengths.__getitem__)`.
    wins.sort_by_key(|win| win.rows.len());

    let mut fwd_rows = Vec::with_capacity(total_tokens);
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for win in &wins {
        let len = win.rows.len();
        fwd_rows.extend_from_slice(&win.rows);
        if let Some(last) = runs.last_mut()
            && last.1 == len
        {
            last.0 += 1;
        } else {
            runs.push((1, len));
        }
    }
    debug_assert_eq!(fwd_rows.len(), total_tokens);

    let mut inv_rows = vec![0i32; total_tokens];
    for (sorted_pos, &orig_idx) in fwd_rows.iter().enumerate() {
        inv_rows[orig_idx as usize] = sorted_pos as i32;
    }

    // Per-window F32 axial pixel RoPE (`linspace(1, max_freq/2, freq_count) * pi`).
    let half_head = cfg.head_dim / 2;
    let fc = cfg.rope_freq_count;
    let freqs: Vec<f64> = (0..fc)
        .map(|i| {
            let v = if fc <= 1 {
                1.0
            } else {
                1.0 + (f64::from(cfg.rope_max_freq) * 0.5 - 1.0) * (i as f64) / ((fc - 1) as f64)
            };
            v * std::f64::consts::PI
        })
        .collect();
    // Matches `torch.linspace(-1.0, 1.0, n)` (for n == 1, PyTorch emits `[-1.0]`).
    let linspace_m1_1 = |n: usize| -> Vec<f64> {
        if n <= 1 {
            vec![-1.0; n]
        } else {
            let denom = (n - 1) as f64;
            (0..n).map(|i| -1.0 + 2.0 * (i as f64) / denom).collect()
        }
    };

    let mut cos_f32 = vec![1.0_f32; total_tokens * half_head];
    let mut sin_f32 = vec![0.0_f32; total_tokens * half_head];
    let mut tok_off = 0usize;
    for win in &wins {
        let [wt, wh, ww] = win.shape;
        let pt = linspace_m1_1(wt);
        let ph = linspace_m1_1(wh);
        let pw = linspace_m1_1(ww);
        for &ct in &pt {
            for &ch in &ph {
                for &cw in &pw {
                    let base = tok_off * half_head;
                    for k in 0..fc {
                        let ang_t = ct * freqs[k];
                        cos_f32[base + k] = ang_t.cos() as f32;
                        sin_f32[base + k] = ang_t.sin() as f32;

                        let ang_h = ch * freqs[k];
                        cos_f32[base + fc + k] = ang_h.cos() as f32;
                        sin_f32[base + fc + k] = ang_h.sin() as f32;

                        let ang_w = cw * freqs[k];
                        cos_f32[base + 2 * fc + k] = ang_w.cos() as f32;
                        sin_f32[base + 2 * fc + k] = ang_w.sin() as f32;
                    }
                    // Remaining pairs `3*fc..half_head` keep `(cos=1.0, sin=0.0)` pass-through.
                    tok_off += 1;
                }
            }
        }
    }
    debug_assert_eq!(tok_off, total_tokens);

    WindowPlan {
        fwd_rows,
        inv_rows,
        runs,
        total_windows: wins.len(),
        cos_f32,
        sin_f32,
    }
}

/// Diffusers `get_timestep_embedding(t, dim, flip_sin_to_cos=False, downscale_freq_shift=0)`.
pub fn sinusoidal_timestep_embedding(timestep: f64, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0_f32; dim];
    let log_max = (10_000.0_f64).ln();
    for i in 0..half {
        let freq = (-log_max * (i as f64) / (half as f64)).exp();
        let angle = timestep * freq;
        out[i] = angle.sin() as f32;
        out[half + i] = angle.cos() as f32;
    }
    out
}

/// Upstream `VideoDiffusionInfer.timestep_transform` (`infer.py:92-119`), used when
/// `latent_noise_scale > 0.0`.
pub fn timestep_transform_latent_noise(
    raw_timestep: f64,
    latent_shape_hwc: [usize; 3],
    vt: usize,
    vs: usize,
) -> f64 {
    // Matches `model.py:217`: passes `latent.shape[1:]` = `[H_lat, W_lat, C_lat]` into
    // `timestep_transform`, so upstream reads `latents_shapes[:, 0]` = H_lat, `[:, 1]` = W_lat,
    // `[:, 2]` = C_lat!
    let frames = (latent_shape_hwc[0].saturating_sub(1) * vt + 1) as f64;
    let height = (latent_shape_hwc[1] * vs) as f64;
    let width = (latent_shape_hwc[2] * vs) as f64;
    let lin = |x1: f64, y1: f64, x2: f64, y2: f64, x: f64| -> f64 {
        let m = (y2 - y1) / (x2 - x1);
        let b = y1 - m * x1;
        m * x + b
    };
    let shift = if frames > 1.0 {
        lin(
            256.0 * 256.0 * 37.0,
            1.0,
            1280.0 * 720.0 * 145.0,
            5.0,
            height * width * frames,
        )
    } else {
        lin(256.0 * 256.0, 1.0, 1024.0 * 1024.0, 3.2, height * width)
    };
    let t = raw_timestep / SEEDVR2_FIXED_TIMESTEP;
    let shifted = (shift * t) / (1.0 + (shift - 1.0) * t);
    shifted * SEEDVR2_FIXED_TIMESTEP
}

/// Precompute static `txt_in(conditioning.positive)` and `emb_in(t = 1000.0)` AdaSingle base
/// vectors (`[2, 3, D]` with `scaleA - 1` baked in for fused `Ops::modulate`), memoized across
/// warm requests via `.reusable()`.
pub async fn dit_precompute_static<'r>(
    req: &mut Request<'r>,
    cfg: &SeedVr2DitConfig,
    dtype: DType,
) -> AuthorResult<DitStaticState<'r>> {
    req.check_cancelled()?;
    cfg.validate().map_err(AuthorError::Strassen)?;

    let sin_vec = sinusoidal_timestep_embedding(SEEDVR2_FIXED_TIMESTEP, cfg.sinusoidal_dim);
    let sin_t = req
        .import(HostTensor::from_f32_as(&sin_vec, [1, cfg.sinusoidal_dim], dtype)?)
        .await?;
    let ones_d = req
        .import(HostTensor::from_f32_as(&vec![1.0_f32; cfg.vid_dim], [1, 1, cfg.vid_dim], dtype)?)
        .await?;

    let cfg_c = cfg.clone();
    let inputs = (sin_t, ones_d);
    let outs = req
        .reusable()
        .compute_many(&inputs, move |ops, (sin_v, ones_v)| {
            let d = cfg_c.vid_dim;
            let cond = ops.slot(CONDITIONING_COMPONENT_NAME)?;
            let pos = cond.weight_tensor_cast("positive", &[cfg_c.text_tokens, cfg_c.txt_in_dim], dtype)?;
            let pos_3d = cond.reshape(pos, [1, cfg_c.text_tokens, cfg_c.txt_in_dim])?;

            let dit = ops.slot(DIT_COMPONENT_NAME)?;
            let txt_embed = dit.linear_bias("txt_in", pos_3d, d)?;

            let emb = dit.sub("emb_in");
            let h = emb.silu(emb.linear_bias("proj_in", sin_v, d)?)?;
            let h = emb.silu(emb.linear_bias("proj_hid", h, d)?)?;
            let raw_emb = emb.linear_bias("proj_out", h, 6 * d)?;
            // Channel-major unpack: `b (d l g) -> l g d` with l=2 (attn, mlp), g=3 (shift, scale, gate).
            let unpacked = dit.permute(dit.reshape(raw_emb, [d, 2, 3])?, &[1, 2, 0])?;

            // Bake `- 1.0` into `scaleA` (index g=1 for both attn and mlp) so each block's fused
            // `Ops::modulate` computes `(1 + ((scaleA - 1) + scaleB)) * RMSNorm(x) + (shiftA + shiftB)`
            // == `(scaleA + scaleB) * RMSNorm(x) + (shiftA + shiftB)` matching `AdaSingle` verbatim!
            let shift_col = dit.slice(unpacked, 1, 0, 1)?; // [2, 1, d]
            let scale_col = dit.slice(unpacked, 1, 1, 1)?; // [2, 1, d]
            let gate_col = dit.slice(unpacked, 1, 2, 1)?;  // [2, 1, d]
            let ones_2 = dit.expand(ones_v, &[2, 1, d])?;
            let scale_minus_one = dit.subtract(scale_col, ones_2)?;
            let emb_mod = dit.concat(&[shift_col, scale_minus_one, gate_col], 1)?; // [2, 3, d]

            Ok(vec![txt_embed, emb_mod])
        })
        .await?;

    let mut it = outs.into_iter();
    Ok(DitStaticState {
        txt_embed: it.next().expect("txt_embed"),
        emb_mod: it.next().expect("emb_mod"),
    })
}

/// Device-uploaded window plan tensors for one `(T, H, W)` patch grid.
pub(crate) struct DeviceWindowPlan<'r> {
    pub(crate) fwd_rows: Tensor<'r>,
    pub(crate) inv_rows: Tensor<'r>,
    pub(crate) cos: Tensor<'r>,
    pub(crate) sin: Tensor<'r>,
    runs: Vec<(usize, usize)>,
    total_windows: usize,
}

fn i32_host_tensor(vals: &[i32]) -> AuthorResult<HostTensor> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    HostTensor::from_raw(
        TensorDesc::new(vec![vals.len()], DType::I32, Layout::Contiguous),
        bytes,
    )
}

pub(crate) async fn upload_window_plan<'r>(
    req: &mut Request<'r>,
    plan: &WindowPlan,
    head_dim: usize,
) -> AuthorResult<DeviceWindowPlan<'r>> {
    let l = plan.fwd_rows.len();
    let fwd_rows = req.import(i32_host_tensor(&plan.fwd_rows)?).await?;
    let inv_rows = req.import(i32_host_tensor(&plan.inv_rows)?).await?;
    let cos = req
        .import(HostTensor::from_f32(&plan.cos_f32, [l, head_dim / 2])?)
        .await?;
    let sin = req
        .import(HostTensor::from_f32(&plan.sin_f32, [l, head_dim / 2])?)
        .await?;
    Ok(DeviceWindowPlan {
        fwd_rows,
        inv_rows,
        cos,
        sin,
        runs: plan.runs.clone(),
        total_windows: plan.total_windows,
    })
}

/// The most tokens the net takes at once for `frames` of `width` by `height`: a clip goes in pieces of whole latent frames.
pub(crate) fn most_tokens_at_once(frames: usize, width: usize, height: usize) -> usize {
    let in_a_frame = (width.div_ceil(16) * height.div_ceil(16)).max(1);
    // Mirrored up to 4n + 1 frames, of which the first is a latent frame of its own.
    let latents = (frames.max(1) + 2) / 4 + 1;
    in_a_frame * latents.min((SEEDVR2_DIT_MAX_PIECE_TOKENS / in_a_frame).max(1))
}

/// What a block needs on a card at least for so many tokens, beside its weights, with what it reads and leaves, by the planner with
/// the windows in 8 parts. `a_block_fits_wherever_it_is_let_in` compares them.
pub(crate) fn least_bytes_of_a_block(tokens: usize) -> u64 {
    tokens as u64 * 36_200 + (64 << 20)
}

/// `runs` of `(windows, tokens in each)`, in their order, in groups that have about a `stripes`-th of the tokens each.
pub(crate) fn windows_in_stripes(runs: &[(usize, usize)], stripes: usize) -> Vec<Vec<(usize, usize)>> {
    if stripes < 2 {
        return vec![runs.to_vec()];
    }
    let most = runs.iter().map(|&(count, len)| count * len).sum::<usize>().div_ceil(stripes);
    let (mut groups, mut filled) = (vec![vec![]], 0);
    for &(mut count, len) in runs {
        while count > 0 {
            if filled > 0 && filled + len > most {
                groups.push(vec![]);
                filled = 0;
            }
            let taken = (most.saturating_sub(filled) / len).clamp(1, count);
            groups.last_mut().expect("one at least").push((taken, len));
            filled += taken * len;
            count -= taken;
        }
    }
    groups
}

/// Record one `NaMMSRTransformerBlock` (`blocks.{block_idx}`) on `Ops<'g>`. The video's windows, and its tokens in the MLP, go in
/// `stripes` parts, for a card with little memory.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dit_block_ops<'g>(
    dit: &Ops<'g>,
    block_idx: usize,
    vid: Value<'g>,       // [1, L, D]
    txt: Value<'g>,       // [1, T_txt, D]
    emb_mod: Value<'g>,   // [2, 3, D]
    fwd_rows: Value<'g>,  // [L] I32
    inv_rows: Value<'g>,  // [L] I32
    cos: Value<'g>,       // [L, D_h/2] F32
    sin: Value<'g>,       // [L, D_h/2] F32
    runs: &[(usize, usize)],
    total_windows: usize,
    cfg: &SeedVr2DitConfig,
    vid_tokens: usize,
    stripes: usize,
    dtype: DType,
) -> AuthorResult<(Value<'g>, Value<'g>)> {
    let d = cfg.vid_dim;
    let h = cfg.heads;
    let hd = cfg.head_dim;
    let eps = cfg.norm_eps;
    let t_txt = cfg.text_tokens;
    let mlp_h = cfg.mlp_hidden_dim();

    dit.block(block_idx, "blocks", |b| {
        let ada_param = |branch: &str, layer_idx: usize, layer_name: &str| -> AuthorResult<(Value<'g>, Value<'g>, Value<'g>)> {
            let ada = b.sub("ada").sub(branch);
            let sa = b.reshape(b.slice(b.slice(emb_mod, 0, layer_idx, 1)?, 1, 0, 1)?, [1, d])?;
            let sca = b.reshape(b.slice(b.slice(emb_mod, 0, layer_idx, 1)?, 1, 1, 1)?, [1, d])?;
            let ga = b.reshape(b.slice(b.slice(emb_mod, 0, layer_idx, 1)?, 1, 2, 1)?, [1, d])?;

            let sb = b.reshape(
                ada.weight_tensor_cast(&format!("{layer_name}_shift"), &[d], dtype)?,
                [1, d],
            )?;
            let scb = b.reshape(
                ada.weight_tensor_cast(&format!("{layer_name}_scale"), &[d], dtype)?,
                [1, d],
            )?;
            let gb = b.reshape(
                ada.weight_tensor_cast(&format!("{layer_name}_gate"), &[d], dtype)?,
                [1, d],
            )?;
            Ok((b.add(sa, sb)?, b.add(sca, scb)?, b.add(ga, gb)?))
        };

        // 1. Attention pre-norm + AdaSingle(mode="in").
        let (v_shift, v_scale, v_gate) = ada_param("vid", 0, "attn")?;
        let (t_shift, t_scale, t_gate) = ada_param("txt", 0, "attn")?;
        let vid_in = b.modulate(
            vid,
            &Mod { shift: Some(v_shift), scale: v_scale, rows: Rows::PerBatch },
            Norm::RMS,
            eps,
        )?;
        let txt_in = b.modulate(
            txt,
            &Mod { shift: Some(t_shift), scale: t_scale, rows: Rows::PerBatch },
            Norm::RMS,
            eps,
        )?;

        // 2. `NaSwinAttention`:
        let attn = b.sub("attn");
        // Text QKV + per-head RMSNorm (no RoPE on text stream).
        let txt_qkv = attn.reshape(
            attn.sub("proj_qkv").linear("txt", txt_in, 3 * d)?,
            [1, t_txt, 3, h, hd],
        )?;
        let tq = attn.sub("norm_q").rms_norm_weighted(
            "txt",
            attn.reshape(attn.slice(txt_qkv, 2, 0, 1)?, [1, t_txt, h, hd])?,
            eps,
        )?;
        let tk = attn.sub("norm_k").rms_norm_weighted(
            "txt",
            attn.reshape(attn.slice(txt_qkv, 2, 1, 1)?, [1, t_txt, h, hd])?,
            eps,
        )?;
        let tv = attn.reshape(attn.slice(txt_qkv, 2, 2, 1)?, [1, t_txt, h, hd])?;

        // Windows attend by themselves, so with little memory a few at a time are gathered, projected and attended.
        let mut vid_pieces: Vec<Value<'g>> = Vec::with_capacity(runs.len());
        let mut txt_sum_f32: Option<Value<'g>> = None;
        let mut from = 0usize;
        for runs in windows_in_stripes(runs, stripes) {
            let tokens: usize = runs.iter().map(|&(count, len)| count * len).sum();
            let whole = tokens == vid_tokens;
            let rows = |table, start| if whole { Ok(table) } else { attn.slice(table, 0, start, tokens) };
            // Video tokens in length-sorted window order, QKV, per-head QK-norm, RoPE.
            let vid_sorted = attn.gather_rows(vid_in, rows(fwd_rows, from)?, 1)?;
            let vid_qkv = attn.reshape(attn.sub("proj_qkv").linear("vid", vid_sorted, 3 * d)?, [1, tokens, 3, h, hd])?;
            let part = |which| attn.reshape(attn.slice(vid_qkv, 2, which, 1)?, [1, tokens, h, hd]);
            let vq_n = attn.sub("norm_q").rms_norm_weighted("vid", part(0)?, eps)?;
            let vk_n = attn.sub("norm_k").rms_norm_weighted("vid", part(1)?, eps)?;
            let vv = part(2)?;
            let (cos, sin) = (rows(cos, from)?, rows(sin, from)?);
            let vq = attn.rope(vq_n, cos, sin, true, 10_000.0)?;
            let vk = attn.rope(vk_n, cos, sin, true, 10_000.0)?;

            // Equal-length window runs: batch `count` windows of `win_len` tokens + `t_txt` text tokens.
            let mut off = 0usize;
            for (count, win_len) in runs {
                let run_toks = count * win_len;
                let rq = attn.reshape(attn.slice(vq, 1, off, run_toks)?, [count, win_len, h, hd])?;
                let rk = attn.reshape(attn.slice(vk, 1, off, run_toks)?, [count, win_len, h, hd])?;
                let rv = attn.reshape(attn.slice(vv, 1, off, run_toks)?, [count, win_len, h, hd])?;

                let (etq, etk, etv) = if count == 1 {
                    (tq, tk, tv)
                } else {
                    (
                        attn.expand(tq, &[count, t_txt, h, hd])?,
                        attn.expand(tk, &[count, t_txt, h, hd])?,
                        attn.expand(tv, &[count, t_txt, h, hd])?,
                    )
                };
                let cat_q = attn.concat(&[rq, etq], 1)?;
                let cat_k = attn.concat(&[rk, etk], 1)?;
                let cat_v = attn.concat(&[rv, etv], 1)?;

                let ao = attn.attention(cat_q, &[(cat_k, cat_v)], &Attn::new(h, h, hd))?;
                let ov = attn.reshape(attn.slice(ao, 1, 0, win_len)?, [1, run_toks, d])?;
                vid_pieces.push(if stripes > 1 { attn.sub("proj_out").linear_bias("vid", ov, d)? } else { ov });

                let ot = attn.cast(attn.slice(ao, 1, win_len, t_txt)?, DType::F32)?;
                for c in 0..count {
                    let w_txt = if count == 1 { ot } else { attn.slice(ot, 0, c, 1)? };
                    txt_sum_f32 = Some(match txt_sum_f32 {
                        None => w_txt,
                        Some(acc) => attn.add(acc, w_txt)?,
                    });
                }
                off += run_toks;
            }
            from += tokens;
        }
        debug_assert_eq!(from, vid_tokens);

        let vid_cat = if vid_pieces.len() == 1 {
            vid_pieces[0]
        } else {
            attn.concat(&vid_pieces, 1)?
        };
        let vid_proj = if stripes > 1 { vid_cat } else { attn.sub("proj_out").linear_bias("vid", vid_cat, d)? };
        let vid_attn_out = attn.gather_rows(vid_proj, inv_rows, 1)?;

        let txt_mean = attn.cast(
            attn.scale(
                txt_sum_f32.expect("at least one window"),
                1.0 / (total_windows as f32),
            )?,
            dtype,
        )?;
        let txt_attn_out = attn
            .sub("proj_out")
            .linear_bias("txt", attn.reshape(txt_mean, [1, t_txt, d])?, d)?;

        // 3. Attention AdaSingle(mode="out") + residual.
        let vid = b.gate_residual(vid, vid_attn_out, v_gate, Rows::PerBatch, GateMode::Linear)?;
        let txt = b.gate_residual(txt, txt_attn_out, t_gate, Rows::PerBatch, GateMode::Linear)?;

        // 4. MLP pre-norm + AdaSingle(mode="in") -> GELU(tanh) 4× MLP -> AdaSingle(mode="out") + residual.
        let (vm_shift, vm_scale, vm_gate) = ada_param("vid", 1, "mlp")?;
        let (tm_shift, tm_scale, tm_gate) = ada_param("txt", 1, "mlp")?;
        let txt_m_in = b.modulate(
            txt,
            &Mod { shift: Some(tm_shift), scale: tm_scale, rows: Rows::PerBatch },
            Norm::RMS,
            eps,
        )?;

        let mlp_v = b.sub("mlp").sub("vid");
        // With its norm, which goes straight to 8 bits for `proj_in`: cut behind it, it would be rounded to 16 in between.
        let of_rows = |x| {
            let x = b.modulate(x, &Mod { shift: Some(vm_shift), scale: vm_scale, rows: Rows::PerBatch }, Norm::RMS, eps)?;
            mlp_v.linear_bias("proj_out", mlp_v.gelu(mlp_v.linear_bias("proj_in", x, mlp_h)?)?, d)
        };
        let vid_mlp_out = if stripes > 1 {
            let step = vid_tokens.div_ceil(stripes);
            let made = (0..vid_tokens).step_by(step).map(|from| of_rows(b.slice(vid, 1, from, step.min(vid_tokens - from))?));
            b.concat(&made.collect::<AuthorResult<Vec<_>>>()?, 1)?
        } else {
            of_rows(vid)?
        };

        let mlp_t = b.sub("mlp").sub("txt");
        let tm_h = mlp_t.gelu(mlp_t.linear_bias("proj_in", txt_m_in, mlp_h)?)?;
        let txt_mlp_out = mlp_t.linear_bias("proj_out", tm_h, d)?;

        let vid_next = b.gate_residual(vid, vid_mlp_out, vm_gate, Rows::PerBatch, GateMode::Linear)?;
        let txt_next = b.gate_residual(txt, txt_mlp_out, tm_gate, Rows::PerBatch, GateMode::Linear)?;
        Ok((vid_next, txt_next))
    })
}

/// Run one-step distilled `NaDiT` restoration on a `[T, H_lat, W_lat, C]` scaled latent and
/// matching Gaussian `noise` (`[T, H_lat, W_lat, C]`), splitting along time into pieces of at most
/// `SEEDVR2_DIT_MAX_PIECE_TOKENS` (`131072`) 2×2 patch tokens and executing block-by-block.
///
/// Returns restored scaled latent `[T, H_lat, W_lat, C]` (`x_0 = noise - v`) on host `f32`.
#[allow(clippy::too_many_arguments)]
pub async fn dit_denoise_latent<'r>(
    req: &mut Request<'r>,
    cfg: &SeedVr2DitConfig,
    static_state: &DitStaticState<'r>,
    latent_thwc_f32: &[f32],
    noise_thwc_f32: &[f32],
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
    dtype: DType,
) -> AuthorResult<Vec<f32>> {
    req.check_cancelled()?;
    cfg.validate().map_err(AuthorError::Strassen)?;
    let c = cfg.vid_out_channels;
    if t_lat == 0
        || h_lat == 0
        || w_lat == 0
        || !h_lat.is_multiple_of(cfg.patch_size[1])
        || !w_lat.is_multiple_of(cfg.patch_size[2])
    {
        return Err(AuthorError::InvalidShape {
            op: "dit_denoise_latent".into(),
            detail: format!(
                "invalid latent shape [{t_lat}, {h_lat}, {w_lat}] for patch {:?}",
                cfg.patch_size
            ),
        });
    }
    let expected = t_lat
        .checked_mul(h_lat)
        .and_then(|n| n.checked_mul(w_lat))
        .and_then(|n| n.checked_mul(c))
        .ok_or_else(|| AuthorError::InvalidShape {
            op: "dit_denoise_latent".into(),
            detail: "latent tensor size overflow".into(),
        })?;
    if latent_thwc_f32.len() != expected || noise_thwc_f32.len() != expected {
        return Err(AuthorError::InvalidShape {
            op: "dit_denoise_latent".into(),
            detail: format!(
                "latent ({}) / noise ({}) len != expected {expected}",
                latent_thwc_f32.len(),
                noise_thwc_f32.len()
            ),
        });
    }
    let ph = h_lat / cfg.patch_size[1];
    let pw = w_lat / cfg.patch_size[2];
    let tokens_per_frame = ph * pw;
    let piece_frames = (SEEDVR2_DIT_MAX_PIECE_TOKENS / tokens_per_frame.max(1)).max(1);

    let mut out_thwc = vec![0.0_f32; t_lat * h_lat * w_lat * c];
    let frame_elems = h_lat * w_lat * c;
    let in_c = cfg.vid_in_channels;

    let mut f_start = 0usize;
    while f_start < t_lat {
        req.check_cancelled()?;
        let f_end = (f_start + piece_frames).min(t_lat);
        let pt = f_end - f_start;
        let vid_tokens = pt * ph * pw;

        // Pack `[pt, h_lat, w_lat, 2*c + 1]` = `[noise, latent, 1.0]` directly into patched
        // `[1, vid_tokens, 2*2*(2*c+1)]` matching `NaPatchIn` (`(T 1) (H 2) (W 2) c -> T H W (2 2 c)`).
        let patch_in_dim = cfg.patch_in_dim();
        let mut patched = vec![0.0_f32; vid_tokens * patch_in_dim];
        for ti in 0..pt {
            let src_frame = (f_start + ti) * frame_elems;
            for hi in 0..ph {
                for wi in 0..pw {
                    let tok_base = ((ti * ph + hi) * pw + wi) * patch_in_dim;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let y = hi * 2 + dy;
                            let x = wi * 2 + dx;
                            let px_off = src_frame + (y * w_lat + x) * c;
                            let dst_off = tok_base + (dy * 2 + dx) * in_c;
                            patched[dst_off..dst_off + c]
                                .copy_from_slice(&noise_thwc_f32[px_off..px_off + c]);
                            patched[dst_off + c..dst_off + 2 * c]
                                .copy_from_slice(&latent_thwc_f32[px_off..px_off + c]);
                            patched[dst_off + 2 * c] = 1.0;
                        }
                    }
                }
            }
        }
        let patched_t = req
            .import(HostTensor::from_f32_as(&patched, [1, vid_tokens, patch_in_dim], dtype)?)
            .await?;

        // Build and upload both unshifted (even layers) and shifted (odd layers) window plans ONCE per piece.
        let plan_even = build_window_plan([pt, ph, pw], cfg, false);
        let plan_odd = build_window_plan([pt, ph, pw], cfg, true);
        let dev_even = upload_window_plan(req, &plan_even, cfg.head_dim).await?;
        let dev_odd = upload_window_plan(req, &plan_odd, cfg.head_dim).await?;

        let stripes = req.memory_phase(MemoryPhase::PreDenoise { rows: vid_tokens, ffn_dim: cfg.mlp_hidden_dim() }).ffn_row_stripes;

        // 1. `vid_in.proj`.
        let d = cfg.vid_dim;
        let mut vid = req
            .compute(&patched_t, move |ops, p_v| {
                let dit = ops.slot(DIT_COMPONENT_NAME)?;
                dit.sub("vid_in").linear_bias("proj", p_v, d)
            })
            .await?;
        drop(patched_t);
        let mut txt = static_state.txt_embed.clone();

        // 2. 36 `NaMMSRTransformerBlock`s executed block-by-block (6 GiB VRAM friendly!).
        for i in 0..cfg.num_layers {
            req.check_cancelled()?;
            let wp = if i % 2 == 0 { &dev_even } else { &dev_odd };
            let cfg_b = cfg.clone();
            let runs_b = wp.runs.clone();
            let total_w = wp.total_windows;
            let blk_in = (
                vid,
                txt,
                static_state.emb_mod.clone(),
                wp.fwd_rows.clone(),
                wp.inv_rows.clone(),
                wp.cos.clone(),
                wp.sin.clone(),
            );
            let mut outs = req
                .compute_many(&blk_in, move |ops, vals| {
                    let (v_v, t_v, emb_v, fwd_v, inv_v, cos_v, sin_v) = vals;
                    let dit = ops.slot(DIT_COMPONENT_NAME)?;
                    let (vn, tn) = dit_block_ops(
                        &dit,
                        i,
                        v_v,
                        t_v,
                        emb_v,
                        fwd_v,
                        inv_v,
                        cos_v,
                        sin_v,
                        &runs_b,
                        total_w,
                        &cfg_b,
                        vid_tokens,
                        stripes,
                        dtype,
                    )?;
                    Ok(vec![vn, tn])
                })
                .await?;
            txt = outs.pop().expect("txt_next");
            vid = outs.pop().expect("vid_next");
        }
        drop(txt);
        drop(dev_even);
        drop(dev_odd);

        // 3. `vid_out.proj` -> readback velocity `[1, vid_tokens, 64]` -> unpatchify + `x_0 = noise - v`.
        let patch_out_dim = cfg.patch_out_dim();
        let vel_t = req
            .compute(&vid, move |ops, v_v| {
                let dit = ops.slot(DIT_COMPONENT_NAME)?;
                dit.sub("vid_out").linear_bias("proj", v_v, patch_out_dim)
            })
            .await?;
        drop(vid);
        let vel_f32 = req.readback(&vel_t).await?.to_f32()?;
        drop(vel_t);

        for ti in 0..pt {
            let dst_frame = (f_start + ti) * frame_elems;
            for hi in 0..ph {
                for wi in 0..pw {
                    let tok_base = ((ti * ph + hi) * pw + wi) * patch_out_dim;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let y = hi * 2 + dy;
                            let x = wi * 2 + dx;
                            let px_off = dst_frame + (y * w_lat + x) * c;
                            let src_off = tok_base + (dy * 2 + dx) * c;
                            for ch in 0..c {
                                // One-step Euler lerp at t = 1000.0 (sigma = 1.0): x_0 = noise - v_pred.
                                out_thwc[px_off + ch] =
                                    noise_thwc_f32[px_off + ch] - vel_f32[src_off + ch];
                            }
                        }
                    }
                }
            }
        }

        f_start = f_end;
        req.count(f_end.div_ceil(piece_frames), t_lat.div_ceil(piece_frames), "pieces");
    }

    Ok(out_thwc)
}
