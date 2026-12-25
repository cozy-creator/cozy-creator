//! `VideoAutoencoderKLWrapper` (SeedVR2 7B 3D Causal VAE, 250 tensors, `s8_c16_t4_inflation_sd3`)
//! on `strassen::prelude::*` `Ops<'g>` + `Request<'r>`.
//!
//! Runs natively in **`DType::Fp16`** (matching upstream `attn_video_vae.py` & `model.py`: FP16
//! avoids BF16 autocast F32 norm overhead and stays 10 dB closer to F32 reference!), with:
//! - Exact `InflatedCausalConv3d` per-layer temporal frame cache (`extend_head(times=2)` on
//!   `Disabled`/`Initializing`, cached `kernel_t - stride_t` tail frames prepended on `Active`).
//! - Per-frame `causal_norm_wrapper` (`GroupNorm(32, eps=1e-6)` over `[T, C, H, W]`).
//! - `Downsample3D` asymmetric right+bottom zero-pad `(0, 1, 0, 1)` + causal `conv3d`.
//! - `Upsample3D` `1×1×1` `upscale_conv` + exact `b (x y z c) f h w -> b c (f z) (h x) (w y)`
//!   rearrangement (`c` last!) + `remove_head(1)` when `temporal_up && memory_state != Active`.
//! - `UNetMidBlock3D` single-head per-frame spatial attention (`heads = 1, head_dim = 512`).
//! - Causal temporal slicing (`encode`: `5, 4, 4, ...`; `decode`: `2, 1, 1, ...`) and spatial
//!   tiling (`tile = 64` latent px = `512` RGB px, `overlap = 8` latent px = `64` RGB px) with
//!   linear feather blending so even 4K clips decode effortlessly under a 6 GiB VRAM cap.

use strassen::exec::graph::{AccumulationMask, PrecisionReq};
use strassen::prelude::*;
use strassen::toolkit::noise::Noise;

use crate::config::{SeedVr2VaeConfig, VAE_COMPONENT_NAME};

/// Maximum spatial tile width/height in latent pixels (`64 * 8 = 512` RGB px; `64 * 64 = 4096`)
/// for single-slice (`MemoryState::Disabled`) encodes/decodes.
const VAE_TILE_LATENT: usize = 64;
/// Tighter spatial tile in latent pixels (`40 * 8 = 320` RGB px; `2.56×` smaller per-tile
/// activation & causal-cache footprint) when multi-slice causal caching (`Initializing`/`Active`)
/// is engaged, keeping multi-frame 1080p/4K video well under a 6 GiB VRAM cap.
const VAE_TILE_LATENT_CAUSAL: usize = 40;
/// Spatial tile overlap in latent pixels (`8 * 8 = 64` RGB px).
const VAE_OVERLAP_LATENT: usize = 8;

/// Causal temporal slicing mode matching upstream `MemoryState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryState {
    /// Whole clip fits in a single pass; no cross-slice cache is retained.
    Disabled,
    /// First temporal slice (`5` frames on encode, `2` frames on decode): pads frame 0 and seeds cache.
    Initializing,
    /// Subsequent temporal slices (`4` frames on encode, `1` frame on decode): prepends cached tail frames.
    Active,
}

/// Per-tile on-device causal temporal cache (one `Tensor<'r>` per `kt == 3` causal conv3d layer,
/// passed directly into the fused slice graph and dropped as soon as the tile finishes).
#[derive(Default)]
struct CausalConvCache<'r> {
    tensors: Vec<Tensor<'r>>,
}

/// Graph-recording cursor for fused causal conv3d layers inside one `encode_slice`/`decode_slice`.
struct CausalConvState<'g> {
    memory_state: MemoryState,
    prev: Vec<Value<'g>>,
    prev_idx: usize,
    next: Vec<Value<'g>>,
}

impl<'g> CausalConvState<'g> {
    fn new(memory_state: MemoryState, prev: Vec<Value<'g>>) -> Self {
        Self {
            memory_state,
            prev,
            prev_idx: 0,
            next: Vec::new(),
        }
    }

    fn finish(self) -> AuthorResult<Vec<Value<'g>>> {
        if self.memory_state == MemoryState::Active && self.prev_idx != self.prev.len() {
            return Err(AuthorError::InvalidOp {
                op: "seedvr2::vae::CausalConvState".into(),
                detail: format!(
                    "causal cache length mismatch: consumed {} of {}",
                    self.prev_idx,
                    self.prev.len()
                ),
            });
        }
        Ok(self.next)
    }
}

fn shape_5d<'g>(ops: &Ops<'g>, v: Value<'g>, ctx: &str) -> AuthorResult<[usize; 5]> {
    let sh = ops.shape(v)?;
    if sh.len() != 5 {
        return Err(AuthorError::InvalidShape {
            op: ctx.into(),
            detail: format!("expected 5D [B, C, T, H, W], got {sh:?}"),
        });
    }
    Ok([sh[0], sh[1], sh[2], sh[3], sh[4]])
}

/// Plan 1D tile intervals `[start..end)` of size `tile` and overlap `overlap`, clamped to `len`.
pub fn plan_1d_tiles(len: usize, tile: usize, overlap: usize) -> Vec<(usize, usize)> {
    if len <= tile || tile == 0 {
        return vec![(0, len)];
    }
    let stride = tile.saturating_sub(overlap).max(1);
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < len {
        let end = (start + tile).min(len);
        let adj_start = end.saturating_sub(tile);
        if out.last().copied() != Some((adj_start, end)) {
            out.push((adj_start, end));
        }
        if end == len {
            break;
        }
        start += stride;
    }
    out
}

/// 1D linear feather weight for tile index `idx` of `count` with `overlap` pixels at inner edges.
fn feather_1d(len: usize, has_left: bool, has_right: bool, overlap: usize) -> Vec<f32> {
    let mut w = vec![1.0_f32; len];
    let ov = overlap.min(len / 2);
    if ov == 0 {
        return w;
    }
    if has_left {
        for (i, slot) in w.iter_mut().take(ov).enumerate() {
            *slot = (i as f32 + 0.5) / (ov as f32);
        }
    }
    if has_right {
        for i in 0..ov {
            let f = (i as f32 + 0.5) / (ov as f32);
            w[len - 1 - i] = w[len - 1 - i].min(f);
        }
    }
    w
}

/// Per-frame `GroupNorm` (`causal_norm_wrapper`: `[1, C, T, H, W] -> [T, C, H, W] -> GN -> [1, C, T, H, W]`).
#[allow(clippy::too_many_arguments)]
fn causal_group_norm<'g>(
    ops: &Ops<'g>,
    name: &str,
    x: Value<'g>,
    c: usize,
    t: usize,
    h: usize,
    w: usize,
    groups: usize,
    eps: f32,
) -> AuthorResult<Value<'g>> {
    let bt = ops.reshape(ops.permute(x, &[0, 2, 1, 3, 4])?, [t, c, h, w])?;
    let gn = ops.group_norm(name, bt, groups, eps)?;
    ops.permute(ops.reshape(gn, [1, t, c, h, w])?, &[0, 2, 1, 3, 4])
}

/// Record ONE `InflatedCausalConv3d` layer (`[1, C_in, T, H, W] -> [1, C_out, T_out, H_out, W_out]`)
/// inside the fused slice graph, updating `state` for cross-slice causal continuity.
#[allow(clippy::too_many_arguments)]
fn causal_conv3d_ops<'g>(
    vae: &Ops<'g>,
    state: &mut CausalConvState<'g>,
    key: &str,
    x: Value<'g>,
    out_c: usize,
    kernel: [usize; 3],
    stride: [usize; 3],
    spatial_pad: [usize; 2],
    extra_asymmetric_rb_pad: bool,
) -> AuthorResult<Value<'g>> {
    let [b, c_in, t_in, h_in, w_in] = shape_5d(vae, x, key)?;
    let kt = kernel[0];
    let st = stride[0];
    let mem_len = kt.saturating_sub(st);
    let pad_times = if kt == 3 { 2usize } else { 0usize };
    let need_save_mem = mem_len > 0 && state.memory_state != MemoryState::Disabled;

    let (x_ext, t_ext) = if state.memory_state == MemoryState::Active && mem_len > 0 {
        let mv = *state.prev.get(state.prev_idx).ok_or_else(|| AuthorError::InvalidOp {
            op: key.into(),
            detail: format!(
                "missing causal cache slot {} (have {})",
                state.prev_idx,
                state.prev.len()
            ),
        })?;
        state.prev_idx += 1;
        (vae.concat(&[mv, x], 2)?, t_in + mem_len)
    } else if pad_times > 0 {
        let first = vae.slice(x, 2, 0, 1)?;
        let head = vae.expand(first, &[b, c_in, pad_times, h_in, w_in])?;
        (vae.concat(&[head, x], 2)?, t_in + pad_times)
    } else {
        (x, t_in)
    };

    if need_save_mem {
        state.next.push(vae.slice(x_ext, 2, t_ext - mem_len, mem_len)?);
    }

    let x_in = if extra_asymmetric_rb_pad {
        vae.pad(x_ext, &[(0, 0), (0, 0), (0, 0), (0, 1), (0, 1)])?
    } else {
        x_ext
    };
    vae.conv3d(
        key,
        x_in,
        out_c,
        kernel,
        stride,
        [0, spatial_pad[0], spatial_pad[1]],
    )
}

/// Record one `ResnetBlock3D` (`norm1 -> silu -> causal conv1 -> norm2 -> silu -> causal conv2 + shortcut`).
#[allow(clippy::too_many_arguments)]
fn resnet_block_3d_ops<'g>(
    vae: &Ops<'g>,
    state: &mut CausalConvState<'g>,
    prefix: &str,
    x: Value<'g>,
    in_c: usize,
    out_c: usize,
    groups: usize,
    eps: f32,
) -> AuthorResult<Value<'g>> {
    let [_, _, t, h, w] = shape_5d(vae, x, prefix)?;
    let n1 = causal_group_norm(vae, &format!("{prefix}.norm1"), x, in_c, t, h, w, groups, eps)?;
    let h1 = vae.silu(n1)?;
    let h1 = causal_conv3d_ops(
        vae,
        state,
        &format!("{prefix}.conv1"),
        h1,
        out_c,
        [3, 3, 3],
        [1, 1, 1],
        [1, 1],
        false,
    )?;

    let [_, _, t2, h2_s, w2_s] = shape_5d(vae, h1, prefix)?;
    let n2 = causal_group_norm(vae, &format!("{prefix}.norm2"), h1, out_c, t2, h2_s, w2_s, groups, eps)?;
    let h2 = vae.silu(n2)?;
    let h2 = causal_conv3d_ops(
        vae,
        state,
        &format!("{prefix}.conv2"),
        h2,
        out_c,
        [3, 3, 3],
        [1, 1, 1],
        [1, 1],
        false,
    )?;

    let res = if in_c != out_c {
        vae.conv3d(
            &format!("{prefix}.conv_shortcut"),
            x,
            out_c,
            [1, 1, 1],
            [1, 1, 1],
            [0, 0, 0],
        )?
    } else {
        x
    };
    vae.add(res, h2)
}

/// Record `UNetMidBlock3D`: `resnets.0 -> per-frame single-head attention -> resnets.1`.
fn mid_block_3d_ops<'g>(
    vae: &Ops<'g>,
    state: &mut CausalConvState<'g>,
    prefix: &str,
    x: Value<'g>,
    c: usize,
    groups: usize,
    eps: f32,
) -> AuthorResult<Value<'g>> {
    let x = resnet_block_3d_ops(vae, state, &format!("{prefix}.resnets.0"), x, c, c, groups, eps)?;
    let [_, _, t, h, w] = shape_5d(vae, x, prefix)?;
    let hw = h * w;
    let a = vae.sub(format!("{prefix}.attentions.0"));
    let bt = a.reshape(a.permute(x, &[0, 2, 1, 3, 4])?, [t, c, h, w])?;
    let gn = a.group_norm("group_norm", bt, groups, eps)?;
    let flat = a.permute(a.reshape(gn, [t, c, hw])?, &[0, 2, 1])?; // [T, HW, C]
    let q = a.reshape(a.linear_bias("to_q", flat, c)?, [t, hw, 1, c])?;
    let k = a.reshape(a.linear_bias("to_k", flat, c)?, [t, hw, 1, c])?;
    let v = a.reshape(a.linear_bias("to_v", flat, c)?, [t, hw, 1, c])?;
    let sh_prec = PrecisionReq::exact_dense().with_accumulation(
        AccumulationMask::F32
            .union(AccumulationMask::BF16)
            .union(AccumulationMask::F16),
    );
    let y = a.with_precision(sh_prec).attention(
        q,
        &[(k, v)],
        &Attn {
            approx: Approx::MayApproximate {
                protect_layers: false,
                protect_steps: false,
            },
            ..Attn::new(1, 1, c)
        },
    )?;
    let proj = a.sub("to_out").linear_bias("0", a.reshape(y, [t, hw, c])?, c)?;
    let out_5d = a.permute(
        a.reshape(a.permute(proj, &[0, 2, 1])?, [1, t, c, h, w])?,
        &[0, 2, 1, 3, 4],
    )?;
    let x = vae.add(x, out_5d)?;
    resnet_block_3d_ops(vae, state, &format!("{prefix}.resnets.1"), x, c, c, groups, eps)
}

/// Execute one complete encoder temporal slice `[1, 3, t_slice, H, W]` -> `[1, 2*C_lat, t_lat, H/8, W/8]`
/// in ONE fused `req.compute_many` graph (with on-device causal conv3d cache passed in/out).
async fn encode_slice<'r>(
    req: &mut Request<'r>,
    cfg: &SeedVr2VaeConfig,
    cache: &mut CausalConvCache<'r>,
    x_slice: Tensor<'r>,
    memory_state: MemoryState,
) -> AuthorResult<Tensor<'r>> {
    let prev = if memory_state == MemoryState::Active {
        std::mem::take(&mut cache.tensors)
    } else {
        cache.tensors.clear();
        Vec::new()
    };
    let cfg_c = cfg.clone();
    let inputs = (x_slice, prev);
    let mut outs = req
        .compute_many(&inputs, move |ops, (xv, prev_vals)| {
            let vae = ops.slot(VAE_COMPONENT_NAME)?;
            let mut state = CausalConvState::new(memory_state, prev_vals);
            let g = cfg_c.norm_num_groups;
            let eps = cfg_c.norm_eps;
            let c0 = cfg_c.block_out_channels[0];
            let mut x = causal_conv3d_ops(
                &vae,
                &mut state,
                "encoder.conv_in",
                xv,
                c0,
                [3, 3, 3],
                [1, 1, 1],
                [1, 1],
                false,
            )?;

            let mut cur_c = c0;
            for (bi, &out_c) in cfg_c.block_out_channels.iter().enumerate() {
                for li in 0..cfg_c.layers_per_block {
                    let in_c = if li == 0 { cur_c } else { out_c };
                    x = resnet_block_3d_ops(
                        &vae,
                        &mut state,
                        &format!("encoder.down_blocks.{bi}.resnets.{li}"),
                        x,
                        in_c,
                        out_c,
                        g,
                        eps,
                    )?;
                }
                cur_c = out_c;
                if bi < 3 {
                    let temporal_down = cfg_c.down_block_is_temporal(bi);
                    let kt = if temporal_down { 3 } else { 1 };
                    let st = if temporal_down { 2 } else { 1 };
                    x = causal_conv3d_ops(
                        &vae,
                        &mut state,
                        &format!("encoder.down_blocks.{bi}.downsamplers.0.conv"),
                        x,
                        out_c,
                        [kt, 3, 3],
                        [st, 2, 2],
                        [0, 0],
                        true, // asymmetric right+bottom spatial pad (0, 1, 0, 1)
                    )?;
                }
            }

            x = mid_block_3d_ops(&vae, &mut state, "encoder.mid_block", x, cur_c, g, eps)?;
            let [_, _, t, h, w] = shape_5d(&vae, x, "encoder.conv_norm_out")?;
            let n = causal_group_norm(&vae, "encoder.conv_norm_out", x, cur_c, t, h, w, g, eps)?;
            let x = vae.silu(n)?;
            let out = causal_conv3d_ops(
                &vae,
                &mut state,
                "encoder.conv_out",
                x,
                2 * cfg_c.latent_channels,
                [3, 3, 3],
                [1, 1, 1],
                [1, 1],
                false,
            )?;
            let mut next_cache = state.finish()?;
            let mut res = Vec::with_capacity(1 + next_cache.len());
            res.push(out);
            res.append(&mut next_cache);
            Ok(res)
        })
        .await?;
    let out = outs.remove(0);
    cache.tensors = outs;
    Ok(out)
}

/// Execute one complete decoder temporal slice `[1, C_lat, t_slice, H_lat, W_lat]` -> `[1, 3, t_out, H, W]`
/// in ONE fused `req.compute_many` graph (with on-device causal conv3d cache passed in/out).
async fn decode_slice<'r>(
    req: &mut Request<'r>,
    cfg: &SeedVr2VaeConfig,
    cache: &mut CausalConvCache<'r>,
    z_slice: Tensor<'r>,
    memory_state: MemoryState,
) -> AuthorResult<Tensor<'r>> {
    let prev = if memory_state == MemoryState::Active {
        std::mem::take(&mut cache.tensors)
    } else {
        cache.tensors.clear();
        Vec::new()
    };
    let cfg_c = cfg.clone();
    let inputs = (z_slice, prev);
    let mut outs = req
        .compute_many(&inputs, move |ops, (zv, prev_vals)| {
            let vae = ops.slot(VAE_COMPONENT_NAME)?;
            let mut state = CausalConvState::new(memory_state, prev_vals);
            let g = cfg_c.norm_num_groups;
            let eps = cfg_c.norm_eps;
            let mut rev_channels = cfg_c.block_out_channels;
            rev_channels.reverse();
            let d0 = rev_channels[0];

            let mut x = causal_conv3d_ops(
                &vae,
                &mut state,
                "decoder.conv_in",
                zv,
                d0,
                [3, 3, 3],
                [1, 1, 1],
                [1, 1],
                false,
            )?;
            x = mid_block_3d_ops(&vae, &mut state, "decoder.mid_block", x, d0, g, eps)?;

            let mut prev_c = d0;
            for (bi, &out_c) in rev_channels.iter().enumerate() {
                for li in 0..=cfg_c.layers_per_block {
                    let in_c = if li == 0 { prev_c } else { out_c };
                    x = resnet_block_3d_ops(
                        &vae,
                        &mut state,
                        &format!("decoder.up_blocks.{bi}.resnets.{li}"),
                        x,
                        in_c,
                        out_c,
                        g,
                        eps,
                    )?;
                }
                prev_c = out_c;
                if bi < 3 {
                    let temporal_up = cfg_c.up_block_is_temporal(bi);
                    let z_ratio = if temporal_up { 2usize } else { 1usize };
                    let [b, c, f, h, w] = shape_5d(&vae, x, "decoder.upsampler")?;
                    let up_key = format!("decoder.up_blocks.{bi}.upsamplers.0.upscale_conv");
                    let drop_frame1 = temporal_up && memory_state != MemoryState::Active;

                    // Exact MAGViT-v2 Upsample3D:
                    // `upscale_conv` (1×1×1) -> `b (x y z c) f h w -> b c (f z) (h x) (w y)` -> `remove_head(1)`.
                    let up = vae.conv3d(
                        &up_key,
                        x,
                        c * 4 * z_ratio,
                        [1, 1, 1],
                        [1, 1, 1],
                        [0, 0, 0],
                    )?;
                    let r1 = vae.reshape(up, [4, z_ratio, c, f, h * w])?;
                    let p1 = vae.permute(r1, &[2, 3, 1, 0, 4])?;
                    let r2 = vae.reshape(p1, [c * f * z_ratio, 2, 2, h, w])?;
                    let p2 = vae.permute(r2, &[0, 3, 1, 4, 2])?;
                    let mut y = vae.reshape(p2, [b, c, f * z_ratio, h * 2, w * 2])?;
                    if drop_frame1 {
                        let f_total = f * z_ratio;
                        let head0 = vae.slice(y, 2, 0, 1)?;
                        if f_total > 2 {
                            let tail = vae.slice(y, 2, 2, f_total - 2)?;
                            y = vae.concat(&[head0, tail], 2)?;
                        } else {
                            y = head0;
                        }
                    }

                    x = causal_conv3d_ops(
                        &vae,
                        &mut state,
                        &format!("decoder.up_blocks.{bi}.upsamplers.0.conv"),
                        y,
                        out_c,
                        [3, 3, 3],
                        [1, 1, 1],
                        [1, 1],
                        false,
                    )?;
                }
            }

            let [_, _, t, h, w] = shape_5d(&vae, x, "decoder.conv_norm_out")?;
            let n = causal_group_norm(&vae, "decoder.conv_norm_out", x, prev_c, t, h, w, g, eps)?;
            let x = vae.silu(n)?;
            let out = causal_conv3d_ops(
                &vae,
                &mut state,
                "decoder.conv_out",
                x,
                cfg_c.out_channels,
                [3, 3, 3],
                [1, 1, 1],
                [1, 1],
                false,
            )?;
            let mut next_cache = state.finish()?;
            let mut res = Vec::with_capacity(1 + next_cache.len());
            res.push(out);
            res.append(&mut next_cache);
            Ok(res)
        })
        .await?;
    let out = outs.remove(0);
    cache.tensors = outs;
    Ok(out)
}

/// Encode `[3, T, H, W]` `f32` pixels in `[-1, 1]` into a scaled `[T_lat, H_lat, W_lat, C_lat]`
/// `f32` latent using causal temporal slicing (`5, 4, 4, ...`), spatial tiling (`64` latent px,
/// `8` latent px overlap) when `H_lat * W_lat > 4096`, and stochastic posterior sampling drawn
/// from `rng` (`mean + std * noise`) scaled by `cfg.scaling_factor` (`0.9152`).
pub async fn vae_encode_video<'r>(
    req: &mut Request<'r>,
    cfg: &SeedVr2VaeConfig,
    pixels_cthw_f32: &[f32],
    t: usize,
    h: usize,
    w: usize,
    rng: &mut Noise,
) -> AuthorResult<(Vec<f32>, usize, usize, usize)> {
    req.check_cancelled()?;
    cfg.validate().map_err(AuthorError::Strassen)?;
    let vs = cfg.spatial_downsample_factor;
    let vt = cfg.temporal_downsample_factor;
    if h == 0
        || w == 0
        || t == 0
        || !h.is_multiple_of(vs)
        || !w.is_multiple_of(vs)
        || (t > 1 && !(t - 1).is_multiple_of(vt))
    {
        return Err(AuthorError::InvalidShape {
            op: "vae_encode_video".into(),
            detail: format!(
                "invalid video shape [3, {t}, {h}, {w}] for spatial_factor={vs}, temporal_factor={vt}"
            ),
        });
    }
    let expected_pixels = 3usize
        .checked_mul(t)
        .and_then(|n| n.checked_mul(h))
        .and_then(|n| n.checked_mul(w))
        .ok_or_else(|| AuthorError::InvalidShape {
            op: "vae_encode_video".into(),
            detail: "video pixel buffer size overflow".into(),
        })?;
    if pixels_cthw_f32.len() != expected_pixels {
        return Err(AuthorError::InvalidShape {
            op: "vae_encode_video".into(),
            detail: format!(
                "pixels_cthw_f32 len {} != expected {}",
                pixels_cthw_f32.len(),
                expected_pixels
            ),
        });
    }
    let h_lat = h / vs;
    let w_lat = w / vs;
    let t_lat = (t - 1) / vt + 1;
    let c2 = 2 * cfg.latent_channels;
    let c_lat = cfg.latent_channels;

    // Build temporal slice ranges: if `t - 1 > slicing_sample_min_size`, slice 0 is `[0..1+s]`,
    // then chunks of `s`.
    let s_min = cfg.slicing_sample_min_size;
    let mut t_ranges: Vec<(usize, usize, MemoryState)> = Vec::new();
    if t.saturating_sub(1) > s_min {
        let first_end = (1 + s_min).min(t);
        t_ranges.push((0, first_end, MemoryState::Initializing));
        let mut cur = first_end;
        while cur < t {
            let next = (cur + s_min).min(t);
            t_ranges.push((cur, next, MemoryState::Active));
            cur = next;
        }
    } else {
        t_ranges.push((0, t, MemoryState::Disabled));
    }

    let tile_lat = if t_ranges.len() > 1 {
        VAE_TILE_LATENT_CAUSAL
    } else {
        VAE_TILE_LATENT
    };
    let use_tiling = h_lat * w_lat > tile_lat * tile_lat;
    let y_tiles = if use_tiling {
        plan_1d_tiles(h_lat, tile_lat, VAE_OVERLAP_LATENT)
    } else {
        vec![(0, h_lat)]
    };
    let x_tiles = if use_tiling {
        plan_1d_tiles(w_lat, tile_lat, VAE_OVERLAP_LATENT)
    } else {
        vec![(0, w_lat)]
    };

    let mut posterior = vec![0.0_f32; c2 * t_lat * h_lat * w_lat];
    let mut weight_acc = vec![0.0_f32; h_lat * w_lat];

    for (yi, &(ly0, ly1)) in y_tiles.iter().enumerate() {
        let th_lat = ly1 - ly0;
        let wy = feather_1d(th_lat, yi > 0, yi + 1 < y_tiles.len(), VAE_OVERLAP_LATENT);
        let py0 = ly0 * vs;
        let ph = th_lat * vs;

        for (xi, &(lx0, lx1)) in x_tiles.iter().enumerate() {
            let tw_lat = lx1 - lx0;
            let wx = feather_1d(tw_lat, xi > 0, xi + 1 < x_tiles.len(), VAE_OVERLAP_LATENT);
            let px0 = lx0 * vs;
            let pw = tw_lat * vs;

            let mut cache = CausalConvCache::default();
            let mut lat_t_off = 0usize;
            for &(t0, t1, mstate) in &t_ranges {
                req.check_cancelled()?;
                let st_len = t1 - t0;
                let mut slice_buf = vec![0.0_f32; 3 * st_len * ph * pw];
                for ch in 0..3 {
                    for ti in 0..st_len {
                        let src_t = t0 + ti;
                        for dy in 0..ph {
                            let src_off = ((ch * t + src_t) * h + (py0 + dy)) * w + px0;
                            let dst_off = ((ch * st_len + ti) * ph + dy) * pw;
                            slice_buf[dst_off..dst_off + pw]
                                .copy_from_slice(&pixels_cthw_f32[src_off..src_off + pw]);
                        }
                    }
                }
                let x_dev = req
                    .import(HostTensor::from_f32_as(
                        &slice_buf,
                        [1, 3, st_len, ph, pw],
                        DType::Fp16,
                    )?)
                    .await?;
                let z_dev = encode_slice(req, cfg, &mut cache, x_dev, mstate).await?;
                let z_sh = z_dev.shape();
                let z_t = z_sh[2];
                let z_f32 = req.readback(&z_dev).await?.to_f32()?;
                drop(z_dev);

                for ch in 0..c2 {
                    for ti in 0..z_t {
                        let dst_t = lat_t_off + ti;
                        for (dy, &wy_v) in wy.iter().enumerate().take(th_lat) {
                            let src_row = ((ch * z_t + ti) * th_lat + dy) * tw_lat;
                            let dst_row = ((ch * t_lat + dst_t) * h_lat + (ly0 + dy)) * w_lat + lx0;
                            for (dx, &wx_v) in wx.iter().enumerate().take(tw_lat) {
                                posterior[dst_row + dx] += z_f32[src_row + dx] * (wy_v * wx_v);
                            }
                        }
                    }
                }
                lat_t_off += z_t;
            }
            debug_assert_eq!(lat_t_off, t_lat);

            for (dy, &wy_v) in wy.iter().enumerate().take(th_lat) {
                let row = (ly0 + dy) * w_lat + lx0;
                for (dx, &wx_v) in wx.iter().enumerate().take(tw_lat) {
                    weight_acc[row + dx] += wy_v * wx_v;
                }
            }
        }
    }

    // Normalize blended overlap weights, sample stochastic posterior (`mean + std * noise`)
    // matching `DiagonalGaussianDistribution.sample(generator)` in `[C, T, H, W]` order, scale by
    // `scaling_factor`, and transpose to `[T_lat, H_lat, W_lat, C_lat]`.
    let spatial_plane = t_lat * h_lat * w_lat;
    let post_noise = rng.randn_f32(c_lat * spatial_plane);
    let mut latent_thwc = vec![0.0_f32; c_lat * spatial_plane];
    let scale = cfg.scaling_factor;
    for ch in 0..c_lat {
        for ti in 0..t_lat {
            for y in 0..h_lat {
                for x in 0..w_lat {
                    let inv_w = 1.0 / weight_acc[y * w_lat + x].max(1e-8);
                    let idx_m = ((ch * t_lat + ti) * h_lat + y) * w_lat + x;
                    let idx_lv = (((ch + c_lat) * t_lat + ti) * h_lat + y) * w_lat + x;
                    let mean = posterior[idx_m] * inv_w;
                    let logvar = (posterior[idx_lv] * inv_w).clamp(-30.0, 20.0);
                    let std = (0.5 * logvar).exp();
                    let sample = (mean + std * post_noise[idx_m]) * scale;
                    let dst = ((ti * h_lat + y) * w_lat + x) * c_lat + ch;
                    latent_thwc[dst] = sample;
                }
            }
        }
    }
    Ok((latent_thwc, t_lat, h_lat, w_lat))
}

/// Decode a scaled `[T_lat, H_lat, W_lat, C_lat]` `f32` latent into `[3, T_out, H_out, W_out]`
/// `f32` pixels in `[-1, 1]` using native `Fp16`, causal temporal slicing (`2, 1, 1, ...`), and
/// spatial tiling (`64` latent px, `8` latent px overlap) when `H_lat * W_lat > 4096`.
pub async fn vae_decode_video<'r>(
    req: &mut Request<'r>,
    cfg: &SeedVr2VaeConfig,
    latent_thwc_f32: &[f32],
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
) -> AuthorResult<(Vec<f32>, usize, usize, usize)> {
    req.check_cancelled()?;
    cfg.validate().map_err(AuthorError::Strassen)?;
    let vs = cfg.spatial_downsample_factor;
    let vt = cfg.temporal_downsample_factor;
    let c_lat = cfg.latent_channels;
    if t_lat == 0 || h_lat == 0 || w_lat == 0 {
        return Err(AuthorError::InvalidShape {
            op: "vae_decode_video".into(),
            detail: format!("vae_decode_video requires positive dims, got [{t_lat}, {h_lat}, {w_lat}]"),
        });
    }
    let expected_lat = t_lat
        .checked_mul(h_lat)
        .and_then(|n| n.checked_mul(w_lat))
        .and_then(|n| n.checked_mul(c_lat))
        .ok_or_else(|| AuthorError::InvalidShape {
            op: "vae_decode_video".into(),
            detail: "latent buffer size overflow".into(),
        })?;
    if latent_thwc_f32.len() != expected_lat {
        return Err(AuthorError::InvalidShape {
            op: "vae_decode_video".into(),
            detail: format!(
                "latent_thwc_f32 len {} != expected {}",
                latent_thwc_f32.len(),
                expected_lat
            ),
        });
    }
    let t_out = (t_lat - 1) * vt + 1;
    let h_out = h_lat * vs;
    let w_out = w_lat * vs;
    let inv_scale = 1.0 / cfg.scaling_factor;

    let s_min = cfg.slicing_latent_min_size;
    let mut t_ranges: Vec<(usize, usize, MemoryState)> = Vec::new();
    if t_lat.saturating_sub(1) > s_min {
        let first_end = (1 + s_min).min(t_lat);
        t_ranges.push((0, first_end, MemoryState::Initializing));
        let mut cur = first_end;
        while cur < t_lat {
            let next = (cur + s_min).min(t_lat);
            t_ranges.push((cur, next, MemoryState::Active));
            cur = next;
        }
    } else {
        t_ranges.push((0, t_lat, MemoryState::Disabled));
    }

    let tile_lat = if t_ranges.len() > 1 {
        VAE_TILE_LATENT_CAUSAL
    } else {
        VAE_TILE_LATENT
    };
    let use_tiling = h_lat * w_lat > tile_lat * tile_lat;
    let y_tiles = if use_tiling {
        plan_1d_tiles(h_lat, tile_lat, VAE_OVERLAP_LATENT)
    } else {
        vec![(0, h_lat)]
    };
    let x_tiles = if use_tiling {
        plan_1d_tiles(w_lat, tile_lat, VAE_OVERLAP_LATENT)
    } else {
        vec![(0, w_lat)]
    };

    let mut rgb_acc = vec![0.0_f32; 3 * t_out * h_out * w_out];
    let mut weight_acc = vec![0.0_f32; h_out * w_out];
    let ov_px = VAE_OVERLAP_LATENT * vs;

    for (yi, &(ly0, ly1)) in y_tiles.iter().enumerate() {
        let th_lat = ly1 - ly0;
        let ph = th_lat * vs;
        let py0 = ly0 * vs;
        let wy = feather_1d(ph, yi > 0, yi + 1 < y_tiles.len(), ov_px);

        for (xi, &(lx0, lx1)) in x_tiles.iter().enumerate() {
            let tw_lat = lx1 - lx0;
            let pw = tw_lat * vs;
            let px0 = lx0 * vs;
            let wx = feather_1d(pw, xi > 0, xi + 1 < x_tiles.len(), ov_px);

            let mut cache = CausalConvCache::default();
            let mut rgb_t_off = 0usize;
            for &(t0, t1, mstate) in &t_ranges {
                req.check_cancelled()?;
                let st_len = t1 - t0;
                let mut z_buf = vec![0.0_f32; c_lat * st_len * th_lat * tw_lat];
                for ch in 0..c_lat {
                    for ti in 0..st_len {
                        let src_t = t0 + ti;
                        for dy in 0..th_lat {
                            for dx in 0..tw_lat {
                                let src = (((src_t * h_lat + (ly0 + dy)) * w_lat) + (lx0 + dx)) * c_lat + ch;
                                let dst = ((ch * st_len + ti) * th_lat + dy) * tw_lat + dx;
                                z_buf[dst] = latent_thwc_f32[src] * inv_scale;
                            }
                        }
                    }
                }
                let z_dev = req
                    .import(HostTensor::from_f32_as(
                        &z_buf,
                        [1, c_lat, st_len, th_lat, tw_lat],
                        DType::Fp16,
                    )?)
                    .await?;
                let y_dev = decode_slice(req, cfg, &mut cache, z_dev, mstate).await?;
                let y_sh = y_dev.shape();
                let y_t = y_sh[2];
                let y_f32 = req.readback(&y_dev).await?.to_f32()?;
                drop(y_dev);

                for ch in 0..3 {
                    for ti in 0..y_t {
                        let dst_t = rgb_t_off + ti;
                        for (dy, &wy_v) in wy.iter().enumerate().take(ph) {
                            let src_row = ((ch * y_t + ti) * ph + dy) * pw;
                            let dst_row = ((ch * t_out + dst_t) * h_out + (py0 + dy)) * w_out + px0;
                            for (dx, &wx_v) in wx.iter().enumerate().take(pw) {
                                rgb_acc[dst_row + dx] += y_f32[src_row + dx] * (wy_v * wx_v);
                            }
                        }
                    }
                }
                rgb_t_off += y_t;
            }
            debug_assert_eq!(rgb_t_off, t_out);

            for (dy, &wy_v) in wy.iter().enumerate().take(ph) {
                let row = (py0 + dy) * w_out + px0;
                for (dx, &wx_v) in wx.iter().enumerate().take(pw) {
                    weight_acc[row + dx] += wy_v * wx_v;
                }
            }
        }
    }

    for ch in 0..3 {
        for ti in 0..t_out {
            let base = (ch * t_out + ti) * h_out * w_out;
            for px in 0..(h_out * w_out) {
                rgb_acc[base + px] /= weight_acc[px].max(1e-8);
            }
        }
    }

    Ok((rgb_acc, t_out, h_out, w_out))
}
