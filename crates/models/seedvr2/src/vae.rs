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

use strassen::author::{Before, CausalConv3d, PreNorm};
use strassen::exec::WeightEncoding;
use strassen::exec::graph::{AccumulationMask, PrecisionReq};
use strassen::prelude::*;
use strassen::toolkit::noise::Noise;
use strassen_media::tiling::{compute_tile_ranges, slice_axis_f32, tile_feather_1d};
use strassen_model::tiled_vae::{
    SpatialBlendMode, TiledVaeOomPolicy, TiledVaePlan, decode_spatial_tiled_with_oom_retry,
};

use crate::config::{SeedVr2VaeConfig, VAE_COMPONENT_NAME};

/// Lazy BF16 fallback slot for SeedVR2's 3D Causal VAE (`cr-709`), mounted with `0 B` host RAM
/// via `CheckpointWeightStore::mount_cast_slot` and invoked only if an FP16 tile overflows.
pub const VAE_BF16_FALLBACK_SLOT: &str = "vae_bf16";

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

    /// How many frames the next slice needs of this one, for a kernel of `kt` frames that moves by `st`.
    fn keep(&self, kt: usize, st: usize) -> usize {
        if self.memory_state == MemoryState::Disabled { 0 } else { kt.saturating_sub(st) }
    }

    /// What the slice before kept for the layer `key`; `None` if this is the first.
    fn kept(&mut self, key: &str) -> AuthorResult<Option<Value<'g>>> {
        if self.memory_state != MemoryState::Active {
            return Ok(None);
        }
        let kept = *self.prev.get(self.prev_idx).ok_or_else(|| AuthorError::InvalidOp {
            op: key.into(),
            detail: format!("missing causal cache slot {} (have {})", self.prev_idx, self.prev.len()),
        })?;
        self.prev_idx += 1;
        Ok(Some(kept))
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

/// One `InflatedCausalConv3d`, `[1, T, H, W, C_in] -> [1, T_out, H_out, W_out, C_out]`, with what surrounds it: the norm of
/// each frame and SiLU before it, zero `edges` (left, right, top, bottom), and `residual` added to it. Before the first
/// slice's frames lies its first one again, before the others' what the slice before kept.
#[allow(clippy::too_many_arguments)]
fn causal_conv<'g>(
    vae: &Ops<'g>,
    state: &mut CausalConvState<'g>,
    key: &str,
    x: Value<'g>,
    out_c: usize,
    kernel: [usize; 3],
    stride: [usize; 3],
    edges: [usize; 4],
    pre_norm: Option<PreNorm<'_>>,
    residual: Option<Value<'g>>,
) -> AuthorResult<Value<'g>> {
    let keep = state.keep(kernel[0], stride[0]);
    let kept = if keep > 0 { state.kept(key)? } else { None };
    let before = kept.map_or(Before::First, Before::Given);
    let with = CausalConv3d { stride, edges, before, keep, pre_norm, residual, ..CausalConv3d::default() };
    let (y, tail) = vae.causal_conv3d(key, x, out_c, kernel, with)?;
    state.next.extend(tail);
    Ok(y)
}

/// The encoder's first convolution, `[1, 3, T, H, W] -> [1, T, H, W, C]`. The op pads no three channels, so that's done here.
fn encoder_conv_in<'g>(vae: &Ops<'g>, state: &mut CausalConvState<'g>, x: Value<'g>, out_c: usize) -> AuthorResult<Value<'g>> {
    let key = "encoder.conv_in";
    let x = vae.permute(x, &[0, 2, 3, 4, 1])?;
    let x = match state.kept(key)? {
        Some(kept) => vae.concat(&[kept, x], 1)?,
        None => {
            let first = vae.slice(x, 1, 0, 1)?;
            vae.concat(&[first, first, x], 1)?
        }
    };
    let keep = state.keep(3, 1);
    if keep > 0 {
        let t = vae.shape(x)?[1];
        state.next.push(vae.slice(x, 1, t - keep, keep)?);
    }
    let x = vae.pad(x, &[(0, 0), (0, 0), (1, 1), (1, 1), (0, 0)])?;
    let with = CausalConv3d { before: Before::Included, ..CausalConv3d::default() };
    Ok(vae.causal_conv3d(key, x, out_c, [3, 3, 3], with)?.0)
}

const AROUND: [usize; 4] = [1, 1, 1, 1];

/// Record one `ResnetBlock3D` (`norm1 -> silu -> causal conv1 -> norm2 -> silu -> causal conv2 + shortcut`).
#[allow(clippy::too_many_arguments)]
fn resnet_block<'g>(
    vae: &Ops<'g>,
    state: &mut CausalConvState<'g>,
    prefix: &str,
    x: Value<'g>,
    in_c: usize,
    out_c: usize,
    groups: usize,
    eps: f32,
) -> AuthorResult<Value<'g>> {
    let (norm1, norm2) = (format!("{prefix}.norm1"), format!("{prefix}.norm2"));
    let norm = |name| Some(PreNorm { name, groups, eps });
    let y = causal_conv(vae, state, &format!("{prefix}.conv1"), x, out_c, [3, 3, 3], [1, 1, 1], AROUND, norm(&norm1), None)?;
    let skip = if in_c == out_c {
        x
    } else {
        vae.causal_conv3d(&format!("{prefix}.conv_shortcut"), x, out_c, [1, 1, 1], CausalConv3d::default())?.0
    };
    causal_conv(vae, state, &format!("{prefix}.conv2"), y, out_c, [3, 3, 3], [1, 1, 1], AROUND, norm(&norm2), Some(skip))
}

/// Record `UNetMidBlock3D`: `resnets.0 -> per-frame single-head attention -> resnets.1`.
fn mid_block<'g>(
    vae: &Ops<'g>,
    state: &mut CausalConvState<'g>,
    prefix: &str,
    x: Value<'g>,
    c: usize,
    groups: usize,
    eps: f32,
) -> AuthorResult<Value<'g>> {
    let x = resnet_block(vae, state, &format!("{prefix}.resnets.0"), x, c, c, groups, eps)?;
    let [_, t, h, w, _] = shape_5d(vae, x, prefix)?;
    let hw = h * w;
    let a = vae.sub(format!("{prefix}.attentions.0"));
    let frames = a.permute(a.reshape(x, [t, hw, c])?, &[0, 2, 1])?;
    let normed = a.permute(a.group_norm("group_norm", frames, groups, eps)?, &[0, 2, 1])?; // [T, HW, C]
    let q = a.reshape(a.linear_bias("to_q", normed, c)?, [t, hw, 1, c])?;
    let k = a.reshape(a.linear_bias("to_k", normed, c)?, [t, hw, 1, c])?;
    let v = a.reshape(a.linear_bias("to_v", normed, c)?, [t, hw, 1, c])?;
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
    let x = vae.add(x, a.reshape(proj, [1, t, h, w, c])?)?;
    resnet_block(vae, state, &format!("{prefix}.resnets.1"), x, c, c, groups, eps)
}

/// Execute one complete encoder temporal slice `[1, 3, t_slice, H, W]` -> `[1, 2*C_lat, t_lat, H/8, W/8]`
/// in ONE fused `req.compute_many` graph (with on-device causal conv3d cache passed in/out).
async fn encode_slice<'r>(
    req: &mut Request<'r>,
    slot: &str,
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
    let slot_owned = slot.to_owned();
    let inputs = (x_slice, prev);
    let mut outs = req
        .compute_many(&inputs, move |ops, (xv, prev_vals)| {
            let vae = ops.slot(&slot_owned)?;
            let mut state = CausalConvState::new(memory_state, prev_vals);
            let g = cfg_c.norm_num_groups;
            let eps = cfg_c.norm_eps;
            let c0 = cfg_c.block_out_channels[0];
            let mut x = encoder_conv_in(&vae, &mut state, xv, c0)?;

            let mut cur_c = c0;
            for (bi, &out_c) in cfg_c.block_out_channels.iter().enumerate() {
                for li in 0..cfg_c.layers_per_block {
                    let in_c = if li == 0 { cur_c } else { out_c };
                    x = resnet_block(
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
                    let key = format!("encoder.down_blocks.{bi}.downsamplers.0.conv");
                    x = causal_conv(&vae, &mut state, &key, x, out_c, [kt, 3, 3], [st, 2, 2], [0, 1, 0, 1], None, None)?;
                }
            }

            x = mid_block(&vae, &mut state, "encoder.mid_block", x, cur_c, g, eps)?;
            let norm = Some(PreNorm { name: "encoder.conv_norm_out", groups: g, eps });
            let out = causal_conv(&vae, &mut state, "encoder.conv_out", x, 2 * cfg_c.latent_channels, [3, 3, 3], [1, 1, 1], AROUND, norm, None)?;
            let out = vae.permute(out, &[0, 4, 1, 2, 3])?;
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
    slot: &str,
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
    let slot_owned = slot.to_owned();
    let inputs = (z_slice, prev);
    let mut outs = req
        .compute_many(&inputs, move |ops, (zv, prev_vals)| {
            let vae = ops.slot(&slot_owned)?;
            let mut state = CausalConvState::new(memory_state, prev_vals);
            let g = cfg_c.norm_num_groups;
            let eps = cfg_c.norm_eps;
            let mut rev_channels = cfg_c.block_out_channels;
            rev_channels.reverse();
            let d0 = rev_channels[0];

            let z = vae.permute(zv, &[0, 2, 3, 4, 1])?;
            let mut x = causal_conv(&vae, &mut state, "decoder.conv_in", z, d0, [3, 3, 3], [1, 1, 1], AROUND, None, None)?;
            x = mid_block(&vae, &mut state, "decoder.mid_block", x, d0, g, eps)?;

            let mut prev_c = d0;
            for (bi, &out_c) in rev_channels.iter().enumerate() {
                for li in 0..=cfg_c.layers_per_block {
                    let in_c = if li == 0 { prev_c } else { out_c };
                    x = resnet_block(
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
                    let [b, f, h, w, c] = shape_5d(&vae, x, "decoder.upsampler")?;
                    let up_key = format!("decoder.up_blocks.{bi}.upsamplers.0.upscale_conv");
                    let drop_frame1 = temporal_up && memory_state != MemoryState::Active;

                    // Exact MAGViT-v2 Upsample3D:
                    // `upscale_conv` (1×1×1) -> `b f h w (x y z c) -> b (f z) (h x) (w y) c` -> `remove_head(1)`.
                    let up = vae.causal_conv3d(&up_key, x, c * 4 * z_ratio, [1, 1, 1], CausalConv3d::default())?.0;
                    let by_time = vae.permute(vae.reshape(up, [f, h * w * 4, z_ratio, c])?, &[0, 2, 1, 3])?;
                    let by_place = vae.permute(vae.reshape(by_time, [f * z_ratio, h, w, 2, 2, c])?, &[0, 1, 3, 2, 4, 5])?;
                    let mut y = vae.reshape(by_place, [b, f * z_ratio, h * 2, w * 2, c])?;
                    if drop_frame1 {
                        let f_total = f * z_ratio;
                        let head0 = vae.slice(y, 1, 0, 1)?;
                        if f_total > 2 {
                            let tail = vae.slice(y, 1, 2, f_total - 2)?;
                            y = vae.concat(&[head0, tail], 1)?;
                        } else {
                            y = head0;
                        }
                    }

                    let key = format!("decoder.up_blocks.{bi}.upsamplers.0.conv");
                    x = causal_conv(&vae, &mut state, &key, y, out_c, [3, 3, 3], [1, 1, 1], AROUND, None, None)?;
                }
            }

            let norm = Some(PreNorm { name: "decoder.conv_norm_out", groups: g, eps });
            let out = causal_conv(&vae, &mut state, "decoder.conv_out", x, cfg_c.out_channels, [3, 3, 3], [1, 1, 1], AROUND, norm, None)?;
            let out = vae.permute(out, &[0, 4, 1, 2, 3])?;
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

/// Verify every element in a VAE encode/decode float buffer is finite, returning an explicit
/// diagnostic error instead of silently letting a single FP16 `NaN`/`Inf` slip through
/// `clamp(-30.0, 20.0)` and poison downstream color correction into a solid black frame (`cr-711`).
pub(crate) fn ensure_finite_vae_slice(vals: &[f32], stage: &str) -> AuthorResult<()> {
    let mut bad_count = 0usize;
    let mut first_bad: Option<(usize, f32)> = None;
    for (idx, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            bad_count += 1;
            if first_bad.is_none() {
                first_bad = Some((idx, v));
            }
        }
    }
    if let Some((first_idx, first_val)) = first_bad {
        return Err(AuthorError::Strassen(strassen::Error::Runtime(format!(
            "seedvr2 {stage} produced {bad_count}/{} non-finite values (first at index {first_idx}: {first_val})",
            vals.len()
        ))));
    }
    Ok(())
}

/// How far a pass over all tiles is, one slice of time after another: a single tile of a long video can take minutes.
struct Slices {
    done: usize,
    total: usize,
}

impl Slices {
    fn of(total: usize) -> Self {
        Self { done: 0, total }
    }

    fn report_at(&self, req: &mut Request<'_>, offset: usize) {
        req.count((self.done + offset).min(self.total), self.total, "slices");
    }

    fn advance(&mut self, count: usize) {
        self.done = (self.done + count).min(self.total);
    }
}

/// Encode one complete spatial tile across all causal temporal slices in `dtype` on `slot`,
/// returning `Ok(None)` if any slice produces a non-finite (`NaN`/`±Inf`) value so the caller can
/// cleanly retry the entire tile from slice 0 in `BF16` with a fresh causal cache.
#[allow(clippy::too_many_arguments)]
async fn encode_spatial_tile<'r>(
    req: &mut Request<'r>,
    slot: &str,
    dtype: DType,
    cfg: &SeedVr2VaeConfig,
    pixels_cthw_f32: &[f32],
    t: usize,
    h: usize,
    w: usize,
    py0: usize,
    ph: usize,
    px0: usize,
    pw: usize,
    t_lat: usize,
    th_lat: usize,
    tw_lat: usize,
    t_ranges: &[(usize, usize, MemoryState)],
    slices: &Slices,
) -> AuthorResult<Option<Vec<f32>>> {
    let c2 = 2 * cfg.latent_channels;
    let mut tile_post = vec![0.0_f32; c2 * t_lat * th_lat * tw_lat];
    let mut cache = CausalConvCache::default();
    let mut lat_t_off = 0usize;
    for (si, &(t0, t1, mstate)) in t_ranges.iter().enumerate() {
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
                dtype,
            )?)
            .await?;
        let z_dev = encode_slice(req, slot, cfg, &mut cache, x_dev, mstate).await?;
        let z_t = z_dev.shape()[2];
        let z_host = req.readback(&z_dev).await?;
        drop(z_dev);
        if !z_host.is_finite() {
            return Ok(None);
        }
        let z_f32 = z_host.to_f32()?;
        for ch in 0..c2 {
            for ti in 0..z_t {
                let dst_t = lat_t_off + ti;
                let src_off = (ch * z_t + ti) * th_lat * tw_lat;
                let dst_off = (ch * t_lat + dst_t) * th_lat * tw_lat;
                tile_post[dst_off..dst_off + th_lat * tw_lat]
                    .copy_from_slice(&z_f32[src_off..src_off + th_lat * tw_lat]);
            }
        }
        lat_t_off += z_t;
        slices.report_at(req, si + 1);
    }
    debug_assert_eq!(lat_t_off, t_lat);
    Ok(Some(tile_post))
}

/// Decode one complete spatial tile across all causal temporal slices in `dtype` on `slot`,
/// returning `Ok(None)` if any slice produces a non-finite (`NaN`/`±Inf`) pixel so the caller can
/// cleanly retry the entire tile from slice 0 in `BF16` with a fresh causal cache.
#[allow(clippy::too_many_arguments)]
async fn decode_spatial_tile<'r>(
    req: &mut Request<'r>,
    slot: &str,
    dtype: DType,
    cfg: &SeedVr2VaeConfig,
    tile_z: &[f32],
    tile_sh: &[usize],
    t_out: usize,
    ph: usize,
    pw: usize,
    t_ranges: &[(usize, usize, MemoryState)],
    slices: &Slices,
) -> AuthorResult<Option<Vec<f32>>> {
    let mut tile_rgb = vec![0.0_f32; 3 * t_out * ph * pw];
    let mut cache = CausalConvCache::default();
    let mut rgb_t_off = 0usize;
    let frame_hw = ph * pw;
    for (si, &(t0, t1, mstate)) in t_ranges.iter().enumerate() {
        req.check_cancelled()?;
        let (z_sub, z_sub_sh) = slice_axis_f32(tile_z, tile_sh, 2, t0, t1 - t0).map_err(|e| {
            AuthorError::InvalidShape {
                op: "vae_decode_video".into(),
                detail: e.to_string(),
            }
        })?;
        let z_dev = req
            .import(HostTensor::from_f32_as(&z_sub, z_sub_sh, dtype)?)
            .await?;
        let y_dev = decode_slice(req, slot, cfg, &mut cache, z_dev, mstate).await?;
        let y_t = y_dev.shape()[2];
        let y_host = req.readback(&y_dev).await?;
        drop(y_dev);
        if !y_host.is_finite() {
            return Ok(None);
        }
        let y_f32 = y_host.to_f32()?;
        for ch in 0..3 {
            let src_off = ch * y_t * frame_hw;
            let dst_off = (ch * t_out + rgb_t_off) * frame_hw;
            tile_rgb[dst_off..dst_off + y_t * frame_hw]
                .copy_from_slice(&y_f32[src_off..src_off + y_t * frame_hw]);
        }
        rgb_t_off += y_t;
        slices.report_at(req, si + 1);
    }
    debug_assert_eq!(rgb_t_off, t_out);
    Ok(Some(tile_rgb))
}

fn has_seedvr2_bf16_fallback(req: &Request<'_>, probe_key: &str) -> bool {
    req.weight_encoding(Some(VAE_BF16_FALLBACK_SLOT), probe_key) == Some(WeightEncoding::Bf16)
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
        compute_tile_ranges(h_lat, tile_lat, VAE_OVERLAP_LATENT)
    } else {
        vec![(0, h_lat)]
    };
    let x_tiles = if use_tiling {
        compute_tile_ranges(w_lat, tile_lat, VAE_OVERLAP_LATENT)
    } else {
        vec![(0, w_lat)]
    };

    let mut posterior = vec![0.0_f32; c2 * t_lat * h_lat * w_lat];
    let mut weight_acc = vec![0.0_f32; h_lat * w_lat];
    let mut slices = Slices::of(y_tiles.len() * x_tiles.len() * t_ranges.len());

    for (yi, &(ly0, ly1)) in y_tiles.iter().enumerate() {
        let th_lat = ly1 - ly0;
        let wy = tile_feather_1d(th_lat, yi > 0, yi + 1 < y_tiles.len(), VAE_OVERLAP_LATENT);
        let py0 = ly0 * vs;
        let ph = th_lat * vs;

        for (xi, &(lx0, lx1)) in x_tiles.iter().enumerate() {
            let tw_lat = lx1 - lx0;
            let wx = tile_feather_1d(tw_lat, xi > 0, xi + 1 < x_tiles.len(), VAE_OVERLAP_LATENT);
            let px0 = lx0 * vs;
            let pw = tw_lat * vs;

            let tile_post = match encode_spatial_tile(
                req,
                VAE_COMPONENT_NAME,
                DType::Fp16,
                cfg,
                pixels_cthw_f32,
                t,
                h,
                w,
                py0,
                ph,
                px0,
                pw,
                t_lat,
                th_lat,
                tw_lat,
                &t_ranges,
                &slices,
            )
            .await?
            {
                Some(post) => post,
                None if has_seedvr2_bf16_fallback(req, "encoder.conv_in.weight") => {
                    tracing::warn!(
                        tile_y = yi,
                        tile_x = xi,
                        "SeedVR2 CausalVideoVAE FP16 encode tile produced non-finite values; retrying tile in BF16"
                    );
                    encode_spatial_tile(
                        req,
                        VAE_BF16_FALLBACK_SLOT,
                        DType::Bf16,
                        cfg,
                        pixels_cthw_f32,
                        t,
                        h,
                        w,
                        py0,
                        ph,
                        px0,
                        pw,
                        t_lat,
                        th_lat,
                        tw_lat,
                        &t_ranges,
                        &slices,
                    )
                    .await?
                    .ok_or_else(|| AuthorError::InvalidOp {
                        op: "vae_encode_video".into(),
                        detail: "SeedVR2 CausalVideoVAE encode produced non-finite values in both FP16 and BF16".into(),
                    })?
                }
                None => {
                    return Err(AuthorError::InvalidOp {
                        op: "vae_encode_video".into(),
                        detail: "SeedVR2 CausalVideoVAE FP16 encode produced non-finite values (no BF16 fallback slot mounted)".into(),
                    });
                }
            };
            slices.advance(t_ranges.len());
            for ch in 0..c2 {
                for ti in 0..t_lat {
                    for (dy, &wy_v) in wy.iter().enumerate().take(th_lat) {
                        let src_row = ((ch * t_lat + ti) * th_lat + dy) * tw_lat;
                        let dst_row = ((ch * t_lat + ti) * h_lat + (ly0 + dy)) * w_lat + lx0;
                        for (dx, &wx_v) in wx.iter().enumerate().take(tw_lat) {
                            posterior[dst_row + dx] += tile_post[src_row + dx] * (wy_v * wx_v);
                        }
                    }
                }
            }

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
                    let raw_logvar = posterior[idx_lv] * inv_w;
                    if !mean.is_finite() || !raw_logvar.is_finite() {
                        return Err(AuthorError::Strassen(strassen::Error::Runtime(format!(
                            "seedvr2 vae_encode_video posterior non-finite at ch={ch} t={ti} y={y} x={x} (mean={mean}, logvar={raw_logvar})"
                        ))));
                    }
                    let logvar = raw_logvar.clamp(-30.0, 20.0);
                    let std = (0.5 * logvar).exp();
                    let sample = (mean + std * post_noise[idx_m]) * scale;
                    if !sample.is_finite() {
                        return Err(AuthorError::Strassen(strassen::Error::Runtime(format!(
                            "seedvr2 vae_encode_video sampled non-finite latent at ch={ch} t={ti} y={y} x={x}"
                        ))));
                    }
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
    ensure_finite_vae_slice(latent_thwc_f32, "vae_decode_video (input latent)")?;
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
    let mut z_ncthw = vec![0.0_f32; c_lat * t_lat * h_lat * w_lat];
    for ch in 0..c_lat {
        for ti in 0..t_lat {
            for y in 0..h_lat {
                for x in 0..w_lat {
                    let src = ((ti * h_lat + y) * w_lat + x) * c_lat + ch;
                    let dst = ((ch * t_lat + ti) * h_lat + y) * w_lat + x;
                    z_ncthw[dst] = latent_thwc_f32[src] * inv_scale;
                }
            }
        }
    }

    let plan = TiledVaePlan {
        pix_h: h_out,
        pix_w: w_out,
        out_channels: 3,
        spatial_ratio: vs,
        tile_size_px: use_tiling.then_some(tile_lat * vs),
        min_overlap_px: VAE_OVERLAP_LATENT * vs,
        blend_mode: SpatialBlendMode::FeatherAccum,
        tile_batch_size: 1,
        temporal: None,
        pixel_mean: [0.5; 3],
        pixel_std: [0.5; 3],
    };
    let oom = TiledVaeOomPolicy {
        min_tile_batch: 1,
        allow_tile_halving: true,
        min_tile_px: 16 * vs,
        max_retries: 3,
        ..Default::default()
    };

    let (rgb_acc, _) = decode_spatial_tiled_with_oom_retry(
        req,
        &plan,
        &oom,
        &z_ncthw,
        &[1, c_lat, t_lat, h_lat, w_lat],
        &mut Slices::of(plan.num_tiles() * t_ranges.len()),
        |slices, plan| {
            *slices = Slices::of(plan.num_tiles() * t_ranges.len());
            Ok(())
        },
        async |req, slices, tile_z, tile_sh| {
            let (th_lat, tw_lat) = (tile_sh[3], tile_sh[4]);
            let (ph, pw) = (th_lat * vs, tw_lat * vs);
            let tile_rgb = match decode_spatial_tile(
                req,
                VAE_COMPONENT_NAME,
                DType::Fp16,
                cfg,
                tile_z,
                tile_sh,
                t_out,
                ph,
                pw,
                &t_ranges,
                slices,
            )
            .await?
            {
                Some(rgb) => rgb,
                None if has_seedvr2_bf16_fallback(req, "decoder.conv_in.weight") => {
                    tracing::warn!(
                        "SeedVR2 CausalVideoVAE FP16 decode tile produced non-finite pixels; retrying tile in BF16"
                    );
                    decode_spatial_tile(
                        req,
                        VAE_BF16_FALLBACK_SLOT,
                        DType::Bf16,
                        cfg,
                        tile_z,
                        tile_sh,
                        t_out,
                        ph,
                        pw,
                        &t_ranges,
                        slices,
                    )
                    .await?
                    .ok_or_else(|| AuthorError::InvalidOp {
                        op: "vae_decode_video".into(),
                        detail: "SeedVR2 CausalVideoVAE decode produced non-finite pixels in both FP16 and BF16".into(),
                    })?
                }
                None => {
                    return Err(AuthorError::InvalidOp {
                        op: "vae_decode_video".into(),
                        detail: "SeedVR2 CausalVideoVAE FP16 decode produced non-finite pixels (no BF16 fallback slot mounted)".into(),
                    });
                }
            };
            slices.advance(t_ranges.len());
            HostTensor::from_f32(&tile_rgb, [1, 3, t_out, ph, pw])
        },
    )
    .await?;

    Ok((rgb_acc, t_out, h_out, w_out))
}
