//! Unified 3D Hunyuan VAE (`HunyuanVae3d`, `#![forbid(unsafe_code)]`) lifted from
//! `hunyuan-image-3` (`AutoencoderKLConv3D`, 280 keys) and `kandinsky-6`
//! (`AutoencoderKLHunyuanVideo`, 248 keys). Supports 2D (`[B, C, 1, H, W]`) & 3D
//! (`[B, C, T, H, W]`) encode/decode, stage-scoped `PinnedModule`s, causal & symmetric Conv3d,
//! exact weight key prefixing, scaling/shift factors, and spatial/temporal overlap tiling.

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn::{
    self, AttnSpec, Attention, Conv3d, Conv3dConfig, GroupNorm, Linear, UlyssesMode, add_in_place,
    cat, clamp_in_place, contiguous, copy_into, scale_in_place, tiled_single_head_sdpa_bf16,
};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, WeightLoader, WeightManifest};
use tensorfs::format::Component;

use crate::hires::{compute_tile_ranges, raised_cosine_tile_weight_1d};
use crate::{Error, Result};

pub const HUNYUAN_IMAGE_3_VAE_TENSOR_COUNT: usize = 280;
pub const HUNYUAN_VIDEO_VAE_TENSOR_COUNT: usize = 248;
pub const HUNYUAN_IMAGE_3_VAE_SCALING_FACTOR: f64 = 1.036_82;
pub const HUNYUAN_VIDEO_VAE_SCALING_FACTOR: f64 = 0.476_986;
pub const HUNYUAN_VAE_TILE_LATENT: usize = 64;
pub const HUNYUAN_VAE_TILE_OVERLAP_LATENT: usize = 16;

/// Architectural variant of [`HunyuanVae3d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HunyuanVae3dVariant {
    /// Symmetric Conv3d + space-to-depth/depth-to-space DCAE (`Hunyuan-Image-3`, 280 keys).
    DcaeConv3d,
    /// Replicate-padded causal Conv3d + frame-causal mid attention (`Kandinsky-6` / HunyuanVideo, 248 keys).
    CausalVideo,
}

/// Unified configuration for [`HunyuanVae3d`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HunyuanVae3dConfig {
    pub variant: HunyuanVae3dVariant,
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    pub ffactor_spatial: usize,
    pub ffactor_temporal: usize,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    pub scaling_factor: f64,
    pub shift_factor: f64,
    pub downsample_match_channel: bool,
    pub upsample_match_channel: bool,
    pub mid_block_add_attention: bool,
    pub clamp_output: bool,
    pub key_prefix: String,
}

impl HunyuanVae3dConfig {
    /// Canonical `Hunyuan-Image-3` `AutoencoderKLConv3D` (`f16t4`, `z=32`, 280 keys, `"vae."` prefix).
    pub fn hunyuan_image_3() -> Self {
        Self {
            variant: HunyuanVae3dVariant::DcaeConv3d, in_channels: 3, out_channels: 3,
            latent_channels: 32, block_out_channels: vec![128, 256, 512, 1024, 1024],
            layers_per_block: 2, ffactor_spatial: 16, ffactor_temporal: 4, norm_num_groups: 32,
            norm_eps: 1e-6, scaling_factor: HUNYUAN_IMAGE_3_VAE_SCALING_FACTOR, shift_factor: 0.0,
            downsample_match_channel: true, upsample_match_channel: true,
            mid_block_add_attention: true, clamp_output: false, key_prefix: "vae.".to_owned(),
        }
    }

    /// Canonical `Kandinsky-6` `AutoencoderKLHunyuanVideo` (`f8t4`, `z=16`, 248 keys, no prefix).
    pub fn kandinsky_6() -> Self {
        Self {
            variant: HunyuanVae3dVariant::CausalVideo, in_channels: 3, out_channels: 3,
            latent_channels: 16, block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2, ffactor_spatial: 8, ffactor_temporal: 4, norm_num_groups: 32,
            norm_eps: 1e-6, scaling_factor: HUNYUAN_VIDEO_VAE_SCALING_FACTOR, shift_factor: 0.0,
            downsample_match_channel: false, upsample_match_channel: false,
            mid_block_add_attention: true, clamp_output: true, key_prefix: String::new(),
        }
    }

    /// Canonical `AutoencoderKLHunyuanVideo` preset (alias of [`Self::kandinsky_6`]).
    pub fn hunyuan_video() -> Self { Self::kandinsky_6() }

    pub fn tiny_dcae_conv3d() -> Self {
        Self {
            latent_channels: 4, block_out_channels: vec![8, 16, 16], layers_per_block: 1,
            ffactor_spatial: 4, ffactor_temporal: 2, norm_num_groups: 4, scaling_factor: 1.0,
            ..Self::hunyuan_image_3()
        }
    }

    pub fn tiny_causal_video() -> Self {
        Self {
            latent_channels: 4, block_out_channels: vec![4, 8, 8, 8], layers_per_block: 1,
            norm_num_groups: 2, ..Self::kandinsky_6()
        }
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        let json: serde_json::Value = serde_json::from_slice(&tensorfs::format::config_json(&component.config))
            .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        let is_dcae = component.class.name == "AutoencoderKLConv3D"
            || component.tensors.iter().any(|t| t.key.contains(".down.0.") || t.key.contains("mid.attn_1."));
        let mut cfg = if is_dcae { Self::hunyuan_image_3() } else { Self::kandinsky_6() };
        cfg.key_prefix = if component.tensors.iter().any(|t| t.key.starts_with("vae.")) { "vae.".into() } else { String::new() };
        let u = |k: &str| json.get(k).and_then(serde_json::Value::as_u64).map(|v| v as usize);
        let b = |k: &str| json.get(k).and_then(serde_json::Value::as_bool);
        let f = |k: &str| json.get(k).and_then(serde_json::Value::as_f64);
        if let Some(v) = u("in_channels") { cfg.in_channels = v; }
        if let Some(v) = u("out_channels") { cfg.out_channels = v; }
        if let Some(v) = u("latent_channels") { cfg.latent_channels = v; }
        if let Some(v) = u("layers_per_block") { cfg.layers_per_block = v; }
        if let Some(v) = u("norm_num_groups") { cfg.norm_num_groups = v; }
        if let Some(v) = u("ffactor_spatial").or_else(|| u("spatial_compression_ratio")) { cfg.ffactor_spatial = v; }
        if let Some(v) = u("ffactor_temporal").or_else(|| u("temporal_compression_ratio")) { cfg.ffactor_temporal = v; }
        if let Some(v) = f("scaling_factor") { cfg.scaling_factor = v; }
        if let Some(v) = f("shift_factor") { cfg.shift_factor = v; }
        if let Some(v) = b("mid_block_add_attention") { cfg.mid_block_add_attention = v; }
        if let Some(v) = b("downsample_match_channel") { cfg.downsample_match_channel = v; }
        if let Some(v) = b("upsample_match_channel") { cfg.upsample_match_channel = v; }
        if let Some(arr) = json.get("block_out_channels").and_then(serde_json::Value::as_array) {
            let ch: Vec<usize> = arr.iter().filter_map(|v| v.as_u64().map(|n| n as usize)).collect();
            if !ch.is_empty() { cfg.block_out_channels = ch; }
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.in_channels == 0 || self.out_channels == 0 || self.latent_channels == 0
            || self.block_out_channels.is_empty() || self.block_out_channels.contains(&0)
            || self.layers_per_block == 0 || self.norm_num_groups == 0
            || !self.ffactor_spatial.is_power_of_two() || !self.ffactor_temporal.is_power_of_two()
            || !self.scaling_factor.is_finite() || self.scaling_factor <= 0.0 || !self.shift_factor.is_finite()
        {
            return Err(Error::Config(format!("invalid HunyuanVae3dConfig: {self:?}")));
        }
        Ok(())
    }

    /// Exact Diffusers `AutoencoderKLHunyuanVideo` per-level downsample stride / upsample factor.
    pub fn causal_level_factor(&self, level: usize) -> Option<(usize, usize, usize)> {
        let n = self.block_out_channels.len();
        let add_sp = level < self.ffactor_spatial.trailing_zeros() as usize;
        let add_t = level >= n.saturating_sub(1 + self.ffactor_temporal.trailing_zeros() as usize) && level + 1 < n;
        (add_sp || add_t).then_some((if add_t { 2 } else { 1 }, if add_sp { 2 } else { 1 }, if add_sp { 2 } else { 1 }))
    }
}

/// Latent-space temporal and spatial tiling bounds for [`HunyuanVae3d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HunyuanVae3dTileConfig {
    pub tile_lat_t: usize,
    pub overlap_lat_t: usize,
    pub tile_lat_hw: usize,
    pub overlap_lat_hw: usize,
}

impl HunyuanVae3dTileConfig {
    pub const fn image_default() -> Self {
        Self { tile_lat_t: 1, overlap_lat_t: 0, tile_lat_hw: HUNYUAN_VAE_TILE_LATENT, overlap_lat_hw: HUNYUAN_VAE_TILE_OVERLAP_LATENT }
    }
    pub const fn video_default() -> Self {
        Self { tile_lat_t: 8, overlap_lat_t: 2, tile_lat_hw: 32, overlap_lat_hw: 4 }
    }
}

// ============================================================================
// Shared 5D tensor & tiling helpers (reused by `vae::dcae`)
// ============================================================================

pub(crate) fn channel_group_mean_5d(ctx: &StepCtx, x: &Tensor, out_c: usize, group_size: usize) -> Result<Tensor> {
    let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    if c != out_c * group_size {
        return Err(Error::Config(format!("channel_group_mean_5d: {c} != {out_c} * {group_size}")));
    }
    if group_size == 1 { return Ok(x.clone()); }
    let reshaped = contiguous(ctx, x)?.view([b, out_c, group_size, t, h, w])?;
    let mut acc = reshaped.narrow(2, 0, 1)?.contiguous(ctx)?.view([b, out_c, t, h, w])?;
    for g in 1..group_size {
        add_in_place(ctx, &mut acc, &reshaped.narrow(2, g, 1)?.contiguous(ctx)?.view([b, out_c, t, h, w])?)?;
    }
    scale_in_place(ctx, &mut acc, 1.0 / (group_size as f32))?;
    Ok(acc)
}

pub(crate) fn repeat_interleave_channels_5d(ctx: &StepCtx, x: &Tensor, repeats: usize) -> Result<Tensor> {
    if repeats == 1 { return Ok(x.clone()); }
    let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    let expanded = contiguous(ctx, x)?.view([b, c, 1, t, h, w])?;
    cat(ctx, &vec![&expanded; repeats], 2)?.view([b, c * repeats, t, h, w])
}

pub(crate) fn upload_5d_f32(ctx: &StepCtx, vals: &[f32], shape: [usize; 5], dtype: DType) -> Result<Tensor> {
    match dtype {
        DType::Bf16 => ctx.from_host_f32_as_bf16(vals, shape),
        DType::F32 => ctx.from_host_f32(vals, shape),
        other => nn::to_dtype(ctx, &ctx.from_host_f32(vals, shape)?, other),
    }
}

pub(crate) fn scoped_prefix_loader(wl: &WeightLoader, prefix: &str) -> WeightLoader {
    let trimmed = prefix.trim_end_matches('.');
    if trimmed.is_empty() { wl.clone() } else { wl.pp(trimmed) }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn slice_5d(src: &[f32], b: usize, c: usize, t: usize, h: usize, w: usize, t0: usize, lt: usize, y0: usize, lh: usize, x0: usize, lw: usize) -> Vec<f32> {
    let mut dst = vec![0.0_f32; b * c * lt * lh * lw];
    for bi in 0..b {
        for ci in 0..c {
            let (s_bc, d_bc) = ((bi * c + ci) * t * h * w, (bi * c + ci) * lt * lh * lw);
            for dt in 0..lt {
                for dy in 0..lh {
                    let sr = s_bc + ((t0 + dt) * h + (y0 + dy)) * w + x0;
                    let dr = d_bc + (dt * lh + dy) * lw;
                    dst[dr..dr + lw].copy_from_slice(&src[sr..sr + lw]);
                }
            }
        }
    }
    dst
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn blend_tile_5d(
    acc: &mut [f64], wsum: &mut [f64], tile: &[f32],
    b: usize, c: usize, t_out: usize, h_out: usize, w_out: usize,
    t0: usize, lt: usize, y0: usize, lh: usize, x0: usize, lw: usize,
    wt: &[f32], wy: &[f32], wx: &[f32],
) {
    for (dt, &w_t) in wt.iter().enumerate().take(lt) {
        let ot = t0 + dt;
        if ot >= t_out { continue; }
        for (dy, &w_y) in wy.iter().enumerate().take(lh) {
            let oy = y0 + dy;
            if oy >= h_out { continue; }
            let fty = f64::from(w_t) * f64::from(w_y);
            for (dx, &w_x) in wx.iter().enumerate().take(lw) {
                let ox = x0 + dx;
                if ox >= w_out { continue; }
                let weight = fty * f64::from(w_x);
                let (dst_pos, src_pos) = ((ot * h_out + oy) * w_out + ox, (dt * lh + dy) * lw + dx);
                wsum[dst_pos] += weight;
                for bi in 0..b {
                    for ci in 0..c {
                        let d = (bi * c + ci) * (t_out * h_out * w_out) + dst_pos;
                        let s = (bi * c + ci) * (lt * lh * lw) + src_pos;
                        acc[d] += f64::from(tile[s]) * weight;
                    }
                }
            }
        }
    }
}

pub(crate) fn tile_weight(ranges: &[(usize, usize)], idx: usize, len: usize, scale: usize) -> Vec<f32> {
    let (a, b) = ranges[idx];
    let lo = if idx > 0 { ranges[idx - 1].1.saturating_sub(a) * scale } else { 0 };
    let hi = if idx + 1 < ranges.len() { b.saturating_sub(ranges[idx + 1].0) * scale } else { 0 };
    raised_cosine_tile_weight_1d(len, lo, hi)
}

fn time_tile_weight(ranges: &[(usize, usize)], idx: usize, pt: usize, tr: usize, causal: bool) -> Vec<f32> {
    let (a, b) = ranges[idx];
    let ov_px = |ov: usize| if ov == 0 { 0 } else if causal { 1 + (ov - 1) * tr } else { ov * tr };
    let lo = if idx > 0 { ov_px(ranges[idx - 1].1.saturating_sub(a)) } else { 0 };
    let hi = if idx + 1 < ranges.len() { ov_px(b.saturating_sub(ranges[idx + 1].0)) } else { 0 };
    raised_cosine_tile_weight_1d(pt, lo, hi)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_tiled_5d(
    ctx: &StepCtx, acc: &[f64], wsum: &[f64], shape: [usize; 5], dtype: DType, clamp_unit: bool,
) -> Result<Tensor> {
    let [b, c, t, h, w] = shape;
    let st = t * h * w;
    let mut out = vec![0.0_f32; acc.len()];
    for bi in 0..b {
        for ci in 0..c {
            let base = (bi * c + ci) * st;
            for i in 0..st {
                let v = (acc[base + i] / wsum[i].max(1e-12)) as f32;
                out[base + i] = if clamp_unit { v.clamp(-1.0, 1.0) } else { v };
            }
        }
    }
    upload_5d_f32(ctx, &out, shape, dtype)
}

fn space_to_depth_3d(ctx: &StepCtx, x: &Tensor, r1: usize, r2: usize, r3: usize) -> Result<Tensor> {
    let (b, mut cur_c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    if !t.is_multiple_of(r1) || !h.is_multiple_of(r2) || !w.is_multiple_of(r3) {
        return Err(Error::Config(format!("space_to_depth_3d: [{b},{cur_c},{t},{h},{w}] not divisible by ({r1},{r2},{r3})")));
    }
    let (f_out, h_out, w_out) = (t / r1, h / r2, w / r3);
    let mut cur = contiguous(ctx, x)?;
    if r3 > 1 {
        cur = cur.view([b, cur_c, t, h, w_out, r3])?.permute(&[0, 5, 1, 2, 3, 4])?.contiguous(ctx)?.view([b, r3 * cur_c, t, h, w_out])?;
        cur_c *= r3;
    }
    if r2 > 1 {
        cur = cur.view([b, cur_c, t, h_out, r2, w_out])?.permute(&[0, 4, 1, 2, 3, 5])?.contiguous(ctx)?.view([b, r2 * cur_c, t, h_out, w_out])?;
        cur_c *= r2;
    }
    if r1 > 1 {
        cur = cur.view([b, cur_c, f_out, r1, h_out, w_out])?.permute(&[0, 3, 1, 2, 4, 5])?.contiguous(ctx)?.view([b, r1 * cur_c, f_out, h_out, w_out])?;
    }
    Ok(cur)
}

fn depth_to_space_3d(ctx: &StepCtx, x: &Tensor, r1: usize, r2: usize, r3: usize) -> Result<Tensor> {
    let (b, mut cur_c, mut cur_f, mut cur_h, w_in) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    if !cur_c.is_multiple_of(r1 * r2 * r3) {
        return Err(Error::Config(format!("depth_to_space_3d: channels {cur_c} not divisible by {}", r1 * r2 * r3)));
    }
    let mut cur = contiguous(ctx, x)?;
    if r1 > 1 {
        cur_c /= r1;
        cur = cur.view([b, r1, cur_c, cur_f, cur_h, w_in])?.permute(&[0, 2, 3, 1, 4, 5])?.contiguous(ctx)?.view([b, cur_c, cur_f * r1, cur_h, w_in])?;
        cur_f *= r1;
    }
    if r2 > 1 {
        cur_c /= r2;
        cur = cur.view([b, r2, cur_c, cur_f, cur_h, w_in])?.permute(&[0, 2, 3, 4, 1, 5])?.contiguous(ctx)?.view([b, cur_c, cur_f, cur_h * r2, w_in])?;
        cur_h *= r2;
    }
    if r3 > 1 {
        cur_c /= r3;
        cur = cur.view([b, r3, cur_c, cur_f, cur_h, w_in])?.permute(&[0, 2, 3, 4, 5, 1])?.contiguous(ctx)?.view([b, cur_c, cur_f, cur_h, w_in * r3])?;
    }
    Ok(cur)
}

fn replicate_pad_5d(ctx: &StepCtx, x: &Tensor, pad_t_left: usize, pad_h: usize, pad_w: usize) -> Result<Tensor> {
    if pad_t_left == 0 && pad_h == 0 && pad_w == 0 { return contiguous(ctx, x); }
    let mut cur = contiguous(ctx, x)?;
    if pad_t_left > 0 {
        let first = cur.narrow(2, 0, 1)?;
        let mut parts: Vec<&Tensor> = vec![&first; pad_t_left];
        parts.push(&cur);
        cur = cat(ctx, &parts, 2)?;
    }
    for &(axis, pad) in &[(3isize, pad_h), (4isize, pad_w)] {
        if pad > 0 {
            let (lo, hi) = (cur.narrow(axis, 0, 1)?, cur.narrow(axis, cur.dim(axis)? - 1, 1)?);
            let mut parts: Vec<&Tensor> = Vec::with_capacity(2 * pad + 1);
            parts.extend(std::iter::repeat_n(&lo, pad));
            parts.push(&cur);
            parts.extend(std::iter::repeat_n(&hi, pad));
            cur = cat(ctx, &parts, axis)?;
        }
    }
    Ok(cur)
}

fn causal_upsample_nearest_5d(ctx: &StepCtx, x: &Tensor, (st, sh, sw): (usize, usize, usize)) -> Result<Tensor> {
    if st == 1 && sh == 1 && sw == 1 { return contiguous(ctx, x); }
    let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    let (h_out, w_out) = (h * sh, w * sw);
    let mut cur = contiguous(ctx, x)?;
    if sh > 1 || sw > 1 {
        cur = nn::upsample_nearest_2d_hw(ctx, &cur.view([b * c, t, h, w])?, sh, sw)?.view([b, c, t, h_out, w_out])?;
    }
    if st > 1 && t > 1 {
        let t_tail = t - 1;
        let frame0 = cur.narrow(2, 0, 1)?.contiguous(ctx)?;
        let tail = cur.narrow(2, 1, t_tail)?.contiguous(ctx)?.view([b * c, 1, t_tail, h_out * w_out])?;
        let tail_up = nn::upsample_nearest_2d_hw(ctx, &tail, st, 1)?.view([b, c, t_tail * st, h_out, w_out])?;
        cur = cat(ctx, &[&frame0, &tail_up], 2)?;
    }
    Ok(cur)
}

fn single_head_sdpa(ctx: &StepCtx, q: &Tensor, k: &Tensor, v: &Tensor, attn: &Attention) -> Result<Tensor> {
    if ctx.engine().is_cuda() && ctx.engine().has_row_softmax_bf16() && q.dtype() == DType::Bf16 {
        let mut out = ctx.alloc(q.dim_vec(), DType::Bf16)?;
        tiled_single_head_sdpa_bf16(ctx, q, k, v, &mut out, 1024)?;
        Ok(out)
    } else {
        attn.forward(ctx, q, k, v, AttnSpec::new().with_ulysses(UlyssesMode::Disabled).with_exact_layer(true))
    }
}

// ============================================================================
// Unified 3D VAE layers
// ============================================================================

#[derive(Debug, Clone)]
enum Conv3dLayer {
    Symmetric(Conv3d),
    Causal { conv: Conv3d, pad_t_left: usize, pad_h: usize, pad_w: usize },
}

impl Conv3dLayer {
    fn load(w: &WeightLoader, name: &str, in_c: usize, out_c: usize, k: (usize, usize, usize), st: (usize, usize, usize), v: HunyuanVae3dVariant) -> Result<Self> {
        match v {
            HunyuanVae3dVariant::DcaeConv3d => Ok(Self::Symmetric(w.conv3d(name, Conv3dConfig::symmetric(in_c, out_c, k, (k.0 / 2, k.1 / 2, k.2 / 2)).with_stride(st))?)),
            HunyuanVae3dVariant::CausalVideo => Ok(Self::Causal {
                conv: w.pp(name).conv3d("conv", Conv3dConfig::symmetric(in_c, out_c, k, (0, 0, 0)).with_stride(st).with_bias(true))?,
                pad_t_left: k.0.saturating_sub(1), pad_h: k.1 / 2, pad_w: k.2 / 2,
            }),
        }
    }
    fn out_channels(&self) -> usize { match self { Self::Symmetric(c) | Self::Causal { conv: c, .. } => c.config.out_channels } }
    fn weight_dtype(&self) -> DType { match self { Self::Symmetric(c) | Self::Causal { conv: c, .. } => c.weight.as_tensor().dtype() } }
    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Symmetric(c) => c.forward(ctx, x),
            Self::Causal { conv, pad_t_left, pad_h, pad_w } => conv.forward(ctx, &replicate_pad_5d(ctx, x, *pad_t_left, *pad_h, *pad_w)?),
        }
    }
}

#[derive(Debug, Clone)]
struct ResnetBlock3d { norm1: GroupNorm, conv1: Conv3dLayer, norm2: GroupNorm, conv2: Conv3dLayer, shortcut: Option<Conv3dLayer> }

impl ResnetBlock3d {
    fn load(w: &WeightLoader, in_c: usize, out_c: usize, cfg: &HunyuanVae3dConfig) -> Result<Self> {
        let sc = if cfg.variant == HunyuanVae3dVariant::DcaeConv3d { "nin_shortcut" } else { "conv_shortcut" };
        Ok(Self {
            norm1: w.group_norm("norm1", cfg.norm_num_groups, in_c, cfg.norm_eps)?,
            conv1: Conv3dLayer::load(w, "conv1", in_c, out_c, (3, 3, 3), (1, 1, 1), cfg.variant)?,
            norm2: w.group_norm("norm2", cfg.norm_num_groups, out_c, cfg.norm_eps)?,
            conv2: Conv3dLayer::load(w, "conv2", out_c, out_c, (3, 3, 3), (1, 1, 1), cfg.variant)?,
            shortcut: (in_c != out_c).then(|| Conv3dLayer::load(w, sc, in_c, out_c, (1, 1, 1), (1, 1, 1), cfg.variant)).transpose()?,
        })
    }
    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        ctx.scoped_out([x.dim(0)?, self.conv2.out_channels(), x.dim(2)?, x.dim(3)?, x.dim(4)?], x.dtype(), |s, out| {
            let h1 = self.conv1.forward(s, &self.norm1.forward_silu(s, x)?)?;
            let mut h2 = self.conv2.forward(s, &self.norm2.forward_silu(s, &h1)?)?;
            if let Some(sc) = &self.shortcut { add_in_place(s, &mut h2, &sc.forward(s, x)?)?; } else { add_in_place(s, &mut h2, x)?; }
            copy_into(s, &h2, out)
        })
    }
}

#[derive(Debug, Clone)]
struct Conv1x1Attn { norm: GroupNorm, q: Conv3d, k: Conv3d, v: Conv3d, proj_out: Conv3d, attn: Attention }

#[derive(Debug, Clone)]
struct CausalLinearAttn { group_norm: GroupNorm, to_q: Linear, to_k: Linear, to_v: Linear, to_out: Linear, attn: Attention }

#[derive(Debug, Clone)]
enum MidAttention3d {
    Conv1x1(Box<Conv1x1Attn>),
    CausalLinear(Box<CausalLinearAttn>),
}

impl MidAttention3d {
    fn load(w: &WeightLoader, c: usize, cfg: &HunyuanVae3dConfig) -> Result<Self> {
        match cfg.variant {
            HunyuanVae3dVariant::DcaeConv3d => {
                let k1 = Conv3dConfig::symmetric(c, c, (1, 1, 1), (0, 0, 0));
                Ok(Self::Conv1x1(Box::new(Conv1x1Attn {
                    norm: w.group_norm("norm", cfg.norm_num_groups, c, cfg.norm_eps)?,
                    q: w.conv3d("q", k1)?, k: w.conv3d("k", k1)?, v: w.conv3d("v", k1)?, proj_out: w.conv3d("proj_out", k1)?,
                    attn: Attention::new(1, c),
                })))
            }
            HunyuanVae3dVariant::CausalVideo => Ok(Self::CausalLinear(Box::new(CausalLinearAttn {
                group_norm: w.group_norm("group_norm", cfg.norm_num_groups, c, cfg.norm_eps)?,
                to_q: w.linear_bias("to_q", c, c)?, to_k: w.linear_bias("to_k", c, c)?, to_v: w.linear_bias("to_v", c, c)?,
                to_out: w.pp("to_out").linear_bias("0", c, c)?, attn: Attention::new(1, c),
            }))),
        }
    }
    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let (spatial, seq) = (h * w, t * h * w);
        ctx.scoped_out([b, c, t, h, w], x.dtype(), |s, out| {
            let mut res = match self {
                Self::Conv1x1(m) => {
                    let xn = m.norm.forward(s, x)?;
                    let to_seq = |t5: Tensor| t5.view([b, c, seq])?.transpose(1, 2)?.contiguous(s)?.view([b, seq, 1, c]);
                    let ao = single_head_sdpa(s, &to_seq(m.q.forward(s, &xn)?)?, &to_seq(m.k.forward(s, &xn)?)?, &to_seq(m.v.forward(s, &xn)?)?, &m.attn)?;
                    m.proj_out.forward(s, &ao.view([b, seq, c])?.transpose(1, 2)?.contiguous(s)?.view([b, c, t, h, w])?)?
                }
                Self::CausalLinear(m) => {
                    let toks = m.group_norm.forward(s, x)?.permute(&[0, 2, 3, 4, 1])?.contiguous(s)?.view([b, seq, c])?;
                    let (q, k, v) = (m.to_q.forward(s, &toks)?.view([b, seq, 1, c])?, m.to_k.forward(s, &toks)?.view([b, seq, 1, c])?, m.to_v.forward(s, &toks)?.view([b, seq, 1, c])?);
                    let ao = if t > 1 {
                        let frames: Vec<Tensor> = (0..t).map(|ft| {
                            single_head_sdpa(s, &q.narrow(1, ft * spatial, spatial)?.contiguous(s)?, &k.narrow(1, 0, (ft + 1) * spatial)?.contiguous(s)?, &v.narrow(1, 0, (ft + 1) * spatial)?.contiguous(s)?, &m.attn)
                        }).collect::<Result<_>>()?;
                        let refs: Vec<&Tensor> = frames.iter().collect();
                        cat(s, &refs, 1)?
                    } else { single_head_sdpa(s, &q, &k, &v, &m.attn)? };
                    m.to_out.forward(s, &ao.view([b, seq, c])?)?.view([b, t, h, w, c])?.permute(&[0, 4, 1, 2, 3])?.contiguous(s)?
                }
            };
            add_in_place(s, &mut res, x)?;
            copy_into(s, &res, out)
        })
    }
}

#[derive(Debug, Clone)]
enum Downsample3d { Dcae { conv: Conv3d, add_t: bool, out_c: usize, group_size: usize }, Causal(Conv3dLayer) }

impl Downsample3d {
    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dcae { conv, add_t, out_c, group_size } => {
                let (b, _, t, h, w, r1) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?, if *add_t { 2 } else { 1 });
                ctx.scoped_out([b, *out_c, t / r1, h / 2, w / 2], x.dtype(), |s, out| {
                    let mut y = space_to_depth_3d(s, &conv.forward(s, x)?, r1, 2, 2)?;
                    add_in_place(s, &mut y, &channel_group_mean_5d(s, &space_to_depth_3d(s, x, r1, 2, 2)?, *out_c, *group_size)?)?;
                    copy_into(s, &y, out)
                })
            }
            Self::Causal(c) => c.forward(ctx, x),
        }
    }
}

#[derive(Debug, Clone)]
enum Upsample3d { Dcae { conv: Conv3d, add_t: bool, repeats: usize }, Causal { factor: (usize, usize, usize), conv: Conv3dLayer } }

impl Upsample3d {
    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        match self {
            Self::Dcae { conv, add_t, repeats } => {
                let r1 = if *add_t { 2 } else { 1 };
                ctx.scoped_out([b, conv.weight.shape[0] / (r1 * 4), t * r1, h * 2, w * 2], x.dtype(), |s, out| {
                    let mut y = depth_to_space_3d(s, &conv.forward(s, x)?, r1, 2, 2)?;
                    add_in_place(s, &mut y, &depth_to_space_3d(s, &repeat_interleave_channels_5d(s, x, *repeats)?, r1, 2, 2)?)?;
                    copy_into(s, &y, out)
                })
            }
            Self::Causal { factor, conv } => {
                let out_t = if factor.0 > 1 && t > 1 { 1 + (t - 1) * factor.0 } else { t };
                ctx.scoped_out([b, c, out_t, h * factor.1, w * factor.2], x.dtype(), |s, out| {
                    copy_into(s, &conv.forward(s, &causal_upsample_nearest_5d(s, x, *factor)?)?, out)
                })
            }
        }
    }
}

#[derive(Debug, Clone)]
struct EncoderInner {
    quant_conv: Option<Conv3d>, conv_in: Conv3dLayer, down: Vec<(Vec<ResnetBlock3d>, Option<Downsample3d>)>,
    mid0: ResnetBlock3d, mid_attn: Option<MidAttention3d>, mid1: ResnetBlock3d, norm_out: GroupNorm, conv_out: Conv3dLayer,
}

#[derive(Debug, Clone)]
struct DecoderInner {
    post_quant_conv: Option<Conv3d>, conv_in: Conv3dLayer, mid0: ResnetBlock3d, mid_attn: Option<MidAttention3d>,
    mid1: ResnetBlock3d, up: Vec<(Vec<ResnetBlock3d>, Option<Upsample3d>)>, norm_out: GroupNorm, conv_out: Conv3dLayer,
}

fn load_mid(w: &WeightLoader, ch: usize, cfg: &HunyuanVae3dConfig) -> Result<(ResnetBlock3d, Option<MidAttention3d>, ResnetBlock3d)> {
    let (m, r0, r1, att) = match cfg.variant {
        HunyuanVae3dVariant::DcaeConv3d => (w.pp("mid"), "block_1", "block_2", "attn_1"),
        HunyuanVae3dVariant::CausalVideo => (w.pp("mid_block"), "resnets.0", "resnets.1", "attentions.0"),
    };
    Ok((
        ResnetBlock3d::load(&m.pp(r0), ch, ch, cfg)?,
        cfg.mid_block_add_attention.then(|| MidAttention3d::load(&m.pp(att), ch, cfg)).transpose()?,
        ResnetBlock3d::load(&m.pp(r1), ch, ch, cfg)?,
    ))
}

fn load_encoder(w: &WeightLoader, cfg: &HunyuanVae3dConfig) -> Result<PinnedModule<EncoderInner>> {
    w.stage_group("hunyuan3d_vae_encoder", |g| {
        let root = scoped_prefix_loader(g, &cfg.key_prefix);
        let quant_conv = (cfg.variant == HunyuanVae3dVariant::CausalVideo).then(|| {
            let z2 = 2 * cfg.latent_channels;
            root.conv3d("quant_conv", Conv3dConfig::symmetric(z2, z2, (1, 1, 1), (0, 0, 0)).with_bias(true))
        }).transpose()?;
        let enc = root.pp("encoder");
        let conv_in = Conv3dLayer::load(&enc, "conv_in", cfg.in_channels, cfg.block_out_channels[0], (3, 3, 3), (1, 1, 1), cfg.variant)?;
        let (log2_s, log2_st) = (cfg.ffactor_spatial.trailing_zeros() as usize, (cfg.ffactor_spatial / cfg.ffactor_temporal).trailing_zeros() as usize);
        let (mut down, mut block_in) = (Vec::with_capacity(cfg.block_out_channels.len()), cfg.block_out_channels[0]);
        for (i, &ch) in cfg.block_out_channels.iter().enumerate() {
            let (lv, rp) = if cfg.variant == HunyuanVae3dVariant::DcaeConv3d { (enc.pp(format!("down.{i}")), "block") } else { (enc.pp(format!("down_blocks.{i}")), "resnets") };
            let mut blocks = Vec::with_capacity(cfg.layers_per_block);
            for b in 0..cfg.layers_per_block { blocks.push(ResnetBlock3d::load(&lv.pp(format!("{rp}.{b}")), block_in, ch, cfg)?); block_in = ch; }
            let ds = match cfg.variant {
                HunyuanVae3dVariant::DcaeConv3d if i < log2_s => {
                    let (add_t, next_c) = (i >= log2_st, if cfg.downsample_match_channel { cfg.block_out_channels[i + 1] } else { block_in });
                    let factor = if add_t { 8 } else { 4 };
                    if !next_c.is_multiple_of(factor) { return Err(Error::Config(format!("DownsampleDcae out_c {next_c} not divisible by {factor}"))); }
                    let conv = lv.pp("downsample").conv3d("conv", Conv3dConfig::symmetric(block_in, next_c / factor, (3, 3, 3), (1, 1, 1)))?;
                    let group_size = (factor * block_in) / next_c;
                    block_in = next_c;
                    Some(Downsample3d::Dcae { conv, add_t, out_c: next_c, group_size })
                }
                HunyuanVae3dVariant::CausalVideo => cfg.causal_level_factor(i).map(|st| {
                    Conv3dLayer::load(&lv.pp("downsamplers.0"), "conv", block_in, block_in, (3, 3, 3), st, cfg.variant).map(Downsample3d::Causal)
                }).transpose()?,
                _ => None,
            };
            down.push((blocks, ds));
        }
        let (mid0, mid_attn, mid1) = load_mid(&enc, block_in, cfg)?;
        let norm_out = enc.group_norm(if cfg.variant == HunyuanVae3dVariant::DcaeConv3d { "norm_out" } else { "conv_norm_out" }, cfg.norm_num_groups, block_in, cfg.norm_eps)?;
        let conv_out = Conv3dLayer::load(&enc, "conv_out", block_in, 2 * cfg.latent_channels, (3, 3, 3), (1, 1, 1), cfg.variant)?;
        Ok(EncoderInner { quant_conv, conv_in, down, mid0, mid_attn, mid1, norm_out, conv_out })
    })
}

fn load_decoder(w: &WeightLoader, cfg: &HunyuanVae3dConfig) -> Result<PinnedModule<DecoderInner>> {
    w.stage_group("hunyuan3d_vae_decoder", |g| {
        let root = scoped_prefix_loader(g, &cfg.key_prefix);
        let post_quant_conv = (cfg.variant == HunyuanVae3dVariant::CausalVideo).then(|| {
            root.conv3d("post_quant_conv", Conv3dConfig::symmetric(cfg.latent_channels, cfg.latent_channels, (1, 1, 1), (0, 0, 0)).with_bias(true))
        }).transpose()?;
        let dec = root.pp("decoder");
        let rev: Vec<usize> = cfg.block_out_channels.iter().copied().rev().collect();
        let mut block_in = rev[0];
        let conv_in = Conv3dLayer::load(&dec, "conv_in", cfg.latent_channels, block_in, (3, 3, 3), (1, 1, 1), cfg.variant)?;
        let (mid0, mid_attn, mid1) = load_mid(&dec, block_in, cfg)?;
        let (log2_s, log2_t) = (cfg.ffactor_spatial.trailing_zeros() as usize, cfg.ffactor_temporal.trailing_zeros() as usize);
        let mut up = Vec::with_capacity(rev.len());
        for (i, &ch) in rev.iter().enumerate() {
            let (lv, rp) = if cfg.variant == HunyuanVae3dVariant::DcaeConv3d { (dec.pp(format!("up.{i}")), "block") } else { (dec.pp(format!("up_blocks.{i}")), "resnets") };
            let mut blocks = Vec::with_capacity(cfg.layers_per_block + 1);
            for b in 0..=cfg.layers_per_block { blocks.push(ResnetBlock3d::load(&lv.pp(format!("{rp}.{b}")), block_in, ch, cfg)?); block_in = ch; }
            let us = match cfg.variant {
                HunyuanVae3dVariant::DcaeConv3d if i < log2_s || i < log2_t => {
                    let (add_t, next_c) = (i < log2_t, if cfg.upsample_match_channel { rev[i + 1] } else { block_in });
                    let factor = if add_t { 8 } else { 4 };
                    let conv = lv.pp("upsample").conv3d("conv", Conv3dConfig::symmetric(block_in, next_c * factor, (3, 3, 3), (1, 1, 1)))?;
                    let repeats = (factor * next_c) / block_in;
                    block_in = next_c;
                    Some(Upsample3d::Dcae { conv, add_t, repeats })
                }
                HunyuanVae3dVariant::CausalVideo => cfg.causal_level_factor(i).map(|factor| {
                    Conv3dLayer::load(&lv.pp("upsamplers.0"), "conv", block_in, block_in, (3, 3, 3), (1, 1, 1), cfg.variant)
                        .map(|conv| Upsample3d::Causal { factor, conv })
                }).transpose()?,
                _ => None,
            };
            up.push((blocks, us));
        }
        let norm_out = dec.group_norm(if cfg.variant == HunyuanVae3dVariant::DcaeConv3d { "norm_out" } else { "conv_norm_out" }, cfg.norm_num_groups, block_in, cfg.norm_eps)?;
        let conv_out = Conv3dLayer::load(&dec, "conv_out", block_in, cfg.out_channels, (3, 3, 3), (1, 1, 1), cfg.variant)?;
        Ok(DecoderInner { post_quant_conv, conv_in, mid0, mid_attn, mid1, up, norm_out, conv_out })
    })
}

/// Unified 3D Hunyuan VAE (`Hunyuan-Image-3` `AutoencoderKLConv3D` + `Kandinsky-6` `AutoencoderKLHunyuanVideo`).
#[derive(Debug, Clone)]
pub struct HunyuanVae3d {
    config: HunyuanVae3dConfig,
    encoder: Option<PinnedModule<EncoderInner>>,
    decoder: Option<PinnedModule<DecoderInner>>,
    manifest: WeightManifest,
}

impl HunyuanVae3d {
    pub fn load(config: HunyuanVae3dConfig, w: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let (encoder, decoder) = (Some(load_encoder(w, &config)?), Some(load_decoder(w, &config)?));
        Ok(Self { config, encoder, decoder, manifest: w.finish_manifest() })
    }
    pub fn load_encoder_only(config: HunyuanVae3dConfig, w: &WeightLoader) -> Result<Self> {
        config.validate()?;
        Ok(Self { encoder: Some(load_encoder(w, &config)?), decoder: None, config, manifest: w.finish_manifest() })
    }
    pub fn load_decoder_only(config: HunyuanVae3dConfig, w: &WeightLoader) -> Result<Self> {
        config.validate()?;
        Ok(Self { encoder: None, decoder: Some(load_decoder(w, &config)?), config, manifest: w.finish_manifest() })
    }
    pub fn manifest_for(config: HunyuanVae3dConfig) -> Result<WeightManifest> {
        Ok(Self::load(config, &WeightLoader::manifest())?.manifest)
    }
    pub fn config(&self) -> &HunyuanVae3dConfig { &self.config }
    pub fn manifest(&self) -> &WeightManifest { &self.manifest }
    pub fn has_encoder(&self) -> bool { self.encoder.is_some() }
    pub fn has_decoder(&self) -> bool { self.decoder.is_some() }

    /// Encode 5D `[B, C, T, H, W]` image (`T = 1`) or video (`T > 1`) into scaled 5D latents.
    pub fn encode_5d(&self, ctx: &StepCtx, x_bcthw: &Tensor, sample_noise: Option<&Tensor>) -> Result<Tensor> {
        let enc = self.encoder.as_ref().ok_or_else(|| Error::Config("HunyuanVae3d encoder not loaded".into()))?;
        let (b, _, t, h, w, cfg) = (x_bcthw.dim(0)?, x_bcthw.dim(1)?, x_bcthw.dim(2)?, x_bcthw.dim(3)?, x_bcthw.dim(4)?, &self.config);
        if !h.is_multiple_of(cfg.ffactor_spatial) || !w.is_multiple_of(cfg.ffactor_spatial) {
            return Err(Error::Config(format!("HunyuanVae3d encode {h}x{w} not divisible by {}", cfg.ffactor_spatial)));
        }
        let caller_dtype = x_bcthw.dtype();
        enc.with_pinned(ctx, |m| {
            let wdt = m.conv_in.weight_dtype();
            let x_in = if caller_dtype == wdt { contiguous(ctx, x_bcthw)? } else { nn::to_dtype(ctx, x_bcthw, wdt)? };
            let x_rep = if cfg.variant == HunyuanVae3dVariant::DcaeConv3d && t == 1 && cfg.ffactor_temporal > 1 {
                cat(ctx, &vec![&x_in; cfg.ffactor_temporal], 2)?
            } else if cfg.variant == HunyuanVae3dVariant::DcaeConv3d && !t.is_multiple_of(cfg.ffactor_temporal) {
                return Err(Error::Config(format!("DcaeConv3d encode T={t} must be 1 or divisible by {}", cfg.ffactor_temporal)));
            } else { x_in };
            let mut cur = m.conv_in.forward(ctx, &x_rep)?;
            for (blocks, ds) in &m.down {
                for blk in blocks { cur = blk.forward(ctx, &cur)?; }
                if let Some(d) = ds { cur = d.forward(ctx, &cur)?; }
            }
            cur = m.mid0.forward(ctx, &cur)?;
            if let Some(attn) = &m.mid_attn { cur = attn.forward(ctx, &cur)?; }
            cur = m.mid1.forward(ctx, &cur)?;
            let mut moments = m.conv_out.forward(ctx, &m.norm_out.forward_silu(ctx, &cur)?)?;
            if cfg.variant == HunyuanVae3dVariant::DcaeConv3d {
                let last_ch = *cfg.block_out_channels.last().unwrap();
                add_in_place(ctx, &mut moments, &channel_group_mean_5d(ctx, &cur, 2 * cfg.latent_channels, last_ch / (2 * cfg.latent_channels))?)?;
            }
            if let Some(qc) = &m.quant_conv { moments = qc.forward(ctx, &moments)?; }
            let mut lat = moments.narrow(1, 0, cfg.latent_channels)?.contiguous(ctx)?;
            let lshape = [b, cfg.latent_channels, lat.dim(2)?, lat.dim(3)?, lat.dim(4)?];
            if let Some(noise) = sample_noise {
                let mut lv_t = moments.narrow(1, cfg.latent_channels, cfg.latent_channels)?.contiguous(ctx)?;
                clamp_in_place(ctx, &mut lv_t, -30.0, 20.0)?;
                let (lv, ns, mut mean) = (ctx.to_host_f32(&lv_t)?, ctx.to_host_f32(noise)?, ctx.to_host_f32(&lat)?);
                if ns.len() != mean.len() { return Err(Error::Config(format!("sample_noise len {} != {}", ns.len(), mean.len()))); }
                for i in 0..mean.len() { mean[i] += (0.5 * lv[i]).exp() * ns[i]; }
                lat = upload_5d_f32(ctx, &mean, lshape, lat.dtype())?;
            }
            if cfg.shift_factor != 0.0 {
                let vals: Vec<f32> = ctx.to_host_f32(&lat)?.into_iter().map(|v| v - cfg.shift_factor as f32).collect();
                lat = upload_5d_f32(ctx, &vals, lshape, lat.dtype())?;
            }
            if (cfg.scaling_factor - 1.0).abs() > 1e-7 { scale_in_place(ctx, &mut lat, cfg.scaling_factor as f32)?; }
            if lat.dtype() == caller_dtype { Ok(lat) } else { nn::to_dtype(ctx, &lat, caller_dtype) }
        })
    }

    /// Decode 5D latents `[B, Z, T_lat, H_lat, W_lat]` into full 5D video `[B, out_c, T_out, H, W]`.
    pub fn decode_5d(&self, ctx: &StepCtx, z_bcthw: &Tensor) -> Result<Tensor> {
        let dec = self.decoder.as_ref().ok_or_else(|| Error::Config("HunyuanVae3d decoder not loaded".into()))?;
        let (b, z_c, t_lat, h_lat, w_lat, cfg) = (z_bcthw.dim(0)?, z_bcthw.dim(1)?, z_bcthw.dim(2)?, z_bcthw.dim(3)?, z_bcthw.dim(4)?, &self.config);
        let caller_dtype = z_bcthw.dtype();
        dec.with_pinned(ctx, |m| {
            let wdt = m.conv_in.weight_dtype();
            let mut z = if caller_dtype == wdt { contiguous(ctx, z_bcthw)? } else { nn::to_dtype(ctx, z_bcthw, wdt)? };
            if (cfg.scaling_factor - 1.0).abs() > 1e-7 { scale_in_place(ctx, &mut z, (1.0 / cfg.scaling_factor) as f32)?; }
            if cfg.shift_factor != 0.0 {
                let vals: Vec<f32> = ctx.to_host_f32(&z)?.into_iter().map(|v| v + cfg.shift_factor as f32).collect();
                z = upload_5d_f32(ctx, &vals, [b, z_c, t_lat, h_lat, w_lat], wdt)?;
            }
            if let Some(pqc) = &m.post_quant_conv { z = pqc.forward(ctx, &z)?; }
            let mut cur = m.conv_in.forward(ctx, &z)?;
            if cfg.variant == HunyuanVae3dVariant::DcaeConv3d {
                add_in_place(ctx, &mut cur, &repeat_interleave_channels_5d(ctx, &z, *cfg.block_out_channels.last().unwrap() / cfg.latent_channels)?)?;
            }
            cur = m.mid0.forward(ctx, &cur)?;
            if let Some(attn) = &m.mid_attn { cur = attn.forward(ctx, &cur)?; }
            cur = m.mid1.forward(ctx, &cur)?;
            for (blocks, us) in &m.up {
                for blk in blocks { cur = blk.forward(ctx, &cur)?; }
                if let Some(u) = us { cur = u.forward(ctx, &cur)?; }
            }
            cur = m.conv_out.forward(ctx, &m.norm_out.forward_silu(ctx, &cur)?)?;
            if cfg.clamp_output { clamp_in_place(ctx, &mut cur, -1.0, 1.0)?; }
            if cur.dtype() == caller_dtype { Ok(cur) } else { nn::to_dtype(ctx, &cur, caller_dtype) }
        })
    }

    pub fn decode_image_5d(&self, ctx: &StepCtx, z_bcthw: &Tensor) -> Result<Tensor> {
        let out = self.decode_5d(ctx, z_bcthw)?;
        let ot = out.dim(2)?;
        if ot == 1 { Ok(out) } else { out.narrow(2, ot - 1, 1)?.contiguous(ctx) }
    }

    pub fn encode_4d(&self, ctx: &StepCtx, img: &Tensor, sample_noise: Option<&Tensor>) -> Result<Tensor> {
        let (b, c, h, w) = (img.dim(0)?, img.dim(1)?, img.dim(2)?, img.dim(3)?);
        let z5 = self.encode_5d(ctx, &contiguous(ctx, img)?.view([b, c, 1, h, w])?, sample_noise)?;
        z5.view([b, z5.dim(1)?, z5.dim(3)?, z5.dim(4)?])
    }

    pub fn decode_4d(&self, ctx: &StepCtx, lat: &Tensor) -> Result<Tensor> {
        let (b, c, lh, lw) = (lat.dim(0)?, lat.dim(1)?, lat.dim(2)?, lat.dim(3)?);
        let y5 = self.decode_image_5d(ctx, &contiguous(ctx, lat)?.view([b, c, 1, lh, lw])?)?;
        y5.view([b, y5.dim(1)?, y5.dim(3)?, y5.dim(4)?])
    }

    pub fn estimate_decode_tile_vram_bytes(&self, b: usize, t_lat: usize, h_lat: usize, w_lat: usize) -> u64 {
        const MIB: u64 = 1024 * 1024;
        if b == 0 || t_lat == 0 || h_lat == 0 || w_lat == 0 { return 0; }
        let t_out = match self.config.variant {
            HunyuanVae3dVariant::DcaeConv3d => t_lat.saturating_mul(self.config.ffactor_temporal),
            HunyuanVae3dVariant::CausalVideo => if t_lat > 1 { 1 + (t_lat - 1).saturating_mul(self.config.ffactor_temporal) } else { 1 },
        };
        let c0 = self.config.block_out_channels.first().copied().unwrap_or(128);
        (b as u64).saturating_mul(c0 as u64).saturating_mul(t_out as u64)
            .saturating_mul(h_lat.saturating_mul(self.config.ffactor_spatial) as u64)
            .saturating_mul(w_lat.saturating_mul(self.config.ffactor_spatial) as u64)
            .saturating_mul(12).saturating_add(512 * MIB)
    }

    pub fn select_decode_tiling_for_free_vram(&self, b: usize, t_lat: usize, h_lat: usize, w_lat: usize, free: Option<u64>) -> HunyuanVae3dTileConfig {
        let fallback = HunyuanVae3dTileConfig::video_default();
        let Some(free) = free.filter(|&v| v > 0) else { return fallback; };
        let (full_t, full_hw) = (t_lat.max(1), h_lat.max(w_lat).max(1));
        for cand in [
            HunyuanVae3dTileConfig { tile_lat_t: full_t, overlap_lat_t: 0, tile_lat_hw: full_hw, overlap_lat_hw: 0 },
            HunyuanVae3dTileConfig { tile_lat_t: 8, overlap_lat_t: 2, tile_lat_hw: full_hw, overlap_lat_hw: 0 },
            HunyuanVae3dTileConfig { tile_lat_t: 4, overlap_lat_t: 1, tile_lat_hw: full_hw, overlap_lat_hw: 0 },
            HunyuanVae3dTileConfig { tile_lat_t: 8, overlap_lat_t: 2, tile_lat_hw: 64, overlap_lat_hw: 8 },
            HunyuanVae3dTileConfig { tile_lat_t: 4, overlap_lat_t: 1, tile_lat_hw: 64, overlap_lat_hw: 8 },
            fallback,
        ] {
            if self.estimate_decode_tile_vram_bytes(b, t_lat.min(cand.tile_lat_t), h_lat.min(cand.tile_lat_hw), w_lat.min(cand.tile_lat_hw)) <= free {
                return cand;
            }
        }
        fallback
    }

    pub fn decode_adaptive(&self, ctx: &StepCtx, z_bcthw: &Tensor) -> Result<Tensor> {
        let budget = ctx.engine().vram_budget_bytes();
        let free = ctx.engine().mem_info().map(|(u, tot)| { let l = tot.saturating_sub(u); if budget > 0 { l.min(budget) } else { l } });
        let tile = self.select_decode_tiling_for_free_vram(z_bcthw.dim(0)?, z_bcthw.dim(2)?, z_bcthw.dim(3)?, z_bcthw.dim(4)?, free);
        self.decode_tiled(ctx, z_bcthw, tile)
    }

    /// Spatial + temporal overlap-tiled 5D encode with C1 raised-cosine seam blending.
    pub fn encode_tiled(&self, ctx: &StepCtx, x_bcthw: &Tensor, tile: HunyuanVae3dTileConfig, sample_noise: Option<&Tensor>) -> Result<Tensor> {
        if tile.tile_lat_t == 0 || tile.tile_lat_hw == 0 || tile.overlap_lat_t >= tile.tile_lat_t || tile.overlap_lat_hw >= tile.tile_lat_hw {
            return Err(Error::Config(format!("invalid HunyuanVae3dTileConfig: {tile:?}")));
        }
        let (b, c_in, t, h, w) = (x_bcthw.dim(0)?, x_bcthw.dim(1)?, x_bcthw.dim(2)?, x_bcthw.dim(3)?, x_bcthw.dim(4)?);
        let (sr, tr, z_c, dtype) = (self.config.ffactor_spatial, self.config.ffactor_temporal, self.config.latent_channels, x_bcthw.dtype());
        let (h_lat, w_lat) = (h / sr, w / sr);
        let t_lat = match self.config.variant {
            HunyuanVae3dVariant::DcaeConv3d => if t == 1 { 1 } else { t / tr },
            HunyuanVae3dVariant::CausalVideo => if t > 1 { 1 + (t - 1) / tr } else { 1 },
        };
        if t_lat <= tile.tile_lat_t && h_lat <= tile.tile_lat_hw && w_lat <= tile.tile_lat_hw {
            return self.encode_5d(ctx, x_bcthw, sample_noise);
        }
        let (src, noise_host) = (ctx.to_host_f32(x_bcthw)?, sample_noise.map(|n| ctx.to_host_f32(n)).transpose()?);
        let (t_ranges, y_ranges, x_ranges) = (compute_tile_ranges(t_lat, tile.tile_lat_t, tile.overlap_lat_t), compute_tile_ranges(h_lat, tile.tile_lat_hw, tile.overlap_lat_hw), compute_tile_ranges(w_lat, tile.tile_lat_hw, tile.overlap_lat_hw));
        let (mut acc, mut wsum) = (vec![0.0_f64; b * z_c * t_lat * h_lat * w_lat], vec![0.0_f64; t_lat * h_lat * w_lat]);
        for (ti, &(t0, t1)) in t_ranges.iter().enumerate() {
            let lt = t1 - t0;
            let (pt0, pt) = match self.config.variant {
                HunyuanVae3dVariant::DcaeConv3d if t == 1 => (0, 1),
                HunyuanVae3dVariant::DcaeConv3d => (t0 * tr, lt * tr),
                HunyuanVae3dVariant::CausalVideo => (t0 * tr, if lt > 1 { 1 + (lt - 1) * tr } else { 1 }),
            };
            let wt = tile_weight(&t_ranges, ti, lt, 1);
            for (yi, &(y0, y1)) in y_ranges.iter().enumerate() {
                let (lh, wy) = (y1 - y0, tile_weight(&y_ranges, yi, y1 - y0, 1));
                for (xi, &(x0, x1)) in x_ranges.iter().enumerate() {
                    ctx.check_cancelled()?;
                    let (lw, wx) = (x1 - x0, tile_weight(&x_ranges, xi, x1 - x0, 1));
                    let sub_buf = slice_5d(&src, b, c_in, t, h, w, pt0, pt, y0 * sr, lh * sr, x0 * sr, lw * sr);
                    let n_buf = noise_host.as_ref().map(|nh| slice_5d(nh, b, z_c, t_lat, h_lat, w_lat, t0, lt, y0, lh, x0, lw));
                    let tile_vals = ctx.scope(|s| {
                        let sub = upload_5d_f32(s, &sub_buf, [b, c_in, pt, lh * sr, lw * sr], dtype)?;
                        let nt = n_buf.as_ref().map(|nb| upload_5d_f32(s, nb, [b, z_c, lt, lh, lw], dtype)).transpose()?;
                        s.to_host_f32(&self.encode_5d(s, &sub, nt.as_ref())?)
                    })?;
                    blend_tile_5d(&mut acc, &mut wsum, &tile_vals, b, z_c, t_lat, h_lat, w_lat, t0, lt, y0, lh, x0, lw, &wt, &wy, &wx);
                }
            }
        }
        finalize_tiled_5d(ctx, &acc, &wsum, [b, z_c, t_lat, h_lat, w_lat], dtype, false)
    }

    /// Spatial + temporal overlap-tiled 5D decode with C1 raised-cosine seam blending.
    pub fn decode_tiled(&self, ctx: &StepCtx, z_bcthw: &Tensor, tile: HunyuanVae3dTileConfig) -> Result<Tensor> {
        if tile.tile_lat_t == 0 || tile.tile_lat_hw == 0 || tile.overlap_lat_t >= tile.tile_lat_t || tile.overlap_lat_hw >= tile.tile_lat_hw {
            return Err(Error::Config(format!("invalid HunyuanVae3dTileConfig: {tile:?}")));
        }
        let (b, z_c, t_lat, h_lat, w_lat) = (z_bcthw.dim(0)?, z_bcthw.dim(1)?, z_bcthw.dim(2)?, z_bcthw.dim(3)?, z_bcthw.dim(4)?);
        if t_lat <= tile.tile_lat_t && h_lat <= tile.tile_lat_hw && w_lat <= tile.tile_lat_hw {
            return self.decode_5d(ctx, z_bcthw);
        }
        let (sr, tr, c_out, dtype) = (self.config.ffactor_spatial, self.config.ffactor_temporal, self.config.out_channels, z_bcthw.dtype());
        let t_out = match self.config.variant {
            HunyuanVae3dVariant::DcaeConv3d => t_lat * tr,
            HunyuanVae3dVariant::CausalVideo => if t_lat > 1 { 1 + (t_lat - 1) * tr } else { 1 },
        };
        let (h_out, w_out, src) = (h_lat * sr, w_lat * sr, ctx.to_host_f32(z_bcthw)?);
        let (t_ranges, y_ranges, x_ranges) = (compute_tile_ranges(t_lat, tile.tile_lat_t, tile.overlap_lat_t), compute_tile_ranges(h_lat, tile.tile_lat_hw, tile.overlap_lat_hw), compute_tile_ranges(w_lat, tile.tile_lat_hw, tile.overlap_lat_hw));
        let (mut acc, mut wsum) = (vec![0.0_f64; b * c_out * t_out * h_out * w_out], vec![0.0_f64; t_out * h_out * w_out]);
        for (ti, &(t0, t1)) in t_ranges.iter().enumerate() {
            let (lt, pt0) = (t1 - t0, t0 * tr);
            for (yi, &(y0, y1)) in y_ranges.iter().enumerate() {
                let (lh, wy) = (y1 - y0, tile_weight(&y_ranges, yi, (y1 - y0) * sr, sr));
                for (xi, &(x0, x1)) in x_ranges.iter().enumerate() {
                    ctx.check_cancelled()?;
                    let (lw, wx) = (x1 - x0, tile_weight(&x_ranges, xi, (x1 - x0) * sr, sr));
                    let sub_buf = slice_5d(&src, b, z_c, t_lat, h_lat, w_lat, t0, lt, y0, lh, x0, lw);
                    let (tile_vals, pt) = ctx.scope(|s| {
                        let dec = self.decode_5d(s, &upload_5d_f32(s, &sub_buf, [b, z_c, lt, lh, lw], dtype)?)?;
                        Ok((s.to_host_f32(&dec)?, dec.dim(2)?))
                    })?;
                    let wt = time_tile_weight(&t_ranges, ti, pt, tr, self.config.variant == HunyuanVae3dVariant::CausalVideo);
                    blend_tile_5d(&mut acc, &mut wsum, &tile_vals, b, c_out, t_out, h_out, w_out, pt0, pt, y0 * sr, lh * sr, x0 * sr, lw * sr, &wt, &wy, &wx);
                }
            }
        }
        finalize_tiled_5d(ctx, &acc, &wsum, [b, c_out, t_out, h_out, w_out], dtype, self.config.clamp_output)
    }

    pub fn decode_image_tiled_4d(&self, ctx: &StepCtx, lat: &Tensor, tile_lat: usize, overlap_lat: usize) -> Result<Tensor> {
        let (b, z_c, lh, lw) = (lat.dim(0)?, lat.dim(1)?, lat.dim(2)?, lat.dim(3)?);
        if lh <= tile_lat && lw <= tile_lat { return self.decode_4d(ctx, lat); }
        let out5 = self.decode_tiled(ctx, &contiguous(ctx, lat)?.view([b, z_c, 1, lh, lw])?, HunyuanVae3dTileConfig { tile_lat_t: 1, overlap_lat_t: 0, tile_lat_hw: tile_lat, overlap_lat_hw: overlap_lat })?;
        out5.narrow(2, out5.dim(2)? - 1, 1)?.contiguous(ctx)?.view([b, self.config.out_channels, lh * self.config.ffactor_spatial, lw * self.config.ffactor_spatial])
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use strassen::engine::Engine;
    use strassen::kernels::{QuantLane, SmArch};
    use super::*;

    #[test]
    fn canonical_manifests_match_exact_key_counts() {
        let m_hi3 = HunyuanVae3d::manifest_for(HunyuanVae3dConfig::hunyuan_image_3()).unwrap();
        assert_eq!(m_hi3.weights.len(), HUNYUAN_IMAGE_3_VAE_TENSOR_COUNT);
        assert!(m_hi3.weights.iter().all(|w| w.key.starts_with("vae.")));
        let m_k6 = HunyuanVae3d::manifest_for(HunyuanVae3dConfig::kandinsky_6()).unwrap();
        assert_eq!(m_k6.weights.len(), HUNYUAN_VIDEO_VAE_TENSOR_COUNT);
        assert!(m_k6.weights.iter().any(|w| w.key == "quant_conv.weight") && m_k6.weights.iter().any(|w| w.key == "post_quant_conv.weight"));

        // On-device channel_group_mean_5d & repeat_interleave_channels_5d exact numerical parity
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
        let x = ctx.from_host_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [1, 4, 1, 1, 2]).unwrap();
        assert_eq!(ctx.to_host_f32(&channel_group_mean_5d(&ctx, &x, 2, 2).unwrap()).unwrap(), vec![2.0, 3.0, 6.0, 7.0]);
        let y = ctx.from_host_f32(&[10.0, 20.0, 30.0, 40.0], [1, 2, 1, 1, 2]).unwrap();
        assert_eq!(ctx.to_host_f32(&repeat_interleave_channels_5d(&ctx, &y, 2).unwrap()).unwrap(), vec![10.0, 20.0, 10.0, 20.0, 30.0, 40.0, 30.0, 40.0]);
    }

    #[test]
    fn hunyuan3d_dcae_conv3d_tiny_cpu_2d_3d_and_tiled_forward() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
        let vae = HunyuanVae3d::load(HunyuanVae3dConfig::tiny_dcae_conv3d(), &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 17)).unwrap();
        let img = ctx.from_host_f32(&(0..(3 * 8 * 8)).map(|i| (i as f32 * 0.09).sin() * 0.5).collect::<Vec<_>>(), [1, 3, 1, 8, 8]).unwrap();
        let lat = vae.encode_5d(&ctx, &img, None).unwrap();
        assert_eq!(lat.shape(), &[1, 4, 1, 2, 2]);
        let rec_img = vae.decode_image_5d(&ctx, &lat).unwrap();
        assert_eq!(rec_img.shape(), &[1, 3, 1, 8, 8]);
        assert!(ctx.to_host_f32(&rec_img).unwrap().iter().all(|v| v.is_finite()));

        let vid = ctx.from_host_f32(&(0..(3 * 2 * 16 * 16)).map(|i| (i as f32 * 0.07).cos() * 0.5).collect::<Vec<_>>(), [1, 3, 2, 16, 16]).unwrap();
        let tile = HunyuanVae3dTileConfig { tile_lat_t: 1, overlap_lat_t: 0, tile_lat_hw: 2, overlap_lat_hw: 1 };
        let lat_v = vae.encode_tiled(&ctx, &vid, tile, None).unwrap();
        assert_eq!(lat_v.shape(), &[1, 4, 1, 4, 4]);
        let rec_vid = vae.decode_tiled(&ctx, &lat_v, tile).unwrap();
        assert_eq!(rec_vid.shape(), &[1, 3, 2, 16, 16]);
        assert!(ctx.to_host_f32(&rec_vid).unwrap().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn hunyuan3d_causal_video_tiny_cpu_2d_3d_and_vram_tiling() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
        let vae = HunyuanVae3d::load(HunyuanVae3dConfig::tiny_causal_video(), &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 23)).unwrap();
        let img = ctx.from_host_f32(&(0..(3 * 8 * 8)).map(|i| (i as f32 * 0.05).sin() * 0.4).collect::<Vec<_>>(), [1, 3, 1, 8, 8]).unwrap();
        let z1 = vae.encode_5d(&ctx, &img, None).unwrap();
        assert_eq!(z1.shape(), &[1, 4, 1, 1, 1]);
        let y1 = vae.decode_5d(&ctx, &z1).unwrap();
        assert_eq!(y1.shape(), &[1, 3, 1, 8, 8]);
        assert!(ctx.to_host_f32(&y1).unwrap().iter().all(|v| v.is_finite() && *v >= -1.0 && *v <= 1.0));

        let vid = ctx.from_host_f32(&(0..(3 * 9 * 8 * 8)).map(|i| (i as f32 * 0.03).cos() * 0.4).collect::<Vec<_>>(), [1, 3, 9, 8, 8]).unwrap();
        let tile = HunyuanVae3dTileConfig { tile_lat_t: 2, overlap_lat_t: 1, tile_lat_hw: 1, overlap_lat_hw: 0 };
        let zv = vae.encode_tiled(&ctx, &vid, tile, None).unwrap();
        assert_eq!(zv.shape(), &[1, 4, 3, 1, 1]);
        let yv = vae.decode_tiled(&ctx, &zv, tile).unwrap();
        assert_eq!(yv.shape(), &[1, 3, 9, 8, 8]);
        assert!(ctx.to_host_f32(&yv).unwrap().iter().all(|v| v.is_finite() && *v >= -1.0 && *v <= 1.0));

        const GIB: u64 = 1024 * 1024 * 1024;
        let canon = HunyuanVae3d::load(HunyuanVae3dConfig::kandinsky_6(), &WeightLoader::manifest()).unwrap();
        assert_eq!(canon.select_decode_tiling_for_free_vram(1, 31, 64, 96, None), HunyuanVae3dTileConfig::video_default());
        assert_eq!(canon.select_decode_tiling_for_free_vram(1, 4, 64, 96, Some(16 * GIB)), HunyuanVae3dTileConfig { tile_lat_t: 4, overlap_lat_t: 0, tile_lat_hw: 96, overlap_lat_hw: 0 });
        assert_eq!(canon.select_decode_tiling_for_free_vram(1, 31, 64, 96, Some(40 * GIB)), HunyuanVae3dTileConfig { tile_lat_t: 8, overlap_lat_t: 2, tile_lat_hw: 96, overlap_lat_hw: 0 });
    }
}
