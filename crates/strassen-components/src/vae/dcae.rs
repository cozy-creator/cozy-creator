//! Shared Apache/MIT `DC-AE-V` (`dc-ae-v-1.0-f32t4c32`, 340 tensors) 3D Video Autoencoder
//! (`#![forbid(unsafe_code)]`) lifted from `hy-nomas`. Uses pure on-device channel-averaging and
//! channel-duplicating shortcuts (zero host round-trips inside blocks), stage-scoped
//! [`PinnedModule`]s, temporal chunking, spatial overlap tiling, and repeated-frame I2V seeding.

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn::{self, Conv3d, Conv3dConfig, RMSNorm};
use strassen::tensor::Tensor;
use strassen::manifest::WeightManifest;
use strassen::weights::{PinnedModule, WeightLoader, WeightTensor};

use crate::hires::compute_tile_ranges;
use crate::vae::hunyuan3d::{
    blend_tile_5d, channel_group_mean_5d, finalize_tiled_5d, repeat_interleave_channels_5d,
    scoped_prefix_loader, slice_5d, tile_weight, upload_5d_f32,
};
use crate::{Error, Result};

pub const DCAE_V_F32T4C32_TENSOR_COUNT: usize = 340;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DcaeVConfig {
    pub in_channels: usize,
    pub latent_channels: usize,
    pub width_list: Vec<usize>,
    pub depth_list: Vec<usize>,
    pub stage_factors: Vec<(usize, usize)>,
    pub io_factor: (usize, usize),
    pub temporal_chunk_frames: usize,
    pub key_prefix: String,
}

impl Default for DcaeVConfig { fn default() -> Self { Self::f32t4c32() } }

impl DcaeVConfig {
    /// Canonical `dc-ae-v-1.0-f32t4c32` (`169` encoder + `171` decoder = `340` tensors).
    pub fn f32t4c32() -> Self {
        Self {
            in_channels: 3, latent_channels: 32,
            width_list: vec![128, 256, 512, 512, 1024, 1024, 1024],
            depth_list: vec![0, 5, 10, 4, 4, 4, 4],
            stage_factors: vec![(2, 1), (2, 1), (2, 1), (2, 1), (2, 1), (1, 4)],
            io_factor: (2, 1), temporal_chunk_frames: 40, key_prefix: String::new(),
        }
    }

    /// Canonical `Hy-Nomas` `DC-AE-V` preset (alias of [`Self::f32t4c32`]).
    pub fn hy_nomas() -> Self { Self::f32t4c32() }

    pub fn tiny_test() -> Self {
        Self {
            in_channels: 3, latent_channels: 4, width_list: vec![8, 8, 16], depth_list: vec![0, 1, 1],
            stage_factors: vec![(2, 1), (2, 2)], io_factor: (2, 1), temporal_chunk_frames: 4,
            key_prefix: String::new(),
        }
    }

    pub fn spatial_compression(&self) -> usize {
        self.depth_list.iter().enumerate().fold(self.io_factor.0, |acc, (sid, &d)| {
            if sid + 1 < self.width_list.len() && d > 0 { acc * self.stage_factors[sid].0 } else { acc }
        })
    }

    pub fn temporal_compression(&self) -> usize {
        self.depth_list.iter().enumerate().fold(self.io_factor.1, |acc, (sid, &d)| {
            if sid + 1 < self.width_list.len() && d > 0 { acc * self.stage_factors[sid].1 } else { acc }
        })
    }

    pub fn entry_width(&self) -> usize {
        if self.depth_list[0] > 0 { self.width_list[0] } else { self.width_list[1] }
    }

    pub fn validate(&self) -> Result<()> {
        if self.width_list.len() < 2 || self.width_list.len() != self.depth_list.len()
            || self.stage_factors.len() + 1 != self.width_list.len()
        {
            return Err(Error::Config("DcaeVConfig width_list, depth_list, and stage_factors length mismatch".into()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DcaeVTileConfig {
    pub temporal_tile_latents: usize,
    pub spatial_tile_latents: Option<usize>,
    pub spatial_overlap_latents: usize,
}

impl Default for DcaeVTileConfig {
    fn default() -> Self { Self { temporal_tile_latents: 2, spatial_tile_latents: Some(8), spatial_overlap_latents: 2 } }
}

impl DcaeVTileConfig {
    pub fn for_vram(vram_bytes: u64) -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        if vram_bytes >= 64 * GIB { Self { temporal_tile_latents: 10, spatial_tile_latents: None, spatial_overlap_latents: 0 } }
        else if vram_bytes >= 32 * GIB { Self { temporal_tile_latents: 4, spatial_tile_latents: None, spatial_overlap_latents: 0 } }
        else if vram_bytes >= 20 * GIB { Self { temporal_tile_latents: 2, spatial_tile_latents: Some(16), spatial_overlap_latents: 2 } }
        else { Self::default() }
    }
}

/// Channel-wise 3D RMSNorm with affine `weight` and `bias` (`RMSNorm3d`).
#[derive(Debug, Clone)]
pub struct RmsNorm3d { pub channels: usize, pub eps: f32, pub norm: RMSNorm, pub bias: WeightTensor }

impl RmsNorm3d {
    pub fn load(loader: &WeightLoader, name: &str, channels: usize) -> Result<Self> {
        Ok(Self { channels, eps: 1e-5, norm: loader.rms_norm(name, channels, 1e-5)?, bias: loader.pp(name).tensor("bias", [channels])? })
    }
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let x_last = x.permute(&[0, 2, 3, 4, 1])?.contiguous(ctx)?.view([b * t * h * w, c])?;
        let out_4d = self.norm.forward(ctx, &x_last)?.view([b, t, h * w, c])?.permute(&[0, 3, 1, 2])?.contiguous(ctx)?;
        let bias_t = self.bias.as_tensor();
        let bias = if bias_t.dtype() == out_4d.dtype() { bias_t.view([1, c])? } else { nn::to_dtype(ctx, bias_t, out_4d.dtype())?.view([1, c])? };
        for bi in 0..b {
            let mut xb = out_4d.narrow(0, bi, 1)?;
            nn::broadcast_channel_add_in_place(ctx, &mut xb, &bias)?;
        }
        out_4d.view([b, c, t, h, w])
    }
}

/// 3D pixel unshuffle (`[B, C, T, H, W] -> [B, C*tf*s*s, T/tf, H/s, W/s]`, channel order `(c, tf, s_h, s_w)`).
pub fn pixel_unshuffle_3d(ctx: &StepCtx, x: &Tensor, s: usize, tf: usize) -> Result<Tensor> {
    let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    if !t.is_multiple_of(tf) || !h.is_multiple_of(s) || !w.is_multiple_of(s) {
        return Err(Error::Config(format!("pixel_unshuffle_3d ({t},{h},{w}) not divisible by (t={tf},s={s})")));
    }
    let (nt, nh, nw, c_t) = (t / tf, h / s, w / s, c * tf);
    let cur = if tf > 1 {
        x.contiguous(ctx)?.view([b, c, nt, tf, h * w])?.permute(&[0, 1, 3, 2, 4])?.contiguous(ctx)?.view([b, c_t, nt, h, w])?
    } else { x.contiguous(ctx)? };
    if s > 1 {
        cur.permute(&[0, 1, 3, 4, 2])?.contiguous(ctx)?.view([b * c_t, nh, s, nw, s, nt])?
            .permute(&[0, 2, 4, 5, 1, 3])?.contiguous(ctx)?.view([b, c_t * s * s, nt, nh, nw])
    } else { Ok(cur) }
}

/// 3D pixel shuffle (`[B, C, T, H, W] -> [B, C/(tf*s*s), T*tf, H*s, W*s]`, inverse of [`pixel_unshuffle_3d`]).
pub fn pixel_shuffle_3d(ctx: &StepCtx, x: &Tensor, s: usize, tf: usize) -> Result<Tensor> {
    let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    if !c.is_multiple_of(tf * s * s) { return Err(Error::Config(format!("pixel_shuffle_3d channels {c} not divisible by {}", tf * s * s))); }
    let (out_c, c_t) = (c / (tf * s * s), (c / (tf * s * s)) * tf);
    let cur = if s > 1 {
        x.contiguous(ctx)?.view([b * c_t, s, s, t, h, w])?.permute(&[0, 3, 4, 1, 5, 2])?.contiguous(ctx)?.view([b, out_c, tf, t, (h * s) * (w * s)])?
    } else { x.contiguous(ctx)?.view([b, out_c, tf, t, h * w])? };
    if tf > 1 { cur.permute(&[0, 1, 3, 2, 4])?.contiguous(ctx)?.view([b, out_c, t * tf, h * s, w * s]) } else { cur.view([b, out_c, t, h * s, w * s]) }
}

#[derive(Debug, Clone)]
struct ResBlock3d { conv1: Conv3d, conv2: Conv3d, norm2: RmsNorm3d }
impl ResBlock3d {
    fn load(w: &WeightLoader, c: usize) -> Result<Self> {
        let m = w.pp("main");
        Ok(Self {
            conv1: m.conv3d("conv1.conv", Conv3dConfig::symmetric(c, c, (3, 3, 3), (1, 1, 1)).with_bias(true))?,
            conv2: m.conv3d("conv2.conv", Conv3dConfig::symmetric(c, c, (3, 3, 3), (1, 1, 1)).with_bias(false))?,
            norm2: RmsNorm3d::load(&m.pp("conv2"), "norm", c)?,
        })
    }
    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        ctx.scoped_out(x.dim_vec(), x.dtype(), |s, out| {
            let mut h = self.norm2.forward(s, &self.conv2.forward(s, &nn::silu(s, &self.conv1.forward(s, x)?)?)?)?;
            nn::add_in_place(s, &mut h, x)?;
            nn::copy_into(s, &h, out)
        })
    }
}

#[derive(Debug, Clone)]
struct Sample3d { out_c: usize, sf: usize, tf: usize, has_shortcut: bool, is_up: bool, conv: Conv3d }
impl Sample3d {
    fn load(w: &WeightLoader, in_c: usize, out_c: usize, sf: usize, tf: usize, has_shortcut: bool, is_up: bool) -> Result<Self> {
        let ratio = sf * sf * tf;
        let conv_out = if is_up { out_c * ratio } else { out_c / ratio };
        let conv = w.conv3d(if has_shortcut { "main.conv.conv" } else { "conv.conv" }, Conv3dConfig::symmetric(in_c, conv_out, (3, 3, 3), (1, 1, 1)).with_bias(true))?;
        Ok(Self { out_c, sf, tf, has_shortcut, is_up, conv })
    }
    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, c_in, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let out_shape = if self.is_up { [b, self.out_c, t * self.tf, h * self.sf, w * self.sf] } else { [b, self.out_c, t / self.tf, h / self.sf, w / self.sf] };
        ctx.scoped_out(out_shape, x.dtype(), |s, out| {
            let mut y = if self.is_up { pixel_shuffle_3d(s, &self.conv.forward(s, x)?, self.sf, self.tf)? } else { pixel_unshuffle_3d(s, &self.conv.forward(s, x)?, self.sf, self.tf)? };
            if self.has_shortcut {
                let sc = if self.is_up {
                    let dup = repeat_interleave_channels_5d(s, x, (self.out_c * self.sf * self.sf * self.tf) / c_in)?;
                    pixel_shuffle_3d(s, &dup, self.sf, self.tf)?
                } else {
                    let u = pixel_unshuffle_3d(s, x, self.sf, self.tf)?;
                    channel_group_mean_5d(s, &u, self.out_c, u.dim(1)? / self.out_c)?
                };
                nn::add_in_place(s, &mut y, &sc)?;
            }
            nn::copy_into(s, &y, out)
        })
    }
}

#[derive(Debug, Clone)]
struct EncoderInner { project_in: Sample3d, stages: Vec<(Vec<ResBlock3d>, Option<Sample3d>)>, project_out: Conv3d }
#[derive(Debug, Clone)]
struct DecoderInner { project_in: Conv3d, stages: Vec<(Option<Sample3d>, Vec<ResBlock3d>)>, project_out_norm: RmsNorm3d, project_out_up: Sample3d }

fn persist_in_scope(ctx: &StepCtx, f: impl FnOnce(&StepCtx) -> Result<Tensor>) -> Result<Tensor> {
    ctx.scope(|s| {
        let tmp = f(s)?;
        let mut p = s.alloc_persistent(tmp.shape(), tmp.dtype())?;
        nn::copy_into(s, &tmp, &mut p)?;
        Ok(p)
    })
}

#[derive(Debug, Clone)]
pub struct DcaeVEncoder { pub config: DcaeVConfig, module: PinnedModule<EncoderInner> }

impl DcaeVEncoder {
    pub fn load(config: &DcaeVConfig, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let module = loader.stage_group("dcae_v_encoder", |g| {
            let n = config.width_list.len();
            let project_in = Sample3d::load(&g.pp("project_in"), config.in_channels, config.entry_width(), config.io_factor.0, config.io_factor.1, false, false)?;
            let mut stages = Vec::with_capacity(n);
            for sid in 0..n {
                let (w, d, sp) = (config.width_list[sid], config.depth_list[sid], g.pp(format!("stages.{sid}.op_list")));
                let blocks: Vec<ResBlock3d> = (0..d).map(|op| ResBlock3d::load(&sp.pp(op.to_string()), w)).collect::<Result<_>>()?;
                let ds = (sid + 1 < n && d > 0).then(|| {
                    let (sf, tf) = config.stage_factors[sid];
                    Sample3d::load(&sp.pp(d.to_string()), w, config.width_list[sid + 1], sf, tf, true, false)
                }).transpose()?;
                stages.push((blocks, ds));
            }
            let project_out = g.conv3d("project_out.conv", Conv3dConfig::symmetric(*config.width_list.last().unwrap(), config.latent_channels, (3, 3, 3), (1, 1, 1)).with_bias(true))?;
            Ok(EncoderInner { project_in, stages, project_out })
        })?;
        Ok(Self { config: config.clone(), module })
    }

    pub fn encode(&self, ctx: &StepCtx, video: &Tensor) -> Result<Tensor> {
        let caller_dtype = video.dtype();
        self.module.with_pinned(ctx, |m| {
            let wdt = m.project_in.conv.weight.as_tensor().dtype();
            let mut h = persist_in_scope(ctx, |s| {
                let x = if caller_dtype == wdt { video.clone() } else { nn::to_dtype(s, video, wdt)? };
                m.project_in.forward(s, &x)
            })?;
            for (blocks, ds) in &m.stages {
                for blk in blocks { h = persist_in_scope(ctx, |s| blk.forward(s, &h))?; }
                if let Some(d) = ds { h = persist_in_scope(ctx, |s| d.forward(s, &h))?; }
            }
            persist_in_scope(ctx, |s| {
                let out = m.project_out.forward(s, &h)?;
                if out.dtype() == caller_dtype { Ok(out) } else { nn::to_dtype(s, &out, caller_dtype) }
            })
        })
    }

    pub fn encode_tiled(&self, ctx: &StepCtx, video: &Tensor, tile: DcaeVTileConfig) -> Result<Tensor> {
        let (t_comp, t_frames) = (self.config.temporal_compression(), video.dim(2)?);
        if !t_frames.is_multiple_of(t_comp) { return Err(Error::Config(format!("DcaeVEncoder frames {t_frames} not divisible by {t_comp}"))); }
        let chunk = tile.temporal_tile_latents.max(1) * t_comp;
        if t_frames <= chunk { return self.encode(ctx, video); }
        let (mut chunks, mut t0) = (Vec::new(), 0);
        while t0 < t_frames {
            let len = chunk.min(t_frames - t0);
            chunks.push(ctx.scope(|s| self.encode(s, &video.narrow(2, t0, len)?.contiguous(s)?))?);
            t0 += len;
        }
        let refs: Vec<&Tensor> = chunks.iter().collect();
        persist_in_scope(ctx, |s| nn::cat(s, &refs, 2))
    }

    pub fn encode_repeated_reference_image(&self, ctx: &StepCtx, frame: &Tensor, num_frames: usize, tile: DcaeVTileConfig) -> Result<Tensor> {
        let t_comp = self.config.temporal_compression();
        if frame.ndim() != 5 || frame.dim(2)? != 1 || !num_frames.is_multiple_of(t_comp) {
            return Err(Error::Config(format!("encode_repeated_reference_image expects [B,3,1,H,W] and num_frames % {t_comp} == 0")));
        }
        let (chunk, mut chunks, mut rem) = (tile.temporal_tile_latents.max(1) * t_comp, Vec::new(), num_frames);
        while rem > 0 {
            let len = chunk.min(rem);
            chunks.push(ctx.scope(|s| self.encode(s, &nn::cat(s, &vec![frame; len], 2)?))?);
            rem -= len;
        }
        if chunks.len() == 1 { return Ok(chunks.pop().unwrap()); }
        let refs: Vec<&Tensor> = chunks.iter().collect();
        persist_in_scope(ctx, |s| nn::cat(s, &refs, 2))
    }
}

#[derive(Debug, Clone)]
pub struct DcaeVDecoder { pub config: DcaeVConfig, module: PinnedModule<DecoderInner> }

impl DcaeVDecoder {
    pub fn load(config: &DcaeVConfig, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let module = loader.stage_group("dcae_v_decoder", |g| {
            let n = config.width_list.len();
            let project_in = g.conv3d("project_in.conv", Conv3dConfig::symmetric(config.latent_channels, *config.width_list.last().unwrap(), (3, 3, 3), (1, 1, 1)).with_bias(true))?;
            let mut stages = Vec::with_capacity(n);
            for sid in 0..n {
                let (w, d, sp) = (config.width_list[sid], config.depth_list[sid], g.pp(format!("stages.{sid}.op_list")));
                let (up, off) = if sid + 1 < n && d > 0 {
                    let (sf, tf) = config.stage_factors[sid];
                    (Some(Sample3d::load(&sp.pp("0"), config.width_list[sid + 1], w, sf, tf, true, true)?), 1)
                } else { (None, 0) };
                let blocks: Vec<ResBlock3d> = (0..d).map(|k| ResBlock3d::load(&sp.pp((off + k).to_string()), w)).collect::<Result<_>>()?;
                stages.push((up, blocks));
            }
            let (ew, pout) = (config.entry_width(), g.pp("project_out.op_list"));
            Ok(DecoderInner {
                project_in, stages,
                project_out_norm: RmsNorm3d::load(&pout, "0", ew)?,
                project_out_up: Sample3d::load(&pout.pp("2"), ew, config.in_channels, config.io_factor.0, config.io_factor.1, false, true)?,
            })
        })?;
        Ok(Self { config: config.clone(), module })
    }

    pub fn decode_chunk(&self, ctx: &StepCtx, latents: &Tensor) -> Result<Tensor> {
        let caller_dtype = latents.dtype();
        self.module.with_pinned(ctx, |m| {
            let wdt = m.project_in.weight.as_tensor().dtype();
            let mut h = persist_in_scope(ctx, |s| {
                let z = if caller_dtype == wdt { latents.clone() } else { nn::to_dtype(s, latents, wdt)? };
                m.project_in.forward(s, &z)
            })?;
            for (up, blocks) in m.stages.iter().rev() {
                if let Some(u) = up { h = persist_in_scope(ctx, |s| u.forward(s, &h))?; }
                for blk in blocks { h = persist_in_scope(ctx, |s| blk.forward(s, &h))?; }
            }
            persist_in_scope(ctx, |s| {
                let out = m.project_out_up.forward(s, &nn::silu(s, &m.project_out_norm.forward(s, &h)?)?)?;
                if out.dtype() == caller_dtype { Ok(out) } else { nn::to_dtype(s, &out, caller_dtype) }
            })
        })
    }

    pub fn decode(&self, ctx: &StepCtx, latents: &Tensor, tile: DcaeVTileConfig) -> Result<Tensor> {
        let (b, z_c, t_lat, h_lat, w_lat) = (latents.dim(0)?, latents.dim(1)?, latents.dim(2)?, latents.dim(3)?, latents.dim(4)?);
        let (chunk_t, sp_tile) = (tile.temporal_tile_latents.max(1), tile.spatial_tile_latents.unwrap_or(h_lat.max(w_lat)).max(1));
        if t_lat <= chunk_t && h_lat <= sp_tile && w_lat <= sp_tile { return self.decode_chunk(ctx, latents); }
        let (sf, tf, c_out, dtype) = (self.config.spatial_compression(), self.config.temporal_compression(), self.config.in_channels, latents.dtype());
        let (out_t, out_h, out_w, src) = (t_lat * tf, h_lat * sf, w_lat * sf, ctx.to_host_f32(latents)?);
        let ov = tile.spatial_overlap_latents.min(sp_tile.saturating_sub(1));
        let (t_ranges, y_ranges, x_ranges) = (compute_tile_ranges(t_lat, chunk_t, 0), compute_tile_ranges(h_lat, sp_tile, ov), compute_tile_ranges(w_lat, sp_tile, ov));
        let (mut acc, mut wsum) = (vec![0.0_f64; b * c_out * out_t * out_h * out_w], vec![0.0_f64; out_t * out_h * out_w]);
        for &(t0, t1) in &t_ranges {
            let (lt, wt) = (t1 - t0, vec![1.0_f32; (t1 - t0) * tf]);
            for (yi, &(y0, y1)) in y_ranges.iter().enumerate() {
                let (lh, wy) = (y1 - y0, tile_weight(&y_ranges, yi, (y1 - y0) * sf, sf));
                for (xi, &(x0, x1)) in x_ranges.iter().enumerate() {
                    ctx.check_cancelled()?;
                    let (lw, wx) = (x1 - x0, tile_weight(&x_ranges, xi, (x1 - x0) * sf, sf));
                    let sub_buf = slice_5d(&src, b, z_c, t_lat, h_lat, w_lat, t0, lt, y0, lh, x0, lw);
                    let vals = ctx.scope(|s| s.to_host_f32(&self.decode_chunk(s, &upload_5d_f32(s, &sub_buf, [b, z_c, lt, lh, lw], dtype)?)?))?;
                    blend_tile_5d(&mut acc, &mut wsum, &vals, b, c_out, out_t, out_h, out_w, t0 * tf, lt * tf, y0 * sf, lh * sf, x0 * sf, lw * sf, &wt, &wy, &wx);
                }
            }
        }
        finalize_tiled_5d(ctx, &acc, &wsum, [b, c_out, out_t, out_h, out_w], dtype, false)
    }
}

/// Combined `DC-AE-V` autoencoder (`encoder.*` + `decoder.*`, `340` tensors canonical).
#[derive(Debug, Clone)]
pub struct DcaeV { pub config: DcaeVConfig, pub encoder: Option<DcaeVEncoder>, pub decoder: Option<DcaeVDecoder>, manifest: WeightManifest }

impl DcaeV {
    pub fn load_full(config: &DcaeVConfig, loader: &WeightLoader) -> Result<Self> {
        let r = scoped_prefix_loader(loader, &config.key_prefix);
        Ok(Self { encoder: Some(DcaeVEncoder::load(config, &r.pp("encoder"))?), decoder: Some(DcaeVDecoder::load(config, &r.pp("decoder"))?), config: config.clone(), manifest: loader.finish_manifest() })
    }
    pub fn load_encoder_only(config: &DcaeVConfig, loader: &WeightLoader) -> Result<Self> {
        let r = scoped_prefix_loader(loader, &config.key_prefix);
        Ok(Self { encoder: Some(DcaeVEncoder::load(config, &r.pp("encoder"))?), decoder: None, config: config.clone(), manifest: loader.finish_manifest() })
    }
    pub fn load_decoder_only(config: &DcaeVConfig, loader: &WeightLoader) -> Result<Self> {
        let r = scoped_prefix_loader(loader, &config.key_prefix);
        Ok(Self { encoder: None, decoder: Some(DcaeVDecoder::load(config, &r.pp("decoder"))?), config: config.clone(), manifest: loader.finish_manifest() })
    }
    pub fn manifest_for(config: &DcaeVConfig) -> Result<WeightManifest> { Ok(Self::load_full(config, &WeightLoader::manifest())?.manifest) }
    pub fn manifest(&self) -> &WeightManifest { &self.manifest }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use strassen::engine::Engine;
    use strassen::kernels::{QuantLane, SmArch};
    use super::*;

    #[test]
    fn dcae_v_canonical_manifest_and_vram_tiers() {
        let m = DcaeV::manifest_for(&DcaeVConfig::hy_nomas()).unwrap();
        assert_eq!(m.weights.len(), DCAE_V_F32T4C32_TENSOR_COUNT);
        assert!(m.weights.iter().any(|w| w.key == "encoder.project_in.conv.conv.weight"));
        assert!(m.weights.iter().any(|w| w.key == "decoder.project_out.op_list.2.conv.conv.weight"));
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(DcaeVTileConfig::for_vram(0), DcaeVTileConfig::default());
        assert_eq!(DcaeVTileConfig::for_vram(24 * GIB).spatial_tile_latents, Some(16));
        assert_eq!(DcaeVTileConfig::for_vram(32 * GIB).temporal_tile_latents, 4);
        assert_eq!(DcaeVTileConfig::for_vram(80 * GIB).temporal_tile_latents, 10);
    }

    #[test]
    fn dcae_v_tiny_cpu_encode_decode_tiled_and_reference_seeding() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
        let vae = DcaeV::load_full(&DcaeVConfig::tiny_test(), &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 31)).unwrap();
        let (enc, dec) = (vae.encoder.as_ref().unwrap(), vae.decoder.as_ref().unwrap());
        let sample = ctx.from_host_f32(&(0..(2 * 2 * 4 * 4)).map(|i| i as f32 * 0.25).collect::<Vec<_>>(), [1, 2, 2, 4, 4]).unwrap();
        assert_eq!(ctx.to_host_f32(&sample).unwrap(), ctx.to_host_f32(&pixel_shuffle_3d(&ctx, &pixel_unshuffle_3d(&ctx, &sample, 2, 2).unwrap(), 2, 2).unwrap()).unwrap());

        let vid = ctx.from_host_f32(&(0..(3 * 4 * 8 * 8)).map(|i| (i as f32 * 0.05).sin() * 0.5).collect::<Vec<_>>(), [1, 3, 4, 8, 8]).unwrap();
        let tile = DcaeVTileConfig { temporal_tile_latents: 1, spatial_tile_latents: Some(1), spatial_overlap_latents: 0 };
        let z = enc.encode_tiled(&ctx, &vid, tile).unwrap();
        assert_eq!(z.shape(), &[1, 4, 2, 2, 2]);
        let rec = dec.decode(&ctx, &z, tile).unwrap();
        assert_eq!(rec.shape(), &[1, 3, 4, 8, 8]);
        assert!(ctx.to_host_f32(&rec).unwrap().iter().all(|v| v.is_finite()));

        let frame = ctx.from_host_f32(&(0..(3 * 8 * 8)).map(|i| (i as f32 * 0.07).cos() * 0.5).collect::<Vec<_>>(), [1, 3, 1, 8, 8]).unwrap();
        let z_ref = enc.encode_repeated_reference_image(&ctx, &frame, 4, tile).unwrap();
        assert_eq!(z_ref.shape(), &[1, 4, 2, 2, 2]);
        assert!(ctx.to_host_f32(&z_ref).unwrap().iter().all(|v| v.is_finite()));
    }
}
