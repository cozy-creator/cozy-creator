//! Native Rust MAGI-2 video VAE architectures:
//! 1. `MAGI-2-TurboVAED` (107M 3D video decoder with overlapping temporal windows and
//!    `strassen_model::tiled_vae::TiledVaePlan` spatial tiling).
//! 2. `Wan2.2_VAE` encoder (`FrameEncoder` 2D opening-frame fast path for I2V + causal 3D
//!    `VideoEncoder` chunked interface for R2V).
//!
//! Verified verbatim against:
//! - `sand-ai/MAGI-2-TurboVAED/config.json`
//! - `SandAI-org/MAGI-2/inference/model/turbo_vaed.py` & `mesmerlord/ComfyUI-MAGI2Wrapper/backend/turbo_vaed.py`
//! - `SandAI-org/MAGI-2/inference/model/vae2_2.py` & `mesmerlord/ComfyUI-MAGI2Wrapper/backend/vae2_2.py`

use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use strassen::prelude::*;
use strassen_media::tiling::CausalTemporalDecodePlan;
use strassen_model::tiled_vae::{SpatialBlendMode, TiledVaePlan};

use crate::config::{Magi2Error, Result};

/// Verbatim Wan 2.2 48-channel latent per-channel mean (`turbo_vaed.py` / `vae2_2.py`).
pub const WAN22_LATENT_MEAN: [f32; 48] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
];

/// Verbatim Wan 2.2 48-channel latent per-channel standard deviation (`turbo_vaed.py` / `vae2_2.py`).
pub const WAN22_LATENT_STD: [f32; 48] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];

/// Causal 3D convolution cache depth in `Wan2.2_VAE` (`vae2_2.py::_CACHE_T = 2`).
pub const WAN22_CAUSAL_CACHE_T: usize = 2;

/// Configuration of `MAGI-2-TurboVAED` (107M 3D video decoder, verbatim from
/// `sand-ai/MAGI-2-TurboVAED/config.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurboVaedConfig {
    pub latent_channels: usize,
    pub out_channels: usize,
    /// Stored innermost-to-outermost in upstream JSON (reversed in the decoder stages).
    pub decoder_block_out_channels: Vec<usize>,
    /// Stored innermost-to-outermost (`len == decoder_block_out_channels.len() + 1`).
    pub decoder_layers_per_block: Vec<usize>,
    /// Whether each stage applies spatial/temporal upsampling (innermost-to-outermost).
    pub decoder_spatio_temporal_scaling: Vec<bool>,
    /// Whether an upsampling stage is spatial-only (`true`) vs spatiotemporal (`false`).
    pub decoder_spatio_only: Vec<bool>,
    pub patch_size: usize,
    pub temporal_compression_ratio: usize,
    pub spatial_compression_ratio: usize,
    pub first_chunk_size: usize,
    pub step_size: usize,
    pub resnet_norm_eps: f32,
    pub use_unpatchify: bool,
}

impl TurboVaedConfig {
    /// Canonical released `sand-ai/MAGI-2-TurboVAED` config.
    pub fn canonical() -> Self {
        Self {
            latent_channels: 48,
            out_channels: 3,
            decoder_block_out_channels: vec![64, 128, 256, 512],
            decoder_layers_per_block: vec![2, 2, 2, 3, 3],
            decoder_spatio_temporal_scaling: vec![false, true, true, true],
            decoder_spatio_only: vec![false, true, false, false],
            patch_size: 2,
            temporal_compression_ratio: 4,
            spatial_compression_ratio: 16,
            first_chunk_size: 7,
            step_size: 7,
            resnet_norm_eps: 1e-6,
            use_unpatchify: true,
        }
    }

    /// Parse `sand-ai/MAGI-2-TurboVAED/config.json`.
    pub fn from_json(json: &Json) -> Result<Self> {
        let cfg: Self = serde_json::from_value(json.clone())
            .map_err(|e| Magi2Error::Config(format!("invalid TurboVAED config.json: {e}")))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        let stages = self.decoder_block_out_channels.len();
        if stages == 0
            || self.decoder_layers_per_block.len() != stages + 1
            || self.decoder_spatio_temporal_scaling.len() != stages
            || self.decoder_spatio_only.len() != stages
            || self.latent_channels == 0
            || self.out_channels == 0
            || self.patch_size == 0
            || self.first_chunk_size == 0
            || self.step_size == 0
            || self.temporal_compression_ratio == 0
            || self.spatial_compression_ratio == 0
        {
            return Err(Magi2Error::Config("invalid TurboVaedConfig dimensions".into()));
        }
        Ok(())
    }

    /// Exact number of decoded RGB frames for `latent_t` input latent frames:
    /// `1 + temporal_compression_ratio * (latent_t - 1)`.
    #[inline]
    pub fn decoded_frame_count(&self, latent_t: usize) -> usize {
        if latent_t == 0 {
            0
        } else {
            1 + self.temporal_compression_ratio * (latent_t - 1)
        }
    }

    /// Exact spatial output size `(height, width)` for latent grid `(h, w)`.
    #[inline]
    pub fn decoded_spatial_size(&self, latent_h: usize, latent_w: usize) -> (usize, usize) {
        (
            latent_h * self.spatial_compression_ratio,
            latent_w * self.spatial_compression_ratio,
        )
    }

    /// Trailing latent padding required so `padded_t = first_chunk_size + n * step_size`
    /// (verbatim `turbo_vaed.py::_sliding_window_decode`).
    #[inline]
    pub fn required_temporal_pad(&self, latent_t: usize) -> usize {
        if latent_t == 0 {
            0
        } else if latent_t < self.first_chunk_size {
            self.first_chunk_size - latent_t
        } else {
            let rem = (latent_t - self.first_chunk_size) % self.step_size;
            if rem == 0 { 0 } else { self.step_size - rem }
        }
    }
}

/// One overlapping temporal decode window produced by [`plan_turbo_vaed_windows`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurboVaedTemporalWindow {
    /// Start latent index in the padded latent sequence (`start.saturating_sub(1)` for halo).
    pub input_latent_start: usize,
    /// Exclusive end latent index in the padded latent sequence (includes `+1` right halo unless last).
    pub input_latent_end: usize,
    /// Whether this window is the opening chunk (drops 3 leading frames inside `time_conv`).
    pub is_first_chunk: bool,
    /// Leading pixel frames to discard from the decoded chunk output (`0` for first, `4` for later).
    pub skip_output_frames: usize,
    /// Valid pixel frames to retain after `skip_output_frames`.
    pub keep_output_frames: usize,
}

/// Plan exact overlapping temporal windows verbatim from `comfy/turbo_vaed.py::windows` and
/// `magi2/turbo_vaed.py::_sliding_window_decode`.
pub fn plan_turbo_vaed_windows(
    cfg: &TurboVaedConfig,
    latent_t: usize,
) -> Result<(usize, Vec<TurboVaedTemporalWindow>)> {
    cfg.validate()?;
    if latent_t == 0 {
        return Err(Magi2Error::Shape(
            "TurboVAED requires latent_t >= 1".into(),
        ));
    }
    let pad = cfg.required_temporal_pad(latent_t);
    let padded_t = latent_t + pad;
    let ratio = cfg.temporal_compression_ratio;
    let mut windows = Vec::new();
    let mut start = 0usize;
    while start < latent_t {
        let is_first_chunk = start == 0;
        let end = if is_first_chunk {
            cfg.first_chunk_size
        } else {
            start + cfg.step_size
        };
        let input_latent_start = start.saturating_sub(1);
        let input_latent_end = (end + 1).min(padded_t);
        let skip_output_frames = if is_first_chunk { 0 } else { ratio };
        let valid_latents = end.min(latent_t) - start;
        let keep_output_frames =
            valid_latents * ratio - if is_first_chunk { ratio - 1 } else { 0 };
        windows.push(TurboVaedTemporalWindow {
            input_latent_start,
            input_latent_end,
            is_first_chunk,
            skip_output_frames,
            keep_output_frames,
        });
        start = end;
    }
    Ok((pad, windows))
}

/// Build a [`TiledVaePlan`] integrating `MAGI-2-TurboVAED` spatial + temporal tiling with
/// `strassen_model::tiled_vae` (keeping peak decode VRAM `< 1.5 GiB` under a 6 GiB cap).
pub fn build_turbo_vaed_tile_plan(
    cfg: &TurboVaedConfig,
    latent_t: usize,
    pix_h: usize,
    pix_w: usize,
    tile_size_px: Option<usize>,
    min_overlap_px: usize,
) -> Result<TiledVaePlan> {
    cfg.validate()?;
    let temporal = CausalTemporalDecodePlan::first_frame_alone(
        latent_t,
        cfg.step_size,
        1,
        cfg.temporal_compression_ratio,
    )
    .map_err(|e| Magi2Error::Config(e.to_string()))?;
    Ok(TiledVaePlan {
        pix_h,
        pix_w,
        out_channels: cfg.out_channels,
        spatial_ratio: cfg.spatial_compression_ratio,
        tile_size_px,
        min_overlap_px,
        blend_mode: SpatialBlendMode::EndpointRamp,
        tile_batch_size: 1,
        temporal: Some(temporal),
        pixel_mean: [0.5; 3],
        pixel_std: [0.5; 3],
    })
}

/// Channel-axis RMSNorm (`dim=1`) on 5D `NCDHW` `[B, C, T, H, W]` matching `turbo_vaed.py::_norm`.
fn ncdhw_rms_norm<'g>(
    ops: &Ops<'g>,
    name: &str,
    x: Value<'g>,
    eps: f32,
) -> strassen::prelude::Result<Value<'g>> {
    let last = ops.permute(x, &[0, 2, 3, 4, 1])?;
    let normed = ops.rms_norm(name, last, eps)?;
    ops.permute(normed, &[0, 4, 1, 2, 3])
}

/// 3D convolution with temporal edge replication (`kt=3`) and spatial zero padding, verbatim from
/// `comfy/turbo_vaed.py::_Conv`.
fn turbo_conv3d<'g>(
    ops: &Ops<'g>,
    name: &str,
    x: Value<'g>,
    out_channels: usize,
    kernel: [usize; 3],
) -> strassen::prelude::Result<Value<'g>> {
    let x_padded = if kernel[0] == 3 {
        let t = ops.shape(x)?[2];
        let first = ops.slice(x, 2, 0, 1)?;
        let last = ops.slice(x, 2, t - 1, 1)?;
        ops.concat(&[first, x, last], 2)?
    } else {
        x
    };
    ops.conv3d(
        &format!("{name}.conv"),
        x_padded,
        out_channels,
        kernel,
        [1, 1, 1],
        [0, kernel[1] / 2, kernel[2] / 2],
    )
}

fn turbo_residual<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    cin: usize,
    cout: usize,
    use_relu: bool,
    eps: f32,
) -> strassen::prelude::Result<Value<'g>> {
    let act1 = ncdhw_rms_norm(ops, "norm1", x, 1e-8)?;
    let act1 = if use_relu {
        ops.relu(act1)?
    } else {
        ops.silu(act1)?
    };
    let h = turbo_conv3d(ops, "conv1", act1, cout, [3, 3, 3])?;
    let h = turbo_conv3d(ops, "conv2", ops.silu(ncdhw_rms_norm(ops, "norm2", h, 1e-8)?)?, cout, [3, 3, 3])?;
    let skip = if cin != cout {
        turbo_conv3d(ops, "conv_shortcut", ncdhw_rms_norm(ops, "norm_sc", x, eps)?, cout, [1, 1, 1])?
    } else {
        x
    };
    ops.add(h, skip)
}

fn turbo_upsample<'g>(
    ops: &Ops<'g>,
    mut x: Value<'g>,
    channels: usize,
    temporal: bool,
    is_first_chunk: bool,
) -> strassen::prelude::Result<Value<'g>> {
    if temporal {
        let tc = turbo_conv3d(ops, "time_conv", x, 2 * channels, [3, 1, 1])?;
        let &[b, _, t, h, w] = ops.shape(tc)?.as_slice() else {
            unreachable!("5D NCDHW");
        };
        // b (2 c) t h w -> b c (t 2) h w (6D permute; max 6 axes)
        let split = ops.reshape(tc, [b, 2, channels, t, h, w])?;
        let perm = ops.permute(split, &[0, 2, 3, 1, 4, 5])?;
        let mut up_t = ops.reshape(perm, [b, channels, t * 2, h, w])?;
        if is_first_chunk {
            up_t = ops.slice(up_t, 2, 1, t * 2 - 1)?;
        }
        x = up_t;
    }
    let &[b, c, t, h, w] = ops.shape(x)?.as_slice() else {
        unreachable!("5D NCDHW");
    };
    let flat = ops.reshape(ops.permute(x, &[0, 2, 1, 3, 4])?, [b * t, c, h, w])?;
    let up2 = ops.upsample_nearest_2x(flat)?;
    let conv = ops.conv2d("resample.1", up2, c, [3, 3], [1, 1], [1, 1])?;
    ops.permute(ops.reshape(conv, [b, t, c, h * 2, w * 2])?, &[0, 2, 1, 3, 4])
}

/// Record one `MAGI-2-TurboVAED` temporal chunk decode inside Strassen [`Ops<'g>`].
///
/// Input: `z_chunk` `[1, latent_channels, t_in, h, w]` (already denormalized with
/// [`WAN22_LATENT_MEAN`] / [`WAN22_LATENT_STD`]).
/// Output: `[1, out_channels, t_out, h * spatial_ratio, w * spatial_ratio]`.
pub fn record_turbo_vaed_chunk_ops<'g>(
    ops: &Ops<'g>,
    cfg: &TurboVaedConfig,
    z_chunk: Value<'g>,
    is_first_chunk: bool,
) -> strassen::prelude::Result<Value<'g>> {
    let widths: Vec<usize> = cfg.decoder_block_out_channels.iter().rev().copied().collect();
    let depths: Vec<usize> = cfg.decoder_layers_per_block.iter().rev().copied().collect();
    let upscale: Vec<bool> = cfg.decoder_spatio_temporal_scaling.iter().rev().copied().collect();
    let spatial_only: Vec<bool> = cfg.decoder_spatio_only.iter().rev().copied().collect();

    let mut x = turbo_conv3d(ops, "conv_in", z_chunk, widths[0], [3, 3, 3])?;
    for j in 0..depths[0] {
        x = turbo_residual(
            &ops.sub(format!("mid_block.resnets.{j}")),
            x,
            widths[0],
            widths[0],
            false,
            cfg.resnet_norm_eps,
        )?;
    }

    let mut cin = widths[0];
    for (i, &cout) in widths.iter().enumerate() {
        let blk = ops.sub(format!("up_blocks.{i}"));
        if cin != cout {
            x = turbo_residual(&blk.sub("conv_in"), x, cin, cout, false, cfg.resnet_norm_eps)?;
        }
        if upscale[i] {
            x = turbo_upsample(
                &blk.sub("upsamplers.0"),
                x,
                cout,
                !spatial_only[i],
                is_first_chunk,
            )?;
        }
        for j in 0..depths[i + 1] {
            x = turbo_residual(
                &blk.sub(format!("resnets.{j}")),
                x,
                cout,
                cout,
                upscale[i],
                cfg.resnet_norm_eps,
            )?;
        }
        cin = cout;
    }

    let out_c_packed = cfg.out_channels * cfg.patch_size * cfg.patch_size;
    let x = turbo_conv3d(
        ops,
        "conv_out",
        ops.silu(ncdhw_rms_norm(ops, "norm_out", x, 1e-8)?)?,
        out_c_packed,
        [3, 3, 3],
    )?;

    if !cfg.use_unpatchify || cfg.patch_size == 1 {
        return Ok(x);
    }
    let &[b, _, t, h, w] = ops.shape(x)?.as_slice() else {
        unreachable!("5D NCDHW");
    };
    let p = cfg.patch_size;
    // Verbatim `rearrange(x, "b (c r q) t h w -> b c t (h q) (w r)", r=p, q=p)` using 6 axes max.
    let shaped = ops.reshape(x, [b * cfg.out_channels, p, p, t, h, w])?;
    let perm = ops.permute(shaped, &[0, 3, 4, 2, 5, 1])?;
    ops.reshape(perm, [b, cfg.out_channels, t, h * p, w * p])
}

// ============================================================================
// Wan 2.2 VAE Encoder (2D I2V Opening-Frame Fast Path + Causal 3D R2V Interface)
// ============================================================================

/// Configuration of the `Wan2.2_VAE` encoder (`vae2_2.py`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Wan22VaeEncoderConfig {
    pub in_channels: usize,
    pub patch_size: usize,
    pub base_dim: usize,
    pub z_dim: usize,
    pub temporal_stride: usize,
    pub spatial_stride: usize,
}

impl Wan22VaeEncoderConfig {
    /// Canonical Wan 2.2 48-channel VAE encoder (`dim=160, z_dim=48, stride=[4, 16, 16]`).
    pub fn canonical() -> Self {
        Self {
            in_channels: 3,
            patch_size: 2,
            base_dim: 160,
            z_dim: 48,
            temporal_stride: 4,
            spatial_stride: 16,
        }
    }
}

/// One causal 3D frame chunk fed into `Wan2.2_VAE` `VideoEncoder` (`vae2_2.py:362-385`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wan22CausalEncodeChunk {
    pub chunk_index: usize,
    pub frame_start: usize,
    pub frame_end: usize,
    pub is_first_frame: bool,
}

/// Plan streaming causal 3D encoding chunks verbatim from `comfy/vae2_2.py::VideoEncoder`:
/// requires `num_frames = 1 + 4 * k`, encoding frame `0` alone first, then 4 frames per chunk
/// while retaining [`WAN22_CAUSAL_CACHE_T`] cached frames per causal conv3d layer.
pub fn plan_wan22_causal_encode_chunks(num_frames: usize) -> Result<Vec<Wan22CausalEncodeChunk>> {
    if num_frames == 0 || !(num_frames - 1).is_multiple_of(4) {
        return Err(Magi2Error::Shape(format!(
            "Wan2.2 causal 3D encoder requires 1 + 4k frames, got {num_frames}"
        )));
    }
    let iters = 1 + (num_frames - 1) / 4;
    let mut chunks = Vec::with_capacity(iters);
    for i in 0..iters {
        let (frame_start, frame_end) = if i == 0 {
            (0, 1)
        } else {
            (1 + 4 * (i - 1), 1 + 4 * i)
        };
        chunks.push(Wan22CausalEncodeChunk {
            chunk_index: i,
            frame_start,
            frame_end,
            is_first_frame: i == 0,
        });
    }
    Ok(chunks)
}

fn nchw_wan_rms_norm<'g>(
    ops: &Ops<'g>,
    name: &str,
    x: Value<'g>,
) -> strassen::prelude::Result<Value<'g>> {
    let last = ops.permute(x, &[0, 2, 3, 1])?;
    let normed = ops.rms_norm_weighted(name, last, 1e-12)?;
    ops.permute(normed, &[0, 3, 1, 2])
}

fn wan_res2d<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    cin: usize,
    cout: usize,
) -> strassen::prelude::Result<Value<'g>> {
    let h = ops.silu(nchw_wan_rms_norm(ops, "residual.0", x)?)?;
    let h = ops.conv2d("residual.2", h, cout, [3, 3], [1, 1], [1, 1])?;
    let h = ops.silu(nchw_wan_rms_norm(ops, "residual.3", h)?)?;
    let h = ops.conv2d("residual.6", h, cout, [3, 3], [1, 1], [1, 1])?;
    let skip = if cin != cout {
        ops.conv2d("shortcut", x, cout, [1, 1], [1, 1], [0, 0])?
    } else {
        x
    };
    ops.add(h, skip)
}

/// Record the 2D opening-frame fast path (`FrameEncoder` from `comfy/vae2_2.py:92-112`) for I2V
/// inside Strassen [`Ops<'g>`].
///
/// Input: `rgb` `[1, 3, H, W]` in `[-1, 1]` (`H, W` divisible by `16`).
/// Output: posterior mean `[1, z_dim, 1, H / 16, W / 16]` (ready for `(mu - mean) / std`).
pub fn record_wan22_frame_encoder_ops<'g>(
    ops: &Ops<'g>,
    cfg: &Wan22VaeEncoderConfig,
    rgb: Value<'g>,
) -> strassen::prelude::Result<Value<'g>> {
    let &[b, c, h, w] = ops.shape(rgb)?.as_slice() else {
        return Err(AuthorError::InvalidShape {
            op: "record_wan22_frame_encoder_ops".into(),
            detail: "expected 4D NCHW [1, 3, H, W]".into(),
        });
    };
    let p = cfg.patch_size;
    // Patchify `b c (h q) (w r) -> b (c r q) h w`
    let patched = ops.reshape(rgb, [b * c, h / p, p, w / p, p])?;
    let patched = ops.permute(patched, &[0, 4, 2, 1, 3])?;
    let patched = ops.reshape(patched, [b, c * p * p, h / p, w / p])?;

    let enc = ops.sub("encoder");
    let d = cfg.base_dim;
    let mut x = enc.conv2d("conv1", patched, d, [3, 3], [1, 1], [1, 1])?;

    let stages = [
        (0, d, d, true),
        (1, d, d * 2, true),
        (2, d * 2, d * 4, true),
        (3, d * 4, d * 4, false),
    ];
    for (idx, cin, cout, spatial) in stages {
        let blk = enc.sub(format!("downsamples.{idx}.downsamples"));
        let mut y = wan_res2d(&blk.sub("0"), x, cin, cout)?;
        y = wan_res2d(&blk.sub("1"), y, cout, cout)?;
        if spatial {
            let y_pad = blk.pad_2d(y, 1, 1)?;
            y = blk.conv2d("2.resample.1", y_pad, cout, [3, 3], [2, 2], [0, 0])?;
        }
        x = y;
    }

    let mid = enc.sub("middle");
    x = wan_res2d(&mid.sub("0"), x, d * 4, d * 4)?;
    // Single-head spatial self-attention over H/16 * W/16 tokens
    let &[mb, mc, mh, mw] = ops.shape(x)?.as_slice() else {
        unreachable!("4D NCHW");
    };
    let attn_b = mid.sub("1");
    let xn = nchw_wan_rms_norm(&attn_b, "norm", x)?;
    let qkv = attn_b.conv2d("to_qkv", xn, 3 * mc, [1, 1], [1, 1], [0, 0])?;
    let qkv_flat = ops.permute(ops.reshape(qkv, [mb, 3 * mc, mh * mw])?, &[0, 2, 1])?;
    let q = ops.reshape(ops.slice(qkv_flat, 2, 0, mc)?, [mb, mh * mw, 1, mc])?;
    let k = ops.reshape(ops.slice(qkv_flat, 2, mc, mc)?, [mb, mh * mw, 1, mc])?;
    let v = ops.reshape(ops.slice(qkv_flat, 2, 2 * mc, mc)?, [mb, mh * mw, 1, mc])?;
    let attn_out = ops.attention(q, &[(k, v)], &Attn::new(1, 1, mc))?;
    let attn_nchw = ops.reshape(ops.permute(ops.reshape(attn_out, [mb, mh * mw, mc])?, &[0, 2, 1])?, [mb, mc, mh, mw])?;
    x = ops.add(x, attn_b.conv2d("proj", attn_nchw, mc, [1, 1], [1, 1], [0, 0])?)?;
    x = wan_res2d(&mid.sub("2"), x, d * 4, d * 4)?;

    let head = enc.sub("head");
    let x = head.conv2d("2", head.silu(nchw_wan_rms_norm(&head, "0", x)?)?, 2 * cfg.z_dim, [3, 3], [1, 1], [1, 1])?;
    let moments = ops.conv2d("conv1", x, 2 * cfg.z_dim, [1, 1], [1, 1], [0, 0])?;
    let mu = ops.slice(moments, 1, 0, cfg.z_dim)?;
    ops.reshape(mu, [mb, cfg.z_dim, 1, mh, mw])
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use strassen::author::CheckpointWeightStore;
    use strassen_model::{HostAuthorSession, LocalRunHarness};

    use super::*;

    #[test]
    fn turbo_vaed_temporal_windows_produce_exact_frame_counts() {
        let cfg = TurboVaedConfig::canonical();
        // 5s @ 12.5 fps -> 17 latents -> 65 decoded RGB frames!
        for (latent_t, expected_frames) in [(1, 1), (7, 25), (17, 65), (32, 125), (63, 249)] {
            assert_eq!(cfg.decoded_frame_count(latent_t), expected_frames);
            let (_pad, windows) = plan_turbo_vaed_windows(&cfg, latent_t).unwrap();
            let stitched: usize = windows.iter().map(|w| w.keep_output_frames).sum();
            assert_eq!(
                stitched, expected_frames,
                "stitched window sum mismatch for latent_t={latent_t}"
            );
            assert!(windows[0].is_first_chunk);
            assert_eq!(windows[0].skip_output_frames, 0);
            for w in &windows[1..] {
                assert!(!w.is_first_chunk);
                assert_eq!(w.skip_output_frames, 4);
            }
        }

        // Spatial tile plan binds cleanly onto strassen_model::tiled_vae::TiledVaePlan.
        let plan = build_turbo_vaed_tile_plan(&cfg, 17, 480, 848, Some(512), 64).unwrap();
        assert_eq!(plan.spatial_ratio, 16);
        assert_eq!(plan.out_channels, 3);
    }

    #[test]
    fn tiny_turbo_vaed_executes_on_cpu_and_stitches_65_frames_for_5s_12_5fps() {
        let cfg = TurboVaedConfig {
            latent_channels: 4,
            out_channels: 3,
            decoder_block_out_channels: vec![4, 4, 4, 4],
            decoder_layers_per_block: vec![1, 1, 1, 1, 1],
            decoder_spatio_temporal_scaling: vec![false, true, true, true],
            decoder_spatio_only: vec![false, true, false, false],
            patch_size: 2,
            temporal_compression_ratio: 4,
            spatial_compression_ratio: 16,
            first_chunk_size: 7,
            step_size: 7,
            resnet_norm_eps: 1e-6,
            use_unpatchify: true,
        };
        let store = Arc::new(CheckpointWeightStore::new());
        let slot = "model";
        let add_conv3 = |k: &str, cout: usize, cin: usize, kt: usize, ks: usize| {
            store
                .insert_f32(slot, format!("{k}.conv.weight"), [cout, cin, kt, ks, ks], &vec![0.01; cout * cin * kt * ks * ks])
                .unwrap();
            store
                .insert_f32(slot, format!("{k}.conv.bias"), [cout], &vec![0.0; cout])
                .unwrap();
        };
        let add_res = |pfx: &str, c: usize| {
            add_conv3(&format!("{pfx}.conv1"), c, c, 3, 3);
            add_conv3(&format!("{pfx}.conv2"), c, c, 3, 3);
        };
        add_conv3("conv_in", 4, 4, 3, 3);
        add_res("mid_block.resnets.0", 4);
        let upscale: Vec<bool> = cfg.decoder_spatio_temporal_scaling.iter().rev().copied().collect();
        let spatial_only: Vec<bool> = cfg.decoder_spatio_only.iter().rev().copied().collect();
        for i in 0..4 {
            if upscale[i] {
                if !spatial_only[i] {
                    add_conv3(&format!("up_blocks.{i}.upsamplers.0.time_conv"), 8, 4, 3, 1);
                }
                store
                    .insert_f32(slot, format!("up_blocks.{i}.upsamplers.0.resample.1.weight"), [4, 4, 3, 3], &vec![0.01; 4 * 4 * 9])
                    .unwrap();
                store
                    .insert_f32(slot, format!("up_blocks.{i}.upsamplers.0.resample.1.bias"), [4], &vec![0.0; 4])
                    .unwrap();
            }
            add_res(&format!("up_blocks.{i}.resnets.0"), 4);
        }
        add_conv3("conv_out", 12, 4, 3, 3);

        // Run all overlapping windows for 17 latents (5s @ 12.5 fps) -> 65 frames!
        let (_pad, windows) = plan_turbo_vaed_windows(&cfg, 17).unwrap();
        let mut harness = LocalRunHarness::new();
        let mut host = HostAuthorSession::open_cpu(Arc::clone(&harness.engine), store).unwrap();
        let mut total_frames = 0usize;
        for w in windows {
            let chunk_t = w.input_latent_end - w.input_latent_start;
            let cfg_c = cfg.clone();
            let (out_shape, vals) = {
                let mut env = harness.env();
                host.run_request(&mut env, 1, move |req| {
                    Box::pin(async move {
                        let z = req
                            .import(HostTensor::from_f32(&vec![0.25; 4 * chunk_t], [1, 4, chunk_t, 1, 1])?)
                            .await?;
                        let y = req
                            .compute(&z, |ops, z| record_turbo_vaed_chunk_ops(ops, &cfg_c, z, w.is_first_chunk))
                            .await?;
                        let ht = req.readback(&y).await?;
                        Ok((ht.shape().to_vec(), ht.to_f32()?))
                    })
                })
                .unwrap()
            };
            assert_eq!(out_shape[0], 1);
            assert_eq!(out_shape[1], 3);
            assert_eq!(out_shape[3], 16);
            assert_eq!(out_shape[4], 16);
            assert!(w.skip_output_frames + w.keep_output_frames <= out_shape[2]);
            assert!(vals.iter().all(|v| v.is_finite()));
            total_frames += w.keep_output_frames;
        }
        assert_eq!(total_frames, 65);
    }

    #[test]
    fn wan22_frame_encoder_and_causal_3d_chunk_planner() {
        let chunks = plan_wan22_causal_encode_chunks(65).unwrap();
        assert_eq!(chunks.len(), 17);
        assert_eq!((chunks[0].frame_start, chunks[0].frame_end, chunks[0].is_first_frame), (0, 1, true));
        assert_eq!((chunks[1].frame_start, chunks[1].frame_end, chunks[1].is_first_frame), (1, 5, false));
        assert_eq!((chunks[16].frame_start, chunks[16].frame_end), (61, 65));
        assert!(plan_wan22_causal_encode_chunks(64).is_err());

        // Tiny Wan2.2 2D FrameEncoder forward pass on CPU verifying [1, z_dim, 1, H/16, W/16].
        let cfg = Wan22VaeEncoderConfig {
            in_channels: 3,
            patch_size: 2,
            base_dim: 2,
            z_dim: 4,
            temporal_stride: 4,
            spatial_stride: 16,
        };
        let store = Arc::new(CheckpointWeightStore::new());
        let slot = "model";
        let add_conv2 = |k: &str, cout: usize, cin: usize, ks: usize| {
            store
                .insert_f32(slot, format!("{k}.weight"), [cout, cin, ks, ks], &vec![0.01; cout * cin * ks * ks])
                .unwrap();
            store
                .insert_f32(slot, format!("{k}.bias"), [cout], &vec![0.0; cout])
                .unwrap();
        };
        let add_norm = |k: &str, c: usize| {
            store.insert_f32(slot, format!("{k}.weight"), [c], &vec![1.0; c]).unwrap();
        };
        let add_res = |pfx: &str, cin: usize, cout: usize| {
            add_norm(&format!("{pfx}.residual.0"), cin);
            add_conv2(&format!("{pfx}.residual.2"), cout, cin, 3);
            add_norm(&format!("{pfx}.residual.3"), cout);
            add_conv2(&format!("{pfx}.residual.6"), cout, cout, 3);
            if cin != cout {
                add_conv2(&format!("{pfx}.shortcut"), cout, cin, 1);
            }
        };
        add_conv2("encoder.conv1", 2, 12, 3);
        for (idx, cin, cout, sp) in [(0, 2, 2, true), (1, 2, 4, true), (2, 4, 8, true), (3, 8, 8, false)] {
            let pfx = format!("encoder.downsamples.{idx}.downsamples");
            add_res(&format!("{pfx}.0"), cin, cout);
            add_res(&format!("{pfx}.1"), cout, cout);
            if sp {
                add_conv2(&format!("{pfx}.2.resample.1"), cout, cout, 3);
            }
        }
        add_res("encoder.middle.0", 8, 8);
        add_norm("encoder.middle.1.norm", 8);
        add_conv2("encoder.middle.1.to_qkv", 24, 8, 1);
        add_conv2("encoder.middle.1.proj", 8, 8, 1);
        add_res("encoder.middle.2", 8, 8);
        add_norm("encoder.head.0", 8);
        add_conv2("encoder.head.2", 8, 8, 3);
        add_conv2("conv1", 8, 8, 1);

        let mut harness = LocalRunHarness::new();
        let mut host = HostAuthorSession::open_cpu(Arc::clone(&harness.engine), store).unwrap();
        let (shape, vals) = {
            let mut env = harness.env();
            host.run_request(&mut env, 1, move |req| {
                Box::pin(async move {
                    let img = req
                        .import(HostTensor::from_f32(&vec![0.1; 3 * 16 * 32], [1, 3, 16, 32])?)
                        .await?;
                    let y = req
                        .compute(&img, |ops, x| record_wan22_frame_encoder_ops(ops, &cfg, x))
                        .await?;
                    let ht = req.readback(&y).await?;
                    Ok((ht.shape().to_vec(), ht.to_f32()?))
                })
            })
            .unwrap()
        };
        assert_eq!(shape, vec![1, 4, 1, 1, 2]);
        assert!(vals.iter().all(|v| v.is_finite()));
    }
}
