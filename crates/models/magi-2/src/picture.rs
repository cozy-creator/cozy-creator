//! The maker's small decoder for Wan 2.2's latents (`inference/model/turbo_vaed.py`), 107 million parameters.

use serde::{Deserialize, Serialize};
use strassen::prelude::*;

/// Pixels along a side, and frames, that one latent stands for.
pub const PIXELS: usize = 16;
pub const FRAMES: usize = 4;
pub const CHANNELS: usize = 48;

/// Mean and spread of each channel of Wan 2.2's latents.
pub const MEAN: [f32; CHANNELS] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230, -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
];
pub const SPREAD: [f32; CHANNELS] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659, 0.7069, 0.5338,
    0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];

/// The maker's `config.json`, from the picture inwards.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecoderConfig {
    decoder_block_out_channels: Vec<usize>,
    decoder_layers_per_block: Vec<usize>,
    decoder_spatio_temporal_scaling: Vec<bool>,
    decoder_spatio_only: Vec<bool>,
    patch_size: usize,
    resnet_norm_eps: f32,
}

/// `x` is `[1, channels, frames, lines, columns]` everywhere here.
fn norm<'g>(b: &Ops<'g>, name: &str, x: Value<'g>, eps: f32) -> Result<Value<'g>> {
    b.permute(b.rms_norm(name, b.permute(x, &[0, 2, 3, 4, 1])?, eps)?, &[0, 4, 1, 2, 3])
}

/// In time the first and the last frame stand beside themselves, in the picture zeros do.
fn conv<'g>(b: &Ops<'g>, name: &str, x: Value<'g>, out: usize, kernel: [usize; 3]) -> Result<Value<'g>> {
    let last = b.shape(x)?[2] - 1;
    let x = if kernel[0] == 3 { b.concat(&[b.slice(x, 2, 0, 1)?, x, b.slice(x, 2, last, 1)?], 2)? } else { x };
    b.conv3d(&format!("{name}.conv"), x, out, kernel, [1; 3], [0, kernel[1] / 2, kernel[2] / 2])
}

fn residual<'g>(b: &Ops<'g>, x: Value<'g>, out: usize, relu: bool, eps: f32) -> Result<Value<'g>> {
    let n = norm(b, "norm1", x, 1e-8)?;
    let h = conv(b, "conv1", if relu { b.relu(n)? } else { b.silu(n)? }, out, [3; 3])?;
    let h = conv(b, "conv2", b.silu(norm(b, "norm2", h, 1e-8)?)?, out, [3; 3])?;
    let skip = if b.shape(x)?[1] == out { x } else { conv(b, "conv_shortcut", norm(b, "norm_sc", x, eps)?, out, [1; 3])? };
    b.add(h, skip)
}

/// Twice as high and wide, and with `in_time` twice as many frames less the first.
fn larger<'g>(b: &Ops<'g>, mut x: Value<'g>, in_time: bool) -> Result<Value<'g>> {
    let &[_, c, t, h, w] = b.shape(x)?.as_slice() else { unreachable!("five axes") };
    let mut frames = t;
    if in_time {
        let twice = b.reshape(conv(b, "time_conv", x, 2 * c, [3, 1, 1])?, [1, 2, c, t, h, w])?;
        let twice = b.reshape(b.permute(twice, &[0, 2, 3, 1, 4, 5])?, [1, c, 2 * t, h, w])?;
        frames = 2 * t - 1;
        x = b.slice(twice, 2, 1, frames)?;
    }
    let pictures = b.reshape(b.permute(x, &[0, 2, 1, 3, 4])?, [frames, c, h, w])?;
    let made = b.conv2d("resample.1", b.upsample_nearest_2x(pictures)?, c, [3, 3], [1, 1], [1, 1])?;
    b.permute(b.reshape(made, [1, frames, c, 2 * h, 2 * w])?, &[0, 2, 1, 3, 4])
}

/// `n` latent frames, with mean 0 and spread 1 undone, as `4 * n - 3` pictures of -1 to 1. The maker keeps three more pictures of a
/// window that isn't the first and drops them later; here every window begins as the first does, and the windows are blended.
pub fn decode<'g>(b: &Ops<'g>, c: &DecoderConfig, latents: Value<'g>) -> Result<Value<'g>> {
    let (b, eps) = (&b.sub("decoder"), c.resnet_norm_eps);
    let stages = c.decoder_block_out_channels.len();
    let inner = c.decoder_block_out_channels[stages - 1];
    let mut x = conv(b, "conv_in", latents, inner, [3; 3])?;
    for j in 0..c.decoder_layers_per_block[stages] {
        x = residual(&b.sub(format!("mid_block.resnets.{j}")), x, inner, false, eps)?;
    }
    for (i, stage) in (0..stages).rev().enumerate() {
        let (o, out, grows) = (b.sub(format!("up_blocks.{i}")), c.decoder_block_out_channels[stage], c.decoder_spatio_temporal_scaling[stage]);
        if b.shape(x)?[1] != out {
            x = residual(&o.sub("conv_in"), x, out, false, eps)?;
        }
        if grows {
            x = larger(&o.sub("upsamplers.0"), x, !c.decoder_spatio_only[stage])?;
        }
        for j in 0..c.decoder_layers_per_block[stage] {
            x = residual(&o.sub(format!("resnets.{j}")), x, out, grows, eps)?;
        }
    }
    let p = c.patch_size;
    let x = conv(b, "conv_out", b.silu(norm(b, "norm_out", x, 1e-8)?)?, 3 * p * p, [3; 3])?;
    let &[_, _, t, h, w] = b.shape(x)?.as_slice() else { unreachable!("five axes") };
    let parts = b.permute(b.reshape(x, [3, p, p, t, h, w])?, &[0, 3, 4, 2, 5, 1])?;
    b.reshape(parts, [1, 3, t, h * p, w * p])
}
