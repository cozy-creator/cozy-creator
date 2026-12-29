//! The video decoder with convolutions, the lighter of the makers' two, and the net that doubles latents in height and width.
//!
//! From Diffusers' `AutoencoderKLLTX2Video` and `LTX2LatentUpsamplerModel`.

use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use strassen::author::{Before, CausalConv3d};
use strassen::prelude::*;

use crate::config::{LATENT_CHANNELS, number, only};

/// One of the decoder's stages: it grows by `grows` in time, height and width, then refines.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Stage {
    pub grows: [usize; 3],
    pub channels: usize,
    pub blocks: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecoderConfig {
    pub channels: usize,
    pub blocks: usize,
    pub stages: Vec<Stage>,
}

/// Pixels along the side of what the net handles as one.
const PATCH: usize = 4;

impl DecoderConfig {
    pub fn from_json(config: &Json) -> std::result::Result<Self, String> {
        only(config, &[
            ("decoder_causal", false.into()),
            ("decoder_spatial_padding_mode", "zeros".into()),
            ("timestep_conditioning", false.into()),
            ("latent_channels", LATENT_CHANNELS.into()),
            ("patch_size", PATCH.into()),
            ("patch_size_t", 1.into()),
            ("scaling_factor", 1.0.into()),
        ])?;
        let list = |key: &str| config[key].as_array().cloned().ok_or_else(|| format!("{key} is {}", config[key]));
        let numbers = |key: &str| -> std::result::Result<Vec<usize>, String> {
            // They count from the picture inwards, a decoder goes the other way.
            list(key)?.iter().rev().map(|n| n.as_u64().filter(|&n| n > 0).map(|n| n as usize).ok_or_else(|| format!("{key} has {n}"))).collect()
        };
        for (key, wanted) in [("decoder_inject_noise", false), ("upsample_residual", false), ("decoder_spatio_temporal_scaling", true)] {
            if list(key)?.iter().any(|value| *value != wanted) {
                return Err(format!("{key} is {}", config[key]));
            }
        }
        let (channels, blocks, narrower) = (numbers("decoder_block_out_channels")?, numbers("decoder_layers_per_block")?, numbers("upsample_factor")?);
        let grows = list("upsample_type")?;
        if blocks.len() != channels.len() + 1 || narrower.len() != channels.len() || grows.len() != channels.len() {
            return Err("the decoder's lists don't have one entry for each stage".into());
        }
        let stages = grows.iter().enumerate().map(|(i, kind)| {
            let grows = steps_of(kind.as_str().unwrap_or_default())?;
            Ok(Stage { grows, channels: channels[i] / narrower[i], blocks: blocks[i + 1] })
        });
        Ok(Self { channels: channels[0], blocks: blocks[0], stages: stages.collect::<std::result::Result<_, String>>()? })
    }
}

/// The encoder: before each stage's end it makes one of `shrinks` frames, lines and columns, and `channels` of them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EncoderConfig {
    pub stages: Vec<Shrink>,
    pub blocks: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Shrink {
    pub blocks: usize,
    pub channels: usize,
    pub shrinks: [usize; 3],
}

impl EncoderConfig {
    pub fn from_json(config: &Json) -> std::result::Result<Self, String> {
        only(config, &[
            ("encoder_causal", true.into()),
            ("encoder_spatial_padding_mode", "zeros".into()),
            ("spatio_temporal_scaling", Json::from(vec![true; 4])),
            ("latent_channels", LATENT_CHANNELS.into()),
            ("in_channels", 3.into()),
            ("patch_size", PATCH.into()),
            ("patch_size_t", 1.into()),
        ])?;
        let numbers = |key: &str| serde_json::from_value::<Vec<usize>>(config[key].clone()).map_err(|e| format!("{key}: {e}"));
        let (channels, blocks) = (numbers("block_out_channels")?, numbers("layers_per_block")?);
        let kinds: Vec<String> = serde_json::from_value(config["downsample_type"].clone()).map_err(|e| format!("downsample_type: {e}"))?;
        if blocks.len() != channels.len() + 1 || kinds.len() != channels.len() {
            return Err("the encoder's lists don't have one entry for each stage".into());
        }
        let stages = kinds.iter().zip(&channels).zip(&blocks).map(|((kind, &channels), &blocks)| Ok(Shrink { blocks, channels, shrinks: steps_of(kind)? }));
        Ok(Self { blocks: blocks[channels.len()], stages: stages.collect::<std::result::Result<_, String>>()? })
    }
}

fn steps_of(kind: &str) -> std::result::Result<[usize; 3], String> {
    match kind {
        "spatiotemporal" => Ok([2, 2, 2]),
        "temporal" => Ok([2, 1, 1]),
        "spatial" => Ok([1, 2, 2]),
        other => Err(format!("a stage of the kind {other}")),
    }
}

/// The net that doubles latents.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UpsamplerConfig {
    pub channels: usize,
    pub blocks: usize,
}

impl UpsamplerConfig {
    pub fn from_json(config: &Json) -> std::result::Result<Self, String> {
        only(config, &[
            ("in_channels", LATENT_CHANNELS.into()),
            ("dims", 3.into()),
            ("spatial_upsample", true.into()),
            ("temporal_upsample", false.into()),
            ("rational_spatial_scale", 2.0.into()),
        ])?;
        Ok(Self { channels: number(config, "mid_channels")?, blocks: number(config, "num_blocks_per_stage")? })
    }
}

/// 3 × 3 × 3, zeros around each frame. In time the encoder looks back only, and before the first frame stands the first one again.
/// The decoder looks both ways, and the first and the last frame stand once more at their ends.
fn conv<'g>(b: &Ops<'g>, name: &str, x: Value<'g>, channels: usize, residual: Option<Value<'g>>, back: bool) -> Result<Value<'g>> {
    if back {
        let with = CausalConv3d { edges: [1; 4], before: Before::First, residual, ..CausalConv3d::default() };
        return Ok(b.causal_conv3d(&format!("{name}.conv"), x, channels, [3; 3], with)?.0);
    }
    let frames = b.shape(x)?[1];
    let around = b.concat(&[b.slice(x, 1, 0, 1)?, x, b.slice(x, 1, frames - 1, 1)?], 1)?;
    let with = CausalConv3d { edges: [1; 4], before: Before::Included, residual, ..CausalConv3d::default() };
    Ok(b.causal_conv3d(&format!("{name}.conv"), around, channels, [3; 3], with)?.0)
}

/// Each place's channels to unit length, then SiLU.
fn normed<'g>(b: &Ops<'g>, name: &str, x: Value<'g>) -> Result<Value<'g>> {
    b.silu(b.rms_norm(name, x, 1e-8)?)
}

fn residual_block<'g>(b: Ops<'g>, x: Value<'g>, channels: usize, back: bool) -> Result<Value<'g>> {
    let y = conv(&b, "conv1", normed(&b, "norm1", x)?, channels, None, back)?;
    conv(&b, "conv2", normed(&b, "norm2", y)?, channels, Some(x), back)
}

/// Channels become frames, lines and columns: `[1, t, h, w, c * p * q * r]` to `[1, t * p, h * q, w * r, c]`.
fn unfold<'g>(b: &Ops<'g>, x: Value<'g>, [p, q, r]: [usize; 3]) -> Result<Value<'g>> {
    let &[_, t, h, w, all] = b.shape(x)?.as_slice() else { unreachable!("five axes") };
    let c = all / (p * q * r);
    // A copy on the card has six axes at most: first the frames, then lines and columns.
    let frames = b.permute(b.reshape(x, [t, h * w, c, p, q * r])?, &[0, 3, 1, 2, 4])?;
    let places = b.permute(b.reshape(frames, [t * p, h, w, c, q, r])?, &[0, 1, 4, 2, 5, 3])?;
    b.reshape(places, [1, t * p, h * q, w * r, c])
}

/// The way back: frames, lines and columns become channels.
fn fold<'g>(b: &Ops<'g>, x: Value<'g>, [p, q, r]: [usize; 3]) -> Result<Value<'g>> {
    let &[_, t, h, w, c] = b.shape(x)?.as_slice() else { unreachable!("five axes") };
    let places = b.permute(b.reshape(x, [t, h / q, q, w / r, r, c])?, &[0, 1, 3, 5, 2, 4])?;
    let frames = b.permute(b.reshape(places, [t / p, p, h / q * (w / r), c, q * r])?, &[0, 2, 3, 1, 4])?;
    b.reshape(frames, [1, t / p, h / q, w / r, c * p * q * r])
}

/// Each `of` channels that lie side by side become their mean.
fn means<'g>(b: &Ops<'g>, x: Value<'g>, of: usize) -> Result<Value<'g>> {
    if of == 1 {
        return Ok(x);
    }
    let mut shape = b.shape(x)?;
    let last = shape.len() - 1;
    shape[last] /= of;
    let split = b.reshape(x, [shape.iter().product::<usize>(), of])?;
    let mut sum = b.slice(split, 1, 0, 1)?;
    for i in 1..of {
        sum = b.add(sum, b.slice(split, 1, i, 1)?)?;
    }
    b.reshape(b.scale(sum, 1.0 / of as f32)?, shape)
}

/// Latents `[1, t, h, w, 128]` in the encoder's own numbers, of a video `[1, 8 t - 7, 32 h, 32 w, 3]` from -1 to 1.
pub fn encode<'g>(ops: &Ops<'g>, c: &EncoderConfig, video: Value<'g>) -> Result<Value<'g>> {
    let o = ops.sub("encoder");
    let &[_, t, h, w, _] = o.shape(video)?.as_slice() else { unreachable!("five axes") };
    let (h, w) = (h / PATCH, w / PATCH);
    let turned = o.permute(o.reshape(video, [t, h, PATCH, w, PATCH, 3])?, &[0, 1, 3, 5, 4, 2])?;
    let mut channels = LATENT_CHANNELS;
    let mut x = conv(&o, "conv_in", o.reshape(turned, [1, t, h, w, 3 * PATCH * PATCH])?, channels, None, true)?;
    for (i, stage) in c.stages.iter().enumerate() {
        let b = o.sub(format!("down_blocks.{i}"));
        for j in 0..stage.blocks {
            x = residual_block(b.sub(format!("resnets.{j}")), x, channels, true)?;
        }
        // The first frame stays one frame: it stands before itself where two frames become one.
        if stage.shrinks[0] > 1 {
            x = b.concat(&[b.slice(x, 1, 0, stage.shrinks[0] - 1)?, x], 1)?;
        }
        let parts: usize = stage.shrinks.iter().product();
        let kept = means(&b, fold(&b, x, stage.shrinks)?, channels * parts / stage.channels)?;
        x = b.add(fold(&b, conv(&b, "downsamplers.0.conv", x, stage.channels / parts, None, true)?, stage.shrinks)?, kept)?;
        channels = stage.channels;
    }
    for i in 0..c.blocks {
        x = residual_block(o.sub(format!("mid_block.resnets.{i}")), x, channels, true)?;
    }
    // The last channel is how sure the encoder is of the others.
    let made = conv(&o, "conv_out", normed(&o, "norm_out", x)?, LATENT_CHANNELS + 1, None, true)?;
    o.slice(made, 4, 0, LATENT_CHANNELS)
}

/// A video, `[1, 8 t - 7, 32 h, 32 w, 3]` from -1 to 1, of latents `[1, t, h, w, 128]` in the encoder's own numbers.
pub fn decode<'g>(ops: &Ops<'g>, c: &DecoderConfig, latents: Value<'g>) -> Result<Value<'g>> {
    let o = ops.sub("decoder");
    let mut x = conv(&o, "conv_in", latents, c.channels, None, false)?;
    for i in 0..c.blocks {
        x = residual_block(o.sub(format!("mid_block.resnets.{i}")), x, c.channels, false)?;
    }
    for (i, stage) in c.stages.iter().enumerate() {
        let b = o.sub(format!("up_blocks.{i}"));
        x = unfold(&b, conv(&b, "upsamplers.0.conv", x, stage.channels * stage.grows.iter().product::<usize>(), None, false)?, stage.grows)?;
        // The first latent frame is one frame, so what a doubling puts before it goes.
        let ahead = stage.grows[0] - 1;
        if ahead > 0 {
            x = b.slice(x, 1, ahead, b.shape(x)?[1] - ahead)?;
        }
        for j in 0..stage.blocks {
            x = residual_block(b.sub(format!("resnets.{j}")), x, stage.channels, false)?;
        }
    }
    let x = conv(&o, "conv_out", normed(&o, "norm_out", x)?, 3 * PATCH * PATCH, None, false)?;
    // A patch's channels go by column first, then by line.
    let &[_, t, h, w, _] = o.shape(x)?.as_slice() else { unreachable!("five axes") };
    let turned = o.permute(o.reshape(x, [t, h, w, 3, PATCH, PATCH])?, &[0, 1, 5, 2, 4, 3])?;
    o.reshape(turned, [1, t, h * PATCH, w * PATCH, 3])
}

/// Latents of twice the height and width, `[1, 128, t, 2 h, 2 w]`, both sides in the encoder's own numbers.
pub fn double<'g>(ops: &Ops<'g>, channels: usize, blocks: usize, latents: Value<'g>) -> Result<Value<'g>> {
    let conv = |b: &Ops<'g>, name: &str, x, channels| b.conv3d(name, x, channels, [3; 3], [1; 3], [1; 3]);
    let refined = |name: &str, mut x| -> Result<Value<'g>> {
        for i in 0..blocks {
            let b = ops.sub(format!("{name}.{i}"));
            let y = b.silu(b.group_norm("norm1", conv(&b, "conv1", x, channels)?, 32, 1e-5)?)?;
            let y = b.group_norm("norm2", conv(&b, "conv2", y, channels)?, 32, 1e-5)?;
            x = b.silu(b.add(y, x)?)?;
        }
        Ok(x)
    };
    let x = ops.silu(ops.group_norm("initial_norm", conv(ops, "initial_conv", latents, channels)?, 32, 1e-5)?)?;
    let x = refined("res_blocks", x)?;
    let &[_, _, t, h, w] = ops.shape(x)?.as_slice() else { unreachable!("five axes") };
    let frames = ops.reshape(ops.permute(x, &[0, 2, 1, 3, 4])?, [t, channels, h, w])?;
    let larger = ops.pixel_shuffle_2d(ops.conv2d("upsampler.0", frames, 4 * channels, [3; 2], [1; 2], [1; 2])?, 2)?;
    let x = ops.permute(ops.reshape(larger, [1, t, channels, 2 * h, 2 * w])?, &[0, 2, 1, 3, 4])?;
    conv(ops, "final_conv", refined("post_upsample_res_blocks", x)?, LATENT_CHANNELS)
}
