//! Sound of latents: a spectrogram, a voice for it at 16 kHz, and a second one that adds what lies above, at 48 kHz.
//!
//! From Diffusers' `AutoencoderKLLTX2Audio` and `LTX2VocoderWithBWE`. All of it in F32, as the makers run it.

use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use strassen::prelude::*;

use crate::config::{number, only};

/// Bands of the spectrogram, its channels, and the channels of its latents.
pub(crate) const BANDS: usize = 64;
pub(crate) const STEREO: usize = 2;
pub(crate) const LATENTS: usize = 8;
/// Length of the filter in front of and behind each activation.
const TAPS: usize = 12;
/// The second spectrogram: samples it looks at, and how far it goes on each time.
const WINDOW: usize = 512;
const HOP: usize = 80;

pub const SAMPLE_RATE: usize = 48_000;
const LOW_RATE: usize = 16_000;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpectrogramConfig {
    /// By level, the finest first.
    pub channels: Vec<usize>,
    pub blocks: usize,
}

/// A net that makes samples of a spectrogram.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceConfig {
    pub channels: usize,
    /// How much longer each stage makes the sound, and its kernel.
    pub stages: Vec<(usize, usize)>,
    pub kernels: Vec<usize>,
    pub dilations: Vec<usize>,
}

impl SpectrogramConfig {
    pub fn from_json(config: &Json) -> std::result::Result<Self, String> {
        only(config, &[
            ("causality_axis", "height".into()),
            ("norm_type", "pixel".into()),
            ("mid_block_add_attention", false.into()),
            ("attn_resolutions", Json::Null),
            ("latent_channels", LATENTS.into()),
            ("output_channels", STEREO.into()),
            ("mel_bins", BANDS.into()),
            ("sample_rate", LOW_RATE.into()),
        ])?;
        let base = number(config, "base_channels")?;
        let levels = config["ch_mult"].as_array().ok_or("no ch_mult")?;
        let channels = levels.iter().map(|m| m.as_u64().map(|m| m as usize * base).ok_or_else(|| format!("ch_mult has {m}")));
        Ok(Self { channels: channels.collect::<std::result::Result<_, _>>()?, blocks: number(config, "num_res_blocks")? + 1 })
    }
}

impl VoiceConfig {
    /// `prefix` is empty for the first voice and `bwe_` for the second.
    pub fn from_json(config: &Json, prefix: &str) -> std::result::Result<Self, String> {
        let key = |name: &str| format!("{prefix}{name}");
        only(config, &[
            (&key("act_fn"), "snakebeta".into()),
            (&key("antialias"), true.into()),
            (&key("antialias_ratio"), 2.into()),
            (&key("antialias_kernel_size"), TAPS.into()),
            (&key("final_act_fn"), Json::Null),
            (&key("final_bias"), false.into()),
            (&key("in_channels"), (STEREO * BANDS).into()),
            (&key("out_channels"), STEREO.into()),
            ("filter_length", WINDOW.into()),
            ("window_length", WINDOW.into()),
            ("hop_length", HOP.into()),
            ("num_mel_channels", BANDS.into()),
            ("input_sampling_rate", LOW_RATE.into()),
            ("output_sampling_rate", SAMPLE_RATE.into()),
        ])?;
        let list = |name: &str| -> std::result::Result<Vec<usize>, String> {
            serde_json::from_value(config[key(name)].clone()).map_err(|e| format!("{}: {e}", key(name)))
        };
        let dilations: Vec<Vec<usize>> = serde_json::from_value(config[key("resnet_dilations")].clone()).map_err(|e| e.to_string())?;
        let (factors, lengths, kernels) = (list("upsample_factors")?, list("upsample_kernel_sizes")?, list("resnet_kernel_sizes")?);
        if factors.len() != lengths.len() || factors.iter().zip(&lengths).any(|(longer, kernel)| kernel < longer) || dilations.len() != kernels.len() || dilations.windows(2).any(|pair| pair[0] != pair[1]) {
            return Err("its stages don't fit each other".into());
        }
        Ok(Self { channels: number(config, &key("hidden_channels"))?, stages: factors.into_iter().zip(lengths).collect(), kernels, dilations: dilations.into_iter().next().unwrap_or_default() })
    }
}

/// 3 × 3 (or 1 × 1), and in time only what was before.
fn conv<'g>(b: &Ops<'g>, name: &str, x: Value<'g>, channels: usize, side: usize) -> Result<Value<'g>> {
    let x = if side > 1 { b.pad(x, &[(0, 0), (0, 0), (side - 1, 0), (0, 0)])? } else { x };
    b.conv2d(&format!("{name}.conv"), x, channels, [side; 2], [1; 2], [0, side / 2])
}

fn normed<'g>(b: &Ops<'g>, name: &str, x: Value<'g>) -> Result<Value<'g>> {
    let last = b.rms_norm(name, b.permute(x, &[0, 2, 3, 1])?, 1e-6)?;
    b.silu(b.permute(last, &[0, 3, 1, 2])?)
}

/// The spectrogram, `[1, 2, 4 t - 3, 64]`, of latents `[1, 8, t, 16]` in the encoder's own numbers.
pub fn spectrogram<'g>(ops: &Ops<'g>, c: &SpectrogramConfig, latents: Value<'g>) -> Result<Value<'g>> {
    let o = ops.sub("decoder");
    let refined = |b: Ops<'g>, x, channels: usize| {
        let y = conv(&b, "conv1", normed(&b, "norm1", x)?, channels, 3)?;
        let y = conv(&b, "conv2", normed(&b, "norm2", y)?, channels, 3)?;
        let x = if b.shape(x)?[1] == channels { x } else { conv(&b, "nin_shortcut", x, channels, 1)? };
        b.add(x, y)
    };
    let widest = c.channels.last().copied().unwrap_or(1);
    let mut x = conv(&o, "conv_in", latents, widest, 3)?;
    for name in ["mid.block_1", "mid.block_2"] {
        x = refined(o.sub(name), x, widest)?;
    }
    for (level, &channels) in c.channels.iter().enumerate().rev() {
        for i in 0..c.blocks {
            x = refined(o.sub(format!("up.{level}.block.{i}")), x, channels)?;
        }
        if level > 0 {
            let larger = conv(&o, &format!("up.{level}.upsample.conv"), o.upsample_nearest_2x(x)?, channels, 3)?;
            x = o.slice(larger, 2, 1, o.shape(larger)?[2] - 1)?;
        }
    }
    conv(&o, "conv_out", normed(&o, "norm_out", x)?, STEREO, 3)
}

/// Samples, `[1, 2, n]`, of a spectrogram `[1, 128, frames]`: the bands of the left channel, then those of the right.
pub fn voice<'g>(ops: &Ops<'g>, c: &VoiceConfig, bands: Value<'g>) -> Result<Value<'g>> {
    // The activation bends the wave at twice the rate, so that what it adds above the highest tone can be filtered out.
    let activated = |b: Ops<'g>, x, channels: usize| {
        let x = b.kaiser_sinc_resample1d("upsample", x, "upsample.filter", TAPS, 2, true)?;
        let x = b.snake_beta("act", x, "act.alpha", "act.beta", &[channels], true)?;
        b.kaiser_sinc_resample1d("downsample", x, "downsample.filter", TAPS, 2, false)
    };
    let same = |b: &Ops<'g>, name: &str, x, channels, kernel: usize, dilation: usize, bias| {
        let around = (kernel - 1) * dilation / 2;
        b.conv1d(name, x, channels, kernel, 1, around, around, dilation, 1, 0, bias)
    };
    let mut channels = c.channels;
    let mut x = same(ops, "conv_in", bands, channels, 7, 1, BiasMode::Required)?;
    for (stage, &(longer, kernel)) in c.stages.iter().enumerate() {
        channels /= 2;
        x = ops.conv_transpose1d(&format!("upsamplers.{stage}"), x, channels, kernel, longer, (kernel - longer) / 2, 0, 1, 1, BiasMode::Required)?;
        let mut sum: Option<Value<'g>> = None;
        for (i, &kernel) in c.kernels.iter().enumerate() {
            let b = ops.sub(format!("resnets.{}", stage * c.kernels.len() + i));
            let mut y = x;
            for (j, &dilation) in c.dilations.iter().enumerate() {
                let z = same(&b, &format!("convs1.{j}"), activated(b.sub(format!("acts1.{j}")), y, channels)?, channels, kernel, dilation, BiasMode::Required)?;
                let z = same(&b, &format!("convs2.{j}"), activated(b.sub(format!("acts2.{j}")), z, channels)?, channels, kernel, 1, BiasMode::Required)?;
                y = b.add(y, z)?;
            }
            sum = Some(match sum { Some(sum) => ops.add(sum, y)?, None => y });
        }
        x = ops.scale(sum.unwrap_or(x), 1.0 / c.kernels.len().max(1) as f32)?;
    }
    same(ops, "conv_out", activated(ops.sub("act_out"), x, channels)?, STEREO, 7, 1, BiasMode::None)
}

/// The waves in each window of a sound, `[2, 1, n]`, for [`bands`]: 257 real parts, then 257 imaginary ones, `[2, 514, n / 80]`.
pub fn waves<'g>(ops: &Ops<'g>, sound: Value<'g>) -> Result<Value<'g>> {
    ops.conv1d("mel_stft.stft_fn.forward_basis", sound, WINDOW + 2, WINDOW, HOP, WINDOW - HOP, 0, 1, 1, 0, BiasMode::None)
}

/// What [`bands`] takes for its `filters`.
pub fn filters<'g>(ops: &Ops<'g>) -> Result<Value<'g>> {
    ops.weight_tensor_cast("mel_stft.mel_basis", &[BANDS, WINDOW / 2 + 1], DType::F32)
}

/// How loud each band is, on a logarithmic scale, `[1, 128, frames]` for [`voice`]. `filters` is `mel_basis`, 64 rows of 257.
pub fn bands(waves: &[f32], filters: &[f32]) -> Vec<f32> {
    let tones = WINDOW / 2 + 1;
    let frames = waves.len() / (STEREO * 2 * tones);
    let mut bands = vec![0.0; STEREO * BANDS * frames];
    for (side, waves) in waves.chunks(2 * tones * frames).enumerate() {
        let (real, imaginary) = waves.split_at(tones * frames);
        let loud: Vec<f32> = real.iter().zip(imaginary).map(|(a, b)| (a * a + b * b).sqrt()).collect();
        for (band, filter) in filters.chunks(tones).enumerate() {
            let row = &mut bands[(side * BANDS + band) * frames..][..frames];
            for (loud, &share) in loud.chunks(frames).zip(filter).filter(|(_, share)| **share != 0.0) {
                row.iter_mut().zip(loud).for_each(|(sum, x)| *sum += share * x);
            }
            row.iter_mut().for_each(|x| *x = x.max(1e-5).ln());
        }
    }
    bands
}

/// One channel at 16 kHz brought to 48 kHz, plus what the second voice made for it.
pub fn at_full_rate(low: &[f32], added: &[f32]) -> Vec<f32> {
    // `UpSample1d` with a Hann window: a sinc that ends after 6 zeros, at 99 % of the highest tone.
    const RATIO: usize = SAMPLE_RATE / LOW_RATE;
    const ZEROS: f64 = 6.0;
    const HIGHEST: f64 = 0.99;
    let reach = (ZEROS / HIGHEST).ceil() as usize;
    let filter: Vec<f32> = (0..=2 * reach * RATIO)
        .map(|i| {
            let t = (i as f64 / RATIO as f64 - reach as f64) * HIGHEST;
            let window = (t.clamp(-ZEROS, ZEROS) * std::f64::consts::PI / ZEROS / 2.0).cos().powi(2);
            let sinc = if t == 0.0 { 1.0 } else { (std::f64::consts::PI * t).sin() / (std::f64::consts::PI * t) };
            (sinc * window * HIGHEST) as f32
        })
        .collect();
    let last = low.len().saturating_sub(1) as isize;
    (0..low.len() * RATIO)
        .map(|at| {
            // Samples `from`, `from + 1` … lie under the filter; beyond the ends the outermost one goes on.
            let (whole, rest) = ((at / RATIO) as isize, at % RATIO);
            let sum: f32 = filter.iter().skip(rest).step_by(RATIO).enumerate().map(|(k, f)| low[(whole + reach as isize - k as isize).clamp(0, last) as usize] * f).sum();
            (sum + added.get(at).copied().unwrap_or(0.0)).clamp(-1.0, 1.0)
        })
        .collect()
}
