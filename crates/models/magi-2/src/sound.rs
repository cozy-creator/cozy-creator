//! Stable Audio Open's decoder (`inference/model/sa_audio_vae.py`): left and right from 64 numbers a row.

use strassen::prelude::*;

pub const CHANNELS: usize = 64;
/// Samples that one row stands for. The Preview's rows come 25 a second, so its sound is made at 51.2 kHz.
pub const HOP: usize = 2048;
pub const RATE: u32 = 51_200;

/// Steps of growth and the channels before each, from the latents to the sound.
const GROWTH: [(usize, usize); 5] = [(8, 2048), (8, 1024), (4, 512), (4, 256), (2, 128)];

fn snake<'g>(b: &Ops<'g>, name: &str, x: Value<'g>) -> Result<Value<'g>> {
    let channels = b.shape(x)?[1];
    b.snake_beta(name, x, &format!("{name}.alpha"), &format!("{name}.beta"), &[channels], true)
}

fn conv<'g>(b: &Ops<'g>, name: &str, x: Value<'g>, out: usize, (kernel, dilation): (usize, usize), bias: BiasMode) -> Result<Value<'g>> {
    let pad = dilation * (kernel - 1) / 2;
    b.conv1d(name, x, out, kernel, 1, pad, pad, dilation, 1, 0, bias)
}

/// `[1, 64, rows]` as `[1, 2, rows * HOP]`.
pub fn decode<'g>(b: &Ops<'g>, latents: Value<'g>) -> Result<Value<'g>> {
    let b = b.sub("decoder.layers");
    let mut x = conv(&b, "0", latents, GROWTH[0].1, (7, 1), BiasMode::Required)?;
    for (stage, (stride, channels)) in GROWTH.into_iter().enumerate() {
        let (o, out) = (b.sub(format!("{}.layers", stage + 1)), (channels / 2).max(128));
        x = o.conv_transpose1d("1", snake(&o, "0", x)?, out, 2 * stride, stride, stride.div_ceil(2), 0, 1, 1, BiasMode::Required)?;
        for (i, dilation) in [1, 3, 9].into_iter().enumerate() {
            let r = o.sub(format!("{}.layers", i + 2));
            let h = conv(&r, "1", snake(&r, "0", x)?, out, (7, dilation), BiasMode::Required)?;
            x = b.add(x, conv(&r, "3", snake(&r, "2", h)?, out, (1, 1), BiasMode::Required)?)?;
        }
    }
    conv(&b, "7", snake(&b, "6", x)?, 2, (7, 1), BiasMode::None)
}
