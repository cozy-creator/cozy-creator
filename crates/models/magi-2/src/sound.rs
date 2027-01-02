//! The sound: left and right from 64 numbers a row. Both models' decoders grow in the same way, the Preview's from Stable Audio Open
//! (`inference/model/sa_audio_vae.py`), the Flagship's from EAR-VAE (`inference/model/ear_vae.py`).

use strassen::prelude::*;

pub const CHANNELS: usize = 64;
/// Channels before each step of growth, from the latents to the sound.
const WIDTHS: [usize; 5] = [2048, 1024, 512, 256, 128];

/// How one of them decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Voice {
    strides: [usize; 5],
    /// Samples a second.
    pub rate: u32,
}

/// Its rows come 25 a second, so its sound is made at 51.2 kHz.
pub const PREVIEW: Voice = Voice { strides: [8, 8, 4, 4, 2], rate: 51_200 };
pub const FLAGSHIP: Voice = Voice { strides: [8, 4, 4, 4, 2], rate: 44_100 };

impl Voice {
    /// Samples that one row stands for.
    pub fn hop(&self) -> usize {
        self.strides.iter().product()
    }

    /// `[1, 64, rows]` as `[1, 2, rows * hop]`.
    pub fn decode<'g>(&self, b: &Ops<'g>, latents: Value<'g>) -> Result<Value<'g>> {
        let b = b.sub("decoder.layers");
        let mut x = conv(&b, "0", latents, WIDTHS[0], (7, 1), BiasMode::Required)?;
        for (stage, (stride, channels)) in self.strides.into_iter().zip(WIDTHS).enumerate() {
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
}

fn snake<'g>(b: &Ops<'g>, name: &str, x: Value<'g>) -> Result<Value<'g>> {
    let channels = b.shape(x)?[1];
    b.snake_beta(name, x, &format!("{name}.alpha"), &format!("{name}.beta"), &[channels], true)
}

fn conv<'g>(b: &Ops<'g>, name: &str, x: Value<'g>, out: usize, (kernel, dilation): (usize, usize), bias: BiasMode) -> Result<Value<'g>> {
    let pad = dilation * (kernel - 1) / 2;
    b.conv1d(name, x, out, kernel, 1, pad, pad, dilation, 1, 0, bias)
}

/// What the Flagship does with all rows before they're decoded: a transformer of two layers, in which each row looks at every other.
/// `rows` is `[1, count, 64]` in F32, with the latents' mean and spread put back, `turns` from [`turns`].
pub fn before<'g>(b: &Ops<'g>, rows: Value<'g>, turns: [Value<'g>; 2]) -> Result<Value<'g>> {
    let (heads, count) = (CHANNELS / HEAD, b.shape(rows)?[1]);
    let mut x = rows;
    for layer in 0..2 {
        let b = b.sub(format!("transformers.layers.{layer}"));
        let qkv = b.linear("self_attn.to_qkv", b.layer_norm("pre_norm", x, 1e-5, true)?, 3 * CHANNELS)?;
        let split = |i: usize| b.reshape(b.slice(qkv, 2, i * CHANNELS, CHANNELS)?, [1, count, heads, HEAD]);
        let turned = |i: usize| b.cast(b.rope(split(i)?, turns[0], turns[1], false, 10_000.0)?, DType::Fp16);
        // The maker's attention takes 16 bits as well.
        let read = b.attention(turned(0)?, &[(turned(1)?, b.cast(split(2)?, DType::Fp16)?)], &Attn { approx: Approx::Exact, ..Attn::new(heads, heads, HEAD) })?;
        let read = b.reshape(b.cast(read, DType::F32)?, [1, count, CHANNELS])?;
        x = b.add(x, b.linear("self_attn.to_out", read, CHANNELS)?)?;
        let wide = b.linear_bias("ff.ff.0.proj", b.layer_norm("ff_norm", x, 1e-5, true)?, 8 * CHANNELS)?;
        x = b.add(x, b.linear_bias("ff.ff.2", b.swiglu_packed(wide, false)?, CHANNELS)?)?;
    }
    Ok(x)
}

const HEAD: usize = 32;

/// `[cos, sin]` of [`before`], each `[count, 16]`: a row's number, by sixteen speeds.
pub fn turns(count: usize) -> Result<[HostTensor; 2]> {
    let angle = |row: usize, i: usize| row as f32 * (1.0 / 10_000_f32.powf((2 * i) as f32 / HEAD as f32));
    let table = |of: fn(f32) -> f32| HostTensor::from_f32(&(0..count).flat_map(|row| (0..HEAD / 2).map(move |i| of(angle(row, i)))).collect::<Vec<_>>(), [count, HEAD / 2]);
    Ok([table(f32::cos)?, table(f32::sin)?])
}

/// Mean and spread of each channel of the Flagship's latents (`audio_latent_stats.safetensors`).
pub const MEAN: [f32; CHANNELS] = [
    0.281428, -0.370593, -0.437535, 0.37782, -0.095442, 0.501749, -0.315831, 0.569752, -0.011751, -0.309654, 0.189602, 0.380165, 2.92542, 0.036917, 0.076627, 0.032991,
    -0.401373, -0.05359, -1.14091, -0.476451, 0.085301, 0.051448, -0.169446, 0.021156, 0.13893, 0.010854, 0.05007, 0.09455, -0.107773, -0.105632, -0.996723, -0.12664,
    -0.007654, -0.356561, 0.066203, -0.211219, -0.236035, 0.145378, 0.385907, 0.383349, 0.054871, 0.202934, -0.028644, 0.301909, 0.388115, 0.416813, 0.213328, -0.086692,
    -0.312486, 0.126221, -0.0078, -0.327086, -0.004827, 0.18216, 0.022198, -0.050723, 0.270822, 0.12113, 0.130461, -0.101301, -0.075527, 0.283484, -0.073229, 0.093123,
];
/// See [`MEAN`].
pub const SPREAD: [f32; CHANNELS] = [
    0.591232, 0.708813, 0.644871, 0.644612, 0.664714, 0.90377, 0.553141, 0.887494, 0.547117, 0.730213, 0.925245, 0.68527, 1.59952, 0.566148, 0.627691, 0.626137,
    0.707155, 0.677308, 0.937425, 0.725358, 0.819109, 1.02231, 0.683286, 0.874312, 0.643197, 0.697992, 0.698727, 0.731127, 0.843927, 0.677414, 0.860323, 0.677441,
    0.441164, 0.68377, 0.618279, 0.71227, 0.771786, 0.782446, 0.802332, 0.798908, 0.613993, 0.778259, 0.498989, 0.571995, 1.21605, 0.785906, 0.731537, 0.607021,
    0.707177, 0.628568, 0.63285, 0.923336, 0.711742, 0.672849, 0.653955, 0.581674, 0.552624, 0.649543, 0.671609, 0.747089, 0.633737, 0.699687, 0.644773, 0.617391,
];
