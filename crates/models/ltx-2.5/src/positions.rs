//! Where each token lies, as the turns that its queries and keys take.
//!
//! Every head turns by frequencies of its own: one row of all heads' frequencies is cut into heads. A video's frequencies go
//! round time, line and column. The makers round the tables to BF16, the type that the model was trained in; so do we.

use strassen::diffusion::f32_to_bf16_bits;
use strassen::prelude::*;

/// A token's middle: seconds, lines and columns of the target.
pub type Place = [f32; 3];

/// The middles of a clip's tokens, frame by frame, line by line. `scale` is how much smaller than the target the clip is.
pub fn video_places(frames: usize, rows: usize, columns: usize, fps: f64, scale: usize) -> Vec<Place> {
    let (t, side) = (crate::config::FRAMES as f32, (crate::config::PIXELS * scale) as f32);
    // The first latent frame holds one frame of the video, each later one eight.
    let edge = |frame: usize| (frame as f32 * t + 1.0 - t).max(0.0) / fps as f32;
    let mut places = Vec::with_capacity(frames * rows * columns);
    for frame in 0..frames {
        let time = (edge(frame) + edge(frame + 1)) / 2.0;
        for row in 0..rows {
            places.extend((0..columns).map(|column| [time, (row as f32 + 0.5) * side, (column as f32 + 0.5) * side]));
        }
    }
    places
}

/// The middles of the sound's tokens in seconds: 25 a second, each of four hops of 160 samples at 16 kHz.
pub fn audio_places(tokens: usize) -> Vec<f32> {
    let edge = |token: usize| (token as f32 * 4.0 + 1.0 - 4.0).max(0.0) * 160.0 / 16_000.0;
    (0..tokens).map(|token| (edge(token) + edge(token + 1)) / 2.0).collect()
}

fn frequencies(theta: f64, count: usize) -> Vec<f32> {
    let steps = count.saturating_sub(1).max(1) as f64;
    (0..count).map(|i| (theta.powf(i as f64 / steps) * std::f64::consts::FRAC_PI_2) as f32).collect()
}

/// `[cos, sin]` of every position, a share of the longest, at every frequency.
fn turns(shares: &[f32], frequencies: &[f32]) -> [Vec<f32>; 2] {
    let bf16 = |x: f32| f32::from_bits(u32::from(f32_to_bf16_bits(x)) << 16);
    let angles = || shares.iter().flat_map(|share| frequencies.iter().map(move |f| f * (share * 2.0 - 1.0)));
    [angles().map(|a| bf16(a.cos())).collect(), angles().map(|a| bf16(a.sin())).collect()]
}

/// Tables for tokens along one axis, `[tokens * heads, head_dim / 2]`.
pub fn along_one_axis(places: &[f32], longest: f32, theta: f64, stream: crate::Stream) -> Result<[HostTensor; 2]> {
    let half = stream.width() / 2;
    let shares: Vec<f32> = places.iter().map(|place| place / longest).collect();
    let [cos, sin] = turns(&shares, &frequencies(theta, half));
    let shape = [places.len() * stream.heads, stream.head_dim / 2];
    Ok([HostTensor::from_f32(&cos, shape)?, HostTensor::from_f32(&sin, shape)?])
}

/// Tables for tokens in a video. Every coordinate comes up in many tokens, so the card gets each once, and puts the rows together
/// itself ([`VideoTurns::on_card`]): 134 MB for 8,160 tokens don't go over the bus that way.
pub struct VideoTurns {
    /// By axis: cosines and sines of its coordinates, and which of them each token has. Then what unturned pairs have for a cosine.
    inputs: Vec<HostTensor>,
    tokens: usize,
    stream: crate::Stream,
}

impl VideoTurns {
    pub fn new(places: &[Place], longest: [f32; 3], theta: f64, stream: crate::Stream) -> Result<Self> {
        let frequencies = frequencies(theta, stream.width() / 6);
        let mut inputs = Vec::new();
        for axis in 0..3 {
            let mut own: Vec<f32> = places.iter().map(|place| place[axis]).collect();
            own.sort_by(f32::total_cmp);
            own.dedup();
            let which = places.iter().flat_map(|place| (own.partition_point(|x| *x < place[axis]) as i32).to_le_bytes()).collect();
            let shares: Vec<f32> = own.iter().map(|x| x / longest[axis]).collect();
            for table in turns(&shares, &frequencies) {
                inputs.push(HostTensor::from_f32(&table, [own.len(), frequencies.len()])?);
            }
            inputs.push(HostTensor::from_raw(TensorDesc::contiguous([places.len()], DType::I32), which)?);
        }
        let still = stream.width() / 2 - 3 * frequencies.len();
        if still > 0 {
            inputs.push(HostTensor::from_f32(&vec![1.0; still], [1, still])?);
        }
        Ok(Self { inputs, tokens: places.len(), stream })
    }

    pub fn inputs(&self) -> &[HostTensor] {
        &self.inputs
    }

    /// `[cos, sin]`, each `[tokens * heads, head_dim / 2]`, from the [`Self::inputs`].
    pub fn on_card<'g>(&self, ops: &Ops<'g>, inputs: &[Value<'g>]) -> Result<[Value<'g>; 2]> {
        let (tokens, each) = (self.tokens, self.stream.width() / 6);
        let table = |which: usize| {
            let rows = inputs[..9].chunks(3).map(|axis| ops.gather_rows(axis[which], axis[2], 0)).collect::<Result<Vec<_>>>()?;
            // One frequency after the other, and of each one time, line, column.
            let by_axis = ops.reshape(ops.concat(&rows, 1)?, [tokens, 3, each])?;
            let mut table = ops.reshape(ops.permute(by_axis, &[0, 2, 1])?, [tokens, 3 * each])?;
            // Frequencies that don't divide by three leave the first pairs unturned.
            if let Some(&ones) = inputs.get(9) {
                let still = ops.shape(ones)?[1];
                table = match which {
                    0 => ops.concat(&[ops.expand(ones, &[tokens, still])?, table], 1)?,
                    _ => ops.pad(table, &[(0, 0), (still, 0)])?,
                };
            }
            ops.reshape(table, [tokens * self.stream.heads, self.stream.head_dim / 2])
        };
        Ok([table(0)?, table(1)?])
    }
}
