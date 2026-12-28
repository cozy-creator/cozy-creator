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

/// Tables of turns for a stream's tokens. A coordinate comes up in many tokens, so the card gets each once, with which of them each
/// token has, and puts the rows together itself ([`Turns::rows`]): 880 MB for the 53,680 tokens of 20 s at 720p don't go over the bus
/// that way.
pub struct Tables {
    /// By axis: cosines and sines of its coordinates, and which of them each token has. Then what unturned pairs have for a cosine.
    inputs: Vec<HostTensor>,
    axes: usize,
    tokens: usize,
    stream: crate::Stream,
}

impl Tables {
    /// For tokens in a video: the stream's frequencies go round time, line and column.
    pub fn of_video(places: &[Place], longest: [f32; 3], theta: f64, stream: crate::Stream) -> Result<Self> {
        let axis = |axis: usize| (places.iter().map(|place| place[axis]).collect(), longest[axis]);
        Self::new(&[axis(0), axis(1), axis(2)], theta, stream)
    }

    pub fn along_one_axis(places: &[f32], longest: f32, theta: f64, stream: crate::Stream) -> Result<Self> {
        Self::new(&[(places.to_vec(), longest)], theta, stream)
    }

    fn new(axes: &[(Vec<f32>, f32)], theta: f64, stream: crate::Stream) -> Result<Self> {
        let (half, tokens) = (stream.width() / 2, axes[0].0.len());
        let frequencies = frequencies(theta, half / axes.len());
        let mut inputs = Vec::new();
        for (places, longest) in axes {
            let mut own = places.clone();
            own.sort_by(f32::total_cmp);
            own.dedup();
            let which = places.iter().flat_map(|place| (own.partition_point(|x| x < place) as i32).to_le_bytes()).collect();
            let shares: Vec<f32> = own.iter().map(|x| x / longest).collect();
            for table in turns(&shares, &frequencies) {
                inputs.push(HostTensor::from_f32(&table, [own.len(), frequencies.len()])?);
            }
            inputs.push(HostTensor::from_raw(TensorDesc::contiguous([tokens], DType::I32), which)?);
        }
        let still = half - axes.len() * frequencies.len();
        if still > 0 {
            inputs.push(HostTensor::from_f32(&vec![1.0; still], [1, still])?);
        }
        Ok(Self { inputs, axes: axes.len(), tokens, stream })
    }

    pub fn inputs(&self) -> &[HostTensor] {
        &self.inputs
    }

    /// Takes its [`Self::inputs`] from the front of `inputs`. With `once` all rows are made now and stay for the whole step.
    pub fn on_card<'g>(&self, ops: &Ops<'g>, inputs: &mut impl Iterator<Item = Value<'g>>, once: bool) -> Result<Turns<'g>> {
        let own: Vec<Value<'g>> = inputs.take(self.inputs.len()).collect();
        let mut axes = [None; 3];
        for (axis, values) in axes.iter_mut().zip(own.chunks_exact(3)) {
            *axis = Some([values[0], values[1], values[2]]);
        }
        let mut turns = Turns { axes, still: own.get(3 * self.axes).copied(), tokens: self.tokens, stream: self.stream, all: None };
        if once {
            turns.all = Some(turns.rows(ops, 0, self.tokens)?);
        }
        Ok(turns)
    }
}

/// [`Tables`] on the card.
#[derive(Clone, Copy)]
pub struct Turns<'g> {
    axes: [Option<[Value<'g>; 3]>; 3],
    still: Option<Value<'g>>,
    tokens: usize,
    stream: crate::Stream,
    all: Option<[Value<'g>; 2]>,
}

impl<'g> Turns<'g> {
    /// `[cos, sin]` of `count` tokens, each `[count * heads, head_dim / 2]`.
    pub fn rows(&self, ops: &Ops<'g>, from: usize, count: usize) -> Result<[Value<'g>; 2]> {
        let crate::Stream { heads, head_dim } = self.stream;
        let whole = (from, count) == (0, self.tokens);
        let table = |which: usize| {
            if let Some(all) = self.all {
                return if whole { Ok(all[which]) } else { ops.slice(all[which], 0, from * heads, count * heads) };
            }
            let of_axis = |axis: &[Value<'g>; 3]| ops.gather_rows(axis[which], if whole { axis[2] } else { ops.slice(axis[2], 0, from, count)? }, 0);
            let rows = self.axes.iter().flatten().map(of_axis).collect::<Result<Vec<_>>>()?;
            let mut table = rows[0];
            if rows.len() > 1 {
                // One frequency after the other, and of each one time, line, column.
                let each = ops.shape(table)?[1];
                let by_axis = ops.reshape(ops.concat(&rows, 1)?, [count, rows.len(), each])?;
                table = ops.reshape(ops.permute(by_axis, &[0, 2, 1])?, [count, rows.len() * each])?;
            }
            // Frequencies that the axes can't share evenly leave the first pairs unturned.
            if let Some(ones) = self.still {
                let still = ops.shape(ones)?[1];
                table = match which {
                    0 => ops.concat(&[ops.expand(ones, &[count, still])?, table], 1)?,
                    _ => ops.pad(table, &[(0, 0), (still, 0)])?,
                };
            }
            ops.reshape(table, [count * heads, head_dim / 2])
        };
        Ok([table(0)?, table(1)?])
    }
}
