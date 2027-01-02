//! A video with sound from text, as the maker's `Magi2InferenceEngine.evaluate` makes it: 100 steps, each with the prompt and with what
//! isn't wanted, both in one pass over the weights.

use std::collections::BTreeMap;

use cozy_model_catalog::models::magi_2_preview::GenerateInput;
use strassen::prelude::*;
use strassen_media::audio::{KAISER_DEFAULT_BETA, ResampleWindow, resample_waveform};
use strassen_media::mux::{Mp4AudioConfig, Mp4StreamWriterConfig, VideoColorRange};
use strassen_media::tiling::CausalTemporalDecodePlan;
use strassen_model::tiled_vae::{DEFAULT_RETAIN_EPHEMERA_HEADROOM_BYTES, DistributedMp4Sink, SpatialBlendMode, TiledVaeOomPolicy, TiledVaePlan, decode_tiled_distributed_to_mp4};
use strassen_model::{emit_mp4_video, resolve_work_dir};

use crate::config::TransformerConfig;
use crate::model::{Branch, transformer};
use crate::package::{AUDIO_VAE, Plan, TEXT_ENCODER, TRANSFORMER, VAE};
use crate::picture::{self, DecoderConfig, FRAMES, PIXELS};
use crate::positions::Rows;
use crate::{caption, sound};

/// Pictures a second, twice: 25 for two seconds.
pub const FPS: (u32, u32) = (25, 2);
pub const STEPS: usize = 100;
const SHIFT: f64 = 7.0;
/// How far from what isn't wanted, for picture and sound.
const GUIDANCE: [f32; 2] = [5.0, 7.0];
const SAMPLE_RATE: u32 = 44_100;
const MAX_WORDS: u32 = 7000;
/// The maker reads the words after this block of Qwen3.5's 64, counted from 0, without the norm at its end (`skip_layer = 2`).
const READ_AFTER: u32 = 61;
const NOT_WANTED: &str = include_str!("../assets/not_wanted.txt");

/// The decoder's tiles: pixels along the side and how many of them two tiles share; latent frames that each adds and shares. With three
/// shared, every picture is within 38 dB of the clip decoded at once; the maker's cut, seven with one more on each side, comes to 29.
const TILE: (usize, usize) = (768, 64);
const WINDOW: (usize, usize) = (7, 3);
/// Rows of sound decoded at once, and how many more on each side.
const SOUNDS: (usize, usize) = (128, 16);

#[entrypoint(package = "_/magi-2-preview")]
async fn generate(req: &mut Request<'_>, input: GenerateInput) -> AuthorResult<Video> {
    let plan = req.prepared::<Plan>().ok_or_else(|| wrong("it wasn't prepared"))?;
    let Plan { clip, seed } = *plan;
    req.set_output_meta("prompt", serde_json::json!(input.prompt.text.trim()));
    req.stage("reading the prompt");
    let words = [read(req, &caption::compact(&input.prompt.text)).await?, read(req, NOT_WANTED.trim()).await?];
    req.stage("denoising");
    let made = denoised(req, clip, &words, seed).await?;
    drop(words);
    // On the check branch only: the latents, picture then sound, as rows.
    let name = (0..).map(|n| std::env::temp_dir().join(format!("magi-2-latents-{n}.f32"))).find(|name| !name.exists()).unwrap();
    std::fs::write(name, made.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).map_err(wrong)?;
    req.stage("decoding");
    let (picture, sound) = made.split_at(clip.by_kind()[0] * picture::CHANNELS);
    let sound = heard(req, clip, sound).await?;
    shown(req, clip, picture, &sound, seed).await
}

fn wrong(why: impl std::fmt::Display) -> AuthorError {
    AuthorError::InvalidOp { op: "magi-2".into(), detail: why.to_string() }
}

/// `[1, words, 5120]`
async fn read<'r>(req: &mut Request<'r>, text: &str) -> Result<Tensor<'r>> {
    let spec = TextEncode::raw(&qwen_lm::qwen3_5::MODEL, text).with_taps(Taps::layers([READ_AFTER], LayerPack::Concat)).with_special(false, true).with_chars_alone(&caption::ALONE).with_max_tokens(MAX_WORDS).with_overflow(Overflow::Fail).with_inputs_whole();
    // On the check branch only: what the encoder reads, [words, 5120] in F32, one file after another.
    let read = req.encode_text(TEXT_ENCODER, &spec).await?.hidden;
    let kept = req.readback(&read).await?.to_f32()?;
    let name = (0..).map(|n| std::env::temp_dir().join(format!("magi-2-words-{n}-{}.f32", kept.len() / 5120))).find(|name| !name.exists()).unwrap();
    std::fs::write(name, kept.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).map_err(wrong)?;
    Ok(read)
}

/// What the maker's `FlowUniPCMultistepScheduler` goes through: how much noise is left before each step and after the last, and the
/// times that the model is told, in whole thousandths.
pub(crate) fn schedule() -> (Vec<f32>, Vec<f32>) {
    let top = f64::from(1.0_f32 - 0.001_f32);
    let shifted = (0..STEPS).map(|i| top - top * i as f64 / STEPS as f64).map(|s| SHIFT * s / (1.0 + (SHIFT - 1.0) * s));
    let (mut left, told): (Vec<f32>, Vec<f32>) = shifted.map(|s| (s as f32, ((s * 1000.0).trunc() / 1000.0) as f32)).unzip();
    left.push(0.0);
    (left, told)
}

/// Picture, then sound, row after row.
async fn denoised<'r>(req: &mut Request<'r>, clip: Rows, words: &[Tensor<'r>; 2], seed: u64) -> Result<Vec<f32>> {
    let c: TransformerConfig = req.config(TRANSFORMER)?;
    let [pictures, sounds, _] = clip.by_kind();
    let (of_picture, of_sound) = (pictures * c.channels[0], sounds * c.channels[1]);
    let rows = words.iter().map(|words| Ok(Rows { text: words.shape()[1], ..clip })).collect::<Result<Vec<_>>>()?;
    let mut inputs = words.to_vec();
    for rows in &rows {
        for table in rows.turns(c.head_dim)? {
            inputs.push(req.import(table).await?);
        }
    }
    let x = req.noise(&NoiseStream::new(Rng::TorchCpu, seed, 0).next(&[1, of_picture + of_sound], DType::F32))?;
    let (left, told) = schedule();
    let sampler = Sampler::new(SamplerKind::UniPc { order: 2, bh2: true }, Grid::sigmas(left, SigmaSpace::Flow)?, PredictionKind::Velocity)?.with_table("told", told)?;
    let made = req
        .sample(x, &sampler, &inputs, |ops, x, step, i| {
            let o = ops.slot(TRANSFORMER)?;
            let heads = Attn { approx: Approx::Int8Dense, ..Attn::new(c.heads(), c.kv_heads, c.head_dim) };
            let picture = o.reshape(o.slice(x, 1, 0, of_picture)?, [1, pictures, c.channels[0]])?;
            let sound = o.reshape(o.slice(x, 1, of_picture, of_sound)?, [1, sounds, c.channels[1]])?;
            let branch = |n: usize| -> Result<Branch<'_>> {
                let text = o.reshape(o.cast(i[n], DType::F32)?, [1, rows[n].text, c.channels[2]])?;
                Ok(Branch { given: [picture, sound, text], turns: [i[2 + 2 * n], i[3 + 2 * n]], rows: rows[n] })
            };
            let noise = o.reshape(step.table("told")?, [1])?;
            let made = transformer(&o, &c, &[branch(0)?, branch(1)?], noise, |b, q, kv, sinks| b.attention_with_sinks(q, kv, sinks, &heads))?;
            let guided = |kind: usize, all: usize| {
                let [with, without] = [made[0][kind], made[1][kind]];
                let led = o.add(o.scale(with, GUIDANCE[kind])?, o.scale(without, 1.0 - GUIDANCE[kind])?)?;
                o.reshape(led, [1, all])
            };
            o.concat(&[guided(0, of_picture)?, guided(1, of_sound)?], 1)
        })
        .await?;
    req.readback(&made).await?.to_f32()
}

/// Rows of numbers as columns.
fn turned(rows: &[f32], width: usize) -> Vec<f32> {
    let count = rows.len() / width;
    (0..width).flat_map(|c| (0..count).map(move |r| rows[r * width + c])).collect()
}

/// Left and right at 44.1 kHz, as long as the picture.
async fn heard(req: &mut Request<'_>, clip: Rows, rows: &[f32]) -> Result<[Vec<f32>; 2]> {
    let mut sides = [Vec::new(), Vec::new()];
    for from in (0..clip.sound).step_by(SOUNDS.0) {
        let to = (from + SOUNDS.0).min(clip.sound);
        let (first, last) = (from.saturating_sub(SOUNDS.1), (to + SOUNDS.1).min(clip.sound));
        let part = turned(&rows[first * sound::CHANNELS..last * sound::CHANNELS], sound::CHANNELS);
        let part = req.import(HostTensor::from_f32(&part, [1, sound::CHANNELS, last - first])?).await?;
        let made = req.compute(&part, |ops, x| sound::decode(&ops.slot(AUDIO_VAE)?, x)).await?;
        let made = req.readback(&made).await?.to_f32()?;
        let each = made.len() / 2;
        for (side, all) in sides.iter_mut().enumerate() {
            let at = side * each + (from - first) * sound::HOP;
            all.extend_from_slice(&made[at..at + (to - from) * sound::HOP]);
        }
    }
    let length = clip.pictures() * SAMPLE_RATE as usize * FPS.1 as usize / FPS.0 as usize;
    let fitted = |side: &Vec<f32>| -> Result<Vec<f32>> {
        let (mut made, _) = resample_waveform(side, 1, sound::RATE, SAMPLE_RATE, ResampleWindow::Kaiser { beta: KAISER_DEFAULT_BETA }).map_err(wrong)?;
        made.resize(length, 0.0);
        Ok(made)
    };
    Ok([fitted(&sides[0])?, fitted(&sides[1])?])
}

async fn shown(req: &mut Request<'_>, clip: Rows, rows: &[f32], [left, right]: &[Vec<f32>; 2], seed: u64) -> Result<Video> {
    let c: DecoderConfig = req.config(VAE)?;
    let [frames, lines, columns] = clip.picture;
    let mut latents = turned(rows, picture::CHANNELS);
    for (channel, x) in latents.chunks_exact_mut(frames * lines * columns).enumerate() {
        x.iter_mut().for_each(|x| *x = *x * picture::SPREAD[channel] + picture::MEAN[channel]);
    }
    let (width, height) = (columns * PIXELS, lines * PIXELS);
    let plan = TiledVaePlan {
        pix_h: height,
        pix_w: width,
        out_channels: 3,
        spatial_ratio: PIXELS,
        tile_size_px: Some(TILE.0),
        min_overlap_px: TILE.1,
        blend_mode: SpatialBlendMode::EndpointRamp,
        tile_batch_size: 1,
        temporal: Some(CausalTemporalDecodePlan::first_frame_alone(frames, WINDOW.0, WINDOW.1, FRAMES).map_err(wrong)?),
        pixel_mean: [0.5; 3],
        pixel_std: [0.5; 3],
    };
    let memory = TiledVaeOomPolicy {
        full_batch_working_set_bytes: 4 << 30,
        min_free_vram_bytes: 2 << 30,
        retain_ephemera_headroom_bytes: DEFAULT_RETAIN_EPHEMERA_HEADROOM_BYTES,
        allow_tile_halving: true,
        min_tile_px: 256,
        max_retries: 4,
        ..TiledVaeOomPolicy::default()
    };
    let path = resolve_work_dir(req)?.join("magi-2.mp4");
    let mut file = Mp4StreamWriterConfig::new(&path, width as u32, height as u32).with_fps_rational(FPS.0, FPS.1).with_color_range(VideoColorRange::Limited).for_keeping();
    file.audio = Mp4AudioConfig { sample_rate: SAMPLE_RATE, ..Mp4AudioConfig::default() };
    let sink = DistributedMp4Sink::new(file).with_audio(Some((left, right)));
    decode_tiled_distributed_to_mp4(
        req,
        Some(plan),
        Some(memory),
        true,
        DType::Bf16,
        Some((&latents, [1, picture::CHANNELS, frames, lines, columns])),
        Some(sink),
        &mut (),
        |()| Ok(()),
        |(), frames| Ok(frames),
        async |req, (), tile, shape| {
            let tile = req.import(HostTensor::from_f32_as(tile, shape.to_vec(), DType::Bf16)?).await?;
            let made = req.compute(&tile, |ops, x| picture::decode(&ops.slot(VAE)?, &c, x)).await?;
            req.readback(&made).await
        },
    )
    .await?;
    let bytes = std::fs::read(&path).map_err(wrong)?;
    emit_mp4_video(req, bytes, width as u32, height as u32, clip.pictures() as u32, f64::from(FPS.0) / f64::from(FPS.1), Some(FPS), true, seed, BTreeMap::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// By the maker's `FlowUniPCMultistepScheduler.set_timesteps(100, shift=7.0)`.
    #[test]
    fn the_schedule_is_the_makers() {
        let (left, told) = schedule();
        assert_eq!((left.len(), told.len()), (101, 100));
        for (at, want) in [(0, 0.999_856_9), (50, 0.874_78), (99, 0.066_0)] {
            assert!((left[at] - want).abs() < 2e-3, "{at}: {}", left[at]);
        }
        assert!(told.iter().zip(&left).all(|(t, l)| t <= l && l - t < 1e-3 + 1e-6));
    }

    /// The maker's own sampler gives these numbers for the same velocity, which bends: with a straight one every solver agrees.
    #[test]
    fn samples_as_the_maker_does() {
        use strassen::author::sampler::{UniPcState, step_unipc_f32};
        let (left, told) = schedule();
        let sampler = Sampler::new(SamplerKind::UniPc { order: 2, bh2: true }, Grid::sigmas(left, SigmaSpace::Flow).unwrap(), PredictionKind::Velocity).unwrap();
        let mut state = UniPcState::with_variant(2, true).unwrap();
        let mut x = [-1.7_f32, -0.6, 0.05, 0.4, 1.1, 2.3];
        for (step, told) in sampler.steps().zip(told) {
            let v = x.map(|x| (2.0 * x).sin() + 0.5 * (3.0 * x * told).cos() - 0.3 * x);
            step_unipc_f32(&mut x, &v, step, &mut state).unwrap();
        }
        let maker = [-3.013291, -0.347141, -0.232552, -0.155655, 0.477777, 3.389678];
        assert!(x.iter().zip(maker).all(|(ours, maker)| (ours - maker).abs() < 1e-4), "{x:?}");
    }
}
