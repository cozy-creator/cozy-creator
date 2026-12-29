//! A video with sound from text, as the makers' `DistilledPipeline` makes it: eight steps at half the size, the latents doubled
//! in height and width, three steps at the full size. Picture and sound are refined together in all of them.

use std::collections::BTreeMap;

use cozy_model_catalog::models::ltx_2_5::GenerateInput;
use strassen::prelude::*;
use strassen_media::MediaError;
use strassen_media::fit::FrameFit;
use strassen_media::mux::{Mp4AudioConfig, Mp4StreamWriterConfig, VideoColorRange};
use strassen_media::tiling::CausalTemporalDecodePlan;
use strassen_media::video::decode_video_file_resampled_rgb8;
use strassen_model::tiled_vae::{DEFAULT_RETAIN_EPHEMERA_HEADROOM_BYTES, DistributedMp4Sink, SpatialBlendMode, TiledVaeOomPolicy, TiledVaePlan, decode_tiled_distributed_to_mp4};
use strassen_model::{emit_mp4_video, resolve_work_dir};

use crate::config::{ConnectorsConfig, FRAMES, LATENT_CHANNELS, PIXELS, TransformerConfig};
use crate::model::{Part, Side, TEXT_ROWS, connectors, transformer};
use crate::package::{AUDIO_VAE, CONNECTORS, Clip, GUIDE_SCALE, Guide, Plan, TEXT_ENCODER, TRANSFORMER, UPSAMPLER, VAE, VOCODER, VideoVae, Voices};
use crate::positions::{Place, Tables, audio_places, video_places};
use crate::sound::{self, SpectrogramConfig};
use crate::video_vae::{self, UpsamplerConfig};

pub const FPS: usize = 24;
/// How much noise is left before each step, and after the last.
const HALF_SIZE: [f32; 9] = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0];
const FULL_SIZE: [f32; 4] = [0.909375, 0.725, 0.421875, 0.0];
const STEPS: usize = HALF_SIZE.len() + FULL_SIZE.len() - 2;

/// The decoder's tiles: pixels along the side and how many of them two tiles share; latent frames that each adds and shares.
const TILE: (usize, usize) = (768, 64);
const WINDOW: (usize, usize) = (7, 3);

#[entrypoint(package = "_/ltx-2.5")]
async fn generate(req: &mut Request<'_>, input: GenerateInput) -> AuthorResult<Video> {
    let plan = req.prepared::<Plan>().ok_or_else(|| wrong("it wasn't prepared"))?;
    let (full, seed) = (plan.clip, plan.seed);
    let half = Clip { rows: full.rows / 2, columns: full.columns / 2, ..full };

    let text = read(req, &input.prompt.text).await?;
    let guide = match &plan.guide {
        Some(guide) => Some(followed(req, half, guide).await?),
        None => None,
    };
    req.stage("denoising");
    // One row of random numbers for the noise that both sizes begin with, and one for each size's steps.
    let mut noise = NoiseStream::new(Rng::TorchCpu, seed, 0);
    let small = refined(req, &text, half, None, guide.as_ref(), false, &HALF_SIZE, 0, &mut noise, seed.wrapping_add(10_000)).await?;
    drop(guide);
    let larger = doubled(req, half, &small).await?;
    drop(small);
    let made = refined(req, &text, full, Some(larger), None, plan.guide.is_some(), &FULL_SIZE, HALF_SIZE.len() - 1, &mut noise, seed.wrapping_add(20_000)).await?;
    drop(text);

    req.stage("decoding");
    let sound = heard(req, full, &made).await?;
    shown(req, full, &made, &sound, seed).await
}

fn wrong(why: impl std::fmt::Display) -> AuthorError {
    AuthorError::InvalidOp { op: "ltx-2.5".into(), detail: why.to_string() }
}

/// Text for picture and for sound, `[1, TEXT_ROWS, width]` each.
async fn read<'r>(req: &mut Request<'r>, prompt: &str) -> Result<Vec<Tensor<'r>>> {
    req.stage("reading the prompt");
    let c: ConnectorsConfig = req.config(CONNECTORS)?;
    let kernel = req.dense_attention();
    // As the makers' tokenizer has it: stripped, its first word is `<bos>`, and words with a meaning of their own keep it.
    let prompt = prompt.trim();
    let text = if prompt.starts_with("<bos>") { prompt.to_owned() } else { format!("<bos>{prompt}") };
    let spec = TextEncode::raw(&gemma_lm::MODEL, &text)
        .with_taps(gemma_lm::all_hidden_states(c.text_states - 1, LayerPack::Stack))
        .with_special(false, true)
        .with_max_tokens(TEXT_ROWS as u32);
    let encoded = req.encode_text(TEXT_ENCODER, &spec).await?;
    let mut inputs = vec![encoded.hidden];
    let places: Vec<f32> = (0..TEXT_ROWS).map(|row| row as f32).collect();
    let tables = [Tables::along_one_axis(&places, c.longest, c.rope_theta, c.video)?, Tables::along_one_axis(&places, c.longest, c.rope_theta, c.audio)?];
    for table in tables.iter().flat_map(Tables::inputs) {
        inputs.push(req.import(table.clone()).await?);
    }
    req.compute_many(&inputs, |ops, x| {
        let (o, mut rest) = (ops.slot(CONNECTORS)?, x[1..].iter().copied());
        let turns = [tables[0].on_card(&o, &mut rest, true)?, tables[1].on_card(&o, &mut rest, true)?];
        Ok(connectors(&o, &c, x[0], turns, &kernel)?.to_vec())
    })
    .await
}

/// What the transformer reads of a guide clip.
struct Followed<'r> {
    /// `[1, tokens, 128]`
    latents: Tensor<'r>,
    places: Vec<Place>,
}

/// A guide clip as tokens that follow the video's own. As the makers do it, it's as much smaller than the first video as its
/// adapter was trained on, lies on the same places, and only the first size reads it.
async fn followed<'r>(req: &mut Request<'r>, clip: Clip, guide: &Guide) -> Result<Followed<'r>> {
    req.stage("reading the guide clip");
    let scale = *req.host_resource::<usize>(GUIDE_SCALE).ok_or_else(|| wrong("its guide adapter didn't come"))?;
    let (rows, columns) = (clip.rows / scale, clip.columns / scale);
    if rows * scale != clip.rows || columns * scale != clip.columns {
        let side = 2 * PIXELS * scale;
        return Err(wrong(format!("this adapter wants a guide clip {scale} times smaller, so the video's sides have to be multiples of {side}; ask for another size or shape")));
    }
    let (width, height) = (columns * PIXELS, rows * PIXELS);
    let found = decode_video_file_resampled_rgb8(&guide.path, FPS as u32, 0.0, clip.pictures(), None, FrameFit::CoverNearestFour, |_, _| Ok::<_, MediaError>((width as u32, height as u32))).map_err(wrong)?;
    // A shorter clip guides the beginning. One frame, then eight at a time.
    let frames = found.num_frames.checked_sub(1).ok_or_else(|| wrong("the guide clip has no frames"))? / FRAMES + 1;
    let pictures = (frames - 1) * FRAMES + 1;
    let rgb = &found.rgb_frames[..pictures * width * height * 3];
    let kept = match guide.thin {
        true => {
            let encoded_from: Vec<_> = (0..frames).map(|frame| if frame == 0 { 0..1 } else { FRAMES * (frame - 1) + 1..FRAMES * frame + 1 }).collect();
            thin_clip(&ClipGrid { rows, columns, encoded_from: &encoded_from }, rgb, width, height)?
        }
        false => KeptTokens::all(frames * rows * columns),
    };

    let VideoVae { encoder, .. } = req.config(VAE)?;
    let [mean, spread] = statistics(req, VAE).await?;
    let values: Vec<f32> = rgb.iter().map(|value| f32::from(*value) / 127.5 - 1.0).collect();
    let video = req.import(HostTensor::from_f32_as(&values, [1, pictures, height, width, 3], DType::Bf16)?).await?;
    let made = req.compute(&video, |ops, x| {
        let made = video_vae::encode(&ops.slot(VAE)?, &encoder, x)?;
        ops.reshape(made, [1, frames * rows * columns, LATENT_CHANNELS])
    });
    let mut latents = req.readback(&made.await?).await?.to_f32()?;
    for row in latents.chunks_mut(LATENT_CHANNELS) {
        row.iter_mut().zip(&mean).zip(&spread).for_each(|((x, m), s)| *x = (*x - m) / s);
    }
    let latents = kept.rows(&latents, LATENT_CHANNELS)?;
    let places = kept.rows(&video_places(frames, rows, columns, FPS as f64, scale), 1)?;
    tracing::info!(kept = kept.len(), of = kept.of(), scale, "LTX 2.5 reads a guide clip");
    Ok(Followed { latents: req.import(HostTensor::from_f32(&latents, [1, kept.len(), LATENT_CHANNELS])?).await?, places })
}

/// The latents of picture and sound, `[1, tokens + sounds, 128]`, after the steps through `noises`: from nothing, or from `start`
/// with noise put on it. A `guide` is read in every step as it is, at time 0. `bare` takes the transformer without any adapter, as
/// the makers do it for the full size after a guide.
#[allow(clippy::too_many_arguments)]
async fn refined<'r>(req: &mut Request<'r>, text: &[Tensor<'r>], clip: Clip, start: Option<Tensor<'r>>, guide: Option<&Followed<'r>>, bare: bool, noises: &[f32], done: usize, noise: &mut NoiseStream, seed: u64) -> Result<Tensor<'r>> {
    let c: TransformerConfig = req.config(TRANSFORMER)?;
    let kernel = req.dense_attention();
    let (tokens, sounds) = (clip.tokens(), clip.sounds);
    let drawn = req.noise(&noise.next(&[1, tokens + sounds, LATENT_CHANNELS], DType::F32))?;
    let x = match start {
        None => drawn,
        Some(start) => req.compute(&(&start, &drawn), |ops, (made, drawn)| ops.add(ops.scale(made, 1.0 - noises[0])?, ops.scale(drawn, noises[0])?)).await?,
    };

    let mut places = video_places(clip.frames, clip.rows, clip.columns, FPS as f64, 1);
    let behind = guide.map_or(0, |guide| guide.places.len());
    places.extend(guide.iter().flat_map(|guide| &guide.places));
    let times: Vec<f32> = places.iter().map(|place| place[0]).collect();
    let of_sound = Tables::along_one_axis(&audio_places(sounds), c.longest[0], c.rope_theta, c.audio)?;
    let of_times = Tables::along_one_axis(&times, c.longest[0], c.rope_theta, c.audio)?;
    let of_places = Tables::of_video(&places, c.longest, c.rope_theta, c.video)?;
    let mut inputs = vec![text[0].clone(), text[1].clone()];
    for table in [&of_sound, &of_times, &of_places].into_iter().flat_map(Tables::inputs) {
        inputs.push(req.import(table.clone()).await?);
    }

    inputs.extend(guide.map(|guide| guide.latents.clone()));
    let stripes = req.memory_phase(MemoryPhase::PreDenoise { rows: tokens + behind, ffn_dim: 4 * c.video.width() }).ffn_row_stripes;
    let no_adapters = req.adapter_set(TRANSFORMER, &[])?;

    let grid = Grid::sigmas(noises.to_vec(), SigmaSpace::Flow)?;
    let sampler = Sampler::new(SamplerKind::EulerAncestral { eta: 1.0 }, grid, PredictionKind::Velocity)?
        .with_noise(NoiseStream::new(Rng::TorchCpu, seed, 0))
        .with_step_window(done, STEPS)?;
    let one = [Part { tokens: sounds, noise: 1.0 }];
    let parts = [Part { tokens, noise: 1.0 }, Part { tokens: behind, noise: 0.0 }];
    let parts = if behind > 0 { &parts[..] } else { &parts[..1] };
    req.sample(x, &sampler, &inputs, |ops, x, step, i| {
        let o = if bare { ops.slot_with(TRANSFORMER, &no_adapters)? } else { ops.slot(TRANSFORMER)? };
        let x = o.cast(x, DType::Bf16)?;
        let mut rest = i[2..].iter().copied();
        // In parts, each takes its rows when it needs them.
        let sound = of_sound.on_card(&o, &mut rest, true)?;
        let time_turns = of_times.on_card(&o, &mut rest, stripes < 2)?;
        let turns = of_places.on_card(&o, &mut rest, stripes < 2)?;
        let own = o.slice(x, 1, 0, tokens)?;
        let latents = match rest.next() {
            Some(guide) => o.concat(&[own, o.cast(guide, DType::Bf16)?], 1)?,
            None => own,
        };
        let video = Side { latents, text: i[0], parts, turns, time_turns };
        let audio = Side { latents: o.slice(x, 1, tokens, sounds)?, text: i[1], parts: &one, turns: sound, time_turns: sound };
        let noise = o.reshape(step.sigma(), [1])?;
        let [picture, sound] = transformer(&o, &c, [video, audio], noise, clip.rows * clip.columns, &kernel, stripes)?;
        o.concat(&[if behind > 0 { o.slice(picture, 1, 0, tokens)? } else { picture }, sound], 1)
    })
    .await
}

/// Mean and spread of each channel of `slot`'s latents, `[1, 128]` each. The transformer's have mean 0 and spread 1.
async fn statistics(req: &mut Request<'_>, slot: &str) -> Result<[Vec<f32>; 2]> {
    let both = req.compute_many(&(), |ops, ()| {
        let o = ops.slot(slot)?;
        ["latents_mean", "latents_std"].into_iter().map(|name| o.reshape(o.weight_tensor_cast(name, &[LATENT_CHANNELS], DType::F32)?, [1, LATENT_CHANNELS])).collect()
    });
    let both = both.await?;
    Ok([req.readback(&both[0]).await?.to_f32()?, req.readback(&both[1]).await?.to_f32()?])
}

/// `x * scale + shift` by channel, `x` being `[1, rows, 128]`.
fn by_channel<'g>(ops: &Ops<'g>, x: Value<'g>, scale: Value<'g>, shift: Value<'g>) -> Result<Value<'g>> {
    let shape = ops.shape(x)?;
    let wide = |v| ops.expand(ops.reshape(v, [1, 1, LATENT_CHANNELS])?, &shape);
    ops.add(ops.mul(x, wide(scale)?)?, wide(shift)?)
}

/// Rows of tokens as `[1, 128, frames, rows, columns]`, and back.
fn as_picture<'g>(ops: &Ops<'g>, tokens: Value<'g>, clip: Clip) -> Result<Value<'g>> {
    ops.permute(ops.reshape(tokens, [1, clip.frames, clip.rows, clip.columns, LATENT_CHANNELS])?, &[0, 4, 1, 2, 3])
}

async fn doubled<'r>(req: &mut Request<'r>, clip: Clip, made: &Tensor<'r>) -> Result<Tensor<'r>> {
    let c: UpsamplerConfig = req.config(UPSAMPLER)?;
    let [mean, spread] = statistics(req, VAE).await?;
    let back: Vec<f32> = spread.iter().map(|s| 1.0 / s).collect();
    let away: Vec<f32> = mean.iter().zip(&spread).map(|(m, s)| -m / s).collect();
    let mut inputs = vec![made.clone()];
    for numbers in [&spread, &mean, &back, &away] {
        inputs.push(req.import(HostTensor::from_f32(numbers, [1, LATENT_CHANNELS])?).await?);
    }
    req.compute(&inputs, |ops, x| {
        let tokens = clip.tokens();
        let own = by_channel(ops, ops.slice(x[0], 1, 0, tokens)?, x[1], x[2])?;
        let own = as_picture(ops, ops.cast(own, DType::Bf16)?, clip)?;
        let larger = video_vae::double(&ops.slot(UPSAMPLER)?, c.channels, c.blocks, own)?;
        let rows = ops.reshape(ops.permute(larger, &[0, 2, 3, 4, 1])?, [1, 4 * tokens, LATENT_CHANNELS])?;
        let video = by_channel(ops, ops.cast(rows, DType::F32)?, x[3], x[4])?;
        ops.concat(&[video, ops.slice(x[0], 1, tokens, clip.sounds)?], 1)
    })
    .await
}

/// Left and right at 48 kHz, as long as the picture.
async fn heard<'r>(req: &mut Request<'r>, clip: Clip, made: &Tensor<'r>) -> Result<[Vec<f32>; 2]> {
    let c: SpectrogramConfig = req.config(AUDIO_VAE)?;
    let Voices { first, second } = req.config(VOCODER)?;
    let [mean, spread] = statistics(req, AUDIO_VAE).await?;
    let mut inputs = vec![made.clone()];
    for numbers in [&spread, &mean] {
        inputs.push(req.import(HostTensor::from_f32(numbers, [1, LATENT_CHANNELS])?).await?);
    }
    let low = req
        .compute(&inputs, |ops, x| {
            let own = by_channel(ops, ops.slice(x[0], 1, clip.tokens(), clip.sounds)?, x[1], x[2])?;
            let bands = LATENT_CHANNELS / sound::LATENTS;
            let own = ops.permute(ops.reshape(own, [1, clip.sounds, sound::LATENTS, bands])?, &[0, 2, 1, 3])?;
            let made = sound::spectrogram(&ops.slot(AUDIO_VAE)?, &c, own)?;
            let frames = ops.shape(made)?[2];
            let made = ops.reshape(ops.permute(made, &[0, 1, 3, 2])?, [1, sound::STEREO * sound::BANDS, frames])?;
            sound::voice(&ops.slot(VOCODER)?.sub("vocoder"), &first, made)
        })
        .await?;
    let of_low = req
        .compute_many(&low, |ops, x| {
            let o = ops.slot(VOCODER)?;
            let samples = ops.shape(x)?[2];
            Ok(vec![sound::waves(&o, o.reshape(x, [sound::STEREO, 1, samples])?)?, sound::filters(&o)?])
        })
        .await?;
    let bands = sound::bands(&req.readback(&of_low[0]).await?.to_f32()?, &req.readback(&of_low[1]).await?.to_f32()?);
    let columns = sound::STEREO * sound::BANDS;
    let bands = req.import(HostTensor::from_f32(&bands, [1, columns, bands.len() / columns])?).await?;
    let added = req.compute(&bands, |ops, x| sound::voice(&ops.slot(VOCODER)?.sub("bwe_generator"), &second, x)).await?;
    let (low, added) = (req.readback(&low).await?.to_f32()?, req.readback(&added).await?.to_f32()?);
    let length = clip.pictures() * sound::SAMPLE_RATE / FPS;
    let side = |side: usize| {
        let part = |all: &[f32]| all.len() / 2 * side..all.len() / 2 * (side + 1);
        let mut whole = sound::at_full_rate(&low[part(&low)], &added[part(&added)]);
        whole.resize(length, 0.0);
        whole
    };
    Ok([side(0), side(1)])
}

async fn shown<'r>(req: &mut Request<'r>, clip: Clip, made: &Tensor<'r>, [left, right]: &[Vec<f32>; 2], seed: u64) -> Result<Video> {
    let VideoVae { decoder: c, .. } = req.config(VAE)?;
    let [mean, spread] = statistics(req, VAE).await?;
    let mut inputs = vec![made.clone()];
    for numbers in [&spread, &mean] {
        inputs.push(req.import(HostTensor::from_f32(numbers, [1, LATENT_CHANNELS])?).await?);
    }
    let own = req.compute(&inputs, |ops, x| as_picture(ops, by_channel(ops, ops.slice(x[0], 1, 0, clip.tokens())?, x[1], x[2])?, clip)).await?;
    let latents = req.readback(&own).await?.to_f32()?;
    drop((own, inputs));

    let (width, height) = clip.size();
    let plan = TiledVaePlan {
        pix_h: height,
        pix_w: width,
        out_channels: 3,
        spatial_ratio: PIXELS,
        tile_size_px: Some(TILE.0),
        min_overlap_px: TILE.1,
        blend_mode: SpatialBlendMode::EndpointRamp,
        tile_batch_size: 1,
        temporal: Some(CausalTemporalDecodePlan::first_frame_alone(clip.frames, WINDOW.0, WINDOW.1, FRAMES).map_err(wrong)?),
        pixel_mean: [0.5; 3],
        pixel_std: [0.5; 3],
    };
    let memory = TiledVaeOomPolicy {
        full_batch_working_set_bytes: 8 << 30,
        min_free_vram_bytes: 3 << 30,
        retain_ephemera_headroom_bytes: DEFAULT_RETAIN_EPHEMERA_HEADROOM_BYTES,
        allow_tile_halving: true,
        min_tile_px: 256,
        max_retries: 4,
        ..TiledVaeOomPolicy::default()
    };
    let path = resolve_work_dir(req)?.join("ltx-2.5.mp4");
    let mut file = Mp4StreamWriterConfig::new(&path, width as u32, height as u32).with_fps(FPS as u32).with_color_range(VideoColorRange::Limited).for_keeping();
    file.audio = Mp4AudioConfig { sample_rate: sound::SAMPLE_RATE as u32, ..Mp4AudioConfig::default() };
    let sink = DistributedMp4Sink::new(file).with_audio(Some((left, right)));
    let shape = [1, LATENT_CHANNELS, clip.frames, clip.rows, clip.columns];
    decode_tiled_distributed_to_mp4(
        req,
        Some(plan),
        Some(memory),
        true,
        DType::Bf16,
        Some((&latents, shape)),
        Some(sink),
        &mut (),
        |()| Ok(()),
        |(), frames| Ok(frames),
        async |req, (), tile, shape| {
            let tile = req.import(HostTensor::from_f32_as(tile, shape.to_vec(), DType::Bf16)?).await?;
            let made = req.compute(&tile, |ops, x| {
                let last = ops.permute(x, &[0, 2, 3, 4, 1])?;
                ops.permute(video_vae::decode(&ops.slot(VAE)?, &c, last)?, &[0, 4, 1, 2, 3])
            });
            let made = made.await?;
            req.readback(&made).await
        },
    )
    .await?;
    let bytes = std::fs::read(&path).map_err(wrong)?;
    emit_mp4_video(req, bytes, width as u32, height as u32, clip.pictures() as u32, FPS as f64, Some((FPS as u32, 1)), true, seed, BTreeMap::new())
}
