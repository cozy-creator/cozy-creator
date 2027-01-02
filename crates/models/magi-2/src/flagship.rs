//! The Flagship: a video with sound from text, as the maker's `Magi2Pipeline.generate` makes it (`inference/pipeline/pipeline.py`). Sixteen of
//! Euler's steps without guidance, the picture and the sound each on a schedule of its own.

use cozy_model_catalog::models::magi_2::GenerateInput;
use strassen::prelude::*;
use strassen::toolkit::noise::TorchCpuRng;

use crate::config::TransformerConfig;
use crate::generate::{FPS, heard, shown, turned, wrong};
use crate::model::{Branch, transformer};
use crate::package::{AUDIO_VAE, Plan, TEXT_ENCODER, TRANSFORMER};
use crate::positions::Rows;
use crate::{caption, picture, sound};

pub const STEPS: usize = 16;
/// Of the picture and of the sound.
const SHIFTS: [f32; 2] = [7.0, 3.0];
const MAX_WORDS: u32 = 16_384;
/// The maker reads the words after this block of Qwen3.5's 64, counted from 0, without the norm at its end (`hidden_states[-3]`).
const READ_AFTER: u32 = 61;
/// What stands before the prompt in the message to Qwen3.5, word for word: another text or a translation gives other features. The tokenizer
/// reads the line break apart.
pub const BEFORE: [&str; 2] = [
    "<|im_start|>user\n以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\naudio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n请结合参考素材理解后面的 User Prompt。\n\nUser Prompt:",
    "\n",
];
/// The tokens of [`BEFORE`].
const TOKENS_BEFORE: u32 = 63;

#[entrypoint(package = "_/magi-2")]
async fn generate(req: &mut Request<'_>, input: GenerateInput) -> AuthorResult<Video> {
    let plan = req.prepared::<Plan>().ok_or_else(|| wrong("it wasn't prepared"))?;
    let Plan { clip, seed } = *plan;
    req.set_output_meta("prompt", serde_json::json!(input.prompt.text.trim()));
    req.stage("reading the prompt");
    let words = words(req, &input.prompt.text).await?;
    req.stage("denoising");
    let made = denoised(req, clip, words, seed).await?;
    req.stage("decoding");
    let (picture, sound) = made.split_at(clip.by_kind()[0] * picture::CHANNELS);
    let sound = with_each_other(req, sound).await?;
    let sound = heard(req, clip, sound, sound::FLAGSHIP).await?;
    shown(req, clip, picture, &sound, seed).await
}

/// `[1, words, 5120]`
pub async fn words<'r>(req: &mut Request<'r>, prompt: &str) -> Result<Tensor<'r>> {
    let text = caption::markdown(prompt);
    let spec = TextEncode::raw(&qwen_lm::qwen3_5::MODEL, &text).with_before(&BEFORE).with_taps(Taps::layers([READ_AFTER], LayerPack::Concat)).with_special(false, true);
    Ok(req.encode_text(TEXT_ENCODER, &spec.with_max_tokens(TOKENS_BEFORE + MAX_WORDS).with_overflow(Overflow::Fail).with_inputs_whole()).await?.hidden)
}

/// How much noise is left before each step and after the last.
pub(crate) fn schedule(shift: f32) -> Vec<f32> {
    (0..=STEPS).map(|i| 1.0 - i as f32 / STEPS as f32).map(|t| shift * t / (1.0 + (shift - 1.0) * t)).collect()
}

/// A step is as long as the picture's. The sound's are so many times that.
fn by_picture(left: &[f32], sound_left: &[f32]) -> Vec<f32> {
    left.windows(2).zip(sound_left.windows(2)).map(|(p, s)| (s[0] - s[1]) / (p[0] - p[1])).collect()
}

/// The maker draws picture and sound from streams of their own, each from a seed made of the request's.
pub(crate) fn noise(seed: u64, stream: &str, count: usize) -> Vec<f32> {
    let digest = tensorfs::sha256::digest(format!("{seed}:{stream}").as_bytes());
    let first = u64::from_le_bytes(digest[..8].try_into().expect("32 bytes"));
    TorchCpuRng::manual_seed(first & ((1 << 63) - 1)).randn_f32(count)
}

/// Picture, then sound, row after row.
pub async fn denoised<'r>(req: &mut Request<'r>, clip: Rows, words: Tensor<'r>, seed: u64) -> Result<Vec<f32>> {
    let c: TransformerConfig = req.config(TRANSFORMER)?;
    let [pictures, sounds, _] = clip.by_kind();
    let (of_picture, of_sound) = (pictures * c.channels[0], sounds * c.channels[1]);
    let rows = Rows { text: words.shape()[1], ..clip };
    let mut inputs = vec![words];
    for table in rows.flagship_turns(FPS.0 as f32 / FPS.1 as f32, c.width / c.heads())? {
        inputs.push(req.import(table).await?);
    }
    // The maker draws the picture's channel by channel, the sound's row by row.
    let mut x = turned(&noise(seed, "base_video", of_picture), pictures);
    x.extend(noise(seed, "base_audio", of_sound));
    let x = req.import(HostTensor::from_f32(&x, [1, of_picture + of_sound])?).await?;
    let [left, sound_left] = SHIFTS.map(schedule);
    let sampler = Sampler::new(SamplerKind::Euler, Grid::sigmas(left.clone(), SigmaSpace::Flow)?, PredictionKind::Velocity)?;
    let sampler = sampler.with_table("picture", left[..STEPS].to_vec())?.with_table("sound", sound_left[..STEPS].to_vec())?.with_table("by picture", by_picture(&left, &sound_left))?;
    let made = req
        .sample(x, &sampler, &inputs, |ops, x, step, i| {
            let o = ops.slot(TRANSFORMER)?;
            let heads = Attn { approx: if std::env::var_os("SPARSE").is_some() { Approx::sol_block_sparse(sounds + rows.text, 1.0).with_extra_tokens(256).exact_at_end() } else { Approx::Exact }, ..Attn::new(c.heads(), c.kv_heads, c.head_dim) };
            let picture = o.reshape(o.slice(x, 1, 0, of_picture)?, [1, pictures, c.channels[0]])?;
            let sound = o.reshape(o.slice(x, 1, of_picture, of_sound)?, [1, sounds, c.channels[1]])?;
            let text = o.reshape(o.cast(i[0], DType::F32)?, [1, rows.text, c.channels[2]])?;
            let noise = [o.reshape(step.table("picture")?, [1])?, o.reshape(step.table("sound")?, [1])?];
            let made = transformer(&o, &c, &[Branch { given: [picture, sound, text], turns: [i[1], i[2]], rows }], noise, |b, q, kv, sinks| b.attention_with_sinks(q, kv, sinks, &heads))?;
            let [picture, sound] = made[0];
            let sound = o.scale_by(sound, o.reshape(step.table("by picture")?, [1])?)?;
            o.concat(&[o.reshape(picture, [1, of_picture])?, o.reshape(sound, [1, of_sound])?], 1)
        })
        .await?;
    req.readback(&made).await?.to_f32()
}

/// The sound's latents with their mean and spread put back, after the decoder's transformer, channel by channel.
async fn with_each_other(req: &mut Request<'_>, rows: &[f32]) -> Result<Vec<f32>> {
    let count = rows.len() / sound::CHANNELS;
    let rows: Vec<f32> = rows.iter().enumerate().map(|(i, x)| x * sound::SPREAD[i % sound::CHANNELS] + sound::MEAN[i % sound::CHANNELS]).collect();
    let mut inputs = vec![req.import(HostTensor::from_f32(&rows, [1, count, sound::CHANNELS])?).await?];
    for table in sound::turns(count)? {
        inputs.push(req.import(table).await?);
    }
    let made = req.compute(&inputs, |ops, x| sound::before(&ops.slot(AUDIO_VAE)?, x[0], [x[1], x[2]])).await?;
    Ok(turned(&req.readback(&made).await?.to_f32()?, sound::CHANNELS))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(ours: &[f32], makers: &[f32]) -> bool {
        ours.len() == makers.len() && ours.iter().zip(makers).all(|(a, b)| (a - b).abs() < 1e-6)
    }

    /// By the maker's `denoise` and `sample_noise`.
    #[test]
    fn the_schedules_and_the_noise_are_the_makers() {
        let [picture, sound] = SHIFTS.map(schedule);
        assert!(near(&picture[..4], &[1.0, 0.990_566, 0.98, 0.968_085_1]) && near(&picture[13..], &[0.617_647_05, 0.5, 0.318_181_8, 0.0]), "{picture:?}");
        assert!(near(&sound[..4], &[1.0, 0.978_260_9, 0.954_545_44, 0.928_571_4]) && near(&sound[13..], &[0.409_090_9, 0.3, 0.166_666_67, 0.0]), "{sound:?}");
        assert!(near(&noise(42, "base_video", 48 * 3 * 4 * 6)[..4], &[0.823_049_07, 0.854_747_2, 1.808_066_6, -0.252_685]));
        assert!(near(&noise(42, "base_audio", 16 * 64)[..4], &[-1.313_187_4, 1.208_873_3, 0.340_790_06, 0.489_781_35]));
    }

    /// The maker's `denoise` gives these numbers for the same velocity, which bends: with a straight one every schedule agrees.
    #[test]
    fn steps_as_the_maker_does() {
        let [left, sound_left] = SHIFTS.map(schedule);
        let of = |x: &mut [f32], told: f32, by: f32| x.iter_mut().for_each(|x| *x += by * ((2.0 * *x).sin() + 0.5 * (3.0 * *x * told).cos() - 0.3 * *x));
        let (mut picture, mut sound) = ([0.823_049, 0.854_747, 1.808_067, -0.252_685, 0.675_489], [-1.313_187, 1.208_873, 0.340_79, 0.489_781, 0.093_311]);
        for (step, by) in by_picture(&left, &sound_left).into_iter().enumerate() {
            let long = left[step + 1] - left[step];
            of(&mut picture, left[step], long);
            of(&mut sound, sound_left[step], long * by);
        }
        let as_near = |ours: &[f32], makers: &[f32]| ours.iter().zip(makers).all(|(a, b)| (a - b).abs() < 2e-5);
        assert!(as_near(&picture, &[-0.019_367, 0.011_596, 3.461_849, -0.283_989, -0.112_43]), "{picture:?}");
        assert!(as_near(&sound, &[-0.745_732, 1.229_995, -0.186_959, -0.148_568, -0.233_696]), "{sound:?}");
    }
}
