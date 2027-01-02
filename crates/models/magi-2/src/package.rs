//! What a request asks for, and which part of the checkpoint goes where.

use cozy_model_catalog::models::magi_2;
use cozy_model_catalog::models::magi_2_preview::{GenerateInput, SPEC};
use cozy_plugin_spec::PromptInput;
use serde::{Serialize, de::DeserializeOwned};
use strassen::DenoiseGeometry;
use strassen::adapter::ModelWorkload;
use strassen::prelude::DType;
use strassen_model::{
    BoundaryWirePolicy, EntrypointMountPlan, EntrypointPrepareHints, EntrypointSlotMount, ModelError, Result as ModelResult, SlotMountKind, TypedEntrypointPackage, TypedPrepareCtx, WeightSlots,
    slot_config_extractor,
};
use tensorfs::format::{COZY_ARCH_MAGI_2_DIT, COZY_ARCH_MAGI_2_PREVIEW_DIT, Component};

use crate::config::TransformerConfig;
use crate::flagship;
use crate::generate::{FPS, GENERATE_REGISTRATION, STEPS};
use crate::picture::{DecoderConfig, FRAMES, PIXELS};
use crate::positions::Rows;
use crate::sound;

pub(crate) const TRANSFORMER: &str = "transformer";
pub(crate) const TEXT_ENCODER: &str = "text_encoder";
pub(crate) const VAE: &str = "vae";
pub(crate) const AUDIO_VAE: &str = "audio_vae";
/// The maker's size at 16:9.
const PICTURE: f64 = 896.0 * 512.0;

/// The clip, without its words, and where its noise begins.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Plan {
    pub(crate) clip: Rows,
    pub(crate) seed: u64,
}

/// As the maker counts: 25 rows of sound a second, and a latent frame for every eight of them.
fn clip(seconds: f64, ratio: f64) -> Rows {
    let sound = (seconds * 25.0).round() as usize;
    let side = |pixels: f64| ((pixels / (2 * PIXELS) as f64).round() as usize).max(4) * 2;
    Rows { picture: [(sound - 1) / 8 + 1, side((PICTURE / ratio).sqrt()), side((PICTURE * ratio).sqrt())], sound, text: 0 }
}

/// The maker's sizes of the Flagship at 540p.
const SIZES: [[usize; 2]; 6] = [[896, 512], [512, 896], [832, 624], [624, 832], [720, 720], [1120, 480]];

/// As the maker counts for the Flagship: the first latent frame is one picture and each of the others four, so many that they last as long as
/// asked at least, and rows of sound for all of it. Other shapes than its own get the area of 16:9.
fn flagship_clip(seconds: f64, ratio: f64) -> Rows {
    let fps = f64::from(FPS.0) / f64::from(FPS.1);
    let pictures = seconds * fps;
    let pictures = if (pictures - pictures.round()).abs() <= 1e-6 { pictures.round() } else { pictures };
    let frames = ((pictures - 1.0) / FRAMES as f64).ceil().max(0.0) as usize + 1;
    let lasts = (1 + FRAMES * (frames - 1)) as f64 / fps;
    let sound = (lasts * f64::from(sound::FLAGSHIP.rate) / sound::FLAGSHIP.hop() as f64).ceil() as usize;
    let side = |pixels: f64| ((pixels / PIXELS as f64).round() as usize).max(8) * PIXELS;
    let own = SIZES.into_iter().find(|[width, height]| (*width as f64 / *height as f64 / ratio - 1.0).abs() < 0.05);
    let [width, height] = own.unwrap_or_else(|| [side((PICTURE * ratio).sqrt()), side((PICTURE / ratio).sqrt())]);
    Rows { picture: [frames, height / PIXELS, width / PIXELS], sound, text: 0 }
}

fn prepare(input: &GenerateInput, ctx: &TypedPrepareCtx<'_>) -> ModelResult<EntrypointPrepareHints> {
    let clip = clip(input.duration_s, input.aspect_ratio.as_ref().map_or(16.0 / 9.0, |ratio| ratio.ratio()));
    hints(&input.prompt, clip, input.seed, STEPS, 2, ctx)
}

fn prepare_flagship(input: &magi_2::GenerateInput, ctx: &TypedPrepareCtx<'_>) -> ModelResult<EntrypointPrepareHints> {
    let clip = flagship_clip(input.duration_s, input.aspect_ratio.as_ref().map_or(16.0 / 9.0, |ratio| ratio.ratio()));
    hints(&input.prompt, clip, input.seed, flagship::STEPS, 1, ctx)
}

/// `passes` go through the model in each step.
fn hints(prompt: &PromptInput, clip: Rows, seed: Option<u64>, steps: usize, passes: u32, ctx: &TypedPrepareCtx<'_>) -> ModelResult<EntrypointPrepareHints> {
    if prompt.text.trim().is_empty() {
        return Err(ModelError::InvalidInput("MAGI-2 needs a prompt".into()));
    }
    if !prompt.references.is_empty() {
        return Err(ModelError::InvalidInput("MAGI-2 makes videos from text alone so far, without pictures, clips or sounds in the prompt".into()));
    }
    let seed = seed.unwrap_or(42);
    let [_, lines, columns] = clip.picture;
    let (width, height, rows) = ((columns * PIXELS) as u32, (lines * PIXELS) as u32, clip.total() as u32);
    let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint);
    hints.geometry = Some(DenoiseGeometry::video(width, height, clip.pictures() as u32).with_sequence_tokens(rows, passes * rows).with_length_counts(true));
    hints.steps_hint = steps;
    hints.output_meta.width = width;
    hints.output_meta.height = height;
    hints.output_meta.seed = seed;
    hints.set_prepared_state(Plan { clip, seed });
    Ok(hints)
}

/// A part of the checkpoint by its architecture, with its config as it is, and its weights in `width` or as they're stored.
fn part<C: Serialize + DeserializeOwned + 'static>(name: &str, arch: &'static str, width: Option<fn(&str) -> DType>) -> EntrypointSlotMount {
    let read = |component: &Component| serde_json::from_value::<C>(serde_json::Value::Object(component.config.clone())).map_err(|e| e.to_string());
    slot(name, SlotMountKind::CheckpointComponent {
        preferred_components: vec![name.into()],
        expected_arch: Some(arch),
        allow_fallback_component: false,
        align_dense_float_to: width,
        key_filter: None,
        validate_config_json: None,
        extract_slot_config: Some(slot_config_extractor(read)),
    })
}

fn slot(name: &str, kind: SlotMountKind) -> EntrypointSlotMount {
    EntrypointSlotMount { slot_name: name.into(), weight_slot: "model".into(), fallback_weight_slots: vec!["primary".into()], required: true, kind }
}

fn mount_plan(weights: &WeightSlots, transformer: &'static str, audio_vae: &'static str) -> EntrypointMountPlan {
    EntrypointMountPlan {
        default_slot: TRANSFORMER.into(),
        slots: vec![
            part::<TransformerConfig>(TRANSFORMER, transformer, None),
            // Stored in 32 bits; the maker computes it in 16.
            part::<DecoderConfig>(VAE, "cozy.magi_2.video_decoder/1", Some(|_| DType::Bf16)),
            part::<serde_json::Value>(AUDIO_VAE, audio_vae, None),
            slot(TEXT_ENCODER, SlotMountKind::NativeTextEncoder { max_layers: None, fallback_template: None }),
        ],
        declared_roles: [TRANSFORMER, VAE, AUDIO_VAE, TEXT_ENCODER].map(Into::into).into(),
        primary_quant_slot: Some(("model".into(), Some(TRANSFORMER.into()))),
        ..EntrypointMountPlan::default()
    }
    .with_warm_key_from_slots(weights)
}

pub fn package() -> TypedEntrypointPackage {
    qwen_lm::register_global_architectures();
    TypedEntrypointPackage::new(&SPEC)
        .with_entrypoint(&GENERATE_REGISTRATION, prepare)
        .with_workload(ModelWorkload::VideoDit)
        .with_wire_policy(BoundaryWirePolicy::strict())
        .with_mount_plan(|weights, _| Ok(mount_plan(weights, COZY_ARCH_MAGI_2_PREVIEW_DIT, "cozy.stable_audio_open.decoder/1")))
}

pub fn of_flagship() -> TypedEntrypointPackage {
    qwen_lm::register_global_architectures();
    TypedEntrypointPackage::new(&magi_2::SPEC)
        .with_entrypoint(&flagship::GENERATE_REGISTRATION, prepare_flagship)
        .with_workload(ModelWorkload::VideoDit)
        .with_wire_policy(BoundaryWirePolicy::strict())
        .with_mount_plan(|weights, _| Ok(mount_plan(weights, COZY_ARCH_MAGI_2_DIT, "cozy.ear_vae.decoder/1")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clip_has_the_makers_numbers() {
        // 10 s: 32 latent frames of 32 by 56, 250 rows of sound, 125 pictures.
        let ten = clip(10.0, 16.0 / 9.0);
        assert_eq!((ten.picture, ten.sound, ten.pictures()), ([32, 32, 56], 250, 125));
        assert_eq!(clip(10.0, 1.0).picture, [32, 42, 42]);
    }

    /// By the maker's `latent_lengths` and `SIZES`.
    #[test]
    fn a_clip_of_the_flagship_has_the_makers_numbers() {
        for (seconds, frames, sound) in [(1.0, 4, 45), (5.0, 17, 224), (10.0, 32, 431), (15.0, 48, 652), (20.0, 64, 872), (29.5, 93, 1_272), (30.0, 95, 1_299)] {
            let clip = flagship_clip(seconds, 16.0 / 9.0);
            assert_eq!((clip.picture, clip.sound), ([frames, 32, 56], sound), "{seconds} s");
        }
        assert_eq!([(9.0 / 16.0), (4.0 / 3.0), 1.0, 2.0].map(|ratio| flagship_clip(1.0, ratio).picture[1..].to_vec()), [[56, 32], [39, 52], [45, 45], [30, 60]]);
    }
}
