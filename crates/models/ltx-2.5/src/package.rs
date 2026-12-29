//! What a request asks for, and which part of the checkpoint goes where.

use std::any::Any;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use cozy_model_catalog::models::ltx_2_5::{GenerateInput, SPEC};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value as Json;
use strassen::DenoiseGeometry;
use strassen::adapter::{LoraSet, ModelWorkload};
use strassen::author::CheckpointMount;
use strassen::weights::COMPOSED_ADAPTER_GRAPH_ASSET;
use strassen_media::fit::FrameGrid;
use strassen_media::mux::Mp4Reader;
use strassen_model::adapters::load_peft_lora_from_checkpoint;
use strassen_model::{
    BoundaryWirePolicy, EntrypointMountPlan, EntrypointPrepareHints, EntrypointSlotMount, HeldAdapters, ModelError, ResolvedRequestAdapters, Result as ModelResult, SlotMountKind, TypedEntrypointPackage,
    TypedPrepareCtx, WeightSlots, slot_config_extractor,
};
use tensorfs::format::{COZY_ARCH_LTX_2_5_DIT, Component};

use crate::config::{ConnectorsConfig, FRAMES, PIXELS, TransformerConfig};
use crate::generate::{FPS, GENERATE_REGISTRATION};
use crate::model::least_step_bytes;
use crate::sound::{SpectrogramConfig, VoiceConfig};
use crate::video_vae::{DecoderConfig, EncoderConfig, UpsamplerConfig};

pub(crate) const TRANSFORMER: &str = "transformer";
pub(crate) const CONNECTORS: &str = "connectors";
pub(crate) const TEXT_ENCODER: &str = "text_encoder";
pub(crate) const UPSAMPLER: &str = "latent_upsampler";
pub(crate) const VAE: &str = "vae";
pub(crate) const AUDIO_VAE: &str = "audio_vae";
pub(crate) const VOCODER: &str = "vocoder";
const GUIDE_LORA: &str = "guide_lora";
/// How much smaller than the video a guide clip is, `usize`, with the request's adapters.
pub(crate) const GUIDE_SCALE: &str = "guide_scale";
/// With the request's adapters if the person brought a LoRA of their own.
pub(crate) const OWN_LORA: &str = "own_lora";

/// A video in latents: frames, lines and columns of its picture, and rows of its sound, 25 a second.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Clip {
    pub(crate) frames: usize,
    pub(crate) rows: usize,
    pub(crate) columns: usize,
    pub(crate) sounds: usize,
}

impl Clip {
    pub(crate) fn tokens(self) -> usize {
        self.frames * self.rows * self.columns
    }

    /// Frames of the video.
    pub(crate) fn pictures(self) -> usize {
        (self.frames - 1) * FRAMES + 1
    }

    pub(crate) fn size(self) -> (usize, usize) {
        (self.columns * PIXELS, self.rows * PIXELS)
    }

    fn new(seconds: f64, (width, height): (usize, usize)) -> Self {
        let grid = FrameGrid::new(FRAMES as u32, 1, 1, u32::MAX);
        let pictures = grid.snap_up((seconds * FPS as f64).round() as u32) as usize;
        let sounds = (pictures as f64 / FPS as f64 * 25.0).round_ties_even() as usize;
        Self { frames: (pictures - 1) / FRAMES + 1, rows: height / PIXELS, columns: width / PIXELS, sounds }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Plan {
    pub(crate) clip: Clip,
    pub(crate) seed: u64,
    /// A clip that the video follows.
    pub(crate) guide: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct VideoVae {
    pub(crate) encoder: EncoderConfig,
    pub(crate) decoder: DecoderConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Voices {
    pub(crate) first: VoiceConfig,
    pub(crate) second: VoiceConfig,
}

/// 20 s at 1080p need 7 GiB. Up to here a step fits 6 GiB in every shape.
const LONGEST_AT_1080P: f64 = 12.0;

/// The size nearest to `ratio` with about as many pixels as `resolution` has at 16:9. Half of it has to be whole tokens, so its
/// sides are multiples of 64; of 128 (`parts` is 2) with a guide clip that is half as large as the first video.
fn size(resolution: &str, ratio: f64, parts: usize) -> (usize, usize) {
    let pixels = match resolution {
        "540p" => 960.0 * 540.0,
        "1080p" => 1920.0 * 1080.0,
        _ => 1280.0 * 720.0,
    };
    let step = 2 * PIXELS * parts;
    let near = |side: f64| {
        let below = (side / step as f64).floor() as usize;
        (below.saturating_sub(1).max(4 / parts)..=below.max(4 / parts) + 2).map(move |n| n * step)
    };
    let off = |&(width, height): &(usize, usize)| {
        let (width, height) = (width as f64, height as f64);
        3.0 * (width / height / ratio).ln().abs() + (width * height / pixels).ln().abs()
    };
    let wide = near((pixels * ratio).sqrt());
    let all = wide.flat_map(|width| near((pixels / ratio).sqrt()).map(move |height| (width, height)));
    all.min_by(|a, b| off(a).total_cmp(&off(b))).unwrap_or((1280, 704))
}

fn prepare_generate(input: &GenerateInput, ctx: &TypedPrepareCtx<'_>) -> ModelResult<EntrypointPrepareHints> {
    if input.prompt.text.trim().is_empty() {
        return Err(ModelError::InvalidInput("LTX 2.5 needs a prompt".into()));
    }
    if !input.prompt.references.is_empty() {
        return Err(ModelError::InvalidInput("LTX 2.5 makes videos from text alone so far, without pictures, clips or sounds in the prompt".into()));
    }
    if input.resolution == "1080p" && input.duration_s > LONGEST_AT_1080P {
        return Err(ModelError::InvalidInput(format!("LTX 2.5 makes videos of up to {LONGEST_AT_1080P} seconds at 1080p, and of up to 20 at 720p and 540p")));
    }
    // Its file isn't there yet when the request is only looked at.
    let guide = input.guide.as_ref().and_then(|guide| guide.resolved()).and_then(|guide| guide.path()).map(PathBuf::from);
    let own = guide.as_ref().and_then(|guide| Mp4Reader::probe(guide).ok()).filter(|found| found.width > 0 && found.height > 0);
    let ratio = match (&input.aspect_ratio, own) {
        (Some(ratio), _) => ratio.ratio(),
        (None, Some(own)) => f64::from(own.width) / f64::from(own.height),
        _ => 16.0 / 9.0,
    };
    let clip = Clip::new(input.duration_s, size(&input.resolution, ratio, if input.guide.is_some() { 2 } else { 1 }));
    let seed = input.seed.unwrap_or(42);
    let (width, height) = clip.size();
    let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint);
    let tokens = clip.tokens();
    let geometry = DenoiseGeometry::video(width as u32, height as u32, clip.pictures() as u32).with_sequence_tokens(tokens as u32, tokens as u32);
    hints.geometry = Some(geometry.with_length_counts(true).with_beside_steps_bytes(least_step_bytes(tokens)));
    hints.steps_hint = 11;
    hints.output_meta.width = width as u32;
    hints.output_meta.height = height as u32;
    hints.output_meta.seed = seed;
    hints.set_prepared_state(Plan { clip, seed, guide });
    Ok(hints)
}

/// A part of the checkpoint by its architecture, with what `read` makes of its config.
fn part<C: Serialize + DeserializeOwned + 'static>(name: &str, arch: &'static str, read: fn(&Component) -> std::result::Result<C, String>) -> EntrypointSlotMount {
    EntrypointSlotMount {
        slot_name: name.into(),
        weight_slot: "model".into(),
        fallback_weight_slots: vec!["primary".into()],
        required: true,
        kind: SlotMountKind::CheckpointComponent {
            preferred_components: vec![name.into()],
            expected_arch: Some(arch),
            allow_fallback_component: false,
            align_dense_float_to: None,
            key_filter: None,
            validate_config_json: None,
            extract_slot_config: Some(slot_config_extractor(read)),
        },
    }
}

fn config(component: &Component) -> Json {
    Json::Object(component.config.clone())
}

fn mount_plan(weights: &WeightSlots) -> EntrypointMountPlan {
    let voices = SlotMountKind::Custom {
        mount: Arc::new(|_, store, weights, configs, _| {
            let missing = || ModelError::Weights("LTX 2.5's checkpoint has no vocoder".into());
            let (checkpoint, _) = weights.checkpoint_and_component_by_leaf("model").or_else(|| weights.checkpoint_and_component_by_leaf("primary")).ok_or_else(missing)?;
            let part = checkpoint.component(VOCODER).map_err(|_| missing())?;
            if checkpoint.header().component_arch(VOCODER) != Some("cozy.ltx_2_5.vocoder/1") {
                return Err(ModelError::Weights("the checkpoint's vocoder isn't LTX 2.5's".into()));
            }
            let config = config(part);
            let voice = |prefix| VoiceConfig::from_json(&config, prefix).map_err(ModelError::Weights);
            let voices = Voices { first: voice("")?, second: voice("bwe_")? };
            configs.insert(VOCODER.into(), serde_json::to_value(voices).map_err(|e| ModelError::Weights(e.to_string()))?);
            // Its Fourier transform is a convolution whose kernel isn't called one.
            let named = CheckpointMount::new(VOCODER, Arc::clone(checkpoint), VOCODER).with_key_map(|key| Some(if key.ends_with("forward_basis") { format!("{key}.weight") } else { key.into() }));
            store.mount(named).map_err(|e| ModelError::Weights(format!("LTX 2.5's vocoder: {e}")))?;
            Ok(())
        }),
    };
    let slot = |name: &str, kind| EntrypointSlotMount { slot_name: name.into(), weight_slot: "model".into(), fallback_weight_slots: vec!["primary".into()], required: true, kind };
    EntrypointMountPlan {
        default_slot: TRANSFORMER.into(),
        slots: vec![
            part(TRANSFORMER, COZY_ARCH_LTX_2_5_DIT, |c| TransformerConfig::from_json(&config(c))),
            part(CONNECTORS, "cozy.ltx_2_5.connectors/1", |c| ConnectorsConfig::from_json(&config(c))),
            part(UPSAMPLER, "cozy.ltx_2_5.latent_upsampler/1", |c| UpsamplerConfig::from_json(&config(c))),
            part(VAE, "cozy.ltx_2_5.video_vae/1", |c| Ok(VideoVae { encoder: EncoderConfig::from_json(&config(c))?, decoder: DecoderConfig::from_json(&config(c))? })),
            part(AUDIO_VAE, "cozy.ltx_2_5.audio_vae/1", |c| SpectrogramConfig::from_json(&config(c))),
            slot(VOCODER, voices),
            slot(TEXT_ENCODER, SlotMountKind::NativeTextEncoder { max_layers: None, fallback_template: None }),
        ],
        declared_roles: [TRANSFORMER, CONNECTORS, UPSAMPLER, VAE, AUDIO_VAE, VOCODER, TEXT_ENCODER].map(Into::into).into(),
        primary_quant_slot: Some(("model".into(), Some(TRANSFORMER.into()))),
        ..EntrypointMountPlan::default()
    }
    .with_warm_key_from_slots(weights)
}

/// The adapter through which the transformer reads a guide clip, and how much smaller than the video that clip is.
fn guide_adapter(hints: &EntrypointPrepareHints, weights: &WeightSlots, held: &mut HeldAdapters<'_>) -> ModelResult<Option<ResolvedRequestAdapters>> {
    let wanted = hints.prepared_state::<Plan>().is_some_and(|plan| plan.guide.is_some());
    let found = wanted.then(|| weights.checkpoint_and_component_by_leaf(GUIDE_LORA)).flatten().map(|(checkpoint, _)| checkpoint);
    if wanted && found.is_none() {
        return Err(ModelError::Weights("LTX 2.5 reads a guide clip only through an adapter, and none came".into()));
    }
    let fingerprint: Vec<String> = found.iter().map(|adapter| format!("guide:{}", adapter.id().sha256)).collect();
    if held.serve(&fingerprint) {
        return Ok(None);
    }
    let (mut loras, mut resources) = (LoraSet::empty(), BTreeMap::new());
    if let Some(adapter) = found {
        let scale = adapter.components().iter().find_map(|part| part.config.get("reference_downscale_factor")).and_then(whole_number);
        let scale = scale.ok_or_else(|| ModelError::Weights("this adapter doesn't say how large a guide clip it wants (reference_downscale_factor), so it isn't made for one".into()))?;
        if adapter.components().iter().filter_map(|part| part.config.get("reference_temporal_scale_factor")).any(|every| whole_number(every) != Some(1)) {
            return Err(ModelError::Weights("this adapter wants a guide clip with fewer frames than the video (reference_temporal_scale_factor), which Cozy doesn't make yet".into()));
        }
        let name = format!("{GUIDE_LORA}:{}", adapter.id().sha256);
        let lora = load_peft_lora_from_checkpoint(&name, adapter, 1.0, str::to_owned)?;
        loras.push(lora.ok_or_else(|| ModelError::Weights("the guide adapter has no LoRA in it".into()))?);
        resources.insert(GUIDE_SCALE.to_owned(), Arc::new(scale) as Arc<dyn Any + Send + Sync>);
        // One of the person's own comes with the checkpoint, and is put on top of these.
        if brings_own_lora(weights) {
            resources.insert(OWN_LORA.to_owned(), Arc::new(()));
        }
    }
    Ok(Some(ResolvedRequestAdapters { fingerprint, loras: Arc::new(loras), resources }))
}

fn brings_own_lora(weights: &WeightSlots) -> bool {
    weights.checkpoints().flat_map(|(_, checkpoint)| checkpoint.components()).any(|part| part.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET))
}

fn whole_number(value: &Json) -> Option<usize> {
    let n = value.as_u64().or_else(|| value.as_str()?.parse().ok())?;
    (1..=8).contains(&n).then_some(n as usize)
}

pub fn package() -> TypedEntrypointPackage {
    gemma_lm::register_global_architectures();
    TypedEntrypointPackage::new(&SPEC)
        .with_entrypoint(&GENERATE_REGISTRATION, prepare_generate)
        .with_workload(ModelWorkload::VideoDit)
        .with_wire_policy(BoundaryWirePolicy::strict())
        .with_resolve_request_adapters(guide_adapter)
        .with_is_excluded_adapter_slot(|slot| slot == GUIDE_LORA)
        .with_mount_plan(|weights, _| Ok(mount_plan(weights)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_are_whole_tokens_at_half_size_and_near_what_was_asked() {
        for (resolution, ratio, wanted) in [("720p", 16.0 / 9.0, (1280, 704)), ("1080p", 16.0 / 9.0, (1920, 1088)), ("540p", 16.0 / 9.0, (1024, 576)), ("720p", 9.0 / 16.0, (704, 1280)), ("720p", 1.0, (960, 960))] {
            assert_eq!(size(resolution, ratio, 1), wanted, "{resolution} at {ratio}");
        }
        assert_eq!((size("720p", 16.0 / 9.0, 2), size("540p", 16.0 / 9.0, 2)), ((1408, 768), (896, 512)));
        let clip = Clip::new(5.0, (1280, 704));
        assert_eq!((clip.frames, clip.rows, clip.columns, clip.sounds, clip.pictures(), clip.size()), (16, 22, 40, 126, 121, (1280, 704)));
    }
}
