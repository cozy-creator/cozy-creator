//! Live GPU/CPU execution engine for pure `#[entrypoint]` **MiniMax-H3** (`_/minimax-h3` +
//! `_/orbit`) on ONE unified host & `CheckpointWeightStore` (`Request<'r>` + `Ops<'g>`):
//! - ZERO dual-host (`dit_host`/`aux_host`) split!
//! - All networks (`model` DiT, `vae_encoder`, `vae_decoder`, `audio_vae`, `latent_upscaler`)
//!   share ONE `CheckpointWeightStore` (0 bytes GPU VRAM at mount!).
//! - `execute_minimax_h3_on_request`: `generate`, `edit`, `retake`, `fl2va_segment`,
//!   `ref2va_segment`, `pickup`, multi-GPU Ulysses SP,
//!   canonical `256×256` tiled `H3ViTDecoder` with typed OOM retry, BT.709 H.264+AAC MP4 mux,
//!   and `AVContext` v3 `.safetensors` sidecar export.
//! - `execute_minimax_h3_upscale_on_request`: Open-H3-Regenerate-2K (`upscale`/`regenerate_shot`).
//! - `execute_orbit_on_request`: Orbit 360° clockwise looping turntable.

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strassen::adapter::{AttentionBackend, AttentionPolicy, InferenceProfile, LoraSet};
use strassen::author::{CheckpointWeightStore, WeightResolver};
use strassen::engine::Engine;
use strassen::prelude::*;
use strassen::{Error, Result};
use strassen_media::fit::{
    DeliveredFrameSlicer, FrameFit, cover_within_aspect, fit_resampled_rgb8_frames,
    resample_frame_count_at_fps,
};
use strassen_media::mux::{
    Mp4Probe, Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig, Mp4WriteSummary,
    ffmpeg_available, mux_rgb8_mp4_bytes, mux_video_with_source_audio,
};
use strassen_media::splice::{SpliceAt, splice_video};
use strassen_media::video::{
    center_crop_rgb8_frames, decode_audio_file_stereo_f32_max_seconds,
    decode_video_file_resampled_rgb8, extract_stereo_audio_window,
    extract_stereo_audio_window_at_frame, slice_stereo_audio_for_frame_range,
};
use strassen_model::tiled_vae::decode_tiled_distributed;
use strassen_model::{
    BinaryPacketReader, BinaryPacketWriter, EntrypointPrepareHints, INVOKE_UNBOUND_RESOURCE_KEY,
    ModelError, PeftParseOptions, ResolvedRequestAdapters, Result as ModelResult,
    TextEncodeRefMedia, TextEncodeRgbImage, TextEncodeVideoClip, VARIANT_NAME_RESOURCE_KEY,
    WeightSlots, load_safetensors_5d_latents_f32, parse_checkpoint_peft_lora,
    prefetch_checkpoint_needs, readback_tensor_bf16_bytes,
};
use tensorfs::sha256::{digest as sha256_digest, hex_digest};
use tensorfs::store::Checkpoint;

use crate::audio_vae::{
    H3_AUDIO_VAE_SLOT, H3AudioVaeConfig, build_causal_attn_mask_f32, forward_h3_audio_decode,
    forward_h3_audio_encode, mount_h3_audio_vae_checkpoint,
    normalize_and_pack_stereo_audio_latents, unpack_and_denormalize_stereo_audio_latents,
};
use crate::checkpoints::{
    H3ReferenceMemo, H3ReferenceMemoKey, LoadedUpscale2kOverlay,
    extract_pdd8_component_safetensors, h3_trunk_need_set,
    load_base_adaln_tables_from_checkpoint, load_orb360_lora_from_checkpoint,
    load_side_file_adaln_tables, load_upscale_2k_overlay_from_checkpoint,
    minimax_h3_active_variant_name, mount_h3_dit_on_store, mount_h3_vae_on_store,
    parse_pdd8_adaln_tables_from_safetensors, resolve_effective_trunk,
};
use crate::continuation::{
    AUDIO_TICKS, AVContext, AVContextAudio, AVContextVideo, CONTEXT_FRAMES, Carry,
    ContinuationPlan, RETAKE_PREFIX_FRAMES, RETAKE_SUFFIX_FRAMES, Rational, RenderProvenance,
    RetakePlan, align_context_rows, carries, export_context, unprotect_carried,
};
use crate::orbit::{
    ORBIT_GENERATED_FRAMES, OrbitBridgedLoopPlan, OrbitLoopMode, orbit_metadata_json,
    orbit_mp4_config, plan_bridged_loop, plan_pinned_loop, splice_bridged_rgb8_frames,
};
use crate::pdd::{AdalnPrunedHostTables, Pdd8TurboOverlay, PddOutputHeads};
use crate::plates::{H3_PLATE_STRIP_PREFIXES, H3AdapterKind, H3AdapterStack, PlateMode};
use crate::plugin::{
    TAP_AUDIO_LATENT_FINAL, TAP_AUDIO_WAV, TAP_LATENT_FINAL, TAP_TEXT_HIDDEN, TAP_VIDEO_FRAMES,
};
use crate::plugin_video_req::{
    H3_DEFAULT_REF_IMAGE_SHORT_EDGE, H3GuideWindow, H3ReferenceInput, MediaSource,
    MinimaxH3PreparedRequest, MinimaxH3Request, MinimaxH3UpscaleRequest, OrbitRequest, RetakeRequest,
    build_orbit_bridge_h3_request, build_orbit_h3_request, encoded_latent_frames,
    h3_regular_sparse_schedule, h3_turbo_sparse_schedule, h3_upscale_sparse_schedule,
    prepare_orbit_plan,
};
use crate::prompt_format as h3_prompt;
use crate::ref2va::{
    AnchorLatentInput, DeterministicNormalRng, GaussianRng, GuideLatentInput, H3_MAX_CANVAS_RATIO,
    H3_QWEN_TEMPORAL_PATCH_SIZE, H3_QWEN_VIDEO_SAMPLE_FPS, H3_REFERENCE_IMAGE_SHORT_EDGE,
    Ref2VaPackedPlan, RefKind, RefLayoutEntry, VisualConditionLatent, clip_pruning,
    clip_canvas_size, pack_ref2va_noised_latents, within_ratio,
};
pub use crate::ref2va::{slice_trailing_stereo_audio_latent_ticks, trim_stereo_audio_latent_ticks};
use crate::runner::{
    H3AdalnSource, H3DenoiseOutcome, H3DenoiseOutput, H3TextCondInput, PrecomputedAdalnTables,
    canonical_f32_bits, denoise_h3_ref2va_on_request, denoise_h3_ref2va_resumable_on_request,
    detect_outlier_key_blocks, load_h3_block_norm_weights_from_store,
};
use crate::upscale::{
    H3_LATENT_UPSCALER_MAX_SCALE, H3_VIDEO_LATENT_MEAN, H3_VIDEO_LATENT_STD, LatentResizer3DConfig, latent_resizer_bytes,
    Upscale2kPlan, UpscaleResolution, blend_temporal_windows, forward_latent_resizer_3d,
    mount_latent_resizer_3d,
};
use crate::video_vae::decoder::{
    H3DecoderMode, H3VaeTileContext, H3ViTDecoderConfig, Rgb8FrameChunk,
    denormalize_h3_video_latents_f32, prepare_h3_video_tiled_plan,
};
use crate::video_vae::encoder::{
    H3_VAE_ENCODE_PROGRESS_STAGE, H3VaeEncoderConfig, encode_h3_vae_condition_f32_with_stage,
};
use crate::video_vae::tiling::{
    CONDITION_POSTERIOR_SEED, LatentStats, normalize_rgb8_frames_to_ncthw,
};
use crate::{
    H3_AUDIO_CHANNELS, H3_AUDIO_SAMPLING_RATE, H3_AUDIO_TAG, H3_CANVAS_MULTIPLE, H3_DEFAULT_HEIGHT,
    H3_DEFAULT_WIDTH, H3_FPS, H3_MAX_DURATION_S, H3_MAX_FRAMES, H3_MIN_FRAMES, H3_PATCH_SIZE, H3_TEXT_TAG,
    H3_VAE_SPATIAL_COMPRESSION, H3_VIDEO_TAG, H3DualSchedule, H3SequenceGeometry, KeyframeAnchor,
    MinimaxH3Config, MinimaxH3Error, MinimaxH3Modulation, MinimaxH3Variant, align_num_frames,
    audio_latent_num_frames, h3_token_tags_from_token_kinds, patchify_video_latents,
    unpatchify_video_latents, video_latent_num_frames,
};

fn invalid_op(op: &str, err: impl std::fmt::Display) -> AuthorError {
    AuthorError::InvalidOp {
        op: op.into(),
        detail: err.to_string(),
    }
}

pub(crate) const H3_VIDEO_META_RESOURCE_KEY: &str = "minimax_h3:session_meta";
pub(crate) const H3_ADAPTER_BUNDLE_RESOURCE_KEY: &str = "minimax_h3:adapter_bundle";
pub(crate) const VAE_ENCODER_SLOT: &str = "vae_encoder";
pub(crate) const VAE_DECODER_SLOT: &str = "vae_decoder";
pub(crate) const LATENT_UPSCALER_SLOT: &str = "latent_upscaler";
pub(crate) const TE_SLOT: &str = "text_encoder";
/// Qwen3-VL multimodal conditioner vision-token budget.
const H3_MAX_CONDITIONER_VISION_TOKENS: usize = 32_768;
/// Step-down ladder for Ref2VA picture reference short edges.
const H3_REF_SHORT_EDGE_LADDER: [u32; 6] = [2048, 1536, 1024, 768, 512, 256];
/// VRAM budget cutoff (`8.5 GiB`) below which MiniMax-H3 eagerly drains DiT pins before decode.
const H3_LOW_VRAM_BUDGET_BYTES: u64 = 8 * (1u64 << 30) + 512 * (1u64 << 20);

// ============================================================================
// Companion Checkpoints, Plate / ORB360 Resolution & Adapter Stack
// ============================================================================

/// Companion checkpoints discovered for a MiniMax-H3 invocation.
#[derive(Clone, Default)]
pub struct MinimaxH3Checkpoints {
    pub primary: Option<Arc<Checkpoint>>,
    pub plate_lora: Option<Arc<Checkpoint>>,
    pub video_vae: Option<Arc<Checkpoint>>,
    pub audio_vae: Option<Arc<Checkpoint>>,
    pub pdd8_checkpoint: Option<Arc<Checkpoint>>,
    pub upscale_lora: Option<Arc<Checkpoint>>,
    pub latent_upscaler: Option<Arc<Checkpoint>>,
}

/// Select the active MiniMax-H3 checkpoints for `trunk` from `WeightSlots`.
pub fn select_minimax_h3_checkpoints_from_weights(
    weights: &WeightSlots,
    trunk: MinimaxH3Variant,
) -> MinimaxH3Checkpoints {
    let base_primary = weights
        .checkpoint("primary")
        .or_else(|| weights.checkpoint("transformer"))
        .map(Arc::clone);
    let base_pdd8 = weights
        .checkpoint("pdd8")
        .or_else(|| weights.checkpoint("fl2va_turbo"))
        .or_else(|| weights.checkpoint("ref2va_turbo"))
        .or_else(|| weights.checkpoint_by_leaf("turbo_lora"))
        .map(Arc::clone);
    let base_vae = weights.checkpoint("vae").map(Arc::clone);
    let base_audio_vae = weights.checkpoint("audio_vae").map(Arc::clone);

    let (primary, pdd8) = if trunk == MinimaxH3Variant::Ref2va {
        let ref_base = weights
            .checkpoint_by_leaf("ref2va_segment_base_model")
            .map(Arc::clone)
            .or_else(|| base_primary.clone());
        let ref_pdd8 = weights
            .checkpoint_by_leaf("ref2va_segment_turbo_lora")
            .map(Arc::clone)
            .or(base_pdd8);
        (ref_base, ref_pdd8)
    } else {
        (base_primary.clone(), base_pdd8)
    };

    let distinct_ref_base = trunk == MinimaxH3Variant::Ref2va
        && primary
            .as_ref()
            .zip(base_primary.as_ref())
            .is_some_and(|(p, bp)| p.id().sha256 != bp.id().sha256);

    let video_vae = if distinct_ref_base
        && let Some(ref p) = primary
        && p.header().component("vae").is_some()
        && base_vae
            .as_ref()
            .zip(base_primary.as_ref())
            .is_some_and(|(v, bp)| v.id().sha256 == bp.id().sha256)
    {
        Some(Arc::clone(p))
    } else {
        base_vae
    };

    let audio_vae = if distinct_ref_base
        && let Some(ref p) = primary
        && p.header().component("audio_vae").is_some()
        && base_audio_vae
            .as_ref()
            .zip(base_primary.as_ref())
            .is_some_and(|(a, bp)| a.id().sha256 == bp.id().sha256)
    {
        Some(Arc::clone(p))
    } else {
        base_audio_vae
    };

    let upscale_lora = weights
        .checkpoint("regenerate_lora")
        .or_else(|| weights.checkpoint("fl2va_regenerate"))
        .or_else(|| weights.checkpoint_by_leaf("regenerate_lora"))
        .map(Arc::clone);
    let latent_upscaler = weights
        .checkpoint("latent_upscaler")
        .or_else(|| weights.checkpoint_by_leaf("latent_upscaler"))
        .map(Arc::clone);

    MinimaxH3Checkpoints {
        primary,
        plate_lora: None,
        video_vae,
        audio_vae,
        pdd8_checkpoint: pdd8,
        upscale_lora,
        latent_upscaler,
    }
}

/// Resolve the per-invoke H3 edit plate LoRA checkpoint strictly from per-invoke sources.
pub fn resolve_h3_plate_lora_from_weights(
    weights: &WeightSlots,
    mode: Option<PlateMode>,
) -> Result<Option<Arc<Checkpoint>>> {
    let Some(mode) = mode else {
        return Ok(None);
    };
    let slot = mode.as_str();
    let full = format!("edit.models.{slot}");

    if let Some(unbound) =
        weights.resource::<BTreeMap<String, (String, String)>>(INVOKE_UNBOUND_RESOURCE_KEY)
        && let Some((code, reason)) = unbound.get(slot).or_else(|| unbound.get(&full))
    {
        return Err(Error::Weights(format!(
            "H3 edit adapter {slot:?} is unbound ({code}): {reason}"
        )));
    }

    let direct_ck = weights.checkpoint(&format!("invoke_source.{slot}"));
    let full_ck = weights.checkpoint(&format!("invoke_source.{full}"));
    match (direct_ck, full_ck) {
        (Some(a), Some(b)) if a.id().sha256 != b.id().sha256 => Err(Error::Weights(format!(
            "conflicting H3 edit adapter sources for {slot:?}"
        ))),
        (Some(ck), _) | (_, Some(ck)) => Ok(Some(Arc::clone(ck))),
        (None, None) => Err(Error::Weights(format!(
            "missing H3 edit adapter source {slot:?}"
        ))),
    }
}

/// Resolve the bound `matlowai/orb360` LoRA checkpoint from per-invoke sources or active slots.
pub fn resolve_orbit_orb360_lora_from_weights(weights: &WeightSlots) -> Result<Arc<Checkpoint>> {
    for candidate in [
        "invoke_source.lora",
        "invoke_source.orb360",
        "invoke_source.orb360_lora",
        "invoke_source.orbit.models.lora",
    ] {
        if let Some(ck) = weights.checkpoint(candidate) {
            return Ok(Arc::clone(ck));
        }
    }
    for leaf in ["lora", "orb360", "orb360_lora"] {
        if let Some(ck) = weights.checkpoint_by_leaf(leaf) {
            return Ok(Arc::clone(ck));
        }
    }
    Err(Error::Config(
        "orbit GPU execution requires a bound `matlowai/orb360` LoRA (`Invoke.sources[\"lora\"]` or `loaded.slots[\"lora\"]`); refusing to silently render a non-orbit video"
            .into(),
    ))
}

/// Resolved `(video_vae_checkpoint, video_vae_component, optional_audio_vae_checkpoint)`.
pub type ResolvedMinimaxH3Vaes<'a> = (&'a Arc<Checkpoint>, &'static str, Option<&'a Arc<Checkpoint>>);

/// Resolve Video VAE `(checkpoint, component_name)` and optional/required Audio VAE checkpoint.
pub fn resolve_minimax_h3_vaes(
    checkpoints: &MinimaxH3Checkpoints,
    require_audio_vae: bool,
) -> Result<ResolvedMinimaxH3Vaes<'_>> {
    let primary_ck = checkpoints.primary.as_ref().ok_or_else(|| {
        Error::Config("MiniMax-H3 GPU invoke missing primary DiT checkpoint".into())
    })?;
    if !primary_ck.header().is_v2() {
        return Err(Error::Weights(tensorfs::format::V2_REQUIRED_ERROR.into()));
    }
    let vae_ck = checkpoints
        .video_vae
        .as_ref()
        .or_else(|| {
            (primary_ck.header().component("vae").is_some()
                || primary_ck.header().component("video_vae").is_some())
            .then_some(primary_ck)
        })
        .ok_or_else(|| {
            Error::Config(
                "MiniMax-H3 GPU invoke missing required Video VAE checkpoint (`video_vae` / `vae` component)".into(),
            )
        })?;
    if !vae_ck.header().is_v2() {
        return Err(Error::Weights(tensorfs::format::V2_REQUIRED_ERROR.into()));
    }
    let vae_comp_name = if vae_ck.header().component("video_vae").is_some() {
        "video_vae"
    } else {
        "vae"
    };
    let audio_vae_ck = checkpoints.audio_vae.as_ref().or_else(|| {
        primary_ck
            .header()
            .component("audio_vae")
            .is_some()
            .then_some(primary_ck)
    });
    if let Some(ck) = audio_vae_ck
        && !ck.header().is_v2()
    {
        return Err(Error::Weights(tensorfs::format::V2_REQUIRED_ERROR.into()));
    }
    if require_audio_vae && audio_vae_ck.is_none() {
        return Err(Error::Config(
            "MiniMax-H3 GPU invoke missing required `audio_vae` checkpoint component; refusing silent zero-audio fallback".into(),
        ));
    }
    Ok((vae_ck, vae_comp_name, audio_vae_ck))
}

/// Guard invoked before GPU load/execution when `turbo == true`.
pub fn ensure_h3_turbo_overlay_present(turbo: bool, has_pdd8_checkpoint: bool) -> Result<()> {
    if turbo && !has_pdd8_checkpoint {
        return Err(Error::Config(
            "minimax-h3 turbo mode (default) requires a bound turbo_lora / PDD-8 overlay; bind turbo_lora or pass turbo=false"
                .into(),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct BoundH3Plate<'a> {
    pub mode: PlateMode,
    pub checkpoint: &'a Checkpoint,
    pub primary: &'a Checkpoint,
}

impl BoundH3Plate<'_> {
    fn name(self) -> String {
        format!("{}:sha256:{}", self.mode.as_str(), self.checkpoint.id().sha256)
    }

    fn push(self, stack: &mut H3AdapterStack) -> Result<()> {
        let adapter_name = self.name();
        let adapter = parse_checkpoint_peft_lora(
            &adapter_name,
            self.checkpoint,
            self.mode.default_strength(),
            &PeftParseOptions {
                strip_prefixes: H3_PLATE_STRIP_PREFIXES,
                label: "H3 edit LoRA",
                ..Default::default()
            },
            str::to_owned,
        )?
        .ok_or_else(|| {
            Error::Weights(format!(
                "H3 edit LoRA {adapter_name:?}: checkpoint has no LoRA factors"
            ))
        })?;
        let trunk = self
            .primary
            .component("transformer_ref")
            .map_err(|e| Error::Weights(format!("missing H3 reference trunk: {e}")))?;
        for target in adapter.target_modules() {
            let layer = adapter.get(target).ok_or_else(|| {
                Error::Weights(format!("invalid H3 edit adapter target {target:?}"))
            })?;
            let base =
                strassen::weights::resolve_component_tensor(trunk, &format!("{target}.weight"))
                    .ok_or_else(|| {
                        Error::Weights(format!(
                            "H3 edit adapter {} target {target:?} missing from transformer_ref",
                            self.mode.as_str()
                        ))
                    })?;
            if base.shape != [layer.out_features as u64, layer.in_features as u64] {
                return Err(Error::Weights(format!(
                    "H3 edit adapter {} target {target:?} expects [{}, {}], got {:?}",
                    self.mode.as_str(),
                    layer.out_features,
                    layer.in_features,
                    base.shape
                )));
            }
        }
        stack.push_lora_adapter(H3AdapterKind::Plate(self.mode), adapter);
        Ok(())
    }

    fn receipt(self, set: Option<&LoraSet>) -> Result<Value> {
        let name = self.name();
        let adapter = set
            .and_then(|set| set.adapters().iter().find(|a| a.name == name))
            .ok_or_else(|| {
                Error::Weights(format!("H3 edit adapter {name} absent from active stack"))
            })?;
        Ok(json!({
            "slot": self.mode.as_str(),
            "header": format!("sha256:{}", self.checkpoint.id().sha256),
            "strength": adapter.strength,
            "targets": adapter.len(),
        }))
    }
}

fn load_h3_trunk_config(
    primary_ck: &Checkpoint,
    trunk_name: &str,
    prefetch: bool,
) -> ModelResult<MinimaxH3Config> {
    if !primary_ck.header().is_v2() {
        return Err(ModelError::Weights(
            tensorfs::format::V2_REQUIRED_ERROR.into(),
        ));
    }
    let comp = primary_ck
        .component(trunk_name)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let mut cfg = MinimaxH3Config::from_config(comp)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    if let Some(needs) = h3_trunk_need_set(primary_ck, trunk_name)? {
        if prefetch {
            prefetch_checkpoint_needs(primary_ck, &needs)?;
        }
        cfg.modulation = MinimaxH3Modulation::AdalnPruned;
    }
    Ok(cfg)
}

#[derive(Default)]
struct LoadedPdd8OverlayMeta {
    heads: Option<Arc<PddOutputHeads>>,
    adaln_tables: Option<Arc<AdalnPrunedHostTables>>,
    manifest_sha256: Option<String>,
}

#[allow(clippy::too_many_arguments)]
fn load_pdd8_turbo_into_stack(
    primary_ck: &Checkpoint,
    trunk_name: &str,
    trunk: MinimaxH3Variant,
    cfg: &MinimaxH3Config,
    pdd8_checkpoint: Option<&Checkpoint>,
    turbo: bool,
    stack: &mut H3AdapterStack,
    applied_names: &mut Vec<String>,
) -> Result<LoadedPdd8OverlayMeta> {
    let mut meta = if turbo {
        let ck = pdd8_checkpoint.ok_or_else(|| {
            Error::Config(
                "minimax-h3 turbo mode (default) requires a bound turbo_lora / PDD-8 overlay; bind turbo_lora or pass turbo=false"
                    .into(),
            )
        })?;
        let (bytes, ck_layout) = extract_pdd8_component_safetensors(ck, trunk)?;
        let layout = match ck_layout {
            Some(l) => l,
            None => crate::pdd::Pdd8Schedule::canonical()
                .and_then(|s| s.default_table_layout(false, true))
                .map_err(|e| Error::Config(e.to_string()))?,
        };
        let mut overlay = Pdd8TurboOverlay::from_safetensors_bytes(trunk, &bytes, layout, 1.0)
            .map_err(|e| Error::Config(format!("invalid PDD-8 Turbo overlay: {e}")))?;
        let adaln_tables = parse_pdd8_adaln_tables_from_safetensors(
            &bytes,
            trunk,
            overlay.adaln_layout,
            cfg,
        )?;
        let digest = &ck.id().sha256;
        applied_names.push(overlay.lora.name.clone());
        overlay.lora.name = format!("{}:{digest}", overlay.lora.name);
        stack.push_lora_adapter(H3AdapterKind::Pdd8Turbo, overlay.lora);
        LoadedPdd8OverlayMeta {
            heads: Some(Arc::new(overlay.heads)),
            adaln_tables,
            manifest_sha256: Some(format!("sha256:{digest}")),
        }
    } else {
        LoadedPdd8OverlayMeta::default()
    };
    if turbo && meta.adaln_tables.is_none() {
        meta.adaln_tables = load_side_file_adaln_tables(primary_ck, trunk_name, "turbo", cfg)?;
    }
    // The trunk's own tables cover the full schedule, not Turbo's: one that has its weights too computes them.
    if meta.adaln_tables.is_none()
        && (!turbo || cfg.modulation == MinimaxH3Modulation::AdalnPruned)
    {
        meta.adaln_tables = load_base_adaln_tables_from_checkpoint(primary_ck, trunk_name, cfg)?;
    }
    Ok(meta)
}

fn finish_h3_adapter_resolution(
    fingerprint: Vec<String>,
    loras: Arc<LoraSet>,
    bundle: H3RequestAdapterBundle,
) -> ModelResult<Option<ResolvedRequestAdapters>> {
    if loras.has_dora() {
        return Err(ModelError::Strassen(Error::Unsupported(
            "runtime MiniMax-H3 adapter contains DoRA magnitude requiring offline weight baking"
                .into(),
        )));
    }
    let mut resources: BTreeMap<String, Arc<dyn Any + Send + Sync>> = BTreeMap::new();
    resources.insert(H3_ADAPTER_BUNDLE_RESOURCE_KEY.to_owned(), Arc::new(bundle));
    Ok(Some(ResolvedRequestAdapters {
        fingerprint,
        loras,
        resources,
    }))
}

// ============================================================================
// Unified Host Session Metadata, Custom Mounting & Warm Adapter Resolution
// ============================================================================

/// Immutable per-session metadata populated ONCE by [`mount_h3_video_slots`] on ONE unified
/// `CheckpointWeightStore` (0 bytes GPU VRAM at mount; ZERO `dit_host`/`aux_host` split!).
pub(crate) struct H3VideoSessionMeta {
    pub model_cfg: MinimaxH3Config,
    pub fallback_variant: String,
    pub outlier_key_blocks: Vec<bool>,
    pub block_norm_weights: Option<Vec<(Vec<f32>, Vec<f32>)>>,
    pub video_enc_cfg: H3VaeEncoderConfig,
    pub video_enc_dtype: DType,
    pub video_dec_cfg: H3ViTDecoderConfig,
    pub video_dec_dtype: DType,
    pub has_decoder_proj_in: bool,
    pub audio_cfg: H3AudioVaeConfig,
    pub has_audio_vae: bool,
    pub latent_resizer: Option<(LatentResizer3DConfig, DType)>,
    pub vae_identity: String,
    pub is_cuda: bool,
    pub reference_memo: Mutex<H3ReferenceMemo>,
}

/// Per-request resolved custom adapter bundle (PDD-8 heads, AdaLN pruned tables, receipts)
/// populated by [`resolve_h3_request_adapters`] and cached across warm requests when the
/// requested adapter fingerprint is unchanged!
#[derive(Clone, Default)]
pub(crate) struct H3RequestAdapterBundle {
    pub pdd8_heads: Option<Arc<PddOutputHeads>>,
    pub adaln_tables: Option<Arc<AdalnPrunedHostTables>>,
    pub pdd8_manifest_sha256: Option<String>,
    pub applied_names: Vec<String>,
    pub plate_adapter_receipt: Option<Value>,
}

/// Predicate returning `true` for every adapter kept during `OrbitLoopMode::Bridged`'s 5 s
/// bridge shot (preserves PDD-8 Turbo and any caller LoRAs while stripping `orb360:*`).
#[inline]
pub(crate) fn is_orbit_bridge_kept_adapter(adapter: &strassen::adapter::LoraAdapter) -> bool {
    !adapter.name.starts_with("orb360:") && adapter.name != "orb360"
}

/// Strip every `orb360:*` adapter from a [`LoraSet`] while preserving PDD-8 Turbo and caller LoRAs.
#[cfg(test)]
pub(crate) fn orbit_bridge_loras_without_orb360(turn_loras: &LoraSet) -> Arc<LoraSet> {
    let mut out = LoraSet::empty();
    for adapter in turn_loras.adapters() {
        if is_orbit_bridge_kept_adapter(adapter) {
            out.push(adapter.clone());
        }
    }
    Arc::new(out)
}

/// Mount ALL MiniMax-H3 slots (`model`, `vae_encoder`, `vae_decoder`, optional `audio_vae`,
/// optional `latent_upscaler`) onto ONE single unified [`CheckpointWeightStore`] at 0 bytes GPU
/// VRAM (only CPU metadata & TensorFS slices are indexed at mount time).
pub(crate) fn mount_h3_video_slots(
    requested_trunk: MinimaxH3Variant,
    require_audio_vae: bool,
    engine: &Arc<Engine>,
    store: &CheckpointWeightStore,
    weights: &WeightSlots,
    _slot_configs: &mut BTreeMap<String, Value>,
    resources: &mut BTreeMap<String, Arc<dyn Any + Send + Sync>>,
) -> ModelResult<()> {
    let checkpoints = select_minimax_h3_checkpoints_from_weights(weights, requested_trunk);
    let primary_ck = checkpoints.primary.as_ref().ok_or_else(|| {
        ModelError::Weights("MiniMax-H3 GPU invoke missing primary DiT checkpoint".into())
    })?;
    let (trunk_name, _effective_trunk) = resolve_effective_trunk(primary_ck, requested_trunk);
    let (vae_ck, vae_comp_name, audio_vae_ck) =
        resolve_minimax_h3_vaes(&checkpoints, require_audio_vae)?;
    if let Some(ck) = audio_vae_ck {
        ck.component("audio_vae")
            .map_err(|e| ModelError::Weights(format!("missing `audio_vae` component: {e}")))?;
    }

    let cfg = load_h3_trunk_config(primary_ck, trunk_name, true)?;

    // Mount DiT + Video VAE encoder/decoder + optional Audio VAE + optional LatentResizer3D
    // onto ONE unified `CheckpointWeightStore`!
    mount_h3_dit_on_store(store, "model", Arc::clone(primary_ck), trunk_name)?;
    let outlier_key_blocks = detect_outlier_key_blocks(store, "model", cfg.num_layers);
    let block_norm_weights =
        load_h3_block_norm_weights_from_store(store, "model", cfg.num_layers, cfg.hidden_size as usize);

    let video_enc_dtype =
        mount_h3_vae_on_store(store, VAE_ENCODER_SLOT, Arc::clone(vae_ck), vae_comp_name, true)
            .map_err(|e| ModelError::Weights(format!("mount H3VaeEncoder: {e}")))?;
    let video_dec_dtype =
        mount_h3_vae_on_store(store, VAE_DECODER_SLOT, Arc::clone(vae_ck), vae_comp_name, true)
            .map_err(|e| ModelError::Weights(format!("mount H3ViTDecoder: {e}")))?;
    let has_decoder_proj_in = store.contains(VAE_DECODER_SLOT, "decoder.proj_in.weight");
    let video_dec_comp = vae_ck
        .component(vae_comp_name)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let video_dec_cfg = H3ViTDecoderConfig::from_config(video_dec_comp, H3DecoderMode::Video3d)
        .map_err(|e| ModelError::InvalidInput(format!("H3ViTDecoder config: {e}")))?;

    let (audio_cfg, has_audio_vae) = if let Some(ck) = audio_vae_ck {
        let audio_comp = ck
            .component("audio_vae")
            .map_err(|e| ModelError::Weights(e.to_string()))?;
        let audio_cfg = H3AudioVaeConfig::from_config(audio_comp)
            .map_err(|e| ModelError::InvalidInput(format!("H3AudioVae config: {e}")))?;
        mount_h3_audio_vae_checkpoint(&audio_cfg, ck, store, H3_AUDIO_VAE_SLOT)
            .map_err(|e| ModelError::Weights(format!("mount H3AudioVae: {e}")))?;
        (audio_cfg, true)
    } else {
        (H3AudioVaeConfig::canonical(), false)
    };

    let mut latent_resizer = None;
    if let Some(ref up_ck) = checkpoints.latent_upscaler {
        if !up_ck.header().is_v2() {
            return Err(ModelError::Weights(
                tensorfs::format::V2_REQUIRED_ERROR.into(),
            ));
        }
        if let Some(up_comp_name) = ["upscaler", "latent_upsampler", "upsampler"]
            .into_iter()
            .find(|c| up_ck.header().component(c).is_some())
        {
            let rcfg = mount_latent_resizer_3d(up_ck, up_comp_name, store, LATENT_UPSCALER_SLOT)
                .map_err(|e| ModelError::Weights(format!("mount LatentResizer3D: {e}")))?;
            let rdt = match up_ck
                .component(up_comp_name)
                .ok()
                .and_then(|c| c.tensors.iter().find(|t| t.key == "conv_in.weight"))
                .map(|t| &t.dtype)
            {
                Some(tensorfs::format::Dtype::F32) => DType::F32,
                Some(tensorfs::format::Dtype::F16) => DType::Fp16,
                _ => DType::Bf16,
            };
            latent_resizer = Some((rcfg, rdt));
        }
    }

    let fallback_variant = weights
        .resource::<String>(VARIANT_NAME_RESOURCE_KEY)
        .map(|s| (*s).clone())
        .unwrap_or_else(|| "minimax-h3-fl2va".to_owned());
    let vae_identity = format!("{}:{vae_comp_name}", vae_ck.id().sha256);

    resources.insert(
        H3_VIDEO_META_RESOURCE_KEY.to_owned(),
        Arc::new(H3VideoSessionMeta {
            model_cfg: cfg,
            fallback_variant,
            outlier_key_blocks,
            block_norm_weights,
            video_enc_cfg: H3VaeEncoderConfig::canonical(),
            video_enc_dtype,
            video_dec_cfg,
            video_dec_dtype,
            has_decoder_proj_in,
            audio_cfg,
            has_audio_vae,
            latent_resizer,
            vae_identity,
            is_cuda: engine.is_cuda(),
            reference_memo: Mutex::new(H3ReferenceMemo::default_bounded()),
        }),
    );
    Ok(())
}

/// Resolve custom MiniMax-H3 / Orbit / Regenerate-2K request adapter overlays with deterministic
/// fingerprint short-circuiting so warm sessions reuse already-baked GPU LoRA weights (`8.7 ms`
/// warm PDD-8 path — ZERO duplicate safetensors parses or 18.4 GiB re-bakes!).
pub(crate) fn resolve_h3_request_adapters(
    hints: &EntrypointPrepareHints,
    weights: &WeightSlots,
    prev_fingerprint: Option<&[String]>,
) -> ModelResult<Option<ResolvedRequestAdapters>> {
    let prepared = hints
        .prepared_state::<MinimaxH3PreparedRequest>()
        .ok_or_else(|| {
            ModelError::Execution("missing prepared MinimaxH3PreparedRequest in hints".into())
        })?;

    match prepared.as_ref() {
        MinimaxH3PreparedRequest::Standard(req) => {
            let req = req.as_ref();
            let trunk = req.target_trunk();
            let mut checkpoints = select_minimax_h3_checkpoints_from_weights(weights, trunk);
            checkpoints.plate_lora = resolve_h3_plate_lora_from_weights(weights, req.plate)?;
            let primary_ck = checkpoints.primary.as_ref().ok_or_else(|| {
                ModelError::Weights("MiniMax-H3 GPU invoke missing primary DiT checkpoint".into())
            })?;
            let (trunk_name, effective_trunk) = resolve_effective_trunk(primary_ck, trunk);
            let plate = match (req.plate, checkpoints.plate_lora.as_deref()) {
                (Some(mode), Some(checkpoint)) => Some(BoundH3Plate {
                    mode,
                    checkpoint,
                    primary: primary_ck,
                }),
                (Some(mode), None) => {
                    return Err(ModelError::Weights(format!(
                        "missing H3 edit adapter for {}",
                        mode.as_str()
                    )));
                }
                (None, _) => None,
            };
            ensure_h3_turbo_overlay_present(req.turbo, checkpoints.pdd8_checkpoint.is_some())?;

            let mut fingerprint = vec![format!("standard:{effective_trunk:?}:turbo={}", req.turbo)];
            if req.turbo
                && let Some(ck) = checkpoints.pdd8_checkpoint.as_ref()
            {
                fingerprint.push(format!(
                    "pdd8:{effective_trunk:?}|checkpoint:{}|pdd8_overlay|{}",
                    ck.id().sha256,
                    1.0_f32.to_bits()
                ));
            }
            if let Some(p) = plate {
                fingerprint.push(format!(
                    "{}|{}|plate_lora|{}",
                    p.mode.as_str(),
                    p.checkpoint.id().sha256,
                    p.mode.default_strength().to_bits()
                ));
            }
            if prev_fingerprint == Some(fingerprint.as_slice()) {
                return Ok(None);
            }

            let cfg = load_h3_trunk_config(primary_ck, trunk_name, false)?;
            let mut stack = H3AdapterStack::new();
            let mut applied_names = Vec::new();
            let pdd8_meta = load_pdd8_turbo_into_stack(
                primary_ck,
                trunk_name,
                effective_trunk,
                &cfg,
                checkpoints.pdd8_checkpoint.as_deref(),
                req.turbo,
                &mut stack,
                &mut applied_names,
            )?;
            if let Some(p) = plate {
                if effective_trunk != MinimaxH3Variant::Ref2va {
                    return Err(ModelError::Strassen(Error::Config(
                        "H3 edit adapter requires the matching Ref2VA mode".into(),
                    )));
                }
                p.push(&mut stack)?;
                applied_names.push(p.mode.as_str().to_owned());
            }
            let lora_set = (!stack.is_empty()).then(|| Arc::new(stack.into_lora_set()));
            let plate_adapter_receipt = plate
                .map(|p| p.receipt(lora_set.as_deref()))
                .transpose()?;
            finish_h3_adapter_resolution(
                fingerprint,
                lora_set.unwrap_or_else(LoraSet::empty_arc),
                H3RequestAdapterBundle {
                    pdd8_heads: pdd8_meta.heads,
                    adaln_tables: pdd8_meta.adaln_tables,
                    pdd8_manifest_sha256: pdd8_meta.manifest_sha256,
                    applied_names,
                    plate_adapter_receipt,
                },
            )
        }
        MinimaxH3PreparedRequest::Orbit(orbit_req) => {
            let checkpoints =
                select_minimax_h3_checkpoints_from_weights(weights, MinimaxH3Variant::Ref2va);
            let primary_ck = checkpoints.primary.as_ref().ok_or_else(|| {
                ModelError::Weights("MiniMax-H3 Orbit missing primary DiT checkpoint".into())
            })?;
            let (trunk_name, effective_trunk) =
                resolve_effective_trunk(primary_ck, MinimaxH3Variant::Ref2va);
            let orb_ck = resolve_orbit_orb360_lora_from_weights(weights)?;
            ensure_h3_turbo_overlay_present(orbit_req.turbo, checkpoints.pdd8_checkpoint.is_some())?;
            let pdd8_sha = checkpoints
                .pdd8_checkpoint
                .as_ref()
                .map_or("none", |ck| ck.id().sha256.as_str());
            let fingerprint = vec![
                format!("orbit:{effective_trunk:?}:turbo={}", orbit_req.turbo),
                format!("pdd8:{pdd8_sha}"),
                format!("orb360:{}", orb_ck.id().sha256),
            ];
            if prev_fingerprint == Some(fingerprint.as_slice()) {
                return Ok(None);
            }

            let cfg = load_h3_trunk_config(primary_ck, trunk_name, false)?;
            let mut stack = H3AdapterStack::new();
            let mut applied_names = Vec::new();
            let pdd8_meta = load_pdd8_turbo_into_stack(
                primary_ck,
                trunk_name,
                effective_trunk,
                &cfg,
                checkpoints.pdd8_checkpoint.as_deref(),
                orbit_req.turbo,
                &mut stack,
                &mut applied_names,
            )?;
            let mut loaded_orb = load_orb360_lora_from_checkpoint(&orb_ck)?;
            applied_names.push(loaded_orb.name.clone());
            loaded_orb.adapter.name = format!("orb360:{}", orb_ck.id().sha256);
            stack.push(loaded_orb);
            // Keep `ResolvedRequestAdapters.loras` unshared (Arc refcount == 1) so
            // `cozy-runtime::lora_slots::append_caller_loras` can push caller LoRAs via
            // `Arc::get_mut`; Bridged pass 2 filters the live session stack via
            // `Request::with_filtered_loras`.
            finish_h3_adapter_resolution(
                fingerprint,
                Arc::new(stack.into_lora_set()),
                H3RequestAdapterBundle {
                    pdd8_heads: pdd8_meta.heads,
                    adaln_tables: pdd8_meta.adaln_tables,
                    pdd8_manifest_sha256: pdd8_meta.manifest_sha256,
                    applied_names,
                    plate_adapter_receipt: None,
                },
            )
        }
        MinimaxH3PreparedRequest::Upscale(up_req) => {
            let checkpoints =
                select_minimax_h3_checkpoints_from_weights(weights, MinimaxH3Variant::Fl2va);
            let primary_ck = checkpoints.primary.as_ref().ok_or_else(|| {
                ModelError::Weights(
                    "minimax-h3/upscale GPU invoke missing primary FL2VA DiT checkpoint".into(),
                )
            })?;
            let trunk_name = if primary_ck.header().component("transformer").is_some() {
                "transformer"
            } else {
                return Err(ModelError::Weights(
                    "minimax-h3/upscale requires the FL2VA `transformer` component".into(),
                ));
            };
            let reg_sha = checkpoints
                .upscale_lora
                .as_ref()
                .map_or("none", |c| c.id().sha256.as_str());
            let fingerprint = vec![format!(
                "upscale:{reg_sha}:{:?}:{}:{:?}",
                up_req.resolution,
                up_req.strength.to_bits(),
                up_req.preset
            )];
            if prev_fingerprint == Some(fingerprint.as_slice()) {
                return Ok(None);
            }

            let cfg = load_h3_trunk_config(primary_ck, trunk_name, false)?;
            let mut prebuilt_overlay = if let Some(ref reg_ck) = checkpoints.upscale_lora {
                let fallback_plan = Upscale2kPlan::build(
                    2,
                    (H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH),
                    up_req.resolution,
                    up_req.strength,
                    up_req.preset,
                )
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                Some(load_upscale_2k_overlay_from_checkpoint(
                    reg_ck,
                    &cfg,
                    &fallback_plan.adaln_layout,
                )?)
            } else {
                None
            };
            if prebuilt_overlay
                .as_ref()
                .is_none_or(|ov| ov.adaln_tables.is_none())
                && let Some(base_tables) =
                    load_base_adaln_tables_from_checkpoint(primary_ck, trunk_name, &cfg)?
            {
                if let Some(ref mut ov) = prebuilt_overlay {
                    ov.adaln_tables = Some(base_tables);
                } else {
                    prebuilt_overlay = Some(LoadedUpscale2kOverlay {
                        adapter_name: String::new(),
                        lora_set: None,
                        adaln_tables: Some(base_tables),
                    });
                }
            }
            let (loras, adaln_tables, applied_names) = if let Some(ov) = prebuilt_overlay {
                let names = (!ov.adapter_name.is_empty())
                    .then_some(ov.adapter_name)
                    .into_iter()
                    .collect();
                (
                    ov.lora_set.unwrap_or_else(LoraSet::empty_arc),
                    ov.adaln_tables,
                    names,
                )
            } else {
                (LoraSet::empty_arc(), None, Vec::new())
            };
            finish_h3_adapter_resolution(
                fingerprint,
                loras,
                H3RequestAdapterBundle {
                    adaln_tables,
                    applied_names,
                    ..Default::default()
                },
            )
        }
    }
}

/// Resolve per-step AdaLN modulation source on `&mut Request<'_>` (`Tables` if pruned/side-file,
/// else `.reusable()` hoisted `PrecomputedAdalnTables`!).
async fn resolve_adaln_source_on_request(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
    tables: Option<Arc<AdalnPrunedHostTables>>,
    plan: &Ref2VaPackedPlan,
    schedule: &H3DualSchedule,
) -> AuthorResult<H3AdalnSource> {
    if let Some(tables) = tables {
        return Ok(H3AdalnSource::Tables(tables));
    }
    if meta.model_cfg.modulation == MinimaxH3Modulation::AdalnPruned {
        return Err(invalid_op(
            "resolve_adaln_source",
            "an AdaLN-pruned MiniMax-H3 trunk needs its AdaLN tables",
        ));
    }

    let mut req_t_bits: Vec<u32> = Vec::new();
    let mut req_pairs_bits: Vec<(u32, u8)> = Vec::new();
    let num_steps = schedule.num_evaluations();
    for s in 0..num_steps {
        let tv = schedule.video.timesteps[s];
        let ta = schedule.audio.timesteps[s];
        req_t_bits.push(canonical_f32_bits(tv));
        req_t_bits.push(canonical_f32_bits(ta));
        if let Some(step_plan) = plan.row_timestep_plan.get(s) {
            for &u in &step_plan.unique_timesteps {
                let b = canonical_f32_bits(u);
                req_t_bits.push(b);
                req_pairs_bits.push((b, H3_TEXT_TAG));
                req_pairs_bits.push((b, H3_VIDEO_TAG));
                req_pairs_bits.push((b, H3_AUDIO_TAG));
            }
        }
        req_pairs_bits.push((canonical_f32_bits(tv), H3_VIDEO_TAG));
        req_pairs_bits.push((canonical_f32_bits(ta), H3_AUDIO_TAG));
        req_pairs_bits.push((canonical_f32_bits(1.0), H3_TEXT_TAG));
    }
    req_t_bits.sort_unstable();
    req_t_bits.dedup();
    req_pairs_bits.sort_unstable();
    req_pairs_bits.dedup();

    let req_t: Vec<f32> = req_t_bits.iter().map(|&b| f32::from_bits(b)).collect();
    let req_pairs: Vec<(f32, u8)> = req_pairs_bits
        .iter()
        .map(|&(b, tag)| (f32::from_bits(b), tag))
        .collect();
    // `PrecomputedAdalnTables::compute_on_request` keeps `sinusoid -> linear_1 -> silu -> linear_2 -> silu`
    // in strict F32 and casts `temb` to `DType::Bf16` only after the final `silu` (`cr-669`).
    let tables = PrecomputedAdalnTables::compute_on_request(
        req,
        "model",
        &meta.model_cfg,
        &req_t,
        &req_pairs,
        DType::Bf16,
    )
    .await?;
    Ok(H3AdalnSource::Precomputed(tables))
}

/// Encode multimodal Qwen3-VL prompt + references through `req.encode_text` using exact
/// `"preformatted"` presentation matching `StrassenNativeTeService` byte-for-byte.
async fn encode_h3_qwen3vl_on_request<'r>(
    req: &mut Request<'r>,
    prompt: &str,
    llm_refs: &[TextEncodeRefMedia],
    expected_text_dim: usize,
) -> AuthorResult<(Tensor<'r>, Vec<u8>)> {
    let mut formatted = String::new();
    let mut media_items: Vec<Media> = Vec::with_capacity(llm_refs.len());
    let mut audio_idx = 0usize;
    let mut pic_idx = 0usize;
    let mut vid_idx = 0usize;

    for r in llm_refs {
        match r {
            TextEncodeRefMedia::Audio => {
                // Qwen3-VL has no audio tower: `<Audio N>:` is text-only without `<__media__>`,
                // matching `TextEncodeRefMedia::Video { has_audio: true }` below and
                // `native_te_adapter.rs`.
                audio_idx += 1;
                formatted.push_str(&format!("<Audio {audio_idx}>: "));
            }
            TextEncodeRefMedia::Image(img) => {
                pic_idx += 1;
                formatted.push_str(&format!("<Picture {pic_idx}>: <__media__>"));
                let handle =
                    req.stage_host_image(HostImage::from_rgb8(img.width, img.height, img.rgb.clone())?)?;
                media_items.push(Media::Image(handle));
            }
            TextEncodeRefMedia::Video(vid) => {
                if vid.frames.is_empty() {
                    return Err(invalid_op(
                        "encode_h3_qwen3vl",
                        "TextEncodeRefMedia::Video contains 0 frames",
                    ));
                }
                if vid.has_audio {
                    audio_idx += 1;
                    formatted.push_str(&format!("<Audio {audio_idx}>: "));
                }
                vid_idx += 1;
                formatted.push_str(&format!("<Video {vid_idx}>: <__media__>"));
                let first = &vid.frames[0];
                let fps_f64 = vid.source_fps.unwrap_or(vid.sample_fps).max(0.1);
                let fps = RationalFps::new((fps_f64 * 1000.0).round().max(1.0) as u32, 1000);
                let frames_rgb: Vec<Vec<u8>> = vid.frames.iter().map(|f| f.rgb.clone()).collect();
                let frame_times: Vec<f64> = match vid.timestamps_sec.as_ref() {
                    Some(ts) if ts.len() == vid.frames.len() => ts.clone(),
                    _ => (0..vid.frames.len())
                        .map(|i| (i as f64) / fps_f64)
                        .collect(),
                };
                media_items.push(req.stage_media(HostMedia::VideoRgb8 {
                    width: first.width,
                    height: first.height,
                    source_fps: fps,
                    sample_fps: vid.sample_fps as f32,
                    frames: frames_rgb,
                    frame_times,
                    has_audio: vid.has_audio,
                })?);
            }
        }
    }
    formatted.push_str(prompt);
    if formatted.is_empty() {
        formatted.push(' ');
    }

    let te_spec = TextEncode::raw(&qwen_lm::qwen3_vl::MODEL, &formatted)
        .with_media(&media_items)
        .with_taps(Taps::single(Tap::BlockOut(49)))
        .with_special(false, true);
    let encoded = req.reusable().encode_text(TE_SLOT, &te_spec).await?;
    let hidden_last = encoded.hidden.shape().last().copied().unwrap_or(0);
    if hidden_last != expected_text_dim {
        return Err(AuthorError::InvalidShape {
            op: "encode_h3_qwen3vl".into(),
            detail: format!("Qwen3-VL hidden_dim {hidden_last} != expected {expected_text_dim}"),
        });
    }
    let token_tags = h3_token_tags_from_token_kinds(&encoded.meta.kinds);
    Ok((encoded.hidden, token_tags))
}

// ============================================================================
// Multi-GPU Ulysses Broadcast Packet
// ============================================================================

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct H3PostDenoiseMeta {
    #[serde(default)]
    effective_num_frames: u32,
    #[serde(default)]
    deliver_start_frame: usize,
    #[serde(default)]
    deliver_end_frame: usize,
    #[serde(default)]
    carried_frames: u32,
    #[serde(default)]
    carried_audio: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    splice: Option<SpliceAt>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    retake_warnings: Vec<String>,
}

#[derive(Serialize, Deserialize)]
struct H3DenoiseHeader {
    plan_hdr: Ref2VaPackedPlan,
    schedule: H3DualSchedule,
    #[serde(default)]
    start_step: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    post_meta: Option<H3PostDenoiseMeta>,
}

fn pack_h3_denoise_plan(
    mut plan: Ref2VaPackedPlan,
    schedule: H3DualSchedule,
    start_step: usize,
    resumed_hs_bf16: Option<HostTensor>,
) -> AuthorResult<DistributedPlan<H3DenoiseHeader>> {
    let v_lat = std::mem::take(&mut plan.video_latents);
    let a_lat = std::mem::take(&mut plan.audio_latents);
    let pos_bytes: Vec<u8> = std::mem::take(&mut plan.position_ids)
        .into_iter()
        .flatten()
        .flat_map(f64::to_le_bytes)
        .collect();
    let mut dplan = DistributedPlan::new(H3DenoiseHeader {
        plan_hdr: plan,
        schedule,
        start_step,
        post_meta: None,
    })
    .with_tensor(HostTensor::from_f32(&v_lat, [v_lat.len()])?)
    .with_tensor(HostTensor::from_f32(&a_lat, [a_lat.len()])?)
    .with_blob(pos_bytes);
    if let Some(hs) = resumed_hs_bf16 {
        dplan = dplan.with_tensor(hs);
    }
    Ok(dplan)
}

fn unpack_h3_denoise_plan(
    dplan: DistributedPlan<H3DenoiseHeader>,
) -> AuthorResult<(Ref2VaPackedPlan, H3DualSchedule, usize, Option<HostTensor>)> {
    let mut ts = dplan.tensors.into_iter();
    let v_ht = ts.next().ok_or_else(|| invalid_op("unpack_h3_denoise_plan", "missing video_latents"))?;
    let a_ht = ts.next().ok_or_else(|| invalid_op("unpack_h3_denoise_plan", "missing audio_latents"))?;
    let resumed_hs = ts.next();
    if ts.next().is_some() {
        return Err(invalid_op("unpack_h3_denoise_plan", "unexpected extra tensors in H3 denoise plan"));
    }
    if dplan.blobs.len() != 1 {
        return Err(invalid_op(
            "unpack_h3_denoise_plan",
            format!("expected 1 position_ids blob, got {}", dplan.blobs.len()),
        ));
    }
    let pos_blob = &dplan.blobs[0];
    if !pos_blob.len().is_multiple_of(24) {
        return Err(invalid_op("unpack_h3_denoise_plan", format!("position_ids {} B not multiple of 24", pos_blob.len())));
    }
    let mut plan = dplan.meta.plan_hdr;
    plan.video_latents = v_ht.to_f32()?;
    plan.audio_latents = a_ht.to_f32()?;
    plan.position_ids = pos_blob
        .chunks_exact(24)
        .map(|c| [
            f64::from_le_bytes(c[0..8].try_into().unwrap()),
            f64::from_le_bytes(c[8..16].try_into().unwrap()),
            f64::from_le_bytes(c[16..24].try_into().unwrap()),
        ])
        .collect();
    Ok((plan, dplan.meta.schedule, dplan.meta.start_step, resumed_hs))
}

fn pack_h3_step_checkpoint(
    plan: &Ref2VaPackedPlan,
    schedule: &H3DualSchedule,
    hidden_states_bf16: &[u8],
    start_step: usize,
    post_meta: Option<H3PostDenoiseMeta>,
) -> ModelResult<Vec<u8>> {
    let mut plan_hdr = plan.clone();
    let v_lat = std::mem::take(&mut plan_hdr.video_latents);
    let a_lat = std::mem::take(&mut plan_hdr.audio_latents);
    let pos_flat: Vec<f64> = std::mem::take(&mut plan_hdr.position_ids).into_iter().flatten().collect();
    let mut w = BinaryPacketWriter::new(&H3DenoiseHeader {
        plan_hdr,
        schedule: schedule.clone(),
        start_step,
        post_meta,
    })?;
    w.push_f32_slice(&v_lat);
    w.push_f32_slice(&a_lat);
    w.push_f64_slice(&pos_flat);
    w.push_bytes(hidden_states_bf16);
    Ok(w.finish())
}

fn unpack_h3_step_checkpoint(
    raw: &[u8],
) -> ModelResult<(Ref2VaPackedPlan, H3DualSchedule, Vec<u8>, usize, Option<H3PostDenoiseMeta>)> {
    let (mut meta, mut r) = BinaryPacketReader::open::<H3DenoiseHeader>(raw)?;
    meta.plan_hdr.video_latents = r.next_f32_vec()?;
    meta.plan_hdr.audio_latents = r.next_f32_vec()?;
    let pos_flat = r.next_f64_vec()?;
    if !pos_flat.len().is_multiple_of(3) {
        return Err(ModelError::Execution("H3 step checkpoint position_ids not multiple of 3".into()));
    }
    meta.plan_hdr.position_ids = pos_flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    let hs = r.next_bytes()?.to_vec();
    r.finish()?;
    Ok((meta.plan_hdr, meta.schedule, hs, meta.start_step, meta.post_meta))
}

#[derive(Serialize, Deserialize)]
struct H3UpscalePlanMeta {
    plan: Upscale2kPlan,
    token_tags: Vec<u8>,
    latent_frames: usize,
    target_lat_h: usize,
    target_lat_w: usize,
    win_pix_frames: u32,
}

// ============================================================================
// Media Decoding, Conditioning, Reference Memo & Streaming VAE Decode Helpers
// ============================================================================

pub(crate) struct DecodedRefMedia {
    pub(crate) kind: RefKind,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) num_frames: usize,
    pub(crate) fps: f64,
    pub(crate) rgb_frames: Vec<u8>,
    pub(crate) audio_stereo: Option<(Vec<f32>, Vec<f32>)>,
}

fn snap_to_32(v: u32) -> u32 {
    strassen_media::aspect::snap_to_multiple(v, H3_CANVAS_MULTIPLE)
}

pub(crate) fn read_media_raw_bytes(src: &MediaSource) -> Result<Vec<u8>> {
    match src {
        MediaSource::Ref { field, value } => Err(Error::Config(format!(
            "input_not_staged: field `{field}` reference `{value}` was not staged"
        ))),
        MediaSource::Staged(p) => fs::read(p).map_err(|e| {
            Error::Config(format!("failed to read media file {}: {e}", p.display()))
        }),
        MediaSource::InlineBytes(b) => Ok(b.clone()),
        _ => Err(Error::Config(
            "expected staged binary asset or inline bytes for AVContext v3".into(),
        )),
    }
}

pub(crate) fn decode_image_source(src: &MediaSource) -> Result<(u32, u32, Vec<u8>)> {
    match src {
        MediaSource::InlineRgb { width, height, rgb } => {
            let expected = (*width as usize)
                .checked_mul(*height as usize)
                .and_then(|v| v.checked_mul(3))
                .ok_or_else(|| Error::Config("inline RGB dimensions overflow".into()))?;
            if *width == 0 || *height == 0 || rgb.len() != expected {
                return Err(Error::Config(format!(
                    "inline RGB image invalid dims {width}x{height} for {} bytes",
                    rgb.len()
                )));
            }
            Ok((*width, *height, rgb.clone()))
        }
        MediaSource::Ref { field, value } => Err(Error::Config(format!(
            "input_not_staged: field `{field}` reference `{value}` was not staged"
        ))),
        MediaSource::Staged(path) => {
            strassen_media::image::decode_image_file_rgb(path).map_err(|e| {
                Error::Config(format!("failed to decode image {}: {e}", path.display()))
            })
        }
        _ => Err(Error::Config(
            "image reference must be an image file path or inline RGB buffer".into(),
        )),
    }
}

fn resolve_reference_image_grid(raw_w: u32, raw_h: u32, short_edge: u32) -> Result<(u32, u32)> {
    if raw_w == 0 || raw_h == 0 || short_edge == 0 {
        return Err(Error::Config(format!(
            "reference image dims ({raw_w}x{raw_h}) and short_edge ({short_edge}) must be positive"
        )));
    }
    let (cw, ch) = within_ratio(raw_w, raw_h);
    let min_side = cw.min(ch);
    if min_side <= short_edge {
        Ok((snap_to_32(cw), snap_to_32(ch)))
    } else {
        let scale = f64::from(short_edge) / f64::from(min_side);
        let m = f64::from(H3_CANVAS_MULTIPLE);
        let w = (((f64::from(cw) * scale / m).round_ties_even() as u32) * H3_CANVAS_MULTIPLE)
            .max(H3_CANVAS_MULTIPLE);
        let h = (((f64::from(ch) * scale / m).round_ties_even() as u32) * H3_CANVAS_MULTIPLE)
            .max(H3_CANVAS_MULTIPLE);
        Ok((w, h))
    }
}

fn qwen3_vl_span_tokens(media_info: &strassen::author::MediaInfo) -> Option<usize> {
    let cfg = qwen_lm::qwen3_vl::Qwen3VlVisionConfig::default_layout_config();
    qwen_lm::qwen3_vl::vl_layout_with_config(&cfg, media_info)
        .ok()
        .map(|layout| {
            layout
                .pieces
                .iter()
                .map(|p| match p {
                    strassen::author::MediaPiece::Span { rows, .. } => *rows as usize,
                    strassen::author::MediaPiece::Delimiter(_) => 0,
                })
                .sum()
        })
}

fn reference_image_vision_tokens(w: u32, h: u32) -> usize {
    let media_info = strassen::author::MediaInfo {
        kind: strassen::author::MediaKind::Image,
        width: w,
        height: h,
        frames: 1,
        fps: 0.0,
        sample_fps: None,
        frame_times: Vec::new(),
        samples: 0,
        sample_rate: 0,
        channels: 3,
    };
    qwen3_vl_span_tokens(&media_info)
        .unwrap_or_else(|| ((w as usize) * (h as usize)) / (16 * 16 * 2 * 2))
}

fn reference_video_vision_tokens(w: u32, h: u32, num_frames: usize, source_fps: f64) -> usize {
    let media_info = strassen::author::MediaInfo {
        kind: strassen::author::MediaKind::Video,
        width: w,
        height: h,
        frames: num_frames as u32,
        fps: source_fps as f32,
        sample_fps: Some(H3_QWEN_VIDEO_SAMPLE_FPS as f32),
        frame_times: Vec::new(),
        samples: 0,
        sample_rate: 0,
        channels: 3,
    };
    qwen3_vl_span_tokens(&media_info).unwrap_or_else(|| {
        let pair_count = num_frames.div_ceil(12).max(1).div_ceil(2);
        pair_count * reference_image_vision_tokens(w, h)
    })
}

fn default_reference_image_short_edge(profile: InferenceProfile) -> u32 {
    match profile {
        InferenceProfile::Quality | InferenceProfile::Exact => H3_REFERENCE_IMAGE_SHORT_EDGE,
        _ => H3_DEFAULT_REF_IMAGE_SHORT_EDGE,
    }
}

fn resolve_reference_image_short_edge(
    raw_image_dims: &[(u32, u32)],
    default_short_edge: u32,
    video_tokens: usize,
) -> u32 {
    if raw_image_dims.is_empty() {
        return default_short_edge;
    }
    let mut candidates = Vec::with_capacity(H3_REF_SHORT_EDGE_LADDER.len() + 1);
    candidates.push(default_short_edge);
    for &rung in &H3_REF_SHORT_EDGE_LADDER {
        if rung < default_short_edge {
            candidates.push(rung);
        }
    }
    for &edge in &candidates {
        let img_tokens: usize = raw_image_dims
            .iter()
            .filter_map(|&(w, h)| resolve_reference_image_grid(w, h, edge).ok())
            .map(|(gw, gh)| reference_image_vision_tokens(gw, gh))
            .sum();
        if video_tokens.saturating_add(img_tokens) <= H3_MAX_CONDITIONER_VISION_TOKENS {
            return edge;
        }
    }
    *candidates.last().unwrap_or(&256)
}

/// The rows of one denoise step, and into how many stretches they fall that are modulated alike.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StepRows {
    pub fewest: usize,
    pub most: usize,
    pub stretches: usize,
}

impl MinimaxH3Request {
    /// The fewest and the most rows of one denoise step as [`Ref2VaPackedPlan`] lays them out, without decoding a picture
    /// or a video: how much of a clip is thinned out depends on what it shows. The prompt's
    /// own words are taken for 128; sound that is carried in, given as a reference or kept from a clip (80 rows a second)
    /// isn't counted, nor is a file that isn't there yet. `profile` is the one it runs in, which the request may pin beside
    /// its quality.
    pub(crate) fn step_rows(&self, profile: InferenceProfile) -> Result<StepRows> {
        let geometry = |e: MinimaxH3Error| Error::Config(e.to_string());
        let redo = match &self.retake {
            Some(RetakeRequest { source_video: Some(source), .. }) => {
                Some(self.retake_window(source).map_err(|e| Error::Config(e.to_string()))?)
            }
            _ => None,
        };
        let rows_of = |w: u32, h: u32| ((w / H3_CANVAS_MULTIPLE) * (h / H3_CANVAS_MULTIPLE)) as usize;
        let pruning = clip_pruning(profile);
        let kept = |rows: usize| pruning.as_ref().map_or((rows, rows), |p| p.kept_range(rows));
        let mut may_stay = 0;
        // The words, the sound and the video itself. A picture or a carried part comes with words of its own at most.
        let mut stretches = 3;

        let plate = (self.guide_video.as_ref().filter(|_| self.retake.is_none()))
            .map(|guide| {
                let heard = self.should_encode_guide_audio();
                H3GuideWindow::resolve(self.num_frames, guide.video_frames_at_24fps(), heard)
            });
        let frames = match (&redo, &plate) {
            (Some(redo), _) => redo.sample_frames,
            (None, Some(plate)) => plate.target_frames,
            (None, None) => self.num_frames,
        };
        let target =
            H3SequenceGeometry::build(self.width, self.height, frames, 128, Vec::new()).map_err(geometry)?;
        let mut rows = target.total_tokens - if self.generate_audio { 0 } else { target.audio_tokens };
        if let Some(plate) = plate {
            let (fewest, most) = kept(plate.guide_video_latents as usize * target.rows_per_frame);
            rows += fewest + plate.guide_audio_rows;
            may_stay += most - fewest;
            stretches += 2;
        }

        let last = self.last_frame.is_some()
            || redo.as_ref().is_some_and(|redo| redo.plan.last_frame_anchor.is_some());
        let keyframes = usize::from(self.first_frame.is_some()) + usize::from(last);
        let seen = if self.qwen3vl_mode_str() == "fl2va" {
            reference_image_vision_tokens(self.width, self.height)
        } else {
            0
        };
        rows += keyframes * (target.rows_per_frame + seen);
        stretches += 3 * keyframes + 2 * usize::from(self.continuation.is_some() || self.pickup.is_some()) + 2 * usize::from(redo.is_some());

        let taken = |frames: u32| encoded_latent_frames(frames) as usize * target.rows_per_frame;
        rows += match (&self.continuation, &redo, &self.pickup) {
            // What the file holds, which needn't be what was asked for.
            (Some(context), _, _) => {
                let held = AVContext::decode_safetensors(&read_media_raw_bytes(&context.source)?).map_err(geometry)?;
                held.video.map_or(0, |v| {
                    v.shape[2] * (v.shape[3] / H3_PATCH_SIZE[1] as usize) * (v.shape[4] / H3_PATCH_SIZE[2] as usize)
                })
            }
            (None, Some(redo), _) => taken(redo.prefix_frames),
            (None, None, Some(pickup)) if pickup.take_video.is_some() => {
                taken(pickup.frames_carried(pickup.frames_before()).unwrap_or(CONTEXT_FRAMES[0]))
            }
            _ => 0,
        };
        if let Some(redo) = redo.filter(|redo| redo.suffix_frames > 0) {
            rows += taken(redo.suffix_frames);
        }

        let (mut pictures, mut vision) = (Vec::new(), 0);
        for reference in &self.references {
            match reference.kind {
                RefKind::Image if matches!(reference.source, MediaSource::PlateOpening) => {
                    pictures.push((self.width, self.height));
                }
                RefKind::Image => pictures.extend(reference.source.probe_image_dimensions()),
                RefKind::Video => {
                    let Some((frames, probe)) = reference.source.probe_video().and_then(|(probe, frames)| {
                        Some((resample_frame_count_at_fps(frames, probe.fps(), H3_FPS)?, probe))
                    }) else {
                        continue;
                    };
                    let clip = clip_canvas_size(probe.width, probe.height).map_err(geometry)?;
                    let latent_frames = encoded_latent_frames(frames as u32) as usize;
                    vision += reference_video_vision_tokens(clip.width, clip.height, frames, f64::from(H3_FPS));
                    // The text encoder sees two frames for each second: each pair with its time in words before it.
                    stretches += 2 + 2 * frames.div_ceil(12).div_ceil(2);
                    let (fewest, most) = kept(latent_frames * rows_of(clip.width, clip.height));
                    rows += fewest;
                    may_stay += most - fewest;
                    if reference.has_audio.unwrap_or(false) {
                        rows += audio_latent_num_frames(frames as u32) as usize * H3_AUDIO_CHANNELS as usize;
                    }
                }
                RefKind::Audio => {}
            }
        }
        let default_edge = default_reference_image_short_edge(profile);
        let short_edge = resolve_reference_image_short_edge(&pictures, default_edge, vision);
        for (w, h) in pictures {
            let (w, h) = resolve_reference_image_grid(w, h, short_edge)?;
            rows += rows_of(w, h);
            vision += reference_image_vision_tokens(w, h);
            stretches += 3;
        }
        Ok(StepRows { fewest: rows + vision, most: rows + vision + may_stay, stretches })
    }

    /// What a redo of a part of `source` renders.
    fn retake_window(&self, source: &MediaSource) -> AuthorResult<RetakeWindow> {
        let retake = self.retake.as_ref().ok_or_else(|| invalid_op("retake", "no part to redo"))?;
        let start_f = (retake.start_s * f64::from(H3_FPS)).round() as u32;
        let end_f = (retake.end_s * f64::from(H3_FPS)).round() as u32;
        let total_f = source
            .video_frames_at_24fps()
            .ok_or_else(|| invalid_op("retake", "couldn't read the video to redo a part of"))?
            as u32;
        if start_f >= total_f {
            return Err(invalid_op(
                "retake",
                format!(
                    "invalid retake window: start {:.2}s (frame {start_f}) is at or past source video end ({total_f} frames at {H3_FPS} fps)",
                    retake.start_s
                ),
            ));
        }
        let plan = RetakePlan::plan(start_f, end_f, total_f, false, None)
            .map_err(|e| invalid_op("RetakePlan::plan", e))?;
        if plan.lengths.len() > 1 {
            return Err(invalid_op(
                "retake",
                format!(
                    "minimax-h3 single-pass retake window [{:.2}s, {:.2}s] ({} frames) exceeds single-pass ceiling ({H3_MAX_FRAMES} frames)",
                    retake.start_s,
                    retake.end_s,
                    plan.end.saturating_sub(plan.start)
                ),
            ));
        }
        let prefix_frames = self.continuation.as_ref().map_or(RETAKE_PREFIX_FRAMES, |c| c.carry_frames);
        let replacement_frames = plan.end.saturating_sub(plan.start).max(1);
        let suffix_frames = if plan.suffix { RETAKE_SUFFIX_FRAMES } else { 0 };
        let raw_sample = align_num_frames(prefix_frames + replacement_frames + suffix_frames)
            .map_err(|e| invalid_op("align_num_frames", e))?;
        if raw_sample > H3_MAX_FRAMES {
            return Err(invalid_op(
                "retake",
                format!(
                    "minimax-h3 single-pass retake requires {raw_sample} frames, exceeding the {H3_MAX_FRAMES}-frame ({H3_MAX_DURATION_S} s) single-pass ceiling"
                ),
            ));
        }
        let sample_frames = raw_sample.max(H3_MIN_FRAMES);
        Ok(RetakeWindow { plan, prefix_frames, replacement_frames, suffix_frames, sample_frames })
    }
}

/// The part of a take that a redo renders, with the frames it carries in from before it and, unless it runs to the
/// take's end, from after it.
struct RetakeWindow {
    plan: RetakePlan,
    prefix_frames: u32,
    replacement_frames: u32,
    suffix_frames: u32,
    sample_frames: u32,
}

impl MinimaxH3UpscaleRequest {
    /// Rows of one step, which computes one window of the video, and what upscaling its latents needs before that: they are
    /// upscaled whole.
    pub(crate) fn needs(&self) -> Option<(StepRows, u64)> {
        let (probe, frames) = self.video.probe_video()?;
        let latent_frames = video_latent_num_frames(align_num_frames(frames as u32).ok()?).ok()?;
        let draft = resolve_upscale_draft_hw(probe.height, probe.width, self.resolution);
        let plan =
            Upscale2kPlan::build(latent_frames as usize, draft, self.resolution, self.strength, self.preset).ok()?;
        let rows = plan.windows.iter().map(|window| window.num_rows).max()?;
        let resizer = LatentResizer3DConfig::canonical();
        let latents = plan.upscale_passes_latent_hw.iter().map(|&hw| latent_resizer_bytes(&resizer, latent_frames as usize, hw)).max();
        Some((StepRows { fewest: rows, most: rows, stretches: 3 }, latents.unwrap_or(0)))
    }
}

impl OrbitRequest {
    pub(crate) fn step_rows(&self, profile: InferenceProfile) -> Result<StepRows> {
        let (w, h) = self.subject.probe_image_dimensions().unwrap_or((self.width, self.height));
        let pinned = self.loop_mode == OrbitLoopMode::Pinned;
        MinimaxH3Request::for_orbit(
            "",
            &self.subject_mention,
            Vec::new(),
            w,
            h,
            &self.extra_references,
            Vec::new(),
            self.width,
            self.height,
            ORBIT_GENERATED_FRAMES,
            self.seed,
            self.turbo,
            pinned,
            profile,
        )?
        .step_rows(profile)
    }
}

/// What a video is decoded for, which decides the size of its frames.
#[derive(Debug, Clone, Copy)]
pub(crate) enum VideoFor {
    /// Something to look at, at its own size.
    Reference,
    /// The motion of an edit, filling its canvas.
    Guide(u32, u32),
    /// A take to go on from or redo a part of: all of each frame, so that what is made lines up with it.
    Take(u32, u32),
}

fn resolve_video_source_grid(src_w: u32, src_h: u32, video_for: VideoFor) -> Result<(u32, u32)> {
    if src_w == 0 || src_h == 0 {
        return Err(Error::Config(format!(
            "video source must have positive dimensions, got {src_w}x{src_h}"
        )));
    }
    match video_for {
        VideoFor::Guide(width, height) | VideoFor::Take(width, height) => {
            if width == 0 || height == 0 {
                return Err(Error::Config(format!(
                    "a video's canvas must have positive dimensions, got {width}x{height}"
                )));
            }
            Ok((width, height))
        }
        VideoFor::Reference => {
            let canvas = clip_canvas_size(src_w, src_h)
                .map_err(|e| Error::Config(format!("invalid reference video geometry: {e}")))?;
            Ok((canvas.width, canvas.height))
        }
    }
}

/// Decode up to `max_frames` of a video from `from_s`, at H3's 24 fps.
pub(crate) fn decode_video_source(
    src: &MediaSource,
    video_for: VideoFor,
    include_audio: bool,
    from_s: f64,
    max_frames: usize,
) -> Result<DecodedRefMedia> {
    let path = match src {
        MediaSource::Staged(path) => path,
        MediaSource::Ref { field, value } => {
            return Err(Error::Config(format!(
                "input_not_staged: field `{field}` reference `{value}` was not staged"
            )));
        }
        _ => return Err(Error::Config("video reference must be a video file path".into())),
    };
    let fit = match video_for {
        VideoFor::Reference => FrameFit::CoverWithin(H3_MAX_CANVAS_RATIO),
        VideoFor::Guide(..) => FrameFit::Cover,
        VideoFor::Take(..) => FrameFit::Stretch,
    };
    let decoded = decode_video_file_resampled_rgb8(
        path,
        H3_FPS,
        from_s,
        max_frames,
        include_audio.then_some(H3_AUDIO_SAMPLING_RATE),
        fit,
        |w, h| {
            resolve_video_source_grid(w, h, video_for)
                .map_err(|e| strassen_media::MediaError::Config(e.to_string()))
        },
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    Ok(DecodedRefMedia {
        kind: RefKind::Video,
        width: decoded.width,
        height: decoded.height,
        num_frames: decoded.num_frames,
        fps: decoded.fps,
        rgb_frames: decoded.rgb_frames,
        audio_stereo: decoded.audio_stereo,
    })
}

/// Maximum source duration decoded for voice-timbre reference clips (`lends_voice == true`)
/// before selecting the cleanest 6.5–8.0 s voiced window (`cr-676`). Timeline-aligned / Exact
/// Audio Lock (`lends_voice == false`) references stay capped at [`H3_MAX_DURATION_S`] and 100%
/// bit-exact untouched.
const H3_VOICE_TIMBRE_MAX_DECODE_S: u32 = 30;

fn decode_audio_source(src: &MediaSource, max_duration_s: u32) -> Result<(Vec<f32>, Vec<f32>)> {
    let max_seconds = f64::from(max_duration_s);
    let (left, right) = match src {
        MediaSource::InlineAudio {
            left,
            right,
            sample_rate,
        } => {
            if *sample_rate != H3_AUDIO_SAMPLING_RATE {
                return Err(Error::Config(format!(
                    "inline audio reference sample_rate ({sample_rate} Hz) must match MiniMax-H3 audio sample rate ({H3_AUDIO_SAMPLING_RATE} Hz)"
                )));
            }
            let max_samples = (max_duration_s as usize) * (H3_AUDIO_SAMPLING_RATE as usize);
            let len = left.len().min(right.len()).min(max_samples);
            (left[..len].to_vec(), right[..len].to_vec())
        }
        MediaSource::Ref { field, value } => {
            return Err(Error::Config(format!(
                "input_not_staged: field `{field}` reference `{value}` was not staged"
            )));
        }
        MediaSource::Staged(path) => decode_audio_file_stereo_f32_max_seconds(
            path,
            H3_AUDIO_SAMPLING_RATE,
            Some(max_seconds),
        )
        .map_err(|e| Error::Config(e.to_string()))?,
        _ => {
            return Err(Error::Config(
                "audio reference must be an audio file path or inline stereo PCM".into(),
            ));
        }
    };
    if left.is_empty() || right.is_empty() {
        return Err(Error::Config(
            "audio reference decoded 0 audio samples".into(),
        ));
    }
    Ok((left, right))
}

/// Decode an `<Audio N>` reference slot.
///
/// Strictly when `r.lends_voice && generate_audio` (a voice-timbre cloning reference, NEVER
/// Exact Audio Lock / `fully_copy` / `partially_copy` / `hear_source_audio` / plate audio),
/// trims dead silence, selects the cleanest 6.5–8.0 s voiced span, and normalizes active speech
/// to `-18 dBFS` with a `-1 dBTP` soft peak limiter (`cr-676`).
fn decode_audio_reference(
    r: &H3ReferenceInput,
    generate_audio: bool,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if !r.lends_voice || !generate_audio {
        return decode_audio_source(&r.source, H3_MAX_DURATION_S);
    }
    let (raw_left, raw_right) = decode_audio_source(&r.source, H3_VOICE_TIMBRE_MAX_DECODE_S)?;
    let prep = strassen_media::preprocess_voice_timbre_reference(
        &raw_left,
        &raw_right,
        H3_AUDIO_SAMPLING_RATE,
    )
    .map_err(|e| Error::Media(e.to_string()))?;
    let s = prep.stats;
    let sr = f64::from(s.sample_rate);
    tracing::info!(
        orig_duration_s = format_args!("{:.2}", s.orig_samples as f64 / sr),
        orig_rms_db = format_args!("{:.1}", s.orig_rms_db),
        window_start_s = format_args!("{:.2}", s.window_start_sample as f64 / sr),
        window_end_s = format_args!("{:.2}", s.window_end_sample as f64 / sr),
        out_duration_s = format_args!("{:.2}", s.out_samples as f64 / sr),
        out_rms_db = format_args!("{:.1}", s.out_rms_db),
        out_voiced_rms_db = format_args!("{:.1}", s.out_voiced_rms_db),
        applied_gain_db = format_args!("{:+.1}", s.applied_gain_db),
        out_peak = format_args!("{:.3}", s.out_peak),
        voiced_fraction = format_args!("{:.2}", s.voiced_fraction),
        was_silent = s.was_silent,
        "minimax-h3 voice-timbre audio reference preprocessed"
    );
    Ok((prep.left, prep.right))
}

fn decode_all_reference_media(
    references: &[H3ReferenceInput],
    plate: Option<&DecodedRefMedia>,
    default_short_edge: u32,
    generate_audio: bool,
) -> Result<Vec<DecodedRefMedia>> {
    enum RawRefSlot {
        Image { w: u32, h: u32, rgb: Vec<u8> },
        Ready(DecodedRefMedia),
    }

    let mut slots = Vec::with_capacity(references.len());
    let mut raw_image_dims = Vec::new();
    let mut video_tokens = 0usize;

    for r in references {
        match r.kind {
            RefKind::Image => {
                let (w, h, rgb) = if matches!(r.source, MediaSource::PlateOpening) {
                    let guide = plate.ok_or_else(|| Error::Config("missing edit plate".into()))?;
                    let frame = (guide.width as usize)
                        .checked_mul(guide.height as usize)
                        .and_then(|pixels| pixels.checked_mul(3))
                        .and_then(|bytes| guide.rgb_frames.get(..bytes))
                        .filter(|frame| !frame.is_empty())
                        .ok_or_else(|| Error::Config("edit plate has no opening frame".into()))?;
                    (guide.width, guide.height, frame.to_vec())
                } else {
                    decode_image_source(&r.source)?
                };
                raw_image_dims.push((w, h));
                slots.push(RawRefSlot::Image { w, h, rgb });
            }
            RefKind::Video => {
                let vid = decode_video_source(
                    &r.source,
                    VideoFor::Reference,
                    r.has_audio.unwrap_or(false),
                    0.0,
                    usize::MAX,
                )?;
                video_tokens = video_tokens.saturating_add(reference_video_vision_tokens(
                    vid.width,
                    vid.height,
                    vid.num_frames,
                    vid.fps,
                ));
                slots.push(RawRefSlot::Ready(vid));
            }
            RefKind::Audio => {
                let (left, right) = decode_audio_reference(r, generate_audio)?;
                slots.push(RawRefSlot::Ready(DecodedRefMedia {
                    kind: RefKind::Audio,
                    width: 0,
                    height: 0,
                    num_frames: 0,
                    fps: f64::from(H3_FPS),
                    rgb_frames: Vec::new(),
                    audio_stereo: Some((left, right)),
                }));
            }
        }
    }

    let resolved_edge =
        resolve_reference_image_short_edge(&raw_image_dims, default_short_edge, video_tokens);
    let mut out = Vec::with_capacity(slots.len());
    for slot in slots {
        match slot {
            RawRefSlot::Image { w, h, rgb } => {
                let (grid_w, grid_h) = resolve_reference_image_grid(w, h, resolved_edge)?;
                let fitted = cover_within_aspect(&rgb, w, h, grid_w, grid_h, H3_MAX_CANVAS_RATIO)
                    .map_err(|e| Error::Media(e.to_string()))?;
                out.push(DecodedRefMedia {
                    kind: RefKind::Image,
                    width: grid_w,
                    height: grid_h,
                    num_frames: 1,
                    fps: f64::from(H3_FPS),
                    rgb_frames: fitted,
                    audio_stereo: None,
                });
            }
            RawRefSlot::Ready(media) => out.push(media),
        }
    }
    Ok(out)
}

fn decode_and_resize_image(
    src: &MediaSource,
    target_w: u32,
    target_h: u32,
) -> Result<TextEncodeRgbImage> {
    if target_w == 0 || target_h == 0 {
        return Err(Error::Config(format!(
            "target image dimensions must be positive, got {target_w}x{target_h}"
        )));
    }
    let (w, h, rgb) = decode_image_source(src)?;
    let resized = strassen_media::fit::cover(&rgb, w, h, target_w, target_h)
        .map_err(|e| Error::Media(e.to_string()))?;
    Ok(TextEncodeRgbImage::new(target_w, target_h, resized, None))
}

enum PreparedVisualCondition {
    Cached {
        shape: [usize; 5],
        latents: Vec<f32>,
    },
    PendingEncode {
        key: H3ReferenceMemoKey,
        ncthw: Vec<f32>,
        num_frames: usize,
        height: u32,
        width: u32,
    },
}

fn build_reference_memo_key(
    vae_identity: &str,
    is_cuda: bool,
    enc_dtype: DType,
    rgb_frames: &[u8],
    num_frames: usize,
    height: u32,
    width: u32,
    v_channels: usize,
) -> H3ReferenceMemoKey {
    H3ReferenceMemoKey {
        vae_identity: vae_identity.to_owned(),
        device_kind: if is_cuda { "cuda" } else { "cpu" },
        encoder_dtype: match enc_dtype {
            DType::Bf16 => "bf16",
            DType::Fp16 => "f16",
            _ => "f32",
        },
        num_frames,
        height,
        width,
        v_channels,
        seed: CONDITION_POSTERIOR_SEED,
        pixels_sha256: sha256_digest(rgb_frames),
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_visual_condition_cpu(
    memo: &mut H3ReferenceMemo,
    vae_identity: &str,
    is_cuda: bool,
    enc_dtype: DType,
    rgb_frames: &[u8],
    num_frames: usize,
    height: u32,
    width: u32,
    v_channels: usize,
) -> Result<PreparedVisualCondition> {
    let key = build_reference_memo_key(
        vae_identity,
        is_cuda,
        enc_dtype,
        rgb_frames,
        num_frames,
        height,
        width,
        v_channels,
    );
    if let Some((shape, latents)) = memo.get(&key) {
        return Ok(PreparedVisualCondition::Cached { shape, latents });
    }
    let ncthw =
        normalize_rgb8_frames_to_ncthw(rgb_frames, num_frames, height as usize, width as usize)
            .map_err(|e| Error::Config(format!("normalize_rgb8_frames_to_ncthw failed: {e}")))?;
    Ok(PreparedVisualCondition::PendingEncode {
        key,
        ncthw,
        num_frames,
        height,
        width,
    })
}

#[allow(clippy::too_many_arguments)]
async fn encode_visual_condition_on_request(
    req: &mut Request<'_>,
    enc_cfg: &H3VaeEncoderConfig,
    enc_dtype: DType,
    ncthw: &[f32],
    num_frames: usize,
    height: u32,
    width: u32,
    progress_stage: &str,
) -> AuthorResult<([usize; 5], Vec<f32>)> {
    let shape = [1usize, 3, num_frames, height as usize, width as usize];
    let out = encode_h3_vae_condition_f32_with_stage(
        req,
        VAE_ENCODER_SLOT,
        enc_cfg,
        ncthw,
        shape,
        enc_dtype,
        true,
        Some(CONDITION_POSTERIOR_SEED),
        progress_stage,
    )
    .await
    .map_err(|e| e.into_author_error("h3_vae_encode_condition"))?;
    Ok((out.1, out.0))
}

async fn finish_visual_condition_on_request(
    prep: PreparedVisualCondition,
    meta: &H3VideoSessionMeta,
    req: &mut Request<'_>,
) -> AuthorResult<([usize; 5], Vec<f32>)> {
    match prep {
        PreparedVisualCondition::Cached { shape, latents } => Ok((shape, latents)),
        PreparedVisualCondition::PendingEncode {
            key,
            ncthw,
            num_frames,
            height,
            width,
        } => {
            if let Some((shape, latents)) = meta
                .reference_memo
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_if_present(&key)
            {
                return Ok((shape, latents));
            }
            let (shape, latents) = encode_visual_condition_on_request(
                req,
                &meta.video_enc_cfg,
                meta.video_enc_dtype,
                &ncthw,
                num_frames,
                height,
                width,
                H3_VAE_ENCODE_PROGRESS_STAGE,
            )
            .await?;
            meta.reference_memo
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(key, shape, latents.clone());
            Ok((shape, latents))
        }
    }
}

async fn encode_audio_condition_on_request(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
    left: &[f32],
    right: &[f32],
) -> AuthorResult<Vec<f32>> {
    if !meta.has_audio_vae {
        return Err(AuthorError::MissingWeight {
            slot: H3_AUDIO_VAE_SLOT.into(),
            key: "audio_vae".into(),
        });
    }
    let cfg = &meta.audio_cfg;
    let n_samples = left.len().min(right.len());
    if n_samples == 0 {
        return Err(invalid_op(
            "encode_audio_condition",
            "cannot encode empty (0-sample) audio condition",
        ));
    }
    let hop = cfg.hop_length();
    let padded = n_samples.max(hop).div_ceil(hop) * hop;
    let ticks = padded / hop;
    let mut stereo = vec![0.0_f32; 2 * padded];
    stereo[..n_samples].copy_from_slice(&left[..n_samples]);
    stereo[padded..padded + n_samples].copy_from_slice(&right[..n_samples]);
    let mask_f32 = build_causal_attn_mask_f32(ticks);
    let pcm_dev = req
        .import(HostTensor::from_f32(&stereo, vec![2, 1, padded])?)
        .await?;
    let mask_dev = req
        .import(HostTensor::from_f32(&mask_f32, vec![1, 1, ticks, ticks])?)
        .await?;
    let out_dev = req
        .compute(&(&pcm_dev, &mask_dev), |ops, (p, m)| {
            let sc = ops.slot(H3_AUDIO_VAE_SLOT)?;
            forward_h3_audio_encode(&sc, cfg, p, m)
        })
        .await?;
    let raw_2ct = req.readback(&out_dev).await?.to_f32()?;
    Ok(normalize_and_pack_stereo_audio_latents(cfg, &raw_2ct, ticks))
}

async fn decode_audio_stereo_on_request(
    req: &mut Request<'_>,
    cfg: &H3AudioVaeConfig,
    packed_rows_f32: &[f32],
    audio_rows: usize,
    audio_cols: usize,
) -> AuthorResult<(Vec<f32>, Vec<f32>)> {
    let ticks = audio_rows / 2;
    if ticks == 0 || audio_cols != cfg.latent_channels {
        return Err(AuthorError::InvalidShape {
            op: "decode_audio_stereo".into(),
            detail: format!(
                "invalid stereo audio latent shape [{audio_rows}, {audio_cols}] (expected [2*T, {}])",
                cfg.latent_channels
            ),
        });
    }
    let denorm_2ct = unpack_and_denormalize_stereo_audio_latents(cfg, packed_rows_f32, ticks);
    let lat_dev = req
        .import(HostTensor::from_f32(
            &denorm_2ct,
            vec![2, cfg.latent_channels, ticks],
        )?)
        .await?;
    let out_dev = req
        .compute(&lat_dev, |ops, lat| {
            let sc = ops.slot(H3_AUDIO_VAE_SLOT)?;
            forward_h3_audio_decode(&sc, cfg, lat)
        })
        .await?;
    let pcm_f32 = req.readback(&out_dev).await?.to_f32()?;
    let samples = pcm_f32.len() / 2;
    Ok((
        pcm_f32[..samples].to_vec(),
        pcm_f32[samples..2 * samples].to_vec(),
    ))
}

/// A video being written: its settings, its sound (left and right side) and its writer, which an OOM retry starts anew.
type H3Mp4<'m> = (&'m Mp4StreamWriterConfig, Option<(&'m [f32], &'m [f32])>, &'m mut Option<Mp4StreamWriter>);

struct H3VideoDecodeState<'r, 'm, S> {
    tile_ctx: H3VaeTileContext<'r>,
    user: &'m mut S,
    mp4: Option<H3Mp4<'m>>,
}

/// Unified symmetric single-GPU & multi-GPU MiniMax-H3 tiled Video VAE decode on
/// [`strassen_model::tiled_vae::decode_tiled_distributed`]: called by both rank 0 (`rank0 = Some(...)`)
/// and every follower rank (`rank0 = None`), preserving warm DiT arenas on spacious GPUs,
/// direct P2P `<= 64 MiB` gather, and gang-coordinated OOM retry with zero-duplicate MP4 restart.
async fn decode_h3_video_tiled_on_request<'r, S>(
    req: &mut Request<'r>,
    meta: &H3VideoSessionMeta,
    rank0: Option<(&[f32], [usize; 5], Option<H3Mp4<'_>>)>,
    state: &mut S,
    mut on_reset: impl FnMut(&mut S),
    mut on_frames: impl FnMut(&mut S, Option<&mut Mp4StreamWriter>, Rgb8FrameChunk) -> crate::Result<()>,
) -> AuthorResult<usize> {
    let (rank0_plan, rank0_oom, z_denorm_owned, rank0_shape, mp4) = match rank0 {
        Some((z_host_f32, latent_shape, mp4)) => {
            let prep = (|| {
                let z_denorm = denormalize_h3_video_latents_f32(&meta.video_dec_cfg, z_host_f32)
                    .map_err(|e| e.into_author_error("h3_vit_video_denorm"))?;
                let (plan, oom) =
                    prepare_h3_video_tiled_plan(req, &meta.video_dec_cfg, latent_shape)?;
                Ok::<_, AuthorError>((plan, oom, z_denorm))
            })();
            match prep {
                Ok((plan, oom, z_denorm)) => (
                    Some(plan),
                    Some(oom),
                    Some(z_denorm),
                    Some(latent_shape),
                    mp4,
                ),
                Err(err) => {
                    if req.distributed().rank().is_distributed() {
                        let _ = req.distributed().all_true(false);
                    }
                    return Err(err);
                }
            }
        }
        None => (None, None, None, None, None),
    };
    let local_ready =
        meta.video_dec_cfg.mode == H3DecoderMode::Video3d && meta.has_decoder_proj_in;
    let mut decode_state = H3VideoDecodeState {
        tile_ctx: H3VaeTileContext::new(),
        user: state,
        mp4,
    };
    decode_tiled_distributed(
        req,
        rank0_plan,
        rank0_oom,
        local_ready,
        meta.video_dec_dtype,
        z_denorm_owned.as_deref().zip(rank0_shape),
        &mut decode_state,
        |st| {
            st.tile_ctx.clear();
            on_reset(st.user);
            if let Some((mp4_cfg, sound, writer_slot)) = st.mp4.as_mut() {
                drop(writer_slot.take());
                **writer_slot = Some(Mp4StreamWriter::start((*mp4_cfg).clone(), *sound).map_err(|e| {
                    invalid_op("Mp4StreamWriter::start", format!("retry failed: {e}"))
                })?);
            }
            Ok(())
        },
        |st, chunk| {
            let writer_opt = st
                .mp4
                .as_mut()
                .map(|(.., writer_slot)| {
                    writer_slot
                        .as_mut()
                        .expect("mp4_writer initialized before streaming decode")
                });
            on_frames(st.user, writer_opt, chunk)
                .map_err(|e| e.into_author_error("h3_vit_video_decode"))?;
            Ok(())
        },
        async |req, st, tiles, tile_shape| {
            st.tile_ctx
                .decode_tile_chunk(
                    req,
                    VAE_DECODER_SLOT,
                    &meta.video_dec_cfg,
                    tiles,
                    tile_shape,
                    meta.video_dec_dtype,
                )
                .await
        },
    )
    .await
}

/// Stream-decode normalized H3 video latents with canonical `256×256` spatial tiling, typed
/// VRAM OOM retry, optional multi-GPU temporal window parallelism, audio muxing, and verification.
#[allow(clippy::too_many_arguments)]
async fn stream_decode_and_mux_h3_mp4<'r, S>(
    req: &mut Request<'r>,
    meta: &H3VideoSessionMeta,
    z_host_f32: &[f32],
    latent_shape: [usize; 5],
    mp4_cfg: &Mp4StreamWriterConfig,
    audio: Option<(&[f32], &[f32])>,
    expected_frames: usize,
    state: &mut S,
    on_reset: impl FnMut(&mut S),
    mut on_frames: impl FnMut(&mut S, &mut Mp4StreamWriter, Rgb8FrameChunk) -> crate::Result<()>,
) -> AuthorResult<Mp4WriteSummary> {
    let mut mp4_writer = match (|| {
        if !ffmpeg_available() {
            return Err(invalid_op(
                "ffmpeg",
                "ffmpeg is required on PATH for MiniMax-H3 BT.709 H.264+AAC MP4 muxing",
            ));
        }
        Mp4StreamWriter::start(mp4_cfg.clone(), audio)
            .map(Some)
            .map_err(|e| invalid_op("Mp4StreamWriter::start", e))
    })() {
        Ok(w) => w,
        Err(err) => {
            if req.distributed().rank().is_distributed() {
                let _ = req.distributed().all_true(false);
            }
            return Err(err);
        }
    };
    let _ = decode_h3_video_tiled_on_request(
        req,
        meta,
        Some((z_host_f32, latent_shape, Some((mp4_cfg, audio, &mut mp4_writer)))),
        state,
        on_reset,
        |st, writer_opt, chunk| {
            let writer = writer_opt.expect("mp4_writer present in stream_decode_and_mux_h3_mp4");
            on_frames(st, writer, chunk)
        },
    )
    .await?;
    mp4_writer
        .take()
        .expect("mp4_writer initialized")
        .finish_verified(expected_frames)
        .map_err(|e| invalid_op("Mp4StreamWriter::finish_verified", e))
}

/// Upstream causal lead-in duration (`_SOUND_LEAD_S = 5` seconds, `packages/minimax-h3/minimax_h3/official.py:142`)
/// encoded before pickup/retake seams so the AudioVAE causal Transformer `pre_block` enters the
/// join with warm context before slicing the trailing `AUDIO_TICKS` (40 ticks = 1.0 s) (`cr-669`).
const H3_AUDIO_CARRIED_LEAD_IN_S: usize = 5;
/// Canonical MiniMax-H3 AudioVAE hop length (`2 * 4 * 4 * 5 * 5 = 800` samples = 25 ms at 32 kHz).
const H3_AUDIO_DEFAULT_HOP: usize = 800;

/// Extract up to `_SOUND_LEAD_S = 5` seconds (`5 * 32_000 = 160_000` samples) of stereo PCM
/// ending at `seam_sample`, aligned to an exact multiple of `hop` (`>= 1.0 s` = `32_000` samples)
/// so the encoded trailing `AUDIO_TICKS` (40) ticks align cleanly to `seam_sample` with zero drift.
fn extract_h3_carried_audio_lead_in(
    left: &[f32],
    right: &[f32],
    seam_sample: isize,
    hop: usize,
) -> (Vec<f32>, Vec<f32>) {
    let sr = H3_AUDIO_SAMPLING_RATE as usize;
    let hop = hop.max(1);
    let min_samples = sr.div_ceil(hop) * hop;
    let max_samples = (H3_AUDIO_CARRIED_LEAD_IN_S * sr).div_ceil(hop) * hop;
    let src_len = left.len().min(right.len()) as isize;
    let avail = seam_sample.max(0).min(src_len) as usize;
    let window_samples = avail.clamp(min_samples, max_samples).div_ceil(hop) * hop;
    let start = seam_sample - window_samples as isize;
    extract_stereo_audio_window(left, right, start, window_samples)
}

/// Decode up to `H3_AUDIO_CARRIED_LEAD_IN_S` (5 s) of stereo PCM ending at `end_s` directly from
/// a staged video source (without decoding extra RGB video frames), returning `None` if the file
/// has no audio track (`cr-669`).
fn decode_video_audio_lead_in(
    src: &MediaSource,
    end_s: f64,
    hop: usize,
) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
    let path = match src {
        MediaSource::Staged(path) => path,
        MediaSource::Ref { field, value } => {
            return Err(Error::Config(format!(
                "input_not_staged: field `{field}` reference `{value}` was not staged"
            )));
        }
        _ => return Ok(None),
    };
    let end_s = end_s.max(0.0);
    let lead_s = H3_AUDIO_CARRIED_LEAD_IN_S as f64;
    let from_s = (end_s - lead_s).max(0.0);
    let dur_s = (end_s - from_s).max(0.0);
    let sound = Mp4Reader::read_audio_stereo_f32(
        path,
        H3_AUDIO_SAMPLING_RATE,
        Some(from_s),
        Some(dur_s + 0.05),
    )
    .map_err(|e| Error::Config(format!("couldn't read carried lead-in audio {}: {e}", path.display())))?;
    if sound.left.is_empty() || sound.right.is_empty() {
        return Ok(None);
    }
    let seam_sample = (dur_s * f64::from(H3_AUDIO_SAMPLING_RATE)).round() as isize;
    Ok(Some(extract_h3_carried_audio_lead_in(
        &sound.left,
        &sound.right,
        seam_sample,
        hop,
    )))
}

fn extract_h3_audio_window_at_frame(
    audio: &Option<(Vec<f32>, Vec<f32>)>,
    frame: usize,
    backward_lead_in: bool,
) -> Option<(Vec<f32>, Vec<f32>)> {
    audio.as_ref().map(|(l, r)| {
        if backward_lead_in {
            let sample = ((frame as f64 / f64::from(H3_FPS)) * f64::from(H3_AUDIO_SAMPLING_RATE))
                .round() as isize;
            extract_h3_carried_audio_lead_in(l, r, sample, H3_AUDIO_DEFAULT_HOP)
        } else {
            extract_stereo_audio_window_at_frame(
                l,
                r,
                frame,
                f64::from(H3_FPS),
                H3_AUDIO_SAMPLING_RATE,
                H3_AUDIO_SAMPLING_RATE as usize,
                false,
            )
        }
    })
}

// ============================================================================
// Standard MiniMax-H3 Live Execution (generate / edit / retake / segment / orbit)
// ============================================================================

/// Output representation requested from [`execute_minimax_h3_with_request`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum H3VideoOutputMode {
    /// Standard path: stream-decode directly into a BT.709 H.264(+AAC) MP4 container.
    MuxMp4,
    /// Raw RGB8 path (used by Orbit): skip intermediate MP4 encode/decode and AudioVAE decode,
    /// returning raw decoded RGB8 frames for lossless trimming/splicing and one single final encode.
    RawRgb8,
}

/// Completed MiniMax-H3 video output returned by internal executors before emitting onto `RunCtx`.
#[derive(Default)]
pub struct MinimaxH3ExecOutput {
    pub mp4_bytes: Vec<u8>,
    /// Populated only in [`H3VideoOutputMode::RawRgb8`] (`num_frames * width * height * 3` bytes).
    pub raw_rgb8_frames: Option<Vec<u8>>,
    pub has_audio: bool,
    pub audio_sample_rate: u32,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    /// Frames a second, `(num, den)`.
    pub fps: (u32, u32),
    pub duration_s: f64,
    /// The frames the new part starts at, and where the video it went into goes on.
    pub seams: Vec<u32>,
    pub av_context_safetensors: Option<Vec<u8>>,
    pub av_context_provenance: Option<String>,
    pub effective_prompt: String,
    pub plate_mode: Option<PlateMode>,
    pub plate_adapter: Option<Value>,
    pub turbo: bool,
    pub hear_source_audio: bool,
    pub generate_audio: bool,
    pub steps: usize,
    pub seed: u64,
    pub adapter_names: Vec<String>,
    pub peak_vram_bytes: u64,
    pub warnings: Vec<String>,
    pub upscale_resolution: Option<UpscaleResolution>,
    pub upscale_strength: Option<f64>,
    /// When `Some`, replaces the standard `duration_s`/`audio_sample_rate` entries in `video_meta`.
    pub override_video_meta: Option<BTreeMap<String, Value>>,
    /// When `Some`, replaces the standard `prompt`/`width`/`height`/etc. entries in `output_meta`.
    pub override_output_meta: Option<BTreeMap<String, Value>>,
    pub follower_completed: bool,
}

impl MinimaxH3ExecOutput {
    fn follower_completed(peak_vram_bytes: u64) -> Self {
        Self {
            peak_vram_bytes,
            follower_completed: true,
            ..Default::default()
        }
    }
}

/// Execute a standard MiniMax-H3 request on ONE unified [`Request<'_>`] (ZERO
/// `dit_host`/`aux_host` split!).
struct RetakeExecutionPlan {
    plan: RetakePlan,
    /// The frames of the take around the redo, the first of them its frame `source_from`.
    source: DecodedRefMedia,
    source_from: usize,
    /// Up to 5 s (`_SOUND_LEAD_S`) of stereo PCM ending at `plan.start` for warm causal AudioVAE
    /// prefix encoding (`cr-669`).
    prefix_audio_lead_in: Option<(Vec<f32>, Vec<f32>)>,
    prefix_frames: u32,
    replacement_frames: u32,
    sample_frames: u32,
}

struct H3FreshDecodedInputs {
    decoded_refs: Vec<DecodedRefMedia>,
    decoded_guide: Option<DecodedRefMedia>,
    decoded_first: Option<TextEncodeRgbImage>,
    decoded_last: Option<TextEncodeRgbImage>,
    retake_exec: Option<RetakeExecutionPlan>,
}

struct H3EncodedPrompt<'r> {
    hidden: Tensor<'r>,
    token_tags: Vec<u8>,
}

struct H3EncodedGuide {
    shape: [usize; 5],
    video: Vec<f32>,
    audio: Option<Vec<f32>>,
    rgb_guide: Option<PcrgRgbVideoGuide>,
}

struct H3EncodedConditions {
    effective_num_frames: u32,
    plate_num_frames: Option<usize>,
    carried_context: Option<AVContext>,
    suffix_context: Option<AVContext>,
    ref_entries: Vec<RefLayoutEntry>,
    owned_vis_conds: Vec<([usize; 5], Vec<f32>)>,
    owned_vis_rgb_guides: Vec<Option<PcrgRgbVideoGuide>>,
    /// Per-visual-condition RGB guides for non-edit `RefKind::Image` references eligible for
    /// post-VAE border-connected white-margin token pruning (`cr-677`); `None` for edit images,
    /// `PlateOpening`, videos, and carried/suffix contexts.
    owned_image_rgb_guides: Vec<Option<SpatialRgbGuide>>,
    owned_aud_conds: Vec<Vec<f32>>,
    /// Clean (`t = 1.0`) target-aligned audio latents, and the tick after `target_video[0]` they start
    /// at, for [`Ref2VaPackedPlan::apply_locked_target_audio`]'s Q1 Exact Audio Lock
    /// (`hear_source_audio=true, generate_audio=false` with `<Audio 1>` or `<Video 1>` audio).
    owned_locked_audio: Option<(usize, Vec<f32>)>,
    owned_guide: Option<H3EncodedGuide>,
    owned_anchors: Vec<([usize; 5], Vec<f32>, KeyframeAnchor)>,
}

/// Complete denoise-ready pipeline state connecting Stages 1–4 (or the `cr-497` resume fast-path)
/// to the unified `leader_prepare_then_run` denoise & decode stage.
struct H3PreparedDenoiseState<'r> {
    plan: Ref2VaPackedPlan,
    schedule: H3DualSchedule,
    start_step: usize,
    encoded_hidden: Option<Tensor<'r>>,
    resumed_hs_bf16: Option<HostTensor>,
    post_meta: H3PostDenoiseMeta,
}

enum H3InputPreparation<'r> {
    Resumed(H3PreparedDenoiseState<'r>),
    Fresh(H3FreshDecodedInputs),
}

struct H3LeaderLocal<'a, 'r> {
    h3_req: Cow<'a, MinimaxH3Request>,
    work_dir: PathBuf,
    encoded_hidden: Option<Tensor<'r>>,
    post_meta: H3PostDenoiseMeta,
}

struct H3DecodedMuxResult {
    mp4_bytes: Vec<u8>,
    video: Mp4Probe,
    num_frames: u32,
    seams: Vec<u32>,
    sound_warning: Option<String>,
    video_ncthw_f32: Vec<f32>,
    f_lat: usize,
    h_lat: usize,
    w_lat: usize,
}

/// Step-boundary resume & yield policy for [`execute_minimax_h3_with_request`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct H3ResumePolicy {
    pub allow_resume: bool,
    pub allow_yield: bool,
}

impl H3ResumePolicy {
    pub(crate) const RESUMABLE: Self = Self {
        allow_resume: true,
        allow_yield: true,
    };
    pub(crate) const NON_RESUMABLE: Self = Self {
        allow_resume: false,
        allow_yield: false,
    };
}

/// Stage 1: Either restore a `cr-497` step-boundary resume checkpoint (skipping Stages 2–4)
/// or decode public references, anchors, and retake plan on rank 0.
fn prepare_or_resume_h3_inputs<'r>(
    req: &mut Request<'r>,
    eff_req: &MinimaxH3Request,
    profile: InferenceProfile,
    text_dim: usize,
    allow_resume: bool,
) -> AuthorResult<H3InputPreparation<'r>> {
    if allow_resume
        && let Some(resume_bytes) = req.resume_checkpoint().map(|b| b.to_vec())
    {
        let (plan, schedule, hidden_states_bf16, start_step, post_meta_opt) =
            unpack_h3_step_checkpoint(&resume_bytes).map_err(|e| {
                AuthorError::InvalidOp {
                    op: "unpack_h3_step_checkpoint".into(),
                    detail: e.to_string(),
                }
            })?;
        let post_meta = post_meta_opt.unwrap_or_else(|| H3PostDenoiseMeta {
            effective_num_frames: eff_req.num_frames,
            deliver_start_frame: 0,
            deliver_end_frame: eff_req.num_frames as usize,
            ..Default::default()
        });
        let text_rows = plan.text_indices.len();
        let resumed_hs_bf16 = if text_rows > 0 {
            Some(HostTensor::from_raw(
                TensorDesc::contiguous(vec![text_rows, text_dim], DType::Bf16),
                hidden_states_bf16,
            )?)
        } else {
            None
        };
        return Ok(H3InputPreparation::Resumed(H3PreparedDenoiseState {
            plan,
            schedule,
            start_step,
            encoded_hidden: None,
            resumed_hs_bf16,
            post_meta,
        }));
    }

    let guide = eff_req.guide_video.as_ref().filter(|_| eff_req.retake.is_none());
    let needs_opening = eff_req
        .references
        .iter()
        .any(|r| matches!(r.source, MediaSource::PlateOpening));
    let decoded_guide = guide
        .filter(|_| needs_opening)
        .map(|src| {
            let frame_cap = H3GuideWindow::resolve(eff_req.num_frames, None, false).target_frames;
            decode_video_source(
                src,
                VideoFor::Guide(eff_req.width, eff_req.height),
                eff_req.should_encode_guide_audio(),
                0.0,
                frame_cap as usize,
            )
        })
        .transpose()?;
    let decoded_refs = decode_all_reference_media(
        &eff_req.references,
        decoded_guide.as_ref(),
        default_reference_image_short_edge(profile),
        eff_req.generate_audio,
    )?;
    let decoded_first = match eff_req.first_frame.as_ref() {
        Some(src) => Some(decode_and_resize_image(src, eff_req.width, eff_req.height)?),
        None => None,
    };
    let mut decoded_last = match eff_req.last_frame.as_ref() {
        Some(src) => Some(decode_and_resize_image(src, eff_req.width, eff_req.height)?),
        None => None,
    };

    let retake_exec: Option<RetakeExecutionPlan> = if let Some(ref retake) = eff_req.retake {
        if let Some(ref src_vid) = retake.source_video {
            let RetakeWindow { plan, prefix_frames, replacement_frames, suffix_frames, sample_frames } =
                eff_req.retake_window(src_vid)?;
            let source_from = (plan.start as usize).saturating_sub(CONTEXT_FRAMES[2] as usize);
            let source_to = (plan.end + suffix_frames) as usize;
            let want_retake_audio = eff_req.generate_audio || eff_req.hear_source_audio;
            let source = decode_video_source(
                src_vid,
                VideoFor::Take(eff_req.width, eff_req.height),
                want_retake_audio,
                source_from as f64 / f64::from(H3_FPS),
                source_to - source_from,
            )?;
            let prefix_audio_lead_in = if want_retake_audio && source.audio_stereo.is_some() {
                decode_video_audio_lead_in(
                    src_vid,
                    plan.start as f64 / f64::from(H3_FPS),
                    H3_AUDIO_DEFAULT_HOP,
                )?
            } else {
                None
            };
            if decoded_last.is_none()
                && let Some(anchor_f) = plan.last_frame_anchor
                && source.num_frames > 0
            {
                let idx = (anchor_f as usize)
                    .saturating_sub(1 + source_from)
                    .min(source.num_frames - 1);
                let fb = (source.width as usize) * (source.height as usize) * 3;
                decoded_last = Some(TextEncodeRgbImage::new(
                    source.width,
                    source.height,
                    source.rgb_frames[idx * fb..(idx + 1) * fb].to_vec(),
                    None,
                ));
            }
            Some(RetakeExecutionPlan {
                plan,
                source,
                source_from,
                prefix_audio_lead_in,
                prefix_frames,
                replacement_frames,
                sample_frames,
            })
        } else {
            let start_f = (retake.start_s * f64::from(H3_FPS)).round() as u32;
            let end_f = (retake.end_s * f64::from(H3_FPS)).round() as u32;
            let total_f = end_f.max(eff_req.num_frames).max(start_f + 40);
            let _ = RetakePlan::plan(start_f, end_f, total_f, true, None)
                .map_err(|e| invalid_op("RetakePlan::plan", e))?;
            None
        }
    } else {
        None
    };

    Ok(H3InputPreparation::Fresh(H3FreshDecodedInputs {
        decoded_refs,
        decoded_guide,
        decoded_first,
        decoded_last,
        retake_exec,
    }))
}

/// Stage 2: Build multimodal Qwen3-VL prompt references (never including plate `guide_video`)
/// and encode text + reference hidden states on device.
async fn encode_h3_prompt_conditioning<'r>(
    req: &mut Request<'r>,
    eff_req: &MinimaxH3Request,
    fresh: &H3FreshDecodedInputs,
    text_dim: usize,
) -> AuthorResult<H3EncodedPrompt<'r>> {
    let mut llm_refs: Vec<TextEncodeRefMedia> = Vec::with_capacity(fresh.decoded_refs.len() + 2);
    for dr in &fresh.decoded_refs {
        match dr.kind {
            RefKind::Image => {
                llm_refs.push(TextEncodeRefMedia::Image(TextEncodeRgbImage::new(
                    dr.width,
                    dr.height,
                    dr.rgb_frames.clone(),
                    None,
                )));
            }
            RefKind::Video => {
                let frame_bytes = (dr.width as usize) * (dr.height as usize) * 3;
                let mut frames = Vec::with_capacity(dr.num_frames);
                for f in 0..dr.num_frames {
                    frames.push(TextEncodeRgbImage::new(
                        dr.width,
                        dr.height,
                        dr.rgb_frames[f * frame_bytes..(f + 1) * frame_bytes].to_vec(),
                        None,
                    ));
                }
                llm_refs.push(TextEncodeRefMedia::Video(TextEncodeVideoClip {
                    frames,
                    has_audio: dr.audio_stereo.is_some(),
                    source_fps: Some(dr.fps),
                    sample_fps: H3_QWEN_VIDEO_SAMPLE_FPS,
                    temporal_patch: H3_QWEN_TEMPORAL_PATCH_SIZE,
                    timestamps_sec: None,
                }));
            }
            RefKind::Audio => {
                if dr.audio_stereo.is_none() {
                    return Err(invalid_op(
                        "decode_audio_ref",
                        "audio reference decoded with no audio samples",
                    ));
                }
                llm_refs.push(TextEncodeRefMedia::Audio);
            }
        }
    }
    if eff_req.qwen3vl_mode_str() == "fl2va" {
        if let Some(ref img) = fresh.decoded_first {
            llm_refs.push(TextEncodeRefMedia::Image(img.clone()));
        }
        if let Some(ref img) = fresh.decoded_last {
            llm_refs.push(TextEncodeRefMedia::Image(img.clone()));
        }
    }

    let (hidden, token_tags) =
        encode_h3_qwen3vl_on_request(req, &eff_req.effective_prompt, &llm_refs, text_dim).await?;
    req.check_cancelled()?;

    if req.tap_enabled() {
        let hs_f32 = req.readback(&hidden).await?.to_f32()?;
        req.tap_host_f32(TAP_TEXT_HIDDEN, None, hidden.shape().to_vec(), &hs_f32);
    }
    Ok(H3EncodedPrompt { hidden, token_tags })
}

/// Stage 3: Prepare CPU visual/audio conditioning inputs with `H3ReferenceMemo` and run any
/// Exact per-latent-frame pixel ranges `[f0, f1)` for MiniMax-H3's causal 3D Video VAE
/// (`clip_length = 17` frames -> `5` latents `[1, 4, 4, 4, 4]` per clip, padded with copies of
/// the final pixel frame when `num_pixel_frames` is not a multiple of `17`, with trailing
/// `token_drop = 3` already reflected in `num_latent_frames`; `cr-623`).
fn h3_vae_latent_pixel_ranges(
    num_pixel_frames: usize,
    num_latent_frames: usize,
) -> Vec<(usize, usize)> {
    if num_pixel_frames == 0 || num_latent_frames == 0 {
        return Vec::new();
    }
    if num_latent_frames == 1 {
        return vec![(0, num_pixel_frames)];
    }
    let last_frame = num_pixel_frames - 1;
    (0..num_latent_frames)
        .map(|t| {
            let base = (t / 5) * 17;
            let r = t % 5;
            let (raw_f0, raw_f1) = if r == 0 {
                (base, base + 1)
            } else {
                (base + 1 + (r - 1) * 4, base + 1 + r * 4)
            };
            let f0 = raw_f0.min(last_frame);
            let f1 = raw_f1.min(num_pixel_frames).max(f0 + 1);
            (f0, f1)
        })
        .collect()
}

/// uncached Video VAE / Audio VAE conditioning encodes on the unified request.
async fn prepare_and_encode_h3_conditions(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
    eff_req: &MinimaxH3Request,
    fresh: H3FreshDecodedInputs,
    want_pcrg_rgb: bool,
    want_white_margin_rgb: bool,
) -> AuthorResult<(H3EncodedConditions, Option<RetakeExecutionPlan>)> {
    struct PreparedRefItem {
        kind: RefKind,
        visual: Option<PreparedVisualCondition>,
    }
    struct PreparedContextVideo {
        visual: PreparedVisualCondition,
        audio_pcm: Option<(Vec<f32>, Vec<f32>)>,
        /// When `true`, slice the **trailing** `AUDIO_TICKS` (40) ticks after encoding up to 5 s
        /// of causal lead-in audio (`retake_prefix` / `pickup_video`, `cr-669`); when `false`,
        /// trim the leading `AUDIO_TICKS` (`retake_suffix`).
        slice_trailing_audio: bool,
        provenance: &'static str,
    }
    struct PreparedGuideMedia {
        visual: PreparedVisualCondition,
        audio_pcm: Option<(Vec<f32>, Vec<f32>)>,
        audio_target_ticks: usize,
        num_frames: usize,
    }

    async fn finish_context_video_on_request(
        ctx_vid: PreparedContextVideo,
        meta: &H3VideoSessionMeta,
        a_channels: usize,
        req: &mut Request<'_>,
    ) -> AuthorResult<AVContext> {
        let (v_shape, v_lat) = finish_visual_condition_on_request(ctx_vid.visual, meta, req).await?;
        let carried_audio = if let Some((ref l, ref r)) = ctx_vid.audio_pcm {
            let raw = encode_audio_condition_on_request(req, meta, l, r).await?;
            let a_data = if ctx_vid.slice_trailing_audio {
                slice_trailing_stereo_audio_latent_ticks(raw, a_channels, AUDIO_TICKS)
            } else {
                trim_stereo_audio_latent_ticks(raw, a_channels, AUDIO_TICKS)
            };
            Some(AVContextAudio {
                shape: [a_data.len() / a_channels, a_channels],
                data: a_data,
            })
        } else {
            None
        };
        AVContext::new(
            Some(AVContextVideo {
                shape: v_shape,
                data: v_lat,
            }),
            carried_audio,
            Rational::new(0, 1).expect("0/1 rational"),
            ctx_vid.provenance,
        )
        .map_err(|e| {
            invalid_op(
                "AVContext::new",
                format!("build {} AVContext: {e}", ctx_vid.provenance),
            )
        })
    }

    let v_channels = meta.model_cfg.in_channels as usize;
    let a_channels = meta.model_cfg.audio_in_channels as usize;
    let memo_stats_before = meta
        .reference_memo
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .stats();
    let enc_dtype = meta.video_enc_dtype;
    let is_cuda = meta.is_cuda;
    let vae_id_str = &meta.vae_identity;

    let H3FreshDecodedInputs {
        decoded_refs,
        decoded_guide,
        decoded_first,
        decoded_last,
        retake_exec,
    } = fresh;

    if !decoded_refs.is_empty() {
        let has_ref_video = decoded_refs.iter().any(|r| r.kind == RefKind::Video);
        req.stage(if has_ref_video {
            H3_VAE_ENCODE_PROGRESS_STAGE
        } else {
            "encoding reference images"
        });
    }

    let guide = eff_req.guide_video.as_ref().filter(|_| eff_req.retake.is_none());
    let decoded_guide = match decoded_guide {
        Some(plate) => Some(plate),
        None => guide
            .map(|src| {
                let frame_cap = H3GuideWindow::resolve(eff_req.num_frames, None, false).target_frames;
                decode_video_source(
                    src,
                    VideoFor::Guide(eff_req.width, eff_req.height),
                    eff_req.should_encode_guide_audio(),
                    0.0,
                    frame_cap as usize,
                )
            })
            .transpose()?,
    };
    let guide_window = decoded_guide.as_ref().map(|g| {
        H3GuideWindow::resolve(
            eff_req.num_frames,
            Some(g.num_frames),
            eff_req.should_encode_guide_audio() && g.audio_stereo.is_some(),
        )
    });
    let effective_num_frames = if let Some(ref rexec) = retake_exec {
        rexec.sample_frames
    } else if let Some(gw) = guide_window {
        gw.target_frames
    } else {
        eff_req.num_frames
    };

    let (
        prep_carried_ctx,
        prep_carried_vid,
        prep_suffix_vid,
        prep_refs,
        prep_guide,
        prep_first,
        prep_last,
    ) = {
        let mut memo_guard = meta
            .reference_memo
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let (carried_context, carried_video) = if let Some(ref cont) = eff_req.continuation {
            let bytes = read_media_raw_bytes(&cont.source)?;
            let mut ctx_v3 = AVContext::decode_safetensors(&bytes)
                .map_err(|e| Error::Config(format!("invalid AVContext v3: {e}")))?;
            if !cont.carry_audio || (!eff_req.generate_audio && !eff_req.hear_source_audio) {
                ctx_v3.audio = None;
                ctx_v3.audio_offset = Rational::new(0, 1).expect("0/1 rational");
            }
            ((ctx_v3.video.is_some() || ctx_v3.audio.is_some()).then_some(ctx_v3), None)
        } else if let Some(ref rexec) = retake_exec {
            let p_end = rexec.plan.start as usize - rexec.source_from;
            let p_start = p_end.saturating_sub(rexec.prefix_frames as usize);
            let carry_n = p_end - p_start;
            let fb = (rexec.source.width as usize) * (rexec.source.height as usize) * 3;
            let visual = prepare_visual_condition_cpu(
                &mut memo_guard,
                vae_id_str,
                is_cuda,
                enc_dtype,
                &rexec.source.rgb_frames[p_start * fb..p_end * fb],
                carry_n,
                rexec.source.height,
                rexec.source.width,
                v_channels,
            )?;
            (
                None,
                Some(PreparedContextVideo {
                    visual,
                    audio_pcm: if eff_req.generate_audio || eff_req.hear_source_audio {
                        rexec.prefix_audio_lead_in.clone().or_else(|| {
                            extract_h3_audio_window_at_frame(&rexec.source.audio_stereo, p_end, true)
                        })
                    } else {
                        None
                    },
                    slice_trailing_audio: true,
                    provenance: "retake_prefix",
                }),
            )
        } else if let Some((pick, take_video)) = eff_req
            .pickup
            .as_ref()
            .and_then(|p| p.take_video.as_ref().map(|v| (p, v)))
        {
            let before = pick.frames_before();
            let want_pickup_audio =
                pick.carry_audio && (eff_req.generate_audio || eff_req.hear_source_audio);
            let pickup_audio_lead_in = if want_pickup_audio {
                decode_video_audio_lead_in(take_video, pick.start_s, meta.audio_cfg.hop_length())?
            } else {
                None
            };
            let decoded = decode_video_source(
                take_video,
                VideoFor::Take(eff_req.width, eff_req.height),
                want_pickup_audio && pickup_audio_lead_in.is_none(),
                (pick.start_s - before as f64 / f64::from(H3_FPS)).max(0.0),
                before,
            )?;
            let end = decoded.num_frames;
            if end == 0 {
                return Err(invalid_op("pickup", "the take has no frames before the pickup"));
            }
            let fb = (decoded.width as usize) * (decoded.height as usize) * 3;
            let (carried_rgb, carry_n) = if let Some(c) = pick.frames_carried(end) {
                let cu = c as usize;
                (decoded.rgb_frames[(end - cu) * fb..end * fb].to_vec(), cu)
            } else {
                let min_carry = CONTEXT_FRAMES[0] as usize;
                let mut padded = Vec::with_capacity(min_carry * fb);
                for _ in 0..(min_carry - end) {
                    padded.extend_from_slice(&decoded.rgb_frames[..fb]);
                }
                padded.extend_from_slice(&decoded.rgb_frames[..end * fb]);
                (padded, min_carry)
            };
            let visual = prepare_visual_condition_cpu(
                &mut memo_guard,
                vae_id_str,
                is_cuda,
                enc_dtype,
                &carried_rgb,
                carry_n,
                decoded.height,
                decoded.width,
                v_channels,
            )?;
            (
                None,
                Some(PreparedContextVideo {
                    visual,
                    audio_pcm: if want_pickup_audio {
                        pickup_audio_lead_in.or_else(|| {
                            extract_h3_audio_window_at_frame(&decoded.audio_stereo, end, true)
                        })
                    } else {
                        None
                    },
                    slice_trailing_audio: true,
                    provenance: "pickup_video",
                }),
            )
        } else {
            (None, None)
        };

        let suffix_video = if let Some(ref rexec) = retake_exec
            && rexec.plan.suffix
        {
            let s_start = rexec.plan.end as usize - rexec.source_from;
            let s_end = s_start + (RETAKE_SUFFIX_FRAMES as usize);
            let fb = (rexec.source.width as usize) * (rexec.source.height as usize) * 3;
            let visual = prepare_visual_condition_cpu(
                &mut memo_guard,
                vae_id_str,
                is_cuda,
                enc_dtype,
                &rexec.source.rgb_frames[s_start * fb..s_end * fb],
                RETAKE_SUFFIX_FRAMES as usize,
                rexec.source.height,
                rexec.source.width,
                v_channels,
            )?;
            Some(PreparedContextVideo {
                visual,
                audio_pcm: if eff_req.generate_audio || eff_req.hear_source_audio {
                    extract_h3_audio_window_at_frame(&rexec.source.audio_stereo, s_start, false)
                } else {
                    None
                },
                slice_trailing_audio: false,
                provenance: "retake_suffix",
            })
        } else {
            None
        };

        let mut refs = Vec::with_capacity(decoded_refs.len());
        for dr in &decoded_refs {
            let visual = match dr.kind {
                RefKind::Image => Some(prepare_visual_condition_cpu(
                    &mut memo_guard,
                    vae_id_str,
                    is_cuda,
                    enc_dtype,
                    &dr.rgb_frames,
                    1,
                    dr.height,
                    dr.width,
                    v_channels,
                )?),
                RefKind::Video => Some(prepare_visual_condition_cpu(
                    &mut memo_guard,
                    vae_id_str,
                    is_cuda,
                    enc_dtype,
                    &dr.rgb_frames,
                    dr.num_frames,
                    dr.height,
                    dr.width,
                    v_channels,
                )?),
                RefKind::Audio => None,
            };
            refs.push(PreparedRefItem {
                kind: dr.kind,
                visual,
            });
        }

        let guide = if let Some(ref g) = decoded_guide {
            let guide_frames = guide_window
                .map_or(g.num_frames, |gw| gw.guide_frames as usize)
                .min(g.num_frames);
            let fb = (g.width as usize) * (g.height as usize) * 3;
            let visual = prepare_visual_condition_cpu(
                &mut memo_guard,
                vae_id_str,
                is_cuda,
                enc_dtype,
                &g.rgb_frames[..g.rgb_frames.len().min(guide_frames * fb)],
                guide_frames,
                g.height,
                g.width,
                v_channels,
            )?;
            let audio_target_ticks = guide_window.map_or_else(
                || audio_latent_num_frames(effective_num_frames) as usize,
                |gw| gw.guide_audio_latents as usize,
            );
            let audio_pcm = g.audio_stereo.as_ref().and_then(|(l, r)| {
                let max_pcm = ((guide_frames as f64 / f64::from(H3_FPS))
                    * f64::from(H3_AUDIO_SAMPLING_RATE))
                .round() as usize;
                let lt = &l[..l.len().min(max_pcm)];
                let rt = &r[..r.len().min(max_pcm)];
                (!lt.is_empty() && !rt.is_empty()).then(|| (lt.to_vec(), rt.to_vec()))
            });
            Some(PreparedGuideMedia {
                visual,
                audio_pcm,
                audio_target_ticks,
                num_frames: guide_frames,
            })
        } else {
            None
        };

        let first_frame = match decoded_first.as_ref() {
            Some(img) => Some(prepare_visual_condition_cpu(
                &mut memo_guard,
                vae_id_str,
                is_cuda,
                enc_dtype,
                &img.rgb,
                1,
                img.height,
                img.width,
                v_channels,
            )?),
            None => None,
        };
        let last_frame = match decoded_last.as_ref() {
            Some(img) => Some(prepare_visual_condition_cpu(
                &mut memo_guard,
                vae_id_str,
                is_cuda,
                enc_dtype,
                &img.rgb,
                1,
                img.height,
                img.width,
                v_channels,
            )?),
            None => None,
        };
        (
            carried_context,
            carried_video,
            suffix_video,
            refs,
            guide,
            first_frame,
            last_frame,
        )
    };

    let plate_num_frames = prep_guide.as_ref().map(|g| g.num_frames);

    let carried_context = if let Some(ctx_v3) = prep_carried_ctx {
        Some(ctx_v3)
    } else if let Some(ctx_vid) = prep_carried_vid {
        Some(finish_context_video_on_request(ctx_vid, meta, a_channels, req).await?)
    } else {
        None
    };
    let suffix_context = if let Some(suf_vid) = prep_suffix_vid {
        Some(finish_context_video_on_request(suf_vid, meta, a_channels, req).await?)
    } else {
        None
    };

    let mut ref_entries: Vec<RefLayoutEntry> = Vec::new();
    let mut owned_vis_conds: Vec<([usize; 5], Vec<f32>)> = Vec::new();
    let mut owned_vis_rgb_guides: Vec<Option<PcrgRgbVideoGuide>> = Vec::new();
    let mut owned_image_rgb_guides: Vec<Option<SpatialRgbGuide>> = Vec::new();
    let mut owned_aud_conds: Vec<Vec<f32>> = Vec::new();
    let mut owned_locked_audio: Option<(usize, Vec<f32>)> = None;
    let patch_h = meta.model_cfg.patch_size[1] as usize;
    let patch_w = meta.model_cfg.patch_size[2] as usize;
    let guide_has_audio = prep_guide.as_ref().is_some_and(|g| g.audio_pcm.is_some());
    let target_audio_ticks = audio_latent_num_frames(effective_num_frames) as usize;

    // The video gets its sound from its first delivered frame on, so that's where H3 hears it too.
    let carried = carried_context.as_ref().map_or(Carry::NONE, AVContext::carry);
    let sound_from = first_delivered_frame(eff_req, carried, retake_exec.is_some(), plate_num_frames);
    for ((dr, prep_ref), input) in decoded_refs.iter().zip(prep_refs).zip(&eff_req.references) {
        // Exact Audio Lock (Q1): `<Audio 1>` is only heard at the target's own time, not in an earlier
        // reference-prefix slot out of phase with it. `<Video 1>` (Akatz) keeps its audio paired with its
        // reference frames too, and locks a copy when neither `<Audio 1>` nor plate audio supplies one.
        let locks = eff_req.preserves_source_audio()
            && owned_locked_audio.is_none()
            && match input.kind {
                RefKind::Image => false,
                RefKind::Video => !guide_has_audio && !eff_req.has_explicit_audio_ref(),
                RefKind::Audio => !input.lends_voice,
            };
        let aud_rows_vec = match dr.audio_stereo {
            Some((ref l, ref r)) if !(locks && input.kind == RefKind::Audio) => {
                Some(encode_audio_condition_on_request(req, meta, l, r).await?)
            }
            _ => None,
        };
        if locks && let Some((ref l, ref r)) = dr.audio_stereo {
            let (first_tick, silence) = ticks_before(sound_from);
            let rows = match aud_rows_vec {
                Some(ref rows) if sound_from == 0 => rows.clone(),
                _ => {
                    let from_tick = |ch: &[f32]| [&vec![0.0; silence][..], ch].concat();
                    encode_audio_condition_on_request(req, meta, &from_tick(l), &from_tick(r)).await?
                }
            };
            let ticks = target_audio_ticks.saturating_sub(first_tick);
            owned_locked_audio = Some((first_tick, trim_stereo_audio_latent_ticks(rows, a_channels, ticks)));
        }
        let audio_rows = aud_rows_vec.as_ref().map_or(0, |v| v.len() / a_channels);

        match prep_ref.kind {
            RefKind::Image => {
                let (shape, latents) = finish_visual_condition_on_request(
                    prep_ref.visual.expect("image ref visual"),
                    meta,
                    req,
                )
                .await?;
                let img_rgb_guide = if want_white_margin_rgb
                    && !input.is_edit
                    && !matches!(input.source, MediaSource::PlateOpening)
                    && shape[2] == 1
                    && dr.width > 0
                    && dr.height > 0
                {
                    let grid_h = shape[3] / patch_h;
                    let grid_w = shape[4] / patch_w;
                    Some(
                        SpatialRgbGuide::from_rgb8(
                            &dr.rgb_frames,
                            dr.width as usize,
                            dr.height as usize,
                            grid_h,
                            grid_w,
                        )
                        .map_err(|e| invalid_op("SpatialRgbGuide::from_rgb8", e))?,
                    )
                } else {
                    None
                };
                ref_entries.push(RefLayoutEntry::image(shape[3] as u32, shape[4] as u32));
                owned_vis_conds.push((shape, latents));
                owned_vis_rgb_guides.push(None);
                owned_image_rgb_guides.push(img_rgb_guide);
            }
            RefKind::Video => {
                let (shape, latents) = finish_visual_condition_on_request(
                    prep_ref.visual.expect("video ref visual"),
                    meta,
                    req,
                )
                .await?;
                let rgb_guide = if want_pcrg_rgb && shape[2] >= 2 && dr.num_frames > 0 {
                    let frame_h = shape[3] / patch_h;
                    let frame_w = shape[4] / patch_w;
                    let ranges = h3_vae_latent_pixel_ranges(dr.num_frames, shape[2]);
                    Some(
                        PcrgRgbVideoGuide::from_rgb8_with_frame_ranges(
                            &dr.rgb_frames,
                            dr.num_frames,
                            dr.height as usize,
                            dr.width as usize,
                            frame_h,
                            frame_w,
                            &ranges,
                        )
                        .map_err(|e| invalid_op("PcrgRgbVideoGuide::from_rgb8_with_frame_ranges", e))?,
                    )
                } else {
                    None
                };
                ref_entries.push(RefLayoutEntry::video(
                    shape[2] as u32,
                    shape[3] as u32,
                    shape[4] as u32,
                    audio_rows,
                ));
                owned_vis_conds.push((shape, latents));
                owned_vis_rgb_guides.push(rgb_guide);
                owned_image_rgb_guides.push(None);
                owned_aud_conds.extend(aud_rows_vec);
            }
            RefKind::Audio if dr.audio_stereo.is_none() => {
                return Err(invalid_op("encode_audio_ref", "audio reference decoded with no audio samples"));
            }
            RefKind::Audio => {
                if let Some(a) = aud_rows_vec {
                    ref_entries.push(RefLayoutEntry::audio(audio_rows));
                    owned_aud_conds.push(a);
                }
            }
        }
    }

    for extra_ctx in [carried_context.as_ref(), suffix_context.as_ref()]
        .into_iter()
        .flatten()
    {
        let vis_shape = extra_ctx
            .video
            .as_ref()
            .map(|v| [v.shape[2] as u32, v.shape[3] as u32, v.shape[4] as u32]);
        let aud_rows = extra_ctx.audio.as_ref().map_or(0, |a| a.shape[0]);
        ref_entries.push(RefLayoutEntry::context(vis_shape, aud_rows));
        if let Some(ref v) = extra_ctx.video {
            owned_vis_conds.push((v.shape, v.data.clone()));
            owned_vis_rgb_guides.push(None);
            owned_image_rgb_guides.push(None);
        }
        if let Some(ref a) = extra_ctx.audio {
            owned_aud_conds.push(a.data.clone());
        }
    }

    let owned_guide = if let Some(g) = prep_guide {
        let (g_shape, g_lat) = finish_visual_condition_on_request(g.visual, meta, req).await?;
        let g_rgb_guide = if want_pcrg_rgb
            && g_shape[2] >= 2
            && g.num_frames > 0
            && let Some(ref dg) = decoded_guide
        {
            let fb = (dg.width as usize) * (dg.height as usize) * 3;
            let actual_frames = dg
                .rgb_frames
                .len()
                .checked_div(fb)
                .map_or(0, |n| n.min(g.num_frames));
            if actual_frames > 0 {
                let frame_h = g_shape[3] / patch_h;
                let frame_w = g_shape[4] / patch_w;
                let ranges = h3_vae_latent_pixel_ranges(actual_frames, g_shape[2]);
                Some(
                    PcrgRgbVideoGuide::from_rgb8_with_frame_ranges(
                        &dg.rgb_frames[..actual_frames * fb],
                        actual_frames,
                        dg.height as usize,
                        dg.width as usize,
                        frame_h,
                        frame_w,
                        &ranges,
                    )
                    .map_err(|e| invalid_op("PcrgRgbVideoGuide::from_rgb8_with_frame_ranges", e))?,
                )
            } else {
                None
            }
        } else {
            None
        };
        let g_aud = if let Some((ref l, ref r)) = g.audio_pcm {
            let enc = encode_audio_condition_on_request(req, meta, l, r).await?;
            Some(trim_stereo_audio_latent_ticks(
                enc,
                a_channels,
                g.audio_target_ticks,
            ))
        } else {
            None
        };
        Some(H3EncodedGuide {
            shape: g_shape,
            video: g_lat,
            audio: g_aud,
            rgb_guide: g_rgb_guide,
        })
    } else {
        None
    };

    let mut owned_anchors: Vec<([usize; 5], Vec<f32>, KeyframeAnchor)> = Vec::new();
    if let Some(pf) = prep_first {
        let (shape, lat) = finish_visual_condition_on_request(pf, meta, req).await?;
        owned_anchors.push((shape, lat, KeyframeAnchor::First));
    }
    if let Some(pl) = prep_last {
        let (shape, lat) = finish_visual_condition_on_request(pl, meta, req).await?;
        owned_anchors.push((shape, lat, KeyframeAnchor::Last));
    }

    let (h1, m1) = meta
        .reference_memo
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .stats();
    let req_hits = h1.saturating_sub(memo_stats_before.0);
    let req_misses = m1.saturating_sub(memo_stats_before.1);
    if req_hits + req_misses > 0 {
        tracing::info!(
            hits = req_hits,
            misses = req_misses,
            "MiniMax-H3 ReferenceMemo visual conditioning summary"
        );
    }

    Ok((
        H3EncodedConditions {
            effective_num_frames,
            plate_num_frames,
            carried_context,
            suffix_context,
            ref_entries,
            owned_vis_conds,
            owned_vis_rgb_guides,
            owned_image_rgb_guides,
            owned_aud_conds,
            owned_locked_audio,
            owned_guide,
            owned_anchors,
        },
        retake_exec,
    ))
}

/// The first of the sampled frames that's delivered. Those carried in come before it, sampled again as
/// the head of the new part. A part that goes into a video keeps one of them, and one after its end, for
/// the sound to cross over.
fn first_delivered_frame(eff_req: &MinimaxH3Request, carried: Carry, retake: bool, plate_frames: Option<usize>) -> usize {
    let head = carried.head_frames() as usize;
    if retake || eff_req.pickup.as_ref().is_some_and(|pickup| pickup.joined) {
        head - 1
    } else if plate_frames.is_some_and(|frames| frames > 0) {
        0
    } else {
        head
    }
}

/// The whole audio ticks before a frame, and the samples between the last of them and the frame.
fn ticks_before(frame: usize) -> (usize, usize) {
    let samples = (frame * H3_AUDIO_SAMPLING_RATE as usize + H3_FPS as usize / 2) / H3_FPS as usize;
    let tick = (H3_AUDIO_SAMPLING_RATE / AUDIO_TICKS as u32) as usize;
    (samples / tick, samples % tick)
}

fn log_step_tokens(counted: Option<(u32, u32)>, plan: &Ref2VaPackedPlan, from_text_encoder: usize) {
    tracing::info!(
        ?counted,
        laid_out = plan.total_tokens(),
        from_text_encoder,
        "MiniMax-H3 tokens of a step, as admission was told and as they are"
    );
}

/// Stage 4: Assemble `Ref2VaPackedPlan` with exact 5-stage RNG order, guide/carried/reference
/// video Sol unprotection, modular PCRG static-patch pruning, `H3DualSchedule`, and delivery metadata.
fn assemble_h3_denoise_plan<'r>(
    cfg: &MinimaxH3Config,
    eff_req: &MinimaxH3Request,
    prompt: H3EncodedPrompt<'r>,
    conds: H3EncodedConditions,
    retake_exec: Option<&RetakeExecutionPlan>,
    pcrg: Option<&PcrgPruneConfig>,
    white_margin_cfg: Option<&WhiteMarginPruneConfig>,
) -> AuthorResult<H3PreparedDenoiseState<'r>> {
    let v_channels = cfg.in_channels as usize;
    let a_channels = cfg.audio_in_channels as usize;
    let patch_u32 = [
        cfg.patch_size[0] as u32,
        cfg.patch_size[1] as u32,
        cfg.patch_size[2] as u32,
    ];

    let mut plan = Ref2VaPackedPlan::build_with_audio(
        &prompt.token_tags,
        &conds.ref_entries,
        eff_req.width,
        eff_req.height,
        conds.effective_num_frames,
        patch_u32,
        cfg.video_patch_dim() as usize,
        a_channels,
        eff_req.generate_audio,
    )
    .map_err(|e| invalid_op("Ref2VaPackedPlan::build_with_audio", e))?;

    let vis_views: Vec<VisualConditionLatent<'_>> = conds
        .owned_vis_conds
        .iter()
        .map(|(shape, data)| VisualConditionLatent {
            shape: *shape,
            data: data.as_slice(),
        })
        .collect();
    let aud_views: Vec<&[f32]> = conds.owned_aud_conds.iter().map(Vec::as_slice).collect();
    let guide_view = conds.owned_guide.as_ref().map(|g| GuideLatentInput {
        video: VisualConditionLatent {
            shape: g.shape,
            data: g.video.as_slice(),
        },
        audio_rows: g.audio.as_deref(),
    });
    let anchor_views: Vec<AnchorLatentInput<'_>> = conds
        .owned_anchors
        .iter()
        .map(|(shape, lat, anchor)| AnchorLatentInput {
            video: VisualConditionLatent {
                shape: *shape,
                data: lat.as_slice(),
            },
            anchor: *anchor,
        })
        .collect();

    let mut rng = DeterministicNormalRng::new(eff_req.seed);
    let (guide_rows, anchor_rows) = pack_ref2va_noised_latents(
        &mut plan,
        &mut rng,
        &vis_views,
        &aud_views,
        guide_view,
        &anchor_views,
        v_channels,
    )
    .map_err(|e| invalid_op("pack_ref2va_noised_latents", e))?;

    if let Some((first_tick, ref locked_audio)) = conds.owned_locked_audio {
        plan.apply_locked_target_audio(first_tick, locked_audio)
            .map_err(|e| invalid_op("apply_locked_target_audio", e))?;
    }

    if guide_rows > 0 {
        plan.unprotect_guide(anchor_rows, guide_rows)
            .map_err(|e| invalid_op("unprotect_guide", e))?;
    }
    if let Some(ref ctx_v3) = conds.carried_context {
        align_context_rows(
            &mut plan,
            ctx_v3,
            patch_u32,
            conds.suffix_context.as_ref(),
            conds.effective_num_frames,
        )
        .map_err(|e| invalid_op("align_context_rows", e))?;
        unprotect_carried(&mut plan, ctx_v3, patch_u32, conds.suffix_context.as_ref())
            .map_err(|e| invalid_op("unprotect_carried", e))?;
    }

    let ref_video_moved = plan
        .unprotect_reference_videos(&conds.ref_entries, guide_rows + anchor_rows)
        .map_err(|e| invalid_op("unprotect_reference_videos", e))?;
    if ref_video_moved > 0 {
        tracing::info!(
            ref_video_moved,
            protected_prefix = plan.protected_prefix(),
            total_tokens = plan.total_tokens(),
            "MiniMax-H3 unprotected public reference video rows for uniform Sol sparsity"
        );
    }

    let image_ref_spans = if white_margin_cfg.is_some() {
        plan.collect_image_ref_packed_spans(&conds.ref_entries, anchor_rows + guide_rows)
            .map_err(|e| invalid_op("collect_image_ref_packed_spans", e))?
    } else {
        Vec::new()
    };

    if let Some(pcrg_cfg) = pcrg {
        let guide_clean = conds.owned_guide.as_ref().map(|g| VisualConditionLatent {
            shape: g.shape,
            data: g.video.as_slice(),
        });
        let guide_rgb = conds
            .owned_guide
            .as_ref()
            .and_then(|g| g.rgb_guide.as_ref());
        let vis_rgb_guides: Vec<Option<&PcrgRgbVideoGuide>> = conds
            .owned_vis_rgb_guides
            .iter()
            .map(Option::as_ref)
            .collect();
        let pcrg_summary = plan
            .apply_pcrg_pruning_with_rgb_guides(
                guide_clean.as_ref(),
                guide_rgb,
                &conds.ref_entries,
                &vis_views,
                &vis_rgb_guides,
                anchor_rows,
                guide_rows,
                pcrg_cfg,
            )
            .map_err(|e| invalid_op("apply_pcrg_pruning_with_rgb_guides", e))?;
        if pcrg_summary.videos_pruned > 0 {
            tracing::info!(
                videos_pruned = pcrg_summary.videos_pruned,
                total_video_tokens = pcrg_summary.total_video_tokens,
                kept_video_tokens = pcrg_summary.kept_video_tokens,
                pruned_video_tokens = pcrg_summary.pruned_video_tokens,
                kept_ratio = format_args!("{:.3}", pcrg_summary.kept_ratio()),
                rgb_guided = pcrg_summary.rgb_guided,
                mean_spatial_energy = format_args!("{:.4}", pcrg_summary.mean_spatial_energy),
                spatial_floor_p30 = format_args!("{:.4}", pcrg_summary.spatial_floor_p30),
                temporal_noise_p15 = format_args!("{:.4}", pcrg_summary.temporal_noise_p15),
                effective_threshold = format_args!("{:.4}", pcrg_summary.effective_threshold),
                delta_p50 = format_args!("{:.4}", pcrg_summary.delta_p50),
                delta_p75 = format_args!("{:.4}", pcrg_summary.delta_p75),
                tile_size = pcrg_cfg.tile_size,
                tile_score_quantile = format_args!("{:.2}", pcrg_cfg.tile_score_quantile),
                protected_prefix = plan.protected_prefix(),
                total_tokens = plan.total_tokens(),
                "MiniMax-H3 PCRG pruned static conditioning video tokens"
            );
        }
    }

    if let Some(wm_cfg) = white_margin_cfg
        && !image_ref_spans.is_empty()
    {
        let image_rgb_guides: Vec<Option<&SpatialRgbGuide>> = conds
            .owned_image_rgb_guides
            .iter()
            .map(Option::as_ref)
            .collect();
        let wm_summary = plan
            .apply_white_margin_pruning_spans(&image_ref_spans, &image_rgb_guides, wm_cfg)
            .map_err(|e| invalid_op("apply_white_margin_pruning_spans", e))?;
        for item in &wm_summary.pruned_refs {
            tracing::info!(
                ref_idx = item.ref_idx,
                kept = item.kept_tokens,
                total = item.total_tokens,
                dropped = item.dropped_tokens,
                dropped_pct = format_args!("{:.1}", item.dropped_pct()),
                protected_prefix = plan.protected_prefix(),
                total_tokens = plan.total_tokens(),
                "white-margin prune: ref #{} kept {}/{} tokens ({:.1}% dropped)",
                item.ref_idx,
                item.kept_tokens,
                item.total_tokens,
                item.dropped_pct()
            );
        }
    }

    log_step_tokens(eff_req.counted_tokens, &plan, prompt.token_tags.len());

    let schedule = H3DualSchedule::build(eff_req.steps, eff_req.turbo)
        .map_err(|e| invalid_op("H3DualSchedule::build", e))?;
    plan.build_timestep_plan(&schedule)
        .map_err(|e| invalid_op("build_timestep_plan", e))?;

    let carried_in = conds
        .carried_context
        .as_ref()
        .map(AVContext::carry)
        .unwrap_or(Carry::NONE);
    let head = carried_in.head_frames() as usize;
    let first = first_delivered_frame(eff_req, carried_in, retake_exec.is_some(), conds.plate_num_frames);
    let sampled = conds.effective_num_frames as usize;
    let one_frame_s = 1.0 / f64::from(H3_FPS);
    let (deliver_start_frame, deliver_end_frame, splice) = if let Some(rexec) = retake_exec {
        let last = head + rexec.replacement_frames as usize + 1;
        // A redo that runs to the end ends past it, so none of the old footage is left there.
        let end_f = if rexec.plan.suffix { rexec.plan.end } else { rexec.plan.end + 1 };
        let at = SpliceAt {
            start_s: f64::from(rexec.plan.start) / f64::from(H3_FPS),
            end_s: Some(f64::from(end_f) / f64::from(H3_FPS)),
            overlap_s: one_frame_s,
        };
        (first, last.min(sampled), Some(at))
    } else if let Some(pickup) = eff_req.pickup.as_ref().filter(|pickup| pickup.joined) {
        let at = SpliceAt { start_s: pickup.start_s, end_s: None, overlap_s: one_frame_s };
        (first, sampled, Some(at))
    } else if let Some(plate_n) = conds.plate_num_frames
        && plate_n > 0
    {
        (first, sampled.min(plate_n), None)
    } else {
        (first, sampled, None)
    };
    let post_meta = H3PostDenoiseMeta {
        effective_num_frames: conds.effective_num_frames,
        deliver_start_frame,
        deliver_end_frame,
        carried_frames: carried_in.frames,
        carried_audio: carried_in.audio,
        splice,
        retake_warnings: retake_exec
            .map(|rexec| rexec.plan.warnings.clone())
            .unwrap_or_default(),
    };

    Ok(H3PreparedDenoiseState {
        plan,
        schedule,
        start_step: 0,
        encoded_hidden: Some(prompt.hidden),
        resumed_hs_bf16: None,
        post_meta,
    })
}

/// Stage 6: Unpatchify latents, decode 32 kHz stereo audio + canonical tiled video with OOM retry
/// and zero-duplicate MP4 writer reset, mux BT.709 H.264+AAC MP4, and splice a redo or a pickup into its take.
async fn decode_and_mux_h3_video_audio(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
    eff_req: &MinimaxH3Request,
    work_dir: &Path,
    denoise_out: &H3DenoiseOutput,
    post_meta: &H3PostDenoiseMeta,
) -> AuthorResult<H3DecodedMuxResult> {
    let v_channels = meta.model_cfg.in_channels as usize;
    let effective_num_frames = post_meta.effective_num_frames;
    let deliver_start_frame = post_meta.deliver_start_frame;
    let deliver_end_frame = post_meta.deliver_end_frame;

    let f_lat = video_latent_num_frames(effective_num_frames)
        .map_err(|e| invalid_op("video_latent_num_frames", e))? as usize;
    let h_lat = (eff_req.height / H3_VAE_SPATIAL_COMPRESSION) as usize;
    let w_lat = (eff_req.width / H3_VAE_SPATIAL_COMPRESSION) as usize;
    let video_ncthw_f32 = unpatchify_video_latents(
        &denoise_out.target_video_f32,
        v_channels,
        f_lat,
        h_lat,
        w_lat,
    )
    .map_err(|e| invalid_op("unpatchify_video_latents", e))?;

    let mem = req.memory_phase(MemoryPhase::Inspect);
    if mem.vram_budget_bytes > 0 && mem.vram_budget_bytes <= H3_LOW_VRAM_BUDGET_BYTES {
        let _ = req.memory_phase(MemoryPhase::PreDecode {
            min_free_bytes: 0,
            aggressive: true,
        });
    }

    req.stage("decoding");
    let generated_audio = if eff_req.generate_audio && denoise_out.target_audio_rows > 0 {
        if !meta.has_audio_vae {
            return Err(AuthorError::MissingWeight {
                slot: H3_AUDIO_VAE_SLOT.into(),
                key: "audio_vae".into(),
            });
        }
        let (audio_left, audio_right) = decode_audio_stereo_on_request(
            req,
            &meta.audio_cfg,
            &denoise_out.target_audio_f32,
            denoise_out.target_audio_rows,
            denoise_out.target_audio_cols,
        )
        .await?;

        if req.tap_enabled() {
            let n = audio_left.len().min(audio_right.len()).min(4096);
            let mut wav_probe = Vec::with_capacity(n * 2);
            wav_probe.extend_from_slice(&audio_left[..n]);
            wav_probe.extend_from_slice(&audio_right[..n]);
            req.tap_host_f32(TAP_AUDIO_WAV, None, vec![2, n], &wav_probe);
        }
        Some((audio_left, audio_right))
    } else {
        None
    };

    let raw_mp4_path = work_dir.join("minimax-h3-out.mp4");
    let mut mp4_cfg = Mp4StreamWriterConfig::new(&raw_mp4_path, eff_req.width, eff_req.height)
        .with_metadata_tag("title", "cozy-runtime minimax-h3")
        .with_preset("ultrafast");
    mp4_cfg.fps = H3_FPS;
    if post_meta.splice.is_some() {
        mp4_cfg = mp4_cfg.for_splicing();
    }

    let delivered_video_frames = deliver_end_frame.saturating_sub(deliver_start_frame) as u32;
    let audio_slice: Option<(&[f32], &[f32])> = generated_audio.as_ref().map(|(audio_left, audio_right)| {
        slice_stereo_audio_for_frame_range(
            audio_left,
            audio_right,
            deliver_start_frame,
            deliver_end_frame,
            effective_num_frames as usize,
            f64::from(H3_FPS),
            H3_AUDIO_SAMPLING_RATE,
        )
    });

    let deliver_start_u32 = u32::try_from(deliver_start_frame)
        .map_err(|_| invalid_op("DeliveredFrameSlicer", "deliver_start_frame overflows u32"))?;
    let deliver_end_u32 = u32::try_from(deliver_end_frame)
        .map_err(|_| invalid_op("DeliveredFrameSlicer", "deliver_end_frame overflows u32"))?;
    let make_slicer = || DeliveredFrameSlicer::new(deliver_start_u32, deliver_end_u32, effective_num_frames);

    let latent_shape = [1, v_channels, f_lat, h_lat, w_lat];
    let mut decode_state: (DeliveredFrameSlicer, Option<(usize, usize, Vec<f32>)>) =
        (make_slicer(), None);
    let capture_tap = req.tap_enabled();
    let _ = stream_decode_and_mux_h3_mp4(
        req,
        meta,
        &video_ncthw_f32,
        latent_shape,
        &mp4_cfg,
        audio_slice,
        delivered_video_frames as usize,
        &mut decode_state,
        |state| {
            state.0 = make_slicer();
            state.1 = None;
        },
        |state, writer, chunk| {
            let chunk_frames = u32::try_from(chunk.num_frames).map_err(|_| {
                MinimaxH3Error::Geometry("decoded video chunk frame count overflows u32".into())
            })?;
            let range = state.0.push_range(chunk_frames);
            if !range.is_empty() {
                let frame_bytes = chunk.width * chunk.height * 3;
                let slice = &chunk.data[range.start * frame_bytes..range.end * frame_bytes];
                if capture_tap && state.1.is_none() && slice.len() >= frame_bytes {
                    let f32_frame: Vec<f32> = slice[..frame_bytes]
                        .iter()
                        .map(|&b| f32::from(b) / 255.0)
                        .collect();
                    state.1 = Some((chunk.height, chunk.width, f32_frame));
                }
                if range.start == 0 && range.end == chunk.num_frames {
                    writer.push_rgb8_chunk_owned(chunk.data, range.len())?;
                } else {
                    writer.push_rgb8_chunk(slice, range.len())?;
                }
            }
            Ok(())
        },
    )
    .await?;
    decode_state
        .0
        .finish()
        .map_err(|e| invalid_op("DeliveredFrameSlicer::finish", e))?;

    if let Some((th, tw, frame_f32)) = decode_state.1 {
        req.tap_host_f32(TAP_VIDEO_FRAMES, None, vec![1, th, tw, 3], &frame_f32);
    }

    let (prepared_mp4_path, sound_warning) = match eff_req.original_audio_source() {
        Some(source) if eff_req.preserves_source_audio() => {
            let seconds = f64::from(delivered_video_frames) / f64::from(H3_FPS);
            with_source_sound(raw_mp4_path, source, seconds, post_meta.splice.is_some(), &mp4_cfg.metadata)
        }
        _ => (raw_mp4_path, None),
    };

    let (mp4_path, video, seams) = match post_meta.splice {
        Some(at) => {
            let source = eff_req
                .spliced_into()
                .ok_or_else(|| invalid_op("splice_video", "the video to put the new part into is gone"))?;
            let path = work_dir.join("minimax-h3-spliced.mp4");
            let spliced = splice_video(source, &prepared_mp4_path, &path, at)
                .map_err(|e| invalid_op("splice_video", e))?;
            (path, spliced.video, spliced.seams)
        }
        None => {
            let probe = Mp4Reader::probe(&prepared_mp4_path).map_err(|e| invalid_op("probe", e))?;
            (prepared_mp4_path, probe, Vec::new())
        }
    };
    let mp4_bytes = fs::read(&mp4_path).map_err(|e| invalid_op("read_mp4", e))?;
    req.progress(1, 1, "decoding");

    Ok(H3DecodedMuxResult {
        mp4_bytes,
        num_frames: video.frame_count.map_or(delivered_video_frames, |frames| frames as u32),
        video,
        seams,
        sound_warning,
        video_ncthw_f32,
        f_lat,
        h_lat,
        w_lat,
    })
}

/// The finished video with the first `seconds` of the source's sound, or as it is, with a warning, if that can't be added.
fn with_source_sound(
    video: PathBuf,
    source: &Path,
    seconds: f64,
    lossless: bool,
    metadata: &BTreeMap<String, String>,
) -> (PathBuf, Option<String>) {
    let out = video.with_file_name("minimax-h3-original-audio.mp4");
    match mux_video_with_source_audio(&video, source, &out, 0.0, seconds, lossless, metadata) {
        Ok(true) => (out, None),
        Ok(false) => (video, None),
        Err(err) => {
            // A log line names no file of a project.
            let files = [(source, "the source"), (video.as_path(), "the video"), (out.as_path(), "the new file")];
            let said = files.iter().fold(err.to_string(), |said, (path, name)| said.replace(&*path.to_string_lossy(), name));
            tracing::warn!("the source's sound couldn't be added: {said}");
            (video, Some("the source's sound couldn't be added, so it's missing here".into()))
        }
    }
}

/// Stage 7: Export `AVContext` v3 `.safetensors` continuation sidecar + provenance metadata. It is the end of
/// the sample, so only a video that ends there has one.
fn export_h3_av_context_sidecar(
    cfg: &MinimaxH3Config,
    eff_req: &MinimaxH3Request,
    adapters: &H3RequestAdapterBundle,
    denoise_out: &H3DenoiseOutput,
    decoded: &H3DecodedMuxResult,
    post_meta: &H3PostDenoiseMeta,
) -> AuthorResult<(Option<Vec<u8>>, Option<String>)> {
    let v_channels = cfg.in_channels as usize;
    let a_channels = cfg.audio_in_channels as usize;
    let effective_num_frames = post_meta.effective_num_frames;
    if !(eff_req.export_av_context
        && post_meta.deliver_end_frame == effective_num_frames as usize
        && carries(eff_req.height, eff_req.width)
        && v_channels == 24
        && a_channels == 32
        && effective_num_frames > eff_req.successor_carry_frames)
    {
        return Ok((None, None));
    }
    let carried_in = if post_meta.carried_frames > 0 {
        Carry::new(post_meta.carried_frames, post_meta.carried_audio).map_err(|e| {
            AuthorError::InvalidOp {
                op: "Carry::new".into(),
                detail: e.to_string(),
            }
        })?
    } else {
        Carry::NONE
    };
    let carry_audio = eff_req.successor_carry_audio && !denoise_out.target_audio_f32.is_empty();
    let successor = Carry::new(eff_req.successor_carry_frames, carry_audio)
        .map_err(|e| invalid_op("Carry::new", e))?;
    let delivered_frames = effective_num_frames.saturating_sub(carried_in.frames);
    let Ok(cont_plan) =
        ContinuationPlan::new(delivered_frames, carried_in, successor, Carry::NONE, 0)
    else {
        return Ok((None, None));
    };

    let target_audio = &denoise_out.target_audio_f32;
    let n_aud = target_audio.len() / (2 * a_channels);
    let mut audio_c_t = vec![0.0f32; 2 * a_channels * n_aud];
    for ch in 0..2 {
        for t in 0..n_aud {
            let row = ch * n_aud + t;
            for c in 0..a_channels {
                audio_c_t[(ch * a_channels + c) * n_aud + t] = target_audio[row * a_channels + c];
            }
        }
    }
    let model_manifest = format!(
        "sha256:{}",
        hex_digest(
            format!(
                "minimax-h3:{}:{}:{}",
                eff_req.target_trunk().component_name(),
                cfg.hidden_size,
                cfg.num_layers
            )
            .as_bytes()
        )
    );
    let turbo_manifest = if eff_req.turbo {
        if let Some(ref manifest) = adapters.pdd8_manifest_sha256 {
            manifest.clone()
        } else {
            format!(
                "sha256:{}",
                hex_digest(crate::pdd::H3_PDD8_DEFAULT_REF.as_bytes())
            )
        }
    } else {
        String::new()
    };
    let provenance = RenderProvenance::new(model_manifest, turbo_manifest)
        .map_err(|e| invalid_op("RenderProvenance::new", e))?
        .to_json_string()
        .map_err(|e| e.into_author_error("RenderProvenance::to_json_string"))?;
    if let Ok(Some(exported)) = export_context(
        &decoded.video_ncthw_f32,
        [1, v_channels, decoded.f_lat, decoded.h_lat, decoded.w_lat],
        &audio_c_t,
        [2, a_channels, n_aud],
        &cont_plan,
        provenance.clone(),
    ) {
        let encoded = exported
            .encode_safetensors()
            .map_err(|e| invalid_op("AVContext::encode_safetensors", e))?;
        Ok((Some(encoded), Some(provenance)))
    } else {
        Ok((None, None))
    }
}

/// Stage 6 (raw RGB8 variant for Orbit): unpatchify video latents and tiled-decode directly
/// into contiguous RGB8 frame bytes with ZERO intermediate H.264 encode/decode round-trip and
/// ZERO AudioVAE decode.
async fn decode_h3_video_raw_rgb8_frames(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
    eff_req: &MinimaxH3Request,
    denoise_out: &H3DenoiseOutput,
    post_meta: &H3PostDenoiseMeta,
) -> AuthorResult<(Vec<u8>, u32, u32, u32)> {
    let v_channels = meta.model_cfg.in_channels as usize;
    let effective_num_frames = post_meta.effective_num_frames;
    let deliver_start_frame = post_meta.deliver_start_frame;
    let deliver_end_frame = post_meta.deliver_end_frame;

    let f_lat = video_latent_num_frames(effective_num_frames)
        .map_err(|e| invalid_op("video_latent_num_frames", e))? as usize;
    let h_lat = (eff_req.height / H3_VAE_SPATIAL_COMPRESSION) as usize;
    let w_lat = (eff_req.width / H3_VAE_SPATIAL_COMPRESSION) as usize;
    let video_ncthw_f32 = unpatchify_video_latents(
        &denoise_out.target_video_f32,
        v_channels,
        f_lat,
        h_lat,
        w_lat,
    )
    .map_err(|e| invalid_op("unpatchify_video_latents", e))?;

    let mem = req.memory_phase(MemoryPhase::Inspect);
    if mem.vram_budget_bytes > 0 && mem.vram_budget_bytes <= H3_LOW_VRAM_BUDGET_BYTES {
        let _ = req.memory_phase(MemoryPhase::PreDecode {
            min_free_bytes: 0,
            aggressive: true,
        });
    }

    req.stage("decoding");
    let latent_shape = [1, v_channels, f_lat, h_lat, w_lat];
    let expected_frames = deliver_end_frame.saturating_sub(deliver_start_frame);
    let expected_bytes = expected_frames
        .saturating_mul(eff_req.width as usize)
        .saturating_mul(eff_req.height as usize)
        .saturating_mul(3);
    struct RawDecodeAcc {
        seen_frames: usize,
        kept_frames: usize,
        width: u32,
        height: u32,
        rgb8: Vec<u8>,
        tap_frame: Option<(usize, usize, Vec<f32>)>,
    }
    let mut acc = RawDecodeAcc {
        seen_frames: 0,
        kept_frames: 0,
        width: eff_req.width,
        height: eff_req.height,
        rgb8: Vec::with_capacity(expected_bytes),
        tap_frame: None,
    };
    let capture_tap = req.tap_enabled();
    let _ = decode_h3_video_tiled_on_request(
        req,
        meta,
        Some((&video_ncthw_f32, latent_shape, None)),
        &mut acc,
        |state| {
            state.seen_frames = 0;
            state.kept_frames = 0;
            state.rgb8.clear();
            state.tap_frame = None;
        },
        |state, _writer_opt, chunk| {
            let chunk_start = state.seen_frames;
            let chunk_end = chunk_start + chunk.num_frames;
            state.seen_frames = chunk_end;
            let keep_lo = chunk_start.max(deliver_start_frame);
            let keep_hi = chunk_end.min(deliver_end_frame);
            if keep_hi > keep_lo {
                let rel_lo = keep_lo - chunk_start;
                let rel_hi = keep_hi - chunk_start;
                let frame_bytes = chunk.width * chunk.height * 3;
                let slice = &chunk.data[rel_lo * frame_bytes..rel_hi * frame_bytes];
                state.width = chunk.width as u32;
                state.height = chunk.height as u32;
                if capture_tap && state.tap_frame.is_none() && slice.len() >= frame_bytes {
                    let f32_frame: Vec<f32> = slice[..frame_bytes]
                        .iter()
                        .map(|&b| f32::from(b) / 255.0)
                        .collect();
                    state.tap_frame = Some((chunk.height, chunk.width, f32_frame));
                }
                state.rgb8.extend_from_slice(slice);
                state.kept_frames += rel_hi - rel_lo;
            }
            Ok(())
        },
    )
    .await?;

    if let Some((th, tw, frame_f32)) = acc.tap_frame {
        req.tap_host_f32(TAP_VIDEO_FRAMES, None, vec![1, th, tw, 3], &frame_f32);
    }
    req.progress(1, 1, "decoding");
    Ok((acc.rgb8, acc.width, acc.height, acc.kept_frames as u32))
}

/// Execute a standard MiniMax-H3 request (or Orbit's rank-0-prepared request) on ONE unified
/// [`Request<'_>`] via [`Distributed::leader_prepare_then_run`]: rank 0 prepares inputs/plans and
/// every rank executes the **same** denoise/pause/decode body.
async fn execute_minimax_h3_with_request<'a, 'r>(
    req: &mut Request<'r>,
    turbo: bool,
    attention_backend: Option<AttentionBackend>,
    output_mode: H3VideoOutputMode,
    resume_policy: H3ResumePolicy,
    prepare_req: impl FnOnce() -> AuthorResult<Cow<'a, MinimaxH3Request>>,
) -> AuthorResult<MinimaxH3ExecOutput> {
    req.check_cancelled()?;
    let meta = req
        .host_resource::<H3VideoSessionMeta>(H3_VIDEO_META_RESOURCE_KEY)
        .ok_or_else(|| {
            invalid_op("execute_minimax_h3", "missing mounted H3VideoSessionMeta host resource")
        })?;
    let adapters = req
        .host_resource::<H3RequestAdapterBundle>(H3_ADAPTER_BUNDLE_RESOURCE_KEY)
        .map(|a| (*a).clone())
        .unwrap_or_default();

    let attn_policy = req.attention_policy(AttentionPolicyRequest::Sparse {
        schedule: if turbo {
            h3_turbo_sparse_schedule
        } else {
            h3_regular_sparse_schedule
        },
        override_backend: attention_backend,
    })?;
    let pcrg = clip_pruning(attn_policy.profile);
    let white_margin_cfg = WhiteMarginPruneConfig::for_profile(attn_policy.profile);
    let cfg = &meta.model_cfg;

    let run_res = req
        .distributed()
        .leader_prepare_then_run(
            async |req| {
                let h3_req = prepare_req()?;
                let work_dir = strassen_model::resolve_work_dir(req)?;
                let prepared = match prepare_or_resume_h3_inputs(
                    req,
                    &h3_req,
                    attn_policy.profile,
                    cfg.text_dim as usize,
                    resume_policy.allow_resume,
                )? {
                    H3InputPreparation::Resumed(state) => state,
                    H3InputPreparation::Fresh(fresh) => {
                        let prompt = encode_h3_prompt_conditioning(
                            req,
                            &h3_req,
                            &fresh,
                            cfg.text_dim as usize,
                        )
                        .await?;
                        let (conds, retake_exec) = prepare_and_encode_h3_conditions(
                            req,
                            &meta,
                            &h3_req,
                            fresh,
                            pcrg.is_some(),
                            white_margin_cfg.is_some(),
                        )
                        .await?;
                        // On low-VRAM GPUs (<= 8.5 GiB), eagerly release Video VAE encoder pins and
                        // ephemeral arenas before DiT denoising so the 2.5 GiB encoder does not eat
                        // into the DiT SingleSlot / activation budget.
                        let mem = req.memory_phase(MemoryPhase::Inspect);
                        if mem.vram_budget_bytes > 0
                            && mem.vram_budget_bytes <= H3_LOW_VRAM_BUDGET_BYTES
                        {
                            let _ = req.memory_phase(MemoryPhase::PreDecode {
                                min_free_bytes: 0,
                                aggressive: true,
                            });
                        }
                        assemble_h3_denoise_plan(
                            cfg,
                            &h3_req,
                            prompt,
                            conds,
                            retake_exec.as_ref(),
                            pcrg.as_ref(),
                            white_margin_cfg.as_ref(),
                        )?
                    }
                };
                let plan = pack_h3_denoise_plan(
                    prepared.plan,
                    prepared.schedule,
                    prepared.start_step,
                    prepared.resumed_hs_bf16,
                )?;
                Ok(LeaderPrep::Proceed {
                    plan,
                    leader_local: H3LeaderLocal {
                        h3_req,
                        work_dir,
                        encoded_hidden: prepared.encoded_hidden,
                        post_meta: prepared.post_meta,
                    },
                })
            },
            async |req, dplan, mut leader_local| {
                let (mut plan, schedule, start_step, resumed_hs) =
                    unpack_h3_denoise_plan(dplan)?;
                let is_leader = req.distributed().is_leader();
                let text_rows = plan.text_indices.len();
                let hs_dev: Option<Tensor<'r>> = if text_rows > 0 {
                    if let Some(hs_ht) = resumed_hs {
                        Some(req.import(hs_ht).await?)
                    } else {
                        let rank0_hs = leader_local
                            .as_mut()
                            .and_then(|l| l.encoded_hidden.take());
                        Some(
                            req.distributed()
                                .broadcast_device_tensor(rank0_hs, Some(DType::Bf16))
                                .await?,
                        )
                    }
                } else {
                    None
                };

                let adaln_source = resolve_adaln_source_on_request(
                    req,
                    &meta,
                    adapters.adaln_tables.clone(),
                    &plan,
                    &schedule,
                )
                .await?;
                if is_leader {
                    req.stage("denoising");
                }
                let text_cond = match hs_dev.as_ref() {
                    Some(dev) => H3TextCondInput::Device(dev),
                    None if text_rows == 0 => H3TextCondInput::HostBf16(&[]),
                    None => {
                        return Err(invalid_op(
                            "denoise_h3_ref2va",
                            "missing text conditioning for MiniMax-H3 denoise",
                        ));
                    }
                };
                let denoise_out = match denoise_h3_ref2va_resumable_on_request(
                    req,
                    cfg,
                    &plan,
                    &schedule,
                    text_cond,
                    adapters.pdd8_heads.as_deref(),
                    &adaln_source,
                    &attn_policy,
                    &meta.outlier_key_blocks,
                    meta.block_norm_weights.as_deref(),
                    is_leader,
                    start_step,
                    resume_policy.allow_yield,
                )
                .await?
                {
                    H3DenoiseOutcome::Completed(out) => out,
                    H3DenoiseOutcome::FollowerCompleted => {
                        req.check_cancelled()?;
                        decode_h3_video_tiled_on_request(req, &meta, None, &mut (), |_| {}, |_, _, _| Ok(())).await?;
                        req.check_cancelled()?;
                        return Ok(MinimaxH3ExecOutput::follower_completed(0));
                    }
                    H3DenoiseOutcome::FollowerPaused {
                        next_step,
                        total_steps,
                    } => {
                        req.finish_paused(&[], next_step, total_steps)?;
                        return Ok(MinimaxH3ExecOutput::follower_completed(0));
                    }
                    H3DenoiseOutcome::Paused {
                        next_step,
                        total_steps,
                        target_video_f32,
                        target_audio_f32,
                    } => {
                        let local = leader_local.ok_or_else(|| {
                            invalid_op("pack_h3_step_checkpoint", "missing rank-0 local state")
                        })?;
                        plan.set_target_latents(&target_video_f32, &target_audio_f32)
                            .map_err(|e| invalid_op("set_target_latents", e))?;
                        let hs_bf16 = match hs_dev.as_ref() {
                            Some(dev) => readback_tensor_bf16_bytes(req, dev).await?,
                            None => Vec::new(),
                        };
                        let pkt_bytes = pack_h3_step_checkpoint(
                            &plan,
                            &schedule,
                            &hs_bf16,
                            next_step,
                            Some(local.post_meta),
                        )
                        .map_err(|e| invalid_op("pack_h3_step_checkpoint", e))?;
                        req.finish_paused(&pkt_bytes, next_step, total_steps)?;
                        return Err(invalid_op(
                            "finish_paused",
                            "finish_paused unexpectedly returned Ok",
                        ));
                    }
                };

                let local = leader_local.ok_or_else(|| {
                    invalid_op("execute_minimax_h3", "missing rank-0 local state after denoise")
                })?;
                req.check_cancelled()?;
                if req.tap_enabled() {
                    req.tap_host_f32(
                        TAP_LATENT_FINAL,
                        None,
                        vec![denoise_out.target_video_f32.len()],
                        &denoise_out.target_video_f32,
                    );
                    if denoise_out.target_audio_rows > 0 {
                        req.tap_host_f32(
                            TAP_AUDIO_LATENT_FINAL,
                            None,
                            vec![denoise_out.target_audio_rows, denoise_out.target_audio_cols],
                            &denoise_out.target_audio_f32,
                        );
                    }
                }

                // Stage 6 & 7: either return raw RGB8 frames directly (Orbit single-pass path)
                // or decode audio + video, mux MP4, splice retakes, and export AVContext sidecar.
                match output_mode {
                    H3VideoOutputMode::RawRgb8 => {
                        let (raw_rgb8, width, height, num_frames) =
                            decode_h3_video_raw_rgb8_frames(
                                req,
                                &meta,
                                &local.h3_req,
                                &denoise_out,
                                &local.post_meta,
                            )
                            .await?;
                        let mut out_warnings = local.h3_req.warnings.clone();
                        out_warnings.extend(local.post_meta.retake_warnings.iter().cloned());
                        Ok(MinimaxH3ExecOutput {
                            raw_rgb8_frames: Some(raw_rgb8),
                            has_audio: false,
                            width,
                            height,
                            num_frames,
                            fps: (H3_FPS, 1),
                            duration_s: f64::from(num_frames) / f64::from(H3_FPS),
                            effective_prompt: local.h3_req.effective_prompt.clone(),
                            plate_mode: local.h3_req.plate,
                            plate_adapter: adapters.plate_adapter_receipt.clone(),
                            turbo: local.h3_req.turbo,
                            hear_source_audio: false,
                            generate_audio: false,
                            steps: schedule.num_evaluations(),
                            seed: local.h3_req.seed,
                            adapter_names: adapters.applied_names.clone(),
                            warnings: out_warnings,
                            ..Default::default()
                        })
                    }
                    H3VideoOutputMode::MuxMp4 => {
                        let decoded = decode_and_mux_h3_video_audio(
                            req,
                            &meta,
                            &local.h3_req,
                            &local.work_dir,
                            &denoise_out,
                            &local.post_meta,
                        )
                        .await?;

                        let (av_context_safetensors, av_context_provenance) =
                            export_h3_av_context_sidecar(
                                cfg,
                                &local.h3_req,
                                &adapters,
                                &denoise_out,
                                &decoded,
                                &local.post_meta,
                            )?;

                        let mut out_warnings = local.h3_req.warnings.clone();
                        out_warnings.extend(local.post_meta.retake_warnings.iter().cloned());
                        out_warnings.extend(decoded.sound_warning);

                        Ok(MinimaxH3ExecOutput {
                            mp4_bytes: decoded.mp4_bytes,
                            has_audio: decoded.video.has_audio,
                            audio_sample_rate: decoded
                                .video
                                .audio_sample_rate
                                .unwrap_or(H3_AUDIO_SAMPLING_RATE),
                            width: decoded.video.width,
                            height: decoded.video.height,
                            num_frames: decoded.num_frames,
                            fps: (decoded.video.fps_num, decoded.video.fps_den),
                            duration_s: decoded.video.duration_secs.unwrap_or_default(),
                            seams: decoded.seams,
                            av_context_safetensors,
                            av_context_provenance,
                            effective_prompt: local.h3_req.effective_prompt.clone(),
                            plate_mode: local.h3_req.plate,
                            plate_adapter: adapters.plate_adapter_receipt.clone(),
                            turbo: local.h3_req.turbo,
                            hear_source_audio: local.h3_req.hear_source_audio,
                            generate_audio: local.h3_req.generate_audio,
                            steps: schedule.num_evaluations(),
                            seed: local.h3_req.seed,
                            adapter_names: adapters.applied_names.clone(),
                            warnings: out_warnings,
                            ..Default::default()
                        })
                    }
                }
            },
        )
        .await?;

    Ok(match run_res {
        DistributedRun::Leader(out) => out,
        DistributedRun::FollowerDone => MinimaxH3ExecOutput::follower_completed(0),
    })
}

/// Execute a standard MiniMax-H3 request on ONE unified [`Request<'_>`].
pub async fn execute_minimax_h3_on_request(
    req: &mut Request<'_>,
    h3_req: &MinimaxH3Request,
) -> AuthorResult<MinimaxH3ExecOutput> {
    execute_minimax_h3_with_request(
        req,
        h3_req.turbo,
        h3_req.attention_backend,
        H3VideoOutputMode::MuxMp4,
        H3ResumePolicy::RESUMABLE,
        || Ok(Cow::Borrowed(h3_req)),
    )
    .await
}

/// The output a take's latents are handed out as: the name its interface declares, by which they stay on the machine
/// and a pickup finds them.
pub(crate) const H3_LATENTS_OUTPUT: &str = "latents";

/// Emit a completed [`MinimaxH3ExecOutput`] onto `&mut Request<'_>` and return a typed [`Video`].
pub fn emit_minimax_h3_video_on_request(
    req: &mut Request<'_>,
    active_variant_name: String,
    out: MinimaxH3ExecOutput,
) -> AuthorResult<Video> {
    if out.follower_completed {
        return Ok(Video::follower_noop());
    }
    let fps = match out.fps {
        (whole, 1) => json!(whole),
        (num, den) => json!(RationalFps::new(num, den).as_f64()),
    };
    let mut video_meta = BTreeMap::from([
        ("has_audio".into(), json!(out.has_audio)),
        ("num_frames".into(), json!(out.num_frames)),
        ("fps".into(), fps.clone()),
        ("seed".into(), json!(out.seed)),
    ]);
    if let Some(ov) = out.override_video_meta {
        video_meta.extend(ov);
    } else {
        video_meta.insert("duration_s".into(), json!(out.duration_s));
        if out.has_audio {
            video_meta.insert("audio_sample_rate".into(), json!(out.audio_sample_rate));
        }
    }

    let sidecars: Vec<_> = out
        .av_context_safetensors
        .into_iter()
        .map(|bytes| SidecarArtifactSpec {
            output_id: H3_LATENTS_OUTPUT.into(),
            ref_name: "av_context.safetensors".into(),
            spool_filename: "tensor-av_context.safetensors".into(),
            kind: "tensor".into(),
            media_type: "application/x-safetensors".into(),
            bytes,
            extra_fields: BTreeMap::from([
                ("filename".into(), json!("tensor-av_context.safetensors")),
                ("version".into(), json!(3)),
                ("provenance".into(), json!(out.av_context_provenance)),
            ]),
        })
        .collect();

    let mut output_meta = BTreeMap::from([("seed".into(), json!(out.seed))]);
    if let Some(ov) = out.override_output_meta {
        output_meta.extend(ov);
    } else {
        output_meta.extend([
            ("prompt".into(), json!(out.effective_prompt)),
            ("width".into(), json!(out.width)),
            ("height".into(), json!(out.height)),
            ("num_frames".into(), json!(out.num_frames)),
            ("fps".into(), fps),
            ("turbo".into(), json!(out.turbo)),
            ("hear_source_audio".into(), json!(out.hear_source_audio)),
            ("generate_audio".into(), json!(out.generate_audio)),
            ("steps".into(), json!(out.steps)),
        ]);
        if !out.seams.is_empty() { output_meta.insert("seams".into(), json!(out.seams)); }
        if let Some(mode) = out.plate_mode { output_meta.insert("plate".into(), json!(mode)); }
        if let Some(receipt) = out.plate_adapter { output_meta.insert("plate_adapter".into(), receipt); }
        if !out.adapter_names.is_empty() { output_meta.insert("adapters".into(), json!(out.adapter_names)); }
        if !out.warnings.is_empty() { output_meta.insert("warnings".into(), json!(out.warnings)); }
        if let Some(res) = out.upscale_resolution { output_meta.insert("resolution".into(), json!(res)); }
        if let Some(st) = out.upscale_strength { output_meta.insert("denoise".into(), json!(st)); }
    }

    req.emit_encoded_video(EncodedVideoOutput {
        bytes: out.mp4_bytes,
        media_type: "video/mp4".into(),
        width: out.width,
        height: out.height,
        fps: RationalFps::new(out.fps.0, out.fps.1),
        frame_count: out.num_frames,
        has_audio: out.has_audio,
        video_meta,
        output_meta,
        model_override: Some(active_variant_name),
        sidecars,
    })
}

// ============================================================================
// Open-H3-Regenerate-2K (`minimax-h3/upscale`) Live Execution
// ============================================================================

fn target_short_edge_for_resolution(res: UpscaleResolution) -> u32 {
    match res {
        UpscaleResolution::R768p => 0,
        UpscaleResolution::R1080p => 1080,
        UpscaleResolution::R1440p => 1440,
        UpscaleResolution::R2160p => 2160,
    }
}

/// Resolve the 32px-aligned draft canvas `(draft_h, draft_w)` for `minimax-h3/upscale`.
pub fn resolve_upscale_draft_hw(
    in_h: u32,
    in_w: u32,
    resolution: UpscaleResolution,
) -> (u32, u32) {
    if (720..=784).contains(&in_h) && (1280..=1376).contains(&in_w) {
        return (H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH);
    }
    if (720..=784).contains(&in_w) && (1280..=1376).contains(&in_h) {
        return (H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT);
    }
    let grid = H3_CANVAS_MULTIPLE;
    let max_area = f64::from(H3_DEFAULT_HEIGHT) * f64::from(H3_DEFAULT_WIDTH);
    let area = (f64::from(in_h.max(1)) * f64::from(in_w.max(1))).max(1.0);
    if resolution == UpscaleResolution::R768p {
        if in_h >= grid
            && in_w >= grid
            && in_h.is_multiple_of(grid)
            && in_w.is_multiple_of(grid)
            && u64::from(in_h) * u64::from(in_w)
                <= u64::from(H3_DEFAULT_HEIGHT) * u64::from(H3_DEFAULT_WIDTH)
        {
            return (in_h, in_w);
        }
        let scale = (max_area / area).sqrt().min(1.0);
        let dh = (((f64::from(in_h) * scale) / f64::from(grid)).round() as u32).max(1) * grid;
        let dw = (((f64::from(in_w) * scale) / f64::from(grid)).round() as u32).max(1) * grid;
        return (dh, dw);
    }
    let scale = (max_area / area).sqrt();
    let dh = (((f64::from(in_h) * scale) / f64::from(grid)).round() as u32).max(1) * grid;
    let dw = (((f64::from(in_w) * scale) / f64::from(grid)).round() as u32).max(1) * grid;
    (dh, dw)
}

fn pixel_frames_for_latent_frames(latent_frames: usize) -> u32 {
    if latent_frames <= 2 {
        return 5;
    }
    ((latent_frames - 2).div_ceil(5) as u32) * 17 + 5
}

struct UpscaleSourceVideo {
    orig_width: u32,
    orig_height: u32,
    orig_frames: usize,
    fps: (u32, u32),
    rgb_frames: Vec<u8>,
    audio_stereo: Option<(Vec<f32>, Vec<f32>)>,
    raw_mp4_bytes: Option<Vec<u8>>,
}

fn decode_upscale_source_video(src: &MediaSource) -> Result<UpscaleSourceVideo> {
    match src {
        MediaSource::Ref { field, value } => Err(Error::Config(format!(
            "input_not_staged: field `{field}` reference `{value}` was not staged"
        ))),
        MediaSource::Staged(path) => {
            let decoded = strassen_media::video::decode_video_file_packed_rgb8_with_audio(
                path,
                Some(H3_AUDIO_SAMPLING_RATE),
            )
            .map_err(|e| {
                Error::Config(format!(
                    "minimax-h3/upscale video decode {} failed: {e}",
                    path.display()
                ))
            })?;
            let fps = decoded
                .fps_rational
                .unwrap_or((decoded.fps.round().clamp(1.0, 240.0) as u32, 1));
            Ok(UpscaleSourceVideo {
                orig_width: decoded.width,
                orig_height: decoded.height,
                orig_frames: decoded.frame_count,
                fps,
                rgb_frames: decoded.data,
                audio_stereo: decoded.audio.map(|a| (a.left, a.right)),
                raw_mp4_bytes: fs::read(path).ok(),
            })
        }
        _ => Err(Error::Config(
            "minimax-h3/upscale `video` must be a video file path, asset_ref, or inline video".into(),
        )),
    }
}

fn load_upscale_input_latents(
    bytes: &[u8],
    expected_channels: usize,
) -> Result<([usize; 5], Vec<f32>, Option<String>)> {
    load_safetensors_5d_latents_f32(bytes, "latents", expected_channels)
        .map_err(|e| Error::Config(e.to_string()))
}

#[allow(clippy::too_many_arguments)]
async fn run_latent_resizer_pass_on_request(
    req: &mut Request<'_>,
    resizer_cfg: &LatentResizer3DConfig,
    resizer_dtype: DType,
    lat_vals: &[f32],
    lat_shape: [usize; 5],
    dst_h_lat: usize,
    dst_w_lat: usize,
) -> AuthorResult<([usize; 5], Vec<f32>)> {
    let v_channels = lat_shape[1];
    let scale = ((((dst_h_lat as f32) / (lat_shape[3] as f32))
        + ((dst_w_lat as f32) / (lat_shape[4] as f32)))
        * 0.5_f32)
        .min(H3_LATENT_UPSCALER_MAX_SCALE);
    let normalize_stats = (v_channels == H3_VIDEO_LATENT_MEAN.len()).then(|| {
        LatentStats::new(
            H3_VIDEO_LATENT_MEAN.to_vec(),
            H3_VIDEO_LATENT_STD.to_vec(),
        )
        .expect("canonical 24-channel H3_VIDEO_LATENT_MEAN/STD are valid")
    });

    let mut input_vals = lat_vals.to_vec();
    if let Some(ref stats) = normalize_stats {
        stats
            .normalize_slice_in_place(&mut input_vals, lat_shape[0])
            .map_err(|e| invalid_op("LatentResizer3D::normalize", e))?;
    }

    let x_dev = req
        .import(HostTensor::from_f32_as(
            &input_vals,
            lat_shape.to_vec(),
            resizer_dtype,
        )?)
        .await?;
    let s_dev = req
        .import(HostTensor::from_f32_as(
            &vec![scale - 1.0; lat_shape[0]],
            vec![lat_shape[0], 1],
            resizer_dtype,
        )?)
        .await?;
    let target_hw = (dst_h_lat, dst_w_lat);
    let y_dev = req
        .compute(&(&x_dev, &s_dev), |ops, (x, s)| {
            let sc = ops.slot(LATENT_UPSCALER_SLOT)?;
            forward_latent_resizer_3d(&sc, resizer_cfg, x, s, target_hw)
        })
        .await?;
    let out_h = req.readback(&y_dev).await?;

    let out_shape: [usize; 5] = out_h.shape().try_into().map_err(|_| AuthorError::InvalidShape {
        op: "LatentResizer3D".into(),
        detail: "LatentResizer3D output was not 5D".into(),
    })?;
    let mut out_vals = out_h.to_f32()?;
    if let Some(ref stats) = normalize_stats {
        stats
            .denormalize_slice_in_place(&mut out_vals, out_shape[0])
            .map_err(|e| invalid_op("LatentResizer3D::denormalize", e))?;
    }
    Ok((out_shape, out_vals))
}

async fn encode_upscale_draft_video_on_request(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
    src: &UpscaleSourceVideo,
    draft_hw: (u32, u32),
) -> AuthorResult<([usize; 5], Vec<f32>)> {
    let (draft_h, draft_w) = draft_hw;
    let aligned_frames = align_num_frames(src.orig_frames.max(1) as u32)
        .map_err(|e| invalid_op("align_num_frames", e))? as usize;
    let indices: Vec<usize> = (0..aligned_frames)
        .map(|f| f.min(src.orig_frames.saturating_sub(1)))
        .collect();
    let draft_rgb = fit_resampled_rgb8_frames(
        &src.rgb_frames,
        src.orig_frames,
        &indices,
        (src.orig_width, src.orig_height),
        (draft_w, draft_h),
        FrameFit::Cover,
    )
    .map_err(|e| invalid_op("fit_resampled_rgb8_frames", e))?;
    let ncthw = normalize_rgb8_frames_to_ncthw(
        &draft_rgb,
        aligned_frames,
        draft_h as usize,
        draft_w as usize,
    )
    .map_err(|e| invalid_op("normalize_rgb8_frames_to_ncthw", e))?;
    encode_visual_condition_on_request(
        req,
        &meta.video_enc_cfg,
        meta.video_enc_dtype,
        &ncthw,
        aligned_frames,
        draft_h,
        draft_w,
        "encoding_draft",
    )
    .await
}

struct H3UpscaleLeaderLocal<'r> {
    src: UpscaleSourceVideo,
    work_dir: PathBuf,
    hs_dev: Option<Tensor<'r>>,
    effective_prompt: String,
    seed: u64,
    warnings: Vec<String>,
}

async fn prepare_h3_upscale_on_request<'r>(
    req: &mut Request<'r>,
    meta: &H3VideoSessionMeta,
    up_req: &MinimaxH3UpscaleRequest,
) -> AuthorResult<LeaderPrep<H3UpscalePlanMeta, H3UpscaleLeaderLocal<'r>, MinimaxH3ExecOutput>> {
    let cfg = &meta.model_cfg;
    let v_channels = cfg.in_channels as usize;
    let a_channels = cfg.audio_in_channels as usize;
    let seed = up_req.effective_seed();
    let mut warnings = up_req.warnings.clone();
    let src = decode_upscale_source_video(&up_req.video)?;
    let work_dir = strassen_model::resolve_work_dir(req)?;

    let target_short = target_short_edge_for_resolution(up_req.resolution);
    if target_short > 0 && src.orig_width.min(src.orig_height) >= target_short {
        warnings.push(format!(
            "this video is {}x{}, already {:?}: it comes back as it is",
            src.orig_width, src.orig_height, up_req.resolution
        ));
        let mp4_bytes = if let Some(raw) = src.raw_mp4_bytes {
            raw
        } else {
            let passthrough_path = work_dir.join("upscale-passthrough.mp4");
            let mp4_cfg =
                Mp4StreamWriterConfig::new(&passthrough_path, src.orig_width, src.orig_height)
                    .with_preset("ultrafast")
                    .with_fps_rational(src.fps.0, src.fps.1);
            mux_rgb8_mp4_bytes(
                mp4_cfg,
                &src.rgb_frames,
                src.orig_frames,
                src.audio_stereo.as_ref().map(|(l, r)| (l.as_slice(), r.as_slice())),
                true,
            )
            .map_err(|e| invalid_op("mux_rgb8_mp4_bytes", e))?
        };
        return Ok(LeaderPrep::ShortCircuit(MinimaxH3ExecOutput {
            mp4_bytes,
            has_audio: src.audio_stereo.is_some(),
            audio_sample_rate: H3_AUDIO_SAMPLING_RATE,
            width: src.orig_width,
            height: src.orig_height,
            num_frames: src.orig_frames as u32,
            fps: src.fps,
            duration_s: (src.orig_frames as f64) / RationalFps::new(src.fps.0, src.fps.1).as_f64(),
            effective_prompt: up_req.prompt.clone(),
            seed,
            warnings,
            upscale_resolution: Some(up_req.resolution),
            upscale_strength: Some(up_req.strength),
            ..Default::default()
        }));
    }

    if meta.latent_resizer.is_none() && up_req.resolution != UpscaleResolution::R768p {
        return Err(AuthorError::MissingWeight { slot: LATENT_UPSCALER_SLOT.into(), key: "upscaler".into() });
    }

    let mut draft_hw = resolve_upscale_draft_hw(src.orig_height, src.orig_width, up_req.resolution);
    let mut effective_prompt = up_req.prompt.clone();
    // What a take hands out to be gone on from is only its end, so it's upscaled from its video.
    let latents = up_req.latents.as_ref().map(read_media_raw_bytes)
        .filter(|read| !read.as_ref().is_ok_and(|bytes| AVContext::decode_safetensors(bytes).is_ok()));
    let (mut lat_shape, mut lat_vals): ([usize; 5], Vec<f32>) = if let Some(read) = latents {
        match read.and_then(|b| load_upscale_input_latents(&b, v_channels)) {
            Ok((shape, vals, lat_text)) => {
                if effective_prompt.is_empty() && let Some(t) = lat_text {
                    effective_prompt = t;
                }
                if shape[3] > 0 && shape[4] > 0 {
                    draft_hw = (
                        (shape[3] * H3_VAE_SPATIAL_COMPRESSION as usize) as u32,
                        (shape[4] * H3_VAE_SPATIAL_COMPRESSION as usize) as u32,
                    );
                }
                (shape, vals)
            }
            Err(err) => {
                warnings.push(format!("these latents can't be used, so it works from the video: {err}"));
                req.stage("encoding_draft");
                encode_upscale_draft_video_on_request(req, meta, &src, draft_hw).await?
            }
        }
    } else {
        req.stage("encoding_draft");
        encode_upscale_draft_video_on_request(req, meta, &src, draft_hw).await?
    };

    let plan = Upscale2kPlan::build(lat_shape[2], draft_hw, up_req.resolution, up_req.strength, up_req.preset)
        .map_err(|e| invalid_op("Upscale2kPlan::build", e))?;
    let total_upscale_passes = plan.upscale_passes_latent_hw.len();
    if total_upscale_passes > 0 {
        req.stage("upscaling_latents");
    }
    for (pass_idx, &(dst_h_lat, dst_w_lat)) in plan.upscale_passes_latent_hw.iter().enumerate() {
        req.check_cancelled()?;
        let Some((ref rcfg, rdt)) = meta.latent_resizer else {
            return Err(AuthorError::MissingWeight { slot: LATENT_UPSCALER_SLOT.into(), key: "LatentResizer3D".into() });
        };
        (lat_shape, lat_vals) =
            run_latent_resizer_pass_on_request(req, rcfg, rdt, &lat_vals, lat_shape, dst_h_lat, dst_w_lat).await?;
        req.progress(pass_idx + 1, total_upscale_passes, "upscaling_latents");
    }

    let [_, _, latent_frames, target_lat_h, target_lat_w] = lat_shape;
    req.stage("encoding prompt");
    let encoder_prompt = h3_prompt::encoder_prompt(true, &effective_prompt);
    let (hs_dev, token_tags) = encode_h3_qwen3vl_on_request(req, &encoder_prompt, &[], cfg.text_dim as usize).await?;

    let low_rows = patchify_video_latents(&lat_vals, v_channels, latent_frames, target_lat_h, target_lat_w)
        .map_err(|e| invalid_op("patchify_video_latents", e))?;
    let mut rng = DeterministicNormalRng::new(seed);
    let noise_rows = rng.draw_normal("upscale_video_noise", &[low_rows.len()]);
    let start = plan.start_sigma as f32;
    let video_rows: Vec<f32> = low_rows.iter().zip(&noise_rows).map(|(&lo, &eps)| (1.0 - start) * lo + start * eps).collect();

    let win_pix_frames = pixel_frames_for_latent_frames(plan.windows[0].num_frames);
    let win_aud_latents = audio_latent_num_frames(win_pix_frames) as usize;
    let silence_samples = ((f64::from(win_pix_frames) / f64::from(H3_FPS)) * f64::from(H3_AUDIO_SAMPLING_RATE))
        .round().max(1.0) as usize;
    let silent_audio_rows = if meta.has_audio_vae {
        let zeros = vec![0.0_f32; silence_samples];
        let raw = encode_audio_condition_on_request(req, meta, &zeros, &zeros).await?;
        trim_stereo_audio_latent_ticks(raw, a_channels, win_aud_latents)
    } else {
        vec![0.0_f32; 2 * win_aud_latents * a_channels]
    };

    let dplan = DistributedPlan::new(H3UpscalePlanMeta {
        plan, token_tags, latent_frames, target_lat_h, target_lat_w, win_pix_frames,
    })
    .with_tensor(HostTensor::from_f32(&silent_audio_rows, [silent_audio_rows.len()])?)
    .with_tensor(HostTensor::from_f32(&video_rows, [video_rows.len()])?);
    Ok(LeaderPrep::Proceed {
        plan: dplan,
        leader_local: H3UpscaleLeaderLocal {
            src, work_dir, hs_dev: Some(hs_dev), effective_prompt, seed, warnings,
        },
    })
}

/// Resolve the per-step [`AttentionPolicy`] for a 1-evaluation multi-window upscale pass at
/// global step `step_idx` of `total_steps` so Sol sparse attention runs on sparse steps instead
/// of staying trapped at `s_idx = 0 < dense_first_steps` (`cr-669`).
fn upscale_window_step_attention_policy(
    base: &AttentionPolicy,
    step_idx: usize,
    total_steps: usize,
) -> AttentionPolicy {
    let mut step_policy = base.clone();
    let in_sparse_window =
        step_idx >= base.dense_first_steps && step_idx + base.dense_last_steps < total_steps;
    if in_sparse_window {
        step_policy.dense_first_steps = 0;
        step_policy.dense_last_steps = 0;
    } else {
        step_policy.dense_first_steps = 1;
        step_policy.dense_last_steps = 0;
    }
    step_policy
}

#[allow(clippy::too_many_arguments)]
async fn run_upscale_denoise_pass<'r>(
    req: &mut Request<'r>,
    meta: &H3VideoSessionMeta,
    adapters: &H3RequestAdapterBundle,
    packed_plan: &mut Ref2VaPackedPlan,
    schedule: &H3DualSchedule,
    video_latents: Vec<f32>,
    audio_latents: Vec<f32>,
    hs_dev: &Tensor<'r>,
    attn_policy: &AttentionPolicy,
    report_steps: bool,
) -> AuthorResult<Option<Vec<f32>>> {
    packed_plan.video_latents = video_latents;
    packed_plan.audio_latents = audio_latents;
    packed_plan.build_timestep_plan(schedule).map_err(|e| invalid_op("build_timestep_plan", e))?;
    let adaln_src = resolve_adaln_source_on_request(req, meta, adapters.adaln_tables.clone(), packed_plan, schedule).await?;
    let out = denoise_h3_ref2va_on_request(
        req, &meta.model_cfg, packed_plan, schedule, H3TextCondInput::Device(hs_dev), None,
        &adaln_src, attn_policy, &meta.outlier_key_blocks, meta.block_norm_weights.as_deref(),
        report_steps,
    ).await?;
    Ok(out.map(|o| o.target_video_f32))
}

async fn run_h3_upscale_denoise_and_decode<'r>(
    req: &mut Request<'r>,
    meta: &H3VideoSessionMeta,
    adapters: &H3RequestAdapterBundle,
    attn_policy: &AttentionPolicy,
    up_req: &MinimaxH3UpscaleRequest,
    dplan: DistributedPlan<H3UpscalePlanMeta>,
    mut leader_local: Option<H3UpscaleLeaderLocal<'r>>,
) -> AuthorResult<MinimaxH3ExecOutput> {
    let H3UpscalePlanMeta { plan, token_tags, latent_frames, target_lat_h, target_lat_w, win_pix_frames } = dplan.meta;
    if dplan.tensors.len() != 2 {
        return Err(invalid_op("execute_minimax_h3_upscale", format!("expected 2 plan tensors, got {}", dplan.tensors.len())));
    }
    let (silent_audio_rows, video_rows) = (dplan.tensors[0].to_f32()?, dplan.tensors[1].to_f32()?);
    let (is_leader, is_distributed) = (req.distributed().is_leader(), req.distributed().is_distributed());
    let hs_dev = req
        .distributed()
        .broadcast_device_tensor(leader_local.as_mut().and_then(|l| l.hs_dev.take()), Some(DType::Bf16))
        .await?;

    let v_channels = meta.model_cfg.in_channels as usize;
    let frame_stride = (target_lat_h / 2) * (target_lat_w / 2) * (meta.model_cfg.video_patch_dim() as usize);
    let ((comp_h, comp_w), (kept_h, kept_w)) = (plan.computed_hw, plan.kept_hw);
    // Every window has the same rows; only their values and timesteps differ.
    let cfg = &meta.model_cfg;
    let mut packed_plan = Ref2VaPackedPlan::build(
        &token_tags, &[], comp_w, comp_h, win_pix_frames,
        [cfg.patch_size[0] as u32, cfg.patch_size[1] as u32, cfg.patch_size[2] as u32],
        cfg.video_patch_dim() as usize, cfg.audio_in_channels as usize,
    ).map_err(|e| invalid_op("Ref2VaPackedPlan::build", e))?;
    if is_leader {
        log_step_tokens(up_req.counted_tokens, &packed_plan, token_tags.len());
        req.stage("denoising");
    }

    let refined_rows = if plan.windows.len() == 1 {
        let schedule = H3DualSchedule::upscale_2k(&plan).map_err(|e| invalid_op("H3DualSchedule::upscale_2k", e))?;
        run_upscale_denoise_pass(
            req, meta, adapters, &mut packed_plan,
            &schedule, video_rows, silent_audio_rows, &hs_dev, attn_policy, is_leader,
        ).await?
    } else {
        let total_steps = plan.num_steps();
        let mut cur_rows = video_rows;
        for step_idx in 0..total_steps {
            req.check_cancelled()?;
            let step_sched = H3DualSchedule::upscale_2k_step(&plan, step_idx)
                .map_err(|e| invalid_op("H3DualSchedule::upscale_2k_step", e))?;
            let step_policy = upscale_window_step_attention_policy(attn_policy, step_idx, total_steps);
            let mut win_outputs = Vec::with_capacity(plan.windows.len());
            for win in &plan.windows {
                let (lo, hi) = (win.start_frame * frame_stride, (win.start_frame + win.num_frames) * frame_stride);
                if let Some(out) = run_upscale_denoise_pass(
                    req, meta, adapters, &mut packed_plan,
                    &step_sched, cur_rows[lo..hi].to_vec(), silent_audio_rows.clone(), &hs_dev, &step_policy, false,
                ).await? {
                    win_outputs.push(out);
                }
            }
            if is_leader {
                let slices: Vec<&[f32]> = win_outputs.iter().map(Vec::as_slice).collect();
                cur_rows = blend_temporal_windows(&plan.windows, &slices, latent_frames, frame_stride)
                    .map_err(|e| invalid_op("blend_temporal_windows", e))?;
                req.progress(step_idx + 1, total_steps, "denoising");
            }
            if is_distributed && step_idx + 1 < total_steps {
                let expected_len = latent_frames * frame_stride;
                let r0 = is_leader
                    .then(|| HostTensor::from_f32(&cur_rows, [expected_len]).map(|t| vec![t]))
                    .transpose()?;
                let synced = req.distributed().broadcast_tensors(r0)?;
                if !is_leader {
                    if synced.len() != 1 || synced[0].shape() != [expected_len] {
                        return Err(AuthorError::InvalidShape {
                            op: "upscale_step_sync".into(),
                            detail: format!(
                                "unexpected synced video_rows shapes {:?} (expected [{expected_len}])",
                                synced.iter().map(|t| t.shape()).collect::<Vec<_>>()
                            ),
                        });
                    }
                    cur_rows = synced[0].to_f32()?;
                }
            }
            req.maybe_yield(step_idx, total_steps)?;
        }
        is_leader.then_some(cur_rows)
    };

    if !is_leader {
        req.check_cancelled()?;
        decode_h3_video_tiled_on_request(req, meta, None, &mut (), |_| {}, |_, _, _| Ok(())).await?;
        req.check_cancelled()?;
        return Ok(MinimaxH3ExecOutput::follower_completed(0));
    }

    let video_rows = refined_rows.ok_or_else(|| invalid_op("upscale_2k", "H3 2K upscale rank 0 denoise returned None"))?;
    let local = leader_local.ok_or_else(|| invalid_op("execute_minimax_h3_upscale", "missing rank-0 local state"))?;
    if let Some((bad_idx, bad_val)) = video_rows.iter().copied().enumerate().find(|&(_, v)| !v.is_finite()) {
        return Err(invalid_op("upscale_finite_check", format!("non-finite refined video latent ({bad_val}) at {bad_idx}")));
    }
    let refined_ncthw = unpatchify_video_latents(&video_rows, v_channels, latent_frames, target_lat_h, target_lat_w)
        .map_err(|e| invalid_op("unpatchify_video_latents", e))?;

    req.stage("decoding");
    let out_mp4_path = local.work_dir.join("minimax-h3-upscale.mp4");
    let mp4_cfg = Mp4StreamWriterConfig::new(&out_mp4_path, kept_w, kept_h)
        .with_metadata_tag("title", "cozy-runtime minimax-h3/upscale")
        .with_preset("ultrafast")
        .with_fps_rational(local.src.fps.0, local.src.fps.1);
    let target_frames = local.src.orig_frames.max(1);
    let mut delivered = 0usize;
    let summary = stream_decode_and_mux_h3_mp4(
        req,
        meta,
        &refined_ncthw,
        [1, v_channels, latent_frames, target_lat_h, target_lat_w],
        &mp4_cfg,
        local.src.audio_stereo.as_ref().map(|(l, r)| (l.as_slice(), r.as_slice())),
        target_frames,
        &mut delivered,
        |del| *del = 0,
        |del, writer, chunk| {
            let take = chunk.num_frames.min(target_frames.saturating_sub(*del));
            if take > 0 {
                let cropped = center_crop_rgb8_frames(&chunk.data, take, chunk.width, chunk.height, kept_w as usize, kept_h as usize);
                writer.push_rgb8_chunk_owned(cropped, take)?;
                *del += take;
            }
            Ok(())
        },
    )
    .await?;
    let mp4_bytes = fs::read(&out_mp4_path).map_err(|e| invalid_op("read_upscale_mp4", e))?;
    req.progress(1, 1, "decoding");

    Ok(MinimaxH3ExecOutput {
        mp4_bytes,
        has_audio: summary.has_audio,
        audio_sample_rate: H3_AUDIO_SAMPLING_RATE,
        width: kept_w,
        height: kept_h,
        num_frames: summary.frames_written as u32,
        fps: local.src.fps,
        duration_s: (summary.frames_written as f64) / RationalFps::new(local.src.fps.0, local.src.fps.1).as_f64(),
        effective_prompt: local.effective_prompt,
        steps: plan.num_steps(),
        seed: local.seed,
        adapter_names: adapters.applied_names.clone(),
        warnings: local.warnings,
        upscale_resolution: Some(up_req.resolution),
        upscale_strength: Some(up_req.strength),
        ..Default::default()
    })
}

/// Execute `minimax-h3/upscale` (NVIDIA Open-H3-Regenerate-2K) on ONE unified [`Request<'_>`].
pub async fn execute_minimax_h3_upscale_on_request<'r>(
    req: &mut Request<'r>,
    up_req: &MinimaxH3UpscaleRequest,
) -> AuthorResult<MinimaxH3ExecOutput> {
    req.check_cancelled()?;
    let meta = req
        .host_resource::<H3VideoSessionMeta>(H3_VIDEO_META_RESOURCE_KEY)
        .ok_or_else(|| invalid_op("execute_minimax_h3_upscale", "missing mounted H3VideoSessionMeta host resource"))?;
    let adapters = req
        .host_resource::<H3RequestAdapterBundle>(H3_ADAPTER_BUNDLE_RESOURCE_KEY)
        .map(|a| (*a).clone())
        .unwrap_or_default();
    let attn_policy = req.attention_policy(AttentionPolicyRequest::Sparse {
        schedule: h3_upscale_sparse_schedule,
        override_backend: up_req.attention_backend,
    })?;
    let run_res = req
        .distributed()
        .leader_prepare_then_run(
            async |req| prepare_h3_upscale_on_request(req, &meta, up_req).await,
            async |req, dplan, local| {
                run_h3_upscale_denoise_and_decode(req, &meta, &adapters, &attn_policy, up_req, dplan, local).await
            },
        )
        .await?;
    Ok(match run_res {
        DistributedRun::Leader(out) => out,
        DistributedRun::FollowerDone => MinimaxH3ExecOutput::follower_completed(0),
    })
}

// ============================================================================
// Orbit (`orb360`) 360-Degree Clockwise Turntable Live Execution
// ============================================================================

/// Execute `orbit` (`orb360`) 360° clockwise looping turntable on ONE unified [`Request<'_>`].
///
/// Decodes raw RGB8 frames directly (zero AudioVAE decode, zero intermediate MP4 round-trip),
/// closes the 360° loop via either [`OrbitLoopMode::Pinned`] or [`OrbitLoopMode::Bridged`]
/// (running the 5 s silent Ref2VA `[keyframe completion]` bridge shot without ORB360 LoRA and
/// splicing cleanly onto `0..bridge_start_frame`), and performs ONE single all-intra H.264 encode
/// (standard preset).
pub async fn execute_orbit_on_request(
    req: &mut Request<'_>,
    orbit_req: &OrbitRequest,
) -> AuthorResult<Video> {
    req.check_cancelled()?;
    let meta = req
        .host_resource::<H3VideoSessionMeta>(H3_VIDEO_META_RESOURCE_KEY)
        .ok_or_else(|| {
            invalid_op("execute_orbit", "missing mounted H3VideoSessionMeta host resource")
        })?;
    let effective_profile = req.inference_profile();
    let mut orbit_plan = None;
    let h3_out = execute_minimax_h3_with_request(
        req,
        orbit_req.turbo,
        None,
        H3VideoOutputMode::RawRgb8,
        H3ResumePolicy::RESUMABLE,
        || {
            let ((sw, sh, srgb), plan) = prepare_orbit_plan(orbit_req, decode_image_source)?;
            let h3_req = build_orbit_h3_request(
                orbit_req,
                &plan,
                &srgb,
                sw,
                sh,
                Some(effective_profile),
            )?;
            orbit_plan = Some(plan);
            Ok(Cow::Owned(h3_req))
        },
    )
    .await?;

    let (width, height, loop_rgb8, loop_frame_count, seam_psnr_db, mut merged_warnings) =
        match orbit_req.loop_mode {
            OrbitLoopMode::Pinned => {
                if h3_out.follower_completed {
                    return Ok(Video::follower_noop());
                }
                let raw_rgb8 = h3_out.raw_rgb8_frames.ok_or_else(|| {
                    invalid_op("execute_orbit", "missing raw RGB8 frames from orbit turn")
                })?;
                let (w, h) = (h3_out.width, h3_out.height);
                let frame_bytes = (w as usize) * (h as usize) * 3;
                let total_frames = (h3_out.num_frames as usize).min(raw_rgb8.len() / frame_bytes.max(1));
                if total_frames < 2 {
                    return Err(invalid_op(
                        "orbit",
                        format!("orbit expected >= 2 generated frames, got {total_frames}"),
                    ));
                }
                let first_frame = &raw_rgb8[..frame_bytes];
                let last_frame =
                    &raw_rgb8[(total_frames - 1) * frame_bytes..total_frames * frame_bytes];
                let pinned =
                    plan_pinned_loop(total_frames, first_frame, last_frame, w as usize, h as usize)
                        .map_err(|e| invalid_op("plan_pinned_loop", e))?;
                let mut trimmed = raw_rgb8;
                trimmed.truncate(pinned.keep_frames * frame_bytes);
                (
                    w,
                    h,
                    trimmed,
                    pinned.keep_frames,
                    pinned.seam_psnr_db,
                    h3_out.warnings,
                )
            }
            OrbitLoopMode::Bridged => {
                struct BridgeLeaderState {
                    width: u32,
                    height: u32,
                    turn_raw: Vec<u8>,
                    turn_frames: usize,
                    bridge_plan: OrbitBridgedLoopPlan,
                    turn_warnings: Vec<String>,
                }
                // Defer ALL fallible rank-0 turn-frame checks & `plan_bridged_loop` into Pass 2's
                // `prepare_req` closure (inside `leader_prepare_then_run`) so multi-GPU (`W > 1`)
                // followers receive `LeaderPrepWire::LeaderFailed` instead of deadlocking!
                let pass1_follower = h3_out.follower_completed;
                let mut pass1_for_leader = (!pass1_follower).then_some(h3_out);

                let (bridge_out, leader_bridge) = req
                    .with_filtered_loras(is_orbit_bridge_kept_adapter, async move |req| {
                        let mut leader_bridge: Option<BridgeLeaderState> = None;
                        let bridge_out = execute_minimax_h3_with_request(
                            req,
                            orbit_req.turbo,
                            None,
                            H3VideoOutputMode::RawRgb8,
                            // Pass 2 must NOT re-consume Pass 1's resume checkpoint or yield
                            // mid-bridge and discard Pass 1's already-decoded turn RGB8 frames.
                            H3ResumePolicy::NON_RESUMABLE,
                            || {
                                let turn_out = pass1_for_leader.take().ok_or_else(|| {
                                    invalid_op("execute_orbit_bridge", "missing rank-0 turn output")
                                })?;
                                let turn_raw = turn_out.raw_rgb8_frames.ok_or_else(|| {
                                    invalid_op("execute_orbit", "missing raw RGB8 frames from orbit turn")
                                })?;
                                let (w, h) = (turn_out.width, turn_out.height);
                                let frame_bytes = (w as usize) * (h as usize) * 3;
                                let turn_frames = (turn_out.num_frames as usize)
                                    .min(turn_raw.len() / frame_bytes.max(1));
                                if turn_frames < 2 {
                                    return Err(invalid_op(
                                        "orbit",
                                        format!(
                                            "orbit expected >= 2 generated frames, got {turn_frames}"
                                        ),
                                    ));
                                }
                                let frame_slices: Vec<&[u8]> = (0..turn_frames)
                                    .map(|i| &turn_raw[i * frame_bytes..(i + 1) * frame_bytes])
                                    .collect();
                                let bridge_plan =
                                    plan_bridged_loop(&frame_slices, w as usize, h as usize)
                                        .map_err(|e| invalid_op("plan_bridged_loop", e))?;
                                let s = bridge_plan.bridge_start_frame;
                                let start_frame_rgb =
                                    turn_raw[s * frame_bytes..(s + 1) * frame_bytes].to_vec();
                                let first_frame_rgb = turn_raw[..frame_bytes].to_vec();
                                tracing::info!(
                                    turn_frame = bridge_plan.turn_frame,
                                    bridge_start_frame = bridge_plan.bridge_start_frame,
                                    bridge_span_frames = bridge_plan.bridge_span_frames,
                                    arc_degrees = bridge_plan.arc_degrees,
                                    tail_psnr_db = format_args!("{:.2}", bridge_plan.tail_psnr_db),
                                    "orbit bridged loop running 5s Ref2VA bridge shot without ORB360 LoRA"
                                );
                                let bridge_req = build_orbit_bridge_h3_request(
                                    orbit_req,
                                    &bridge_plan,
                                    start_frame_rgb,
                                    first_frame_rgb,
                                    w,
                                    h,
                                    Some(effective_profile),
                                )?;
                                leader_bridge = Some(BridgeLeaderState {
                                    width: w,
                                    height: h,
                                    turn_raw,
                                    turn_frames,
                                    bridge_plan,
                                    turn_warnings: turn_out.warnings,
                                });
                                Ok(Cow::Owned(bridge_req))
                            },
                        )
                        .await?;
                        Ok((bridge_out, leader_bridge))
                    })
                    .await?;

                if pass1_follower || bridge_out.follower_completed {
                    return Ok(Video::follower_noop());
                }
                let st = leader_bridge.ok_or_else(|| {
                    invalid_op("execute_orbit_bridge", "missing rank-0 bridge state after run")
                })?;
                let bridge_raw = bridge_out.raw_rgb8_frames.ok_or_else(|| {
                    invalid_op("execute_orbit_bridge", "missing raw RGB8 frames from bridge shot")
                })?;
                let frame_bytes = (st.width as usize) * (st.height as usize) * 3;
                let bridge_frames =
                    (bridge_out.num_frames as usize).min(bridge_raw.len() / frame_bytes.max(1));
                let (spliced, out_frames, seam_db) = splice_bridged_rgb8_frames(
                    &st.turn_raw[..st.turn_frames * frame_bytes],
                    st.turn_frames,
                    &bridge_raw[..bridge_frames * frame_bytes],
                    bridge_frames,
                    st.width as usize,
                    st.height as usize,
                    &st.bridge_plan,
                )
                .map_err(|e| invalid_op("splice_bridged_rgb8_frames", e))?;
                let mut warnings = st.turn_warnings;
                warnings.extend(bridge_out.warnings);
                (st.width, st.height, spliced, out_frames, seam_db, warnings)
            }
        };

    // Deduplicate warnings while preserving insertion order (matching `list(dict.fromkeys(...))`).
    let mut seen_warnings = std::collections::BTreeSet::new();
    merged_warnings.retain(|w| seen_warnings.insert(w.clone()));

    let plan =
        orbit_plan.ok_or_else(|| invalid_op("execute_orbit", "missing rank-0 orbit plan"))?;
    let work_dir = strassen_model::resolve_work_dir(req)?;

    req.stage("muxing");
    // ONE single clean all-intra H.264 encode (standard preset `"medium"`, NOT `"ultrafast"`,
    // preserving GOP=1 / `-bf 0` and exact Orbit metadata JSON).
    let orbit_cfg = orbit_mp4_config(&work_dir.join("orbit_loop.mp4"), width, height);
    let mp4_bytes = mux_rgb8_mp4_bytes(orbit_cfg, &loop_rgb8, loop_frame_count, None, true)
        .map_err(|e| invalid_op("mux_rgb8_mp4_bytes", e))?;
    req.progress(1, 1, "muxing");

    let orbit_meta = orbit_metadata_json();
    let active_variant =
        minimax_h3_active_variant_name(&meta.fallback_variant, MinimaxH3Variant::Ref2va);
    emit_minimax_h3_video_on_request(
        req,
        active_variant,
        MinimaxH3ExecOutput {
            mp4_bytes,
            has_audio: false,
            width,
            height,
            num_frames: loop_frame_count as u32,
            fps: (24, 1),
            seed: orbit_req.seed,
            warnings: merged_warnings,
            override_video_meta: Some(BTreeMap::from([
                ("keyframe_interval".into(), json!(1)),
                ("metadata".into(), orbit_meta.clone()),
            ])),
            override_output_meta: Some(BTreeMap::from([
                ("orbit".into(), orbit_meta["orbit"].clone()),
                ("backdrop".into(), json!(plan.backdrop.as_str())),
                (
                    "loop_mode".into(),
                    json!(match orbit_req.loop_mode {
                        OrbitLoopMode::Pinned => "pinned",
                        OrbitLoopMode::Bridged => "bridged",
                    }),
                ),
                ("seam_psnr_db".into(), json!(seam_psnr_db)),
                ("caption".into(), json!(plan.caption)),
            ])),
            ..Default::default()
        },
    )
}

#[cfg(test)]
mod tests {
    use strassen::author::{AuthorError, MediaInfo, MediaKind};
    use strassen::exec::ExecError;
    use strassen_media::mux::{Mp4AudioConfig, Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig, ffmpeg_available};
    use strassen_model::ModelError;

    use super::*;

    #[test]
    fn reference_video_admission_budget_matches_qwen3_vl_layout_rows() {
        let mut cfg = qwen_lm::qwen3_vl::Qwen3VlVisionConfig::default_layout_config();
        cfg.video_sample_fps = Some(H3_QWEN_VIDEO_SAMPLE_FPS);

        for (w, h, expected_rows_per_pair) in [(128u32, 128u32, 64usize), (512u32, 512u32, 256usize)] {
            for (frames, expected_pairs) in [(24u32, 1usize), (25u32, 2usize), (36u32, 2usize)] {
                let info = MediaInfo {
                    kind: MediaKind::Video,
                    width: w,
                    height: h,
                    frames,
                    fps: 24.0,
                    sample_fps: Some(H3_QWEN_VIDEO_SAMPLE_FPS as f32),
                    frame_times: (0..frames).map(|i| f64::from(i) / 24.0).collect(),
                    samples: 0,
                    sample_rate: 0,
                    channels: 3,
                };
                let layout = qwen_lm::qwen3_vl::vl_layout_with_config(&cfg, &info).unwrap();
                let layout_rows: usize = layout
                    .pieces
                    .iter()
                    .filter_map(|p| match p {
                        strassen::author::MediaPiece::Span { rows, .. } => Some(*rows as usize),
                        _ => None,
                    })
                    .sum();
                let admission_rows = reference_video_vision_tokens(w, h, frames as usize, 24.0);
                assert_eq!(admission_rows, expected_pairs * expected_rows_per_pair);
                assert_eq!(
                    admission_rows, layout_rows,
                    "admission row budget must match Qwen3-VL layout rows for {w}x{h} {frames}f @ 24fps"
                );
            }
        }
    }

    #[test]
    fn a_pickup_hears_its_sound_from_the_first_delivered_frame_on() {
        use cozy_plugin_spec::ModelInputs as _;
        let input = cozy_model_catalog::models::minimax_h3::GenerateInput::from_wire_value(json!({"prompt": {"text": "She sings on."}})).unwrap();
        let Ok(MinimaxH3PreparedRequest::Standard(mut req)) = crate::plugin_video_req::prepare_generate_request(&input, (None, None)) else { panic!() };
        assert_eq!(first_delivered_frame(&req, Carry::NONE, false, None), 0);
        for frames in CONTEXT_FRAMES {
            let carried = Carry::new(frames, true).unwrap();
            let pickup = |joined| crate::plugin_video_req::PickupRequest { take_video: None, start_s: 4.0, carry_frames: frames, carry_audio: true, joined };
            req.pickup = Some(pickup(false));
            assert_eq!(first_delivered_frame(&req, carried, false, None), frames as usize);
            // One frame before the cut, for the sound to cross over.
            req.pickup = Some(pickup(true));
            let first = first_delivered_frame(&req, carried, false, None);
            assert_eq!(first, frames as usize - 1);
            let (tick, silence) = ticks_before(first);
            let heard_at = (tick * 800 + silence) as f64 / 32_000.0;
            assert!(silence < 800 && (heard_at - first as f64 / 24.0).abs() < 1.0 / 32_000.0, "{frames}: {heard_at}");
        }
        assert_eq!(ticks_before(0), (0, 0));
    }

    #[test]
    fn a_source_sound_that_cant_be_added_costs_the_sound_and_not_the_video() {
        let dir = tempfile::tempdir().unwrap();
        let (video, source) = (dir.path().join("video.mp4"), dir.path().join("source.mkv"));
        let picture = ["-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=160x96:r=24:d=1"];
        let sound = ["-f", "lavfi", "-i", "sine=d=1", "-c:a", "aac"];
        for (args, out) in [(&picture[..], &video), (&[&picture[..], &sound].concat(), &source)] {
            assert!(std::process::Command::new("ffmpeg").args(args).arg(out).status().unwrap().success());
        }
        let (with_sound, warning) = with_source_sound(video.clone(), &source, 1.0, false, &BTreeMap::new());
        assert_eq!(warning, None);
        assert!(Mp4Reader::probe(&with_sound).unwrap().has_audio);

        let mut unknown_codec = fs::read(&source).unwrap();
        let at = unknown_codec.windows(5).position(|name| name == b"A_AAC").unwrap();
        unknown_codec[at..at + 5].copy_from_slice(b"A_XYZ");
        let log = dir.path().join("log");
        let to_log = tracing_subscriber::fmt().with_writer(Arc::new(fs::File::create(&log).unwrap())).finish();
        tracing::subscriber::with_default(to_log, || {
            for broken in [&unknown_codec[..], b"no video"] {
                fs::write(&source, broken).unwrap();
                let (kept, warning) = with_source_sound(video.clone(), &source, 1.0, false, &BTreeMap::new());
                assert_eq!(kept, video);
                assert_eq!(Mp4Reader::probe(&kept).unwrap().frame_count, Some(24));
                assert_eq!(warning.as_deref(), Some("the source's sound couldn't be added, so it's missing here"));
            }
        });
        let said = fs::read_to_string(&log).unwrap();
        assert_eq!(said.matches("the source's sound couldn't be added: ").count(), 2, "{said}");
        assert!(said.contains("ffprobe failed on the source"), "{said}");
        assert!(!said.contains(dir.path().to_str().unwrap()), "{said}");
    }

    #[test]
    fn tile_oom_after_partial_output_resets_mp4_writer_and_retries_once_without_duplication() {
        use strassen_media::tiling::CausalTemporalDecodePlan;
        use strassen_model::tiled_vae::{SpatialBlendMode, TiledVaeOomPolicy, TiledVaePlan};
        use strassen_model::{HostAuthorSession, LocalRunHarness};

        if !ffmpeg_available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let mp4_path = tmp.path().join("retry_test.mp4");
        let mut mp4_cfg = Mp4StreamWriterConfig::new(&mp4_path, 64, 64).with_preset("ultrafast");
        mp4_cfg.fps = 24;
        mp4_cfg.audio = Mp4AudioConfig { sample_rate: H3_AUDIO_SAMPLING_RATE, bitrate_kbps: 128 };
        let temporal = CausalTemporalDecodePlan::with_params(12, 17, 4, 3).unwrap();
        let total_frames = temporal.output_frames; // 39 frames across 2 temporal windows
        let audio_len = ((total_frames as f64 / 24.0) * H3_AUDIO_SAMPLING_RATE as f64).round() as usize;
        let left: Vec<f32> = (0..audio_len).map(|i| (i as f32 * 0.05).sin() * 0.25).collect();
        let right: Vec<f32> = (0..audio_len).map(|i| (i as f32 * 0.07).cos() * 0.25).collect();
        let writer_slot = Some(Mp4StreamWriter::start(mp4_cfg.clone(), Some((&left, &right))).unwrap());

        let latent_shape = [1usize, 3, 12, 4, 4];
        let z = vec![0.1_f32; latent_shape.iter().product()];
        let plan = TiledVaePlan {
            pix_h: 64,
            pix_w: 64,
            out_channels: 3,
            spatial_ratio: 16,
            tile_size_px: None,
            min_overlap_px: 0,
            blend_mode: SpatialBlendMode::EndpointRamp,
            tile_batch_size: 1,
            temporal: Some(temporal),
            pixel_mean: [0.5; 3],
            pixel_std: [0.5; 3],
        };
        let oom = TiledVaeOomPolicy {
            max_retries: 1,
            ..Default::default()
        };

        let mut harness = LocalRunHarness::new();
        let mut host = HostAuthorSession::open_cpu(
            Arc::clone(&harness.engine),
            Arc::new(CheckpointWeightStore::new()),
        )
        .unwrap();
        let mut env = harness.env();
        let mp4_cfg_run = mp4_cfg.clone();
        let (frames_out, emitted_state, reset_count, window_calls, mut writer_slot) = host
            .run_request(&mut env, 1, move |req| {
                Box::pin(async move {
                    let mut st = (0usize, 0usize, 0usize, writer_slot);
                    let frames = decode_tiled_distributed(
                        req,
                        Some(plan),
                        Some(oom),
                        true,
                        DType::Bf16,
                        Some((&z, latent_shape)),
                        &mut st,
                        |s| {
                            s.0 = 0;
                            s.1 += 1;
                            drop(s.3.take());
                            s.3 = Some(
                                Mp4StreamWriter::start(mp4_cfg_run.clone(), Some((&left, &right)))
                                    .map_err(|e| invalid_op("Mp4StreamWriter::start", e))?,
                            );
                            Ok(())
                        },
                        |s, ch| {
                            s.0 += ch.num_frames;
                            s.3.as_mut()
                                .unwrap()
                                .push_rgb8_chunk_owned(ch.data, ch.num_frames)
                                .map_err(|e| invalid_op("push_rgb8_chunk_owned", e))
                        },
                        async |_, s, _, sh| {
                            s.2 += 1;
                            // Window 1 succeeds and streams partial frames; window 2 injects typed OOM!
                            if s.2 == 2 {
                                return Err(AuthorError::Exec(ExecError::OutOfMemory {
                                    location: "h3_vit_tile_window_1".into(),
                                    requested_bytes: 512 << 20,
                                    available_bytes: 128 << 20,
                                    short: strassen::Shortage::of(strassen::Memory::Gpu, strassen::ShortAt::Step),
                                }));
                            }
                            let ot = sh[2] * 4;
                            HostTensor::from_f32(&vec![0.0_f32; sh[0] * 3 * ot * 64 * 64], [sh[0], 3, ot, 64, 64])
                        },
                    )
                    .await?;
                    Ok((frames, st.0, st.1, st.2, st.3))
                })
            })
            .expect("single retry after typed tile OOM must succeed");

        assert_eq!(window_calls, 4, "window 0 + OOM window 1 + retried windows 0..2");
        assert_eq!(reset_count, 1, "must reset writer state once on OOM");
        assert_eq!(frames_out, total_frames);
        assert_eq!(emitted_state, total_frames);

        let writer = writer_slot.take().unwrap();
        let summary = writer.finish().unwrap();
        assert_eq!(
            summary.frames_written, total_frames,
            "restarted Mp4StreamWriter must emit exact frames with zero partial-attempt duplication"
        );
        assert_eq!(summary.audio_samples_written, audio_len);
        let probe = Mp4Reader::probe(&mp4_path).unwrap();
        assert_eq!(probe.frame_count, Some(total_frames as u64));
        assert!(probe.has_audio);
    }

    #[test]
    fn codex_64x64_reference_layout_sizing_matches_qwen3_vl_min_pixels() {
        // 64x64 input upscales to `min_pixels = 65_536` (256x256 -> 64 merged tokens, NOT 4!).
        assert_eq!(reference_image_vision_tokens(64, 64), 64);
        assert_eq!(reference_video_vision_tokens(64, 64, 24, 24.0), 64);
        assert_eq!(reference_video_vision_tokens(64, 64, 25, 24.0), 128);
    }

    #[test]
    fn reference_memo_keys_distinguish_checkpoint_dtype_geometry_seed_and_pixels() {
        let mut memo = H3ReferenceMemo::default_bounded();
        let base = H3ReferenceMemoKey {
            vae_identity: "sha256:vae-a".to_owned(),
            device_kind: "cuda",
            encoder_dtype: "fp16",
            num_frames: 24,
            height: 768,
            width: 1344,
            v_channels: 24,
            seed: 42,
            pixels_sha256: [1u8; 32],
        };
        memo.insert(base.clone(), [1, 24, 6, 48, 84], vec![1.25; 8]);
        assert!(memo.get(&base).is_some(), "exact key must hit");

        let mut diff_vae = base.clone();
        diff_vae.vae_identity = "sha256:vae-b".to_owned();
        assert!(memo.get(&diff_vae).is_none(), "distinct checkpoint must miss");

        let mut diff_dtype = base.clone();
        diff_dtype.encoder_dtype = "bf16";
        assert!(memo.get(&diff_dtype).is_none(), "distinct dtype must miss");

        let mut diff_seed = base.clone();
        diff_seed.seed = 43;
        assert!(memo.get(&diff_seed).is_none(), "distinct seed must miss");

        let mut diff_pix = base.clone();
        diff_pix.pixels_sha256 = [2u8; 32];
        assert!(memo.get(&diff_pix).is_none(), "distinct pixels must miss");
    }

    #[test]
    fn minimax_h3_error_preserves_typed_oom_and_cancellation_for_image_decode_retry() {
        let oom = crate::MinimaxH3Error::Author(strassen::author::AuthorError::Exec(
            strassen::exec::ExecError::OutOfMemory {
                location: "h3_image_tile".to_owned(),
                requested_bytes: 512 << 20,
                available_bytes: 128 << 20,
                short: strassen::Shortage::of(strassen::Memory::Gpu, strassen::ShortAt::Step),
            },
        ));
        let ae = oom.into_author_error("h3_image_vae_decode");
        assert!(matches!(
            ae,
            strassen::author::AuthorError::Exec(strassen::exec::ExecError::OutOfMemory { .. })
        ));
        let me = crate::MinimaxH3Error::Author(ae).into_model_error();
        assert!(matches!(
            me,
            ModelError::Strassen(ref err) if strassen_model::is_vram_oom_error(err)
        ));

        let cancel = crate::MinimaxH3Error::Author(strassen::author::AuthorError::Cancelled);
        assert!(matches!(
            cancel.into_author_error("h3_image_vae_decode"),
            strassen::author::AuthorError::Cancelled
        ));
        let cancel_m = crate::MinimaxH3Error::Author(strassen::author::AuthorError::Cancelled)
            .into_model_error();
        assert!(matches!(cancel_m, ModelError::Cancelled));
    }

    #[test]
    fn h3_step_checkpoint_roundtrip_preserves_start_step_post_meta_and_target_latents() {
        let cfg = MinimaxH3Config::fl2va();
        let sched = H3DualSchedule::build(8, true).unwrap();
        let text_tags = vec![H3_TEXT_TAG; 4];
        let refs = vec![RefLayoutEntry::image(4, 4), RefLayoutEntry::video(2, 4, 4, 0)];
        let mut plan = Ref2VaPackedPlan::build(
            &text_tags,
            &refs,
            128,
            128,
            22,
            [
                cfg.patch_size[0] as u32,
                cfg.patch_size[1] as u32,
                cfg.patch_size[2] as u32,
            ],
            cfg.video_patch_dim() as usize,
            cfg.audio_in_channels as usize,
        )
        .unwrap();
        let cond_v_len = plan.num_condition_video_rows * (cfg.video_patch_dim() as usize);
        let total_v_len = plan.video_indices.len() * (cfg.video_patch_dim() as usize);
        let total_a_len = plan.audio_indices.len() * (cfg.audio_in_channels as usize);
        let mut init_v = vec![0.125_f32; total_v_len];
        for (i, v) in init_v[..cond_v_len].iter_mut().enumerate() {
            *v = 10.0 + (i as f32) * 0.01;
        }
        let init_a = vec![-0.25_f32; total_a_len];
        plan.set_latents(init_v.clone(), init_a).unwrap();
        plan.unprotect_reference_videos(&refs, 0).unwrap();
        plan.build_timestep_plan(&sched).unwrap();

        let target_v: Vec<f32> = (0..(total_v_len - cond_v_len))
            .map(|i| -1.0 + (i as f32) * 0.005)
            .collect();
        let target_a: Vec<f32> = (0..total_a_len)
            .map(|i| 0.5 - (i as f32) * 0.002)
            .collect();
        // Mismatched target length fails loudly.
        assert!(plan.set_target_latents(&target_v[..1], &target_a).is_err());
        // Exact target update preserves condition prefix verbatim.
        plan.set_target_latents(&target_v, &target_a).unwrap();
        assert_eq!(plan.condition_video_slice(), &init_v[..cond_v_len]);
        assert_eq!(plan.target_video_slice(), target_v.as_slice());
        assert_eq!(plan.target_audio_slice(), target_a.as_slice());

        let post_meta = H3PostDenoiseMeta {
            effective_num_frames: 124,
            deliver_start_frame: 12,
            deliver_end_frame: 112,
            carried_frames: 12,
            carried_audio: true,
            splice: Some(SpliceAt { start_s: 1.0, end_s: Some(5.0 + 1.0 / 6.0), overlap_s: 1.0 / 24.0 }),
            retake_warnings: vec!["retake_snap".into()],
        };
        let hs_bf16 = vec![0x3c_u8, 0x00, 0xbe, 0x80, 0x40, 0x00, 0xbf, 0x80];
        let raw = pack_h3_step_checkpoint(
            &plan,
            &sched,
            &hs_bf16,
            3,
            Some(post_meta.clone()),
        )
        .unwrap();
        let (dec_plan, dec_sched, dec_hs, dec_start, dec_post) =
            unpack_h3_step_checkpoint(&raw).unwrap();
        assert_eq!(dec_start, 3);
        assert_eq!(dec_post, Some(post_meta));
        assert_eq!(dec_plan.video_latents, plan.video_latents);
        assert_eq!(dec_plan.audio_latents, plan.audio_latents);
        assert_eq!(dec_plan.position_ids, plan.position_ids);
        assert_eq!(dec_plan.ref_video_rows, plan.ref_video_rows);
        assert_eq!(dec_plan.protected_prefix(), plan.protected_prefix());
        assert_eq!(dec_sched.num_evaluations(), sched.num_evaluations());
        assert_eq!(dec_hs, hs_bf16);

        // `DistributedPlan<H3DenoiseHeader>` pack/unpack round-trips latents, position_ids, and
        // optional resumed BF16 hidden states cleanly.
        let hs_ht = HostTensor::from_raw(
            TensorDesc::contiguous(vec![2, 2], DType::Bf16),
            hs_bf16.clone(),
        )
        .unwrap();
        let dplan = pack_h3_denoise_plan(
            plan.clone(),
            sched.clone(),
            3,
            Some(hs_ht.clone()),
        )
        .unwrap();
        let (u_plan, u_sched, u_start, u_hs) = unpack_h3_denoise_plan(dplan).unwrap();
        assert_eq!(u_start, 3);
        assert_eq!(u_plan.video_latents, plan.video_latents);
        assert_eq!(u_plan.audio_latents, plan.audio_latents);
        assert_eq!(u_plan.position_ids, plan.position_ids);
        assert_eq!(u_plan.ref_video_rows, plan.ref_video_rows);
        assert_eq!(u_plan.protected_prefix(), plan.protected_prefix());
        assert_eq!(u_sched.num_evaluations(), sched.num_evaluations());
        assert_eq!(u_hs, Some(hs_ht));
    }

    #[test]
    fn video_for_reference_and_guide_resolve_identical_downscale_only_768p_grids() {
        for (src_w, src_h, expected) in [
            (3840, 2160, (1344, 768)),
            (1920, 1080, (1344, 768)),
            (1280, 720, (1280, 704)),
            (640, 480, (640, 480)),
            (1080, 1920, (768, 1344)),
            (64, 64, (64, 64)),
        ] {
            let ref_grid = resolve_video_source_grid(src_w, src_h, VideoFor::Reference).unwrap();
            let guide_canvas = clip_canvas_size(src_w, src_h).unwrap();
            let guide_grid = resolve_video_source_grid(
                src_w,
                src_h,
                VideoFor::Guide(guide_canvas.width, guide_canvas.height),
            )
            .unwrap();
            assert_eq!(ref_grid, expected, "Reference grid mismatch for {src_w}x{src_h}");
            assert_eq!(guide_grid, ref_grid, "Guide vs Reference mismatch for {src_w}x{src_h}");
        }
    }

    #[test]
    fn a_trunk_with_adaln_weights_and_tables_computes_turbos_modulation_from_the_weights() {
        use cozy_model_catalog::models::minimax_h3::GenerateInput;
        use cozy_plugin_spec::ModelInputs as _;
        use strassen_model::EntrypointPrepareHints;
        use tensorfs::format::{
            Body, COZY_ARCH_LORA, COZY_ARCH_MINIMAX_H3_DIT, ClassRef, Component, ComponentV2,
            Config, Dtype, GROUP_PINNED_SHARED, GroupKind, GroupMeta, Header, Location, Metadata,
            Tensor,
        };
        use tensorfs::store::Store;

        use crate::plugin_video_req::prepare_generate_request;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path().join("store")).unwrap();
        let checkpoint = |name: &str, arch: &str, config: Value, tensors: &[(&str, &[u64])]| {
            let config: Config = serde_json::from_value(config).unwrap();
            let mut sorted_tensors: Vec<(&str, &[u64])> = tensors.to_vec();
            sorted_tensors.sort_by(|a, b| a.0.cmp(b.0));
            let (mut bytes, mut listed) = (Vec::new(), Vec::new());
            for (key, shape) in sorted_tensors {
                let length = 4 * shape.iter().product::<u64>();
                let at = Location { chunk: 0, offset: bytes.len() as u64, length };
                bytes.resize(bytes.len() + (length as usize).next_multiple_of(4096), 0u8);
                listed.push(Tensor { key: key.into(), dtype: Dtype::F32, shape: shape.to_vec(), body: Body::Data(at) });
            }
            let n_tensors = listed.len();
            let class = ClassRef::new("test", "1", name);
            let component = Component { name: name.into(), class, config, tensors: listed, ..Default::default() };
            let chunk = store.put_bytes(&bytes).unwrap();
            let groups = BTreeMap::from([(
                GROUP_PINNED_SHARED,
                GroupMeta {
                    kind: GroupKind::PinnedShared,
                    aligned_bytes: chunk.length,
                },
            )]);
            let header = Header::new_v2(
                vec![chunk],
                None,
                vec![ComponentV2 {
                    component,
                    arch: arch.into(),
                    groups,
                    tensor_groups: vec![GROUP_PINNED_SHARED; n_tensors],
                }],
                Metadata::new(),
            )
            .unwrap();
            let header = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&header.sha256).unwrap())
        };
        // One block of width 4, with tables for the first timestep only.
        let first = crate::pdd::format_f32_hex(1.0).unwrap();
        let make_cfg = |modulation: MinimaxH3Modulation| {
            let mut val = serde_json::to_value(MinimaxH3Config {
                num_layers: 1,
                hidden_size: 4,
                attention_head_dim: 8,
                num_attention_heads: 1,
                rope_freq_dim: 1,
                modulation,
                ..MinimaxH3Config::fl2va()
            })
            .unwrap();
            val.as_object_mut().unwrap().insert(
                "table_keys".into(),
                serde_json::json!({
                    "final_normalization": [{"index": 0, "timestep": first}],
                    "block_modulation": [{"index": 0, "timestep": first, "modality": "video"}],
                }),
            );
            val
        };
        let weights: (&str, &[u64]) = ("transformer_blocks.0.adaln_proj.linear.weight", &[24, 4]);
        let tables: [(&str, &[u64]); 2] =
            [("transformer_blocks.0.adaln_proj.table", &[1, 6, 4]), ("norm_out.table", &[1, 2, 4])];
        let whole = checkpoint(
            "transformer",
            COZY_ARCH_MINIMAX_H3_DIT,
            make_cfg(MinimaxH3Modulation::Full),
            &[weights, tables[0], tables[1]],
        );
        let pruned = checkpoint(
            "transformer",
            COZY_ARCH_MINIMAX_H3_DIT,
            make_cfg(MinimaxH3Modulation::AdalnPruned),
            &tables,
        );
        let turbo = checkpoint("fl2va_turbo", COZY_ARCH_LORA, serde_json::json!({}), &[
            ("proj_out.weight", &[8, 2, 4]),
            ("proj_out.bias", &[8, 2]),
            ("audio_proj_out.weight", &[8, 2, 4]),
            ("audio_proj_out.bias", &[8, 2]),
            ("transformer_blocks.0.attn.to_q.lora_A.weight", &[1, 4]),
            ("transformer_blocks.0.attn.to_q.lora_B.weight", &[8, 1]),
        ]);

        for (trunk, with_turbo, uses_tables) in
            [(&whole, true, false), (&whole, false, true), (&pruned, true, true), (&pruned, false, true)]
        {
            let mut slots = WeightSlots::new();
            slots.insert_checkpoint("primary", Arc::clone(trunk), None);
            slots.insert_checkpoint("pdd8", Arc::clone(&turbo), None);
            let input = serde_json::json!({"prompt": {"text": "A tram."}, "turbo": with_turbo});
            let request = prepare_generate_request(&GenerateInput::from_wire_value(input).unwrap(), (None, None));
            let hints = EntrypointPrepareHints::typed("generate").with_prepared_state(request.unwrap());
            let resolved = resolve_h3_request_adapters(&hints, &slots, None).unwrap().unwrap();
            let bundle = Arc::clone(&resolved.resources[H3_ADAPTER_BUNDLE_RESOURCE_KEY]);
            let bundle = bundle.downcast::<H3RequestAdapterBundle>().unwrap();
            assert_eq!(
                bundle.adaln_tables.is_some(),
                uses_tables,
                "pruned: {}, turbo: {with_turbo}",
                Arc::ptr_eq(trunk, &pruned)
            );
        }
    }

    #[test]
    fn bound_h3_plate_push_strips_plate_prefixes_for_tensors_and_module_alphas() {
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor};

        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();

        let mut base_bytes = vec![0u8; 4096 * 2];
        let base_chunk = store.put_bytes(&base_bytes).unwrap();
        let make_t = |key: &str, dtype: Dtype, shape: Vec<u64>, offset: u64, length: u64| Tensor {
            key: key.into(),
            dtype,
            shape,
            body: Body::Data(Location { chunk: 0, offset, length }),
        };
        let primary_comp = Component {
            name: "transformer_ref".into(),
            class: ClassRef::new("cozy", "1", "MiniMaxH3Transformer3DModel"),
            config: Config::new(),
            tensors: vec![
                make_t("transformer_blocks.0.attn.to_q.weight", Dtype::BF16, vec![2, 2], 0, 8),
                make_t("transformer_blocks.0.attn.to_k.weight", Dtype::BF16, vec![2, 2], 4096, 8),
            ],
            ..Default::default()
        };
        let primary_hdr = Header::new(vec![base_chunk], None, vec![primary_comp], Metadata::new()).unwrap();
        let primary_id = store.put_bytes(&primary_hdr.to_cbor().unwrap()).unwrap();
        let primary_ck = store.checkpoint_by_digest(&primary_id.sha256).unwrap();

        base_bytes.fill(0);
        for (i, v) in [1.0f32, 2.0].into_iter().enumerate() {
            base_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in [3.0f32, 4.0].into_iter().enumerate() {
            base_bytes[4096 + i * 4..4096 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let plate_chunk = store.put_bytes(&base_bytes).unwrap();
        let mut plate_cfg = Config::new();
        plate_cfg.insert(
            "modules".into(),
            json!({
                "plates.minimax_h3.transformer_blocks.0.attn.to_q": { "alpha": 4.0 },
                "h3_plate.transformer_blocks.0.attn.to_k": { "alpha": 6.0 }
            }),
        );
        let plate_comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("peft", "1", "Adapter"),
            config: plate_cfg,
            tensors: vec![
                make_t("plates.minimax_h3.transformer_blocks.0.attn.to_q.lora_A.weight", Dtype::F32, vec![1, 2], 0, 8),
                make_t("plates.minimax_h3.transformer_blocks.0.attn.to_q.lora_B.weight", Dtype::F32, vec![2, 1], 4096, 8),
                make_t("h3_plate.transformer_blocks.0.attn.to_k.lora_A.weight", Dtype::F32, vec![1, 2], 0, 8),
                make_t("h3_plate.transformer_blocks.0.attn.to_k.lora_B.weight", Dtype::F32, vec![2, 1], 4096, 8),
            ],
            ..Default::default()
        };
        let plate_hdr = Header::new(vec![plate_chunk], None, vec![plate_comp], Metadata::new()).unwrap();
        let plate_id = store.put_bytes(&plate_hdr.to_cbor().unwrap()).unwrap();
        let plate_ck = store.checkpoint_by_digest(&plate_id.sha256).unwrap();

        let bound = BoundH3Plate {
            mode: PlateMode::VfxEdit,
            checkpoint: &plate_ck,
            primary: &primary_ck,
        };
        let mut stack = H3AdapterStack::new();
        bound.push(&mut stack).expect("plate prefixes must strip cleanly and match transformer_ref");
        let set = stack.into_lora_set();
        let dq = set.deltas_for("transformer_blocks.0.attn.to_q");
        let dk = set.deltas_for("transformer_blocks.0.attn.to_k");
        assert_eq!(dq.len(), 1);
        assert_eq!(dk.len(), 1);
        assert_eq!(dq[0].effective_scale, PlateMode::VfxEdit.default_strength() * 4.0);
        assert_eq!(dk[0].effective_scale, PlateMode::VfxEdit.default_strength() * 6.0);
    }

    #[test]
    fn h3_vae_latent_pixel_ranges_aligns_to_17_frame_clips_and_stays_in_bounds() {
        for (pix_n, lat_n, exact_full_cover) in [
            (120usize, 37usize, true),
            (124, 37, true),
            (168, 47, false),
            (288, 82, false),
            (362, 107, true),
        ] {
            let ranges = h3_vae_latent_pixel_ranges(pix_n, lat_n);
            assert_eq!(ranges.len(), lat_n);
            for (t, &(f0, f1)) in ranges.iter().enumerate() {
                assert!(
                    f0 < f1 && f1 <= pix_n,
                    "out-of-bounds range [{f0}, {f1}) at t={t} for {pix_n}->{lat_n}"
                );
                let base = (t / 5) * 17;
                let r = t % 5;
                if base + 17 <= pix_n {
                    // Full unpadded 17-frame clip must hit exact `[1, 4, 4, 4, 4]` phase boundaries!
                    let expected = if r == 0 {
                        (base, base + 1)
                    } else {
                        (base + 1 + (r - 1) * 4, base + 1 + r * 4)
                    };
                    assert_eq!((f0, f1), expected, "exact 17-frame clip phase mismatch at t={t} for {pix_n}->{lat_n}");
                }
            }
            // Spot-check clip-1 anchor reset at `t = 5` -> exact pixel frame `[17, 18)`.
            assert_eq!(ranges[0], (0, 1));
            assert_eq!(ranges[4], (13, 17));
            assert_eq!(ranges[5], (17, 18));
            assert_eq!(ranges[6], (18, 22));
            if exact_full_cover {
                assert_eq!(ranges[lat_n - 1].1, pix_n);
            }
        }
        // Specific final-clip clamping check for padded `120 -> 37` (clip 7 starts at 119; t=36 padded with frame 119):
        let r120 = h3_vae_latent_pixel_ranges(120, 37);
        assert_eq!(r120[35], (119, 120));
        assert_eq!(r120[36], (119, 120));
        // Exact `17n + 5` partition checks for `124 -> 37` and `362 -> 107`:
        let r124 = h3_vae_latent_pixel_ranges(124, 37);
        assert_eq!(r124[35], (119, 120));
        assert_eq!(r124[36], (120, 124));
        let r362 = h3_vae_latent_pixel_ranges(362, 107);
        assert_eq!(r362[105], (357, 358));
        assert_eq!(r362[106], (358, 362));
    }

    #[test]
    fn carried_audio_5s_lead_in_alignment_and_trailing_40_tick_slicing() {
        let sr = H3_AUDIO_SAMPLING_RATE as usize; // 32_000
        let hop = H3_AUDIO_DEFAULT_HOP; // 800 (40 ticks/sec)
        let a_ch = 32usize;

        // 1. Source clip >= 5 s (8 s = 256_000 samples), seam at 6.5 s (208_000):
        //    extracts exact 5.0 s (160_000 samples = 200 ticks) ending at 208_000.
        let total = 8 * sr;
        let left: Vec<f32> = (0..total).map(|i| i as f32).collect();
        let right: Vec<f32> = (0..total).map(|i| -(i as f32)).collect();
        let seam = (6 * sr + sr / 2) as isize; // 208_000
        let (wl, wr) = extract_h3_carried_audio_lead_in(&left, &right, seam, hop);
        assert_eq!(wl.len(), 5 * sr);
        assert_eq!(wr.len(), 5 * sr);
        assert_eq!(wl.len() / hop, 200);
        assert_eq!(wl[0], (seam as usize - 5 * sr) as f32);
        assert_eq!(*wl.last().unwrap(), (seam as usize - 1) as f32);
        assert_eq!(*wr.last().unwrap(), -((seam as usize - 1) as f32));

        // 2. Source clip < 5 s and > 1 s (2.5 s = 80_000 samples, exact multiple of hop):
        //    extracts full 2.5 s (100 ticks) ending at seam.
        let seam_25 = (2 * sr + sr / 2) as isize; // 80_000
        let (wl25, _) = extract_h3_carried_audio_lead_in(&left[..80_000], &right[..80_000], seam_25, hop);
        assert_eq!(wl25.len(), 80_000);
        assert_eq!(wl25.len() / hop, 100);
        assert_eq!(wl25[0], 0.0);
        assert_eq!(*wl25.last().unwrap(), 79_999.0);

        // 3. Non-hop-aligned seam (1.2625 s = 40_400 samples): left-pads 400 zeros to 40_800
        //    (51 ticks) so the final sample lands at exact seam 40_399 with zero phase shift!
        let seam_odd = 40_400isize;
        let (wl_odd, _) = extract_h3_carried_audio_lead_in(&left[..40_400], &right[..40_400], seam_odd, hop);
        assert_eq!(wl_odd.len(), 40_800);
        assert_eq!(wl_odd.len() % hop, 0);
        assert!(wl_odd[..400].iter().all(|&v| v == 0.0));
        assert_eq!(wl_odd[400], 0.0);
        assert_eq!(wl_odd[401], 1.0);
        assert_eq!(*wl_odd.last().unwrap(), 40_399.0);

        // 4. Short clip < 1 s (0.5 s = 16_000 samples): left-pads 16_000 zeros to 32_000 (40 ticks)
        //    ending at seam 15_999.
        let seam_short = (sr / 2) as isize;
        let (wl_short, _) = extract_h3_carried_audio_lead_in(&left[..sr / 2], &right[..sr / 2], seam_short, hop);
        assert_eq!(wl_short.len(), sr);
        assert!(wl_short[..sr / 2].iter().all(|&v| v == 0.0));
        assert_eq!(wl_short[sr / 2], 0.0);
        assert_eq!(wl_short[sr / 2 + 1], 1.0);
        assert_eq!(*wl_short.last().unwrap(), (sr / 2 - 1) as f32);

        // 5. `slice_trailing_stereo_audio_latent_ticks` keeps exact trailing 40 ticks for BOTH L & R.
        let src_ticks = 200usize;
        let mut packed = Vec::with_capacity(2 * src_ticks * a_ch);
        for ch in 0..2usize {
            for t in 0..src_ticks {
                for c in 0..a_ch {
                    packed.push((ch * 10_000 + t * 100 + c) as f32);
                }
            }
        }
        let trailing = slice_trailing_stereo_audio_latent_ticks(packed, a_ch, AUDIO_TICKS);
        assert_eq!(trailing.len(), 2 * AUDIO_TICKS * a_ch);
        // Channel 0 first kept tick = 160, last kept tick = 199.
        assert_eq!(trailing[0], (160 * 100) as f32);
        assert_eq!(trailing[(AUDIO_TICKS - 1) * a_ch], (199 * 100) as f32);
        // Channel 1 first kept tick = 160, last kept tick = 199.
        let ch1 = AUDIO_TICKS * a_ch;
        assert_eq!(trailing[ch1], (10_000 + 160 * 100) as f32);
        assert_eq!(trailing[ch1 + (AUDIO_TICKS - 1) * a_ch], (10_000 + 199 * 100) as f32);
    }

    #[test]
    fn a_multi_window_upscale_runs_sol_from_the_step_that_one_window_does() {
        use strassen::SmArch;
        use crate::runner::H3DitBlockSpec;

        let make_spec = |policy: AttentionPolicy| H3DitBlockSpec {
            segments: Vec::new(),
            // Multi-window upscale executes 1-evaluation passes (`s_idx = 0, total_steps = 1`).
            step_idx: 0,
            total_steps: 1,
            global_seq_len: 133_200,
            protected_prefix: 128,
            sink_k_tokens: 128,
            attn_policy: policy,
            outlier_key_blocks: vec![false; 50],
            sequence_parallel: false,
            ff_stripes: 1,
            fold_norm_weights: false,
        };

        // Fast upscale (`1 + rest`): step 0 dense, steps 1 & 2 Sol block-sparse (with 0/1 dense).
        let fast_base = AttentionPolicy::from_sparse_schedule(
            h3_upscale_sparse_schedule(InferenceProfile::Fast),
            InferenceProfile::Fast,
            SmArch::Sm120,
        );
        let s0 = make_spec(upscale_window_step_attention_policy(&fast_base, 0, 3));
        assert_eq!(s0.block_attention_approx(0), Approx::Int8Dense);
        assert_eq!(s0.block_attention_approx(10), Approx::Int8Dense);

        for step_idx in [1usize, 2usize] {
            let sp = make_spec(upscale_window_step_attention_policy(&fast_base, step_idx, 3));
            assert_eq!(sp.block_attention_approx(0), Approx::Int8Dense);
            assert_eq!(sp.block_attention_approx(1), Approx::Int8Dense);
            for block in [10, 45, 48, 49] {
                assert_eq!(
                    sp.block_attention_approx(block),
                    Approx::sol_block_sparse(128, fast_base.tau),
                    "multi-window upscale Fast step {step_idx} must run Sol sparse on block {block}"
                );
            }
        }

        // Aggressive upscale (`0 + all, tau = 1.75`): ALL steps run Sol block-sparse!
        let agg_base = AttentionPolicy::from_sparse_schedule(
            h3_upscale_sparse_schedule(InferenceProfile::Aggressive),
            InferenceProfile::Aggressive,
            SmArch::Sm120,
        );
        for step_idx in 0..3 {
            let sp = make_spec(upscale_window_step_attention_policy(&agg_base, step_idx, 3));
            assert_eq!(
                sp.block_attention_approx(10),
                Approx::sol_block_sparse(128, agg_base.tau),
                "multi-window upscale Aggressive step {step_idx} must run Sol sparse"
            );
        }

        // Quality upscale: stays Exact on all steps.
        let qual_base = AttentionPolicy::from_sparse_schedule(
            h3_upscale_sparse_schedule(InferenceProfile::Quality),
            InferenceProfile::Quality,
            SmArch::Sm120,
        );
        for step_idx in 0..3 {
            let sp = make_spec(upscale_window_step_attention_policy(&qual_base, step_idx, 3));
            assert_eq!(sp.block_attention_approx(10), Approx::Exact);
        }
    }

    #[test]
    fn cr676_voice_timbre_preprocessing_only_runs_for_lends_voice_with_generate_audio() {
        use std::f64::consts::PI;
        use cozy_model_catalog::models::minimax_h3::GenerateInput;
        use cozy_plugin_spec::ModelInputs as _;
        use crate::plugin_video_req::prepare_generate_request;

        let sr = H3_AUDIO_SAMPLING_RATE;
        let total = (14.3 * f64::from(sr)).round() as usize;
        let mut raw_left = vec![0.0f32; total];
        let quiet_amp = 10.0_f64.powf(-30.0 / 20.0) * 2.0_f64.sqrt();
        for (start_s, end_s) in [(0.6, 1.5), (2.5, 9.7), (10.5, 13.7)] {
            let i0 = (start_s * f64::from(sr)).round() as usize;
            let i1 = (end_s * f64::from(sr)).round() as usize;
            for (k, slot) in raw_left[i0..i1].iter_mut().enumerate() {
                let t = (i0 + k) as f64 / f64::from(sr);
                *slot = (quiet_amp * (2.0 * PI * 260.0 * t).sin()) as f32;
            }
        }
        // Subtle L/R difference so exact bit-for-bit preservation checks both channels.
        let raw_right: Vec<f32> = raw_left.iter().map(|&v| v * 0.95).collect();
        let make_ref = |lends_voice: bool| H3ReferenceInput {
            kind: RefKind::Audio,
            source: MediaSource::InlineAudio {
                left: raw_left.clone(),
                right: raw_right.clone(),
                sample_rate: sr,
            },
            has_audio: Some(true),
            lends_voice,
            is_edit: false,
        };

        // 1. Exact Audio Lock (`hear_source_audio=true, generate_audio=false, lends_voice=false`):
        //    100% bit-for-bit untouched (zero trim, zero shift, zero gain change).
        let exact_lock = decode_all_reference_media(&[make_ref(false)], None, 1024, false).unwrap();
        let (el, er) = exact_lock[0].audio_stereo.as_ref().unwrap();
        assert_eq!(el, &raw_left);
        assert_eq!(er, &raw_right);

        // 2. `fully_copy` / `partially_copy` with `generate_audio=true` (`lends_voice=false`):
        //    100% bit-for-bit untouched!
        let copy_track = decode_all_reference_media(&[make_ref(false)], None, 1024, true).unwrap();
        let (cl, cr) = copy_track[0].audio_stereo.as_ref().unwrap();
        assert_eq!(cl, &raw_left);
        assert_eq!(cr, &raw_right);

        // 3. Even if `lends_voice=true`, `generate_audio=false` (Exact Audio Lock mode) bypasses
        //    preprocessing 100% bit-for-bit.
        let lock_with_flag = decode_all_reference_media(&[make_ref(true)], None, 1024, false).unwrap();
        let (ll, lr) = lock_with_flag[0].audio_stereo.as_ref().unwrap();
        assert_eq!(ll, &raw_left);
        assert_eq!(lr, &raw_right);

        // 4. Voice-timbre reference (`lends_voice=true, generate_audio=true`): trimmed to 6.5–8.0 s,
        //    normalized to -18 dBFS (+-0.5 dB), peaks <= 0.892 (-1 dBTP).
        let voice_ref = decode_all_reference_media(&[make_ref(true)], None, 1024, true).unwrap();
        let (vl, vr) = voice_ref[0].audio_stereo.as_ref().unwrap();
        let out_dur = vl.len() as f64 / f64::from(sr);
        assert_eq!(vl.len(), vr.len());
        assert!((6.5..=8.0).contains(&out_dur), "expected 6.5–8.0 s, got {out_dur:.3} s");
        let ms: f64 = vl
            .iter()
            .zip(vr.iter())
            .map(|(&l, &r)| f64::from(l) * f64::from(l) + f64::from(r) * f64::from(r))
            .sum::<f64>()
            / (2.0 * vl.len() as f64);
        let rms_db = 20.0 * ms.sqrt().log10();
        let peak = vl.iter().chain(vr.iter()).fold(0.0f32, |m, &v| m.max(v.abs()));
        assert!((rms_db - (-18.0)).abs() <= 0.5, "expected ~-18 dBFS, got {rms_db:.2} dB");
        assert!(peak <= 0.892, "expected peak <= 0.892 (-1 dBTP), got {peak}");

        // 5. Request-level wire verification: `fully_copy` / `partially_copy` / `hear_source_audio`
        //    set `lends_voice == false`, whereas `voice_owner` sets `lends_voice == true`.
        for mode in ["fully_copy", "partially_copy"] {
            let inp = GenerateInput::from_wire_value(json!({
                "prompt": {
                    "text": format!(
                        "subject_definitions:\n<Picture 1> is the scene.\n<Audio 1> is the track.\n\n\
                         retention_analysis:\n<Audio 1>: {mode}.\n\ndetailed_description:\n[Shot 1] Moves."
                    ),
                    "references": [
                        { "key": "Picture 1", "type": "image", "file": "img_1" },
                        { "key": "Audio 1", "type": "audio", "file": "aud_1" }
                    ]
                },
                "hear_source_audio": mode == "fully_copy",
                "generate_audio": mode == "partially_copy"
            }))
            .unwrap();
            let MinimaxH3PreparedRequest::Standard(req) =
                prepare_generate_request(&inp, (None, None)).unwrap()
            else {
                panic!("expected Standard request");
            };
            assert!(!req.references[1].lends_voice, "{mode} must keep lends_voice=false");
        }
        let timbre_inp = GenerateInput::from_wire_value(json!({
            "prompt": {
                "text": "subject_definitions:\n<Hero> is shown in <Picture 1>.\n\ndetailed_description:\n[Shot 1] <Hero> (S1) speaks.",
                "references": [
                    { "key": "Hero", "type": "image", "file": "img_1" },
                    { "key": "HeroVoice", "type": "audio", "file": "aud_1", "voice_owner": "Hero" }
                ]
            },
            "hear_source_audio": false,
            "generate_audio": true
        }))
        .unwrap();
        let MinimaxH3PreparedRequest::Standard(timbre_req) =
            prepare_generate_request(&timbre_inp, (None, None)).unwrap()
        else {
            panic!("expected Standard request");
        };
        assert!(timbre_req.references[1].lends_voice && timbre_req.generate_audio);
    }

    #[test]
    fn orbit_bridged_splice_drops_duplicate_endpoint_strips_orb360_lora_and_uses_standard_mp4_preset() {
        use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta};

        // 1. Bridged splice geometry: synthetic 362-frame turn where frame 356 best matches frame 0,
        //    plus a 121-frame 5 s bridge starting at frame[326] and ending at frame[0].
        let (w, h) = (16usize, 16usize);
        let fb = w * h * 3;
        let turn_frames = 362usize;
        let mut turn_rgb = vec![0u8; turn_frames * fb];
        for i in 0..turn_frames {
            let val = if i == 0 || i == 356 {
                200u8
            } else {
                ((i * 7) % 180) as u8
            };
            turn_rgb[i * fb..(i + 1) * fb].fill(val);
        }
        let slices: Vec<&[u8]> = (0..turn_frames)
            .map(|i| &turn_rgb[i * fb..(i + 1) * fb])
            .collect();
        let plan = plan_bridged_loop(&slices, w, h).expect("plan bridged loop");
        assert_eq!(plan.turn_frame, 356);
        // round(356 / 12) = 30 -> start = 326, span = 30, arc = round(360 * 30 / 356) = 30
        assert_eq!(plan.bridge_start_frame, 326);
        assert_eq!(plan.bridge_span_frames, 30);
        assert_eq!(plan.arc_degrees, 30);

        let bridge_frames = 121usize;
        let mut bridge_rgb = vec![0u8; bridge_frames * fb];
        for j in 0..bridge_frames {
            let val = if j == bridge_frames - 1 {
                200u8 // matches frame 0!
            } else {
                (10 + j) as u8
            };
            bridge_rgb[j * fb..(j + 1) * fb].fill(val);
        }

        let (spliced, out_count, seam_psnr_db) = splice_bridged_rgb8_frames(
            &turn_rgb,
            turn_frames,
            &bridge_rgb,
            bridge_frames,
            w,
            h,
            &plan,
        )
        .expect("splice bridged RGB8 frames");
        assert_eq!(out_count, plan.turn_frame, "output frame count must equal turn_frame (start + span)");
        assert_eq!(spliced.len(), out_count * fb);
        // Prefix 0..bridge_start_frame comes verbatim from turn_rgb.
        assert_eq!(
            &spliced[..plan.bridge_start_frame * fb],
            &turn_rgb[..plan.bridge_start_frame * fb]
        );
        // Bridge tail picks 0..span match `bridged_frame_picks` and drop duplicate endpoint frame 120.
        let picks = crate::orbit::bridged_frame_picks(plan.bridge_span_frames, bridge_frames).unwrap();
        assert!(
            *picks.last().unwrap() < bridge_frames - 1,
            "bridge splice must drop duplicate closing frame {} (last pick = {})",
            bridge_frames - 1,
            picks.last().unwrap()
        );
        for (offset, &pick) in picks.iter().enumerate() {
            let dst_idx = plan.bridge_start_frame + offset;
            assert_eq!(
                &spliced[dst_idx * fb..(dst_idx + 1) * fb],
                &bridge_rgb[pick * fb..(pick + 1) * fb]
            );
        }
        assert_eq!(seam_psnr_db, 99.0, "exact closing frame match with frame 0 yields 99 dB PSNR");

        // 2. ORB360 LoRA stripping for bridge shot: preserves PDD-8 Turbo AND caller LoRAs, removes orb360:*.
        let mk_adapter = |name: &str| {
            LoraAdapter::from_layers(
                name,
                LoraFormat::DiffusersLora,
                1.0,
                vec![LoraLayerDelta::new(
                    "transformer_blocks.0.attn.to_q",
                    4,
                    4,
                    1,
                    1.0,
                    vec![0.1; 4],
                    vec![0.1; 4],
                    None,
                    LoraFormat::DiffusersLora,
                )
                .unwrap()],
            )
        };
        let turn_loras = LoraSet::empty()
            .with_adapter(mk_adapter("minimax-h3-pdd8-ref2va:abc123"))
            .with_adapter(mk_adapter("orb360:deadbeef"))
            .with_adapter(mk_adapter("caller:cafebabe:style"));
        let bridge_loras = orbit_bridge_loras_without_orb360(&turn_loras);
        let bridge_names: Vec<&str> = bridge_loras.adapters().iter().map(|a| a.name.as_str()).collect();
        assert_eq!(
            bridge_names,
            vec!["minimax-h3-pdd8-ref2va:abc123", "caller:cafebabe:style"]
        );

        // 3. Single-pass Orbit MP4 config uses standard `"medium"` preset (NOT `"ultrafast"`),
        //    GOP=1 all-intra, and exact Orbit metadata JSON.
        let cfg = orbit_mp4_config("/tmp/orbit_single_pass.mp4", 768, 768);
        assert_eq!(cfg.preset, "medium");
        assert_eq!(cfg.keyframe_interval, Some(1));
        assert_eq!(
            cfg.metadata.get("comment").map(String::as_str),
            Some(r#"{"orbit":{"degrees":360,"direction":"cw","loops":true}}"#)
        );
    }

    #[test]
    fn orbit_bridged_keeps_unshared_lora_set_preserves_caller_loras_and_skips_resume_on_pass2() {
        use cozy_model_catalog::models::orbit::OrbitInput;
        use cozy_plugin_spec::ModelInputs as _;
        use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta};
        use strassen_model::{EntrypointPrepareHints, HostAuthorSession, InvokeMeta, LocalRunHarness};
        use tensorfs::format::{
            Body, COZY_ARCH_LORA, COZY_ARCH_MINIMAX_H3_DIT, ClassRef, Component, ComponentV2,
            Config, Dtype, GROUP_PINNED_SHARED, GroupKind, GroupMeta, Header, Location, Metadata,
            Tensor,
        };
        use tensorfs::store::Store;

        use crate::plugin_video_req::prepare_orbit_request;

        // 1. `resolve_h3_request_adapters` for Orbit MUST return an unshared `Arc<LoraSet>`
        //    (strong_count == 1) so `cozy-runtime::lora_slots::append_caller_loras` (`Arc::get_mut`)
        //    succeeds when a caller passes custom LoRAs.
        let dir = tempfile::tempdir().unwrap();
        let tfs_store = Store::shared(dir.path().join("store")).unwrap();
        let make_ck = |name: &str, arch: &str, config: Value, tensors: &[(&str, &[u64])]| {
            let config: Config = serde_json::from_value(config).unwrap();
            let mut sorted: Vec<(&str, &[u64])> = tensors.to_vec();
            sorted.sort_by(|a, b| a.0.cmp(b.0));
            let (mut bytes, mut listed) = (Vec::new(), Vec::new());
            for (key, shape) in sorted {
                let length = 4 * shape.iter().product::<u64>();
                let at = Location { chunk: 0, offset: bytes.len() as u64, length };
                bytes.resize(bytes.len() + (length as usize).next_multiple_of(4096), 0u8);
                listed.push(Tensor {
                    key: key.into(),
                    dtype: Dtype::F32,
                    shape: shape.to_vec(),
                    body: Body::Data(at),
                });
            }
            let n_tensors = listed.len();
            let comp = Component {
                name: name.into(),
                class: ClassRef::new("test", "1", name),
                config,
                tensors: listed,
                ..Default::default()
            };
            let chunk = tfs_store.put_bytes(&bytes).unwrap();
            let groups = BTreeMap::from([(
                GROUP_PINNED_SHARED,
                GroupMeta {
                    kind: GroupKind::PinnedShared,
                    aligned_bytes: chunk.length,
                },
            )]);
            let hdr = Header::new_v2(
                vec![chunk],
                None,
                vec![ComponentV2 {
                    component: comp,
                    arch: arch.into(),
                    groups,
                    tensor_groups: vec![GROUP_PINNED_SHARED; n_tensors],
                }],
                Metadata::new(),
            )
            .unwrap();
            let id = tfs_store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            Arc::new(tfs_store.checkpoint_by_digest(&id.sha256).unwrap())
        };
        let cfg_val = serde_json::to_value(MinimaxH3Config {
            num_layers: 1,
            hidden_size: 4,
            attention_head_dim: 8,
            num_attention_heads: 1,
            rope_freq_dim: 1,
            ..MinimaxH3Config::ref2va()
        })
        .unwrap();
        let ref_trunk = make_ck(
            "transformer_ref",
            COZY_ARCH_MINIMAX_H3_DIT,
            cfg_val,
            &[("transformer_blocks.0.attn.to_q.weight", &[8, 4])],
        );
        let ref_turbo = make_ck(
            "ref2va_turbo",
            COZY_ARCH_LORA,
            json!({}),
            &[
                ("proj_out.weight", &[8, 2, 4]),
                ("proj_out.bias", &[8, 2]),
                ("audio_proj_out.weight", &[8, 2, 4]),
                ("audio_proj_out.bias", &[8, 2]),
                ("transformer_blocks.0.attn.to_q.lora_A.weight", &[1, 4]),
                ("transformer_blocks.0.attn.to_q.lora_B.weight", &[8, 1]),
            ],
        );
        let orb_lora = make_ck(
            "lora",
            COZY_ARCH_LORA,
            json!({}),
            &[
                ("transformer_blocks.0.attn.to_q.lora_A.weight", &[1, 4]),
                ("transformer_blocks.0.attn.to_q.lora_B.weight", &[8, 1]),
            ],
        );
        let mut wslots = WeightSlots::new();
        wslots.insert_checkpoint("primary", ref_trunk, None);
        wslots.insert_checkpoint("pdd8", ref_turbo, None);
        wslots.insert_checkpoint("invoke_source.lora", orb_lora, None);
        let orbit_in = OrbitInput::from_wire_value(json!({
            "prompt": {
                "text": "<hero>",
                "references": [{ "key": "hero", "type": "image", "file": "sha256:hero" }]
            },
            "loop_mode": "bridged"
        }))
        .unwrap();
        let prep = prepare_orbit_request(&orbit_in, (None, None)).unwrap();
        let hints = EntrypointPrepareHints::typed("orbit").with_prepared_state(prep);
        let mut resolved = resolve_h3_request_adapters(&hints, &wslots, None)
            .expect("resolve orbit adapters")
            .expect("fresh resolution");
        assert_eq!(
            Arc::strong_count(&resolved.loras),
            1,
            "ResolvedRequestAdapters.loras must have strong_count == 1 for append_caller_loras Arc::get_mut"
        );
        assert!(
            Arc::get_mut(&mut resolved.loras).is_some(),
            "Arc::get_mut on Orbit resolved LoraSet must succeed"
        );

        // 2. Live `Request::with_filtered_loras` / `swap_request_loras` strips ONLY `orb360:*`,
        //    preserves both PDD-8 Turbo AND caller LoRAs during Pass 2, and unconditionally
        //    restores the original 3-adapter stack on both `Ok` and `Err`.
        let weight_store = Arc::new(CheckpointWeightStore::new());
        weight_store
            .insert_f32("model", "transformer_blocks.0.attn.to_q.weight", [4, 4], &[0.0f32; 16])
            .unwrap();
        let mk_ad = |name: &str| {
            LoraAdapter::from_layers(
                name,
                LoraFormat::DiffusersLora,
                1.0,
                vec![LoraLayerDelta::new(
                    "transformer_blocks.0.attn.to_q",
                    4,
                    4,
                    1,
                    1.0,
                    vec![0.1; 4],
                    vec![0.1; 4],
                    None,
                    LoraFormat::DiffusersLora,
                )
                .unwrap()],
            )
        };
        let initial_set = Arc::new(
            LoraSet::empty()
                .with_adapter(mk_ad("minimax-h3-pdd8-ref2va:abc123"))
                .with_adapter(mk_ad("orb360:deadbeef"))
                .with_adapter(mk_ad("caller:cafebabe:style")),
        );
        let mut harness = LocalRunHarness::new();
        let mut host = HostAuthorSession::open_cpu(
            Arc::clone(&harness.engine),
            Arc::clone(&weight_store),
        )
        .unwrap();
        let mut env = harness
            .env()
            .with_loras(initial_set)
            .with_invoke_meta(InvokeMeta {
                resume_checkpoint: Some(Arc::from(vec![0xDE, 0xAD, 0xBE, 0xEF])),
                ..Default::default()
            });

        let active_names = |store: &CheckpointWeightStore| -> Vec<String> {
            store
                .adapter_stack()
                .into_iter()
                .flat_map(|(_, ov)| {
                    ov.loras
                        .adapters()
                        .iter()
                        .map(|a| a.name.clone())
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        let full_expected = vec![
            "minimax-h3-pdd8-ref2va:abc123".to_owned(),
            "orb360:deadbeef".to_owned(),
            "caller:cafebabe:style".to_owned(),
        ];
        let bridge_expected = vec![
            "minimax-h3-pdd8-ref2va:abc123".to_owned(),
            "caller:cafebabe:style".to_owned(),
        ];

        let store_ref = Arc::clone(&weight_store);
        let full_expected_inner = full_expected.clone();
        let bridge_expected_inner = bridge_expected.clone();
        host.run_request(&mut env, 1, move |req| {
            Box::pin(async move {
                assert_eq!(active_names(&store_ref), full_expected_inner);

                // 2a. Ok path: strips orb360, keeps PDD-8 + caller LoRA, then restores full stack.
                let seen_ok = req
                    .with_filtered_loras(is_orbit_bridge_kept_adapter, async |_| {
                        Ok(active_names(&store_ref))
                    })
                    .await
                    .expect("with_filtered_loras Ok");
                assert_eq!(seen_ok, bridge_expected_inner);
                assert_eq!(active_names(&store_ref), full_expected_inner);

                // 2b. Err path: restores full stack unconditionally even when bridge fails.
                let mut seen_err_inner = Vec::new();
                let err = req
                    .with_filtered_loras(is_orbit_bridge_kept_adapter, async |_| {
                        seen_err_inner = active_names(&store_ref);
                        Err::<(), _>(invalid_op("synthetic_bridge_failure", "boom"))
                    })
                    .await
                    .unwrap_err();
                assert!(err.to_string().contains("boom"));
                assert_eq!(seen_err_inner, bridge_expected_inner);
                assert_eq!(active_names(&store_ref), full_expected_inner);

                // 3. `H3ResumePolicy::NON_RESUMABLE` (`allow_resume = false, allow_yield = false`):
                //    Pass 1 (`allow_resume = true`) attempts to unpack `req.resume_checkpoint()`,
                //    while Pass 2 (`allow_resume = false`) ignores Pass 1's checkpoint and decodes fresh!
                assert!(!H3ResumePolicy::NON_RESUMABLE.allow_resume);
                assert!(!H3ResumePolicy::NON_RESUMABLE.allow_yield);
                assert!(H3ResumePolicy::RESUMABLE.allow_resume);
                assert!(H3ResumePolicy::RESUMABLE.allow_yield);

                let bridge_req = MinimaxH3Request::for_orbit_bridge(
                    &crate::orbit::build_orbit_bridge_prompt(30),
                    vec![10u8; 64 * 64 * 3],
                    vec![200u8; 64 * 64 * 3],
                    64,
                    64,
                    5,
                    99,
                    true,
                    InferenceProfile::Fast,
                )
                .unwrap();
                let pass1_resume_err = prepare_or_resume_h3_inputs(
                    req,
                    &bridge_req,
                    InferenceProfile::Fast,
                    4,
                    H3ResumePolicy::RESUMABLE.allow_resume,
                )
                .err()
                .expect("allow_resume=true must read invalid resume_checkpoint bytes");
                assert!(
                    pass1_resume_err.to_string().contains("unpack_h3_step_checkpoint"),
                    "unexpected error: {pass1_resume_err}"
                );
                let pass2_prep = prepare_or_resume_h3_inputs(
                    req,
                    &bridge_req,
                    InferenceProfile::Fast,
                    4,
                    H3ResumePolicy::NON_RESUMABLE.allow_resume,
                )
                .expect("allow_resume=false must ignore Pass 1 resume_checkpoint and prepare fresh");
                match pass2_prep {
                    H3InputPreparation::Fresh(fresh) => {
                        assert!(fresh.decoded_first.is_some());
                        assert!(fresh.decoded_last.is_some());
                        assert!(fresh.decoded_refs.is_empty());
                    }
                    H3InputPreparation::Resumed(_) => {
                        panic!("Pass 2 with allow_resume=false must never enter Resumed state");
                    }
                }
                Ok(())
            })
        })
        .expect("HostAuthorSession run_request must succeed");
        assert_eq!(active_names(&weight_store), full_expected);
    }
}
