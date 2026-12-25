//! Live GPU/CPU execution engine for pure `#[entrypoint]` **MiniMax-H3** (`_/minimax-h3` +
//! `_/orbit`) on ONE unified host & `CheckpointWeightStore` (`Request<'r>` + `Ops<'g>`):
//! - ZERO `ModelPlugin`, ZERO `ModelSession`, ZERO dual-host (`dit_host`/`aux_host`) split!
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
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strassen::adapter::{AttentionPolicy, InferenceProfile, LoraSet};
use strassen::author::{CheckpointWeightStore, WeightResolver};
use strassen::engine::Engine;
use strassen::prelude::*;
use strassen::{Error, Result};
use strassen_media::fit::{FrameFit, cover_within_aspect, fit_resampled_rgb8_frames};
use strassen_media::mux::{
    Mp4Probe, Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig, ffmpeg_available,
};
use strassen_media::splice::{SpliceAt, splice_video};
use strassen_media::video::{
    center_crop_rgb8_frames, decode_audio_file_stereo_f32, decode_video_file_resampled_rgb8,
    extract_stereo_audio_window,
};
use strassen_model::{
    BinaryPacketReader, BinaryPacketWriter, EntrypointPrepareHints, INVOKE_UNBOUND_RESOURCE_KEY,
    ModelError, PeftParseOptions, ResolvedRequestAdapters, Result as ModelResult,
    TextEncodeRefMedia, TextEncodeRgbImage, TextEncodeVideoClip, VARIANT_NAME_RESOURCE_KEY,
    WeightSlots, parse_checkpoint_peft_lora, prefetch_checkpoint_needs,
};
use tensorfs::sha256::{digest as sha256_digest, hex_digest};
use tensorfs::store::Checkpoint;

use crate::audio_vae::{
    H3_AUDIO_VAE_SLOT, H3AudioVaeConfig, build_causal_attn_mask_f32, forward_h3_audio_decode,
    forward_h3_audio_encode, mount_h3_audio_vae_checkpoint,
    normalize_and_pack_stereo_audio_latents, unpack_and_denormalize_stereo_audio_latents,
};
use crate::checkpoints::{
    H3ReferenceMemo, H3ReferenceMemoKey, LoadedRegenerate2kOverlay,
    extract_pdd8_component_safetensors, h3_trunk_need_set,
    load_base_adaln_tables_from_checkpoint, load_orb360_lora_from_checkpoint,
    load_regenerate_2k_overlay_from_checkpoint, load_side_file_adaln_tables,
    minimax_h3_active_variant_name, mount_h3_dit_on_store, mount_h3_vae_on_store,
    parse_pdd8_adaln_tables_from_safetensors, resolve_effective_trunk,
};
use crate::continuation::{
    AUDIO_TICKS, AVContext, AVContextAudio, AVContextVideo, CONTEXT_FRAMES, Carry,
    ContinuationPlan, RETAKE_PREFIX_FRAMES, RETAKE_SUFFIX_FRAMES, Rational, RenderProvenance,
    RetakePlan, align_context_rows, carries, export_context, unprotect_carried,
};
use crate::orbit::{
    OrbitLoopMode, compute_seam_psnr_db, orbit_metadata_json, orbit_mp4_config, plan_bridged_loop,
    plan_pinned_loop,
};
use crate::pdd::{AdalnPrunedHostTables, Pdd8TurboOverlay, PddOutputHeads};
use crate::plates::{H3_PLATE_STRIP_PREFIXES, H3AdapterKind, H3AdapterStack, PlateMode};
use crate::plugin::{
    TAP_AUDIO_LATENT_FINAL, TAP_AUDIO_WAV, TAP_LATENT_FINAL, TAP_TEXT_HIDDEN, TAP_VIDEO_FRAMES,
};
use crate::plugin_video_req::{
    H3_DEFAULT_REF_IMAGE_SHORT_EDGE, H3GuideWindow, H3ReferenceInput, MediaSource,
    MinimaxH3PreparedRequest, MinimaxH3Request, MinimaxH3UpscaleRequest, OrbitRequest,
    build_orbit_h3_request, h3_regenerate_sparse_schedule, h3_regular_sparse_schedule,
    h3_turbo_sparse_schedule, prepare_orbit_plan,
};
use crate::ref2va::{
    AnchorLatentInput, ClipRows, DeterministicNormalRng, GaussianRng, GuideLatentInput,
    H3_MAX_CANVAS_RATIO, H3_QWEN_TEMPORAL_PATCH_SIZE, H3_QWEN_VIDEO_SAMPLE_FPS,
    H3_REFERENCE_IMAGE_SHORT_EDGE, Ref2VaPackedPlan, RefKind, RefLayoutEntry,
    VisualConditionLatent, clip_size, pack_ref2va_noised_latents, within_ratio,
};
use crate::regenerate::{
    H3_LATENT_UPSCALER_MAX_SCALE, H3_VIDEO_LATENT_MEAN, H3_VIDEO_LATENT_STD, LatentResizer3DConfig,
    Regenerate2kPlan, RegenerateResolution, blend_temporal_windows, forward_latent_resizer_3d,
    mount_latent_resizer_3d,
};
use crate::runner::{
    H3AdalnSource, H3DenoiseOutcome, H3DenoiseOutput, H3TextCondInput, PrecomputedAdalnTables,
    canonical_f32_bits, denoise_h3_ref2va_on_request, denoise_h3_ref2va_resumable_on_request,
    detect_outlier_key_blocks, load_h3_block_norm_weights_from_store,
};
use crate::story as h3_story;
use crate::video_io::{
    load_safetensors_5d_latents_f32, readback_tensor_bf16_bytes,
    recover_streaming_mp4_writer_on_oom, resolve_work_dir_on_request, verify_mp4_mux_summary,
};
use crate::video_vae::decoder::{
    H3DecoderMode, H3ViTDecoderConfig, Rgb8FrameChunk, decode_h3_video_temporal_plan,
    decode_h3_vit_video_follower_slice, decode_h3_vit_video_slice_streaming_rgb8,
    denormalize_h3_video_latents_f32, estimate_h3_video_decode_working_set_bytes,
    select_h3_video_decode_tiling,
};
use crate::video_vae::distributed::{
    H3TemporalWindowPlan, H3TemporalWindowSlice, H3VaeControl, H3VaeDecodePacket,
    gather_and_emit_h3_video_follower_slices, send_h3_video_follower_slice,
};
use crate::video_vae::encoder::{
    H3_VAE_ENCODE_PROGRESS_STAGE, H3VaeEncoderConfig, encode_h3_vae_condition_f32_with_stage,
};
use crate::video_vae::tiling::{
    CONDITION_POSTERIOR_SEED, H3SpatialDecodePlan, LatentStats, normalize_rgb8_frames_to_ncthw,
};
use crate::{
    H3_AUDIO_CHANNELS, H3_AUDIO_SAMPLING_RATE, H3_AUDIO_TAG, H3_CANVAS_MULTIPLE, H3_DEFAULT_HEIGHT,
    H3_DEFAULT_WIDTH, H3_FPS, H3_MAX_DURATION_S, H3_MAX_FRAMES, H3_MIN_FRAMES, H3_TEXT_TAG,
    H3_VAE_SPATIAL_COMPRESSION, H3_VIDEO_TAG, H3DualSchedule, KeyframeAnchor, MinimaxH3Config,
    MinimaxH3Modulation, MinimaxH3Variant, align_num_frames, audio_latent_num_frames,
    h3_token_tags_from_token_kinds, patchify_video_latents, unpatchify_video_latents,
    video_latent_num_frames,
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
    pub regenerate_lora: Option<Arc<Checkpoint>>,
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

    let regenerate_lora = weights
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
        regenerate_lora,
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
    let comp = primary_ck
        .component(trunk_name)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let mut cfg = MinimaxH3Config::from_component(comp)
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
        mount_h3_vae_on_store(store, VAE_ENCODER_SLOT, Arc::clone(vae_ck), vae_comp_name)
            .map_err(|e| ModelError::Weights(format!("mount H3VaeEncoder: {e}")))?;
    let video_dec_dtype =
        mount_h3_vae_on_store(store, VAE_DECODER_SLOT, Arc::clone(vae_ck), vae_comp_name)
            .map_err(|e| ModelError::Weights(format!("mount H3ViTDecoder: {e}")))?;
    let has_decoder_proj_in = store.contains(VAE_DECODER_SLOT, "decoder.proj_in.weight");
    let video_dec_cfg = vae_ck
        .component(vae_comp_name)
        .ok()
        .and_then(|c| H3ViTDecoderConfig::from_component(c, H3DecoderMode::Video3d).ok())
        .unwrap_or_else(H3ViTDecoderConfig::video_3d);

    let audio_cfg = H3AudioVaeConfig::canonical();
    let has_audio_vae = if let Some(ck) = audio_vae_ck {
        mount_h3_audio_vae_checkpoint(&audio_cfg, ck, store, H3_AUDIO_VAE_SLOT)
            .map_err(|e| ModelError::Weights(format!("mount H3AudioVae: {e}")))?;
        true
    } else {
        false
    };

    let mut latent_resizer = None;
    if let Some(ref up_ck) = checkpoints.latent_upscaler {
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
                .regenerate_lora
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
            let mut prebuilt_overlay = if let Some(ref reg_ck) = checkpoints.regenerate_lora {
                let fallback_plan = Regenerate2kPlan::build(
                    2,
                    (H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH),
                    up_req.resolution,
                    up_req.strength,
                    up_req.preset,
                )
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                Some(load_regenerate_2k_overlay_from_checkpoint(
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
                    prebuilt_overlay = Some(LoadedRegenerate2kOverlay {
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
                audio_idx += 1;
                formatted.push_str(&format!("<Audio {audio_idx}>: "));
                media_items.push(req.stage_media(HostMedia::AudioPlaceholder {
                    sample_rate: H3_AUDIO_SAMPLING_RATE,
                    channels: 2,
                })?);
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
struct H3BroadcastMeta {
    plan_hdr: Ref2VaPackedPlan,
    clip_rows: ClipRows,
    schedule: H3DualSchedule,
    #[serde(default)]
    start_step: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    post_meta: Option<H3PostDenoiseMeta>,
}

fn split_plan_arrays(
    plan: &Ref2VaPackedPlan,
) -> (Ref2VaPackedPlan, Vec<f32>, Vec<f32>, Vec<f64>) {
    let mut plan_hdr = plan.clone();
    let v_lat = std::mem::take(&mut plan_hdr.video_latents);
    let a_lat = std::mem::take(&mut plan_hdr.audio_latents);
    let pos_ids = std::mem::take(&mut plan_hdr.position_ids);
    let mut pos_flat = Vec::with_capacity(pos_ids.len() * 3);
    for p in &pos_ids {
        pos_flat.extend_from_slice(p);
    }
    (plan_hdr, v_lat, a_lat, pos_flat)
}

fn push_plan_arrays(
    w: &mut BinaryPacketWriter,
    v_lat: &[f32],
    a_lat: &[f32],
    pos_flat: &[f64],
    hidden_states_bf16: &[u8],
) {
    w.push_f32_slice(v_lat);
    w.push_f32_slice(a_lat);
    w.push_f64_slice(pos_flat);
    w.push_bytes(hidden_states_bf16);
}

fn read_plan_arrays(
    plan_hdr: &mut Ref2VaPackedPlan,
    r: &mut BinaryPacketReader<'_>,
) -> ModelResult<Vec<u8>> {
    plan_hdr.video_latents = r.next_f32_vec()?;
    plan_hdr.audio_latents = r.next_f32_vec()?;
    let pos_flat = r.next_f64_vec()?;
    if !pos_flat.len().is_multiple_of(3) {
        return Err(ModelError::Execution(
            "H3 broadcast position_ids length not multiple of 3".into(),
        ));
    }
    plan_hdr.position_ids = pos_flat
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    Ok(r.next_bytes()?.to_vec())
}

fn pack_h3_broadcast_packet_with_step(
    plan: &Ref2VaPackedPlan,
    clip_rows: &ClipRows,
    schedule: &H3DualSchedule,
    hidden_states_bf16: &[u8],
    start_step: usize,
    post_meta: Option<H3PostDenoiseMeta>,
) -> ModelResult<Vec<u8>> {
    let (plan_hdr, v_lat, a_lat, pos_flat) = split_plan_arrays(plan);
    let mut w = BinaryPacketWriter::new(&H3BroadcastMeta {
        plan_hdr,
        clip_rows: clip_rows.clone(),
        schedule: schedule.clone(),
        start_step,
        post_meta,
    })?;
    push_plan_arrays(&mut w, &v_lat, &a_lat, &pos_flat, hidden_states_bf16);
    Ok(w.finish())
}

fn unpack_h3_broadcast_packet_with_step(
    raw: &[u8],
) -> ModelResult<(
    Ref2VaPackedPlan,
    ClipRows,
    H3DualSchedule,
    Vec<u8>,
    usize,
    Option<H3PostDenoiseMeta>,
)> {
    let (mut meta, mut r) = BinaryPacketReader::open::<H3BroadcastMeta>(raw)?;
    let hidden_states_bf16 = read_plan_arrays(&mut meta.plan_hdr, &mut r)?;
    r.finish()?;
    Ok((
        meta.plan_hdr,
        meta.clip_rows,
        meta.schedule,
        hidden_states_bf16,
        meta.start_step,
        meta.post_meta,
    ))
}

#[derive(Serialize, Deserialize)]
enum H3UpscaleBroadcastMeta {
    Done,
    VaeProbe,
    DenoisePass {
        plan_hdr: Ref2VaPackedPlan,
        schedule: H3DualSchedule,
        outer_step: Option<(usize, usize)>,
    },
}

enum H3UpscaleBroadcastPacket {
    Done,
    VaeProbe,
    DenoisePass {
        plan: Ref2VaPackedPlan,
        schedule: H3DualSchedule,
        hidden_states_bf16: Vec<u8>,
        outer_step: Option<(usize, usize)>,
    },
}

fn pack_h3_upscale_done_packet() -> ModelResult<Vec<u8>> {
    Ok(BinaryPacketWriter::new(&H3UpscaleBroadcastMeta::Done)?.finish())
}

fn pack_h3_upscale_vae_probe_packet() -> ModelResult<Vec<u8>> {
    Ok(BinaryPacketWriter::new(&H3UpscaleBroadcastMeta::VaeProbe)?.finish())
}

fn pack_h3_upscale_denoise_packet(
    plan: &Ref2VaPackedPlan,
    schedule: &H3DualSchedule,
    hidden_states_bf16: &[u8],
    outer_step: Option<(usize, usize)>,
) -> ModelResult<Vec<u8>> {
    let (plan_hdr, v_lat, a_lat, pos_flat) = split_plan_arrays(plan);
    let mut w = BinaryPacketWriter::new(&H3UpscaleBroadcastMeta::DenoisePass {
        plan_hdr,
        schedule: schedule.clone(),
        outer_step,
    })?;
    push_plan_arrays(&mut w, &v_lat, &a_lat, &pos_flat, hidden_states_bf16);
    Ok(w.finish())
}

fn unpack_h3_upscale_broadcast_packet(raw: &[u8]) -> ModelResult<H3UpscaleBroadcastPacket> {
    let (meta, mut r) = BinaryPacketReader::open::<H3UpscaleBroadcastMeta>(raw)?;
    match meta {
        H3UpscaleBroadcastMeta::Done => {
            r.finish()?;
            Ok(H3UpscaleBroadcastPacket::Done)
        }
        H3UpscaleBroadcastMeta::VaeProbe => {
            r.finish()?;
            Ok(H3UpscaleBroadcastPacket::VaeProbe)
        }
        H3UpscaleBroadcastMeta::DenoisePass {
            mut plan_hdr,
            schedule,
            outer_step,
        } => {
            let hidden_states_bf16 = read_plan_arrays(&mut plan_hdr, &mut r)?;
            r.finish()?;
            Ok(H3UpscaleBroadcastPacket::DenoisePass {
                plan: plan_hdr,
                schedule,
                hidden_states_bf16,
                outer_step,
            })
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum H3VaeBroadcastMode {
    Standard,
    Upscale,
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
        VideoFor::Reference if src_w <= 64 && src_h <= 64 => {
            let (cw, ch) = within_ratio(src_w, src_h);
            Ok((snap_to_32(cw), snap_to_32(ch)))
        }
        VideoFor::Reference => {
            let (mh, mw) = clip_size(src_w, src_h, false)
                .map_err(|e| Error::Config(format!("invalid reference video geometry: {e}")))?;
            Ok((mw, mh))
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

fn decode_audio_source(src: &MediaSource) -> Result<(Vec<f32>, Vec<f32>)> {
    match src {
        MediaSource::InlineAudio { left, right, .. } => Ok((left.clone(), right.clone())),
        MediaSource::Ref { field, value } => Err(Error::Config(format!(
            "input_not_staged: field `{field}` reference `{value}` was not staged"
        ))),
        MediaSource::Staged(path) => decode_audio_file_stereo_f32(path, H3_AUDIO_SAMPLING_RATE)
            .map_err(|e| Error::Config(e.to_string())),
        _ => Err(Error::Config(
            "audio reference must be an audio file path or inline stereo PCM".into(),
        )),
    }
}

fn decode_all_reference_media(
    references: &[H3ReferenceInput],
    plate: Option<&DecodedRefMedia>,
    default_short_edge: u32,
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
                let (left, right) = decode_audio_source(&r.source)?;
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

/// Trim trailing Conv1d / AAC-padding latent ticks evenly across BOTH stereo channels.
pub fn trim_stereo_audio_latent_ticks(
    rows: Vec<f32>,
    a_channels: usize,
    target_ticks: usize,
) -> Vec<f32> {
    let stereo_channels = H3_AUDIO_CHANNELS as usize;
    if a_channels == 0 || stereo_channels == 0 {
        return rows;
    }
    let stereo_stride = stereo_channels * a_channels;
    if !rows.len().is_multiple_of(stereo_stride) {
        return rows;
    }
    let src_ticks = rows.len() / stereo_stride;
    if src_ticks <= target_ticks {
        return rows;
    }
    let mut trimmed = Vec::with_capacity(stereo_channels * target_ticks * a_channels);
    for ch in 0..stereo_channels {
        let start = ch * src_ticks * a_channels;
        trimmed.extend_from_slice(&rows[start..start + target_ticks * a_channels]);
    }
    trimmed
}

async fn encode_audio_condition_on_request(
    req: &mut Request<'_>,
    cfg: &H3AudioVaeConfig,
    left: &[f32],
    right: &[f32],
) -> AuthorResult<Vec<f32>> {
    let n_samples = left.len().min(right.len());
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

/// VRAM headroom (`2 GiB`) above Video VAE working-set estimate required to skip
/// `MemoryPhase::ReleaseEphemera` ahead of decode (`cr-469`), preserving warm DiT activation arenas
/// and captured CUDA graphlets on datacenter GPUs (`80 GiB` H100) while keeping 24–32 GiB / 6 GiB
/// VRAM-cap behavior unchanged.
const H3_VAE_RETAIN_HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Free VRAM threshold (`1 GiB`) below which Video VAE releases ephemera before multi-GPU P2P
/// gather (sufficient for the `<= 64 MiB` gather staging buffer without triggering an 8-process
/// `varena` unmap + `cuDeviceGraphMemTrim` storm when ample VRAM is already free).
const H3_VAE_GATHER_HEADROOM_BYTES: u64 = 1024 * 1024 * 1024;

#[inline]
fn should_release_ephemera_for_vram(
    free_vram: u64,
    required_bytes: u64,
    headroom_bytes: u64,
) -> bool {
    // On CUDA (`meta.is_cuda`), `free_vram == 0` means VRAM is exhausted or at the configured
    // `--gpu-memory-limit` cap and MUST release ephemera rather than skipping it.
    free_vram < required_bytes.saturating_add(headroom_bytes)
}

async fn run_h3_video_vae_follower_after_probe(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
) -> AuthorResult<()> {
    let rank_cfg = req.distributed().rank();
    let world_size = rank_cfg.world_size;
    let local_ready = u8::from(
        meta.video_dec_cfg.mode == H3DecoderMode::Video3d && meta.has_decoder_proj_in,
    );
    let _ = req
        .distributed()
        .gather_bytes_ragged(&[local_ready], &vec![1usize; world_size])?;

    let raw = req.distributed().broadcast_bytes(None)?;
    let Some(pkt) = H3VaeDecodePacket::unpack(&raw)
        .map_err(|e| invalid_op("unpack_h3_vae_decode_packet", e))?
    else {
        return Ok(());
    };
    let dec_cfg = &meta.video_dec_cfg;
    let temporal_plan = decode_h3_video_temporal_plan(dec_cfg, pkt.shape[2])
        .map_err(|e| e.into_author_error("h3_vae_follower_temporal_plan"))?;
    let win_plan = H3TemporalWindowPlan::build(temporal_plan.windows.len(), world_size);
    let my_slice = win_plan.slice_for_rank(rank_cfg.rank);
    if my_slice.is_empty() {
        return Ok(());
    }

    req.stage("decoding");
    let z_denorm = HostTensor::from_raw(
        TensorDesc::contiguous(pkt.shape.to_vec(), pkt.act_dtype),
        pkt.z_denorm_bytes,
    )?
    .to_f32()?;
    let pix_h = pkt.shape[3].saturating_mul(dec_cfg.patch_size_s.max(1));
    let pix_w = pkt.shape[4].saturating_mul(dec_cfg.patch_size_s.max(1));
    let mut free_vram = req.memory_phase(MemoryPhase::Inspect).free_vram_bytes;
    // Size against unthrottled full-batch VRAM (`u64::MAX`) when deciding whether to keep DiT
    // ephemera so 24–32 GiB GPUs never self-throttle to a degraded half-batch instead of releasing
    // DiT's arena to get full tile batching (`cr-469`).
    let full_batch_needed_bytes = estimate_h3_video_decode_working_set_bytes(
        dec_cfg,
        pix_h,
        pix_w,
        pkt.spatial_plan,
        u64::MAX,
    );
    if meta.is_cuda
        && should_release_ephemera_for_vram(
            free_vram,
            full_batch_needed_bytes,
            H3_VAE_RETAIN_HEADROOM_BYTES,
        )
    {
        free_vram = req
            .memory_phase(MemoryPhase::ReleaseEphemera)
            .free_vram_bytes;
    }
    let min_tiled_bytes =
        estimate_h3_video_decode_working_set_bytes(dec_cfg, pix_h, pix_w, pkt.spatial_plan, 0);
    if meta.is_cuda && free_vram < min_tiled_bytes {
        free_vram = req
            .memory_phase(MemoryPhase::PreDecode {
                min_free_bytes: min_tiled_bytes,
                aggressive: true,
            })
            .free_vram_bytes;
    }

    let mut retried = false;
    let payload = loop {
        match decode_h3_vit_video_follower_slice(
            req,
            VAE_DECODER_SLOT,
            dec_cfg,
            &z_denorm,
            pkt.shape,
            &temporal_plan,
            my_slice,
            pkt.act_dtype,
            pkt.spatial_plan,
            free_vram,
        )
        .await
        .map_err(|e| e.into_author_error("h3_vit_video_follower_decode"))
        {
            Ok(p) => break p,
            Err(AuthorError::Cancelled) => return Err(AuthorError::Cancelled),
            Err(ref err) if !retried && err.is_oom() && req.check_cancelled().is_ok() => {
                retried = true;
                tracing::warn!(
                    rank = rank_cfg.rank,
                    error = %err,
                    "H3ViTDecoder follower hit VRAM OOM; relieving VRAM aggressively and retrying local slice"
                );
                free_vram = req
                    .memory_phase(MemoryPhase::PreDecode {
                        min_free_bytes: min_tiled_bytes,
                        aggressive: true,
                    })
                    .free_vram_bytes;
            }
            Err(other) => return Err(other),
        }
    };
    drop(z_denorm);

    if meta.is_cuda
        && should_release_ephemera_for_vram(
            req.memory_phase(MemoryPhase::Inspect).free_vram_bytes,
            0,
            H3_VAE_GATHER_HEADROOM_BYTES,
        )
    {
        let _ = req.memory_phase(MemoryPhase::ReleaseEphemera);
    }
    send_h3_video_follower_slice(
        req,
        &temporal_plan,
        &win_plan,
        pix_h,
        pix_w,
        dec_cfg.out_channels,
        &payload,
    )
}

async fn run_h3_video_vae_follower_on_request(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
) -> AuthorResult<()> {
    let raw = req.distributed().broadcast_bytes(None)?;
    match H3VaeControl::unpack(&raw)
        .map_err(|e| invalid_op("unpack_h3_vae_control_packet", e))?
    {
        H3VaeControl::Skip => Ok(()),
        H3VaeControl::Probe => run_h3_video_vae_follower_after_probe(req, meta).await,
    }
}

/// Stream-decode normalized video latents on ONE unified [`Request<'_>`] with canonical
/// `256×256` tiling, preserving pinned DiT weights whenever VRAM headroom permits (e.g. 32 GB
/// RTX 5090), automatically relieving VRAM + restarting `Mp4StreamWriter` on typed VRAM OOM,
/// and parallelizing independent temporal windows across Ulysses ranks when `world_size > 1`.
#[allow(clippy::too_many_arguments)]
async fn decode_h3_video_with_canonical_tiling_and_oom_retry_on_request<S>(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
    z_host_f32: &[f32],
    latent_shape: [usize; 5],
    broadcast_mode: H3VaeBroadcastMode,
    mp4_cfg: &Mp4StreamWriterConfig,
    mp4_writer_slot: &mut Option<Mp4StreamWriter>,
    state: &mut S,
    mut on_reset: impl FnMut(&mut S),
    mut on_frames: impl FnMut(&mut S, &mut Mp4StreamWriter, Rgb8FrameChunk) -> crate::Result<()>,
) -> AuthorResult<usize> {
    let dec_cfg = &meta.video_dec_cfg;
    let pix_h = latent_shape[3].saturating_mul(dec_cfg.patch_size_s.max(1));
    let pix_w = latent_shape[4].saturating_mul(dec_cfg.patch_size_s.max(1));

    // Release DiT's ephemeral activation arena ahead of video decode ONLY when free VRAM is tight
    // relative to the unthrottled full-batch VAE working set (`24–32 GiB` consumer GPUs / `6 GiB`
    // cap). On `80 GiB` datacenter GPUs with `> full_batch_needed + 2 GiB` already free, skipping
    // `ReleaseEphemera` keeps DiT arenas and all 51+51 captured CUDA graphlets warm (`cr-469`).
    let mut free_vram = req.memory_phase(MemoryPhase::Inspect).free_vram_bytes;
    let full_batch_plan = select_h3_video_decode_tiling(dec_cfg, pix_h, pix_w, u64::MAX);
    let full_batch_needed_bytes = estimate_h3_video_decode_working_set_bytes(
        dec_cfg,
        pix_h,
        pix_w,
        full_batch_plan,
        u64::MAX,
    );
    if meta.is_cuda
        && should_release_ephemera_for_vram(
            free_vram,
            full_batch_needed_bytes,
            H3_VAE_RETAIN_HEADROOM_BYTES,
        )
    {
        free_vram = req
            .memory_phase(MemoryPhase::ReleaseEphemera)
            .free_vram_bytes;
    }
    let plan = select_h3_video_decode_tiling(dec_cfg, pix_h, pix_w, free_vram);
    let needed_bytes =
        estimate_h3_video_decode_working_set_bytes(dec_cfg, pix_h, pix_w, plan, free_vram);
    let min_tiled_bytes =
        estimate_h3_video_decode_working_set_bytes(dec_cfg, pix_h, pix_w, plan, 0);

    if meta.is_cuda && free_vram < min_tiled_bytes {
        free_vram = req
            .memory_phase(MemoryPhase::PreDecode {
                min_free_bytes: min_tiled_bytes,
                aggressive: true,
            })
            .free_vram_bytes;
    }

    tracing::info!(
        pix_h,
        pix_w,
        free_mib = free_vram >> 20,
        needed_mib = needed_bytes >> 20,
        min_tiled_mib = min_tiled_bytes >> 20,
        plan = ?plan,
        "H3ViTDecoder selected spatial video decode plan"
    );

    let temporal_plan = decode_h3_video_temporal_plan(dec_cfg, latent_shape[2])
        .map_err(|e| e.into_author_error("h3_vit_video_temporal_plan"))?;
    let z_denorm = denormalize_h3_video_latents_f32(dec_cfg, z_host_f32)
        .map_err(|e| e.into_author_error("h3_vit_video_denorm"))?;

    let rank_cfg = req.distributed().rank();
    let distributed_win_plan = if rank_cfg.is_distributed() && rank_cfg.rank == 0 {
        let can_parallel = dec_cfg.mode == H3DecoderMode::Video3d
            && latent_shape[0] == 1
            && temporal_plan.windows.len() >= 2
            && meta.has_decoder_proj_in;
        if !can_parallel {
            let skip_pkt = match broadcast_mode {
                H3VaeBroadcastMode::Standard => H3VaeControl::Skip.pack(),
                H3VaeBroadcastMode::Upscale => pack_h3_upscale_done_packet(),
            }
            .map_err(|e| invalid_op("pack_h3_vae_skip_packet", e))?;
            let _ = req.distributed().broadcast_bytes(Some(&skip_pkt))?;
            None
        } else {
            let probe_pkt = match broadcast_mode {
                H3VaeBroadcastMode::Standard => H3VaeControl::Probe.pack(),
                H3VaeBroadcastMode::Upscale => pack_h3_upscale_vae_probe_packet(),
            }
            .map_err(|e| invalid_op("pack_h3_vae_probe_packet", e))?;
            let _ = req.distributed().broadcast_bytes(Some(&probe_pkt))?;
            let gathered = req
                .distributed()
                .gather_bytes_ragged(&[1u8], &vec![1usize; rank_cfg.world_size])?;
            let all_ready = gathered.as_deref().is_some_and(|flags| {
                flags.len() == rank_cfg.world_size && flags.iter().all(|&b| b == 1)
            });
            if !all_ready {
                tracing::warn!(
                    world_size = rank_cfg.world_size,
                    "multi-GPU temporal Video VAE fallback to single-GPU rank 0: follower missing vae_decoder slot"
                );
                let skip_dec = H3VaeDecodePacket::pack_skip()
                    .map_err(|e| invalid_op("pack_h3_vae_skip_decode_packet", e))?;
                let _ = req.distributed().broadcast_bytes(Some(&skip_dec))?;
                None
            } else {
                let z_wire = HostTensor::from_f32_as(
                    &z_denorm,
                    latent_shape.to_vec(),
                    meta.video_dec_dtype,
                )?;
                let dec_pkt = H3VaeDecodePacket::pack(
                    latent_shape,
                    meta.video_dec_dtype,
                    plan,
                    z_wire.bytes(),
                )
                .map_err(|e| invalid_op("pack_h3_vae_decode_packet", e))?;
                let _ = req.distributed().broadcast_bytes(Some(&dec_pkt))?;
                let win_plan =
                    H3TemporalWindowPlan::build(temporal_plan.windows.len(), rank_cfg.world_size);
                tracing::info!(
                    world_size = win_plan.world_size,
                    active_ranks = win_plan.active_ranks(),
                    windows = temporal_plan.windows.len(),
                    rank0_windows = win_plan.slice_for_rank(0).len(),
                    pix_h,
                    pix_w,
                    "H3ViTDecoder dispatching parallel multi-GPU temporal Video VAE decode"
                );
                Some(win_plan)
            }
        }
    } else {
        None
    };

    let local_slice = distributed_win_plan.as_ref().map_or_else(
        || H3TemporalWindowSlice::all(temporal_plan.windows.len()),
        |wp| wp.slice_for_rank(0),
    );
    let mut retried = false;
    let (rank0_emitted, rank0_tail_overlap) = loop {
        match decode_h3_vit_video_slice_streaming_rgb8(
            req,
            VAE_DECODER_SLOT,
            dec_cfg,
            &z_denorm,
            latent_shape,
            &temporal_plan,
            local_slice,
            meta.video_dec_dtype,
            plan,
            free_vram,
            |chunk| {
                let w = mp4_writer_slot
                    .as_mut()
                    .expect("mp4_writer initialized before streaming decode");
                on_frames(state, w, chunk)
            },
        )
        .await
        .map_err(|e| e.into_author_error("h3_vit_video_decode"))
        {
            Ok(res) => break res,
            Err(AuthorError::Cancelled) => return Err(AuthorError::Cancelled),
            Err(ref err) if !retried && err.is_oom() && req.check_cancelled().is_ok() => {
                retried = true;
                tracing::warn!(
                    error = %err,
                    plan = ?plan,
                    distributed = distributed_win_plan.is_some(),
                    "H3ViTDecoder hit VRAM OOM; relieving VRAM aggressively and retrying canonical tiled decode"
                );
                on_reset(state);
                free_vram = recover_streaming_mp4_writer_on_oom(
                    req,
                    min_tiled_bytes,
                    mp4_cfg,
                    mp4_writer_slot,
                )?;
            }
            Err(other) => return Err(other),
        }
    };
    drop(z_denorm);

    if let Some(win_plan) = distributed_win_plan {
        if meta.is_cuda
            && should_release_ephemera_for_vram(
                req.memory_phase(MemoryPhase::Inspect).free_vram_bytes,
                0,
                H3_VAE_GATHER_HEADROOM_BYTES,
            )
        {
            let _ = req.memory_phase(MemoryPhase::ReleaseEphemera);
        }
        return gather_and_emit_h3_video_follower_slices(
            req,
            &temporal_plan,
            &win_plan,
            pix_h,
            pix_w,
            dec_cfg.out_channels,
            rank0_emitted,
            rank0_tail_overlap,
            |chunk| {
                let w = mp4_writer_slot
                    .as_mut()
                    .expect("mp4_writer initialized before follower gather emit");
                on_frames(state, w, chunk)
            },
        );
    }
    Ok(rank0_emitted)
}

fn extract_h3_audio_window_at_frame(
    audio: &Option<(Vec<f32>, Vec<f32>)>,
    frame: usize,
    backward_one_sec: bool,
) -> Option<(Vec<f32>, Vec<f32>)> {
    audio.as_ref().map(|(l, r)| {
        let sample = ((frame as f64 / f64::from(H3_FPS)) * f64::from(H3_AUDIO_SAMPLING_RATE))
            .round() as isize;
        let start = if backward_one_sec {
            sample - H3_AUDIO_SAMPLING_RATE as isize
        } else {
            sample
        };
        extract_stereo_audio_window(l, r, start, H3_AUDIO_SAMPLING_RATE as usize)
    })
}

fn mux_rgb8_mp4_bytes(
    cfg: Mp4StreamWriterConfig,
    frames_rgb: &[u8],
    frame_count: usize,
    audio: Option<&(Vec<f32>, Vec<f32>)>,
    verify: bool,
) -> AuthorResult<Vec<u8>> {
    let out_path = cfg.output_path.clone();
    let mut writer =
        Mp4StreamWriter::start(cfg).map_err(|e| invalid_op("Mp4StreamWriter::start", e))?;
    writer
        .push_rgb8_chunk(frames_rgb, frame_count)
        .map_err(|e| invalid_op("Mp4StreamWriter::push_rgb8_chunk", e))?;
    if let Some((l, r)) = audio {
        writer
            .push_audio_stereo_f32(l, r)
            .map_err(|e| invalid_op("Mp4StreamWriter::push_audio_stereo_f32", e))?;
    }
    let summary = writer
        .finish()
        .map_err(|e| invalid_op("Mp4StreamWriter::finish", e))?;
    if verify {
        verify_mp4_mux_summary(&summary, frame_count, audio.is_some(), "check_mux")?;
    }
    fs::read(&out_path).map_err(|e| invalid_op("read_mp4", e))
}

// ============================================================================
// Standard MiniMax-H3 Live Execution (generate / edit / retake / segment / orbit)
// ============================================================================

/// Completed MiniMax-H3 video output returned by internal executors before emitting onto `RunCtx`.
#[derive(Default)]
pub struct MinimaxH3ExecOutput {
    pub mp4_bytes: Vec<u8>,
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
    pub steps: usize,
    pub seed: u64,
    pub adapter_names: Vec<String>,
    pub peak_vram_bytes: u64,
    pub warnings: Vec<String>,
    pub upscale_resolution: Option<RegenerateResolution>,
    pub upscale_strength: Option<f64>,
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

/// Execute a standard MiniMax-H3 request on ONE unified [`Request<'_>`] (ZERO `ModelSession`,
/// ZERO `dit_host`/`aux_host` split!).
struct RetakeExecutionPlan {
    plan: RetakePlan,
    /// The frames of the take around the redo, the first of them its frame `source_from`.
    source: DecodedRefMedia,
    source_from: usize,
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
}

struct H3EncodedConditions {
    effective_num_frames: u32,
    plate_num_frames: Option<usize>,
    carried_context: Option<AVContext>,
    suffix_context: Option<AVContext>,
    ref_entries: Vec<RefLayoutEntry>,
    owned_vis_conds: Vec<([usize; 5], Vec<f32>)>,
    owned_aud_conds: Vec<Vec<f32>>,
    owned_guide: Option<H3EncodedGuide>,
    owned_anchors: Vec<([usize; 5], Vec<f32>, KeyframeAnchor)>,
}

/// Complete denoise-ready pipeline state connecting Stages 1–4 (or the `cr-497` resume fast-path)
/// to Stage 5 (`run_h3_denoise_or_pause`).
struct H3PreparedDenoiseState<'r> {
    plan: Ref2VaPackedPlan,
    clip_rows: ClipRows,
    schedule: H3DualSchedule,
    start_step: usize,
    encoded_hidden: Option<Tensor<'r>>,
    cached_hs_bf16: Option<Vec<u8>>,
    post_meta: H3PostDenoiseMeta,
}

enum H3InputPreparation<'r> {
    Resumed(H3PreparedDenoiseState<'r>),
    Fresh(H3FreshDecodedInputs),
}

struct H3DenoiseStageResult {
    denoise_out: H3DenoiseOutput,
    steps: usize,
    post_meta: H3PostDenoiseMeta,
}

struct H3DecodedMuxResult {
    mp4_bytes: Vec<u8>,
    video: Mp4Probe,
    num_frames: u32,
    seams: Vec<u32>,
    video_ncthw_f32: Vec<f32>,
    f_lat: usize,
    h_lat: usize,
    w_lat: usize,
}

/// Stage 0: Multi-GPU Ulysses follower path — receive broadcast plan and participate cleanly in
/// lockstep SP denoising, pause checkpointing, and distributed temporal Video VAE decode.
async fn run_h3_ulysses_follower(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
    adapters: &H3RequestAdapterBundle,
    attn_policy: &AttentionPolicy,
) -> AuthorResult<MinimaxH3ExecOutput> {
    let raw = req.distributed().broadcast_bytes(None)?;
    let (mut plan, mut clip_rows, schedule, hidden_states_bf16, start_step, _) =
        unpack_h3_broadcast_packet_with_step(&raw)
            .map_err(|e| invalid_op("unpack_h3_broadcast_packet", e))?;
    let adaln_source = resolve_adaln_source_on_request(
        req,
        meta,
        adapters.adaln_tables.clone(),
        &plan,
        &schedule,
    )
    .await?;
    let clips_opt = clip_rows.releases().then_some(&mut clip_rows);
    match denoise_h3_ref2va_resumable_on_request(
        req,
        &meta.model_cfg,
        &mut plan,
        clips_opt,
        &schedule,
        H3TextCondInput::HostBf16(&hidden_states_bf16),
        adapters.pdd8_heads.as_deref(),
        &adaln_source,
        attn_policy,
        &meta.outlier_key_blocks,
        meta.block_norm_weights.as_deref(),
        false,
        start_step,
        true,
    )
    .await?
    {
        H3DenoiseOutcome::FollowerPaused {
            next_step,
            total_steps,
        } => {
            req.finish_paused(&[], next_step, total_steps)?;
            return Ok(MinimaxH3ExecOutput::follower_completed(0));
        }
        H3DenoiseOutcome::FollowerCompleted => {}
        H3DenoiseOutcome::Completed(_) | H3DenoiseOutcome::Paused { .. } => {
            return Err(AuthorError::InvalidOp {
                op: "denoise_h3_ref2va_follower".into(),
                detail: "follower rank returned rank-0 denoise outcome".into(),
            });
        }
    }
    req.check_cancelled()?;
    run_h3_video_vae_follower_on_request(req, meta).await?;
    req.check_cancelled()?;
    Ok(MinimaxH3ExecOutput::follower_completed(0))
}

/// Stage 1: Either restore a `cr-497` step-boundary resume checkpoint (skipping Stages 2–4 and
/// broadcasting verbatim to Ulysses followers) or decode public references, anchors, and retake plan.
fn prepare_or_resume_h3_inputs<'r>(
    req: &mut Request<'r>,
    eff_req: &MinimaxH3Request,
    profile: InferenceProfile,
    is_distributed: bool,
) -> AuthorResult<H3InputPreparation<'r>> {
    if let Some(resume_bytes) = req.resume_checkpoint().map(|b| b.to_vec()) {
        let (plan, clip_rows, schedule, hidden_states_bf16, start_step, post_meta_opt) =
            unpack_h3_broadcast_packet_with_step(&resume_bytes).map_err(|e| {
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
        if is_distributed {
            let _ = req.distributed().broadcast_bytes(Some(&resume_bytes))?;
        }
        return Ok(H3InputPreparation::Resumed(H3PreparedDenoiseState {
            plan,
            clip_rows,
            schedule,
            start_step,
            encoded_hidden: None,
            cached_hs_bf16: Some(hidden_states_bf16),
            post_meta,
        }));
    }

    let default_ref_short_edge = match profile {
        InferenceProfile::Quality | InferenceProfile::Exact => H3_REFERENCE_IMAGE_SHORT_EDGE,
        _ => H3_DEFAULT_REF_IMAGE_SHORT_EDGE,
    };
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
                true,
                0.0,
                frame_cap as usize,
            )
        })
        .transpose()?;
    let decoded_refs = decode_all_reference_media(
        &eff_req.references,
        decoded_guide.as_ref(),
        default_ref_short_edge,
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
        let start_f = (retake.start_s * f64::from(H3_FPS)).round() as u32;
        let end_f = (retake.end_s * f64::from(H3_FPS)).round() as u32;
        if let Some(ref src_vid) = retake.source_video {
            let total_f = src_vid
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
            let prefix_frames = eff_req
                .continuation
                .as_ref()
                .map_or(RETAKE_PREFIX_FRAMES, |c| c.carry_frames);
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
            let source_from = (plan.start as usize).saturating_sub(CONTEXT_FRAMES[2] as usize);
            let source_to = (plan.end + suffix_frames) as usize;
            let source = decode_video_source(
                src_vid,
                VideoFor::Take(eff_req.width, eff_req.height),
                true,
                source_from as f64 / f64::from(H3_FPS),
                source_to - source_from,
            )?;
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
                prefix_frames,
                replacement_frames,
                sample_frames,
            })
        } else {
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
/// uncached Video VAE / Audio VAE conditioning encodes on the unified request.
async fn prepare_and_encode_h3_conditions(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
    eff_req: &MinimaxH3Request,
    fresh: H3FreshDecodedInputs,
) -> AuthorResult<(H3EncodedConditions, Option<RetakeExecutionPlan>)> {
    struct PreparedRefItem {
        kind: RefKind,
        visual: Option<PreparedVisualCondition>,
    }
    struct PreparedContextVideo {
        visual: PreparedVisualCondition,
        audio_pcm: Option<(Vec<f32>, Vec<f32>)>,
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
            let raw = encode_audio_condition_on_request(req, &meta.audio_cfg, l, r).await?;
            let a_data = trim_stereo_audio_latent_ticks(raw, a_channels, AUDIO_TICKS);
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
                    true,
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
            g.audio_stereo.is_some(),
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
            let ctx_v3 = AVContext::decode_safetensors(&bytes)
                .map_err(|e| Error::Config(format!("invalid AVContext v3: {e}")))?;
            (Some(ctx_v3), None)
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
                    audio_pcm: extract_h3_audio_window_at_frame(
                        &rexec.source.audio_stereo,
                        p_end,
                        true,
                    ),
                    provenance: "retake_prefix",
                }),
            )
        } else if let Some((pick, take_video)) = eff_req
            .pickup
            .as_ref()
            .and_then(|p| p.take_video.as_ref().map(|v| (p, v)))
        {
            // Ending exactly at the pickup, wherever that falls between two of H3's frames.
            let before = ((pick.start_s * f64::from(H3_FPS) + 1e-3) as usize).clamp(1, CONTEXT_FRAMES[2] as usize);
            let decoded = decode_video_source(
                take_video,
                VideoFor::Take(eff_req.width, eff_req.height),
                true,
                (pick.start_s - before as f64 / f64::from(H3_FPS)).max(0.0),
                before,
            )?;
            let end = decoded.num_frames;
            if end == 0 {
                return Err(invalid_op("pickup", "the take has no frames before the pickup"));
            }
            let fb = (decoded.width as usize) * (decoded.height as usize) * 3;
            let valid_carry = CONTEXT_FRAMES
                .iter()
                .copied()
                .filter(|&c| c <= pick.carry_frames && (c as usize) <= end)
                .max();
            let (carried_rgb, carry_n) = if let Some(c) = valid_carry {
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
                    audio_pcm: extract_h3_audio_window_at_frame(&decoded.audio_stereo, end, true),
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
                audio_pcm: extract_h3_audio_window_at_frame(
                    &rexec.source.audio_stereo,
                    s_start,
                    false,
                ),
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
    let mut owned_aud_conds: Vec<Vec<f32>> = Vec::new();

    for (dr, prep_ref) in decoded_refs.iter().zip(prep_refs) {
        let aud_rows_vec = if let Some((ref l, ref r)) = dr.audio_stereo {
            Some(encode_audio_condition_on_request(req, &meta.audio_cfg, l, r).await?)
        } else {
            None
        };
        let audio_rows = aud_rows_vec.as_ref().map_or(0, |v| v.len() / a_channels);

        match prep_ref.kind {
            RefKind::Image => {
                let (shape, latents) = finish_visual_condition_on_request(
                    prep_ref.visual.expect("image ref visual"),
                    meta,
                    req,
                )
                .await?;
                ref_entries.push(RefLayoutEntry::image(shape[3] as u32, shape[4] as u32));
                owned_vis_conds.push((shape, latents));
            }
            RefKind::Video => {
                let (shape, latents) = finish_visual_condition_on_request(
                    prep_ref.visual.expect("video ref visual"),
                    meta,
                    req,
                )
                .await?;
                ref_entries.push(RefLayoutEntry::video(
                    shape[2] as u32,
                    shape[3] as u32,
                    shape[4] as u32,
                    audio_rows,
                ));
                owned_vis_conds.push((shape, latents));
                if let Some(a) = aud_rows_vec {
                    owned_aud_conds.push(a);
                }
            }
            RefKind::Audio => {
                let a = aud_rows_vec.ok_or_else(|| {
                    invalid_op("encode_audio_ref", "audio reference decoded with no audio samples")
                })?;
                ref_entries.push(RefLayoutEntry::audio(a.len() / a_channels));
                owned_aud_conds.push(a);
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
        }
        if let Some(ref a) = extra_ctx.audio {
            owned_aud_conds.push(a.data.clone());
        }
    }

    let owned_guide = if let Some(g) = prep_guide {
        let (g_shape, g_lat) = finish_visual_condition_on_request(g.visual, meta, req).await?;
        let g_aud = if let Some((ref l, ref r)) = g.audio_pcm {
            let enc = encode_audio_condition_on_request(req, &meta.audio_cfg, l, r).await?;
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
            owned_aud_conds,
            owned_guide,
            owned_anchors,
        },
        retake_exec,
    ))
}

/// Stage 4: Assemble `Ref2VaPackedPlan` with exact 5-stage RNG order, guide/carried row
/// alignment, `ClipRows` thinning, `H3DualSchedule`, delivery metadata, and rank-0 Ulysses broadcast.
async fn assemble_h3_denoise_plan<'r>(
    req: &mut Request<'r>,
    cfg: &MinimaxH3Config,
    eff_req: &MinimaxH3Request,
    prompt: H3EncodedPrompt<'r>,
    conds: H3EncodedConditions,
    retake_exec: Option<&RetakeExecutionPlan>,
    is_distributed: bool,
) -> AuthorResult<H3PreparedDenoiseState<'r>> {
    let v_channels = cfg.in_channels as usize;
    let a_channels = cfg.audio_in_channels as usize;
    let patch_u32 = [
        cfg.patch_size[0] as u32,
        cfg.patch_size[1] as u32,
        cfg.patch_size[2] as u32,
    ];

    let mut plan = Ref2VaPackedPlan::build(
        &prompt.token_tags,
        &conds.ref_entries,
        eff_req.width,
        eff_req.height,
        conds.effective_num_frames,
        patch_u32,
        cfg.video_patch_dim() as usize,
        a_channels,
    )
    .map_err(|e| invalid_op("Ref2VaPackedPlan::build", e))?;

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

    let mut clip_rows = ClipRows::new(&plan, &conds.ref_entries, guide_rows + anchor_rows)
        .map_err(|e| invalid_op("ClipRows::new", e))?;
    if clip_rows.releases() {
        clip_rows
            .thin(&mut plan)
            .map_err(|e| invalid_op("ClipRows::thin", e))?;
    }

    let schedule = H3DualSchedule::build(eff_req.steps, eff_req.turbo)
        .map_err(|e| invalid_op("H3DualSchedule::build", e))?;
    plan.build_timestep_plan(&schedule)
        .map_err(|e| invalid_op("build_timestep_plan", e))?;

    let carried_in = conds
        .carried_context
        .as_ref()
        .map(AVContext::carry)
        .unwrap_or(Carry::NONE);
    // The frames carried in are sampled again as the head of the new part. A part that goes into a
    // video keeps one of them, and one after its end, for the sound to cross over.
    let head = carried_in.head_frames() as usize;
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
        (head - 1, last.min(sampled), Some(at))
    } else if let Some(pickup) = eff_req.pickup.as_ref().filter(|pickup| pickup.joined) {
        let at = SpliceAt { start_s: pickup.start_s, end_s: None, overlap_s: one_frame_s };
        (head - 1, sampled, Some(at))
    } else if let Some(plate_n) = conds.plate_num_frames
        && plate_n > 0
    {
        (0, sampled.min(plate_n), None)
    } else {
        (head, sampled, None)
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
    let cached_hs_bf16 = if is_distributed {
        let hs_bf16 = readback_tensor_bf16_bytes(req, &prompt.hidden).await?;
        let pkt =
            pack_h3_broadcast_packet_with_step(&plan, &clip_rows, &schedule, &hs_bf16, 0, None)
                .map_err(|e| AuthorError::InvalidOp {
                    op: "pack_h3_broadcast_packet".into(),
                    detail: e.to_string(),
                })?;
        let _ = req.distributed().broadcast_bytes(Some(&pkt))?;
        Some(hs_bf16)
    } else {
        None
    };

    Ok(H3PreparedDenoiseState {
        plan,
        clip_rows,
        schedule,
        start_step: 0,
        encoded_hidden: Some(prompt.hidden),
        cached_hs_bf16,
        post_meta,
    })
}

/// Stage 5: Resolve AdaLN tables, execute resumable 50-block DiT denoising, persist compact
/// `cr-497` step checkpoints on cooperative pause, and emit optional latent taps.
async fn run_h3_denoise_or_pause<'r>(
    req: &mut Request<'r>,
    meta: &H3VideoSessionMeta,
    adapters: &H3RequestAdapterBundle,
    attn_policy: &AttentionPolicy,
    mut state: H3PreparedDenoiseState<'r>,
) -> AuthorResult<H3DenoiseStageResult> {
    let adaln_source = resolve_adaln_source_on_request(
        req,
        meta,
        adapters.adaln_tables.clone(),
        &state.plan,
        &state.schedule,
    )
    .await?;

    req.stage("denoising");
    let denoise_outcome = {
        let text_cond = match (&state.encoded_hidden, &state.cached_hs_bf16) {
            (Some(dev), _) => H3TextCondInput::Device(dev),
            (None, Some(bytes)) => H3TextCondInput::HostBf16(bytes.as_slice()),
            (None, None) => {
                return Err(invalid_op(
                    "denoise_h3_ref2va",
                    "missing text conditioning for MiniMax-H3 denoise",
                ));
            }
        };
        let clips_opt = state.clip_rows.releases().then_some(&mut state.clip_rows);
        denoise_h3_ref2va_resumable_on_request(
            req,
            &meta.model_cfg,
            &mut state.plan,
            clips_opt,
            &state.schedule,
            text_cond,
            adapters.pdd8_heads.as_deref(),
            &adaln_source,
            attn_policy,
            &meta.outlier_key_blocks,
            meta.block_norm_weights.as_deref(),
            true,
            state.start_step,
            true,
        )
        .await?
    };

    let denoise_out = match denoise_outcome {
        H3DenoiseOutcome::Completed(out) => out,
        H3DenoiseOutcome::Paused {
            next_step,
            total_steps,
            target_video_f32,
            target_audio_f32,
        } => {
            state
                .plan
                .set_target_latents(&target_video_f32, &target_audio_f32)
                .map_err(|e| invalid_op("set_target_latents", e))?;
            let hs_bf16 = match state.cached_hs_bf16 {
                Some(bytes) => bytes,
                None => {
                    let dev = state.encoded_hidden.as_ref().ok_or_else(|| {
                        invalid_op(
                            "pack_h3_step_checkpoint",
                            "missing text conditioning tensor when checkpointing",
                        )
                    })?;
                    readback_tensor_bf16_bytes(req, dev).await?
                }
            };
            let pkt_bytes = pack_h3_broadcast_packet_with_step(
                &state.plan,
                &state.clip_rows,
                &state.schedule,
                &hs_bf16,
                next_step,
                Some(state.post_meta),
            )
            .map_err(|e| invalid_op("pack_h3_step_checkpoint", e))?;
            req.finish_paused(&pkt_bytes, next_step, total_steps)?;
            return Err(invalid_op(
                "finish_paused",
                "finish_paused unexpectedly returned Ok",
            ));
        }
        H3DenoiseOutcome::FollowerCompleted | H3DenoiseOutcome::FollowerPaused { .. } => {
            return Err(invalid_op(
                "denoise_h3_ref2va",
                "MiniMax-H3 rank 0 denoise returned follower outcome",
            ));
        }
    };

    req.check_cancelled()?;
    if req.tap_enabled() {
        req.tap_host_f32(
            TAP_LATENT_FINAL,
            None,
            vec![denoise_out.target_video_f32.len()],
            &denoise_out.target_video_f32,
        );
        req.tap_host_f32(
            TAP_AUDIO_LATENT_FINAL,
            None,
            vec![denoise_out.target_audio_rows, denoise_out.target_audio_cols],
            &denoise_out.target_audio_f32,
        );
    }

    Ok(H3DenoiseStageResult {
        denoise_out,
        steps: state.schedule.num_evaluations(),
        post_meta: state.post_meta,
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

    let raw_mp4_path = work_dir.join("minimax-h3-out.mp4");
    if !ffmpeg_available() {
        return Err(invalid_op(
            "ffmpeg",
            "ffmpeg is required on PATH for MiniMax-H3 BT.709 H.264+AAC MP4 muxing",
        ));
    }
    let mut mp4_cfg = Mp4StreamWriterConfig::new(&raw_mp4_path, eff_req.width, eff_req.height)
        .with_metadata_tag("title", "cozy-runtime minimax-h3")
        .with_preset("ultrafast");
    mp4_cfg.fps = H3_FPS;
    if post_meta.splice.is_some() {
        mp4_cfg = mp4_cfg.for_splicing();
    }
    let mut mp4_writer = Some(
        Mp4StreamWriter::start(mp4_cfg.clone())
            .map_err(|e| invalid_op("Mp4StreamWriter::start", e))?,
    );

    let delivered_video_frames = deliver_end_frame.saturating_sub(deliver_start_frame) as u32;
    let latent_shape = [1, v_channels, f_lat, h_lat, w_lat];
    let mut decode_state: (usize, Option<(usize, usize, Vec<f32>)>) = (0, None);
    let capture_tap = req.tap_enabled();
    decode_h3_video_with_canonical_tiling_and_oom_retry_on_request(
        req,
        meta,
        &video_ncthw_f32,
        latent_shape,
        H3VaeBroadcastMode::Standard,
        &mp4_cfg,
        &mut mp4_writer,
        &mut decode_state,
        |state| {
            state.0 = 0;
            state.1 = None;
        },
        |state, writer, chunk| {
            let chunk_start = state.0;
            let chunk_end = chunk_start + chunk.num_frames;
            state.0 = chunk_end;
            let keep_lo = chunk_start.max(deliver_start_frame);
            let keep_hi = chunk_end.min(deliver_end_frame);
            if keep_hi > keep_lo {
                let rel_lo = keep_lo - chunk_start;
                let rel_hi = keep_hi - chunk_start;
                let frame_bytes = chunk.width * chunk.height * 3;
                let slice = &chunk.data[rel_lo * frame_bytes..rel_hi * frame_bytes];
                if capture_tap && state.1.is_none() && slice.len() >= frame_bytes {
                    let f32_frame: Vec<f32> = slice[..frame_bytes]
                        .iter()
                        .map(|&b| f32::from(b) / 255.0)
                        .collect();
                    state.1 = Some((chunk.height, chunk.width, f32_frame));
                }
                if rel_lo == 0 && rel_hi == chunk.num_frames {
                    writer.push_rgb8_chunk_owned(chunk.data, rel_hi - rel_lo)?;
                } else {
                    writer.push_rgb8_chunk(slice, rel_hi - rel_lo)?;
                }
            }
            Ok(())
        },
    )
    .await?;

    if let Some((th, tw, frame_f32)) = decode_state.1 {
        req.tap_host_f32(TAP_VIDEO_FRAMES, None, vec![1, th, tw, 3], &frame_f32);
    }

    let mut mp4_writer = mp4_writer.take().expect("mp4_writer initialized");
    let (audio_left_slice, audio_right_slice): (&[f32], &[f32]) =
        if deliver_start_frame == 0 && deliver_end_frame == effective_num_frames as usize {
            (&audio_left, &audio_right)
        } else {
            let max_len = audio_left.len().min(audio_right.len());
            let a_start = (((deliver_start_frame as f64) / f64::from(H3_FPS))
                * f64::from(H3_AUDIO_SAMPLING_RATE))
            .round() as usize;
            let a_end = (((deliver_end_frame as f64) / f64::from(H3_FPS))
                * f64::from(H3_AUDIO_SAMPLING_RATE))
            .round() as usize;
            let lo = a_start.min(max_len);
            let hi = a_end.min(max_len).max(lo);
            (&audio_left[lo..hi], &audio_right[lo..hi])
        };

    mp4_writer
        .push_audio_stereo_f32(audio_left_slice, audio_right_slice)
        .map_err(|e| invalid_op("Mp4StreamWriter::push_audio_stereo_f32", e))?;
    let summary = mp4_writer
        .finish()
        .map_err(|e| invalid_op("Mp4StreamWriter::finish", e))?;
    verify_mp4_mux_summary(&summary, delivered_video_frames as usize, true, "check_mux")?;

    let (mp4_path, video, seams) = match post_meta.splice {
        Some(at) => {
            let source = eff_req
                .spliced_into()
                .ok_or_else(|| invalid_op("splice_video", "the video to put the new part into is gone"))?;
            let path = work_dir.join("minimax-h3-spliced.mp4");
            let spliced = splice_video(source, &raw_mp4_path, &path, at)
                .map_err(|e| invalid_op("splice_video", e))?;
            (path, spliced.video, spliced.seams)
        }
        None => {
            let probe = Mp4Reader::probe(&raw_mp4_path).map_err(|e| invalid_op("probe", e))?;
            (raw_mp4_path, probe, Vec::new())
        }
    };
    let mp4_bytes = fs::read(&mp4_path).map_err(|e| invalid_op("read_mp4", e))?;
    req.progress(1, 1, "decoding");

    Ok(H3DecodedMuxResult {
        mp4_bytes,
        num_frames: video.frame_count.map_or(delivered_video_frames, |frames| frames as u32),
        video,
        seams,
        video_ncthw_f32,
        f_lat,
        h_lat,
        w_lat,
    })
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
    let successor = Carry::new(eff_req.successor_carry_frames, eff_req.successor_carry_audio)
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

/// Execute a standard MiniMax-H3 request on ONE unified [`Request<'_>`] by coordinating
/// Stages 0–7 via [`H3PreparedDenoiseState`].
pub async fn execute_minimax_h3_on_request(
    req: &mut Request<'_>,
    h3_req: &MinimaxH3Request,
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
        schedule: if h3_req.turbo {
            h3_turbo_sparse_schedule
        } else {
            h3_regular_sparse_schedule
        },
        override_backend: h3_req.attention_backend,
    })?;
    let rank_cfg = req.distributed().rank();
    let is_distributed = rank_cfg.is_distributed();

    // Stage 0: Multi-GPU Ulysses follower path.
    if is_distributed && rank_cfg.rank > 0 {
        return run_h3_ulysses_follower(req, &meta, &adapters, &attn_policy).await;
    }

    let (work_dir, _tmp_dir) = resolve_work_dir_on_request(req)?;
    let cfg = &meta.model_cfg;

    // Stages 1–4: Resume from `cr-497` checkpoint OR decode -> encode -> assemble denoise plan.
    let prepared = match prepare_or_resume_h3_inputs(req, h3_req, attn_policy.profile, is_distributed)?
    {
        H3InputPreparation::Resumed(state) => state,
        H3InputPreparation::Fresh(fresh) => {
            let prompt =
                encode_h3_prompt_conditioning(req, h3_req, &fresh, cfg.text_dim as usize).await?;
            let (conds, retake_exec) =
                prepare_and_encode_h3_conditions(req, &meta, h3_req, fresh).await?;
            assemble_h3_denoise_plan(
                req,
                cfg,
                h3_req,
                prompt,
                conds,
                retake_exec.as_ref(),
                is_distributed,
            )
            .await?
        }
    };

    // Stage 5: Resumable 50-block DiT denoising (+ cooperative pause checkpointing).
    let denoise_res =
        run_h3_denoise_or_pause(req, &meta, &adapters, &attn_policy, prepared).await?;

    // Stage 6: Decode 32 kHz stereo audio + canonical tiled video, mux MP4, splice retakes.
    let decoded = decode_and_mux_h3_video_audio(
        req,
        &meta,
        h3_req,
        &work_dir,
        &denoise_res.denoise_out,
        &denoise_res.post_meta,
    )
    .await?;

    // Stage 7: Export `AVContext` v3 `.safetensors` continuation sidecar.
    let (av_context_safetensors, av_context_provenance) = export_h3_av_context_sidecar(
        cfg,
        h3_req,
        &adapters,
        &denoise_res.denoise_out,
        &decoded,
        &denoise_res.post_meta,
    )?;

    let mut out_warnings = h3_req.warnings.clone();
    out_warnings.extend(denoise_res.post_meta.retake_warnings.iter().cloned());

    Ok(MinimaxH3ExecOutput {
        mp4_bytes: decoded.mp4_bytes,
        has_audio: decoded.video.has_audio,
        audio_sample_rate: decoded.video.audio_sample_rate.unwrap_or(H3_AUDIO_SAMPLING_RATE),
        width: decoded.video.width,
        height: decoded.video.height,
        num_frames: decoded.num_frames,
        fps: (decoded.video.fps_num, decoded.video.fps_den),
        duration_s: decoded.video.duration_secs.unwrap_or_default(),
        seams: decoded.seams,
        av_context_safetensors,
        av_context_provenance,
        effective_prompt: h3_req.effective_prompt.clone(),
        plate_mode: h3_req.plate,
        plate_adapter: adapters.plate_adapter_receipt,
        turbo: h3_req.turbo,
        steps: denoise_res.steps,
        seed: h3_req.seed,
        adapter_names: adapters.applied_names,
        warnings: out_warnings,
        ..Default::default()
    })
}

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
    let mut video_meta = BTreeMap::new();
    video_meta.insert("has_audio".into(), json!(out.has_audio));
    video_meta.insert("num_frames".into(), json!(out.num_frames));
    video_meta.insert("fps".into(), fps.clone());
    video_meta.insert("duration_s".into(), json!(out.duration_s));
    video_meta.insert("seed".into(), json!(out.seed));
    video_meta.insert("audio_sample_rate".into(), json!(out.audio_sample_rate));

    let mut sidecars = Vec::new();
    if let Some(ctx_bytes) = out.av_context_safetensors {
        let mut extra_fields = BTreeMap::new();
        extra_fields.insert("filename".into(), json!("tensor-av_context.safetensors"));
        extra_fields.insert("version".into(), json!(3));
        extra_fields.insert("provenance".into(), json!(out.av_context_provenance));
        sidecars.push(SidecarArtifactSpec {
            output_id: "av_context".into(),
            ref_name: "av_context.safetensors".into(),
            spool_filename: "tensor-av_context.safetensors".into(),
            kind: "tensor".into(),
            media_type: "application/x-safetensors".into(),
            bytes: ctx_bytes,
            extra_fields,
        });
    }

    let mut output_meta = BTreeMap::new();
    output_meta.insert("prompt".into(), json!(out.effective_prompt));
    output_meta.insert("width".into(), json!(out.width));
    output_meta.insert("height".into(), json!(out.height));
    output_meta.insert("num_frames".into(), json!(out.num_frames));
    output_meta.insert("fps".into(), fps);
    if !out.seams.is_empty() {
        output_meta.insert("seams".into(), json!(out.seams));
    }
    output_meta.insert("turbo".into(), json!(out.turbo));
    output_meta.insert("steps".into(), json!(out.steps));
    output_meta.insert("seed".into(), json!(out.seed));
    if let Some(mode) = out.plate_mode {
        output_meta.insert("plate".into(), json!(mode));
    }
    if let Some(receipt) = out.plate_adapter {
        output_meta.insert("plate_adapter".into(), receipt);
    }
    if !out.adapter_names.is_empty() {
        output_meta.insert("adapters".into(), json!(out.adapter_names));
    }
    if !out.warnings.is_empty() {
        output_meta.insert("warnings".into(), json!(out.warnings));
    }
    if let Some(res) = out.upscale_resolution {
        output_meta.insert("resolution".into(), json!(res));
    }
    if let Some(st) = out.upscale_strength {
        output_meta.insert("denoise".into(), json!(st));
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

fn target_short_edge_for_resolution(res: RegenerateResolution) -> u32 {
    match res {
        RegenerateResolution::R768p => 0,
        RegenerateResolution::R1080p => 1080,
        RegenerateResolution::R1440p => 1440,
        RegenerateResolution::R2160p => 2160,
    }
}

/// Resolve the 32px-aligned draft canvas `(draft_h, draft_w)` for `minimax-h3/upscale`.
pub fn resolve_upscale_draft_hw(
    in_h: u32,
    in_w: u32,
    resolution: RegenerateResolution,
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
    if resolution == RegenerateResolution::R768p {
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
            let probe = Mp4Reader::probe(path).map_err(|e| {
                Error::Config(format!(
                    "minimax-h3/upscale Mp4Reader::probe {} failed: {e}",
                    path.display()
                ))
            })?;
            let decoded = Mp4Reader::read_video_frames_rgb8(path, 0, None).map_err(|e| {
                Error::Config(format!(
                    "minimax-h3/upscale Mp4Reader video decode {} failed: {e}",
                    path.display()
                ))
            })?;
            let audio_stereo = if probe.has_audio {
                let aud = Mp4Reader::read_audio_stereo_f32(path, H3_AUDIO_SAMPLING_RATE, None, None)
                    .map_err(|e| {
                        Error::Config(format!("minimax-h3/upscale audio decode {} failed: {e}", path.display()))
                    })?;
                Some((aud.left, aud.right))
            } else {
                None
            };
            Ok(UpscaleSourceVideo {
                orig_width: decoded.width,
                orig_height: decoded.height,
                orig_frames: decoded.frame_count,
                fps: (probe.fps_num, probe.fps_den),
                rgb_frames: decoded.data,
                audio_stereo,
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

/// Execute `minimax-h3/upscale` (NVIDIA Open-H3-Regenerate-2K) on ONE unified [`Request<'_>`].
pub async fn execute_minimax_h3_upscale_on_request(
    req: &mut Request<'_>,
    up_req: &MinimaxH3UpscaleRequest,
) -> AuthorResult<MinimaxH3ExecOutput> {
    req.check_cancelled()?;
    let meta = req
        .host_resource::<H3VideoSessionMeta>(H3_VIDEO_META_RESOURCE_KEY)
        .ok_or_else(|| {
            invalid_op(
                "execute_minimax_h3_upscale",
                "missing mounted H3VideoSessionMeta host resource",
            )
        })?;
    let adapters = req
        .host_resource::<H3RequestAdapterBundle>(H3_ADAPTER_BUNDLE_RESOURCE_KEY)
        .map(|a| (*a).clone())
        .unwrap_or_default();

    let attn_policy = req.attention_policy(AttentionPolicyRequest::Sparse {
        schedule: h3_regenerate_sparse_schedule,
        override_backend: up_req.attention_backend,
    })?;
    let cfg = &meta.model_cfg;
    let rank_cfg = req.distributed().rank();
    let is_distributed = rank_cfg.is_distributed();

    // Multi-GPU Ulysses follower path: receive broadcast passes from rank 0 & participate cleanly
    // in SP denoise (handling passthrough short-circuit, single-window, and multi-window
    // refinement in exact lockstep with rank 0).
    if is_distributed && rank_cfg.rank > 0 {
        let mut cached_hs_bf16: Vec<u8> = Vec::new();
        loop {
            let raw = req.distributed().broadcast_bytes(None)?;
            match unpack_h3_upscale_broadcast_packet(&raw)
                .map_err(|e| invalid_op("unpack_h3_upscale_broadcast_packet", e))?
            {
                H3UpscaleBroadcastPacket::Done => break,
                H3UpscaleBroadcastPacket::VaeProbe => {
                    run_h3_video_vae_follower_after_probe(req, &meta).await?;
                    break;
                }
                H3UpscaleBroadcastPacket::DenoisePass {
                    mut plan,
                    schedule,
                    hidden_states_bf16,
                    outer_step,
                } => {
                    if !hidden_states_bf16.is_empty() {
                        cached_hs_bf16 = hidden_states_bf16;
                    }
                    let adaln_source = resolve_adaln_source_on_request(
                        req,
                        &meta,
                        adapters.adaln_tables.clone(),
                        &plan,
                        &schedule,
                    )
                    .await?;
                    let _ = denoise_h3_ref2va_on_request(
                        req,
                        cfg,
                        &mut plan,
                        None,
                        &schedule,
                        H3TextCondInput::HostBf16(&cached_hs_bf16),
                        None,
                        &adaln_source,
                        &attn_policy,
                        &meta.outlier_key_blocks,
                        meta.block_norm_weights.as_deref(),
                        false,
                    )
                    .await?;
                    if let Some((step_idx, total_steps)) = outer_step {
                        req.maybe_yield(step_idx, total_steps)?;
                    }
                }
            }
        }
        req.check_cancelled()?;
        return Ok(MinimaxH3ExecOutput::follower_completed(0));
    }

    let seed = up_req.effective_seed();
    let mut warnings = up_req.warnings.clone();
    let src = decode_upscale_source_video(&up_req.video)?;
    let (work_dir, _tmp_dir) = resolve_work_dir_on_request(req)?;

    // 1. Short-circuit if video is already at or above requested resolution.
    let target_short = target_short_edge_for_resolution(up_req.resolution);
    if target_short > 0 && src.orig_width.min(src.orig_height) >= target_short {
        if is_distributed {
            let done_pkt = pack_h3_upscale_done_packet()
                .map_err(|e| invalid_op("pack_h3_upscale_done_packet", e))?;
            let _ = req.distributed().broadcast_bytes(Some(&done_pkt))?;
        }
        warnings.push(format!(
            "this video is {}x{}, already {:?}: it comes back as it is",
            src.orig_width, src.orig_height, up_req.resolution
        ));
        let mp4_bytes = if let Some(raw) = src.raw_mp4_bytes {
            raw
        } else {
            let passthrough_path = work_dir.join("upscale-passthrough.mp4");
            let mut mp4_cfg =
                Mp4StreamWriterConfig::new(&passthrough_path, src.orig_width, src.orig_height)
                    .with_preset("ultrafast");
            mp4_cfg = mp4_cfg.with_fps_rational(src.fps.0, src.fps.1);
            if src.audio_stereo.is_none() {
                mp4_cfg.audio = None;
            }
            mux_rgb8_mp4_bytes(
                mp4_cfg,
                &src.rgb_frames,
                src.orig_frames,
                src.audio_stereo.as_ref(),
                true,
            )?
        };
        return Ok(MinimaxH3ExecOutput {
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
        });
    }

    if meta.latent_resizer.is_none() && up_req.resolution != RegenerateResolution::R768p {
        return Err(AuthorError::MissingWeight {
            slot: LATENT_UPSCALER_SLOT.into(),
            key: "upscaler".into(),
        });
    }

    let v_channels = cfg.in_channels as usize;
    let a_channels = cfg.audio_in_channels as usize;
    let patch_dim = cfg.video_patch_dim() as usize;
    let patch_u32 = [
        cfg.patch_size[0] as u32,
        cfg.patch_size[1] as u32,
        cfg.patch_size[2] as u32,
    ];
    let mut draft_hw = resolve_upscale_draft_hw(src.orig_height, src.orig_width, up_req.resolution);

    let mut effective_prompt = up_req.prompt.clone();
    let (mut lat_shape, mut lat_vals): ([usize; 5], Vec<f32>) = if let Some(ref lat_src) =
        up_req.latents
    {
        match read_media_raw_bytes(lat_src).and_then(|b| load_upscale_input_latents(&b, v_channels))
        {
            Ok((shape, vals, lat_text)) => {
                if effective_prompt.is_empty()
                    && let Some(t) = lat_text
                {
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
                warnings.push(format!(
                    "these latents can't be used, so it works from the video: {err}"
                ));
                req.stage("encoding_draft");
                let encoded = encode_upscale_draft_video_on_request(req, &meta, &src, draft_hw).await?;
                encoded
            }
        }
    } else {
        req.stage("encoding_draft");
        let encoded = encode_upscale_draft_video_on_request(req, &meta, &src, draft_hw).await?;
        encoded
    };

    let plan = Regenerate2kPlan::build(
        lat_shape[2],
        draft_hw,
        up_req.resolution,
        up_req.strength,
        up_req.preset,
    )
    .map_err(|e| invalid_op("Regenerate2kPlan::build", e))?;

    let total_upscale_passes = plan.upscale_passes_latent_hw.len();
    if total_upscale_passes > 0 {
        req.stage("upscaling_latents");
    }
    for (pass_idx, &(dst_h_lat, dst_w_lat)) in plan.upscale_passes_latent_hw.iter().enumerate() {
        req.check_cancelled()?;
        let Some((ref rcfg, rdt)) = meta.latent_resizer else {
            return Err(AuthorError::MissingWeight {
                slot: LATENT_UPSCALER_SLOT.into(),
                key: "LatentResizer3D".into(),
            });
        };
        let (next_shape, next_vals) = run_latent_resizer_pass_on_request(
            req, rcfg, rdt, &lat_vals, lat_shape, dst_h_lat, dst_w_lat,
        )
        .await?;
        lat_shape = next_shape;
        lat_vals = next_vals;
        req.progress(pass_idx + 1, total_upscale_passes, "upscaling_latents");
    }

    let [_, _, latent_frames, target_lat_h, target_lat_w] = lat_shape;
    let rows_per_frame = (target_lat_h / 2) * (target_lat_w / 2);

    req.stage("encoding prompt");
    let encoder_prompt = h3_story::encoder_prompt(true, &effective_prompt);
    let (hs_dev, token_tags) =
        encode_h3_qwen3vl_on_request(req, &encoder_prompt, &[], cfg.text_dim as usize).await?;

    let low_rows = patchify_video_latents(
        &lat_vals,
        v_channels,
        latent_frames,
        target_lat_h,
        target_lat_w,
    )
    .map_err(|e| invalid_op("patchify_video_latents", e))?;
    let mut rng = DeterministicNormalRng::new(seed);
    let noise_rows = rng.draw_normal("regenerate_video_noise", &[low_rows.len()]);
    let start = plan.start_sigma as f32;
    let one_minus_start = 1.0_f32 - start;
    let video_rows: Vec<f32> = low_rows
        .iter()
        .zip(noise_rows.iter())
        .map(|(&lo, &eps)| one_minus_start * lo + start * eps)
        .collect();

    let win_latent_frames = plan.windows[0].num_frames;
    let win_pix_frames = pixel_frames_for_latent_frames(win_latent_frames);
    let win_aud_latents = audio_latent_num_frames(win_pix_frames) as usize;
    let silence_samples = ((f64::from(win_pix_frames) / f64::from(H3_FPS))
        * f64::from(H3_AUDIO_SAMPLING_RATE))
    .round()
    .max(1.0) as usize;
    let silent_audio_rows: Vec<f32> = if meta.has_audio_vae {
        let zeros = vec![0.0_f32; silence_samples];
        let raw = encode_audio_condition_on_request(req, &meta.audio_cfg, &zeros, &zeros).await?;
        trim_stereo_audio_latent_ticks(raw, a_channels, win_aud_latents)
    } else {
        vec![0.0_f32; 2 * win_aud_latents * a_channels]
    };

    let (comp_h, comp_w) = plan.computed_hw;
    let (kept_h, kept_w) = plan.kept_hw;
    let frame_stride = rows_per_frame * patch_dim;
    req.stage("denoising");

    let hs_bf16: Option<Vec<u8>> = if is_distributed {
        Some(readback_tensor_bf16_bytes(req, &hs_dev).await?)
    } else {
        None
    };
    #[allow(clippy::too_many_arguments)]
    async fn run_upscale_denoise_pass<'r>(
        req: &mut Request<'r>,
        meta: &H3VideoSessionMeta,
        adapters: &H3RequestAdapterBundle,
        token_tags: &[u8],
        comp_wh: (u32, u32),
        win_pix_frames: u32,
        patch_u32: [u32; 3],
        patch_dim: usize,
        a_channels: usize,
        schedule: &H3DualSchedule,
        video_latents: Vec<f32>,
        audio_latents: Vec<f32>,
        hs_dev: &Tensor<'r>,
        broadcast_hs_slice: Option<&[u8]>,
        outer_step: Option<(usize, usize)>,
        attn_policy: &AttentionPolicy,
        report_steps: bool,
    ) -> AuthorResult<Vec<f32>> {
        let mut packed_plan = Ref2VaPackedPlan::build(
            token_tags,
            &[],
            comp_wh.0,
            comp_wh.1,
            win_pix_frames,
            patch_u32,
            patch_dim,
            a_channels,
        )
        .map_err(|e| invalid_op("Ref2VaPackedPlan::build", e))?;
        packed_plan.video_latents = video_latents;
        packed_plan.audio_latents = audio_latents;
        packed_plan
            .build_timestep_plan(schedule)
            .map_err(|e| invalid_op("build_timestep_plan", e))?;
        let adaln_src = resolve_adaln_source_on_request(
            req,
            meta,
            adapters.adaln_tables.clone(),
            &packed_plan,
            schedule,
        )
        .await?;
        if let Some(hs_slice) = broadcast_hs_slice {
            let pkt = pack_h3_upscale_denoise_packet(
                &packed_plan,
                schedule,
                hs_slice,
                outer_step,
            )
            .map_err(|e| invalid_op("pack_h3_upscale_denoise_packet", e))?;
            let _ = req.distributed().broadcast_bytes(Some(&pkt))?;
        }
        let out = denoise_h3_ref2va_on_request(
            req,
            &meta.model_cfg,
            &mut packed_plan,
            None,
            schedule,
            H3TextCondInput::Device(hs_dev),
            None,
            &adaln_src,
            attn_policy,
            &meta.outlier_key_blocks,
            meta.block_norm_weights.as_deref(),
            report_steps,
        )
        .await?
        .ok_or_else(|| invalid_op("regenerate_2k", "Regenerate-2K rank 0 denoise returned None"))?;
        Ok(out.target_video_f32)
    }

    let video_rows = if plan.windows.len() == 1 {
        let schedule = H3DualSchedule::regenerate_2k(&plan)
            .map_err(|e| invalid_op("H3DualSchedule::regenerate_2k", e))?;
        run_upscale_denoise_pass(
            req,
            &meta,
            &adapters,
            &token_tags,
            (comp_w, comp_h),
            win_pix_frames,
            patch_u32,
            patch_dim,
            a_channels,
            &schedule,
            video_rows,
            silent_audio_rows,
            &hs_dev,
            is_distributed.then(|| hs_bf16.as_deref().unwrap_or(&[])),
            None,
            &attn_policy,
            true,
        )
        .await?
    } else {
        let total_steps = plan.num_steps();
        let mut cur_rows = video_rows;
        let mut sent_hs = false;
        for step_idx in 0..total_steps {
            req.check_cancelled()?;
            let step_sched = H3DualSchedule::regenerate_2k_step(&plan, step_idx)
                .map_err(|e| invalid_op("H3DualSchedule::regenerate_2k_step", e))?;
            let mut win_outputs: Vec<Vec<f32>> = Vec::with_capacity(plan.windows.len());
            for (win_idx, win) in plan.windows.iter().enumerate() {
                let row_lo = win.start_frame * frame_stride;
                let row_hi = (win.start_frame + win.num_frames) * frame_stride;
                let outer_step =
                    (win_idx + 1 == plan.windows.len()).then_some((step_idx, total_steps));
                let broadcast_hs = is_distributed.then(|| {
                    if !sent_hs {
                        sent_hs = true;
                        hs_bf16.as_deref().unwrap_or(&[])
                    } else {
                        &[]
                    }
                });
                let win_out = run_upscale_denoise_pass(
                    req,
                    &meta,
                    &adapters,
                    &token_tags,
                    (comp_w, comp_h),
                    win_pix_frames,
                    patch_u32,
                    patch_dim,
                    a_channels,
                    &step_sched,
                    cur_rows[row_lo..row_hi].to_vec(),
                    silent_audio_rows.clone(),
                    &hs_dev,
                    broadcast_hs,
                    outer_step,
                    &attn_policy,
                    false,
                )
                .await?;
                win_outputs.push(win_out);
            }
            let win_slices: Vec<&[f32]> = win_outputs.iter().map(Vec::as_slice).collect();
            cur_rows =
                blend_temporal_windows(&plan.windows, &win_slices, latent_frames, frame_stride)
                    .map_err(|e| invalid_op("blend_temporal_windows", e))?;
            req.progress(step_idx + 1, total_steps, "denoising");
            req.maybe_yield(step_idx, total_steps)?;
        }
        cur_rows
    };

    if let Some((bad_idx, bad_val)) = video_rows
        .iter()
        .copied()
        .enumerate()
        .find(|&(_, v)| !v.is_finite())
    {
        return Err(invalid_op(
            "upscale_finite_check",
            format!(
                "minimax-h3/upscale produced non-finite refined video latent ({bad_val}) at index {bad_idx} before VAE decode"
            ),
        ));
    }
    let refined_ncthw = unpatchify_video_latents(
        &video_rows,
        v_channels,
        latent_frames,
        target_lat_h,
        target_lat_w,
    )
    .map_err(|e| invalid_op("unpatchify_video_latents", e))?;

    req.stage("decoding");
    let out_mp4_path = work_dir.join("minimax-h3-upscale.mp4");
    let mut mp4_cfg = Mp4StreamWriterConfig::new(&out_mp4_path, kept_w, kept_h)
        .with_metadata_tag("title", "cozy-runtime minimax-h3/upscale")
        .with_preset("ultrafast");
    mp4_cfg = mp4_cfg.with_fps_rational(src.fps.0, src.fps.1);
    if src.audio_stereo.is_none() {
        mp4_cfg.audio = None;
    }
    let mut mp4_writer = Some(
        Mp4StreamWriter::start(mp4_cfg.clone())
            .map_err(|e| invalid_op("Mp4StreamWriter::start", e))?,
    );

    let target_frames = src.orig_frames.max(1);
    let mut delivered = 0usize;
    let latent_shape = [1, v_channels, latent_frames, target_lat_h, target_lat_w];
    decode_h3_video_with_canonical_tiling_and_oom_retry_on_request(
        req,
        &meta,
        &refined_ncthw,
        latent_shape,
        H3VaeBroadcastMode::Upscale,
        &mp4_cfg,
        &mut mp4_writer,
        &mut delivered,
        |del| *del = 0,
        |del, writer, chunk| {
            let take = chunk.num_frames.min(target_frames.saturating_sub(*del));
            if take == 0 {
                return Ok(());
            }
            let cropped = center_crop_rgb8_frames(
                &chunk.data,
                take,
                chunk.width,
                chunk.height,
                kept_w as usize,
                kept_h as usize,
            );
            writer.push_rgb8_chunk_owned(cropped, take)?;
            *del += take;
            Ok(())
        },
    )
    .await?;

    let mut mp4_writer = mp4_writer.take().expect("upscale mp4_writer initialized");
    if let Some((ref left, ref right)) = src.audio_stereo {
        mp4_writer
            .push_audio_stereo_f32(left, right)
            .map_err(|e| invalid_op("upscale_audio_mux", e))?;
    }
    let summary = mp4_writer
        .finish()
        .map_err(|e| invalid_op("upscale_mp4_finish", e))?;
    verify_mp4_mux_summary(&summary, target_frames, src.audio_stereo.is_some(), "check_mux")?;
    let mp4_bytes = fs::read(&out_mp4_path).map_err(|e| invalid_op("read_upscale_mp4", e))?;
    req.progress(1, 1, "decoding");

    Ok(MinimaxH3ExecOutput {
        mp4_bytes,
        has_audio: summary.has_audio,
        audio_sample_rate: H3_AUDIO_SAMPLING_RATE,
        width: kept_w,
        height: kept_h,
        num_frames: summary.frames_written as u32,
        fps: src.fps,
        duration_s: (summary.frames_written as f64) / RationalFps::new(src.fps.0, src.fps.1).as_f64(),
        effective_prompt,
        steps: plan.num_steps(),
        seed,
        adapter_names: adapters.applied_names,
        warnings,
        upscale_resolution: Some(up_req.resolution),
        upscale_strength: Some(up_req.strength),
        ..Default::default()
    })
}

// ============================================================================
// Orbit (`orb360`) 360-Degree Clockwise Turntable Live Execution
// ============================================================================

/// Execute `orbit` (`orb360`) 360° clockwise looping turntable on ONE unified [`Request<'_>`].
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
    let (work_dir, _tmp_dir) = resolve_work_dir_on_request(req)?;
    let ((sw, sh, srgb), plan) = prepare_orbit_plan(orbit_req, decode_image_source)?;
    let h3_req = build_orbit_h3_request(orbit_req, &plan, &srgb, sw, sh)?;
    let h3_out = execute_minimax_h3_on_request(req, &h3_req).await?;
    if h3_out.follower_completed {
        return Ok(Video::follower_noop());
    }

    let raw_mp4_path = work_dir.join("orbit_raw_h3.mp4");
    fs::write(&raw_mp4_path, &h3_out.mp4_bytes).map_err(|e| invalid_op("orbit_write_raw", e))?;
    let probe = Mp4Reader::probe(&raw_mp4_path).map_err(|e| invalid_op("orbit_probe", e))?;
    let decoded = Mp4Reader::read_video_frames_rgb8(&raw_mp4_path, 0, None)
        .map_err(|e| invalid_op("orbit_read_frames", e))?;
    let frame_bytes = (probe.width as usize) * (probe.height as usize) * 3;
    let total_frames = decoded.frame_count.min(decoded.data.len() / frame_bytes.max(1));
    if total_frames < 2 {
        return Err(invalid_op(
            "orbit",
            format!("orbit expected >= 2 generated frames, got {total_frames}"),
        ));
    }
    let first_frame = &decoded.data[..frame_bytes];
    let last_frame = &decoded.data[(total_frames - 1) * frame_bytes..total_frames * frame_bytes];
    let seam_psnr_db = compute_seam_psnr_db(
        first_frame,
        last_frame,
        probe.width as usize,
        probe.height as usize,
    )
    .map_err(|e| invalid_op("compute_seam_psnr_db", e))?;

    let loop_frame_count = match orbit_req.loop_mode {
        OrbitLoopMode::Pinned => {
            let p = plan_pinned_loop(
                total_frames,
                first_frame,
                last_frame,
                probe.width as usize,
                probe.height as usize,
            )
            .map_err(|e| invalid_op("plan_pinned_loop", e))?;
            p.keep_frames
        }
        OrbitLoopMode::Bridged => {
            let frame_slices: Vec<&[u8]> = (0..total_frames)
                .map(|i| &decoded.data[i * frame_bytes..(i + 1) * frame_bytes])
                .collect();
            let b = plan_bridged_loop(&frame_slices, probe.width as usize, probe.height as usize)
                .map_err(|e| invalid_op("plan_bridged_loop", e))?;
            b.turn_frame.min(total_frames - 1).max(1)
        }
    };
    let loop_bytes = &decoded.data[..loop_frame_count * frame_bytes];

    req.stage("muxing");
    let orbit_cfg =
        orbit_mp4_config(&work_dir.join("orbit_loop.mp4"), probe.width, probe.height)
            .with_preset("ultrafast");
    let mp4_bytes = mux_rgb8_mp4_bytes(orbit_cfg, loop_bytes, loop_frame_count, None, false)?;
    req.progress(1, 1, "muxing");

    let orbit_meta = orbit_metadata_json();
    let mut video_meta = BTreeMap::new();
    video_meta.insert("num_frames".into(), json!(loop_frame_count as u32));
    video_meta.insert("fps".into(), json!(24));
    video_meta.insert("has_audio".into(), json!(false));
    video_meta.insert("keyframe_interval".into(), json!(1));
    video_meta.insert("seed".into(), json!(orbit_req.seed));
    video_meta.insert("metadata".into(), orbit_meta.clone());

    let mut output_meta = BTreeMap::new();
    output_meta.insert("orbit".into(), orbit_meta["orbit"].clone());
    output_meta.insert("backdrop".into(), json!(plan.backdrop.as_str()));
    output_meta.insert(
        "loop_mode".into(),
        json!(match orbit_req.loop_mode {
            OrbitLoopMode::Pinned => "pinned",
            OrbitLoopMode::Bridged => "bridged",
        }),
    );
    output_meta.insert("seam_psnr_db".into(), json!(seam_psnr_db));
    output_meta.insert("caption".into(), json!(plan.caption));
    output_meta.insert("seed".into(), json!(orbit_req.seed));
    let active_variant =
        minimax_h3_active_variant_name(&meta.fallback_variant, MinimaxH3Variant::Ref2va);

    req.emit_encoded_video(EncodedVideoOutput {
        bytes: mp4_bytes,
        media_type: "video/mp4".into(),
        width: probe.width,
        height: probe.height,
        fps: RationalFps::new(24, 1),
        frame_count: loop_frame_count as u32,
        has_audio: false,
        video_meta,
        output_meta,
        model_override: Some(active_variant),
        sidecars: Vec::new(),
    })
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
    fn tile_oom_after_partial_output_resets_mp4_writer_and_retries_once_without_duplication() {
        if !ffmpeg_available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let mp4_path = tmp.path().join("retry_test.mp4");
        let mut mp4_cfg = Mp4StreamWriterConfig::new(&mp4_path, 64, 64).with_preset("ultrafast");
        mp4_cfg.fps = 24;
        mp4_cfg.audio = Some(Mp4AudioConfig {
            sample_rate: H3_AUDIO_SAMPLING_RATE,
            channels: 2,
            bitrate_kbps: 128,
        });
        let mut writer_slot = Some(Mp4StreamWriter::start(mp4_cfg.clone()).unwrap());

        let mut emitted_state = 0usize;
        let mut reset_count = 0usize;
        let mut drain_count = 0usize;
        let mut attempts = 0usize;
        let total_frames = 12usize;
        let frame_bytes = 64 * 64 * 3;

        let mut cancelled_flag = false;
        let frames_out = crate::video_io::retry_streaming_mp4_on_typed_oom(
            &mut cancelled_flag,
            |c| *c,
            &mp4_cfg,
            &mut writer_slot,
            &mut emitted_state,
            |st| {
                *st = 0;
                reset_count += 1;
            },
            |_, _err| {
                drain_count += 1;
            },
            |_c, is_retry, w_slot, st| {
                attempts += 1;
                let w = w_slot.as_mut().unwrap();
                // Push 6 partial frames before failing on attempt 1 with a typed tile ExecError::OutOfMemory!
                let partial = vec![0x42u8; 6 * frame_bytes];
                w.push_rgb8_chunk(&partial, 6).unwrap();
                *st += 6;
                if !is_retry {
                    let inner: crate::Result<usize> = Err(crate::MinimaxH3Error::Author(
                        AuthorError::Exec(ExecError::OutOfMemory {
                            location: "h3_vit_tile_window_1".into(),
                            requested_bytes: 512 << 20,
                            available_bytes: 128 << 20,
                        }),
                    ));
                    return inner.map_err(|e| e.into_author_error("h3_vit_video_decode"));
                }
                let rest = vec![0x84u8; (total_frames - 6) * frame_bytes];
                w.push_rgb8_chunk(&rest, total_frames - 6).unwrap();
                *st += total_frames - 6;
                Ok(*st)
            },
        )
        .expect("single retry after typed tile OOM must succeed");

        assert_eq!(attempts, 2, "must execute initial attempt + 1 retry");
        assert_eq!(drain_count, 1, "must drain/relieve VRAM once on OOM");
        assert_eq!(reset_count, 1, "must reset writer state once on OOM");
        assert_eq!(frames_out, total_frames);
        assert_eq!(emitted_state, total_frames);

        // Push 0.5s stereo audio ONCE after decode succeeds and finish MP4.
        let mut writer = writer_slot.take().unwrap();
        let half_sec = (H3_AUDIO_SAMPLING_RATE / 2) as usize;
        let left: Vec<f32> = (0..half_sec).map(|i| (i as f32 * 0.05).sin() * 0.25).collect();
        let right: Vec<f32> = (0..half_sec).map(|i| (i as f32 * 0.07).cos() * 0.25).collect();
        writer.push_audio_stereo_f32(&left, &right).unwrap();
        let summary = writer.finish().unwrap();
        assert_eq!(
            summary.frames_written, total_frames,
            "restarted Mp4StreamWriter must emit exactly 12 frames (zero partial-attempt duplication)"
        );
        assert_eq!(
            summary.audio_samples_written, half_sec,
            "audio must be written exactly once with zero duplication"
        );
        let probe = Mp4Reader::probe(&mp4_path).unwrap();
        assert_eq!(probe.frame_count, Some(total_frames as u64));
        assert!(probe.has_audio, "output MP4 must contain stereo audio");
        let dur = probe.duration_secs.expect("probe duration_secs");
        assert!(
            (dur - 0.5).abs() < 0.12,
            "audio/video duration must be ~0.5s with zero duplication, got {:.3}s",
            dur
        );
    }

    #[test]
    fn tile_cancellation_never_retries_streaming_decode() {
        if !ffmpeg_available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let mp4_path = tmp.path().join("cancel_test.mp4");
        let mp4_cfg = Mp4StreamWriterConfig::new(&mp4_path, 64, 64).with_preset("ultrafast");

        for cancel_err in [
            AuthorError::Cancelled,
            AuthorError::Exec(ExecError::Cancelled),
        ] {
            let mut writer_slot = Some(Mp4StreamWriter::start(mp4_cfg.clone()).unwrap());
            let mut state = 0usize;
            let mut attempts = 0usize;
            let mut resets = 0usize;
            let mut cancelled_flag = false;
            let res: AuthorResult<usize> = crate::video_io::retry_streaming_mp4_on_typed_oom(
                &mut cancelled_flag,
                |c| *c,
                &mp4_cfg,
                &mut writer_slot,
                &mut state,
                |_| resets += 1,
                |_, _| panic!("cancellation must never trigger OOM drain"),
                |_, _, _, _| {
                    attempts += 1;
                    let ce = match &cancel_err {
                        AuthorError::Cancelled => AuthorError::Cancelled,
                        _ => AuthorError::Exec(ExecError::Cancelled),
                    };
                    let inner: crate::Result<usize> = Err(crate::MinimaxH3Error::Author(ce));
                    inner.map_err(|e| e.into_author_error("h3_vit_video_decode"))
                },
            );
            assert!(
                matches!(
                    res,
                    Err(AuthorError::Cancelled | AuthorError::Exec(ExecError::Cancelled))
                ),
                "expected Cancelled, got {res:?}"
            );
            assert_eq!(attempts, 1, "cancel must NEVER retry");
            assert_eq!(resets, 0, "cancel must NEVER reset/restart writer");
        }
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
    fn upscale_broadcast_packets_round_trip_done_single_and_multi_window() {
        let done_raw = pack_h3_upscale_done_packet().unwrap();
        assert!(matches!(
            unpack_h3_upscale_broadcast_packet(&done_raw).unwrap(),
            H3UpscaleBroadcastPacket::Done
        ));

        let cfg = MinimaxH3Config::fl2va();
        let reg_plan = Regenerate2kPlan::build(
            2,
            (H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH),
            RegenerateResolution::R768p,
            0.7,
            crate::regenerate::RegeneratePreset::Standard,
        )
        .unwrap();
        let sched = H3DualSchedule::regenerate_2k(&reg_plan).unwrap();
        let text_tags = vec![H3_TEXT_TAG; 4];
        let mut packed = Ref2VaPackedPlan::build(
            &text_tags,
            &[],
            256,
            256,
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
        packed.video_latents = vec![0.25_f32; packed.video_indices.len() * cfg.video_patch_dim() as usize];
        packed.audio_latents = vec![-0.5_f32; packed.audio_indices.len() * cfg.audio_in_channels as usize];
        packed.build_timestep_plan(&sched).unwrap();

        let hs_bf16 = vec![0x3c_u8, 0x00, 0xbe, 0x80];
        let raw_single = pack_h3_upscale_denoise_packet(
            &packed,
            &sched,
            &hs_bf16,
            None,
        )
        .unwrap();
        match unpack_h3_upscale_broadcast_packet(&raw_single).unwrap() {
            H3UpscaleBroadcastPacket::DenoisePass {
                plan,
                schedule,
                hidden_states_bf16,
                outer_step,
            } => {
                assert_eq!(plan.video_latents, packed.video_latents);
                assert_eq!(plan.audio_latents, packed.audio_latents);
                assert_eq!(plan.position_ids, packed.position_ids);
                assert_eq!(schedule.num_evaluations(), sched.num_evaluations());
                assert_eq!(hidden_states_bf16, hs_bf16);
                assert_eq!(outer_step, None);
            }
            H3UpscaleBroadcastPacket::Done | H3UpscaleBroadcastPacket::VaeProbe => {
                panic!("expected DenoisePass")
            }
        }

        let step_sched = H3DualSchedule::regenerate_2k_step(&reg_plan, 0).unwrap();
        packed.build_timestep_plan(&step_sched).unwrap();
        let raw_multi = pack_h3_upscale_denoise_packet(
            &packed,
            &step_sched,
            &[],
            Some((0, reg_plan.num_steps())),
        )
        .unwrap();
        match unpack_h3_upscale_broadcast_packet(&raw_multi).unwrap() {
            H3UpscaleBroadcastPacket::DenoisePass {
                schedule,
                hidden_states_bf16,
                outer_step,
                ..
            } => {
                assert_eq!(schedule.num_evaluations(), 1);
                assert!(hidden_states_bf16.is_empty());
                assert_eq!(outer_step, Some((0, reg_plan.num_steps())));
            }
            H3UpscaleBroadcastPacket::Done | H3UpscaleBroadcastPacket::VaeProbe => {
                panic!("expected multi-window DenoisePass")
            }
        }
    }

    #[test]
    fn vae_broadcast_packets_round_trip_control_decode_skip_and_upscale_probe() {
        let probe_upscale = pack_h3_upscale_vae_probe_packet().unwrap();
        assert!(matches!(
            unpack_h3_upscale_broadcast_packet(&probe_upscale).unwrap(),
            H3UpscaleBroadcastPacket::VaeProbe
        ));
        assert_eq!(
            H3VaeControl::unpack(&H3VaeControl::Skip.pack().unwrap()).unwrap(),
            H3VaeControl::Skip
        );
        assert_eq!(
            H3VaeControl::unpack(&H3VaeControl::Probe.pack().unwrap()).unwrap(),
            H3VaeControl::Probe
        );
        assert!(
            H3VaeDecodePacket::unpack(&H3VaeDecodePacket::pack_skip().unwrap())
                .unwrap()
                .is_none()
        );

        let shape = [1usize, 24, 7, 2, 2];
        let numel: usize = shape.iter().product();
        let vals: Vec<f32> = (0..numel).map(|i| ((i as f32) * 0.031).sin() * 1.75).collect();
        for (dt, spatial_plan) in [
            (DType::Bf16, H3SpatialDecodePlan::canonical()),
            (DType::Fp16, H3SpatialDecodePlan::Untiled),
            (DType::F32, H3SpatialDecodePlan::canonical()),
        ] {
            let wire_ht = HostTensor::from_f32_as(&vals, shape.to_vec(), dt).unwrap();
            let raw = H3VaeDecodePacket::pack(shape, dt, spatial_plan, wire_ht.bytes()).unwrap();
            let decoded = H3VaeDecodePacket::unpack(&raw)
                .unwrap()
                .expect("proceed packet");
            assert_eq!(decoded.shape, shape);
            assert_eq!(decoded.act_dtype, dt);
            assert_eq!(decoded.spatial_plan, spatial_plan);
            assert_eq!(decoded.z_denorm_bytes, wire_ht.bytes());
            // Verify BF16/FP16/F32 round-trip through `to_f32` -> `from_f32_as` is bit-exact.
            let back_f32 = HostTensor::from_raw(
                TensorDesc::contiguous(decoded.shape.to_vec(), decoded.act_dtype),
                decoded.z_denorm_bytes,
            )
            .unwrap()
            .to_f32()
            .unwrap();
            let re_wire = HostTensor::from_f32_as(&back_f32, shape.to_vec(), dt).unwrap();
            assert_eq!(re_wire.bytes(), wire_ht.bytes());
        }
    }

    #[test]
    fn h3_step_checkpoint_roundtrip_preserves_start_step_post_meta_and_target_latents() {
        let cfg = MinimaxH3Config::fl2va();
        let sched = H3DualSchedule::build(8, true).unwrap();
        let text_tags = vec![H3_TEXT_TAG; 4];
        let refs = vec![RefLayoutEntry::image(4, 4)];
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
        plan.build_timestep_plan(&sched).unwrap();

        let clip_rows = ClipRows::new(&plan, &refs, 0).unwrap();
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
        let raw = pack_h3_broadcast_packet_with_step(
            &plan,
            &clip_rows,
            &sched,
            &hs_bf16,
            3,
            Some(post_meta.clone()),
        )
        .unwrap();
        let (dec_plan, dec_clips, dec_sched, dec_hs, dec_start, dec_post) =
            unpack_h3_broadcast_packet_with_step(&raw).unwrap();
        assert_eq!(dec_start, 3);
        assert_eq!(dec_post, Some(post_meta));
        assert_eq!(dec_plan.video_latents, plan.video_latents);
        assert_eq!(dec_plan.audio_latents, plan.audio_latents);
        assert_eq!(dec_plan.position_ids, plan.position_ids);
        assert_eq!(dec_clips, clip_rows);
        assert_eq!(dec_sched.num_evaluations(), sched.num_evaluations());
        assert_eq!(dec_hs, hs_bf16);

        // Fresh step-0 broadcast packet with `post_meta: None` round-trips cleanly.
        let raw_fresh =
            pack_h3_broadcast_packet_with_step(&plan, &clip_rows, &sched, &hs_bf16, 0, None)
                .unwrap();
        let (_, _, _, _, fresh_start, fresh_post) =
            unpack_h3_broadcast_packet_with_step(&raw_fresh).unwrap();
        assert_eq!(fresh_start, 0);
        assert_eq!(fresh_post, None);
    }

    #[test]
    fn a_trunk_with_adaln_weights_and_tables_computes_turbos_modulation_from_the_weights() {
        use cozy_model_catalog::models::minimax_h3::GenerateInput;
        use cozy_plugin_spec::ModelInputs as _;
        use strassen_model::EntrypointPrepareHints;
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor};
        use tensorfs::store::Store;

        use crate::plugin_video_req::prepare_generate_request;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path().join("store")).unwrap();
        let checkpoint = |name: &str, config: Value, tensors: &[(&str, &[u64])]| {
            let config: Config = serde_json::from_value(config).unwrap();
            let (mut bytes, mut listed) = (Vec::new(), Vec::new());
            for &(key, shape) in tensors {
                let length = 4 * shape.iter().product::<u64>();
                let at = Location { chunk: 0, offset: bytes.len() as u64, length };
                bytes.resize(bytes.len() + (length as usize).next_multiple_of(4096), 0u8);
                listed.push(Tensor { key: key.into(), dtype: Dtype::F32, shape: shape.to_vec(), body: Body::Data(at) });
            }
            listed.sort_by(|a, b| a.key.cmp(&b.key));
            let class = ClassRef::new("test", "1", name);
            let component = Component { name: name.into(), class, config, tensors: listed, ..Default::default() };
            let chunk = store.put_bytes(&bytes).unwrap();
            let header = Header::new(vec![chunk], None, vec![component], Metadata::new()).unwrap();
            let header = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&header.sha256).unwrap())
        };
        // One block of width 4, with tables for the first timestep only.
        let first = crate::pdd::format_f32_hex(1.0).unwrap();
        let config = serde_json::json!({"num_layers": 1, "hidden_size": 4, "attention_head_dim": 8,
            "num_attention_heads": 1, "rope_freq_dim": 1, "table_keys": {
                "final_normalization": [{"index": 0, "timestep": first}],
                "block_modulation": [{"index": 0, "timestep": first, "modality": "video"}]}});
        let weights: (&str, &[u64]) = ("transformer_blocks.0.adaln_proj.linear.weight", &[24, 4]);
        let tables: [(&str, &[u64]); 2] =
            [("transformer_blocks.0.adaln_proj.table", &[1, 6, 4]), ("norm_out.table", &[1, 2, 4])];
        let whole = checkpoint("transformer", config.clone(), &[weights, tables[0], tables[1]]);
        let pruned = checkpoint("transformer", config, &tables);
        let turbo = checkpoint("fl2va_turbo", serde_json::json!({}), &[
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
    fn should_release_ephemera_for_vram_handles_zero_tight_and_spacious_vram() {
        let gib = 1024 * 1024 * 1024_u64;
        // `free_vram == 0` means VRAM is exhausted or at the configured `--gpu-memory-limit` cap:
        // MUST release ephemera (both pre-decode and pre-gather).
        assert!(should_release_ephemera_for_vram(
            0,
            2 * gib,
            H3_VAE_RETAIN_HEADROOM_BYTES
        ));
        assert!(should_release_ephemera_for_vram(
            0,
            0,
            H3_VAE_GATHER_HEADROOM_BYTES
        ));
        // Tight consumer GPU headroom (< needed + 2 GiB) releases ephemera.
        assert!(should_release_ephemera_for_vram(
            3 * gib,
            2 * gib,
            H3_VAE_RETAIN_HEADROOM_BYTES
        ));
        // Exact boundary and spacious datacenter GPU (80 GiB H100) keep DiT ephemera warm.
        assert!(!should_release_ephemera_for_vram(
            4 * gib,
            2 * gib,
            H3_VAE_RETAIN_HEADROOM_BYTES
        ));
        assert!(!should_release_ephemera_for_vram(
            40 * gib,
            2 * gib,
            H3_VAE_RETAIN_HEADROOM_BYTES
        ));
        // Saturating addition avoids wrap-around overflow.
        assert!(should_release_ephemera_for_vram(
            100 * gib,
            u64::MAX,
            H3_VAE_RETAIN_HEADROOM_BYTES
        ));
    }
}
