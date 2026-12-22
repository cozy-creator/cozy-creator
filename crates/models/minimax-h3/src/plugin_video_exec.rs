//! Live GPU/CPU execution engine for `MinimaxH3Plugin` on the unified Strassen Developer API
//! (`HostAuthorSession` + `CheckpointWeightStore` + `Ops<'g>` + `Request<'r>`):
//! - Dual-host [`MinimaxH3Session`]: `dit_host` keeps pinned 50-block INT8 DiT weights warm across
//!   steps & requests (`PartialResidentPin` + async `PinnedDmaRing` + per-block CUDA Graphlets),
//!   while `aux_host` shares the same [`CheckpointWeightStore`] and [`BakedWeightCache`] for
//!   `token_refiner`, hoisted AdaLN, `H3VaeEncoder`, `H3ViTDecoder`, `H3AudioVae`, and
//!   `LatentResizer3D` without evicting warm DiT blocks when VRAM headroom allows.
//! - `execute_minimax_h3_on_session`: `generate`, `edit`, `retake`, `fl2va_segment`,
//!   `ref2va_segment`, `pickup`, multi-GPU Ulysses SP, Steppe-H3-Video latent 2× upscaling,
//!   canonical `256×256` tiled `H3ViTDecoder` with OOM retry, BT.709 H.264+AAC MP4 mux, and
//!   `AVContext` v3 `.safetensors` export.
//! - `execute_minimax_h3_upscale_on_session`: Open-H3-Regenerate-2K (`upscale`/`regenerate_shot`).
//! - `execute_orbit_on_session`: Orbit 360° clockwise looping turntable.

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Instant, UNIX_EPOCH};

use cozy_plugin_spec::ModelOutput;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use steppe_h3_video::{
    SteppeH3VideoConfig, SteppeH3VideoPipeline, looks_like_steppe_h3_video_component,
};
use strassen::adapter::{InferenceProfile, LoraSet};
use strassen::author::{AdapterOverlay, CheckpointWeightStore};
use strassen::engine::Engine;
use strassen::prelude::*;
use strassen::{Error, Result};
use strassen_components::fixture::convert_bytes_to_f32;
use strassen_media::mux::{
    Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig, ffmpeg_available, splice_mp4_packet_copy,
    try_decode_wav_stereo_f32,
};
use strassen_model::{
    BinaryPacketReader, BinaryPacketWriter, EmittedSidecar, HostAuthorSession, ModelError,
    ModelSession, Result as ModelResult, RunCtx, TapSample, TextEncodeRefMedia,
    TextEncodeRgbImage, WeightSlots,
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
    extract_orb360_lora_safetensors, extract_pdd8_component_safetensors,
    fit_cover_center_crop_rgb8, h3_trunk_need_set, is_vram_oom_error,
    load_base_adaln_tables_from_checkpoint, load_regenerate_2k_overlay_from_checkpoint,
    load_side_file_adaln_tables, load_standalone_peft_lora, minimax_h3_active_variant_name,
    mount_h3_aux_dit_on_store, mount_h3_dit_on_store, mount_h3_vae_on_store,
    parse_pdd8_adaln_tables_from_safetensors,
    prefetch_checkpoint_needs, resolve_effective_trunk,
};
use crate::continuation::{
    AUDIO_TICKS, AVContext, AVContextAudio, AVContextVideo, CONTEXT_FRAMES, Carry,
    ContinuationPlan, RETAKE_PREFIX_FRAMES, RETAKE_SUFFIX_FRAMES, Rational, RenderProvenance,
    RetakePlan, align_context_rows, carries, export_context, unprotect_carried,
};
use crate::orbit::{
    OrbitBackdrop, OrbitLoopMode, compute_seam_psnr_db, orbit_metadata_json, orbit_mp4_config,
    plan_bridged_loop, plan_pinned_loop,
};
use crate::pdd::{AdalnPrunedHostTables, AdalnTableLayout, Pdd8TurboOverlay, PddOutputHeads};
use crate::plates::{H3AdapterKind, H3AdapterStack, PlateMode, load_h3_adapter_safetensors};
use crate::plugin::{
    TAP_AUDIO_LATENT_FINAL, TAP_AUDIO_WAV, TAP_LATENT_FINAL, TAP_TEXT_HIDDEN, TAP_VIDEO_FRAMES,
};
use crate::plugin_video_req::{
    H3_DEFAULT_REF_IMAGE_SHORT_EDGE, H3GuideWindow, H3ReferenceInput, MediaSource,
    MinimaxH3Request, MinimaxH3UpscaleRequest, OrbitRequest,
    build_minimax_h3_qwen3vl_text_request, build_orbit_h3_request, make_text_encode_video_clip,
    prepare_orbit_plan,
};
use crate::ref2va::{
    AnchorLatentInput, ClipRows, DeterministicNormalRng, GaussianRng, GuideLatentInput,
    H3_QWEN_TEMPORAL_PATCH_SIZE, H3_QWEN_VIDEO_SAMPLE_FPS, H3_REFERENCE_IMAGE_SHORT_EDGE,
    Ref2VaPackedPlan, RefKind, RefLayoutEntry, VisualConditionLatent, clip_size,
    pack_ref2va_noised_latents, within_ratio,
};
use crate::regenerate::{
    H3_LATENT_UPSCALER_MAX_SCALE, H3_VIDEO_LATENT_MEAN, H3_VIDEO_LATENT_STD, LatentResizer3DConfig,
    Regenerate2kPlan, RegenerateResolution, blend_temporal_windows, forward_latent_resizer_3d,
    mount_latent_resizer_3d,
};
use crate::runner::{
    H3AdalnSource, PrecomputedAdalnTables, canonical_f32_bits, denoise_h3_ref2va_on_session,
    detect_outlier_key_blocks,
};
use crate::story as h3_story;
use crate::video_vae::decoder::{
    H3DecoderMode, H3ViTDecoderConfig, Rgb8FrameChunk, decode_h3_vit_video_streaming_rgb8,
    estimate_h3_video_decode_working_set_bytes, select_h3_video_decode_tiling,
};
use crate::video_vae::encoder::{H3VaeEncoderConfig, encode_h3_vae_condition_f32};
use crate::video_vae::tiling::{
    CONDITION_POSTERIOR_SEED, LatentStats, normalize_rgb8_frames_to_ncthw,
};
use crate::{
    H3_AUDIO_CHANNELS, H3_AUDIO_SAMPLING_RATE, H3_AUDIO_TAG, H3_CANVAS_MULTIPLE, H3_DEFAULT_HEIGHT,
    H3_DEFAULT_WIDTH, H3_FPS, H3_MAX_DURATION_S, H3_MAX_FRAMES, H3_MIN_FRAMES, H3_TEXT_TAG,
    H3_VAE_SPATIAL_COMPRESSION, H3_VIDEO_TAG, H3ActivationStripeConfig, H3DualSchedule,
    KeyframeAnchor, MinimaxH3Config, MinimaxH3Modulation, MinimaxH3Variant, align_num_frames,
    audio_latent_num_frames, patchify_video_latents, unpatchify_video_latents,
    video_latent_num_frames,
};

/// Resource key for per-invoke unbound slots (`BTreeMap<String, (String, String)>`).
pub const H3_INVOKE_UNBOUND_RESOURCE_KEY: &str = "invoke_unbound";
/// Resource key for per-invoke source raw digests (`BTreeMap<String, String>`).
pub const H3_INVOKE_SOURCES_DIGEST_KEY: &str = "invoke_sources_raw";
/// Resource key for active variant fallback name (`String`).
pub const H3_VARIANT_NAME_RESOURCE_KEY: &str = "variant_name";
/// Resource key for `Option<u64>` VRAM cap bytes.
pub const H3_VRAM_CAP_RESOURCE_KEY: &str = "vram_cap_bytes";

const VAE_ENCODER_SLOT: &str = "vae_encoder";
const VAE_DECODER_SLOT: &str = "vae_decoder";
const LATENT_UPSCALER_SLOT: &str = "latent_upscaler";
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
    pub pdd8_overlay_bytes: Option<Vec<u8>>,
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
        pdd8_overlay_bytes: None,
        pdd8_checkpoint: pdd8,
        regenerate_lora,
        latent_upscaler,
    }
}

/// Resolve the per-invoke H3 edit plate LoRA checkpoint strictly from per-invoke sources.
pub fn resolve_h3_plate_lora_from_weights(
    weights: &WeightSlots,
    mode: Option<PlateMode>,
    has_explicit_plate_lora: bool,
) -> Result<Option<Arc<Checkpoint>>> {
    let Some(mode) = mode else {
        return Ok(None);
    };
    let slot = mode.as_str();
    let full = format!("edit.models.{slot}");

    if let Some(unbound) =
        weights.resource::<BTreeMap<String, (String, String)>>(H3_INVOKE_UNBOUND_RESOURCE_KEY)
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
        (None, None) if has_explicit_plate_lora => Ok(None),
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

/// Guard invoked before GPU load/execution when `req.turbo == true`.
pub fn ensure_h3_turbo_overlay_present(
    req: &MinimaxH3Request,
    has_overlay_bytes: bool,
    has_pdd8_checkpoint: bool,
) -> Result<()> {
    if req.turbo && !has_overlay_bytes && !has_pdd8_checkpoint {
        return Err(Error::Config(
            "minimax-h3 turbo mode (default) requires a bound turbo_lora / PDD-8 overlay; bind turbo_lora or pass turbo=false"
                .into(),
        ));
    }
    Ok(())
}

/// Deterministic runtime adapter fingerprint for hot-swapping adapters in-place on a warm session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H3AdapterFingerprint {
    pub name: String,
    pub identity: String,
    pub kind: String,
    pub strength_bits: u32,
}

impl H3AdapterFingerprint {
    pub fn new(
        name: impl Into<String>,
        identity: impl Into<String>,
        kind: impl Into<String>,
        strength: f32,
    ) -> Self {
        Self {
            name: name.into(),
            identity: identity.into(),
            kind: kind.into(),
            strength_bits: strength.to_bits(),
        }
    }
}

fn local_file_fingerprint(path: &Path) -> String {
    match fs::metadata(path) {
        Ok(meta) => {
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            format!("path:{}:{}:{}", path.display(), meta.len(), mtime)
        }
        Err(_) => format!("path:{}", path.display()),
    }
}

/// Build the deterministic runtime adapter fingerprint list.
pub fn minimax_h3_adapter_keys(
    effective_trunk: MinimaxH3Variant,
    pdd8_checkpoint_sha256: Option<&str>,
    pdd8_overlay_bytes: Option<&[u8]>,
    plate_lora_sha256: Option<&str>,
    req: &MinimaxH3Request,
) -> Vec<H3AdapterFingerprint> {
    let mut out = Vec::new();
    if req.turbo {
        let pdd8_identity = if let Some(bytes) = pdd8_overlay_bytes {
            Some(format!("bytes:{}", hex_digest(bytes)))
        } else {
            pdd8_checkpoint_sha256.map(|sha| format!("checkpoint:{sha}"))
        };
        if let Some(identity) = pdd8_identity {
            out.push(H3AdapterFingerprint::new(
                format!("pdd8:{effective_trunk:?}"),
                identity,
                "pdd8_overlay",
                1.0,
            ));
        }
    }
    if let (Some(mode), Some(sha)) = (req.plate, plate_lora_sha256) {
        out.push(H3AdapterFingerprint::new(
            mode.as_str(),
            sha,
            "plate_lora",
            mode.default_strength(),
        ));
    }
    for lora in &req.loras {
        let identity = if let Some(ref path) = lora.path {
            local_file_fingerprint(path)
        } else if let Some(ref mref) = lora.model_ref {
            format!("ref:{mref}")
        } else {
            "unresolved".to_owned()
        };
        out.push(H3AdapterFingerprint::new(
            lora.name.clone(),
            identity,
            format!("{:?}", lora.kind),
            lora.strength,
        ));
    }
    out
}

/// Validated, ready-to-apply MiniMax-H3 adapter bundle.
pub struct BuiltH3Adapters {
    pub stack: H3AdapterStack,
    pub lora_set: Option<Arc<LoraSet>>,
    pub pdd8_heads: Option<Arc<PddOutputHeads>>,
    pub adaln_layout: Option<AdalnTableLayout>,
    pub adaln_tables: Option<Arc<AdalnPrunedHostTables>>,
    pub pdd8_manifest_sha256: Option<String>,
    pub applied_names: Vec<String>,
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
        let adapter = load_standalone_peft_lora(
            self.checkpoint,
            "H3 edit",
            &self.name(),
            self.mode.default_strength(),
        )?;
        for target in adapter.target_modules() {
            let layer = adapter.get(target).ok_or_else(|| {
                Error::Weights(format!("invalid H3 edit adapter target {target:?}"))
            })?;
            let base = self
                .primary
                .tensor("transformer_ref", &format!("{target}.weight"))
                .map_err(|e| {
                    Error::Weights(format!(
                        "H3 edit adapter {} target {target:?} missing from transformer_ref: {e}",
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

fn default_h3_config_for_trunk(trunk: MinimaxH3Variant) -> MinimaxH3Config {
    match trunk {
        MinimaxH3Variant::Ref2va => MinimaxH3Config::ref2va(),
        MinimaxH3Variant::Fl2va | MinimaxH3Variant::Custom => MinimaxH3Config::fl2va(),
    }
}

pub fn build_h3_adapter_stack(
    req: &MinimaxH3Request,
    pdd8_overlay_bytes: Option<&[u8]>,
    adaln_layout: Option<AdalnTableLayout>,
) -> Result<BuiltH3Adapters> {
    build_h3_adapter_stack_with_checkpoint(req, pdd8_overlay_bytes, None, adaln_layout)
}

pub fn build_h3_adapter_stack_with_checkpoint(
    req: &MinimaxH3Request,
    pdd8_overlay_bytes: Option<&[u8]>,
    pdd8_checkpoint: Option<&Checkpoint>,
    adaln_layout: Option<AdalnTableLayout>,
) -> Result<BuiltH3Adapters> {
    build_h3_adapter_stack_for_trunk(
        req,
        req.target_trunk(),
        None,
        pdd8_overlay_bytes,
        pdd8_checkpoint,
        adaln_layout,
        None,
    )
}

pub(crate) fn build_h3_adapter_stack_for_trunk(
    req: &MinimaxH3Request,
    trunk: MinimaxH3Variant,
    model_cfg: Option<&MinimaxH3Config>,
    pdd8_overlay_bytes: Option<&[u8]>,
    pdd8_checkpoint: Option<&Checkpoint>,
    adaln_layout: Option<AdalnTableLayout>,
    plate: Option<BoundH3Plate<'_>>,
) -> Result<BuiltH3Adapters> {
    let mut stack = H3AdapterStack::new();
    let mut applied_names = Vec::new();
    let mut pdd8_heads: Option<Arc<PddOutputHeads>> = None;
    let mut resolved_adaln_layout: Option<AdalnTableLayout> = None;
    let mut resolved_adaln_tables: Option<Arc<AdalnPrunedHostTables>> = None;
    let mut pdd8_manifest_sha256: Option<String> = None;

    if req.turbo {
        let owned_pdd8_bytes: Vec<u8>;
        let mut ck_layout: Option<AdalnTableLayout> = None;
        let raw_bytes: Option<&[u8]> = if let Some(bytes) = pdd8_overlay_bytes {
            Some(bytes)
        } else if let Some(ck) = pdd8_checkpoint {
            let (st_bytes, layout) = extract_pdd8_component_safetensors(ck, trunk)?;
            owned_pdd8_bytes = st_bytes;
            ck_layout = layout;
            Some(owned_pdd8_bytes.as_slice())
        } else {
            None
        };

        if let Some(bytes) = raw_bytes {
            let layout = match adaln_layout.or(ck_layout) {
                Some(l) => l,
                None => {
                    let sched = crate::pdd::Pdd8Schedule::canonical()
                        .map_err(|e| Error::Config(e.to_string()))?;
                    sched
                        .default_table_layout(false, true)
                        .map_err(|e| Error::Config(e.to_string()))?
                }
            };
            let mut overlay = Pdd8TurboOverlay::from_safetensors_bytes(trunk, bytes, layout, 1.0)
                .map_err(|e| Error::Config(format!("invalid PDD-8 Turbo overlay: {e}")))?;

            let default_cfg = default_h3_config_for_trunk(trunk);
            let cfg = model_cfg.unwrap_or(&default_cfg);
            resolved_adaln_tables = parse_pdd8_adaln_tables_from_safetensors(
                bytes,
                trunk,
                overlay.adaln_layout.clone(),
                cfg,
            )?;

            let digest = hex_digest(bytes);
            applied_names.push(overlay.lora.name.clone());
            overlay.lora.name = format!("{}:{digest}", overlay.lora.name);
            pdd8_heads = Some(Arc::new(overlay.heads.clone()));
            resolved_adaln_layout = Some(overlay.adaln_layout.clone());
            pdd8_manifest_sha256 = Some(format!("sha256:{digest}"));
            stack = overlay.compose_with_stack(&stack);
        }
    }

    if let Some(plate) = plate {
        if trunk != MinimaxH3Variant::Ref2va || req.plate != Some(plate.mode) {
            return Err(Error::Config(
                "H3 edit adapter requires the matching Ref2VA mode".into(),
            ));
        }
        if req
            .loras
            .iter()
            .any(|lora| matches!(lora.kind, H3AdapterKind::Plate(_)))
        {
            return Err(Error::Config(format!(
                "duplicate H3 edit adapter for {}: cannot combine bound TensorFS plate slot with explicit `loras` plate adapter",
                plate.mode.as_str()
            )));
        }
        plate.push(&mut stack)?;
        applied_names.push(plate.mode.as_str().to_owned());
    }

    for lora in &req.loras {
        let Some(ref path) = lora.path else {
            return Err(Error::Config(format!(
                "H3 adapter {:?} (ref={:?}) has no resolved local safetensors path; refusing to silently skip adapter",
                lora.name, lora.model_ref
            )));
        };
        let bytes = fs::read(path).map_err(|e| {
            Error::Config(format!(
                "failed to read H3 adapter {} ({}): {e}",
                lora.name,
                path.display()
            ))
        })?;
        let mut loaded = load_h3_adapter_safetensors(&lora.name, lora.kind, &bytes, lora.strength)
            .map_err(|e| Error::Config(format!("invalid H3 adapter {}: {e}", lora.name)))?;
        if !loaded.lokr_layers.is_empty() {
            return Err(Error::Unsupported(format!(
                "H3 adapter {:?} contains {} LyCORIS LoKr layers which require eager weight baking",
                loaded.name,
                loaded.lokr_layers.len()
            )));
        }
        if !loaded.adaln_curves.is_empty() {
            return Err(Error::Unsupported(format!(
                "H3 adapter {:?} contains {} AdaLN curve deltas which cannot be applied via runtime LoraSet",
                loaded.name,
                loaded.adaln_curves.len()
            )));
        }
        applied_names.push(loaded.name.clone());
        let lora_sha = hex_digest(&bytes);
        loaded.adapter.name = format!("{}:{lora_sha}", loaded.name);
        stack.push(loaded);
    }

    let lora_set = (!stack.is_empty()).then(|| Arc::new(stack.to_lora_set()));
    Ok(BuiltH3Adapters {
        stack,
        lora_set,
        pdd8_heads,
        adaln_layout: resolved_adaln_layout,
        adaln_tables: resolved_adaln_tables,
        pdd8_manifest_sha256,
        applied_names,
    })
}

// ============================================================================
// Resident Warm `MinimaxH3Session` (Dual `HostAuthorSession`: `dit_host` + `aux_host`)
// ============================================================================

#[derive(Default)]
struct CachedH3Adapters {
    lora_set: Option<Arc<LoraSet>>,
    pdd8_heads: Option<Arc<PddOutputHeads>>,
    adaln_layout: Option<AdalnTableLayout>,
    adaln_tables: Option<Arc<AdalnPrunedHostTables>>,
    pdd8_manifest_sha256: Option<String>,
    applied_names: Vec<String>,
}

impl CachedH3Adapters {
    fn from_built(built: BuiltH3Adapters) -> Self {
        Self {
            lora_set: built.lora_set,
            pdd8_heads: built.pdd8_heads,
            adaln_layout: built.adaln_layout,
            adaln_tables: built.adaln_tables,
            pdd8_manifest_sha256: built.pdd8_manifest_sha256,
            applied_names: built.applied_names,
        }
    }

    fn to_built(&self) -> BuiltH3Adapters {
        BuiltH3Adapters {
            stack: H3AdapterStack::new(),
            lora_set: self.lora_set.clone(),
            pdd8_heads: self.pdd8_heads.clone(),
            adaln_layout: self.adaln_layout.clone(),
            adaln_tables: self.adaln_tables.clone(),
            pdd8_manifest_sha256: self.pdd8_manifest_sha256.clone(),
            applied_names: self.applied_names.clone(),
        }
    }
}

struct CachedPrecomputedAdaln {
    adapter_epoch: u64,
    req_t_bits: Vec<u32>,
    req_pairs_bits: Vec<(u32, u8)>,
    tables: PrecomputedAdalnTables,
}

/// Resident warm [`ModelSession`] for `MinimaxH3Plugin` backed by dual [`HostAuthorSession`]s:
/// - `dit_host`: runs ONLY the 50-block DiT denoising steps so pinned INT8 blocks stay warm across
///   steps and warm requests (`0` eviction thrash, `0` graph invalidations).
/// - `aux_host`: shares the same [`CheckpointWeightStore`] + [`BakedWeightCache`] and executes
///   `token_refiner`, hoisted AdaLN, `H3VaeEncoder`, `H3ViTDecoder`, `H3AudioVae`, and
///   `LatentResizer3D`, draining immediately after each aux stage.
pub struct MinimaxH3Session {
    pub dit_host: HostAuthorSession,
    pub aux_host: HostAuthorSession,
    pub model_cfg: MinimaxH3Config,
    pub outlier_key_blocks: Vec<bool>,
    pub video_enc_cfg: H3VaeEncoderConfig,
    pub video_dec_cfg: H3ViTDecoderConfig,
    pub audio_cfg: H3AudioVaeConfig,
    vae_encoder_mounted: Option<(String, DType)>,
    vae_decoder_mounted: Option<(String, DType)>,
    audio_vae_mounted: Option<String>,
    latent_upscaler_mounted: Option<(String, LatentResizer3DConfig, DType)>,
    active_turbo: bool,
    adapters_initialized: bool,
    active_adapters: Vec<H3AdapterFingerprint>,
    adapters: CachedH3Adapters,
    precomputed_adaln: Option<CachedPrecomputedAdaln>,
    vae_identity: String,
    reference_memo: H3ReferenceMemo,
}

impl MinimaxH3Session {
    /// Load a fresh resident [`MinimaxH3Session`] onto `engine` from `weights`, validating Video
    /// VAE and (optionally required) Audio VAE metadata BEFORE mounting 18B DiT weights, while
    /// keeping `H3VaeEncoder`, `H3ViTDecoder`, `H3AudioVae`, and `LatentResizer3D` strictly lazy.
    pub fn load_from_weights(
        engine: Arc<Engine>,
        weights: &WeightSlots,
        requested_trunk: MinimaxH3Variant,
        _vae_int8: bool,
        require_audio_vae: bool,
        _stripe_override: Option<H3ActivationStripeConfig>,
    ) -> ModelResult<Self> {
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

        let comp = primary_ck
            .component(trunk_name)
            .map_err(|e| ModelError::Weights(e.to_string()))?;
        let mut cfg = MinimaxH3Config::from_component(comp)
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        if let Some(needs) = h3_trunk_need_set(primary_ck, trunk_name)? {
            prefetch_checkpoint_needs(primary_ck, &needs)?;
            cfg.modulation = MinimaxH3Modulation::AdalnPruned;
        }

        let dit_store = Arc::new(CheckpointWeightStore::new());
        mount_h3_dit_on_store(&dit_store, "model", Arc::clone(primary_ck), trunk_name)?;
        let outlier_key_blocks = detect_outlier_key_blocks(&dit_store, "model", cfg.num_layers);

        // Give `aux_host` its OWN independent `CheckpointWeightStore` mounting ONLY lightweight
        // non-block tensors (token_refiner, context_embedder, proj_in/audio_proj_in, AdaLN) plus
        // lazy `audio_vae`/`vae_decoder`/`vae_encoder`/`latent_upscaler` slots so `aux_host` NEVER
        // re-bakes 18.4 GiB of DiT transformer blocks or invalidates `dit_host`'s pinned weights!
        let aux_store = Arc::new(CheckpointWeightStore::new());
        mount_h3_aux_dit_on_store(&aux_store, "model", Arc::clone(primary_ck), trunk_name)?;

        let vram_cap = weights
            .resource::<Option<u64>>(H3_VRAM_CAP_RESOURCE_KEY)
            .and_then(|v| *v)
            .or_else(|| {
                let b = engine.vram_budget_bytes();
                (b > 0).then_some(b)
            });
        let dit_host = HostAuthorSession::open_on_engine(Arc::clone(&engine), dit_store, vram_cap)?
            .with_auto_sync_ctx_loras(false);
        let aux_host = HostAuthorSession::open_on_engine(Arc::clone(&engine), aux_store, vram_cap)?
            .with_auto_sync_ctx_loras(false);

        let video_dec_cfg = vae_ck
            .component(vae_comp_name)
            .ok()
            .and_then(|c| H3ViTDecoderConfig::from_component(c, H3DecoderMode::Video3d).ok())
            .unwrap_or_else(H3ViTDecoderConfig::video_3d);
        let vae_identity = format!("{}:{vae_comp_name}", vae_ck.id().sha256);

        Ok(Self {
            dit_host,
            aux_host,
            model_cfg: cfg,
            outlier_key_blocks,
            video_enc_cfg: H3VaeEncoderConfig::canonical(),
            video_dec_cfg,
            audio_cfg: H3AudioVaeConfig::canonical(),
            vae_encoder_mounted: None,
            vae_decoder_mounted: None,
            audio_vae_mounted: None,
            latent_upscaler_mounted: None,
            active_turbo: false,
            adapters_initialized: false,
            active_adapters: Vec::new(),
            adapters: CachedH3Adapters::default(),
            precomputed_adaln: None,
            vae_identity,
            reference_memo: H3ReferenceMemo::default_bounded(),
        })
    }

    #[inline]
    pub fn engine(&self) -> &Arc<Engine> {
        self.dit_host.engine()
    }

    fn apply_adapter_overlay(&mut self, lora_set: Option<Arc<LoraSet>>) -> ModelResult<()> {
        let ov = match lora_set {
            Some(set) => AdapterOverlay::from_lora_set(set).with_slot("model"),
            None => AdapterOverlay::empty().with_slot("model"),
        };
        self.dit_host.set_adapters(ov.clone())?;
        self.aux_host.set_adapters(ov)?;
        self.precomputed_adaln = None;
        Ok(())
    }

    fn ensure_video_encoder(
        &mut self,
        vae_ck: &Arc<Checkpoint>,
        vae_comp_name: &str,
    ) -> ModelResult<DType> {
        let identity = format!("{}:{vae_comp_name}", vae_ck.id().sha256);
        if let Some((ref cur_id, dt)) = self.vae_encoder_mounted
            && *cur_id == identity
        {
            return Ok(dt);
        }
        let t0 = Instant::now();
        let dt = mount_h3_vae_on_store(
            self.aux_host.store(),
            VAE_ENCODER_SLOT,
            Arc::clone(vae_ck),
            vae_comp_name,
        )
        .map_err(|e| ModelError::Execution(format!("mount H3VaeEncoder: {e}")))?;
        self.aux_host.rebind_weights();
        self.vae_encoder_mounted = Some((identity, dt));
        tracing::info!(
            dtype = ?dt,
            mount_ms = format_args!("{:.2}", t0.elapsed().as_secs_f64() * 1000.0),
            "MiniMax-H3 lazily mounted H3VaeEncoder"
        );
        Ok(dt)
    }

    fn ensure_video_decoder(
        &mut self,
        vae_ck: &Arc<Checkpoint>,
        vae_comp_name: &str,
    ) -> ModelResult<DType> {
        let identity = format!("{}:{vae_comp_name}", vae_ck.id().sha256);
        if let Some((ref cur_id, dt)) = self.vae_decoder_mounted
            && *cur_id == identity
        {
            return Ok(dt);
        }
        let t0 = Instant::now();
        self.video_dec_cfg = vae_ck
            .component(vae_comp_name)
            .ok()
            .and_then(|c| H3ViTDecoderConfig::from_component(c, H3DecoderMode::Video3d).ok())
            .unwrap_or_else(H3ViTDecoderConfig::video_3d);
        let dt = mount_h3_vae_on_store(
            self.aux_host.store(),
            VAE_DECODER_SLOT,
            Arc::clone(vae_ck),
            vae_comp_name,
        )
        .map_err(|e| ModelError::Execution(format!("mount H3ViTDecoder: {e}")))?;
        self.aux_host.rebind_weights();
        self.vae_decoder_mounted = Some((identity.clone(), dt));
        self.vae_identity = identity;
        tracing::info!(
            dtype = ?dt,
            mount_ms = format_args!("{:.2}", t0.elapsed().as_secs_f64() * 1000.0),
            "MiniMax-H3 lazily mounted H3ViTDecoder post-denoise"
        );
        Ok(dt)
    }

    fn ensure_audio_vae(
        &mut self,
        audio_vae_ck: &Arc<Checkpoint>,
        stage: &'static str,
    ) -> ModelResult<()> {
        let identity = audio_vae_ck.id().sha256.clone();
        if self.audio_vae_mounted.as_deref() == Some(identity.as_str()) {
            return Ok(());
        }
        let t0 = Instant::now();
        mount_h3_audio_vae_checkpoint(
            &self.audio_cfg,
            audio_vae_ck,
            self.aux_host.store(),
            H3_AUDIO_VAE_SLOT,
        )
        .map_err(|e| ModelError::Execution(format!("mount H3AudioVae: {e}")))?;
        self.aux_host.rebind_weights();
        self.audio_vae_mounted = Some(identity);
        tracing::info!(
            stage,
            mount_ms = format_args!("{:.2}", t0.elapsed().as_secs_f64() * 1000.0),
            "MiniMax-H3 lazily mounted strict-FP32 H3AudioVae"
        );
        Ok(())
    }

    fn ensure_latent_upscaler(
        &mut self,
        up_ck: &Arc<Checkpoint>,
        up_comp_name: &str,
    ) -> ModelResult<(LatentResizer3DConfig, DType)> {
        let identity = format!("{}:{up_comp_name}", up_ck.id().sha256);
        if let Some((ref cur_id, ref cfg, dt)) = self.latent_upscaler_mounted
            && *cur_id == identity
        {
            return Ok((cfg.clone(), dt));
        }
        let cfg = mount_latent_resizer_3d(
            up_ck,
            up_comp_name,
            self.aux_host.store(),
            LATENT_UPSCALER_SLOT,
        )
        .map_err(|e| ModelError::Execution(format!("mount LatentResizer3D: {e}")))?;
        let dt = match up_ck
            .component(up_comp_name)
            .ok()
            .and_then(|c| c.tensors.iter().find(|t| t.key == "conv_in.weight"))
            .map(|t| &t.dtype)
        {
            Some(tensorfs::format::Dtype::F32) => DType::F32,
            Some(tensorfs::format::Dtype::F16) => DType::Fp16,
            _ => DType::Bf16,
        };
        self.aux_host.rebind_weights();
        self.latent_upscaler_mounted = Some((identity, cfg.clone(), dt));
        Ok((cfg, dt))
    }

    /// Resolve per-step AdaLN modulation source (`Tables` if pruned/side-file, else cached
    /// hoisted `PrecomputedAdalnTables` computed on `aux_host` so `adaln_proj` is 0 B in VRAM
    /// during denoising).
    fn resolve_adaln_source(
        &mut self,
        ctx: &mut RunCtx<'_>,
        override_tables: Option<Arc<AdalnPrunedHostTables>>,
        override_layout: Option<AdalnTableLayout>,
        plan: &Ref2VaPackedPlan,
        schedule: &H3DualSchedule,
    ) -> ModelResult<H3AdalnSource> {
        if let Some(tbls) = override_tables {
            return Ok(H3AdalnSource::Tables(tbls));
        }
        if self.model_cfg.modulation == MinimaxH3Modulation::AdalnPruned {
            let layout = match override_layout {
                Some(l) => l,
                None => AdalnTableLayout::from_schedule(
                    &schedule.video.timesteps,
                    &schedule.audio.timesteps,
                    true,
                    true,
                )
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?,
            };
            return H3AdalnSource::from_store_tables(
                self.dit_host.store(),
                "model",
                layout,
                self.model_cfg.num_layers,
                self.model_cfg.hidden_size as usize,
            )
            .map_err(|e| ModelError::Weights(e.to_string()));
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

        let epoch = self.dit_host.store().lora_epoch();
        if let Some(ref cached) = self.precomputed_adaln
            && cached.adapter_epoch == epoch
            && cached.req_t_bits == req_t_bits
            && cached.req_pairs_bits == req_pairs_bits
        {
            return Ok(H3AdalnSource::Precomputed(cached.tables.clone()));
        }

        let req_t: Vec<f32> = req_t_bits.iter().map(|&b| f32::from_bits(b)).collect();
        let req_pairs: Vec<(f32, u8)> = req_pairs_bits
            .iter()
            .map(|&(b, tag)| (f32::from_bits(b), tag))
            .collect();
        let tables = PrecomputedAdalnTables::compute_on_session(
            &mut self.aux_host,
            ctx,
            "model",
            &self.model_cfg,
            &req_t,
            &req_pairs,
            DType::Bf16,
        )
        .map_err(|e| e.into_model_error())?;
        self.precomputed_adaln = Some(CachedPrecomputedAdaln {
            adapter_epoch: epoch,
            req_t_bits,
            req_pairs_bits,
            tables: tables.clone(),
        });
        Ok(H3AdalnSource::Precomputed(tables))
    }
}

impl ModelSession for MinimaxH3Session {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(self.dit_host.engine())]
    }

    fn supports_host_ram_demotion(&self) -> bool {
        self.dit_host.engine().use_vmm_streaming()
    }

    fn set_loras(&mut self, set: Arc<LoraSet>) -> ModelResult<()> {
        let opt = (!set.is_empty()).then_some(set);
        self.apply_adapter_overlay(opt)?;
        self.adapters_initialized = false;
        Ok(())
    }

    fn release_scratch(&mut self) {
        self.dit_host.drain_for_yield();
        self.aux_host.drain_all_for_release();
    }

    fn demote(&mut self) {
        self.dit_host.drain_all_for_release();
        self.aux_host.drain_all_for_release();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// Multi-GPU Ulysses Broadcast Packet
// ============================================================================

#[derive(Serialize, Deserialize)]
struct H3BroadcastMeta {
    plan_hdr: Ref2VaPackedPlan,
    clip_rows: ClipRows,
    schedule: H3DualSchedule,
}

fn pack_h3_broadcast_packet(
    plan: &Ref2VaPackedPlan,
    clip_rows: &ClipRows,
    schedule: &H3DualSchedule,
    hidden_states_bf16: &[u8],
) -> ModelResult<Vec<u8>> {
    let mut plan_hdr = plan.clone();
    let v_lat = std::mem::take(&mut plan_hdr.video_latents);
    let a_lat = std::mem::take(&mut plan_hdr.audio_latents);
    let pos_ids = std::mem::take(&mut plan_hdr.position_ids);
    let meta = H3BroadcastMeta {
        plan_hdr,
        clip_rows: clip_rows.clone(),
        schedule: schedule.clone(),
    };
    let mut w = BinaryPacketWriter::new(&meta)?;
    w.push_f32_slice(&v_lat);
    w.push_f32_slice(&a_lat);
    let mut pos_flat = Vec::with_capacity(pos_ids.len() * 3);
    for p in &pos_ids {
        pos_flat.extend_from_slice(p);
    }
    w.push_f64_slice(&pos_flat);
    w.push_bytes(hidden_states_bf16);
    Ok(w.finish())
}

fn unpack_h3_broadcast_packet(
    raw: &[u8],
) -> ModelResult<(Ref2VaPackedPlan, ClipRows, H3DualSchedule, Vec<u8>)> {
    let (mut meta, mut r) = BinaryPacketReader::open::<H3BroadcastMeta>(raw)?;
    meta.plan_hdr.video_latents = r.next_f32_vec()?;
    meta.plan_hdr.audio_latents = r.next_f32_vec()?;
    let pos_flat = r.next_f64_vec()?;
    if !pos_flat.len().is_multiple_of(3) {
        return Err(ModelError::Execution(
            "H3 broadcast position_ids length not multiple of 3".into(),
        ));
    }
    meta.plan_hdr.position_ids = pos_flat
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    let hidden_states_bf16 = r.next_bytes()?.to_vec();
    r.finish()?;
    Ok((meta.plan_hdr, meta.clip_rows, meta.schedule, hidden_states_bf16))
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

fn fit_within_ratio_and_cover_rgb8(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>> {
    let (cw, ch) = within_ratio(src_w, src_h);
    if cw != src_w || ch != src_h {
        let cropped = strassen_media::resize::center_crop_rgb_u8(src, src_w, src_h, cw, ch)
            .map_err(|e| Error::Config(format!("center-crop to 4:1 aspect failed: {e}")))?;
        Ok(fit_cover_center_crop_rgb8(&cropped, cw, ch, dst_w, dst_h))
    } else {
        Ok(fit_cover_center_crop_rgb8(src, src_w, src_h, dst_w, dst_h))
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

fn reference_image_vision_tokens(w: u32, h: u32) -> usize {
    let cfg = strassen_llm::qwen3_vl::Qwen3VlVisionConfig::default_layout_config();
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
    strassen_llm::qwen3_vl::vl_layout_with_config(&cfg, &media_info)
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
        .unwrap_or_else(|_| ((w as usize) * (h as usize)) / (16 * 16 * 2 * 2))
}

fn reference_video_vision_tokens(
    w: u32,
    h: u32,
    num_frames: usize,
    source_fps: f64,
) -> usize {
    let cfg = strassen_llm::qwen3_vl::Qwen3VlVisionConfig::default_layout_config();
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
    strassen_llm::qwen3_vl::vl_layout_with_config(&cfg, &media_info)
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
        .unwrap_or_else(|_| {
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

fn resolve_video_source_grid(
    src_w: u32,
    src_h: u32,
    target_width: u32,
    target_height: u32,
    is_guide: bool,
) -> Result<(u32, u32)> {
    if src_w == 0 || src_h == 0 {
        return Err(Error::Config(format!(
            "video source must have positive dimensions, got {src_w}x{src_h}"
        )));
    }
    if is_guide {
        if target_width == 0 || target_height == 0 {
            return Err(Error::Config(format!(
                "plate guide video target must have positive dimensions, got {target_width}x{target_height}"
            )));
        }
        Ok((target_width, target_height))
    } else if src_w <= 64 && src_h <= 64 {
        let (cw, ch) = within_ratio(src_w, src_h);
        Ok((snap_to_32(cw), snap_to_32(ch)))
    } else {
        let (mh, mw) = clip_size(src_w, src_h, false)
            .map_err(|e| Error::Config(format!("invalid reference video geometry: {e}")))?;
        Ok((mw, mh))
    }
}

fn resample_indices_to_24fps(num_frames: usize, src_fps: f64) -> Vec<usize> {
    let target_fps = f64::from(H3_FPS);
    if num_frames <= 1
        || !src_fps.is_finite()
        || src_fps <= 0.0
        || (src_fps - target_fps).abs() <= 0.05
    {
        return (0..num_frames).collect();
    }
    let target_frames = ((num_frames as f64) / src_fps * target_fps).round().max(1.0) as usize;
    (0..target_frames)
        .map(|t| (((t as f64) * src_fps / target_fps).round() as usize).min(num_frames - 1))
        .collect()
}

fn extract_context_audio_window_1s(
    left: &[f32],
    right: &[f32],
    start_sample: isize,
) -> (Vec<f32>, Vec<f32>) {
    let win_len = H3_AUDIO_SAMPLING_RATE as usize;
    let src_len = left.len().min(right.len()) as isize;
    let mut out_l = vec![0.0f32; win_len];
    let mut out_r = vec![0.0f32; win_len];
    let copy_lo = start_sample.max(0);
    let copy_hi = (start_sample + win_len as isize).min(src_len);
    if copy_hi > copy_lo {
        let dst_off = (copy_lo - start_sample) as usize;
        let count = (copy_hi - copy_lo) as usize;
        let src_lo = copy_lo as usize;
        out_l[dst_off..dst_off + count].copy_from_slice(&left[src_lo..src_lo + count]);
        out_r[dst_off..dst_off + count].copy_from_slice(&right[src_lo..src_lo + count]);
    }
    (out_l, out_r)
}

fn fit_video_frames_rgb8_resampled(
    raw_frames: &[u8],
    num_frames: usize,
    frame_indices: &[usize],
    src_size: (u32, u32),
    dst_size: (u32, u32),
    is_guide: bool,
) -> Result<Vec<u8>> {
    let (src_w, src_h) = src_size;
    let (dst_w, dst_h) = dst_size;
    let src_frame_len = (src_w as usize)
        .checked_mul(src_h as usize)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Error::Config("video frame dimensions overflow".into()))?;
    let expected_len = num_frames
        .checked_mul(src_frame_len)
        .ok_or_else(|| Error::Config("video buffer length overflow".into()))?;
    if raw_frames.len() != expected_len {
        return Err(Error::Config(format!(
            "video RGB buffer length {} != expected {} ({num_frames} frames of {src_w}x{src_h}x3)",
            raw_frames.len(),
            expected_len
        )));
    }
    let dst_frame_len = (dst_w as usize) * (dst_h as usize) * 3;
    let mut resized = Vec::with_capacity(frame_indices.len() * dst_frame_len);
    let mut last_fitted: Option<(usize, Vec<u8>)> = None;
    for &src_idx in frame_indices {
        if let Some((prev_idx, ref prev_buf)) = last_fitted
            && prev_idx == src_idx
        {
            resized.extend_from_slice(prev_buf);
            continue;
        }
        let slice = &raw_frames[src_idx * src_frame_len..(src_idx + 1) * src_frame_len];
        let fitted = if is_guide {
            fit_cover_center_crop_rgb8(slice, src_w, src_h, dst_w, dst_h)
        } else {
            fit_within_ratio_and_cover_rgb8(slice, src_w, src_h, dst_w, dst_h)?
        };
        resized.extend_from_slice(&fitted);
        last_fitted = Some((src_idx, fitted));
    }
    Ok(resized)
}

fn trim_audio_to_24fps_frames(
    audio: Option<(Vec<f32>, Vec<f32>)>,
    num_frames_24fps: usize,
) -> Option<(Vec<f32>, Vec<f32>)> {
    let (mut left, mut right) = audio?;
    let max_samples = (((num_frames_24fps as f64) / f64::from(H3_FPS))
        * f64::from(H3_AUDIO_SAMPLING_RATE))
    .round() as usize;
    let keep = left.len().min(right.len()).min(max_samples);
    if keep == 0 {
        return None;
    }
    left.truncate(keep);
    right.truncate(keep);
    Some((left, right))
}

pub(crate) fn decode_video_source(
    src: &MediaSource,
    target_width: u32,
    target_height: u32,
    is_guide: bool,
    include_audio: bool,
    max_frames_24fps: Option<usize>,
) -> Result<DecodedRefMedia> {
    match src {
        MediaSource::InlineVideo {
            width,
            height,
            rgb_frames,
            num_frames,
            fps,
            audio_stereo,
        } => {
            let (dst_w, dst_h) =
                resolve_video_source_grid(*width, *height, target_width, target_height, is_guide)?;
            let mut indices = resample_indices_to_24fps(*num_frames, *fps);
            if let Some(max_f) = max_frames_24fps {
                indices.truncate(max_f);
            }
            let resampled_frames = indices.len();
            let resized = fit_video_frames_rgb8_resampled(
                rgb_frames,
                *num_frames,
                &indices,
                (*width, *height),
                (dst_w, dst_h),
                is_guide,
            )?;
            let trimmed_audio = if include_audio {
                trim_audio_to_24fps_frames(audio_stereo.clone(), resampled_frames)
            } else {
                None
            };
            Ok(DecodedRefMedia {
                kind: RefKind::Video,
                width: dst_w,
                height: dst_h,
                num_frames: resampled_frames,
                fps: f64::from(H3_FPS),
                rgb_frames: resized,
                audio_stereo: trimmed_audio,
            })
        }
        MediaSource::Ref { field, value } => Err(Error::Config(format!(
            "input_not_staged: field `{field}` reference `{value}` was not staged"
        ))),
        MediaSource::Staged(path) => {
            let probe = Mp4Reader::probe(path).map_err(|e| {
                Error::Config(format!("Mp4Reader::probe {} failed: {e}", path.display()))
            })?;
            let src_fps = probe.fps();
            let max_src_frames = max_frames_24fps.map(|max_f| {
                if !src_fps.is_finite()
                    || src_fps <= 0.0
                    || (src_fps - f64::from(H3_FPS)).abs() <= 0.05
                {
                    max_f
                } else {
                    (((max_f as f64) * src_fps / f64::from(H3_FPS)).ceil() as usize)
                        .saturating_add(2)
                }
            });
            let decoded = Mp4Reader::read_video_frames_rgb8(path, 0, max_src_frames).map_err(
                |e| {
                    Error::Config(format!(
                        "Mp4Reader video decode {} failed: {e}",
                        path.display()
                    ))
                },
            )?;
            let (dst_w, dst_h) = resolve_video_source_grid(
                decoded.width,
                decoded.height,
                target_width,
                target_height,
                is_guide,
            )?;
            let mut indices = resample_indices_to_24fps(decoded.frame_count, src_fps);
            if let Some(max_f) = max_frames_24fps {
                indices.truncate(max_f);
            }
            let resampled_frames = indices.len();
            let resized = fit_video_frames_rgb8_resampled(
                &decoded.data,
                decoded.frame_count,
                &indices,
                (decoded.width, decoded.height),
                (dst_w, dst_h),
                is_guide,
            )?;
            let audio_stereo = if include_audio && probe.has_audio {
                let audio_dur = max_frames_24fps
                    .map(|_| ((resampled_frames as f64) / f64::from(H3_FPS)) + 0.1);
                let aud = Mp4Reader::read_audio_stereo_f32(
                    path,
                    H3_AUDIO_SAMPLING_RATE,
                    None,
                    audio_dur,
                )
                .map_err(|e| Error::Config(format!("Mp4Reader audio decode failed: {e}")))?;
                trim_audio_to_24fps_frames(Some((aud.left, aud.right)), resampled_frames)
            } else {
                None
            };
            Ok(DecodedRefMedia {
                kind: RefKind::Video,
                width: dst_w,
                height: dst_h,
                num_frames: resampled_frames,
                fps: f64::from(H3_FPS),
                rgb_frames: resized,
                audio_stereo,
            })
        }
        _ => Err(Error::Config(
            "video reference must be a video file path or inline video frames".into(),
        )),
    }
}

fn decode_audio_source(src: &MediaSource) -> Result<(Vec<f32>, Vec<f32>)> {
    match src {
        MediaSource::InlineAudio { left, right, .. } => Ok((left.clone(), right.clone())),
        MediaSource::Ref { field, value } => Err(Error::Config(format!(
            "input_not_staged: field `{field}` reference `{value}` was not staged"
        ))),
        MediaSource::Staged(path) => {
            let raw = fs::read(path).map_err(|e| {
                Error::Config(format!("failed to read audio file {}: {e}", path.display()))
            })?;
            if let Some(wav) = try_decode_wav_stereo_f32(&raw) {
                return Ok(wav);
            }
            let aud = Mp4Reader::read_audio_stereo_f32(path, H3_AUDIO_SAMPLING_RATE, None, None)
                .map_err(|e| {
                    Error::Config(format!("audio decode {} failed: {e}", path.display()))
                })?;
            Ok((aud.left, aud.right))
        }
        _ => Err(Error::Config(
            "audio reference must be an audio file path or inline stereo PCM".into(),
        )),
    }
}

fn decode_all_reference_media(
    references: &[H3ReferenceInput],
    target_width: u32,
    target_height: u32,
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
                let (w, h, rgb) = decode_image_source(&r.source)?;
                raw_image_dims.push((w, h));
                slots.push(RawRefSlot::Image { w, h, rgb });
            }
            RefKind::Video => {
                let vid = decode_video_source(
                    &r.source,
                    target_width,
                    target_height,
                    false,
                    r.has_audio.unwrap_or(false),
                    None,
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
                let fitted = fit_within_ratio_and_cover_rgb8(&rgb, w, h, grid_w, grid_h)?;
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
    let resized = fit_cover_center_crop_rgb8(&rgb, w, h, target_w, target_h);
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

fn encode_visual_condition_on_session(
    aux_host: &mut HostAuthorSession,
    ctx: &mut RunCtx<'_>,
    enc_cfg: &H3VaeEncoderConfig,
    enc_dtype: DType,
    ncthw: &[f32],
    num_frames: usize,
    height: u32,
    width: u32,
) -> ModelResult<([usize; 5], Vec<f32>)> {
    let shape = [1usize, 3, num_frames, height as usize, width as usize];
    let env = (enc_cfg, enc_dtype, ncthw, shape);
    let out = aux_host.run_request_with(ctx, 1, &env, |req, (ecfg, dt, buf, sh)| {
        Box::pin(async move {
            encode_h3_vae_condition_f32(
                req,
                VAE_ENCODER_SLOT,
                ecfg,
                buf,
                *sh,
                *dt,
                true,
                Some(CONDITION_POSTERIOR_SEED),
            )
            .await
            .map_err(|e| e.into_author_error("h3_vae_encode_condition"))
        })
    })?;
    Ok((out.1, out.0))
}

fn finish_visual_condition(
    prep: PreparedVisualCondition,
    session: &mut MinimaxH3Session,
    ctx: &mut RunCtx<'_>,
    enc_dtype: DType,
) -> ModelResult<([usize; 5], Vec<f32>)> {
    match prep {
        PreparedVisualCondition::Cached { shape, latents } => Ok((shape, latents)),
        PreparedVisualCondition::PendingEncode {
            key,
            ncthw,
            num_frames,
            height,
            width,
        } => {
            if let Some((shape, latents)) = session.reference_memo.get_if_present(&key) {
                return Ok((shape, latents));
            }
            let enc_cfg = session.video_enc_cfg.clone();
            let (shape, latents) = encode_visual_condition_on_session(
                &mut session.aux_host,
                ctx,
                &enc_cfg,
                enc_dtype,
                &ncthw,
                num_frames,
                height,
                width,
            )?;
            session
                .reference_memo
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

fn encode_audio_condition_on_session(
    aux_host: &mut HostAuthorSession,
    ctx: &mut RunCtx<'_>,
    cfg: &H3AudioVaeConfig,
    left: &[f32],
    right: &[f32],
) -> ModelResult<Vec<f32>> {
    let n_samples = left.len().min(right.len());
    let hop = cfg.hop_length();
    let padded = n_samples.max(hop).div_ceil(hop) * hop;
    let ticks = padded / hop;
    let mut stereo = vec![0.0_f32; 2 * padded];
    stereo[..n_samples].copy_from_slice(&left[..n_samples]);
    stereo[padded..padded + n_samples].copy_from_slice(&right[..n_samples]);
    let mask_f32 = build_causal_attn_mask_f32(ticks);
    let pcm_host = HostTensor::from_f32(&stereo, vec![2, 1, padded])
        .map_err(|e| ModelError::Execution(e.to_string()))?;
    let mask_host = HostTensor::from_f32(&mask_f32, vec![1, 1, ticks, ticks])
        .map_err(|e| ModelError::Execution(e.to_string()))?;

    let env = (cfg, &pcm_host, &mask_host);
    let raw_2ct = aux_host.run_request_with(ctx, 1, &env, |req, (acfg, ph, mh)| {
        Box::pin(async move {
            let pcm_dev = req.import((*ph).clone()).await?;
            let mask_dev = req.import((*mh).clone()).await?;
            let out_dev = req
                .compute(&(&pcm_dev, &mask_dev), |ops, (p, m)| {
                    let sc = ops.slot(H3_AUDIO_VAE_SLOT)?;
                    forward_h3_audio_encode(&sc, acfg, p, m)
                })
                .await?;
            req.readback(&out_dev).await?.to_f32()
        })
    })?;
    Ok(normalize_and_pack_stereo_audio_latents(cfg, &raw_2ct, ticks))
}

fn effective_free_vram_bytes(engine: &Engine) -> u64 {
    let cap = engine.vram_budget_bytes();
    engine.mem_info().map_or(0, |(used, total)| {
        let ceiling = if cap > 0 { total.min(cap) } else { total };
        ceiling.saturating_sub(used)
    })
}

fn decode_audio_stereo_on_session(
    aux_host: &mut HostAuthorSession,
    ctx: &mut RunCtx<'_>,
    cfg: &H3AudioVaeConfig,
    packed_rows_f32: &[f32],
    audio_rows: usize,
    audio_cols: usize,
) -> ModelResult<(Vec<f32>, Vec<f32>)> {
    let ticks = audio_rows / 2;
    if ticks == 0 || audio_cols != cfg.latent_channels {
        return Err(ModelError::Execution(format!(
            "invalid stereo audio latent shape [{audio_rows}, {audio_cols}] (expected [2*T, {}])",
            cfg.latent_channels
        )));
    }
    let denorm_2ct = unpack_and_denormalize_stereo_audio_latents(cfg, packed_rows_f32, ticks);
    let lat_host = HostTensor::from_f32(&denorm_2ct, vec![2, cfg.latent_channels, ticks])
        .map_err(|e| ModelError::Execution(e.to_string()))?;

    let env = (cfg, &lat_host);
    let pcm_f32 = aux_host.run_request_with(ctx, 1, &env, |req, (acfg, lh)| {
        Box::pin(async move {
            let lat_dev = req.import((*lh).clone()).await?;
            let out_dev = req
                .compute(&lat_dev, |ops, lat| {
                    let sc = ops.slot(H3_AUDIO_VAE_SLOT)?;
                    forward_h3_audio_decode(&sc, acfg, lat)
                })
                .await?;
            req.readback(&out_dev).await?.to_f32()
        })
    })?;
    let free_after_audio = effective_free_vram_bytes(aux_host.engine());
    if free_after_audio >= 6 * 1024 * 1024 * 1024 {
        aux_host.drain_for_yield();
    } else {
        aux_host.drain_all_for_release();
    }
    let samples = pcm_f32.len() / 2;
    Ok((pcm_f32[..samples].to_vec(), pcm_f32[samples..2 * samples].to_vec()))
}

/// Shared single-retry driver for streaming tiled H3 video decode:
/// - Never retries on cancellation (`ModelError::Cancelled` or `is_cancelled(&env)`).
/// - On typed VRAM OOM (`is_vram_oom_error`), runs `on_oom_drain_and_relieve`, resets caller state
///   via `on_reset`, aborts & restarts `Mp4StreamWriter` from frame 0, and retries at most once.
#[allow(clippy::too_many_arguments)]
fn retry_streaming_decode_on_typed_oom<E, S, T>(
    env: &mut E,
    is_cancelled: impl Fn(&E) -> bool,
    mp4_cfg: &Mp4StreamWriterConfig,
    mp4_writer_slot: &mut Option<Mp4StreamWriter>,
    state: &mut S,
    mut on_reset: impl FnMut(&mut S),
    mut on_oom_drain_and_relieve: impl FnMut(&mut E, &Error),
    mut attempt: impl FnMut(&mut E, bool, &mut Option<Mp4StreamWriter>, &mut S) -> ModelResult<T>,
) -> ModelResult<T> {
    match attempt(env, false, mp4_writer_slot, state) {
        Ok(v) => Ok(v),
        Err(ModelError::Cancelled) => Err(ModelError::Cancelled),
        Err(ModelError::Strassen(ref err)) if is_vram_oom_error(err) && !is_cancelled(env) => {
            on_oom_drain_and_relieve(env, err);
            on_reset(state);
            drop(mp4_writer_slot.take());
            *mp4_writer_slot = Some(Mp4StreamWriter::start(mp4_cfg.clone()).map_err(|e| {
                ModelError::Execution(format!("Mp4StreamWriter::start retry failed: {e}"))
            })?);
            attempt(env, true, mp4_writer_slot, state)
        }
        Err(other) => Err(other),
    }
}

/// Stream-decode normalized video latents on `aux_host` with canonical `256×256` tiling,
/// preserving `dit_host`'s pinned DiT weights whenever VRAM headroom permits (e.g. 32 GB RTX 5090),
/// and automatically draining + retrying on VRAM OOM (e.g. tight 24 GB / 6 GiB caps).
#[allow(clippy::too_many_arguments)]
fn decode_h3_video_with_canonical_tiling_and_oom_retry<S: Send>(
    session: &mut MinimaxH3Session,
    ctx: &mut RunCtx<'_>,
    dec_dtype: DType,
    z_host_f32: &[f32],
    latent_shape: [usize; 5],
    mp4_cfg: &Mp4StreamWriterConfig,
    mp4_writer_slot: &mut Option<Mp4StreamWriter>,
    state: &mut S,
    on_reset: impl FnMut(&mut S),
    mut on_frames: impl FnMut(&mut S, &mut Mp4StreamWriter, Rgb8FrameChunk) -> crate::Result<()> + Send,
) -> ModelResult<usize> {
    let engine = Arc::clone(session.engine());
    let dec_cfg = session.video_dec_cfg.clone();
    let pix_h = latent_shape[3].saturating_mul(dec_cfg.patch_size_s.max(1));
    let pix_w = latent_shape[4].saturating_mul(dec_cfg.patch_size_s.max(1));

    let query_free = || -> u64 { effective_free_vram_bytes(&engine) };
    let mut free_vram = query_free();
    let plan = select_h3_video_decode_tiling(&dec_cfg, pix_h, pix_w, free_vram);
    let needed_bytes =
        estimate_h3_video_decode_working_set_bytes(&dec_cfg, pix_h, pix_w, plan, free_vram);
    let min_tiled_bytes =
        estimate_h3_video_decode_working_set_bytes(&dec_cfg, pix_h, pix_w, plan, 0);

    if engine.is_cuda() && free_vram > 0 && free_vram < needed_bytes {
        // First release only DiT's activation arena while preserving all 18.4 GiB pinned DiT
        // weights (e.g. after 15s `settle_request_keep_warm` holds a 10.5 GiB arena).
        session.dit_host.drain_for_yield();
        let _ = engine.trim_device_graph_mempool();
        ctx.release_ephemera_on(&engine);
        free_vram = query_free();
        if free_vram < min_tiled_bytes {
            session.dit_host.drain_all_for_release();
            ctx.relieve_vram_for_decode(&engine, min_tiled_bytes, false);
            free_vram = query_free();
        }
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

    let run_attempt = |aux: &mut HostAuthorSession,
                       sc: &mut RunCtx<'_>,
                       free: u64,
                       writer_slot: &mut Option<Mp4StreamWriter>,
                       st: &mut S,
                       cb: &mut dyn FnMut(&mut S, &mut Mp4StreamWriter, Rgb8FrameChunk) -> crate::Result<()>|
     -> ModelResult<usize> {
        let guard_pair = Mutex::new((writer_slot, st, cb));
        let env = (&dec_cfg, z_host_f32, latent_shape, dec_dtype, plan, free, &guard_pair);
        let res = aux.run_request_with(sc, 1, &env, |req, (dcfg, z, sh, dt, sp, fr, pair_mu)| {
            Box::pin(async move {
                decode_h3_vit_video_streaming_rgb8(
                    req,
                    VAE_DECODER_SLOT,
                    dcfg,
                    z,
                    *sh,
                    *dt,
                    *sp,
                    *fr,
                    |chunk| {
                        let mut lock = pair_mu.lock().unwrap_or_else(|e| e.into_inner());
                        let (w_slot, s_ref, f_cb) = &mut *lock;
                        let w = w_slot
                            .as_mut()
                            .expect("mp4_writer initialized before streaming decode");
                        f_cb(s_ref, w, chunk)
                    },
                )
                .await
                .map_err(|e| match e {
                    crate::MinimaxH3Error::Author(err) => err,
                    crate::MinimaxH3Error::Strassen(err) => AuthorError::Strassen(err),
                    other => AuthorError::InvalidOp {
                        op: "h3_vit_video_decode".into(),
                        detail: other.to_string(),
                    },
                })
            })
        });
        let free_after_vae = effective_free_vram_bytes(aux.engine());
        if free_after_vae >= 6 * 1024 * 1024 * 1024 {
            aux.drain_for_yield();
        } else {
            aux.drain_all_for_release();
        }
        res
    };

    let mut retry_env = (session, ctx, free_vram);
    retry_streaming_decode_on_typed_oom(
        &mut retry_env,
        |(_, c, _)| c.is_cancelled(),
        mp4_cfg,
        mp4_writer_slot,
        state,
        on_reset,
        |(sess, c, free_slot), err| {
            tracing::warn!(
                error = %err,
                plan = ?plan,
                "H3ViTDecoder hit VRAM OOM; draining dit_host + relieving VRAM and retrying canonical tiled decode"
            );
            sess.dit_host.drain_all_for_release();
            sess.aux_host.drain_all_for_release();
            c.relieve_vram_for_decode(&engine, min_tiled_bytes, true);
            *free_slot = query_free();
        },
        |(sess, c, free_slot), _is_retry, writer_slot, st| {
            run_attempt(
                &mut sess.aux_host,
                c,
                *free_slot,
                writer_slot,
                st,
                &mut on_frames,
            )
        },
    )
}

fn minimax_h3_request_needs_video_encoder(req: &MinimaxH3Request) -> bool {
    req.first_frame.is_some()
        || req.last_frame.is_some()
        || req.guide_video.is_some()
        || req.references.iter().any(|r| r.kind != RefKind::Audio)
        || req.pickup.as_ref().is_some_and(|p| p.take_video.is_some())
        || req.retake.as_ref().is_some_and(|r| r.source_video.is_some())
}

fn minimax_h3_request_needs_audio_encoder(req: &MinimaxH3Request) -> bool {
    req.guide_video.is_some()
        || req
            .references
            .iter()
            .any(|r| r.kind == RefKind::Audio || (r.kind == RefKind::Video && r.has_audio != Some(false)))
        || req.pickup.as_ref().is_some_and(|p| p.take_video.is_some())
        || req.retake.as_ref().is_some_and(|r| r.source_video.is_some())
}

// ============================================================================
// Standard MiniMax-H3 Live Execution (generate / edit / retake / segment / orbit)
// ============================================================================

/// Completed MiniMax-H3 video output returned by internal executors before emitting onto `RunCtx`.
pub struct MinimaxH3ExecOutput {
    pub mp4_bytes: Vec<u8>,
    pub has_audio: bool,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: u32,
    pub duration_s: f64,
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
            mp4_bytes: Vec::new(),
            has_audio: false,
            width: 0,
            height: 0,
            num_frames: 0,
            fps: 0,
            duration_s: 0.0,
            av_context_safetensors: None,
            av_context_provenance: None,
            effective_prompt: String::new(),
            plate_mode: None,
            plate_adapter: None,
            turbo: false,
            steps: 0,
            seed: 0,
            adapter_names: Vec::new(),
            peak_vram_bytes,
            warnings: Vec::new(),
            upscale_resolution: None,
            upscale_strength: None,
            follower_completed: true,
        }
    }
}

fn check_mux(
    summary: &strassen_media::mux::Mp4WriteSummary,
    frames: usize,
    audio: bool,
) -> ModelResult<()> {
    if frames == 0
        || summary.frames_written != frames
        || summary.has_audio != audio
        || (audio && summary.audio_samples_written == 0)
    {
        return Err(ModelError::Execution(format!(
            "incomplete H3 mux: wrote {}/{} frames and {} audio samples (audio expected: {audio})",
            summary.frames_written, frames, summary.audio_samples_written
        )));
    }
    Ok(())
}

fn resolve_work_dir(ctx: &RunCtx<'_>) -> Result<(PathBuf, Option<tempfile::TempDir>)> {
    if let Some(dir) = ctx.work_dir() {
        fs::create_dir_all(dir)?;
        Ok((dir.to_path_buf(), None))
    } else {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().to_path_buf();
        Ok((path, Some(tmp)))
    }
}

/// Execute a standard MiniMax-H3 request against a resident [`MinimaxH3Session`] + [`RunCtx`].
pub fn execute_minimax_h3_on_session(
    session: &mut MinimaxH3Session,
    ctx: &mut RunCtx<'_>,
    req: &MinimaxH3Request,
) -> ModelResult<MinimaxH3ExecOutput> {
    if ctx.is_cancelled() {
        return Err(ModelError::Cancelled);
    }

    let trunk = req.target_trunk();
    let mut checkpoints = select_minimax_h3_checkpoints_from_weights(ctx.weights(), trunk);
    let has_explicit_plate_lora = req.plate.is_some_and(|mode| {
        req.loras
            .iter()
            .any(|lora| lora.kind == H3AdapterKind::Plate(mode))
    });
    checkpoints.plate_lora =
        resolve_h3_plate_lora_from_weights(ctx.weights(), req.plate, has_explicit_plate_lora)?;

    let primary_ck = checkpoints.primary.as_ref().ok_or_else(|| {
        ModelError::Weights("MiniMax-H3 GPU invoke missing primary DiT checkpoint".into())
    })?;
    let (trunk_name, effective_trunk) = resolve_effective_trunk(primary_ck, trunk);
    let (vae_ck, vae_comp_name, audio_vae_ck) = resolve_minimax_h3_vaes(&checkpoints, true)?;

    let pdd8_sha = checkpoints
        .pdd8_checkpoint
        .as_ref()
        .map(|ck| ck.id().sha256.as_str());
    let plate = match (req.plate, checkpoints.plate_lora.as_deref()) {
        (Some(mode), Some(checkpoint)) => Some(BoundH3Plate {
            mode,
            checkpoint,
            primary: primary_ck,
        }),
        (Some(mode), None)
            if req
                .loras
                .iter()
                .any(|lora| lora.kind == H3AdapterKind::Plate(mode)) =>
        {
            None
        }
        (Some(mode), None) => {
            return Err(ModelError::Weights(format!(
                "missing H3 edit adapter for {}",
                mode.as_str()
            )));
        }
        (None, _) => None,
    };

    let plate_sha = plate.map(|p| p.checkpoint.id().sha256.as_str());
    let requested_adapters = minimax_h3_adapter_keys(
        effective_trunk,
        pdd8_sha,
        checkpoints.pdd8_overlay_bytes.as_deref(),
        plate_sha,
        req,
    );
    ensure_h3_turbo_overlay_present(
        req,
        checkpoints.pdd8_overlay_bytes.is_some(),
        checkpoints.pdd8_checkpoint.is_some(),
    )?;

    // Hot-swap runtime adapters / PDD-8 Turbo in-place via native GPU `lora_bake_int8_hadamard`
    // without reloading base weights!
    if !session.adapters_initialized
        || session.active_turbo != req.turbo
        || session.active_adapters != requested_adapters
    {
        let t_swap = Instant::now();
        let (extracted_pdd8_bytes, extracted_adaln_layout) = if req.turbo
            && checkpoints.pdd8_overlay_bytes.is_none()
            && let Some(ref pdd8_ck) = checkpoints.pdd8_checkpoint
        {
            let (bytes, layout) = extract_pdd8_component_safetensors(pdd8_ck, effective_trunk)?;
            (Some(bytes), layout)
        } else {
            (None, None)
        };
        let effective_pdd8_bytes = checkpoints
            .pdd8_overlay_bytes
            .as_deref()
            .or(extracted_pdd8_bytes.as_deref());
        let mut built = build_h3_adapter_stack_for_trunk(
            req,
            effective_trunk,
            Some(&session.model_cfg),
            effective_pdd8_bytes,
            None,
            extracted_adaln_layout,
            plate,
        )?;
        if !req.turbo && built.adaln_tables.is_none() {
            built.adaln_tables =
                load_base_adaln_tables_from_checkpoint(primary_ck, trunk_name, &session.model_cfg)?;
        } else if req.turbo && built.adaln_tables.is_none() {
            built.adaln_tables =
                load_side_file_adaln_tables(primary_ck, trunk_name, "turbo", &session.model_cfg)?;
        }
        if let Some(ref set) = built.lora_set
            && set.has_dora()
        {
            return Err(ModelError::Strassen(Error::Unsupported(
                "runtime MiniMax-H3 adapter contains DoRA magnitude requiring offline weight baking"
                    .into(),
            )));
        }
        session.apply_adapter_overlay(built.lora_set.clone())?;
        session.adapters = CachedH3Adapters::from_built(built);
        session.active_turbo = req.turbo;
        session.active_adapters = requested_adapters.clone();
        session.adapters_initialized = true;
        tracing::info!(
            turbo = req.turbo,
            adapters = requested_adapters.len(),
            swap_ms = format_args!("{:.2}", t_swap.elapsed().as_secs_f64() * 1000.0),
            "MiniMax-H3 hot-swapped runtime adapters/PDD-8 on warm HostAuthorSession (0 base reload)"
        );
    }

    let mut eff_req = req.clone();
    eff_req.profile = ctx.profile();
    eff_req.attention_backend = ctx.attention_backend().or(req.attention_backend);

    let engine = Arc::clone(session.engine());
    let cfg = session.model_cfg.clone();
    let ulysses = ctx.ulysses().cloned();

    // Multi-GPU Ulysses follower path: receive broadcast plan & participate cleanly in SP denoise.
    if let Some(ref u) = ulysses
        && u.is_follower()
    {
        let raw = u.broadcast_host_bytes(&engine, None)?;
        let (mut plan, mut clip_rows, schedule, hidden_states_bf16) =
            unpack_h3_broadcast_packet(&raw)?;
        let built_adapters = session.adapters.to_built();
        let adaln_source = session.resolve_adaln_source(
            ctx,
            built_adapters.adaln_tables,
            built_adapters.adaln_layout,
            &plan,
            &schedule,
        )?;
        let attn_policy = eff_req.resolve_attention_policy(engine.arch())?;
        let clips_opt = clip_rows.releases().then_some(&mut clip_rows);
        let outlier = session.outlier_key_blocks.clone();
        let _ = denoise_h3_ref2va_on_session(
            &mut session.dit_host,
            &mut session.aux_host,
            ctx,
            &cfg,
            &mut plan,
            clips_opt,
            &schedule,
            &hidden_states_bf16,
            built_adapters.pdd8_heads.as_deref(),
            &adaln_source,
            &attn_policy,
            &outlier,
            Some(u),
            false,
        )?;
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
        let peak_vram_bytes = engine.mem_info().map_or(0, |(used, _)| used);
        return Ok(MinimaxH3ExecOutput::follower_completed(peak_vram_bytes));
    }

    let plate_adapter = plate
        .map(|p| p.receipt(session.adapters.lora_set.as_deref()))
        .transpose()?;

    // Lazily mount conditioning encoders ONLY when requested.
    let video_enc_dtype = if minimax_h3_request_needs_video_encoder(&eff_req) {
        Some(session.ensure_video_encoder(vae_ck, vae_comp_name)?)
    } else {
        None
    };
    if minimax_h3_request_needs_audio_encoder(&eff_req)
        && let Some(ck) = audio_vae_ck
    {
        session.ensure_audio_vae(ck, "pre_denoise")?;
    }

    // Lazily load `SteppeH3VideoPipeline` ONLY when Steppe upscaling is requested.
    let steppe_pipeline = if eff_req.steppe_upscale.is_some() {
        let steppe_ck = checkpoints.latent_upscaler.as_ref().ok_or_else(|| {
            ModelError::Weights(
                "Steppe-H3-Video upscaling requested, but no `latent_upscaler` checkpoint containing `steppe-h3-video` weights is loaded".into(),
            )
        })?;
        let steppe_comp_name = ["upscaler", "transformer", "latent_upscaler", "model"]
            .into_iter()
            .find(|name| {
                steppe_ck
                    .header()
                    .component(name)
                    .is_some_and(looks_like_steppe_h3_video_component)
            })
            .map(str::to_owned)
            .or_else(|| {
                steppe_ck
                    .header()
                    .components()
                    .iter()
                    .find(|c| looks_like_steppe_h3_video_component(c))
                    .map(|c| c.name.clone())
            })
            .ok_or_else(|| {
                ModelError::Weights(
                    "loaded `latent_upscaler` checkpoint does not contain a `steppe-h3-video` component".into(),
                )
            })?;
        let steppe_comp = steppe_ck
            .component(&steppe_comp_name)
            .map_err(|e| ModelError::Weights(e.to_string()))?;
        let steppe_cfg = SteppeH3VideoConfig::from_component(steppe_comp).map_err(|e| {
            ModelError::InvalidInput(format!("SteppeH3VideoConfig::from_component failed: {e}"))
        })?;
        Some(
            SteppeH3VideoPipeline::load_from_checkpoint(
                Arc::clone(&engine),
                Arc::clone(steppe_ck),
                &steppe_comp_name,
                steppe_cfg,
            )
            .map_err(|e| ModelError::Execution(format!("SteppeH3VideoPipeline load failed: {e}")))?,
        )
    } else {
        None
    };

    let (work_dir, _tmp_dir) = resolve_work_dir(ctx)?;
    let v_channels = cfg.in_channels as usize;
    let a_channels = cfg.audio_in_channels as usize;
    let text_dim = cfg.text_dim as usize;
    let patch_u32 = [
        cfg.patch_size[0] as u32,
        cfg.patch_size[1] as u32,
        cfg.patch_size[2] as u32,
    ];

    // 1. Decode public references, keyframe anchors, and retake window plan.
    let default_ref_short_edge = match eff_req.profile {
        InferenceProfile::Quality | InferenceProfile::Exact => H3_REFERENCE_IMAGE_SHORT_EDGE,
        _ => H3_DEFAULT_REF_IMAGE_SHORT_EDGE,
    };
    let decoded_refs = decode_all_reference_media(
        &eff_req.references,
        eff_req.width,
        eff_req.height,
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

    struct RetakeExecutionPlan {
        plan: RetakePlan,
        source: DecodedRefMedia,
        prefix_frames: u32,
        replacement_frames: u32,
        sample_frames: u32,
    }
    let retake_exec: Option<RetakeExecutionPlan> = if let Some(ref retake) = eff_req.retake {
        let start_f = (retake.start_s * f64::from(H3_FPS)).round() as u32;
        let end_f = (retake.end_s * f64::from(H3_FPS)).round() as u32;
        if let Some(ref src_vid) = retake.source_video {
            let source =
                decode_video_source(src_vid, eff_req.width, eff_req.height, true, true, None)?;
            let total_f = source.num_frames as u32;
            if start_f >= total_f {
                return Err(ModelError::InvalidInput(format!(
                    "invalid retake window: start {:.2}s (frame {start_f}) is at or past source video end ({total_f} frames at {H3_FPS} fps)",
                    retake.start_s
                )));
            }
            let plan = RetakePlan::plan(start_f, end_f, total_f, false, None)
                .map_err(|e| ModelError::InvalidInput(format!("invalid retake window: {e}")))?;
            if plan.lengths.len() > 1 {
                return Err(ModelError::InvalidInput(format!(
                    "minimax-h3 single-pass retake window [{:.2}s, {:.2}s] ({} frames) exceeds single-pass ceiling ({H3_MAX_FRAMES} frames)",
                    retake.start_s,
                    retake.end_s,
                    plan.end.saturating_sub(plan.start)
                )));
            }
            let prefix_frames = eff_req
                .continuation
                .as_ref()
                .map_or(RETAKE_PREFIX_FRAMES, |c| c.carry_frames);
            let replacement_frames = plan.end.saturating_sub(plan.start).max(1);
            let suffix_frames = if plan.suffix { RETAKE_SUFFIX_FRAMES } else { 0 };
            let raw_sample = align_num_frames(prefix_frames + replacement_frames + suffix_frames)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            if raw_sample > H3_MAX_FRAMES {
                return Err(ModelError::InvalidInput(format!(
                    "minimax-h3 single-pass retake requires {raw_sample} frames, exceeding the {H3_MAX_FRAMES}-frame ({H3_MAX_DURATION_S} s) single-pass ceiling"
                )));
            }
            let sample_frames = raw_sample.max(H3_MIN_FRAMES);
            if decoded_last.is_none()
                && let Some(anchor_f) = plan.last_frame_anchor
                && source.num_frames > 0
            {
                let idx = (anchor_f as usize).saturating_sub(1).min(source.num_frames - 1);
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
                prefix_frames,
                replacement_frames,
                sample_frames,
            })
        } else {
            let total_f = end_f.max(eff_req.num_frames).max(start_f + 40);
            let _ = RetakePlan::plan(start_f, end_f, total_f, true, None)
                .map_err(|e| ModelError::InvalidInput(format!("invalid retake window: {e}")))?;
            None
        }
    } else {
        None
    };

    // Build Qwen3-VL `TextEncodeRequest` (plate `guide_video` is NEVER sent to Qwen3-VL).
    let mut llm_refs: Vec<TextEncodeRefMedia> = Vec::with_capacity(decoded_refs.len() + 2);
    for dr in &decoded_refs {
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
                llm_refs.push(TextEncodeRefMedia::Video(make_text_encode_video_clip(
                    frames,
                    dr.audio_stereo.is_some(),
                    Some(dr.fps),
                    H3_QWEN_VIDEO_SAMPLE_FPS,
                    H3_QWEN_TEMPORAL_PATCH_SIZE,
                )));
            }
            RefKind::Audio => {
                if dr.audio_stereo.is_none() {
                    return Err(ModelError::InvalidInput(
                        "audio reference decoded with no audio samples".into(),
                    ));
                }
                llm_refs.push(TextEncodeRefMedia::Audio);
            }
        }
    }
    let qwen_mode = eff_req.qwen3vl_mode_str();
    if qwen_mode == "fl2va" {
        if let Some(ref img) = decoded_first {
            llm_refs.push(TextEncodeRefMedia::Image(img.clone()));
        }
        if let Some(ref img) = decoded_last {
            llm_refs.push(TextEncodeRefMedia::Image(img.clone()));
        }
    }
    let text_req = build_minimax_h3_qwen3vl_text_request(
        eff_req.effective_prompt.clone(),
        qwen_mode,
        llm_refs,
        Some(text_dim),
    );

    // 2. Overlap Qwen3-VL text encoding with CPU media decode, `H3ReferenceMemo`, & RGB norm.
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
    struct PreparedConditioningMedia {
        carried_context: Option<AVContext>,
        carried_video: Option<PreparedContextVideo>,
        suffix_context: Option<AVContext>,
        suffix_video: Option<PreparedContextVideo>,
        refs: Vec<PreparedRefItem>,
        guide: Option<PreparedGuideMedia>,
        first_frame: Option<PreparedVisualCondition>,
        last_frame: Option<PreparedVisualCondition>,
        effective_num_frames: u32,
    }

    let initial_effective_frames = retake_exec
        .as_ref()
        .map_or(eff_req.num_frames, |r| r.sample_frames);
    let has_media_prep = !decoded_refs.is_empty()
        || decoded_first.is_some()
        || decoded_last.is_some()
        || (eff_req.guide_video.is_some() && eff_req.retake.is_none())
        || eff_req.continuation.is_some()
        || eff_req.pickup.as_ref().is_some_and(|p| p.take_video.is_some())
        || retake_exec.is_some()
        || eff_req.retake.as_ref().is_some_and(|r| r.suffix_context.is_some());

    let memo_stats_before = session.reference_memo.stats();
    let enc_dtype = video_enc_dtype.unwrap_or(DType::Bf16);
    let is_cuda = engine.is_cuda();
    let vae_id_str = session.vae_identity.clone();

    let ((text_out, token_tags), prep_media) = if !has_media_prep {
        let te_pair = ctx.encode_text_with_tags_staged(&text_req)?;
        (
            te_pair,
            PreparedConditioningMedia {
                carried_context: None,
                carried_video: None,
                suffix_context: None,
                suffix_video: None,
                refs: Vec::new(),
                guide: None,
                first_frame: None,
                last_frame: None,
                effective_num_frames: initial_effective_frames,
            },
        )
    } else {
        let (te_svc, sink_ref) = ctx.text_encoder_and_sink_mut();
        let sink_mu = Mutex::new(sink_ref);
        let memo_ref = &mut session.reference_memo;
        let (te_res, media_res) = std::thread::scope(|scope| {
            let te_handle = scope.spawn(|| {
                te_svc.encode_with_tags_and_stage(&text_req, &mut |stage| {
                    if let Ok(mut s) = sink_mu.lock() {
                        s.on_stage(stage);
                    }
                })
            });

            if !decoded_refs.is_empty()
                && let Ok(mut s) = sink_mu.lock()
            {
                s.on_stage("encoding reference images");
            }

            let media_res: Result<PreparedConditioningMedia> = (|| {
                let guide_frame_cap =
                    H3GuideWindow::resolve(eff_req.num_frames, None, false).target_frames as usize;
                let decoded_guide = match eff_req.guide_video.as_ref() {
                    Some(src) if eff_req.retake.is_none() => Some(decode_video_source(
                        src,
                        eff_req.width,
                        eff_req.height,
                        true,
                        true,
                        Some(guide_frame_cap),
                    )?),
                    _ => None,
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

                let mid_shot_pickup_fallback = eff_req.continuation.is_some()
                    && eff_req
                        .pickup
                        .as_ref()
                        .and_then(|p| {
                            p.take_video
                                .as_ref()
                                .and_then(MediaSource::probe_video_24fps_frame_count)
                                .map(|(total_24, exact)| {
                                    if exact {
                                        (p.out_frame as usize) < total_24
                                    } else {
                                        (p.out_frame as usize) + 1 < total_24
                                    }
                                })
                        })
                        .unwrap_or(false);

                let (carried_context, carried_video) = if let Some(cont) = eff_req
                    .continuation
                    .as_ref()
                    .filter(|_| !mid_shot_pickup_fallback)
                {
                    let bytes = read_media_raw_bytes(&cont.source)?;
                    let ctx_v3 = AVContext::decode_safetensors(&bytes)
                        .map_err(|e| Error::Config(format!("invalid AVContext v3: {e}")))?;
                    (Some(ctx_v3), None)
                } else if let Some(ref rexec) = retake_exec {
                    let p_end = rexec.plan.start as usize;
                    let p_start = p_end.saturating_sub(rexec.prefix_frames as usize);
                    let carry_n = p_end - p_start;
                    let fb = (rexec.source.width as usize) * (rexec.source.height as usize) * 3;
                    let visual = prepare_visual_condition_cpu(
                        memo_ref,
                        &vae_id_str,
                        is_cuda,
                        enc_dtype,
                        &rexec.source.rgb_frames[p_start * fb..p_end * fb],
                        carry_n,
                        rexec.source.height,
                        rexec.source.width,
                        v_channels,
                    )?;
                    let audio_pcm = rexec.source.audio_stereo.as_ref().map(|(l, r)| {
                        let end_sample = ((p_end as f64 / f64::from(H3_FPS))
                            * f64::from(H3_AUDIO_SAMPLING_RATE))
                        .round() as isize;
                        extract_context_audio_window_1s(
                            l,
                            r,
                            end_sample - H3_AUDIO_SAMPLING_RATE as isize,
                        )
                    });
                    (
                        None,
                        Some(PreparedContextVideo {
                            visual,
                            audio_pcm,
                            provenance: "retake_prefix",
                        }),
                    )
                } else if let Some((pick, take_video)) = eff_req
                    .pickup
                    .as_ref()
                    .and_then(|p| p.take_video.as_ref().map(|v| (p, v)))
                {
                    let decoded = decode_video_source(
                        take_video,
                        eff_req.width,
                        eff_req.height,
                        true,
                        true,
                        None,
                    )?;
                    let end = (pick.out_frame as usize).min(decoded.num_frames);
                    if end == 0 {
                        return Err(Error::Config(
                            "minimax-h3 pickup take decoded 0 frames before `out_frame`".into(),
                        ));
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
                        memo_ref,
                        &vae_id_str,
                        is_cuda,
                        enc_dtype,
                        &carried_rgb,
                        carry_n,
                        decoded.height,
                        decoded.width,
                        v_channels,
                    )?;
                    let audio_pcm = decoded.audio_stereo.as_ref().map(|(l, r)| {
                        let end_sample = ((end as f64 / f64::from(H3_FPS))
                            * f64::from(H3_AUDIO_SAMPLING_RATE))
                        .round() as isize;
                        extract_context_audio_window_1s(
                            l,
                            r,
                            end_sample - H3_AUDIO_SAMPLING_RATE as isize,
                        )
                    });
                    (
                        None,
                        Some(PreparedContextVideo {
                            visual,
                            audio_pcm,
                            provenance: "pickup_video",
                        }),
                    )
                } else {
                    (None, None)
                };

                let (suffix_context, suffix_video) = match eff_req
                    .retake
                    .as_ref()
                    .and_then(|r| r.suffix_context.as_ref())
                {
                    Some(src) => {
                        let bytes = read_media_raw_bytes(src)?;
                        let suf_v3 = AVContext::decode_safetensors(&bytes).map_err(|e| {
                            Error::Config(format!("invalid retake suffix AVContext v3: {e}"))
                        })?;
                        (Some(suf_v3), None)
                    }
                    None => {
                        if let Some(ref rexec) = retake_exec
                            && rexec.plan.suffix
                            && (rexec.plan.end as usize) + (RETAKE_SUFFIX_FRAMES as usize)
                                <= rexec.source.num_frames
                        {
                            let s_start = rexec.plan.end as usize;
                            let s_end = s_start + (RETAKE_SUFFIX_FRAMES as usize);
                            let fb =
                                (rexec.source.width as usize) * (rexec.source.height as usize) * 3;
                            let visual = prepare_visual_condition_cpu(
                                memo_ref,
                                &vae_id_str,
                                is_cuda,
                                enc_dtype,
                                &rexec.source.rgb_frames[s_start * fb..s_end * fb],
                                RETAKE_SUFFIX_FRAMES as usize,
                                rexec.source.height,
                                rexec.source.width,
                                v_channels,
                            )?;
                            let audio_pcm = rexec.source.audio_stereo.as_ref().map(|(l, r)| {
                                let start_sample = ((s_start as f64 / f64::from(H3_FPS))
                                    * f64::from(H3_AUDIO_SAMPLING_RATE))
                                .round() as isize;
                                extract_context_audio_window_1s(l, r, start_sample)
                            });
                            (
                                None,
                                Some(PreparedContextVideo {
                                    visual,
                                    audio_pcm,
                                    provenance: "retake_suffix",
                                }),
                            )
                        } else {
                            (None, None)
                        }
                    }
                };

                let mut refs = Vec::with_capacity(decoded_refs.len());
                for dr in &decoded_refs {
                    let visual = match dr.kind {
                        RefKind::Image => Some(prepare_visual_condition_cpu(
                            memo_ref,
                            &vae_id_str,
                            is_cuda,
                            enc_dtype,
                            &dr.rgb_frames,
                            1,
                            dr.height,
                            dr.width,
                            v_channels,
                        )?),
                        RefKind::Video => Some(prepare_visual_condition_cpu(
                            memo_ref,
                            &vae_id_str,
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
                        memo_ref,
                        &vae_id_str,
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
                        memo_ref,
                        &vae_id_str,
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
                        memo_ref,
                        &vae_id_str,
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

                Ok(PreparedConditioningMedia {
                    carried_context,
                    carried_video,
                    suffix_context,
                    suffix_video,
                    refs,
                    guide,
                    first_frame,
                    last_frame,
                    effective_num_frames,
                })
            })();

            let te_res = match te_handle.join() {
                Ok(res) => res,
                Err(_) => Err(ModelError::TextEncoder(
                    "MiniMax-H3 Qwen3-VL text-encoder thread panicked".into(),
                )),
            };
            (te_res, media_res)
        });
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
        (te_res?, media_res?)
    };

    if ctx.is_cancelled() {
        return Err(ModelError::Cancelled);
    }

    let hidden_states_bf16 = text_out.to_bf16_bytes();
    if ctx.tap_enabled() {
        let hs_f32 = text_out.to_f32_vec();
        ctx.tap(
            TAP_TEXT_HIDDEN,
            TapSample::from_f32_slice(TAP_TEXT_HIDDEN, None, text_out.shape.clone(), "F32", &hs_f32),
        );
    }

    let effective_num_frames = prep_media.effective_num_frames;
    let plate_num_frames = prep_media.guide.as_ref().map(|g| g.num_frames);

    // 3. Finalize any uncached visual/audio VAE conditioning encodes on `aux_host`, then drain `aux_host`.
    let audio_cfg = session.audio_cfg.clone();
    let finalize_context_video =
        |ctx_vid: PreparedContextVideo, sess: &mut MinimaxH3Session, sc: &mut RunCtx<'_>| -> ModelResult<AVContext> {
            let (v_shape, v_lat) = finish_visual_condition(ctx_vid.visual, sess, sc, enc_dtype)?;
            let carried_audio = if let Some((ref l, ref r)) = ctx_vid.audio_pcm {
                let raw = encode_audio_condition_on_session(&mut sess.aux_host, sc, &audio_cfg, l, r)?;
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
            .map_err(|e| ModelError::InvalidInput(format!("build {} AVContext: {e}", ctx_vid.provenance)))
        };

    let carried_context = if let Some(ctx_v3) = prep_media.carried_context {
        Some(ctx_v3)
    } else if let Some(ctx_vid) = prep_media.carried_video {
        Some(finalize_context_video(ctx_vid, session, ctx)?)
    } else {
        None
    };
    let suffix_context = if let Some(suf_v3) = prep_media.suffix_context {
        Some(suf_v3)
    } else if let Some(suf_vid) = prep_media.suffix_video {
        Some(finalize_context_video(suf_vid, session, ctx)?)
    } else {
        None
    };

    let mut ref_entries: Vec<RefLayoutEntry> = Vec::new();
    let mut owned_vis_conds: Vec<([usize; 5], Vec<f32>)> = Vec::new();
    let mut owned_aud_conds: Vec<Vec<f32>> = Vec::new();

    for (dr, prep_ref) in decoded_refs.iter().zip(prep_media.refs) {
        let aud_rows_vec = if let Some((ref l, ref r)) = dr.audio_stereo {
            Some(encode_audio_condition_on_session(
                &mut session.aux_host,
                ctx,
                &audio_cfg,
                l,
                r,
            )?)
        } else {
            None
        };
        let audio_rows = aud_rows_vec.as_ref().map_or(0, |v| v.len() / a_channels);

        match prep_ref.kind {
            RefKind::Image => {
                let (shape, latents) = finish_visual_condition(
                    prep_ref.visual.expect("image ref visual"),
                    session,
                    ctx,
                    enc_dtype,
                )?;
                ref_entries.push(RefLayoutEntry::image(shape[3] as u32, shape[4] as u32));
                owned_vis_conds.push((shape, latents));
            }
            RefKind::Video => {
                let (shape, latents) = finish_visual_condition(
                    prep_ref.visual.expect("video ref visual"),
                    session,
                    ctx,
                    enc_dtype,
                )?;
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
                    ModelError::InvalidInput("audio reference decoded with no audio samples".into())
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

    struct EncodedGuide {
        shape: [usize; 5],
        video: Vec<f32>,
        audio: Option<Vec<f32>>,
    }
    let owned_guide: Option<EncodedGuide> = if let Some(g) = prep_media.guide {
        let (g_shape, g_lat) = finish_visual_condition(g.visual, session, ctx, enc_dtype)?;
        let g_aud = if let Some((ref l, ref r)) = g.audio_pcm {
            let enc = encode_audio_condition_on_session(&mut session.aux_host, ctx, &audio_cfg, l, r)?;
            Some(trim_stereo_audio_latent_ticks(
                enc,
                a_channels,
                g.audio_target_ticks,
            ))
        } else {
            None
        };
        Some(EncodedGuide {
            shape: g_shape,
            video: g_lat,
            audio: g_aud,
        })
    } else {
        None
    };

    let mut owned_anchors: Vec<([usize; 5], Vec<f32>, KeyframeAnchor)> = Vec::new();
    if let Some(prep_first) = prep_media.first_frame {
        let (shape, lat) = finish_visual_condition(prep_first, session, ctx, enc_dtype)?;
        owned_anchors.push((shape, lat, KeyframeAnchor::First));
    }
    if let Some(prep_last) = prep_media.last_frame {
        let (shape, lat) = finish_visual_condition(prep_last, session, ctx, enc_dtype)?;
        owned_anchors.push((shape, lat, KeyframeAnchor::Last));
    }
    if !owned_anchors.is_empty() || owned_guide.is_some() || !ref_entries.is_empty() {
        session.aux_host.drain_all_for_release();
    }

    let (h1, m1) = session.reference_memo.stats();
    let req_hits = h1.saturating_sub(memo_stats_before.0);
    let req_misses = m1.saturating_sub(memo_stats_before.1);
    if req_hits + req_misses > 0 {
        tracing::info!(
            hits = req_hits,
            misses = req_misses,
            "MiniMax-H3 ReferenceMemo visual conditioning summary"
        );
    }

    // 4. Assemble `Ref2VaPackedPlan` with exact 5-stage RNG order.
    let mut plan = Ref2VaPackedPlan::build(
        &token_tags,
        &ref_entries,
        eff_req.width,
        eff_req.height,
        effective_num_frames,
        patch_u32,
        cfg.video_patch_dim() as usize,
        a_channels,
    )
    .map_err(|e| ModelError::InvalidInput(format!("Ref2VaPackedPlan::build failed: {e}")))?;

    let vis_views: Vec<VisualConditionLatent<'_>> = owned_vis_conds
        .iter()
        .map(|(shape, data)| VisualConditionLatent {
            shape: *shape,
            data: data.as_slice(),
        })
        .collect();
    let aud_views: Vec<&[f32]> = owned_aud_conds.iter().map(Vec::as_slice).collect();
    let guide_view = owned_guide.as_ref().map(|g| GuideLatentInput {
        video: VisualConditionLatent {
            shape: g.shape,
            data: g.video.as_slice(),
        },
        audio_rows: g.audio.as_deref(),
    });
    let anchor_views: Vec<AnchorLatentInput<'_>> = owned_anchors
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
    .map_err(|e| ModelError::InvalidInput(format!("pack_ref2va_noised_latents failed: {e}")))?;

    if guide_rows > 0 {
        plan.unprotect_guide(anchor_rows, guide_rows)
            .map_err(|e| ModelError::InvalidInput(format!("unprotect_guide failed: {e}")))?;
    }
    if let Some(ref ctx_v3) = carried_context {
        align_context_rows(
            &mut plan,
            ctx_v3,
            patch_u32,
            suffix_context.as_ref(),
            effective_num_frames,
        )
        .map_err(|e| ModelError::InvalidInput(format!("align_context_rows failed: {e}")))?;
        unprotect_carried(&mut plan, ctx_v3, patch_u32, suffix_context.as_ref())
            .map_err(|e| ModelError::InvalidInput(format!("unprotect_carried failed: {e}")))?;
    }

    let mut clip_rows = ClipRows::new(&plan, &ref_entries, guide_rows + anchor_rows)
        .map_err(|e| ModelError::InvalidInput(format!("ClipRows::new failed: {e}")))?;
    if clip_rows.releases() {
        clip_rows
            .thin(&mut plan)
            .map_err(|e| ModelError::InvalidInput(format!("ClipRows::thin failed: {e}")))?;
    }

    let schedule = H3DualSchedule::build(eff_req.steps, eff_req.turbo)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    plan.build_timestep_plan(&schedule)
        .map_err(|e| ModelError::InvalidInput(format!("build_timestep_plan failed: {e}")))?;

    let built_adapters = session.adapters.to_built();
    let adapter_names = built_adapters.applied_names;
    let pdd8_manifest_sha256 = built_adapters.pdd8_manifest_sha256;

    // 5. Resolve AdaLN modulation tables (pruned side tables or hoisted PrecomputedAdalnTables).
    let adaln_source = session.resolve_adaln_source(
        ctx,
        built_adapters.adaln_tables,
        built_adapters.adaln_layout,
        &plan,
        &schedule,
    )?;

    // 6. Execute 50-block DiT denoising on `dit_host` (with optional multi-GPU Ulysses broadcast).
    ctx.set_stage("denoising");
    let attn_policy = eff_req.resolve_attention_policy(engine.arch())?;
    if let Some(ref u) = ulysses
        && u.is_distributed()
    {
        let pkt = pack_h3_broadcast_packet(&plan, &clip_rows, &schedule, &hidden_states_bf16)?;
        let _ = u.broadcast_host_bytes(&engine, Some(&pkt))?;
    }

    let outlier = session.outlier_key_blocks.clone();
    let clips_opt = clip_rows.releases().then_some(&mut clip_rows);
    let denoise_out = denoise_h3_ref2va_on_session(
        &mut session.dit_host,
        &mut session.aux_host,
        ctx,
        &cfg,
        &mut plan,
        clips_opt,
        &schedule,
        &hidden_states_bf16,
        built_adapters.pdd8_heads.as_deref(),
        &adaln_source,
        &attn_policy,
        &outlier,
        ulysses.as_ref().filter(|u| u.is_distributed()),
        true,
    )?
    .ok_or_else(|| ModelError::Execution("MiniMax-H3 rank 0 denoise returned None".into()))?;

    if ctx.is_cancelled() {
        return Err(ModelError::Cancelled);
    }

    let target_video_packed_f32 = denoise_out.target_video_f32;
    let target_audio_packed_f32 = denoise_out.target_audio_f32;
    let target_audio_rows = denoise_out.target_audio_rows;
    let target_audio_cols = denoise_out.target_audio_cols;

    if ctx.tap_enabled() {
        ctx.tap(
            TAP_LATENT_FINAL,
            TapSample::from_f32_slice(
                TAP_LATENT_FINAL,
                None,
                vec![target_video_packed_f32.len()],
                "F32",
                &target_video_packed_f32,
            ),
        );
        ctx.tap(
            TAP_AUDIO_LATENT_FINAL,
            TapSample::from_f32_slice(
                TAP_AUDIO_LATENT_FINAL,
                None,
                vec![target_audio_rows, target_audio_cols],
                "F32",
                &target_audio_packed_f32,
            ),
        );
    }

    let f_lat = video_latent_num_frames(effective_num_frames)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))? as usize;
    let h_lat = (eff_req.height / H3_VAE_SPATIAL_COMPRESSION) as usize;
    let w_lat = (eff_req.width / H3_VAE_SPATIAL_COMPRESSION) as usize;
    let video_ncthw_f32 =
        unpatchify_video_latents(&target_video_packed_f32, v_channels, f_lat, h_lat, w_lat)
            .map_err(|e| ModelError::Execution(format!("unpatchify_video_latents failed: {e}")))?;

    let low_vram_budget = engine.vram_budget_bytes() > 0
        && engine.vram_budget_bytes() <= H3_LOW_VRAM_BUDGET_BYTES;
    if eff_req.steppe_upscale.is_some() || low_vram_budget {
        session.dit_host.drain_all_for_release();
        engine.release_ephemeral_buffers();
    }

    // 7. Decode 32 kHz stereo audio (`H3AudioVae` strict FP32 on `aux_host`).
    ctx.set_stage_phase("decoding", "peak_decode");
    let (audio_left, audio_right) = if let Some(ck) = audio_vae_ck {
        session.ensure_audio_vae(ck, "post_denoise")?;
        decode_audio_stereo_on_session(
            &mut session.aux_host,
            ctx,
            &audio_cfg,
            &target_audio_packed_f32,
            target_audio_rows,
            target_audio_cols,
        )?
    } else {
        return Err(ModelError::Weights(
            "MiniMax-H3 Audio VAE is missing; refusing silent zero-audio fallback".into(),
        ));
    };

    if ctx.tap_enabled() {
        let n = audio_left.len().min(audio_right.len()).min(4096);
        let mut wav_probe = Vec::with_capacity(n * 2);
        wav_probe.extend_from_slice(&audio_left[..n]);
        wav_probe.extend_from_slice(&audio_right[..n]);
        ctx.tap(
            TAP_AUDIO_WAV,
            TapSample::from_f32_slice(TAP_AUDIO_WAV, None, vec![2, n], "F32", &wav_probe),
        );
    }

    // 7b. Optional Steppe-H3-Video latent 2× spatial / 2× temporal upscaling.
    let (
        decode_latents_f32,
        decode_f_lat,
        decode_h_lat,
        decode_w_lat,
        out_width,
        out_height,
        out_num_frames,
        out_fps,
    ) = if let Some(ref steppe_opts) = eff_req.steppe_upscale {
        let Some(ref steppe) = steppe_pipeline else {
            return Err(ModelError::Weights(
                "Steppe-H3-Video latent upscaling was requested, but no `steppe-h3-video` upscaler pipeline is loaded".into(),
            ));
        };
        ctx.set_stage("upscaling");
        let steppe_cancel = Arc::clone(ctx.cancellation());
        let steppe_yield = ctx.yield_gate().cloned();
        let (_, sink_ref) = ctx.text_encoder_and_sink_mut();
        let mut on_step = |step: usize, total: usize, sigma: f64| {
            sink_ref.on_progress(step, total, Some(sigma));
        };
        let hooks = steppe_h3_video::SteppeRunHooks {
            yield_gate: steppe_yield,
            cancel: Some(steppe_cancel.as_ref()),
            on_step: Some(&mut on_step),
            on_tap: None,
        };
        let up = steppe
            .upscale_with_hooks(
                &video_ncthw_f32,
                [1, v_channels, f_lat, h_lat, w_lat],
                steppe_opts,
                None,
                hooks,
            )
            .map_err(|err| match err {
                steppe_h3_video::SteppeH3VideoError::Strassen(Error::Cancelled) => {
                    ModelError::Cancelled
                }
                steppe_h3_video::SteppeH3VideoError::Strassen(err @ Error::OutOfMemory(_)) => {
                    ModelError::Strassen(err)
                }
                other => {
                    ModelError::Execution(format!("Steppe-H3-Video latent upscale failed: {other}"))
                }
            })?;
        engine.release_ephemeral_buffers();
        ctx.set_stage_phase("decoding", "peak_decode");
        (
            Some(up.latents_f32),
            up.t_out,
            up.h_out,
            up.w_out,
            (up.w_out as u32) * H3_VAE_SPATIAL_COMPRESSION,
            (up.h_out as u32) * H3_VAE_SPATIAL_COMPRESSION,
            up.pixel_frames_out as u32,
            if steppe_opts.upscale_mode.is_temporal() { H3_FPS * 2 } else { H3_FPS },
        )
    } else {
        (
            None,
            f_lat,
            h_lat,
            w_lat,
            eff_req.width,
            eff_req.height,
            effective_num_frames,
            H3_FPS,
        )
    };
    let decode_video_ref: &[f32] = decode_latents_f32.as_deref().unwrap_or(&video_ncthw_f32);

    // 8. Stream decoded video frames into BT.709 H.264+AAC MP4.
    let raw_mp4_path = work_dir.join("minimax-h3-out.mp4");
    if !ffmpeg_available() {
        return Err(ModelError::Execution(
            "ffmpeg is required on PATH for MiniMax-H3 BT.709 H.264+AAC MP4 muxing".into(),
        ));
    }
    let mut mp4_cfg = Mp4StreamWriterConfig::new(&raw_mp4_path, out_width, out_height)
        .with_metadata_tag("title", "cozy-runtime minimax-h3")
        .with_preset("ultrafast");
    mp4_cfg.fps = out_fps;
    if eff_req.retake.is_some() {
        mp4_cfg = mp4_cfg.with_keyframe_interval(1);
    }
    let mut mp4_writer = Some(
        Mp4StreamWriter::start(mp4_cfg.clone())
            .map_err(|e| ModelError::Execution(format!("Mp4StreamWriter::start failed: {e}")))?,
    );

    let fps_scale = (out_fps / H3_FPS).max(1) as usize;
    let (deliver_start_frame, deliver_end_frame) = if let Some(ref rexec) = retake_exec {
        let actual_prefix = carried_context
            .as_ref()
            .map_or(rexec.prefix_frames, |c| c.carry().frames);
        let lo = (actual_prefix as usize) * fps_scale;
        let hi = ((actual_prefix + rexec.replacement_frames) as usize) * fps_scale;
        let clamped_hi = hi.min(out_num_frames as usize);
        (lo.min(clamped_hi), clamped_hi)
    } else if let Some(plate_n) = plate_num_frames
        && plate_n > 0
        && eff_req.retake.is_none()
    {
        (0, (out_num_frames as usize).min(plate_n * fps_scale))
    } else {
        (0, out_num_frames as usize)
    };
    let delivered_video_frames = deliver_end_frame.saturating_sub(deliver_start_frame) as u32;

    let latent_shape = [1, v_channels, decode_f_lat, decode_h_lat, decode_w_lat];
    let dec_dtype = session.ensure_video_decoder(vae_ck, vae_comp_name)?;
    let mut decode_state: (usize, Option<(usize, usize, Vec<f32>)>) = (0, None);
    let capture_tap = ctx.tap_enabled();
    decode_h3_video_with_canonical_tiling_and_oom_retry(
        session,
        ctx,
        dec_dtype,
        decode_video_ref,
        latent_shape,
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
    )?;

    if let Some((th, tw, frame_f32)) = decode_state.1 {
        ctx.tap(
            TAP_VIDEO_FRAMES,
            TapSample::from_f32_slice(TAP_VIDEO_FRAMES, None, vec![1, th, tw, 3], "F32", &frame_f32),
        );
    }

    let mut mp4_writer = mp4_writer.take().expect("mp4_writer initialized");
    let (audio_left_slice, audio_right_slice): (&[f32], &[f32]) =
        if deliver_start_frame == 0 && deliver_end_frame == out_num_frames as usize {
            (&audio_left, &audio_right)
        } else {
            let max_len = audio_left.len().min(audio_right.len());
            let a_start = (((deliver_start_frame as f64) / f64::from(out_fps))
                * f64::from(H3_AUDIO_SAMPLING_RATE))
            .round() as usize;
            let a_end = (((deliver_end_frame as f64) / f64::from(out_fps))
                * f64::from(H3_AUDIO_SAMPLING_RATE))
            .round() as usize;
            let lo = a_start.min(max_len);
            let hi = a_end.min(max_len).max(lo);
            (&audio_left[lo..hi], &audio_right[lo..hi])
        };

    mp4_writer
        .push_audio_stereo_f32(audio_left_slice, audio_right_slice)
        .map_err(|e| ModelError::Execution(format!("Mp4StreamWriter::push_audio_stereo_f32: {e}")))?;
    let summary = mp4_writer
        .finish()
        .map_err(|e| ModelError::Execution(format!("Mp4StreamWriter::finish failed: {e}")))?;
    check_mux(&summary, delivered_video_frames as usize, true)?;

    let (final_mp4_path, final_out_num_frames) = if let Some(ref retake) = eff_req.retake
        && let Some(MediaSource::Staged(ref src_video)) = retake.source_video
    {
        let spliced_path = work_dir.join("minimax-h3-spliced.mp4");
        let (start_f, end_f, total_spliced_frames) = if let Some(ref rexec) = retake_exec {
            (
                rexec.plan.start,
                rexec.plan.end,
                (rexec.source.num_frames as u32).saturating_mul(fps_scale as u32),
            )
        } else {
            (
                (retake.start_s * f64::from(H3_FPS)).round() as u32,
                (retake.end_s * f64::from(H3_FPS)).round() as u32,
                delivered_video_frames,
            )
        };
        splice_mp4_packet_copy(
            src_video,
            &raw_mp4_path,
            &spliced_path,
            start_f,
            end_f,
            H3_FPS,
        )
        .map_err(|e| ModelError::Execution(format!("splice_mp4_packet_copy failed: {e}")))?;
        (spliced_path, total_spliced_frames)
    } else {
        (raw_mp4_path, delivered_video_frames)
    };

    let mp4_bytes = fs::read(&final_mp4_path).map_err(|e| ModelError::Execution(e.to_string()))?;
    ctx.progress(1, 1);

    // 9. Export `AVContext` v3 `.safetensors` sidecar when enabled & geometry permits.
    let (av_context_safetensors, av_context_provenance) = if eff_req.export_av_context
        && carries(eff_req.height, eff_req.width)
        && v_channels == 24
        && a_channels == 32
        && effective_num_frames > eff_req.successor_carry_frames
    {
        let carried_in = carried_context
            .as_ref()
            .map(AVContext::carry)
            .unwrap_or(Carry::NONE);
        let successor = Carry::new(eff_req.successor_carry_frames, eff_req.successor_carry_audio)
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        let delivered_frames = effective_num_frames.saturating_sub(carried_in.frames);
        if let Ok(cont_plan) =
            ContinuationPlan::new(delivered_frames, carried_in, successor, Carry::NONE, 0)
        {
            let n_aud = target_audio_packed_f32.len() / (2 * a_channels);
            let mut audio_c_t = vec![0.0f32; 2 * a_channels * n_aud];
            for ch in 0..2 {
                for t in 0..n_aud {
                    let row = ch * n_aud + t;
                    for c in 0..a_channels {
                        audio_c_t[(ch * a_channels + c) * n_aud + t] =
                            target_audio_packed_f32[row * a_channels + c];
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
                if let Some(ref manifest) = pdd8_manifest_sha256 {
                    manifest.clone()
                } else if let Some(ref b) = checkpoints.pdd8_overlay_bytes {
                    format!("sha256:{}", hex_digest(b))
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
                .map_err(|e| ModelError::Execution(e.to_string()))?
                .to_json_string()
                .map_err(|e| e.into_model_error())?;
            if let Ok(Some(exported)) = export_context(
                &video_ncthw_f32,
                [1, v_channels, f_lat, h_lat, w_lat],
                &audio_c_t,
                [2, a_channels, n_aud],
                &cont_plan,
                provenance.clone(),
            ) {
                let encoded = exported
                    .encode_safetensors()
                    .map_err(|e| ModelError::Execution(format!("AVContext encode failed: {e}")))?;
                (Some(encoded), Some(provenance))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    let mut out_warnings = eff_req.warnings.clone();
    if let Some(ref rexec) = retake_exec {
        out_warnings.extend(rexec.plan.warnings.iter().cloned());
    }
    let peak_vram_bytes = engine.mem_info().map_or(0, |(used, _)| used);

    Ok(MinimaxH3ExecOutput {
        mp4_bytes,
        has_audio: summary.has_audio,
        width: out_width,
        height: out_height,
        num_frames: final_out_num_frames,
        fps: out_fps,
        duration_s: f64::from(final_out_num_frames) / f64::from(out_fps),
        av_context_safetensors,
        av_context_provenance,
        effective_prompt: eff_req.effective_prompt.clone(),
        plate_mode: eff_req.plate,
        plate_adapter,
        turbo: eff_req.turbo,
        steps: schedule.num_evaluations(),
        seed: eff_req.seed,
        adapter_names,
        peak_vram_bytes,
        warnings: out_warnings,
        upscale_resolution: None,
        upscale_strength: None,
        follower_completed: false,
    })
}

/// Emit a completed [`MinimaxH3ExecOutput`] onto `ctx` and return [`ModelOutput::Video`].
pub fn emit_minimax_h3_output(
    ctx: &mut RunCtx<'_>,
    active_variant_name: String,
    out: MinimaxH3ExecOutput,
) -> ModelResult<ModelOutput> {
    if out.follower_completed {
        let meta = ctx.run_meta_mut();
        meta.peak_vram_bytes = meta.peak_vram_bytes.max(out.peak_vram_bytes);
        return Ok(ModelOutput::Multi {
            artifacts: Vec::new(),
        });
    }
    let mut video_fields = BTreeMap::new();
    video_fields.insert("has_audio".into(), json!(out.has_audio));
    video_fields.insert("num_frames".into(), json!(out.num_frames));
    video_fields.insert("fps".into(), json!(out.fps));
    video_fields.insert("duration_s".into(), json!(out.duration_s));
    video_fields.insert("seed".into(), json!(out.seed));

    if let Some(ctx_bytes) = out.av_context_safetensors {
        let mut extra_fields = BTreeMap::new();
        extra_fields.insert("filename".into(), json!("tensor-av_context.safetensors"));
        extra_fields.insert("version".into(), json!(3));
        extra_fields.insert("provenance".into(), json!(out.av_context_provenance));
        ctx.emit_sidecar(EmittedSidecar {
            output_id: "av_context".into(),
            ref_name: "av_context.safetensors".into(),
            spool_filename: "tensor-av_context.safetensors".into(),
            kind: "tensor".into(),
            media_type: "application/x-safetensors".into(),
            bytes: ctx_bytes,
            extra_fields,
        });
    }

    let mut extra_doc_fields = BTreeMap::new();
    extra_doc_fields.insert("prompt".into(), json!(out.effective_prompt));
    extra_doc_fields.insert("width".into(), json!(out.width));
    extra_doc_fields.insert("height".into(), json!(out.height));
    extra_doc_fields.insert("num_frames".into(), json!(out.num_frames));
    extra_doc_fields.insert("fps".into(), json!(out.fps));
    extra_doc_fields.insert("turbo".into(), json!(out.turbo));
    extra_doc_fields.insert("steps".into(), json!(out.steps));
    extra_doc_fields.insert("seed".into(), json!(out.seed));
    if let Some(mode) = out.plate_mode {
        extra_doc_fields.insert("plate".into(), json!(mode));
    }
    if let Some(receipt) = out.plate_adapter {
        extra_doc_fields.insert("plate_adapter".into(), receipt);
    }
    if !out.adapter_names.is_empty() {
        extra_doc_fields.insert("adapters".into(), json!(out.adapter_names));
    }
    if !out.warnings.is_empty() {
        extra_doc_fields.insert("warnings".into(), json!(out.warnings));
    }
    if let Some(res) = out.upscale_resolution {
        extra_doc_fields.insert("resolution".into(), json!(res));
    }
    if let Some(st) = out.upscale_strength {
        extra_doc_fields.insert("strength".into(), json!(st));
    }

    let meta = ctx.run_meta_mut();
    meta.prompt = out.effective_prompt.clone();
    meta.width = out.width;
    meta.height = out.height;
    meta.seed = out.seed;
    meta.peak_vram_bytes = meta.peak_vram_bytes.max(out.peak_vram_bytes);
    meta.model_override = Some(active_variant_name);
    meta.video_fields = video_fields;
    meta.extra_doc_fields = extra_doc_fields;

    let emitted = ctx.emit_video(
        out.mp4_bytes,
        "video/mp4",
        out.width,
        out.height,
        f64::from(out.fps),
        out.num_frames,
        out.has_audio,
        Some(out.seed),
        Some(out.effective_prompt),
    )?;
    Ok(ModelOutput::Video(emitted))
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

fn center_crop_rgb8_frames(
    src: &[u8],
    num_frames: usize,
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        let keep = num_frames * dst_w * dst_h * 3;
        return src[..keep.min(src.len())].to_vec();
    }
    let top = src_h.saturating_sub(dst_h) / 2;
    let left = src_w.saturating_sub(dst_w) / 2;
    let src_frame_bytes = src_w * src_h * 3;
    let mut out = Vec::with_capacity(num_frames * dst_w * dst_h * 3);
    for f in 0..num_frames {
        let f_base = f * src_frame_bytes;
        if f_base + src_frame_bytes > src.len() {
            break;
        }
        for y in 0..dst_h {
            let row_start = f_base + ((top + y) * src_w + left) * 3;
            out.extend_from_slice(&src[row_start..row_start + dst_w * 3]);
        }
    }
    out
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
    fps: u32,
    rgb_frames: Vec<u8>,
    audio_stereo: Option<(Vec<f32>, Vec<f32>)>,
    raw_mp4_bytes: Option<Vec<u8>>,
}

fn decode_upscale_source_video(src: &MediaSource) -> Result<UpscaleSourceVideo> {
    match src {
        MediaSource::InlineVideo {
            width,
            height,
            rgb_frames,
            num_frames,
            fps,
            audio_stereo,
        } => {
            if *width == 0 || *height == 0 || *num_frames == 0 {
                return Err(Error::Config(
                    "minimax-h3/upscale inline video must have positive dimensions and frames".into(),
                ));
            }
            Ok(UpscaleSourceVideo {
                orig_width: *width,
                orig_height: *height,
                orig_frames: *num_frames,
                fps: fps.round().max(1.0) as u32,
                rgb_frames: rgb_frames.clone(),
                audio_stereo: audio_stereo.clone(),
                raw_mp4_bytes: None,
            })
        }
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
                fps: probe.fps().round().max(1.0) as u32,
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
    if bytes.len() < 8 {
        return Err(Error::Config(
            "minimax-h3/upscale latents safetensors buffer too short".into(),
        ));
    }
    let hdr_len = usize::try_from(u64::from_le_bytes(bytes[0..8].try_into().unwrap()))
        .map_err(|_| Error::Config("latents safetensors header length overflow".into()))?;
    let data_start = 8usize
        .checked_add(hdr_len)
        .ok_or_else(|| Error::Config("latents safetensors header offset overflow".into()))?;
    if data_start > bytes.len() {
        return Err(Error::Config("latents safetensors header exceeds file length".into()));
    }
    let hdr: serde_json::Map<String, Value> = serde_json::from_slice(&bytes[8..data_start])
        .map_err(|e| Error::Config(format!("invalid latents safetensors header: {e}")))?;
    let text_meta = hdr
        .get("__metadata__")
        .and_then(|m| m.get("text"))
        .and_then(Value::as_str)
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());

    let entry = hdr
        .get("latents")
        .ok_or_else(|| Error::Config("latents safetensors missing `latents` tensor".into()))?;
    let dtype = entry
        .get("dtype")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Config("`latents` entry missing dtype".into()))?;
    let shape_arr = entry
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::Config("`latents` entry missing shape".into()))?;
    if shape_arr.len() != 5 {
        return Err(Error::Config(format!(
            "expected 5D [1, {expected_channels}, T, H, W] latents, got rank {}",
            shape_arr.len()
        )));
    }
    let mut shape = [0usize; 5];
    for (i, v) in shape_arr.iter().enumerate() {
        shape[i] = v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| Error::Config("invalid latents shape dimension".into()))?;
    }
    if shape[0] != 1 || shape[1] != expected_channels || shape[2] == 0 || shape[3] == 0 || shape[4] == 0 {
        return Err(Error::Config(format!(
            "unexpected input latents shape {shape:?} (expected [1, {expected_channels}, T>0, H>0, W>0])"
        )));
    }
    let offsets = entry
        .get("data_offsets")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 2)
        .ok_or_else(|| Error::Config("`latents` missing data_offsets".into()))?;
    let s0 = offsets[0].as_u64().unwrap_or(0) as usize;
    let s1 = offsets[1].as_u64().unwrap_or(0) as usize;
    let data = &bytes[data_start..];
    if s0 > s1 || s1 > data.len() {
        return Err(Error::Config("`latents` data_offsets out of bounds".into()));
    }
    let vals = convert_bytes_to_f32(dtype, &data[s0..s1])
        .map_err(|e| Error::Config(format!("failed to decode `latents` tensor: {e}")))?;
    Ok((shape, vals, text_meta))
}

#[allow(clippy::too_many_arguments)]
fn run_latent_resizer_pass_on_session(
    aux_host: &mut HostAuthorSession,
    ctx: &mut RunCtx<'_>,
    resizer_cfg: &LatentResizer3DConfig,
    resizer_dtype: DType,
    lat_vals: &[f32],
    lat_shape: [usize; 5],
    dst_h_lat: usize,
    dst_w_lat: usize,
) -> ModelResult<([usize; 5], Vec<f32>)> {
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
            .map_err(|e| ModelError::Execution(format!("LatentResizer3D normalize failed: {e}")))?;
    }

    let x_host = HostTensor::from_f32_as(&input_vals, lat_shape.to_vec(), resizer_dtype)
        .map_err(|e| ModelError::Execution(e.to_string()))?;
    // `scale_emb = full((B, 1), scale - 1.0)` matching upstream `architecture.py::_forward_seg`.
    let scale_host = HostTensor::from_f32_as(&vec![scale - 1.0; lat_shape[0]], vec![lat_shape[0], 1], resizer_dtype)
        .map_err(|e| ModelError::Execution(e.to_string()))?;

    let env = (resizer_cfg, &x_host, &scale_host, (dst_h_lat, dst_w_lat));
    let out_h = aux_host.run_request_with(ctx, 1, &env, |req, (rcfg, xh, sh, target_hw)| {
        Box::pin(async move {
            let x_dev = req.import((*xh).clone()).await?;
            let s_dev = req.import((*sh).clone()).await?;
            let y_dev = req
                .compute(&(&x_dev, &s_dev), |ops, (x, s)| {
                    let sc = ops.slot(LATENT_UPSCALER_SLOT)?;
                    forward_latent_resizer_3d(&sc, rcfg, x, s, *target_hw)
                })
                .await?;
            req.readback(&y_dev).await
        })
    })?;
    let free_after_audio = effective_free_vram_bytes(aux_host.engine());
    if free_after_audio >= 6 * 1024 * 1024 * 1024 {
        aux_host.drain_for_yield();
    } else {
        aux_host.drain_all_for_release();
    }

    let out_shape: [usize; 5] = out_h
        .shape()
        .try_into()
        .map_err(|_| ModelError::Execution("LatentResizer3D output was not 5D".into()))?;
    let mut out_vals = out_h
        .to_f32()
        .map_err(|e| ModelError::Execution(e.to_string()))?;
    if let Some(ref stats) = normalize_stats {
        stats
            .denormalize_slice_in_place(&mut out_vals, out_shape[0])
            .map_err(|e| ModelError::Execution(format!("LatentResizer3D denormalize failed: {e}")))?;
    }
    Ok((out_shape, out_vals))
}

fn encode_upscale_draft_video(
    session: &mut MinimaxH3Session,
    ctx: &mut RunCtx<'_>,
    enc_dtype: DType,
    src: &UpscaleSourceVideo,
    draft_hw: (u32, u32),
) -> ModelResult<([usize; 5], Vec<f32>)> {
    let (draft_h, draft_w) = draft_hw;
    let aligned_frames = align_num_frames(src.orig_frames.max(1) as u32)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))? as usize;
    let src_frame_bytes = (src.orig_width as usize) * (src.orig_height as usize) * 3;
    let mut draft_rgb =
        Vec::with_capacity(aligned_frames * (draft_w as usize) * (draft_h as usize) * 3);
    for f in 0..aligned_frames {
        let clamped_f = f.min(src.orig_frames.saturating_sub(1));
        let slice = &src.rgb_frames[clamped_f * src_frame_bytes..(clamped_f + 1) * src_frame_bytes];
        if src.orig_width == draft_w && src.orig_height == draft_h {
            draft_rgb.extend_from_slice(slice);
        } else {
            draft_rgb.extend_from_slice(&fit_cover_center_crop_rgb8(
                slice,
                src.orig_width,
                src.orig_height,
                draft_w,
                draft_h,
            ));
        }
    }
    let ncthw = normalize_rgb8_frames_to_ncthw(
        &draft_rgb,
        aligned_frames,
        draft_h as usize,
        draft_w as usize,
    )
    .map_err(|e| ModelError::InvalidInput(format!("normalize_rgb8_frames_to_ncthw failed: {e}")))?;
    let enc_cfg = session.video_enc_cfg.clone();
    let out = encode_visual_condition_on_session(
        &mut session.aux_host,
        ctx,
        &enc_cfg,
        enc_dtype,
        &ncthw,
        aligned_frames,
        draft_h,
        draft_w,
    )?;
    session.aux_host.drain_all_for_release();
    Ok(out)
}

/// Execute `minimax-h3/upscale` (NVIDIA Open-H3-Regenerate-2K) against a resident [`MinimaxH3Session`].
pub fn execute_minimax_h3_upscale_on_session(
    session: &mut MinimaxH3Session,
    ctx: &mut RunCtx<'_>,
    req: &MinimaxH3UpscaleRequest,
) -> ModelResult<MinimaxH3ExecOutput> {
    if ctx.is_cancelled() {
        return Err(ModelError::Cancelled);
    }
    let checkpoints = select_minimax_h3_checkpoints_from_weights(ctx.weights(), MinimaxH3Variant::Fl2va);
    let primary_ck = checkpoints.primary.as_ref().ok_or_else(|| {
        ModelError::Weights("minimax-h3/upscale GPU invoke missing primary FL2VA DiT checkpoint".into())
    })?;
    let trunk_name = if primary_ck.header().component("transformer").is_some() {
        "transformer"
    } else {
        return Err(ModelError::Weights(
            "minimax-h3/upscale requires the FL2VA `transformer` component on primary checkpoint".into(),
        ));
    };
    let (vae_ck, vae_comp_name, audio_vae_ck) = resolve_minimax_h3_vaes(&checkpoints, false)?;

    let mut eff_req = req.clone();
    eff_req.profile = ctx.profile();
    eff_req.attention_backend = ctx.attention_backend().or(req.attention_backend);

    let seed = eff_req.effective_seed();
    let mut warnings = eff_req.warnings.clone();
    let src = decode_upscale_source_video(&eff_req.video)?;
    let (work_dir, _tmp_dir) = resolve_work_dir(ctx)?;

    // 1. Short-circuit if video is already at or above requested resolution.
    let target_short = target_short_edge_for_resolution(eff_req.resolution);
    if target_short > 0 && src.orig_width.min(src.orig_height) >= target_short {
        warnings.push(format!(
            "this video is {}x{}, already {:?}: it comes back as it is",
            src.orig_width, src.orig_height, eff_req.resolution
        ));
        let mp4_bytes = if let Some(raw) = src.raw_mp4_bytes {
            raw
        } else {
            let passthrough_path = work_dir.join("upscale-passthrough.mp4");
            let mut mp4_cfg =
                Mp4StreamWriterConfig::new(&passthrough_path, src.orig_width, src.orig_height)
                    .with_preset("ultrafast");
            mp4_cfg.fps = src.fps.max(1);
            if src.audio_stereo.is_none() {
                mp4_cfg.audio = None;
            }
            let mut mp4_writer = Mp4StreamWriter::start(mp4_cfg)
                .map_err(|e| ModelError::Execution(format!("passthrough Mp4StreamWriter: {e}")))?;
            mp4_writer
                .push_rgb8_chunk(&src.rgb_frames, src.orig_frames)
                .map_err(|e| ModelError::Execution(format!("passthrough push_rgb8_chunk: {e}")))?;
            if let Some((ref l, ref r)) = src.audio_stereo {
                mp4_writer
                    .push_audio_stereo_f32(l, r)
                    .map_err(|e| ModelError::Execution(format!("passthrough audio push: {e}")))?;
            }
            let summary = mp4_writer
                .finish()
                .map_err(|e| ModelError::Execution(format!("passthrough finish: {e}")))?;
            check_mux(&summary, src.orig_frames, src.audio_stereo.is_some())?;
            fs::read(&passthrough_path).map_err(|e| ModelError::Execution(e.to_string()))?
        };
        return Ok(MinimaxH3ExecOutput {
            mp4_bytes,
            has_audio: src.audio_stereo.is_some(),
            width: src.orig_width,
            height: src.orig_height,
            num_frames: src.orig_frames as u32,
            fps: src.fps,
            duration_s: (src.orig_frames as f64) / f64::from(src.fps.max(1)),
            av_context_safetensors: None,
            av_context_provenance: None,
            effective_prompt: eff_req.prompt.clone(),
            plate_mode: None,
            plate_adapter: None,
            turbo: false,
            steps: 0,
            seed,
            adapter_names: Vec::new(),
            peak_vram_bytes: 0,
            warnings,
            upscale_resolution: Some(eff_req.resolution),
            upscale_strength: Some(eff_req.strength),
            follower_completed: false,
        });
    }

    session.adapters_initialized = false;

    let mut prebuilt_overlay = if let Some(ref reg_ck) = checkpoints.regenerate_lora {
        let fallback_plan = Regenerate2kPlan::build(
            2,
            (H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH),
            eff_req.resolution,
            eff_req.strength,
            eff_req.preset,
        )
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        Some(load_regenerate_2k_overlay_from_checkpoint(
            reg_ck,
            &session.model_cfg,
            &fallback_plan.adaln_layout,
        )?)
    } else {
        None
    };
    if prebuilt_overlay
        .as_ref()
        .is_none_or(|ov| ov.adaln_tables.is_none())
        && let Some(base_tables) =
            load_base_adaln_tables_from_checkpoint(primary_ck, trunk_name, &session.model_cfg)?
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

    let resizer_info = if let Some(ref up_ck) = checkpoints.latent_upscaler {
        let up_comp_name = if up_ck.header().component("upscaler").is_some() {
            "upscaler"
        } else if up_ck.header().component("latent_upsampler").is_some() {
            "latent_upsampler"
        } else if up_ck.header().component("upsampler").is_some() {
            "upsampler"
        } else {
            return Err(ModelError::Weights(
                "minimax-h3/upscale latent_upscaler checkpoint missing `upscaler` component".into(),
            ));
        };
        Some(session.ensure_latent_upscaler(up_ck, up_comp_name)?)
    } else {
        None
    };
    if resizer_info.is_none() && eff_req.resolution != RegenerateResolution::R768p {
        return Err(ModelError::Weights(
            "minimax-h3/upscale live execution requires loaded `LatentResizer3D` (`upscaler`) checkpoint".into(),
        ));
    }

    let engine = Arc::clone(session.engine());
    let cfg = session.model_cfg.clone();
    let v_channels = cfg.in_channels as usize;
    let a_channels = cfg.audio_in_channels as usize;
    let patch_dim = cfg.video_patch_dim() as usize;
    let patch_u32 = [
        cfg.patch_size[0] as u32,
        cfg.patch_size[1] as u32,
        cfg.patch_size[2] as u32,
    ];
    let mut draft_hw = resolve_upscale_draft_hw(src.orig_height, src.orig_width, eff_req.resolution);

    let mut effective_prompt = eff_req.prompt.clone();
    let (mut lat_shape, mut lat_vals): ([usize; 5], Vec<f32>) = if let Some(ref lat_src) =
        eff_req.latents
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
                ctx.set_stage("encoding_draft");
                let enc_dt = session.ensure_video_encoder(vae_ck, vae_comp_name)?;
                let encoded = encode_upscale_draft_video(session, ctx, enc_dt, &src, draft_hw)?;
                ctx.progress(1, 1);
                encoded
            }
        }
    } else {
        ctx.set_stage("encoding_draft");
        let enc_dt = session.ensure_video_encoder(vae_ck, vae_comp_name)?;
        let encoded = encode_upscale_draft_video(session, ctx, enc_dt, &src, draft_hw)?;
        ctx.progress(1, 1);
        encoded
    };

    let plan = Regenerate2kPlan::build(
        lat_shape[2],
        draft_hw,
        eff_req.resolution,
        eff_req.strength,
        eff_req.preset,
    )
    .map_err(|e| ModelError::InvalidInput(format!("Regenerate2kPlan::build failed: {e}")))?;

    let total_upscale_passes = plan.upscale_passes_latent_hw.len();
    if total_upscale_passes > 0 {
        ctx.set_stage("upscaling_latents");
    }
    for (pass_idx, &(dst_h_lat, dst_w_lat)) in plan.upscale_passes_latent_hw.iter().enumerate() {
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
        let Some((ref rcfg, rdt)) = resizer_info else {
            return Err(ModelError::Weights(
                "minimax-h3/upscale missing `LatentResizer3D` for spatial latent upscaling".into(),
            ));
        };
        let (next_shape, next_vals) = run_latent_resizer_pass_on_session(
            &mut session.aux_host,
            ctx,
            rcfg,
            rdt,
            &lat_vals,
            lat_shape,
            dst_h_lat,
            dst_w_lat,
        )?;
        lat_shape = next_shape;
        lat_vals = next_vals;
        ctx.progress(pass_idx + 1, total_upscale_passes);
    }

    let [_, _, latent_frames, target_lat_h, target_lat_w] = lat_shape;
    let rows_per_frame = (target_lat_h / 2) * (target_lat_w / 2);

    ctx.set_stage("encoding prompt");
    let encoder_prompt = h3_story::encoder_prompt(true, &effective_prompt);
    let text_req = build_minimax_h3_qwen3vl_text_request(
        encoder_prompt,
        "fl2va",
        Vec::new(),
        Some(cfg.text_dim as usize),
    );
    let (hs_out, token_tags) = ctx.encode_text_with_tags_staged(&text_req)?;
    let hs_bf16 = hs_out.to_bf16_bytes();

    let mut adapter_names = Vec::new();
    let (ov_loras, ov_adaln) = if let Some(overlay) = prebuilt_overlay {
        if !overlay.adapter_name.is_empty() {
            adapter_names.push(overlay.adapter_name);
        }
        (overlay.lora_set, overlay.adaln_tables)
    } else {
        (None, None)
    };

    let low_rows = patchify_video_latents(
        &lat_vals,
        v_channels,
        latent_frames,
        target_lat_h,
        target_lat_w,
    )
    .map_err(|e| ModelError::Execution(format!("patchify_video_latents failed: {e}")))?;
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
    let silent_audio_rows: Vec<f32> = if let Some(ck) = audio_vae_ck {
        session.ensure_audio_vae(ck, "pre_denoise")?;
        let audio_cfg = session.audio_cfg.clone();
        let zeros = vec![0.0_f32; silence_samples];
        let raw = encode_audio_condition_on_session(&mut session.aux_host, ctx, &audio_cfg, &zeros, &zeros)?;
        session.aux_host.drain_all_for_release();
        trim_stereo_audio_latent_ticks(raw, a_channels, win_aud_latents)
    } else {
        vec![0.0_f32; 2 * win_aud_latents * a_channels]
    };

    let (comp_h, comp_w) = plan.computed_hw;
    let (kept_h, kept_w) = plan.kept_hw;
    let frame_stride = rows_per_frame * patch_dim;
    ctx.set_stage("denoising");

    // Apply Regenerate-2K LoRA overlay for the denoise pass and unconditionally detach on exit!
    session.apply_adapter_overlay(ov_loras)?;
    let attn_policy = eff_req.resolve_attention_policy(engine.arch())?;
    let outlier = session.outlier_key_blocks.clone();

    let denoise_res: ModelResult<Vec<f32>> = (|| {
        if plan.windows.len() == 1 {
            let mut packed_plan = Ref2VaPackedPlan::build(
                &token_tags,
                &[],
                comp_w,
                comp_h,
                win_pix_frames,
                patch_u32,
                patch_dim,
                a_channels,
            )
            .map_err(|e| {
                ModelError::InvalidInput(format!("Regenerate-2K Ref2VaPackedPlan::build: {e}"))
            })?;
            let schedule = H3DualSchedule::regenerate_2k(&plan)
                .map_err(|e| ModelError::InvalidInput(format!("H3DualSchedule::regenerate_2k: {e}")))?;
            packed_plan.video_latents = video_rows;
            packed_plan.audio_latents = silent_audio_rows;
            packed_plan
                .build_timestep_plan(&schedule)
                .map_err(|e| ModelError::InvalidInput(format!("build_timestep_plan: {e}")))?;
            let adaln_src = session.resolve_adaln_source(
                ctx,
                ov_adaln,
                Some(plan.adaln_layout.clone()),
                &packed_plan,
                &schedule,
            )?;
            let out = denoise_h3_ref2va_on_session(
                &mut session.dit_host,
                &mut session.aux_host,
                ctx,
                &cfg,
                &mut packed_plan,
                None,
                &schedule,
                &hs_bf16,
                None,
                &adaln_src,
                &attn_policy,
                &outlier,
                None,
                true,
            )?
            .ok_or_else(|| ModelError::Execution("Regenerate-2K denoise returned None".into()))?;
            Ok(out.target_video_f32)
        } else {
            let total_steps = plan.num_steps();
            let mut cur_rows = video_rows;
            for step_idx in 0..total_steps {
                if ctx.is_cancelled() {
                    return Err(ModelError::Cancelled);
                }
                let step_sched = H3DualSchedule::regenerate_2k_step(&plan, step_idx).map_err(|e| {
                    ModelError::InvalidInput(format!("H3DualSchedule::regenerate_2k_step: {e}"))
                })?;
                let mut win_outputs: Vec<Vec<f32>> = Vec::with_capacity(plan.windows.len());
                for win in &plan.windows {
                    let mut packed_plan = Ref2VaPackedPlan::build(
                        &token_tags,
                        &[],
                        comp_w,
                        comp_h,
                        win_pix_frames,
                        patch_u32,
                        patch_dim,
                        a_channels,
                    )
                    .map_err(|e| {
                        ModelError::InvalidInput(format!("Regenerate-2K window plan failed: {e}"))
                    })?;
                    let row_lo = win.start_frame * frame_stride;
                    let row_hi = (win.start_frame + win.num_frames) * frame_stride;
                    packed_plan.video_latents = cur_rows[row_lo..row_hi].to_vec();
                    packed_plan.audio_latents = silent_audio_rows.clone();
                    packed_plan
                        .build_timestep_plan(&step_sched)
                        .map_err(|e| ModelError::InvalidInput(format!("window timestep_plan: {e}")))?;
                    let adaln_src = session.resolve_adaln_source(
                        ctx,
                        ov_adaln.clone(),
                        Some(plan.adaln_layout.clone()),
                        &packed_plan,
                        &step_sched,
                    )?;
                    let out = denoise_h3_ref2va_on_session(
                        &mut session.dit_host,
                        &mut session.aux_host,
                        ctx,
                        &cfg,
                        &mut packed_plan,
                        None,
                        &step_sched,
                        &hs_bf16,
                        None,
                        &adaln_src,
                        &attn_policy,
                        &outlier,
                        None,
                        false,
                    )?
                    .ok_or_else(|| {
                        ModelError::Execution("Regenerate-2K window denoise returned None".into())
                    })?;
                    win_outputs.push(out.target_video_f32);
                }
                let win_slices: Vec<&[f32]> = win_outputs.iter().map(Vec::as_slice).collect();
                cur_rows =
                    blend_temporal_windows(&plan.windows, &win_slices, latent_frames, frame_stride)
                        .map_err(|e| {
                            ModelError::Execution(format!("blend_temporal_windows failed: {e}"))
                        })?;
                ctx.progress_with_sigma(
                    step_idx + 1,
                    total_steps,
                    f64::from(plan.sigmas[step_idx]),
                );
            }
            Ok(cur_rows)
        }
    })();

    // Unconditionally clear Regenerate-2K adapters on exit/error/cancel.
    let _ = session.apply_adapter_overlay(None);
    session.adapters_initialized = false;
    let video_rows = denoise_res?;

    if let Some((bad_idx, bad_val)) = video_rows
        .iter()
        .copied()
        .enumerate()
        .find(|&(_, v)| !v.is_finite())
    {
        return Err(ModelError::Execution(format!(
            "minimax-h3/upscale produced non-finite refined video latent ({bad_val}) at index {bad_idx} before VAE decode"
        )));
    }
    let refined_ncthw = unpatchify_video_latents(
        &video_rows,
        v_channels,
        latent_frames,
        target_lat_h,
        target_lat_w,
    )
    .map_err(|e| ModelError::Execution(format!("unpatchify_video_latents failed: {e}")))?;

    ctx.set_stage_phase("decoding", "peak_decode");
    let out_mp4_path = work_dir.join("minimax-h3-upscale.mp4");
    let mut mp4_cfg = Mp4StreamWriterConfig::new(&out_mp4_path, kept_w, kept_h)
        .with_metadata_tag("title", "cozy-runtime minimax-h3/upscale")
        .with_preset("ultrafast");
    mp4_cfg.fps = src.fps.max(1);
    if src.audio_stereo.is_none() {
        mp4_cfg.audio = None;
    }
    let mut mp4_writer = Some(
        Mp4StreamWriter::start(mp4_cfg.clone())
            .map_err(|e| ModelError::Execution(format!("upscale Mp4StreamWriter::start: {e}")))?,
    );

    let target_frames = src.orig_frames.max(1);
    let mut delivered = 0usize;
    let latent_shape = [1, v_channels, latent_frames, target_lat_h, target_lat_w];
    let dec_dtype = session.ensure_video_decoder(vae_ck, vae_comp_name)?;
    decode_h3_video_with_canonical_tiling_and_oom_retry(
        session,
        ctx,
        dec_dtype,
        &refined_ncthw,
        latent_shape,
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
    )?;

    let mut mp4_writer = mp4_writer.take().expect("upscale mp4_writer initialized");
    if let Some((ref left, ref right)) = src.audio_stereo {
        mp4_writer
            .push_audio_stereo_f32(left, right)
            .map_err(|e| ModelError::Execution(format!("upscale audio mux failed: {e}")))?;
    }
    let summary = mp4_writer
        .finish()
        .map_err(|e| ModelError::Execution(format!("upscale Mp4StreamWriter::finish: {e}")))?;
    check_mux(&summary, target_frames, src.audio_stereo.is_some())?;
    let mp4_bytes = fs::read(&out_mp4_path).map_err(|e| ModelError::Execution(e.to_string()))?;
    ctx.progress(1, 1);

    let peak_vram_bytes = engine.mem_info().map_or(0, |(used, _)| used);
    Ok(MinimaxH3ExecOutput {
        mp4_bytes,
        has_audio: summary.has_audio,
        width: kept_w,
        height: kept_h,
        num_frames: summary.frames_written as u32,
        fps: src.fps,
        duration_s: (summary.frames_written as f64) / f64::from(src.fps.max(1)),
        av_context_safetensors: None,
        av_context_provenance: None,
        effective_prompt,
        plate_mode: None,
        plate_adapter: None,
        turbo: false,
        steps: plan.num_steps(),
        seed,
        adapter_names,
        peak_vram_bytes,
        warnings,
        upscale_resolution: Some(eff_req.resolution),
        upscale_strength: Some(eff_req.strength),
        follower_completed: false,
    })
}

// ============================================================================
// Orbit (`orb360`) 360-Degree Clockwise Turntable Live Execution
// ============================================================================

fn mux_silent_orbit_mp4(
    work_dir: &Path,
    width: u32,
    height: u32,
    frames_rgb: &[u8],
    frame_count: usize,
) -> Result<Vec<u8>> {
    let mp4_path = work_dir.join("orbit_loop.mp4");
    let cfg = orbit_mp4_config(&mp4_path, width, height).with_preset("ultrafast");
    let mut writer =
        Mp4StreamWriter::start(cfg).map_err(|e| Error::Kernel(format!("orbit MP4 start: {e}")))?;
    writer
        .push_rgb8_chunk(frames_rgb, frame_count)
        .map_err(|e| Error::Kernel(format!("orbit MP4 push: {e}")))?;
    let _summary = writer
        .finish()
        .map_err(|e| Error::Kernel(format!("orbit MP4 finish: {e}")))?;
    Ok(fs::read(&mp4_path)?)
}

/// Execute `orbit` (`orb360`) 360° clockwise looping turntable against a resident [`MinimaxH3Session`].
pub fn execute_orbit_on_session(
    session: &mut MinimaxH3Session,
    ctx: &mut RunCtx<'_>,
    req: &OrbitRequest,
    fallback_variant: &str,
) -> ModelResult<ModelOutput> {
    if ctx.is_cancelled() {
        return Err(ModelError::Cancelled);
    }
    let (work_dir, _tmp_dir) = resolve_work_dir(ctx)?;
    let lora_ck = resolve_orbit_orb360_lora_from_weights(ctx.weights())?;
    let lora_bytes = extract_orb360_lora_safetensors(&lora_ck)?;
    let lora_path = work_dir.join("orb360_lora.safetensors");
    fs::write(&lora_path, &lora_bytes).map_err(|e| {
        ModelError::Strassen(Error::Io(io::Error::other(format!(
            "failed to write extracted orb360 LoRA safetensors {}: {e}",
            lora_path.display()
        ))))
    })?;

    let mut orbit_req = req.clone();
    orbit_req.orb360_lora_path = Some(lora_path);
    let ((sw, sh, srgb), plan) = prepare_orbit_plan(&orbit_req, decode_image_source)?;
    let h3_req = build_orbit_h3_request(&orbit_req, &plan, &srgb, sw, sh)?;
    let h3_out = execute_minimax_h3_on_session(session, ctx, &h3_req)?;
    if h3_out.follower_completed {
        let meta = ctx.run_meta_mut();
        meta.peak_vram_bytes = meta.peak_vram_bytes.max(h3_out.peak_vram_bytes);
        return Ok(ModelOutput::Multi {
            artifacts: Vec::new(),
        });
    }

    let raw_mp4_path = work_dir.join("orbit_raw_h3.mp4");
    fs::write(&raw_mp4_path, &h3_out.mp4_bytes)
        .map_err(|e| ModelError::Execution(e.to_string()))?;
    let probe = Mp4Reader::probe(&raw_mp4_path)
        .map_err(|e| ModelError::Execution(format!("orbit probe generated MP4: {e}")))?;
    let decoded = Mp4Reader::read_video_frames_rgb8(&raw_mp4_path, 0, None)
        .map_err(|e| ModelError::Execution(format!("orbit read generated frames: {e}")))?;
    let frame_bytes = (probe.width as usize) * (probe.height as usize) * 3;
    let total_frames = decoded.frame_count.min(decoded.data.len() / frame_bytes.max(1));
    if total_frames < 2 {
        return Err(ModelError::Execution(format!(
            "orbit expected >= 2 generated frames, got {total_frames}"
        )));
    }
    let first_frame = &decoded.data[..frame_bytes];
    let last_frame = &decoded.data[(total_frames - 1) * frame_bytes..total_frames * frame_bytes];
    let seam_psnr_db = compute_seam_psnr_db(
        first_frame,
        last_frame,
        probe.width as usize,
        probe.height as usize,
    )
    .map_err(|e| ModelError::Execution(e.to_string()))?;

    let loop_frame_count = match orbit_req.loop_mode {
        OrbitLoopMode::Pinned => {
            let p = plan_pinned_loop(
                total_frames,
                first_frame,
                last_frame,
                probe.width as usize,
                probe.height as usize,
            )
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            p.keep_frames
        }
        OrbitLoopMode::Bridged => {
            let frame_slices: Vec<&[u8]> = (0..total_frames)
                .map(|i| &decoded.data[i * frame_bytes..(i + 1) * frame_bytes])
                .collect();
            let b = plan_bridged_loop(&frame_slices, probe.width as usize, probe.height as usize)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            b.turn_frame.min(total_frames - 1).max(1)
        }
    };
    let loop_bytes = &decoded.data[..loop_frame_count * frame_bytes];

    ctx.set_stage("muxing");
    let mp4_bytes =
        mux_silent_orbit_mp4(&work_dir, probe.width, probe.height, loop_bytes, loop_frame_count)?;
    ctx.progress(1, 1);

    let orbit_meta = orbit_metadata_json();
    let mut video_fields = BTreeMap::new();
    video_fields.insert("num_frames".into(), json!(loop_frame_count as u32));
    video_fields.insert("fps".into(), json!(24));
    video_fields.insert("has_audio".into(), json!(false));
    video_fields.insert("keyframe_interval".into(), json!(1));
    video_fields.insert("seed".into(), json!(orbit_req.seed));
    video_fields.insert("metadata".into(), orbit_meta.clone());

    let mut extra_doc_fields = BTreeMap::new();
    extra_doc_fields.insert("orbit".into(), orbit_meta["orbit"].clone());
    extra_doc_fields.insert("backdrop".into(), json!(plan.backdrop.as_str()));
    extra_doc_fields.insert(
        "loop_mode".into(),
        json!(match orbit_req.loop_mode {
            OrbitLoopMode::Pinned => "pinned",
            OrbitLoopMode::Bridged => "bridged",
        }),
    );
    extra_doc_fields.insert("seam_psnr_db".into(), json!(seam_psnr_db));
    extra_doc_fields.insert("caption".into(), json!(plan.caption));
    extra_doc_fields.insert("seed".into(), json!(orbit_req.seed));

    let active_variant = minimax_h3_active_variant_name(fallback_variant, MinimaxH3Variant::Ref2va);
    let meta = ctx.run_meta_mut();
    meta.prompt = plan.caption.clone();
    meta.width = probe.width;
    meta.height = probe.height;
    meta.seed = orbit_req.seed;
    meta.peak_vram_bytes = meta.peak_vram_bytes.max(h3_out.peak_vram_bytes);
    meta.model_override = Some(active_variant);
    meta.video_fields = video_fields;
    meta.extra_doc_fields = extra_doc_fields;

    let _backdrop: OrbitBackdrop = plan.backdrop;
    let emitted = ctx.emit_video(
        mp4_bytes,
        "video/mp4",
        probe.width,
        probe.height,
        24.0,
        loop_frame_count as u32,
        false,
        Some(orbit_req.seed),
        Some(plan.caption),
    )?;
    Ok(ModelOutput::Video(emitted))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use strassen::author::{AuthorError, CheckpointWeightStore, MediaInfo, MediaKind};
    use strassen::exec::ExecError;
    use strassen::{Engine, SmArch};
    use strassen_media::mux::{Mp4AudioConfig, Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig, ffmpeg_available};
    use strassen_model::{HostAuthorSession, LocalRunHarness, ModelError};

    use super::*;

    #[test]
    fn reference_video_admission_budget_matches_qwen3_vl_layout_rows() {
        let mut cfg = strassen_llm::qwen3_vl::Qwen3VlVisionConfig::default_layout_config();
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
                let layout = strassen_llm::qwen3_vl::vl_layout_with_config(&cfg, &info).unwrap();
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

        let engine = Engine::cpu(SmArch::Sm89);
        let store = Arc::new(CheckpointWeightStore::new());
        let mut aux_host = HostAuthorSession::open_on_engine(engine, store, None).unwrap();
        let mut harness = LocalRunHarness::new();
        let mut ctx = harness.ctx().unwrap();

        let mut emitted_state = 0usize;
        let mut reset_count = 0usize;
        let mut drain_count = 0usize;
        let mut attempts = 0usize;
        let total_frames = 12usize;
        let frame_bytes = 64 * 64 * 3;

        let mut test_env = (&mut aux_host, &mut ctx);
        let frames_out = retry_streaming_decode_on_typed_oom(
            &mut test_env,
            |(_, c)| c.is_cancelled(),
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
            |(host, c), is_retry, w_slot, st| {
                attempts += 1;
                let w = w_slot.as_mut().unwrap();
                // Push 6 partial frames before failing on attempt 1 with a typed tile ExecError::OutOfMemory!
                let partial = vec![0x42u8; 6 * frame_bytes];
                w.push_rgb8_chunk(&partial, 6).unwrap();
                *st += 6;
                if !is_retry {
                    // Exercise the exact AuthorError::Exec(ExecError::OutOfMemory) -> MinimaxH3Error::Author
                    // -> HostAuthorSession::run_request_with -> ModelError::Strassen(Error::OutOfMemory) path!
                    return host.run_request_with(c, 1, &(), |_r, _| {
                        Box::pin(async move {
                            let inner: crate::Result<usize> = Err(crate::MinimaxH3Error::Author(
                                AuthorError::Exec(ExecError::OutOfMemory {
                                    location: "h3_vit_tile_window_1".into(),
                                    requested_bytes: 512 << 20,
                                    available_bytes: 128 << 20,
                                }),
                            ));
                            inner.map_err(|e| match e {
                                crate::MinimaxH3Error::Author(err) => err,
                                crate::MinimaxH3Error::Strassen(err) => AuthorError::Strassen(err),
                                other => AuthorError::InvalidOp {
                                    op: "h3_vit_video_decode".into(),
                                    detail: other.to_string(),
                                },
                            })
                        })
                    });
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

        let engine = Engine::cpu(SmArch::Sm89);
        let store = Arc::new(CheckpointWeightStore::new());
        let mut aux_host = HostAuthorSession::open_on_engine(engine, store, None).unwrap();
        let mut harness = LocalRunHarness::new();
        let mut ctx = harness.ctx().unwrap();

        for cancel_err in [
            AuthorError::Cancelled,
            AuthorError::Exec(ExecError::Cancelled),
        ] {
            let mut writer_slot = Some(Mp4StreamWriter::start(mp4_cfg.clone()).unwrap());
            let mut state = 0usize;
            let mut attempts = 0usize;
            let mut resets = 0usize;
            let mut cancel_env = (&mut aux_host, &mut ctx);
            let res: ModelResult<usize> = retry_streaming_decode_on_typed_oom(
                &mut cancel_env,
                |(_, c)| c.is_cancelled(),
                &mp4_cfg,
                &mut writer_slot,
                &mut state,
                |_| resets += 1,
                |_, _| panic!("cancellation must never trigger OOM drain"),
                |(host, c), _, _, _| {
                    attempts += 1;
                    let ce = match &cancel_err {
                        AuthorError::Cancelled => AuthorError::Cancelled,
                        _ => AuthorError::Exec(ExecError::Cancelled),
                    };
                    host.run_request_with(c, 1, &(), |_r, _| {
                        Box::pin(async move {
                            let inner: crate::Result<usize> = Err(crate::MinimaxH3Error::Author(ce));
                            inner.map_err(|e| match e {
                                crate::MinimaxH3Error::Author(err) => err,
                                crate::MinimaxH3Error::Strassen(err) => AuthorError::Strassen(err),
                                other => AuthorError::InvalidOp {
                                    op: "h3_vit_video_decode".into(),
                                    detail: other.to_string(),
                                },
                            })
                        })
                    })
                },
            );
            assert!(
                matches!(res, Err(ModelError::Cancelled)),
                "expected ModelError::Cancelled, got {res:?}"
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
            ModelError::Strassen(ref err) if crate::checkpoints::is_vram_oom_error(err)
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
}
