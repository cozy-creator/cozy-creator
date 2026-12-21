//! Live GPU/CPU execution engine for `MinimaxH3Plugin`:
//! - `MinimaxH3Session` (warm base DiT + lazy Video VAE + Audio VAE + `H3ReferenceMemo` +
//!   hot-swapped PDD-8 Turbo / Plate / ORB360 / Regenerate-2K adapters)
//! - `execute_minimax_h3_on_session` (standard `generate`/`edit`/`retake`/`fl2va_segment`/
//!   `ref2va_segment`, `concurrently(TE, VAE)` overlap, 6 GiB algorithmic activation striping,
//!   Option B multi-GPU Ulysses via `UlyssesContext`, Steppe-H3-Video latent 2× upscaling,
//!   canonical `256×256` tiled `H3ViTDecoder` with OOM retry via `VramReliever`, BT.709 H.264+AAC
//!   MP4 mux, and `AVContext` v3 `.safetensors` sidecar export)
//! - `execute_minimax_h3_upscale_on_session` (Open-H3-Regenerate-2K `upscale`/`regenerate_shot`)
//! - `execute_orbit_on_session` (Orbit 360° clockwise looping turntable over `MinimaxH3Session`)

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, UNIX_EPOCH};

use cozy_plugin_spec::ModelOutput;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use steppe_h3_video::{
    SteppeH3VideoConfig, SteppeH3VideoPipeline, SteppeH3VideoTransformer,
    looks_like_steppe_h3_video_component,
};
use strassen::adapter::{AttentionPolicy, InferenceProfile, LoraSet, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::engine::{Engine, ProcessGroup};
use strassen::model::RunCallbacks;
use strassen::weights::WeightLoader;
use strassen::{Error, Result, StepYieldGate};
use strassen_components::fixture::convert_bytes_to_f32;
use strassen_media::mux::{
    Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig, ffmpeg_available, splice_mp4_packet_copy,
    try_decode_wav_stereo_f32,
};
use strassen_model::{
    BinaryPacketReader, BinaryPacketWriter, EmittedSidecar, ModelError, ModelSession,
    Result as ModelResult, RunCtx, TapSample, TextEncodeRefMedia, TextEncodeRgbImage, WeightSlots,
};
use tensorfs::sha256::{digest as sha256_digest, hex_digest};
use tensorfs::store::Checkpoint;

use crate::audio_vae::{H3AudioVae, H3AudioVaeConfig};
use crate::checkpoints::{
    H3ReferenceMemo, H3ReferenceMemoKey, LoadedRegenerate2kOverlay,
    extract_orb360_lora_safetensors, extract_pdd8_component_safetensors,
    fit_cover_center_crop_rgb8, h3_trunk_need_set, is_vram_oom_error, live_weight_loader,
    load_base_adaln_tables_from_checkpoint, load_regenerate_2k_overlay_from_checkpoint,
    load_side_file_adaln_tables, load_standalone_peft_lora, minimax_h3_active_variant_name,
    parse_pdd8_adaln_tables_from_safetensors, resolve_effective_trunk,
};
use crate::H3_VAE_SPATIAL_COMPRESSION;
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
    Ref2VaPackedPlan, RefKind, RefLayoutEntry, VisualConditionLatent, clip_latent_frames,
    clip_size, pack_ref2va_noised_latents, within_ratio,
};
use crate::regenerate::{
    H3_VIDEO_LATENT_MEAN, H3_VIDEO_LATENT_STD, LatentResizer3D, LatentResizer3DConfig,
    Regenerate2kPlan, RegenerateResolution, blend_temporal_windows, interpolate_trilinear_f32,
};
use crate::runner::{H3BlockProgress, H3ProgressCallback, MinimaxH3Pipeline, MinimaxH3Weights};
use crate::story as h3_story;
use crate::video_vae::decoder::{
    H3ViTDecoder, H3ViTDecoderConfig, Rgb8FrameChunk, estimate_h3_video_decode_working_set_bytes,
    select_h3_video_decode_tiling,
};
use crate::video_vae::encoder::{H3VaeEncoder, H3VaeEncoderConfig};
use crate::video_vae::tiling::{
    CONDITION_POSTERIOR_SEED, H3SpatialDecodePlan, LatentStats, normalize_rgb8_frames_to_ncthw,
};
use crate::{
    H3_AUDIO_CHANNELS, H3_AUDIO_SAMPLING_RATE, H3_CANVAS_MULTIPLE, H3_DEFAULT_HEIGHT,
    H3_DEFAULT_WIDTH, H3_FPS, H3_MAX_DURATION_S, H3_MAX_FRAMES, H3_MIN_FRAMES,
    H3ActivationStripeConfig, H3DualSchedule, KeyframeAnchor, MinimaxH3Config,
    MinimaxH3Modulation, MinimaxH3Variant, align_num_frames, audio_latent_num_frames,
    patchify_video_latents, unpatchify_video_latents, video_latent_num_frames,
};

/// Resource key for per-invoke unbound slots (`BTreeMap<String, (String, String)>`).
pub const H3_INVOKE_UNBOUND_RESOURCE_KEY: &str = "invoke_unbound";
/// Resource key for per-invoke source raw digests (`BTreeMap<String, String>`).
pub const H3_INVOKE_SOURCES_DIGEST_KEY: &str = "invoke_sources_raw";
/// Resource key for active variant fallback name (`String`).
pub const H3_VARIANT_NAME_RESOURCE_KEY: &str = "variant_name";
/// Resource key for `Option<u64>` VRAM cap bytes.
pub const H3_VRAM_CAP_RESOURCE_KEY: &str = "vram_cap_bytes";

/// Qwen3-VL multimodal conditioner vision-token budget.
const H3_MAX_CONDITIONER_VISION_TOKENS: usize = 32_768;
/// Step-down ladder for Ref2VA picture reference short edges.
const H3_REF_SHORT_EDGE_LADDER: [u32; 6] = [2048, 1536, 1024, 768, 512, 256];
/// Initial scratch slab reservation (256 MiB) for strict-FP32 CUDA Audio VAE execution.
pub const H3_AUDIO_VAE_CUDA_SCRATCH_BYTES: usize = 256 * 1024 * 1024;
/// Compact initial scratch slab reservation (16 MiB) for strict-FP32 CUDA Audio VAE execution on
/// low-VRAM (`<= 8.5 GiB`) GPUs so `audio_ctx` does not pin 256 MiB of idle VMM scratch during
/// 50-block DiT denoising (`StepCtx` auto-grows cleanly on demand during audio decode).
pub const H3_AUDIO_VAE_LOW_VRAM_CUDA_SCRATCH_BYTES: usize = 16 * 1024 * 1024;
/// VRAM budget cutoff (`8.5 GiB`) below which MiniMax-H3 eagerly releases idle companion scratch
/// slabs across stage boundaries (`encode -> denoise -> audio/video decode`).
const H3_LOW_VRAM_SCRATCH_BUDGET_BYTES: u64 = 8 * (1u64 << 30) + 512 * (1u64 << 20);
/// Initial scratch slab reservation (64 MiB) for strict-FP32 CPU Audio VAE fallback.
pub const H3_AUDIO_VAE_CPU_SCRATCH_BYTES: usize = 64 * 1024 * 1024;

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

/// Resolve the per-invoke H3 edit plate LoRA checkpoint strictly from per-invoke sources
/// (`invoke_source.<slot>` / `invoke_source.edit.models.<slot>`), failing loudly on unbound or
/// conflicting sources.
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

/// Guard invoked before GPU load/execution: when `req.turbo == true`, at least one PDD-8 overlay
/// source MUST be bound so we never silently run the 8-step PDD-8 schedule on the un-distilled base.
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

/// Build the deterministic runtime adapter fingerprint list (PDD-8 Turbo overlay + plate LoRA +
/// caller/`orb360` LoRAs + canonical strength bits).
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
        format!(
            "{}:sha256:{}",
            self.mode.as_str(),
            self.checkpoint.id().sha256
        )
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
                "H3 adapter {:?} contains {} LyCORIS LoKr layers which require eager weight baking and cannot yet be applied via runtime LoraSet",
                loaded.name,
                loaded.lokr_layers.len()
            )));
        }
        if !loaded.adaln_curves.is_empty() {
            return Err(Error::Unsupported(format!(
                "H3 adapter {:?} contains {} AdaLN curve deltas which cannot yet be applied via runtime LoraSet",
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

/// Build the strict-FP32 [`StepCtx`] for `H3AudioVae`.
pub fn build_audio_vae_step_ctx(engine: &Arc<Engine>) -> Result<StepCtx> {
    if engine.is_cuda() {
        let scratch = if engine.vram_budget_bytes() <= H3_LOW_VRAM_SCRATCH_BUDGET_BYTES {
            H3_AUDIO_VAE_LOW_VRAM_CUDA_SCRATCH_BYTES
        } else {
            H3_AUDIO_VAE_CUDA_SCRATCH_BYTES
        };
        return StepCtx::with_engine(Arc::clone(engine), scratch);
    }
    Ok(StepCtx::new(H3_AUDIO_VAE_CPU_SCRATCH_BYTES))
}

/// Load `H3AudioVae` (strict `DType::F32` on `audio_ctx`) from a TensorFS `Checkpoint`.
pub fn load_audio_vae_from_checkpoint(
    checkpoint: &Checkpoint,
    audio_ctx: &StepCtx,
) -> Result<H3AudioVae> {
    let comp = checkpoint
        .component("audio_vae")
        .map_err(|e| Error::Weights(format!("missing `audio_vae` component: {e}")))?;
    let mut weights = BTreeMap::<String, Vec<f32>>::new();
    for tensor in &comp.tensors {
        let raw = checkpoint
            .read("audio_vae", &tensor.key)
            .map_err(|e| Error::Weights(format!("read audio_vae.{}: {e}", tensor.key)))?;
        let dtype_str = match &tensor.dtype {
            tensorfs::format::Dtype::F32 => "F32",
            tensorfs::format::Dtype::BF16 => "BF16",
            tensorfs::format::Dtype::F16 => "F16",
            other => {
                return Err(Error::Weights(format!(
                    "unsupported audio_vae tensor {} dtype {other:?} (expected F32/BF16/F16)",
                    tensor.key
                )));
            }
        };
        let vals = convert_bytes_to_f32(dtype_str, &raw)
            .map_err(|e| Error::Weights(format!("decode audio_vae.{}: {e}", tensor.key)))?;
        weights.insert(tensor.key.clone(), vals);
    }
    H3AudioVae::from_f32_weights(H3AudioVaeConfig::canonical(), &weights, audio_ctx)
        .map_err(|e| Error::Config(format!("H3AudioVae::from_f32_weights failed: {e}")))
}

// ============================================================================
// RAII Guards & Warm Sessions (`MinimaxH3Session` & `MinimaxH3FollowerSession`)
// ============================================================================

struct H3PipelineSessionGuard<'a> {
    pipeline: &'a mut MinimaxH3Pipeline,
    detach_adapters_on_drop: bool,
    clear_dist_on_drop: bool,
    clear_ctx_on_drop: bool,
    release_ephemeral_on_drop: bool,
}

impl<'a> H3PipelineSessionGuard<'a> {
    #[allow(clippy::too_many_arguments)]
    fn attach(
        pipeline: &'a mut MinimaxH3Pipeline,
        dist: Option<Option<Arc<ProcessGroup>>>,
        loras: Option<Arc<LoraSet>>,
        pdd8_heads: Option<Arc<PddOutputHeads>>,
        adaln_tables: Option<Arc<AdalnPrunedHostTables>>,
        detach_adapters_on_drop: bool,
        clear_dist_on_drop: bool,
        clear_ctx_on_drop: bool,
        release_ephemeral_on_drop: bool,
    ) -> Self {
        if let Some(dist) = dist {
            pipeline.set_dist(dist);
        }
        pipeline.set_loras(loras);
        pipeline.set_pdd8_heads(pdd8_heads);
        pipeline.set_adaln_tables(adaln_tables);
        Self {
            pipeline,
            detach_adapters_on_drop,
            clear_dist_on_drop,
            clear_ctx_on_drop,
            release_ephemeral_on_drop,
        }
    }

    fn pipeline(&mut self) -> &mut MinimaxH3Pipeline {
        self.pipeline
    }

    fn preserve_warm_dist_on_drop(&mut self) {
        self.clear_dist_on_drop = false;
    }
}

impl Drop for H3PipelineSessionGuard<'_> {
    fn drop(&mut self) {
        if self.detach_adapters_on_drop {
            self.pipeline.set_loras(None);
            self.pipeline.set_pdd8_heads(None);
            self.pipeline.set_adaln_tables(None);
        }
        if self.clear_dist_on_drop {
            self.pipeline.set_dist(None);
        }
        if self.clear_ctx_on_drop {
            self.pipeline.clear_cached_ctx();
        }
        if self.release_ephemeral_on_drop {
            self.pipeline.engine().release_ephemeral_buffers();
        }
    }
}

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

/// Resident warm [`ModelSession`] for `MinimaxH3Plugin` (shared across `generate`, `edit`,
/// `retake`, `fl2va_segment`, `ref2va_segment`, `upscale`, `regenerate_shot`, and `orbit`).
pub struct MinimaxH3Session {
    pub engine: Arc<Engine>,
    pub model_cfg: MinimaxH3Config,
    pub pipeline: MinimaxH3Pipeline,
    pub video_encoder: Option<H3VaeEncoder>,
    pub video_decoder: Option<H3ViTDecoder>,
    pub audio_ctx: Option<StepCtx>,
    pub audio_vae: Option<H3AudioVae>,
    active_turbo: bool,
    adapters_initialized: bool,
    active_vae_quant_policy: QuantPolicy,
    active_adapters: Vec<H3AdapterFingerprint>,
    adapters: CachedH3Adapters,
    vae_identity: String,
    reference_memo: H3ReferenceMemo,
}

impl MinimaxH3Session {
    /// Load a fresh resident [`MinimaxH3Session`] onto `engine` from `weights`, validating Video
    /// VAE and (optionally required) Audio VAE metadata BEFORE allocating 18B DiT VRAM, while
    /// keeping `H3ViTDecoder` and `H3AudioVae` weight loading lazy until needed (`ev-025`).
    pub fn load_from_weights(
        engine: Arc<Engine>,
        weights: &WeightSlots,
        requested_trunk: MinimaxH3Variant,
        vae_int8: bool,
        require_audio_vae: bool,
        stripe_override: Option<H3ActivationStripeConfig>,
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
        let mut cfg =
            MinimaxH3Config::from_component(comp).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        if let Some(needs) = h3_trunk_need_set(primary_ck, trunk_name)? {
            WeightLoader::prefetch_needed(primary_ck, &needs)?;
            cfg.modulation = MinimaxH3Modulation::AdalnPruned;
        }

        let quant_policy = weights
            .resource::<QuantPolicy>("quant_policy")
            .map(|p| (*p).clone())
            .unwrap_or_else(QuantPolicy::auto);
        let loader = live_weight_loader(
            Arc::clone(&engine),
            Arc::clone(primary_ck),
            trunk_name,
            quant_policy,
        )?
        .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);

        let (dit_weights, _empty_loras) = MinimaxH3Weights::load_with_loras(&cfg, &loader, None)?;
        let mut pipeline = MinimaxH3Pipeline::new(Arc::clone(&engine), dit_weights, true);
        if let Some(sc) = stripe_override {
            pipeline = pipeline.with_activation_striping(Some(sc));
        }

        let init_profile = if vae_int8 {
            InferenceProfile::Fast
        } else {
            InferenceProfile::Quality
        };
        let vae_quant_policy = crate::video_vae::resolve_h3_vae_quant_policy(
            crate::video_vae::H3DecoderMode::Video3d,
            crate::video_vae::H3_VAE_INT8_MIN_TILE_TOKENS,
            init_profile,
            engine.arch(),
        );
        let vae_identity = format!("{}:{vae_comp_name}", vae_ck.id().sha256);

        Ok(Self {
            engine,
            model_cfg: cfg,
            pipeline,
            video_encoder: None,
            video_decoder: None,
            audio_ctx: None,
            audio_vae: None,
            active_turbo: false,
            adapters_initialized: false,
            active_vae_quant_policy: vae_quant_policy,
            active_adapters: Vec::new(),
            adapters: CachedH3Adapters::default(),
            vae_identity,
            reference_memo: H3ReferenceMemo::default_bounded(),
        })
    }

    fn ensure_video_decoder(
        &mut self,
        vae_ck: &Arc<Checkpoint>,
        vae_comp_name: &str,
        desired_quant_policy: QuantPolicy,
    ) -> ModelResult<()> {
        let identity = format!("{}:{vae_comp_name}", vae_ck.id().sha256);
        if self.video_decoder.is_some()
            && self.active_vae_quant_policy == desired_quant_policy
            && self.vae_identity == identity
        {
            return Ok(());
        }
        let t0 = Instant::now();
        self.video_decoder = None;
        let vae_dec_cfg = vae_ck
            .component(vae_comp_name)
            .ok()
            .and_then(|c| H3ViTDecoderConfig::from_component(c, crate::video_vae::decoder::H3DecoderMode::Video3d).ok())
            .unwrap_or_else(H3ViTDecoderConfig::video_3d);
        let loader = live_weight_loader(Arc::clone(&self.engine), Arc::clone(vae_ck), vae_comp_name, desired_quant_policy.clone())?;
        self.video_decoder = Some(
            H3ViTDecoder::load(vae_dec_cfg, &loader)
                .map_err(|e| ModelError::Execution(format!("H3ViTDecoder::load failed: {e}")))?,
        );
        self.active_vae_quant_policy = desired_quant_policy;
        self.vae_identity = identity;
        tracing::info!(load_ms = format_args!("{:.2}", t0.elapsed().as_secs_f64() * 1000.0), "MiniMax-H3 lazily loaded H3ViTDecoder post-denoise");
        Ok(())
    }

    fn ensure_audio_vae(
        &mut self,
        audio_vae_ck: &Arc<Checkpoint>,
        stage: &'static str,
    ) -> ModelResult<(&H3AudioVae, &mut StepCtx)> {
        if self.audio_ctx.is_none() {
            self.audio_ctx = Some(build_audio_vae_step_ctx(&self.engine)?);
        }
        if self.audio_vae.is_none() {
            let t0 = Instant::now();
            let loaded = load_audio_vae_from_checkpoint(audio_vae_ck, self.audio_ctx.as_ref().expect("audio_ctx"))?;
            tracing::info!(stage, load_ms = format_args!("{:.2}", t0.elapsed().as_secs_f64() * 1000.0), "MiniMax-H3 lazily loaded H3AudioVae");
            self.audio_vae = Some(loaded);
        }
        Ok((self.audio_vae.as_ref().expect("audio_vae"), self.audio_ctx.as_mut().expect("audio_ctx")))
    }
}

impl ModelSession for MinimaxH3Session {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn supports_host_ram_demotion(&self) -> bool {
        self.engine.use_vmm_streaming()
    }

    fn set_loras(&mut self, set: Arc<LoraSet>) -> ModelResult<()> {
        let opt = (!set.is_empty()).then_some(set);
        self.pipeline.set_loras(opt);
        self.adapters_initialized = false;
        Ok(())
    }

    fn release_scratch(&mut self) {
        if let Some(ref mut vdec) = self.video_decoder {
            vdec.clear_graph_state();
        }
        self.pipeline.set_dist(None);
        self.pipeline.clear_cached_ctx();
        if let Some(ref mut actx) = self.audio_ctx {
            let _ = actx.release_idle_run_leases();
        }
        self.engine.release_ephemeral_buffers();
    }

    fn demote(&mut self) {
        self.release_scratch();
        self.engine.reclaim_own_vmm_weights();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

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
// Progress & Cancel Callbacks Bridging `MinimaxH3Pipeline` <-> `RunCtx`
// ============================================================================

struct SinkRunCallbacks<'a> {
    report_steps: bool,
    sink: &'a mut dyn strassen_model::RunProgressSink,
    cancel: Arc<AtomicBool>,
    yield_gate: Option<Arc<StepYieldGate>>,
}

impl RunCallbacks for SinkRunCallbacks<'_> {
    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
        self.yield_gate.clone()
    }

    fn on_progress(&mut self, step: usize, total_steps: usize, sigma: f64) {
        if self.report_steps {
            self.sink.on_progress(step, total_steps, Some(sigma));
        }
    }
}

impl H3ProgressCallback for SinkRunCallbacks<'_> {
    fn on_block_progress(&mut self, _progress: H3BlockProgress) {
        // Emit a same-stage liveness heartbeat during slow low-VRAM 50-block striping (`GV-82`);
        // `cozy-runtime::server::send_stage_frame` turns repeated same-stage notifications into
        // empty-stage `SubstepProgress` heartbeats that reset `busy_without_progress` without
        // disturbing `completed/total` steps or `step_ms` / `step_steady_ms` ETA math.
        self.sink.on_stage("denoising");
    }
}

// ============================================================================
// Media Decoding, Conditioning, Reference Memo & Tiled VAE Decode Helpers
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
    if raw_w == 0 || raw_h == 0 {
        return Err(Error::Config(format!(
            "reference image must have positive dimensions, got {raw_w}x{raw_h}"
        )));
    }
    if short_edge == 0 {
        return Err(Error::Config(
            "reference image short_edge must be positive".into(),
        ));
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
    ((w as usize) * (h as usize)) / (16 * 16 * 2 * 2)
}

fn reference_video_vision_tokens(w: u32, h: u32, num_frames_24fps: usize) -> usize {
    let sampled_frames = num_frames_24fps.div_ceil(12).max(1);
    let temporal_blocks = sampled_frames.div_ceil(2);
    let spatial_tokens = reference_image_vision_tokens(w, h);
    temporal_blocks * spatial_tokens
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
    let duration_s = (num_frames as f64) / src_fps;
    let target_frames = (duration_s * target_fps).round().max(1.0) as usize;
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
    let end_sample = start_sample + win_len as isize;
    let copy_lo = start_sample.max(0);
    let copy_hi = end_sample.min(src_len);
    if copy_hi > copy_lo {
        let dst_off = (copy_lo - start_sample) as usize;
        let src_lo = copy_lo as usize;
        let src_hi = copy_hi as usize;
        let count = src_hi - src_lo;
        out_l[dst_off..dst_off + count].copy_from_slice(&left[src_lo..src_hi]);
        out_r[dst_off..dst_off + count].copy_from_slice(&right[src_lo..src_hi]);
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
    let mut raw_image_dims: Vec<(u32, u32)> = Vec::new();
    let mut video_tokens: usize = 0;

    for r in references {
        match r.kind {
            RefKind::Image => {
                let (raw_w, raw_h, raw_rgb) = decode_image_source(&r.source)?;
                raw_image_dims.push((raw_w, raw_h));
                slots.push(RawRefSlot::Image {
                    w: raw_w,
                    h: raw_h,
                    rgb: raw_rgb,
                });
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
        key: Option<H3ReferenceMemoKey>,
        ncthw: Vec<f32>,
        num_frames: usize,
        height: u32,
        width: u32,
    },
}

#[allow(clippy::too_many_arguments)]
fn build_reference_memo_key(
    vae_identity: &str,
    engine: &Engine,
    encoder: Option<&H3VaeEncoder>,
    rgb_frames: &[u8],
    num_frames: usize,
    height: u32,
    width: u32,
    v_channels: usize,
) -> H3ReferenceMemoKey {
    let device_kind = if engine.is_cuda() { "cuda" } else { "cpu" };
    let encoder_dtype = if encoder.is_none() {
        "synthetic"
    } else if engine.is_cuda() {
        "bf16"
    } else {
        "f32"
    };
    H3ReferenceMemoKey {
        vae_identity: vae_identity.to_owned(),
        device_kind,
        encoder_dtype,
        num_frames,
        height,
        width,
        v_channels,
        seed: CONDITION_POSTERIOR_SEED,
        pixels_sha256: sha256_digest(rgb_frames),
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_visual_condition_ncthw(
    encoder: Option<&H3VaeEncoder>,
    ctx: &StepCtx,
    ncthw: &[f32],
    num_frames: usize,
    height: u32,
    width: u32,
    v_channels: usize,
    allow_synthetic_fallbacks: bool,
) -> Result<([usize; 5], Vec<f32>)> {
    if let Some(enc) = encoder {
        let shape = [1, 3, num_frames, height as usize, width as usize];
        let x = if ctx.engine().is_cuda() {
            ctx.from_host_f32_as_bf16(ncthw, shape)?
        } else {
            ctx.from_host_f32(ncthw, shape)?
        };
        let z = enc
            .encode_condition(ctx, &x, true, Some(CONDITION_POSTERIOR_SEED))
            .map_err(|e| Error::Config(format!("H3VaeEncoder::encode_condition failed: {e}")))?;
        let shape = [z.dim(0)?, z.dim(1)?, z.dim(2)?, z.dim(3)?, z.dim(4)?];
        let vals = ctx.to_host_f32(&z.contiguous(ctx)?)?;
        return Ok((shape, vals));
    }
    if !allow_synthetic_fallbacks {
        return Err(Error::Config(
            "MiniMax-H3 visual reference encoding requires loaded `H3VaeEncoder` weights; refusing synthetic latent placeholder".into(),
        ));
    }
    let f_lat = if num_frames <= 1 {
        1usize
    } else {
        clip_latent_frames(num_frames as u32).unwrap_or(2) as usize
    };
    let h_lat = (height / H3_VAE_SPATIAL_COMPRESSION).max(2) as usize;
    let w_lat = (width / H3_VAE_SPATIAL_COMPRESSION).max(2) as usize;
    let total = v_channels * f_lat * h_lat * w_lat;
    let mut out = vec![0.0f32; total];
    let stride = ncthw.len().max(1);
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = ncthw[(i * 7) % stride] * 0.1;
    }
    Ok(([1, v_channels, f_lat, h_lat, w_lat], out))
}

#[allow(clippy::too_many_arguments)]
fn prepare_visual_condition(
    encoder: Option<&H3VaeEncoder>,
    ctx: &StepCtx,
    rgb_frames: &[u8],
    num_frames: usize,
    height: u32,
    width: u32,
    v_channels: usize,
    allow_synthetic_fallbacks: bool,
    overlap_gpu_vae: bool,
    reference_memo: &mut Option<(&mut H3ReferenceMemo, &str)>,
) -> Result<PreparedVisualCondition> {
    let key = reference_memo.as_ref().map(|(_, vae_id)| {
        build_reference_memo_key(
            vae_id,
            ctx.engine(),
            encoder,
            rgb_frames,
            num_frames,
            height,
            width,
            v_channels,
        )
    });
    if let (Some((memo, _)), Some(k)) = (reference_memo.as_mut(), key.as_ref())
        && let Some((shape, latents)) = memo.get(k)
    {
        return Ok(PreparedVisualCondition::Cached { shape, latents });
    }
    let ncthw =
        normalize_rgb8_frames_to_ncthw(rgb_frames, num_frames, height as usize, width as usize)
            .map_err(|e| Error::Config(format!("normalize_rgb8_frames_to_ncthw failed: {e}")))?;
    if overlap_gpu_vae {
        let (shape, latents) = encode_visual_condition_ncthw(
            encoder,
            ctx,
            &ncthw,
            num_frames,
            height,
            width,
            v_channels,
            allow_synthetic_fallbacks,
        )?;
        if let (Some((memo, _)), Some(k)) = (reference_memo.as_mut(), key) {
            memo.insert(k, shape, latents.clone());
        }
        Ok(PreparedVisualCondition::Cached { shape, latents })
    } else {
        Ok(PreparedVisualCondition::PendingEncode {
            key,
            ncthw,
            num_frames,
            height,
            width,
        })
    }
}

fn finish_visual_condition(
    prep: PreparedVisualCondition,
    encoder: Option<&H3VaeEncoder>,
    ctx: &StepCtx,
    v_channels: usize,
    allow_synthetic_fallbacks: bool,
    reference_memo: &mut Option<(&mut H3ReferenceMemo, &str)>,
) -> Result<([usize; 5], Vec<f32>)> {
    match prep {
        PreparedVisualCondition::Cached { shape, latents } => Ok((shape, latents)),
        PreparedVisualCondition::PendingEncode {
            key,
            ncthw,
            num_frames,
            height,
            width,
        } => {
            if let (Some((memo, _)), Some(k)) = (reference_memo.as_mut(), key.as_ref())
                && let Some((shape, latents)) = memo.get_if_present(k)
            {
                return Ok((shape, latents));
            }
            let (shape, latents) = encode_visual_condition_ncthw(
                encoder,
                ctx,
                &ncthw,
                num_frames,
                height,
                width,
                v_channels,
                allow_synthetic_fallbacks,
            )?;
            if let (Some((memo, _)), Some(k)) = (reference_memo.as_mut(), key) {
                memo.insert(k, shape, latents.clone());
            }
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
        let end = start + target_ticks * a_channels;
        trimmed.extend_from_slice(&rows[start..end]);
    }
    trimmed
}

fn encode_audio_condition_rows(
    audio_vae: Option<&H3AudioVae>,
    ctx: Option<&StepCtx>,
    left: &[f32],
    right: &[f32],
    a_channels: usize,
    allow_synthetic_fallbacks: bool,
) -> Result<Vec<f32>> {
    let n_samples = left.len().min(right.len());
    if let (Some(avae), Some(ctx)) = (audio_vae, ctx) {
        let hop = avae.config().hop_length();
        let padded = n_samples.max(hop).div_ceil(hop) * hop;
        let mut stereo = vec![0.0f32; 2 * padded];
        stereo[..n_samples].copy_from_slice(&left[..n_samples]);
        stereo[padded..padded + n_samples].copy_from_slice(&right[..n_samples]);
        ctx.begin_step();
        let encoded = ctx.scope(|s| {
            let pcm = s.from_host_f32(&stereo, [2, padded])?;
            let packed = avae
                .encode_stereo(s, &pcm)
                .map_err(|e| Error::Config(format!("H3AudioVae::encode_stereo failed: {e}")))?;
            s.to_host_f32(&packed)
        });
        ctx.begin_step();
        return encoded;
    }
    if !allow_synthetic_fallbacks {
        return Err(Error::Config(
            "MiniMax-H3 audio reference encoding requires loaded `H3AudioVae` weights; refusing synthetic audio placeholder".into(),
        ));
    }
    let n_aud = (n_samples / 800).max(1);
    let mut out = vec![0.0f32; (H3_AUDIO_CHANNELS as usize) * n_aud * a_channels];
    let half = out.len() / 2;
    for (i, dst) in out.iter_mut().enumerate() {
        let s = if i < half {
            left.get(i % n_samples.max(1)).copied().unwrap_or(0.0)
        } else {
            right.get(i % n_samples.max(1)).copied().unwrap_or(0.0)
        };
        *dst = s * 0.1;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_h3_video_decode_attempt<S>(
    engine: &Arc<Engine>,
    pipeline: Option<&mut MinimaxH3Pipeline>,
    vdec: &mut H3ViTDecoder,
    z_host_f32: &[f32],
    latent_shape: [usize; 5],
    attn_policy: AttentionPolicy,
    plan: H3SpatialDecodePlan,
    mp4_writer_slot: &mut Option<Mp4StreamWriter>,
    state: &mut S,
    on_frames: &mut impl FnMut(&mut S, &mut Mp4StreamWriter, Rgb8FrameChunk) -> crate::Result<()>,
) -> Result<usize> {
    let writer = mp4_writer_slot
        .as_mut()
        .expect("mp4_writer initialized before H3ViTDecoder streaming decode");
    let map_err = |err: crate::MinimaxH3Error| match err {
        crate::MinimaxH3Error::Strassen(Error::OutOfMemory(msg)) => {
            Error::OutOfMemory(format!("H3ViTDecoder streaming decode failed: {msg}"))
        }
        other => Error::Kernel(format!("H3ViTDecoder streaming decode failed: {other}")),
    };
    let is_cuda = engine.is_cuda();
    // On VMM-backed CUDA engines (`use_vmm_streaming() == true`), growing the borrowed scratch
    // slab maps additional physical pages at the exact same base VA with zero DiT `StepGraph`
    // invalidation — so do NOT artificially clamp `tile_batch_size` to a small borrowed slab
    // (especially multi-GPU Rank-0's sharded DiT slab when DiT scratch is idle during VAE decode).
    // Only preserve slab capacity on non-VMM single-GPU raw slabs where growth moves the base VA.
    let preserve_slab = !engine.use_vmm_streaming()
        && pipeline
            .as_deref()
            .is_some_and(|p| p.cached_ctx_world_size() <= 1);
    if let Some(pipe) = pipeline
        && let Some(res) = pipe.with_cached_ctx_mut(|dec_ctx| {
            dec_ctx.replace_attn_policy(attn_policy.clone());
            let z_tensor = if is_cuda {
                dec_ctx.from_host_f32_as_bf16(z_host_f32, latent_shape)?
            } else {
                dec_ctx.from_host_f32(z_host_f32, latent_shape)?
            };
            vdec.decode_video_streaming_rgb8_with_plan_options(
                dec_ctx,
                &z_tensor,
                plan,
                preserve_slab,
                |chunk| on_frames(state, writer, chunk),
            )
            .map_err(map_err)
        })
    {
        return res;
    }

    let mut dec_ctx =
        StepCtx::with_engine(Arc::clone(engine), 128 * 1024 * 1024)?.with_attn_policy(attn_policy);
    let z_tensor = if is_cuda {
        dec_ctx.from_host_f32_as_bf16(z_host_f32, latent_shape)?
    } else {
        dec_ctx.from_host_f32(z_host_f32, latent_shape)?
    };
    vdec.decode_video_streaming_rgb8_with_plan_options(
        &mut dec_ctx,
        &z_tensor,
        plan,
        false,
        |chunk| on_frames(state, writer, chunk),
    )
    .map_err(map_err)
}

#[allow(clippy::too_many_arguments)]
fn decode_h3_video_with_canonical_tiling_and_oom_retry<S>(
    engine: &Arc<Engine>,
    mut pipeline: Option<&mut MinimaxH3Pipeline>,
    vdec: &mut H3ViTDecoder,
    z_host_f32: &[f32],
    latent_shape: [usize; 5],
    attn_policy: AttentionPolicy,
    ctx: &RunCtx<'_>,
    mp4_cfg: &Mp4StreamWriterConfig,
    mp4_writer_slot: &mut Option<Mp4StreamWriter>,
    state: &mut S,
    mut on_reset: impl FnMut(&mut S),
    mut on_frames: impl FnMut(&mut S, &mut Mp4StreamWriter, Rgb8FrameChunk) -> crate::Result<()>,
) -> Result<usize> {
    let pix_h = latent_shape[3].saturating_mul(vdec.config.patch_size_s.max(1));
    let pix_w = latent_shape[4].saturating_mul(vdec.config.patch_size_s.max(1));

    let query_free = || -> u64 {
        engine
            .mem_info()
            .map_or(0, |(used, total)| total.saturating_sub(used))
    };
    let mut free_vram = query_free();
    let pipeline_scratch_avail = pipeline
        .as_deref()
        .map_or(0, MinimaxH3Pipeline::cached_scratch_capacity_bytes);
    let mut effective_free = free_vram.saturating_add(pipeline_scratch_avail);
    let plan = select_h3_video_decode_tiling(&vdec.config, pix_h, pix_w, effective_free);
    let needed_bytes =
        estimate_h3_video_decode_working_set_bytes(&vdec.config, pix_h, pix_w, plan, effective_free);
    let min_tiled_bytes =
        estimate_h3_video_decode_working_set_bytes(&vdec.config, pix_h, pix_w, plan, 0);
    if engine.is_cuda() && effective_free > 0 && effective_free < needed_bytes {
        let _ = engine.trim_device_graph_mempool();
        ctx.release_ephemera_on(engine);
        free_vram = query_free();
        effective_free = free_vram.saturating_add(pipeline_scratch_avail);
        if effective_free < min_tiled_bytes {
            if let Some(pipe) = pipeline.as_mut() {
                pipe.clear_cached_ctx();
            }
            ctx.relieve_vram_for_decode(engine, min_tiled_bytes, false);
            free_vram = query_free();
            effective_free = free_vram;
        }
    }

    tracing::info!(
        pix_h,
        pix_w,
        free_mib = free_vram >> 20,
        reusable_slab_mib = pipeline_scratch_avail >> 20,
        effective_free_mib = effective_free >> 20,
        needed_mib = needed_bytes >> 20,
        min_tiled_mib = min_tiled_bytes >> 20,
        plan = ?plan,
        "H3ViTDecoder selected spatial video decode plan"
    );

    match run_h3_video_decode_attempt(
        engine,
        pipeline.as_deref_mut(),
        vdec,
        z_host_f32,
        latent_shape,
        attn_policy.clone(),
        plan,
        mp4_writer_slot,
        state,
        &mut on_frames,
    ) {
        Ok(frames) => Ok(frames),
        Err(err) if is_vram_oom_error(&err) => {
            tracing::warn!(
                error = %err,
                plan = ?plan,
                "H3ViTDecoder hit VRAM OOM; aggressively reclaiming VRAM + cozy-llama and restarting MP4 writer on canonical tiling"
            );
            vdec.clear_graph_state();
            if let Some(pipe) = pipeline {
                pipe.clear_cached_ctx();
            }
            on_reset(state);
            drop(mp4_writer_slot.take());
            *mp4_writer_slot = Some(Mp4StreamWriter::start(mp4_cfg.clone()).map_err(|e| {
                Error::Config(format!("Mp4StreamWriter::start retry failed: {e}"))
            })?);
            ctx.relieve_vram_for_decode(engine, min_tiled_bytes, true);
            run_h3_video_decode_attempt(
                engine,
                None,
                vdec,
                z_host_f32,
                latent_shape,
                attn_policy,
                plan,
                mp4_writer_slot,
                state,
                &mut on_frames,
            )
        }
        Err(err) => Err(err),
    }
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
    if frames == 0 || summary.frames_written != frames
        || summary.has_audio != audio || (audio && summary.audio_samples_written == 0)
    {
        return Err(ModelError::Execution(format!(
            "incomplete H3 mux: wrote {}/{} frames and {} audio samples (audio expected: {audio})",
            summary.frames_written, frames, summary.audio_samples_written
        )));
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn mux_checks_actual_frames_and_audio_before_publication() {
    let mut written = strassen_media::mux::Mp4WriteSummary {
        output_path: Default::default(),
        frames_written: 362,
        has_audio: true,
        audio_samples_written: 480_000,
    };
    assert!(check_mux(&written, 362, true).is_ok());
    assert!(check_mux(&written, 363, true).is_err());
    written.audio_samples_written = 0;
    assert!(check_mux(&written, 362, true).is_err());
    written.has_audio = false;
    assert!(check_mux(&written, 362, false).is_ok());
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

    // Hot-swap runtime adapters / PDD-8 Turbo in-place without reloading 30 GB base weights.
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
        session.adapters = CachedH3Adapters::from_built(built);
        session.active_turbo = req.turbo;
        session.active_adapters = requested_adapters.clone();
        session.adapters_initialized = true;
        tracing::info!(
            turbo = req.turbo,
            adapters = requested_adapters.len(),
            swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
            "MiniMax-H3 hot-swapped runtime adapters/PDD-8 on warm base session (0 base weight reload)"
        );
    }

    // Apply host-resolved profile & attention backend override cleanly.
    let eff_profile = ctx.profile();
    let eff_attn_backend = ctx.attention_backend().or(req.attention_backend);
    let mut eff_req = req.clone();
    eff_req.profile = eff_profile;
    eff_req.attention_backend = eff_attn_backend;

    let ulysses = ctx.ulysses().cloned();
    if let Some(ref u) = ulysses
        && u.is_follower()
    {
        let engine = Arc::clone(&session.engine);
        let raw = u.broadcast_host_bytes(&engine, None)?;
        let (mut plan, mut clip_rows, schedule, hidden_states_bf16) =
            unpack_h3_broadcast_packet(&raw)?;
        let built_adapters = session.adapters.to_built();
        let attn_policy = eff_req.resolve_attention_policy(engine.arch())?;
        let cancel_token = Arc::clone(ctx.cancellation());
        let yield_gate = ctx.yield_gate().cloned();
        let pg = Arc::clone(u.process_group());
        engine.make_current()?;
        let mut f_guard = H3PipelineSessionGuard::attach(
            &mut session.pipeline,
            Some(Some(Arc::clone(&pg))),
            built_adapters.lora_set,
            built_adapters.pdd8_heads,
            built_adapters.adaln_tables,
            false,
            true,
            false,
            true,
        );
        f_guard.pipeline().set_yield_gate(yield_gate.clone());
        let clips_opt = clip_rows.releases().then_some(&mut clip_rows);
        let mut cb = strassen_model::denoise::follower_callbacks(
            Arc::clone(&cancel_token),
            yield_gate,
        );
        let denoise = f_guard.pipeline().denoise_ref2va(
            &mut plan,
            clips_opt,
            &schedule,
            &hidden_states_bf16,
            QuantPolicy::auto(),
            attn_policy,
            &mut cb,
        )?;
        let gather_res = if cancel_token.load(Ordering::Acquire) {
            Ok(())
        } else {
            f_guard
                .pipeline()
                .gather_ref2va_targets_to_rank0(&plan, &denoise)
                .map(|_| ())
        };
        drop(denoise);
        if gather_res.is_ok() && !pg.is_poisoned() && !cancel_token.load(Ordering::Acquire) {
            f_guard.preserve_warm_dist_on_drop();
        }
        gather_res?;
        if cancel_token.load(Ordering::Acquire) {
            return Err(ModelError::Cancelled);
        }
        let peak_vram_bytes = engine.mem_info().map_or(0, |(used, _)| used);
        return Ok(MinimaxH3ExecOutput::follower_completed(peak_vram_bytes));
    }

    // Keep `H3ViTDecoder` strictly lazy until post-denoise Step 8, and only load `H3AudioVae`
    // pre-denoise when the request actually carries audio/video conditioning that requires audio
    // encoding (T2VA, FL2VA keyframes, and image-only Ref2VA defer Audio VAE until Step 7).
    let desired_vae_quant_policy = crate::video_vae::resolve_h3_vae_quant_policy(
        crate::video_vae::H3DecoderMode::Video3d,
        crate::video_vae::H3_VAE_INT8_MIN_TILE_TOKENS,
        eff_req.profile,
        session.engine.arch(),
    );

    if minimax_h3_request_needs_audio_encoder(&eff_req)
        && let Some(ck) = audio_vae_ck
    {
        let _ = session.ensure_audio_vae(ck, "pre_denoise")?;
    }

    let plate_adapter = plate
        .map(|p| p.receipt(session.adapters.lora_set.as_deref()))
        .transpose()?;

    if minimax_h3_request_needs_video_encoder(&eff_req) && session.video_encoder.is_none() {
        let v_enc_loader = live_weight_loader(
            Arc::clone(&session.engine),
            Arc::clone(vae_ck),
            vae_comp_name,
            QuantPolicy::force_bf16(),
        )?;
        let video_encoder = H3VaeEncoder::load(H3VaeEncoderConfig::canonical(), &v_enc_loader)
            .map_err(|e| ModelError::Execution(format!("H3VaeEncoder::load failed: {e}")))?;
        session.video_encoder = Some(video_encoder);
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
        let steppe_loader = live_weight_loader(
            Arc::clone(&session.engine),
            Arc::clone(steppe_ck),
            &steppe_comp_name,
            QuantPolicy::force_bf16(),
        )?;
        let steppe_model = SteppeH3VideoTransformer::load(steppe_cfg, &steppe_loader).map_err(
            |e| ModelError::Execution(format!("SteppeH3VideoTransformer::load failed: {e}")),
        )?;
        Some(SteppeH3VideoPipeline::new(
            Arc::clone(&session.engine),
            steppe_model,
        ))
    } else {
        None
    };

    let (work_dir, _tmp_dir) = resolve_work_dir(ctx)?;
    let engine = Arc::clone(&session.engine);
    let cfg = session.pipeline.config().clone();
    let v_channels = cfg.in_channels as usize;
    let a_channels = cfg.audio_in_channels as usize;
    let text_dim = cfg.text_dim as usize;
    let patch_u32 = [
        cfg.patch_size[0] as u32,
        cfg.patch_size[1] as u32,
        cfg.patch_size[2] as u32,
    ];
    let device_ctx = StepCtx::with_engine(Arc::clone(&engine), 128 * 1024 * 1024)?;

    // 1. Decode public references & keyframe anchors + retake window plan.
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
                    "invalid retake window: start {:.2}s (frame {start_f}) is at or past source \
                     video end ({total_f} frames at {H3_FPS} fps)",
                    retake.start_s
                )));
            }
            let plan = RetakePlan::plan(start_f, end_f, total_f, false, None)
                .map_err(|e| ModelError::InvalidInput(format!("invalid retake window: {e}")))?;
            if plan.lengths.len() > 1 {
                return Err(ModelError::InvalidInput(format!(
                    "minimax-h3 single-pass retake window [{:.2}s, {:.2}s] ({} frames) exceeds \
                     single-pass ceiling ({H3_MAX_FRAMES} frames including prefix/suffix); narrow \
                     the retake range",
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
                    "minimax-h3 single-pass retake requires {raw_sample} frames, exceeding the \
                     {H3_MAX_FRAMES}-frame ({H3_MAX_DURATION_S} s) single-pass ceiling; narrow \
                     the retake range"
                )));
            }
            let sample_frames = raw_sample.max(H3_MIN_FRAMES);
            if decoded_last.is_none()
                && let Some(anchor_f) = plan.last_frame_anchor
                && source.num_frames > 0
            {
                let idx = (anchor_f as usize)
                    .saturating_sub(1)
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

    // 2 & 3. Overlap Qwen3-VL text encoding with media decode, `H3ReferenceMemo`, and CPU norm.
    struct PreparedRefItem {
        kind: RefKind,
        visual: Option<PreparedVisualCondition>,
        encoded_audio: Option<Vec<f32>>,
    }
    struct PreparedContextVideo {
        visual: PreparedVisualCondition,
        audio_pcm: Option<(Vec<f32>, Vec<f32>)>,
        encoded_audio: Option<Vec<f32>>,
        provenance: &'static str,
    }
    struct PreparedGuideMedia {
        visual: PreparedVisualCondition,
        audio_pcm: Option<(Vec<f32>, Vec<f32>)>,
        encoded_audio: Option<Vec<f32>>,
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
    impl PreparedConditioningMedia {
        fn empty(effective_num_frames: u32) -> Self {
            Self {
                carried_context: None,
                carried_video: None,
                suffix_context: None,
                suffix_video: None,
                refs: Vec::new(),
                guide: None,
                first_frame: None,
                last_frame: None,
                effective_num_frames,
            }
        }
    }

    let initial_effective_frames = retake_exec
        .as_ref()
        .map_or(eff_req.num_frames, |r| r.sample_frames);
    let has_media_prep = !decoded_refs.is_empty()
        || decoded_first.is_some()
        || decoded_last.is_some()
        || (eff_req.guide_video.is_some() && eff_req.retake.is_none())
        || eff_req.continuation.is_some()
        || eff_req
            .pickup
            .as_ref()
            .is_some_and(|p| p.take_video.is_some())
        || retake_exec.is_some()
        || eff_req
            .retake
            .as_ref()
            .is_some_and(|r| r.suffix_context.is_some());

    let overlap_gpu_vae = !engine.is_cuda()
        || ctx
            .text_encoder()
            .is_disjoint_from_device(engine.device_ordinal());
    let memo_stats_before = session.reference_memo.stats();
    let video_encoder_ref = session.video_encoder.as_ref();
    let audio_vae_ref = session.audio_vae.as_ref();
    let audio_ctx_ref = session.audio_ctx.as_ref();
    let mut ref_memo_opt = Some((&mut session.reference_memo, session.vae_identity.as_str()));

    let ((text_out, token_tags), prep_media) = if !has_media_prep {
        let te_pair = ctx.encode_text_with_tags_staged(&text_req)?;
        (
            te_pair,
            PreparedConditioningMedia::empty(initial_effective_frames),
        )
    } else {
        let (te_svc, sink_ref) = ctx.text_encoder_and_sink_mut();
        let sink_mu = Mutex::new(sink_ref);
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
                let guide_frame_cap = H3GuideWindow::resolve(eff_req.num_frames, None, false)
                    .target_frames as usize;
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
                    let frame_bytes =
                        (rexec.source.width as usize) * (rexec.source.height as usize) * 3;
                    let carried_rgb =
                        &rexec.source.rgb_frames[p_start * frame_bytes..p_end * frame_bytes];
                    let visual = prepare_visual_condition(
                        video_encoder_ref,
                        &device_ctx,
                        carried_rgb,
                        carry_n,
                        rexec.source.height,
                        rexec.source.width,
                        v_channels,
                        false,
                        overlap_gpu_vae,
                        &mut ref_memo_opt,
                    )?;
                    let (audio_pcm, encoded_audio) =
                        if let Some((ref l, ref r)) = rexec.source.audio_stereo {
                            let end_sample = ((p_end as f64 / f64::from(H3_FPS))
                                * f64::from(H3_AUDIO_SAMPLING_RATE))
                            .round() as isize;
                            let (win_l, win_r) = extract_context_audio_window_1s(
                                l,
                                r,
                                end_sample - H3_AUDIO_SAMPLING_RATE as isize,
                            );
                            if overlap_gpu_vae {
                                let raw = encode_audio_condition_rows(
                                    audio_vae_ref,
                                    audio_ctx_ref,
                                    &win_l,
                                    &win_r,
                                    a_channels,
                                    false,
                                )?;
                                (
                                    None,
                                    Some(trim_stereo_audio_latent_ticks(
                                        raw,
                                        a_channels,
                                        AUDIO_TICKS,
                                    )),
                                )
                            } else {
                                (Some((win_l, win_r)), None)
                            }
                        } else {
                            (None, None)
                        };
                    (
                        None,
                        Some(PreparedContextVideo {
                            visual,
                            audio_pcm,
                            encoded_audio,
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
                    let frame_bytes = (decoded.width as usize) * (decoded.height as usize) * 3;
                    let valid_carry = CONTEXT_FRAMES
                        .iter()
                        .copied()
                        .filter(|&c| c <= pick.carry_frames && (c as usize) <= end)
                        .max();
                    let (carried_rgb_owned, carry_n): (Vec<u8>, usize) =
                        if let Some(c) = valid_carry {
                            let c_usize = c as usize;
                            let start = end - c_usize;
                            (
                                decoded.rgb_frames[start * frame_bytes..end * frame_bytes].to_vec(),
                                c_usize,
                            )
                        } else {
                            let min_carry = CONTEXT_FRAMES[0] as usize;
                            let pad_count = min_carry - end;
                            let mut padded = Vec::with_capacity(min_carry * frame_bytes);
                            let first_frame_slice = &decoded.rgb_frames[..frame_bytes];
                            for _ in 0..pad_count {
                                padded.extend_from_slice(first_frame_slice);
                            }
                            padded.extend_from_slice(&decoded.rgb_frames[..end * frame_bytes]);
                            (padded, min_carry)
                        };
                    let visual = prepare_visual_condition(
                        video_encoder_ref,
                        &device_ctx,
                        &carried_rgb_owned,
                        carry_n,
                        decoded.height,
                        decoded.width,
                        v_channels,
                        false,
                        overlap_gpu_vae,
                        &mut ref_memo_opt,
                    )?;
                    let (audio_pcm, encoded_audio) =
                        if let Some((ref l, ref r)) = decoded.audio_stereo {
                            let end_sample = ((end as f64 / f64::from(H3_FPS))
                                * f64::from(H3_AUDIO_SAMPLING_RATE))
                            .round() as isize;
                            let (win_l, win_r) = extract_context_audio_window_1s(
                                l,
                                r,
                                end_sample - H3_AUDIO_SAMPLING_RATE as isize,
                            );
                            if overlap_gpu_vae {
                                let raw = encode_audio_condition_rows(
                                    audio_vae_ref,
                                    audio_ctx_ref,
                                    &win_l,
                                    &win_r,
                                    a_channels,
                                    false,
                                )?;
                                (
                                    None,
                                    Some(trim_stereo_audio_latent_ticks(
                                        raw,
                                        a_channels,
                                        AUDIO_TICKS,
                                    )),
                                )
                            } else {
                                (Some((win_l, win_r)), None)
                            }
                        } else {
                            (None, None)
                        };
                    (
                        None,
                        Some(PreparedContextVideo {
                            visual,
                            audio_pcm,
                            encoded_audio,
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
                        {
                            let s_start = rexec.plan.end as usize;
                            let s_end = s_start + (RETAKE_SUFFIX_FRAMES as usize);
                            if s_end <= rexec.source.num_frames {
                                let frame_bytes = (rexec.source.width as usize)
                                    * (rexec.source.height as usize)
                                    * 3;
                                let suf_rgb = &rexec.source.rgb_frames
                                    [s_start * frame_bytes..s_end * frame_bytes];
                                let visual = prepare_visual_condition(
                                    video_encoder_ref,
                                    &device_ctx,
                                    suf_rgb,
                                    RETAKE_SUFFIX_FRAMES as usize,
                                    rexec.source.height,
                                    rexec.source.width,
                                    v_channels,
                                    false,
                                    overlap_gpu_vae,
                                    &mut ref_memo_opt,
                                )?;
                                let (audio_pcm, encoded_audio) =
                                    if let Some((ref l, ref r)) = rexec.source.audio_stereo {
                                        let start_sample = ((s_start as f64 / f64::from(H3_FPS))
                                            * f64::from(H3_AUDIO_SAMPLING_RATE))
                                        .round() as isize;
                                        let (win_l, win_r) =
                                            extract_context_audio_window_1s(l, r, start_sample);
                                        if overlap_gpu_vae {
                                            let raw = encode_audio_condition_rows(
                                                audio_vae_ref,
                                                audio_ctx_ref,
                                                &win_l,
                                                &win_r,
                                                a_channels,
                                                false,
                                            )?;
                                            (
                                                None,
                                                Some(trim_stereo_audio_latent_ticks(
                                                    raw,
                                                    a_channels,
                                                    AUDIO_TICKS,
                                                )),
                                            )
                                        } else {
                                            (Some((win_l, win_r)), None)
                                        }
                                    } else {
                                        (None, None)
                                    };
                                (
                                    None,
                                    Some(PreparedContextVideo {
                                        visual,
                                        audio_pcm,
                                        encoded_audio,
                                        provenance: "retake_suffix",
                                    }),
                                )
                            } else {
                                (None, None)
                            }
                        } else {
                            (None, None)
                        }
                    }
                };

                let mut refs = Vec::with_capacity(decoded_refs.len());
                for dr in &decoded_refs {
                    let encoded_audio = if overlap_gpu_vae
                        && let Some((ref l, ref r)) = dr.audio_stereo
                    {
                        Some(encode_audio_condition_rows(
                            audio_vae_ref,
                            audio_ctx_ref,
                            l,
                            r,
                            a_channels,
                            false,
                        )?)
                    } else {
                        None
                    };
                    let visual = match dr.kind {
                        RefKind::Image => Some(prepare_visual_condition(
                            video_encoder_ref,
                            &device_ctx,
                            &dr.rgb_frames,
                            1,
                            dr.height,
                            dr.width,
                            v_channels,
                            false,
                            overlap_gpu_vae,
                            &mut ref_memo_opt,
                        )?),
                        RefKind::Video => Some(prepare_visual_condition(
                            video_encoder_ref,
                            &device_ctx,
                            &dr.rgb_frames,
                            dr.num_frames,
                            dr.height,
                            dr.width,
                            v_channels,
                            false,
                            overlap_gpu_vae,
                            &mut ref_memo_opt,
                        )?),
                        RefKind::Audio => None,
                    };
                    refs.push(PreparedRefItem {
                        kind: dr.kind,
                        visual,
                        encoded_audio,
                    });
                }

                let guide = if let Some(ref g) = decoded_guide {
                    let guide_frames = guide_window
                        .map_or(g.num_frames, |gw| gw.guide_frames as usize)
                        .min(g.num_frames);
                    let frame_bytes = (g.width as usize) * (g.height as usize) * 3;
                    let guide_rgb =
                        &g.rgb_frames[..g.rgb_frames.len().min(guide_frames * frame_bytes)];
                    let visual = prepare_visual_condition(
                        video_encoder_ref,
                        &device_ctx,
                        guide_rgb,
                        guide_frames,
                        g.height,
                        g.width,
                        v_channels,
                        false,
                        overlap_gpu_vae,
                        &mut ref_memo_opt,
                    )?;
                    let audio_target_ticks = guide_window.map_or_else(
                        || audio_latent_num_frames(effective_num_frames) as usize,
                        |gw| gw.guide_audio_latents as usize,
                    );
                    let (audio_pcm, encoded_audio) = if let Some((ref l, ref r)) = g.audio_stereo {
                        let max_pcm_samples = ((guide_frames as f64 / f64::from(H3_FPS))
                            * f64::from(H3_AUDIO_SAMPLING_RATE))
                        .round() as usize;
                        let l_trim = &l[..l.len().min(max_pcm_samples)];
                        let r_trim = &r[..r.len().min(max_pcm_samples)];
                        if l_trim.is_empty() || r_trim.is_empty() {
                            (None, None)
                        } else if overlap_gpu_vae {
                            let encoded = encode_audio_condition_rows(
                                audio_vae_ref,
                                audio_ctx_ref,
                                l_trim,
                                r_trim,
                                a_channels,
                                false,
                            )?;
                            (
                                None,
                                Some(trim_stereo_audio_latent_ticks(
                                    encoded,
                                    a_channels,
                                    audio_target_ticks,
                                )),
                            )
                        } else {
                            (Some((l_trim.to_vec(), r_trim.to_vec())), None)
                        }
                    } else {
                        (None, None)
                    };
                    Some(PreparedGuideMedia {
                        visual,
                        audio_pcm,
                        encoded_audio,
                        audio_target_ticks,
                        num_frames: guide_frames,
                    })
                } else {
                    None
                };

                let first_frame = if let Some(ref img) = decoded_first {
                    Some(prepare_visual_condition(
                        video_encoder_ref,
                        &device_ctx,
                        &img.rgb,
                        1,
                        img.height,
                        img.width,
                        v_channels,
                        false,
                        overlap_gpu_vae,
                        &mut ref_memo_opt,
                    )?)
                } else {
                    None
                };
                let last_frame = if let Some(ref img) = decoded_last {
                    Some(prepare_visual_condition(
                        video_encoder_ref,
                        &device_ctx,
                        &img.rgb,
                        1,
                        img.height,
                        img.width,
                        v_channels,
                        false,
                        overlap_gpu_vae,
                        &mut ref_memo_opt,
                    )?)
                } else {
                    None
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

    // Finalize any deferred single-GPU VAE / Audio VAE encodes.
    let (carried_context, suffix_context): (Option<AVContext>, Option<AVContext>) = {
        let mut finalize_context_video = |ctx_vid: PreparedContextVideo| -> Result<AVContext> {
            let (v_shape, v_lat) = finish_visual_condition(
                ctx_vid.visual,
                video_encoder_ref,
                &device_ctx,
                v_channels,
                false,
                &mut ref_memo_opt,
            )?;
            let carried_audio = if let Some(a_data) = ctx_vid.encoded_audio {
                let a_data = trim_stereo_audio_latent_ticks(a_data, a_channels, AUDIO_TICKS);
                let a_rows = a_data.len() / a_channels;
                Some(AVContextAudio {
                    shape: [a_rows, a_channels],
                    data: a_data,
                })
            } else if let Some((ref l, ref r)) = ctx_vid.audio_pcm {
                let raw = encode_audio_condition_rows(
                    audio_vae_ref,
                    audio_ctx_ref,
                    l,
                    r,
                    a_channels,
                    false,
                )?;
                let a_data = trim_stereo_audio_latent_ticks(raw, a_channels, AUDIO_TICKS);
                let a_rows = a_data.len() / a_channels;
                Some(AVContextAudio {
                    shape: [a_rows, a_channels],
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
                Error::Config(format!(
                    "failed to build {} AVContext: {e}",
                    ctx_vid.provenance
                ))
            })
        };
        let carried = if let Some(ctx_v3) = prep_media.carried_context {
            Some(ctx_v3)
        } else if let Some(ctx_vid) = prep_media.carried_video {
            Some(finalize_context_video(ctx_vid)?)
        } else {
            None
        };
        let suffix = if let Some(suf_v3) = prep_media.suffix_context {
            Some(suf_v3)
        } else if let Some(suf_vid) = prep_media.suffix_video {
            Some(finalize_context_video(suf_vid)?)
        } else {
            None
        };
        (carried, suffix)
    };

    let mut ref_entries: Vec<RefLayoutEntry> = Vec::new();
    let mut owned_vis_conds: Vec<([usize; 5], Vec<f32>)> = Vec::new();
    let mut owned_aud_conds: Vec<Vec<f32>> = Vec::new();

    for (dr, prep_ref) in decoded_refs.iter().zip(prep_media.refs) {
        let aud_rows_vec: Option<Vec<f32>> = if let Some(a) = prep_ref.encoded_audio {
            Some(a)
        } else if let Some((ref l, ref r)) = dr.audio_stereo {
            Some(encode_audio_condition_rows(
                audio_vae_ref,
                audio_ctx_ref,
                l,
                r,
                a_channels,
                false,
            )?)
        } else {
            None
        };
        let audio_rows = aud_rows_vec.as_ref().map_or(0, |v| v.len() / a_channels);

        match prep_ref.kind {
            RefKind::Image => {
                let (shape, latents) = finish_visual_condition(
                    prep_ref.visual.expect("image ref visual"),
                    video_encoder_ref,
                    &device_ctx,
                    v_channels,
                    false,
                    &mut ref_memo_opt,
                )?;
                ref_entries.push(RefLayoutEntry::image(shape[3] as u32, shape[4] as u32));
                owned_vis_conds.push((shape, latents));
            }
            RefKind::Video => {
                let (shape, latents) = finish_visual_condition(
                    prep_ref.visual.expect("video ref visual"),
                    video_encoder_ref,
                    &device_ctx,
                    v_channels,
                    false,
                    &mut ref_memo_opt,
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

    if let Some(ref ctx_v3) = carried_context {
        let vis_shape = ctx_v3
            .video
            .as_ref()
            .map(|v| [v.shape[2] as u32, v.shape[3] as u32, v.shape[4] as u32]);
        let aud_rows = ctx_v3.audio.as_ref().map_or(0, |a| a.shape[0]);
        ref_entries.push(RefLayoutEntry::context(vis_shape, aud_rows));
        if let Some(ref v) = ctx_v3.video {
            owned_vis_conds.push((v.shape, v.data.clone()));
        }
        if let Some(ref a) = ctx_v3.audio {
            owned_aud_conds.push(a.data.clone());
        }
    }
    if let Some(ref suf_v3) = suffix_context {
        let vis_shape = suf_v3
            .video
            .as_ref()
            .map(|v| [v.shape[2] as u32, v.shape[3] as u32, v.shape[4] as u32]);
        let aud_rows = suf_v3.audio.as_ref().map_or(0, |a| a.shape[0]);
        ref_entries.push(RefLayoutEntry::context(vis_shape, aud_rows));
        if let Some(ref v) = suf_v3.video {
            owned_vis_conds.push((v.shape, v.data.clone()));
        }
        if let Some(ref a) = suf_v3.audio {
            owned_aud_conds.push(a.data.clone());
        }
    }

    struct EncodedGuide {
        shape: [usize; 5],
        video: Vec<f32>,
        audio: Option<Vec<f32>>,
    }
    let owned_guide: Option<EncodedGuide> = if let Some(g) = prep_media.guide {
        let (g_shape, g_lat) = finish_visual_condition(
            g.visual,
            video_encoder_ref,
            &device_ctx,
            v_channels,
            false,
            &mut ref_memo_opt,
        )?;
        let g_aud = if let Some(a) = g.encoded_audio {
            Some(a)
        } else if let Some((ref l, ref r)) = g.audio_pcm {
            let encoded =
                encode_audio_condition_rows(audio_vae_ref, audio_ctx_ref, l, r, a_channels, false)?;
            Some(trim_stereo_audio_latent_ticks(
                encoded,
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
        let (shape, lat) = finish_visual_condition(
            prep_first,
            video_encoder_ref,
            &device_ctx,
            v_channels,
            false,
            &mut ref_memo_opt,
        )?;
        owned_anchors.push((shape, lat, KeyframeAnchor::First));
    }
    if let Some(prep_last) = prep_media.last_frame {
        let (shape, lat) = finish_visual_condition(
            prep_last,
            video_encoder_ref,
            &device_ctx,
            v_channels,
            false,
            &mut ref_memo_opt,
        )?;
        owned_anchors.push((shape, lat, KeyframeAnchor::Last));
    }
    if let Some((ref memo, _)) = ref_memo_opt {
        let (h1, m1) = memo.stats();
        let req_hits = h1.saturating_sub(memo_stats_before.0);
        let req_misses = m1.saturating_sub(memo_stats_before.1);
        if req_hits + req_misses > 0 {
            tracing::info!(
                hits = req_hits,
                misses = req_misses,
                overlap_gpu_vae,
                "MiniMax-H3 ReferenceMemo visual conditioning summary"
            );
        }
    }

    // Release the conditioning-stage scratch arena BEFORE 50-block DiT denoising begins so its
    // 128+ MiB pinned VMM scratch lease does not eat into the 6 GiB DiT VRAM budget. Under tight
    // `<= 8.5 GiB` budgets, also trim any oversized `audio_ctx` scratch left over from a prior
    // audio decode.
    drop(device_ctx);
    let low_vram_budget = engine.vram_budget_bytes() <= H3_LOW_VRAM_SCRATCH_BUDGET_BYTES;
    if low_vram_budget
        && let Some(ref mut vdec) = session.video_decoder
    {
        vdec.clear_graph_state();
    }
    if let Some(ref mut actx) = session.audio_ctx {
        if low_vram_budget
            && engine.is_cuda()
            && actx.scratch().capacity_bytes() > H3_AUDIO_VAE_LOW_VRAM_CUDA_SCRATCH_BYTES
        {
            *actx = build_audio_vae_step_ctx(&engine)?;
        }
        let _ = actx.release_idle_run_leases();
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
    let active_lora_set = built_adapters.lora_set;
    let active_pdd8_heads = built_adapters.pdd8_heads;
    let active_adaln_tables = built_adapters.adaln_tables;

    // 6. Execute `MinimaxH3Pipeline::denoise_ref2va` (auto 6 GiB algorithmic activation striping
    //    + optional Ulysses multi-GPU gang + StepYieldGate preemption).
    ctx.set_stage("denoising");
    let attn_policy = eff_req.resolve_attention_policy(engine.arch())?;
    let cancel_token = Arc::clone(ctx.cancellation());
    let yield_gate = ctx.yield_gate().cloned();
    session.pipeline.set_yield_gate(yield_gate.clone());

    let (
        target_video_packed_f32,
        target_audio_packed_f32,
        target_audio_rows,
        target_audio_cols,
    ) = {
        let active_pg = ulysses
            .as_ref()
            .filter(|u| u.is_distributed())
            .map(|u| Arc::clone(u.process_group()));
        let mut rank0_guard = H3PipelineSessionGuard::attach(
            &mut session.pipeline,
            Some(active_pg.clone()),
            active_lora_set.clone(),
            active_pdd8_heads.clone(),
            active_adaln_tables.clone(),
            false,
            true,
            false,
            false,
        );

        if let Some(ref u) = ulysses
            && u.is_distributed()
        {
            let pkt =
                pack_h3_broadcast_packet(&plan, &clip_rows, &schedule, &hidden_states_bf16)?;
            let _ = u.broadcast_host_bytes(&engine, Some(&pkt))?;
            let pg = Arc::clone(u.process_group());
            let p0 = rank0_guard.pipeline();
            p0.engine().make_current()?;
            let (_, sink_ref) = ctx.text_encoder_and_sink_mut();
            let mut cb = SinkRunCallbacks {
                report_steps: true,
                sink: sink_ref,
                cancel: Arc::clone(&cancel_token),
                yield_gate,
            };
            let clips_opt = clip_rows.releases().then_some(&mut clip_rows);
            let denoise = p0.denoise_ref2va_with_progress(
                &mut plan,
                clips_opt,
                &schedule,
                &hidden_states_bf16,
                QuantPolicy::auto(),
                attn_policy,
                &mut cb,
            )?;
            if cancel_token.load(Ordering::Acquire) {
                return Err(ModelError::Cancelled);
            }
            let gathered = p0.gather_ref2va_targets_to_rank0(&plan, &denoise)?;
            drop(denoise);
            if !pg.is_poisoned() && !cancel_token.load(Ordering::Acquire) {
                rank0_guard.preserve_warm_dist_on_drop();
            }
            gathered.ok_or_else(|| {
                ModelError::Execution("MiniMax-H3 rank 0 gather returned None".into())
            })?
        } else {
            let (_, sink_ref) = ctx.text_encoder_and_sink_mut();
            let mut cb = SinkRunCallbacks {
                report_steps: true,
                sink: sink_ref,
                cancel: Arc::clone(&cancel_token),
                yield_gate,
            };
            let clips_opt = clip_rows.releases().then_some(&mut clip_rows);
            let denoise = rank0_guard.pipeline().denoise_ref2va_with_progress(
                &mut plan,
                clips_opt,
                &schedule,
                &hidden_states_bf16,
                QuantPolicy::auto(),
                attn_policy,
                &mut cb,
            )?;
            if cancel_token.load(Ordering::Acquire) {
                return Err(ModelError::Cancelled);
            }
            let a_rows = denoise.target_audio.dim(0)?;
            let a_cols = denoise.target_audio.dim(1)?;
            let (v_f32, a_f32) = match rank0_guard.pipeline().with_cached_ctx_mut(|c| {
                Ok((
                    c.to_host_f32(&denoise.target_video)?,
                    c.to_host_f32(&denoise.target_audio)?,
                ))
            }) {
                Some(res) => res?,
                None => {
                    let dl_ctx = StepCtx::with_engine(Arc::clone(&engine), 4096)?;
                    (
                        dl_ctx.to_host_f32(&denoise.target_video)?,
                        dl_ctx.to_host_f32(&denoise.target_audio)?,
                    )
                }
            };
            drop(denoise);
            (v_f32, a_f32, a_rows, a_cols)
        }
    };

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

    if eff_req.steppe_upscale.is_some() || low_vram_budget {
        session.pipeline.clear_cached_ctx();
        engine.release_ephemeral_buffers();
    }

    // 7. Decode 32 kHz stereo audio (`H3AudioVae::decode_stereo` strict FP32), lazily loading
    //    `H3AudioVae` post-denoise when no pre-denoise audio encoding ran.
    ctx.set_stage_phase("decoding", "peak_decode");
    let (audio_left, audio_right) = if let Some(ck) = audio_vae_ck {
        let (avae, actx) = session.ensure_audio_vae(ck, "post_denoise")?;
        actx.begin_step();
        let decoded_stereo_res = actx.scope(|s| {
            let aud_f32 = s.from_host_f32(
                &target_audio_packed_f32,
                [target_audio_rows, target_audio_cols],
            )?;
            let pcm = avae
                .decode_stereo(s, &aud_f32)
                .map_err(|e| Error::Config(format!("H3AudioVae::decode_stereo failed: {e}")))?;
            let pcm_f32 = s.to_host_f32(&pcm)?;
            let samples = pcm.dim(1)?;
            Ok((
                pcm_f32[..samples].to_vec(),
                pcm_f32[samples..2 * samples].to_vec(),
            ))
        });
        // Release `audio_ctx` scratch lease & auto-pins immediately after audio decode (never
        // re-arm with `begin_step()`, which would pin H3 weights for subsequent models on the GPU).
        let _ = actx.release_idle_run_leases();
        decoded_stereo_res?
    } else {
        return Err(ModelError::Weights(
            "MiniMax-H3 Audio VAE is missing; refusing silent zero-audio fallback".into(),
        ));
    };

    if ctx.tap_enabled() {
        let mut wav_probe = Vec::with_capacity(audio_left.len().min(4096) * 2);
        let n = audio_left.len().min(audio_right.len()).min(4096);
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
        let up_w = (up.w_out as u32) * H3_VAE_SPATIAL_COMPRESSION;
        let up_h = (up.h_out as u32) * H3_VAE_SPATIAL_COMPRESSION;
        let up_frames = up.pixel_frames_out as u32;
        let up_fps = if steppe_opts.upscale_mode.is_temporal() {
            H3_FPS * 2
        } else {
            H3_FPS
        };
        (
            Some(up.latents_f32),
            up.t_out,
            up.h_out,
            up.w_out,
            up_w,
            up_h,
            up_frames,
            up_fps,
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
    let decode_attn_policy = eff_req.resolve_decoder_attention_policy(engine.arch())?;
    session.ensure_video_decoder(vae_ck, vae_comp_name, desired_vae_quant_policy)?;
    let mut decode_state: (usize, Option<(usize, usize, Vec<f32>)>) = (0, None);
    let capture_tap = ctx.tap_enabled();
    decode_h3_video_with_canonical_tiling_and_oom_retry(
        &engine,
        Some(&mut session.pipeline),
        session
            .video_decoder
            .as_mut()
            .expect("H3ViTDecoder ensured above"),
        decode_video_ref,
        latent_shape,
        decode_attn_policy,
        ctx,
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
    if low_vram_budget
        && let Some(ref mut vdec) = session.video_decoder
    {
        vdec.clear_graph_state();
    }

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
            let sf = (retake.start_s * f64::from(H3_FPS)).round() as u32;
            let ef = (retake.end_s * f64::from(H3_FPS)).round() as u32;
            (sf, ef, delivered_video_frames)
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
                .map_err(|e| ModelError::Execution(e.to_string()))?;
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

/// Emit a completed [`MinimaxH3ExecOutput`] onto `ctx` (video bytes + `AVContext` v3 sidecar +
/// full spool metadata) and return [`ModelOutput::Video`].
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
    let chunks = (latent_frames - 2).div_ceil(5);
    (chunks as u32) * 17 + 5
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
                    "minimax-h3/upscale inline video must have positive dimensions and frames"
                        .into(),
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
                let aud =
                    Mp4Reader::read_audio_stereo_f32(path, H3_AUDIO_SAMPLING_RATE, None, None)
                        .map_err(|e| {
                            Error::Config(format!(
                                "minimax-h3/upscale audio decode {} failed: {e}",
                                path.display()
                            ))
                        })?;
                Some((aud.left, aud.right))
            } else {
                None
            };
            let raw_mp4_bytes = fs::read(path).ok();
            Ok(UpscaleSourceVideo {
                orig_width: decoded.width,
                orig_height: decoded.height,
                orig_frames: decoded.frame_count,
                fps: probe.fps().round().max(1.0) as u32,
                rgb_frames: decoded.data,
                audio_stereo,
                raw_mp4_bytes,
            })
        }
        _ => Err(Error::Config(
            "minimax-h3/upscale `video` must be a video file path, asset_ref, or inline video"
                .into(),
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
        return Err(Error::Config(
            "latents safetensors header exceeds file length".into(),
        ));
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
    if shape[0] != 1
        || shape[1] != expected_channels
        || shape[2] == 0
        || shape[3] == 0
        || shape[4] == 0
    {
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

fn run_latent_resizer_pass(
    engine: &Arc<Engine>,
    resizer: &LatentResizer3D,
    lat_vals: &[f32],
    lat_shape: [usize; 5],
    dst_h_lat: usize,
    dst_w_lat: usize,
) -> Result<([usize; 5], Vec<f32>)> {
    let v_channels = lat_shape[1];
    let target_thw = (lat_shape[2], dst_h_lat, dst_w_lat);
    let scale = (((dst_h_lat as f32) / (lat_shape[3] as f32))
        + ((dst_w_lat as f32) / (lat_shape[4] as f32)))
        * 0.5_f32;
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
            .map_err(|e| Error::Kernel(format!("LatentResizer3D normalize failed: {e}")))?;
    }

    let up_ctx = StepCtx::with_engine(Arc::clone(engine), 128 * 1024 * 1024)?;
    let x_t = if engine.is_cuda() {
        up_ctx.from_host_f32_as_bf16(&input_vals, lat_shape)?
    } else {
        up_ctx.from_host_f32(&input_vals, lat_shape)?
    };
    let y_t = resizer
        .forward(&up_ctx, &x_t, Some(scale), Some(target_thw))
        .map_err(|e| Error::Kernel(format!("LatentResizer3D::forward failed: {e}")))?;
    let out_shape = [y_t.dim(0)?, y_t.dim(1)?, y_t.dim(2)?, y_t.dim(3)?, y_t.dim(4)?];
    let mut out_vals = up_ctx.to_host_f32(&y_t.contiguous(&up_ctx)?)?;
    if let Some(ref stats) = normalize_stats {
        stats
            .denormalize_slice_in_place(&mut out_vals, out_shape[0])
            .map_err(|e| Error::Kernel(format!("LatentResizer3D denormalize failed: {e}")))?;
    }
    Ok((out_shape, out_vals))
}

fn encode_upscale_draft_video(
    video_encoder: Option<&H3VaeEncoder>,
    engine: &Arc<Engine>,
    src: &UpscaleSourceVideo,
    draft_hw: (u32, u32),
    v_channels: usize,
) -> Result<([usize; 5], Vec<f32>)> {
    let (draft_h, draft_w) = draft_hw;
    let aligned_frames = align_num_frames(src.orig_frames.max(1) as u32)
        .map_err(|e| Error::Config(e.to_string()))? as usize;
    let src_frame_bytes = (src.orig_width as usize) * (src.orig_height as usize) * 3;
    let mut draft_rgb =
        Vec::with_capacity(aligned_frames * (draft_w as usize) * (draft_h as usize) * 3);
    for f in 0..aligned_frames {
        let clamped_f = f.min(src.orig_frames.saturating_sub(1));
        let slice = &src.rgb_frames[clamped_f * src_frame_bytes..(clamped_f + 1) * src_frame_bytes];
        if src.orig_width == draft_w && src.orig_height == draft_h {
            draft_rgb.extend_from_slice(slice);
        } else {
            let fitted = fit_cover_center_crop_rgb8(
                slice,
                src.orig_width,
                src.orig_height,
                draft_w,
                draft_h,
            );
            draft_rgb.extend_from_slice(&fitted);
        }
    }
    let enc_ctx = StepCtx::with_engine(Arc::clone(engine), 128 * 1024 * 1024)?;
    let ncthw = normalize_rgb8_frames_to_ncthw(
        &draft_rgb,
        aligned_frames,
        draft_h as usize,
        draft_w as usize,
    )
    .map_err(|e| Error::Config(format!("normalize_rgb8_frames_to_ncthw failed: {e}")))?;
    encode_visual_condition_ncthw(
        video_encoder,
        &enc_ctx,
        &ncthw,
        aligned_frames,
        draft_h,
        draft_w,
        v_channels,
        false,
    )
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
            "minimax-h3/upscale requires the FL2VA `transformer` component on primary checkpoint"
                .into(),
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
    session.pipeline.set_dist(None);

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
    let needs_base_adaln = prebuilt_overlay
        .as_ref()
        .is_none_or(|ov| ov.adaln_tables.is_none());
    if needs_base_adaln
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

    let resizer = if let Some(ref up_ck) = checkpoints.latent_upscaler {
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
        let up_comp = up_ck
            .component(up_comp_name)
            .map_err(|e| ModelError::Weights(e.to_string()))?;
        let up_cfg = LatentResizer3DConfig::from_component(up_comp)
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        let up_loader = live_weight_loader(
            Arc::clone(&session.engine),
            Arc::clone(up_ck),
            up_comp_name,
            QuantPolicy::force_bf16(),
        )?;
        Some(
            LatentResizer3D::load(&up_cfg, &up_loader)
                .map_err(|e| ModelError::Execution(format!("LatentResizer3D::load failed: {e}")))?,
        )
    } else {
        None
    };
    if resizer.is_none() && eff_req.resolution != RegenerateResolution::R768p {
        return Err(ModelError::Weights(
            "minimax-h3/upscale live execution requires loaded `LatentResizer3D` (`upscaler`) checkpoint".into(),
        ));
    }

    if eff_req.latents.is_none() && session.video_encoder.is_none() {
        let vae_enc_loader = live_weight_loader(
            Arc::clone(&session.engine),
            Arc::clone(vae_ck),
            vae_comp_name,
            QuantPolicy::force_bf16(),
        )?;
        session.video_encoder = Some(
            H3VaeEncoder::load(H3VaeEncoderConfig::canonical(), &vae_enc_loader)
                .map_err(|e| ModelError::Execution(format!("upscale H3VaeEncoder init: {e}")))?,
        );
    }

    let desired_vae_quant_policy = crate::video_vae::resolve_h3_vae_quant_policy(
        crate::video_vae::H3DecoderMode::Video3d,
        crate::video_vae::H3_VAE_INT8_MIN_TILE_TOKENS,
        eff_req.profile,
        session.engine.arch(),
    );

    let engine = Arc::clone(&session.engine);
    let cfg = session.pipeline.config().clone();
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
                let encoded = encode_upscale_draft_video(
                    session.video_encoder.as_ref(),
                    &engine,
                    &src,
                    draft_hw,
                    v_channels,
                )?;
                ctx.progress(1, 1);
                encoded
            }
        }
    } else {
        ctx.set_stage("encoding_draft");
        let encoded = encode_upscale_draft_video(
            session.video_encoder.as_ref(),
            &engine,
            &src,
            draft_hw,
            v_channels,
        )?;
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
        let Some(ref rz) = resizer else {
            return Err(ModelError::Weights(
                "minimax-h3/upscale missing `LatentResizer3D` for spatial latent upscaling".into(),
            ));
        };
        let (next_shape, next_vals) =
            run_latent_resizer_pass(&engine, rz, &lat_vals, lat_shape, dst_h_lat, dst_w_lat)?;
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

    // RAII guard ensures Regenerate-2K adapters are ALWAYS cleared on exit/error/cancel!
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
    let mut video_rows: Vec<f32> = low_rows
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
        let (avae, actx) = session.ensure_audio_vae(ck, "pre_denoise")?;
        let zeros = vec![0.0_f32; silence_samples];
        let raw_res = encode_audio_condition_rows(
            Some(avae),
            Some(actx),
            &zeros,
            &zeros,
            a_channels,
            true,
        );
        let _ = actx.release_idle_run_leases();
        let raw = raw_res?;
        trim_stereo_audio_latent_ticks(raw, a_channels, win_aud_latents)
    } else {
        vec![0.0_f32; 2 * win_aud_latents * a_channels]
    };

    let (comp_h, comp_w) = plan.computed_hw;
    let (kept_h, kept_w) = plan.kept_hw;
    let frame_stride = rows_per_frame * patch_dim;
    ctx.set_stage("denoising");
    let cancel_token = Arc::clone(ctx.cancellation());
    let yield_gate = ctx.yield_gate().cloned();
    session.pipeline.set_yield_gate(yield_gate.clone());

    {
        let mut guard = H3PipelineSessionGuard::attach(
            &mut session.pipeline,
            Some(None),
            ov_loras,
            None,
            ov_adaln,
            true,
            true,
            false,
            false,
        );
        let attn_policy = eff_req.resolve_attention_policy(engine.arch())?;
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

            let (_, sink_ref) = ctx.text_encoder_and_sink_mut();
            let mut cbs = SinkRunCallbacks {
                report_steps: true,
                sink: sink_ref,
                cancel: Arc::clone(&cancel_token),
                yield_gate,
            };
            let out = guard.pipeline().denoise_ref2va_with_progress(
                &mut packed_plan,
                None,
                &schedule,
                &hs_bf16,
                QuantPolicy::auto(),
                attn_policy,
                &mut cbs,
            )?;
            if cancel_token.load(Ordering::Acquire) {
                return Err(ModelError::Cancelled);
            }
            let dl_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
            video_rows = dl_ctx.to_host_f32(&out.target_video.contiguous(&dl_ctx)?)?;
        } else {
            let total_steps = plan.num_steps();
            for step_idx in 0..total_steps {
                if cancel_token.load(Ordering::Acquire) {
                    return Err(ModelError::Cancelled);
                }
                let step_sched = H3DualSchedule::regenerate_2k_step(&plan, step_idx).map_err(
                    |e| ModelError::InvalidInput(format!("H3DualSchedule::regenerate_2k_step: {e}")),
                )?;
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
                    packed_plan.video_latents = video_rows[row_lo..row_hi].to_vec();
                    packed_plan.audio_latents = silent_audio_rows.clone();
                    packed_plan
                        .build_timestep_plan(&step_sched)
                        .map_err(|e| ModelError::InvalidInput(format!("window timestep_plan: {e}")))?;
                    let (_, sink_ref) = ctx.text_encoder_and_sink_mut();
                    let mut win_cb = SinkRunCallbacks {
                        report_steps: false,
                        sink: sink_ref,
                        cancel: Arc::clone(&cancel_token),
                        yield_gate: yield_gate.clone(),
                    };
                    let out = guard.pipeline().denoise_ref2va_with_progress(
                        &mut packed_plan,
                        None,
                        &step_sched,
                        &hs_bf16,
                        QuantPolicy::auto(),
                        attn_policy.clone(),
                        &mut win_cb,
                    )?;
                    let dl_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
                    win_outputs.push(dl_ctx.to_host_f32(&out.target_video.contiguous(&dl_ctx)?)?);
                }
                let win_slices: Vec<&[f32]> = win_outputs.iter().map(Vec::as_slice).collect();
                video_rows =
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
        }
    }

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
    let decode_attn_policy = eff_req.resolve_decoder_attention_policy(engine.arch())?;
    session.ensure_video_decoder(vae_ck, vae_comp_name, desired_vae_quant_policy)?;
    decode_h3_video_with_canonical_tiling_and_oom_retry(
        &engine,
        None,
        session
            .video_decoder
            .as_mut()
            .expect("upscale H3ViTDecoder ensured above"),
        &refined_ncthw,
        latent_shape,
        decode_attn_policy,
        ctx,
        &mp4_cfg,
        &mut mp4_writer,
        &mut delivered,
        |del| {
            *del = 0;
        },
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
    let _ = interpolate_trilinear_f32;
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
mod lazy_vae_tests {
    use super::*;
    use crate::plugin_video_req::{H3ReferenceInput, PickupRequest, RetakeRequest};
    use cozy_plugin_spec::StagedInputs;

    #[test]
    fn lazy_vae_pre_denoise_encoder_gating_covers_t2va_i2v_ref2va_edit_retake() {
        let src = || MediaSource::InlineBytes(vec![0u8; 4]);
        let t2va = MinimaxH3Request::from_payload(&json!({"prompt": "ocean waves"}), "generate", &StagedInputs::new()).unwrap();
        assert!((minimax_h3_request_needs_video_encoder(&t2va), minimax_h3_request_needs_audio_encoder(&t2va)) == (false, false));

        let mut i2v = t2va.clone();
        i2v.first_frame = Some(src());
        assert_eq!((minimax_h3_request_needs_video_encoder(&i2v), minimax_h3_request_needs_audio_encoder(&i2v)), (true, false));

        let mut ref_img = t2va.clone();
        ref_img.references.push(H3ReferenceInput { kind: RefKind::Image, source: src(), has_audio: None });
        assert_eq!((minimax_h3_request_needs_video_encoder(&ref_img), minimax_h3_request_needs_audio_encoder(&ref_img)), (true, false));

        let mut ref_aud = t2va.clone();
        ref_aud.references.push(H3ReferenceInput { kind: RefKind::Audio, source: src(), has_audio: Some(true) });
        assert_eq!((minimax_h3_request_needs_video_encoder(&ref_aud), minimax_h3_request_needs_audio_encoder(&ref_aud)), (false, true));

        let mut ref_vid = t2va.clone();
        ref_vid.references.push(H3ReferenceInput { kind: RefKind::Video, source: src(), has_audio: None });
        assert_eq!((minimax_h3_request_needs_video_encoder(&ref_vid), minimax_h3_request_needs_audio_encoder(&ref_vid)), (true, true));

        let mut edit = t2va.clone();
        edit.guide_video = Some(src());
        assert_eq!((minimax_h3_request_needs_video_encoder(&edit), minimax_h3_request_needs_audio_encoder(&edit)), (true, true));

        let mut retake = t2va.clone();
        retake.retake = Some(RetakeRequest { source_video: Some(src()), start_s: 1.0, end_s: 3.0, suffix_context: None });
        assert_eq!((minimax_h3_request_needs_video_encoder(&retake), minimax_h3_request_needs_audio_encoder(&retake)), (true, true));

        let mut pickup = t2va;
        pickup.pickup = Some(PickupRequest { take_video: Some(src()), latents: None, own: false, out_frame: 24, carry_frames: 24 });
        assert_eq!((minimax_h3_request_needs_video_encoder(&pickup), minimax_h3_request_needs_audio_encoder(&pickup)), (true, true));
    }

    #[test]
    fn option_b_h3_broadcast_packet_roundtrip_bit_exact() {
        let mut plan = Ref2VaPackedPlan::build(&[1, 1, 1], &[], 64, 64, 5, [1, 2, 2], 96, 32).unwrap();
        plan.video_latents.iter_mut().enumerate().for_each(|(i, v)| *v = (i as f32) * 0.125 - 1.0);
        plan.audio_latents.iter_mut().enumerate().for_each(|(i, v)| *v = (i as f32) * -0.25);
        let schedule = H3DualSchedule::build(4, false).unwrap();
        plan.build_timestep_plan(&schedule).unwrap();
        let clip_rows = ClipRows::new(&plan, &[], 0).unwrap();
        let hs = vec![0x3Cu8, 0x00, 0xBF, 0x80, 0x01, 0x02];
        let pkt = pack_h3_broadcast_packet(&plan, &clip_rows, &schedule, &hs).unwrap();
        let (got_plan, got_clips, got_sched, got_hs) = unpack_h3_broadcast_packet(&pkt).unwrap();
        assert_eq!(got_plan, plan);
        assert_eq!(got_clips, clip_rows);
        assert_eq!(got_sched, schedule);
        assert_eq!(got_hs, hs);
    }
}
