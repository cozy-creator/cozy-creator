//! Live GPU/CPU execution engine for pure `#[entrypoint]` **MiniMax-H3** (`_/minimax-h3` +
//! `_/orbit`) on ONE unified host & `CheckpointWeightStore` (`Request<'r>` + `Ops<'g>`):
//! - ZERO dual-host (`dit_host`/`aux_host`) split!
//! - All networks (`model` DiT, `vae_encoder`, `vae_decoder`, `audio_vae`, `latent_upscaler`)
//!   share ONE `CheckpointWeightStore` (0 bytes GPU VRAM at mount!).
//! - `execute_minimax_h3_on_request`: `generate`, `edit`, `retake`, `fl2va_segment`,
//!   `ref2va_segment`, `pickup`, multi-GPU Ulysses SP, `COZYSC01` step-boundary pause/resume,
//!   canonical `256×256` tiled `H3ViTDecoder` with typed OOM retry, BT.709 H.264+AAC MP4 mux,
//!   and `AVContext` v3 `.safetensors` sidecar export.
//! - `execute_minimax_h3_upscale_on_request`: Open-H3-Regenerate-2K (`upscale`/`regenerate_shot`).
//! - `execute_orbit_on_request`: Orbit 360° clockwise looping turntable.

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

mod adapters;
mod audio;
mod av_context;
mod composite;
mod pause_packet;
mod step_rows;
mod upscale;
#[cfg(test)]
mod tests;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cozy_model_catalog::models::minimax_h3::VideoCompositeMode;
use serde_json::{Value, json};
use strassen::adapter::{AttentionBackend, InferenceProfile, LoraSet};
use strassen::prelude::*;
use strassen::{Error, Result};
use strassen_media::fit::{FrameFit, cover_within_aspect};
use strassen_media::mux::{
    Mp4Probe, Mp4Reader, Mp4StreamWriterConfig, Mp4WriteSummary, VideoColorRange,
    mux_rgb8_mp4_bytes,
};
use strassen_media::splice::{SpliceAt, splice_video};
use strassen_media::video_composite::{
    DitActiveSpacetimeMask, VideoCompositeReport, VideoSourceAlignment,
    recommended_source_alignment,
};
use strassen_model::tiled_vae::{
    DistributedMp4Sink, FramesOfClip, SparseVaeTileSchedule, TiledVaeOomPolicy, TiledVaePlan,
    decode_tiled_distributed_to_mp4, decode_tiled_distributed_with_tile_schedule,
};
use strassen_model::{
    HostLatentMemo, TextEncodeRgbImage, decode_video_range_resampled_rgb8,
    probe_video_resampled_frame_count, readback_tensor_bf16_bytes,
};
use tensorfs::sha256::digest as sha256_digest;

use self::audio::{
    H3_AUDIO_DEFAULT_HOP, decode_audio_source_range, decode_audio_stereo_on_request,
    decode_video_audio_lead_in, default_audio_max_seconds, encode_audio_condition_on_request,
    extract_h3_audio_window_at_frame, locked_audio_clip_window, locked_audio_deliver_offset_s,
    sound_for_latents, with_source_sound,
};
use self::av_context::{
    H3ContextSource, encode_context_sound, export_h3_av_context_sidecar,
    finish_context_video_on_request, read_media_raw_bytes,
};
use self::composite::{H3CompositeSink, left_out};
use self::pause_packet::{
    H3PostDenoiseMeta, finish_h3_step_paused, pack_h3_denoise_plan, unpack_h3_denoise_plan,
    unpack_h3_step_checkpoint,
};
use self::step_rows::{
    RetakeWindow, default_reference_image_short_edge, reference_video_vision_tokens,
    resolve_reference_image_grid, resolve_reference_image_short_edge,
};
use crate::audio_vae::H3_AUDIO_VAE_SLOT;
use crate::checkpoints::{H3ReferenceMemoKey, minimax_h3_active_variant_name};
use crate::continuation::{
    AUDIO_TICKS, AUDIO_TICKS_PER_S, AVContext, CONTEXT_FRAMES, Carry, ContinuationPlan,
    RETAKE_SUFFIX_FRAMES, Rational, RetakePlan, align_context_rows, unprotect_carried,
};
use crate::latent_snapback::{
    H3LatentSnapbackConfig, H3LatentSnapbackTelemetry, analyze_h3_final_latent_snapback,
    build_h3_canonical_tile_grid, build_pixel_decoded_cells_from_tile_plan, plan_h3_vae_roi_decode,
};
use crate::orbit::{compute_seam_psnr_db, orbit_metadata_json, orbit_mp4_config};
use crate::pdd::AdalnPrunedHostTables;
use crate::plates::{H3AdalnCurveStack, PlateMode};
use crate::plugin::{
    TAP_AUDIO_LATENT_FINAL, TAP_AUDIO_WAV, TAP_LATENT_FINAL, TAP_TEXT_HIDDEN, TAP_VIDEO_FRAMES,
};
use crate::plugin_image_shared::log_cut_white_margins;
use crate::plugin_video_req::{
    H3GuideWindow, H3ReferenceInput, MediaSource, MinimaxH3Request, OrbitRequest,
    build_orbit_h3_request, h3_regular_sparse_schedule, h3_turbo_sparse_schedule,
    prepare_orbit_plan,
};
use crate::ref2va::{
    AnchorLatentInput, DeterministicNormalRng, GuideLatentInput, H3_MAX_CANVAS_RATIO,
    H3_QWEN_VIDEO_SAMPLE_FPS, Ref2VaPackedPlan, RefKind, RefLayoutEntry, VisualConditionLatent,
    clip_canvas_size, cuts_white_margins, pack_ref2va_noised_latents, thins_clips,
};
use crate::runner::{
    H3AdalnSource, H3DenoiseOutcome, H3DenoiseOutput, H3TextCondInput, PrecomputedAdalnTables,
    canonical_f32_bits, denoise_h3_ref2va_resumable_on_request,
};
use crate::upscale::UpscaleResolution;
use crate::video_vae::decoder::{
    H3DecoderMode, H3VaeTileContext, Rgb8FrameChunk, decode_h3_video_temporal_plan,
    denormalize_h3_video_latents_f32, prepare_h3_video_tiled_plan,
};
use crate::video_vae::encoder::{
    H3_VAE_ENCODE_PROGRESS_STAGE, H3VaeEncoderConfig, encode_h3_vae_condition_f32_with_stage,
};
use crate::video_vae::tiling::{CONDITION_POSTERIOR_SEED, normalize_rgb8_frames_to_ncthw};
use crate::{
    H3_AUDIO_SAMPLING_RATE, H3_AUDIO_TAG, H3_FPS, H3_TEXT_TAG, H3_VAE_SPATIAL_COMPRESSION,
    H3_VIDEO_TAG, H3DualSchedule, KeyframeAnchor, MinimaxH3Config, MinimaxH3Modulation,
    MinimaxH3Variant, audio_latent_num_frames, h3_token_tags_from_token_kinds,
    unpatchify_video_latents, video_latent_num_frames,
};

pub use self::adapters::{
    MinimaxH3Checkpoints, ResolvedMinimaxH3Vaes, ensure_h3_turbo_overlay_present,
    resolve_h3_plate_lora_from_weights, resolve_minimax_h3_vaes,
    resolve_orbit_orb360_lora_from_weights, select_minimax_h3_checkpoints_from_weights,
};
pub(crate) use self::adapters::{
    H3RequestAdapterBundle, H3VideoSessionMeta, mount_h3_latent_upscaler, mount_h3_video_slots, resolve_h3_request_adapters,
};
pub use self::upscale::{execute_minimax_h3_upscale_on_request, resolve_upscale_draft_hw};
pub use crate::ref2va::{slice_trailing_stereo_audio_latent_ticks, trim_stereo_audio_latent_ticks};

pub(super) fn invalid_op(op: &str, err: impl std::fmt::Display) -> AuthorError {
    AuthorError::InvalidOp {
        op: op.into(),
        detail: err.to_string(),
    }
}

pub(crate) const H3_VIDEO_META_RESOURCE_KEY: &str = "minimax_h3:session_meta";
pub(crate) const H3_LATENT_UPSCALER_RESOURCE_KEY: &str = "minimax_h3:latent_upscaler";
pub(crate) const H3_ADAPTER_BUNDLE_RESOURCE_KEY: &str = "minimax_h3:adapter_bundle";
pub(crate) const VAE_ENCODER_SLOT: &str = "vae_encoder";
pub(crate) const VAE_DECODER_SLOT: &str = "vae_decoder";
pub(crate) const LATENT_UPSCALER_SLOT: &str = "latent_upscaler";
pub(crate) const TE_SLOT: &str = "text_encoder";
/// VRAM budget cutoff (`8.5 GiB`) below which MiniMax-H3 eagerly drains DiT pins before decode.
const H3_LOW_VRAM_BUDGET_BYTES: u64 = 8 * (1u64 << 30) + 512 * (1u64 << 20);
/// The output a take's latents are handed out as: the name its interface declares, by which they stay on the machine
/// and a pickup finds them.
pub(crate) const H3_LATENTS_OUTPUT: &str = "latents";

// ============================================================================
// Shared AdaLN, Qwen3-VL Multimodal Encode & Visual/Tiled Decode Helpers
// ============================================================================

/// Resolve per-step AdaLN modulation source on `&mut Request<'_>` (`Tables` if pruned/side-file,
/// else `.reusable()` hoisted `PrecomputedAdalnTables`!), applying any active runtime
/// [`H3AdalnCurveStack`] deltas (`cr-712`).
pub(super) async fn resolve_adaln_source_on_request(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
    tables: Option<Arc<AdalnPrunedHostTables>>,
    adaln_curves: Option<&H3AdalnCurveStack>,
    plan: &Ref2VaPackedPlan,
    schedule: &H3DualSchedule,
) -> AuthorResult<H3AdalnSource> {
    if let Some(tables) = tables {
        let src = H3AdalnSource::Tables(tables);
        return match adaln_curves {
            Some(curves) if !curves.is_empty() => src
                .with_adaln_curves(curves)
                .map_err(|e| invalid_op("resolve_adaln_source", e)),
            _ => Ok(src),
        };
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
    let mut tables = PrecomputedAdalnTables::compute_on_request(
        req,
        "model",
        &meta.model_cfg,
        &req_t,
        &req_pairs,
        DType::Bf16,
    )
    .await?;
    if let Some(curves) = adaln_curves
        && !curves.is_empty()
    {
        tables
            .apply_adaln_curves(curves)
            .map_err(|e| invalid_op("resolve_adaln_source", e))?;
    }
    Ok(H3AdalnSource::Precomputed(tables))
}

/// Encode multimodal Qwen3-VL prompt + references through `req.encode_text` using exact
/// `"preformatted"` presentation matching `StrassenNativeTeService` byte-for-byte without
/// intermediate `TextEncodeVideoClip` frame clones.
pub(super) async fn encode_h3_qwen3vl_on_request<'r>(
    req: &mut Request<'r>,
    prompt: &str,
    decoded_refs: &[DecodedRefMedia],
    fl2va_anchors: &[&TextEncodeRgbImage],
    expected_text_dim: usize,
) -> AuthorResult<(Tensor<'r>, Vec<u8>)> {
    let mut formatted = String::new();
    let mut media_items: Vec<Media> = Vec::with_capacity(decoded_refs.len() + fl2va_anchors.len());
    let mut audio_idx = 0usize;
    let mut pic_idx = 0usize;
    let mut vid_idx = 0usize;

    for dr in decoded_refs {
        match dr.kind {
            RefKind::Audio => {
                if dr.audio_stereo.is_none() {
                    return Err(invalid_op(
                        "decode_audio_ref",
                        "audio reference decoded with no audio samples",
                    ));
                }
                // Qwen3-VL has no audio tower: `<Audio N>:` is text-only without `<__media__>`,
                // matching `RefKind::Video` with audio below and `native_te_adapter.rs`.
                audio_idx += 1;
                formatted.push_str(&format!("<Audio {audio_idx}>: "));
            }
            RefKind::Image => {
                pic_idx += 1;
                formatted.push_str(&format!("<Picture {pic_idx}>: <__media__>"));
                let handle = req.stage_host_image(HostImage::from_rgb8(
                    dr.width,
                    dr.height,
                    dr.rgb_frames.clone(),
                )?)?;
                media_items.push(Media::Image(handle));
            }
            RefKind::Video => {
                if dr.num_frames == 0 {
                    return Err(invalid_op(
                        "encode_h3_qwen3vl",
                        "reference video contains 0 frames",
                    ));
                }
                let has_audio = dr.audio_stereo.is_some();
                if has_audio {
                    audio_idx += 1;
                    formatted.push_str(&format!("<Audio {audio_idx}>: "));
                }
                vid_idx += 1;
                formatted.push_str(&format!("<Video {vid_idx}>: <__media__>"));
                let fps_f64 = dr.fps.max(0.1);
                let fps = RationalFps::new((fps_f64 * 1000.0).round().max(1.0) as u32, 1000);
                let frame_bytes = (dr.width as usize) * (dr.height as usize) * 3;
                let frames_rgb: Vec<Vec<u8>> = (0..dr.num_frames)
                    .map(|f| dr.rgb_frames[f * frame_bytes..(f + 1) * frame_bytes].to_vec())
                    .collect();
                let frame_times: Vec<f64> = (0..dr.num_frames)
                    .map(|i| (i as f64) / fps_f64)
                    .collect();
                media_items.push(req.stage_media(HostMedia::VideoRgb8 {
                    width: dr.width,
                    height: dr.height,
                    source_fps: fps,
                    sample_fps: H3_QWEN_VIDEO_SAMPLE_FPS as f32,
                    frames: frames_rgb,
                    frame_times,
                    has_audio,
                })?);
            }
        }
    }
    for img in fl2va_anchors {
        pic_idx += 1;
        formatted.push_str(&format!("<Picture {pic_idx}>: <__media__>"));
        let handle =
            req.stage_host_image(HostImage::from_rgb8(img.width, img.height, img.rgb.clone())?)?;
        media_items.push(Media::Image(handle));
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
    /// Start offset in seconds from which `audio_stereo` was decoded (non-zero for locked
    /// `<Audio 1>` on pickup / multi-segment shots, `cr-710`).
    pub(crate) audio_start_s: f64,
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
        VideoFor::Guide(dst_w, dst_h) => match Mp4Reader::probe(path).ok() {
            Some(p)
                if recommended_source_alignment((p.width, p.height), (dst_w, dst_h))
                    == VideoSourceAlignment::Stretch =>
            {
                FrameFit::Stretch
            }
            _ => FrameFit::Cover,
        },
        VideoFor::Take(..) => FrameFit::Stretch,
    };
    let decoded = decode_video_range_resampled_rgb8(
        path,
        H3_FPS,
        from_s,
        max_frames,
        include_audio.then_some(H3_AUDIO_SAMPLING_RATE),
        fit,
        |w, h| {
            resolve_video_source_grid(w, h, video_for)
                .map_err(|e| invalid_op("resolve_video_source_grid", e))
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
        audio_start_s: from_s.max(0.0),
    })
}

fn decode_all_reference_media(
    references: &[H3ReferenceInput],
    plate_src: Option<&MediaSource>,
    canvas_w: u32,
    canvas_h: u32,
    default_short_edge: u32,
    locked_audio_window: Option<(f64, f64)>,
) -> Result<Vec<DecodedRefMedia>> {
    enum ProbedRef {
        PlateOpening,
        Image {
            fallback: Option<(u32, u32, Vec<u8>)>,
        },
        Video {
            max_frames: usize,
        },
        Audio,
    }

    // Step A: Probe header/container metadata first to resolve the aggregate vision-token budget
    // with 0 raw full-res images or full plate videos buffered.
    let mut probed = Vec::with_capacity(references.len());
    let mut raw_image_dims = Vec::new();
    let mut video_tokens = 0usize;

    for r in references {
        match r.kind {
            RefKind::Image if matches!(r.source, MediaSource::PlateOpening) => {
                if plate_src.is_none() {
                    return Err(Error::Config("missing edit plate".into()));
                }
                raw_image_dims.push((canvas_w, canvas_h));
                probed.push(ProbedRef::PlateOpening);
            }
            RefKind::Image => {
                if let Some((w, h)) = r.source.probe_image_dimensions() {
                    raw_image_dims.push((w, h));
                    probed.push(ProbedRef::Image { fallback: None });
                } else {
                    let (w, h, rgb) = decode_image_source(&r.source)?;
                    raw_image_dims.push((w, h));
                    probed.push(ProbedRef::Image {
                        fallback: Some((w, h, rgb)),
                    });
                }
            }
            RefKind::Video => {
                let path = match &r.source {
                    MediaSource::Staged(path) => path,
                    MediaSource::Ref { field, value } => {
                        return Err(Error::Config(format!(
                            "input_not_staged: field `{field}` reference `{value}` was not staged"
                        )));
                    }
                    _ => {
                        return Err(Error::Config(
                            "video reference must be a video file path".into(),
                        ));
                    }
                };
                let (probe, resampled_frames) = probe_video_resampled_frame_count(path, H3_FPS)
                    .map_err(|e| Error::Config(e.to_string()))?;
                let clip = clip_canvas_size(probe.width, probe.height)
                    .map_err(|e| Error::Config(format!("invalid reference video geometry: {e}")))?;
                video_tokens = video_tokens.saturating_add(reference_video_vision_tokens(
                    clip.width,
                    clip.height,
                    resampled_frames,
                    f64::from(H3_FPS),
                ));
                probed.push(ProbedRef::Video {
                    max_frames: resampled_frames,
                });
            }
            RefKind::Audio => {
                probed.push(ProbedRef::Audio);
            }
        }
    }

    let resolved_edge =
        resolve_reference_image_short_edge(&raw_image_dims, default_short_edge, video_tokens);

    // Step B: Bounded range decode + immediate resize & drop per reference.
    let mut out = Vec::with_capacity(probed.len());
    for (r, slot) in references.iter().zip(probed) {
        match slot {
            ProbedRef::PlateOpening => {
                let guide_src =
                    plate_src.ok_or_else(|| Error::Config("missing edit plate".into()))?;
                let frame0 = decode_video_source(
                    guide_src,
                    VideoFor::Guide(canvas_w, canvas_h),
                    false,
                    0.0,
                    1,
                )?;
                let frame_bytes = (frame0.width as usize)
                    .checked_mul(frame0.height as usize)
                    .and_then(|pixels| pixels.checked_mul(3))
                    .ok_or_else(|| {
                        Error::Config("edit plate opening frame dimensions overflow".into())
                    })?;
                if frame0.num_frames == 0 || frame0.rgb_frames.len() < frame_bytes || frame_bytes == 0 {
                    return Err(Error::Config("edit plate has no opening frame".into()));
                }
                let (grid_w, grid_h) =
                    resolve_reference_image_grid(frame0.width, frame0.height, resolved_edge)?;
                let fitted = cover_within_aspect(
                    &frame0.rgb_frames[..frame_bytes],
                    frame0.width,
                    frame0.height,
                    grid_w,
                    grid_h,
                    H3_MAX_CANVAS_RATIO,
                )
                .map_err(|e| Error::Media(e.to_string()))?;
                drop(frame0);
                out.push(DecodedRefMedia {
                    kind: RefKind::Image,
                    width: grid_w,
                    height: grid_h,
                    num_frames: 1,
                    fps: f64::from(H3_FPS),
                    rgb_frames: fitted,
                    audio_stereo: None,
                    audio_start_s: 0.0,
                });
            }
            ProbedRef::Image { fallback } => {
                let (w, h, rgb) = match fallback {
                    Some(decoded) => decoded,
                    None => decode_image_source(&r.source)?,
                };
                let (grid_w, grid_h) = resolve_reference_image_grid(w, h, resolved_edge)?;
                let fitted = cover_within_aspect(&rgb, w, h, grid_w, grid_h, H3_MAX_CANVAS_RATIO)
                    .map_err(|e| Error::Media(e.to_string()))?;
                drop(rgb);
                out.push(DecodedRefMedia {
                    kind: RefKind::Image,
                    width: grid_w,
                    height: grid_h,
                    num_frames: 1,
                    fps: f64::from(H3_FPS),
                    rgb_frames: fitted,
                    audio_stereo: None,
                    audio_start_s: 0.0,
                });
            }
            ProbedRef::Video { max_frames } => {
                let vid = decode_video_source(
                    &r.source,
                    VideoFor::Reference,
                    r.has_audio.unwrap_or(false),
                    0.0,
                    max_frames,
                )?;
                out.push(vid);
            }
            ProbedRef::Audio => {
                let (start_s, max_s) = if !r.lends_voice {
                    locked_audio_window.unwrap_or((0.0, default_audio_max_seconds()))
                } else {
                    (0.0, default_audio_max_seconds())
                };
                let (left, right) = decode_audio_source_range(&r.source, start_s, max_s)?;
                out.push(DecodedRefMedia {
                    kind: RefKind::Audio,
                    width: 0,
                    height: 0,
                    num_frames: 0,
                    fps: f64::from(H3_FPS),
                    rgb_frames: Vec::new(),
                    audio_stereo: Some((left, right)),
                    audio_start_s: start_s,
                });
            }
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
pub(super) async fn encode_visual_condition_on_request(
    req: &mut Request<'_>,
    enc_cfg: &H3VaeEncoderConfig,
    enc_dtype: DType,
    frames: &mut FramesOfClip<'_>,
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
        frames,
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

/// Content-addressed memoized visual condition encode: hashes pixels outside the lock and runs
/// `normalize_rgb8_frames_to_ncthw` + GPU VAE encode unlocked via [`HostLatentMemo::get_or_encode`], a clip at a time.
pub(super) async fn encode_visual_condition_memoized(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
    rgb_frames: &[u8],
    num_frames: usize,
    height: u32,
    width: u32,
) -> AuthorResult<([usize; 5], Vec<f32>)> {
    let v_channels = meta.model_cfg.in_channels as usize;
    let key = build_reference_memo_key(
        &meta.vae_identity,
        meta.is_cuda,
        meta.video_enc_dtype,
        rgb_frames,
        num_frames,
        height,
        width,
        v_channels,
    );
    HostLatentMemo::get_or_encode(&meta.reference_memo, key, async || {
        let frame = height as usize * width as usize * 3;
        encode_visual_condition_on_request(
            req,
            &meta.video_enc_cfg,
            meta.video_enc_dtype,
            &mut |start, count| {
                let frames = rgb_frames.get(start * frame..(start + count) * frame).unwrap_or_default();
                normalize_rgb8_frames_to_ncthw(frames, count, height as usize, width as usize).map_err(|e| e.into_author_error("frames of the reference"))
            },
            num_frames,
            height,
            width,
            H3_VAE_ENCODE_PROGRESS_STAGE,
        )
        .await
    })
    .await
}

fn prepare_h3_video_tiled_rank0(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
    z_host_f32: &[f32],
    latent_shape: [usize; 5],
) -> AuthorResult<(TiledVaePlan, TiledVaeOomPolicy, Vec<f32>)> {
    let prep = (|| {
        let z_denorm = denormalize_h3_video_latents_f32(&meta.video_dec_cfg, z_host_f32)
            .map_err(|e| e.into_author_error("h3_vit_video_denorm"))?;
        let (plan, oom) = prepare_h3_video_tiled_plan(req, &meta.video_dec_cfg, latent_shape)?;
        Ok::<_, AuthorError>((plan, oom, z_denorm))
    })();
    if prep.is_err() && req.distributed().rank().is_distributed() {
        let _ = req.distributed().all_true(false);
    }
    prep
}

struct H3TileDecodeState<'r, 'u, S> {
    tile_ctx: H3VaeTileContext<'r>,
    user: &'u mut S,
}

#[inline]
fn h3_video_decoder_ready(meta: &H3VideoSessionMeta) -> bool {
    meta.video_dec_cfg.mode == H3DecoderMode::Video3d && meta.has_decoder_proj_in
}

/// Unified symmetric single-GPU & multi-GPU MiniMax-H3 tiled Video VAE decode + MP4 mux
/// delegating to [`decode_tiled_distributed_to_mp4`]: called identically by rank 0
/// (`rank0 = Some((z_host_f32, latent_shape, sink))`) and every follower rank (`rank0 = None`),
/// keeping H3's `256×256` tile geometry, `SpatialBlendMode::EndpointRamp`,
/// `denormalize_h3_video_latents_f32`, and `H3VaeTileContext` local to `minimax-h3`.
pub(super) async fn decode_h3_video_tiled_to_mp4<'r, S>(
    req: &mut Request<'r>,
    meta: &H3VideoSessionMeta,
    rank0: Option<(&[f32], [usize; 5], DistributedMp4Sink<'_>)>,
    state: &mut S,
    mut on_reset: impl FnMut(&mut S),
    mut on_delivered_chunk: impl FnMut(&mut S, Rgb8FrameChunk) -> AuthorResult<Rgb8FrameChunk>,
) -> AuthorResult<Option<Mp4WriteSummary>> {
    let (rank0_plan, rank0_oom, z_denorm_owned, rank0_shape, rank0_mp4) = match rank0 {
        Some((z_host_f32, latent_shape, sink)) => {
            let (plan, oom, z_denorm) =
                prepare_h3_video_tiled_rank0(req, meta, z_host_f32, latent_shape)?;
            (Some(plan), Some(oom), Some(z_denorm), Some(latent_shape), Some(sink))
        }
        None => (None, None, None, None, None),
    };
    let mut decode_state = H3TileDecodeState {
        tile_ctx: H3VaeTileContext::new(),
        user: state,
    };
    decode_tiled_distributed_to_mp4(
        req,
        rank0_plan,
        rank0_oom,
        h3_video_decoder_ready(meta),
        meta.video_dec_dtype,
        z_denorm_owned.as_deref().zip(rank0_shape),
        rank0_mp4,
        &mut decode_state,
        |st| {
            st.tile_ctx.clear();
            on_reset(st.user);
            Ok(())
        },
        |st, chunk| on_delivered_chunk(st.user, chunk),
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

/// Rank-0 raw RGB8 tiled Video VAE decode (no MP4 sink; used by Orbit's raw frame
/// collection and `cr-738`'s overlapped streaming compositor) delegating to
/// [`decode_tiled_distributed_with_tile_schedule`], wire-compatible with follower
/// [`decode_h3_video_tiled_to_mp4(..., None, ...)`].
#[allow(clippy::too_many_arguments)]
async fn decode_h3_video_tiled_raw<'r, S>(
    req: &mut Request<'r>,
    meta: &H3VideoSessionMeta,
    z_host_f32: &[f32],
    latent_shape: [usize; 5],
    tile_schedule: Option<&SparseVaeTileSchedule>,
    state: &mut S,
    mut on_reset: impl FnMut(&mut S) -> AuthorResult<()>,
    mut on_frames: impl FnMut(&mut S, Rgb8FrameChunk) -> AuthorResult<()>,
) -> AuthorResult<usize> {
    let (plan, oom, z_denorm) =
        prepare_h3_video_tiled_rank0(req, meta, z_host_f32, latent_shape)?;
    let mut decode_state = H3TileDecodeState {
        tile_ctx: H3VaeTileContext::new(),
        user: state,
    };
    decode_tiled_distributed_with_tile_schedule(
        req,
        Some(plan),
        Some(oom),
        h3_video_decoder_ready(meta),
        meta.video_dec_dtype,
        Some((&z_denorm, latent_shape)),
        tile_schedule,
        &mut decode_state,
        |st| {
            st.tile_ctx.clear();
            on_reset(st.user)
        },
        |st, chunk| on_frames(st.user, chunk),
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

// ============================================================================
// Standard MiniMax-H3 Live Execution (generate / edit / retake / segment / orbit)
// ============================================================================

/// Output representation requested from [`execute_minimax_h3_with_request`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum H3VideoOutputMode {
    /// Standard path: stream-decode directly into a BT.709 H.264(+AAC) MP4 container.
    MuxMp4,
    /// Orbit's: the decoded frames as they are, to be trimmed and encoded once, and no sound.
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
    pub composite: VideoCompositeMode,
    pub composite_report: Option<VideoCompositeReport>,
    pub latent_snapback: Option<H3LatentSnapbackTelemetry>,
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
    pub(super) fn follower_completed(peak_vram_bytes: u64) -> Self {
        Self {
            peak_vram_bytes,
            follower_completed: true,
            ..Default::default()
        }
    }
}

/// Metadata-only retake plan staged in Stage 1 with 0 decoded frames; Stage 3 decodes the
/// bounded `[source_from..source_to]` range, encodes prefix/suffix/anchor, and drops the frames.
struct H3StagedRetake {
    window: RetakeWindow,
    source_video: MediaSource,
}

/// Lightweight retake delivery metadata surviving from Stage 3 into Stage 4 (0 frame buffers).
struct RetakeDeliveryInfo {
    plan: RetakePlan,
    replacement_frames: u32,
}

struct H3FreshDecodedInputs {
    decoded_refs: Vec<DecodedRefMedia>,
    decoded_keyframes: Vec<(KeyframeAnchor, TextEncodeRgbImage)>,
    staged_retake: Option<H3StagedRetake>,
}

struct H3EncodedPrompt<'r> {
    hidden: Tensor<'r>,
    token_tags: Vec<u8>,
}

struct H3EncodedGuide {
    shape: [usize; 5],
    video: Vec<f32>,
    audio: Option<Vec<f32>>,
    kept: Option<KeptTokens>,
}

struct H3EncodedConditions {
    effective_num_frames: u32,
    plate_num_frames: Option<usize>,
    carried_context: Option<AVContext>,
    suffix_context: Option<AVContext>,
    ref_entries: Vec<RefLayoutEntry>,
    owned_vis_conds: Vec<([usize; 5], Vec<f32>)>,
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
    z_src_ncthw_f32: Option<([usize; 5], Vec<f32>)>,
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
    z_src_ncthw_f32: Option<([usize; 5], Vec<f32>)>,
    post_meta: H3PostDenoiseMeta,
}

pub(super) struct H3DecodedMuxResult {
    pub(super) mp4_bytes: Vec<u8>,
    pub(super) video: Mp4Probe,
    pub(super) num_frames: u32,
    pub(super) seams: Vec<u32>,
    pub(super) sound_warning: Option<String>,
    pub(super) composite_warning: Option<String>,
    pub(super) composite_report: Option<VideoCompositeReport>,
    pub(super) latent_snapback: Option<H3LatentSnapbackTelemetry>,
    pub(super) video_ncthw_f32: Vec<f32>,
    pub(super) f_lat: usize,
    pub(super) h_lat: usize,
    pub(super) w_lat: usize,
}

/// Stage 1: Either restore a `COZYSC01` `cr-497` step-boundary resume checkpoint (skipping Stages 2–4
/// and failing closed on any invalid or legacy blob) or decode public references, anchors, and retake
/// plan on rank 0.
fn prepare_or_resume_h3_inputs<'r>(
    req: &mut Request<'r>,
    cfg: &MinimaxH3Config,
    eff_req: &MinimaxH3Request,
    profile: InferenceProfile,
) -> AuthorResult<H3InputPreparation<'r>> {
    if let Some(resume_bytes) = req.resume_checkpoint().map(|b| b.to_vec()) {
        let ckpt = unpack_h3_step_checkpoint(&resume_bytes, cfg, eff_req)?;
        let post_meta = ckpt.post_meta.unwrap_or_else(|| H3PostDenoiseMeta {
            effective_num_frames: ckpt.plan.num_frames,
            deliver_start_frame: 0,
            deliver_end_frame: ckpt.plan.num_frames as usize,
            ..Default::default()
        });
        return Ok(H3InputPreparation::Resumed(H3PreparedDenoiseState {
            plan: ckpt.plan,
            schedule: ckpt.schedule,
            start_step: ckpt.next_step,
            encoded_hidden: None,
            resumed_hs_bf16: ckpt.text_hidden,
            z_src_ncthw_f32: None,
            post_meta,
        }));
    }

    let guide = eff_req.guide_video.as_ref().filter(|_| eff_req.retake.is_none());
    let locked_audio_window = if eff_req.preserves_source_audio() {
        let max_s = (f64::from(eff_req.num_frames) / f64::from(H3_FPS) + 0.5)
            .max(default_audio_max_seconds());
        let carried = eff_req.pickup.as_ref().map_or(0, |p| p.carry_frames as usize);
        let start_s = eff_req
            .sound_goes_on_at()
            .map_or(0.0, |at| locked_audio_clip_window(at, carried).0);
        Some((start_s, max_s))
    } else {
        None
    };
    let decoded_refs = decode_all_reference_media(
        &eff_req.references,
        guide,
        eff_req.width,
        eff_req.height,
        default_reference_image_short_edge(profile),
        locked_audio_window,
    )?;
    let decoded_keyframes = eff_req.keyframes.iter()
        .map(|pinned| Ok((pinned.at, decode_and_resize_image(&pinned.picture, eff_req.width, eff_req.height)?)))
        .collect::<AuthorResult<Vec<_>>>()?;

    // Validate retake window / RetakePlan metadata with 0 decoded frames; defer bounded range
    // decode to Stage 3 so take frames are never held across Stage 2 Qwen3-VL text encoding.
    let staged_retake: Option<H3StagedRetake> = if let Some(ref retake) = eff_req.retake {
        if let Some(ref src_vid) = retake.source_video {
            let window = eff_req.retake_window(src_vid)?;
            Some(H3StagedRetake {
                window,
                source_video: src_vid.clone(),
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
        decoded_keyframes,
        staged_retake,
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
    let mut fl2va_anchors: Vec<&TextEncodeRgbImage> = Vec::new();
    if eff_req.qwen3vl_mode_str() == "fl2va" {
        fl2va_anchors.extend(fresh.decoded_keyframes.iter().map(|(_, picture)| picture));
    }

    let (hidden, token_tags) = encode_h3_qwen3vl_on_request(
        req,
        &eff_req.effective_prompt,
        &fresh.decoded_refs,
        &fl2va_anchors,
        text_dim,
    )
    .await?;
    req.check_cancelled()?;

    if req.tap_enabled() {
        let hs_f32 = req.readback(&hidden).await?.to_f32()?;
        req.tap_host_f32(TAP_TEXT_HIDDEN, None, hidden.shape().to_vec(), &hs_f32);
    }
    Ok(H3EncodedPrompt { hidden, token_tags })
}

/// Exact per-latent-frame pixel ranges `[f0, f1)` for MiniMax-H3's causal 3D Video VAE
/// (`clip_length = 17` frames -> `5` latents `[1, 4, 4, 4, 4]` per clip, padded with copies of
/// the final pixel frame when `num_pixel_frames` is not a multiple of `17`, with trailing
/// `token_drop = 3` already reflected in `num_latent_frames`; `cr-623`).
fn h3_vae_latent_pixel_ranges(
    num_pixel_frames: usize,
    num_latent_frames: usize,
) -> Vec<Range<usize>> {
    if num_pixel_frames == 0 || num_latent_frames == 0 {
        return Vec::new();
    }
    if num_latent_frames == 1 {
        return std::iter::once(0..num_pixel_frames).collect();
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
            f0..f1
        })
        .collect()
}

/// The tokens to read of a clip that was encoded to `shape`.
fn thinned(rgb: &[u8], width: u32, height: u32, shape: [usize; 5], [_, patch_h, patch_w]: [u64; 3]) -> AuthorResult<KeptTokens> {
    let (width, height) = (width as usize, height as usize);
    let encoded_from = h3_vae_latent_pixel_ranges(rgb.len() / (width * height * 3).max(1), shape[2]);
    let grid = ClipGrid { rows: shape[3] / patch_h as usize, columns: shape[4] / patch_w as usize, encoded_from: &encoded_from };
    let kept = thin_clip(&grid, rgb, width, height).map_err(|e| invalid_op("thin_clip", e))?;
    tracing::info!(kept = kept.len(), of = kept.of(), "MiniMax-H3 leaves out the still parts of a clip");
    Ok(kept)
}

/// Stage 3: Encode visual/audio conditioning inputs sequentially with unlocked
/// `HostLatentMemo::get_or_encode`, dropping each stage's RGB8/PCM buffer immediately after
/// encoding (carried context -> suffix -> refs -> guide -> first/last anchors).
async fn prepare_and_encode_h3_conditions(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
    eff_req: &MinimaxH3Request,
    fresh: H3FreshDecodedInputs,
    profile: InferenceProfile,
) -> AuthorResult<(H3EncodedConditions, Option<RetakeDeliveryInfo>)> {
    let a_channels = meta.model_cfg.audio_in_channels as usize;
    let patch_h = meta.model_cfg.patch_size[1] as usize;
    let patch_w = meta.model_cfg.patch_size[2] as usize;
    let memo_stats_before = meta
        .reference_memo
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .stats();

    let H3FreshDecodedInputs {
        decoded_refs,
        mut decoded_keyframes,
        staged_retake,
    } = fresh;

    if !decoded_refs.is_empty() {
        let has_ref_video = decoded_refs.iter().any(|r| r.kind == RefKind::Video);
        req.stage(if has_ref_video {
            H3_VAE_ENCODE_PROGRESS_STAGE
        } else {
            "encoding reference images"
        });
    }

    // When a locked `<Audio 1>` or audio-bearing `<Video 1>` soundtrack (`hear_source_audio=true,
    // generate_audio=false`) owns the segment's audio timeline, suppress `carried_context.audio`
    // so two clean `t=1.0` audio tensors never collide at overlapping rotary ticks (`cr-710`).
    let replaces_carried_audio = eff_req.replaces_carried_sound();

    let continuation_ctx: Option<AVContext> = if let Some(ref cont) = eff_req.continuation {
        let bytes = read_media_raw_bytes(&cont.source)?;
        let mut ctx_v3 = AVContext::decode_safetensors(&bytes)
            .map_err(|e| Error::Config(format!("invalid AVContext v3: {e}")))?;
        if !cont.carry_audio
            || replaces_carried_audio
            || (!eff_req.generate_audio && !eff_req.hear_source_audio)
        {
            ctx_v3.audio = None;
            ctx_v3.audio_offset = Rational::ZERO;
        } else if let Some(sound) =
            sound_for_latents(&ctx_v3, eff_req.pickup.as_ref(), meta.audio_cfg.hop_length())?
        {
            let audio = encode_context_sound(req, meta, a_channels, sound, true).await?;
            ctx_v3 = AVContext::new(
                ctx_v3.video,
                Some(audio),
                Rational::ZERO,
                ctx_v3.provenance,
            )
            .map_err(|e| invalid_op("AVContext::new", e))?;
        }
        (ctx_v3.video.is_some() || ctx_v3.audio.is_some()).then_some(ctx_v3)
    } else {
        None
    };

    // 1–2. Carried context & retake suffix (decode bounded range, encode, drop source immediately).
    //      When `continuation_ctx` has `video.is_none()` on a retake or joined pickup, fall back
    //      to decoding `source_video` / `take_video` so visual continuity is never lost (`cr-710`).
    let (mut carried_context, mut suffix_context, retake_delivery, retake_sample_frames) =
        if let Some(staged) = staged_retake {
            let RetakeWindow {
                plan,
                prefix_frames,
                replacement_frames,
                suffix_frames,
                sample_frames,
            } = staged.window;
            let usable_continuation = continuation_ctx.filter(|ctx| ctx.video.is_some());
            let own_end = decoded_keyframes.iter().any(|(at, _)| *at == KeyframeAnchor::Last);
            let need_source_video = usable_continuation.is_none()
                || plan.suffix
                || (!own_end && plan.last_frame_anchor.is_some());
            let (carried, suffix) = if need_source_video {
                let source_from = (plan.start as usize).saturating_sub(CONTEXT_FRAMES[2] as usize);
                let source_to = (plan.end + suffix_frames) as usize;
                let want_retake_audio =
                    !replaces_carried_audio && (eff_req.generate_audio || eff_req.hear_source_audio);
                let source = decode_video_source(
                    &staged.source_video,
                    VideoFor::Take(eff_req.width, eff_req.height),
                    want_retake_audio,
                    source_from as f64 / f64::from(H3_FPS),
                    source_to - source_from,
                )?;
                let fb = (source.width as usize) * (source.height as usize) * 3;
                if !own_end
                    && let Some(anchor_f) = plan.last_frame_anchor
                    && source.num_frames > 0
                {
                    let idx = (anchor_f as usize)
                        .saturating_sub(1 + source_from)
                        .min(source.num_frames - 1);
                    decoded_keyframes.push((KeyframeAnchor::Last, TextEncodeRgbImage::new(
                        source.width,
                        source.height,
                        source.rgb_frames[idx * fb..(idx + 1) * fb].to_vec(),
                        None,
                    )));
                }
                let carried = if let Some(ctx) = usable_continuation {
                    Some(ctx)
                } else {
                    let p_end = plan.start as usize - source_from;
                    let p_start = p_end.saturating_sub(prefix_frames as usize);
                    let carry_n = p_end - p_start;
                    let prefix_audio_lead_in = if want_retake_audio && source.audio_stereo.is_some() {
                        decode_video_audio_lead_in(
                            &staged.source_video,
                            plan.start as f64 / f64::from(H3_FPS),
                            meta.audio_cfg.hop_length(),
                        )?
                    } else {
                        None
                    };
                    let audio_pcm = if want_retake_audio {
                        prefix_audio_lead_in.or_else(|| {
                            extract_h3_audio_window_at_frame(&source.audio_stereo, p_end, true)
                        })
                    } else {
                        None
                    };
                    Some(
                        finish_context_video_on_request(
                            req,
                            meta,
                            a_channels,
                            H3ContextSource {
                                rgb_frames: &source.rgb_frames[p_start * fb..p_end * fb],
                                num_frames: carry_n,
                                height: source.height,
                                width: source.width,
                                audio_pcm,
                                slice_trailing_audio: true,
                                provenance: "retake_prefix",
                            },
                        )
                        .await?,
                    )
                };
                let suffix = if plan.suffix {
                    let s_start = plan.end as usize - source_from;
                    let s_end = s_start + (RETAKE_SUFFIX_FRAMES as usize);
                    // Feed up to 5 s causal lead-in ending at `plan.end + 1.0 s` so the AudioVAE
                    // causal Transformer enters the retake suffix warm before slicing the trailing
                    // 40 ticks covering `[plan.end .. plan.end + 1.0 s)` (`cr-710`).
                    let suffix_audio_lead_in = if want_retake_audio && source.audio_stereo.is_some() {
                        decode_video_audio_lead_in(
                            &staged.source_video,
                            f64::from(plan.end) / f64::from(H3_FPS) + 1.0,
                            meta.audio_cfg.hop_length(),
                        )?
                    } else {
                        None
                    };
                    let audio_pcm = if want_retake_audio {
                        suffix_audio_lead_in.or_else(|| {
                            extract_h3_audio_window_at_frame(
                                &source.audio_stereo,
                                s_start + H3_FPS as usize,
                                true,
                            )
                        })
                    } else {
                        None
                    };
                    Some(
                        finish_context_video_on_request(
                            req,
                            meta,
                            a_channels,
                            H3ContextSource {
                                rgb_frames: &source.rgb_frames[s_start * fb..s_end * fb],
                                num_frames: RETAKE_SUFFIX_FRAMES as usize,
                                height: source.height,
                                width: source.width,
                                audio_pcm,
                                slice_trailing_audio: true,
                                provenance: "retake_suffix",
                            },
                        )
                        .await?,
                    )
                } else {
                    None
                };
                drop(source);
                (carried, suffix)
            } else {
                (usable_continuation, None)
            };
            (
                carried,
                suffix,
                Some(RetakeDeliveryInfo {
                    plan,
                    replacement_frames,
                }),
                Some(sample_frames),
            )
        } else if continuation_ctx
            .as_ref()
            .is_some_and(|ctx| ctx.video.is_some())
        {
            (continuation_ctx, None, None, None)
        } else if let Some((pick, take_video)) = eff_req
            .pickup
            .as_ref()
            .and_then(|p| p.take_video.as_ref().map(|v| (p, v)))
        {
            let before = pick.frames_before();
            let want_pickup_audio = pick.carry_audio
                && !replaces_carried_audio
                && (eff_req.generate_audio || eff_req.hear_source_audio);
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
            let audio_pcm = if want_pickup_audio {
                pickup_audio_lead_in.or_else(|| {
                    extract_h3_audio_window_at_frame(&decoded.audio_stereo, end, true)
                })
            } else {
                None
            };
            let (h, w) = (decoded.height, decoded.width);
            drop(decoded);
            let carried = finish_context_video_on_request(
                req,
                meta,
                a_channels,
                H3ContextSource {
                    rgb_frames: &carried_rgb,
                    num_frames: carry_n,
                    height: h,
                    width: w,
                    audio_pcm,
                    slice_trailing_audio: true,
                    provenance: "pickup_video",
                },
            )
            .await?;
            drop(carried_rgb);
            (Some(carried), None, None, None)
        } else {
            (continuation_ctx, None, None, None)
        };

    // Probe guide metadata (0 decoded frames) so refs know `effective_num_frames`, `plate_num_frames`,
    // and `guide_has_audio` before Stage 3 decodes & encodes `guide_video` once right after refs.
    let guide_src = eff_req.guide_video.as_ref().filter(|_| eff_req.retake.is_none());
    let probed_guide_window = guide_src.map(|src| {
        let frame_cap =
            H3GuideWindow::resolve(eff_req.num_frames, None, false).target_frames as usize;
        let probed_frames = src.video_frames_at_24fps().map(|n| n.min(frame_cap));
        let probed_has_audio =
            eff_req.should_encode_guide_audio() && src.probe_video_has_audio().unwrap_or(false);
        H3GuideWindow::resolve(eff_req.num_frames, probed_frames, probed_has_audio)
    });
    let mut effective_num_frames = if let Some(sample_frames) = retake_sample_frames {
        sample_frames
    } else if let Some(gw) = probed_guide_window {
        gw.target_frames
    } else {
        eff_req.num_frames
    };
    let mut plate_num_frames = probed_guide_window.map(|gw| gw.guide_frames as usize);
    let guide_has_audio = probed_guide_window.is_some_and(|gw| gw.guide_audio_latents > 0);
    let target_audio_ticks = audio_latent_num_frames(effective_num_frames) as usize;

    // 3. References (consumed by value one at a time; each RGB8/PCM buffer drops immediately).
    let mut ref_entries: Vec<RefLayoutEntry> = Vec::new();
    let mut owned_vis_conds: Vec<([usize; 5], Vec<f32>)> = Vec::new();
    let mut owned_aud_conds: Vec<Vec<f32>> = Vec::new();
    let mut owned_locked_audio: Option<(usize, Vec<f32>)> = None;

    // The video gets its sound from its first delivered frame on, so that's where H3 hears it too.
    let carried = carried_context.as_ref().map_or(Carry::NONE, AVContext::carry);
    let sound_from =
        first_delivered_frame(eff_req, carried, retake_delivery.is_some(), plate_num_frames);
    let sound_goes_on_at = eff_req.sound_goes_on_at();
    for (dr, input) in decoded_refs.into_iter().zip(&eff_req.references) {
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
        if locks
            && let Some((first_tick, l, r)) = locked_sound(
                input,
                &dr,
                sound_goes_on_at,
                sound_from,
                carried.head_frames() as usize,
                effective_num_frames,
            )?
        {
            let rows = match aud_rows_vec {
                Some(ref rows) if sound_from == 0 && sound_goes_on_at.is_none() => rows.clone(),
                _ => encode_audio_condition_on_request(req, meta, &l, &r).await?,
            };
            let ticks = target_audio_ticks.saturating_sub(first_tick);
            owned_locked_audio =
                Some((first_tick, trim_stereo_audio_latent_ticks(rows, a_channels, ticks)));
        }
        let audio_rows = aud_rows_vec.as_ref().map_or(0, |v| v.len() / a_channels);

        match dr.kind {
            RefKind::Image => {
                let (shape, latents) = encode_visual_condition_memoized(
                    req,
                    meta,
                    &dr.rgb_frames,
                    1,
                    dr.height,
                    dr.width,
                )
                .await?;
                let kept = if has_margins_to_cut(profile, input) {
                    let (rows, columns) = (shape[3] / patch_h, shape[4] / patch_w);
                    let picture =
                        SpatialRgbGuide::from_rgb8(&dr.rgb_frames, dr.width as usize, dr.height as usize, rows, columns)
                            .map_err(|e| invalid_op("SpatialRgbGuide::from_rgb8", e))?;
                    let kept = cut_white_margins(&picture).map_err(|e| invalid_op("cut_white_margins", e))?;
                    log_cut_white_margins(ref_entries.len(), &kept);
                    Some(kept)
                } else {
                    None
                };
                ref_entries.push(RefLayoutEntry::image(shape[3] as u32, shape[4] as u32).keeping(kept));
                owned_vis_conds.push((shape, latents));
            }
            RefKind::Video => {
                let (shape, latents) = encode_visual_condition_memoized(
                    req,
                    meta,
                    &dr.rgb_frames,
                    dr.num_frames,
                    dr.height,
                    dr.width,
                )
                .await?;
                let kept = thins_clips(profile)
                    .then(|| thinned(&dr.rgb_frames, dr.width, dr.height, shape, meta.model_cfg.patch_size))
                    .transpose()?;
                let [_, _, frames, h, w] = shape.map(|size| size as u32);
                ref_entries.push(RefLayoutEntry::video(frames, h, w, audio_rows).keeping(kept));
                owned_vis_conds.push((shape, latents));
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
        drop(dr);
    }

    // Enforce exclusivity between `owned_locked_audio` and carried/suffix context audio across
    // pickups, standalone continuations, and retakes so two clean `t = 1.0` audio tensors never
    // collide at overlapping rotary ticks (`cr-710`).
    if owned_locked_audio.is_some() && replaces_carried_audio {
        for slot in [&mut carried_context, &mut suffix_context] {
            if let Some(ref mut ctx) = *slot {
                ctx.audio = None;
                ctx.audio_offset = Rational::ZERO;
            }
            if slot.as_ref().is_some_and(|ctx| ctx.video.is_none()) {
                *slot = None;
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

    // 4. Guide video (decoded ONCE with bounded `frame_cap`, encoded, dropped immediately).
    let owned_guide = if let Some(src) = guide_src {
        let frame_cap = H3GuideWindow::resolve(eff_req.num_frames, None, false).target_frames;
        let g = decode_video_source(
            src,
            VideoFor::Guide(eff_req.width, eff_req.height),
            eff_req.should_encode_guide_audio(),
            0.0,
            frame_cap as usize,
        )?;
        let gw = H3GuideWindow::resolve(
            eff_req.num_frames,
            Some(g.num_frames),
            eff_req.should_encode_guide_audio() && g.audio_stereo.is_some(),
        );
        if retake_sample_frames.is_none() {
            effective_num_frames = gw.target_frames;
        }
        let guide_frames = (gw.guide_frames as usize).min(g.num_frames);
        plate_num_frames = Some(guide_frames);
        let fb = (g.width as usize) * (g.height as usize) * 3;
        let guide_rgb_slice = &g.rgb_frames[..g.rgb_frames.len().min(guide_frames * fb)];
        let (g_shape, g_lat) = encode_visual_condition_memoized(
            req,
            meta,
            guide_rgb_slice,
            guide_frames,
            g.height,
            g.width,
        )
        .await?;
        let kept = thins_clips(profile)
            .then(|| thinned(guide_rgb_slice, g.width, g.height, g_shape, meta.model_cfg.patch_size))
            .transpose()?;
        let audio_target_ticks = gw.guide_audio_latents as usize;
        let g_aud = if let Some((ref l, ref r)) = g.audio_stereo {
            let max_pcm = ((guide_frames as f64 / f64::from(H3_FPS))
                * f64::from(H3_AUDIO_SAMPLING_RATE))
            .round() as usize;
            let lt = &l[..l.len().min(max_pcm)];
            let rt = &r[..r.len().min(max_pcm)];
            if !lt.is_empty() && !rt.is_empty() {
                let enc = encode_audio_condition_on_request(req, meta, lt, rt).await?;
                Some(trim_stereo_audio_latent_ticks(
                    enc,
                    a_channels,
                    audio_target_ticks,
                ))
            } else {
                None
            }
        } else {
            None
        };
        drop(g);
        Some(H3EncodedGuide {
            shape: g_shape,
            video: g_lat,
            audio: g_aud,
            kept,
        })
    } else {
        None
    };

    // 5. Pinned pictures (consumed by value and dropped immediately).
    let mut owned_anchors: Vec<([usize; 5], Vec<f32>, KeyframeAnchor)> = Vec::new();
    for (at, img) in decoded_keyframes {
        let (shape, lat) =
            encode_visual_condition_memoized(req, meta, &img.rgb, 1, img.height, img.width).await?;
        owned_anchors.push((shape, lat, at));
    }

    let memo_stats_after = meta
        .reference_memo
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .stats();
    let req_hits = memo_stats_after.0.saturating_sub(memo_stats_before.0);
    let req_misses = memo_stats_after.1.saturating_sub(memo_stats_before.1);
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
            owned_locked_audio,
            owned_guide,
            owned_anchors,
        },
        retake_delivery,
    ))
}

/// Whether the white around a reference picture may go (`cr-677`, `cr-710`): not of the picture that's edited, nor of one whose white
/// is meant.
pub(super) fn has_margins_to_cut(profile: InferenceProfile, input: &H3ReferenceInput) -> bool {
    cuts_white_margins(profile)
        && !input.is_edit
        && !input.preserve_white_margin
        && !matches!(input.source, MediaSource::PlateOpening)
}

/// The first of the sampled frames that's delivered. Those carried in come before it, sampled again as
/// the head of the new part. A part that goes into a video keeps one of them, and one after its end, for
/// the sound to cross over.
fn first_delivered_frame(eff_req: &MinimaxH3Request, carried: Carry, retake: bool, plate_frames: Option<usize>) -> usize {
    let head = carried.head_frames() as usize;
    if retake || eff_req.pickup.as_ref().is_some_and(|pickup| pickup.joined) {
        head.saturating_sub(1)
    } else if plate_frames.is_some_and(|frames| frames > 0) {
        0
    } else {
        head
    }
}

/// A locked `<Audio 1>`, or `<Video 1>` with sound, as H3 hears it, and the tick of the video it begins at. One that goes on from
/// the take (`goes_on_at`) is heard from the first carried frame on; a new one from `sound_from`, the first delivered frame. Either
/// way as the video gets it (`with_source_sound`).
pub(super) fn locked_sound(
    input: &H3ReferenceInput,
    dr: &DecodedRefMedia,
    goes_on_at: Option<f64>,
    sound_from: usize,
    carried_head_frames: usize,
    effective_num_frames: u32,
) -> Result<Option<(usize, Vec<f32>, Vec<f32>)>> {
    if let Some(at) = goes_on_at {
        let heard = resolve_pickup_locked_audio_pcm(input, dr, at, carried_head_frames, effective_num_frames)?;
        return Ok(heard.map(|(left, right)| (0, left, right)));
    }
    let (first_tick, silence) = ticks_before(sound_from);
    let from_tick = |channel: &[f32]| [&vec![0.0; silence][..], channel].concat();
    Ok(dr.audio_stereo.as_ref().map(|(left, right)| (first_tick, from_tick(left), from_tick(right))))
}

/// Resolve stereo 32 kHz PCM for a locked `<Audio 1>` or audio-bearing `<Video 1>` reference that
/// goes on at `goes_on_at` on a pickup / multi-segment shot, aligned continuously from `carried_head / 24.0`
/// before that across ticks `0..T` so Stage 3 conditioning matches Stage 6's `with_source_sound` offset (`cr-710`).
pub(super) fn resolve_pickup_locked_audio_pcm(
    input: &H3ReferenceInput,
    dr: &DecodedRefMedia,
    goes_on_at: f64,
    carried_head_frames: usize,
    effective_num_frames: u32,
) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
    let Some((ref l, ref r)) = dr.audio_stereo else {
        return Ok(None);
    };
    let (want_start_s, lead_pad) = locked_audio_clip_window(goes_on_at, carried_head_frames);
    let can_seek_source = matches!(
        input.source,
        MediaSource::Staged(_) | MediaSource::InlineAudio { .. }
    );
    // `<Video 1>` Stage 1 decode caps audio to its visual reference duration (e.g. 5 s) starting
    // at 0:00, so re-decode its audio window for the full segment span on pickups.
    let needs_redecode = can_seek_source
        && (input.kind == RefKind::Video || (dr.audio_start_s - want_start_s).abs() > 1e-4);
    let (sl, sr) = if needs_redecode {
        let max_s = (f64::from(effective_num_frames) / f64::from(H3_FPS) + 0.5)
            .max(default_audio_max_seconds());
        decode_audio_source_range(&input.source, want_start_s, max_s)?
    } else {
        (l.clone(), r.clone())
    };
    if lead_pad > 0 {
        let mut pl = vec![0.0_f32; lead_pad];
        let mut pr = vec![0.0_f32; lead_pad];
        pl.extend_from_slice(&sl);
        pr.extend_from_slice(&sr);
        Ok(Some((pl, pr)))
    } else {
        Ok(Some((sl, sr)))
    }
}

/// Maximum sub-tick tail shortfall (`<= 1/3` audio tick = `267` samples at 32 kHz / 40 ticks/s)
/// zero-padded before muxing so `splice.rs`'s `apad` never inserts silence inside crossfades on
/// 311-frame / 362-frame (`exit_offset = -1/3`) segments (`cr-710`).
const MAX_SUB_TICK_AUDIO_PAD_SAMPLES: usize = H3_AUDIO_DEFAULT_HOP.div_ceil(3);

/// Slice delivered stereo PCM from AudioVAE output with exact rational sample math (`cr-710`):
/// - When `post_meta.splice.is_some()` (joined 60s shot / joined pickup / retake): `align_context_rows`
///   already shifted carried audio's rotary positions by `+entry_audio_offset`, so target audio tick
///   `(5/3) * f` aligns directly with video frame `f` and `splice_video` trims `[before]` at exact
///   frame boundaries. Slice `[5/3 * deliver_start .. 5/3 * deliver_end]` without `entry_adj` and
///   zero-pad `<= 1/3`-tick (`<= 267`-sample) tail shortfalls so crossfades stay 0-sample phase-locked.
/// - When `post_meta.splice.is_none()` (standalone or unjoined [`ContinuationPlan`] chain): slice
///   via [`ContinuationPlan::audio_samples`] honoring `entry_audio_offset`, and only zero-pad
///   `<= 1/3`-tick tail shortfalls when not exporting unjoined audio to a successor (preventing
///   8.33 ms silence dropouts in unjoined chains).
pub(super) fn slice_h3_delivered_audio(
    audio_left: &[f32],
    audio_right: &[f32],
    post_meta: &H3PostDenoiseMeta,
    export_av_context: bool,
    successor_carry_frames: u32,
    successor_carry_audio: bool,
) -> (Vec<f32>, Vec<f32>) {
    let avail = audio_left.len().min(audio_right.len());
    let deliver_start = post_meta.deliver_start_frame;
    let deliver_end = post_meta.deliver_end_frame;
    if avail == 0 || deliver_end <= deliver_start {
        return (Vec::new(), Vec::new());
    }

    let ticks_per_frame = Rational::from_ratio_const(5, 3);
    let carried = Carry {
        frames: post_meta.carried_frames,
        audio: post_meta.carried_audio,
    };
    let prefix = carried.head_frames();
    let effective = post_meta.effective_num_frames;
    let exporting_unjoined_audio = post_meta.splice.is_none()
        && export_av_context
        && successor_carry_audio
        && deliver_end == effective as usize
        && effective > successor_carry_frames;

    let (start_sample, end_sample) = if post_meta.splice.is_some() {
        let s_tick = ticks_per_frame * Rational::from_int(deliver_start as i64);
        let e_tick = ticks_per_frame * Rational::from_int(deliver_end as i64);
        Rational::audio_sample_range(s_tick, e_tick, H3_AUDIO_SAMPLING_RATE, AUDIO_TICKS_PER_S)
            .unwrap_or((0, avail))
    } else if deliver_end == effective as usize
        && effective > prefix
        && let Ok(carried_valid) = Carry::new(carried.frames, carried.audio)
    {
        let successor = if exporting_unjoined_audio {
            Carry::new(successor_carry_frames, true).unwrap_or(Carry::NONE)
        } else {
            Carry::NONE
        };
        let delivered_new = effective - prefix;
        if let Ok(plan) =
            ContinuationPlan::new(delivered_new, carried_valid, successor, Carry::NONE, 0)
            && let Ok((plan_start, plan_end)) =
                plan.audio_samples(post_meta.entry_audio_offset, H3_AUDIO_SAMPLING_RATE)
        {
            if deliver_start == prefix as usize {
                (plan_start, plan_end)
            } else {
                let entry_adj = if carried.audio {
                    post_meta.entry_audio_offset
                } else {
                    Rational::ZERO
                };
                let adj_start =
                    (ticks_per_frame * Rational::from_int(deliver_start as i64) + entry_adj)
                        .max(Rational::ZERO);
                let start_s = Rational::audio_sample_range(
                    adj_start,
                    plan.sound_end().max(adj_start),
                    H3_AUDIO_SAMPLING_RATE,
                    AUDIO_TICKS_PER_S,
                )
                .map_or(plan_start, |(s, _)| s);
                (start_s, plan_end)
            }
        } else {
            let entry_adj = if carried.audio {
                post_meta.entry_audio_offset
            } else {
                Rational::ZERO
            };
            let s_tick = (ticks_per_frame * Rational::from_int(deliver_start as i64) + entry_adj)
                .max(Rational::ZERO);
            let e_tick = ticks_per_frame * Rational::from_int(deliver_end as i64);
            Rational::audio_sample_range(
                s_tick,
                e_tick.max(s_tick),
                H3_AUDIO_SAMPLING_RATE,
                AUDIO_TICKS_PER_S,
            )
            .unwrap_or((0, avail))
        }
    } else {
        let entry_adj = if carried.audio {
            post_meta.entry_audio_offset
        } else {
            Rational::ZERO
        };
        let s_tick = (ticks_per_frame * Rational::from_int(deliver_start as i64) + entry_adj)
            .max(Rational::ZERO);
        let e_tick = ticks_per_frame * Rational::from_int(deliver_end as i64);
        Rational::audio_sample_range(
            s_tick,
            e_tick.max(s_tick),
            H3_AUDIO_SAMPLING_RATE,
            AUDIO_TICKS_PER_S,
        )
        .unwrap_or((0, avail))
    };

    let lo = start_sample.min(avail);
    let hi = end_sample.min(avail).max(lo);
    let mut out_l = audio_left[lo..hi].to_vec();
    let mut out_r = audio_right[lo..hi].to_vec();

    if !exporting_unjoined_audio {
        let tail_shortfall = end_sample.saturating_sub(hi);
        if tail_shortfall > 0 && tail_shortfall <= MAX_SUB_TICK_AUDIO_PAD_SAMPLES {
            out_l.resize(out_l.len() + tail_shortfall, 0.0);
            out_r.resize(out_r.len() + tail_shortfall, 0.0);
        }
    }
    (out_l, out_r)
}

/// The whole audio ticks before a frame, and the samples between the last of them and the frame.
fn ticks_before(frame: usize) -> (usize, usize) {
    let samples = (frame * H3_AUDIO_SAMPLING_RATE as usize + H3_FPS as usize / 2) / H3_FPS as usize;
    let tick = (H3_AUDIO_SAMPLING_RATE / AUDIO_TICKS as u32) as usize;
    (samples / tick, samples % tick)
}

pub(super) fn log_step_tokens(counted: Option<(u32, u32)>, plan: &Ref2VaPackedPlan, from_text_encoder: usize) {
    tracing::info!(
        ?counted,
        laid_out = plan.total_tokens(),
        from_text_encoder,
        "MiniMax-H3 tokens of a step, as admission was told and as they are"
    );
}

/// Stage 4: Assemble `Ref2VaPackedPlan` with exact 5-stage RNG order, guide/carried/reference
/// video Sol unprotection, `H3DualSchedule`, and delivery metadata.
fn assemble_h3_denoise_plan<'r>(
    cfg: &MinimaxH3Config,
    eff_req: &MinimaxH3Request,
    prompt: H3EncodedPrompt<'r>,
    conds: H3EncodedConditions,
    retake_delivery: Option<&RetakeDeliveryInfo>,
    profile: InferenceProfile,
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

    let seen = conds.ref_entries.iter().filter(|entry| entry.visual_shape.is_some());
    let vis_views: Vec<VisualConditionLatent<'_>> = conds
        .owned_vis_conds
        .iter()
        .zip(seen)
        .map(|((shape, data), entry)| VisualConditionLatent {
            shape: *shape,
            data: data.as_slice(),
            kept: entry.kept.as_ref(),
        })
        .collect();
    let aud_views: Vec<&[f32]> = conds.owned_aud_conds.iter().map(Vec::as_slice).collect();
    let guide_view = conds.owned_guide.as_ref().map(|g| GuideLatentInput {
        video: VisualConditionLatent {
            shape: g.shape,
            data: g.video.as_slice(),
            kept: g.kept.as_ref(),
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
                kept: None,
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

    log_step_tokens(eff_req.counted_tokens, &plan, prompt.token_tags.len());

    let schedule = H3DualSchedule::build(eff_req.steps, eff_req.turbo)
        .map_err(|e| invalid_op("H3DualSchedule::build", e))?;
    plan.build_timestep_plan(&schedule)
        .map_err(|e| invalid_op("build_timestep_plan", e))?;

    let entry_audio_offset = conds
        .carried_context
        .as_ref()
        .filter(|c| c.audio.is_some())
        .map_or(Rational::ZERO, |c| c.audio_offset);
    let carried_in = conds
        .carried_context
        .as_ref()
        .map(AVContext::carry)
        .unwrap_or(Carry::NONE);
    let head = carried_in.head_frames() as usize;
    let first =
        first_delivered_frame(eff_req, carried_in, retake_delivery.is_some(), conds.plate_num_frames);
    let sampled = conds.effective_num_frames as usize;
    let one_frame_s = 1.0 / f64::from(H3_FPS);
    let splice_overlap_s = if head > 0 { one_frame_s } else { 0.0 };
    let (deliver_start_frame, deliver_end_frame, splice) = if let Some(retake) = retake_delivery {
        let last = head + retake.replacement_frames as usize + 1;
        // A redo that runs to the end ends past it, so none of the old footage is left there.
        let end_f = if retake.plan.suffix { retake.plan.end } else { retake.plan.end + 1 };
        let at = SpliceAt {
            start_s: f64::from(retake.plan.start) / f64::from(H3_FPS),
            end_s: Some(f64::from(end_f) / f64::from(H3_FPS)),
            overlap_s: splice_overlap_s,
        };
        (first, last.min(sampled), Some(at))
    } else if let Some(pickup) = eff_req.pickup.as_ref().filter(|pickup| pickup.joined) {
        let at = SpliceAt { start_s: pickup.start_s, end_s: None, overlap_s: splice_overlap_s };
        (first, sampled, Some(at))
    } else if let Some(plate_n) = conds.plate_num_frames
        && plate_n > 0
    {
        (first, sampled.min(plate_n), None)
    } else {
        (first, sampled, None)
    };
    let keep_z_src = eff_req.composite != VideoCompositeMode::Off
        && profile != InferenceProfile::Exact
        && matches!(eff_req.guide_video, Some(MediaSource::Staged(_)))
        && splice.is_none()
        && deliver_start_frame == 0
        && eff_req.plate != Some(PlateMode::MotionTransfer);
    let expected_z_src_shape = [
        1,
        v_channels,
        plan.num_latent_frames as usize,
        plan.latent_height as usize,
        plan.latent_width as usize,
    ];
    let z_src_ncthw_f32 = if keep_z_src {
        conds
            .owned_guide
            .and_then(|g| (g.shape == expected_z_src_shape).then_some((g.shape, g.video)))
    } else {
        None
    };

    let post_meta = H3PostDenoiseMeta {
        effective_num_frames: conds.effective_num_frames,
        deliver_start_frame,
        deliver_end_frame,
        carried_frames: carried_in.frames,
        carried_audio: carried_in.audio,
        entry_audio_offset,
        splice,
        retake_warnings: retake_delivery
            .map(|retake| retake.plan.warnings.clone())
            .unwrap_or_default(),
    };

    Ok(H3PreparedDenoiseState {
        plan,
        schedule,
        start_step: 0,
        encoded_hidden: Some(prompt.hidden),
        resumed_hs_bf16: None,
        z_src_ncthw_f32,
        post_meta,
    })
}

fn prepare_h3_video_decode_latents(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
    eff_req: &MinimaxH3Request,
    denoise_out: &H3DenoiseOutput,
    post_meta: &H3PostDenoiseMeta,
) -> AuthorResult<(Vec<f32>, [usize; 5])> {
    let v_channels = meta.model_cfg.in_channels as usize;
    let f_lat = video_latent_num_frames(post_meta.effective_num_frames)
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
    Ok((video_ncthw_f32, [1, v_channels, f_lat, h_lat, w_lat]))
}

fn capture_first_video_tap_frame(
    capture_tap: bool,
    tap: &mut Option<(usize, usize, Vec<f32>)>,
    rgb: &[u8],
    width: usize,
    height: usize,
) {
    let frame_bytes = width * height * 3;
    if capture_tap && tap.is_none() && rgb.len() >= frame_bytes {
        let f32_frame: Vec<f32> = rgb[..frame_bytes]
            .iter()
            .map(|&b| f32::from(b) / 255.0)
            .collect();
        *tap = Some((height, width, f32_frame));
    }
}

/// Stage 6: Unpatchify latents, decode 32 kHz stereo audio + canonical tiled video with OOM retry
/// and zero-duplicate MP4 writer reset, mux BT.709 H.264+AAC MP4, and splice a redo or a pickup into its take.
#[allow(clippy::too_many_arguments)]
async fn decode_and_mux_h3_video_audio(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
    eff_req: &MinimaxH3Request,
    work_dir: &Path,
    denoise_out: &H3DenoiseOutput,
    post_meta: &H3PostDenoiseMeta,
    z_src_ncthw_f32: Option<([usize; 5], Vec<f32>)>,
    profile: InferenceProfile,
) -> AuthorResult<H3DecodedMuxResult> {
    let deliver_start_frame = post_meta.deliver_start_frame;
    let deliver_end_frame = post_meta.deliver_end_frame;
    let (video_ncthw_f32, latent_shape) =
        prepare_h3_video_decode_latents(req, meta, eff_req, denoise_out, post_meta)?;
    let [_, _, f_lat, h_lat, w_lat] = latent_shape;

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
        .with_color_range(VideoColorRange::Limited)
        .with_metadata_tag("title", "cozy-runtime minimax-h3");
    mp4_cfg.fps = H3_FPS;
    mp4_cfg = if post_meta.splice.is_some() { mp4_cfg.for_splicing() } else { mp4_cfg.for_keeping() };

    let composite_source = match (eff_req.composite, &eff_req.guide_video) {
        (mode, Some(MediaSource::Staged(source)))
            if mode != VideoCompositeMode::Off
                && post_meta.splice.is_none()
                && deliver_start_frame == 0 =>
        {
            Some((mode, source.as_path()))
        }
        _ => None,
    };

    let delivered_video_frames = deliver_end_frame.saturating_sub(deliver_start_frame) as u32;
    let sliced_audio = generated_audio.as_ref().map(|(audio_left, audio_right)| {
        slice_h3_delivered_audio(
            audio_left,
            audio_right,
            post_meta,
            eff_req.export_av_context,
            eff_req.successor_carry_frames,
            eff_req.successor_carry_audio,
        )
    });
    let audio_slice: Option<(&[f32], &[f32])> = sliced_audio
        .as_ref()
        .filter(|(l, r)| !l.is_empty() && l.len() == r.len())
        .map(|(l, r)| (l.as_slice(), r.as_slice()));

    let capture_tap = req.tap_enabled();

    // Final-latent 3D `M_dit(t, y, x)` (`z_gen` vs `z_src` at `sigma = 0.0`) anti-flicker gate +
    // temporal chunk-skip & per-window sparse canonical tile H3 VAE decode plan (`cr-768`),
    // overlaid directly onto `cr-738`'s single-pass streaming compositor.
    let mut latent_snapback_telem: Option<H3LatentSnapbackTelemetry> = None;
    let mut dit_mask: Option<Arc<DitActiveSpacetimeMask>> = None;
    let mut tile_schedule_for_sink: Option<SparseVaeTileSchedule> = None;

    let mut z_src_ncthw_f32 = z_src_ncthw_f32;
    if composite_source.is_some()
        && profile != InferenceProfile::Exact
        && let Some((src_shape, z_src)) = z_src_ncthw_f32.take()
        && src_shape == latent_shape
    {
        let snap_cfg = H3LatentSnapbackConfig::default();
        let temporal = decode_h3_video_temporal_plan(&meta.video_dec_cfg, f_lat)
            .map_err(|e| invalid_op("decode_h3_video_temporal_plan", e))?;
        let canonical_grid = build_h3_canonical_tile_grid(
            h_lat,
            w_lat,
            meta.video_dec_cfg.tile_size,
            meta.video_dec_cfg.min_overlap,
            meta.video_dec_cfg.patch_size_s,
        )
        .map_err(|e| invalid_op("build_h3_canonical_tile_grid", e))?;
        let full_tiles = canonical_grid.num_tiles();

        let decision =
            analyze_h3_final_latent_snapback(&video_ncthw_f32, &z_src, latent_shape, &snap_cfg)
                .map_err(|e| invalid_op("analyze_h3_final_latent_snapback", e))?;
        drop(z_src);

        let can_partial_decode = !req.distributed().rank().is_distributed() && !req.tap_enabled();

        if let Some(ref active_3d) = decision.active_3d {
            let roi_plan = plan_h3_vae_roi_decode(
                active_3d,
                f_lat,
                h_lat,
                w_lat,
                &temporal.0,
                meta.video_dec_cfg.tile_size,
                meta.video_dec_cfg.min_overlap,
                meta.video_dec_cfg.patch_size_s,
                &snap_cfg,
            )
            .map_err(|e| invalid_op("plan_h3_vae_roi_decode", e))?;

            let n_pix = delivered_video_frames as usize;
            let ranges = h3_vae_latent_pixel_ranges(n_pix, f_lat);
            let (
                used_skipped_chunks,
                used_roi_lat,
                used_roi_area,
                used_roi_tiles,
                used_decoded_tiles,
                used_per_chunk_tiles,
                decoded_cells_opt,
            ) = if can_partial_decode
                && let Some(ref window_tiles) = roi_plan.window_tiles
            {
                let cells = build_pixel_decoded_cells_from_tile_plan(
                    window_tiles,
                    &canonical_grid,
                    &temporal.0,
                    h_lat,
                    w_lat,
                    meta.video_dec_cfg.patch_size_s,
                    deliver_start_frame,
                    n_pix,
                )
                .map_err(|e| invalid_op("build_pixel_decoded_cells_from_tile_plan", e))?;
                tile_schedule_for_sink = Some(SparseVaeTileSchedule {
                    window_tiles: window_tiles.clone(),
                });
                (
                    roi_plan.skipped_vae_chunks,
                    roi_plan.spatial_roi_lat,
                    roi_plan.roi_vae_bbox_area_fraction,
                    roi_plan.roi_vae_tiles_per_chunk,
                    roi_plan.decoded_vae_tiles,
                    roi_plan.per_chunk_vae_tiles.clone(),
                    Some(cells),
                )
            } else {
                (
                    0,
                    None,
                    1.0,
                    roi_plan.full_vae_tiles_per_chunk,
                    roi_plan.total_vae_tiles,
                    vec![roi_plan.full_vae_tiles_per_chunk; roi_plan.total_vae_chunks],
                    None,
                )
            };

            match DitActiveSpacetimeMask::from_latent_grid(
                active_3d,
                f_lat,
                h_lat,
                w_lat,
                &ranges,
                n_pix,
            )
            .and_then(|m| m.with_decoded_cells(decoded_cells_opt))
            {
                Ok(mask) => {
                    dit_mask = Some(Arc::new(mask));
                }
                Err(err) => {
                    tracing::warn!(
                        "failed to build DitActiveSpacetimeMask ({err}); falling back to full decode & unmasked composite"
                    );
                    tile_schedule_for_sink = None;
                }
            }

            let ratio = H3_VAE_SPATIAL_COMPRESSION as usize;
            let mask_ok = dit_mask.is_some();
            latent_snapback_telem = Some(H3LatentSnapbackTelemetry {
                active_fraction: decision.active_fraction,
                bypassed: false,
                bypass_reason: None,
                total_vae_chunks: roi_plan.total_vae_chunks,
                skipped_vae_chunks: if mask_ok { used_skipped_chunks } else { 0 },
                roi_vae_bbox_area_fraction: if mask_ok { used_roi_area } else { 1.0 },
                full_vae_tiles_per_chunk: roi_plan.full_vae_tiles_per_chunk,
                roi_vae_tiles_per_chunk: if mask_ok {
                    used_roi_tiles
                } else {
                    roi_plan.full_vae_tiles_per_chunk
                },
                total_vae_tiles: roi_plan.total_vae_tiles,
                decoded_vae_tiles: if mask_ok {
                    used_decoded_tiles
                } else {
                    roi_plan.total_vae_tiles
                },
                per_chunk_vae_tiles: if mask_ok {
                    used_per_chunk_tiles
                } else {
                    vec![roi_plan.full_vae_tiles_per_chunk; roi_plan.total_vae_chunks]
                },
                roi_vae_bbox_px: if mask_ok {
                    used_roi_lat.map(|[y0, y1, x0, x1]| {
                        [y0 * ratio, y1 * ratio, x0 * ratio, x1 * ratio]
                    })
                } else {
                    None
                },
                fallback_full_decode: false,
                global_mean_shift: decision.global_mean_shift,
                max_channel_mean_shift: decision.max_channel_mean_shift,
                max_quadrant_mean_shift: decision.max_quadrant_mean_shift,
                p50_energy: decision.p50_energy,
                elapsed_ms: decision.elapsed_ms,
            });
        } else {
            let total_chunks = temporal.windows.len();
            latent_snapback_telem = Some(H3LatentSnapbackTelemetry {
                active_fraction: decision.active_fraction,
                bypassed: true,
                bypass_reason: decision.bypass_reason.map(|r| r.as_str().to_owned()),
                total_vae_chunks: total_chunks,
                skipped_vae_chunks: 0,
                roi_vae_bbox_area_fraction: 1.0,
                full_vae_tiles_per_chunk: full_tiles,
                roi_vae_tiles_per_chunk: full_tiles,
                total_vae_tiles: total_chunks * full_tiles,
                decoded_vae_tiles: total_chunks * full_tiles,
                per_chunk_vae_tiles: vec![full_tiles; total_chunks],
                roi_vae_bbox_px: None,
                fallback_full_decode: false,
                global_mean_shift: decision.global_mean_shift,
                max_channel_mean_shift: decision.max_channel_mean_shift,
                max_quadrant_mean_shift: decision.max_quadrant_mean_shift,
                p50_energy: decision.p50_energy,
                elapsed_ms: decision.elapsed_ms,
            });
        }
    }
    drop(z_src_ncthw_f32);

    // On rank 0, overlap single-pass compositing + final H.264 encode directly inside tiled GPU
    // VAE decode when compositing over a staged source video (`xs-293` / `cr-738` / `cr-768`).
    let (edited_mp4_path, composite_report, composite_warning) =
        if let Some((mode, source)) = composite_source {
            let expected_delivered = delivered_video_frames as usize;
            let planned_partial_decode = tile_schedule_for_sink.is_some();
            let comp_sink = (|| -> AuthorResult<H3CompositeSink<'_>> {
                if expected_delivered == 0 {
                    return Err(invalid_op(
                        "decode_h3_video_tiled_raw",
                        format!(
                            "invalid delivered frame window [{deliver_start_frame}..{deliver_end_frame})"
                        ),
                    ));
                }
                H3CompositeSink::start_with_dit_mask(
                    source,
                    mode,
                    &mp4_cfg,
                    audio_slice,
                    dit_mask.clone(),
                    planned_partial_decode,
                )
            })();
            let comp_sink = match comp_sink {
                Ok(s) => s,
                Err(err) => {
                    if req.distributed().rank().is_distributed() {
                        let _ = req.distributed().all_true(false);
                    }
                    return Err(err);
                }
            };
            // If `StreamingVideoCompositor` pre-bypassed (HDR / aspect / scale) or degraded to
            // direct fallback on an unreadable source, disable partial decode so the direct MP4
            // receives 100% genuine full-frame H3 output with zero re-decode.
            if !comp_sink.will_composite_overlapped() {
                tile_schedule_for_sink = None;
                if let Some(ref mut telem) = latent_snapback_telem
                    && !telem.bypassed
                {
                    telem.bypassed = true;
                    telem.bypass_reason = Some("composite_pre_guard".to_owned());
                    telem.skipped_vae_chunks = 0;
                    telem.roi_vae_bbox_area_fraction = 1.0;
                    telem.roi_vae_tiles_per_chunk = telem.full_vae_tiles_per_chunk;
                    telem.decoded_vae_tiles = telem.total_vae_tiles;
                    telem.per_chunk_vae_tiles =
                        vec![telem.full_vae_tiles_per_chunk; telem.total_vae_chunks];
                    telem.roi_vae_bbox_px = None;
                }
            }
            let used_partial_vae_decode = tile_schedule_for_sink.is_some();

            // Account for the active native `Mp4StreamWriter` + compositor sliding-window host RAM
            // alongside tiled VAE decode (matching `decode_tiled_distributed_to_mp4` on 4K/low-RAM hosts).
            let vae_window_ram = (eff_req.width as u64)
                .saturating_mul(eff_req.height as u64)
                .saturating_mul(3 * 36);
            let _ = req.memory_phase(MemoryPhase::NeedsRam {
                bytes: comp_sink
                    .estimated_host_ram_bytes()
                    .saturating_add(vae_window_ram),
            });
            struct CompositeDecodeAcc<'a> {
                sink: H3CompositeSink<'a>,
                seen_frames: usize,
                delivered_frames: usize,
                tap_frame: Option<(usize, usize, Vec<f32>)>,
            }
            let mut acc = CompositeDecodeAcc {
                sink: comp_sink,
                seen_frames: 0,
                delivered_frames: 0,
                tap_frame: None,
            };
            let _ = decode_h3_video_tiled_raw(
                req,
                meta,
                &video_ncthw_f32,
                latent_shape,
                tile_schedule_for_sink.as_ref(),
                &mut acc,
                |state| {
                    state.seen_frames = 0;
                    state.delivered_frames = 0;
                    state.tap_frame = None;
                    state.sink.reset_for_retry()
                },
                |state, chunk| {
                    let chunk_start = state.seen_frames;
                    let chunk_end = chunk_start + chunk.num_frames;
                    state.seen_frames = chunk_end;
                    let keep_lo = chunk_start.max(deliver_start_frame);
                    let keep_hi = chunk_end.min(deliver_end_frame);
                    if keep_hi <= keep_lo {
                        return Ok(());
                    }
                    let delivered_chunk = if keep_lo == chunk_start && keep_hi == chunk_end {
                        chunk
                    } else {
                        let rel_lo = keep_lo - chunk_start;
                        let rel_hi = keep_hi - chunk_start;
                        let frame_bytes = chunk
                            .width
                            .checked_mul(chunk.height)
                            .and_then(|px| px.checked_mul(3))
                            .ok_or_else(|| {
                                invalid_op(
                                    "decode_h3_video_tiled_raw",
                                    "chunk RGB8 frame byte size overflow",
                                )
                            })?;
                        let lo = rel_lo * frame_bytes;
                        let hi = rel_hi * frame_bytes;
                        let data = chunk
                            .data
                            .get(lo..hi)
                            .ok_or_else(|| {
                                invalid_op(
                                    "decode_h3_video_tiled_raw",
                                    format!("chunk RGB8 len {} < [{lo}..{hi})", chunk.data.len()),
                                )
                            })?
                            .to_vec();
                        Rgb8FrameChunk {
                            num_frames: rel_hi - rel_lo,
                            width: chunk.width,
                            height: chunk.height,
                            data,
                        }
                    };
                    capture_first_video_tap_frame(
                        capture_tap,
                        &mut state.tap_frame,
                        &delivered_chunk.data,
                        delivered_chunk.width,
                        delivered_chunk.height,
                    );
                    state.delivered_frames += delivered_chunk.num_frames;
                    state.sink.push_chunk(delivered_chunk)
                },
            )
            .await?;

            if let Some((th, tw, frame_f32)) = acc.tap_frame {
                req.tap_host_f32(TAP_VIDEO_FRAMES, None, vec![1, th, tw, 3], &frame_f32);
            }
            if acc.delivered_frames != expected_delivered {
                return Err(invalid_op(
                    "decode_h3_video_tiled_raw",
                    format!(
                        "delivered {} frames != expected {expected_delivered}",
                        acc.delivered_frames
                    ),
                ));
            }
            req.progress(1, 1, "decoding");
            req.stage("compositing");
            let (path, report, warning) = acc.sink.finish(expected_delivered)?;
            // If `Auto` bypassed (or source reading failed mid-stream) after a single-GPU partial
            // (chunk-skipped or ROI-cropped) VAE decode, immediately run full-frame VAE decode
            // into `mp4_cfg` so bypassed deliveries are 100% genuine untouched full-frame H3 output.
            let path = if report.bypassed && used_partial_vae_decode {
                tracing::warn!(
                    reason = report.bypass_reason.as_deref().unwrap_or("unknown"),
                    "h3_latent_snapback: video_composite bypassed after partial VAE decode; running full-frame fallback"
                );
                if let Some(ref mut telem) = latent_snapback_telem {
                    telem.fallback_full_decode = true;
                }
                req.stage("decoding");
                let mut full_cfg = mp4_cfg.clone();
                full_cfg.output_path = work_dir.join("minimax-h3-kept.mp4");
                let out_path = full_cfg.output_path.clone();
                let full_sink = DistributedMp4Sink::new(full_cfg)
                    .with_audio(audio_slice)
                    .with_frame_range(deliver_start_frame, deliver_end_frame);
                let _ = decode_h3_video_tiled_to_mp4(
                    req,
                    meta,
                    Some((&video_ncthw_f32, latent_shape, full_sink)),
                    &mut (),
                    |_| {},
                    |_, chunk| Ok(chunk),
                )
                .await?;
                out_path
            } else {
                path
            };
            (path, Some(report), warning)
        } else {
            let mut tap_frame: Option<(usize, usize, Vec<f32>)> = None;
            let sink = DistributedMp4Sink::new(mp4_cfg.clone())
                .with_audio(audio_slice)
                .with_frame_range(deliver_start_frame, deliver_end_frame);
            let _ = decode_h3_video_tiled_to_mp4(
                req,
                meta,
                Some((&video_ncthw_f32, latent_shape, sink)),
                &mut tap_frame,
                |tap| *tap = None,
                |tap, chunk| {
                    capture_first_video_tap_frame(
                        capture_tap,
                        tap,
                        &chunk.data,
                        chunk.width,
                        chunk.height,
                    );
                    Ok(chunk)
                },
            )
            .await?;
            if let Some((th, tw, frame_f32)) = tap_frame {
                req.tap_host_f32(TAP_VIDEO_FRAMES, None, vec![1, th, tw, 3], &frame_f32);
            }
            let warning = (eff_req.composite != VideoCompositeMode::Off)
                .then(|| left_out("only a part of it was made"));
            (raw_mp4_path, None, warning)
        };

    if let Some(ref telem) = latent_snapback_telem {
        tracing::info!(
            active_fraction = format_args!("{:.4}", telem.active_fraction),
            bypassed = telem.bypassed,
            bypass_reason = telem.bypass_reason.as_deref().unwrap_or("none"),
            skipped_vae_chunks = telem.skipped_vae_chunks,
            total_vae_chunks = telem.total_vae_chunks,
            roi_vae_bbox_area_fraction = format_args!("{:.4}", telem.roi_vae_bbox_area_fraction),
            roi_vae_tiles_per_chunk = telem.roi_vae_tiles_per_chunk,
            full_vae_tiles_per_chunk = telem.full_vae_tiles_per_chunk,
            decoded_vae_tiles = telem.decoded_vae_tiles,
            total_vae_tiles = telem.total_vae_tiles,
            fallback_full_decode = telem.fallback_full_decode,
            global_mean_shift = format_args!("{:.4}", telem.global_mean_shift),
            max_quadrant_mean_shift = format_args!("{:.4}", telem.max_quadrant_mean_shift),
            p50_energy = format_args!("{:.4}", telem.p50_energy),
            elapsed_ms = telem.elapsed_ms,
            "h3_latent_snapback"
        );
    }

    let (prepared_mp4_path, sound_warning) = match eff_req.original_audio_source() {
        Some(source) if eff_req.preserves_source_audio() => {
            let seconds = f64::from(delivered_video_frames) / f64::from(H3_FPS);
            let carried_head = Carry {
                frames: post_meta.carried_frames,
                audio: post_meta.carried_audio,
            }
            .head_frames() as usize;
            let audio_offset_s = locked_audio_deliver_offset_s(
                eff_req.sound_goes_on_at(),
                carried_head,
                deliver_start_frame,
            );
            with_source_sound(
                edited_mp4_path,
                source,
                audio_offset_s,
                seconds,
                post_meta.splice.is_some(),
                &mp4_cfg.metadata,
            )
        }
        _ => (edited_mp4_path, None),
    };

    let (mp4_path, video, seams) = match post_meta.splice {
        Some(at) => {
            let source = eff_req
                .spliced_into()
                .ok_or_else(|| invalid_op("splice_video", "the video to put the new part into is gone"))?;
            let path = work_dir.join("minimax-h3-spliced.mp4");
            let spliced = splice_video(source, &prepared_mp4_path, &path, at)
                .map_err(|e| invalid_op("splice_video", e))?;
            if let Some(why) = spliced.encoded_again {
                tracing::warn!("all of the film was encoded again to put a part behind it: {why}");
            }
            (path, spliced.video, spliced.seams)
        }
        None => {
            let probe = Mp4Reader::probe(&prepared_mp4_path).map_err(|e| invalid_op("probe", e))?;
            (prepared_mp4_path, probe, Vec::new())
        }
    };
    let mp4_bytes = fs::read(&mp4_path).map_err(|e| invalid_op("read_mp4", e))?;
    let final_stage = if composite_report.is_some()
        && !latent_snapback_telem
            .as_ref()
            .is_some_and(|t| t.fallback_full_decode)
    {
        "compositing"
    } else {
        "decoding"
    };
    req.progress(1, 1, final_stage);

    Ok(H3DecodedMuxResult {
        mp4_bytes,
        num_frames: video.frame_count.map_or(delivered_video_frames, |frames| frames as u32),
        video,
        seams,
        sound_warning,
        composite_warning,
        composite_report,
        latent_snapback: latent_snapback_telem,
        video_ncthw_f32,
        f_lat,
        h_lat,
        w_lat,
    })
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
    let deliver_start_frame = post_meta.deliver_start_frame;
    let deliver_end_frame = post_meta.deliver_end_frame;
    let (video_ncthw_f32, latent_shape) =
        prepare_h3_video_decode_latents(req, meta, eff_req, denoise_out, post_meta)?;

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
    let _ = decode_h3_video_tiled_raw(
        req,
        meta,
        &video_ncthw_f32,
        latent_shape,
        None,
        &mut acc,
        |state| {
            state.seen_frames = 0;
            state.kept_frames = 0;
            state.rgb8.clear();
            state.tap_frame = None;
            Ok(())
        },
        |state, chunk| {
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
                capture_first_video_tap_frame(
                    capture_tap,
                    &mut state.tap_frame,
                    slice,
                    chunk.width,
                    chunk.height,
                );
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
    let unused_lora = match (&adapters.pdd8_heads, req.host_resource::<LoraSet>(strassen_model::LORAS_RESOURCE_KEY)) {
        (Some(_), Some(loras)) => adapters::turbo_leaves_out(&loras)?,
        _ => None,
    };

    let attn_policy = req.attention_policy(AttentionPolicyRequest::Sparse {
        schedule: if turbo {
            h3_turbo_sparse_schedule
        } else {
            h3_regular_sparse_schedule
        },
        override_backend: attention_backend,
    })?;
    let cfg = &meta.model_cfg;

    let run_res = req
        .distributed()
        .leader_prepare_then_run(
            async |req| {
                let h3_req = prepare_req()?;
                let work_dir = strassen_model::resolve_work_dir(req)?;
                let prepared = match prepare_or_resume_h3_inputs(
                    req,
                    cfg,
                    &h3_req,
                    attn_policy.profile,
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
                        let (conds, retake_delivery) = prepare_and_encode_h3_conditions(
                            req,
                            &meta,
                            &h3_req,
                            fresh,
                            attn_policy.profile,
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
                            retake_delivery.as_ref(),
                            attn_policy.profile,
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
                        z_src_ncthw_f32: prepared.z_src_ncthw_f32,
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
                    adapters.adaln_curves.as_deref(),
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
                    true,
                )
                .await?
                {
                    H3DenoiseOutcome::Completed(out) => out,
                    H3DenoiseOutcome::FollowerCompleted => {
                        req.check_cancelled()?;
                        decode_h3_video_tiled_to_mp4(
                            req,
                            &meta,
                            None,
                            &mut (),
                            |_| {},
                            |_, ch| Ok(ch),
                        )
                        .await?;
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
                        let text_hidden = match hs_dev.as_ref() {
                            Some(dev) => {
                                let bytes = readback_tensor_bf16_bytes(req, dev).await?;
                                Some(HostTensor::from_raw(
                                    TensorDesc::contiguous(
                                        vec![plan.text_indices.len(), cfg.text_dim as usize],
                                        DType::Bf16,
                                    ),
                                    bytes,
                                )?)
                            }
                            None => None,
                        };
                        match finish_h3_step_paused(
                            req,
                            &plan,
                            &schedule,
                            text_hidden,
                            cfg.text_dim as usize,
                            next_step,
                            total_steps,
                            Some(local.post_meta),
                        )? {}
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
                        out_warnings.extend(unused_lora.clone());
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
                            local.z_src_ncthw_f32,
                            attn_policy.profile,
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
                        out_warnings.extend(unused_lora.clone());
                        out_warnings.extend(decoded.composite_warning);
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
                            composite: local.h3_req.composite,
                            composite_report: decoded.composite_report,
                            latent_snapback: decoded.latent_snapback,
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
        || Ok(Cow::Borrowed(h3_req)),
    )
    .await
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
    if !out.warnings.is_empty() { output_meta.insert("warnings".into(), json!(out.warnings)); }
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
        if let Some(res) = out.upscale_resolution { output_meta.insert("resolution".into(), json!(res)); }
        if let Some(st) = out.upscale_strength { output_meta.insert("denoise".into(), json!(st)); }
        if out.composite != VideoCompositeMode::Off {
            output_meta.insert("composite".into(), json!(out.composite.as_wire_str()));
        }
        if let Some(ref rep) = out.composite_report {
            output_meta.insert("composite_report".into(), json!(rep));
        }
        if let Some(ref ls) = out.latent_snapback {
            output_meta.insert("h3_latent_snapback".into(), json!(ls));
        }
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
// Orbit (`orb360`) 360-Degree Clockwise Turntable Live Execution
// ============================================================================

/// Execute `orbit` (`orb360`) 360° clockwise looping turntable on ONE unified [`Request<'_>`]: one H3 turn that begins and ends on its
/// picture. Its frames are encoded once, each a keyframe, and its sound is never decoded.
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
    let mut orbit_plan = None;
    let h3_out = execute_minimax_h3_with_request(
        req,
        orbit_req.turbo,
        None,
        H3VideoOutputMode::RawRgb8,
        || {
            let ((sw, sh, srgb), plan) = prepare_orbit_plan(orbit_req, decode_image_source)?;
            let h3_req = build_orbit_h3_request(orbit_req, &plan, &srgb, sw, sh)?;
            orbit_plan = Some(plan);
            Ok(Cow::Owned(h3_req))
        },
    )
    .await?;
    if h3_out.follower_completed {
        return Ok(Video::follower_noop());
    }
    let (width, height) = (h3_out.width, h3_out.height);
    let mut frames = h3_out
        .raw_rgb8_frames
        .ok_or_else(|| invalid_op("execute_orbit", "missing raw RGB8 frames from orbit turn"))?;
    let frame_bytes = (width as usize) * (height as usize) * 3;
    let total_frames = (h3_out.num_frames as usize).min(frames.len() / frame_bytes.max(1));
    if total_frames < 2 {
        return Err(invalid_op(
            "orbit",
            format!("orbit expected >= 2 generated frames, got {total_frames}"),
        ));
    }
    // The last frame is the first one again, so it isn't kept.
    let loop_frame_count = total_frames - 1;
    let seam_psnr_db = compute_seam_psnr_db(
        &frames[loop_frame_count * frame_bytes..total_frames * frame_bytes],
        &frames[..frame_bytes],
        width as usize,
        height as usize,
    )
    .map_err(|e| invalid_op("compute_seam_psnr_db", e))?;
    frames.truncate(loop_frame_count * frame_bytes);

    let plan =
        orbit_plan.ok_or_else(|| invalid_op("execute_orbit", "missing rank-0 orbit plan"))?;
    let work_dir = strassen_model::resolve_work_dir(req)?;

    req.stage("muxing");
    let orbit_cfg = orbit_mp4_config(&work_dir.join("orbit_loop.mp4"), width, height);
    let mp4_bytes = mux_rgb8_mp4_bytes(orbit_cfg, &frames, loop_frame_count, None, true)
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
            warnings: h3_out.warnings,
            override_video_meta: Some(BTreeMap::from([
                ("keyframe_interval".into(), json!(1)),
                ("metadata".into(), orbit_meta.clone()),
            ])),
            override_output_meta: Some(BTreeMap::from([
                ("orbit".into(), orbit_meta["orbit"].clone()),
                ("backdrop".into(), json!(plan.backdrop.as_str())),
                ("seam_psnr_db".into(), json!(seam_psnr_db)),
                ("caption".into(), json!(plan.caption)),
            ])),
            ..Default::default()
        },
    )
}
