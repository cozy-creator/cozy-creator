//! Audio source decoding, AudioVAE encode/decode, 5-second causal carried-audio lead-in
//! (`#6106` / `cr-669`), and source-sound mux helpers for MiniMax-H3.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use strassen::prelude::*;
use strassen::{Error, Result};
use strassen_media::mux::{Mp4Reader, mux_video_with_source_audio};
use strassen_media::video::{
    decode_audio_file_stereo_f32_range, extract_stereo_audio_window,
    extract_stereo_audio_window_at_frame,
};

use super::adapters::H3VideoSessionMeta;
use super::invalid_op;
use crate::audio_vae::{
    H3_AUDIO_VAE_SLOT, H3AudioVaeConfig, build_causal_attn_mask_f32, forward_h3_audio_decode,
    forward_h3_audio_encode, normalize_and_pack_stereo_audio_latents,
    unpack_and_denormalize_stereo_audio_latents,
};
use crate::continuation::AVContext;
use crate::plugin_video_req::{MediaSource, PickupRequest};
use crate::{H3_AUDIO_SAMPLING_RATE, H3_FPS, H3_MAX_DURATION_S, H3_MAX_FRAMES};

/// Upstream causal lead-in duration (`_SOUND_LEAD_S = 5` seconds, `packages/minimax-h3/minimax_h3/official.py:142`)
/// encoded before pickup/retake seams so the AudioVAE causal Transformer `pre_block` enters the
/// join with warm context before slicing the trailing `AUDIO_TICKS` (40 ticks = 1.0 s) (`cr-669`).
const H3_AUDIO_CARRIED_LEAD_IN_S: usize = 5;
/// Canonical MiniMax-H3 AudioVAE hop length (`2 * 4 * 4 * 5 * 5 = 800` samples = 25 ms at 32 kHz).
pub(super) const H3_AUDIO_DEFAULT_HOP: usize = 800;

/// Default maximum audio decode span (`15.18 s`, covering a full 362-frame `15.083 s` segment
/// without truncating the final 2 frames).
pub(super) fn default_audio_max_seconds() -> f64 {
    (f64::from(H3_MAX_FRAMES) / f64::from(H3_FPS) + 0.1).max(f64::from(H3_MAX_DURATION_S))
}

/// Start time in seconds inside a locked `<Audio 1>` soundtrack for the delivered output clip
/// (`with_source_sound`), accounting for the 1-frame splice overlap when `pickup.joined` keeps
/// `head - 1` (`cr-710`). `goes_on_at`: `MinimaxH3Request::sound_goes_on_at`.
pub(super) fn locked_audio_deliver_offset_s(
    goes_on_at: Option<f64>,
    carried_head_frames: usize,
    deliver_start_frame: usize,
) -> f64 {
    let pre_frames = carried_head_frames.saturating_sub(deliver_start_frame);
    goes_on_at.map_or(0.0, |at| (at - pre_frames as f64 / f64::from(H3_FPS)).max(0.0))
}

/// Start time in seconds (`decode_start_s >= 0.0`) and leading zero-sample pad
/// (`leading_silence_samples`) required to lock an `<Audio 1>` that goes on at `goes_on_at`
/// continuously across all sampled frames `[0 .. effective_num_frames)` of a pickup segment, which
/// starts `head / 24.0` before that (`cr-710`).
pub(super) fn locked_audio_clip_window(
    goes_on_at: f64,
    carried_head_frames: usize,
) -> (f64, usize) {
    let clip_start_s = goes_on_at - (carried_head_frames as f64) / f64::from(H3_FPS);
    if clip_start_s >= 0.0 {
        (clip_start_s, 0)
    } else {
        let pad = ((-clip_start_s) * f64::from(H3_AUDIO_SAMPLING_RATE)).round() as usize;
        (0.0, pad)
    }
}

/// Decode stereo 32 kHz PCM from `src` starting at `start_s` for at most `max_seconds` (`cr-710`).
pub(super) fn decode_audio_source_range(
    src: &MediaSource,
    start_s: f64,
    max_seconds: f64,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let start_s = if start_s.is_finite() && start_s > 0.0 {
        start_s
    } else {
        0.0
    };
    let max_seconds = if max_seconds.is_finite() && max_seconds > 0.0 {
        max_seconds
    } else {
        default_audio_max_seconds()
    };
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
            let total = left.len().min(right.len());
            if total == 0 {
                return Err(Error::Config(
                    "audio reference decoded 0 audio samples".into(),
                ));
            }
            let start_sample = (start_s * f64::from(*sample_rate)).round() as usize;
            let max_samples = (max_seconds * f64::from(*sample_rate)).round() as usize;
            if start_sample >= total {
                // Track ended before this segment's window; emit 1 hop of silence instead of crashing.
                return Ok((
                    vec![0.0_f32; H3_AUDIO_DEFAULT_HOP],
                    vec![0.0_f32; H3_AUDIO_DEFAULT_HOP],
                ));
            }
            let end = start_sample.saturating_add(max_samples).min(total);
            (left[start_sample..end].to_vec(), right[start_sample..end].to_vec())
        }
        MediaSource::Ref { field, value } => {
            return Err(Error::Config(format!(
                "input_not_staged: field `{field}` reference `{value}` was not staged"
            )));
        }
        MediaSource::Staged(path) => {
            let (l, r) = decode_audio_file_stereo_f32_range(
                path,
                H3_AUDIO_SAMPLING_RATE,
                (start_s > 0.0).then_some(start_s),
                Some(max_seconds),
            )
            .map_err(|e| Error::Config(e.to_string()))?;
            if (l.is_empty() || r.is_empty()) && start_s > 0.0 {
                // Distinguish a shorter audio file that ended before `start_s` from an invalid/silent file.
                let head = decode_audio_file_stereo_f32_range(
                    path,
                    H3_AUDIO_SAMPLING_RATE,
                    None,
                    Some(0.1),
                )
                .map_err(|e| Error::Config(e.to_string()))?;
                if !head.0.is_empty() && !head.1.is_empty() {
                    return Ok((
                        vec![0.0_f32; H3_AUDIO_DEFAULT_HOP],
                        vec![0.0_f32; H3_AUDIO_DEFAULT_HOP],
                    ));
                }
            }
            (l, r)
        }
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

pub(super) async fn encode_audio_condition_on_request(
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

pub(super) async fn decode_audio_stereo_on_request(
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

/// Extract up to `_SOUND_LEAD_S = 5` seconds (`5 * 32_000 = 160_000` samples) of stereo PCM
/// ending at `seam_sample`, aligned to an exact multiple of `hop` (`>= 1.0 s` = `32_000` samples)
/// so the encoded trailing `AUDIO_TICKS` (40) ticks align cleanly to `seam_sample` with zero drift.
pub(super) fn extract_h3_carried_audio_lead_in(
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
pub(super) fn decode_video_audio_lead_in(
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

/// The sound ahead of a pickup that goes on from a take's latents, if they hold none: an edit that keeps its source's sound
/// leaves them so, and the take has it.
pub(super) fn sound_for_latents(
    latents: &AVContext,
    pickup: Option<&PickupRequest>,
    hop: usize,
) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
    match pickup.and_then(|pickup| Some((pickup, pickup.take_video.as_ref()?))) {
        Some((pickup, take)) if latents.audio.is_none() => decode_video_audio_lead_in(take, pickup.start_s, hop),
        _ => Ok(None),
    }
}

pub(super) fn extract_h3_audio_window_at_frame(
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

/// Said of a part whose sound goes on from its take, and has ended before it.
pub(super) const SOUND_OVER: &str = "the take's own sound goes on here, but it's over before this part begins, so the part is silent";

/// Whether the sound of `source` is over by `start_s`, or as good as.
fn over_by(source: &Path, start_s: f64) -> bool {
    const LEFT_S: f64 = 0.1;
    start_s > 0.0 && decode_audio_file_stereo_f32_range(source, H3_AUDIO_SAMPLING_RATE, Some(start_s), Some(LEFT_S))
        .is_ok_and(|(left, _)| (left.len() as f64) < LEFT_S * 0.9 * f64::from(H3_AUDIO_SAMPLING_RATE))
}

/// The finished video with `seconds` of the source's sound starting at `start_s`, or as it is,
/// with a warning, if that can't be added or the sound is over by then (`cr-710`).
pub(super) fn with_source_sound(
    video: PathBuf,
    source: &Path,
    start_s: f64,
    seconds: f64,
    lossless: bool,
    metadata: &BTreeMap<String, String>,
) -> (PathBuf, Option<String>) {
    let out = video.with_file_name("minimax-h3-original-audio.mp4");
    match mux_video_with_source_audio(&video, source, &out, start_s, seconds, lossless, metadata) {
        Ok(true) => (out, over_by(source, start_s).then(|| SOUND_OVER.into())),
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
