//! Generic multi-stream / Ulysses sequence-parallel video sampling & streaming decode helpers
//! shared across video entrypoint packages (`minimax-h3`, `ltx-2.5`, `kandinsky-6`, `cr-475`).
//!
//! Strictly `#![forbid(unsafe_code)]`, `#![deny(unreachable_pub)]`, and zero model-family naming.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};

use strassen::adapter::SafetensorsArchive;
use strassen::exec::ulysses::UlyssesRankConfig;
use strassen::prelude::*;
use strassen_media::fit::{FrameFit, fit_resampled_rgb8_frames, resample_frame_count_at_fps};
use strassen_media::mux::{
    Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig, Mp4WriteSummary, try_decode_wav_stereo_f32,
};
use strassen_media::tiling::{
    slice_axis_f32, stitch_batched_tiles_16bit_to_ncthw_f32, stitch_tiles_f32,
};

use crate::error::{ModelError, Result};

#[inline]
fn video_invalid_op(op: &str, err: impl std::fmt::Display) -> AuthorError {
    AuthorError::InvalidOp {
        op: op.to_owned(),
        detail: err.to_string(),
    }
}

/// Normalize `-0.0` to `+0.0` and return exact IEEE-754 binary32 bits for map lookup keys.
#[inline]
pub fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

// ============================================================================
// Generic Ulysses Sequence-Parallel Row Sharding, Ragged Gather & Broadcast
// ============================================================================

/// Find contiguous runs `(start_in_modality, len)` of rows whose packed global index falls inside
/// `[lo, hi)`, returning `(runs, total_local_rows)`.
pub fn build_local_row_runs(indices: &[usize], lo: usize, hi: usize) -> (Vec<(usize, usize)>, usize) {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut total = 0usize;
    for (local_i, &packed_idx) in indices.iter().enumerate() {
        if packed_idx >= lo && packed_idx < hi {
            if let Some(last) = runs.last_mut()
                && last.0 + last.1 == local_i
            {
                last.1 += 1;
            } else {
                runs.push((local_i, 1));
            }
            total += 1;
        }
    }
    (runs, total)
}

/// Extract contiguous row runs from row-major `src` (`[_, cols]`).
pub fn gather_row_runs_f32(src: &[f32], runs: &[(usize, usize)], cols: usize) -> Vec<f32> {
    let total_rows: usize = runs.iter().map(|&(_, l)| l).sum();
    let mut out = Vec::with_capacity(total_rows * cols);
    for &(start, len) in runs {
        out.extend_from_slice(&src[start * cols..(start + len) * cols]);
    }
    out
}

/// Scatter ragged little-endian `f32` rank shards gathered on rank 0 back into `[total_rows, cols]`.
pub fn scatter_rank_shards_f32(
    gathered_bytes: &[u8],
    all_runs: &[Vec<(usize, usize)>],
    total_rows: usize,
    cols: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; total_rows * cols];
    let mut cursor = 0usize;
    let chunks = gathered_bytes.as_chunks::<4>().0;
    for runs in all_runs {
        for &(start, len) in runs {
            let n = len * cols;
            let dst = &mut out[start * cols..(start + len) * cols];
            for (d, &b) in dst.iter_mut().zip(&chunks[cursor..cursor + n]) {
                *d = f32::from_le_bytes(b);
            }
            cursor += n;
        }
    }
    out
}

/// Rank-local Ulysses shard plan for one target modality embedded in a globally packed sequence.
#[derive(Debug, Clone)]
pub struct UlyssesRowShardPlan {
    pub rank_cfg: UlyssesRankConfig,
    pub global_seq: usize,
    pub s_r: usize,
    pub local_range: (usize, usize),
    pub pad_len: usize,
    pub local_runs: Vec<(usize, usize)>,
    pub local_row_count: usize,
    pub rank_row_counts: Vec<usize>,
    pub all_rank_runs: Vec<Vec<(usize, usize)>>,
}

impl UlyssesRowShardPlan {
    /// Partition `target_packed_indices` across `rank_cfg.world_size` uniform padded sequence
    /// chunks `s_r = ceil(global_seq / world_size)`.
    pub fn build(
        global_seq: usize,
        rank_cfg: UlyssesRankConfig,
        target_packed_indices: &[usize],
    ) -> Self {
        let ws = rank_cfg.world_size.max(1);
        let rank = rank_cfg.rank;
        let s_r = global_seq.div_ceil(ws);
        let r_start = (rank * s_r).min(global_seq);
        let r_end = ((rank + 1) * s_r).min(global_seq);
        let valid_local = r_end.saturating_sub(r_start);
        let pad_len = s_r.saturating_sub(valid_local);

        let mut all_rank_runs = Vec::with_capacity(ws);
        let mut rank_row_counts = Vec::with_capacity(ws);
        for r in 0..ws {
            let lo = (r * s_r).min(global_seq);
            let hi = ((r + 1) * s_r).min(global_seq);
            let (runs, count) = build_local_row_runs(target_packed_indices, lo, hi);
            all_rank_runs.push(runs);
            rank_row_counts.push(count);
        }
        let local_runs = all_rank_runs[rank].clone();
        let local_row_count = rank_row_counts[rank];

        Self {
            rank_cfg,
            global_seq,
            s_r,
            local_range: (r_start, r_end),
            pad_len,
            local_runs,
            local_row_count,
            rank_row_counts,
            all_rank_runs,
        }
    }

    /// Gather this rank's local rows from the full `[total_rows, cols]` host buffer, returning a
    /// 1-row zero placeholder when `local_row_count == 0` so device state tensors stay non-empty.
    pub fn gather_local_rows_f32(&self, full_rows: &[f32], cols: usize) -> Vec<f32> {
        if self.local_row_count > 0 {
            gather_row_runs_f32(full_rows, &self.local_runs, cols)
        } else {
            vec![0.0_f32; cols]
        }
    }

    /// Gather ragged per-rank F32 shards onto rank 0 (`Ok(Some(full))` on rank 0 or single GPU,
    /// `Ok(None)` on distributed followers).
    pub fn gather_all_f32(
        &self,
        req: &mut Request<'_>,
        local_rows: &[f32],
        total_rows: usize,
        cols: usize,
    ) -> AuthorResult<Option<Vec<f32>>> {
        if !self.rank_cfg.is_distributed() {
            return Ok(Some(local_rows.to_vec()));
        }
        let local_bytes: Vec<u8> = local_rows.iter().flat_map(|f| f.to_le_bytes()).collect();
        let rank_byte_counts: Vec<usize> = self
            .rank_row_counts
            .iter()
            .map(|&c| c * cols * 4)
            .collect();
        let gathered = req.ulysses_gather_bytes_ragged(&local_bytes, &rank_byte_counts)?;
        if self.rank_cfg.rank == 0 {
            Ok(Some(scatter_rank_shards_f32(
                gathered.as_deref().unwrap_or(&[]),
                &self.all_rank_runs,
                total_rows,
                cols,
            )))
        } else {
            Ok(None)
        }
    }
}

/// Broadcast one or more `f32` slices from Ulysses rank 0 to every rank in one collective packet
/// (used for multi-phase token-pruning handoffs and elastic gang reshard boundaries).
pub fn ulysses_broadcast_f32_slices(
    req: &mut Request<'_>,
    rank0_slices: Option<&[&[f32]]>,
    expected_lens: &[usize],
) -> AuthorResult<Vec<Vec<f32>>> {
    let total_elems: usize = expected_lens.iter().sum();
    let expected_bytes = total_elems.checked_mul(4).ok_or_else(|| {
        AuthorError::InvalidShape {
            op: "ulysses_broadcast_f32_slices".into(),
            detail: "broadcast f32 byte length overflow".into(),
        }
    })?;

    let mut pkt = Vec::new();
    if let Some(slices) = rank0_slices {
        if slices.len() != expected_lens.len() {
            return Err(AuthorError::InvalidShape {
                op: "ulysses_broadcast_f32_slices".into(),
                detail: format!(
                    "rank0 slice count {} != expected {}",
                    slices.len(),
                    expected_lens.len()
                ),
            });
        }
        pkt.reserve(expected_bytes);
        for (i, (&slice, &want)) in slices.iter().zip(expected_lens.iter()).enumerate() {
            if slice.len() != want {
                return Err(AuthorError::InvalidShape {
                    op: "ulysses_broadcast_f32_slices".into(),
                    detail: format!("slice {i} len {} != expected {want}", slice.len()),
                });
            }
            for &f in slice {
                pkt.extend_from_slice(&f.to_le_bytes());
            }
        }
    }

    let raw = req.ulysses_broadcast_bytes(rank0_slices.map(|_| pkt.as_slice()))?;
    if raw.len() != expected_bytes {
        return Err(AuthorError::InvalidShape {
            op: "ulysses_broadcast_f32_slices".into(),
            detail: format!("received {} bytes != expected {expected_bytes}", raw.len()),
        });
    }
    let mut out = Vec::with_capacity(expected_lens.len());
    let mut byte_off = 0usize;
    for &len in expected_lens {
        let byte_len = len * 4;
        let vals: Vec<f32> = raw[byte_off..byte_off + byte_len]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        out.push(vals);
        byte_off += byte_len;
    }
    Ok(out)
}

/// Read a device [`Tensor`] back to host raw BF16 little-endian bytes (converting from FP32/FP16
/// only when needed), suitable for compact Ulysses rank-0 conditioning broadcast.
pub async fn readback_tensor_bf16_bytes<'r>(
    req: &mut Request<'r>,
    tensor: &Tensor<'r>,
) -> AuthorResult<Vec<u8>> {
    let host = req.readback(tensor).await?;
    if host.dtype() == DType::Bf16 {
        Ok(host.bytes().to_vec())
    } else {
        let f32s = host.to_f32()?;
        Ok(HostTensor::from_f32_as(&f32s, host.shape().to_vec(), DType::Bf16)?
            .bytes()
            .to_vec())
    }
}

// ============================================================================
// Generic Safetensors 5D Video Latent Loader (Backed by `SafetensorsArchive`)
// ============================================================================

/// Parse a 5D `[1, expected_channels, T, H, W]` video latent tensor (plus optional
/// `__metadata__.text` prompt string) from raw `.safetensors` bytes using Strassen's hardened
/// [`SafetensorsArchive`] parser.
pub fn load_safetensors_5d_latents_f32(
    bytes: &[u8],
    tensor_key: &str,
    expected_channels: usize,
) -> Result<([usize; 5], Vec<f32>, Option<String>)> {
    let archive = SafetensorsArchive::from_bytes(bytes)
        .map_err(|e| ModelError::InvalidInput(format!("invalid latents safetensors: {e}")))?;
    let text_meta = archive
        .metadata_str("text")
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    let (raw_shape, vals) = archive.read_f32(tensor_key).map_err(|e| {
        ModelError::InvalidInput(format!("failed to read `{tensor_key}` from safetensors: {e}"))
    })?;
    let shape: [usize; 5] = raw_shape.try_into().map_err(|_| {
        ModelError::InvalidInput(format!(
            "expected 5D [1, {expected_channels}, T, H, W] `{tensor_key}` tensor, got rank {}",
            raw_shape.len()
        ))
    })?;
    if shape[0] != 1
        || shape[1] != expected_channels
        || shape[2] == 0
        || shape[3] == 0
        || shape[4] == 0
    {
        return Err(ModelError::InvalidInput(format!(
            "unexpected `{tensor_key}` shape {shape:?} (expected [1, {expected_channels}, T>0, H>0, W>0])"
        )));
    }
    Ok((shape, vals, text_meta))
}

// ============================================================================
// Generic Streaming Video Decode, MP4 Mux Verification & Media Resampling
// ============================================================================

/// Resolve a request-scoped working directory for temporary MP4 muxing/splicing, creating a
/// RAII [`tempfile::TempDir`] fallback when the host provides no persistent `work_dir`.
pub fn resolve_work_dir_on_request(
    req: &Request<'_>,
) -> AuthorResult<(PathBuf, Option<tempfile::TempDir>)> {
    if let Some(dir) = req.work_dir() {
        fs::create_dir_all(&dir).map_err(|e| AuthorError::InvalidOp {
            op: "resolve_work_dir".into(),
            detail: e.to_string(),
        })?;
        Ok((dir, None))
    } else {
        let tmp = tempfile::tempdir().map_err(|e| AuthorError::InvalidOp {
            op: "resolve_work_dir".into(),
            detail: e.to_string(),
        })?;
        let path = tmp.path().to_path_buf();
        Ok((path, Some(tmp)))
    }
}

/// Verify an [`Mp4WriteSummary`] wrote the exact expected frame count and audio track presence.
pub fn verify_mp4_mux_summary(
    summary: &Mp4WriteSummary,
    expected_frames: usize,
    expect_audio: bool,
    op: &str,
) -> AuthorResult<()> {
    if expected_frames == 0
        || summary.frames_written != expected_frames
        || summary.has_audio != expect_audio
        || (expect_audio && summary.audio_samples_written == 0)
    {
        return Err(AuthorError::InvalidOp {
            op: op.to_owned(),
            detail: format!(
                "incomplete MP4 mux: wrote {}/{} frames and {} audio samples (audio expected: {expect_audio})",
                summary.frames_written, expected_frames, summary.audio_samples_written
            ),
        });
    }
    Ok(())
}

/// Aggressively relieve VRAM and restart an [`Mp4StreamWriter`] from frame 0 after a typed VRAM
/// OOM during streaming video decode, returning the refreshed `free_vram_bytes()` for retry.
pub fn recover_streaming_mp4_writer_on_oom(
    req: &mut Request<'_>,
    min_free_bytes: u64,
    mp4_cfg: &Mp4StreamWriterConfig,
    mp4_writer_slot: &mut Option<Mp4StreamWriter>,
) -> AuthorResult<u64> {
    req.relieve_vram_for_decode(min_free_bytes, true);
    let retry_free = req.free_vram_bytes();
    drop(mp4_writer_slot.take());
    *mp4_writer_slot = Some(Mp4StreamWriter::start(mp4_cfg.clone()).map_err(|e| {
        AuthorError::InvalidOp {
            op: "Mp4StreamWriter::start".into(),
            detail: format!("retry failed: {e}"),
        }
    })?);
    Ok(retry_free)
}

/// Synchronous single-retry driver for streaming tiled video decode into [`Mp4StreamWriter`]:
/// - Never retries on cancellation (`AuthorError::Cancelled` or `is_cancelled(env)`).
/// - On typed VRAM OOM (`err.is_oom()`), runs `on_oom_drain_and_relieve`, resets caller state
///   via `on_reset`, aborts & restarts `Mp4StreamWriter` from frame 0, and retries at most once.
#[allow(clippy::too_many_arguments)]
pub fn retry_streaming_mp4_on_typed_oom<E, S, T>(
    env: &mut E,
    is_cancelled: impl Fn(&E) -> bool,
    mp4_cfg: &Mp4StreamWriterConfig,
    mp4_writer_slot: &mut Option<Mp4StreamWriter>,
    state: &mut S,
    mut on_reset: impl FnMut(&mut S),
    mut on_oom_drain_and_relieve: impl FnMut(&mut E, &AuthorError),
    mut attempt: impl FnMut(&mut E, bool, &mut Option<Mp4StreamWriter>, &mut S) -> AuthorResult<T>,
) -> AuthorResult<T> {
    match attempt(env, false, mp4_writer_slot, state) {
        Ok(v) => Ok(v),
        Err(AuthorError::Cancelled) => Err(AuthorError::Cancelled),
        Err(ref err) if err.is_oom() && !is_cancelled(env) => {
            on_oom_drain_and_relieve(env, err);
            on_reset(state);
            drop(mp4_writer_slot.take());
            *mp4_writer_slot = Some(Mp4StreamWriter::start(mp4_cfg.clone()).map_err(|e| {
                AuthorError::InvalidOp {
                    op: "Mp4StreamWriter::start".into(),
                    detail: format!("retry failed: {e}"),
                }
            })?);
            attempt(env, true, mp4_writer_slot, state)
        }
        Err(other) => Err(other),
    }
}

/// The source frame shown at each of `count` ticks of a `target_fps` clock that starts at `from_s`.
pub fn frames_shown(times: &[f64], src_fps: f64, target_fps: f64, from_s: f64, count: usize) -> Vec<usize> {
    let half_frame = if src_fps.is_finite() && src_fps > 0.0 { 0.5 / src_fps } else { 0.0 };
    (0..count)
        .map(|tick| {
            // The nearest one, the later of two as near, however the container's clock rounds them.
            let until = from_s + tick as f64 / target_fps + half_frame + 2e-5;
            times.partition_point(|&time| time <= until).saturating_sub(1)
        })
        .collect()
}

/// Extract a zero-padded stereo PCM window `[start_sample .. start_sample + window_len)`.
pub fn extract_stereo_audio_window(
    left: &[f32],
    right: &[f32],
    start_sample: isize,
    window_len: usize,
) -> (Vec<f32>, Vec<f32>) {
    let src_len = left.len().min(right.len()) as isize;
    let mut out_l = vec![0.0_f32; window_len];
    let mut out_r = vec![0.0_f32; window_len];
    let copy_lo = start_sample.max(0);
    let copy_hi = (start_sample + window_len as isize).min(src_len);
    if copy_hi > copy_lo {
        let dst_off = (copy_lo - start_sample) as usize;
        let count = (copy_hi - copy_lo) as usize;
        let src_lo = copy_lo as usize;
        out_l[dst_off..dst_off + count].copy_from_slice(&left[src_lo..src_lo + count]);
        out_r[dst_off..dst_off + count].copy_from_slice(&right[src_lo..src_lo + count]);
    }
    (out_l, out_r)
}

/// Trim stereo PCM buffers to the duration of `num_frames` at `fps` and `sample_rate`.
pub fn trim_stereo_audio_to_frames(
    audio: Option<(Vec<f32>, Vec<f32>)>,
    num_frames: usize,
    fps: f64,
    sample_rate: u32,
) -> Option<(Vec<f32>, Vec<f32>)> {
    let (mut left, mut right) = audio?;
    let max_samples = (((num_frames as f64) / fps) * f64::from(sample_rate)).round() as usize;
    let keep = left.len().min(right.len()).min(max_samples);
    if keep == 0 {
        return None;
    }
    left.truncate(keep);
    right.truncate(keep);
    Some((left, right))
}

/// Center-crop `num_frames` packed RGB8 frames from `(src_w, src_h)` to `(dst_w, dst_h)`.
pub fn center_crop_rgb8_frames(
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

/// Decode a staged audio or media file into stereo `f32` PCM at `sample_rate`, taking the zero-spawn
/// WAV fast-path before falling back to [`Mp4Reader::read_audio_stereo_f32`].
pub fn decode_audio_file_stereo_f32(
    path: &Path,
    sample_rate: u32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let raw = fs::read(path).map_err(|e| {
        ModelError::InvalidInput(format!("failed to read audio file {}: {e}", path.display()))
    })?;
    if let Some(wav) = try_decode_wav_stereo_f32(&raw) {
        return Ok(wav);
    }
    let aud = Mp4Reader::read_audio_stereo_f32(path, sample_rate, None, None).map_err(|e| {
        ModelError::InvalidInput(format!("audio decode {} failed: {e}", path.display()))
    })?;
    Ok((aud.left, aud.right))
}

/// Decoded, temporally resampled, and spatially cover-fitted RGB8 video clip with optional stereo audio.
#[derive(Debug, Clone)]
pub struct DecodedResampledVideo {
    pub width: u32,
    pub height: u32,
    pub num_frames: usize,
    pub fps: f64,
    pub rgb_frames: Vec<u8>,
    pub audio_stereo: Option<(Vec<f32>, Vec<f32>)>,
}

/// Decode up to `max_frames` of a video file as a `target_fps` clock from `from_s` shows them, each fitted to the
/// size `resolve_dst_size(src_w, src_h)` gives, with their sound at `audio_sample_rate`.
pub fn decode_video_file_resampled_rgb8(
    path: &Path,
    target_fps: u32,
    from_s: f64,
    max_frames: usize,
    audio_sample_rate: Option<u32>,
    fit: FrameFit,
    resolve_dst_size: impl FnOnce(u32, u32) -> Result<(u32, u32)>,
) -> Result<DecodedResampledVideo> {
    let unreadable = |e| ModelError::InvalidInput(format!("couldn't read the video {}: {e}", path.display()));
    let probe = Mp4Reader::probe(path).map_err(unreadable)?;
    let times = Mp4Reader::video_frame_times(path).map_err(unreadable)?;
    let fps = f64::from(target_fps);
    let total = resample_frame_count_at_fps(times.len(), probe.fps(), target_fps).unwrap_or(0);
    let left = total.saturating_sub((from_s * fps).round() as usize);
    let mut shown = frames_shown(&times, probe.fps(), fps, from_s, max_frames.min(left));
    let first = shown.first().copied().unwrap_or(0);
    let count = shown.last().map_or(0, |last| last + 1 - first);
    let decoded = Mp4Reader::read_video_frames_rgb8(path, first, Some(count)).map_err(unreadable)?;
    let last = decoded.frame_count.checked_sub(1).ok_or_else(|| {
        ModelError::InvalidInput(format!("the video {} has no frames", path.display()))
    })?;
    shown.iter_mut().for_each(|frame| *frame = (*frame - first).min(last));
    let (width, height) = resolve_dst_size(decoded.width, decoded.height)?;
    let rgb_frames = fit_resampled_rgb8_frames(
        &decoded.data,
        decoded.frame_count,
        &shown,
        (decoded.width, decoded.height),
        (width, height),
        fit,
    )
    .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let audio_stereo = match audio_sample_rate.filter(|_| probe.has_audio) {
        Some(rate) => {
            let from = Some(from_s + probe.picture_from_s).filter(|from| *from > 0.0);
            let seconds = shown.len() as f64 / fps + 0.1;
            let sound = Mp4Reader::read_audio_stereo_f32(path, rate, from, Some(seconds)).map_err(unreadable)?;
            trim_stereo_audio_to_frames(Some((sound.left, sound.right)), shown.len(), fps, rate)
        }
        None => None,
    };
    Ok(DecodedResampledVideo {
        width,
        height,
        num_frames: shown.len(),
        fps,
        rgb_frames,
        audio_stereo,
    })
}

// ============================================================================
// Generic Batched Host-Tile Stitching
// ============================================================================

/// Stitch a batched `[num_rows * num_cols, ...]` [`HostTensor`] tile grid into `[1, ...]` `f32`,
/// taking the zero-copy Rayon 16-bit fast path for `BF16`/`FP16` and falling back to `f32`.
pub fn stitch_host_tiles(
    out_h: &HostTensor,
    num_rows: usize,
    num_cols: usize,
    y_overlaps: &[usize],
    x_overlaps: &[usize],
) -> AuthorResult<(Vec<f32>, Vec<usize>)> {
    if matches!(out_h.dtype(), DType::Bf16 | DType::Fp16) {
        return stitch_batched_tiles_16bit_to_ncthw_f32(
            out_h.bytes(),
            out_h.dtype() == DType::Fp16,
            out_h.shape(),
            num_rows,
            num_cols,
            y_overlaps,
            x_overlaps,
        )
        .map_err(|e| video_invalid_op("stitch_host_tiles", e));
    }
    let out_f32 = out_h.to_f32()?;
    let out_sh = out_h.shape().to_vec();
    let mut rows = Vec::with_capacity(num_rows);
    for r in 0..num_rows {
        let mut row = Vec::with_capacity(num_cols);
        for c in 0..num_cols {
            row.push(
                slice_axis_f32(&out_f32, &out_sh, 0, r * num_cols + c, 1)
                    .map_err(|e| video_invalid_op("stitch_host_tiles", e))?,
            );
        }
        rows.push(row);
    }
    stitch_tiles_f32(&rows, y_overlaps, x_overlaps)
        .map_err(|e| video_invalid_op("stitch_host_tiles", e))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    use strassen::author::CheckpointWeightStore;
    use strassen::{StepYieldGate, YieldWaitOutcome};

    use super::*;
    use crate::{HostAuthorSession, LocalRunHarness};

    #[test]
    fn sample_streams_dual_schedules_regime_cache_frozen_stream_and_yield_window() {
        // Dual streams with distinct rectified-flow shift schedules:
        // Stream 0: 4 steps with shift=12; Stream 1: 4 steps with shift=3.
        let make_shift = |shift: f32, steps: usize| -> (Vec<f32>, Vec<f32>) {
            let sigs: Vec<f32> = (0..=steps)
                .map(|i| {
                    let b = if i == steps {
                        0.0
                    } else {
                        1.0 - (i as f32) / (steps as f32)
                    };
                    (shift * b) / (1.0 + (shift - 1.0) * b)
                })
                .collect();
            let ts: Vec<f32> = sigs[..steps].iter().map(|&s| 1.0 - s).collect();
            (sigs, ts)
        };
        let (v_sigs, v_ts) = make_shift(12.0, 4);
        let (a_sigs, a_ts) = make_shift(3.0, 4);
        let v_sched = StreamUpdateSchedule::from_dataward_euler(&v_sigs, &v_ts).unwrap();
        let a_sched = StreamUpdateSchedule::from_dataward_euler(&a_sigs, &a_ts).unwrap();
        let table_rows: Vec<HostTensor> = (0..4)
            .map(|s| HostTensor::from_f32(&[(s + 1) as f32; 4], [2, 2]).unwrap())
            .collect();

        let sampler = MultiStreamSampler::new(vec![v_sched.clone(), a_sched.clone()])
            .unwrap()
            .with_tensor_table("row", table_rows)
            .unwrap()
            .with_step_regimes(vec![0, 0, 1, 1])
            .unwrap()
            .with_step_window(4, 8)
            .unwrap()
            .with_progress_stage(Some("denoising"));

        let gate = StepYieldGate::new_arc();
        let handle = gate.request_yield();
        let waiter = thread::spawn(move || {
            let outcome = handle.wait_until_yielded();
            handle.release_yield();
            outcome
        });

        let mut harness = LocalRunHarness::new().with_yield_gate(Arc::clone(&gate));
        let mut host = HostAuthorSession::open_cpu(
            Arc::clone(&harness.engine),
            Arc::new(CheckpointWeightStore::new()),
        )
        .unwrap();
        let record_count = Arc::new(AtomicUsize::new(0));
        let record_count_cb = Arc::clone(&record_count);
        let sampler_run = sampler.clone();

        let (out_v, out_a) = {
            let mut ctx = harness.ctx().unwrap();
            host.run_request(&mut ctx, 8, move |req| {
                Box::pin(async move {
                    let v0 = req
                        .import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2])?)
                        .await?;
                    let a0 = req
                        .import(HostTensor::from_f32(&[-1.0, 0.5], [1, 2])?)
                        .await?;
                    let finals = req
                        .sample_streams(vec![v0, a0], &sampler_run, &(), |ops, xs, st, ()| {
                            record_count_cb.fetch_add(1, Ordering::Relaxed);
                            let mult = if st.regime() == 0 { 1.0_f32 } else { 2.0_f32 };
                            let v_pred = ops.scale(st.tensor("row")?, mult)?;
                            let a_pred = if st.stream_active(1) {
                                Some(ops.scale(xs[1], mult)?)
                            } else {
                                None
                            };
                            Ok(vec![Some(v_pred), a_pred])
                        })
                        .await?;
                    Ok((
                        req.readback(&finals[0]).await?.to_f32()?,
                        req.readback(&finals[1]).await?.to_f32()?,
                    ))
                })
            })
            .unwrap()
        };

        // Regime caching must record ONCE per regime (2 total across 4 steps!).
        assert_eq!(record_count.load(Ordering::Relaxed), 2);
        // Progress reported on global window 5..=8 of 8!
        assert_eq!(
            harness
                .sink
                .progress_events
                .iter()
                .map(|(s, t, _)| (*s, *t))
                .collect::<Vec<_>>(),
            vec![(5, 8), (6, 8), (7, 8), (8, 8)]
        );
        // Yield gate triggered at global step index 4!
        assert_eq!(
            waiter.join().unwrap(),
            YieldWaitOutcome::Yielded {
                step_idx: 4,
                freed_vram_bytes: 0,
            }
        );

        // Bit-exact verification of independent video & audio Euler schedules!
        let mut exp_v = [1.0_f32, 2.0, 3.0, 4.0];
        let mut exp_a = [-1.0_f32, 0.5];
        for s in 0..4 {
            let mult = if s < 2 { 1.0_f32 } else { 2.0_f32 };
            let dt_v = v_sched.dt_at(s).unwrap();
            let dt_a = a_sched.dt_at(s).unwrap();
            let pred_v = ((s + 1) as f32) * mult;
            for x in &mut exp_v {
                *x += dt_v * pred_v;
            }
            for x in &mut exp_a {
                *x += dt_a * (*x * mult);
            }
        }
        assert_eq!(
            out_v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            exp_v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            out_a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            exp_a.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );

        // Frozen stream (dt == 0.0) + suppressed progress (`None`) skips stream 1 bit-identically.
        let frozen_sampler = MultiStreamSampler::new(vec![
            v_sched.clone(),
            StreamUpdateSchedule::frozen(4).unwrap(),
        ])
        .unwrap()
        .with_progress_stage(None);
        let mut harness2 = LocalRunHarness::new();
        let (fv, fa) = {
            let mut ctx = harness2.ctx().unwrap();
            host.run_request(&mut ctx, 4, move |req| {
                Box::pin(async move {
                    let v0 = req.import(HostTensor::from_f32(&[2.0, -3.0], [1, 2])?).await?;
                    let a0 = req.import(HostTensor::from_f32(&[7.5, -9.25], [1, 2])?).await?;
                    let finals = req
                        .sample_streams(vec![v0, a0], &frozen_sampler, &(), |ops, xs, st, ()| {
                            assert!(!st.stream_active(1));
                            Ok(vec![Some(ops.scale(xs[0], 0.5)?), None])
                        })
                        .await?;
                    Ok((
                        req.readback(&finals[0]).await?.to_f32()?,
                        req.readback(&finals[1]).await?.to_f32()?,
                    ))
                })
            })
            .unwrap()
        };
        assert!(harness2.sink.progress_events.is_empty());
        assert_eq!(fa, vec![7.5, -9.25]);
        let mut exp_fv = [2.0_f32, -3.0];
        for s in 0..4 {
            let dt = v_sched.dt_at(s).unwrap();
            for x in &mut exp_fv {
                *x += dt * (*x * 0.5);
            }
        }
        assert_eq!(fv, exp_fv);
    }

    #[test]
    fn frames_shown_follow_the_clips_own_times() {
        let steady = |fps: f64, frames: usize| -> Vec<f64> { (0..frames).map(|i| i as f64 / fps).collect() };
        // A steady clip gives the frames its rate says, the later of two as near.
        for fps in [24.0, 25.0, 30.0, 50.0, 60.0, 30_000.0 / 1_001.0] {
            let want: Vec<usize> = (0..200).map(|t| (t as f64 * fps / 24.0).round() as usize).collect();
            assert_eq!(frames_shown(&steady(fps, 600), fps, 24.0, 0.0, 200), want, "{fps}");
        }
        // 23.976 isn't 24: after a minute it is one and a half frames behind.
        let film = 24_000.0 / 1_001.0;
        assert_eq!(frames_shown(&steady(film, 2_000), film, 24.0, 60.0, 1), [1_439]);
        // Half the rate for its middle second.
        let mut slowed = steady(30.0, 30);
        slowed.extend((0..15).map(|i| 1.0 + f64::from(i) / 15.0));
        slowed.extend((0..30).map(|i| 2.0 + f64::from(i) / 30.0));
        assert_eq!(frames_shown(&slowed, 25.0, 2.0, 0.5, 4), [15, 30, 37, 45]);
    }

    #[test]
    fn a_picture_that_starts_late_comes_with_the_sound_of_its_moment() {
        let dir = tempfile::tempdir().unwrap();
        let clip = dir.path().join("late.mp4");
        // Silent until its picture starts, 0.4 s in.
        let sound = "aevalsrc=0.5*sin(2764.6*t)*gte(t\\,0.4):s=48000:d=2";
        let made = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", sound, "-itsoffset", "0.4", "-f", "lavfi", "-i", "testsrc2=s=64x64:r=30:d=1.6"])
            .args(["-map", "1:v", "-map", "0:a", "-fps_mode", "passthrough", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"])
            .arg(&clip)
            .status();
        assert!(made.unwrap().success());
        let decoded = decode_video_file_resampled_rgb8(&clip, 24, 0.0, 24, Some(48_000), FrameFit::Stretch, |w, h| Ok((w, h))).unwrap();
        let heard = &decoded.audio_stereo.unwrap().0[..4_800];
        let level = (heard.iter().map(|v| v * v).sum::<f32>() / 4_800.0).sqrt();
        assert!((level - 0.354).abs() < 0.03, "{level}");
    }

    #[test]
    fn ulysses_row_shard_plan_ragged_degrees_and_5d_safetensors_roundtrip() {
        let global_seq = 137usize;
        let indices: Vec<usize> = (19..112).collect();
        let cols = 4usize;
        let orig: Vec<f32> = (0..indices.len() * cols)
            .map(|i| (i as f32) * 0.25 - 3.0)
            .collect();

        for ws in [1usize, 2, 4, 7, 8] {
            let mut gathered = Vec::new();
            let mut all_runs = Vec::new();
            for rank in 0..ws {
                let rc = UlyssesRankConfig::new(rank, ws).unwrap();
                let plan = UlyssesRowShardPlan::build(global_seq, rc, &indices);
                let local = if plan.local_row_count > 0 {
                    plan.gather_local_rows_f32(&orig, cols)
                } else {
                    Vec::new()
                };
                assert_eq!(local.len(), plan.rank_row_counts[rank] * cols);
                gathered.extend(local.iter().flat_map(|f| f.to_le_bytes()));
                if rank == 0 {
                    all_runs = plan.all_rank_runs.clone();
                }
            }
            let re = scatter_rank_shards_f32(&gathered, &all_runs, indices.len(), cols);
            assert_eq!(re, orig, "ws={ws} ragged scatter mismatch");
        }

        // Valid 5D safetensors latent roundtrip via `SafetensorsArchive`.
        let vals = vec![1.5_f32, -2.0, 0.25, 3.75];
        let raw_data: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let hdr = serde_json::json!({
            "__metadata__": { "text": "  cinematic twilight  " },
            "latents": {
                "dtype": "F32",
                "shape": [1, 2, 2, 1, 1],
                "data_offsets": [0, raw_data.len()]
            }
        })
        .to_string();
        let mut blob = Vec::new();
        blob.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        blob.extend_from_slice(hdr.as_bytes());
        blob.extend_from_slice(&raw_data);

        let (shape, got, text) = load_safetensors_5d_latents_f32(&blob, "latents", 2).unwrap();
        assert_eq!(shape, [1, 2, 2, 1, 1]);
        assert_eq!(got, vals);
        assert_eq!(text.as_deref(), Some("cinematic twilight"));
        assert!(load_safetensors_5d_latents_f32(&blob, "latents", 3).is_err());

        // Resampling, audio windowing, and RGB8 center-crop checks.
        let (wl, wr) = extract_stereo_audio_window(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], -1, 5);
        assert_eq!(wl, vec![0.0, 1.0, 2.0, 3.0, 0.0]);
        assert_eq!(wr, vec![0.0, 4.0, 5.0, 6.0, 0.0]);
        let frame: Vec<u8> = (0u8..48).collect(); // 4x4 RGB
        let cropped = center_crop_rgb8_frames(&frame, 1, 4, 4, 2, 2);
        assert_eq!(cropped.len(), 2 * 2 * 3);
    }
}
