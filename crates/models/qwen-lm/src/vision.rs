//! Vision patch-embed & spatial merger tower interface for Qwen2.5-VL / Qwen3-VL / Qwen3.5-VL
//! and Gemma-4V (`cr-401`, `cr-418`).

#![forbid(unsafe_code)]

pub mod gemma4v;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::Path;

use cozytensors::format::{Component as CozyComponent, Dtype as CozyDtype};
use cozytensors::Checkpoint as CozyCheckpoint;
use serde_json::Value as Json;
use strassen::adapter::f16_bits_to_f32;
use strassen::ctx::StepCtx;
use strassen::diffusion::bf16_bits_to_f32;
use strassen::nn::{
    AttnSpec, Attention, LayerNorm, Linear, RopeLayout, RopeTable, UlyssesMode, add_in_place,
    cat, contiguous, gelu, gelu_tanh,
};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{WeightLoader, WeightTensor};
use strassen::{Error, Result};

use crate::config::VisionTowerConfig;
use crate::tokenizer::{GgufFileHeader, GgufValue, parse_gguf_header};

/// Default Qwen3-VL / MiniMax-H3 video conditioning sample rate (2 frames per second).
pub const DEFAULT_VIDEO_SAMPLE_FPS: f64 = 2.0;

/// Default Qwen3-VL temporal patch merge size (2 consecutive frames per vision block).
pub const DEFAULT_TEMPORAL_PATCH_SIZE: usize = 2;

/// Validated tightly-packed RGB24 image or video frame (`width * height * 3` bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionRgbImage {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

impl VisionRgbImage {
    /// Construct and validate an RGB24 image buffer (`width > 0`, `height > 0`, `rgb.len() == w * h * 3`).
    pub fn new(width: u32, height: u32, rgb: Vec<u8>) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::Config(format!(
                "VisionRgbImage dimensions must be positive, got {width}x{height}"
            )));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| {
                Error::Config(format!("VisionRgbImage dimensions overflow: {width}x{height}"))
            })?;
        if rgb.len() != expected {
            return Err(Error::Config(format!(
                "VisionRgbImage byte length {} != {width}x{height}x3 ({expected})",
                rgb.len()
            )));
        }
        Ok(Self { width, height, rgb })
    }
}

/// Preprocessed vision-tower patch batch paired with post-merge grids for M-RoPE construction.
#[derive(Debug, Clone)]
pub struct PreprocessedVisionBatch {
    pub patch_batch: VisionPatchBatch,
    /// Post-merge `(grid_t, grid_h / merge, grid_w / merge)` grids per media item.
    pub merged_grids: Vec<(usize, usize, usize)>,
    /// Total number of pre-merge patch tokens (`sum(t * h * w)`).
    pub total_patches: usize,
}

/// Preprocess still RGB images into Qwen2.5-VL / Qwen3-VL patch vectors (`Qwen2VLImageProcessor`).
///
/// Exact parity with `hidream-o1/src/vision.rs:47-99`:
/// - Each image's `(width, height)` must be non-zero multiples of `patch_size * spatial_merge_size`.
/// - Single still images are temporally duplicated across `temporal_patch_size` (`2`) frames at
///   temporal grid `grid_t = 1`.
/// - Pixels are normalized to `[-1, 1]` via `(byte / 255.0 - 0.5) / 0.5` and emitted in exact
///   spatial merge order `(grid_t=1, hm, wm, mh, mw, C, T_p, ph, pw)`.
pub fn preprocess_still_images(
    images: &[VisionRgbImage],
    cfg: &VisionTowerConfig,
) -> Result<PreprocessedVisionBatch> {
    let p = cfg.patch_size;
    let t_p = cfg.temporal_patch_size;
    let m = cfg.spatial_merge_size;
    if p == 0 || t_p == 0 || m == 0 || cfg.in_channels != 3 {
        return Err(Error::Config(format!(
            "preprocess_still_images invalid vision config: patch={p}, t_patch={t_p}, merge={m}, channels={}",
            cfg.in_channels
        )));
    }
    let step = p * m;
    let patch_dim = cfg.patch_in_features();

    let mut patch_values = Vec::new();
    let mut grid_thw = Vec::with_capacity(images.len());
    let mut merged_grids = Vec::with_capacity(images.len());
    let mut total_patches = 0usize;

    for (idx, img) in images.iter().enumerate() {
        let width = img.width as usize;
        let height = img.height as usize;
        if width == 0
            || height == 0
            || !width.is_multiple_of(step)
            || !height.is_multiple_of(step)
        {
            return Err(Error::Config(format!(
                "still image #{idx} ({width}x{height}) must be non-zero multiples of {step}"
            )));
        }
        if img.rgb.len() != width * height * 3 {
            return Err(Error::Config(format!(
                "still image #{idx} RGB length {} != {} ({width}x{height}x3)",
                img.rgb.len(),
                width * height * 3
            )));
        }
        let grid_t = 1usize;
        let grid_h = height / p;
        let grid_w = width / p;
        let hm = grid_h / m;
        let wm = grid_w / m;
        let n_img = grid_t * grid_h * grid_w;
        patch_values.reserve(n_img * patch_dim);

        // Emit in exact HF Qwen3-VL merge order:
        // (grid_t = 1, hm, wm, mh, mw, C, T_p, ph, pw).
        for bh in 0..hm {
            for bw in 0..wm {
                for mh in 0..m {
                    for mw in 0..m {
                        let py0 = (bh * m + mh) * p;
                        let px0 = (bw * m + mw) * p;
                        for c in 0..cfg.in_channels {
                            for _ti in 0..t_p {
                                for dy in 0..p {
                                    let y = py0 + dy;
                                    for dx in 0..p {
                                        let x = px0 + dx;
                                        let byte = img.rgb[(y * width + x) * 3 + c];
                                        patch_values.push((f32::from(byte) / 255.0 - 0.5) / 0.5);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        grid_thw.push((grid_t, grid_h, grid_w));
        merged_grids.push((grid_t, hm, wm));
        total_patches += n_img;
    }

    Ok(PreprocessedVisionBatch {
        patch_batch: VisionPatchBatch {
            patch_values,
            grid_thw,
        },
        merged_grids,
        total_patches,
    })
}

/// Schedule of sampled frame indices and per-pair block timestamps produced by
/// [`sample_video_condition_frames`].
#[derive(Debug, Clone, PartialEq)]
pub struct SampledVideoSchedule {
    /// Source frame indices selected at `sample_fps` (deduplicated, in ascending order).
    pub frame_indices: Vec<usize>,
    /// Padded frame indices of length divisible by `temporal_patch` (last frame repeated if odd).
    pub padded_frame_indices: Vec<usize>,
    /// Midpoint timestamp (seconds) for each merged temporal block.
    pub block_timestamps: Vec<f64>,
}

/// Format a video-pair midpoint timestamp using exact IEEE-754 round-half-to-even (`<{ts:.1f} seconds>`),
/// matching `crates/llm/src/vision.rs:186-196` and Diffusers MiniMax-H3 (`encoders.py:603`).
///
/// At 2 fps (`dt = 0.5 s`), frame pairs `(0, 1)`, `(2, 3)`, `(4, 5)` have midpoints `0.25`, `1.25`,
/// `2.25`, which round half-to-even to `<0.2 seconds>`, `<1.2 seconds>`, `<2.2 seconds>` (never
/// `<0.3 seconds>`).
pub fn format_qwen3vl_timestamp(ts: f64) -> String {
    let normalized = if ts == 0.0 { 0.0 } else { ts };
    format!("<{normalized:.1} seconds>")
}

/// Sample conditioning frames from a reference video and compute per-pair timestamps.
///
/// Exact parity with `crates/llm/src/vision.rs:208-283` and Diffusers 0.40.0
/// `MiniMaxH3Ref2VATextEncoderStep._sample_video_condition_frames`:
/// - Walks `cursor = 0.0` by `stride = source_fps / sample_fps`, selecting `round_ties_even(cursor)`
///   while `< total_frames` and deduplicating consecutive equal indices.
/// - Requires at least `temporal_patch` sampled frames.
/// - Assigns sampled timestamps `[0 / sample_fps, 1 / sample_fps, ...]`, repeats the last frame
///   and timestamp to reach a multiple of `temporal_patch`, and labels each group with the mean of
///   its first and last timestamp.
pub fn sample_video_condition_frames(
    total_frames: usize,
    source_fps: f64,
    sample_fps: f64,
    temporal_patch: usize,
) -> Result<SampledVideoSchedule> {
    if total_frames == 0 {
        return Err(Error::Config(
            "reference video must contain at least 1 frame".into(),
        ));
    }
    if !source_fps.is_finite() || source_fps <= 0.0 {
        return Err(Error::Config(format!(
            "source_fps must be finite and > 0, got {source_fps}"
        )));
    }
    if !sample_fps.is_finite() || sample_fps <= 0.0 {
        return Err(Error::Config(format!(
            "sample_fps must be finite and > 0, got {sample_fps}"
        )));
    }
    if temporal_patch == 0 {
        return Err(Error::Config("temporal_patch must be >= 1".into()));
    }

    let stride = source_fps / sample_fps;
    let mut indices: Vec<usize> = Vec::new();
    let mut cursor = 0.0_f64;
    loop {
        let idx_f = cursor.round_ties_even();
        if idx_f < 0.0 || !idx_f.is_finite() {
            break;
        }
        let idx = idx_f as usize;
        if idx >= total_frames {
            break;
        }
        if indices.last().is_none_or(|&prev| idx > prev) {
            indices.push(idx);
        }
        cursor += stride;
    }

    if indices.len() < temporal_patch {
        let minimum = (((temporal_patch - 1) as f64) * stride).round_ties_even() as usize + 1;
        return Err(Error::Config(format!(
            "reference video read at {sample_fps} fps with temporal_patch={temporal_patch} requires at least {minimum} frames at {source_fps} fps, got {total_frames}"
        )));
    }

    let mut timestamps: Vec<f64> = (0..indices.len())
        .map(|i| (i as f64) / sample_fps)
        .collect();
    let mut padded_indices = indices.clone();
    let rem = timestamps.len() % temporal_patch;
    if rem != 0 {
        let pad = temporal_patch - rem;
        let last_ts = *timestamps.last().expect("non-empty timestamps");
        let last_idx = *padded_indices.last().expect("non-empty indices");
        timestamps.extend(std::iter::repeat_n(last_ts, pad));
        padded_indices.extend(std::iter::repeat_n(last_idx, pad));
    }

    let block_timestamps = timestamps
        .chunks_exact(temporal_patch)
        .map(|grp| (grp[0] + grp[temporal_patch - 1]) / 2.0)
        .collect();

    Ok(SampledVideoSchedule {
        frame_indices: indices,
        padded_frame_indices: padded_indices,
        block_timestamps,
    })
}

/// Compute per-pair block timestamps directly from already-sampled video frames at `sample_fps`
/// (or explicit per-frame timestamps when supplied), matching `crates/llm/src/vision.rs:287-345`.
pub fn video_block_timestamps_from_frames(
    num_sampled_frames: usize,
    sample_fps: f64,
    temporal_patch: usize,
    explicit_timestamps: Option<&[f64]>,
) -> Result<(Vec<usize>, Vec<f64>)> {
    if temporal_patch == 0 {
        return Err(Error::Config("temporal_patch must be >= 1".into()));
    }
    if num_sampled_frames < temporal_patch {
        return Err(Error::Config(format!(
            "video requires at least {temporal_patch} sampled frames, got {num_sampled_frames}"
        )));
    }
    let mut timestamps = if let Some(ts) = explicit_timestamps {
        if ts.len() != num_sampled_frames {
            return Err(Error::Config(format!(
                "explicit timestamp count ({}) must match sampled frame count ({num_sampled_frames})",
                ts.len()
            )));
        }
        for &t in ts {
            if !t.is_finite() || t < 0.0 {
                return Err(Error::Config(format!(
                    "frame timestamp must be finite and >= 0, got {t}"
                )));
            }
        }
        ts.to_vec()
    } else {
        if !sample_fps.is_finite() || sample_fps <= 0.0 {
            return Err(Error::Config(format!(
                "sample_fps must be finite and > 0, got {sample_fps}"
            )));
        }
        (0..num_sampled_frames)
            .map(|i| (i as f64) / sample_fps)
            .collect()
    };

    let mut padded_indices: Vec<usize> = (0..num_sampled_frames).collect();
    let rem = timestamps.len() % temporal_patch;
    if rem != 0 {
        let pad = temporal_patch - rem;
        let last_ts = *timestamps.last().expect("non-empty");
        let last_idx = *padded_indices.last().expect("non-empty");
        timestamps.extend(std::iter::repeat_n(last_ts, pad));
        padded_indices.extend(std::iter::repeat_n(last_idx, pad));
    }

    let block_timestamps = timestamps
        .chunks_exact(temporal_patch)
        .map(|grp| (grp[0] + grp[temporal_patch - 1]) / 2.0)
        .collect();

    Ok((padded_indices, block_timestamps))
}

/// Preprocess sampled+padded video frames into Qwen2.5-VL / Qwen3-VL temporal patch vectors
/// in exact spatial merge order `(grid_t, hm, wm, mh, mw, C, T_p, ph, pw)`.
pub fn preprocess_video_frames(
    frames: &[VisionRgbImage],
    padded_frame_indices: &[usize],
    cfg: &VisionTowerConfig,
) -> Result<PreprocessedVisionBatch> {
    let p = cfg.patch_size;
    let t_p = cfg.temporal_patch_size;
    let m = cfg.spatial_merge_size;
    if p == 0 || t_p == 0 || m == 0 || cfg.in_channels != 3 {
        return Err(Error::Config(format!(
            "preprocess_video_frames invalid vision config: patch={p}, t_patch={t_p}, merge={m}, channels={}",
            cfg.in_channels
        )));
    }
    if padded_frame_indices.is_empty() || !padded_frame_indices.len().is_multiple_of(t_p) {
        return Err(Error::Config(format!(
            "preprocess_video_frames padded_frame_indices len {} must be a positive multiple of temporal_patch_size={t_p}",
            padded_frame_indices.len()
        )));
    }
    let first = frames.get(padded_frame_indices[0]).ok_or_else(|| {
        Error::Config(format!(
            "preprocess_video_frames index {} out of range for {} frames",
            padded_frame_indices[0],
            frames.len()
        ))
    })?;
    let width = first.width as usize;
    let height = first.height as usize;
    let step = p * m;
    if width == 0 || height == 0 || !width.is_multiple_of(step) || !height.is_multiple_of(step) {
        return Err(Error::Config(format!(
            "video frame dimensions ({width}x{height}) must be non-zero multiples of {step}"
        )));
    }
    for &fi in padded_frame_indices {
        let f = frames.get(fi).ok_or_else(|| {
            Error::Config(format!(
                "preprocess_video_frames index {fi} out of range for {} frames",
                frames.len()
            ))
        })?;
        if f.width as usize != width || f.height as usize != height || f.rgb.len() != width * height * 3 {
            return Err(Error::Config(format!(
                "video frame #{fi} ({}x{}, {} bytes) does not match first frame ({width}x{height})",
                f.width,
                f.height,
                f.rgb.len()
            )));
        }
    }

    let grid_t = padded_frame_indices.len() / t_p;
    let grid_h = height / p;
    let grid_w = width / p;
    let hm = grid_h / m;
    let wm = grid_w / m;
    let total_patches = grid_t * grid_h * grid_w;
    let patch_dim = cfg.patch_in_features();
    let mut patch_values = Vec::with_capacity(total_patches * patch_dim);

    for gt in 0..grid_t {
        let group = &padded_frame_indices[gt * t_p..(gt + 1) * t_p];
        for bh in 0..hm {
            for bw in 0..wm {
                for mh in 0..m {
                    for mw in 0..m {
                        let py0 = (bh * m + mh) * p;
                        let px0 = (bw * m + mw) * p;
                        for c in 0..cfg.in_channels {
                            for &fi in group {
                                let img = &frames[fi];
                                for dy in 0..p {
                                    let y = py0 + dy;
                                    for dx in 0..p {
                                        let x = px0 + dx;
                                        let byte = img.rgb[(y * width + x) * 3 + c];
                                        patch_values.push((f32::from(byte) / 255.0 - 0.5) / 0.5);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(PreprocessedVisionBatch {
        patch_batch: VisionPatchBatch {
            patch_values,
            grid_thw: vec![(grid_t, grid_h, grid_w)],
        },
        merged_grids: vec![(grid_t, hm, wm)],
        total_patches,
    })
}

/// Bilinearly interpolate `[side * side, D]` learned vision positional embeddings into exact
/// Qwen3-VL merge-ordered `[N_total, D]` FP32 vectors (`fast_pos_embed_interpolate`, matching
/// `hidream-o1/src/vision.rs:123-214`).
pub fn fast_pos_embed_interpolate(
    pos_embed: &[f32],
    num_grid_per_side: usize,
    hidden_size: usize,
    merge_size: usize,
    grid_thw: &[(usize, usize, usize)],
) -> Result<Vec<f32>> {
    if num_grid_per_side == 0 || hidden_size == 0 || merge_size == 0 {
        return Err(Error::Config(
            "fast_pos_embed_interpolate requires positive grid_per_side, hidden_size, and merge_size".into(),
        ));
    }
    let expected = num_grid_per_side * num_grid_per_side * hidden_size;
    if pos_embed.len() != expected {
        return Err(Error::Config(format!(
            "fast_pos_embed_interpolate: pos_embed len {} != expected {expected}",
            pos_embed.len()
        )));
    }
    let total_patches: usize = grid_thw.iter().map(|&(t, h, w)| t * h * w).sum();
    let mut out = vec![0.0_f32; total_patches * hidden_size];
    let mut dst_tok = 0usize;
    let max_idx = num_grid_per_side.saturating_sub(1);

    let linspace = |n: usize| -> Vec<f64> {
        if n <= 1 {
            vec![0.0; n]
        } else {
            let step = (max_idx as f64) / ((n - 1) as f64);
            (0..n).map(|i| (i as f64) * step).collect()
        }
    };

    for &(t, h, w) in grid_thw {
        if !h.is_multiple_of(merge_size) || !w.is_multiple_of(merge_size) {
            return Err(Error::Config(format!(
                "fast_pos_embed_interpolate: grid ({h}, {w}) not divisible by merge_size {merge_size}"
            )));
        }
        let h_idxs = linspace(h);
        let w_idxs = linspace(w);
        let hm = h / merge_size;
        let wm = w / merge_size;

        let mut grid_emb = vec![0.0_f32; h * w * hidden_size];
        for (r, &h_idx) in h_idxs.iter().enumerate().take(h) {
            let hf = h_idx.floor() as usize;
            let hc = (hf + 1).min(max_idx);
            let dh = (h_idx - (hf as f64)) as f32;
            let one_m_dh = 1.0 - dh;
            for (c, &w_idx) in w_idxs.iter().enumerate().take(w) {
                let wf = w_idx.floor() as usize;
                let wc = (wf + 1).min(max_idx);
                let dw = (w_idx - (wf as f64)) as f32;
                let one_m_dw = 1.0 - dw;

                let w00 = one_m_dh * one_m_dw;
                let w01 = one_m_dh * dw;
                let w10 = dh * one_m_dw;
                let w11 = dh * dw;

                let p00 = (hf * num_grid_per_side + wf) * hidden_size;
                let p01 = (hf * num_grid_per_side + wc) * hidden_size;
                let p10 = (hc * num_grid_per_side + wf) * hidden_size;
                let p11 = (hc * num_grid_per_side + wc) * hidden_size;
                let dst = (r * w + c) * hidden_size;
                for d in 0..hidden_size {
                    grid_emb[dst + d] = w00 * pos_embed[p00 + d]
                        + w01 * pos_embed[p01 + d]
                        + w10 * pos_embed[p10 + d]
                        + w11 * pos_embed[p11 + d];
                }
            }
        }

        for _ti in 0..t {
            for bh in 0..hm {
                for bw in 0..wm {
                    for mh in 0..merge_size {
                        for mw in 0..merge_size {
                            let r = bh * merge_size + mh;
                            let c = bw * merge_size + mw;
                            let src = (r * w + c) * hidden_size;
                            let dst = dst_tok * hidden_size;
                            out[dst..dst + hidden_size]
                                .copy_from_slice(&grid_emb[src..src + hidden_size]);
                            dst_tok += 1;
                        }
                    }
                }
            }
        }
    }

    Ok(out)
}

/// Build 2D vision RoPE `(cos, sin)` FP32 tables of shape `[N_total, head_dim / 2]` for
/// `RopeLayout::SplitHalf` (`Qwen3VLVisionModel.rot_pos_emb`, matching `hidream-o1/src/vision.rs:218-261`).
pub fn build_vision_2d_rope_cos_sin(
    cfg: &VisionTowerConfig,
    grid_thw: &[(usize, usize, usize)],
    rope_theta: f64,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if cfg.num_heads == 0 || !cfg.hidden_size.is_multiple_of(cfg.num_heads) {
        return Err(Error::Config(format!(
            "build_vision_2d_rope_cos_sin invalid head geometry: hidden={}, heads={}",
            cfg.hidden_size, cfg.num_heads
        )));
    }
    let head_dim = cfg.hidden_size / cfg.num_heads;
    if head_dim < 4 || !head_dim.is_multiple_of(4) {
        return Err(Error::Config(format!(
            "build_vision_2d_rope_cos_sin requires head_dim divisible by 4, got {head_dim}"
        )));
    }
    let half = head_dim / 2;
    let axis_freqs = half / 2;
    let inv: Vec<f64> = (0..axis_freqs)
        .map(|i| 1.0 / rope_theta.powf((2 * i) as f64 / (half as f64)))
        .collect();

    let total_patches: usize = grid_thw.iter().map(|&(t, h, w)| t * h * w).sum();
    let mut cos_out = Vec::with_capacity(total_patches * half);
    let mut sin_out = Vec::with_capacity(total_patches * half);
    let m = cfg.spatial_merge_size;

    for &(t, h, w) in grid_thw {
        if m == 0 || !h.is_multiple_of(m) || !w.is_multiple_of(m) {
            return Err(Error::Config(format!(
                "build_vision_2d_rope_cos_sin grid ({t},{h},{w}) not divisible by merge_size={m}"
            )));
        }
        let hm = h / m;
        let wm = w / m;
        for _ti in 0..t {
            for bh in 0..hm {
                for bw in 0..wm {
                    for mh in 0..m {
                        for mw in 0..m {
                            let row = (bh * m + mh) as f64;
                            let col = (bw * m + mw) as f64;
                            for &f in &inv {
                                let a = row * f;
                                cos_out.push(a.cos() as f32);
                                sin_out.push(a.sin() as f32);
                            }
                            for &f in &inv {
                                let a = col * f;
                                cos_out.push(a.cos() as f32);
                                sin_out.push(a.sin() as f32);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((cos_out, sin_out))
}

/// Build exact 3D M-RoPE / IMROPE `[pos_t, pos_h, pos_w]` coordinates for mixed text + image +
/// video sequences containing `<|image_pad|>` and/or `<|video_pad|>` spans aligned to post-merge
/// `(grid_t, grid_h, grid_w)` grids.
pub fn build_multimodal_mrope_positions(
    token_ids: &[u32],
    image_pad_id: Option<u32>,
    video_pad_id: Option<u32>,
    merged_grids: &[(usize, usize, usize)],
) -> Result<[Vec<i64>; 3]> {
    let seq_len = token_ids.len();
    if merged_grids.is_empty() || (image_pad_id.is_none() && video_pad_id.is_none()) {
        let ramp: Vec<i64> = (0..seq_len as i64).collect();
        return Ok([ramp.clone(), ramp.clone(), ramp]);
    }

    let is_vis_pad = |tok: u32| -> bool {
        image_pad_id.is_some_and(|id| tok == id) || video_pad_id.is_some_and(|id| tok == id)
    };

    let mut pos_t = Vec::with_capacity(seq_len);
    let mut pos_h = Vec::with_capacity(seq_len);
    let mut pos_w = Vec::with_capacity(seq_len);

    let mut cur_idx = 0usize;
    let mut grid_idx = 0usize;
    let mut next_pos = 0i64;

    while cur_idx < seq_len {
        if is_vis_pad(token_ids[cur_idx]) && grid_idx < merged_grids.len() {
            let pad_tok = token_ids[cur_idx];
            let (gt, gh, gw) = merged_grids[grid_idx];
            let n_vis = gt * gh * gw;
            if n_vis == 0
                || cur_idx + n_vis > seq_len
                || !token_ids[cur_idx..cur_idx + n_vis]
                    .iter()
                    .all(|&id| id == pad_tok)
            {
                return Err(Error::Config(format!(
                    "M-RoPE multimodal grid #{grid_idx} ({gt}x{gh}x{gw}={n_vis}) does not match contiguous vision pad run at offset {cur_idx}"
                )));
            }
            for t in 0..gt {
                for h in 0..gh {
                    for w in 0..gw {
                        pos_t.push(next_pos + t as i64);
                        pos_h.push(next_pos + h as i64);
                        pos_w.push(next_pos + w as i64);
                    }
                }
            }
            let span = gt.max(gh).max(gw) as i64;
            next_pos += span;
            cur_idx += n_vis;
            grid_idx += 1;
        } else {
            pos_t.push(next_pos);
            pos_h.push(next_pos);
            pos_w.push(next_pos);
            next_pos += 1;
            cur_idx += 1;
        }
    }

    if grid_idx != merged_grids.len() {
        return Err(Error::Config(format!(
            "M-RoPE multimodal consumed {grid_idx} vision grids, expected {}",
            merged_grids.len()
        )));
    }
    Ok([pos_t, pos_h, pos_w])
}

/// Assemble a validated [`VisionPrefillInjection`] (scatter indices + exact 3D M-RoPE coordinates)
/// from `token_ids` and a [`VisionEncodeOutput`].
pub fn build_vision_prefill_injection(
    token_ids: &[u32],
    image_pad_id: Option<u32>,
    video_pad_id: Option<u32>,
    vis_out: VisionEncodeOutput,
) -> Result<VisionPrefillInjection> {
    let image_pad_indices: Vec<usize> = token_ids
        .iter()
        .enumerate()
        .filter_map(|(i, &tok)| {
            let matched = image_pad_id.is_some_and(|id| tok == id)
                || video_pad_id.is_some_and(|id| tok == id);
            matched.then_some(i)
        })
        .collect();
    let expected_rows = vis_out.visual_embeds.dim(0)?;
    if image_pad_indices.len() != expected_rows {
        return Err(Error::Config(format!(
            "build_vision_prefill_injection: found {} vision pad tokens in sequence, expected {expected_rows}",
            image_pad_indices.len()
        )));
    }
    let mrope_positions = build_multimodal_mrope_positions(
        token_ids,
        image_pad_id,
        video_pad_id,
        &vis_out.merged_grids,
    )?;
    Ok(VisionPrefillInjection {
        visual_embeds: vis_out.visual_embeds,
        merged_grids: vis_out.merged_grids,
        image_pad_indices,
        mrope_positions: Some(mrope_positions),
        deepstack_features: vis_out.deepstack_features,
    })
}

/// Pre-merged patch tensor input for [`VisionTower::encode_vision`].
#[derive(Debug, Clone)]
pub struct VisionPatchBatch {
    /// Flattened patches `[total_patches, C * T_p * P * P]` in spatial-merge order.
    pub patch_values: Vec<f32>,
    /// Pre-merge grids `(grid_t, grid_h, grid_w)` per image/video.
    pub grid_thw: Vec<(usize, usize, usize)>,
}

/// Output of a vision tower, ready to inject into [`crate::PrefillOnlyCtx`].
#[derive(Debug, Clone)]
pub struct VisionPrefillInjection {
    /// Merged visual tokens `[N_merged, lm_hidden_size]` replacing `<|image_pad|>` rows.
    pub visual_embeds: Tensor,
    /// Post-merge `(grid_t, grid_h / merge, grid_w / merge)` grids matching `visual_embeds`.
    pub merged_grids: Vec<(usize, usize, usize)>,
    /// Token positions in the text+vision sequence where `visual_embeds` are scattered.
    pub image_pad_indices: Vec<usize>,
    /// Optional 3D M-RoPE `[pos_t, pos_h, pos_w]` coordinates (`len == seq_len` each).
    pub mrope_positions: Option<[Vec<i64>; 3]>,
    /// Optional DeepStack intermediate merged features injected residually after decoder layers
    /// `0..deepstack_features.len()` at `image_pad_indices` (Qwen3-VL).
    pub deepstack_features: Vec<Tensor>,
}

/// Raw output of [`VisionTower::encode_vision`].
#[derive(Debug, Clone)]
pub struct VisionEncodeOutput {
    /// Merged visual embeddings `[N_merged, out_hidden_size]`.
    pub visual_embeds: Tensor,
    /// Optional DeepStack intermediate merged features.
    pub deepstack_features: Vec<Tensor>,
    /// Post-merge `(grid_t, grid_h / merge, grid_w / merge)` grids.
    pub merged_grids: Vec<(usize, usize, usize)>,
}

/// Trait abstracting vision patch-embed / ViT / spatial-merger towers across multimodal LLMs.
pub trait VisionTower {
    /// Vision tower hyperparameters.
    fn config(&self) -> &VisionTowerConfig;

    /// Encode patch vectors into merged visual embeddings and optional DeepStack features.
    fn encode_vision(&self, ctx: &StepCtx, batch: &VisionPatchBatch) -> Result<VisionEncodeOutput>;
}

/// One ViT transformer block inside [`QwenVisionTower`].
#[derive(Debug, Clone)]
pub struct QwenVisionBlock {
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub qkv: Linear,
    pub proj: Linear,
    pub fc1: Linear,
    pub fc2: Linear,
    pub attn: Attention,
    pub num_heads: usize,
    pub head_dim: usize,
}

/// Spatial patch merger (`merge_size^2 * hidden_size -> out_hidden_size`).
#[derive(Debug, Clone)]
pub struct QwenPatchMerger {
    pub norm: LayerNorm,
    pub fc1: Linear,
    pub fc2: Linear,
    pub pre_shuffle_norm: bool,
    pub hidden_size: usize,
    pub merged_dim: usize,
}

impl QwenPatchMerger {
    /// Load a merger (`pre_shuffle_norm = true` for final merger, `false` for DeepStack mergers).
    pub fn load(
        cfg: &VisionTowerConfig,
        g: &WeightLoader,
        pre_shuffle_norm: bool,
    ) -> Result<Self> {
        let merged_dim = cfg.merged_in_features();
        let norm_dim = if pre_shuffle_norm {
            cfg.hidden_size
        } else {
            merged_dim
        };
        Ok(Self {
            norm: g.layer_norm("norm", norm_dim, 1e-6, true)?,
            fc1: g.linear_bias_no_quant("linear_fc1", merged_dim, merged_dim)?,
            fc2: g.linear_bias_no_quant("linear_fc2", merged_dim, cfg.out_hidden_size)?,
            pre_shuffle_norm,
            hidden_size: cfg.hidden_size,
            merged_dim,
        })
    }

    /// Merge `[N_patches, vis_hidden]` -> `[N_patches / m^2, lm_hidden]`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let total = x.dim(0)?;
        let factor = self.merged_dim / self.hidden_size;
        if !total.is_multiple_of(factor) {
            return Err(Error::Config(format!(
                "QwenPatchMerger: patch count {total} not divisible by merge factor {factor}"
            )));
        }
        let n_merged = total / factor;
        let h = if self.pre_shuffle_norm {
            let normed = self.norm.forward(ctx, x)?;
            normed.view([n_merged, self.merged_dim])?
        } else {
            let grouped = x.view([n_merged, self.merged_dim])?;
            self.norm.forward(ctx, &grouped)?
        };
        let fc1_out = self.fc1.forward(ctx, &h)?;
        let act = gelu(ctx, &fc1_out)?;
        self.fc2.forward(ctx, &act)
    }
}

/// Concrete Qwen2.5-VL / Qwen3-VL / Qwen3.5-VL vision patch-embed + ViT + merger tower on Strassen.
#[derive(Debug, Clone)]
pub struct QwenVisionTower {
    pub config: VisionTowerConfig,
    pub patch_embed: Linear,
    pub pos_embed: WeightTensor,
    pub blocks: Vec<QwenVisionBlock>,
    pub merger: QwenPatchMerger,
    pub deepstack_mergers: Vec<(usize, QwenPatchMerger)>,
}

impl QwenVisionTower {
    /// Declaratively load vision tower weights via Strassen [`WeightLoader`].
    pub fn load(cfg: VisionTowerConfig, g: &WeightLoader) -> Result<Self> {
        let head_dim = cfg.hidden_size / cfg.num_heads.max(1);
        if cfg.num_heads == 0 || !cfg.hidden_size.is_multiple_of(cfg.num_heads) || !head_dim.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "QwenVisionTower invalid head geometry: hidden={}, heads={}",
                cfg.hidden_size, cfg.num_heads
            )));
        }
        let patch_embed =
            g.linear_bias_no_quant("patch_embed.proj", cfg.patch_in_features(), cfg.hidden_size)?;
        let pos_embed = g.tensor(
            "pos_embed.weight",
            [cfg.num_position_embeddings, cfg.hidden_size],
        )?;
        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            let bg = g.pp(format!("blocks.{i}"));
            blocks.push(QwenVisionBlock {
                norm1: bg.layer_norm("norm1", cfg.hidden_size, 1e-6, true)?,
                norm2: bg.layer_norm("norm2", cfg.hidden_size, 1e-6, true)?,
                qkv: bg.linear_bias_no_quant("attn.qkv", cfg.hidden_size, cfg.hidden_size * 3)?,
                proj: bg.linear_bias_no_quant("attn.proj", cfg.hidden_size, cfg.hidden_size)?,
                fc1: bg.linear_bias_no_quant("mlp.linear_fc1", cfg.hidden_size, cfg.intermediate_size)?,
                fc2: bg.linear_bias_no_quant("mlp.linear_fc2", cfg.intermediate_size, cfg.hidden_size)?,
                attn: Attention::new(cfg.num_heads, head_dim),
                num_heads: cfg.num_heads,
                head_dim,
            });
        }
        let merger = QwenPatchMerger::load(&cfg, &g.pp("merger"), true)?;
        let mut deepstack_mergers = Vec::with_capacity(cfg.deepstack_visual_indexes.len());
        for (ds_idx, &layer_idx) in cfg.deepstack_visual_indexes.iter().enumerate() {
            let ds = QwenPatchMerger::load(
                &cfg,
                &g.pp(format!("deepstack_merger_list.{ds_idx}")),
                false,
            )?;
            deepstack_mergers.push((layer_idx, ds));
        }
        Ok(Self {
            config: cfg,
            patch_embed,
            pos_embed,
            blocks,
            merger,
            deepstack_mergers,
        })
    }

    /// Load a [`QwenVisionTower`] from a bundled/standalone `mmproj` GGUF v2/v3 stream.
    pub fn load_from_mmproj_reader<R: Read + Seek>(ctx: &StepCtx, reader: &mut R) -> Result<Self> {
        let h = parse_gguf_header(reader)?;
        let cfg = vision_config_from_gguf(&h)?;
        let raw = read_gguf_f32_map(reader, &h, |k| map_qwen_vision_tensor_key(k, &cfg.deepstack_visual_indexes).map(|m| (m, false)))?;
        Self::from_f32_map(ctx, cfg, raw)
    }
    pub fn load_from_mmproj_bytes(ctx: &StepCtx, bytes: &[u8]) -> Result<Self> { Self::load_from_mmproj_reader(ctx, &mut Cursor::new(bytes)) }
    pub fn load_from_mmproj_file(ctx: &StepCtx, path: &Path) -> Result<Self> { Self::load_from_mmproj_reader(ctx, &mut BufReader::new(File::open(path).map_err(Error::Io)?)) }

    /// Load from `.cozytensors` (`model.visual.*`/`visual.*`, GGUF `v.*`/`mm.*`, or bundled `mmproj*.gguf`).
    pub fn load_from_cozytensors(ctx: &StepCtx, ck: &CozyCheckpoint, comp_name: Option<&str>) -> Result<Self> {
        if let Some(bytes) = read_bundled_mmproj_bytes(ck, comp_name)? { return Self::load_from_mmproj_bytes(ctx, &bytes); }
        let comp = resolve_vision_component(ck, comp_name, |c| c.tensors.iter().any(|t| {
            let k = strip_base_layer_alias(&t.key);
            k.starts_with("model.visual.") || k.starts_with("visual.") || k == "v.patch_embd.weight"
        }))?;
        let cfg = vision_config_from_cozy_component(comp)?;
        let raw = read_cozy_f32_map(ck, comp, |k| map_qwen_vision_tensor_key(k, &cfg.deepstack_visual_indexes).map(|m| (m, false)))?;
        Self::from_f32_map(ctx, cfg, raw)
    }

    fn from_f32_map(ctx: &StepCtx, cfg: VisionTowerConfig, mut raw: RawFloatMap) -> Result<Self> {
        let (w0, _, _) = raw.remove("patch_embed.proj.weight").ok_or_else(|| Error::Weights("missing patch_embed.proj.weight".into()))?;
        let w1 = raw.remove("patch_embed.proj.weight.1").map(|x| x.0);
        let patch_w = merge_qwen_patch_embed_weights(&cfg, &w0, w1.as_deref())?;
        let mut tensors = BTreeMap::from([("patch_embed.proj.weight".into(), ctx.from_host_f32_as_bf16(&patch_w, [cfg.hidden_size, cfg.patch_in_features()])?)]);
        for (k, (v, s, _)) in raw { tensors.insert(k, ctx.from_host_f32_as_bf16(&v, s)?); }
        for req in ["patch_embed.proj.bias", "pos_embed.weight", "merger.norm.weight", "merger.linear_fc1.weight", "merger.linear_fc2.weight"] {
            if !tensors.contains_key(req) { return Err(Error::Weights(format!("QwenVisionTower missing `{req}`"))); }
        }
        Self::load(cfg, &WeightLoader::from_persistent_tensors(tensors))
    }
}

/// Map a Qwen-VL vision key from HF `.cozytensors` (`model.visual.*`/`visual.*`) or `mmproj` GGUF (`v.*`/`mm.*`).
pub fn map_qwen_vision_tensor_key(raw: &str, deepstack_indexes: &[usize]) -> Option<String> {
    const TOP: &[(&str, &str)] = &[
        ("v.patch_embd.weight", "patch_embed.proj.weight"), ("v.patch_embd.weight.1", "patch_embed.proj.weight.1"),
        ("v.patch_embd.bias", "patch_embed.proj.bias"), ("v.position_embd.weight", "pos_embed.weight"),
        ("v.post_ln", "merger.norm"), ("mm.0", "merger.linear_fc1"), ("mm.2", "merger.linear_fc2"),
    ];
    const BLK: &[(&str, &str)] = &[
        ("ln1", "norm1"), ("ln2", "norm2"), ("attn_qkv", "attn.qkv"),
        ("attn_out", "attn.proj"), ("ffn_up", "mlp.linear_fc1"), ("ffn_down", "mlp.linear_fc2"),
    ];
    let key = strip_base_layer_alias(raw);
    if let Some(r) = key.strip_prefix("model.visual.").or_else(|| key.strip_prefix("visual.")) {
        if r.contains(".lora_") || r.ends_with("_scale") || r.ends_with(".scale") { return None; }
        return Some(r.into());
    }
    for &(src, dst) in TOP {
        if key == src { return Some(dst.into()); }
        if let Some(suf) = key.strip_prefix(src).filter(|s| matches!(*s, ".weight" | ".bias")) { return Some(format!("{dst}{suf}")); }
    }
    if let Some((idx, tail)) = key.strip_prefix("v.blk.").and_then(|r| r.split_once('.'))
        && let Some((stem, suf)) = tail.split_once('.').filter(|&(_, s)| matches!(s, "weight" | "bias"))
    {
        return BLK.iter().find(|&&(s, _)| s == stem).map(|&(_, d)| format!("blocks.{idx}.{d}.{suf}"));
    }
    let (ls, tail) = key.strip_prefix("v.deepstack.")?.split_once('.')?;
    let ds = deepstack_indexes.iter().position(|&l| l == ls.parse::<usize>().ok().unwrap_or(usize::MAX))?;
    let (stem, suf) = tail.split_once('.').filter(|&(_, s)| matches!(s, "weight" | "bias"))?;
    let d = match stem { "norm" => "norm", "fc1" => "linear_fc1", "fc2" => "linear_fc2", _ => return None };
    Some(format!("deepstack_merger_list.{ds}.{d}.{suf}"))
}

fn merge_qwen_patch_embed_weights(cfg: &VisionTowerConfig, w0: &[f32], w1: Option<&[f32]>) -> Result<Vec<f32>> {
    let expected = cfg.hidden_size * cfg.patch_in_features();
    if w1.is_none() && w0.len() == expected { return Ok(w0.to_vec()); }
    let (sp, half) = (cfg.patch_size * cfg.patch_size, cfg.hidden_size * cfg.in_channels * cfg.patch_size * cfg.patch_size);
    if cfg.temporal_patch_size == 2 && w0.len() == half && w1.is_none_or(|t| t.len() == half) {
        let mut out = Vec::with_capacity(expected);
        for i in 0..(cfg.hidden_size * cfg.in_channels) {
            let s = i * sp;
            if let Some(t1) = w1 { out.extend_from_slice(&w0[s..s + sp]); out.extend_from_slice(&t1[s..s + sp]); }
            else { for _ in 0..2 { out.extend(w0[s..s + sp].iter().map(|&v| v * 0.5)); } }
        }
        return Ok(out);
    }
    Err(Error::Weights(format!("QwenVisionTower patch_embed len {} != {expected}", w0.len())))
}

fn vision_config_from_gguf(h: &GgufFileHeader) -> Result<VisionTowerConfig> {
    let req = |k: &str| h.kv.get(k).and_then(GgufValue::as_usize).ok_or_else(|| Error::Weights(format!("mmproj missing `{k}`")));
    let ds: BTreeSet<usize> = h.tensors.iter().filter_map(|t| t.name.strip_prefix("v.deepstack.")?.split_once('.')?.0.parse().ok()).collect();
    let num_pos = h.tensors.iter().find(|t| t.name == "v.position_embd.weight").and_then(|t| t.dims_ggml.get(1).copied()).unwrap_or(2304);
    Ok(VisionTowerConfig {
        in_channels: 3, patch_size: req("clip.vision.patch_size")?, temporal_patch_size: DEFAULT_TEMPORAL_PATCH_SIZE,
        spatial_merge_size: h.kv.get("clip.vision.spatial_merge_size").and_then(GgufValue::as_usize).unwrap_or(2),
        hidden_size: req("clip.vision.embedding_length")?, out_hidden_size: req("clip.vision.projection_dim")?,
        depth: req("clip.vision.block_count")?, num_heads: req("clip.vision.attention.head_count")?,
        intermediate_size: req("clip.vision.feed_forward_length")?, num_position_embeddings: num_pos, deepstack_visual_indexes: ds.into_iter().collect(),
    })
}

pub(crate) fn vision_config_from_cozy_component(comp: &CozyComponent) -> Result<VisionTowerConfig> {
    let vc = comp.config.get("vision_config").and_then(Json::as_object).ok_or_else(|| Error::Weights("missing vision_config".into()))?;
    let u = |ks: &[&str]| ks.iter().find_map(|k| vc.get(*k).and_then(Json::as_u64)).map(|v| v as usize);
    let req = |ks: &[&str]| u(ks).ok_or_else(|| Error::Weights(format!("vision_config missing `{}`", ks[0])));
    let out_hidden = u(&["out_hidden_size"]).or_else(|| comp.config.get("text_config")?.get("hidden_size")?.as_u64().map(|v| v as usize))
        .ok_or_else(|| Error::Weights("missing out_hidden_size".into()))?;
    let ds = vc.get("deepstack_visual_indexes").and_then(Json::as_array).map(|a| a.iter().filter_map(|v| v.as_u64().map(|n| n as usize)).collect()).unwrap_or_default();
    Ok(VisionTowerConfig {
        in_channels: u(&["in_channels", "in_chans"]).unwrap_or(3), patch_size: req(&["patch_size"])?,
        temporal_patch_size: u(&["temporal_patch_size"]).unwrap_or(DEFAULT_TEMPORAL_PATCH_SIZE), spatial_merge_size: u(&["spatial_merge_size"]).unwrap_or(2),
        hidden_size: req(&["hidden_size", "width"])?, out_hidden_size: out_hidden, depth: req(&["depth", "num_hidden_layers"])?,
        num_heads: req(&["num_heads", "num_attention_heads"])?, intermediate_size: req(&["intermediate_size"])?,
        num_position_embeddings: u(&["num_position_embeddings"]).unwrap_or(2304), deepstack_visual_indexes: ds,
    })
}

pub(crate) type RawFloatMap = BTreeMap<String, (Vec<f32>, Vec<usize>, bool)>;

pub(crate) fn decode_cozy_float_bytes(dtype: &CozyDtype, raw: &[u8], key: &str) -> Result<Vec<f32>> {
    let ty = match dtype { CozyDtype::F32 => 0, CozyDtype::F16 => 1, CozyDtype::BF16 => 30, o => return Err(Error::Weights(format!("unsupported dtype `{o:?}` for `{key}`"))) };
    decode_gguf_float_bytes(ty, raw, key)
}

pub(crate) fn decode_gguf_float_bytes(ty: i32, raw: &[u8], name: &str) -> Result<Vec<f32>> {
    match ty {
        0 if raw.len().is_multiple_of(4) => Ok(raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()),
        1 if raw.len().is_multiple_of(2) => Ok(raw.as_chunks::<2>().0.iter().map(|&c| f16_bits_to_f32(u16::from_le_bytes(c))).collect()),
        30 if raw.len().is_multiple_of(2) => Ok(raw.as_chunks::<2>().0.iter().map(|&c| bf16_bits_to_f32(u16::from_le_bytes(c))).collect()),
        0 | 1 | 30 => Err(Error::Weights(format!("misaligned float bytes for `{name}`"))),
        o => Err(Error::Weights(format!("unsupported float type {o} for `{name}`"))),
    }
}

pub(crate) fn read_gguf_f32_map<R: Read + Seek>(r: &mut R, h: &GgufFileHeader, map: impl Fn(&str) -> Option<(String, bool)>) -> Result<RawFloatMap> {
    let mut out = BTreeMap::new();
    for m in &h.tensors {
        let Some((k, flag)) = map(&m.name) else { continue };
        let eb = match m.ggml_type { 0 => 4usize, 1 | 30 => 2, o => return Err(Error::Weights(format!("unsupported GGUF type {o} for `{}`", m.name))) };
        let nbytes = m.dims_ggml.iter().try_fold(eb, |a, &d| a.checked_mul(d)).ok_or_else(|| Error::Weights("tensor size overflow".into()))?;
        r.seek(SeekFrom::Start(h.data_base.checked_add(m.offset).ok_or_else(|| Error::Weights("offset overflow".into()))?)).map_err(Error::Io)?;
        let mut raw = vec![0u8; nbytes];
        r.read_exact(&mut raw).map_err(Error::Io)?;
        out.insert(k, (decode_gguf_float_bytes(m.ggml_type, &raw, &m.name)?, m.dims_ggml.iter().rev().copied().collect(), flag));
    }
    Ok(out)
}

pub(crate) fn read_cozy_f32_map(ck: &CozyCheckpoint, comp: &CozyComponent, map: impl Fn(&str) -> Option<(String, bool)>) -> Result<RawFloatMap> {
    let mut out = BTreeMap::new();
    for t in &comp.tensors {
        let Some((k, flag)) = map(&t.key) else { continue };
        let b = ck.read(&comp.name, &t.key).map_err(|e| Error::Weights(format!("read `{}`: {e}", t.key)))?;
        out.insert(k, (decode_cozy_float_bytes(&t.dtype, &b, &t.key)?, t.shape.iter().map(|&d| d as usize).collect(), flag));
    }
    Ok(out)
}

pub(crate) fn strip_base_layer_alias(k: &str) -> std::borrow::Cow<'_, str> {
    k.strip_suffix(".base_layer.weight").map(|s| format!("{s}.weight").into())
        .or_else(|| k.strip_suffix(".base_layer.bias").map(|s| format!("{s}.bias").into())).unwrap_or_else(|| k.into())
}

pub(crate) fn read_bundled_mmproj_bytes(ck: &CozyCheckpoint, comp: Option<&str>) -> Result<Option<Vec<u8>>> {
    let ok = |n: &str| !n.starts_with('/') && !n.split(['/', '\\']).any(|s| matches!(s, "" | "." | "..")) && {
        let b = n.rsplit(['/', '\\']).next().unwrap_or("").to_ascii_lowercase();
        b.ends_with(".gguf") && !b.ends_with(".gguf.json") && b.contains("mmproj")
    };
    let hit = comp.and_then(|n| ck.component(n).ok()).into_iter().chain(ck.components())
        .find_map(|c| c.assets.keys().find(|k| ok(k)).map(|a| (c.name.as_str(), a.as_str())));
    hit.map(|(c, a)| ck.asset(c, a).map_err(|e| Error::Weights(format!("read mmproj `{c}/{a}`: {e}")))).transpose()
}

pub(crate) fn resolve_vision_component<'a, F: Fn(&CozyComponent) -> bool>(ck: &'a CozyCheckpoint, name: Option<&str>, pred: F) -> Result<&'a CozyComponent> {
    if let Some(n) = name { let c = ck.component(n).map_err(|e| Error::Weights(format!("missing `{n}`: {e}")))?; if pred(c) { return Ok(c); } }
    ck.components().iter().find(|c| pred(c)).ok_or_else(|| Error::Weights("no matching vision component".into()))
}

impl VisionTower for QwenVisionTower {
    fn config(&self) -> &VisionTowerConfig {
        &self.config
    }

    fn encode_vision(&self, ctx: &StepCtx, batch: &VisionPatchBatch) -> Result<VisionEncodeOutput> {
        let m = self.config.spatial_merge_size;
        let patch_dim = self.config.patch_in_features();
        let total_patches = batch
            .grid_thw
            .iter()
            .try_fold(0usize, |acc, &(t, h, w)| {
                acc.checked_add(t.checked_mul(h)?.checked_mul(w)?)
            })
            .ok_or_else(|| Error::Config("vision grid size overflow".into()))?;
        if total_patches == 0 || m == 0 ||
            batch.grid_thw.iter().any(|&(t, h, w)| t == 0 || h == 0 || w == 0)
        {
            return Err(Error::Config("empty vision grid or invalid merge size".into()));
        }
        if total_patches.checked_mul(patch_dim) != Some(batch.patch_values.len()) {
            return Err(Error::Config(format!(
                "VisionPatchBatch patch_values len {} != {total_patches} * {patch_dim}",
                batch.patch_values.len()
            )));
        }
        let mut merged_grids = Vec::with_capacity(batch.grid_thw.len());
        for &(t, h, w) in &batch.grid_thw {
            if !h.is_multiple_of(m) || !w.is_multiple_of(m) {
                return Err(Error::Config(format!(
                    "VisionPatchBatch grid ({t},{h},{w}) not divisible by spatial_merge_size={m}"
                )));
            }
            merged_grids.push((t, h / m, w / m));
        }

        let x_f32 = ctx.from_host_f32(&batch.patch_values, [total_patches, patch_dim])?;
        let x_in = strassen::nn::to_dtype(ctx, &x_f32, DType::Bf16)?;
        let mut h = self.patch_embed.forward(ctx, &x_in)?;

        // Add learned 2D position embeddings using exact Qwen3-VL bilinear interpolation whenever
        // `num_position_embeddings` forms a square `side * side` grid; fallback to modulo indexing.
        let pos_table = ctx.to_host_f32(self.pos_embed.as_tensor())?;
        let d = self.config.hidden_size;
        let n_pos = self.config.num_position_embeddings.max(1);
        let side = (n_pos as f64).sqrt().round() as usize;
        let pos_add = if side > 0 && side * side == n_pos && pos_table.len() == n_pos * d {
            fast_pos_embed_interpolate(&pos_table, side, d, m, &batch.grid_thw)?
        } else {
            let mut fallback = vec![0.0_f32; total_patches * d];
            for tok in 0..total_patches {
                let src = (tok % n_pos) * d;
                fallback[tok * d..(tok + 1) * d].copy_from_slice(&pos_table[src..src + d]);
            }
            fallback
        };
        let pos_t = strassen::nn::to_dtype(ctx, &ctx.from_host_f32(&pos_add, [total_patches, d])?, h.dtype())?;
        add_in_place(ctx, &mut h, &pos_t)?;

        let head_dim = self.config.hidden_size / self.config.num_heads;
        let rope = if head_dim >= 4 && head_dim.is_multiple_of(4) {
            let (cos_vals, sin_vals) =
                build_vision_2d_rope_cos_sin(&self.config, &batch.grid_thw, 10_000.0)?;
            let half = head_dim / 2;
            let cos = ctx.from_host_f32(&cos_vals, [total_patches, half])?;
            let sin = ctx.from_host_f32(&sin_vals, [total_patches, half])?;
            RopeTable::from_cos_sin(cos, sin, head_dim, RopeLayout::SplitHalf)?
        } else {
            RopeTable::from_1d(ctx, total_patches, head_dim, 10_000.0, RopeLayout::SplitHalf)?
        };

        let mut deepstack_features = Vec::with_capacity(self.deepstack_mergers.len());
        for (idx, blk) in self.blocks.iter().enumerate() {
            let x1 = blk.norm1.forward(ctx, &h)?;
            let qkv = blk.qkv.forward(ctx, &x1)?;
            let (q, k, v) = rope.split_qkv_norm_rope(
                ctx,
                &qkv,
                blk.num_heads,
                blk.num_heads,
                blk.head_dim,
                None,
                None,
            )?;
            // The vision tower is bidirectional within a spatial grid. Mixing
            // concatenated grids lets one reference change another's features.
            let spec = || {
                AttnSpec::new()
                    .with_layer(idx)
                    .with_causal(false)
                    .with_ulysses(UlyssesMode::Disabled)
            };
            let attn_out = if batch.grid_thw.len() == 1 && batch.grid_thw[0].0 == 1 {
                blk.attn.forward(ctx, &q, &k, &v, spec())?
            } else {
                let mut chunks = Vec::new();
                let mut offset = 0;
                for &(frames, rows, cols) in &batch.grid_thw {
                    let width = rows * cols;
                    for _ in 0..frames {
                        let slice = |t: &Tensor| contiguous(ctx, &t.narrow(1, offset, width)?);
                        let out = blk.attn.forward(ctx, &slice(&q)?, &slice(&k)?, &slice(&v)?, spec())?;
                        chunks.push(out);
                        offset += width;
                    }
                }
                cat(ctx, &chunks.iter().collect::<Vec<_>>(), 1)?
            };
            let attn_2d = attn_out.view([total_patches, d])?;
            let proj_out = blk.proj.forward(ctx, &attn_2d)?;
            add_in_place(ctx, &mut h, &proj_out)?;

            let x2 = blk.norm2.forward(ctx, &h)?;
            let f1 = blk.fc1.forward(ctx, &x2)?;
            let act = gelu_tanh(ctx, &f1)?;
            let f2 = blk.fc2.forward(ctx, &act)?;
            add_in_place(ctx, &mut h, &f2)?;

            for (ds_layer, ds_merger) in &self.deepstack_mergers {
                if *ds_layer == idx {
                    deepstack_features.push(ds_merger.forward(ctx, &h)?);
                }
            }
        }

        let merged = self.merger.forward(ctx, &h)?;
        Ok(VisionEncodeOutput {
            visual_embeds: merged,
            deepstack_features,
            merged_grids,
        })
    }
}

#[cfg(test)]
pub(crate) fn write_test_cozy_folder(
    tag: &str, config: cozytensors::format::Config, tensors: &[(&str, Vec<u64>, &[f32])], assets: &[(&str, &[u8])],
) -> (std::path::PathBuf, CozyCheckpoint) {
    use cozytensors::format::{ALIGN, Body, ClassRef, Component, Dtype, Header, Location, Metadata, ObjectRef, Tensor};
    let dir = std::env::temp_dir().join(format!("qwen_lm_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("chunks")).unwrap();
    let (mut chunk, mut wire) = (Vec::new(), Vec::with_capacity(tensors.len()));
    for (k, shape, vals) in tensors {
        chunk.resize(chunk.len().next_multiple_of(ALIGN as usize), 0);
        let off = chunk.len() as u64;
        for &v in *vals { chunk.extend_from_slice(&v.to_le_bytes()); }
        wire.push(Tensor { key: (*k).into(), dtype: Dtype::F32, shape: shape.clone(), body: Body::Data(Location { chunk: 0, offset: off, length: (vals.len() * 4) as u64 }) });
    }
    let cr = ObjectRef::of(&chunk);
    std::fs::write(dir.join("chunks").join(&cr.sha256), &chunk).unwrap();
    let mut amap = BTreeMap::new();
    for (name, bytes) in assets {
        let r = ObjectRef::of(bytes);
        std::fs::write(dir.join("chunks").join(&r.sha256), bytes).unwrap();
        amap.insert((*name).into(), r);
    }
    let comp = Component { name: "model".into(), class: ClassRef::new("cozy", "1", "Test"), config, tensors: wire, assets: amap, config_file: None };
    let hdr = Header::new(vec![cr], None, vec![comp], Metadata::new()).unwrap();
    std::fs::write(dir.join("model.cozytensors"), hdr.to_cbor().unwrap()).unwrap();
    (dir.clone(), CozyCheckpoint::open_folder(&dir, None).unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_vision_cfg() -> VisionTowerConfig {
        VisionTowerConfig {
            in_channels: 3,
            patch_size: 2,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            hidden_size: 8,
            out_hidden_size: 16,
            depth: 1,
            num_heads: 2,
            intermediate_size: 16,
            num_position_embeddings: 16,
            deepstack_visual_indexes: vec![],
        }
    }

    #[test]
    fn still_image_preprocessing_duplicates_temporally_at_grid_t_1() {
        let cfg = tiny_vision_cfg();
        // 4x4 image with patch=2, merge=2 -> grid_t=1, grid_h=2, grid_w=2 -> 4 patches, 1 merged token.
        let mut rgb = Vec::with_capacity(4 * 4 * 3);
        for y in 0..4u8 {
            for x in 0..4u8 {
                rgb.push(y * 50); // R
                rgb.push(x * 60); // G
                rgb.push((x + y) * 30); // B
            }
        }
        let img = VisionRgbImage::new(4, 4, rgb).unwrap();
        let batch = preprocess_still_images(&[img], &cfg).unwrap();
        assert_eq!(batch.patch_batch.grid_thw, vec![(1, 2, 2)]);
        assert_eq!(batch.merged_grids, vec![(1, 1, 1)]);
        assert_eq!(batch.total_patches, 4);

        let patch_dim = cfg.patch_in_features(); // 3 * 2 * 2 * 2 = 24
        assert_eq!(batch.patch_batch.patch_values.len(), 4 * patch_dim);
        // Verify temporal duplication: for each patch and each channel, t=0 and t=1 slices are identical.
        let spatial_per_t = cfg.patch_size * cfg.patch_size; // 4
        let per_channel = cfg.temporal_patch_size * spatial_per_t; // 8
        for patch_idx in 0..4 {
            let patch = &batch.patch_batch.patch_values[patch_idx * patch_dim..(patch_idx + 1) * patch_dim];
            for c in 0..3 {
                let ch = &patch[c * per_channel..(c + 1) * per_channel];
                assert_eq!(
                    &ch[..spatial_per_t],
                    &ch[spatial_per_t..2 * spatial_per_t],
                    "still image patch {patch_idx} channel {c} must duplicate identically across temporal_patch_size=2"
                );
            }
        }

        // Non-multiple of patch_size * merge_size (=4) must fail loudly.
        let bad = VisionRgbImage::new(6, 4, vec![0u8; 6 * 4 * 3]).unwrap();
        assert!(preprocess_still_images(&[bad], &cfg).is_err());
    }

    #[test]
    fn video_sampling_and_half_even_timestamps_match_qwen3vl_spec() {
        // IEEE-754 round-half-to-even timestamp formatting (matching crates/llm/src/vision.rs:186-196).
        assert_eq!(format_qwen3vl_timestamp(0.25), "<0.2 seconds>");
        assert_eq!(format_qwen3vl_timestamp(1.25), "<1.2 seconds>");
        assert_eq!(format_qwen3vl_timestamp(2.25), "<2.2 seconds>");
        assert_eq!(format_qwen3vl_timestamp(0.75), "<0.8 seconds>");
        assert_eq!(format_qwen3vl_timestamp(-0.0), "<0.0 seconds>");

        // 24 fps -> 2 fps (stride = 12): 61 frames yields indices [0, 12, 24, 36, 48, 60] (6 frames = 3 pairs).
        let sched = sample_video_condition_frames(61, 24.0, 2.0, 2).unwrap();
        assert_eq!(sched.frame_indices, vec![0, 12, 24, 36, 48, 60]);
        assert_eq!(sched.padded_frame_indices, vec![0, 12, 24, 36, 48, 60]);
        let formatted: Vec<String> = sched
            .block_timestamps
            .iter()
            .map(|&t| format_qwen3vl_timestamp(t))
            .collect();
        assert_eq!(
            formatted,
            vec!["<0.2 seconds>", "<1.2 seconds>", "<2.2 seconds>"]
        );

        // Odd sampled frame count (3 frames -> padded to 4 by repeating last frame & timestamp).
        let odd = sample_video_condition_frames(25, 24.0, 2.0, 2).unwrap();
        assert_eq!(odd.frame_indices, vec![0, 12, 24]);
        assert_eq!(odd.padded_frame_indices, vec![0, 12, 24, 24]);
        assert_eq!(odd.block_timestamps, vec![0.25, 1.0]);

        // Too-short video rejected loudly.
        assert!(sample_video_condition_frames(5, 24.0, 2.0, 2).is_err());

        // Pre-sampled frames path with explicit timestamps.
        let (padded, ts) =
            video_block_timestamps_from_frames(3, 2.0, 2, Some(&[0.0, 0.5, 1.0])).unwrap();
        assert_eq!(padded, vec![0, 1, 2, 2]);
        assert_eq!(ts, vec![0.25, 1.0]);
    }

    #[test]
    fn preprocess_video_frames_packs_distinct_temporal_pairs() {
        let cfg = tiny_vision_cfg();
        let f0 = VisionRgbImage::new(4, 4, vec![0u8; 4 * 4 * 3]).unwrap();
        let f1 = VisionRgbImage::new(4, 4, vec![255u8; 4 * 4 * 3]).unwrap();
        let batch = preprocess_video_frames(&[f0, f1], &[0, 1, 1, 0], &cfg).unwrap();
        assert_eq!(batch.patch_batch.grid_thw, vec![(2, 2, 2)]);
        assert_eq!(batch.merged_grids, vec![(2, 1, 1)]);
        assert_eq!(batch.total_patches, 8);

        let patch_dim = cfg.patch_in_features();
        // First temporal group [f0=0 (-1.0), f1=255 (+1.0)]: t=0 is -1.0, t=1 is +1.0.
        let p0 = &batch.patch_batch.patch_values[0..patch_dim];
        assert_eq!(&p0[0..4], &[-1.0; 4]);
        assert_eq!(&p0[4..8], &[1.0; 4]);
        // Second temporal group [f1=255 (+1.0), f0=0 (-1.0)]: t=0 is +1.0, t=1 is -1.0.
        let p4 = &batch.patch_batch.patch_values[4 * patch_dim..5 * patch_dim];
        assert_eq!(&p4[0..4], &[1.0; 4]);
        assert_eq!(&p4[4..8], &[-1.0; 4]);
    }

    #[test]
    fn multimodal_mrope_positions_match_exact_3d_coordinates_for_image_and_video() {
        // Sequence: [text=1, img_pad x4 (grid 1x2x2), text=2, vid_pad x2 (grid 2x1x1), text=3]
        let tokens = [1u32, 99, 99, 99, 99, 2, 100, 100, 3];
        let grids = [(1usize, 2usize, 2usize), (2usize, 1usize, 1usize)];
        let pos = build_multimodal_mrope_positions(&tokens, Some(99), Some(100), &grids).unwrap();

        // text@0 -> (0,0,0), next=1
        // img (1x2x2) -> t=[1,1,1,1], h=[1,1,2,2], w=[1,2,1,2], span=max(1,2,2)=2 -> next=3
        // text@5 -> (3,3,3), next=4
        // vid (2x1x1) -> t=[4,5], h=[4,4], w=[4,4], span=max(2,1,1)=2 -> next=6
        // text@8 -> (6,6,6)
        assert_eq!(pos[0], vec![0, 1, 1, 1, 1, 3, 4, 5, 6]);
        assert_eq!(pos[1], vec![0, 1, 1, 2, 2, 3, 4, 4, 6]);
        assert_eq!(pos[2], vec![0, 1, 2, 1, 2, 3, 4, 4, 6]);
    }

    #[test]
    fn fast_pos_embed_interpolate_preserves_exact_corners() {
        // 2x2 grid, D=1: values [1.0, 2.0; 3.0, 4.0], interpolated onto 2x2 grid with merge=2.
        let table = [1.0_f32, 2.0, 3.0, 4.0];
        let out = fast_pos_embed_interpolate(&table, 2, 1, 2, &[(1, 2, 2)]).unwrap();
        assert_eq!(out, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn qwen_vision_key_mapping_and_temporal_split_merge() {
        let ds = [8usize, 16];
        assert_eq!(map_qwen_vision_tensor_key("model.visual.blocks.0.attn.qkv.weight", &ds).as_deref(), Some("blocks.0.attn.qkv.weight"));
        assert_eq!(map_qwen_vision_tensor_key("v.blk.0.attn_qkv.weight", &ds).as_deref(), Some("blocks.0.attn.qkv.weight"));
        assert_eq!(map_qwen_vision_tensor_key("mm.2.bias", &ds).as_deref(), Some("merger.linear_fc2.bias"));
        assert_eq!(map_qwen_vision_tensor_key("v.deepstack.16.fc1.weight", &ds).as_deref(), Some("deepstack_merger_list.1.linear_fc1.weight"));
        let mut cfg = tiny_vision_cfg();
        cfg.hidden_size = 1;
        let w0: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let w1: Vec<f32> = (100..112).map(|i| i as f32).collect();
        let merged = merge_qwen_patch_embed_weights(&cfg, &w0, Some(&w1)).unwrap();
        assert_eq!(&merged[..8], &[0.0, 1.0, 2.0, 3.0, 100.0, 101.0, 102.0, 103.0]);
    }
}
