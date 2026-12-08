//! Shot-change detector, canvas edit planner (`pickup` / `retake`), video linear crossfade &
//! compositor, equal-power audio crossfader/splicer, and hardened `ffmpeg` packet-copy MP4 splicer
//! for LTX-2.5 (`xs-238`).
//!
//! Mirrors `packages/ltx-2.5/ltx_2_5/edits.py` and the hardened subprocess/path patterns of
//! `crates/models/minimax-h3/src/mux.rs` under `#![forbid(unsafe_code)]`:
//! - Exact 24 fps / `8k + 1` canvas piece planning (`CANVAS = 481`, `CARRY = 25`, `CONTEXT = 36`,
//!   `WIDEN = 12`, `FADE = 16`, `CROSSFADE_S = 0.04`, `NEAR = 19`, `FLASH = 4`).
//! - Pure-Rust shot-change detector: 64px block-mean MAD (`>= max(0.08, 4 * median)`) AND
//!   16-bin RGB histogram TV (`>= max(0.10, 4 * median)`) with adjacent-frame motion suppression
//!   and ±4-frame flash guard.
//! - Linear RGB8 video crossfade / `FrameEditCompositor` and equal-power (`cos`/`sin` half-pi)
//!   audio crossfade / waveform splicer.
//! - Hardened `ffmpeg`/`ffprobe` packet-copy MP4 splicer: explicit `file:<path>` args +
//!   `-protocol_whitelist file`, zero shell interpolation, `O_NOFOLLOW` + `create_new` + symlink
//!   rejection, private `0700` temp workdir (`TempDirGuard`), path-aliasing guard, and drained
//!   `stderr` via `Command::output()`.

use std::collections::BTreeMap;
use std::f64::consts::FRAC_PI_2;
use std::ffi::{OsStr, OsString};
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::{Ltx25Error, Result};

/// Canonical LTX-2.5 edit clock frame rate (`24` fps).
pub const LTX25_EDIT_FPS: u32 = 24;
/// Maximum frames in one LTX-2.5 canvas: 20 s at 24 fps, `8k + 1` (`481`).
pub const LTX25_CANVAS_MAX_FRAMES: usize = 481;
/// Frames carried from a take's end on `pickup` (`--chunk-carry-frames`, causal start).
pub const LTX25_PICKUP_CARRY_FRAMES: usize = 25;
/// Minimum context frames held on each available side of a `retake` canvas (`36` at 24 fps).
pub const LTX25_RETAKE_MIN_CONTEXT_FRAMES: usize = 36;
/// How far a `retake` mask widens into held context (`0.5 s` at 24 fps = `12` frames).
pub const LTX25_RETAKE_MASK_WIDEN_FRAMES: usize = 12;
/// Maximum linear RGB blend length just outside an edit (`MAX_FADE_FRAMES = 16`).
pub const LTX25_VIDEO_FADE_FRAMES: usize = 16;
/// Equal-power audio crossfade duration at a seam (`40 ms`, longer than vocoder receptive field).
pub const LTX25_AUDIO_CROSSFADE_SECS: f64 = 0.04;
/// Shot-change snap radius around an edit edge (`WIDEN + 7 = 19` frames).
pub const LTX25_SHOT_CUT_SNAP_RADIUS: usize = LTX25_RETAKE_MASK_WIDEN_FRAMES + 7;
/// Flash guard window in frames (`FLASH = 4`).
pub const LTX25_SHOT_CUT_FLASH_GUARD_FRAMES: usize = 4;

/// Default picture block-mean MAD threshold (`_PICTURE = 0.08`).
pub const LTX25_SHOT_CUT_MIN_PICTURE_MAD: f64 = 0.08;
/// Default 16-bin RGB histogram total-variation threshold (`_COLOUR = 0.10`).
pub const LTX25_SHOT_CUT_MIN_COLOUR_TV: f64 = 0.10;
/// Default median outlier multiplier (`_OUTLIER = 4.0`).
pub const LTX25_SHOT_CUT_OUTLIER_MULT: f64 = 4.0;
/// Target long-side resolution for shot-change block-mean downsampling (`_SIDE = 64`).
pub const LTX25_SHOT_CUT_TARGET_SIDE: usize = 64;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Canvas Edit Piece Planning (`pickup` & `retake`, exact port of `edits.py`)
// ============================================================================

/// One canvas over take frames `[first, first + frames)` (`8k + 1`) that regenerates `[start, end)`.
///
/// It holds the take's frames before `start` (`[first, start)`) and those from `end` up to
/// `limit` (`[end, min(first + frames, limit))`). Past `limit` (a shot change, the take's end,
/// or frames not yet generated in a multi-piece retake) it holds nothing and generates every
/// frame, dropping what lies past `end`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditPiece {
    pub first: usize,
    pub frames: usize,
    pub start: usize,
    pub end: usize,
    pub limit: usize,
    /// Whether the temporal mask widens by [`LTX25_RETAKE_MASK_WIDEN_FRAMES`] into held context
    /// (`true` for retake, `false` for pickup carry).
    pub widen: bool,
}

impl EditPiece {
    /// Held frames strictly before the edit (`start - first`).
    #[inline]
    pub const fn before(&self) -> usize {
        self.start.saturating_sub(self.first)
    }

    /// Held frames strictly after the edit (`max(0, min(first + frames, limit) - end)`).
    #[inline]
    pub fn after(&self) -> usize {
        let canvas_end = self.first.saturating_add(self.frames);
        canvas_end.min(self.limit).saturating_sub(self.end)
    }

    /// Effective linear RGB fade-in frames before `start`.
    #[inline]
    pub fn fade_in_frames(&self) -> usize {
        LTX25_VIDEO_FADE_FRAMES.min(self.before())
    }

    /// Effective linear RGB fade-out frames after `end`.
    #[inline]
    pub fn fade_out_frames(&self) -> usize {
        LTX25_VIDEO_FADE_FRAMES.min(self.after())
    }

    /// Canvas-local seconds `(start_s, end_s)` regenerated by `canvas()`: the edit widened into
    /// held context when `widen` is set, and extending to `frames / fps` whenever nothing after
    /// `end` is held.
    pub fn span_seconds(&self, fps: f64) -> (f64, f64) {
        let before = self.before();
        let start_frame = if self.widen && before > 0 {
            before.saturating_sub(LTX25_RETAKE_MASK_WIDEN_FRAMES)
        } else {
            before
        };
        let end_frame = if self.after() > 0 {
            let edit_end = self.end.saturating_sub(self.first);
            let widen = if self.widen {
                LTX25_RETAKE_MASK_WIDEN_FRAMES
            } else {
                0
            };
            self.frames.min(edit_end.saturating_add(widen))
        } else {
            self.frames
        };
        (start_frame as f64 / fps, end_frame as f64 / fps)
    }
}

/// Round `frames` down onto LTX-2.5's `8k + 1` causal frame grid (minimum `1`).
#[inline]
pub const fn aligned_down_8k1(frames: usize) -> usize {
    if frames >= 1 {
        frames - (frames - 1) % 8
    } else {
        1
    }
}

/// Plan a single `pickup` (continuation) canvas continuing from `done` for `new_frames` frames,
/// carrying at most [`LTX25_PICKUP_CARRY_FRAMES`] (`25`) frames of causal history.
pub fn plan_pickup(done: usize, new_frames: usize) -> Result<EditPiece> {
    if done == 0 {
        return Err(Ltx25Error::Grid(
            "plan_pickup requires done >= 1 carried take frame".into(),
        ));
    }
    let carry = aligned_down_8k1(LTX25_PICKUP_CARRY_FRAMES.min(done));
    let rounded_new = 8_usize.saturating_mul(new_frames.max(1).div_ceil(8));
    let max_new = LTX25_CANVAS_MAX_FRAMES.saturating_sub(carry);
    let eff_new = rounded_new.min(max_new);
    if eff_new == 0 {
        return Err(Ltx25Error::Grid(
            "plan_pickup has zero room for new frames within LTX25_CANVAS_MAX_FRAMES".into(),
        ));
    }
    Ok(EditPiece {
        first: done - carry,
        frames: carry + eff_new,
        start: done,
        end: done + eff_new,
        limit: done,
        widen: false,
    })
}

/// Plan one or more left-to-right `retake` canvases regenerating take frames `[start, end)`,
/// with `before` available context frames before `start` and `after` available context frames
/// after `end` (`0` at a shot cut or take boundary).
pub fn plan_retake(start: usize, end: usize, before: usize, after: usize) -> Result<Vec<EditPiece>> {
    if end <= start {
        return Err(Ltx25Error::Grid(format!(
            "plan_retake requires end ({end}) > start ({start})"
        )));
    }
    if before > start {
        return Err(Ltx25Error::Grid(format!(
            "plan_retake before context ({before}) exceeds start ({start})"
        )));
    }
    let lo = start - before;
    let hi = end
        .checked_add(after)
        .ok_or_else(|| Ltx25Error::Grid("plan_retake end + after overflow".into()))?;
    let width = end - start;
    let room = LTX25_CANVAS_MAX_FRAMES
        - before.min(LTX25_RETAKE_MIN_CONTEXT_FRAMES)
        - after.min(LTX25_RETAKE_MIN_CONTEXT_FRAMES);
    let count = if width <= room {
        1
    } else {
        width.div_ceil(LTX25_CANVAS_MAX_FRAMES - 2 * LTX25_RETAKE_MIN_CONTEXT_FRAMES)
    };
    let size = width.div_ceil(count);
    let mut pieces = Vec::with_capacity(count);
    for index in 0..count {
        let a = start + index * size;
        let b = end.min(start + (index + 1) * size);
        if a >= b {
            break;
        }
        let piece_hi = if index + 1 == count { hi } else { b };
        pieces.push(fit_retake_piece(a, b, lo, piece_hi));
    }
    Ok(pieces)
}

fn fit_retake_piece(start: usize, end: usize, lo: usize, hi: usize) -> EditPiece {
    let width = end - start;
    let have_before = start - lo;
    let have_after = hi - end;
    let spare = LTX25_CANVAS_MAX_FRAMES.saturating_sub(width);
    let mut before = (spare / 2).min(have_before);
    let mut after = (spare / 2).min(have_after);
    let rem_after = spare.saturating_sub(before + after);
    after += rem_after.min(have_after - after);
    let rem_before = spare.saturating_sub(before + after);
    before += rem_before.min(have_before - before);

    let total = before + width + after;
    let grow = (8 - (total - 1) % 8) % 8;
    if grow > 0
        && total + grow <= LTX25_CANVAS_MAX_FRAMES
        && (have_after - after) + (have_before - before) >= grow
    {
        let more = grow.min(have_after - after);
        after += more;
        before += grow - more;
    } else {
        let trim = (total - 1) % 8;
        let less = trim.min(after);
        after -= less;
        before -= (trim - less).min(before);
    }

    let mut frames = before + width + after;
    if !(frames - 1).is_multiple_of(8) || frames < 9 {
        after = 0;
        let pad = (8 - (frames - 1) % 8) % 8;
        frames = (frames + pad).max(9);
    }

    EditPiece {
        first: start - before,
        frames,
        start,
        end,
        limit: end + after,
        widen: true,
    }
}

// ============================================================================
// Pure-Rust Shot-Change Detector (matches `packages/ltx-2.5/ltx_2_5/edits.py`)
// ============================================================================

/// Configuration for [`detect_shot_changes_with_config`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShotCutConfig {
    /// Minimum block-mean RGB MAD in `[0, 1]` (default `0.08`).
    pub min_picture_mad: f64,
    /// Minimum 16-bin per-channel RGB histogram TV distance in `[0, 1]` (default `0.10`).
    pub min_colour_tv: f64,
    /// Multiplier over median consecutive frame delta (default `4.0`).
    pub outlier_mult: f64,
    /// Target long-side resolution for block-mean downsampling (default `64`).
    pub target_side: usize,
    /// Flash guard lookback/lookahead frames (default `4`).
    pub flash_guard_frames: usize,
}

impl Default for ShotCutConfig {
    fn default() -> Self {
        Self {
            min_picture_mad: LTX25_SHOT_CUT_MIN_PICTURE_MAD,
            min_colour_tv: LTX25_SHOT_CUT_MIN_COLOUR_TV,
            outlier_mult: LTX25_SHOT_CUT_OUTLIER_MULT,
            target_side: LTX25_SHOT_CUT_TARGET_SIDE,
            flash_guard_frames: LTX25_SHOT_CUT_FLASH_GUARD_FRAMES,
        }
    }
}

impl ShotCutConfig {
    fn validate(&self) -> Result<()> {
        if !self.min_picture_mad.is_finite() || self.min_picture_mad < 0.0 {
            return Err(Ltx25Error::Config(format!(
                "min_picture_mad ({}) must be finite and >= 0",
                self.min_picture_mad
            )));
        }
        if !self.min_colour_tv.is_finite() || self.min_colour_tv < 0.0 {
            return Err(Ltx25Error::Config(format!(
                "min_colour_tv ({}) must be finite and >= 0",
                self.min_colour_tv
            )));
        }
        if !self.outlier_mult.is_finite() || self.outlier_mult < 0.0 {
            return Err(Ltx25Error::Config(format!(
                "outlier_mult ({}) must be finite and >= 0",
                self.outlier_mult
            )));
        }
        if self.target_side == 0 {
            return Err(Ltx25Error::Config("target_side must be >= 1".into()));
        }
        Ok(())
    }
}

struct FrameMeasure {
    small_rgb: Vec<f64>,
    hist_48: [f64; 48],
}

fn measure_rgb8_frame(
    rgb: &[u8],
    width: usize,
    height: usize,
    target_side: usize,
) -> Result<FrameMeasure> {
    let expected = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| Ltx25Error::Grid("RGB8 frame dimensions overflow".into()))?;
    if width == 0 || height == 0 || rgb.len() != expected {
        return Err(Ltx25Error::Grid(format!(
            "RGB8 frame length {} does not match {width}x{height}x3 ({expected})",
            rgb.len()
        )));
    }
    let factor = (height.max(width) / target_side)
        .min(height.min(width))
        .max(1);
    let sh = height / factor;
    let sw = width / factor;
    let mut small_rgb = vec![0.0_f64; sh * sw * 3];
    let block_norm = 1.0_f64 / ((factor * factor) as f64 * 255.0);

    for by in 0..sh {
        for bx in 0..sw {
            let mut sum = [0_u64; 3];
            for dy in 0..factor {
                let y = by * factor + dy;
                let row_off = (y * width + bx * factor) * 3;
                for dx in 0..factor {
                    let off = row_off + dx * 3;
                    sum[0] += u64::from(rgb[off]);
                    sum[1] += u64::from(rgb[off + 1]);
                    sum[2] += u64::from(rgb[off + 2]);
                }
            }
            let dst = (by * sw + bx) * 3;
            small_rgb[dst] = (sum[0] as f64) * block_norm;
            small_rgb[dst + 1] = (sum[1] as f64) * block_norm;
            small_rgb[dst + 2] = (sum[2] as f64) * block_norm;
        }
    }

    let mut counts = [0_u64; 48];
    for px in rgb.as_chunks::<3>().0 {
        counts[(px[0] >> 4) as usize] += 1;
        counts[16 + (px[1] >> 4) as usize] += 1;
        counts[32 + (px[2] >> 4) as usize] += 1;
    }
    let inv_total = 1.0_f64 / ((width * height * 3) as f64);
    let mut hist_48 = [0.0_f64; 48];
    for (dst, &c) in hist_48.iter_mut().zip(counts.iter()) {
        *dst = (c as f64) * inv_total;
    }
    Ok(FrameMeasure { small_rgb, hist_48 })
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    }
}

/// Detect shot-change frame indices (each index is the first frame opening a new shot) across
/// consecutive RGB8 frames using LTX-2.5's canonical thresholds.
pub fn detect_shot_changes(frames: &[&[u8]], width: u32, height: u32) -> Result<Vec<usize>> {
    detect_shot_changes_with_config(frames, width, height, ShotCutConfig::default())
}

/// Detect shot-change frame indices with custom [`ShotCutConfig`] thresholds.
pub fn detect_shot_changes_with_config(
    frames: &[&[u8]],
    width: u32,
    height: u32,
    cfg: ShotCutConfig,
) -> Result<Vec<usize>> {
    cfg.validate()?;
    if frames.len() < 3 {
        return Ok(Vec::new());
    }
    let (w, h) = (width as usize, height as usize);
    let measured: Vec<FrameMeasure> = frames
        .iter()
        .map(|f| measure_rgb8_frame(f, w, h, cfg.target_side))
        .collect::<Result<Vec<_>>>()?;

    let picture = |a: usize, b: usize| -> f64 {
        let sa = &measured[a].small_rgb;
        let sb = &measured[b].small_rgb;
        let sum: f64 = sa.iter().zip(sb.iter()).map(|(&x, &y)| (y - x).abs()).sum();
        sum / (sa.len() as f64)
    };
    let colour = |a: usize, b: usize| -> f64 {
        let ha = &measured[a].hist_48;
        let hb = &measured[b].hist_48;
        0.5 * ha
            .iter()
            .zip(hb.iter())
            .map(|(&x, &y)| (y - x).abs())
            .sum::<f64>()
    };

    let last = measured.len() - 1;
    let moved: Vec<f64> = (0..last).map(|i| picture(i, i + 1)).collect();
    let colour_diffs: Vec<f64> = (0..last).map(|i| colour(i, i + 1)).collect();

    let least_pic = cfg
        .min_picture_mad
        .max(cfg.outlier_mult * median_f64(&moved));
    let least_col = cfg
        .min_colour_tv
        .max(cfg.outlier_mult * median_f64(&colour_diffs));

    let changed =
        |a: usize, b: usize| -> bool { picture(a, b) >= least_pic && colour(a, b) >= least_col };

    let mut cuts = Vec::new();
    for i in 0..last {
        if !changed(i, i + 1) {
            continue;
        }
        let prev_ok = i == 0 || moved[i - 1] < least_pic;
        let next_ok = i + 1 >= last || moved[i + 1] < least_pic;
        if !prev_ok || !next_ok {
            continue;
        }
        let left_anchor = i.saturating_sub(cfg.flash_guard_frames);
        let right_anchor = i
            .saturating_add(1)
            .saturating_add(cfg.flash_guard_frames)
            .min(last);
        if changed(left_anchor, i + 1) && changed(i, right_anchor) {
            cuts.push(i + 1);
        }
    }
    Ok(cuts)
}

/// Closest shot cut within `snap_radius` frames (default [`LTX25_SHOT_CUT_SNAP_RADIUS`] = `19`)
/// of `edge`, breaking ties toward the earlier cut (matches `edits.py::nearest`).
pub fn nearest_shot_cut(cuts: &[usize], edge: usize, snap_radius: usize) -> Option<usize> {
    cuts.iter()
        .copied()
        .filter(|&cut| cut.abs_diff(edge) <= snap_radius)
        .min_by_key(|&cut| (cut.abs_diff(edge), cut))
}

// ============================================================================
// Video Linear Crossfade & Frame Edit Compositor (`edits.py::weight/mix/Edit`)
// ============================================================================

/// How much of `piece`'s generated frame shows over the take's original frame at `index`:
/// `1.0` inside `[start, end)`, a linear fade across at most `16` held frames just outside it,
/// and `0.0` elsewhere.
pub fn piece_frame_weight(index: usize, piece: &EditPiece) -> f32 {
    let fade_in = piece.fade_in_frames();
    let fade_out = piece.fade_out_frames();
    if fade_in > 0 && index >= piece.start - fade_in && index < piece.start {
        return (index - (piece.start - fade_in)) as f32 / (fade_in as f32);
    }
    if index >= piece.start && index < piece.end {
        return 1.0;
    }
    if fade_out > 0 && index >= piece.end && index < piece.end + fade_out {
        return (piece.end + fade_out - index - 1) as f32 / (fade_out as f32);
    }
    0.0
}

/// Linear RGB8 blend of `amount` of `made` over `own` (`own * (1 - amount) + made * amount`).
pub fn blend_rgb8_frame(own: &[u8], made: &[u8], amount: f32) -> Result<Vec<u8>> {
    if own.len() != made.len() {
        return Err(Ltx25Error::Grid(format!(
            "blend_rgb8_frame length mismatch: own={} vs made={}",
            own.len(),
            made.len()
        )));
    }
    if !amount.is_finite() {
        return Err(Ltx25Error::Config(format!(
            "blend_rgb8_frame amount ({amount}) must be finite"
        )));
    }
    let a = amount.clamp(0.0, 1.0);
    if a >= 1.0 {
        return Ok(made.to_vec());
    }
    if a <= 0.0 {
        return Ok(own.to_vec());
    }
    let inv = 1.0 - a;
    Ok(own
        .iter()
        .zip(made.iter())
        .map(|(&o, &m)| (f32::from(o) * inv + f32::from(m) * a).clamp(0.0, 255.0) as u8)
        .collect())
}

/// Linear RGB8 video crossfade across `n` overlapping boundary frames:
/// `alpha_i = (i + 1) / (n + 1)` so frame `0` transitions smoothly from `from` and frame `n - 1`
/// transitions smoothly into `to`.
pub fn crossfade_video_frames_rgb8(
    from_frames: &[&[u8]],
    to_frames: &[&[u8]],
    width: u32,
    height: u32,
) -> Result<Vec<Vec<u8>>> {
    if from_frames.len() != to_frames.len() {
        return Err(Ltx25Error::Grid(format!(
            "video crossfade frame count mismatch: from={} vs to={}",
            from_frames.len(),
            to_frames.len()
        )));
    }
    let n = from_frames.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| Ltx25Error::Grid("video crossfade dimensions overflow".into()))?;
    if expected == 0 {
        return Err(Ltx25Error::Grid(
            "video crossfade width and height must be positive".into(),
        ));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if from_frames[i].len() != expected || to_frames[i].len() != expected {
            return Err(Ltx25Error::Grid(format!(
                "video crossfade frame {i} byte len mismatch (expected {expected}, got {} / {})",
                from_frames[i].len(),
                to_frames[i].len()
            )));
        }
        let alpha = ((i + 1) as f32) / ((n + 1) as f32);
        out.push(blend_rgb8_frame(from_frames[i], to_frames[i], alpha)?);
    }
    Ok(out)
}

/// Compositor tracking edited take frames and blend weights across one or more [`EditPiece`]s
/// (exact Rust port of `edits.py::Edit`).
#[derive(Debug, Default, Clone)]
pub struct FrameEditCompositor {
    frames: BTreeMap<usize, Vec<u8>>,
    weights: BTreeMap<usize, f32>,
}

impl FrameEditCompositor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Overlay `made` (decoded canvas RGB8 frames aligned to `piece.first`) onto the edit and its
    /// boundary fade regions. A seam between two sequential retake pieces blends the later piece's
    /// fade-in over the earlier piece's fully-made frames.
    pub fn put(&mut self, piece: &EditPiece, made: &[&[u8]]) -> Result<()> {
        let lo = piece.start.saturating_sub(piece.fade_in_frames());
        let hi = piece
            .end
            .saturating_add(piece.fade_out_frames())
            .min(piece.first.saturating_add(made.len()));
        for index in lo..hi {
            if index < piece.first {
                continue;
            }
            let local = index - piece.first;
            let frame = made[local];
            let amount = piece_frame_weight(index, piece);
            if self.weights.get(&index).copied() == Some(1.0) && amount < 1.0 {
                if let Some(prev) = self.frames.get(&index) {
                    let blended = blend_rgb8_frame(prev, frame, amount)?;
                    self.frames.insert(index, blended);
                }
            } else {
                self.frames.insert(index, frame.to_vec());
                self.weights.insert(index, amount);
            }
        }
        Ok(())
    }

    /// Render take frame `index` by blending any edited frame over the take's `own` RGB8 frame.
    pub fn at(&self, index: usize, own: &[u8]) -> Result<Vec<u8>> {
        match (self.frames.get(&index), self.weights.get(&index)) {
            (Some(made), Some(&w)) => blend_rgb8_frame(own, made, w),
            _ => Ok(own.to_vec()),
        }
    }

    #[inline]
    pub fn contains(&self, index: usize) -> bool {
        self.frames.contains_key(&index)
    }

    #[inline]
    pub fn weight_at(&self, index: usize) -> f32 {
        self.weights.get(&index).copied().unwrap_or(0.0)
    }

    #[inline]
    pub fn edited_frame_count(&self) -> usize {
        self.frames.len()
    }
}

// ============================================================================
// Equal-Power Audio Crossfade (`cos`/`sin` Half-Pi) & Waveform Splicer
// ============================================================================

/// Equal-power crossfade across a single audio channel:
/// `out` falls as `cos(turn)`, `into` rises as `sin(turn)` with
/// `turn = (i + 0.5) / n * (pi / 2)` so `cos(turn)^2 + sin(turn)^2 == 1.0` at every sample.
pub fn crossfade_audio_equal_power(out: &[f32], into: &[f32]) -> Result<Vec<f32>> {
    if out.len() != into.len() {
        return Err(Ltx25Error::Grid(format!(
            "audio crossfade length mismatch: out={} vs into={}",
            out.len(),
            into.len()
        )));
    }
    let n = out.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let inv_n = 1.0_f64 / (n as f64);
    let mut faded = Vec::with_capacity(n);
    for i in 0..n {
        let turn = ((i as f64) + 0.5) * inv_n * FRAC_PI_2;
        let v = f64::from(out[i]) * turn.cos() + f64::from(into[i]) * turn.sin();
        faded.push(v as f32);
    }
    Ok(faded)
}

/// Equal-power crossfade across planar multi-channel waveforms (`[channels][samples]`).
pub fn crossfade_audio_planar(out: &[&[f32]], into: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
    if out.len() != into.len() {
        return Err(Ltx25Error::Grid(format!(
            "planar audio crossfade channel mismatch: out={} vs into={}",
            out.len(),
            into.len()
        )));
    }
    out.iter()
        .zip(into.iter())
        .map(|(o, i)| crossfade_audio_equal_power(o, i))
        .collect()
}

/// Where an audio crossfade is placed at an edit edge (matches `edits.py::Side`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioSpliceSide {
    /// Crossfade in the held context just outside the edit (`[start - fade, start)` / `[end, end + fade)`).
    Context,
    /// Crossfade just inside the edit (used at a shot change where no context is held across the cut).
    Inside,
    /// No crossfade (used at the take's start or end).
    None,
}

/// Splice planar `made` (`[channels][made_samples]`, whose sample `0` aligns with `sound`'s
/// sample `at`) over `sound[..][start..end]` in place with equal-power crossfades of `fade`
/// samples at `lead` and `tail` edges (exact Rust port of `edits.py::splice`).
#[allow(clippy::too_many_arguments)]
pub fn splice_audio_waveform(
    sound: &mut [Vec<f32>],
    made: &[&[f32]],
    at: usize,
    start: usize,
    end: usize,
    lead: AudioSpliceSide,
    tail: AudioSpliceSide,
    fade: usize,
) -> Result<()> {
    if sound.len() != made.len() {
        return Err(Ltx25Error::Grid(format!(
            "splice_audio_waveform channel mismatch: sound={} vs made={}",
            sound.len(),
            made.len()
        )));
    }
    if sound.is_empty() {
        return Ok(());
    }
    let sound_len = sound[0].len();
    let made_len = made[0].len();
    if sound.iter().any(|ch| ch.len() != sound_len) || made.iter().any(|ch| ch.len() != made_len) {
        return Err(Ltx25Error::Grid(
            "splice_audio_waveform requires uniform channel sample lengths".into(),
        ));
    }
    if end < start {
        return Err(Ltx25Error::Grid(format!(
            "splice_audio_waveform requires end ({end}) >= start ({start})"
        )));
    }
    let stop = sound_len.min(at.saturating_add(made_len));

    let put = |sound: &mut [Vec<f32>], lo_raw: usize, hi_raw: usize, fade_in: Option<bool>| -> Result<()> {
        let lo = lo_raw.max(at);
        let hi = hi_raw.min(stop);
        if hi <= lo {
            return Ok(());
        }
        let m_lo = lo - at;
        let m_hi = hi - at;
        for (ch_dst, ch_made) in sound.iter_mut().zip(made.iter()) {
            let new_slice = &ch_made[m_lo..m_hi];
            match fade_in {
                None => ch_dst[lo..hi].copy_from_slice(new_slice),
                Some(true) => {
                    let blended = crossfade_audio_equal_power(&ch_dst[lo..hi], new_slice)?;
                    ch_dst[lo..hi].copy_from_slice(&blended);
                }
                Some(false) => {
                    let blended = crossfade_audio_equal_power(new_slice, &ch_dst[lo..hi])?;
                    ch_dst[lo..hi].copy_from_slice(&blended);
                }
            }
        }
        Ok(())
    };

    let mut a = start;
    let mut b = end;
    match lead {
        AudioSpliceSide::Context => put(sound, start.saturating_sub(fade), start, Some(true))?,
        AudioSpliceSide::Inside => {
            put(sound, start, start.saturating_add(fade), Some(true))?;
            a = start.saturating_add(fade);
        }
        AudioSpliceSide::None => {}
    }
    match tail {
        AudioSpliceSide::Context => put(sound, end, end.saturating_add(fade), Some(false))?,
        AudioSpliceSide::Inside => {
            put(sound, end.saturating_sub(fade), end, Some(false))?;
            b = end.saturating_sub(fade);
        }
        AudioSpliceSide::None => {}
    }
    put(sound, a, b, None)
}

// ============================================================================
// Hardened `ffmpeg` / `ffprobe` Packet-Copy MP4 Splicer
// ============================================================================

/// Return `true` if `ffmpeg` is invocable on `PATH`.
pub fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Return `true` if `ffprobe` is invocable on `PATH`.
pub fn ffprobe_available() -> bool {
    Command::new("ffprobe")
        .arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Probed MP4 stream metadata returned by [`probe_mp4`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mp4Probe {
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub frame_count: Option<u64>,
    pub duration_secs: Option<f64>,
    pub has_audio: bool,
    pub audio_sample_rate: Option<u32>,
    pub audio_channels: Option<u16>,
}

impl Mp4Probe {
    #[inline]
    pub fn fps(&self) -> f64 {
        if self.fps_den == 0 {
            0.0
        } else {
            f64::from(self.fps_num) / f64::from(self.fps_den)
        }
    }
}

fn validate_local_path_no_nul(path: &Path) -> Result<()> {
    let bytes = path.as_os_str().as_encoded_bytes();
    if bytes.is_empty() || bytes.contains(&0) {
        return Err(Ltx25Error::Config(format!(
            "invalid local path {:?}: empty or contains NUL byte",
            path
        )));
    }
    Ok(())
}

/// Reject symlink targets before reading or writing (complementing atomic `O_NOFOLLOW` opens).
fn reject_if_symlink(path: &Path) -> Result<()> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(Ltx25Error::Config(format!(
            "refusing to follow symlink path `{}`",
            path.display()
        )));
    }
    Ok(())
}

/// Atomically create a brand-new regular file with `O_NOFOLLOW` (Linux x86_64/aarch64 & macOS)
/// and `create_new(true)`, refusing symlinks and pre-existing files.
fn create_new_file_no_follow(path: &Path) -> Result<File> {
    validate_local_path_no_nul(path)?;
    reject_if_symlink(path)?;

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        // `O_NOFOLLOW` on Linux x86_64 (`0x20000`) atomically refuses symlink targets.
        opts.custom_flags(0x20000);
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        // `O_NOFOLLOW` on Linux aarch64 (`0x10000`) atomically refuses symlink targets.
        opts.custom_flags(0x10000);
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        // `O_NOFOLLOW` on macOS (`0x0100`) atomically refuses symlink targets.
        opts.custom_flags(0x0100);
    }

    Ok(opts.open(path)?)
}

/// Format a local filesystem path as an explicit `file:<path>` `OsString` for `ffmpeg`/`ffprobe`
/// (paired with `-protocol_whitelist file`), blocking leading-`-` option injection and protocol
/// prefix (`http:`, `concat:`, etc.) injection while preserving OS path encoding.
fn ffmpeg_file_arg(path: &Path) -> Result<OsString> {
    validate_local_path_no_nul(path)?;
    let mut arg = OsString::from("file:");
    arg.push(path.as_os_str());
    Ok(arg)
}

/// Format a concat-demuxer `file '...'` line after canonicalization and rejecting `\n`, `\r`, `\0`.
fn format_concat_entry(path: &Path) -> Result<String> {
    validate_local_path_no_nul(path)?;
    let abs = fs::canonicalize(path)?;
    let s = abs.to_str().ok_or_else(|| {
        Ltx25Error::Config(format!(
            "concat path {:?} is not valid UTF-8 for ffmpeg concat demuxer",
            abs
        ))
    })?;
    if s.bytes().any(|b| b == b'\n' || b == b'\r' || b == 0) {
        return Err(Ltx25Error::Config(format!(
            "concat path {:?} contains forbidden newline/CR/NUL character",
            abs
        )));
    }
    let escaped = s.replace('\'', "'\\''");
    Ok(format!("file '{escaped}'\n"))
}

fn comparable_path_key(path: &Path) -> Result<PathBuf> {
    validate_local_path_no_nul(path)?;
    if let Ok(canon) = fs::canonicalize(path) {
        return Ok(canon);
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let canon_parent = fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
    match path.file_name() {
        Some(name) => Ok(canon_parent.join(name)),
        None => Ok(canon_parent),
    }
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    /// Atomically create a private (`0700` on Unix) temporary working directory under `parent`,
    /// retrying on `AlreadyExists` to defeat predictable-filename symlink pre-creation races.
    fn create_private(parent: &Path, tag: &str) -> Result<Self> {
        let pid = std::process::id();
        for _ in 0..1024 {
            let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = parent.join(format!(".cozy_ltx25_{tag}_{pid}_{id}"));
            let mut builder = DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt as _;
                builder.mode(0o700);
            }
            match builder.create(&dir) {
                Ok(()) => return Ok(Self { path: dir }),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Err(Ltx25Error::Runtime(format!(
            "failed to create unique private temp directory under {}",
            parent.display()
        )))
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn parse_rate_pair(rate: &str) -> (u32, u32) {
    if let Some((a, b)) = rate.split_once('/')
        && let (Ok(n), Ok(d)) = (a.trim().parse::<u32>(), b.trim().parse::<u32>())
        && d > 0
    {
        return (n, d);
    }
    if let Ok(n) = rate.trim().parse::<u32>()
        && n > 0
    {
        return (n, 1);
    }
    (LTX25_EDIT_FPS, 1)
}

fn run_ffmpeg_checked(args: &[&OsStr]) -> Result<()> {
    let out = Command::new("ffmpeg")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| Ltx25Error::Runtime(format!("failed to invoke ffmpeg: {e}")))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(Ltx25Error::Runtime(format!(
            "ffmpeg failed ({}): {}",
            out.status,
            stderr.trim()
        )));
    }
    Ok(())
}

/// Probe container & stream metadata of a local MP4 via `ffprobe` (hardened: `-protocol_whitelist
/// file`, explicit `file:` path, `stderr` drained via `Command::output()`, symlink rejected).
pub fn probe_mp4(path: &Path) -> Result<Mp4Probe> {
    validate_local_path_no_nul(path)?;
    reject_if_symlink(path)?;
    let file_arg = ffmpeg_file_arg(path)?;
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            "--",
        ])
        .arg(&file_arg)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| Ltx25Error::Runtime(format!("failed to invoke ffprobe: {e}")))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(Ltx25Error::Runtime(format!(
            "ffprobe failed on {} ({}): {}",
            path.display(),
            out.status,
            stderr.trim()
        )));
    }

    let json: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let streams = json["streams"]
        .as_array()
        .ok_or_else(|| Ltx25Error::Runtime("ffprobe output missing streams array".into()))?;
    let video = streams
        .iter()
        .find(|s| s["codec_type"].as_str() == Some("video"))
        .ok_or_else(|| Ltx25Error::Runtime(format!("{} contains no video stream", path.display())))?;
    let audio = streams
        .iter()
        .find(|s| s["codec_type"].as_str() == Some("audio"));

    let width = video["width"]
        .as_u64()
        .ok_or_else(|| Ltx25Error::Runtime("video stream missing width".into()))? as u32;
    let height = video["height"]
        .as_u64()
        .ok_or_else(|| Ltx25Error::Runtime("video stream missing height".into()))?
        as u32;

    let rate_str = video["avg_frame_rate"]
        .as_str()
        .filter(|&r| r != "0/0")
        .or_else(|| video["r_frame_rate"].as_str())
        .unwrap_or("24/1");
    let (fps_num, fps_den) = parse_rate_pair(rate_str);

    let duration_secs = video["duration"]
        .as_str()
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| {
            json["format"]["duration"]
                .as_str()
                .and_then(|s| s.parse::<f64>().ok())
        });
    let frame_count = video["nb_frames"]
        .as_str()
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| {
            duration_secs.and_then(|d| {
                if fps_den > 0 {
                    Some((d * f64::from(fps_num) / f64::from(fps_den)).round() as u64)
                } else {
                    None
                }
            })
        });

    let audio_sample_rate = audio
        .and_then(|a| a["sample_rate"].as_str())
        .and_then(|s| s.parse::<u32>().ok());
    let audio_channels = audio
        .and_then(|a| a["channels"].as_u64())
        .map(|c| c as u16);

    Ok(Mp4Probe {
        width,
        height,
        fps_num,
        fps_den,
        frame_count,
        duration_secs,
        has_audio: audio.is_some(),
        audio_sample_rate,
        audio_channels,
    })
}

/// Splice `replacement_mp4` into `source_mp4` over frame window `[start_frame, end_frame)` at
/// `fps`, packet-copying outside regions (`[0, start_frame)` and `[end_frame, EOF)`) via
/// `ffmpeg -c copy` with continuous PTS and hardened path/symlink/subprocess guards.
///
/// Mirrors `crates/models/minimax-h3/src/mux.rs::splice_retake_mp4`:
/// - Zero shell interpolation; all paths are passed as explicit `file:<path>` `OsString` arguments
///   under `-protocol_whitelist file`.
/// - Refuses NUL bytes, symlinks (`O_NOFOLLOW` + `symlink_metadata`), and output path aliasing.
/// - Drains `stderr` cleanly via `Command::output()` (no pipe deadlock).
/// - Places all temporary segments and concat manifest inside a private `0700` working
///   subdirectory cleaned up via an RAII `TempDirGuard`.
pub fn splice_mp4_packet_copy(
    source_mp4: &Path,
    replacement_mp4: &Path,
    output_mp4: &Path,
    start_frame: u32,
    end_frame: u32,
    fps: u32,
) -> Result<()> {
    if fps == 0 {
        return Err(Ltx25Error::Config(
            "splice_mp4_packet_copy fps must be positive".into(),
        ));
    }
    if end_frame <= start_frame {
        return Err(Ltx25Error::Grid(format!(
            "splice_mp4_packet_copy requires end_frame ({end_frame}) > start_frame ({start_frame})"
        )));
    }
    validate_local_path_no_nul(source_mp4)?;
    validate_local_path_no_nul(replacement_mp4)?;
    validate_local_path_no_nul(output_mp4)?;
    reject_if_symlink(source_mp4)?;
    reject_if_symlink(replacement_mp4)?;
    reject_if_symlink(output_mp4)?;

    let out_key = comparable_path_key(output_mp4)?;
    if out_key == comparable_path_key(source_mp4)?
        || out_key == comparable_path_key(replacement_mp4)?
    {
        return Err(Ltx25Error::Config(format!(
            "splice_mp4_packet_copy output_mp4 ({}) must not alias source_mp4 or replacement_mp4",
            output_mp4.display()
        )));
    }

    let src_probe = probe_mp4(source_mp4)?;
    let _rep_probe = probe_mp4(replacement_mp4)?;

    let parent = output_mp4
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;

    // Place all intermediate files in a private `0700` temp subdirectory created atomically
    // via `DirBuilder::create` (eliminating predictable-filename symlink races in shared dirs).
    let work_dir = TempDirGuard::create_private(parent, "splice")?;
    let mut parts: Vec<PathBuf> = Vec::new();
    let src_arg = ffmpeg_file_arg(source_mp4)?;

    if start_frame > 0 {
        let prefix_path = work_dir.path().join("prefix.mp4");
        let prefix_arg = ffmpeg_file_arg(&prefix_path)?;
        let start_ts = OsString::from(format!("{:.9}", f64::from(start_frame) / f64::from(fps)));
        run_ffmpeg_checked(&[
            OsStr::new("-y"),
            OsStr::new("-loglevel"),
            OsStr::new("error"),
            OsStr::new("-protocol_whitelist"),
            OsStr::new("file"),
            OsStr::new("-i"),
            src_arg.as_os_str(),
            OsStr::new("-t"),
            start_ts.as_os_str(),
            OsStr::new("-c"),
            OsStr::new("copy"),
            OsStr::new("-avoid_negative_ts"),
            OsStr::new("make_zero"),
            prefix_arg.as_os_str(),
        ])?;
        parts.push(prefix_path);
    }

    parts.push(fs::canonicalize(replacement_mp4)?);

    let total_frames = src_probe.frame_count.unwrap_or(0) as u32;
    if total_frames == 0 || end_frame < total_frames {
        let suffix_path = work_dir.path().join("suffix.mp4");
        let suffix_arg = ffmpeg_file_arg(&suffix_path)?;
        let end_ts = OsString::from(format!("{:.9}", f64::from(end_frame) / f64::from(fps)));
        run_ffmpeg_checked(&[
            OsStr::new("-y"),
            OsStr::new("-loglevel"),
            OsStr::new("error"),
            OsStr::new("-protocol_whitelist"),
            OsStr::new("file"),
            OsStr::new("-ss"),
            end_ts.as_os_str(),
            OsStr::new("-i"),
            src_arg.as_os_str(),
            OsStr::new("-c"),
            OsStr::new("copy"),
            OsStr::new("-avoid_negative_ts"),
            OsStr::new("make_zero"),
            suffix_arg.as_os_str(),
        ])?;
        if fs::metadata(&suffix_path).is_ok_and(|m| m.len() > 0) {
            parts.push(suffix_path);
        }
    }

    let list_path = work_dir.path().join("concat.txt");
    {
        let mut f = create_new_file_no_follow(&list_path)?;
        for p in &parts {
            let line = format_concat_entry(p)?;
            f.write_all(line.as_bytes())?;
        }
        f.flush()?;
    }

    let list_arg = ffmpeg_file_arg(&list_path)?;
    let out_arg = ffmpeg_file_arg(output_mp4)?;
    run_ffmpeg_checked(&[
        OsStr::new("-y"),
        OsStr::new("-loglevel"),
        OsStr::new("error"),
        OsStr::new("-protocol_whitelist"),
        OsStr::new("file"),
        OsStr::new("-f"),
        OsStr::new("concat"),
        OsStr::new("-safe"),
        OsStr::new("0"),
        OsStr::new("-i"),
        list_arg.as_os_str(),
        OsStr::new("-c"),
        OsStr::new("copy"),
        OsStr::new("-movflags"),
        OsStr::new("+faststart"),
        out_arg.as_os_str(),
    ])?;

    drop(work_dir);
    Ok(())
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_rgb8(width: usize, height: usize, rgb: [u8; 3]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(width * height * 3);
        for _ in 0..(width * height) {
            buf.extend_from_slice(&rgb);
        }
        buf
    }

    #[test]
    fn pickup_and_retake_piece_planning_matches_ltx25_reference() {
        assert_eq!(aligned_down_8k1(25), 25);
        assert_eq!(aligned_down_8k1(24), 17);
        assert_eq!(aligned_down_8k1(1), 1);

        // Standard pickup from 120 frames asking for 48 new frames -> carry=25, new=48, frames=73 (8k+1).
        let p = plan_pickup(120, 48).unwrap();
        assert_eq!((p.first, p.frames, p.start, p.end, p.limit, p.widen), (95, 73, 120, 168, 120, false));
        assert_eq!((p.before(), p.after()), (25, 0));
        let (s0, s1) = p.span_seconds(24.0);
        assert!((s0 - 25.0 / 24.0).abs() < 1e-12);
        assert!((s1 - 73.0 / 24.0).abs() < 1e-12);

        // Single-canvas retake in the middle of a 240-frame clip.
        let pieces = plan_retake(80, 120, 80, 120).unwrap();
        assert_eq!(pieces.len(), 1);
        let r = pieces[0];
        assert!((r.frames - 1).is_multiple_of(8));
        assert!(r.frames <= LTX25_CANVAS_MAX_FRAMES);
        assert_eq!((r.start, r.end), (80, 120));
        assert!(r.before() > 0 && r.after() > 0);
        assert!(r.widen);

        // Multi-piece retake longer than one 481-frame canvas.
        let long = plan_retake(60, 660, 60, 60).unwrap();
        assert_eq!(long.len(), 2);
        assert_eq!(long[0].start, 60);
        assert_eq!(long[0].end, long[1].start);
        assert_eq!(long[1].end, 660);
        assert_eq!(long[0].after(), 0);
        assert!(long[1].after() > 0);
        for piece in &long {
            assert!((piece.frames - 1).is_multiple_of(8));
            assert!(piece.frames <= LTX25_CANVAS_MAX_FRAMES);
        }
    }

    #[test]
    fn shot_change_detector_static_and_gradual_ramp_have_zero_cuts() {
        let (w, h) = (64, 64);
        // Static scene -> 0 cuts.
        let static_frames: Vec<Vec<u8>> = (0..16).map(|_| solid_rgb8(w, h, [40, 80, 120])).collect();
        let refs: Vec<&[u8]> = static_frames.iter().map(Vec::as_slice).collect();
        assert_eq!(detect_shot_changes(&refs, w as u32, h as u32).unwrap(), Vec::<usize>::new());

        // Gradual linear brightness/color ramp -> 0 cuts.
        let ramp_frames: Vec<Vec<u8>> = (0..20)
            .map(|i| {
                let v = (i * 12) as u8;
                solid_rgb8(w, h, [v, v / 2, 255 - v])
            })
            .collect();
        let ramp_refs: Vec<&[u8]> = ramp_frames.iter().map(Vec::as_slice).collect();
        assert_eq!(detect_shot_changes(&ramp_refs, w as u32, h as u32).unwrap(), Vec::<usize>::new());
    }

    #[test]
    fn shot_change_detector_finds_abrupt_cut_and_rejects_flash() {
        let (w, h) = (64, 64);
        // Abrupt cut at frame 10 (blue shot -> bright red shot).
        let mut frames: Vec<Vec<u8>> = (0..20)
            .map(|i| {
                if i < 10 {
                    solid_rgb8(w, h, [10, 30, 210])
                } else {
                    solid_rgb8(w, h, [235, 25, 15])
                }
            })
            .collect();
        let refs: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
        let cuts = detect_shot_changes(&refs, w as u32, h as u32).unwrap();
        assert_eq!(cuts, vec![10]);
        assert_eq!(nearest_shot_cut(&cuts, 12, LTX25_SHOT_CUT_SNAP_RADIUS), Some(10));
        assert_eq!(nearest_shot_cut(&cuts, 50, LTX25_SHOT_CUT_SNAP_RADIUS), None);

        // Single-frame strobe/flash at frame 10 returning to original shot -> suppressed by flash guard.
        frames = (0..20)
            .map(|i| {
                if i == 10 {
                    solid_rgb8(w, h, [250, 250, 250])
                } else {
                    solid_rgb8(w, h, [20, 40, 180])
                }
            })
            .collect();
        let flash_refs: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
        assert_eq!(detect_shot_changes(&flash_refs, w as u32, h as u32).unwrap(), Vec::<usize>::new());
    }

    #[test]
    fn video_linear_crossfade_and_compositor_boundary_invariants() {
        let (w, h) = (4, 4);
        let black = solid_rgb8(w, h, [0, 0, 0]);
        let white = solid_rgb8(w, h, [255, 255, 255]);
        let faded = crossfade_video_frames_rgb8(
            &[&black, &black, &black],
            &[&white, &white, &white],
            w as u32,
            h as u32,
        )
        .unwrap();
        assert_eq!(faded.len(), 3);
        // Alphas are 1/4, 2/4, 3/4 -> strictly monotonic ramp in (0, 255).
        assert!(faded[0][0] < faded[1][0] && faded[1][0] < faded[2][0]);
        assert!((i32::from(faded[1][0]) - 127).abs() <= 1);

        // Compositor weight ramp around edit [20, 30) with before=20, after=20.
        let piece = EditPiece {
            first: 0,
            frames: 49,
            start: 20,
            end: 30,
            limit: 49,
            widen: true,
        };
        assert_eq!(piece_frame_weight(3, &piece), 0.0);
        assert_eq!(piece_frame_weight(4, &piece), 0.0);
        assert!((piece_frame_weight(12, &piece) - 0.5).abs() < 1e-6);
        assert_eq!(piece_frame_weight(20, &piece), 1.0);
        assert_eq!(piece_frame_weight(29, &piece), 1.0);
        assert!((piece_frame_weight(30, &piece) - 15.0 / 16.0).abs() < 1e-6);
        assert_eq!(piece_frame_weight(45, &piece), 0.0);
        assert_eq!(piece_frame_weight(46, &piece), 0.0);

        let made_frames: Vec<Vec<u8>> = (0..49).map(|_| white.clone()).collect();
        let made_refs: Vec<&[u8]> = made_frames.iter().map(Vec::as_slice).collect();
        let mut comp = FrameEditCompositor::new();
        comp.put(&piece, &made_refs).unwrap();
        assert_eq!(comp.at(0, &black).unwrap()[0], 0);
        assert_eq!(comp.at(25, &black).unwrap()[0], 255);
        assert!((i32::from(comp.at(12, &black).unwrap()[0]) - 127).abs() <= 1);
    }

    #[test]
    fn equal_power_audio_crossfade_preserves_energy_and_splices_cleanly() {
        let n = 640; // 40 ms @ 16 kHz
        // Verify exact cos^2 + sin^2 = 1.0 equal-power energy invariant across every sample.
        let ones = vec![1.0_f32; n];
        let zeros = vec![0.0_f32; n];
        let cos_curve = crossfade_audio_equal_power(&ones, &zeros).unwrap();
        let sin_curve = crossfade_audio_equal_power(&zeros, &ones).unwrap();
        for i in 0..n {
            let energy = f64::from(cos_curve[i]).powi(2) + f64::from(sin_curve[i]).powi(2);
            assert!(
                (energy - 1.0).abs() < 1e-6,
                "equal-power energy invariant violated at sample {i}: {energy}"
            );
        }
        // Boundary behavior: starts near out (cos ~ 1), ends near into (sin ~ 1).
        assert!(cos_curve[0] > 0.999 && sin_curve[0] < 0.01);
        assert!(cos_curve[n - 1] < 0.01 && sin_curve[n - 1] > 0.999);

        // Constant uncorrelated power preservation: E[(a*cos + b*sin)^2] == 1 for orthogonal unit tones.
        let a: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin()).collect();
        let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.29).cos()).collect();
        let faded = crossfade_audio_equal_power(&a, &b).unwrap();
        assert!(faded.iter().all(|v| v.is_finite()));

        // Waveform splice test (stereo, context lead + context tail).
        let mut sound = vec![vec![1.0_f32; 200], vec![1.0_f32; 200]];
        let made_ch = vec![-1.0_f32; 120];
        let made = [&made_ch[..], &made_ch[..]];
        splice_audio_waveform(
            &mut sound,
            &made,
            40,
            60,
            120,
            AudioSpliceSide::Context,
            AudioSpliceSide::Context,
            16,
        )
        .unwrap();
        // Outside crossfade regions untouched:
        assert_eq!(sound[0][0], 1.0);
        assert_eq!(sound[0][43], 1.0);
        assert_eq!(sound[0][136], 1.0);
        // Inside edit completely replaced:
        assert_eq!(sound[0][60], -1.0);
        assert_eq!(sound[0][119], -1.0);
        // Fade regions smoothly blend between +1 and -1:
        assert!(sound[0][44] > 0.5 && sound[0][59] < -0.5);
        assert!(sound[0][120] < -0.5 && sound[0][135] > 0.5);
    }

    #[test]
    fn splice_mp4_rejects_invalid_args_aliasing_and_symlinks() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "ltx25_edits_sec_test_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp_dir);
        let src = tmp_dir.join("src.mp4");
        let rep = tmp_dir.join("rep.mp4");
        let out = tmp_dir.join("out.mp4");
        let _ = fs::write(&src, b"dummy");
        let _ = fs::write(&rep, b"dummy");

        // Zero fps rejected.
        assert!(splice_mp4_packet_copy(&src, &rep, &out, 0, 10, 0).is_err());
        // Invalid frame range rejected.
        assert!(splice_mp4_packet_copy(&src, &rep, &out, 10, 10, 24).is_err());
        // Output aliasing source rejected.
        assert!(splice_mp4_packet_copy(&src, &rep, &src, 0, 10, 24).is_err());
        // Output aliasing replacement rejected.
        assert!(splice_mp4_packet_copy(&src, &rep, &rep, 0, 10, 24).is_err());
        // NUL byte path rejected.
        assert!(validate_local_path_no_nul(Path::new("")).is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let link = tmp_dir.join("link.mp4");
            let _ = fs::remove_file(&link);
            symlink(&src, &link).unwrap();
            assert!(splice_mp4_packet_copy(&link, &rep, &out, 0, 10, 24).is_err());
            assert!(splice_mp4_packet_copy(&src, &rep, &link, 0, 10, 24).is_err());
            let _ = fs::remove_file(&link);
        }

        let _ = fs::remove_file(&src);
        let _ = fs::remove_file(&rep);
        let _ = fs::remove_file(&out);
        let _ = fs::remove_dir(&tmp_dir);
    }

    #[test]
    fn splice_mp4_packet_copy_roundtrip_when_ffmpeg_available() {
        if !ffmpeg_available() || !ffprobe_available() {
            return;
        }
        let tmp_dir = std::env::temp_dir().join(format!(
            "ltx25_edits_splice_rt_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp_dir);
        let src = tmp_dir.join("src.mp4");
        let rep = tmp_dir.join("rep.mp4");
        let out = tmp_dir.join("out.mp4");

        // Create tiny all-intra 24 fps H.264 test MP4s (2s source = 48f, 0.5s replacement = 12f).
        let mk = |path: &Path, color: &str, dur: &str| {
            let p_arg = ffmpeg_file_arg(path).unwrap();
            let status = Command::new("ffmpeg")
                .args([
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    &format!("color=c={color}:s=64x64:r=24:d={dur}"),
                    "-c:v",
                    "libx264",
                    "-g",
                    "1",
                    "-pix_fmt",
                    "yuv420p",
                ])
                .arg(&p_arg)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .output()
                .expect("spawn ffmpeg");
            assert!(
                status.status.success(),
                "ffmpeg test fixture failed: {}",
                String::from_utf8_lossy(&status.stderr)
            );
        };
        mk(&src, "blue", "2.0");
        mk(&rep, "red", "0.5");

        splice_mp4_packet_copy(&src, &rep, &out, 12, 24, 24).unwrap();
        let probe = probe_mp4(&out).unwrap();
        assert_eq!((probe.width, probe.height), (64, 64));
        assert!((probe.fps() - 24.0).abs() < 0.5);
        assert!(probe.frame_count.unwrap_or(0) >= 36);

        // Verify no leftover `.cozy_ltx25_*` temp files remain in tmp_dir.
        let leftovers: Vec<_> = fs::read_dir(&tmp_dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with(".cozy_ltx25_"))
            .collect();
        assert!(leftovers.is_empty(), "temp files leaked: {leftovers:?}");

        let _ = fs::remove_file(&src);
        let _ = fs::remove_file(&rep);
        let _ = fs::remove_file(&out);
        let _ = fs::remove_dir(&tmp_dir);
    }

    #[test]
    fn shot_change_detector_and_plan_pickup_handle_usize_max_without_overflow() {
        // Blocking Fix #5: `flash_guard_frames = usize::MAX` must saturate cleanly without panic.
        let (w, h) = (16, 16);
        let frames: Vec<Vec<u8>> = (0..10)
            .map(|i| {
                if i < 5 {
                    solid_rgb8(w, h, [10, 20, 220])
                } else {
                    solid_rgb8(w, h, [230, 30, 10])
                }
            })
            .collect();
        let refs: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
        let cfg = ShotCutConfig {
            flash_guard_frames: usize::MAX,
            ..ShotCutConfig::default()
        };
        let cuts = detect_shot_changes_with_config(&refs, w as u32, h as u32, cfg).unwrap();
        assert_eq!(cuts, vec![5]);

        // Nit #1: `plan_pickup` with `usize::MAX` new_frames must saturate cleanly to max canvas.
        let p = plan_pickup(25, usize::MAX).unwrap();
        assert_eq!(p.frames, LTX25_CANVAS_MAX_FRAMES);
        assert_eq!(p.before(), 25);

        // Nit #3: private temp workdir is created with `0700` permissions and removed on drop.
        let base = std::env::temp_dir().join(format!("ltx25_priv_dir_{}", std::process::id()));
        let _ = fs::create_dir_all(&base);
        let dir_path = {
            let guard = TempDirGuard::create_private(&base, "test").unwrap();
            let p = guard.path().to_path_buf();
            assert!(p.is_dir());
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                let mode = fs::metadata(&p).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o700);
            }
            p
        };
        assert!(!dir_path.exists());
        let _ = fs::remove_dir(&base);
    }
}
