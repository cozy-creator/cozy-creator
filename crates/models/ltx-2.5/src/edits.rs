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
use std::path::Path;

use serde::{Deserialize, Serialize};
use strassen_media::mux::{self as media_mux, AudioCrossfadePhase};

use crate::{Ltx25Error, Result};

pub use strassen_media::mux::{AudioSpliceSide, Mp4Probe, nearest_shot_cut};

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
pub const LTX25_SHOT_CUT_FLASH_GUARD_FRAMES: usize = media_mux::SHOT_CUT_FLASH_GUARD_FRAMES;

/// Default picture block-mean MAD threshold (`_PICTURE = 0.08`).
pub const LTX25_SHOT_CUT_MIN_PICTURE_MAD: f64 = media_mux::SHOT_CUT_MIN_PICTURE_MAD;
/// Default 16-bin RGB histogram total-variation threshold (`_COLOUR = 0.10`).
pub const LTX25_SHOT_CUT_MIN_COLOUR_TV: f64 = media_mux::SHOT_CUT_MIN_COLOUR_TV;
/// Default median outlier multiplier (`_OUTLIER = 4.0`).
pub const LTX25_SHOT_CUT_OUTLIER_MULT: f64 = media_mux::SHOT_CUT_OUTLIER_MULT;
/// Target long-side resolution for shot-change block-mean downsampling (`_SIDE = 64`).
pub const LTX25_SHOT_CUT_TARGET_SIDE: usize = media_mux::SHOT_CUT_TARGET_SIDE;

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
// Pure-Rust Shot-Change Detector (delegated to `strassen_media::mux`)
// ============================================================================

/// Detect shot-change frame indices (each index is the first frame opening a new shot) across
/// consecutive RGB8 frames using LTX-2.5's canonical thresholds.
pub fn detect_shot_changes(frames: &[&[u8]], width: u32, height: u32) -> Result<Vec<usize>> {
    Ok(media_mux::detect_shot_cuts(frames, width, height)?)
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

/// Linear RGB8 blend of `amount` of `made` over `own` (`own * (1 - amount) + made * amount`,
/// truncating `as u8` matching LTX-2.5 `edits.py`).
pub fn blend_rgb8_frame(own: &[u8], made: &[u8], amount: f32) -> Result<Vec<u8>> {
    Ok(media_mux::blend_rgb8_frame(own, made, amount, false)?)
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
// Equal-Power Audio Waveform Splicer (delegated to `strassen_media::mux`)
// ============================================================================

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
    Ok(media_mux::splice_audio_waveform(
        sound,
        made,
        at,
        start,
        end,
        lead,
        tail,
        fade,
        AudioCrossfadePhase::Midpoint,
    )?)
}

// ============================================================================
// Hardened `ffprobe` Metadata Reader (delegated to `strassen_media::mux`)
// ============================================================================

/// Probe container & stream metadata of a local MP4 via `ffprobe` (hardened: `-protocol_whitelist
/// file`, explicit `file:` path, `stderr` drained via `Command::output()`, symlink rejected).
pub fn probe_mp4(path: &Path) -> Result<Mp4Probe> {
    Ok(media_mux::Mp4Reader::probe(path)?)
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
    fn video_compositor_and_audio_splice_boundary_invariants() {
        let (w, h) = (4, 4);
        let black = solid_rgb8(w, h, [0, 0, 0]);
        let white = solid_rgb8(w, h, [255, 255, 255]);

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
        assert_eq!(sound[0][0], 1.0);
        assert_eq!(sound[0][43], 1.0);
        assert_eq!(sound[0][136], 1.0);
        assert_eq!(sound[0][60], -1.0);
        assert_eq!(sound[0][119], -1.0);
        assert!(sound[0][44] > 0.5 && sound[0][59] < -0.5);
        assert!(sound[0][120] < -0.5 && sound[0][135] > 0.5);

        // Empty path rejected by `probe_mp4`, and `plan_pickup` saturates cleanly on `usize::MAX`.
        assert!(probe_mp4(Path::new("")).is_err());
        let p = plan_pickup(25, usize::MAX).unwrap();
        assert_eq!(p.frames, LTX25_CANVAS_MAX_FRAMES);
        assert_eq!(p.before(), 25);
    }
}
