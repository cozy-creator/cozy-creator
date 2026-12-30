//! Leaves the still parts of a clip out of what a model reads (`cr-623`, `cr-685`, `cr-746`).
//!
//! The clip is judged by its pixels, as the latents of a video encoder flicker where nothing moves. It's cut into tiles, and a tile of
//! a latent frame stays if it has changed since it was last kept, so a slow drift comes through as well. How much stays depends on the
//! clip alone: one in which everything moves is read whole. Only a clip in which hardly anything moves is filled up, to about a fifth.
//!
//! Judged on H3's edits in its mode `standard` (eight clips, three seeds, 5 s at 1344 × 768, 27 December 2026): it keeps 31 to 87 % of a clip, 68 % on
//! average, and a video takes 19 % less time. What it costs: things at rest vanish or are invented more often than if the whole clip is
//! read, which a blind judge preferred in 14 of 24 pairs and this in 2. So it's for modes that put speed first. Another model has to be
//! judged by itself.
//!
//! Leaving out whole latent frames at an even spacing, as PCRG does for edits (arXiv 2611.22717, 60 %), was judged beside it and isn't
//! here: in 12 of 24 videos the start nearly stood still.

use std::ops::Range;

use super::KeptTokens;
use crate::{Error, Result};

// The numbers were judged together, as above; none was measured by itself.

/// A tile has changed if its motion, a distance of colours from 0 to 1, is above this: 11 of 255.
const CHANGED: f64 = 0.045_f32 as f64;
/// A tile's motion is that of this quantile of its samples, so a fifth of them may move more.
const TILE_QUANTILE: f64 = 0.80_f32 as f64;
/// Where the picture has more detail than `FLAT`, motion counts up to `MOST_WEIGHT` times.
const FLAT: f64 = 0.04_f32 as f64;
const DETAIL_WEIGHT: f64 = 1.5;
const MOST_WEIGHT: f64 = 2.5;
/// A tile's side is the picture's shorter one divided by this, so that a clip is judged alike at every size: 8 of H3's 24 tokens.
const TILES_ACROSS: usize = 3;
/// At least so many samples along a tile's side: where it has fewer tokens, each is sampled several times. So the same share of a tile
/// decides at every size.
const TILE_SAMPLES: usize = 8;
/// A latent frame stays whole if it begins at least so many frames after the last whole one. That's a little over a second, and every
/// 8th latent frame on H3, where one is 3.4 frames; on other models one is 8.
const WHOLE_EVERY: usize = 26;
/// Beside its last frame a clip keeps at least one in so many of its tokens. At 17 % trucks
/// far away drove the wrong way in two of four edits of a still street by H3, at 20 % in none.
const FEWEST: usize = 5;

/// The tokens of a clip.
#[derive(Debug, Clone, Copy)]
pub struct ClipGrid<'a> {
    /// The tokens of one latent frame, from top to bottom and from left to right.
    pub rows: usize,
    pub columns: usize,
    /// The frames of the clip that each latent frame was encoded from.
    pub encoded_from: &'a [Range<usize>],
}

impl ClipGrid<'_> {
    /// Which latent frames stay whole: the first, the last and some between.
    fn whole(&self) -> Vec<bool> {
        let mut last = None;
        (self.encoded_from.iter().enumerate())
            .map(|(at, frames)| {
                let whole = at + 1 == self.encoded_from.len() || last.is_none_or(|last| frames.start >= last + WHOLE_EVERY);
                if whole {
                    last = Some(frames.start);
                }
                whole
            })
            .collect()
    }

    /// What a clip is filled up to if less of it has changed.
    fn fewest(&self) -> usize {
        let per_frame = self.rows * self.columns;
        let all = per_frame * self.encoded_from.len();
        (per_frame + all.div_ceil(FEWEST)).min(all)
    }
}

/// The fewest and the most tokens that [`thin_clip`] keeps: those of a clip that stands still, and all of it.
pub fn thin_clip_range(grid: &ClipGrid) -> (usize, usize) {
    let whole = grid.whole();
    let per_frame = grid.rows * grid.columns;
    let in_whole_frames = whole.iter().filter(|&&whole| whole).count() * per_frame;
    (in_whole_frames.max(grid.fewest()), whole.len() * per_frame)
}

/// The tokens to read of a clip. `rgb` holds its frames, `width` × `height` pixels of three bytes, as they went into the encoder.
pub fn thin_clip(grid: &ClipGrid, rgb: &[u8], width: usize, height: usize) -> Result<KeptTokens> {
    let ClipGrid { rows, columns, encoded_from } = *grid;
    let frame_bytes = width * height * 3;
    let frames = rgb.len().checked_div(frame_bytes).unwrap_or(0);
    let tile = rows.min(columns).div_ceil(TILES_ACROSS);
    // Samples along a token's side.
    let fine = TILE_SAMPLES.div_ceil(tile.max(1));
    if tile == 0 || height < 2 * rows * fine || width < 2 * columns * fine || rgb.len() != frames * frame_bytes {
        return Err(Error::Config(format!(
            "{} bytes of a clip of {width} x {height} don't fit {rows} x {columns} tokens",
            rgb.len()
        )));
    }
    if let Some(range) = encoded_from.iter().find(|range| range.is_empty() || range.end > frames) {
        return Err(Error::Config(format!("a latent frame of the frames {range:?}, but the clip has {frames}")));
    }

    let per_frame = rows * columns;
    let mut keep = vec![false; per_frame * encoded_from.len()];
    let mut last_kept = Vec::new();
    let mut left_out: Vec<(f64, Vec<usize>)> = Vec::new();
    for (at, (frames, whole)) in encoded_from.iter().zip(grid.whole()).enumerate() {
        let kept = &mut keep[at * per_frame..][..per_frame];
        let looks = looks(rows * fine, columns * fine, &rgb[frames.start * frame_bytes..frames.end * frame_bytes], width, height);
        if whole {
            kept.fill(true);
            last_kept = looks;
            continue;
        }
        for top in (0..rows).step_by(tile) {
            for left in (0..columns).step_by(tile) {
                let (down, across) = (top..(top + tile).min(rows), left..(left + tile).min(columns));
                let samples: Vec<usize> = (down.start * fine..down.end * fine)
                    .flat_map(|y| (across.start * fine..across.end * fine).map(move |x| y * columns * fine + x))
                    .collect();
                let mut motions: Vec<f64> = samples.iter().map(|&sample| looks[sample].motion_since(&last_kept[sample])).collect();
                let quantile = ((motions.len() - 1) as f64 * TILE_QUANTILE).round() as usize;
                let motion = *motions.select_nth_unstable_by(quantile, f64::total_cmp).1;
                if motion > CHANGED {
                    down.for_each(|row| kept[row * columns..][across.clone()].fill(true));
                    samples.iter().for_each(|&sample| last_kept[sample] = looks[sample]);
                } else {
                    let first = at * per_frame;
                    left_out.push((motion, down.flat_map(|row| across.clone().map(move |column| first + row * columns + column)).collect()));
                }
            }
        }
    }
    // What moves most comes back first, of equal tiles the earlier.
    left_out.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut kept = keep.iter().filter(|&&kept| kept).count();
    for (_, tile) in left_out {
        if kept >= grid.fewest() {
            break;
        }
        kept += tile.len();
        tile.into_iter().for_each(|token| keep[token] = true);
    }
    Ok(KeptTokens::from_mask(&keep))
}

type Colour = [f32; 3];

/// What a clip shows where one sample lies, a token or a part of one, during one latent frame.
#[derive(Clone, Copy)]
struct Look {
    /// The mean colour of its four quarters, from 0 to 1.
    quarters: [Colour; 4],
    /// How far a quarter gets from its colour within the latent frame, so that a blink counts as well.
    moved: f64,
    /// The strongest contrast within it and to its neighbours.
    detail: f64,
}

impl Look {
    fn motion_since(&self, last: &Look) -> f64 {
        let moved = (self.quarters.iter().zip(&last.quarters)).map(|(a, b)| distance(*a, *b)).fold(self.moved, f64::max);
        let detail = ((self.detail.max(last.detail) - FLAT) / 0.10).max(0.0);
        moved * (1.0 + DETAIL_WEIGHT * detail).min(MOST_WEIGHT)
    }
}

/// From 0 to 1.
fn distance(a: Colour, b: Colour) -> f64 {
    let [red, green, blue] = [0, 1, 2].map(|i| f64::from(a[i]) - f64::from(b[i]));
    ((red * red + green * green + blue * blue) / 3.0).sqrt()
}

/// How a latent frame looks in `rows` × `columns` samples, by the frames it was encoded from.
fn looks(rows: usize, columns: usize, rgb: &[u8], width: usize, height: usize) -> Vec<Look> {
    // Each half of a sample's side, and the step that takes about four pixels of it.
    let halves = |pixels: usize, samples: usize| -> Vec<[(Range<usize>, usize); 2]> {
        (0..samples)
            .map(|sample| {
                let (from, to) = (sample * pixels / samples, (sample + 1) * pixels / samples);
                let middle = (from + to) / 2;
                [from..middle, middle..to].map(|half| { let step = (half.len() / 4).max(1); (half, step) })
            })
            .collect()
    };
    let (down, across) = (halves(height, rows), halves(width, columns));
    let frames = rgb.chunks_exact(width * height * 3);
    let share = 1.0 / frames.len() as f64;

    let mut looks = Vec::with_capacity(rows * columns);
    let mut means: Vec<Colour> = Vec::with_capacity(rows * columns);
    for ys in &down {
        for xs in &across {
            let mut sums = [[0.0_f64; 3]; 4];
            let (mut first, mut before) = ([[0.0_f32; 3]; 4], [[0.0_f32; 3]; 4]);
            let (mut moved, mut roughness) = (0.0_f32, 0.0_f64);
            for (at, frame) in frames.clone().enumerate() {
                let mut now = [[0.0_f32; 3]; 4];
                let mut roughest = 0.0_f64;
                for quarter in 0..4 {
                    let ((ys, down_step), (xs, across_step)) = (&ys[quarter / 2], &xs[quarter % 2]);
                    let (mean, spread) = mean_and_spread(frame, width, ys.clone().step_by(*down_step), xs.clone().step_by(*across_step));
                    now[quarter] = mean.map(|channel| channel as f32);
                    for (sum, channel) in sums[quarter].iter_mut().zip(mean) {
                        *sum += channel;
                    }
                    roughest = roughest.max(spread);
                }
                roughness += roughest;
                if at == 0 {
                    first = now;
                } else {
                    for quarter in 0..4 {
                        let away = distance(now[quarter], first[quarter]).max(distance(now[quarter], before[quarter]));
                        moved = f64::from(moved).max(away) as f32;
                    }
                }
                before = now;
            }
            let means_of = sums.map(|sum| sum.map(|channel| channel * share));
            let quarters = means_of.map(|mean| mean.map(|channel| channel as f32));
            let mut detail = roughness * share;
            for a in 0..4 {
                for b in a + 1..4 {
                    detail = detail.max(distance(quarters[a], quarters[b]));
                }
            }
            means.push([0, 1, 2].map(|i| ((means_of[0][i] + means_of[1][i] + means_of[2][i] + means_of[3][i]) * 0.25) as f32));
            looks.push(Look { quarters, moved: f64::from(moved), detail });
        }
    }
    for row in 0..rows {
        for column in 0..columns {
            let token = row * columns + column;
            let right = (column + 1 < columns).then_some(token + 1);
            let below = (row + 1 < rows).then_some(token + columns);
            for neighbour in [right, below].into_iter().flatten() {
                let edge = distance(means[token], means[neighbour]);
                looks[token].detail = looks[token].detail.max(edge);
                looks[neighbour].detail = looks[neighbour].detail.max(edge);
            }
        }
    }
    for look in &mut looks {
        look.detail = f64::from(look.detail.min(1.0) as f32);
    }
    looks
}

/// The mean colour of some pixels, and how much they differ from it.
fn mean_and_spread(
    frame: &[u8],
    width: usize,
    ys: impl Iterator<Item = usize>,
    xs: impl Iterator<Item = usize> + Clone,
) -> ([f64; 3], f64) {
    let (mut sums, mut squares, mut count) = ([0_u64; 3], 0_u64, 0_u64);
    for y in ys {
        for x in xs.clone() {
            let pixel = &frame[(y * width + x) * 3..][..3];
            for (sum, &value) in sums.iter_mut().zip(pixel) {
                *sum += u64::from(value);
                squares += u64::from(value) * u64::from(value);
            }
            count += 1;
        }
    }
    const BYTE: f64 = 1.0 / 255.0;
    const BYTE_SQUARED: f64 = 1.0 / (255.0 * 255.0);
    let share = 1.0 / count as f64;
    let mean = sums.map(|sum| sum as f64 * share * BYTE);
    let square = squares as f64 * share * BYTE_SQUARED;
    let variance = (square - (mean[0] * mean[0] + mean[1] * mean[1] + mean[2] * mean[2])) / 3.0;
    (mean, variance.max(0.0).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A clip of 24 × 48 squares of 8 pixels, each in the grey that `grey` gives for its frame, row and column.
    fn clip(frames: usize, grey: impl Fn(usize, usize, usize) -> u8) -> Vec<u8> {
        let at = |i: usize| (i / (192 * 384), i / 384 % 192 / 8, i % 384 / 8);
        (0..frames * 192 * 384).map(at).flat_map(|(frame, row, column)| [grey(frame, row, column); 3]).collect()
    }

    fn one_by_one(frames: usize) -> Vec<Range<usize>> {
        (0..frames).map(|at| at..at + 1).collect()
    }

    fn thinned(rgb: &[u8], rows: usize, columns: usize, encoded_from: &[Range<usize>]) -> KeptTokens {
        thin_clip(&ClipGrid { rows, columns, encoded_from }, rgb, 384, 192).unwrap()
    }

    /// The tokens kept of each latent frame.
    fn of_each(kept: &KeptTokens, per_frame: usize) -> Vec<usize> {
        (0..kept.of() / per_frame).map(|at| kept.indices().iter().filter(|&&token| token as usize / per_frame == at).count()).collect()
    }

    #[test]
    fn only_a_tile_in_which_something_moves_stays() {
        // In each of three tiles of 8 × 8 tokens a corner of 5 × 5 moves; the first and the last frame are whole.
        let moves = |frame: usize, row: usize, column: usize| if row < 5 && (8..32).contains(&column) && column % 8 >= 3 { 100 + 60 * (frame % 2) as u8 } else { 100 };
        let kept = thinned(&clip(10, moves), 24, 48, &one_by_one(10));
        let expected: Vec<u32> = (0..10 * 24 * 48)
            .filter(|token| matches!(token / 1152, 0 | 9) || token % 1152 < 8 * 48 && (8..32).contains(&(token % 48)))
            .collect();
        assert_eq!(kept.indices(), expected);
    }

    #[test]
    fn a_drift_and_what_is_back_at_once_count() {
        // 6 of 255 a frame stay below the threshold from frame to frame, but not since the last kept one.
        let kept = thinned(&clip(8, |frame, _, _| 60 + 6 * frame as u8), 24, 48, &one_by_one(8));
        assert_eq!(of_each(&kept, 1152), [1152, 0, 1152, 0, 1152, 0, 1152, 1152]);
        // Frame 3 of 1..5 flashes in one tile. Its mean over the latent frame would pass for still.
        let flash = |frame: usize, row: usize, column: usize| if frame == 3 && row < 8 && column < 8 { 130 } else { 100 };
        assert_eq!(of_each(&thinned(&clip(6, flash), 24, 48, &[0..1, 1..5, 5..6]), 1152), [1152, 64, 1152]);
    }

    #[test]
    fn how_much_stays_is_the_clips_alone() {
        let encoded_from = one_by_one(60);
        let (fewest, most) = thin_clip_range(&ClipGrid { rows: 24, columns: 48, encoded_from: &encoded_from });
        // Beside the last frame a fifth, which is more than the whole frames 0, 26, 52 and the last.
        assert_eq!((fewest, most), (1152 + 12 * 1152, 60 * 1152));
        assert_eq!(thinned(&clip(60, |_, _, _| 90), 24, 48, &encoded_from).len(), fewest);
        assert!(thinned(&clip(60, |frame, _, _| 60 + 60 * (frame % 2) as u8), 24, 48, &encoded_from).is_all());
    }

    #[test]
    fn a_still_clip_is_filled_up_with_what_moves_most() {
        // One tile changes by 8 of 255 with each frame, too little to count.
        let moves = |frame: usize, row: usize, column: usize| if row >= 16 && column >= 40 { 100 + 8 * (frame % 2) as u8 } else { 100 };
        let kept = thinned(&clip(10, moves), 24, 48, &one_by_one(10));
        assert_eq!(kept.len(), 1152 + 10 * 1152 / 5);
        // Frames 1, 3, 5 and 7 differ from the whole one before them; the rest is filled from the clip's start.
        assert_eq!(of_each(&kept, 1152), [1152, 15 * 64, 0, 64, 0, 64, 0, 64, 0, 1152]);
        let lowest_right = |frame: u32| kept.indices().contains(&(frame * 1152 + 23 * 48 + 47));
        assert!([1, 3, 5, 7].into_iter().all(lowest_right));
    }

    #[test]
    fn whole_frames_follow_the_clips_time_not_the_models_latent_frames() {
        let whole = |encoded_from: &[Range<usize>]| -> Vec<usize> {
            let whole = ClipGrid { rows: 1, columns: 1, encoded_from }.whole();
            (0..whole.len()).filter(|&at| whole[at]).collect()
        };
        // H3: 17 frames are 5 latent ones of 1, 4, 4, 4 and 4.
        let h3: Vec<Range<usize>> = (0..37).map(|at| (at / 5 * 17, at % 5)).map(|(from, at)| if at == 0 { from..from + 1 } else { from + at * 4 - 3..from + at * 4 + 1 }).collect();
        assert_eq!(whole(&h3), [0, 8, 16, 24, 32, 36]);
        // One frame, then 8 each.
        let of_8: Vec<Range<usize>> = (0..16).map(|at| if at == 0 { 0..1 } else { at * 8 - 7..at * 8 + 1 }).collect();
        assert_eq!(whole(&of_8), [0, 5, 9, 13, 15]);
    }

    #[test]
    fn a_small_grid_is_judged_by_the_same_share_of_a_tile() {
        // 8 × 16 tokens of 24 pixels: tiles of 3 × 3. Two of nine tokens move, more than a fifth of the tile, then one, which is less.
        let moves = |tokens: usize| move |frame: usize, row: usize, column: usize| if frame == 1 && row < 3 && column < 3 * tokens { 200 } else { 100 };
        assert_eq!(of_each(&thinned(&clip(3, moves(2)), 8, 16, &one_by_one(3)), 128), [128, 9, 128]);
        assert_eq!(of_each(&thinned(&clip(3, moves(1)), 8, 16, &one_by_one(3)), 128), [128, 0, 128]);
    }

    #[test]
    fn wrong_sizes_are_refused() {
        let encoded_from = one_by_one(4);
        let grid = ClipGrid { rows: 24, columns: 48, encoded_from: &encoded_from };
        let rgb = clip(4, |_, _, _| 90);
        assert!(thin_clip(&grid, &rgb, 384, 192).is_ok());
        assert!(thin_clip(&grid, &rgb[3..], 384, 192).is_err());
        assert!(thin_clip(&grid, &rgb, 384, 0).is_err());
        assert!(thin_clip(&ClipGrid { rows: 0, ..grid }, &rgb, 384, 192).is_err());
        assert!(thin_clip(&ClipGrid { encoded_from: &[0..1, 1..5], ..grid }, &rgb, 384, 192).is_err());
        assert!(thin_clip(&ClipGrid { encoded_from: &[0..1, 1..1], ..grid }, &rgb, 384, 192).is_err());
    }
}
