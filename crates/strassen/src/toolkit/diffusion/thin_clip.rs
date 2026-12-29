//! Leaves the still parts of a clip out of what a model reads (`cr-623`, `cr-685`).
//!
//! The clip is judged by its pixels, as the latents of a video encoder flicker where nothing moves. It's cut into tiles, and a tile of
//! a latent frame stays if it has changed since it was last kept, so a slow drift comes through as well.

use std::ops::Range;

use super::KeptTokens;
use crate::{Error, Result};

// The rule's numbers. They were set together for H3's mode `fast` in #6016 and never measured one by one. As a whole, at 5 s and
// 1344 × 768 (#6226): of three clips it keeps 65 % (dancers), 65 % (waves) and 55 % (a skateboarder).

/// Tokens along a tile's side. On H3's 24 × 42 tokens a tile is a third of the picture's height.
const TILE: usize = 8;
/// Every so many latent frames one stays whole, the first included.
const WHOLE_EVERY: usize = 8;
/// A tile has changed if its motion, a distance of colours from 0 to 1, is above this.
const CHANGED: f64 = 0.060_f32 as f64;
/// A tile's motion is that of this quantile of its tokens, so a quarter of them may move more.
const TILE_QUANTILE: f64 = 0.75;
/// Where the picture has more detail than `FLAT`, motion counts up to `MOST_WEIGHT` times.
const FLAT: f64 = 0.05_f32 as f64;
const DETAIL_WEIGHT: f64 = 1.2_f32 as f64;
const MOST_WEIGHT: f64 = 2.0;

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
    fn tokens(&self) -> usize {
        self.rows * self.columns * self.encoded_from.len()
    }
}

/// The fewest and the most tokens that [`thin_clip`] keeps, whatever the clip shows, unless the frames kept whole are already more.
pub fn thin_clip_range(grid: &ClipGrid) -> (usize, usize) {
    let all = grid.tokens();
    (all.div_ceil(5), (all * 13).div_ceil(20))
}

/// The tokens to read of a clip. `rgb` holds its frames, `width` × `height` pixels of three bytes, as they went into the encoder.
pub fn thin_clip(grid: &ClipGrid, rgb: &[u8], width: usize, height: usize) -> Result<KeptTokens> {
    let ClipGrid { rows, columns, encoded_from } = *grid;
    let frame_bytes = width * height * 3;
    let frames = rgb.len().checked_div(frame_bytes).unwrap_or(0);
    if rows == 0 || columns == 0 || height < 2 * rows || width < 2 * columns || rgb.len() != frames * frame_bytes {
        return Err(Error::Config(format!(
            "{} bytes of a clip of {width} x {height} don't fit {rows} x {columns} tokens",
            rgb.len()
        )));
    }
    if let Some(range) = encoded_from.iter().find(|range| range.is_empty() || range.end > frames) {
        return Err(Error::Config(format!("a latent frame of the frames {range:?}, but the clip has {frames}")));
    }

    struct Judged {
        motion: f64,
        kept: bool,
        tokens: Vec<usize>,
    }
    let per_frame = rows * columns;
    let mut keep = vec![false; grid.tokens()];
    let mut last_kept = Vec::new();
    let mut judged: Vec<Judged> = Vec::new();
    for (at, frames) in encoded_from.iter().enumerate() {
        let first = at * per_frame;
        let looks = looks(grid, &rgb[frames.start * frame_bytes..frames.end * frame_bytes], width, height);
        if at % WHOLE_EVERY == 0 {
            keep[first..first + per_frame].fill(true);
            last_kept = looks;
            continue;
        }
        for top in (0..rows).step_by(TILE) {
            for left in (0..columns).step_by(TILE) {
                let across = left..(left + TILE).min(columns);
                let tile: Vec<usize> = (top..(top + TILE).min(rows))
                    .flat_map(|row| across.clone().map(move |column| row * columns + column))
                    .collect();
                let mut motions: Vec<f64> = tile.iter().map(|&token| looks[token].motion_since(&last_kept[token])).collect();
                let quantile = ((motions.len() - 1) as f64 * TILE_QUANTILE).round() as usize;
                let motion = *motions.select_nth_unstable_by(quantile, f64::total_cmp).1;
                let kept = motion > CHANGED;
                if kept {
                    for &token in &tile {
                        keep[first + token] = true;
                        last_kept[token] = looks[token];
                    }
                }
                judged.push(Judged { motion, kept, tokens: tile.iter().map(|token| first + token).collect() });
            }
        }
    }

    // The stillest tiles first, of equal ones the later first.
    let (fewest, most) = thin_clip_range(grid);
    let mut kept = keep.iter().filter(|&&kept| kept).count();
    judged.reverse();
    judged.sort_by(|a, b| a.motion.total_cmp(&b.motion));
    for tile in judged.iter().filter(|tile| tile.kept) {
        if kept <= most {
            break;
        }
        if kept - tile.tokens.len() >= fewest {
            tile.tokens.iter().for_each(|&token| keep[token] = false);
            kept -= tile.tokens.len();
        }
    }
    for tile in judged.iter().rev().filter(|tile| !tile.kept) {
        if kept >= fewest {
            break;
        }
        tile.tokens.iter().for_each(|&token| keep[token] = true);
        kept += tile.tokens.len();
    }
    Ok(KeptTokens::from_mask(&keep))
}

type Colour = [f32; 3];

/// What a clip shows where one token lies, during one latent frame.
#[derive(Clone, Copy)]
struct Look {
    /// The mean colour of the token's four quarters, from 0 to 1.
    quarters: [Colour; 4],
    /// How far a quarter gets from its colour within the latent frame, so that a blink counts as well.
    moved: f64,
    /// The strongest contrast within the token and to its neighbours.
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

/// How each token of a latent frame looks, by the frames it was encoded from.
fn looks(grid: &ClipGrid, rgb: &[u8], width: usize, height: usize) -> Vec<Look> {
    let (rows, columns) = (grid.rows, grid.columns);
    // Each half of a token's side, and the step that takes about four samples of it.
    let halves = |pixels: usize, tokens: usize| -> Vec<[(Range<usize>, usize); 2]> {
        (0..tokens)
            .map(|token| {
                let (from, to) = (token * pixels / tokens, (token + 1) * pixels / tokens);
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

    const TOKEN: usize = 8;

    /// A clip of `frames` frames in which token `(row, column)` has one grey, or a check of `grey` and white where `checked`.
    fn clip(frames: usize, rows: usize, columns: usize, grey: impl Fn(usize, usize, usize) -> u8, checked: bool) -> Vec<u8> {
        let mut rgb = Vec::with_capacity(frames * rows * columns * TOKEN * TOKEN * 3);
        for frame in 0..frames {
            for y in 0..rows * TOKEN {
                for x in 0..columns * TOKEN {
                    let light = checked && (y / 4 + x / 4) % 2 == 1;
                    rgb.extend([if light { 255 } else { grey(frame, y / TOKEN, x / TOKEN) }; 3]);
                }
            }
        }
        rgb
    }

    fn one_by_one(frames: usize) -> Vec<Range<usize>> {
        (0..frames).map(|at| at..at + 1).collect()
    }

    fn thinned(rgb: &[u8], rows: usize, columns: usize, encoded_from: &[Range<usize>]) -> KeptTokens {
        thin_clip(&ClipGrid { rows, columns, encoded_from }, rgb, columns * TOKEN, rows * TOKEN).unwrap()
    }

    #[test]
    fn a_tile_stays_where_something_moves_or_drifts() {
        // Two tiles beside each other in 10 frames. The left one never changes; in the right one a corner of 5 × 5 tokens moves.
        let encoded_from = one_by_one(10);
        let moves = |frame: usize, row: usize, column: usize| if row < 5 && column >= 11 { 100 + 60 * (frame % 2) as u8 } else { 100 };
        let kept = thinned(&clip(10, 8, 16, moves, false), 8, 16, &encoded_from);
        let expected: Vec<u32> = (0..10 * 8 * 16)
            .filter(|token| matches!(token / 128, 0 | 8) || token % 16 >= 8)
            .collect();
        assert_eq!(kept.indices(), expected);

        // A drift of 6 of 255 a frame stays below the threshold from frame to frame, but not since the last kept one.
        let drifts = |frame: usize, _: usize, column: usize| if column >= 8 { 60 + 6 * frame as u8 } else { 60 };
        let kept = thinned(&clip(8, 8, 16, drifts, false), 8, 16, &one_by_one(8));
        let of_the_right: Vec<u32> = kept.indices().iter().filter(|&token| token % 128 == 8).map(|token| token / 128).collect();
        assert_eq!(of_the_right, [0, 3, 6]);
    }

    #[test]
    fn what_moves_and_is_back_within_one_latent_frame_counts() {
        // Frame 3 of 1..5 flashes. Its mean over the latent frame would pass for still.
        let flash = |frame: usize, _: usize, column: usize| if frame == 3 && column < 8 { 130 } else { 100 };
        let kept = thinned(&clip(5, 8, 32, flash, false), 8, 32, &[0..1, 1..5]);
        assert_eq!(kept.len(), 8 * 32 + 8 * 8);
        assert_eq!(kept.indices()[8 * 32..8 * 32 + 9], [256, 257, 258, 259, 260, 261, 262, 263, 288]);
    }

    #[test]
    fn a_still_clip_keeps_its_fewest_and_wrong_sizes_are_refused() {
        let encoded_from = one_by_one(16);
        let grid = ClipGrid { rows: 16, columns: 16, encoded_from: &encoded_from };
        let rgb = clip(16, 16, 16, |_, _, _| 90, true);
        let kept = thin_clip(&grid, &rgb, 128, 128).unwrap();
        // Whole tiles, so it may be a few more than the fewest.
        assert!((thin_clip_range(&grid).0..thin_clip_range(&grid).0 + 64).contains(&kept.len()), "{}", kept.len());

        assert!(thin_clip(&grid, &rgb[3..], 128, 128).is_err());
        assert!(thin_clip(&grid, &rgb, 128, 0).is_err());
        assert!(thin_clip(&ClipGrid { encoded_from: &[0..1, 9..17], ..grid }, &rgb, 128, 128).is_err());
        assert!(thin_clip(&ClipGrid { encoded_from: &[0..1, 1..1], ..grid }, &rgb, 128, 128).is_err());
    }
}
