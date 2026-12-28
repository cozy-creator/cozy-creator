//! Which tokens of a clip an edit changes, seen after its first step (`cr-783`).
//!
//! The model's estimate of the finished clip is laid beside the source's latents. Tokens that stay as they are can then be left out of
//! the steps that follow: the source stands in the sequence, so the model still sees every place.

use super::KeptTokens;
use crate::{Error, Result};

/// From this distance to the source on a token counts as changed, in parts of the source's own spread.
const CHANGED: f32 = 0.55;
/// It also has to lie this far over the middle token's distance, which is the estimate's own noise.
const OVER_THE_MIDDLE: f32 = 0.35;
const TIMES_THE_MIDDLE: f32 = 1.65;
/// How many tokens wider than what changes: hair, a hem, a shadow's rim.
const MARGIN: usize = 2;
/// Above this share of the clip every token is computed.
const MOST: f64 = 0.6;

/// The tokens that an edit changes, one latent frame earlier and later and [`MARGIN`] tokens wider. `estimate` and `source` hold
/// `channels` values for each token of `[frames, rows, columns]`. None: too much changes, or nothing that can be told apart.
pub fn edited_tokens(estimate: &[f32], source: &[f32], [frames, rows, columns]: [usize; 3], channels: usize) -> Result<Option<KeptTokens>> {
    let tokens = frames * rows * columns;
    if tokens == 0 || channels == 0 || estimate.len() != tokens * channels || source.len() != estimate.len() {
        return Err(Error::Config(format!(
            "{} and {} values aren't {frames} x {rows} x {columns} tokens of {channels}",
            estimate.len(),
            source.len()
        )));
    }
    let distance = distances(estimate, source, rows * columns, channels);
    if distance.iter().any(|d| !d.is_finite()) {
        return Ok(None);
    }
    let middle = *distance.clone().select_nth_unstable_by((tokens - 1) / 2, f32::total_cmp).1;
    let limit = CHANGED.max(middle + OVER_THE_MIDDLE).max(middle * TIMES_THE_MIDDLE);

    let at = |frame: usize, row: usize, column: usize| (frame * rows + row) * columns + column;
    let around = |row: usize, column: usize, by: usize| {
        (row.saturating_sub(by)..(row + by + 1).min(rows))
            .flat_map(move |r| (column.saturating_sub(by)..(column + by + 1).min(columns)).map(move |c| (r, c)))
    };
    let mut edited = vec![false; tokens];
    for frame in 0..frames {
        for (row, column) in around(0, 0, rows.max(columns)) {
            let over = |&(r, c): &(usize, usize)| distance[at(frame, r, c)] > limit;
            // A single token is the estimate's noise.
            if !over(&(row, column)) || around(row, column, 1).filter(over).count() < 3 {
                continue;
            }
            for near in frame.saturating_sub(1)..(frame + 2).min(frames) {
                for (r, c) in around(row, column, MARGIN) {
                    edited[at(near, r, c)] = true;
                }
            }
        }
    }
    let kept = KeptTokens::from_mask(&edited);
    Ok((!kept.is_empty() && kept.len() as f64 <= tokens as f64 * MOST).then_some(kept))
}

/// How far each token's estimate lies from its source, without what its whole frame has in common.
fn distances(estimate: &[f32], source: &[f32], per_frame: usize, channels: usize) -> Vec<f32> {
    let tokens = source.len() / channels;
    let mut spread = vec![0.0f64; channels];
    for (channel, spread) in spread.iter_mut().enumerate() {
        let values = || source.iter().skip(channel).step_by(channels).map(|&v| f64::from(v));
        let mean = values().sum::<f64>() / tokens as f64;
        *spread = values().map(|v| (v - mean).powi(2)).sum::<f64>() / tokens as f64;
    }
    let whole = (spread.iter().sum::<f64>() / channels as f64).sqrt();
    let per_spread: Vec<f32> = spread.iter().map(|v| (1.0 / v.sqrt().max(whole * 0.25).max(0.5)) as f32).collect();

    let mut distance = Vec::with_capacity(tokens);
    let mut column = vec![0.0f32; per_frame];
    let mut shift = vec![0.0f32; channels];
    for (estimate, source) in estimate.chunks(per_frame * channels).zip(source.chunks(per_frame * channels)) {
        for (channel, shift) in shift.iter_mut().enumerate() {
            for (token, value) in column.iter_mut().enumerate() {
                *value = estimate[token * channels + channel] - source[token * channels + channel];
            }
            column.sort_unstable_by(f32::total_cmp);
            let inner = &column[per_frame / 4..per_frame - per_frame / 4];
            *shift = (inner.iter().map(|&v| f64::from(v)).sum::<f64>() / inner.len() as f64) as f32;
        }
        for (estimate, source) in estimate.chunks(channels).zip(source.chunks(channels)) {
            let squares: f32 = (0..channels).map(|c| ((estimate[c] - source[c] - shift[c]) * per_spread[c]).powi(2)).sum();
            distance.push((squares / channels as f32).sqrt());
        }
    }
    distance
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRID: [usize; 3] = [5, 12, 16];

    /// A source, and an estimate that lies off it by a little everywhere and by much in rows 4 to 6, columns 5 to 7 of frame 2.
    fn clip() -> (Vec<f32>, Vec<f32>) {
        let noise = |i: usize, by: f32| ((i * 7919 % 1009) as f32 / 504.5 - 1.0) * by;
        let source: Vec<f32> = (0..5 * 12 * 16 * 8).map(|i| noise(i, 1.7)).collect();
        let mut estimate: Vec<f32> = source.iter().enumerate().map(|(i, v)| v + noise(i + 13, 0.3)).collect();
        for (row, column) in (4..7).flat_map(|r| (5..8).map(move |c| (r, c))) {
            let token = (2 * 12 + row) * 16 + column;
            estimate[token * 8..][..8].iter_mut().for_each(|v| *v += 3.0);
        }
        (estimate, source)
    }

    #[test]
    fn what_changes_is_kept_with_a_margin_and_a_frame_to_either_side() {
        let (mut estimate, source) = clip();
        // Noise in one token, and a frame that is a little lighter altogether, change nothing.
        estimate[8 * 3..][..8].iter_mut().for_each(|v| *v += 3.0);
        estimate[4 * 12 * 16 * 8..].iter_mut().for_each(|v| *v += 0.4);
        let kept = edited_tokens(&estimate, &source, GRID, 8).unwrap().unwrap();
        let expected: Vec<u32> = (1..4u32).flat_map(|f| (2..9u32).flat_map(move |r| (3..10u32).map(move |c| (f * 12 + r) * 16 + c))).collect();
        assert_eq!(kept.indices(), expected);
    }

    #[test]
    fn every_token_is_computed_where_nothing_or_nearly_all_changes() {
        let (estimate, source) = clip();
        assert_eq!(edited_tokens(&source, &source, GRID, 8).unwrap(), None);
        let mut much = source.clone();
        much.chunks_mut(8).enumerate().filter(|(token, _)| token % 8 < 3).for_each(|(_, t)| t.iter_mut().for_each(|v| *v += 3.0));
        assert_eq!(edited_tokens(&much, &source, GRID, 8).unwrap(), None);
        let mut broken = estimate.clone();
        broken[100] = f32::NAN;
        assert_eq!(edited_tokens(&broken, &source, GRID, 8).unwrap(), None);
        assert!(edited_tokens(&estimate, &source[8..], GRID, 8).is_err());
    }
}
