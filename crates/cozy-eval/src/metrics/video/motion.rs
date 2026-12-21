//! Sparse correspondence for opt-in clips with one dominant screen-space motion.
//! The estimator never sees the expected direction. It measures the image plane,
//! so the caller must not use this to separate subject motion from a camera pan.

use std::cmp::Reverse;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen_media::{RgbImage, RoundingMode, resize_lanczos3_rgb8};

use crate::Result;
use crate::manifest::MotionDirection;

// Fixed cost per sampled frame. Keep disjoint patches so adjacent pixels on
// the same corner cannot supply multiple votes.
const SIDE: usize = 96;
const R: usize = 3;
const PATCH: usize = 2 * R + 1;
const PIXELS: usize = PATCH * PATCH;
const MAX_POINTS: usize = 32;
const MIN_SUPPORT: usize = 2;

/// Observations for one consecutive pair of sampled keyframes. Moving includes
/// diagonal matches, even when their axis is too ambiguous for a cardinal vote.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Interval {
    pub matched: usize,
    pub moving: usize,
    pub votes: BTreeMap<MotionDirection, usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Observation {
    Measured { observed: MotionDirection },
    Stationary,
    InsufficientFrames,
    InsufficientTracks,
    ConflictingMotion,
    Unavailable,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotionCheck {
    pub required: MotionDirection,
    #[serde(flatten)]
    pub observation: Observation,
    pub intervals: Vec<Interval>,
}

impl MotionCheck {
    pub(crate) fn tracked_intervals(&self) -> usize {
        self.intervals
            .iter()
            .filter(|p| p.matched >= MIN_SUPPORT)
            .count()
    }

    /// Keep the requirement if decoding fails or a run has no output.
    pub fn unavailable(required: MotionDirection) -> Self {
        Self {
            required,
            observation: Observation::Unavailable,
            intervals: Vec::new(),
        }
    }

    pub fn measure(required: MotionDirection, frames: &[RgbImage]) -> Result<Self> {
        let mut report = Self::unavailable(required);
        let Some(first) = frames.first().filter(|_| frames.len() >= 3) else {
            report.observation = Observation::InsufficientFrames;
            return Ok(report);
        };
        let (w, h) = (first.width, first.height);
        if frames.iter().any(|img| img.width != w || img.height != h) {
            return Ok(report);
        }
        let mut prev = corners(first)?;
        let mut unchanged = true;
        for frame in &frames[1..] {
            let next = corners(frame)?;
            // Reduced luma can hide a small or isoluminant movement. Only
            // call a clip stationary if all sampled RGB anchors really match.
            unchanged &= first.data == frame.data;
            report.intervals.push(correspondences(&prev, &next));
            prev = next;
        }
        report.observation = if unchanged {
            Observation::Stationary
        } else {
            dominant_direction(&report.intervals)
        };
        Ok(report)
    }
}

fn dominant_direction(pairs: &[Interval]) -> Observation {
    let mut observed = None;
    let mut support = 0;
    for pair in pairs {
        // Never bridge a cut or occlusion that broke correspondence.
        if pair.matched < MIN_SUPPORT {
            return Observation::InsufficientTracks;
        }
        if pair.moving < MIN_SUPPORT {
            continue;
        }
        // Require a supermajority of moving matches in each informative
        // interval. A stationary background is allowed.
        let Some((&direction, _)) = pair
            .votes
            .iter()
            .find(|&(_, &count)| count >= MIN_SUPPORT && 3 * count >= 2 * pair.moving)
        else {
            return Observation::ConflictingMotion;
        };
        if observed.is_some_and(|prev| prev != direction) {
            return Observation::ConflictingMotion;
        }
        observed = Some(direction);
        support += 1;
    }
    match observed {
        Some(observed) if 3 * support >= 2 * pairs.len() => Observation::Measured { observed },
        _ => Observation::InsufficientTracks,
    }
}

struct Point {
    x: usize,
    y: usize,
    patch: [u8; PIXELS],
    range: u32,
}

fn corners(img: &RgbImage) -> Result<Vec<Point>> {
    img.validate()?;
    let size = img.width.max(img.height);
    let scale = |n: usize| ((n * SIDE.min(size) + size / 2) / size).max(1);
    let (w, h) = (scale(img.width), scale(img.height));
    let rgb = resize_lanczos3_rgb8(
        &img.data,
        img.width,
        img.height,
        w,
        h,
        RoundingMode::HalfAwayFromZero,
    )?;
    let luma: Vec<u8> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .map(|&[r, g, b]| ((77 * u32::from(r) + 150 * u32::from(g) + 29 * u32::from(b)) >> 8) as u8)
        .collect();

    let mut corners = Vec::new();
    for y in R..h.saturating_sub(R) {
        for x in R..w.saturating_sub(R) {
            // det / trace bounds the weaker gradient eigenvalue from
            // below. Reject straight edges (aperture ambiguity) and weak
            // texture below an RMS gradient of 6 levels on the 8-bit grid.
            let (mut xx, mut xy, mut yy) = (0i64, 0i64, 0i64);
            for j in y - 2..=y + 2 {
                for i in x - 2..=x + 2 {
                    let k = j * w + i;
                    let dx = i64::from(luma[k + 1]) - i64::from(luma[k - 1]);
                    let dy = i64::from(luma[k + w]) - i64::from(luma[k - w]);
                    xx += dx * dx;
                    xy += dx * dy;
                    yy += dy * dy;
                }
            }
            let strength = (xx * yy - xy * xy) / (xx + yy).max(1);
            if strength >= 25 * 6 * 6 {
                corners.push((Reverse(strength), x, y));
            }
        }
    }
    corners.sort_unstable();
    let mut points: Vec<Point> = Vec::new();
    for (_, x, y) in corners {
        if points
            .iter()
            .any(|p| p.x.abs_diff(x) < PATCH && p.y.abs_diff(y) < PATCH)
        {
            continue;
        }
        let patch = std::array::from_fn(|i| luma[(y - R + i / PATCH) * w + x - R + i % PATCH]);
        let range = u32::from(patch.iter().max().unwrap() - patch.iter().min().unwrap());
        points.push(Point { x, y, patch, range });
        if points.len() == MAX_POINTS {
            break;
        }
    }
    Ok(points)
}

// Reject ambiguous repeated texture, and require mean absolute error at most
// a quarter of local contrast. Search all candidate patches in both directions.
fn best_match(p: &Point, candidates: &[Point]) -> Option<usize> {
    let (mut first, mut second) = (u32::MAX, u32::MAX);
    let mut best = None;
    for (i, candidate) in candidates.iter().enumerate() {
        let cost: u32 = p
            .patch
            .iter()
            .zip(&candidate.patch)
            .map(|(a, b)| u32::from(a.abs_diff(*b)))
            .sum();
        if cost < first {
            second = first;
            first = cost;
            best = Some(i);
        } else if cost < second {
            second = cost;
        }
    }
    let index = best?;
    let contrast = PIXELS as u32 * p.range;
    // Also require a meaningful margin on near-perfect matches.
    if first * 4 > contrast || second - first <= (first / 3).max(contrast / 32) {
        return None;
    }
    Some(index)
}

fn correspondences(from: &[Point], to: &[Point]) -> Interval {
    let mut pair = Interval::default();
    for (i, a) in from.iter().enumerate() {
        let Some(j) = best_match(a, to) else { continue };
        let b = &to[j];
        if best_match(b, from) != Some(i) {
            continue;
        }
        let (dx, dy) = (b.x.abs_diff(a.x), b.y.abs_diff(a.y));
        if dx.max(dy) > SIDE / 3 {
            continue;
        }
        pair.matched += 1;
        if dx == 0 && dy == 0 {
            continue;
        }
        pair.moving += 1;
        let direction = if dx >= 2 * dy {
            if b.x > a.x {
                MotionDirection::Right
            } else {
                MotionDirection::Left
            }
        } else if dy >= 2 * dx {
            if b.y > a.y {
                MotionDirection::Down
            } else {
                MotionDirection::Up
            }
        } else {
            continue;
        };
        *pair.votes.entry(direction).or_default() += 1;
    }
    pair
}

#[cfg(test)]
mod tests {
    use super::*;
    use MotionDirection::*;
    use Observation::*;

    fn scene(squares: &[(usize, usize, u8)]) -> RgbImage {
        let mut data = vec![0u8; 96 * 64 * 3];
        for &(x, y, v) in squares {
            for j in y..y + 14 {
                data[(j * 96 + x) * 3..(j * 96 + x + 14) * 3].fill(v);
            }
        }
        RgbImage::new(96, 64, data).unwrap()
    }

    fn observe(frames: &[RgbImage]) -> Observation {
        MotionCheck::measure(Right, frames).unwrap().observation
    }

    #[test]
    fn motion_is_measured_without_seeing_the_requested_answer() {
        for (dx, dy, observed) in [(5, 0, Right), (-5, 0, Left), (0, -4, Up), (0, 4, Down)] {
            let frames: Vec<_> = (-3..=3)
                .map(|i| scene(&[((38 + dx * i) as usize, (24 + dy * i) as usize, 200)]))
                .collect();
            let a = MotionCheck::measure(Left, &frames).unwrap();
            let b = MotionCheck::measure(Down, &frames).unwrap();
            assert_eq!(a.observation, Measured { observed });
            assert_eq!(a.observation, b.observation);
            assert_eq!(a.intervals, b.intervals);
            assert!(
                a.intervals
                    .iter()
                    .all(|p| p.votes.get(&observed).is_some_and(|&n| n >= 2))
            );
            assert_eq!(
                serde_json::from_value::<MotionCheck>(serde_json::to_value(&a).unwrap()).unwrap(),
                a
            );
        }
    }

    #[test]
    fn motion_abstains_on_repeated_patterns_cuts_and_unreliable_tracks() {
        let solid = scene(&[(8, 8, 255)]);
        let still = vec![solid.clone(); 4];
        assert_eq!(observe(&still), Stationary);
        assert_eq!(observe(&still[..2]), InsufficientFrames);
        let chroma_only: Vec<_> = (0..4)
            .map(|i| RgbImage::new(96, 64, [0, 0, i].repeat(96 * 64)).unwrap())
            .collect();
        assert_eq!(observe(&chroma_only), InsufficientTracks);
        let flat: Vec<_> = (0..4)
            .map(|i| RgbImage::new(96, 64, vec![i * 30; 96 * 64 * 3]).unwrap())
            .collect();
        assert_eq!(observe(&flat), InsufficientTracks);
        let tiled: Vec<_> = (0..5)
            .map(|i| scene(&[(8 + i, 8, 255), (53 + i, 8, 255)]))
            .collect();
        assert_eq!(observe(&tiled), InsufficientTracks);
        let cut: Vec<_> = [5, 10, 15, 60, 65, 70]
            .iter()
            .map(|&x| scene(&[(x, 8, 210)]))
            .collect();
        assert_eq!(observe(&cut), InsufficientTracks);
    }

    #[test]
    fn motion_abstains_on_directions_that_disagree_in_space_or_time() {
        let reverse: Vec<_> = [6, 12, 18, 24, 30, 24, 18]
            .iter()
            .map(|&x| scene(&[(x, 8, 250)]))
            .collect();
        assert_eq!(observe(&reverse), ConflictingMotion);
        let opposed: Vec<_> = (0..5)
            .map(|i| scene(&[(8 + i * 5, 8, 255), (68 - i * 5, 40, 110)]))
            .collect();
        assert_eq!(observe(&opposed), ConflictingMotion);
        let diagonal: Vec<_> = (0..5)
            .map(|i| scene(&[(8 + i * 5, 8 + i * 5, 255)]))
            .collect();
        assert_eq!(observe(&diagonal), ConflictingMotion);
    }
}
