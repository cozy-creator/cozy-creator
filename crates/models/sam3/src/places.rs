//! Where things are, as numbers that the network reads. Computed here, as each step of the decoder says where it looks next.

use std::f32::consts::TAU;

use crate::config::{GRID, QUERIES, WIDTH, WINDOW};

/// Angles for the picture's tokens, `[tokens, 32]`: half of them turn with the column, half with the row. With `whole` for the layers
/// that see all of the picture, whose places are counted as in a picture of one window.
pub fn turns(whole: bool) -> [Vec<f32>; 2] {
    let (side, step) = if whole { (GRID, WINDOW as f32 / GRID as f32) } else { (WINDOW, 1.0) };
    let speeds: Vec<f32> = (0..16).map(|i| 1.0 / 10_000_f32.powf((4 * i) as f32 / 64.0)).collect();
    let angles = (0..side * side).flat_map(|token| {
        let [column, row] = [token % side, token / side].map(|at| at as f32 * step);
        speeds.iter().map(move |speed| column * speed).chain(speeds.iter().map(move |speed| row * speed)).collect::<Vec<_>>()
    });
    let (cos, sin) = angles.map(|angle| (angle.cos(), angle.sin())).unzip();
    [cos, sin]
}

/// `of` in `count` waves, a sine and a cosine by turns.
fn waves(of: f32, count: usize, into: &mut Vec<f32>) {
    for i in 0..count / 2 {
        let angle = of * TAU / 10_000_f32.powf((2 * i) as f32 / count as f32);
        into.extend([angle.sin(), angle.cos()]);
    }
}

/// The place of each token of the picture, row then column, `[GRID * GRID, WIDTH]`.
pub fn grid() -> Vec<f32> {
    let mut made = Vec::with_capacity(GRID * GRID * WIDTH);
    for token in 0..GRID * GRID {
        for at in [token / GRID, token % GRID] {
            waves((at + 1) as f32 / (GRID as f32 + 1e-6), WIDTH / 2, &mut made);
        }
    }
    made
}

/// Where the decoder's queries look: middle, width and height of a box each, as parts of the picture.
#[derive(Debug, Clone, PartialEq)]
pub struct Boxes(pub Vec<[f32; 4]>);

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Boxes {
    /// From numbers before the sigmoid, four for each box.
    pub fn first(learned: &[f32]) -> Self {
        Self(learned.chunks_exact(4).map(|b| [b[0], b[1], b[2], b[3]].map(sigmoid)).collect())
    }

    /// Moved by what a step says.
    pub fn moved(&self, by: &[f32]) -> Self {
        let back = |x: f32| (x.max(1e-3) / (1.0 - x).max(1e-3)).ln();
        Self(self.0.iter().zip(by.chunks_exact(4)).map(|(b, by)| std::array::from_fn(|i| sigmoid(back(b[i]) + by[i]))).collect())
    }

    /// Left, top, right and bottom of box `n`.
    pub fn corners(&self, n: usize) -> [f32; 4] {
        let [x, y, w, h] = self.0[n];
        [x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0]
    }

    /// `[QUERIES, 2 * WIDTH]`
    pub fn waves(&self) -> Vec<f32> {
        let mut made = Vec::with_capacity(QUERIES * 2 * WIDTH);
        for [x, y, w, h] in &self.0 {
            for of in [y, x, w, h] {
                waves(*of, WIDTH / 2, &mut made);
            }
        }
        made
    }

    /// How far each column of the picture is from a box's left and right edge, and each row from its top and bottom:
    /// `[QUERIES, GRID, 2]` twice.
    pub fn distances(&self) -> [Vec<f32>; 2] {
        [0, 1].map(|axis| {
            let of = |n: usize| {
                let corners = self.corners(n);
                (0..GRID).flat_map(move |at| [corners[axis], corners[axis + 2]].map(|edge| {
                    let far = (at as f32 / GRID as f32 - edge) * 8.0;
                    far.signum() * (far.abs() + 1.0).log2() / 3.0
                }))
            };
            (0..self.0.len()).flat_map(of).collect()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_box_that_isnt_moved_stays_and_its_edges_are_at_distance_zero() {
        let boxes = Boxes(vec![[0.5, 0.25, 0.5, 0.5]; 2]);
        let still = boxes.moved(&[0.0; 8]);
        for (a, b) in boxes.0.iter().flatten().zip(still.0.iter().flatten()) {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
        let [across, down] = boxes.distances();
        assert_eq!((across.len(), down.len()), (2 * GRID * 2, 2 * GRID * 2));
        // The left edge is at a quarter of the picture, the top at its upper edge.
        assert_eq!((across[2 * (GRID / 4)], down[0]), (0.0, 0.0));
        assert!((across[1] + (0.75_f32 * 8.0 + 1.0).log2() / 3.0).abs() < 1e-6);
    }
}
