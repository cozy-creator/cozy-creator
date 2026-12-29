//! Whether a model painted the part it added to a picture, or left it as it was given (cr-637).
//!
//! A model that extends a picture gets it on a canvas whose added part is filled up: with white, or with the original's edge stretched
//! outward. Sometimes that filling is what comes out. Whether objects meet at the edge isn't judged here.

use crate::edit_preserve::{SourceImage, place_of_original};
use crate::image::rgba8_to_rgb8;
use crate::resize::{RoundingMode, resize_bilinear_rgb8};
use crate::{MediaError, Result};

/// Both pictures are compared with about this many pixels, in blocks of [`BLOCK`] by [`BLOCK`].
const LOOKED_AT: f64 = 1024.0 * 1024.0;
const BLOCK: usize = 48;
/// Beside the edge the original goes over into what was added.
const SOFT: usize = 6;
/// From this share of an added side on, the filling still stands. On 180 pictures it was at least 0.57 where a side hadn't been painted (a sea
/// whose sides were stripes in part), and at most 0.32 elsewhere (shelves on a white wall).
const STANDS: f32 = 0.45;

/// The mean of each colour, and how far the values lie from it.
fn mean_and_spread(values: impl Fn(usize, usize) -> f32) -> ([f32; 3], f32) {
    const PIXELS: usize = BLOCK * BLOCK;
    let mean: [f32; 3] = std::array::from_fn(|c| (0..PIXELS).map(|i| values(i, c)).sum::<f32>() / PIXELS as f32);
    let spread: f32 = (0..PIXELS).map(|i| (0..3).map(|c| (values(i, c) - mean[c]).powi(2)).sum::<f32>()).sum();
    (mean, (spread / (3 * PIXELS) as f32).sqrt())
}

fn size(mean: [f32; 3]) -> f32 {
    mean.iter().map(|v| v.abs()).sum::<f32>() / 3.0
}

/// The largest share of an added side in which `rgb` is still what `canvas` had there. Where the filling looks like what lies next to it
/// anyway, nothing can be told, and nothing counts.
fn unpainted(rgb: &[u8], canvas: &SourceImage, mask: &[u8]) -> Result<f32> {
    let (width, height) = (canvas.width, canvas.height);
    if mask.len() != width * height || rgb.len() != mask.len() * 3 {
        return Err(MediaError::Geometry(format!("{width}x{height} canvas, {} mask and {} RGB bytes", mask.len(), rgb.len())));
    }
    let Some(place) = place_of_original(mask, width) else { return Ok(0.0) };
    let k = (LOOKED_AT / (width as f64 * height as f64)).sqrt().min(1.0);
    let small = |v: usize| (v as f64 * k).round() as usize;
    let (sw, sh) = (small(width).max(1), small(height).max(1));
    let shrink = |from: &[u8]| resize_bilinear_rgb8(from, width, height, sw, sh, RoundingMode::HalfAwayFromZero);
    let made = shrink(rgb)?;
    let given = if canvas.channels == 4 { shrink(&rgba8_to_rgb8(&canvas.pixels))? } else { shrink(&canvas.pixels)? };
    let [left, top, right, bottom] = place.map(small);
    if right < left + 2 * SOFT || bottom < top + 2 * SOFT {
        return Ok(0.0);
    }
    let at = |picture: &[u8], x: usize, y: usize, c: usize| f32::from(picture[(y * sw + x) * 3 + c]);
    // Whether anything can be told from the block at `x`, `y`, and whether the filling still stands there.
    let block = |x: usize, y: usize| {
        let of = |picture: &[u8], i: usize, c: usize| at(picture, x + i % BLOCK, y + i / BLOCK, c);
        // The original's nearest pixel, a little inside of its edge.
        let next = |i: usize, c: usize| {
            at(&given, (x + i % BLOCK).clamp(left + 2, right - 3), (y + i / BLOCK).clamp(top + 2, bottom - 3), c)
        };
        let (_, lines) = mean_and_spread(|i, c| of(&given, i, c));
        let (apart, _) = mean_and_spread(|i, c| of(&given, i, c) - next(i, c));
        let (off, rest) = mean_and_spread(|i, c| of(&made, i, c) - of(&given, i, c));
        let (from_original, _) = mean_and_spread(|i, c| of(&made, i, c) - next(i, c));
        let nearer = lines > 4.0 || size(off) < 0.5 * size(from_original);
        (lines > 4.0 || size(apart) > 6.0, size(off) < 20.0 && rest < 8.0 && nearer)
    };
    // The blocks begin beside the original, so that a side is seen alike wherever it lies.
    let out_from = |depth: usize| (SOFT..).step_by(BLOCK).take_while(move |out| out + BLOCK <= depth);
    let along = |length: usize| (0..length / BLOCK).map(|i| i * BLOCK);
    let sides: [Vec<(usize, usize)>; 4] = [
        out_from(left).flat_map(|out| along(sh).map(move |y| (left - out - BLOCK, y))).collect(),
        out_from(sw - right.min(sw)).flat_map(|out| along(sh).map(move |y| (right + out, y))).collect(),
        out_from(top).flat_map(|out| along(sw).map(move |x| (x, top - out - BLOCK))).collect(),
        out_from(sh - bottom.min(sh)).flat_map(|out| along(sw).map(move |x| (x, bottom + out))).collect(),
    ];
    let mut worst = 0.0f32;
    for side in sides {
        let told: Vec<bool> = side.iter().map(|&(x, y)| block(x, y)).filter(|b| b.0).map(|b| b.1).collect();
        // Fewer say too little.
        if told.len() >= 3 && told.len() * 10 >= side.len() {
            worst = worst.max(told.iter().filter(|&&stands| stands).count() as f32 / told.len() as f32);
        }
    }
    Ok(worst)
}

/// Whether every added side of this RGB8 picture was painted, and isn't still what `canvas` had there; `mask` is 255 on those sides.
pub fn added_part_painted(rgb: &[u8], canvas: &SourceImage, mask: &[u8]) -> Result<bool> {
    Ok(unpainted(rgb, canvas, mask)? < STANDS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit_frame::{DEFAULT_EDIT_FRAME_FEATHER_PX, EditFrame, OutpaintFill, prepare_edit_frame_with_options};

    /// Shelves with things on them.
    fn room(x: usize, y: usize) -> f32 {
        let thing = if (x / 23 + y / 80).is_multiple_of(3) && y % 80 > 30 { 70.0 } else { 0.0 };
        let board = if y % 80 < 12 { -60.0 } else { 0.0 };
        130.0 + thing + board + 20.0 * (x as f32 / 41.0).sin()
    }

    fn wall(x: usize, _: usize) -> f32 {
        215.0 + x as f32 / 60.0
    }

    /// A picture of `scene`, the canvas a model gets to extend it to `frame`, and its mask, all as the models' own preparation makes them.
    struct Asked {
        canvas: SourceImage,
        mask: Vec<u8>,
        place: [usize; 4],
    }

    fn asked(scene: fn(usize, usize) -> f32, (w, h): (usize, usize), frame: EditFrame, to: (u32, u32), fill: OutpaintFill) -> Asked {
        let original: Vec<u8> = (0..w * h).flat_map(|i| [scene(i % w, i / w).clamp(0.0, 255.0) as u8; 3]).collect();
        let made = prepare_edit_frame_with_options(
            &original, w as u32, h as u32, &frame, to.0, to.1, DEFAULT_EDIT_FRAME_FEATHER_PX, fill,
        )
        .unwrap();
        let (x, y, ow, oh) = made.overlap_rect;
        let place = [x, y, x + ow, y + oh].map(|v| v as usize);
        Asked { canvas: SourceImage::rgb8(to.0 as usize, to.1 as usize, made.rgb).unwrap(), mask: made.mask_gray.unwrap(), place }
    }

    impl Asked {
        /// The canvas with `paint` on the added part, where it gives something.
        fn made(&self, paint: impl Fn(usize, usize) -> Option<f32>) -> Vec<u8> {
            let (mut rgb, [left, top, right, bottom]) = (self.canvas.pixels.clone(), self.place);
            for (i, px) in rgb.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let (x, y) = (i % self.canvas.width, i / self.canvas.width);
                if !((left..right).contains(&x) && (top..bottom).contains(&y))
                    && let Some(v) = paint(x, y)
                {
                    *px = [v.clamp(0.0, 255.0) as u8; 3];
                }
            }
            rgb
        }

        fn painted(&self, paint: impl Fn(usize, usize) -> Option<f32>) -> bool {
            added_part_painted(&self.made(paint), &self.canvas, &self.mask).unwrap()
        }
    }

    #[test]
    fn what_was_given_is_told_from_what_was_painted_wherever_the_original_lies() {
        let square = (1024, 1024);
        for (frame, to) in [
            // What is left over from the grid goes to the extended side.
            (EditFrame::rect(0.0, 0.0, 1.4, 1.0), (1728, 1216)),
            (EditFrame::rect(-0.3, 0.0, 1.3, 1.0), (1632, 1248)),
            (EditFrame::rect(-0.25, -0.25, 1.5, 1.5), (1440, 1440)),
            // Cut off on the left, extended to the right.
            (EditFrame::rect(0.3, 0.0, 1.2, 1.0), (1568, 1312)),
            // A narrow side.
            (EditFrame::rect(0.0, 0.0, 1.08, 1.0), (1504, 1392)),
        ] {
            for fill in [OutpaintFill::White, OutpaintFill::EdgeSmear] {
                let asked = asked(room, square, frame, to, fill);
                assert!(!asked.painted(|_, _| None), "{frame:?} {fill:?}: as it was given");
                assert!(asked.painted(|x, y| Some(room(x + 7, y + 31))), "{frame:?} {fill:?}: painted");
            }
        }
    }

    #[test]
    fn one_side_of_four_or_most_of_one_is_enough() {
        let asked = asked(room, (1024, 1024), EditFrame::rect(-0.25, -0.25, 1.5, 1.5), (1440, 1440), OutpaintFill::White);
        let bottom = asked.place[3];
        assert!(!asked.painted(|x, y| (y < bottom).then(|| room(x, y))));
        assert!(!asked.painted(|x, y| (y < bottom || x > 900).then(|| room(x, y))));
        assert!(asked.painted(|x, y| (y < bottom || x > 300).then(|| room(x, y))));
    }

    #[test]
    fn a_wall_goes_on_as_the_wall_and_not_as_the_paler_filling() {
        let asked = asked(wall, (1024, 1024), EditFrame::rect(-0.25, 0.0, 1.5, 1.0), (1536, 1024), OutpaintFill::EdgeSmear);
        assert!(asked.painted(|x, y| Some(wall(x, y))) && !asked.painted(|_, _| None));
    }

    #[test]
    fn nothing_is_said_where_the_filling_looks_right() {
        let asked = asked(|_, _| 252.0, (1024, 1024), EditFrame::rect(-0.25, 0.0, 1.5, 1.0), (1536, 1024), OutpaintFill::White);
        assert!(asked.painted(|_, _| None));
    }
}
