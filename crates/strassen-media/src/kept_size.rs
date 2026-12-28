//! An edited picture whose result is to be as large as itself, to the pixel, and to lie on it (`cl-1806`).
//!
//! A model computes in steps of 16 or 32 pixels. The originals have two ways with a picture that doesn't fit them, and each model of ours
//! goes the way of its own: its result is brought back just as the picture was brought in.
use crate::{MediaError, Result, aspect::{AspectGridSpec, BINARY_MEGAPIXEL}, resize::{PadMode, RoundingMode, pad_rgba8, resize_lanczos_rgba8_premultiplied, resize_lanczos3_rgb8}};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// A margin that mirrors the picture's edge, and the result is cut back by it (FLUX.3's `resize_mode="fill"`).
    Margin,
    /// The whole picture is resized to the nearest steps, and the result back again (MiniMax-H3-Image's `get_image_canvas_size`).
    Stretch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeptSize {
    pub source: (u32, u32),
    /// The picture as the model is given it: with its margin, else as it is.
    pub given: (u32, u32),
    /// What the model makes.
    pub canvas: (u32, u32),
}

impl KeptSize {
    /// Made at about `megapixels`, or as large as the picture if that's larger. None if the model makes no picture of that size or shape.
    pub fn plan(source: (u32, u32), makes: &AspectGridSpec, megapixels: f64, fit: Fit) -> Option<Self> {
        let ((width, height), grid) = (source, makes.grid.max(1));
        let area = |(width, height): (u32, u32)| f64::from(width) * f64::from(height) / BINARY_MEGAPIXEL;
        let ratio = f64::from(width) / f64::from(height.max(1));
        if width == 0 || height == 0 || ratio < makes.min_aspect || ratio > makes.max_aspect {
            return None;
        }
        // A tenth more isn't worth another size. The model's own least is.
        let asked = Some(megapixels.min(makes.max_megapixels)).filter(|asked| *asked > area(source) * 1.1).unwrap_or(0.0);
        let scale = (asked.max(makes.min_megapixels) / area(source)).sqrt().max(f64::from(makes.min_side) / f64::from(width.min(height)));
        let scale = scale.min(f64::from(makes.max_side) / f64::from(width.max(height))).max(1.0);
        let fits = |kept: &Self| area(kept.canvas) <= makes.max_megapixels && kept.canvas.0.max(kept.canvas.1) <= makes.max_side;
        let steps = |scale: f64, round: fn(f64) -> f64| {
            let step = |side: u32| (round(f64::from(side) * scale / f64::from(grid)) as u32).max(1) * grid;
            Some(Self { source, given: source, canvas: (step(width), step(height)) }).filter(fits)
        };
        match fit {
            Fit::Stretch => steps(scale, f64::round_ties_even).or_else(|| steps(scale, f64::floor)),
            // The margin goes up to whole steps, and the canvas is that times a simple fraction. So both have the very same shape.
            Fit::Margin => {
                let made = |parts: u32, times: u32| {
                    let up = |side: u32| side.div_ceil(grid * parts) * grid * parts;
                    let given = (up(width), up(height));
                    Self { source, given, canvas: (given.0 / parts * times, given.1 / parts * times) }
                };
                // The least that's as large as asked. If that's more than the model makes, the most it does.
                let least = |parts: u32| (scale * f64::from(parts)).ceil() as u32;
                let by_area = |a: &Self, b: &Self| area(a.canvas).total_cmp(&area(b.canvas));
                (1..=4).map(|parts| made(parts, least(parts))).filter(fits).min_by(by_area)
                    .or_else(|| (1..=4).flat_map(|parts| (parts..least(parts)).map(move |times| made(parts, times))).filter(fits).max_by(by_area))
                    // Just under the most, and over it with a margin: the whole picture goes down to the steps instead.
                    .or_else(|| steps(1.0, f64::floor).map(|kept| Self { given: kept.canvas, ..kept }))
            }
        }
    }

    fn has_margin(&self) -> bool {
        self.given.0 >= self.source.0 && self.given.1 >= self.source.1
    }

    fn margin(&self) -> (u32, u32) {
        ((self.given.0 - self.source.0) / 2, (self.given.1 - self.source.1) / 2)
    }

    /// The picture's `rgba`, which is `size`, as the model is given it.
    pub fn give(&self, rgba: Vec<u8>, size: (u32, u32)) -> Result<Vec<u8>> {
        if size != self.source {
            return Err(MediaError::Geometry(format!("a picture of {size:?} came for one of {:?}", self.source)));
        }
        if self.given == self.source {
            return Ok(rgba);
        }
        if !self.has_margin() {
            let [from, to] = [self.source, self.given].map(|(width, height)| (width as usize, height as usize));
            return resize_lanczos_rgba8_premultiplied(&rgba, from.0, from.1, to.0, to.1, RoundingMode::TiesToEven);
        }
        let (left, top) = self.margin();
        let widest = (self.given.0 - self.source.0 - left).max(self.given.1 - self.source.1 - top);
        let mode = if size.0.min(size.1) > widest { PadMode::Reflect } else { PadMode::Symmetric };
        pad_rgba8(&rgba, size, self.given, (left, top), mode)
    }

    /// What the model made on its canvas, of `CHANNELS` bytes a pixel, as large as the picture and lying on it.
    pub fn bring_back<const CHANNELS: usize>(&self, made: Vec<u8>) -> Result<Vec<u8>> {
        let given = if self.has_margin() { self.given } else { self.source };
        let [from, to, (width, height)] = [self.canvas, given, self.source].map(|(width, height)| (width as usize, height as usize));
        if made.len() != from.0 * from.1 * CHANNELS {
            return Err(MediaError::Geometry(format!("{} bytes aren't {}x{} pixels of {CHANNELS}", made.len(), from.0, from.1)));
        }
        let made = match CHANNELS {
            _ if from == to => made,
            4 => resize_lanczos_rgba8_premultiplied(&made, from.0, from.1, to.0, to.1, RoundingMode::TiesToEven)?,
            3 => resize_lanczos3_rgb8(&made, from.0, from.1, to.0, to.1, RoundingMode::TiesToEven)?,
            _ => return Err(MediaError::Geometry(format!("pixels of {CHANNELS} bytes can't be resized"))),
        };
        if to == (width, height) {
            return Ok(made);
        }
        let (left, top) = self.margin();
        let rows = (top as usize..top as usize + height).flat_map(|y| &made[(y * to.0 + left as usize) * CHANNELS..][..width * CHANNELS]);
        Ok(rows.copied().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KLEIN: AspectGridSpec = AspectGridSpec { grid: 16, min_side: 64, max_side: 4096, min_megapixels: 0.0, max_megapixels: 4.0, min_aspect: 0.0625, max_aspect: 16.0 };
    const H3: AspectGridSpec = AspectGridSpec { grid: 32, min_side: 512, max_side: 8192, min_megapixels: 4.0, max_megapixels: 20.0, min_aspect: 3.0 / 7.0, max_aspect: 7.0 / 3.0 };

    /// Lines every 40 pixels, each with a colour of its own place, on a light ground.
    fn grid((width, height): (u32, u32)) -> Vec<u8> {
        let of = |x: u32, y: u32| if x % 40 < 3 || y % 40 < 3 { [(x / 8) as u8, (y / 8) as u8, 120, 255] } else { [200, 210, 220, 255] };
        (0..height).flat_map(|y| (0..width).flat_map(move |x| of(x, y))).collect()
    }

    /// Where the lines of `row` are, each to a fraction of a pixel: the middle of what's darker than the ground.
    fn lines(rgba: &[u8], (width, height): (u32, u32)) -> Vec<f64> {
        let row = &rgba[(height as usize / 2 / 40 * 40 + 20) * width as usize * 4..][..width as usize * 4];
        let dark: Vec<f64> = row.chunks(4).map(|pixel| f64::from(220 - pixel[2].min(220))).collect();
        (1..width as usize / 40).map(|n| {
            let near = n * 40 - 8..n * 40 + 11;
            near.clone().map(|x| dark[x] * x as f64).sum::<f64>() / near.map(|x| dark[x]).sum::<f64>()
        }).collect()
    }

    #[test]
    fn a_grid_comes_back_on_itself() {
        // With a margin and at its own size every pixel is the picture's.
        for source in [(1920, 1080), (1080, 1920), (1365, 911), (2048, 2048)] {
            let kept = KeptSize::plan(source, &KLEIN, 1.0, Fit::Margin).unwrap();
            assert_eq!((kept.given, kept.canvas.0 % 16, kept.canvas.1 % 16), (kept.canvas, 0, 0));
            assert!(kept.canvas.0 - source.0 < 16 && kept.canvas.1 - source.1 < 16);
            let picture = grid(source);
            assert!(kept.bring_back::<4>(kept.give(picture.clone(), source).unwrap()).unwrap() == picture, "{source:?}");
        }
        let plan = |source, makes, megapixels, fit| KeptSize::plan(source, makes, megapixels, fit).map(|kept| (kept.given, kept.canvas));
        assert_eq!(plan((1920, 1080), &KLEIN, 1.98, Fit::Margin), Some(((1920, 1088), (1920, 1088))));
        assert_eq!(plan((1024, 1024), &KLEIN, 2.0, Fit::Margin), Some(((1024, 1024), (1536, 1536))));
        // 4 megapixels in this shape and in these steps are more than 4, so it's the next smaller one.
        assert_eq!(plan((1920, 1080), &KLEIN, 4.0, Fit::Margin), Some(((1920, 1104), (2560, 1472))));
        // As the originals do: 2720x1536 for 1920x1080 (`get_image_canvas_size`), and the steps next to it for one that's large enough.
        assert_eq!(plan((1920, 1080), &H3, 4.0, Fit::Stretch), Some(((1920, 1080), (2720, 1536))));
        assert_eq!(plan((1365, 911), &AspectGridSpec { min_megapixels: 0.0, ..H3 }, 0.0, Fit::Stretch), Some(((1365, 911), (1376, 896))));

        // 3.997 megapixels, and over 4 with a margin.
        assert_eq!(plan((2364, 1773), &KLEIN, 4.0, Fit::Margin), Some(((2352, 1760), (2352, 1760))));
        // 16 megapixels would be 5461 pixels wide, over the longest side it makes.
        let qwen = AspectGridSpec { grid: 32, min_side: 64, max_side: 4096, min_megapixels: 0.0, max_megapixels: 16.0, min_aspect: 0.0625, max_aspect: 16.0 };
        assert_eq!(plan((1920, 1080), &qwen, 16.0, Fit::Stretch), Some(((1920, 1080), (4096, 2304))));
        // The nearest steps would be over the most it makes.
        assert_eq!(plan((1500, 950), &H3, 20.0, Fit::Stretch), Some(((1500, 950), (5728, 3616))));

        // Resized there and back, each line is where it was.
        for (source, makes, megapixels, fit) in [((1920, 1080), &H3, 4.0, Fit::Stretch), ((1365, 911), &H3, 4.0, Fit::Stretch), ((1365, 911), &KLEIN, 2.0, Fit::Margin), ((2364, 1773), &KLEIN, 4.0, Fit::Margin)] {
            let kept = KeptSize::plan(source, makes, megapixels, fit).unwrap();
            let [from, to] = [kept.given, kept.canvas].map(|(width, height)| (width as usize, height as usize));
            let given = kept.give(grid(source), source).unwrap();
            let made = resize_lanczos_rgba8_premultiplied(&given, from.0, from.1, to.0, to.1, RoundingMode::TiesToEven).unwrap();
            let back = kept.bring_back::<4>(made).unwrap();
            let off = lines(&grid(source), source).into_iter().zip(lines(&back, source)).map(|(was, is)| (was - is).abs()).fold(0.0, f64::max);
            assert!(back.len() == source.0 as usize * source.1 as usize * 4 && off < 0.05, "{kept:?}: off by {off} pixels");
        }
        // A larger one than the model makes, or one of another shape than it does.
        assert_eq!((plan((3000, 2000), &KLEIN, 6.0, Fit::Margin), plan((4000, 1000), &H3, 4.0, Fit::Stretch)), (None, None));
        assert!(KeptSize::plan((1920, 1080), &KLEIN, 1.0, Fit::Margin).unwrap().give(grid((1080, 1920)), (1080, 1920)).is_err(), "turned");
    }
}
