//! The original's own pixels, put back after an edit: where a picture was extended, into its place ([`paste_original_rgba8`]). Every other
//! edit stays as the model made it (cr-667). Also the colour and edge maths that [`crate::video_composite`] uses.

use crate::{MediaError, Result};

/// How much larger than the original its own pixels are still put back (sqrt of the area). Beyond that they would be softer than the model's.
pub const KEEP_MAX_UPSCALE: f64 = 1.25;

/// A picture's own pixels, to be put back (interleaved HWC `u8`, 3=RGB8 or 4=RGBA8).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceImage {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub pixels: Vec<u8>,
}

impl SourceImage {
    pub fn rgb8(width: usize, height: usize, pixels: Vec<u8>) -> Result<Self> {
        let expected = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| MediaError::Config("SourceImage RGB8 size overflow".into()))?;
        if width == 0 || height == 0 || pixels.len() != expected {
            return Err(MediaError::Config(format!(
                "invalid SourceImage RGB8 {width}x{height}: got {} bytes, expected {expected}",
                pixels.len()
            )));
        }
        Ok(Self {
            width,
            height,
            channels: 3,
            pixels,
        })
    }

    pub fn rgba8(width: usize, height: usize, pixels: Vec<u8>) -> Result<Self> {
        let expected = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| MediaError::Config("SourceImage RGBA8 size overflow".into()))?;
        if width == 0 || height == 0 || pixels.len() != expected {
            return Err(MediaError::Config(format!(
                "invalid SourceImage RGBA8 {width}x{height}: got {} bytes, expected {expected}",
                pixels.len()
            )));
        }
        Ok(Self {
            width,
            height,
            channels: 4,
            pixels,
        })
    }

    pub fn from_rgb8(width: usize, height: usize, pixels: Vec<u8>) -> Result<Self> {
        Self::rgb8(width, height, pixels)
    }

    pub fn from_rgba8(width: usize, height: usize, pixels: Vec<u8>) -> Result<Self> {
        Self::rgba8(width, height, pixels)
    }
}

fn validate_source_image(picture: &SourceImage) -> Result<()> {
    if picture.width == 0
        || picture.height == 0
        || (picture.channels != 3 && picture.channels != 4)
        || picture
            .width
            .checked_mul(picture.height)
            .and_then(|p| p.checked_mul(picture.channels))
            != Some(picture.pixels.len())
    {
        return Err(MediaError::Config(format!(
            "invalid SourceImage {}x{}x{} ({} bytes)",
            picture.width,
            picture.height,
            picture.channels,
            picture.pixels.len()
        )));
    }
    Ok(())
}

/// Puts the original back into its place on a picture painted around it (cr-629). `canvas` holds the source at its place, `mask` is 255 on
/// the added sides. The whole painted picture first gets the original's colour: mean and spread of each channel, measured where both exist.
/// What still differs along the source's edge runs out over the added sides, so that no step shows. Without `paste` the colour is all.
/// Pixels of the original that aren't opaque stay as painted.
pub fn paste_original_rgba8(painted: &mut [u8], canvas: &SourceImage, mask: &[u8], paste: bool) -> Result<()> {
    const BLOCK: usize = 32;
    const SOFT_EDGE: usize = 16;
    /// A larger difference is another shape, not another colour.
    const COLOUR: f32 = 24.0;
    validate_source_image(canvas)?;
    let (width, height, channels) = (canvas.width, canvas.height, canvas.channels);
    if mask.len() != width * height || painted.len() != mask.len() * 4 {
        return Err(MediaError::Geometry(format!(
            "paste_original: {width}x{height} canvas, {} mask and {} RGBA bytes",
            mask.len(),
            painted.len()
        )));
    }
    let (Some(first), Some(last)) = (mask.iter().position(|&m| m < 255), mask.iter().rposition(|&m| m < 255)) else {
        return Ok(());
    };
    let (x0, y0, x1, y1) = (first % width, first / width, last % width + 1, last / width + 1);
    let original = |i: usize| -> Option<[f32; 3]> {
        let px = &canvas.pixels[i * channels..][..channels];
        (channels == 3 || px[3] == 255).then(|| [0, 1, 2].map(|c| f32::from(px[c])))
    };
    let inside = || (y0..y1).flat_map(move |y| (x0..x1).map(move |x| (x, y)));

    let (mut count, mut sums) = (0.0_f64, [[0.0_f64; 4]; 3]);
    for (x, y) in inside() {
        let i = y * width + x;
        let Some(o) = original(i) else { continue };
        count += 1.0;
        for c in 0..3 {
            let (p, o) = (f64::from(painted[i * 4 + c]), f64::from(o[c]));
            for (sum, v) in sums[c].iter_mut().zip([p, p * p, o, o * o]) {
                *sum += v;
            }
        }
    }
    if count == 0.0 {
        return Ok(());
    }
    let tables: [[u8; 256]; 3] = std::array::from_fn(|c| {
        let [p, pp, o, oo] = sums[c].map(|s| s / count);
        let gain = ((oo - o * o + 1.0) / (pp - p * p + 1.0)).max(0.0).sqrt().clamp(0.8, 1.25);
        std::array::from_fn(|v| (gain * (v as f64 - p) + o).round().clamp(0.0, 255.0) as u8)
    });
    for px in painted.as_chunks_mut::<4>().0 {
        for c in 0..3 {
            px[c] = tables[c][usize::from(px[c])];
        }
    }
    if !paste {
        return Ok(());
    }

    let (cols, rows) = ((x1 - x0).div_ceil(BLOCK), (y1 - y0).div_ceil(BLOCK));
    let mut left = vec![[(0.0_f32, 0.0_f32); 3]; cols * rows];
    for (x, y) in inside() {
        let i = y * width + x;
        let Some(o) = original(i) else { continue };
        for c in 0..3 {
            let d = o[c] - f32::from(painted[i * 4 + c]);
            if d.abs() < COLOUR {
                let sum = &mut left[(y - y0) / BLOCK * cols + (x - x0) / BLOCK][c];
                *sum = (sum.0 + d, sum.1 + 1.0);
            }
        }
    }
    let left: Vec<[f32; 3]> = left.iter().map(|b| b.map(|(sum, n)| sum / n.max(1.0))).collect();
    // The two blocks around a place inside the source and the second one's weight.
    let between = |at: usize, n: usize| {
        let f = ((at as f32 + 0.5) / BLOCK as f32 - 0.5).clamp(0.0, (n - 1) as f32);
        (f as usize, (f as usize + 1).min(n - 1), f.fract())
    };
    // How far outside the source, as a part of that side; and how far inside its open edges.
    let beyond = |at: usize, lo: usize, hi: usize, end: usize| match at {
        _ if at < lo => (lo - at) as f32 / lo as f32,
        _ if at >= hi => (at + 1 - hi) as f32 / (end - hi) as f32,
        _ => 0.0,
    };
    let depth = |at: usize, lo: usize, hi: usize, end: usize| {
        let soft = SOFT_EDGE.min((hi - lo) / 4).max(1) as f32;
        let from = |open: bool, d: usize| if open { ((d as f32 + 0.5) / soft).min(1.0) } else { 1.0 };
        from(lo > 0, at - lo).min(from(hi < end, hi - 1 - at))
    };
    for y in 0..height {
        let (r0, r1, fy) = between(y.clamp(y0, y1 - 1) - y0, rows);
        let (out_y, in_y) = (beyond(y, y0, y1, height), (y0..y1).contains(&y));
        for x in 0..width {
            let i = y * width + x;
            let px = &mut painted[i * 4..i * 4 + 4];
            let source = if in_y && (x0..x1).contains(&x) { original(i) } else { None };
            let keep = if source.is_some() { depth(x, x0, x1, width).min(depth(y, y0, y1, height)) } else { 0.0 };
            px[3] = (f32::from(px[3]) + keep * f32::from(255 - px[3])).round() as u8;
            if keep >= 1.0 {
                px[..3].copy_from_slice(&canvas.pixels[i * channels..][..3]);
                continue;
            }
            let (c0, c1, fx) = between(x.clamp(x0, x1 - 1) - x0, cols);
            let fade = (1.0 - beyond(x, x0, x1, width)) * (1.0 - out_y);
            for c in 0..3 {
                let row = |r: usize| left[r * cols + c0][c] * (1.0 - fx) + left[r * cols + c1][c] * fx;
                let p = f32::from(px[c]) + fade * (row(r0) * (1.0 - fy) + row(r1) * fy);
                px[c] = (p + source.map_or(0.0, |o| keep * (o[c] - p))).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok(())
}

/// Separable Gaussian blur over `[C, H, W]` with edge replication (`keep.py::_blur`,
/// delegated per channel to unclamped [`crate::mask::gaussian_blur_plane_unclamped_f32`] so
/// signed residuals in `[-1.0, 1.0]` are preserved without `[0.0, 1.0]` clamping).
pub(crate) fn gaussian_blur_chw(
    x: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    sigma: f32,
) -> Result<Vec<f32>> {
    let hw = h * w;
    let mut out = Vec::with_capacity(channels * hw);
    for c in 0..channels {
        let blurred =
            crate::mask::gaussian_blur_plane_unclamped_f32(&x[c * hw..(c + 1) * hw], w, h, sigma)?;
        out.extend_from_slice(&blurred);
    }
    Ok(out)
}

#[inline]
pub(crate) fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).max(0.0).powf(2.4)
    }
}

#[inline]
pub(crate) fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// sRGB `[0, 1]` pixel to CIE Lab (D65), matching IEC 61966-2-1 & `keep.py::_lab`.
#[cfg(test)]
pub(crate) fn rgb_pixel_to_lab(rgb: [f32; 3]) -> [f32; 3] {
    const DELTA: f32 = 6.0 / 29.0;
    const DELTA3: f32 = DELTA * DELTA * DELTA;
    const INV_3DELTA2: f32 = 1.0 / (3.0 * DELTA * DELTA);
    let r = srgb_to_linear(rgb[0]);
    let g = srgb_to_linear(rgb[1]);
    let b = srgb_to_linear(rgb[2]);
    let x = (0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b) / 0.95047;
    let y = 0.212_672_9 * r + 0.715_152_2 * g + 0.072_175_0 * b;
    let z = (0.019_333_9 * r + 0.119_192 * g + 0.950_304_1 * b) / 1.08883;
    let f = |t: f32| -> f32 {
        if t > DELTA3 {
            t.max(1e-12).cbrt()
        } else {
            INV_3DELTA2 * t + 4.0 / 29.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Exact inverse of [`rgb_pixel_to_lab`] returning clamped sRGB `[0, 1]`.
#[cfg(test)]
pub(crate) fn lab_pixel_to_rgb(lab: [f32; 3]) -> [f32; 3] {
    const DELTA: f32 = 6.0 / 29.0;
    const THREE_DELTA2: f32 = 3.0 * DELTA * DELTA;
    let f_inv = |t: f32| -> f32 {
        if t > DELTA {
            t * t * t
        } else {
            THREE_DELTA2 * (t - 4.0 / 29.0)
        }
    };
    let fy = (lab[0] + 16.0) / 116.0;
    let fx = fy + lab[1] / 500.0;
    let fz = fy - lab[2] / 200.0;

    let x = f_inv(fx) * 0.95047;
    let y = f_inv(fy);
    let z = f_inv(fz) * 1.08883;

    #[allow(clippy::excessive_precision)]
    let rl = 3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z;
    #[allow(clippy::excessive_precision)]
    let gl = -0.969_266_0 * x + 1.876_010_8 * y + 0.041_556_0 * z;
    #[allow(clippy::excessive_precision)]
    let bl = 0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z;

    [
        linear_to_srgb(rl.clamp(0.0, 1.0)).clamp(0.0, 1.0),
        linear_to_srgb(gl.clamp(0.0, 1.0)).clamp(0.0, 1.0),
        linear_to_srgb(bl.clamp(0.0, 1.0)).clamp(0.0, 1.0),
    ]
}

/// 1D exact squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012, `O(n)`).
/// Uses `f32::INFINITY` sentinel so there is zero large-constant cancellation error.
fn edt_1d_sq(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    for q in 1..n {
        let fq = f[q];
        if !fq.is_finite() {
            continue;
        }
        let qf = q as f32;
        loop {
            let vk = v[k];
            let fvk = f[vk];
            let s = if !fvk.is_finite() {
                f32::NEG_INFINITY
            } else {
                let vkf = vk as f32;
                ((fq + qf * qf) - (fvk + vkf * vkf)) / (2.0 * (qf - vkf))
            };
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }

    let mut idx = 0usize;
    for (q, slot) in out.iter_mut().enumerate() {
        let qf = q as f32;
        while z[idx + 1] < qf {
            idx += 1;
        }
        let vk = v[idx];
        let fvk = f[vk];
        if !fvk.is_finite() {
            *slot = f32::INFINITY;
        } else {
            let d = qf - (vk as f32);
            *slot = d * d + fvk;
        }
    }
}

/// Exact 2D squared Euclidean distance transform (`O(W·H)`): `0.0` on `core == true`, squared L2
/// distance in pixels to the nearest `core == true` pixel outside (`f32::INFINITY` if empty).
pub(crate) fn euclidean_distance_transform_sq(core: &[bool], w: usize, h: usize) -> Vec<f32> {
    let mut tmp = vec![0.0_f32; w * h];
    let max_dim = w.max(h).max(1);
    let mut f_buf = vec![0.0_f32; max_dim];
    let mut out_buf = vec![0.0_f32; max_dim];
    let mut v_buf = vec![0usize; max_dim];
    let mut z_buf = vec![0.0_f32; max_dim + 1];

    // Pass 1: along columns (Y).
    for x in 0..w {
        for y in 0..h {
            f_buf[y] = if core[y * w + x] { 0.0 } else { f32::INFINITY };
        }
        edt_1d_sq(
            &f_buf[..h],
            &mut out_buf[..h],
            &mut v_buf[..h],
            &mut z_buf[..=h],
        );
        for y in 0..h {
            tmp[y * w + x] = out_buf[y];
        }
    }

    // Pass 2: along rows (X).
    let mut dist_sq = vec![0.0_f32; w * h];
    for y in 0..h {
        let row = y * w;
        f_buf[..w].copy_from_slice(&tmp[row..row + w]);
        edt_1d_sq(
            &f_buf[..w],
            &mut dist_sq[row..row + w],
            &mut v_buf[..w],
            &mut z_buf[..=w],
        );
    }
    dist_sq
}

pub(crate) fn mean_rgb_gray(rgb: &[f32], h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut gray = vec![0.0_f32; hw];
    for i in 0..hw {
        gray[i] = (rgb[i] + rgb[hw + i] + rgb[2 * hw + i]) * (1.0 / 3.0);
    }
    gray
}

/// Gradient magnitude, optionally Hann-windowed (`keep.py::_edges`).
pub(crate) fn edge_map(gray: &[f32], h: usize, w: usize, window: bool, hann_h: &[f32], hann_w: &[f32]) -> Vec<f32> {
    let hw = h * w;
    let mut e = vec![0.0_f32; hw];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let gx = if x + 1 < w {
                gray[row + x + 1] - gray[row + x]
            } else {
                0.0
            };
            let gy = if y + 1 < h {
                gray[(y + 1) * w + x] - gray[row + x]
            } else {
                0.0
            };
            e[row + x] = (gx * gx + gy * gy).sqrt();
        }
    }
    if !window {
        return e;
    }
    let mean = (e.iter().map(|&v| f64::from(v)).sum::<f64>() / hw as f64) as f32;
    for (y, &hh) in hann_h.iter().enumerate().take(h) {
        let row = y * w;
        for (x, &hw_v) in hann_w.iter().enumerate().take(w) {
            e[row + x] = (e[row + x] - mean) * hh * hw_v;
        }
    }
    e
}

/// Normalized Pearson correlation of two edge maps inside a 4% border margin (`keep.py::_match`).
pub(crate) fn match_edges(a: &[f32], b: &[f32], h: usize, w: usize) -> f64 {
    let raw_m = ((0.04 * (h.max(w) as f64)).round() as usize).max(1);
    let m = raw_m.min((h.min(w).saturating_sub(1)) / 2);
    let mut count = 0usize;
    let mut sum_a = 0.0_f64;
    let mut sum_b = 0.0_f64;
    for y in m..(h - m) {
        let row = y * w;
        for x in m..(w - m) {
            sum_a += f64::from(a[row + x]);
            sum_b += f64::from(b[row + x]);
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    let mean_a = sum_a / count as f64;
    let mean_b = sum_b / count as f64;
    let mut dot = 0.0_f64;
    let mut na2 = 0.0_f64;
    let mut nb2 = 0.0_f64;
    for y in m..(h - m) {
        let row = y * w;
        for x in m..(w - m) {
            let da = f64::from(a[row + x]) - mean_a;
            let db = f64::from(b[row + x]) - mean_b;
            dot += da * db;
            na2 += da * da;
            nb2 += db * db;
        }
    }
    let denom = (na2.sqrt() * nb2.sqrt()).max(1e-9);
    dot / denom
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wall that gets lighter from left to right with a dark bar across it, painted warmer than it is, and more so on the left (cr-629).
    #[test]
    fn the_original_returns_into_the_painted_picture_without_a_step() {
        let (w, h, x0, x1) = (640usize, 256usize, 160usize, 480usize);
        let truth = |x: usize, y: usize, c: usize| {
            let wall = 90.0 + x as f32 * 0.1 + (y * 7 % 5) as f32;
            if (100..130).contains(&y) { 40.0 + c as f32 * 5.0 } else { wall }
        };
        let warm = |v: f32, x: usize, c: usize| v * 1.1 + [9.0, 0.0, -9.0][c] + 6.0 * (1.0 - x as f32 / w as f32);
        let (mut canvas, mut painted, mut mask) = (Vec::new(), Vec::new(), Vec::new());
        for y in 0..h {
            for x in 0..w {
                let inside = (x0..x1).contains(&x);
                canvas.extend((0..3).map(|c| if inside { truth(x, y, c).round() as u8 } else { 0 }));
                painted.extend((0..3).map(|c| warm(truth(x, y, c), x, c).round() as u8).chain([255]));
                mask.push(if inside { 0 } else { 255u8 });
            }
        }
        let canvas = SourceImage::rgb8(w, h, canvas).unwrap();
        let off = |painted: &[u8], x: usize| {
            let sum: f32 = (0..h).flat_map(|y| (0..3).map(move |c| (y, c))).map(|(y, c)| f32::from(painted[(y * w + x) * 4 + c]) - truth(x, y, c)).sum();
            (sum / (3 * h) as f32).abs()
        };
        let mut coloured = painted.clone();
        paste_original_rgba8(&mut coloured, &canvas, &mask, false).unwrap();
        paste_original_rgba8(&mut painted, &canvas, &mask, true).unwrap();
        for y in 0..h {
            for x in x0 + 16..x1 - 16 {
                assert_eq!(painted[(y * w + x) * 4..][..3], canvas.pixels[(y * w + x) * 3..][..3], "{x},{y}");
            }
        }
        for x in [x0 - 1, x0, x1 - 1, x1] {
            assert!(off(&painted, x) < 0.8, "a step of {} at {x}", off(&painted, x));
        }
        assert!(off(&painted, 4) < 3.0 && off(&coloured, 4) < 3.0 && off(&coloured, w / 2) < 1.0);
    }

    #[test]
    fn exact_l2_edt_and_srgb_lab_roundtrip_match_reference() {
        // 1. Exact O(W*H) Felzenszwalb-Huttenlocher 2D L2 EDT vs brute-force O(W^2*H^2).
        let (w, h) = (29usize, 23usize);
        let mut core = vec![false; w * h];
        // Isolated pixels + empty columns + corner + small disk.
        core[0] = true;
        core[11 * w + 14] = true;
        core[11 * w + 15] = true;
        core[12 * w + 14] = true;
        core[20 * w + 25] = true;
        let edt = euclidean_distance_transform_sq(&core, w, h);
        for y in 0..h {
            for x in 0..w {
                let mut best = f32::INFINITY;
                for cy in 0..h {
                    for cx in 0..w {
                        if core[cy * w + cx] {
                            let dx = x as f32 - cx as f32;
                            let dy = y as f32 - cy as f32;
                            best = best.min(dx * dx + dy * dy);
                        }
                    }
                }
                assert!(
                    (edt[y * w + x] - best).abs() < 1e-5,
                    "EDT mismatch at ({x},{y}): got {} expected {best}",
                    edt[y * w + x]
                );
            }
        }
        // Empty core returns INFINITY everywhere cleanly (zero NaN/cancellation).
        let empty = vec![false; 16 * 12];
        assert!(euclidean_distance_transform_sq(&empty, 16, 12)
            .iter()
            .all(|v| v.is_infinite() && v.is_sign_positive()));

        // 2. sRGB <-> CIE-Lab D65 roundtrip parity across full [0, 1]^3 cube.
        for &r in &[0.0_f32, 0.01, 0.04, 0.25, 0.5, 0.85, 1.0] {
            for &g in &[0.0_f32, 0.02, 0.3, 0.7, 1.0] {
                for &b in &[0.0_f32, 0.05, 0.4, 0.9, 1.0] {
                    let lab = rgb_pixel_to_lab([r, g, b]);
                    let rec = lab_pixel_to_rgb(lab);
                    assert!(
                        (r - rec[0]).abs() < 1e-4
                            && (g - rec[1]).abs() < 1e-4
                            && (b - rec[2]).abs() < 1e-4,
                        "sRGB<->Lab roundtrip error for [{r},{g},{b}] -> {lab:?} -> {rec:?}"
                    );
                }
            }
        }
    }
}
