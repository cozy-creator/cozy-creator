//! Exact DAT2 resolution planning, overlap tiling, linear ramp blending, min-16 replicate padding,
//! RGB8 `[0, 1]` F32 conversion, and Lanczos-3 final resize + alpha channel pass-through.
//!
//! Matches `upscale-models` (`packages@origin/release/0.28.0`) verbatim.

use serde::{Deserialize, Serialize};
use strassen::{Error, Result};

/// Maximum tile side in input pixels (`upscale_models/model.py`).
pub const TILE: usize = 512;

/// Overlap between adjacent tiles in input pixels (`upscale_models/model.py`).
pub const OVERLAP: usize = 32;

/// Alignment granularity of interior tile dimensions (`upscale_models/model.py`).
pub const ALIGN: usize = 32;

/// Minimum spatial side supported by DAT (`SizeRequirements(minimum=16)`).
pub const MIN_SIDE: usize = 16;

/// Canonical DAT RGB channel mean subtracted before `conv_first` and re-added after reconstruction.
pub const DAT_RGB_MEAN: [f32; 3] = [0.4488, 0.4371, 0.4040];

/// Target output resolution tier matching `upscale_models.Resolution`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Resolution {
    /// 16:9 HD canvas (`1920 × 1080`).
    #[serde(rename = "1080p")]
    R1080p,
    /// 16:9 QHD canvas (`2560 × 1440`).
    #[serde(rename = "1440p")]
    R1440p,
    /// 16:9 UHD canvas (`3840 × 2160`).
    #[serde(rename = "2160p")]
    R2160p,
}

impl Resolution {
    /// 16:9 canvas `(width, height)` that bounds output short side and total pixel area.
    #[inline]
    pub const fn canvas(self) -> (usize, usize) {
        match self {
            Self::R1080p => (1920, 1080),
            Self::R1440p => (2560, 1440),
            Self::R2160p => (3840, 2160),
        }
    }
}

/// Output `(width, height)` preserving aspect ratio with short side at `resolution`'s edge,
/// capped to the pixel area of that resolution's 16:9 canvas (e.g., 21:9 at 2160p -> `4399 × 1885`).
pub fn picture_size(width: usize, height: usize, resolution: Resolution) -> Result<(usize, usize)> {
    if width == 0 || height == 0 {
        return Err(Error::Config(format!(
            "picture_size requires positive dimensions, got {width}x{height}"
        )));
    }
    let (cw, ch) = resolution.canvas();
    let w = width as f64;
    let h = height as f64;
    let short_scale = (ch as f64) / w.min(h);
    let area_scale = (((cw as f64) * (ch as f64)) / (w * h)).sqrt();
    let scale = short_scale.min(area_scale);
    let out_w = (w * scale).round_ties_even().max(2.0) as usize;
    let out_h = (h * scale).round_ties_even().max(2.0) as usize;
    Ok((out_w, out_h))
}

/// Number of network passes required before final Lanczos-3 resize (`upscale_models.passes`).
///
/// Always at least 1 pass, then one additional pass while `2 * current_short <= target_short`.
pub fn passes(
    width: usize,
    height: usize,
    target: (usize, usize),
    net_scale: usize,
) -> Result<usize> {
    if width == 0 || height == 0 || target.0 == 0 || target.1 == 0 {
        return Err(Error::Config(format!(
            "passes requires positive source ({width}x{height}) and target ({}x{}) dimensions",
            target.0, target.1
        )));
    }
    if net_scale == 0 {
        return Err(Error::Config("passes requires net_scale >= 1".into()));
    }
    if net_scale == 1 {
        return Ok(1);
    }
    let target_short = target.0.min(target.1);
    let mut count = 1usize;
    let mut short = width.min(height).saturating_mul(net_scale);
    while short <= target_short / 2 {
        count += 1;
        short = short.saturating_mul(net_scale);
    }
    Ok(count)
}

/// 1D tile origins and shared uniform tile size along one spatial axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileAxisPlan {
    pub origins: Vec<usize>,
    pub tile_size: usize,
}

/// 2D tile grid plan along vertical (`rows`) and horizontal (`cols`) axes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TilePlan {
    pub rows: TileAxisPlan,
    pub cols: TileAxisPlan,
}

/// Plan the fewest uniform-sized tiles (multiple of [`ALIGN`], capped at [`TILE`]) covering `side`
/// with at least [`OVERLAP`] overlap between neighbors (`upscale_models/model.py::_tiles`).
pub fn plan_tiles(side: usize) -> TileAxisPlan {
    plan_tiles_with(side, TILE, OVERLAP, ALIGN)
}

/// Generalized [`plan_tiles`] with explicit `(tile, overlap, align)` parameters (useful for tests).
pub fn plan_tiles_with(side: usize, tile: usize, overlap: usize, align: usize) -> TileAxisPlan {
    assert!(tile > overlap, "tile ({tile}) must exceed overlap ({overlap})");
    assert!(align > 0, "align must be >= 1");
    if side <= tile {
        return TileAxisPlan {
            origins: vec![0],
            tile_size: side,
        };
    }
    let count = (side - overlap).div_ceil(tile - overlap);
    let span = (side + (count - 1) * overlap).div_ceil(count);
    let size = tile.min(span.div_ceil(align) * align);
    let step = (side - size) as f64 / ((count - 1) as f64);
    let origins = (0..count)
        .map(|i| ((i as f64) * step).round_ties_even() as usize)
        .collect();
    TileAxisPlan {
        origins,
        tile_size: size,
    }
}

/// Plan a 2D tile grid for padded height `h` and width `w`.
pub fn plan_tiles_2d(h: usize, w: usize) -> TilePlan {
    TilePlan {
        rows: plan_tiles(h),
        cols: plan_tiles(w),
    }
}

/// Compute a tile's `[oh * ow]` separable linear blending weight ramp (`upscale_models/model.py::_ramp`).
///
/// Weight is `1.0` inside and rises linearly from `1 / (edge + 1)` to `edge / (edge + 1)` across
/// every overlap edge shared with a neighboring tile, where `edge = OVERLAP * scale`.
pub fn linear_ramp(
    oh: usize,
    ow: usize,
    has_top: bool,
    has_left: bool,
    has_bottom: bool,
    has_right: bool,
    scale: usize,
) -> Vec<f32> {
    linear_ramp_with_overlap(oh, ow, has_top, has_left, has_bottom, has_right, scale, OVERLAP)
}

/// Generalized [`linear_ramp`] with explicit input `overlap` in pixels.
#[allow(clippy::too_many_arguments)]
pub fn linear_ramp_with_overlap(
    oh: usize,
    ow: usize,
    has_top: bool,
    has_left: bool,
    has_bottom: bool,
    has_right: bool,
    scale: usize,
    overlap: usize,
) -> Vec<f32> {
    let edge = overlap * scale;
    let mut rows = vec![1.0f32; oh];
    let mut cols = vec![1.0f32; ow];

    if edge > 0 {
        let denom = (edge + 1) as f32;
        let er = edge.min(oh);
        let ec = edge.min(ow);
        if has_top {
            for (i, r) in rows.iter_mut().enumerate().take(er) {
                let rise = ((i + 1) as f32) / denom;
                *r = r.min(rise);
            }
        }
        if has_bottom {
            for i in 0..er {
                let rise = ((i + 1) as f32) / denom;
                let idx = oh - 1 - i;
                rows[idx] = rows[idx].min(rise);
            }
        }
        if has_left {
            for (i, c) in cols.iter_mut().enumerate().take(ec) {
                let rise = ((i + 1) as f32) / denom;
                *c = c.min(rise);
            }
        }
        if has_right {
            for i in 0..ec {
                let rise = ((i + 1) as f32) / denom;
                let idx = ow - 1 - i;
                cols[idx] = cols[idx].min(rise);
            }
        }
    }

    let mut ramp = vec![0.0f32; oh * ow];
    for r in 0..oh {
        let rv = rows[r];
        let row_out = &mut ramp[r * ow..(r + 1) * ow];
        for c in 0..ow {
            row_out[c] = rv * cols[c];
        }
    }
    ramp
}

/// Replicate-pad an NCHW `[1, C, H, W]` buffer on the bottom/right whenever `H < 16 || W < 16`.
///
/// Returns `(padded_nchw, padded_h, padded_w)`. Matches `F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")`.
pub fn replicate_pad_min16(
    nchw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<(Vec<f32>, usize, usize)> {
    let expected = channels
        .checked_mul(height)
        .and_then(|v| v.checked_mul(width))
        .ok_or_else(|| Error::Config("replicate_pad_min16 size overflow".into()))?;
    if height == 0 || width == 0 || nchw.len() != expected {
        return Err(Error::Config(format!(
            "replicate_pad_min16 invalid input: len={}, shape=[1, {channels}, {height}, {width}]",
            nchw.len()
        )));
    }
    let out_h = height.max(MIN_SIDE);
    let out_w = width.max(MIN_SIDE);
    if out_h == height && out_w == width {
        return Ok((nchw.to_vec(), out_h, out_w));
    }
    let mut out = vec![0.0f32; channels * out_h * out_w];
    for c in 0..channels {
        let src_c = &nchw[c * height * width..(c + 1) * height * width];
        let dst_c = &mut out[c * out_h * out_w..(c + 1) * out_h * out_w];
        for r in 0..out_h {
            let sr = r.min(height - 1);
            let src_row = &src_c[sr * width..(sr + 1) * width];
            let dst_row = &mut dst_c[r * out_w..(r + 1) * out_w];
            dst_row[..width].copy_from_slice(src_row);
            let edge_val = src_row[width - 1];
            dst_row[width..].fill(edge_val);
        }
    }
    Ok((out, out_h, out_w))
}

/// Convert packed RGB8 `[H, W, 3]` pixels into NCHW `[1, 3, H, W]` `f32` normalized to `[0, 1]`.
pub fn rgb8_to_nchw_f32(rgb: &[u8], width: usize, height: usize) -> Result<Vec<f32>> {
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| Error::Config("rgb8_to_nchw_f32 dimension overflow".into()))?;
    let expected = pixels
        .checked_mul(3)
        .ok_or_else(|| Error::Config("rgb8_to_nchw_f32 byte length overflow".into()))?;
    if rgb.len() != expected {
        return Err(Error::Config(format!(
            "rgb8_to_nchw_f32 expected {expected} bytes for {width}x{height} RGB8, got {}",
            rgb.len()
        )));
    }
    let mut nchw = vec![0.0f32; expected];
    let inv255 = 1.0f32 / 255.0f32;
    let (r_plane, rest) = nchw.split_at_mut(pixels);
    let (g_plane, b_plane) = rest.split_at_mut(pixels);
    for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        r_plane[i] = f32::from(px[0]) * inv255;
        g_plane[i] = f32::from(px[1]) * inv255;
        b_plane[i] = f32::from(px[2]) * inv255;
    }
    Ok(nchw)
}

/// Convert NCHW `[1, 3, H, W]` `f32` in `[0, 1]` back into packed RGB8 (`clamp(0,1)*255 -> round`).
pub fn nchw_f32_to_rgb8(nchw: &[f32], width: usize, height: usize) -> Result<Vec<u8>> {
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| Error::Config("nchw_f32_to_rgb8 dimension overflow".into()))?;
    let expected = pixels
        .checked_mul(3)
        .ok_or_else(|| Error::Config("nchw_f32_to_rgb8 element length overflow".into()))?;
    if nchw.len() != expected {
        return Err(Error::Config(format!(
            "nchw_f32_to_rgb8 expected {expected} floats for {width}x{height} NCHW, got {}",
            nchw.len()
        )));
    }
    let r_plane = &nchw[0..pixels];
    let g_plane = &nchw[pixels..2 * pixels];
    let b_plane = &nchw[2 * pixels..expected];
    let mut rgb = vec![0u8; expected];
    for i in 0..pixels {
        rgb[3 * i] = (r_plane[i].clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
        rgb[3 * i + 1] = (g_plane[i].clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
        rgb[3 * i + 2] = (b_plane[i].clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
    }
    Ok(rgb)
}

/// Packed RGB8 image buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        let expected = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| Error::Config("RgbImage dimension overflow".into()))?;
        if width == 0 || height == 0 || data.len() != expected {
            return Err(Error::Config(format!(
                "RgbImage invalid buffer: len={} for {width}x{height}x3",
                data.len()
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }
}

/// Packed RGBA8 image buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbaImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        let expected = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| Error::Config("RgbaImage dimension overflow".into()))?;
        if width == 0 || height == 0 || data.len() != expected {
            return Err(Error::Config(format!(
                "RgbaImage invalid buffer: len={} for {width}x{height}x4",
                data.len()
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Split packed RGBA8 into an [`RgbImage`] and a single-channel alpha plane (`width * height`).
    pub fn split_rgb_alpha(&self) -> (RgbImage, Vec<u8>) {
        let pixels = self.width * self.height;
        let mut rgb = Vec::with_capacity(pixels * 3);
        let mut alpha = Vec::with_capacity(pixels);
        for px in self.data.as_chunks::<4>().0 {
            rgb.extend_from_slice(&px[0..3]);
            alpha.push(px[3]);
        }
        (
            RgbImage {
                width: self.width,
                height: self.height,
                data: rgb,
            },
            alpha,
        )
    }
}

/// Result of [`upscale_rgba_with_fn`] / end-to-end DAT2 upscaling.
///
/// Mirrors `upscale_models/__init__.py`: `alpha` is `Some(...)` if and only if the source alpha
/// channel's extrema are not `(255, 255)` (i.e. the input contains transparency).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpscaleOutput {
    pub width: usize,
    pub height: usize,
    pub passes: usize,
    pub rgb: Vec<u8>,
    pub alpha: Option<Vec<u8>>,
}

impl UpscaleOutput {
    /// Merge RGB (and optional alpha, defaulting to opaque `255`) into packed RGBA8 bytes.
    pub fn to_rgba8(&self) -> Vec<u8> {
        let pixels = self.width * self.height;
        let mut out = Vec::with_capacity(pixels * 4);
        match &self.alpha {
            Some(a) => {
                for (i, px) in self.rgb.as_chunks::<3>().0.iter().enumerate() {
                    out.extend_from_slice(px);
                    out.push(a[i]);
                }
            }
            None => {
                for px in self.rgb.as_chunks::<3>().0 {
                    out.extend_from_slice(px);
                    out.push(255);
                }
            }
        }
        out
    }
}

/// Exact `(min, max)` extrema of a `u8` plane (matching PIL `alpha.getextrema()`).
pub fn plane_extrema_u8(plane: &[u8]) -> Option<(u8, u8)> {
    let mut iter = plane.iter().copied();
    let first = iter.next()?;
    let mut lo = first;
    let mut hi = first;
    for v in iter {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    Some((lo, hi))
}

#[inline]
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

#[inline]
fn lanczos3_kernel(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 3.0 {
        sinc(ax) * sinc(ax / 3.0)
    } else {
        0.0
    }
}

struct AxisWeights {
    starts: Vec<usize>,
    counts: Vec<usize>,
    weights: Vec<f64>,
}

fn build_lanczos3_axis_weights(src_len: usize, dst_len: usize) -> AxisWeights {
    let scale = (src_len as f64) / (dst_len as f64);
    let filter_scale = scale.max(1.0);
    let support = 3.0 * filter_scale;

    let mut starts = Vec::with_capacity(dst_len);
    let mut counts = Vec::with_capacity(dst_len);
    let mut weights = Vec::new();

    for dst_i in 0..dst_len {
        let center = (dst_i as f64 + 0.5) * scale;
        let xmin = ((center - support).floor() as isize).max(0) as usize;
        let xmax = ((center + support).ceil() as isize).min(src_len as isize) as usize;
        let start_offset = weights.len();
        let mut sum = 0.0f64;
        for src_i in xmin..xmax {
            let w = lanczos3_kernel(((src_i as f64) + 0.5 - center) / filter_scale);
            weights.push(w);
            sum += w;
        }
        let count = xmax.saturating_sub(xmin);
        if sum.abs() > 1e-15 {
            for w in &mut weights[start_offset..start_offset + count] {
                *w /= sum;
            }
        } else if count > 0 {
            let uniform = 1.0 / (count as f64);
            for w in &mut weights[start_offset..start_offset + count] {
                *w = uniform;
            }
        }
        starts.push(xmin);
        counts.push(count);
    }

    AxisWeights {
        starts,
        counts,
        weights,
    }
}

/// Separable Lanczos-3 resize (`a = 3`, matching PIL `Image.Resampling.LANCZOS`) for a single `u8` plane.
pub fn resize_lanczos3_plane_u8(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Result<Vec<u8>> {
    let expected_src = src_w
        .checked_mul(src_h)
        .ok_or_else(|| Error::Config("resize_lanczos3_plane_u8 src dimension overflow".into()))?;
    let horiz_len = src_h
        .checked_mul(dst_w)
        .ok_or_else(|| Error::Config("resize_lanczos3_plane_u8 intermediate dimension overflow".into()))?;
    let dst_len = dst_h
        .checked_mul(dst_w)
        .ok_or_else(|| Error::Config("resize_lanczos3_plane_u8 dst dimension overflow".into()))?;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || src.len() != expected_src {
        return Err(Error::Config(format!(
            "resize_lanczos3_plane_u8 invalid dims: src={src_w}x{src_h} (len={}), dst={dst_w}x{dst_h}",
            src.len()
        )));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(src.to_vec());
    }

    let wx = build_lanczos3_axis_weights(src_w, dst_w);
    let wy = build_lanczos3_axis_weights(src_h, dst_h);

    // Horizontal pass: [src_h, src_w] -> [src_h, dst_w] in f64
    let mut horiz = vec![0.0f64; horiz_len];
    for r in 0..src_h {
        let srow = &src[r * src_w..(r + 1) * src_w];
        let drow = &mut horiz[r * dst_w..(r + 1) * dst_w];
        let mut w_off = 0usize;
        for (c, out_px) in drow.iter_mut().enumerate().take(dst_w) {
            let start = wx.starts[c];
            let count = wx.counts[c];
            let mut acc = 0.0f64;
            for k in 0..count {
                acc += f64::from(srow[start + k]) * wx.weights[w_off + k];
            }
            w_off += count;
            *out_px = acc;
        }
    }

    // Vertical pass: [src_h, dst_w] -> [dst_h, dst_w]
    let mut dst = vec![0u8; dst_len];
    let mut w_off = 0usize;
    for r in 0..dst_h {
        let start = wy.starts[r];
        let count = wy.counts[r];
        let drow = &mut dst[r * dst_w..(r + 1) * dst_w];
        for (c, out_px) in drow.iter_mut().enumerate().take(dst_w) {
            let mut acc = 0.0f64;
            for k in 0..count {
                acc += horiz[(start + k) * dst_w + c] * wy.weights[w_off + k];
            }
            *out_px = acc.clamp(0.0, 255.0).round_ties_even() as u8;
        }
        w_off += count;
    }
    Ok(dst)
}

/// Separable Lanczos-3 resize (`a = 3`, matching PIL `Image.Resampling.LANCZOS`) for packed RGB8.
pub fn resize_lanczos3_rgb8(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Result<Vec<u8>> {
    let expected_src = src_w
        .checked_mul(src_h)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Error::Config("resize_lanczos3_rgb8 src dimension overflow".into()))?;
    let horiz_len = src_h
        .checked_mul(dst_w)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Error::Config("resize_lanczos3_rgb8 intermediate dimension overflow".into()))?;
    let dst_len = dst_h
        .checked_mul(dst_w)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Error::Config("resize_lanczos3_rgb8 dst dimension overflow".into()))?;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || src.len() != expected_src {
        return Err(Error::Config(format!(
            "resize_lanczos3_rgb8 invalid dims: src={src_w}x{src_h} (len={}), dst={dst_w}x{dst_h}",
            src.len()
        )));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(src.to_vec());
    }

    let wx = build_lanczos3_axis_weights(src_w, dst_w);
    let wy = build_lanczos3_axis_weights(src_h, dst_h);

    let mut horiz = vec![0.0f64; horiz_len];
    for r in 0..src_h {
        let srow = &src[r * src_w * 3..(r + 1) * src_w * 3];
        let drow = &mut horiz[r * dst_w * 3..(r + 1) * dst_w * 3];
        let mut w_off = 0usize;
        for c in 0..dst_w {
            let start = wx.starts[c];
            let count = wx.counts[c];
            let (mut a0, mut a1, mut a2) = (0.0f64, 0.0f64, 0.0f64);
            for k in 0..count {
                let w = wx.weights[w_off + k];
                let idx = (start + k) * 3;
                a0 += f64::from(srow[idx]) * w;
                a1 += f64::from(srow[idx + 1]) * w;
                a2 += f64::from(srow[idx + 2]) * w;
            }
            w_off += count;
            drow[c * 3] = a0;
            drow[c * 3 + 1] = a1;
            drow[c * 3 + 2] = a2;
        }
    }

    let mut dst = vec![0u8; dst_len];
    let mut w_off = 0usize;
    for r in 0..dst_h {
        let start = wy.starts[r];
        let count = wy.counts[r];
        let drow = &mut dst[r * dst_w * 3..(r + 1) * dst_w * 3];
        for c in 0..dst_w {
            let (mut a0, mut a1, mut a2) = (0.0f64, 0.0f64, 0.0f64);
            for k in 0..count {
                let w = wy.weights[w_off + k];
                let idx = ((start + k) * dst_w + c) * 3;
                a0 += horiz[idx] * w;
                a1 += horiz[idx + 1] * w;
                a2 += horiz[idx + 2] * w;
            }
            drow[c * 3] = a0.clamp(0.0, 255.0).round_ties_even() as u8;
            drow[c * 3 + 1] = a1.clamp(0.0, 255.0).round_ties_even() as u8;
            drow[c * 3 + 2] = a2.clamp(0.0, 255.0).round_ties_even() as u8;
        }
        w_off += count;
    }
    Ok(dst)
}

/// Full `upscale_image` orchestration over any RGB pass closure: multi-pass upscale + Lanczos-3
/// resize to `picture_size(resolution)` + alpha pass-through when `extrema != (255, 255)`.
pub fn upscale_rgba_with_fn(
    input: &RgbaImage,
    resolution: Resolution,
    net_scale: usize,
    mut run_rgb_pass: impl FnMut(&RgbImage) -> Result<RgbImage>,
) -> Result<UpscaleOutput> {
    let (target_w, target_h) = picture_size(input.width, input.height, resolution)?;
    let num_passes = passes(input.width, input.height, (target_w, target_h), net_scale)?;
    let (mut made, alpha) = input.split_rgb_alpha();
    for _ in 0..num_passes {
        made = run_rgb_pass(&made)?;
    }
    let resized_rgb = resize_lanczos3_rgb8(&made.data, made.width, made.height, target_w, target_h)?;
    let resized_alpha = match plane_extrema_u8(&alpha) {
        Some((255, 255)) | None => None,
        Some(_) => Some(resize_lanczos3_plane_u8(
            &alpha,
            input.width,
            input.height,
            target_w,
            target_h,
        )?),
    };
    Ok(UpscaleOutput {
        width: target_w,
        height: target_h,
        passes: num_passes,
        rgb: resized_rgb,
        alpha: resized_alpha,
    })
}
