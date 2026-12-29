//! Pure-Rust image resampling (Lanczos-3 with flat `AxisWeights`, bilinear, Catmull-Rom bicubic,
//! area/box downsampling) with explicit [`RoundingMode`], plus crop/restore/replicate-pad helpers.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{MediaError, Result};

/// Quantization rounding mode when converting floating-point resampled pixels to `u8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoundingMode {
    /// Standard round-half-away-from-zero (`f64::round`, e.g. `flux-2`, `minimax-h3-app`).
    #[default]
    HalfAwayFromZero,
    /// IEEE-754 banker's rounding (`f64::round_ties_even`, matching Python/Pillow/NumPy in
    /// `birefnet`).
    TiesToEven,
}

impl RoundingMode {
    #[inline]
    pub fn round_f64_to_u8(self, v: f64) -> u8 {
        if !v.is_finite() {
            return 0;
        }
        let clamped = v.clamp(0.0, 255.0);
        match self {
            Self::HalfAwayFromZero => clamped.round() as u8,
            Self::TiesToEven => clamped.round_ties_even() as u8,
        }
    }

    #[inline]
    pub fn round_f32_to_u8(self, v: f32) -> u8 {
        if !v.is_finite() {
            return 0;
        }
        let clamped = v.clamp(0.0, 255.0);
        match self {
            Self::HalfAwayFromZero => clamped.round() as u8,
            Self::TiesToEven => clamped.round_ties_even() as u8,
        }
    }
}

/// Axis-aligned pixel bounding box for crop/restore operations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CropRegion {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

// ============================================================================
// Flat `AxisWeights` & Separable Lanczos-3 Resampling (Zero Per-Pixel Allocs)
// ============================================================================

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

#[inline]
fn bilinear_kernel(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1.0 { 1.0 - ax } else { 0.0 }
}

struct AxisWeights {
    starts: Vec<usize>,
    counts: Vec<usize>,
    offsets: Vec<usize>,
    weights: Vec<f64>,
}

fn build_axis_weights(
    src_len: usize,
    dst_len: usize,
    radius: f64,
    kernel: fn(f64) -> f64,
) -> AxisWeights {
    let scale = (src_len as f64) / (dst_len as f64);
    let filter_scale = scale.max(1.0);
    let support = radius * filter_scale;

    let mut starts = Vec::with_capacity(dst_len);
    let mut counts = Vec::with_capacity(dst_len);
    let mut offsets = Vec::with_capacity(dst_len);
    let mut weights = Vec::with_capacity(dst_len * ((2.0 * support).ceil() as usize + 2));

    for dst_i in 0..dst_len {
        let center = (dst_i as f64 + 0.5) * scale;
        let xmin = ((center - support).floor() as isize).max(0) as usize;
        let xmax = ((center + support).ceil() as isize).min(src_len as isize) as usize;
        let start_offset = weights.len();
        let mut sum = 0.0_f64;
        for src_i in xmin..xmax {
            let w = kernel(((src_i as f64) + 0.5 - center) / filter_scale);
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
        offsets.push(start_offset);
    }

    AxisWeights {
        starts,
        counts,
        offsets,
        weights,
    }
}

fn build_lanczos3_axis_weights(src_len: usize, dst_len: usize) -> AxisWeights {
    build_axis_weights(src_len, dst_len, 3.0, lanczos3_kernel)
}

fn build_bilinear_axis_weights(src_len: usize, dst_len: usize) -> AxisWeights {
    build_axis_weights(src_len, dst_len, 1.0, bilinear_kernel)
}

fn apply_separable_rgb8(
    src: &[u8],
    (src_w, src_h): (usize, usize),
    (dst_w, dst_h): (usize, usize),
    wx: &AxisWeights,
    wy: &AxisWeights,
    rounding: RoundingMode,
) -> Vec<u8> {
    let mut horiz = vec![0.0_f64; src_h * dst_w * 3];
    horiz
        .par_chunks_mut(dst_w * 3)
        .enumerate()
        .for_each(|(r, drow)| {
            let srow = &src[r * src_w * 3..(r + 1) * src_w * 3];
            for c in 0..dst_w {
                let start = wx.starts[c];
                let count = wx.counts[c];
                let w_off = wx.offsets[c];
                let (mut a0, mut a1, mut a2) = (0.0_f64, 0.0_f64, 0.0_f64);
                for k in 0..count {
                    let w = wx.weights[w_off + k];
                    let idx = (start + k) * 3;
                    a0 += f64::from(srow[idx]) * w;
                    a1 += f64::from(srow[idx + 1]) * w;
                    a2 += f64::from(srow[idx + 2]) * w;
                }
                drow[c * 3] = a0;
                drow[c * 3 + 1] = a1;
                drow[c * 3 + 2] = a2;
            }
        });

    let mut dst = vec![0u8; dst_h * dst_w * 3];
    dst.par_chunks_mut(dst_w * 3)
        .enumerate()
        .for_each(|(r, drow)| {
            let start = wy.starts[r];
            let count = wy.counts[r];
            let w_off = wy.offsets[r];
            for c in 0..dst_w {
                let (mut a0, mut a1, mut a2) = (0.0_f64, 0.0_f64, 0.0_f64);
                for k in 0..count {
                    let w = wy.weights[w_off + k];
                    let idx = ((start + k) * dst_w + c) * 3;
                    a0 += horiz[idx] * w;
                    a1 += horiz[idx + 1] * w;
                    a2 += horiz[idx + 2] * w;
                }
                drow[c * 3] = rounding.round_f64_to_u8(a0);
                drow[c * 3 + 1] = rounding.round_f64_to_u8(a1);
                drow[c * 3 + 2] = rounding.round_f64_to_u8(a2);
            }
        });
    dst
}

fn apply_separable_plane_u8(
    src: &[u8],
    (src_w, src_h): (usize, usize),
    (dst_w, dst_h): (usize, usize),
    wx: &AxisWeights,
    wy: &AxisWeights,
    rounding: RoundingMode,
) -> Vec<u8> {
    let mut horiz = vec![0.0_f64; src_h * dst_w];
    horiz
        .par_chunks_mut(dst_w)
        .enumerate()
        .for_each(|(r, drow)| {
            let srow = &src[r * src_w..(r + 1) * src_w];
            for (c, out_px) in drow.iter_mut().enumerate().take(dst_w) {
                let start = wx.starts[c];
                let count = wx.counts[c];
                let w_off = wx.offsets[c];
                let mut acc = 0.0_f64;
                for k in 0..count {
                    acc += f64::from(srow[start + k]) * wx.weights[w_off + k];
                }
                *out_px = acc;
            }
        });

    let mut dst = vec![0u8; dst_h * dst_w];
    dst.par_chunks_mut(dst_w)
        .enumerate()
        .for_each(|(r, drow)| {
            let start = wy.starts[r];
            let count = wy.counts[r];
            let w_off = wy.offsets[r];
            for (c, out_px) in drow.iter_mut().enumerate().take(dst_w) {
                let mut acc = 0.0_f64;
                for k in 0..count {
                    acc += horiz[(start + k) * dst_w + c] * wy.weights[w_off + k];
                }
                *out_px = rounding.round_f64_to_u8(acc);
            }
        });
    dst
}

/// Separable Lanczos-3 resize (`a = 3`, matching PIL `Image.Resampling.LANCZOS`) for a single `u8` plane.
pub fn resize_lanczos3_plane_u8(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    rounding: RoundingMode,
) -> Result<Vec<u8>> {
    let expected_src = src_w
        .checked_mul(src_h)
        .ok_or_else(|| MediaError::Geometry("resize_lanczos3_plane_u8 src overflow".into()))?;
    let _horiz_len = src_h
        .checked_mul(dst_w)
        .ok_or_else(|| MediaError::Geometry("resize_lanczos3_plane_u8 horiz overflow".into()))?;
    let _dst_len = dst_h
        .checked_mul(dst_w)
        .ok_or_else(|| MediaError::Geometry("resize_lanczos3_plane_u8 dst overflow".into()))?;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || src.len() != expected_src {
        return Err(MediaError::Geometry(format!(
            "resize_lanczos3_plane_u8 invalid dims: src={src_w}x{src_h} (len={}), dst={dst_w}x{dst_h}",
            src.len()
        )));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(src.to_vec());
    }

    let wx = build_lanczos3_axis_weights(src_w, dst_w);
    let wy = build_lanczos3_axis_weights(src_h, dst_h);
    Ok(apply_separable_plane_u8(
        src,
        (src_w, src_h),
        (dst_w, dst_h),
        &wx,
        &wy,
        rounding,
    ))
}

/// Separable bilinear resize (strictly non-negative, monotone non-ringing tent kernel matching
/// PIL `Image.Resampling.BILINEAR`) for a single `u8` plane such as an RGBA alpha matte.
pub fn resize_bilinear_plane_u8(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    rounding: RoundingMode,
) -> Result<Vec<u8>> {
    let expected_src = src_w
        .checked_mul(src_h)
        .ok_or_else(|| MediaError::Geometry("resize_bilinear_plane_u8 src overflow".into()))?;
    let _horiz_len = src_h
        .checked_mul(dst_w)
        .ok_or_else(|| MediaError::Geometry("resize_bilinear_plane_u8 horiz overflow".into()))?;
    let _dst_len = dst_h
        .checked_mul(dst_w)
        .ok_or_else(|| MediaError::Geometry("resize_bilinear_plane_u8 dst overflow".into()))?;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || src.len() != expected_src {
        return Err(MediaError::Geometry(format!(
            "resize_bilinear_plane_u8 invalid dims: src={src_w}x{src_h} (len={}), dst={dst_w}x{dst_h}",
            src.len()
        )));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(src.to_vec());
    }

    let wx = build_bilinear_axis_weights(src_w, dst_w);
    let wy = build_bilinear_axis_weights(src_h, dst_h);
    Ok(apply_separable_plane_u8(
        src,
        (src_w, src_h),
        (dst_w, dst_h),
        &wx,
        &wy,
        rounding,
    ))
}

/// Precomputed separable Lanczos-3 (`a = 3`) resampling plan for `(src_w, src_h) -> (dst_w, dst_h)`
/// supporting fast ROI-only resizing that is bit-identical to full-frame [`resize_lanczos3_rgb8`].
pub struct Lanczos3Plan {
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    wx: AxisWeights,
    wy: AxisWeights,
}

impl Lanczos3Plan {
    /// Precompute horizontal and vertical Lanczos-3 filter weights for `(src_w, src_h) -> (dst_w, dst_h)`.
    pub fn new(src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Result<Self> {
        let _ = src_w
            .checked_mul(src_h)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| MediaError::Geometry("Lanczos3Plan src overflow".into()))?;
        let _ = src_h
            .checked_mul(dst_w)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| MediaError::Geometry("Lanczos3Plan horiz overflow".into()))?;
        let _ = dst_h
            .checked_mul(dst_w)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| MediaError::Geometry("Lanczos3Plan dst overflow".into()))?;
        if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
            return Err(MediaError::Geometry(format!(
                "Lanczos3Plan invalid dims: src={src_w}x{src_h}, dst={dst_w}x{dst_h}"
            )));
        }
        Ok(Self {
            src_w,
            src_h,
            dst_w,
            dst_h,
            wx: build_lanczos3_axis_weights(src_w, dst_w),
            wy: build_lanczos3_axis_weights(src_h, dst_h),
        })
    }

    /// Resize ONLY the destination rectangle `roi` (inside `0..dst_w, 0..dst_h`) from packed
    /// `src` (`src_w x src_h x 3`) into `out` (`roi.width * roi.height * 3`), reusing
    /// `horiz_scratch` across frames (serial — ideal inside a per-frame Rayon loop).
    ///
    /// Every output pixel `(roi.x + dx, roi.y + dy)` is bit-for-bit identical to the
    /// corresponding pixel of full-frame [`resize_lanczos3_rgb8`].
    pub fn resize_roi_rgb8_into(
        &self,
        src: &[u8],
        roi: CropRegion,
        rounding: RoundingMode,
        horiz_scratch: &mut Vec<f64>,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        self.resize_roi_rgb8_impl(src, roi, rounding, horiz_scratch, out, false)
    }

    /// Rayon-parallel row variant of [`Self::resize_roi_rgb8_into`] (ideal when resizing a single
    /// frame on the calling thread).
    pub fn resize_roi_rgb8_par_into(
        &self,
        src: &[u8],
        roi: CropRegion,
        rounding: RoundingMode,
        horiz_scratch: &mut Vec<f64>,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        self.resize_roi_rgb8_impl(src, roi, rounding, horiz_scratch, out, true)
    }

    fn resize_roi_rgb8_impl(
        &self,
        src: &[u8],
        roi: CropRegion,
        rounding: RoundingMode,
        horiz_scratch: &mut Vec<f64>,
        out: &mut Vec<u8>,
        parallel: bool,
    ) -> Result<()> {
        let expected_src = self.src_w * self.src_h * 3;
        if src.len() != expected_src {
            return Err(MediaError::Geometry(format!(
                "Lanczos3Plan::resize_roi_rgb8 src len {} != expected {expected_src} ({}x{}x3)",
                src.len(),
                self.src_w,
                self.src_h
            )));
        }
        if roi.width == 0
            || roi.height == 0
            || roi.x.saturating_add(roi.width) > self.dst_w
            || roi.y.saturating_add(roi.height) > self.dst_h
        {
            return Err(MediaError::Geometry(format!(
                "Lanczos3Plan::resize_roi_rgb8 roi {roi:?} out of bounds for {}x{}",
                self.dst_w, self.dst_h
            )));
        }

        let roi_w = roi.width;
        let roi_h = roi.height;
        out.resize(roi_w * roi_h * 3, 0);

        if self.src_w == self.dst_w && self.src_h == self.dst_h {
            for dy in 0..roi_h {
                let s_off = ((roi.y + dy) * self.src_w + roi.x) * 3;
                let d_off = dy * roi_w * 3;
                out[d_off..d_off + roi_w * 3].copy_from_slice(&src[s_off..s_off + roi_w * 3]);
            }
            return Ok(());
        }

        // Exact tight source-row span needed by `wy` over `roi.y..roi.y + roi_h`.
        let mut sy_lo = self.src_h;
        let mut sy_hi = 0usize;
        for ry in roi.y..roi.y + roi_h {
            let s = self.wy.starts[ry];
            let e = s + self.wy.counts[ry];
            if e > s {
                sy_lo = sy_lo.min(s);
                sy_hi = sy_hi.max(e);
            }
        }
        if sy_lo >= sy_hi {
            out.fill(0);
            return Ok(());
        }

        let needed_src_rows = sy_hi - sy_lo;
        let horiz_len = needed_src_rows * roi_w * 3;
        horiz_scratch.resize(horiz_len, 0.0);

        let horiz_row = |hr: usize, drow: &mut [f64]| {
            let sy = sy_lo + hr;
            let srow = &src[sy * self.src_w * 3..(sy + 1) * self.src_w * 3];
            for dx in 0..roi_w {
                let c = roi.x + dx;
                let start = self.wx.starts[c];
                let count = self.wx.counts[c];
                let w_off = self.wx.offsets[c];
                let (mut a0, mut a1, mut a2) = (0.0_f64, 0.0_f64, 0.0_f64);
                for k in 0..count {
                    let w = self.wx.weights[w_off + k];
                    let idx = (start + k) * 3;
                    a0 += f64::from(srow[idx]) * w;
                    a1 += f64::from(srow[idx + 1]) * w;
                    a2 += f64::from(srow[idx + 2]) * w;
                }
                let dp = dx * 3;
                drow[dp] = a0;
                drow[dp + 1] = a1;
                drow[dp + 2] = a2;
            }
        };

        let use_par = parallel && roi_w.saturating_mul(roi_h) >= 16_384;
        if use_par {
            horiz_scratch
                .par_chunks_mut(roi_w * 3)
                .enumerate()
                .for_each(|(hr, drow)| horiz_row(hr, drow));
        } else {
            for (hr, drow) in horiz_scratch.chunks_mut(roi_w * 3).enumerate() {
                horiz_row(hr, drow);
            }
        }

        let horiz_ref: &[f64] = horiz_scratch.as_slice();
        let vert_row = |dy: usize, drow: &mut [u8]| {
            let r = roi.y + dy;
            let start = self.wy.starts[r];
            let count = self.wy.counts[r];
            let w_off = self.wy.offsets[r];
            for dx in 0..roi_w {
                let (mut a0, mut a1, mut a2) = (0.0_f64, 0.0_f64, 0.0_f64);
                for k in 0..count {
                    let w = self.wy.weights[w_off + k];
                    let hr = (start + k) - sy_lo;
                    let idx = (hr * roi_w + dx) * 3;
                    a0 += horiz_ref[idx] * w;
                    a1 += horiz_ref[idx + 1] * w;
                    a2 += horiz_ref[idx + 2] * w;
                }
                let dp = dx * 3;
                drow[dp] = rounding.round_f64_to_u8(a0);
                drow[dp + 1] = rounding.round_f64_to_u8(a1);
                drow[dp + 2] = rounding.round_f64_to_u8(a2);
            }
        };

        if use_par {
            out.par_chunks_mut(roi_w * 3)
                .enumerate()
                .for_each(|(dy, drow)| vert_row(dy, drow));
        } else {
            for (dy, drow) in out.chunks_mut(roi_w * 3).enumerate() {
                vert_row(dy, drow);
            }
        }
        Ok(())
    }
}

/// Separable Lanczos-3 resize (`a = 3`, matching PIL `Image.Resampling.LANCZOS`) for packed RGB8.
pub fn resize_lanczos3_rgb8(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    rounding: RoundingMode,
) -> Result<Vec<u8>> {
    let expected_src = src_w
        .checked_mul(src_h)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| MediaError::Geometry("resize_lanczos3_rgb8 src overflow".into()))?;
    let horiz_len = src_h
        .checked_mul(dst_w)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| MediaError::Geometry("resize_lanczos3_rgb8 horiz overflow".into()))?;
    let dst_len = dst_h
        .checked_mul(dst_w)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| MediaError::Geometry("resize_lanczos3_rgb8 dst overflow".into()))?;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || src.len() != expected_src {
        return Err(MediaError::Geometry(format!(
            "resize_lanczos3_rgb8 invalid dims: src={src_w}x{src_h} (len={}), dst={dst_w}x{dst_h}",
            src.len()
        )));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(src.to_vec());
    }

    let _ = (horiz_len, dst_len);
    let wx = build_lanczos3_axis_weights(src_w, dst_w);
    let wy = build_lanczos3_axis_weights(src_h, dst_h);
    Ok(apply_separable_rgb8(
        src,
        (src_w, src_h),
        (dst_w, dst_h),
        &wx,
        &wy,
        rounding,
    ))
}

/// Separable Lanczos-3 resize for planar CHW `[channels, src_h, src_w]` `f32` in `[0, 1]`
/// (clamping outputs to `[0.0, 1.0]`).
pub fn resize_lanczos3_chw_f32(
    src: &[f32],
    channels: usize,
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Result<Vec<f32>> {
    let expected = channels
        .checked_mul(src_h)
        .and_then(|v| v.checked_mul(src_w))
        .ok_or_else(|| MediaError::Geometry("resize_lanczos3_chw_f32 src overflow".into()))?;
    let tmp_len = channels
        .checked_mul(src_h)
        .and_then(|v| v.checked_mul(dst_w))
        .ok_or_else(|| MediaError::Geometry("resize_lanczos3_chw_f32 tmp overflow".into()))?;
    let out_len = channels
        .checked_mul(dst_h)
        .and_then(|v| v.checked_mul(dst_w))
        .ok_or_else(|| MediaError::Geometry("resize_lanczos3_chw_f32 out overflow".into()))?;
    if channels == 0 || src_h == 0 || src_w == 0 || dst_h == 0 || dst_w == 0 || src.len() != expected
    {
        return Err(MediaError::Geometry(format!(
            "resize_lanczos3_chw_f32 invalid shape: len={} for [{channels}, {src_h}, {src_w}] -> [{channels}, {dst_h}, {dst_w}]",
            src.len()
        )));
    }
    if src_h == dst_h && src_w == dst_w {
        return Ok(src.to_vec());
    }

    let wx = build_lanczos3_axis_weights(src_w, dst_w);
    let wy = build_lanczos3_axis_weights(src_h, dst_h);

    let mut tmp = vec![0.0_f64; tmp_len];
    for c in 0..channels {
        let s_base = c * src_h * src_w;
        let t_base = c * src_h * dst_w;
        for r in 0..src_h {
            let srow = &src[s_base + r * src_w..s_base + (r + 1) * src_w];
            let drow = &mut tmp[t_base + r * dst_w..t_base + (r + 1) * dst_w];
            let mut w_off = 0usize;
            for (x, out_px) in drow.iter_mut().enumerate().take(dst_w) {
                let start = wx.starts[x];
                let count = wx.counts[x];
                let mut acc = 0.0_f64;
                for k in 0..count {
                    acc += f64::from(srow[start + k]) * wx.weights[w_off + k];
                }
                w_off += count;
                *out_px = acc;
            }
        }
    }

    let mut out = vec![0.0_f32; out_len];
    for c in 0..channels {
        let t_base = c * src_h * dst_w;
        let o_base = c * dst_h * dst_w;
        let mut w_off = 0usize;
        for r in 0..dst_h {
            let start = wy.starts[r];
            let count = wy.counts[r];
            let orow = &mut out[o_base + r * dst_w..o_base + (r + 1) * dst_w];
            for (x, out_px) in orow.iter_mut().enumerate().take(dst_w) {
                let mut acc = 0.0_f64;
                for k in 0..count {
                    acc += tmp[t_base + (start + k) * dst_w + x] * wy.weights[w_off + k];
                }
                *out_px = (acc as f32).clamp(0.0, 1.0);
            }
            w_off += count;
        }
    }
    Ok(out)
}

// ============================================================================
// Bilinear Resampling (`align_corners = false` / `true`)
// ============================================================================

/// Antialiased separable bilinear RGB8 image resize (`src_w x src_h` -> `dst_w x dst_h`,
/// matching Pillow `Image.Resampling.BILINEAR` — exact 2-tap bilinear on upscales, widened
/// triangle filter on downscales to prevent aliasing) with explicit [`RoundingMode`].
pub fn resize_bilinear_rgb8(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    rounding: RoundingMode,
) -> Result<Vec<u8>> {
    resize_separable_rgb8(src, (src_w, src_h), (dst_w, dst_h), build_bilinear_axis_weights, rounding)
}

/// The whole picture stretched to `dst_w x dst_h`, as Pillow's `Image.resize(size, BICUBIC)` does: across first, then down,
/// with bytes in between.
pub fn resize_bicubic_rgb8(src: &[u8], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Result<Vec<u8>> {
    let pass = |src: &[u8], from, to| {
        let weights = |src_len, dst_len| build_axis_weights(src_len, dst_len, 2.0, cubic_weight_pillow);
        resize_separable_rgb8(src, from, to, weights, RoundingMode::HalfAwayFromZero)
    };
    let across = pass(src, (src_w, src_h), (dst_w, src_h))?;
    pass(&across, (dst_w, src_h), (dst_w, dst_h))
}

fn resize_separable_rgb8(
    src: &[u8],
    (src_w, src_h): (usize, usize),
    (dst_w, dst_h): (usize, usize),
    weights: impl Fn(usize, usize) -> AxisWeights,
    rounding: RoundingMode,
) -> Result<Vec<u8>> {
    let bytes = |w: usize, h: usize| w.checked_mul(h)?.checked_mul(3);
    let sizes = (bytes(src_w, src_h), bytes(dst_w, src_h), bytes(dst_w, dst_h));
    let (Some(expected @ 1..), Some(1..), Some(1..)) = sizes else {
        return Err(MediaError::Geometry(format!("RGB8 resize: invalid size {src_w}x{src_h} -> {dst_w}x{dst_h}")));
    };
    if src.len() != expected {
        return Err(MediaError::Geometry(format!("RGB8 resize: {} bytes for {src_w}x{src_h}", src.len())));
    }
    if (src_w, src_h) == (dst_w, dst_h) {
        return Ok(src.to_vec());
    }
    let (wx, wy) = (weights(src_w, dst_w), weights(src_h, dst_h));
    Ok(apply_separable_rgb8(src, (src_w, src_h), (dst_w, dst_h), &wx, &wy, rounding))
}

/// Antialiased separable bilinear resize over `num_planes` contiguous `[in_h, in_w]` `f32` planes
/// (matching Pillow `Image.Resampling.BILINEAR` — exact 2-tap bilinear on upscales and widened
/// antialiased triangle filter on downscales to avoid aliasing/jaggies on soft alpha mattes).
pub fn resize_bilinear_planes_f32(
    src: &[f32],
    num_planes: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> Result<Vec<f32>> {
    let in_hw = in_h
        .checked_mul(in_w)
        .ok_or_else(|| MediaError::Geometry("resize_bilinear_planes_f32 in_hw overflow".into()))?;
    let expected = num_planes
        .checked_mul(in_hw)
        .ok_or_else(|| MediaError::Geometry("resize_bilinear_planes_f32 input overflow".into()))?;
    let tmp_plane = in_h
        .checked_mul(out_w)
        .ok_or_else(|| MediaError::Geometry("resize_bilinear_planes_f32 tmp overflow".into()))?;
    let out_hw = out_h
        .checked_mul(out_w)
        .ok_or_else(|| MediaError::Geometry("resize_bilinear_planes_f32 out_hw overflow".into()))?;
    let out_len = num_planes
        .checked_mul(out_hw)
        .ok_or_else(|| MediaError::Geometry("resize_bilinear_planes_f32 output overflow".into()))?;
    if num_planes == 0 || in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 || src.len() != expected
    {
        return Err(MediaError::Geometry(format!(
            "resize_bilinear_planes_f32 invalid shape: len={} for {num_planes}x{in_h}x{in_w} -> {out_h}x{out_w}",
            src.len()
        )));
    }
    if in_h == out_h && in_w == out_w {
        return Ok(src.to_vec());
    }

    let wx = build_bilinear_axis_weights(in_w, out_w);
    let wy = build_bilinear_axis_weights(in_h, out_h);

    let mut out = vec![0.0_f32; out_len];
    let mut horiz = vec![0.0_f64; tmp_plane];
    for p in 0..num_planes {
        let s_plane = &src[p * in_hw..(p + 1) * in_hw];
        horiz
            .par_chunks_mut(out_w)
            .enumerate()
            .for_each(|(r, drow)| {
                let srow = &s_plane[r * in_w..(r + 1) * in_w];
                for (c, out_px) in drow.iter_mut().enumerate().take(out_w) {
                    let start = wx.starts[c];
                    let count = wx.counts[c];
                    let w_off = wx.offsets[c];
                    let mut acc = 0.0_f64;
                    for k in 0..count {
                        acc += f64::from(srow[start + k]) * wx.weights[w_off + k];
                    }
                    *out_px = acc;
                }
            });

        let o_plane = &mut out[p * out_hw..(p + 1) * out_hw];
        o_plane
            .par_chunks_mut(out_w)
            .enumerate()
            .for_each(|(r, drow)| {
                let start = wy.starts[r];
                let count = wy.counts[r];
                let w_off = wy.offsets[r];
                for (c, out_px) in drow.iter_mut().enumerate().take(out_w) {
                    let mut acc = 0.0_f64;
                    for k in 0..count {
                        acc += horiz[(start + k) * out_w + c] * wy.weights[w_off + k];
                    }
                    *out_px = acc as f32;
                }
            });
    }
    Ok(out)
}

/// Bilinear interpolation over `num_planes` contiguous `[in_h, in_w]` `f32` planes
/// (matching PyTorch `F.interpolate(..., mode="bilinear", align_corners=...)`).
pub fn bilinear_interpolate_planes_f32(
    src: &[f32],
    num_planes: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    align_corners: bool,
) -> Result<Vec<f32>> {
    let in_hw = in_h
        .checked_mul(in_w)
        .ok_or_else(|| MediaError::Geometry("bilinear_interpolate in_hw overflow".into()))?;
    let expected = num_planes
        .checked_mul(in_hw)
        .ok_or_else(|| MediaError::Geometry("bilinear_interpolate input overflow".into()))?;
    if in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 || src.len() != expected {
        return Err(MediaError::Geometry(format!(
            "bilinear_interpolate invalid shape: len={} for {num_planes}x{in_h}x{in_w} -> {out_h}x{out_w}",
            src.len()
        )));
    }
    if in_h == out_h && in_w == out_w {
        return Ok(src.to_vec());
    }
    let out_hw = out_h
        .checked_mul(out_w)
        .ok_or_else(|| MediaError::Geometry("bilinear_interpolate out_hw overflow".into()))?;
    let out_len = num_planes
        .checked_mul(out_hw)
        .ok_or_else(|| MediaError::Geometry("bilinear_interpolate output overflow".into()))?;

    let mut y_coords = Vec::with_capacity(out_h);
    for oy in 0..out_h {
        let sy = if align_corners {
            if out_h == 1 {
                0.0
            } else {
                (oy as f64) * ((in_h - 1) as f64) / ((out_h - 1) as f64)
            }
        } else {
            (((oy as f64) + 0.5) * (in_h as f64) / (out_h as f64) - 0.5)
                .clamp(0.0, (in_h - 1) as f64)
        };
        let y0 = (sy.floor() as usize).min(in_h - 1);
        let y1 = (y0 + 1).min(in_h - 1);
        let wy = sy - (y0 as f64);
        y_coords.push((y0, y1, wy));
    }

    let mut x_coords = Vec::with_capacity(out_w);
    for ox in 0..out_w {
        let sx = if align_corners {
            if out_w == 1 {
                0.0
            } else {
                (ox as f64) * ((in_w - 1) as f64) / ((out_w - 1) as f64)
            }
        } else {
            (((ox as f64) + 0.5) * (in_w as f64) / (out_w as f64) - 0.5)
                .clamp(0.0, (in_w - 1) as f64)
        };
        let x0 = (sx.floor() as usize).min(in_w - 1);
        let x1 = (x0 + 1).min(in_w - 1);
        let wx = sx - (x0 as f64);
        x_coords.push((x0, x1, wx));
    }

    let mut out = vec![0.0_f32; out_len];
    for p in 0..num_planes {
        let s_base = p * in_hw;
        let o_base = p * out_hw;
        for (oy, &(y0, y1, wy)) in y_coords.iter().enumerate() {
            let r0 = s_base + y0 * in_w;
            let r1 = s_base + y1 * in_w;
            let dst_row = o_base + oy * out_w;
            for (ox, &(x0, x1, wx)) in x_coords.iter().enumerate() {
                let v00 = f64::from(src[r0 + x0]);
                let v01 = f64::from(src[r0 + x1]);
                let v10 = f64::from(src[r1 + x0]);
                let v11 = f64::from(src[r1 + x1]);
                let top = v00 * (1.0 - wx) + v01 * wx;
                let bot = v10 * (1.0 - wx) + v11 * wx;
                out[dst_row + ox] = (top * (1.0 - wy) + bot * wy) as f32;
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Separable Catmull-Rom / Keys Bicubic Resampling (`a = -0.5`, Pillow BICUBIC)
// ============================================================================

#[inline]
fn cubic_weight_keys_neg_half(x: f64) -> f64 {
    const A: f64 = -0.5;
    let ax = x.abs();
    if ax <= 1.0 {
        ((A + 2.0) * ax - (A + 3.0)) * ax * ax + 1.0
    } else if ax < 2.0 {
        (((A * ax - 5.0 * A) * ax + 8.0 * A) * ax) - 4.0 * A
    } else {
        0.0
    }
}

struct IndexedAxisWeights {
    counts: Vec<usize>,
    indices: Vec<usize>,
    weights: Vec<f64>,
}

fn build_bicubic_axis_weights(in_len: usize, out_len: usize) -> IndexedAxisWeights {
    let scale = (in_len as f64) / (out_len as f64);
    let filter_scale = scale.max(1.0);
    let support = 2.0 * filter_scale;

    let mut counts = Vec::with_capacity(out_len);
    let mut indices = Vec::with_capacity(out_len * ((2.0 * support).ceil() as usize + 2));
    let mut weights = Vec::with_capacity(out_len * ((2.0 * support).ceil() as usize + 2));

    for out_i in 0..out_len {
        let center = (out_i as f64 + 0.5) * scale - 0.5;
        let left = (center - support).floor() as isize;
        let right = (center + support).ceil() as isize;
        let start_off = weights.len();
        let mut w_sum = 0.0_f64;
        for idx in left..=right {
            let w = cubic_weight_keys_neg_half((idx as f64 - center) / filter_scale);
            if w != 0.0 {
                let clamped = idx.clamp(0, (in_len - 1) as isize) as usize;
                indices.push(clamped);
                weights.push(w);
                w_sum += w;
            }
        }
        let count = weights.len() - start_off;
        if w_sum.abs() > 1e-12 {
            for w in &mut weights[start_off..start_off + count] {
                *w /= w_sum;
            }
            counts.push(count);
        } else {
            indices.truncate(start_off);
            weights.truncate(start_off);
            let nearest = center.round().clamp(0.0, (in_len - 1) as f64) as usize;
            indices.push(nearest);
            weights.push(1.0);
            counts.push(1);
        }
    }

    IndexedAxisWeights {
        counts,
        indices,
        weights,
    }
}

/// Catmull-Rom cubic kernel (`a = -0.5`, matching `PIL.Image.BICUBIC` / PyTorch bicubic).
#[inline]
fn cubic_weight_pillow(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1.0 {
        (1.5 * ax - 2.5) * ax * ax + 1.0
    } else if ax < 2.0 {
        ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
    } else {
        0.0
    }
}

/// Separable bicubic RGB8 resize + `(px / 255.0 - mean) / std` normalization into `[3, dst_h, dst_w]`
/// `f32`, preserving bit-for-bit Pillow `ImagingResample` semantics:
/// - Filter support truncated to `[0, src_len)` with in-bounds weight renormalization.
/// - Intermediate horizontal pass clamped to `[0.0, 255.0]` before the vertical pass.
/// - Final vertical pass rescaled by `/ 255.0`, clamped to `[0.0, 1.0]`, cast to `f32`, and
///   normalized by `(px - mean[c]) / std[c]`.
pub fn resize_rgb8_bicubic_pillow_nchw_f32(
    rgb8: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<Vec<f32>> {
    let expected = src_w
        .checked_mul(src_h)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| MediaError::Geometry("resize_rgb8_bicubic_pillow src size overflow".into()))?;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || rgb8.len() < expected {
        return Err(MediaError::Geometry(format!(
            "resize_rgb8_bicubic_pillow invalid dims src={src_w}x{src_h} dst={dst_w}x{dst_h} bytes={}",
            rgb8.len()
        )));
    }
    if src_w == dst_w && src_h == dst_h {
        let plane = dst_h * dst_w;
        let mut out = vec![0.0_f32; 3 * plane];
        for idx in 0..plane {
            let p = idx * 3;
            for c in 0..3 {
                let px = f32::from(rgb8[p + c]) / 255.0;
                out[c * plane + idx] = (px - mean[c]) / std[c];
            }
        }
        return Ok(out);
    }

    let sample_1d = |src_len: usize, dst_len: usize| -> Vec<Vec<(usize, f64)>> {
        let scale = (src_len as f64) / (dst_len as f64);
        let support = if scale > 1.0 { 2.0 * scale } else { 2.0 };
        let inv_scale = if scale > 1.0 { 1.0 / scale } else { 1.0 };
        let mut table = Vec::with_capacity(dst_len);
        for d in 0..dst_len {
            let center = (d as f64 + 0.5) * scale - 0.5;
            let lo = ((center - support).floor() as isize).max(0);
            let hi = ((center + support).ceil() as isize).min((src_len as isize) - 1);
            let mut taps = Vec::new();
            let mut sum = 0.0_f64;
            for i in lo..=hi {
                let w = cubic_weight_pillow((i as f64 - center) * inv_scale);
                if w != 0.0 {
                    taps.push((i as usize, w));
                    sum += w;
                }
            }
            if sum != 0.0 {
                for (_, w) in &mut taps {
                    *w /= sum;
                }
            }
            table.push(taps);
        }
        table
    };

    let x_taps = sample_1d(src_w, dst_w);
    let y_taps = sample_1d(src_h, dst_h);

    // Horizontal pass: [src_h, dst_w, 3]
    let mut tmp = vec![0.0_f64; src_h * dst_w * 3];
    for sy in 0..src_h {
        let row_base = sy * src_w * 3;
        for (dx, taps) in x_taps.iter().enumerate() {
            let mut acc = [0.0_f64; 3];
            for &(sx, w) in taps {
                let p = row_base + sx * 3;
                acc[0] += f64::from(rgb8[p]) * w;
                acc[1] += f64::from(rgb8[p + 1]) * w;
                acc[2] += f64::from(rgb8[p + 2]) * w;
            }
            let out_p = (sy * dst_w + dx) * 3;
            tmp[out_p] = acc[0].clamp(0.0, 255.0);
            tmp[out_p + 1] = acc[1].clamp(0.0, 255.0);
            tmp[out_p + 2] = acc[2].clamp(0.0, 255.0);
        }
    }

    // Vertical pass + rescale/normalize into NCHW [3, dst_h, dst_w]
    let plane = dst_h * dst_w;
    let mut out = vec![0.0_f32; 3 * plane];
    for (dy, taps) in y_taps.iter().enumerate() {
        for dx in 0..dst_w {
            let mut acc = [0.0_f64; 3];
            for &(sy, w) in taps {
                let p = (sy * dst_w + dx) * 3;
                acc[0] += tmp[p] * w;
                acc[1] += tmp[p + 1] * w;
                acc[2] += tmp[p + 2] * w;
            }
            let dst_idx = dy * dst_w + dx;
            for c in 0..3 {
                let px = (acc[c] / 255.0).clamp(0.0, 1.0) as f32;
                out[c * plane + dst_idx] = (px - mean[c]) / std[c];
            }
        }
    }
    Ok(out)
}

/// Separable 2-pass Catmull-Rom / Keys (`a = -0.5`) bicubic resize of interleaved `[H, W, C]`
/// `f32` pixels in `[0.0, 1.0]` (matching Pillow `Resampling.BICUBIC`, output clamped to `[0, 1]`).
pub fn resize_bicubic_interleaved_f32(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    channels: usize,
) -> Result<Vec<f32>> {
    let expected = src_w
        .checked_mul(src_h)
        .and_then(|v| v.checked_mul(channels))
        .ok_or_else(|| MediaError::Geometry("resize_bicubic src size overflow".into()))?;
    let tmp_len = src_h
        .checked_mul(dst_w)
        .and_then(|v| v.checked_mul(channels))
        .ok_or_else(|| MediaError::Geometry("resize_bicubic tmp size overflow".into()))?;
    let dst_len = dst_h
        .checked_mul(dst_w)
        .and_then(|v| v.checked_mul(channels))
        .ok_or_else(|| MediaError::Geometry("resize_bicubic dst size overflow".into()))?;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || channels == 0 || src.len() != expected
    {
        return Err(MediaError::Geometry(format!(
            "resize_bicubic invalid dims: src={src_w}x{src_h}x{channels} (len={}), dst={dst_w}x{dst_h}",
            src.len()
        )));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(src.iter().map(|&v| v.clamp(0.0, 1.0)).collect());
    }

    let h_taps = build_bicubic_axis_weights(src_w, dst_w);
    let v_taps = build_bicubic_axis_weights(src_h, dst_h);

    let mut tmp = vec![0.0_f32; tmp_len];
    for y in 0..src_h {
        let mut off = 0usize;
        for (x, &count) in h_taps.counts.iter().enumerate() {
            let dst_base = (y * dst_w + x) * channels;
            for c in 0..channels {
                let mut acc = 0.0_f64;
                for k in 0..count {
                    let sx = h_taps.indices[off + k];
                    let w = h_taps.weights[off + k];
                    acc += f64::from(src[(y * src_w + sx) * channels + c]) * w;
                }
                tmp[dst_base + c] = acc as f32;
            }
            off += count;
        }
    }

    let mut dst = vec![0.0_f32; dst_len];
    let mut off = 0usize;
    for (y, &count) in v_taps.counts.iter().enumerate() {
        for x in 0..dst_w {
            let dst_base = (y * dst_w + x) * channels;
            for c in 0..channels {
                let mut acc = 0.0_f64;
                for k in 0..count {
                    let sy = v_taps.indices[off + k];
                    let w = v_taps.weights[off + k];
                    acc += f64::from(tmp[(sy * dst_w + x) * channels + c]) * w;
                }
                dst[dst_base + c] = (acc as f32).clamp(0.0, 1.0);
            }
        }
        off += count;
    }

    Ok(dst)
}

// ============================================================================
// Area / Box Downsampling
// ============================================================================

/// Downsample an RGB8 image proportionally so `w * h <= max_pixels` using exact integer box/area
/// averaging (used by `orbit` backdrop classification).
pub fn downsample_rgb8_max_pixels(
    rgb8: &[u8],
    width: usize,
    height: usize,
    max_pixels: usize,
) -> Result<(Vec<u8>, usize, usize)> {
    let expected = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| MediaError::Geometry("downsample_rgb8_max_pixels size overflow".into()))?;
    if width == 0 || height == 0 || max_pixels == 0 || rgb8.len() != expected {
        return Err(MediaError::Geometry(format!(
            "downsample_rgb8_max_pixels invalid args: {width}x{height} (len={}), max_pixels={max_pixels}",
            rgb8.len()
        )));
    }
    if width.saturating_mul(height) <= max_pixels {
        return Ok((rgb8.to_vec(), width, height));
    }
    let scale = ((max_pixels as f64) / ((width as f64) * (height as f64))).sqrt();
    let mut dst_w = ((width as f64) * scale).floor().max(1.0) as usize;
    let mut dst_h = ((height as f64) * scale).floor().max(1.0) as usize;
    while dst_w.saturating_mul(dst_h) > max_pixels {
        if dst_w >= dst_h && dst_w > 1 {
            dst_w -= 1;
        } else if dst_h > 1 {
            dst_h -= 1;
        } else {
            break;
        }
    }
    let mut out = vec![0u8; dst_w * dst_h * 3];
    for dy in 0..dst_h {
        let y0 = dy * height / dst_h;
        let y1 = ((dy + 1) * height / dst_h).max(y0 + 1).min(height);
        for dx in 0..dst_w {
            let x0 = dx * width / dst_w;
            let x1 = ((dx + 1) * width / dst_w).max(x0 + 1).min(width);
            let mut sum = [0u64; 3];
            let mut count = 0u64;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let off = (sy * width + sx) * 3;
                    sum[0] += u64::from(rgb8[off]);
                    sum[1] += u64::from(rgb8[off + 1]);
                    sum[2] += u64::from(rgb8[off + 2]);
                    count += 1;
                }
            }
            let dst_off = (dy * dst_w + dx) * 3;
            for c in 0..3 {
                out[dst_off + c] = ((sum[c] + count / 2) / count) as u8;
            }
        }
    }
    Ok((out, dst_w, dst_h))
}

/// Area interpolation matching PyTorch `F.interpolate(..., mode="area")` on planar CHW `f32`.
pub fn resize_area_chw_f32(
    src: &[f32],
    channels: usize,
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Result<Vec<f32>> {
    let expected = channels
        .checked_mul(src_h)
        .and_then(|v| v.checked_mul(src_w))
        .ok_or_else(|| MediaError::Geometry("resize_area_chw_f32 src overflow".into()))?;
    let out_len = channels
        .checked_mul(dst_h)
        .and_then(|v| v.checked_mul(dst_w))
        .ok_or_else(|| MediaError::Geometry("resize_area_chw_f32 dst overflow".into()))?;
    if channels == 0 || src_h == 0 || src_w == 0 || dst_h == 0 || dst_w == 0 || src.len() != expected
    {
        return Err(MediaError::Geometry(format!(
            "resize_area_chw_f32 invalid shape: len={} for [{channels}, {src_h}, {src_w}] -> [{channels}, {dst_h}, {dst_w}]",
            src.len()
        )));
    }
    if src_h == dst_h && src_w == dst_w {
        return Ok(src.to_vec());
    }
    let mut out = vec![0.0_f32; out_len];
    let y_bounds: Vec<(usize, usize)> = (0..dst_h)
        .map(|dy| {
            let y0 = (dy * src_h) / dst_h;
            let y1 = ((dy + 1) * src_h).div_ceil(dst_h).max(y0 + 1).min(src_h);
            (y0, y1)
        })
        .collect();
    let x_bounds: Vec<(usize, usize)> = (0..dst_w)
        .map(|dx| {
            let x0 = (dx * src_w) / dst_w;
            let x1 = ((dx + 1) * src_w).div_ceil(dst_w).max(x0 + 1).min(src_w);
            (x0, x1)
        })
        .collect();
    out.par_chunks_mut(dst_w)
        .enumerate()
        .for_each(|(row_idx, out_row)| {
            let c = row_idx / dst_h;
            let dy = row_idx % dst_h;
            let (y0, y1) = y_bounds[dy];
            let s_base = c * src_h * src_w;
            let row_count = y1 - y0;
            for (dx, &(x0, x1)) in x_bounds.iter().enumerate() {
                let mut sum = 0.0_f64;
                for sy in y0..y1 {
                    let row = &src[s_base + sy * src_w..s_base + (sy + 1) * src_w];
                    for &v in &row[x0..x1] {
                        sum += f64::from(v);
                    }
                }
                let area = (row_count * (x1 - x0)) as f64;
                out_row[dx] = (sum / area) as f32;
            }
        });
    Ok(out)
}

// ============================================================================
// Crop, Restore, Center-Crop & Replicate-Pad Helpers
// ============================================================================

/// Crop an interleaved 8-bit RGB image `[height * width * 3]` to `region`.
pub fn crop_rgb_u8(
    rgb: &[u8],
    width: usize,
    height: usize,
    region: CropRegion,
) -> Result<Vec<u8>> {
    let expected = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| MediaError::Geometry("RGB crop dimensions overflow".into()))?;
    if rgb.len() != expected {
        return Err(MediaError::Geometry(format!(
            "RGB buffer length {} != expected {} ({width}x{height}x3)",
            rgb.len(),
            expected
        )));
    }
    if region.width == 0
        || region.height == 0
        || region.x.saturating_add(region.width) > width
        || region.y.saturating_add(region.height) > height
    {
        return Err(MediaError::Geometry(format!(
            "crop region {region:?} out of bounds for {width}x{height}"
        )));
    }
    let mut out = Vec::with_capacity(region.width * region.height * 3);
    for dy in 0..region.height {
        let src_start = ((region.y + dy) * width + region.x) * 3;
        let src_end = src_start + region.width * 3;
        out.extend_from_slice(&rgb[src_start..src_end]);
    }
    Ok(out)
}

/// Paste a cropped RGB patch `[region.height * region.width * 3]` back into a copy of `base_rgb`
/// at `region`.
pub fn restore_rgb_u8(
    base_rgb: &[u8],
    width: usize,
    height: usize,
    patch_rgb: &[u8],
    region: CropRegion,
) -> Result<Vec<u8>> {
    let expected_base = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| MediaError::Geometry("RGB restore base dimensions overflow".into()))?;
    let expected_patch = region
        .width
        .checked_mul(region.height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| MediaError::Geometry("RGB restore patch dimensions overflow".into()))?;
    if base_rgb.len() != expected_base {
        return Err(MediaError::Geometry(format!(
            "base RGB length {} != expected {}",
            base_rgb.len(),
            expected_base
        )));
    }
    if patch_rgb.len() != expected_patch {
        return Err(MediaError::Geometry(format!(
            "patch RGB length {} != expected {}",
            patch_rgb.len(),
            expected_patch
        )));
    }
    if region.width == 0
        || region.height == 0
        || region.x.saturating_add(region.width) > width
        || region.y.saturating_add(region.height) > height
    {
        return Err(MediaError::Geometry(format!(
            "restore region {region:?} out of bounds for {width}x{height}"
        )));
    }

    let mut out = base_rgb.to_vec();
    for dy in 0..region.height {
        let dst_start = ((region.y + dy) * width + region.x) * 3;
        let src_start = dy * region.width * 3;
        out[dst_start..dst_start + region.width * 3]
            .copy_from_slice(&patch_rgb[src_start..src_start + region.width * 3]);
    }
    Ok(out)
}

/// Center-crop an interleaved RGB8 buffer (`[src_h, src_w, 3]`) to `(dst_w, dst_h)`.
pub fn center_crop_rgb_u8(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>> {
    if dst_w > src_w || dst_h > src_h || dst_w == 0 || dst_h == 0 {
        return Err(MediaError::Geometry(format!(
            "invalid center crop {dst_w}x{dst_h} from {src_w}x{src_h}"
        )));
    }
    let region = CropRegion {
        x: ((src_w - dst_w) / 2) as usize,
        y: ((src_h - dst_h) / 2) as usize,
        width: dst_w as usize,
        height: dst_h as usize,
    };
    crop_rgb_u8(rgb, src_w as usize, src_h as usize, region)
}

/// Center-crop an interleaved RGBA8 buffer (`[src_h, src_w, 4]`) to `(dst_w, dst_h)`.
pub fn center_crop_rgba_u8(
    rgba: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>> {
    if dst_w > src_w || dst_h > src_h || dst_w == 0 || dst_h == 0 {
        return Err(MediaError::Geometry(format!(
            "invalid center crop {dst_w}x{dst_h} from {src_w}x{src_h}"
        )));
    }
    let region = CropRegion {
        x: ((src_w - dst_w) / 2) as usize,
        y: ((src_h - dst_h) / 2) as usize,
        width: dst_w as usize,
        height: dst_h as usize,
    };
    crop_interleaved_slice(rgba, src_w as usize, src_h as usize, 4, region)
}

// ============================================================================
// Zero-Stretch Cover-Crop Resampling (Uniform Scale + Centered Crop)
// ============================================================================

/// Compute the centered cover-crop source [`CropRegion`] inside `(src_w, src_h)` that matches the
/// aspect ratio of `(dst_w, dst_h)` at a single uniform scale `max(dst_w / src_w, dst_h / src_h)`,
/// guaranteeing zero non-uniform aspect stretch.
///
/// Paired RGB/RGBA images and masks that call this function with identical `(src_w, src_h, dst_w, dst_h)`
/// receive the exact same source crop rectangle so spatial masks stay pixel-aligned.
pub fn cover_crop_region(
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Result<CropRegion> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Err(MediaError::Geometry(format!(
            "cover_crop_region requires positive dims: src={src_w}x{src_h}, dst={dst_w}x{dst_h}"
        )));
    }
    if (src_w as u128) * (dst_h as u128) == (src_h as u128) * (dst_w as u128) {
        return Ok(CropRegion {
            x: 0,
            y: 0,
            width: src_w,
            height: src_h,
        });
    }
    let sw = src_w as f64;
    let sh = src_h as f64;
    let dw = dst_w as f64;
    let dh = dst_h as f64;
    let scale = (dw / sw).max(dh / sh);
    let vis_w = (dw / scale).min(sw);
    let vis_h = (dh / scale).min(sh);
    let crop_w = (vis_w.round() as usize).clamp(1, src_w);
    let crop_h = (vis_h.round() as usize).clamp(1, src_h);
    let x = (src_w - crop_w) / 2;
    let y = (src_h - crop_h) / 2;
    Ok(CropRegion {
        x,
        y,
        width: crop_w,
        height: crop_h,
    })
}

fn crop_interleaved_slice<T: Copy>(
    src: &[T],
    src_w: usize,
    src_h: usize,
    channels: usize,
    region: CropRegion,
) -> Result<Vec<T>> {
    let expected = src_w
        .checked_mul(src_h)
        .and_then(|v| v.checked_mul(channels))
        .ok_or_else(|| MediaError::Geometry("crop_interleaved_slice src overflow".into()))?;
    if channels == 0 || src_w == 0 || src_h == 0 || src.len() != expected {
        return Err(MediaError::Geometry(format!(
            "crop_interleaved_slice invalid src: len={} for {src_w}x{src_h}x{channels}",
            src.len()
        )));
    }
    if region.width == 0
        || region.height == 0
        || region.x.saturating_add(region.width) > src_w
        || region.y.saturating_add(region.height) > src_h
    {
        return Err(MediaError::Geometry(format!(
            "crop_interleaved_slice region {region:?} out of bounds for {src_w}x{src_h}"
        )));
    }
    let out_len = region
        .width
        .checked_mul(region.height)
        .and_then(|v| v.checked_mul(channels))
        .ok_or_else(|| MediaError::Geometry("crop_interleaved_slice out overflow".into()))?;
    let mut out = Vec::with_capacity(out_len);
    let row_elems = region.width * channels;
    for r in 0..region.height {
        let start = ((region.y + r) * src_w + region.x) * channels;
        out.extend_from_slice(&src[start..start + row_elems]);
    }
    Ok(out)
}

/// Zero-stretch cover-crop Lanczos-3 resize for packed RGB8 (`[src_h, src_w, 3]` -> `[dst_h, dst_w, 3]`).
pub fn resize_cover_crop_rgb8(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    rounding: RoundingMode,
) -> Result<Vec<u8>> {
    let expected = src_w
        .checked_mul(src_h)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| MediaError::Geometry("resize_cover_crop_rgb8 src overflow".into()))?;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || src.len() != expected {
        return Err(MediaError::Geometry(format!(
            "resize_cover_crop_rgb8 invalid dims: src={src_w}x{src_h} (len={}), dst={dst_w}x{dst_h}",
            src.len()
        )));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(src.to_vec());
    }
    let region = cover_crop_region(src_w, src_h, dst_w, dst_h)?;
    if region.width == src_w && region.height == src_h {
        return resize_lanczos3_rgb8(src, src_w, src_h, dst_w, dst_h, rounding);
    }
    let cropped = crop_interleaved_slice(src, src_w, src_h, 3, region)?;
    if region.width == dst_w && region.height == dst_h {
        return Ok(cropped);
    }
    resize_lanczos3_rgb8(&cropped, region.width, region.height, dst_w, dst_h, rounding)
}

/// Zero-stretch cover-crop Lanczos-3 resize for a single `u8` plane (`[src_h, src_w]` -> `[dst_h, dst_w]`).
pub fn resize_cover_crop_plane_u8(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    rounding: RoundingMode,
) -> Result<Vec<u8>> {
    let expected = src_w
        .checked_mul(src_h)
        .ok_or_else(|| MediaError::Geometry("resize_cover_crop_plane_u8 src overflow".into()))?;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || src.len() != expected {
        return Err(MediaError::Geometry(format!(
            "resize_cover_crop_plane_u8 invalid dims: src={src_w}x{src_h} (len={}), dst={dst_w}x{dst_h}",
            src.len()
        )));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(src.to_vec());
    }
    let region = cover_crop_region(src_w, src_h, dst_w, dst_h)?;
    if region.width == src_w && region.height == src_h {
        return resize_lanczos3_plane_u8(src, src_w, src_h, dst_w, dst_h, rounding);
    }
    let cropped = crop_interleaved_slice(src, src_w, src_h, 1, region)?;
    if region.width == dst_w && region.height == dst_h {
        return Ok(cropped);
    }
    resize_lanczos3_plane_u8(&cropped, region.width, region.height, dst_w, dst_h, rounding)
}

/// Premultiplied separable Lanczos-3 resize (`RGBA -> RGBa -> Lanczos-3 -> RGBA`, matching
/// Pillow's `Image.resize(..., LANCZOS)` premultiplication) for packed RGBA8.
///
/// Premultiplying RGB by alpha before filtering prevents dark/colored fringes from bleeding
/// out of fully transparent pixels (`a == 0`) across soft alpha edges.
pub fn resize_lanczos_rgba8_premultiplied(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    rounding: RoundingMode,
) -> Result<Vec<u8>> {
    let expected_src = src_w
        .checked_mul(src_h)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| {
            MediaError::Geometry("resize_lanczos_rgba8_premultiplied src overflow".into())
        })?;
    let horiz_len = src_h
        .checked_mul(dst_w)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| {
            MediaError::Geometry("resize_lanczos_rgba8_premultiplied horiz overflow".into())
        })?;
    let dst_len = dst_h
        .checked_mul(dst_w)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| {
            MediaError::Geometry("resize_lanczos_rgba8_premultiplied dst overflow".into())
        })?;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || src.len() != expected_src {
        return Err(MediaError::Geometry(format!(
            "resize_lanczos_rgba8_premultiplied invalid dims: src={src_w}x{src_h} (len={}), dst={dst_w}x{dst_h}",
            src.len()
        )));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(src.to_vec());
    }

    let wx = build_lanczos3_axis_weights(src_w, dst_w);
    let wy = build_lanczos3_axis_weights(src_h, dst_h);

    let mut horiz = vec![0.0_f64; horiz_len];
    horiz.par_chunks_mut(dst_w * 4).enumerate().for_each(|(r, drow)| {
        let srow = &src[r * src_w * 4..(r + 1) * src_w * 4];
        for c in 0..dst_w {
            let start = wx.starts[c];
            let count = wx.counts[c];
            let w_off = wx.offsets[c];
            let (mut pr, mut pg, mut pb, mut pa) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for k in 0..count {
                let w = wx.weights[w_off + k];
                let idx = (start + k) * 4;
                let a = f64::from(srow[idx + 3]);
                let af = a / 255.0;
                pr += f64::from(srow[idx]) * af * w;
                pg += f64::from(srow[idx + 1]) * af * w;
                pb += f64::from(srow[idx + 2]) * af * w;
                pa += a * w;
            }
            drow[c * 4] = pr;
            drow[c * 4 + 1] = pg;
            drow[c * 4 + 2] = pb;
            drow[c * 4 + 3] = pa;
        }
    });

    let mut dst = vec![0u8; dst_len];
    dst.par_chunks_mut(dst_w * 4).enumerate().for_each(|(r, drow)| {
        let start = wy.starts[r];
        let count = wy.counts[r];
        let w_off = wy.offsets[r];
        for c in 0..dst_w {
            let (mut pr, mut pg, mut pb, mut pa) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for k in 0..count {
                let w = wy.weights[w_off + k];
                let idx = ((start + k) * dst_w + c) * 4;
                pr += horiz[idx] * w;
                pg += horiz[idx + 1] * w;
                pb += horiz[idx + 2] * w;
                pa += horiz[idx + 3] * w;
            }
            let out_off = c * 4;
            let a_u8 = rounding.round_f64_to_u8(pa);
            if a_u8 == 0 || pa <= 0.0 {
                drow[out_off] = 0;
                drow[out_off + 1] = 0;
                drow[out_off + 2] = 0;
                drow[out_off + 3] = 0;
            } else {
                // Divide by raw `pa` (guaranteed >= 0.5 since `a_u8 != 0`) so constant RGB
                // ratios stay exact even on Lanczos alpha overshoot (`pa > 255`); `round_f64_to_u8`
                // clamps any unpremultiplied overshoot/undershoot cleanly into `0..=255`.
                let inv_a = 255.0 / pa;
                drow[out_off] = rounding.round_f64_to_u8(pr * inv_a);
                drow[out_off + 1] = rounding.round_f64_to_u8(pg * inv_a);
                drow[out_off + 2] = rounding.round_f64_to_u8(pb * inv_a);
                drow[out_off + 3] = a_u8;
            }
        }
    });
    Ok(dst)
}

/// Aspect-preserving downscale of packed RGBA8 (`[h, w, 4]`) so its longest edge does not exceed
/// `max_edge`, using premultiplied-alpha Lanczos-3 resampling ([`resize_lanczos_rgba8_premultiplied`])
/// so transparent pixels never bleed dark/colored fringes into adjacent opaque edges.
pub fn fit_resize_rgba8_lanczos(
    rgba: Vec<u8>,
    w: u32,
    h: u32,
    max_edge: u32,
) -> Result<(u32, u32, Vec<u8>)> {
    let expected = (w as usize)
        .checked_mul(h as usize)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| MediaError::Geometry("fit_resize_rgba8_lanczos size overflow".into()))?;
    if w == 0 || h == 0 || rgba.len() != expected {
        return Err(MediaError::Geometry(format!(
            "fit_resize_rgba8_lanczos invalid dims: {w}x{h} (len={})",
            rgba.len()
        )));
    }
    let longest = w.max(h);
    if max_edge == 0 || longest <= max_edge {
        return Ok((w, h, rgba));
    }
    let scale = f64::from(max_edge) / f64::from(longest);
    let dw = (f64::from(w) * scale).round().max(1.0) as u32;
    let dh = (f64::from(h) * scale).round().max(1.0) as u32;
    if (dw, dh) == (w, h) {
        return Ok((w, h, rgba));
    }
    let resized = resize_lanczos_rgba8_premultiplied(
        &rgba,
        w as usize,
        h as usize,
        dw as usize,
        dh as usize,
        RoundingMode::TiesToEven,
    )?;
    Ok((dw, dh, resized))
}

/// Zero-stretch cover-crop premultiplied Lanczos-3 resize for packed RGBA8
/// (`[src_h, src_w, 4]` -> `[dst_h, dst_w, 4]`).
pub fn resize_cover_crop_rgba8(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    rounding: RoundingMode,
) -> Result<Vec<u8>> {
    let expected = src_w
        .checked_mul(src_h)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| MediaError::Geometry("resize_cover_crop_rgba8 src overflow".into()))?;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || src.len() != expected {
        return Err(MediaError::Geometry(format!(
            "resize_cover_crop_rgba8 invalid dims: src={src_w}x{src_h} (len={}), dst={dst_w}x{dst_h}",
            src.len()
        )));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(src.to_vec());
    }
    let region = cover_crop_region(src_w, src_h, dst_w, dst_h)?;
    let cropped_storage;
    let (work, work_w, work_h) = if region.width == src_w && region.height == src_h {
        (src, src_w, src_h)
    } else {
        cropped_storage = crop_interleaved_slice(src, src_w, src_h, 4, region)?;
        if region.width == dst_w && region.height == dst_h {
            return Ok(cropped_storage);
        }
        (cropped_storage.as_slice(), region.width, region.height)
    };
    resize_lanczos_rgba8_premultiplied(work, work_w, work_h, dst_w, dst_h, rounding)
}

/// Zero-stretch cover-crop Catmull-Rom bicubic resize for interleaved `[H, W, C]` `f32` in `[0, 1]`.
pub fn resize_cover_crop_bicubic_interleaved_f32(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    channels: usize,
) -> Result<Vec<f32>> {
    let expected = src_w
        .checked_mul(src_h)
        .and_then(|v| v.checked_mul(channels))
        .ok_or_else(|| {
            MediaError::Geometry("resize_cover_crop_bicubic_interleaved_f32 src overflow".into())
        })?;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || channels == 0 || src.len() != expected
    {
        return Err(MediaError::Geometry(format!(
            "resize_cover_crop_bicubic_interleaved_f32 invalid dims: src={src_w}x{src_h}x{channels} (len={}), dst={dst_w}x{dst_h}",
            src.len()
        )));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(src.iter().map(|&v| v.clamp(0.0, 1.0)).collect());
    }
    let region = cover_crop_region(src_w, src_h, dst_w, dst_h)?;
    if region.width == src_w && region.height == src_h {
        return resize_bicubic_interleaved_f32(src, src_w, src_h, dst_w, dst_h, channels);
    }
    let cropped = crop_interleaved_slice(src, src_w, src_h, channels, region)?;
    if region.width == dst_w && region.height == dst_h {
        return Ok(cropped.into_iter().map(|v| v.clamp(0.0, 1.0)).collect());
    }
    resize_bicubic_interleaved_f32(&cropped, region.width, region.height, dst_w, dst_h, channels)
}

/// Zero-stretch cover-crop Lanczos-3 resize for planar CHW `[channels, src_h, src_w]` `f32` in `[0, 1]`.
pub fn resize_cover_crop_lanczos3_chw_f32(
    src: &[f32],
    channels: usize,
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Result<Vec<f32>> {
    let expected = channels
        .checked_mul(src_h)
        .and_then(|v| v.checked_mul(src_w))
        .ok_or_else(|| {
            MediaError::Geometry("resize_cover_crop_lanczos3_chw_f32 src overflow".into())
        })?;
    if channels == 0 || src_h == 0 || src_w == 0 || dst_h == 0 || dst_w == 0 || src.len() != expected
    {
        return Err(MediaError::Geometry(format!(
            "resize_cover_crop_lanczos3_chw_f32 invalid shape: len={} for [{channels}, {src_h}, {src_w}] -> [{channels}, {dst_h}, {dst_w}]",
            src.len()
        )));
    }
    if src_h == dst_h && src_w == dst_w {
        return Ok(src.to_vec());
    }
    let region = cover_crop_region(src_w, src_h, dst_w, dst_h)?;
    if region.width == src_w && region.height == src_h {
        return resize_lanczos3_chw_f32(src, channels, src_h, src_w, dst_h, dst_w);
    }
    let cropped_len = channels
        .checked_mul(region.height)
        .and_then(|v| v.checked_mul(region.width))
        .ok_or_else(|| {
            MediaError::Geometry("resize_cover_crop_lanczos3_chw_f32 crop overflow".into())
        })?;
    let mut cropped = Vec::with_capacity(cropped_len);
    for c in 0..channels {
        let plane_base = c * src_h * src_w;
        for r in 0..region.height {
            let row_start = plane_base + (region.y + r) * src_w + region.x;
            cropped.extend_from_slice(&src[row_start..row_start + region.width]);
        }
    }
    if region.width == dst_w && region.height == dst_h {
        return Ok(cropped.into_iter().map(|v| v.clamp(0.0, 1.0)).collect());
    }
    resize_lanczos3_chw_f32(&cropped, channels, region.height, region.width, dst_h, dst_w)
}

/// Replicate-pad an NCHW `[1, C, H, W]` buffer on the bottom/right whenever `H < min_side || W < min_side`.
///
/// Returns `(padded_nchw, padded_h, padded_w)`. Matches `F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")`.
pub fn replicate_pad_nchw_f32(
    nchw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    min_side: usize,
) -> Result<(Vec<f32>, usize, usize)> {
    let expected = channels
        .checked_mul(height)
        .and_then(|v| v.checked_mul(width))
        .ok_or_else(|| MediaError::Geometry("replicate_pad_nchw_f32 size overflow".into()))?;
    if height == 0 || width == 0 || nchw.len() != expected {
        return Err(MediaError::Geometry(format!(
            "replicate_pad_nchw_f32 invalid input: len={}, shape=[1, {channels}, {height}, {width}]",
            nchw.len()
        )));
    }
    let out_h = height.max(min_side);
    let out_w = width.max(min_side);
    if out_h == height && out_w == width {
        return Ok((nchw.to_vec(), out_h, out_w));
    }
    let out_len = channels
        .checked_mul(out_h)
        .and_then(|v| v.checked_mul(out_w))
        .ok_or_else(|| MediaError::Geometry("replicate_pad_nchw_f32 out overflow".into()))?;
    let mut out = vec![0.0_f32; out_len];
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

/// Padding mirror mode for [`pad_rgb8`] and [`pad_rgba8`] (matching NumPy `numpy.pad`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PadMode {
    /// Mirror around the edge pixel without repeating it (`numpy.pad(..., mode="reflect")`:
    /// `..., 2, 1, | 0, 1, 2, ...`).
    Reflect,
    /// Mirror including the edge pixel (`numpy.pad(..., mode="symmetric")`:
    /// `..., 1, 0, | 0, 1, 2, ...`).
    Symmetric,
}

#[inline]
fn map_pad_coord(i: i64, n: i64, mode: PadMode) -> usize {
    if n <= 1 {
        return 0;
    }
    let mut idx = i;
    match mode {
        PadMode::Reflect => {
            while idx < 0 || idx >= n {
                if idx < 0 {
                    idx = -idx;
                } else {
                    idx = 2 * (n - 1) - idx;
                }
            }
        }
        PadMode::Symmetric => {
            while idx < 0 || idx >= n {
                if idx < 0 {
                    idx = -idx - 1;
                } else {
                    idx = 2 * n - 1 - idx;
                }
            }
        }
    }
    idx as usize
}

fn pad_interleaved_u8(
    src: &[u8],
    channels: usize,
    src_size: (u32, u32),
    dst_size: (u32, u32),
    offset: (u32, u32),
    mode: PadMode,
    label: &str,
) -> Result<Vec<u8>> {
    let (src_w, src_h) = src_size;
    let (dst_w, dst_h) = dst_size;
    let (left, top) = offset;
    let (sw, sh, dw, dh) = (src_w as usize, src_h as usize, dst_w as usize, dst_h as usize);
    let expected_src = sw
        .checked_mul(sh)
        .and_then(|v| v.checked_mul(channels))
        .ok_or_else(|| MediaError::Geometry(format!("{label} src dimensions overflow")))?;
    let dst_len = dw
        .checked_mul(dh)
        .and_then(|v| v.checked_mul(channels))
        .ok_or_else(|| MediaError::Geometry(format!("{label} dst dimensions overflow")))?;
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 || src.len() != expected_src {
        return Err(MediaError::Geometry(format!(
            "{label} invalid dims: src={src_w}x{src_h} (len={}), dst={dst_w}x{dst_h}",
            src.len()
        )));
    }
    let mut out = vec![0u8; dst_len];
    for y in 0..dh {
        let sy = map_pad_coord(y as i64 - i64::from(top), sh as i64, mode);
        for x in 0..dw {
            let sx = map_pad_coord(x as i64 - i64::from(left), sw as i64, mode);
            let src_off = (sy * sw + sx) * channels;
            let dst_off = (y * dw + x) * channels;
            out[dst_off..dst_off + channels].copy_from_slice(&src[src_off..src_off + channels]);
        }
    }
    Ok(out)
}

/// Reflect- or symmetric-pad an interleaved RGB8 image `[src_h, src_w, 3]` into `[dst_h, dst_w, 3]`
/// with `(left, top)` offsets, matching `numpy.pad(..., mode="reflect" | "symmetric")`.
pub fn pad_rgb8(
    rgb: &[u8],
    src_size: (u32, u32),
    dst_size: (u32, u32),
    offset: (u32, u32),
    mode: PadMode,
) -> Result<Vec<u8>> {
    pad_interleaved_u8(rgb, 3, src_size, dst_size, offset, mode, "pad_rgb8")
}

/// Reflect- or symmetric-pad an interleaved RGBA8 image `[src_h, src_w, 4]` into `[dst_h, dst_w, 4]`
/// with `(left, top)` offsets, matching `numpy.pad(..., mode="reflect" | "symmetric")`.
pub fn pad_rgba8(
    rgba: &[u8],
    src_size: (u32, u32),
    dst_size: (u32, u32),
    offset: (u32, u32),
    mode: PadMode,
) -> Result<Vec<u8>> {
    pad_interleaved_u8(rgba, 4, src_size, dst_size, offset, mode, "pad_rgba8")
}

/// Center-letterbox an RGB8 image onto a `(canvas_w, canvas_h)` solid-black canvas.
pub fn letterbox_rgb8(
    frame: &crate::image::RgbImage,
    canvas_w: usize,
    canvas_h: usize,
) -> Result<crate::image::RgbImage> {
    frame.validate()?;
    if canvas_w == 0 || canvas_h == 0 {
        return Err(MediaError::Geometry(format!(
            "letterbox_rgb8 requires positive canvas dimensions, got {canvas_w}x{canvas_h}"
        )));
    }
    let dst_len = canvas_w
        .checked_mul(canvas_h)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| MediaError::Geometry("letterbox_rgb8 canvas size overflow".into()))?;
    if frame.width == canvas_w && frame.height == canvas_h {
        return Ok(frame.clone());
    }
    let mut out = vec![0u8; dst_len];
    let left = canvas_w.saturating_sub(frame.width) / 2;
    let top = canvas_h.saturating_sub(frame.height) / 2;
    let copy_w = frame.width.min(canvas_w);
    let copy_h = frame.height.min(canvas_h);
    for y in 0..copy_h {
        let src_off = y * frame.width * 3;
        let dst_off = ((top + y) * canvas_w + left) * 3;
        out[dst_off..dst_off + copy_w * 3]
            .copy_from_slice(&frame.data[src_off..src_off + copy_w * 3]);
    }
    Ok(crate::image::RgbImage {
        width: canvas_w,
        height: canvas_h,
        data: out,
    })
}

/// Result of fitting and padding an RGBA8 reference image onto a patch-aligned canvas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaddedReferenceRgba {
    pub rgba8: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// `(left, top, right, bottom)` crop box of the fitted image inside the padded canvas.
    pub crop_box: Option<(u32, u32, u32, u32)>,
}

fn validate_rgba8_dims(rgba8: &[u8], width: u32, height: u32, label: &str) -> Result<()> {
    let expected = (width as usize).checked_mul(height as usize).and_then(|n| n.checked_mul(4))
        .ok_or_else(|| MediaError::Geometry(format!("{label} dimensions overflow")))?;
    if width == 0 || height == 0 || rgba8.len() != expected {
        return Err(MediaError::Geometry(format!("{label} RGBA8 buffer len {} != {expected} ({width}x{height})", rgba8.len())));
    }
    Ok(())
}

/// Compute `((fit_w, fit_h), (canvas_w, canvas_h))` downscaling (never upscaling) within
/// `max_pixels` and `[min_side, max_side]`, rounding the canvas up to `grid`.
pub fn fit_padded_grid_dims(
    width: u32, height: u32, grid: u32, min_side: u32, max_side: u32, max_pixels: u64,
) -> Result<((u32, u32), (u32, u32))> {
    if width == 0 || height == 0 || grid == 0 || min_side == 0 || max_side < min_side || max_pixels == 0 {
        return Err(MediaError::Geometry(format!("fit_padded_grid_dims invalid: {width}x{height}, grid={grid}, sides=[{min_side}..={max_side}]")));
    }
    let floor_side = grid.clamp(min_side, max_side);
    if u64::from(floor_side).saturating_mul(u64::from(floor_side)) > max_pixels {
        return Err(MediaError::Geometry(format!("fit_padded_grid_dims min canvas {floor_side}x{floor_side} > {max_pixels}")));
    }
    let mut scale = 1.0_f64
        .min((max_pixels as f64 / (f64::from(width) * f64::from(height))).sqrt())
        .min(f64::from(max_side) / f64::from(width.max(height)));
    loop {
        let fit_w = (f64::from(width) * scale).round_ties_even().max(1.0) as u32;
        let fit_h = (f64::from(height) * scale).round_ties_even().max(1.0) as u32;
        let canvas_w = (fit_w.div_ceil(grid) * grid).clamp(min_side, max_side);
        let canvas_h = (fit_h.div_ceil(grid) * grid).clamp(min_side, max_side);
        if u64::from(canvas_w) * u64::from(canvas_h) <= max_pixels {
            return Ok(((fit_w, fit_h), (canvas_w, canvas_h)));
        }
        scale *= 0.995;
    }
}

/// Compute `((scaled_w, scaled_h), (crop_w, crop_h))` downscaling under `max_pixels` and
/// floor-snapping to multiples of `grid`.
pub fn fit_cropped_grid_dims(width: u32, height: u32, grid: u32, max_pixels: u64) -> Result<((u32, u32), (u32, u32))> {
    if width == 0 || height == 0 || grid == 0 || max_pixels == 0 {
        return Err(MediaError::Geometry(format!("fit_cropped_grid_dims invalid: {width}x{height}, grid={grid}")));
    }
    let (mut w, mut h) = (width, height);
    if u64::from(w) * u64::from(h) > max_pixels {
        let scale = (max_pixels as f64 / (f64::from(w) * f64::from(h))).sqrt();
        (w, h) = (((f64::from(w) * scale) as u32).max(grid), ((f64::from(h) * scale) as u32).max(grid));
    }
    let (cw, ch) = ((w / grid) * grid, (h / grid) * grid);
    if cw == 0 || ch == 0 {
        return Err(MediaError::Geometry(format!("reference image {width}x{height} smaller than grid {grid}")));
    }
    Ok(((w, h), (cw, ch)))
}

/// Downscale (never upscale) RGBA8 via premultiplied Lanczos-3 and reflect/symmetric-pad onto a
/// `grid`-aligned canvas bounded by `[min_side, max_side]` and `max_pixels`.
#[allow(clippy::too_many_arguments)]
pub fn fit_pad_rgba8_to_grid(
    rgba8: &[u8], width: u32, height: u32, grid: u32, min_side: u32, max_side: u32, max_pixels: u64,
) -> Result<PaddedReferenceRgba> {
    validate_rgba8_dims(rgba8, width, height, "fit_pad_rgba8_to_grid")?;
    let ((fit_w, fit_h), (canvas_w, canvas_h)) =
        fit_padded_grid_dims(width, height, grid, min_side, max_side, max_pixels)?;
    let fitted = if (fit_w, fit_h) != (width, height) {
        resize_lanczos_rgba8_premultiplied(rgba8, width as usize, height as usize, fit_w as usize, fit_h as usize, RoundingMode::HalfAwayFromZero)?
    } else { rgba8.to_vec() };
    if (canvas_w, canvas_h) == (fit_w, fit_h) {
        return Ok(PaddedReferenceRgba { rgba8: fitted, width: canvas_w, height: canvas_h, crop_box: None });
    }
    let (left, top) = ((canvas_w - fit_w) / 2, (canvas_h - fit_h) / 2);
    let mode = if fit_w.min(fit_h) > grid { PadMode::Reflect } else { PadMode::Symmetric };
    let padded = pad_rgba8(&fitted, (fit_w, fit_h), (canvas_w, canvas_h), (left, top), mode)?;
    Ok(PaddedReferenceRgba { rgba8: padded, width: canvas_w, height: canvas_h, crop_box: Some((left, top, left + fit_w, top + fit_h)) })
}

/// Downscale RGBA8 under `max_pixels` via premultiplied Lanczos-3 and center-crop to `grid`.
pub fn fit_crop_rgba8_to_grid(rgba8: &[u8], width: u32, height: u32, grid: u32, max_pixels: u64) -> Result<(Vec<u8>, u32, u32)> {
    validate_rgba8_dims(rgba8, width, height, "fit_crop_rgba8_to_grid")?;
    let ((scaled_w, scaled_h), (crop_w, crop_h)) = fit_cropped_grid_dims(width, height, grid, max_pixels)?;
    let buf = if (scaled_w, scaled_h) != (width, height) {
        resize_lanczos_rgba8_premultiplied(rgba8, width as usize, height as usize, scaled_w as usize, scaled_h as usize, RoundingMode::HalfAwayFromZero)?
    } else { rgba8.to_vec() };
    if (crop_w, crop_h) == (scaled_w, scaled_h) { return Ok((buf, scaled_w, scaled_h)); }
    Ok((center_crop_rgba_u8(&buf, scaled_w, scaled_h, crop_w, crop_h)?, crop_w, crop_h))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against Pillow 12's `Image.resize(size, Image.Resampling.BICUBIC)`.
    #[test]
    fn bicubic_bytes_are_pillows() {
        let src: Vec<u8> = (0..4 * 5 * 3).map(|i| ((i / 15 * 53 + i / 3 % 5 * 97 + i % 3 * 31) % 256) as u8).collect();
        let smaller = [
            52, 83, 121, 159, 144, 67, 100, 140, 170, 126, 157, 126, 147, 104, 109, 174, 125, 165, 105, 136, 138, 92, 134, 98, 132,
            117, 65,
        ];
        let larger = [
            0, 25, 56, 67, 97, 146, 170, 208, 59, 131, 169, 20, 44, 74, 123, 134, 165, 196, 31, 61, 92, 102, 147, 198, 219, 113, 103,
            180, 73, 54, 79, 128, 163, 170, 220, 251, 75, 106, 143, 171, 211, 120, 172, 106, 82, 124, 65, 124, 138, 146, 190, 232,
            114, 144, 123, 154, 193, 151, 181, 41, 79, 123, 69, 81, 135, 148, 173, 158, 128, 186, 7, 41, 168, 199, 229, 22, 53, 93,
            41, 72, 127, 154, 184, 95, 165, 198, 4, 20, 62, 104,
        ];
        for (w, h, pillow) in [(3, 3, &smaller[..]), (6, 5, &larger[..])] {
            let ours = resize_bicubic_rgb8(&src, 5, 4, w, h).unwrap();
            assert_eq!(ours.len(), pillow.len());
            assert!(ours.iter().zip(pillow).all(|(a, b)| a.abs_diff(*b) <= 1), "{w}x{h}: {ours:?}");
        }
        assert!(resize_bicubic_rgb8(&src, 5, 4, 0, 3).is_err());
    }

    #[test]
    fn resizers_preserve_constant_fields_and_rounding_modes() {
        assert_eq!(RoundingMode::HalfAwayFromZero.round_f64_to_u8(2.5), 3);
        assert_eq!(RoundingMode::TiesToEven.round_f64_to_u8(2.5), 2);
        assert_eq!(RoundingMode::TiesToEven.round_f64_to_u8(3.5), 4);

        let solid = [42u8, 128, 200].repeat(4 * 4);
        let l_rgb = resize_lanczos3_rgb8(&solid, 4, 4, 8, 6, RoundingMode::TiesToEven).unwrap();
        assert_eq!(l_rgb, [42u8, 128, 200].repeat(8 * 6));

        let b_rgb =
            resize_bilinear_rgb8(&solid, 4, 4, 8, 6, RoundingMode::HalfAwayFromZero).unwrap();
        assert_eq!(b_rgb, [42u8, 128, 200].repeat(8 * 6));

        // Antialiased bilinear downscale averages alternating high-frequency stripes instead of
        // point-sampling only one stripe.
        let mut stripes = Vec::with_capacity(8 * 2 * 3);
        for _y in 0..2 {
            for x in 0..8usize {
                let v = if x.is_multiple_of(2) { 0u8 } else { 200u8 };
                stripes.extend_from_slice(&[v, v, v]);
            }
        }
        let down_b =
            resize_bilinear_rgb8(&stripes, 8, 2, 2, 1, RoundingMode::HalfAwayFromZero).unwrap();
        assert!(down_b.iter().all(|&v| (80..=120).contains(&v)));

        // Premultiplied RGBA Lanczos prevents transparent black `(0, 0, 0, 0)` from bleeding
        // dark fringes into adjacent pure-red opaque pixels `(255, 0, 0, 255)`.
        let mut red_alpha = Vec::with_capacity(8 * 2 * 4);
        for _y in 0..2 {
            for x in 0..8 {
                if x < 4 {
                    red_alpha.extend_from_slice(&[255, 0, 0, 255]);
                } else {
                    red_alpha.extend_from_slice(&[0, 0, 0, 0]);
                }
            }
        }
        let out_premul =
            resize_lanczos_rgba8_premultiplied(&red_alpha, 8, 2, 4, 1, RoundingMode::TiesToEven)
                .unwrap();
        for px in out_premul.chunks_exact(4) {
            if px[3] > 0 {
                assert!(px[0] >= 250 && px[1] == 0 && px[2] == 0, "dark fringe in {px:?}");
            } else {
                assert_eq!(px, &[0u8, 0, 0, 0][..]);
            }
        }

        let plane = vec![77u8; 4 * 4];
        let l_p = resize_lanczos3_plane_u8(&plane, 4, 4, 6, 5, RoundingMode::TiesToEven).unwrap();
        assert_eq!(l_p, vec![77u8; 6 * 5]);

        let f32_solid = vec![0.5f32; 4 * 4 * 3];
        let bic = resize_bicubic_interleaved_f32(&f32_solid, 4, 4, 7, 5, 3).unwrap();
        assert!(bic.iter().all(|&v| (v - 0.5).abs() < 1e-5));

        let (down, dw, dh) = downsample_rgb8_max_pixels(&solid, 4, 4, 4).unwrap();
        assert!(dw * dh <= 4);
        assert_eq!(down, [42u8, 128, 200].repeat(dw * dh));

        let cropped = center_crop_rgb_u8(&solid, 4, 4, 2, 2).unwrap();
        assert_eq!(cropped.len(), 2 * 2 * 3);
        let (padded, ph, pw) = replicate_pad_nchw_f32(&[1.0, 2.0, 3.0, 4.0], 1, 2, 2, 4).unwrap();
        assert_eq!((ph, pw), (4, 4));
        assert_eq!(padded[3], 2.0);
        assert_eq!(padded[3 * 4 + 3], 4.0);

        // Reflect vs Symmetric RGB8 padding
        let row = [10u8, 0, 0, 20, 0, 0, 30, 0, 0];
        let refl = pad_rgb8(&row, (3, 1), (5, 1), (1, 0), PadMode::Reflect).unwrap();
        assert_eq!(
            [refl[0], refl[3], refl[6], refl[9], refl[12]],
            [20, 10, 20, 30, 20]
        );
        let symm = pad_rgb8(&row, (3, 1), (5, 1), (1, 0), PadMode::Symmetric).unwrap();
        assert_eq!(
            [symm[0], symm[3], symm[6], symm[9], symm[12]],
            [10, 10, 20, 30, 30]
        );
        // 1x1 edge case must never panic or underflow in either mode, and zero dims must fail.
        let px1 = [7u8, 8, 9];
        assert_eq!(
            pad_rgb8(&px1, (1, 1), (4, 4), (1, 1), PadMode::Reflect).unwrap(),
            px1.repeat(16)
        );
        assert_eq!(
            pad_rgb8(&px1, (1, 1), (4, 4), (1, 1), PadMode::Symmetric).unwrap(),
            px1.repeat(16)
        );
        assert!(pad_rgb8(&[], (0, 1), (4, 4), (0, 0), PadMode::Reflect).is_err());
        assert!(pad_rgb8(&px1, (1, 1), (0, 4), (0, 0), PadMode::Symmetric).is_err());

        // Reflect vs Symmetric RGBA8 padding & center-crop preserve alpha verbatim.
        let rgba_row = [10u8, 1, 2, 255, 20, 3, 4, 128, 30, 5, 6, 0];
        let refl_a = pad_rgba8(&rgba_row, (3, 1), (5, 1), (1, 0), PadMode::Reflect).unwrap();
        assert_eq!(
            [refl_a[3], refl_a[7], refl_a[11], refl_a[15], refl_a[19]],
            [128, 255, 128, 0, 128]
        );
        let symm_a = pad_rgba8(&rgba_row, (3, 1), (5, 1), (1, 0), PadMode::Symmetric).unwrap();
        assert_eq!(
            [symm_a[3], symm_a[7], symm_a[11], symm_a[15], symm_a[19]],
            [255, 255, 128, 0, 0]
        );
        let cropped_a = center_crop_rgba_u8(&refl_a, 5, 1, 3, 1).unwrap();
        assert_eq!(cropped_a, rgba_row);
        assert!(pad_rgba8(&[], (0, 1), (4, 4), (0, 0), PadMode::Reflect).is_err());
        assert!(center_crop_rgba_u8(&rgba_row, 3, 1, 4, 1).is_err());
    }

    #[test]
    fn cover_crop_resizers_eliminate_aspect_stretch_and_align_planes() {
        // Exact aspect match -> full frame (no crop).
        assert_eq!(
            cover_crop_region(1600, 900, 800, 450).unwrap(),
            CropRegion {
                x: 0,
                y: 0,
                width: 1600,
                height: 900,
            }
        );
        // Wide 2:1 source into 1:1 target -> centered square crop (x=4, y=0, 8x8).
        assert_eq!(
            cover_crop_region(16, 8, 8, 8).unwrap(),
            CropRegion {
                x: 4,
                y: 0,
                width: 8,
                height: 8,
            }
        );
        // Tall 1:2 source into 1:1 target -> centered square crop (x=0, y=4, 8x8).
        assert_eq!(
            cover_crop_region(8, 16, 8, 8).unwrap(),
            CropRegion {
                x: 0,
                y: 4,
                width: 8,
                height: 8,
            }
        );
        assert!(cover_crop_region(0, 8, 8, 8).is_err());
        assert!(cover_crop_region(8, 8, 0, 8).is_err());

        // Construct a 16x8 image with red sidebars (x < 4 or x >= 12) and pure green center (4..12).
        // Cover-cropping to 8x8 must drop the red sidebars completely (0% stretch) so output is 100% green.
        let mut rgb = vec![0u8; 16 * 8 * 3];
        let mut rgba = vec![0u8; 16 * 8 * 4];
        let mut plane = vec![0u8; 16 * 8];
        let mut f32_inter = vec![0.0_f32; 16 * 8 * 3];
        let mut f32_chw = vec![0.0_f32; 3 * 8 * 16];
        for y in 0..8 {
            for x in 0..16 {
                let in_center = (4..12).contains(&x);
                let (r, g, b, a) = if in_center {
                    (0u8, 255u8, 0u8, 200u8)
                } else {
                    (255u8, 0u8, 0u8, 50u8)
                };
                let p3 = (y * 16 + x) * 3;
                rgb[p3] = r;
                rgb[p3 + 1] = g;
                rgb[p3 + 2] = b;
                f32_inter[p3] = f32::from(r) / 255.0;
                f32_inter[p3 + 1] = f32::from(g) / 255.0;
                f32_inter[p3 + 2] = f32::from(b) / 255.0;
                let p4 = (y * 16 + x) * 4;
                rgba[p4] = r;
                rgba[p4 + 1] = g;
                rgba[p4 + 2] = b;
                rgba[p4 + 3] = a;
                plane[y * 16 + x] = a;
                f32_chw[y * 16 + x] = f32::from(r) / 255.0;
                f32_chw[8 * 16 + y * 16 + x] = f32::from(g) / 255.0;
                f32_chw[2 * 8 * 16 + y * 16 + x] = f32::from(b) / 255.0;
            }
        }

        let out_rgb =
            resize_cover_crop_rgb8(&rgb, 16, 8, 8, 8, RoundingMode::HalfAwayFromZero).unwrap();
        assert!(out_rgb.chunks_exact(3).all(|px| px == [0, 255, 0]));

        let out_plane =
            resize_cover_crop_plane_u8(&plane, 16, 8, 8, 8, RoundingMode::HalfAwayFromZero)
                .unwrap();
        assert!(out_plane.iter().all(|&v| v == 200));

        let out_rgba =
            resize_cover_crop_rgba8(&rgba, 16, 8, 4, 4, RoundingMode::TiesToEven).unwrap();
        assert!(
            out_rgba
                .chunks_exact(4)
                .all(|px| px[0] == 0 && px[1] == 255 && px[2] == 0 && px[3] == 200)
        );

        let out_bic =
            resize_cover_crop_bicubic_interleaved_f32(&f32_inter, 16, 8, 4, 4, 3).unwrap();
        assert!(
            out_bic
                .chunks_exact(3)
                .all(|px| px[0] < 1e-4 && (px[1] - 1.0).abs() < 1e-4 && px[2] < 1e-4)
        );

        let out_chw = resize_cover_crop_lanczos3_chw_f32(&f32_chw, 3, 8, 16, 4, 4).unwrap();
        assert!(out_chw[..16].iter().all(|&v| v < 1e-4));
        assert!(out_chw[16..32].iter().all(|&v| (v - 1.0).abs() < 1e-4));
        assert!(out_chw[32..].iter().all(|&v| v < 1e-4));
    }

    #[test]
    fn fit_resize_rgba8_lanczos_preserves_alpha_without_dark_fringes() {
        // 16x8 image: left half pure opaque red `(255, 0, 0, 255)`, top-right transparent black
        // `(0, 0, 0, 0)`, bottom-right transparent garbage green `(0, 255, 0, 0)`.
        let mut rgba = Vec::with_capacity(16 * 8 * 4);
        for y in 0..8 {
            for x in 0..16 {
                let px = if x < 8 {
                    [255u8, 0, 0, 255]
                } else if y < 4 {
                    [0u8, 0, 0, 0]
                } else {
                    [0u8, 255, 0, 0]
                };
                rgba.extend_from_slice(&px);
            }
        }

        // max_edge >= longest or 0 is a no-op returning identical dimensions & bytes.
        assert_eq!(
            fit_resize_rgba8_lanczos(rgba.clone(), 16, 8, 16).unwrap(),
            (16, 8, rgba.clone())
        );
        assert_eq!(
            fit_resize_rgba8_lanczos(rgba.clone(), 16, 8, 0).unwrap(),
            (16, 8, rgba.clone())
        );
        assert!(fit_resize_rgba8_lanczos(vec![0u8; 4], 2, 2, 1).is_err());

        // Downscaling to max_edge=8 produces 8x4 with ZERO dark or green fringe bleeding on
        // opaque/edge pixels and exact `[0, 0, 0, 0]` on fully transparent pixels.
        let (dw, dh, out) = fit_resize_rgba8_lanczos(rgba, 16, 8, 8).unwrap();
        assert_eq!((dw, dh), (8, 4));
        let mut saw_opaque = false;
        let mut saw_transparent = false;
        for px in out.chunks_exact(4) {
            if px[3] > 0 {
                saw_opaque = true;
                assert!(
                    px[0] >= 250 && px[1] == 0 && px[2] == 0,
                    "alpha fringe leak in {px:?}"
                );
            } else {
                saw_transparent = true;
                assert_eq!(px, &[0u8, 0, 0, 0][..]);
            }
        }
        assert!(saw_opaque && saw_transparent);

        // Semi-transparent constant field preserves exact RGB and alpha across downscale.
        let semi = [40u8, 120, 220, 128].repeat(12 * 8);
        let (sw, sh, semi_out) = fit_resize_rgba8_lanczos(semi, 12, 8, 6).unwrap();
        assert_eq!((sw, sh), (6, 4));
        assert!(semi_out.chunks_exact(4).all(|px| px == [40, 120, 220, 128]));

        // Patch-grid fit/pad/crop bounds validation (zero grid / impossible pixel ceiling refused).
        assert!(fit_padded_grid_dims(64, 64, 0, 64, 4096, 4096).is_err());
        assert!(fit_padded_grid_dims(64, 64, 16, 64, 4096, 1024).is_err());
        assert!(fit_cropped_grid_dims(8, 8, 16, 4096).is_err());
        assert_eq!(fit_padded_grid_dims(40, 36, 16, 64, 4096, 4 * 1024 * 1024).unwrap(), ((40, 36), (64, 64)));
        assert_eq!(fit_cropped_grid_dims(40, 36, 16, 1024 * 1024).unwrap(), ((40, 36), (32, 32)));
    }

    #[test]
    fn resize_rgb8_bicubic_pillow_nchw_f32_preserves_horizontal_clamp_and_normalization() {
        // High-contrast step edge causes Catmull-Rom bicubic overshoot (>255 and <0) in the
        // horizontal pass; Pillow clamps the horizontal pass to [0, 255] before vertical filtering.
        let mut rgb = vec![0u8; 4 * 4 * 3];
        for y in 0..4 {
            for x in 2..4 {
                let p = (y * 4 + x) * 3;
                rgb[p] = 255;
                rgb[p + 1] = 128;
                rgb[p + 2] = 64;
            }
        }
        let mean = [0.5, 0.5, 0.5];
        let std = [0.5, 0.5, 0.5];
        let out = resize_rgb8_bicubic_pillow_nchw_f32(&rgb, 4, 4, 8, 6, mean, std).unwrap();
        assert_eq!(out.len(), 3 * 6 * 8);
        assert!(out.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));

        // Identity dims fast path applies exact (px / 255.0 - mean) / std into NCHW.
        let same = resize_rgb8_bicubic_pillow_nchw_f32(&rgb, 4, 4, 4, 4, mean, std).unwrap();
        assert_eq!(same[0], -1.0); // (0 / 255 - 0.5) / 0.5
        assert_eq!(same[2], 1.0);  // (255 / 255 - 0.5) / 0.5
        assert!(resize_rgb8_bicubic_pillow_nchw_f32(&rgb[..3], 4, 4, 4, 4, mean, std).is_err());
    }

    #[test]
    fn letterbox_rgb8_centers_and_validates() {
        let frame = crate::image::RgbImage::new(2, 2, vec![255u8; 2 * 2 * 3]).unwrap();
        assert_eq!(letterbox_rgb8(&frame, 2, 2).unwrap(), frame);
        let boxed = letterbox_rgb8(&frame, 6, 4).unwrap();
        assert_eq!((boxed.width, boxed.height), (6, 4));
        // Centered at left=(6-2)/2=2, top=(4-2)/2=1.
        for y in 0..4 {
            for x in 0..6 {
                let p = (y * 6 + x) * 3;
                let inside = (2..4).contains(&x) && (1..3).contains(&y);
                let expect = if inside { [255, 255, 255] } else { [0, 0, 0] };
                assert_eq!(&boxed.data[p..p + 3], &expect);
            }
        }
        assert!(letterbox_rgb8(&frame, 0, 4).is_err());
    }

    #[test]
    fn lanczos3_rgb8_and_plane_match_direct_separable_formula() {
        // Verify exact numerical parity against the direct Lanczos-3 tap formulation
        // formerly duplicated in `seedvr2::pipeline::resize_lanczos3_interleaved`.
        let direct_lanczos3 = |src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize, ch: usize| {
            let l3 = |x: f64| {
                let ax = x.abs();
                if ax < 1e-12 {
                    1.0
                } else if ax >= 3.0 {
                    0.0
                } else {
                    let px = std::f64::consts::PI * ax;
                    (px.sin() / px) * ((px / 3.0).sin() / (px / 3.0))
                }
            };
            let taps = |sl: usize, dl: usize| -> Vec<(usize, Vec<f64>)> {
                let scale = sl as f64 / dl as f64;
                let fscale = scale.max(1.0);
                let sup = 3.0 * fscale;
                (0..dl)
                    .map(|d| {
                        let center = (d as f64 + 0.5) * scale - 0.5;
                        let lo = (center - sup).floor().max(0.0) as isize;
                        let hi = (center + sup).ceil().min((sl - 1) as f64) as isize;
                        let mut ws = Vec::new();
                        let mut sum = 0.0;
                        for i in lo..=hi {
                            let w = l3((i as f64 - center) / fscale);
                            ws.push(w);
                            sum += w;
                        }
                        for w in &mut ws {
                            *w /= sum;
                        }
                        (lo as usize, ws)
                    })
                    .collect()
            };
            let xt = taps(sw, dw);
            let yt = taps(sh, dh);
            let mut tmp = vec![0.0_f64; sh * dw * ch];
            for y in 0..sh {
                for (x, (lo, ws)) in xt.iter().enumerate() {
                    for c in 0..ch {
                        let mut acc = 0.0;
                        for (k, &w) in ws.iter().enumerate() {
                            acc += f64::from(src[(y * sw + lo + k) * ch + c]) * w;
                        }
                        tmp[(y * dw + x) * ch + c] = acc;
                    }
                }
            }
            let mut out = vec![0u8; dh * dw * ch];
            for (y, (lo, ws)) in yt.iter().enumerate() {
                for x in 0..dw {
                    for c in 0..ch {
                        let mut acc = 0.0;
                        for (k, &w) in ws.iter().enumerate() {
                            acc += tmp[((lo + k) * dw + x) * ch + c] * w;
                        }
                        out[(y * dw + x) * ch + c] = acc.round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
            out
        };

        for (sw, sh, dw, dh) in [(17, 13, 32, 24), (32, 24, 11, 9), (16, 16, 16, 16)] {
            let rgb: Vec<u8> = (0..(sw * sh * 3))
                .map(|i| ((i * 37 + 19) % 256) as u8)
                .collect();
            let got_rgb =
                resize_lanczos3_rgb8(&rgb, sw, sh, dw, dh, RoundingMode::HalfAwayFromZero).unwrap();
            let ref_rgb = direct_lanczos3(&rgb, sw, sh, dw, dh, 3);
            assert_eq!(got_rgb, ref_rgb, "RGB Lanczos3 mismatch for {sw}x{sh}->{dw}x{dh}");

            let plane: Vec<u8> = (0..(sw * sh))
                .map(|i| ((i * 53 + 7) % 256) as u8)
                .collect();
            let got_plane =
                resize_lanczos3_plane_u8(&plane, sw, sh, dw, dh, RoundingMode::HalfAwayFromZero)
                    .unwrap();
            let ref_plane = direct_lanczos3(&plane, sw, sh, dw, dh, 1);
            assert_eq!(
                got_plane, ref_plane,
                "Plane Lanczos3 mismatch for {sw}x{sh}->{dw}x{dh}"
            );
        }
    }

    #[test]
    fn resize_bilinear_planes_f32_antialiases_high_freq_downscale_and_preserves_constants() {
        // 64x64 1px alternating stripes downscaled 4x to 16x16: antialiased bilinear must average
        // smoothly to ~0.5 instead of aliasing to 0.0 or 1.0 like un-antialiased 2-tap bilinear.
        let mut stripes = vec![0.0_f32; 64 * 64];
        for y in 0..64 {
            for x in 0..64 {
                stripes[y * 64 + x] = if (x + y) % 2 == 0 { 1.0 } else { 0.0 };
            }
        }
        let down = resize_bilinear_planes_f32(&stripes, 1, 64, 64, 16, 16).unwrap();
        assert_eq!(down.len(), 16 * 16);
        for (i, &v) in down.iter().enumerate() {
            assert!(
                (v - 0.5).abs() < 0.08,
                "antialiased bilinear downscale aliased at pixel {i}: got {v}"
            );
        }

        // Upscaling a constant plane preserves value exactly.
        let constant = vec![0.37_f32; 8 * 8];
        let up = resize_bilinear_planes_f32(&constant, 1, 8, 8, 25, 31).unwrap();
        assert!(up.iter().all(|&v| (v - 0.37).abs() < 1e-6));
    }

    #[test]
    fn resize_bilinear_plane_u8_is_monotone_without_lanczos_ghost_rings() {
        // Sharp 32x32 cutout (solid 255 square [10..22, 10..22], 0 exterior) upscaled 4x to 128x128.
        let (sw, sh, dw, dh) = (32usize, 32usize, 128usize, 128usize);
        let mut mask = vec![0u8; sw * sh];
        for y in 10..22 {
            for x in 10..22 {
                mask[y * sw + x] = 255;
            }
        }
        let lanczos =
            resize_lanczos3_plane_u8(&mask, sw, sh, dw, dh, RoundingMode::HalfAwayFromZero)
                .unwrap();
        let bilinear =
            resize_bilinear_plane_u8(&mask, sw, sh, dw, dh, RoundingMode::HalfAwayFromZero)
                .unwrap();

        // Confirm Lanczos-3 exhibits positive ghost rings well outside the square (8..12 px away)
        // and dips below 255 inside the opaque region, whereas bilinear is strictly monotone.
        let far_exterior_y = 64;
        assert!(
            (28..36).any(|x| lanczos[far_exterior_y * dw + x] > 0),
            "expected Lanczos-3 positive ghost ring outside sharp cutout"
        );
        for y in 0..dh {
            for x in 0..dw {
                let v = bilinear[y * dw + x];
                // Strictly zero beyond the 1-src-px (4 dst px) edge band around [40..88].
                if !(38..90).contains(&x) || !(38..90).contains(&y) {
                    assert_eq!(v, 0, "bilinear alpha leaked ghost ring {v} at ({x},{y})");
                }
                // Strictly 255 inside the opaque interior [42..86].
                if (42..86).contains(&x) && (42..86).contains(&y) {
                    assert_eq!(v, 255, "bilinear alpha dipped to {v} inside opaque core ({x},{y})");
                }
            }
        }
        // Horizontal row across the left edge is monotonically non-decreasing.
        let row = &bilinear[64 * dw..64 * dw + 64];
        for w in row.windows(2) {
            assert!(w[0] <= w[1], "bilinear ramp not monotone: {} > {}", w[0], w[1]);
        }
    }

    #[test]
    fn resize_area_chw_f32_rayon_matches_serial_reference_bit_for_bit() {
        let (ch, sh, sw, dh, dw) = (3usize, 47usize, 63usize, 19usize, 29usize);
        let src: Vec<f32> = (0..(ch * sh * sw))
            .map(|i| ((i * 73 + 17) % 1009) as f32 / 504.0 - 1.0)
            .collect();
        let got = resize_area_chw_f32(&src, ch, sh, sw, dh, dw).unwrap();
        assert_eq!(got.len(), ch * dh * dw);
        for c in 0..ch {
            for dy in 0..dh {
                let y0 = (dy * sh) / dh;
                let y1 = ((dy + 1) * sh).div_ceil(dh).max(y0 + 1).min(sh);
                for dx in 0..dw {
                    let x0 = (dx * sw) / dw;
                    let x1 = ((dx + 1) * sw).div_ceil(dw).max(x0 + 1).min(sw);
                    let mut sum = 0.0_f64;
                    for sy in y0..y1 {
                        for sx in x0..x1 {
                            sum += f64::from(src[(c * sh + sy) * sw + sx]);
                        }
                    }
                    let want = (sum / ((y1 - y0) * (x1 - x0)) as f64) as f32;
                    let actual = got[(c * dh + dy) * dw + dx];
                    assert_eq!(
                        actual.to_bits(),
                        want.to_bits(),
                        "bit mismatch at ({c},{dy},{dx})"
                    );
                }
            }
        }
    }
}
