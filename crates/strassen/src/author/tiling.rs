//! Pure math for 2D/3D overlapping tile grid geometry, linear feather seam blending, and
//! OOM-step-down tile halving (`strassen::author::tiling`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero GPU/CUDA dependencies, zero model-specific logic.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Inclusive-start, concrete-size 2D tile rectangle inside an `[H, W]` spatial plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TileRect2d {
    pub y: usize,
    pub x: usize,
    pub height: usize,
    pub width: usize,
}

impl TileRect2d {
    /// Exclusive bottom row (`y + height`).
    #[inline]
    pub const fn y_end(self) -> usize {
        self.y + self.height
    }

    /// Exclusive right column (`x + width`).
    #[inline]
    pub const fn x_end(self) -> usize {
        self.x + self.width
    }

    /// Scale this rectangle by an integer spatial upscaling factor (e.g. `4x` for DAT2).
    #[inline]
    pub const fn scale(self, factor: usize) -> Self {
        Self {
            y: self.y * factor,
            x: self.x * factor,
            height: self.height * factor,
            width: self.width * factor,
        }
    }
}

/// Complete 2D overlapping tile cover for an `[image_height, image_width]` spatial plane.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileGrid2d {
    pub image_height: usize,
    pub image_width: usize,
    pub tile_height: usize,
    pub tile_width: usize,
    pub overlap_y: usize,
    pub overlap_x: usize,
    tiles: Vec<TileRect2d>,
}

impl TileGrid2d {
    /// Construct a deterministic 2D tile grid covering every pixel of `[image_height, image_width]`.
    pub fn new(
        image_height: usize,
        image_width: usize,
        tile_height: usize,
        tile_width: usize,
        overlap_y: usize,
        overlap_x: usize,
    ) -> Result<Self> {
        if image_height == 0 || image_width == 0 {
            return Err(Error::Config(format!(
                "TileGrid2d requires non-zero image dimensions, got {image_height}x{image_width}"
            )));
        }
        if tile_height == 0 || tile_width == 0 {
            return Err(Error::Config(format!(
                "TileGrid2d requires non-zero tile dimensions, got {tile_height}x{tile_width}"
            )));
        }
        let eff_th = tile_height.min(image_height);
        let eff_tw = tile_width.min(image_width);
        let eff_oy = if eff_th >= image_height {
            0
        } else {
            overlap_y.min(eff_th.saturating_sub(1))
        };
        let eff_ox = if eff_tw >= image_width {
            0
        } else {
            overlap_x.min(eff_tw.saturating_sub(1))
        };

        let y_spans = tile_spans_1d(image_height, eff_th, eff_oy);
        let x_spans = tile_spans_1d(image_width, eff_tw, eff_ox);
        let mut tiles = Vec::with_capacity(y_spans.len() * x_spans.len());
        for &(y, height) in &y_spans {
            for &(x, width) in &x_spans {
                tiles.push(TileRect2d {
                    y,
                    x,
                    height,
                    width,
                });
            }
        }

        Ok(Self {
            image_height,
            image_width,
            tile_height: eff_th,
            tile_width: eff_tw,
            overlap_y: eff_oy,
            overlap_x: eff_ox,
            tiles,
        })
    }

    /// Ordered slice of tiles covering the plane.
    #[inline]
    pub fn tiles(&self) -> &[TileRect2d] {
        &self.tiles
    }

    /// Number of tiles in this grid.
    #[inline]
    pub fn len(&self) -> usize {
        self.tiles.len()
    }

    /// True if empty (never true for a validated grid).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    /// OOM-step-down tile halving: halves `tile_height` and `tile_width` down toward
    /// `min_tile_size`, clamping overlaps so progress is guaranteed. Returns `None` once neither
    /// dimension can be shrunk further.
    pub fn halve_tile_size(&self, min_tile_size: usize) -> Option<Self> {
        let floor = min_tile_size.max(1);
        let next_th = (self.tile_height / 2).max(floor).min(self.tile_height);
        let next_tw = (self.tile_width / 2).max(floor).min(self.tile_width);
        if next_th == self.tile_height && next_tw == self.tile_width {
            return None;
        }
        let next_oy = self.overlap_y.min(next_th / 2);
        let next_ox = self.overlap_x.min(next_tw / 2);
        Self::new(
            self.image_height,
            self.image_width,
            next_th,
            next_tw,
            next_oy,
            next_ox,
        )
        .ok()
    }
}

/// Inclusive-start, concrete-size 3D spatio-temporal tile box inside `[T, H, W]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TileRect3d {
    pub t: usize,
    pub y: usize,
    pub x: usize,
    pub depth: usize,
    pub height: usize,
    pub width: usize,
}

impl TileRect3d {
    #[inline]
    pub const fn t_end(self) -> usize {
        self.t + self.depth
    }

    #[inline]
    pub const fn y_end(self) -> usize {
        self.y + self.height
    }

    #[inline]
    pub const fn x_end(self) -> usize {
        self.x + self.width
    }
}

/// Complete 3D overlapping spatio-temporal tile cover for a `[T, H, W]` video volume.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileGrid3d {
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub tile_frames: usize,
    pub tile_height: usize,
    pub tile_width: usize,
    pub overlap_t: usize,
    pub overlap_y: usize,
    pub overlap_x: usize,
    tiles: Vec<TileRect3d>,
}

impl TileGrid3d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        frames: usize,
        height: usize,
        width: usize,
        tile_frames: usize,
        tile_height: usize,
        tile_width: usize,
        overlap_t: usize,
        overlap_y: usize,
        overlap_x: usize,
    ) -> Result<Self> {
        if frames == 0 || height == 0 || width == 0 {
            return Err(Error::Config(format!(
                "TileGrid3d requires non-zero volume dimensions, got {frames}x{height}x{width}"
            )));
        }
        if tile_frames == 0 || tile_height == 0 || tile_width == 0 {
            return Err(Error::Config(format!(
                "TileGrid3d requires non-zero tile dimensions, got {tile_frames}x{tile_height}x{tile_width}"
            )));
        }
        let eff_tt = tile_frames.min(frames);
        let eff_th = tile_height.min(height);
        let eff_tw = tile_width.min(width);
        let eff_ot = if eff_tt >= frames {
            0
        } else {
            overlap_t.min(eff_tt.saturating_sub(1))
        };
        let eff_oy = if eff_th >= height {
            0
        } else {
            overlap_y.min(eff_th.saturating_sub(1))
        };
        let eff_ox = if eff_tw >= width {
            0
        } else {
            overlap_x.min(eff_tw.saturating_sub(1))
        };

        let t_spans = tile_spans_1d(frames, eff_tt, eff_ot);
        let y_spans = tile_spans_1d(height, eff_th, eff_oy);
        let x_spans = tile_spans_1d(width, eff_tw, eff_ox);
        let mut tiles = Vec::with_capacity(t_spans.len() * y_spans.len() * x_spans.len());
        for &(t, depth) in &t_spans {
            for &(y, h) in &y_spans {
                for &(x, w) in &x_spans {
                    tiles.push(TileRect3d {
                        t,
                        y,
                        x,
                        depth,
                        height: h,
                        width: w,
                    });
                }
            }
        }
        Ok(Self {
            frames,
            height,
            width,
            tile_frames: eff_tt,
            tile_height: eff_th,
            tile_width: eff_tw,
            overlap_t: eff_ot,
            overlap_y: eff_oy,
            overlap_x: eff_ox,
            tiles,
        })
    }

    #[inline]
    pub fn tiles(&self) -> &[TileRect3d] {
        &self.tiles
    }

    /// Halve spatial tile dimensions `(tile_height, tile_width)` down toward `min_spatial_tile`.
    pub fn halve_spatial(&self, min_spatial_tile: usize) -> Option<Self> {
        let floor = min_spatial_tile.max(1);
        let next_th = (self.tile_height / 2).max(floor).min(self.tile_height);
        let next_tw = (self.tile_width / 2).max(floor).min(self.tile_width);
        if next_th == self.tile_height && next_tw == self.tile_width {
            return None;
        }
        Self::new(
            self.frames,
            self.height,
            self.width,
            self.tile_frames,
            next_th,
            next_tw,
            self.overlap_t,
            self.overlap_y.min(next_th / 2),
            self.overlap_x.min(next_tw / 2),
        )
        .ok()
    }
}

/// Partition `[0..total)` into overlapping 1D spans `(start, len)` with `len <= tile`.
///
/// The final span is clamped backward to preserve uniform `tile` width whenever `tile <= total`,
/// maximizing plan-cache reuse across interior and boundary tiles.
pub fn tile_spans_1d(total: usize, tile: usize, overlap: usize) -> Vec<(usize, usize)> {
    if total == 0 {
        return Vec::new();
    }
    let eff_tile = tile.max(1).min(total);
    let stride = eff_tile.saturating_sub(overlap).max(1);
    let mut spans = Vec::new();
    let mut start = 0usize;
    loop {
        if start + eff_tile >= total {
            let clamped = total - eff_tile;
            if spans.last().copied() != Some((clamped, eff_tile)) {
                spans.push((clamped, eff_tile));
            }
            break;
        }
        spans.push((start, eff_tile));
        start += stride;
    }
    spans
}

/// Compute a 1D linear feather ramp of length `len` for a tile occupying `[start..start + len)`
/// inside `[0..total)`: exterior image boundaries stay at `1.0`, while interior overlap edges
/// ramp smoothly in `(0, 1]` so overlapping tiles blend seamlessly without zero-weight holes.
pub fn feather_ramp_1d(start: usize, len: usize, total: usize, overlap: usize) -> Vec<f32> {
    let mut weights = vec![1.0_f32; len];
    if overlap == 0 || len == 0 {
        return weights;
    }
    let ramp = overlap.min(len);
    let has_left = start > 0;
    let has_right = start + len < total;

    if has_left {
        for (i, w) in weights.iter_mut().enumerate().take(ramp) {
            let frac = (i as f32 + 0.5) / (ramp as f32);
            *w = (*w).min(frac);
        }
    }
    if has_right {
        for i in 0..ramp {
            let idx = len - 1 - i;
            let frac = (i as f32 + 0.5) / (ramp as f32);
            weights[idx] = weights[idx].min(frac);
        }
    }
    weights
}

/// Separable 2D linear feather weight mask (`[tile.height * tile.width]`, row-major) for exact
/// overlap seam blending.
pub fn feather_weights_2d(
    tile: TileRect2d,
    image_height: usize,
    image_width: usize,
    overlap_y: usize,
    overlap_x: usize,
) -> Vec<f32> {
    let wy = feather_ramp_1d(tile.y, tile.height, image_height, overlap_y);
    let wx = feather_ramp_1d(tile.x, tile.width, image_width, overlap_x);
    let mut out = Vec::with_capacity(tile.height * tile.width);
    for &fy in &wy {
        for &fx in &wx {
            out.push(fy * fx);
        }
    }
    out
}

/// Separable 3D linear feather weight mask (`[depth * height * width]`, T-H-W row-major).
pub fn feather_weights_3d(
    tile: TileRect3d,
    frames: usize,
    height: usize,
    width: usize,
    overlap_t: usize,
    overlap_y: usize,
    overlap_x: usize,
) -> Vec<f32> {
    let wt = feather_ramp_1d(tile.t, tile.depth, frames, overlap_t);
    let wy = feather_ramp_1d(tile.y, tile.height, height, overlap_y);
    let wx = feather_ramp_1d(tile.x, tile.width, width, overlap_x);
    let mut out = Vec::with_capacity(tile.depth * tile.height * tile.width);
    for &ft in &wt {
        for &fy in &wy {
            for &fx in &wx {
                out.push(ft * fy * fx);
            }
        }
    }
    out
}

/// Extract one `[C, tile.height, tile.width]` NCHW `f32` tile from a `[C, image_h, image_w]` image.
pub fn extract_tile_nchw_f32(
    image: &[f32],
    channels: usize,
    image_h: usize,
    image_w: usize,
    rect: TileRect2d,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(channels * rect.height * rect.width);
    for c in 0..channels {
        let ch_base = c * image_h * image_w;
        for dy in 0..rect.height {
            let row_base = ch_base + (rect.y + dy) * image_w + rect.x;
            out.extend_from_slice(&image[row_base..row_base + rect.width]);
        }
    }
    out
}

/// Accumulate a feathered `[C, out_rect.height, out_rect.width]` tile into `[C, out_h, out_w]`
/// `acc` and `[out_h, out_w]` `weight_sum`.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_tile_nchw_f32(
    acc: &mut [f32],
    weight_sum: &mut [f32],
    tile: &[f32],
    channels: usize,
    out_h: usize,
    out_w: usize,
    out_rect: TileRect2d,
    feather: &[f32],
) {
    let tile_hw = out_rect.height * out_rect.width;
    let out_hw = out_h * out_w;
    for dy in 0..out_rect.height {
        let dst_y = out_rect.y + dy;
        for dx in 0..out_rect.width {
            let dst_x = out_rect.x + dx;
            let f_idx = dy * out_rect.width + dx;
            let w = feather[f_idx];
            weight_sum[dst_y * out_w + dst_x] += w;
            for c in 0..channels {
                let src_v = tile[c * tile_hw + f_idx];
                acc[c * out_hw + dst_y * out_w + dst_x] += src_v * w;
            }
        }
    }
}

/// Normalize feathered NCHW tile accumulator in-place by `weight_sum`.
pub fn normalize_accumulated_nchw_f32(
    acc: &mut [f32],
    weight_sum: &[f32],
    channels: usize,
    out_h: usize,
    out_w: usize,
) {
    let out_hw = out_h * out_w;
    for c in 0..channels {
        let ch = &mut acc[c * out_hw..(c + 1) * out_hw];
        for (dst, &w) in ch.iter_mut().zip(weight_sum.iter()) {
            if w > 0.0 {
                *dst /= w;
            }
        }
    }
}
