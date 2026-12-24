//! Shared 2D/3D spatial tiling planners, two overlap ramp formulas, causal temporal VAE
//! decode/encode window planners, normalized temporal window blending, generic N-D axis
//! slice/concat/linear-blend/stitch helpers (FP32 and zero-copy batched 16-bit), per-channel
//! latent statistics, NCTHW pixel normalization/denormalization, IEEE-754 FP16 round-trip, and
//! deterministic posterior sampling.
//!
//! Blend ramp conventions (DAT2 tiles through `strassen::author::run_tiled_2d`):
//! 1. **Centered ramp** (`(pos + 0.5) / ov`, [`centered_linear_ramp_weight`] + [`compute_tile_ranges`]):
//!    SDXL / FLUX.2 Conv2d tiled VAE decoder.
//! 2. **Endpoint ramp** (`i / extent`, [`linear_blend_weights`] + [`split_tiles_aligned`]):
//!    MiniMax-H3 & LTX-2.5 3D/2D video/image VAEs.

use std::sync::OnceLock;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{MediaError, Result};

// ============================================================================
// 1. Centered Ramp Tiling, 2D/3D Tile Grids & NCHW Seam Blending
// ============================================================================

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

/// Compute 1D tile ranges `(start, end)` covering `0..total` with tiles of width `<= tile`
/// and step `tile - overlap`. The final tile is clamped flush to `total` so every tile keeps
/// full width `tile` whenever `total >= tile`.
pub fn compute_tile_ranges(total: usize, tile: usize, overlap: usize) -> Vec<(usize, usize)> {
    if total <= tile {
        return vec![(0, total)];
    }
    tile_spans_1d(total, tile, overlap)
        .into_iter()
        .map(|(start, len)| (start, start + len))
        .collect()
}

/// Smooth 1D centered linear ramp weight in `(0, 1]` for local pixel `pos` inside a tile of width
/// `len` that overlaps its previous tile by `left_ov` pixels and its next tile by `right_ov`
/// pixels: `(pos + 0.5) / left_ov` and `(len - 1 - pos + 0.5) / right_ov`.
///
/// Adjacent tiles' complementary ramps sum identically to `1.0` across their overlap.
#[inline]
pub fn centered_linear_ramp_weight(pos: usize, len: usize, left_ov: usize, right_ov: usize) -> f64 {
    let mut w = 1.0_f64;
    if left_ov > 0 && pos < left_ov {
        w = w.min((pos as f64 + 0.5) / (left_ov as f64));
    }
    if right_ov > 0 && pos >= len.saturating_sub(right_ov) {
        let dist_from_end = len - 1 - pos;
        w = w.min((dist_from_end as f64 + 0.5) / (right_ov as f64));
    }
    w
}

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

fn clamp_tile_axis(total: usize, tile: usize, overlap: usize) -> (usize, usize) {
    let eff_tile = tile.min(total);
    let eff_ov = if eff_tile >= total { 0 } else { overlap.min(eff_tile.saturating_sub(1)) };
    (eff_tile, eff_ov)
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
        if image_height == 0 || image_width == 0 || tile_height == 0 || tile_width == 0 {
            return Err(MediaError::Geometry(format!(
                "TileGrid2d requires non-zero dimensions, got image={image_height}x{image_width}, tile={tile_height}x{tile_width}"
            )));
        }
        let (eff_th, eff_oy) = clamp_tile_axis(image_height, tile_height, overlap_y);
        let (eff_tw, eff_ox) = clamp_tile_axis(image_width, tile_width, overlap_x);
        let y_spans = tile_spans_1d(image_height, eff_th, eff_oy);
        let x_spans = tile_spans_1d(image_width, eff_tw, eff_ox);
        let mut tiles = Vec::with_capacity(y_spans.len() * x_spans.len());
        for &(y, height) in &y_spans {
            for &(x, width) in &x_spans {
                tiles.push(TileRect2d { y, x, height, width });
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

    #[inline]
    pub fn tiles(&self) -> &[TileRect2d] {
        &self.tiles
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tiles.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    /// OOM-step-down tile halving down toward `min_tile_size`; returns `None` once neither
    /// dimension can shrink further.
    pub fn halve_tile_size(&self, min_tile_size: usize) -> Option<Self> {
        let floor = min_tile_size.max(1);
        let next_th = (self.tile_height / 2).max(floor).min(self.tile_height);
        let next_tw = (self.tile_width / 2).max(floor).min(self.tile_width);
        if next_th == self.tile_height && next_tw == self.tile_width {
            return None;
        }
        Self::new(
            self.image_height,
            self.image_width,
            next_th,
            next_tw,
            self.overlap_y.min(next_th / 2),
            self.overlap_x.min(next_tw / 2),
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
        if frames == 0 || height == 0 || width == 0 || tile_frames == 0 || tile_height == 0 || tile_width == 0 {
            return Err(MediaError::Geometry(format!(
                "TileGrid3d requires non-zero dimensions, got vol={frames}x{height}x{width}, tile={tile_frames}x{tile_height}x{tile_width}"
            )));
        }
        let (eff_tt, eff_ot) = clamp_tile_axis(frames, tile_frames, overlap_t);
        let (eff_th, eff_oy) = clamp_tile_axis(height, tile_height, overlap_y);
        let (eff_tw, eff_ox) = clamp_tile_axis(width, tile_width, overlap_x);
        let t_spans = tile_spans_1d(frames, eff_tt, eff_ot);
        let y_spans = tile_spans_1d(height, eff_th, eff_oy);
        let x_spans = tile_spans_1d(width, eff_tw, eff_ox);
        let mut tiles = Vec::with_capacity(t_spans.len() * y_spans.len() * x_spans.len());
        for &(t, depth) in &t_spans {
            for &(y, h) in &y_spans {
                for &(x, w) in &x_spans {
                    tiles.push(TileRect3d { t, y, x, depth, height: h, width: w });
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

/// 1D centered linear feather ramp of length `len` for `[start..start + len)` inside `[0..total)`:
/// exterior boundaries stay at `1.0`, interior overlap edges ramp smoothly via
/// [`centered_linear_ramp_weight`].
pub fn feather_ramp_1d(start: usize, len: usize, total: usize, overlap: usize) -> Vec<f32> {
    let ramp = overlap.min(len);
    let left_ov = if start > 0 { ramp } else { 0 };
    let right_ov = if start + len < total { ramp } else { 0 };
    (0..len)
        .map(|pos| centered_linear_ramp_weight(pos, len, left_ov, right_ov) as f32)
        .collect()
}

/// Separable 2D linear feather weight mask (`[tile.height * tile.width]`, row-major).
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

/// Extract one `[C, rect.height, rect.width]` NCHW `f32` tile from `[C, image_h, image_w]`.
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
                acc[c * out_hw + dst_y * out_w + dst_x] += tile[c * tile_hw + f_idx] * w;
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

// ============================================================================
// 2. Endpoint Ramp & Round-Robin Aligned Tiling (MiniMax-H3 & LTX-2.5 VAEs)
// ============================================================================

/// 1-D spatial tile decomposition returned by [`split_tiles_aligned`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TilePlan {
    /// Start coordinate (in pixels) of each tile along the axis.
    pub starts: Vec<usize>,
    /// Length (in pixels) of each tile along the axis.
    pub lengths: Vec<usize>,
    /// Overlap (in pixels) between tile `i` and tile `i + 1` (`len == starts.len() - 1`).
    pub overlaps: Vec<usize>,
}

impl TilePlan {
    #[inline]
    pub fn num_tiles(&self) -> usize {
        self.starts.len()
    }

    /// True if every tile along this axis has identical length.
    #[inline]
    pub fn uniform_lengths(&self) -> bool {
        self.lengths
            .first()
            .is_none_or(|&first| self.lengths.iter().all(|&l| l == first))
    }

    /// Divide all pixel-space overlaps by `spatial_ratio` to obtain latent-space overlaps.
    pub fn latent_overlaps(&self, spatial_ratio: usize) -> Result<Vec<usize>> {
        if spatial_ratio == 0 {
            return Err(MediaError::Geometry(
                "spatial_ratio must be positive".into(),
            ));
        }
        for &ov in &self.overlaps {
            if !ov.is_multiple_of(spatial_ratio) {
                return Err(MediaError::Geometry(format!(
                    "tile overlap {ov} is not divisible by spatial_ratio {spatial_ratio}"
                )));
            }
        }
        Ok(self.overlaps.iter().map(|&ov| ov / spatial_ratio).collect())
    }
}

/// 2-D spatial tile grid plan across height and width.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileGridPlan {
    pub y: TilePlan,
    pub x: TilePlan,
}

impl TileGridPlan {
    pub fn build(
        height: usize,
        width: usize,
        tile_size: usize,
        min_overlap: usize,
        align: usize,
    ) -> Result<Self> {
        Ok(Self {
            y: split_tiles_aligned(height, tile_size, min_overlap, align)?,
            x: split_tiles_aligned(width, tile_size, min_overlap, align)?,
        })
    }

    #[inline]
    pub fn num_rows(&self) -> usize {
        self.y.num_tiles()
    }

    #[inline]
    pub fn num_cols(&self) -> usize {
        self.x.num_tiles()
    }

    #[inline]
    pub fn num_tiles(&self) -> usize {
        self.num_rows() * self.num_cols()
    }

    #[inline]
    pub fn all_tiles_same_size(&self) -> bool {
        self.y.uniform_lengths() && self.x.uniform_lengths()
    }
}

/// Lay `tile_size` tiles over `length` pixels with overlaps `>= min_overlap`,
/// distributing excess slack round-robin in steps of `align`.
pub fn split_tiles_aligned(
    length: usize,
    tile_size: usize,
    min_overlap: usize,
    align: usize,
) -> Result<TilePlan> {
    if length == 0 {
        return Err(MediaError::Geometry(
            "split_tiles length must be positive".into(),
        ));
    }
    if tile_size == 0 || align == 0 {
        return Err(MediaError::Geometry(format!(
            "split_tiles tile_size ({tile_size}) and align ({align}) must be positive"
        )));
    }
    if min_overlap >= tile_size {
        return Err(MediaError::Geometry(format!(
            "split_tiles min_overlap ({min_overlap}) must be strictly less than tile_size ({tile_size})"
        )));
    }
    if !length.is_multiple_of(align) {
        return Err(MediaError::Geometry(format!(
            "split_tiles length ({length}) must be a multiple of align ({align})"
        )));
    }
    if tile_size >= length {
        return Ok(TilePlan {
            starts: vec![0],
            lengths: vec![length],
            overlaps: Vec::new(),
        });
    }
    if !tile_size.is_multiple_of(align) || !min_overlap.is_multiple_of(align) {
        return Err(MediaError::Geometry(format!(
            "split_tiles tile_size ({tile_size}) and min_overlap ({min_overlap}) must be multiples of align ({align}) when length ({length}) > tile_size"
        )));
    }

    let mut num_tiles = length.div_ceil(tile_size);
    while tile_size * num_tiles < min_overlap * (num_tiles - 1) + length {
        num_tiles += 1;
    }

    let num_gaps = num_tiles - 1;
    let mut overlaps = vec![min_overlap; num_gaps];
    let total_overlap: usize = overlaps.iter().sum();
    let remaining = tile_size * num_tiles - total_overlap - length;
    let steps = remaining / align;
    for i in 0..steps {
        overlaps[i % num_gaps] += align;
    }

    let mut starts = Vec::with_capacity(num_tiles);
    starts.push(0);
    for &ov in &overlaps {
        let prev = *starts.last().unwrap_or(&0);
        starts.push(prev + tile_size - ov);
    }

    Ok(TilePlan {
        starts,
        lengths: vec![tile_size; num_tiles],
        overlaps,
    })
}

/// Endpoint linear cross-fade weights `(weight_a, weight_b)` of length `extent`:
/// `weight_b[i] = i / extent`, `weight_a[i] = 1 - weight_b[i]` (`weight_a[i] + weight_b[i] == 1.0`).
pub fn linear_blend_weights(extent: usize) -> (Vec<f32>, Vec<f32>) {
    let mut wa = Vec::with_capacity(extent);
    let mut wb = Vec::with_capacity(extent);
    let denom = extent as f32;
    for i in 0..extent {
        let b = (i as f32) / denom;
        wa.push(1.0 - b);
        wb.push(b);
    }
    (wa, wb)
}

// ============================================================================
// 3. Causal Temporal VAE Decode / Encode Plans & Normalized Temporal Blending
// ============================================================================

/// One temporal latent slice decoded into a `clip` window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausalTemporalWindow {
    pub chunk_index: usize,
    pub latent_start: usize,
    pub latent_end: usize,
}

impl CausalTemporalWindow {
    #[inline]
    pub fn latent_len(&self) -> usize {
        self.latent_end - self.latent_start
    }
}

/// Complete deterministic streaming causal temporal decode plan (e.g. MiniMax-H3 `clip_length=17`,
/// `temporal_ratio=4`, `token_drop=3` -> `7`-latent windows stepping by `5`, `5`-frame overlap).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausalTemporalDecodePlan {
    pub clip_length: usize,
    pub temporal_ratio: usize,
    pub token_drop: usize,
    pub tokens_chunk_size: usize,
    pub token_overlap: usize,
    pub frame_pre_padding: usize,
    pub frame_overlap: usize,
    pub chunk_num_frames: usize,
    pub input_latents: usize,
    pub pad_tokens: usize,
    pub pad_frames: usize,
    pub windows: Vec<CausalTemporalWindow>,
    pub output_frames: usize,
}

impl CausalTemporalDecodePlan {
    /// Build a parameterized causal temporal decode plan.
    pub fn with_params(
        num_latents: usize,
        clip_length: usize,
        temporal_ratio: usize,
        token_drop: usize,
    ) -> Result<Self> {
        if num_latents == 0 {
            return Err(MediaError::Geometry(
                "CausalTemporalDecodePlan requires num_latents >= 1".into(),
            ));
        }
        if clip_length == 0 || temporal_ratio == 0 {
            return Err(MediaError::Geometry(format!(
                "clip_length ({clip_length}) and temporal_ratio ({temporal_ratio}) must be positive"
            )));
        }

        let frame_pre_padding = (temporal_ratio - (clip_length % temporal_ratio)) % temporal_ratio;
        let tokens_chunk_size = clip_length.div_ceil(temporal_ratio);
        if token_drop >= tokens_chunk_size {
            return Err(MediaError::Geometry(format!(
                "CausalTemporalDecodePlan token_drop ({token_drop}) must be strictly less than tokens_chunk_size ({tokens_chunk_size})"
            )));
        }
        let token_overlap =
            (tokens_chunk_size - (token_drop % tokens_chunk_size)) % tokens_chunk_size;
        let frame_overlap = (token_overlap * temporal_ratio).saturating_sub(frame_pre_padding);
        let chunk_num_frames = tokens_chunk_size * temporal_ratio;

        let num_tokens = num_latents + token_drop;
        let mut pad_tokens =
            (tokens_chunk_size - (num_tokens % tokens_chunk_size)) % tokens_chunk_size;
        let min_total_tokens = tokens_chunk_size * (1 + usize::from(token_drop > 0));
        if num_tokens + pad_tokens < min_total_tokens {
            pad_tokens = min_total_tokens - num_tokens;
        }
        let total_padded_tokens = num_tokens + pad_tokens;
        let num_chunks = total_padded_tokens / tokens_chunk_size - usize::from(token_drop > 0);

        let window_len = tokens_chunk_size + token_overlap;
        let mut windows = Vec::with_capacity(num_chunks);
        for i in 0..num_chunks {
            let start = i * tokens_chunk_size;
            windows.push(CausalTemporalWindow {
                chunk_index: i,
                latent_start: start,
                latent_end: start + window_len,
            });
        }

        let intra_tail = clip_length % temporal_ratio;
        let mut pad_frames = 0usize;
        for k in 0..pad_tokens {
            if intra_tail != 0 && (num_latents + k).is_multiple_of(tokens_chunk_size) {
                pad_frames += intra_tail;
            } else {
                pad_frames += temporal_ratio;
            }
        }

        let uncropped_frames =
            num_chunks * clip_length + usize::from(token_drop > 0) * frame_overlap;
        let output_frames = uncropped_frames.saturating_sub(pad_frames);

        Ok(Self {
            clip_length,
            temporal_ratio,
            token_drop,
            tokens_chunk_size,
            token_overlap,
            frame_pre_padding,
            frame_overlap,
            chunk_num_frames,
            input_latents: num_latents,
            pad_tokens,
            pad_frames,
            windows,
            output_frames,
        })
    }

    /// Number of pixel frames produced by each latent slot `latent_index`.
    pub fn latent_frame_span(&self, latent_index: usize) -> usize {
        let intra_tail = self.clip_length % self.temporal_ratio;
        if intra_tail != 0 && latent_index.is_multiple_of(self.tokens_chunk_size) {
            intra_tail
        } else {
            self.temporal_ratio
        }
    }
}

/// Temporal clip plan for causal 3D video encoding (`T == 1` image fast-path vs `clip_length` clips).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausalTemporalEncodePlan {
    pub input_frames: usize,
    pub clip_length: usize,
    pub pad_frames: usize,
    pub num_clips: usize,
    pub token_drop: usize,
    pub single_frame: bool,
}

impl CausalTemporalEncodePlan {
    pub fn build(input_frames: usize, clip_length: usize, token_drop: usize) -> Result<Self> {
        if input_frames == 0 {
            return Err(MediaError::Geometry(
                "CausalTemporalEncodePlan requires input_frames >= 1".into(),
            ));
        }
        if clip_length == 0 {
            return Err(MediaError::Geometry(
                "CausalTemporalEncodePlan requires clip_length >= 1".into(),
            ));
        }
        if input_frames == 1 {
            return Ok(Self {
                input_frames: 1,
                clip_length,
                pad_frames: 0,
                num_clips: 1,
                token_drop: 0,
                single_frame: true,
            });
        }
        let pad_frames = (clip_length - (input_frames % clip_length)) % clip_length;
        let num_clips = (input_frames + pad_frames) / clip_length;
        Ok(Self {
            input_frames,
            clip_length,
            pad_frames,
            num_clips,
            token_drop,
            single_frame: false,
        })
    }
}

/// Compute per-window normalized linear ramp weights (`Vec<Vec<f32>>`, one weight per frame in
/// each `(start_frame, num_frames)` window) summing to `1.0` at every frame `0..total_frames`.
pub fn temporal_blend_weights(
    windows: &[(usize, usize)],
    total_frames: usize,
) -> Result<Vec<Vec<f32>>> {
    if windows.is_empty() || total_frames == 0 {
        return Err(MediaError::Geometry(
            "temporal_blend_weights requires nonempty windows and positive total_frames".into(),
        ));
    }
    let mut raw: Vec<Vec<f32>> = Vec::with_capacity(windows.len());
    for (idx, &(start_frame, num_frames)) in windows.iter().enumerate() {
        let end_frame = start_frame.checked_add(num_frames).ok_or_else(|| {
            MediaError::Geometry(format!("window {idx} start_frame + num_frames overflow"))
        })?;
        if end_frame > total_frames {
            return Err(MediaError::Geometry(format!(
                "window {idx} [{start_frame}..{end_frame}) exceeds total_frames={total_frames}"
            )));
        }
        let mut w = vec![1.0_f32; num_frames];
        if idx > 0 {
            let (prev_start, prev_len) = windows[idx - 1];
            let prev_end = prev_start + prev_len;
            if prev_end < start_frame {
                return Err(MediaError::Geometry(format!(
                    "gap between window {} (end={prev_end}) and window {idx} (start={start_frame})",
                    idx - 1
                )));
            }
            let shared = prev_end - start_frame;
            for (k, slot) in w.iter_mut().take(shared.min(num_frames)).enumerate() {
                *slot = ((k + 1) as f32) / ((shared + 1) as f32);
            }
        }
        if idx + 1 < windows.len() {
            let (next_start, _) = windows[idx + 1];
            if end_frame < next_start {
                return Err(MediaError::Geometry(format!(
                    "gap between window {idx} (end={end_frame}) and window {} (start={next_start})",
                    idx + 1
                )));
            }
            let shared = end_frame - next_start;
            let ramp_start = num_frames.saturating_sub(shared);
            for k in 0..shared.min(num_frames) {
                let ramp = ((shared - k) as f32) / ((shared + 1) as f32);
                w[ramp_start + k] = w[ramp_start + k].min(ramp);
            }
        }
        raw.push(w);
    }

    let mut total = vec![0.0_f32; total_frames];
    for (&(start_frame, _), w) in windows.iter().zip(raw.iter()) {
        for (k, &val) in w.iter().enumerate() {
            total[start_frame + k] += val;
        }
    }
    if let Some((f, _)) = total.iter().enumerate().find(|&(_, &t)| t <= 0.0) {
        return Err(MediaError::Geometry(format!(
            "temporal windows leave frame {f} uncovered (total weight = 0)"
        )));
    }

    let mut normalized = Vec::with_capacity(windows.len());
    for (&(start_frame, _), w) in windows.iter().zip(raw) {
        let norm_w: Vec<f32> = w
            .into_iter()
            .enumerate()
            .map(|(k, val)| val / total[start_frame + k])
            .collect();
        normalized.push(norm_w);
    }
    Ok(normalized)
}

/// Blend per-window frame buffers into one contiguous `[total_frames * frame_stride]` output
/// using normalized linear ramp weights from [`temporal_blend_weights`].
pub fn blend_temporal_windows(
    windows: &[(usize, usize)],
    window_outputs: &[&[f32]],
    total_frames: usize,
    frame_stride: usize,
) -> Result<Vec<f32>> {
    if windows.len() != window_outputs.len() {
        return Err(MediaError::Geometry(format!(
            "blend_temporal_windows: {} windows != {} outputs",
            windows.len(),
            window_outputs.len()
        )));
    }
    let weights = temporal_blend_weights(windows, total_frames)?;
    let out_len = total_frames
        .checked_mul(frame_stride)
        .ok_or_else(|| MediaError::Geometry("blend_temporal_windows output len overflow".into()))?;
    let mut out = vec![0.0_f32; out_len];
    for (idx, ((&(start_frame, num_frames), &buf), w)) in windows
        .iter()
        .zip(window_outputs.iter())
        .zip(weights.iter())
        .enumerate()
    {
        let expected = num_frames.checked_mul(frame_stride).ok_or_else(|| {
            MediaError::Geometry("blend_temporal_windows window stride overflow".into())
        })?;
        if buf.len() != expected {
            return Err(MediaError::Geometry(format!(
                "window {idx} output len {} != num_frames({num_frames}) * frame_stride({frame_stride}) ({expected})",
                buf.len()
            )));
        }
        for (k, &weight) in w.iter().enumerate() {
            let src_frame = &buf[k * frame_stride..(k + 1) * frame_stride];
            let dst_frame = &mut out
                [(start_frame + k) * frame_stride..(start_frame + k + 1) * frame_stride];
            for (d, &s) in dst_frame.iter_mut().zip(src_frame.iter()) {
                *d += weight * s;
            }
        }
    }
    Ok(out)
}

// ============================================================================
// 4. Generic N-D Axis Slice/Concat, Endpoint Blending & 2D Tile Stitching
// ============================================================================

fn resolve_axis(dim: isize, ndim: usize) -> Result<usize> {
    let ndim_i = isize::try_from(ndim)
        .map_err(|_| MediaError::Geometry(format!("rank {ndim} exceeds isize::MAX")))?;
    let idx = if dim < 0 {
        dim.checked_add(ndim_i).unwrap_or(-1)
    } else {
        dim
    };
    if idx < 0 || idx >= ndim_i {
        return Err(MediaError::Geometry(format!(
            "axis {dim} out of bounds for rank {ndim}"
        )));
    }
    Ok(idx as usize)
}

fn checked_shape_numel(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .copied()
        .try_fold(1usize, |acc, d| acc.checked_mul(d))
        .ok_or_else(|| MediaError::Geometry(format!("tensor shape {shape:?} product overflow")))
}

/// Extract a contiguous sub-slice `[start .. start + len]` along `dim` from an N-D `f32` buffer.
pub fn slice_axis_f32(
    data: &[f32],
    shape: &[usize],
    dim: isize,
    start: usize,
    len: usize,
) -> Result<(Vec<f32>, Vec<usize>)> {
    let axis = resolve_axis(dim, shape.len())?;
    let expected = checked_shape_numel(shape)?;
    if data.len() != expected {
        return Err(MediaError::Geometry(format!(
            "slice_axis_f32 data len {} != shape {shape:?} product {expected}",
            data.len()
        )));
    }
    let axis_len = shape[axis];
    if start.checked_add(len).is_none_or(|end| end > axis_len) {
        return Err(MediaError::Geometry(format!(
            "slice_axis_f32 range {start}..{start}+{len} out of bounds for axis {axis} len {axis_len}"
        )));
    }
    let outer: usize = shape[..axis].iter().copied().product();
    let inner: usize = shape[axis + 1..].iter().copied().product();
    let mut out = vec![0.0f32; outer * len * inner];
    let src_stride = axis_len * inner;
    let dst_stride = len * inner;
    if outer >= 2 && out.len() >= 1_000_000 {
        out.par_chunks_mut(dst_stride).enumerate().for_each(|(o, dst)| {
            let src_off = o * src_stride + start * inner;
            dst.copy_from_slice(&data[src_off..src_off + dst_stride]);
        });
    } else {
        for o in 0..outer {
            let src_off = o * src_stride + start * inner;
            let dst_off = o * dst_stride;
            out[dst_off..dst_off + dst_stride]
                .copy_from_slice(&data[src_off..src_off + dst_stride]);
        }
    }
    let mut out_shape = shape.to_vec();
    out_shape[axis] = len;
    Ok((out, out_shape))
}

/// Concatenate N-D `f32` buffers along `dim`.
pub fn concat_axis_f32(
    parts: &[(&[f32], &[usize])],
    dim: isize,
) -> Result<(Vec<f32>, Vec<usize>)> {
    if parts.is_empty() {
        return Err(MediaError::Geometry(
            "concat_axis_f32 requires >= 1 input".into(),
        ));
    }
    let ndim = parts[0].1.len();
    let axis = resolve_axis(dim, ndim)?;
    let mut total_axis = 0usize;
    for &(buf, sh) in parts {
        if sh.len() != ndim {
            return Err(MediaError::Geometry(
                "concat_axis_f32 rank mismatch".into(),
            ));
        }
        for ax in 0..ndim {
            if ax != axis && sh[ax] != parts[0].1[ax] {
                return Err(MediaError::Geometry(format!(
                    "concat_axis_f32 non-concat axis {ax} mismatch: {sh:?} vs {:?}",
                    parts[0].1
                )));
            }
        }
        let expected = checked_shape_numel(sh)?;
        if buf.len() != expected {
            return Err(MediaError::Geometry(format!(
                "concat_axis_f32 part len {} != shape {sh:?} product {expected}",
                buf.len()
            )));
        }
        total_axis = total_axis
            .checked_add(sh[axis])
            .ok_or_else(|| MediaError::Geometry("concat_axis_f32 axis length overflow".into()))?;
    }
    let outer: usize = parts[0].1[..axis].iter().copied().product();
    let inner: usize = parts[0].1[axis + 1..].iter().copied().product();
    let total_elems = outer
        .checked_mul(total_axis)
        .and_then(|n| n.checked_mul(inner))
        .ok_or_else(|| MediaError::Geometry("concat_axis_f32 output size overflow".into()))?;
    let mut out_shape = parts[0].1.to_vec();
    out_shape[axis] = total_axis;
    let mut out = vec![0.0f32; total_elems];
    let dst_stride = total_axis * inner;
    for o in 0..outer {
        let mut cursor = 0usize;
        for (buf, sh) in parts {
            let chunk = sh[axis] * inner;
            let src_off = o * chunk;
            let dst_off = o * dst_stride + cursor;
            out[dst_off..dst_off + chunk].copy_from_slice(&buf[src_off..src_off + chunk]);
            cursor += chunk;
        }
    }
    Ok((out, out_shape))
}

/// Linearly blend trailing `blend_extent` slices of `a` into leading `blend_extent` slices of `b`
/// along `dim`, returning `cat([blended, b[blend_extent:]], dim)`.
pub fn blend_f32(
    a: &[f32],
    a_shape: &[usize],
    b: &[f32],
    b_shape: &[usize],
    blend_extent: usize,
    dim: isize,
) -> Result<(Vec<f32>, Vec<usize>)> {
    if a_shape.len() != b_shape.len() {
        return Err(MediaError::Geometry(format!(
            "blend_f32 rank mismatch: a={a_shape:?}, b={b_shape:?}"
        )));
    }
    let axis = resolve_axis(dim, a_shape.len())?;
    for ax in 0..a_shape.len() {
        if ax != axis && a_shape[ax] != b_shape[ax] {
            return Err(MediaError::Geometry(format!(
                "blend_f32 axis {ax} mismatch: a={a_shape:?}, b={b_shape:?}"
            )));
        }
    }
    let a_expected = checked_shape_numel(a_shape)?;
    if a.len() != a_expected {
        return Err(MediaError::Geometry(format!(
            "blend_f32 a len {} != shape {a_shape:?} product {a_expected}",
            a.len()
        )));
    }
    let b_expected = checked_shape_numel(b_shape)?;
    if b.len() != b_expected {
        return Err(MediaError::Geometry(format!(
            "blend_f32 b len {} != shape {b_shape:?} product {b_expected}",
            b.len()
        )));
    }
    let a_len = a_shape[axis];
    let b_len = b_shape[axis];
    let extent = blend_extent.min(a_len).min(b_len);
    if extent == 0 {
        return Ok((b.to_vec(), b_shape.to_vec()));
    }
    let outer: usize = a_shape[..axis].iter().copied().product();
    let inner: usize = a_shape[axis + 1..].iter().copied().product();
    let (wa, wb) = linear_blend_weights(extent);
    let mut out = b.to_vec();
    let a_stride = a_len * inner;
    let b_stride = b_len * inner;
    if outer >= 2 && out.len() >= 1_000_000 {
        out.par_chunks_mut(b_stride).enumerate().for_each(|(o, dst_o)| {
            for pos in 0..extent {
                let (w_a, w_b) = (wa[pos], wb[pos]);
                let a_off = o * a_stride + (a_len - extent + pos) * inner;
                let b_off = pos * inner;
                for k in 0..inner {
                    dst_o[b_off + k] = a[a_off + k] * w_a + dst_o[b_off + k] * w_b;
                }
            }
        });
    } else {
        for o in 0..outer {
            for pos in 0..extent {
                let (w_a, w_b) = (wa[pos], wb[pos]);
                let a_off = o * a_stride + (a_len - extent + pos) * inner;
                let b_off = o * b_stride + pos * inner;
                for k in 0..inner {
                    out[b_off + k] = a[a_off + k] * w_a + b[b_off + k] * w_b;
                }
            }
        }
    }
    Ok((out, b_shape.to_vec()))
}

/// Stitch a 2-D grid of `f32` tiles (`rows × cols`) along height (`dim = -2`) then width
/// (`dim = -1`) using linear ramp blending over `height_overlaps` and `width_overlaps`.
pub fn stitch_tiles_f32(
    tiles: &[Vec<(Vec<f32>, Vec<usize>)>],
    height_overlaps: &[usize],
    width_overlaps: &[usize],
) -> Result<(Vec<f32>, Vec<usize>)> {
    if tiles.is_empty() || tiles[0].is_empty() {
        return Err(MediaError::Geometry(
            "stitch_tiles_f32 requires a non-empty tile grid".into(),
        ));
    }
    let num_rows = tiles.len();
    let num_cols = tiles[0].len();
    if tiles.iter().any(|row| row.len() != num_cols) {
        return Err(MediaError::Geometry(
            "stitch_tiles_f32 requires a rectangular tile grid".into(),
        ));
    }
    if height_overlaps.len() + 1 != num_rows || width_overlaps.len() + 1 != num_cols {
        return Err(MediaError::Geometry(format!(
            "stitch_tiles_f32 overlap counts ({}, {}) != ({}, {})",
            height_overlaps.len(),
            width_overlaps.len(),
            num_rows - 1,
            num_cols - 1
        )));
    }
    let mut result_rows: Vec<(Vec<f32>, Vec<usize>)> = Vec::with_capacity(num_rows);
    for i in 0..num_rows {
        let mut result_row: Vec<(Vec<f32>, Vec<usize>)> = Vec::with_capacity(num_cols);
        for j in 0..num_cols {
            let mut tile = tiles[i][j].clone();
            if tile.1.len() < 2 {
                return Err(MediaError::Geometry(format!(
                    "stitch_tiles_f32 expects rank >= 2, got {:?}",
                    tile.1
                )));
            }
            if i > 0 {
                let (prev_buf, prev_sh) = &tiles[i - 1][j];
                tile = blend_f32(prev_buf, prev_sh, &tile.0, &tile.1, height_overlaps[i - 1], -2)?;
            }
            if j > 0 {
                let (prev_buf, prev_sh) = &tiles[i][j - 1];
                tile = blend_f32(prev_buf, prev_sh, &tile.0, &tile.1, width_overlaps[j - 1], -1)?;
            }
            if i + 1 < num_rows {
                let h = tile.1[tile.1.len() - 2];
                let trim = height_overlaps[i];
                if trim >= h {
                    return Err(MediaError::Geometry(format!(
                        "stitch_tiles_f32 height overlap {trim} >= tile height {h}"
                    )));
                }
                tile = slice_axis_f32(&tile.0, &tile.1, -2, 0, h - trim)?;
            }
            if j + 1 < num_cols {
                let w = tile.1[tile.1.len() - 1];
                let trim = width_overlaps[j];
                if trim >= w {
                    return Err(MediaError::Geometry(format!(
                        "stitch_tiles_f32 width overlap {trim} >= tile width {w}"
                    )));
                }
                tile = slice_axis_f32(&tile.0, &tile.1, -1, 0, w - trim)?;
            }
            result_row.push(tile);
        }
        let row_cat = if result_row.len() == 1 {
            result_row.into_iter().next().unwrap()
        } else {
            let refs: Vec<(&[f32], &[usize])> =
                result_row.iter().map(|(d, s)| (d.as_slice(), s.as_slice())).collect();
            concat_axis_f32(&refs, -1)?
        };
        result_rows.push(row_cat);
    }
    if result_rows.len() == 1 {
        Ok(result_rows.into_iter().next().unwrap())
    } else {
        let refs: Vec<(&[f32], &[usize])> =
            result_rows.iter().map(|(d, s)| (d.as_slice(), s.as_slice())).collect();
        concat_axis_f32(&refs, -2)
    }
}

/// Exact IEEE-754 binary16 (`fp16`) to `f32` widening.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x3ff);

    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            let f_exp = ((e + 127) as u32) << 23;
            sign | f_exp | (m << 13)
        }
    } else if exp == 0x1f {
        if mant == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7fc0_0000 | (mant << 13)
        }
    } else {
        let f_exp = (exp + (127 - 15)) << 23;
        sign | f_exp | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Exact IEEE-754 round-to-nearest-even `f32` to binary16 (`fp16`) bit conversion.
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        return if mant == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00 | ((mant >> 13) as u16)
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half_lsb = 1u32 << (shift - 1);
        let lsb = (full_mant >> shift) & 1;
        let rounded = (full_mant + (half_lsb - 1) + lsb) >> shift;
        return sign | (rounded as u16);
    }

    let h_exp = ((unbiased + 15) as u32) << 10;
    let lsb = (mant >> 13) & 1;
    let rounded = mant + 0x0fff + lsb;
    let h_mant = rounded >> 13;
    if h_mant >= 0x400 {
        let bumped = h_exp + (1 << 10);
        if bumped >= 0x7c00 {
            sign | 0x7c00
        } else {
            sign | (bumped as u16)
        }
    } else {
        sign | ((h_exp | h_mant) as u16)
    }
}

/// Round-trip a single `f32` through IEEE-754 binary16 (`fp16`).
#[inline]
pub fn round_trip_f16_f32(val: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(val))
}

/// Round-trip every element of an `f32` slice in place through IEEE-754 binary16 (`fp16`).
pub fn round_trip_f16_slice(values: &mut [f32]) {
    for v in values {
        *v = round_trip_f16_f32(*v);
    }
}

/// Cached 65,536-entry IEEE-754 binary16 -> binary32 lookup table for branchless Fp16 tile reads.
fn f16_to_f32_lut() -> &'static [f32] {
    static LUT: OnceLock<Vec<f32>> = OnceLock::new();
    LUT.get_or_init(|| (0..65_536u32).map(|b| f16_bits_to_f32(b as u16)).collect())
}

/// Zero-copy single-pass Rayon spatial tile stitch directly from batched raw 16-bit (`BF16` or
/// `FP16`) bytes (`[num_rows * num_cols, C, T, th, tw]` for 5D video or `[num_rows * num_cols, C, th, tw]`
/// for 4D image) into a contiguous `f32` `[1, C, T, pix_h, pix_w]` / `[1, C, pix_h, pix_w]` buffer.
///
/// Mathematically identical to [`stitch_tiles_f32`] while eliminating `to_f32()`, per-tile
/// `slice_axis_f32()`, and intermediate row/column `blend_f32()`/`concat_axis_f32()` allocations.
pub fn stitch_batched_tiles_16bit_to_ncthw_f32(
    raw_16bit: &[u8],
    is_fp16: bool,
    tile_batch_shape: &[usize],
    num_rows: usize,
    num_cols: usize,
    height_overlaps: &[usize],
    width_overlaps: &[usize],
) -> Result<(Vec<f32>, Vec<usize>)> {
    let ndim = tile_batch_shape.len();
    if ndim != 4 && ndim != 5 {
        return Err(MediaError::Geometry(format!(
            "stitch_batched_tiles_16bit_to_ncthw_f32 expects 4D or 5D shape, got {tile_batch_shape:?}"
        )));
    }
    if num_rows == 0 || num_cols == 0 {
        return Err(MediaError::Geometry(format!(
            "stitch_batched_tiles_16bit_to_ncthw_f32 requires positive grid dimensions, got {num_rows}x{num_cols}"
        )));
    }
    let num_tiles = num_rows
        .checked_mul(num_cols)
        .ok_or_else(|| MediaError::Geometry("batched tile grid count overflow".into()))?;
    if tile_batch_shape[0] != num_tiles {
        return Err(MediaError::Geometry(format!(
            "batched tile count {} != {num_rows}x{num_cols}",
            tile_batch_shape[0]
        )));
    }
    if height_overlaps.len() + 1 != num_rows || width_overlaps.len() + 1 != num_cols {
        return Err(MediaError::Geometry(format!(
            "stitch_batched_tiles_16bit overlap counts ({}, {}) != ({}, {})",
            height_overlaps.len(),
            width_overlaps.len(),
            num_rows - 1,
            num_cols - 1
        )));
    }
    let th = tile_batch_shape[ndim - 2];
    let tw = tile_batch_shape[ndim - 1];
    if th == 0 || tw == 0 {
        return Err(MediaError::Geometry(format!(
            "stitch_batched_tiles_16bit_to_ncthw_f32 requires positive tile spatial dims, got {th}x{tw}"
        )));
    }
    let planes: usize = tile_batch_shape[1..ndim - 2]
        .iter()
        .copied()
        .try_fold(1usize, |acc, d| acc.checked_mul(d))
        .ok_or_else(|| MediaError::Geometry("batched tile plane count overflow".into()))?;
    let tile_hw = th
        .checked_mul(tw)
        .ok_or_else(|| MediaError::Geometry("batched tile area overflow".into()))?;
    let tile_stride = planes
        .checked_mul(tile_hw)
        .ok_or_else(|| MediaError::Geometry("batched tile stride overflow".into()))?;
    let expected_bytes = num_tiles
        .checked_mul(tile_stride)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| MediaError::Geometry("16-bit tile buffer byte length overflow".into()))?;
    if raw_16bit.len() != expected_bytes {
        return Err(MediaError::Geometry(format!(
            "16-bit tile buffer len {} != expected {expected_bytes}",
            raw_16bit.len()
        )));
    }

    let mut row_eff = Vec::with_capacity(num_rows);
    let mut row_base = Vec::with_capacity(num_rows);
    let mut pix_h = 0usize;
    for r in 0..num_rows {
        let trim = if r + 1 < num_rows { height_overlaps[r] } else { 0 };
        if trim >= th {
            return Err(MediaError::Geometry(format!(
                "height overlap {trim} >= tile height {th}"
            )));
        }
        row_base.push(pix_h);
        let eff = th - trim;
        row_eff.push(eff);
        pix_h += eff;
    }

    let mut col_eff = Vec::with_capacity(num_cols);
    let mut col_base = Vec::with_capacity(num_cols);
    let mut pix_w = 0usize;
    for c in 0..num_cols {
        let trim = if c + 1 < num_cols { width_overlaps[c] } else { 0 };
        if trim >= tw {
            return Err(MediaError::Geometry(format!(
                "width overlap {trim} >= tile width {tw}"
            )));
        }
        col_base.push(pix_w);
        let eff = tw - trim;
        col_eff.push(eff);
        pix_w += eff;
    }

    let y_weights: Vec<(Vec<f32>, Vec<f32>)> = height_overlaps
        .iter()
        .map(|&ov| linear_blend_weights(ov))
        .collect();
    let x_weights: Vec<(Vec<f32>, Vec<f32>)> = width_overlaps
        .iter()
        .map(|&ov| linear_blend_weights(ov))
        .collect();

    let f16_lut = is_fp16.then(f16_to_f32_lut);
    let read_val = |elem_idx: usize| -> f32 {
        let b = elem_idx * 2;
        let bits = u16::from_le_bytes([raw_16bit[b], raw_16bit[b + 1]]);
        match f16_lut {
            Some(lut) => lut[bits as usize],
            None => f32::from_bits(u32::from(bits) << 16),
        }
    };

    let out_plane = pix_h * pix_w;
    let mut out = vec![0.0f32; planes * out_plane];
    out.par_chunks_mut(out_plane).enumerate().for_each(|(p, dst_plane)| {
        let p_off = p * tile_hw;
        for r in 0..num_rows {
            let ov_y = if r > 0 { height_overlaps[r - 1] } else { 0 };
            let y0_out = row_base[r];
            for ly in 0..row_eff[r] {
                let dst_row = &mut dst_plane[(y0_out + ly) * pix_w..(y0_out + ly + 1) * pix_w];
                let blend_y = r > 0 && ly < ov_y;
                let (wy_a, wy_b) = if blend_y {
                    (y_weights[r - 1].0[ly], y_weights[r - 1].1[ly])
                } else {
                    (0.0, 1.0)
                };
                let prev_ly = if blend_y { th - ov_y + ly } else { 0 };
                for c in 0..num_cols {
                    let ov_x = if c > 0 { width_overlaps[c - 1] } else { 0 };
                    let x0_out = col_base[c];
                    let tile_cur_row = (r * num_cols + c) * tile_stride + p_off + ly * tw;
                    let tile_up_row = if blend_y {
                        ((r - 1) * num_cols + c) * tile_stride + p_off + prev_ly * tw
                    } else {
                        0
                    };
                    let tile_left_row = if c > 0 {
                        (r * num_cols + (c - 1)) * tile_stride + p_off + ly * tw + (tw - ov_x)
                    } else {
                        0
                    };
                    let dst_seg = &mut dst_row[x0_out..x0_out + col_eff[c]];
                    if !blend_y && c == 0 {
                        for lx in 0..col_eff[c] {
                            dst_seg[lx] = read_val(tile_cur_row + lx);
                        }
                    } else if !blend_y {
                        let (wx_a, wx_b) = (&x_weights[c - 1].0, &x_weights[c - 1].1);
                        let ov_len = ov_x.min(col_eff[c]);
                        for lx in 0..ov_len {
                            let cur = read_val(tile_cur_row + lx);
                            let left = read_val(tile_left_row + lx);
                            dst_seg[lx] = left * wx_a[lx] + cur * wx_b[lx];
                        }
                        for lx in ov_len..col_eff[c] {
                            dst_seg[lx] = read_val(tile_cur_row + lx);
                        }
                    } else if c == 0 {
                        for lx in 0..col_eff[c] {
                            let cur = read_val(tile_cur_row + lx);
                            let up = read_val(tile_up_row + lx);
                            dst_seg[lx] = up * wy_a + cur * wy_b;
                        }
                    } else {
                        let (wx_a, wx_b) = (&x_weights[c - 1].0, &x_weights[c - 1].1);
                        let ov_len = ov_x.min(col_eff[c]);
                        for lx in 0..ov_len {
                            let cur = read_val(tile_cur_row + lx);
                            let up = read_val(tile_up_row + lx);
                            let v = up * wy_a + cur * wy_b;
                            let left = read_val(tile_left_row + lx);
                            dst_seg[lx] = left * wx_a[lx] + v * wx_b[lx];
                        }
                        for lx in ov_len..col_eff[c] {
                            let cur = read_val(tile_cur_row + lx);
                            let up = read_val(tile_up_row + lx);
                            dst_seg[lx] = up * wy_a + cur * wy_b;
                        }
                    }
                }
            }
        }
    });

    let mut out_shape = tile_batch_shape.to_vec();
    out_shape[0] = 1;
    out_shape[ndim - 2] = pix_h;
    out_shape[ndim - 1] = pix_w;
    Ok((out, out_shape))
}

// ============================================================================
// 5. Latent Statistics, NCTHW Pixel Normalization & Posterior Sampling
// ============================================================================

/// Per-channel latent mean/std statistics for `(z - mean) / std` and `z * std + mean`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatentStats {
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

impl LatentStats {
    /// Identity latent normalization (`mean = 0`, `std = 1`) for `channels` channels.
    pub fn identity(channels: usize) -> Self {
        Self {
            mean: vec![0.0; channels],
            std: vec![1.0; channels],
        }
    }

    /// Construct validated per-channel latent normalization statistics.
    pub fn new(mean: Vec<f32>, std: Vec<f32>) -> Result<Self> {
        if mean.is_empty() || mean.len() != std.len() {
            return Err(MediaError::Config(format!(
                "LatentStats mean len ({}) must be positive and equal to std len ({})",
                mean.len(),
                std.len()
            )));
        }
        if mean.iter().any(|&m| !m.is_finite()) {
            return Err(MediaError::Config(
                "LatentStats mean entries must all be finite".into(),
            ));
        }
        if std.iter().any(|&s| !s.is_finite() || s <= 0.0) {
            return Err(MediaError::Config(
                "LatentStats std entries must all be finite and strictly positive".into(),
            ));
        }
        Ok(Self { mean, std })
    }

    #[inline]
    pub fn channels(&self) -> usize {
        self.mean.len()
    }

    /// Normalize a contiguous `[batch, channels, ...]` `f32` latent buffer in place:
    /// `z = (z - mean[ch]) * (1.0 / std[ch])`.
    pub fn normalize_slice_in_place(&self, data: &mut [f32], batch: usize) -> Result<()> {
        let c = self.channels();
        if self.std.len() != c {
            return Err(MediaError::Config(format!(
                "LatentStats mean len ({c}) != std len ({})",
                self.std.len()
            )));
        }
        let bc = batch
            .checked_mul(c)
            .ok_or_else(|| MediaError::Geometry("LatentStats batch*channels overflow".into()))?;
        if bc == 0 || !data.len().is_multiple_of(bc) {
            return Err(MediaError::Geometry(format!(
                "LatentStats normalize len {} not divisible by batch({batch}) * channels({c})",
                data.len()
            )));
        }
        let inner = data.len() / bc;
        for b in 0..batch {
            for ch in 0..c {
                let (m, inv_s) = (self.mean[ch], 1.0 / self.std[ch]);
                let base = (b * c + ch) * inner;
                for v in &mut data[base..base + inner] {
                    *v = (*v - m) * inv_s;
                }
            }
        }
        Ok(())
    }

    /// Denormalize a contiguous `[batch, channels, ...]` `f32` latent buffer in place:
    /// `z = z * std[ch] + mean[ch]`.
    pub fn denormalize_slice_in_place(&self, data: &mut [f32], batch: usize) -> Result<()> {
        let c = self.channels();
        if self.std.len() != c {
            return Err(MediaError::Config(format!(
                "LatentStats mean len ({c}) != std len ({})",
                self.std.len()
            )));
        }
        let bc = batch
            .checked_mul(c)
            .ok_or_else(|| MediaError::Geometry("LatentStats batch*channels overflow".into()))?;
        if bc == 0 || !data.len().is_multiple_of(bc) {
            return Err(MediaError::Geometry(format!(
                "LatentStats denormalize len {} not divisible by batch({batch}) * channels({c})",
                data.len()
            )));
        }
        let inner = data.len() / bc;
        for b in 0..batch {
            for ch in 0..c {
                let (m, s) = (self.mean[ch], self.std[ch]);
                let base = (b * c + ch) * inner;
                for v in &mut data[base..base + inner] {
                    *v = (*v) * s + m;
                }
            }
        }
        Ok(())
    }
}

const IMAGENET_PIXEL_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_PIXEL_STD: [f32; 3] = [0.229, 0.224, 0.225];

fn validate_pixel_stats(fn_name: &str, pixel_mean: [f32; 3], pixel_std: [f32; 3]) -> Result<()> {
    for (c, (&m, &s)) in pixel_mean.iter().zip(pixel_std.iter()).enumerate() {
        if !m.is_finite() || !s.is_finite() || s <= 0.0 {
            return Err(MediaError::Config(format!(
                "{fn_name} invalid pixel mean/std at channel {c}: mean={m}, std={s}"
            )));
        }
    }
    Ok(())
}

/// Normalize packed `[T, H, W, 3]` `RGB8` frames into contiguous `[1, 3, T, H, W]` `f32`
/// using `(px / 255.0 - pixel_mean[c]) * (1.0 / pixel_std[c])`.
pub fn normalize_rgb8_frames_to_ncthw(
    rgb8: &[u8],
    frames: usize,
    height: usize,
    width: usize,
    pixel_mean: [f32; 3],
    pixel_std: [f32; 3],
) -> Result<Vec<f32>> {
    validate_pixel_stats("normalize_rgb8_frames_to_ncthw", pixel_mean, pixel_std)?;
    let expected = frames
        .checked_mul(height)
        .and_then(|n| n.checked_mul(width))
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| MediaError::Geometry("RGB8 frame buffer size overflow".into()))?;
    if rgb8.len() != expected {
        return Err(MediaError::Geometry(format!(
            "RGB8 buffer len {} != expected {} ({frames}x{height}x{width}x3)",
            rgb8.len(),
            expected
        )));
    }
    let thw = frames * height * width;
    let hw = height * width;
    let mut out = vec![0.0f32; 3 * thw];
    if expected == 0 {
        return Ok(out);
    }
    let (r_plane, gb_planes) = out.split_at_mut(thw);
    let (g_plane, b_plane) = gb_planes.split_at_mut(thw);
    let inv_std = [
        1.0 / pixel_std[0],
        1.0 / pixel_std[1],
        1.0 / pixel_std[2],
    ];
    r_plane
        .par_chunks_mut(hw)
        .zip(g_plane.par_chunks_mut(hw))
        .zip(b_plane.par_chunks_mut(hw))
        .enumerate()
        .for_each(|(t, ((rf, gf), bf))| {
            let src_frame = &rgb8[t * hw * 3..(t + 1) * hw * 3];
            for p in 0..hw {
                let s = p * 3;
                rf[p] = (f32::from(src_frame[s]) / 255.0 - pixel_mean[0]) * inv_std[0];
                gf[p] = (f32::from(src_frame[s + 1]) / 255.0 - pixel_mean[1]) * inv_std[1];
                bf[p] = (f32::from(src_frame[s + 2]) / 255.0 - pixel_mean[2]) * inv_std[2];
            }
        });
    Ok(out)
}

/// Denormalize contiguous `[1, 3, T, H, W]` `f32` pixels into packed `[T, H, W, 3]` `RGB8`
/// using `clamp(v * pixel_std[c] + pixel_mean[c], 0, 1) * 255 -> round`.
pub fn denormalize_ncthw_to_rgb8_frames(
    ncthw: &[f32],
    frames: usize,
    height: usize,
    width: usize,
    pixel_mean: [f32; 3],
    pixel_std: [f32; 3],
) -> Result<Vec<u8>> {
    validate_pixel_stats("denormalize_ncthw_to_rgb8_frames", pixel_mean, pixel_std)?;
    let thw = frames
        .checked_mul(height)
        .and_then(|n| n.checked_mul(width))
        .ok_or_else(|| MediaError::Geometry("pixel frame dimensions overflow".into()))?;
    let expected = thw
        .checked_mul(3)
        .ok_or_else(|| MediaError::Geometry("pixel buffer size overflow".into()))?;
    if ncthw.len() != expected {
        return Err(MediaError::Geometry(format!(
            "NCTHW pixel buffer len {} != expected {} (3x{frames}x{height}x{width})",
            ncthw.len(),
            expected
        )));
    }
    let mut out = vec![0u8; expected];
    if expected == 0 {
        return Ok(out);
    }
    let hw = height * width;
    let (r_p, g_p, b_p) = (
        &ncthw[0..thw],
        &ncthw[thw..2 * thw],
        &ncthw[2 * thw..3 * thw],
    );
    out.par_chunks_mut(hw * 3).enumerate().for_each(|(t, frame_out)| {
        let t_off = t * hw;
        for p in 0..hw {
            let (idx, dst) = (t_off + p, p * 3);
            let r = (r_p[idx] * pixel_std[0] + pixel_mean[0]).clamp(0.0, 1.0);
            let g = (g_p[idx] * pixel_std[1] + pixel_mean[1]).clamp(0.0, 1.0);
            let b = (b_p[idx] * pixel_std[2] + pixel_mean[2]).clamp(0.0, 1.0);
            frame_out[dst] = (r * 255.0).round().clamp(0.0, 255.0) as u8;
            frame_out[dst + 1] = (g * 255.0).round().clamp(0.0, 255.0) as u8;
            frame_out[dst + 2] = (b * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    });
    Ok(out)
}

fn map_bf16_ncthw_bytes(
    raw_bf16: &[u8],
    frames: usize,
    height: usize,
    width: usize,
    map_ch: impl Fn(usize, u16) -> u8 + Sync,
) -> Vec<u8> {
    let thw = frames * height * width;
    let hw = height * width;
    let plane_bytes = thw * 2;
    let (r_p, g_p, b_p) = (
        &raw_bf16[0..plane_bytes],
        &raw_bf16[plane_bytes..2 * plane_bytes],
        &raw_bf16[2 * plane_bytes..],
    );
    let mut out = vec![0u8; thw * 3];
    out.par_chunks_mut(hw * 3).enumerate().for_each(|(t, frame_out)| {
        let t_off = t * hw * 2;
        let (rf, gf, bf) = (
            &r_p[t_off..t_off + hw * 2],
            &g_p[t_off..t_off + hw * 2],
            &b_p[t_off..t_off + hw * 2],
        );
        for p in 0..hw {
            let (boff, dst) = (p * 2, p * 3);
            frame_out[dst] = map_ch(0, u16::from_le_bytes([rf[boff], rf[boff + 1]]));
            frame_out[dst + 1] = map_ch(1, u16::from_le_bytes([gf[boff], gf[boff + 1]]));
            frame_out[dst + 2] = map_ch(2, u16::from_le_bytes([bf[boff], bf[boff + 1]]));
        }
    });
    out
}

#[inline]
fn bf16_bits_to_rgb8(bits: u16, mean: f32, std: f32) -> u8 {
    let v = f32::from_bits(u32::from(bits) << 16);
    ((v * std + mean).clamp(0.0, 1.0) * 255.0)
        .round()
        .clamp(0.0, 255.0) as u8
}

/// Fast Rayon LUT conversion of contiguous little-endian BF16 `[1, 3, T, H, W]` bytes to packed
/// `[T, H, W, 3]` `RGB8` using `clamp(v * pixel_std[c] + pixel_mean[c], 0, 1) * 255 -> round`.
///
/// Reuses the cached 3×65,536 LUT in [`crate::image_ops::bf16_ncthw_bytes_imagenet_to_rgb8`] for
/// ImageNet mean/std and a cached 65,536 LUT for `[-1, 1]` (`mean = 0.5, std = 0.5`).
pub fn denormalize_bf16_ncthw_bytes_to_rgb8_frames(
    raw_bf16: &[u8],
    frames: usize,
    height: usize,
    width: usize,
    pixel_mean: [f32; 3],
    pixel_std: [f32; 3],
) -> Result<Vec<u8>> {
    validate_pixel_stats(
        "denormalize_bf16_ncthw_bytes_to_rgb8_frames",
        pixel_mean,
        pixel_std,
    )?;
    let thw = frames
        .checked_mul(height)
        .and_then(|n| n.checked_mul(width))
        .ok_or_else(|| MediaError::Geometry("pixel frame dimensions overflow".into()))?;
    let expected_elems = thw
        .checked_mul(3)
        .ok_or_else(|| MediaError::Geometry("pixel buffer size overflow".into()))?;
    let expected_bytes = expected_elems
        .checked_mul(2)
        .ok_or_else(|| MediaError::Geometry("BF16 pixel buffer byte size overflow".into()))?;
    if raw_bf16.len() != expected_bytes {
        return Err(MediaError::Geometry(format!(
            "BF16 NCTHW pixel buffer len {} != expected {expected_bytes}",
            raw_bf16.len()
        )));
    }
    if expected_elems == 0 {
        return Ok(Vec::new());
    }
    if pixel_mean == IMAGENET_PIXEL_MEAN && pixel_std == IMAGENET_PIXEL_STD {
        return crate::image_ops::bf16_ncthw_bytes_imagenet_to_rgb8(
            raw_bf16, frames, height, width,
        );
    }
    if pixel_mean == [0.5, 0.5, 0.5] && pixel_std == [0.5, 0.5, 0.5] {
        static NEG1_1_LUT: OnceLock<Vec<u8>> = OnceLock::new();
        let lut = NEG1_1_LUT.get_or_init(|| {
            (0..=u16::MAX).map(|b| bf16_bits_to_rgb8(b, 0.5, 0.5)).collect()
        });
        return Ok(map_bf16_ncthw_bytes(
            raw_bf16,
            frames,
            height,
            width,
            |_, bits| lut[bits as usize],
        ));
    }
    if thw >= 4096 {
        let luts: [Vec<u8>; 3] = std::array::from_fn(|c| {
            (0..=u16::MAX)
                .map(|b| bf16_bits_to_rgb8(b, pixel_mean[c], pixel_std[c]))
                .collect()
        });
        return Ok(map_bf16_ncthw_bytes(
            raw_bf16,
            frames,
            height,
            width,
            |c, bits| luts[c][bits as usize],
        ));
    }
    Ok(map_bf16_ncthw_bytes(
        raw_bf16,
        frames,
        height,
        width,
        |c, bits| bf16_bits_to_rgb8(bits, pixel_mean[c], pixel_std[c]),
    ))
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic SplitMix64 + Box-Muller `N(0, 1)` generator bit-identical to
/// `strassen_components::fixture::DeterministicNormalRng`.
struct PosteriorNormalRng {
    state: u64,
    spare: Option<f64>,
}

impl PosteriorNormalRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    #[inline]
    fn next_open_unit(&mut self) -> f64 {
        let z = splitmix64(self.state);
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let bits = z >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_f32(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s as f32;
        }
        let u1 = self.next_open_unit();
        let u2 = self.next_open_unit();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        self.spare = Some(r * theta.sin());
        (r * theta.cos()) as f32
    }
}

/// Deterministically sample a diagonal Gaussian posterior `[batch, latent_channels, inner_elems]`
/// from `[batch, 2 * latent_channels, inner_elems]` `(mu | logvar)` moments with `logvar` clamped
/// to `[-30.0, 20.0]`: `z = mu + exp(0.5 * clamp(logvar, -30, 20)) * eps`.
pub fn sample_posterior_f32(
    moments: &[f32],
    batch: usize,
    latent_channels: usize,
    inner_elems: usize,
    seed: u64,
) -> Result<Vec<f32>> {
    let two_channels = latent_channels
        .checked_mul(2)
        .ok_or_else(|| MediaError::Geometry("posterior moments channel count overflow".into()))?;
    let expected = batch
        .checked_mul(two_channels)
        .and_then(|n| n.checked_mul(inner_elems))
        .ok_or_else(|| MediaError::Geometry("posterior moments size overflow".into()))?;
    if moments.len() != expected {
        return Err(MediaError::Geometry(format!(
            "posterior moments len {} != expected {} ({batch}x{two_channels}x{inner_elems})",
            moments.len(),
            expected
        )));
    }
    let plane = latent_channels
        .checked_mul(inner_elems)
        .ok_or_else(|| MediaError::Geometry("posterior plane size overflow".into()))?;
    let mut out = vec![0.0f32; batch * plane];
    let mut rng = PosteriorNormalRng::new(seed);
    for b in 0..batch {
        let mu_base = b * 2 * plane;
        let lv_base = mu_base + plane;
        let dst_base = b * plane;
        for i in 0..plane {
            let mu = moments[mu_base + i];
            let lv = moments[lv_base + i].clamp(-30.0, 20.0);
            out[dst_base + i] = mu + (0.5 * lv).exp() * rng.next_f32();
        }
    }
    Ok(out)
}

// ============================================================================
// 6. Distributed Causal Temporal-Window Slicing & Seam Assembly
// ============================================================================

/// Contiguous interleaved `RGB8` video frame chunk (`[num_frames, height, width, 3]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rgb8FrameChunk {
    pub num_frames: usize,
    pub height: usize,
    pub width: usize,
    pub data: Vec<u8>,
}

/// Contiguous slice of temporal decode windows `[window_start, window_end)` owned by `rank`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TemporalWindowSlice {
    pub rank: usize,
    pub window_start: usize,
    pub window_end: usize,
}

impl TemporalWindowSlice {
    /// Single-rank slice covering every window `0..num_windows`.
    #[inline]
    pub const fn all(num_windows: usize) -> Self {
        Self {
            rank: 0,
            window_start: 0,
            window_end: num_windows,
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.window_end.saturating_sub(self.window_start)
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.window_start >= self.window_end
    }
}

/// Deterministic contiguous partition of `0..num_windows` across `world_size` ranks.
///
/// Interior temporal overlap cross-fades run locally in parallel on each rank so only
/// `min(num_windows, world_size) - 1` seams cross inter-rank collectives. When
/// `num_windows > world_size` with a remainder, rank 0 receives `base` windows and ranks
/// `1..=rem` receive `base + 1` so rank 0 finishes first and streams immediately to MP4.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemporalWindowPartition {
    pub num_windows: usize,
    pub world_size: usize,
    pub slices: Vec<TemporalWindowSlice>,
}

impl TemporalWindowPartition {
    pub fn build(num_windows: usize, world_size: usize) -> Self {
        let w = world_size.max(1);
        let (base, rem) = (num_windows / w, num_windows % w);
        let mut slices = Vec::with_capacity(w);
        let mut cursor = 0usize;
        for rank in 0..w {
            let count = if base == 0 {
                usize::from(rank < rem)
            } else if rem > 0 && rank >= 1 && rank <= rem {
                base + 1
            } else {
                base
            };
            slices.push(TemporalWindowSlice {
                rank,
                window_start: cursor,
                window_end: cursor + count,
            });
            cursor += count;
        }
        debug_assert_eq!(cursor, num_windows);
        Self {
            num_windows,
            world_size: w,
            slices,
        }
    }

    #[inline]
    pub fn active_ranks(&self) -> usize {
        self.num_windows.min(self.world_size)
    }

    #[inline]
    pub fn slice_for_rank(&self, rank: usize) -> TemporalWindowSlice {
        self.slices.get(rank).copied().unwrap_or(TemporalWindowSlice {
            rank,
            window_start: self.num_windows,
            window_end: self.num_windows,
        })
    }
}

/// Exact deterministic frame and byte layout produced by one rank's [`TemporalWindowSlice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TemporalSliceFrameLayout {
    pub trimmed0_len: usize,
    pub has_overlap_sub: bool,
    pub trimmed1_len: usize,
    pub head_f32_frames: usize,
    pub head_emit_frames: usize,
    pub rgb8_frames: usize,
    pub tail_f32_frames: usize,
    pub head_f32_bytes: usize,
    pub rgb8_bytes: usize,
    pub tail_f32_bytes: usize,
}

#[inline]
fn temporal_plan_window_frame_geometry(plan: &CausalTemporalDecodePlan) -> (usize, usize, bool) {
    let win_lat = plan.windows.first().map_or(0, |w| w.latent_len());
    let clip_t = win_lat.saturating_mul(plan.temporal_ratio);
    let trimmed0_len = plan
        .chunk_num_frames
        .min(clip_t)
        .saturating_sub(plan.frame_pre_padding);
    let trimmed1_len = if plan.token_drop > 0 {
        let f_start = plan.chunk_num_frames;
        let f_end = f_start.saturating_add(plan.chunk_num_frames).min(clip_t);
        f_end
            .saturating_sub(f_start)
            .saturating_sub(plan.frame_pre_padding)
    } else {
        0
    };
    (trimmed0_len, trimmed1_len, plan.token_drop > 0 && trimmed1_len > 0)
}

impl TemporalSliceFrameLayout {
    pub fn compute(
        plan: &CausalTemporalDecodePlan,
        pix_h: usize,
        pix_w: usize,
        out_channels: usize,
        slice: &TemporalWindowSlice,
    ) -> Result<Self> {
        let (trimmed0_len, trimmed1_len, has_overlap_sub) =
            temporal_plan_window_frame_geometry(plan);
        let f32_frame_bytes = out_channels
            .checked_mul(pix_h)
            .and_then(|v| v.checked_mul(pix_w))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| MediaError::Geometry("f32 frame byte size overflow".into()))?;
        let rgb8_frame_bytes = pix_h
            .checked_mul(pix_w)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| MediaError::Geometry("rgb8 frame byte size overflow".into()))?;

        let (mut head_f32_frames, mut head_emit_frames, mut rgb8_frames, mut tail_f32_frames) =
            (0, 0, 0, 0);
        if !slice.is_empty() && trimmed0_len > 0 {
            for w in slice.window_start..slice.window_end {
                let rem = plan
                    .output_frames
                    .saturating_sub(w.saturating_mul(trimmed0_len));
                let keep0 = trimmed0_len.min(rem);
                if slice.rank > 0
                    && w == slice.window_start
                    && has_overlap_sub
                    && plan.frame_overlap > 0
                {
                    if rem > 0 {
                        head_f32_frames = plan.frame_overlap.min(trimmed0_len);
                        head_emit_frames = head_f32_frames.min(keep0);
                        rgb8_frames += keep0.saturating_sub(head_f32_frames);
                    }
                } else {
                    rgb8_frames += keep0;
                }
            }
            if has_overlap_sub {
                if slice.window_end == plan.windows.len() {
                    let tail_rem = plan
                        .output_frames
                        .saturating_sub(plan.windows.len().saturating_mul(trimmed0_len));
                    rgb8_frames += trimmed1_len.min(tail_rem);
                } else if plan.frame_overlap > 0
                    && plan.output_frames > slice.window_end.saturating_mul(trimmed0_len)
                {
                    tail_f32_frames = trimmed1_len;
                }
            }
        }
        let head_f32_bytes = head_f32_frames
            .checked_mul(f32_frame_bytes)
            .ok_or_else(|| MediaError::Geometry("head_f32 byte size overflow".into()))?;
        let rgb8_bytes = rgb8_frames
            .checked_mul(rgb8_frame_bytes)
            .ok_or_else(|| MediaError::Geometry("rgb8 byte size overflow".into()))?;
        let tail_f32_bytes = tail_f32_frames
            .checked_mul(f32_frame_bytes)
            .ok_or_else(|| MediaError::Geometry("tail_f32 byte size overflow".into()))?;

        Ok(Self {
            trimmed0_len,
            has_overlap_sub,
            trimmed1_len,
            head_f32_frames,
            head_emit_frames,
            rgb8_frames,
            tail_f32_frames,
            head_f32_bytes,
            rgb8_bytes,
            tail_f32_bytes,
        })
    }
}

/// Pad a `[B, C, T, H, W]` `f32` latent buffer along axis `2` up to `target_len` by repeating its
/// last temporal slice, returning `Ok(None)` when `target_len <= shape[2]`.
pub fn pad_temporal_latents_f32(
    z: &[f32],
    shape: &[usize; 5],
    target_len: usize,
) -> Result<Option<(Vec<f32>, Vec<usize>)>> {
    let num_latents = shape[2];
    let needed_pad = target_len.saturating_sub(num_latents);
    if needed_pad == 0 {
        return Ok(None);
    }
    if num_latents == 0 {
        return Err(MediaError::Geometry(
            "pad_temporal_latents_f32 requires at least 1 latent frame".into(),
        ));
    }
    let (last, last_sh) = slice_axis_f32(z, shape, 2, num_latents - 1, 1)?;
    let mut parts: Vec<(&[f32], &[usize])> = Vec::with_capacity(1 + needed_pad);
    parts.push((z, shape));
    for _ in 0..needed_pad {
        parts.push((&last, &last_sh));
    }
    Ok(Some(concat_axis_f32(&parts, 2)?))
}

/// Trim a `[1, 3, T, H, W]` `f32` clip to at most `rem` frames and denormalize into an
/// [`Rgb8FrameChunk`] using `(pixel_mean, pixel_std)`.
pub fn emit_ncthw_f32_to_rgb8_chunk(
    piece: (Vec<f32>, Vec<usize>),
    rem: usize,
    pixel_mean: [f32; 3],
    pixel_std: [f32; 3],
) -> Result<Option<Rgb8FrameChunk>> {
    if rem == 0 {
        return Ok(None);
    }
    let pt = piece.1[2];
    let take = pt.min(rem);
    let ready = if take == pt {
        piece
    } else {
        slice_axis_f32(&piece.0, &piece.1, 2, 0, take)?
    };
    let (t, h, w) = (ready.1[2], ready.1[3], ready.1[4]);
    let data = denormalize_ncthw_to_rgb8_frames(&ready.0, t, h, w, pixel_mean, pixel_std)?;
    Ok(Some(Rgb8FrameChunk {
        num_frames: t,
        height: h,
        width: w,
        data,
    }))
}

/// Linearly cross-fade an inter-rank overlap tail (`prev_overlap`) with the next rank's
/// `head_f32` seam and denormalize up to `plan.output_frames - emitted_frames` frames to `RGB8`.
pub fn blend_temporal_seam_head_to_rgb8(
    plan: &CausalTemporalDecodePlan,
    prev_overlap: (Vec<f32>, Vec<usize>),
    head_f32: &[f32],
    head_sh: &[usize],
    emitted_frames: usize,
    pixel_mean: [f32; 3],
    pixel_std: [f32; 3],
) -> Result<Option<Rgb8FrameChunk>> {
    let blended = blend_f32(
        &prev_overlap.0,
        &prev_overlap.1,
        head_f32,
        head_sh,
        plan.frame_overlap,
        -3,
    )?;
    let rem = plan.output_frames.saturating_sub(emitted_frames);
    emit_ncthw_f32_to_rgb8_chunk(blended, rem, pixel_mean, pixel_std)
}

/// Final seam outputs produced when a [`TemporalWindowSliceAssembler`] finishes its slice.
#[derive(Debug, Clone, PartialEq)]
pub struct TemporalSliceFinish {
    pub head_f32: Option<(Vec<f32>, Vec<usize>)>,
    pub tail_chunks: Vec<Rgb8FrameChunk>,
    pub tail_f32: Option<(Vec<f32>, Vec<usize>)>,
}

/// Stateful per-rank streaming assembler for causal temporal video decode windows.
///
/// Blends interior temporal overlaps locally in exact `f32`, emits completed `RGB8` chunks
/// immediately, and preserves unblended `(head_f32, tail_f32)` inter-rank seams so distributed
/// reassembly is bit-identical to single-rank decoding.
pub struct TemporalWindowSliceAssembler {
    plan: CausalTemporalDecodePlan,
    slice: TemporalWindowSlice,
    pixel_mean: [f32; 3],
    pixel_std: [f32; 3],
    next_window_idx: usize,
    trimmed0_len: usize,
    has_overlap_sub: bool,
    prev_overlap: Option<(Vec<f32>, Vec<usize>)>,
    head_f32: Option<(Vec<f32>, Vec<usize>)>,
}

impl TemporalWindowSliceAssembler {
    pub fn new(
        plan: CausalTemporalDecodePlan,
        slice: TemporalWindowSlice,
        pixel_mean: [f32; 3],
        pixel_std: [f32; 3],
    ) -> Self {
        let (trimmed0_len, _, has_overlap_sub) = temporal_plan_window_frame_geometry(&plan);
        Self {
            plan,
            slice,
            pixel_mean,
            pixel_std,
            next_window_idx: slice.window_start,
            trimmed0_len,
            has_overlap_sub,
            prev_overlap: None,
            head_f32: None,
        }
    }

    pub fn push_clip(&mut self, clip: Vec<f32>, clip_sh: Vec<usize>) -> Result<Vec<Rgb8FrameChunk>> {
        if self.next_window_idx >= self.slice.window_end {
            return Err(MediaError::Geometry(format!(
                "TemporalWindowSliceAssembler rank {} received extra clip past window_end {}",
                self.slice.rank, self.slice.window_end
            )));
        }
        let w = self.next_window_idx;
        self.next_window_idx += 1;
        let num_sub = usize::from(self.plan.token_drop > 0) + 1;
        let clip_t = clip_sh[2];
        let mut chunks = Vec::new();
        for j in 0..num_sub {
            let f_start = j * self.plan.chunk_num_frames;
            let raw_len = (f_start + self.plan.chunk_num_frames)
                .min(clip_t)
                .saturating_sub(f_start);
            if raw_len <= self.plan.frame_pre_padding {
                continue;
            }
            let trimmed = slice_axis_f32(
                &clip,
                &clip_sh,
                2,
                f_start + self.plan.frame_pre_padding,
                raw_len - self.plan.frame_pre_padding,
            )?;
            if j == 0 {
                let rem = self
                    .plan
                    .output_frames
                    .saturating_sub(w.saturating_mul(self.trimmed0_len));
                let is_follower_first = self.slice.rank > 0 && w == self.slice.window_start;
                if is_follower_first && self.has_overlap_sub && self.plan.frame_overlap > 0 {
                    if rem > 0 {
                        // Preserve full untruncated `frame_overlap` frames in `f32` so rank 0's
                        // `blend_f32` uses identical `linear_blend_weights(extent)` to `W = 1`.
                        let head_len = self.plan.frame_overlap.min(trimmed.1[2]);
                        let head = if head_len == trimmed.1[2] {
                            trimmed.clone()
                        } else {
                            slice_axis_f32(&trimmed.0, &trimmed.1, 2, 0, head_len)?
                        };
                        self.head_f32 = Some(head);
                        let mid_len = trimmed.1[2].min(rem).saturating_sub(head_len);
                        if mid_len > 0 {
                            let mid =
                                slice_axis_f32(&trimmed.0, &trimmed.1, 2, head_len, mid_len)?;
                            if let Some(ch) = emit_ncthw_f32_to_rgb8_chunk(
                                mid,
                                mid_len,
                                self.pixel_mean,
                                self.pixel_std,
                            )? {
                                chunks.push(ch);
                            }
                        }
                    }
                } else {
                    let piece = match self.prev_overlap.take() {
                        Some((ov_buf, ov_sh)) => blend_f32(
                            &ov_buf,
                            &ov_sh,
                            &trimmed.0,
                            &trimmed.1,
                            self.plan.frame_overlap,
                            -3,
                        )?,
                        None => trimmed,
                    };
                    if let Some(ch) = emit_ncthw_f32_to_rgb8_chunk(
                        piece,
                        rem,
                        self.pixel_mean,
                        self.pixel_std,
                    )? {
                        chunks.push(ch);
                    }
                }
            } else {
                self.prev_overlap = Some(trimmed);
            }
        }
        Ok(chunks)
    }

    pub fn finish(mut self) -> Result<TemporalSliceFinish> {
        if self.next_window_idx != self.slice.window_end {
            return Err(MediaError::Geometry(format!(
                "TemporalWindowSliceAssembler rank {} finished at window {} != expected {}",
                self.slice.rank, self.next_window_idx, self.slice.window_end
            )));
        }
        let mut tail_chunks = Vec::new();
        let mut tail_f32 = None;
        if let Some(ov) = self.prev_overlap.take() {
            if self.slice.window_end == self.plan.windows.len() {
                let rem = self
                    .plan
                    .output_frames
                    .saturating_sub(self.plan.windows.len().saturating_mul(self.trimmed0_len));
                if let Some(ch) =
                    emit_ncthw_f32_to_rgb8_chunk(ov, rem, self.pixel_mean, self.pixel_std)?
                {
                    tail_chunks.push(ch);
                }
            } else if self.has_overlap_sub
                && self.plan.frame_overlap > 0
                && self.plan.output_frames
                    > self.slice.window_end.saturating_mul(self.trimmed0_len)
            {
                tail_f32 = Some(ov);
            }
        }
        Ok(TemporalSliceFinish {
            head_f32: self.head_f32.take(),
            tail_chunks,
            tail_f32,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_distinct_tile_ramps_preserve_exact_formulas() {
        // 1. Centered ramp: (pos + 0.5) / ov
        let ranges = compute_tile_ranges(100, 64, 32);
        assert_eq!(ranges, vec![(0, 64), (32, 96), (36, 100)]);
        for pos in 0..8 {
            let w_left = centered_linear_ramp_weight(pos, 16, 8, 0);
            let w_right = centered_linear_ramp_weight(8 + pos, 16, 0, 8);
            assert!((w_left + w_right - 1.0).abs() < 1e-12);
            assert!((w_left - (pos as f64 + 0.5) / 8.0).abs() < 1e-12);
        }

        // 2. Endpoint ramp: i / extent
        let plan = split_tiles_aligned(512, 256, 64, 16).unwrap();
        assert_eq!(plan.num_tiles(), 3);
        assert_eq!(plan.overlaps, vec![128, 128]);
        let (wa, wb) = linear_blend_weights(4);
        assert_eq!(wb, vec![0.0, 0.25, 0.5, 0.75]);
        assert_eq!(wa, vec![1.0, 0.75, 0.5, 0.25]);
    }

    #[test]
    fn causal_temporal_decode_plan_and_normalized_blend() {
        let plan = CausalTemporalDecodePlan::with_params(7, 17, 4, 3).unwrap();
        assert_eq!(plan.output_frames, 22);
        assert_eq!(plan.frame_overlap, 5);
        assert_eq!(plan.windows.len(), 1);

        let windows = [(0usize, 10usize), (6, 10)];
        let ws = temporal_blend_weights(&windows, 16).unwrap();
        let a = vec![2.0_f32; 10 * 3];
        let b = vec![2.0_f32; 10 * 3];
        let blended = blend_temporal_windows(&windows, &[&a, &b], 16, 3).unwrap();
        assert_eq!(ws.len(), 2);
        assert!(blended.iter().all(|&v| (v - 2.0).abs() < 1e-5));
    }

    #[test]
    fn slice_and_concat_axis_f32_round_trip_and_bounds() {
        let shape = [2, 3, 4, 5, 6];
        let numel: usize = shape.iter().product();
        let data: Vec<f32> = (0..numel).map(|i| i as f32 * 0.25 - 10.0).collect();

        // Positive dim=2 split into [0..1], [1..3], [3..4]
        let (a, sa) = slice_axis_f32(&data, &shape, 2, 0, 1).unwrap();
        let (b, sb) = slice_axis_f32(&data, &shape, 2, 1, 2).unwrap();
        let (c, sc) = slice_axis_f32(&data, &shape, 2, 3, 1).unwrap();
        let (joined, sjoined) = concat_axis_f32(&[(&a, &sa), (&b, &sb), (&c, &sc)], 2).unwrap();
        assert_eq!(sjoined, shape);
        assert_eq!(joined, data);

        // Negative dim=-1 split
        let (l, sl) = slice_axis_f32(&data, &shape, -1, 0, 2).unwrap();
        let (r, sr) = slice_axis_f32(&data, &shape, -1, 2, 4).unwrap();
        let (joined_x, sjoined_x) = concat_axis_f32(&[(&l, &sl), (&r, &sr)], -1).unwrap();
        assert_eq!(sjoined_x, shape);
        assert_eq!(joined_x, data);

        // Error checks
        assert!(slice_axis_f32(&data, &shape, 5, 0, 1).is_err());
        assert!(slice_axis_f32(&data, &shape, -6, 0, 1).is_err());
        assert!(slice_axis_f32(&data, &shape, 2, 3, 2).is_err());
        assert!(slice_axis_f32(&data[..numel - 1], &shape, 2, 0, 1).is_err());
        assert!(concat_axis_f32(&[], 0).is_err());
        assert!(concat_axis_f32(&[(&a, &sa), (&l, &sl)], 2).is_err());
    }

    #[test]
    fn blend_f32_and_stitch_batched_16bit_match_stitch_tiles_f32_bit_exact() {
        // Direct blend_f32 exact formula check
        let a = vec![10.0_f32, 20.0, 30.0, 40.0];
        let b = vec![1.0_f32, 2.0, 3.0, 4.0];
        let (blended, bsh) = blend_f32(&a, &[1, 4], &b, &[1, 4], 2, -1).unwrap();
        assert_eq!(bsh, vec![1, 4]);
        // i=0: wa=1.0, wb=0.0 -> 30.0*1.0 + 1.0*0.0 = 30.0
        // i=1: wa=0.5, wb=0.5 -> 40.0*0.5 + 2.0*0.5 = 21.0
        assert_eq!(blended, vec![30.0, 21.0, 3.0, 4.0]);
        assert_eq!(blend_f32(&a, &[1, 4], &b, &[1, 4], 0, -1).unwrap().0, b);

        // 5D video & 4D image parity between stitch_batched_tiles_16bit_to_ncthw_f32 and stitch_tiles_f32
        let num_rows = 2usize;
        let num_cols = 3usize;
        let height_overlaps = [2usize];
        let width_overlaps = [2usize, 3usize];
        let th = 6usize;
        let tw = 8usize;

        for (shape, is_fp16) in [
            (vec![num_rows * num_cols, 3, 2, th, tw], false),
            (vec![num_rows * num_cols, 3, 2, th, tw], true),
            (vec![num_rows * num_cols, 3, th, tw], false),
            (vec![num_rows * num_cols, 3, th, tw], true),
        ] {
            let total_elems: usize = shape.iter().product();
            let mut raw = Vec::with_capacity(total_elems * 2);
            let mut decoded_all = Vec::with_capacity(total_elems);
            for i in 0..total_elems {
                let v = ((i as f32 * 0.137).sin()) * 1.75 - 0.25;
                let bits: u16 = if is_fp16 {
                    f32_to_f16_bits(v)
                } else {
                    (v.to_bits() >> 16) as u16
                };
                raw.extend_from_slice(&bits.to_le_bytes());
                decoded_all.push(if is_fp16 {
                    f16_bits_to_f32(bits)
                } else {
                    f32::from_bits(u32::from(bits) << 16)
                });
            }

            let (fast, fast_sh) = stitch_batched_tiles_16bit_to_ncthw_f32(
                &raw,
                is_fp16,
                &shape,
                num_rows,
                num_cols,
                &height_overlaps,
                &width_overlaps,
            )
            .unwrap();

            let mut tile_grid = Vec::with_capacity(num_rows);
            for r in 0..num_rows {
                let mut row = Vec::with_capacity(num_cols);
                for c in 0..num_cols {
                    row.push(slice_axis_f32(&decoded_all, &shape, 0, r * num_cols + c, 1).unwrap());
                }
                tile_grid.push(row);
            }
            let (ref_buf, ref_sh) =
                stitch_tiles_f32(&tile_grid, &height_overlaps, &width_overlaps).unwrap();

            assert_eq!(fast_sh, ref_sh);
            assert_eq!(fast.len(), ref_buf.len());
            for (idx, (&fv, &rv)) in fast.iter().zip(ref_buf.iter()).enumerate() {
                assert_eq!(
                    fv.to_bits(),
                    rv.to_bits(),
                    "bit mismatch at idx={idx} for shape={shape:?} is_fp16={is_fp16}: {fv} vs {rv}"
                );
            }
        }
    }

    #[test]
    fn latent_stats_normalize_denormalize_round_trip_and_validation() {
        let stats = LatentStats::new(vec![0.5, -1.25, 0.0, 2.0], vec![1.5, 0.5, 2.0, 0.25]).unwrap();
        assert_eq!(stats.channels(), 4);
        let orig: Vec<f32> = (0..2 * 4 * 6).map(|i| (i as f32) * 0.3 - 5.0).collect();
        let mut buf = orig.clone();
        stats.normalize_slice_in_place(&mut buf, 2).unwrap();
        for b in 0..2 {
            for ch in 0..4 {
                for k in 0..6 {
                    let idx = (b * 4 + ch) * 6 + k;
                    let expected = (orig[idx] - stats.mean[ch]) * (1.0 / stats.std[ch]);
                    assert_eq!(buf[idx].to_bits(), expected.to_bits());
                }
            }
        }
        stats.denormalize_slice_in_place(&mut buf, 2).unwrap();
        for (&a, &b) in orig.iter().zip(buf.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }

        let mut id_buf = orig.clone();
        LatentStats::identity(4).normalize_slice_in_place(&mut id_buf, 2).unwrap();
        assert_eq!(id_buf, orig);

        assert!(LatentStats::new(vec![], vec![]).is_err());
        assert!(LatentStats::new(vec![0.0], vec![1.0, 2.0]).is_err());
        assert!(LatentStats::new(vec![f32::NAN], vec![1.0]).is_err());
        assert!(LatentStats::new(vec![0.0], vec![0.0]).is_err());
        assert!(LatentStats::new(vec![0.0], vec![-1.0]).is_err());
        assert!(stats.normalize_slice_in_place(&mut [0.0; 7], 2).is_err());
    }

    #[test]
    fn ncthw_pixel_normalize_denormalize_and_bf16_lut_parity() {
        let mut rgb = Vec::with_capacity(2 * 16 * 16 * 3);
        for i in 0..(2 * 16 * 16) {
            rgb.push((i % 256) as u8);
            rgb.push(((i * 7 + 13) % 256) as u8);
            rgb.push(((255 - (i % 256)) % 256) as u8);
        }

        for (mean, std) in [
            (IMAGENET_PIXEL_MEAN, IMAGENET_PIXEL_STD),
            ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ([0.25, 0.5, 0.75], [0.5, 0.25, 0.125]),
        ] {
            let ncthw = normalize_rgb8_frames_to_ncthw(&rgb, 2, 16, 16, mean, std).unwrap();
            let round = denormalize_ncthw_to_rgb8_frames(&ncthw, 2, 16, 16, mean, std).unwrap();
            assert_eq!(round, rgb, "RGB8 round-trip failed for mean={mean:?} std={std:?}");

            // BF16 bytes parity against f32 denormalize on widened BF16 values
            let mut raw_bf16 = Vec::with_capacity(ncthw.len() * 2);
            let mut widened = Vec::with_capacity(ncthw.len());
            for &v in &ncthw {
                let bits = (v.to_bits() >> 16) as u16;
                raw_bf16.extend_from_slice(&bits.to_le_bytes());
                widened.push(f32::from_bits(u32::from(bits) << 16));
            }
            let from_bf16 =
                denormalize_bf16_ncthw_bytes_to_rgb8_frames(&raw_bf16, 2, 16, 16, mean, std)
                    .unwrap();
            let from_f32 = denormalize_ncthw_to_rgb8_frames(&widened, 2, 16, 16, mean, std).unwrap();
            assert_eq!(
                from_bf16, from_f32,
                "BF16 vs f32 denormalize mismatch for mean={mean:?} std={std:?}"
            );
        }

        // Also exercise the thw >= 4096 custom-stats LUT path (64*64 = 4096)
        let custom_mean = [0.3, 0.4, 0.5];
        let custom_std = [0.2, 0.3, 0.4];
        let mut raw_large = Vec::with_capacity(3 * 4096 * 2);
        let mut widened_large = Vec::with_capacity(3 * 4096);
        for i in 0..(3 * 4096) {
            let v = ((i as f32) / 2000.0) - 3.0;
            let bits = (v.to_bits() >> 16) as u16;
            raw_large.extend_from_slice(&bits.to_le_bytes());
            widened_large.push(f32::from_bits(u32::from(bits) << 16));
        }
        let bf16_large = denormalize_bf16_ncthw_bytes_to_rgb8_frames(
            &raw_large,
            1,
            64,
            64,
            custom_mean,
            custom_std,
        )
        .unwrap();
        let f32_large = denormalize_ncthw_to_rgb8_frames(
            &widened_large,
            1,
            64,
            64,
            custom_mean,
            custom_std,
        )
        .unwrap();
        assert_eq!(bf16_large, f32_large);

        // Empty and validation edge cases
        assert!(normalize_rgb8_frames_to_ncthw(&[], 0, 8, 8, IMAGENET_PIXEL_MEAN, IMAGENET_PIXEL_STD).unwrap().is_empty());
        assert!(denormalize_ncthw_to_rgb8_frames(&[], 0, 8, 8, IMAGENET_PIXEL_MEAN, IMAGENET_PIXEL_STD).unwrap().is_empty());
        assert!(denormalize_bf16_ncthw_bytes_to_rgb8_frames(&[], 0, 8, 8, IMAGENET_PIXEL_MEAN, IMAGENET_PIXEL_STD).unwrap().is_empty());
        assert!(normalize_rgb8_frames_to_ncthw(&rgb, 2, 16, 16, IMAGENET_PIXEL_MEAN, [0.0, 1.0, 1.0]).is_err());
    }

    #[test]
    fn f16_round_trip_and_posterior_sampling_invariants() {
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0xbc00), -1.0);
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert_eq!(f16_bits_to_f32(0x3800), 0.5);
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-1.0), 0xbc00);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)).is_infinite());

        let mut vals = vec![0.0_f32, -0.0, 0.123_456, -42.75, 1e-6, 65504.0];
        round_trip_f16_slice(&mut vals);
        let once = vals.clone();
        round_trip_f16_slice(&mut vals);
        for (&a, &b) in once.iter().zip(vals.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Posterior sampling determinism, clamping, and shape validation
        let mut moments = vec![0.0_f32; 2 * 2 * 3 * 4];
        for (i, slot) in moments.iter_mut().enumerate() {
            *slot = (i as f32 * 0.17).cos();
        }
        let s1 = sample_posterior_f32(&moments, 2, 3, 4, 42).unwrap();
        let s2 = sample_posterior_f32(&moments, 2, 3, 4, 42).unwrap();
        let s3 = sample_posterior_f32(&moments, 2, 3, 4, 43).unwrap();
        assert_eq!(s1.len(), 2 * 3 * 4);
        assert!(s1.iter().zip(s2.iter()).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_ne!(s1, s3);

        // Extreme logvar clamping stays finite and collapses near mu at -100
        let clamped_low = sample_posterior_f32(&[3.5, -2.25, -100.0, -100.0], 1, 2, 1, 42).unwrap();
        assert!((clamped_low[0] - 3.5).abs() < 1e-5);
        assert!((clamped_low[1] + 2.25).abs() < 1e-5);
        let clamped_high = sample_posterior_f32(&[0.0, 0.0, 100.0, 100.0], 1, 2, 1, 42).unwrap();
        assert!(clamped_high.iter().all(|v| v.is_finite()));
        assert!(sample_posterior_f32(&[0.0; 3], 1, 2, 1, 42).is_err());
    }

    #[test]
    fn temporal_window_partition_covers_all_degrees_and_ragged_tails() {
        for &num_windows in &[1usize, 2, 7, 14, 21] {
            for &w in &[1usize, 2, 4, 7, 8] {
                let part = TemporalWindowPartition::build(num_windows, w);
                assert_eq!((part.num_windows, part.world_size, part.slices.len()), (num_windows, w, w));
                let active = part.active_ranks();
                assert_eq!(active, num_windows.min(w));

                let mut seen = Vec::with_capacity(num_windows);
                let mut active_lens = Vec::new();
                for (r, sl) in part.slices.iter().enumerate() {
                    assert_eq!(sl.rank, r);
                    assert!(sl.window_start <= sl.window_end);
                    if r < active {
                        assert!(!sl.is_empty(), "active rank {r} empty for N={num_windows}, W={w}");
                        active_lens.push(sl.len());
                    } else {
                        assert!(sl.is_empty(), "idle rank {r} non-empty for N={num_windows}, W={w}");
                    }
                    seen.extend(sl.window_start..sl.window_end);
                }
                assert_eq!(seen, (0..num_windows).collect::<Vec<_>>());
                let max_len = active_lens.iter().copied().max().unwrap_or(0);
                let min_len = active_lens.iter().copied().min().unwrap_or(0);
                assert_eq!(max_len, num_windows.div_ceil(w));
                assert!(max_len - min_len <= 1);
                if num_windows > w && !num_windows.is_multiple_of(w) {
                    assert_eq!(part.slices[0].len(), num_windows / w);
                }
            }
        }
        let lens = |n, w| {
            TemporalWindowPartition::build(n, w)
                .slices
                .into_iter()
                .map(|s| s.len())
                .collect::<Vec<_>>()
        };
        assert_eq!(lens(7, 4), vec![1, 2, 2, 2]);
        assert_eq!(lens(7, 8), vec![1, 1, 1, 1, 1, 1, 1, 0]);
        assert_eq!(lens(14, 4), vec![3, 4, 4, 3]);
        assert_eq!(lens(21, 8), vec![2, 3, 3, 3, 3, 3, 2, 2]);
    }

    #[test]
    fn temporal_window_slice_assembler_is_bit_exact_vs_single_gpu() {
        let (pix_h, pix_w) = (4usize, 6usize);
        let mut plans: Vec<CausalTemporalDecodePlan> = [2usize, 7, 8, 33, 37, 72, 107]
            .into_iter()
            .map(|n| CausalTemporalDecodePlan::with_params(n, 17, 4, 3).unwrap())
            .collect();
        plans.push(CausalTemporalDecodePlan::with_params(35, 17, 4, 0).unwrap());
        let mut tight = CausalTemporalDecodePlan::with_params(7, 17, 4, 3).unwrap();
        tight.output_frames = 20;
        plans.push(tight);

        for (mean, std) in [
            (IMAGENET_PIXEL_MEAN, IMAGENET_PIXEL_STD),
            ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ] {
            for plan in &plans {
                let clips: Vec<(Vec<f32>, Vec<usize>)> = plan
                    .windows
                    .iter()
                    .enumerate()
                    .map(|(w_idx, win)| {
                        let clip_t = win.latent_len() * plan.temporal_ratio;
                        let mut data = Vec::with_capacity(3 * clip_t * pix_h * pix_w);
                        for c in 0..3 {
                            for t in 0..clip_t {
                                for y in 0..pix_h {
                                    for x in 0..pix_w {
                                        let phase =
                                            (w_idx * 97 + c * 31 + t * 17 + y * 7 + x * 3) as f32;
                                        data.push((phase * 0.137).sin() * 2.2);
                                    }
                                }
                            }
                        }
                        (data, vec![1, 3, clip_t, pix_h, pix_w])
                    })
                    .collect();

                // Reference single-rank assembly
                let mut ref_asm = TemporalWindowSliceAssembler::new(
                    plan.clone(),
                    TemporalWindowSlice::all(plan.windows.len()),
                    mean,
                    std,
                );
                let (mut ref_frames, mut ref_rgb8) = (0usize, Vec::new());
                for (clip, sh) in &clips {
                    for ch in ref_asm.push_clip(clip.clone(), sh.clone()).unwrap() {
                        ref_frames += ch.num_frames;
                        ref_rgb8.extend_from_slice(&ch.data);
                    }
                }
                let ref_fin = ref_asm.finish().unwrap();
                assert!(ref_fin.head_f32.is_none() && ref_fin.tail_f32.is_none());
                for ch in ref_fin.tail_chunks {
                    ref_frames += ch.num_frames;
                    ref_rgb8.extend_from_slice(&ch.data);
                }
                assert_eq!(
                    (ref_frames, ref_rgb8.len()),
                    (plan.output_frames, plan.output_frames * pix_h * pix_w * 3)
                );

                // Multi-rank partitioned assembly vs single-rank
                for &w in &[1usize, 2, 4, 7, 8] {
                    let part = TemporalWindowPartition::build(plan.windows.len(), w);
                    let (mut out_rgb8, mut emitted) = (Vec::new(), 0usize);
                    let r0 = part.slice_for_rank(0);
                    let mut r0_asm = TemporalWindowSliceAssembler::new(plan.clone(), r0, mean, std);
                    for (clip, sh) in &clips[r0.window_start..r0.window_end] {
                        for ch in r0_asm.push_clip(clip.clone(), sh.clone()).unwrap() {
                            emitted += ch.num_frames;
                            out_rgb8.extend_from_slice(&ch.data);
                        }
                    }
                    let r0_fin = r0_asm.finish().unwrap();
                    assert!(r0_fin.head_f32.is_none());
                    for ch in r0_fin.tail_chunks {
                        emitted += ch.num_frames;
                        out_rgb8.extend_from_slice(&ch.data);
                    }
                    let mut prev_overlap = r0_fin.tail_f32;

                    for peer in 1..w {
                        let sl = part.slice_for_rank(peer);
                        let layout =
                            TemporalSliceFrameLayout::compute(plan, pix_h, pix_w, 3, &sl).unwrap();
                        if sl.is_empty() {
                            assert_eq!(
                                (layout.head_f32_bytes, layout.rgb8_bytes, layout.tail_f32_bytes),
                                (0, 0, 0)
                            );
                            continue;
                        }
                        let mut asm =
                            TemporalWindowSliceAssembler::new(plan.clone(), sl, mean, std);
                        let (mut peer_rgb8, mut peer_rgb8_frames) =
                            (Vec::with_capacity(layout.rgb8_bytes), 0usize);
                        for (clip, sh) in &clips[sl.window_start..sl.window_end] {
                            for ch in asm.push_clip(clip.clone(), sh.clone()).unwrap() {
                                peer_rgb8_frames += ch.num_frames;
                                peer_rgb8.extend_from_slice(&ch.data);
                            }
                        }
                        let fin = asm.finish().unwrap();
                        for ch in fin.tail_chunks {
                            peer_rgb8_frames += ch.num_frames;
                            peer_rgb8.extend_from_slice(&ch.data);
                        }
                        let head_f32 = fin.head_f32.map_or_else(Vec::new, |(b, _)| b);
                        let tail_f32 = fin.tail_f32.map_or_else(Vec::new, |(b, _)| b);
                        assert_eq!(
                            (head_f32.len() * 4, peer_rgb8_frames, peer_rgb8.len(), tail_f32.len() * 4),
                            (layout.head_f32_bytes, layout.rgb8_frames, layout.rgb8_bytes, layout.tail_f32_bytes),
                        );
                        if layout.head_f32_frames > 0 {
                            let head_sh = [1, 3, layout.head_f32_frames, pix_h, pix_w];
                            let prev = prev_overlap.take().expect("preceding overlap present");
                            if let Some(ch) = blend_temporal_seam_head_to_rgb8(
                                plan, prev, &head_f32, &head_sh, emitted, mean, std,
                            )
                            .unwrap()
                            {
                                emitted += ch.num_frames;
                                out_rgb8.extend_from_slice(&ch.data);
                            }
                        }
                        emitted += layout.rgb8_frames;
                        out_rgb8.extend_from_slice(&peer_rgb8);
                        if layout.tail_f32_frames > 0 {
                            prev_overlap = Some((
                                tail_f32,
                                vec![1, 3, layout.tail_f32_frames, pix_h, pix_w],
                            ));
                        }
                    }
                    assert!(prev_overlap.is_none());
                    assert_eq!(emitted, ref_frames);
                    assert_eq!(out_rgb8, ref_rgb8);
                }
            }
        }
    }
}
