//! Shared 2D/3D spatial tiling planners, all three distinct overlap ramp formulas,
//! causal temporal VAE decode/encode window planners, and normalized temporal window blending.
//!
//! Preserves all three exact blend ramp conventions across Cozy's model families:
//! 1. **Centered ramp** (`(pos + 0.5) / ov`, [`centered_linear_ramp_weight`] + [`compute_tile_ranges`]):
//!    SDXL / FLUX.2 Conv2d tiled VAE decoder.
//! 2. **Open-interval ramp** (`(i + 1) / (edge + 1)`, [`open_linear_ramp_2d`] + [`plan_uniform_tiles`]):
//!    DAT2 super-resolution tiled inference.
//! 3. **Endpoint ramp** (`i / extent`, [`linear_blend_weights`] + [`split_tiles_aligned`]):
//!    MiniMax-H3 & LTX-2.5 3D/2D video/image VAEs.

use serde::{Deserialize, Serialize};

use crate::{MediaError, Result};

// ============================================================================
// 1. Centered Ramp Tiling (SDXL / FLUX.2 Conv2d VAE)
// ============================================================================

/// Compute 1D tile ranges `(start, end)` covering `0..total` with tiles of width `<= tile`
/// and step `tile - overlap`. The final tile is clamped flush to `total` so every tile keeps
/// full width `tile` whenever `total >= tile`.
pub fn compute_tile_ranges(total: usize, tile: usize, overlap: usize) -> Vec<(usize, usize)> {
    if total <= tile {
        return vec![(0, total)];
    }
    let step = tile - overlap;
    let mut ranges = Vec::new();
    let mut start = 0usize;
    loop {
        let end = (start + tile).min(total);
        let tile_start = end.saturating_sub(tile);
        ranges.push((tile_start, end));
        if end >= total {
            break;
        }
        start += step;
    }
    ranges
}

/// Smooth 1D centered linear ramp weight in `(0, 1]` for local pixel `pos` inside a tile of width
/// `len` that overlaps its previous tile by `left_ov` pixels and its next tile by `right_ov`
/// pixels: `(pos + 0.5) / left_ov` and `(len - 1 - pos + 0.5) / right_ov`.
///
/// Adjacent tiles' complementary ramps sum identically to `1.0` across their overlap.
#[inline]
pub fn centered_linear_ramp_weight(
    pos: usize,
    len: usize,
    left_ov: usize,
    right_ov: usize,
) -> f64 {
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

// ============================================================================
// 2. Open-Interval Ramp & Uniform Aligned Tiling (DAT2 Super-Resolution)
// ============================================================================

/// 1D tile origins and shared uniform tile size along one spatial axis.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UniformTileAxisPlan {
    pub origins: Vec<usize>,
    pub tile_size: usize,
}

/// 2D uniform-tile grid plan along vertical (`rows`) and horizontal (`cols`) axes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UniformTileGridPlan {
    pub rows: UniformTileAxisPlan,
    pub cols: UniformTileAxisPlan,
}

/// Plan the fewest uniform-sized tiles (multiple of `align`, capped at `tile`) covering `side`
/// with at least `overlap` pixels between neighbors.
pub fn plan_uniform_tiles(
    side: usize,
    tile: usize,
    overlap: usize,
    align: usize,
) -> Result<UniformTileAxisPlan> {
    if tile <= overlap {
        return Err(MediaError::Geometry(format!(
            "plan_uniform_tiles tile ({tile}) must exceed overlap ({overlap})"
        )));
    }
    if align == 0 {
        return Err(MediaError::Geometry(
            "plan_uniform_tiles align must be >= 1".into(),
        ));
    }
    if side <= tile {
        return Ok(UniformTileAxisPlan {
            origins: vec![0],
            tile_size: side,
        });
    }
    let count = (side - overlap).div_ceil(tile - overlap);
    let span = (side + (count - 1) * overlap).div_ceil(count);
    let size = tile.min(span.div_ceil(align) * align);
    let step = (side - size) as f64 / ((count - 1) as f64);
    let origins = (0..count)
        .map(|i| ((i as f64) * step).round_ties_even() as usize)
        .collect();
    Ok(UniformTileAxisPlan {
        origins,
        tile_size: size,
    })
}

/// Plan a 2D uniform tile grid for height `h` and width `w`.
pub fn plan_uniform_tiles_2d(
    h: usize,
    w: usize,
    tile: usize,
    overlap: usize,
    align: usize,
) -> Result<UniformTileGridPlan> {
    Ok(UniformTileGridPlan {
        rows: plan_uniform_tiles(h, tile, overlap, align)?,
        cols: plan_uniform_tiles(w, tile, overlap, align)?,
    })
}

/// Compute a tile's `[oh * ow]` separable open-interval linear blending weight ramp:
/// `1.0` inside, rising linearly from `1 / (edge + 1)` to `edge / (edge + 1)` across every
/// overlap edge shared with a neighboring tile, where `edge = overlap * scale`.
#[allow(clippy::too_many_arguments)]
pub fn open_linear_ramp_2d(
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

// ============================================================================
// 3. Endpoint Ramp & Round-Robin Aligned Tiling (MiniMax-H3 & LTX-2.5 VAEs)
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
// 4. Causal Temporal VAE Decode / Encode Plans & Normalized Temporal Blending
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_distinct_tile_ramps_preserve_exact_formulas() {
        // 1. Centered ramp: (pos + 0.5) / ov
        let ranges = compute_tile_ranges(100, 64, 32);
        assert_eq!(ranges, vec![(0, 64), (32, 96), (36, 100)]);
        for pos in 0..8 {
            let w_left = centered_linear_ramp_weight(pos, 16, 8, 0);
            let w_right = centered_linear_ramp_weight(8 + pos, 16, 0, 8);
            assert!((w_left + w_right - 1.0).abs() < 1e-12);
            assert!((w_left - (pos as f64 + 0.5) / 8.0).abs() < 1e-12);
        }

        // 2. Open-interval ramp: (i + 1) / (edge + 1)
        let u = plan_uniform_tiles(1024, 512, 32, 32).unwrap();
        assert!(u.origins.len() >= 2);
        let ramp = open_linear_ramp_2d(8, 8, true, false, false, false, 1, 4);
        assert!((ramp[0] - 0.2).abs() < 1e-6); // 1/5
        assert!((ramp[3 * 8] - 0.8).abs() < 1e-6); // 4/5
        assert!((ramp[4 * 8] - 1.0).abs() < 1e-6);

        // 3. Endpoint ramp: i / extent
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
}
