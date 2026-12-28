//! Tiles to frames, one row of tiles at a time (cr-714).
//!
//! A decoder's tiles come in the order of their rows. As soon as a row of tiles is there, the rows of pixels that no later tile
//! changes go on: blended with the window before, and as bytes to their places in the frames. So of a clip there are two rows of
//! tiles, one such band as numbers, and the frames as bytes. Whole, the clip of 28 frames that MiniMax H3 decodes at once is 2.4 GB of
//! tiles and 2.8 GB of numbers at 3840 × 2176, and several of each were there at a time.

use std::collections::VecDeque;

use rayon::prelude::*;
use strassen::prelude::*;
use strassen_media::tiling::{
    AxisTilePlan, CausalTemporalDecodePlan, Rgb8FrameChunk, TileGridPlan, TileNumbers, TileRow, blend_f32, denormalize_ncthw_to_rgb8_frames, slice_axis_f32,
};

use super::{SpatialBlendMode, TemporalWindowSlice, feather_1d, halo_crop_bounds, tiled_err, window_frame_geometry};

/// Whole rows of pixels of a clip or a picture: `[.., rows, width]`, the first of them at `top`.
pub(super) struct Band {
    pub(super) top: usize,
    pub(super) values: Vec<f32>,
    pub(super) shape: Vec<usize>,
}

impl Band {
    fn rows(&self) -> usize {
        self.shape[self.shape.len() - 2]
    }

    fn frames(&self, start: usize, count: usize) -> AuthorResult<Self> {
        let (values, shape) = slice_axis_f32(&self.values, &self.shape, 2, start, count).map_err(|e| tiled_err("frames of a band", e))?;
        Ok(Self { top: self.top, values, shape })
    }
}

/// Bands that lie one below the other, put together again.
#[derive(Default)]
pub(super) struct Whole {
    values: Vec<f32>,
    shape: Vec<usize>,
}

impl Whole {
    pub(super) fn place(&mut self, band: Band, height: usize) {
        if self.shape.is_empty() && band.rows() == height {
            (self.values, self.shape) = (band.values, band.shape);
            return;
        }
        let rank = band.shape.len();
        let width = band.shape[rank - 1];
        if self.shape.is_empty() {
            self.shape.clone_from(&band.shape);
            self.shape[rank - 2] = height;
            self.values = vec![0.0; self.shape.iter().product()];
        }
        let (start, len) = (band.top * width, band.rows() * width);
        self.values.par_chunks_mut(height * width).zip(band.values.par_chunks(len)).for_each(|(whole, band)| whole[start..start + len].copy_from_slice(band));
    }

    /// `None` if no band came.
    pub(super) fn done(self) -> Option<(Vec<f32>, Vec<usize>)> {
        (!self.shape.is_empty()).then_some((self.values, self.shape))
    }
}

/// Tiles in, in the order of their rows, and bands out. After a clip's last tile the next clip's first may come.
///
/// [`SpatialBlendMode::EndpointRamp`] needs a row of tiles and the one above it. The other modes add each tile to a sum of the whole clip and
/// keep none, which is less where a tile is a good part of the picture, as SeedVR2's are. Their one band is the clip.
pub(super) struct TileRows {
    grid: TileGridPlan,
    mode: SpatialBlendMode,
    /// How many pictures or clips of a batch lie in each tile.
    batch: usize,
    /// How many tiles of the clip have come.
    came: usize,
    row: Vec<u8>,
    above: Vec<u8>,
    sum: Vec<f32>,
    weight: Vec<f32>,
}

impl TileRows {
    pub(super) fn new(grid: TileGridPlan, mode: SpatialBlendMode, batch: usize) -> Self {
        Self { grid, mode, batch, came: 0, row: Vec::new(), above: Vec::new(), sum: Vec::new(), weight: Vec::new() }
    }

    pub(super) fn push(&mut self, tiles: &HostTensor, mut done: impl FnMut(Band) -> AuthorResult<()>) -> AuthorResult<()> {
        let (shape, bytes) = (tiles.shape(), tiles.bytes());
        let numbers = match tiles.dtype() {
            DType::Bf16 => TileNumbers::Bf16,
            DType::Fp16 => TileNumbers::F16,
            DType::F32 => TileNumbers::F32,
            other => return Err(tiled_err("tiles", format!("a decoder's tiles are BF16, FP16 or F32, not {other}"))),
        };
        let tile = (self.grid.y.lengths[0], self.grid.x.lengths[0]);
        let count = shape[0] / self.batch;
        if !self.grid.all_tiles_same_size() || shape.len() < 4 || shape[shape.len() - 2..] != [tile.0, tile.1] || count * self.batch != shape[0] || count == 0 {
            return Err(tiled_err("tiles", format!("tiles of {shape:?}, but the grid's are {}x{} in batches of {}", tile.0, tile.1, self.batch)));
        }
        let mut one = shape.to_vec();
        one[0] = self.batch;
        let (columns, tile_bytes) = (self.grid.num_cols(), bytes.len() / count);
        for tile in bytes.chunks_exact(tile_bytes) {
            if self.grid.num_tiles() == 1 {
                done(Band { top: 0, values: numbers.read(tile), shape: one.clone() })?;
                continue;
            }
            let (r, c) = (self.came / columns, self.came % columns);
            let last = self.came + 1 == self.grid.num_tiles();
            if self.mode == SpatialBlendMode::EndpointRamp {
                if self.row.is_empty() {
                    self.row.reserve_exact(columns * tile_bytes);
                }
                self.row.extend_from_slice(tile);
                if c + 1 == columns {
                    done(self.finish_row(numbers, &one, r)?)?;
                }
            } else {
                self.add(&numbers.read(tile), &one, (r, c))?;
                if last {
                    done(self.finish_sum(one.clone()))?;
                }
            }
            self.came = if last { 0 } else { self.came + 1 };
        }
        Ok(())
    }

    /// The rows of pixels that row `r` of the tiles finishes.
    fn finish_row(&mut self, numbers: TileNumbers, one: &[usize], r: usize) -> AuthorResult<Band> {
        let (rank, starts) = (one.len(), &self.grid.y.starts);
        let (height, width) = (one[rank - 2], one[rank - 1]);
        let shown = starts.get(r + 1).map_or(height, |next| next - starts[r]);
        let row = TileRow {
            tiles: &self.row,
            numbers,
            planes: one[..rank - 2].iter().product(),
            tile: (height, width),
            above: r.checked_sub(1).map(|up| (self.above.as_slice(), self.grid.y.overlaps[up])),
            below: height - shown,
            width_overlaps: &self.grid.x.overlaps,
        };
        let values = row.stitch().map_err(|e| tiled_err("row of tiles", e))?;
        // The row above isn't needed any more, and its memory serves the next one.
        std::mem::swap(&mut self.above, &mut self.row);
        self.row.clear();
        let mut shape = one.to_vec();
        (shape[rank - 2], shape[rank - 1]) = (shown, self.size().1);
        Ok(Band { top: self.grid.y.starts[r], values, shape })
    }

    fn size(&self) -> (usize, usize) {
        let whole = |axis: &AxisTilePlan| axis.starts.last().unwrap_or(&0) + axis.lengths.last().unwrap_or(&0);
        (whole(&self.grid.y), whole(&self.grid.x))
    }

    /// Adds a tile, times its weights, to the sum and the weights to theirs. [`SpatialBlendMode::HaloCrop`] puts the inner part of the tile there
    /// instead, with a weight of one.
    fn add(&mut self, tile: &[f32], one: &[usize], (r, c): (usize, usize)) -> AuthorResult<()> {
        let (rank, (all_rows, all_width)) = (one.len(), self.size());
        let (height, width) = (one[rank - 2], one[rank - 1]);
        let (rows, columns) = (&self.grid.y, &self.grid.x);
        let first = rows.starts[r] * all_width + columns.starts[c];
        self.sum.resize(one[..rank - 2].iter().product::<usize>() * all_rows * all_width, 0.0);
        self.weight.resize(all_rows * all_width, 0.0);
        let (down, across, inner) = if self.mode == SpatialBlendMode::HaloCrop {
            let (top, bottom) = halo_crop_bounds(r, rows.starts.len(), height, &rows.overlaps)?;
            let (left, right) = halo_crop_bounds(c, columns.starts.len(), width, &columns.overlaps)?;
            (vec![1.0; height], vec![1.0; width], (top..bottom, left..right))
        } else {
            let ramp = |overlaps: &[usize], at: usize, len: usize| {
                let before = at.checked_sub(1).map_or(0, |up| overlaps[up]);
                feather_1d(len, before, overlaps.get(at).copied().unwrap_or(0), self.mode == SpatialBlendMode::CosineFeather)
            };
            (ramp(&rows.overlaps, r, height), ramp(&columns.overlaps, c, width), (0..height, 0..width))
        };
        self.sum.par_chunks_mut(all_rows * all_width).zip(tile.par_chunks(height * width)).for_each(|(sum, tile)| {
            for y in inner.0.clone() {
                let (sum, tile) = (&mut sum[first + y * all_width..][inner.1.clone()], &tile[y * width..][inner.1.clone()]);
                let a = down[y];
                sum.iter_mut().zip(tile).zip(&across[inner.1.clone()]).for_each(|((sum, value), b)| *sum += value * (a * b));
            }
        });
        for y in inner.0.clone() {
            let weight = &mut self.weight[first + y * all_width..][inner.1.clone()];
            weight.iter_mut().zip(&across[inner.1.clone()]).for_each(|(weight, b)| *weight += down[y] * b);
        }
        Ok(())
    }

    /// The sum over its weights, as one band.
    fn finish_sum(&mut self, mut shape: Vec<usize>) -> Band {
        let (rank, (rows, width)) = (shape.len(), self.size());
        let (mut values, weight) = (std::mem::take(&mut self.sum), std::mem::take(&mut self.weight));
        values.par_chunks_mut(rows * width).for_each(|values| values.iter_mut().zip(&weight).for_each(|(value, weight)| *value /= weight.max(1e-8)));
        (shape[rank - 2], shape[rank - 1]) = (rows, width);
        Band { top: 0, values, shape }
    }
}

/// Sparse ROI tile stitcher (`cr-744` Level 1): accepts ONLY active decoded tiles in row-major
/// order and fills untouched tiles directly from `source_pixels` (`[planes, height, width]`
/// `f32`), delegating active/boundary rows to [`TileRow::stitch`] (`EndpointRamp`) or weighted
/// accumulation (`FeatherAccum`, `CosineFeather`, `HaloCrop`).
pub(super) struct SparseTileRows<'a> {
    grid: TileGridPlan,
    mode: SpatialBlendMode,
    active_tiles: &'a [bool],
    source_pixels: &'a [f32],
    row_has_active: Vec<bool>,
    above_had_active: bool,
    next_tile: usize,
    one_shape: Vec<usize>,
    row: Vec<u8>,
    above: Vec<u8>,
    sum: Vec<f32>,
    weight: Vec<f32>,
    active_weight: Vec<f32>,
}

impl<'a> SparseTileRows<'a> {
    pub(super) fn new(
        grid: TileGridPlan,
        mode: SpatialBlendMode,
        active_tiles: &'a [bool],
        source_pixels: &'a [f32],
    ) -> Self {
        let cols = grid.num_cols();
        let row_has_active = (0..grid.num_rows())
            .map(|r| active_tiles[r * cols..(r + 1) * cols].iter().any(|&a| a))
            .collect();
        Self {
            grid,
            mode,
            active_tiles,
            source_pixels,
            row_has_active,
            above_had_active: false,
            next_tile: 0,
            one_shape: Vec::new(),
            row: Vec::new(),
            above: Vec::new(),
            sum: Vec::new(),
            weight: Vec::new(),
            active_weight: Vec::new(),
        }
    }

    fn size(&self) -> (usize, usize) {
        let whole = |axis: &AxisTilePlan| axis.starts.last().unwrap_or(&0) + axis.lengths.last().unwrap_or(&0);
        (whole(&self.grid.y), whole(&self.grid.x))
    }

    fn push_f32_le(dst: &mut Vec<u8>, vals: &[f32]) {
        dst.reserve(vals.len() * 4);
        for &v in vals {
            dst.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn extract_source_tile_f32(&self, planes: usize, r: usize, c: usize) -> Vec<f32> {
        let (all_h, all_w) = self.size();
        let (ys, th) = (self.grid.y.starts[r], self.grid.y.lengths[r]);
        let (xs, tw) = (self.grid.x.starts[c], self.grid.x.lengths[c]);
        let mut out = vec![0.0_f32; planes * th * tw];
        for p in 0..planes {
            let p_base = p * all_h;
            for dy in 0..th {
                let src_off = (p_base + ys + dy) * all_w + xs;
                let dst_off = (p * th + dy) * tw;
                out[dst_off..dst_off + tw].copy_from_slice(&self.source_pixels[src_off..src_off + tw]);
            }
        }
        out
    }

    fn extract_source_band(&self, one: &[usize], r: usize, shown: usize) -> Band {
        let (all_h, all_w) = self.size();
        let rank = one.len();
        let planes: usize = one[..rank - 2].iter().product();
        let top = self.grid.y.starts[r];
        let mut values = Vec::with_capacity(planes * shown * all_w);
        for p in 0..planes {
            let base = (p * all_h + top) * all_w;
            values.extend_from_slice(&self.source_pixels[base..base + shown * all_w]);
        }
        let mut shape = one.to_vec();
        (shape[rank - 2], shape[rank - 1]) = (shown, all_w);
        Band { top, values, shape }
    }

    fn build_source_row_bytes(&self, planes: usize, r: usize) -> Vec<u8> {
        let cols = self.grid.num_cols();
        let (th, tw) = (self.grid.y.lengths[r], self.grid.x.lengths[0]);
        let mut bytes = Vec::with_capacity(cols * planes * th * tw * 4);
        for c in 0..cols {
            let tile = self.extract_source_tile_f32(planes, r, c);
            Self::push_f32_le(&mut bytes, &tile);
        }
        bytes
    }

    fn add_weighted(&mut self, tile: &[f32], one: &[usize], (r, c): (usize, usize), is_active: bool) -> AuthorResult<()> {
        let (rank, (all_rows, all_width)) = (one.len(), self.size());
        let (height, width) = (one[rank - 2], one[rank - 1]);
        let (rows, columns) = (&self.grid.y, &self.grid.x);
        let first = rows.starts[r] * all_width + columns.starts[c];
        self.sum.resize(one[..rank - 2].iter().product::<usize>() * all_rows * all_width, 0.0);
        self.weight.resize(all_rows * all_width, 0.0);
        self.active_weight.resize(all_rows * all_width, 0.0);
        let (down, across, inner) = if self.mode == SpatialBlendMode::HaloCrop {
            let (top, bottom) = halo_crop_bounds(r, rows.starts.len(), height, &rows.overlaps)?;
            let (left, right) = halo_crop_bounds(c, columns.starts.len(), width, &columns.overlaps)?;
            (vec![1.0; height], vec![1.0; width], (top..bottom, left..right))
        } else {
            let ramp = |overlaps: &[usize], at: usize, len: usize| {
                let before = at.checked_sub(1).map_or(0, |up| overlaps[up]);
                feather_1d(len, before, overlaps.get(at).copied().unwrap_or(0), self.mode == SpatialBlendMode::CosineFeather)
            };
            (ramp(&rows.overlaps, r, height), ramp(&columns.overlaps, c, width), (0..height, 0..width))
        };
        self.sum.par_chunks_mut(all_rows * all_width).zip(tile.par_chunks(height * width)).for_each(|(sum, tile)| {
            for y in inner.0.clone() {
                let (sum, tile) = (&mut sum[first + y * all_width..][inner.1.clone()], &tile[y * width..][inner.1.clone()]);
                let a = down[y];
                sum.iter_mut().zip(tile).zip(&across[inner.1.clone()]).for_each(|((sum, value), b)| *sum += value * (a * b));
            }
        });
        for y in inner.0.clone() {
            let row_off = first + y * all_width;
            let weight = &mut self.weight[row_off..][inner.1.clone()];
            weight.iter_mut().zip(&across[inner.1.clone()]).for_each(|(w, b)| *w += down[y] * b);
            if is_active {
                let aw = &mut self.active_weight[row_off..][inner.1.clone()];
                aw.iter_mut().zip(&across[inner.1.clone()]).for_each(|(w, b)| *w += down[y] * b);
            }
        }
        Ok(())
    }

    fn finish_sum(&mut self, mut shape: Vec<usize>) -> Band {
        let (rank, (rows, width)) = (shape.len(), self.size());
        let (mut values, weight, active_weight) = (
            std::mem::take(&mut self.sum),
            std::mem::take(&mut self.weight),
            std::mem::take(&mut self.active_weight),
        );
        let plane_len = rows * width;
        values.par_chunks_mut(plane_len).enumerate().for_each(|(p, plane)| {
            let src_plane = &self.source_pixels[p * plane_len..(p + 1) * plane_len];
            for idx in 0..plane_len {
                if active_weight[idx] == 0.0 {
                    plane[idx] = src_plane[idx];
                } else {
                    plane[idx] /= weight[idx].max(1e-8);
                }
            }
        });
        (shape[rank - 2], shape[rank - 1]) = (rows, width);
        Band { top: 0, values, shape }
    }

    fn place_tile(
        &mut self,
        tile_f32: Option<&[f32]>,
        one: &[usize],
        done: &mut impl FnMut(Band) -> AuthorResult<()>,
    ) -> AuthorResult<()> {
        let (columns, total) = (self.grid.num_cols(), self.grid.num_tiles());
        let (r, c) = (self.next_tile / columns, self.next_tile % columns);
        let last = self.next_tile + 1 == total;
        let rank = one.len();
        let (th, tw) = (one[rank - 2], one[rank - 1]);
        let planes: usize = one[..rank - 2].iter().product();

        if self.mode == SpatialBlendMode::EndpointRamp {
            let shown = self.grid.y.starts.get(r + 1).map_or(th, |next| next - self.grid.y.starts[r]);
            let need_stitch = self.row_has_active[r] || self.above_had_active;
            if need_stitch {
                if self.row.is_empty() {
                    self.row.reserve_exact(columns * planes * th * tw * 4);
                }
                match tile_f32 {
                    Some(vals) => Self::push_f32_le(&mut self.row, vals),
                    None => {
                        let src_tile = self.extract_source_tile_f32(planes, r, c);
                        Self::push_f32_le(&mut self.row, &src_tile);
                    }
                }
                if c + 1 == columns {
                    let hidden = r.checked_sub(1).map_or(0, |up| self.grid.y.overlaps[up]);
                    let row = TileRow {
                        tiles: &self.row,
                        numbers: TileNumbers::F32,
                        planes,
                        tile: (th, tw),
                        above: r.checked_sub(1).map(|_| (self.above.as_slice(), hidden)),
                        below: th - shown,
                        width_overlaps: &self.grid.x.overlaps,
                    };
                    let mut values = row.stitch().map_err(|e| tiled_err("sparse row of tiles", e))?;
                    // Restore bit-exact `source_pixels` on every pixel in this band whose
                    // contributing tiles in `TileRow::stitch` are all inactive (eliminates
                    // 1-ULP `a * x + b * x` rounding drift on inactive-inactive overlaps).
                    let (all_h, all_w) = self.size();
                    let top = self.grid.y.starts[r];
                    let is_active = |row_idx: usize, col_idx: usize| {
                        self.active_tiles[row_idx * columns + col_idx]
                    };
                    let shown_cols: Vec<usize> = (0..columns)
                        .map(|col| tw - self.grid.x.overlaps.get(col).copied().unwrap_or(0))
                        .collect();
                    for y_local in 0..shown {
                        let y_blends_above = r > 0 && y_local < hidden;
                        let mut left = 0usize;
                        for col in 0..columns {
                            let col_shown = shown_cols[col];
                            let self_act = is_active(r, col);
                            let up_act = y_blends_above && is_active(r - 1, col);
                            if !self_act && !up_act {
                                let left_ov = col.checked_sub(1).map_or(0, |prev| self.grid.x.overlaps[prev]);
                                let left_act = col > 0 && is_active(r, col - 1);
                                let x_start = if left_act { left_ov.min(col_shown) } else { 0 };
                                if x_start < col_shown {
                                    let dst_x0 = left + x_start;
                                    let copy_len = col_shown - x_start;
                                    for p in 0..planes {
                                        let dst_off = (p * shown + y_local) * all_w + dst_x0;
                                        let src_off = (p * all_h + top + y_local) * all_w + dst_x0;
                                        values[dst_off..dst_off + copy_len]
                                            .copy_from_slice(&self.source_pixels[src_off..src_off + copy_len]);
                                    }
                                }
                            }
                            left += col_shown;
                        }
                    }
                    std::mem::swap(&mut self.above, &mut self.row);
                    self.row.clear();
                    self.above_had_active = self.row_has_active[r];
                    let mut shape = one.to_vec();
                    (shape[rank - 2], shape[rank - 1]) = (shown, all_w);
                    done(Band { top, values, shape })?;
                }
            } else if c + 1 == columns {
                let band = self.extract_source_band(one, r, shown);
                done(band)?;
                if r + 1 < self.grid.num_rows() && self.row_has_active[r + 1] {
                    self.above = self.build_source_row_bytes(planes, r);
                } else {
                    self.above.clear();
                }
                self.above_had_active = false;
            }
        } else {
            let owned;
            let vals = match tile_f32 {
                Some(v) => v,
                None => {
                    owned = self.extract_source_tile_f32(planes, r, c);
                    &owned
                }
            };
            self.add_weighted(vals, one, (r, c), tile_f32.is_some())?;
            if last {
                let band = self.finish_sum(one.to_vec());
                done(band)?;
            }
        }
        self.next_tile += 1;
        Ok(())
    }

    pub(super) fn push_active_batch(
        &mut self,
        tiles: &HostTensor,
        mut done: impl FnMut(Band) -> AuthorResult<()>,
    ) -> AuthorResult<()> {
        let (shape, bytes) = (tiles.shape(), tiles.bytes());
        let numbers = match tiles.dtype() {
            DType::Bf16 => TileNumbers::Bf16,
            DType::Fp16 => TileNumbers::F16,
            DType::F32 => TileNumbers::F32,
            other => return Err(tiled_err("sparse tiles", format!("a decoder's tiles are BF16, FP16 or F32, not {other}"))),
        };
        let tile = (self.grid.y.lengths[0], self.grid.x.lengths[0]);
        let count = shape.first().copied().unwrap_or(0);
        if !self.grid.all_tiles_same_size() || shape.len() < 4 || shape[shape.len() - 2..] != [tile.0, tile.1] || count == 0 {
            return Err(tiled_err("sparse tiles", format!("tiles of {shape:?}, expected {}x{} batch", tile.0, tile.1)));
        }
        let mut one = shape.to_vec();
        one[0] = 1;
        let planes: usize = one[..one.len() - 2].iter().product();
        let (all_h, all_w) = self.size();
        if self.source_pixels.len() != planes * all_h * all_w {
            return Err(tiled_err(
                "sparse tiles",
                format!("source_pixels len {} != planes({planes}) * {all_h} * {all_w}", self.source_pixels.len()),
            ));
        }
        if self.one_shape.is_empty() {
            self.one_shape.clone_from(&one);
        } else if self.one_shape != one {
            return Err(tiled_err(
                "sparse tiles",
                format!("inconsistent tile batch shape {one:?}, expected {:?}", self.one_shape),
            ));
        }
        let tile_bytes = bytes.len() / count;
        for tile in bytes.chunks_exact(tile_bytes) {
            while self.next_tile < self.active_tiles.len() && !self.active_tiles[self.next_tile] {
                self.place_tile(None, &one, &mut done)?;
            }
            if self.next_tile >= self.active_tiles.len() || !self.active_tiles[self.next_tile] {
                return Err(tiled_err("sparse tiles", "received more decoded active tiles than active_tiles mask"));
            }
            let decoded = numbers.read(tile);
            self.place_tile(Some(&decoded), &one, &mut done)?;
        }
        Ok(())
    }

    pub(super) fn finish(mut self, mut done: impl FnMut(Band) -> AuthorResult<()>) -> AuthorResult<()> {
        if self.next_tile < self.active_tiles.len() && self.one_shape.is_empty() {
            return Err(tiled_err("sparse tiles", "finish called before any active tile batch"));
        }
        let one = self.one_shape.clone();
        while self.next_tile < self.active_tiles.len() {
            if self.active_tiles[self.next_tile] {
                return Err(tiled_err("sparse tiles", format!("missing active tile {}", self.next_tile)));
            }
            self.place_tile(None, &one, &mut done)?;
        }
        Ok(())
    }
}

/// Bands of one window in time after the other in, frames as bytes out.
pub(super) struct FramesOfBands {
    plan: CausalTemporalDecodePlan,
    slice: TemporalWindowSlice,
    height: usize,
    pixel_mean: [f32; 3],
    pixel_std: [f32; 3],
    window: usize,
    /// How many frames a window adds before it blends into the next.
    adds: usize,
    blends: bool,
    /// The frames of the window before that this one blends with, and of this one for the next.
    before: VecDeque<Band>,
    after: VecDeque<Band>,
    /// The first frames of a rank's part, which the rank before it blends.
    head: Whole,
    frames: Vec<u8>,
}

/// What is left once the last window is through.
pub(super) struct LastFrames {
    pub(super) head: Option<(Vec<f32>, Vec<usize>)>,
    pub(super) frames: Option<Rgb8FrameChunk>,
    pub(super) tail: Option<(Vec<f32>, Vec<usize>)>,
}

impl FramesOfBands {
    pub(super) fn new(plan: CausalTemporalDecodePlan, slice: TemporalWindowSlice, height: usize, pixel_mean: [f32; 3], pixel_std: [f32; 3]) -> Self {
        let (adds, _, blends) = window_frame_geometry(&plan);
        Self { window: slice.window_start, plan, slice, height, pixel_mean, pixel_std, adds, blends, before: VecDeque::new(), after: VecDeque::new(), head: Whole::default(), frames: Vec::new() }
    }

    /// The window's frames, once its last band is there.
    pub(super) fn push(&mut self, band: Band) -> AuthorResult<Option<Rgb8FrameChunk>> {
        if self.window >= self.slice.window_end {
            return Err(tiled_err("frames", format!("rank {} got more than its windows up to {}", self.slice.rank, self.slice.window_end)));
        }
        if band.shape.len() != 5 || band.shape[..2] != [1, 3] {
            return Err(tiled_err("frames", format!("a decoded clip is [1, 3, frames, height, width], not {:?}", band.shape)));
        }
        let (chunk, padding, overlap) = (self.plan.chunk_num_frames, self.plan.frame_pre_padding, self.plan.frame_overlap);
        let made = band.shape[2];
        let last = band.top + band.rows() == self.height;
        if chunk.min(made) > padding {
            let own = band.frames(padding, chunk.min(made) - padding)?;
            let count = own.shape[2].min(self.plan.output_frames.saturating_sub(self.window * self.adds));
            if self.slice.rank > 0 && self.window == self.slice.window_start && self.blends && overlap > 0 {
                let head = overlap.min(own.shape[2]);
                if count > 0 {
                    self.head.place(own.frames(0, head)?, self.height);
                }
                if count > head {
                    self.show(&own.frames(head, count - head)?)?;
                }
            } else {
                let own = match self.before.pop_front() {
                    Some(before) => {
                        let (values, shape) = blend_f32(&before.values, &before.shape, &own.values, &own.shape, overlap, -3).map_err(|e| tiled_err("blend in time", e))?;
                        Band { top: own.top, values, shape }
                    }
                    None => own,
                };
                match count {
                    0 => {}
                    all if all == own.shape[2] => self.show(&own)?,
                    some => self.show(&own.frames(0, some)?)?,
                }
            }
        }
        if self.plan.token_drop > 0 && made.min(2 * chunk) > chunk + padding {
            self.after.push_back(band.frames(chunk + padding, made.min(2 * chunk) - chunk - padding)?);
        }
        if !last {
            return Ok(None);
        }
        self.window += 1;
        self.before = std::mem::take(&mut self.after);
        Ok(self.shown(band.shape[4]))
    }

    /// Once all windows are through: what this one left to blend with, as the last frames or for the next rank.
    pub(super) fn finish(mut self) -> AuthorResult<LastFrames> {
        if self.window != self.slice.window_end {
            return Err(tiled_err("frames", format!("rank {} ended at window {} of {}", self.slice.rank, self.window, self.slice.window_end)));
        }
        let (before, windows) = (std::mem::take(&mut self.before), self.plan.windows.len());
        let (mut frames, mut tail) = (None, Whole::default());
        let left = self.plan.output_frames.saturating_sub(self.slice.window_end * self.adds);
        if let Some(width) = before.front().map(|band| band.shape[4]).filter(|_| left > 0) {
            if self.slice.window_end == windows {
                for band in &before {
                    self.show(&band.frames(0, band.shape[2].min(left))?)?;
                }
                frames = self.shown(width);
            } else if self.blends && self.plan.frame_overlap > 0 {
                before.into_iter().for_each(|band| tail.place(band, self.height));
            }
        }
        Ok(LastFrames { head: self.head.done(), frames, tail: tail.done() })
    }

    /// Writes a band's frames as bytes to their places.
    fn show(&mut self, band: &Band) -> AuthorResult<()> {
        let (count, rows, width) = (band.shape[2], band.rows(), band.shape[4]);
        let bytes = denormalize_ncthw_to_rgb8_frames(&band.values, count, rows, width, self.pixel_mean, self.pixel_std).map_err(|e| tiled_err("frames as bytes", e))?;
        let (row, frame) = (width * 3, self.height * width * 3);
        self.frames.resize(count * frame, 0);
        for (whole, band_of) in self.frames.chunks_exact_mut(frame).zip(bytes.chunks_exact(rows * row)) {
            whole[band.top * row..][..rows * row].copy_from_slice(band_of);
        }
        Ok(())
    }

    fn shown(&mut self, width: usize) -> Option<Rgb8FrameChunk> {
        let data = std::mem::take(&mut self.frames);
        let num_frames = data.len() / (self.height * width * 3);
        (num_frames > 0).then_some(Rgb8FrameChunk { num_frames, height: self.height, width, data })
    }
}
