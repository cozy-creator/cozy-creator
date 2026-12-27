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
    CausalTemporalDecodePlan, Rgb8FrameChunk, TileGridPlan, TileNumbers, TileRow, blend_f32, denormalize_ncthw_to_rgb8_frames, slice_axis_f32,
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
    pub(super) fn place(&mut self, band: &Band, height: usize) {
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
pub(super) struct TileRows {
    grid: TileGridPlan,
    mode: SpatialBlendMode,
    /// How many pictures or clips of a batch lie in each tile.
    batch: usize,
    /// The row of tiles that comes now.
    at: usize,
    row: Vec<u8>,
    above: Vec<u8>,
    /// For the modes that add up weighted tiles: from this row of tiles' first row of pixels, as high as a tile.
    sum: Vec<f32>,
    weight: Vec<f32>,
}

impl TileRows {
    pub(super) fn new(grid: TileGridPlan, mode: SpatialBlendMode, batch: usize) -> Self {
        Self { grid, mode, batch, at: 0, row: Vec::new(), above: Vec::new(), sum: Vec::new(), weight: Vec::new() }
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
        let columns = self.grid.num_cols();
        let tile_bytes = bytes.len() / count;
        for tiles in bytes.chunks_exact(tile_bytes) {
            if self.row.is_empty() {
                self.row.reserve_exact(columns * tile_bytes);
            }
            self.row.extend_from_slice(tiles);
            if self.row.len() == columns * tile_bytes {
                done(self.finish_row(numbers, &one)?)?;
            }
        }
        Ok(())
    }

    fn finish_row(&mut self, numbers: TileNumbers, one: &[usize]) -> AuthorResult<Band> {
        let (starts, rows) = (&self.grid.y.starts, self.grid.num_rows());
        let (r, last) = (self.at, self.at + 1 == rows);
        let (height, width) = (one[one.len() - 2], self.grid.x.starts.last().unwrap_or(&0) + one[one.len() - 1]);
        let top = starts[r];
        let shown = if last { height } else { starts[r + 1] - top };
        let planes = one[..one.len() - 2].iter().product();
        let row = TileRow {
            tiles: &self.row,
            numbers,
            planes,
            tile: (height, one[one.len() - 1]),
            above: r.checked_sub(1).map(|up| (self.above.as_slice(), self.grid.y.overlaps[up])),
            below: height - shown,
            width_overlaps: &self.grid.x.overlaps,
        };
        let values = match self.mode {
            SpatialBlendMode::EndpointRamp => row.stitch().map_err(|e| tiled_err("row of tiles", e))?,
            _ => {
                self.sum.resize(planes * height * width, 0.0);
                self.weight.resize(height * width, 0.0);
                add_up(&row, &self.grid, self.mode, r, width, (&mut self.sum[..], &mut self.weight[..]))?;
                take_rows((&mut self.sum[..], &mut self.weight[..]), height, shown, width)
            }
        };
        if last {
            (self.sum, self.weight) = (Vec::new(), Vec::new());
        }
        // The row above isn't needed any more, and its memory serves the next one.
        std::mem::swap(&mut self.above, &mut self.row);
        self.row.clear();
        self.at = if last { 0 } else { r + 1 };
        let mut shape = one.to_vec();
        let rank = shape.len();
        (shape[rank - 2], shape[rank - 1]) = (shown, width);
        Ok(Band { top, values, shape })
    }
}

/// Adds the tiles of row `r`, each times its weights, to `sum` and the weights to `weight`. [`SpatialBlendMode::HaloCrop`] puts the inner
/// part of each tile there instead, with a weight of one.
fn add_up(row: &TileRow<'_>, grid: &TileGridPlan, mode: SpatialBlendMode, r: usize, width: usize, (sum, weight): (&mut [f32], &mut [f32])) -> AuthorResult<()> {
    let (height, tile_width) = row.tile;
    let plane = height * tile_width;
    let ramps = |overlaps: &[usize], at: usize, len: usize| {
        let before = at.checked_sub(1).map_or(0, |up| overlaps[up]);
        let after = overlaps.get(at).copied().unwrap_or(0);
        feather_1d(len, before, after, mode == SpatialBlendMode::CosineFeather)
    };
    for (c, tile) in row.tiles.chunks_exact(row.planes * plane * row.numbers.bytes()).enumerate() {
        let (tile, left) = (row.numbers.read(tile), grid.x.starts[c]);
        if mode == SpatialBlendMode::HaloCrop {
            let (top, bottom) = halo_crop_bounds(r, grid.num_rows(), height, &grid.y.overlaps)?;
            let (from, to) = halo_crop_bounds(c, grid.num_cols(), tile_width, &grid.x.overlaps)?;
            sum.par_chunks_mut(height * width).zip(tile.par_chunks(plane)).for_each(|(sum, tile)| {
                for y in top..bottom {
                    sum[y * width + left + from..y * width + left + to].copy_from_slice(&tile[y * tile_width + from..y * tile_width + to]);
                }
            });
            weight.fill(1.0);
            continue;
        }
        let (down, across) = (ramps(&grid.y.overlaps, r, height), ramps(&grid.x.overlaps, c, tile_width));
        sum.par_chunks_mut(height * width).zip(tile.par_chunks(plane)).for_each(|(sum, tile)| {
            for (y, (tile, &a)) in tile.chunks_exact(tile_width).zip(&down).enumerate() {
                let sum = &mut sum[y * width + left..][..tile_width];
                sum.iter_mut().zip(tile).zip(&across).for_each(|((sum, value), b)| *sum += value * (a * b));
            }
        });
        for (y, &a) in down.iter().enumerate() {
            let weight = &mut weight[y * width + left..][..tile_width];
            weight.iter_mut().zip(&across).for_each(|(weight, b)| *weight += a * b);
        }
    }
    Ok(())
}

/// The first `shown` rows of the sum over their weights, and the rows after them to the top for the next row of tiles.
fn take_rows((sum, weight): (&mut [f32], &mut [f32]), height: usize, shown: usize, width: usize) -> Vec<f32> {
    let (taken, all) = (shown * width, height * width);
    let mut values = vec![0.0_f32; sum.len() / all * taken];
    values.par_chunks_mut(taken).zip(sum.par_chunks_mut(all)).for_each(|(values, sum)| {
        values.iter_mut().zip(&*sum).zip(&*weight).for_each(|((value, sum), weight)| *value = sum / weight.max(1e-8));
        sum.copy_within(taken.., 0);
        sum[all - taken..].fill(0.0);
    });
    weight.copy_within(taken.., 0);
    weight[all - taken..].fill(0.0);
    values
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
                    self.head.place(&own.frames(0, head)?, self.height);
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
                before.iter().for_each(|band| tail.place(band, self.height));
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
