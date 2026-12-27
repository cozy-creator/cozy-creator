//! Model-agnostic distributed tiled VAE decoding, spatial overlap stitching, VRAM probing,
//! and gang-coordinated OOM step-down retry (`cr-564`, Owner decision 2026-12-24).
//!
//! - **Layer 1 ([`decode_spatial_tiled_with_oom_retry`])**: Single-clip / single-rank 2D spatial
//!   tiling over 4D (`[B, C, H, W]`) or 5D (`[B, C, T, H, W]`) latents with four overlap modes
//!   ([`SpatialBlendMode`]), VRAM probing ([`probe_and_prepare_vram`]), and automatic OOM
//!   batch-size / tile-size halving retry ([`TiledVaePlan::step_down_on_oom`]).
//! - **Layer 2 ([`decode_tiled_distributed`])**: Unified symmetric single-GPU & multi-GPU
//!   sliding-window temporal + spatial tiled VAE decode called identically by rank 0 and every
//!   follower rank: `Distributed::all_true` readiness + collective OOM agreement, single-shot
//!   `Distributed::broadcast_plan`, `Drop`-safe background Rayon stitching bounded by
//!   `with_bounded_media_pool`, and direct P2P `send_bytes` / `recv_bytes` (`<= 64 MiB` chunks).

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, SyncSender};
use std::thread::JoinHandle;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use strassen::author::tile::log_tile_step_down;
use strassen::prelude::*;
use strassen::{Memory, OutOfMemory, ShortAt, Shortage};
use strassen_media::fit::DeliveredFrameSlicer;
use strassen_media::mux::{
    Mp4StreamWriter, Mp4StreamWriterConfig, Mp4WriteSummary, ffmpeg_available,
};
use strassen_media::tiling::{
    AxisTilePlan, CausalTemporalDecodePlan, CausalTemporalEncodePlan, Rgb8FrameChunk, TileGridPlan,
    blend_f32, concat_axis_f32, denormalize_ncthw_to_rgb8_frames, pad_temporal_latents_f32,
    slice_axis_f32, stitch_batched_tiles_16bit_to_ncthw_f32, stitch_tiles_f32,
    with_bounded_media_pool,
};

/// Upper bound on per-transfer staging bytes during multi-GPU temporal P2P gather (`64 MiB`).
const TILED_VAE_GATHER_CHUNK_BYTES: usize = 64 * 1024 * 1024;
/// Default headroom (`2 GiB`) above working-set estimate required to skip pre-decode `ReleaseEphemera`.
pub const DEFAULT_RETAIN_EPHEMERA_HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Default free VRAM threshold (`1 GiB`) below which `ReleaseEphemera` runs before P2P gather.
pub const DEFAULT_GATHER_EPHEMERA_HEADROOM_BYTES: u64 = 1024 * 1024 * 1024;

#[inline]
fn tiled_err(op: &str, detail: impl std::fmt::Display) -> AuthorError {
    AuthorError::InvalidOp { op: format!("tiled_vae::{op}"), detail: detail.to_string() }
}

#[inline]
fn is_cancelled_error(err: &AuthorError) -> bool {
    matches!(
        err,
        AuthorError::Cancelled
            | AuthorError::Exec(strassen::exec::ExecError::Cancelled)
            | AuthorError::Strassen(strassen::Error::Cancelled)
    )
}

/// Returns `true` when free VRAM is below `required_bytes + headroom_bytes` (including `0` under
/// an active VRAM cap), signalling that `MemoryPhase::ReleaseEphemera` should run.
#[inline]
const fn should_release_ephemera_for_vram(
    free_vram: u64,
    required_bytes: u64,
    headroom_bytes: u64,
) -> bool {
    free_vram < required_bytes.saturating_add(headroom_bytes)
}

/// Spatial tile overlap reconciliation strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpatialBlendMode {
    /// Aligned round-robin overlaps with endpoint linear crossfade (zero-copy 16-bit Rayon path).
    EndpointRamp,
    /// Separable 2D linear feather weights accumulated and normalized by weight sum.
    FeatherAccum,
    /// Separable 2D raised-cosine (`0.5 * (1 - cos(pi * (i + 0.5) / ov))`) feather weights.
    CosineFeather,
    /// Hard halo crop discarding `overlap / 2` border pixels on interior edges (0 blend cost).
    HaloCrop,
}

/// Deterministic VRAM probe, ephemera-retention, and OOM step-down policy for tiled VAE decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TiledVaeOomPolicy {
    pub full_batch_working_set_bytes: u64,
    pub min_free_vram_bytes: u64,
    pub retain_ephemera_headroom_bytes: u64,
    pub gather_ephemera_headroom_bytes: u64,
    pub min_tile_batch: usize,
    /// Allow halving `tile_size_px` once `tile_batch_size <= min_tile_batch` (`false` for
    /// fixed-window ViT VAEs; `true` for convolutional VAEs).
    pub allow_tile_halving: bool,
    pub min_tile_px: usize,
    pub max_retries: usize,
    /// Local-only hint (`#[serde(skip)]`) set when the caller already ran
    /// [`probe_and_prepare_vram`] on this rank before entering Layer 1 / Layer 2. Omitted on wire
    /// broadcast so followers always run their own initial probe once.
    #[serde(skip)]
    pub vram_already_prepared: bool,
}

impl Default for TiledVaeOomPolicy {
    fn default() -> Self {
        Self {
            full_batch_working_set_bytes: 0,
            min_free_vram_bytes: 0,
            retain_ephemera_headroom_bytes: 0,
            gather_ephemera_headroom_bytes: DEFAULT_GATHER_EPHEMERA_HEADROOM_BYTES,
            min_tile_batch: 1,
            allow_tile_halving: false,
            min_tile_px: 0,
            max_retries: 1,
            vram_already_prepared: false,
        }
    }
}

/// Probe VRAM via `Inspect`, trigger `ReleaseEphemera` only when tight relative to
/// `full_batch_working_set_bytes`, and escalate to aggressive `PreDecode` only when `< min_free_vram_bytes`.
pub fn probe_and_prepare_vram(req: &mut Request<'_>, oom: &TiledVaeOomPolicy) -> u64 {
    let snap = req.memory_phase(MemoryPhase::Inspect);
    if snap.vram_budget_bytes == 0 && snap.free_vram_bytes == 0 {
        return 0;
    }
    let mut free_vram = snap.free_vram_bytes;
    let retain_req = oom.full_batch_working_set_bytes.max(oom.min_free_vram_bytes);
    if oom.retain_ephemera_headroom_bytes > 0
        && should_release_ephemera_for_vram(free_vram, retain_req, oom.retain_ephemera_headroom_bytes)
    {
        free_vram = req.memory_phase(MemoryPhase::ReleaseEphemera).free_vram_bytes;
    }
    if oom.min_free_vram_bytes > 0 && free_vram < oom.min_free_vram_bytes {
        free_vram = req
            .memory_phase(MemoryPhase::PreDecode {
                min_free_bytes: oom.min_free_vram_bytes,
                aggressive: true,
            })
            .free_vram_bytes;
    }
    free_vram
}

/// Model-agnostic spatial + optional sliding-temporal VAE decode geometry plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TiledVaePlan {
    pub pix_h: usize,
    pub pix_w: usize,
    pub out_channels: usize,
    pub spatial_ratio: usize,
    /// `None` = single untiled decode; `Some(px)` = 2D spatial tile size in pixels.
    pub tile_size_px: Option<usize>,
    pub min_overlap_px: usize,
    pub blend_mode: SpatialBlendMode,
    pub tile_batch_size: usize,
    pub temporal: Option<CausalTemporalDecodePlan>,
    pub pixel_mean: [f32; 3],
    pub pixel_std: [f32; 3],
}

impl TiledVaePlan {
    /// Balance multi-chunk splits evenly (`tiles.div_ceil(tiles.div_ceil(cap))`) so every chunk
    /// shares ONE graph shape and ONE CUDA Graph capture.
    #[inline]
    pub fn balanced_tile_batch(num_tiles: usize, max_batch: usize) -> usize {
        let tiles = num_tiles.max(1);
        let cap = max_batch.max(1).min(tiles);
        tiles.div_ceil(tiles.div_ceil(cap)).min(cap).max(1)
    }

    /// Build the 2D [`TileGridPlan`] for this plan, returning `Ok(None)` when untiled or `1×1`.
    pub fn spatial_grid(&self) -> AuthorResult<Option<TileGridPlan>> {
        let Some(tile_px) = self.tile_size_px else { return Ok(None) };
        if self.spatial_ratio == 0 {
            return Err(tiled_err("spatial_grid", "spatial_ratio must be positive"));
        }
        if self.pix_h <= tile_px && self.pix_w <= tile_px {
            return Ok(None);
        }
        let grid = TileGridPlan::build(
            self.pix_h,
            self.pix_w,
            tile_px,
            self.min_overlap_px,
            self.spatial_ratio,
        )
        .map_err(|e| tiled_err("spatial_grid", e))?;
        Ok((grid.num_tiles() > 1).then_some(grid))
    }

    pub fn num_tiles(&self) -> usize {
        self.spatial_grid().ok().flatten().map_or(1, |g| g.num_tiles())
    }

    fn tiles(&self) -> (usize, Option<usize>) {
        (self.tile_batch_size, self.tile_size_px)
    }

    /// Compute the next smaller plan on a typed VRAM OOM: clamps `tile_batch_size` to the actual
    /// executed balanced batch for the current tile grid before halving toward
    /// `policy.min_tile_batch` (preventing no-op halvings when `tile_batch_size > num_tiles`),
    /// then halves `tile_size_px` snapped down to `spatial_ratio` if `policy.allow_tile_halving`
    /// is enabled. Returns `None` at the floor.
    pub fn step_down_on_oom(&self, policy: &TiledVaeOomPolicy) -> Option<Self> {
        let num_tiles = self.num_tiles();
        let min_batch = policy.min_tile_batch.max(1);
        let eff_cur = Self::balanced_tile_batch(num_tiles, self.tile_batch_size);
        if eff_cur > min_batch {
            let next_batch = (eff_cur / 2).max(min_batch);
            if next_batch < eff_cur {
                return Some(Self { tile_batch_size: next_batch, ..self.clone() });
            }
        }
        if !policy.allow_tile_halving {
            return None;
        }
        let ratio = self.spatial_ratio.max(1);
        let floor_px = policy.min_tile_px.max(ratio.saturating_mul(2)).div_ceil(ratio).saturating_mul(ratio);
        let cur_tile_px = self.tile_size_px.unwrap_or_else(|| self.pix_h.max(self.pix_w));
        if cur_tile_px <= floor_px {
            return None;
        }
        let next_tile_px = (((cur_tile_px / 2).max(floor_px) / ratio) * ratio).max(floor_px);
        if next_tile_px >= cur_tile_px {
            return None;
        }
        let max_ov = ((next_tile_px / 2) / ratio) * ratio;
        let next_overlap_px = if self.min_overlap_px < next_tile_px && self.min_overlap_px.is_multiple_of(ratio) {
            self.min_overlap_px.min(max_ov)
        } else {
            max_ov
        };
        Some(Self {
            tile_size_px: Some(next_tile_px),
            min_overlap_px: next_overlap_px,
            tile_batch_size: min_batch,
            ..self.clone()
        })
    }
}

// ============================================================================
// 1. Spatial Feathering, Halo Cropping & Host Tile Stitching
// ============================================================================

/// 1D interior-edge feather weights (`cosine = false`: linear `(i+0.5)/ov`; `cosine = true`:
/// raised cosine `0.5 * (1 - cos(pi * (i+0.5)/ov))`), strictly positive and partition-of-unity.
pub fn feather_1d(len: usize, left_overlap: usize, right_overlap: usize, cosine: bool) -> Vec<f32> {
    let mut w = vec![1.0_f32; len];
    let half = len / 2;
    let ramp = |i: usize, ov: usize| {
        let t = (i as f32 + 0.5) / (ov as f32);
        if cosine { 0.5 * (1.0 - (std::f32::consts::PI * t).cos()) } else { t }
    };
    let (lov, rov) = (left_overlap.min(half), right_overlap.min(half));
    for (i, slot) in w.iter_mut().take(lov).enumerate() {
        *slot = ramp(i, lov);
    }
    for i in 0..rov {
        w[len - 1 - i] = w[len - 1 - i].min(ramp(i, rov));
    }
    w
}

fn halo_crop_bounds(idx: usize, count: usize, len: usize, overlaps: &[usize]) -> AuthorResult<(usize, usize)> {
    let lo = if idx > 0 { overlaps[idx - 1] - overlaps[idx - 1] / 2 } else { 0 };
    let hi = if idx + 1 < count { overlaps[idx] / 2 } else { 0 };
    if lo + hi >= len {
        return Err(tiled_err("halo_crop", format!("crops ({lo} + {hi}) >= tile len {len}")));
    }
    Ok((lo, len - hi))
}

struct SpatialTileAccumulator {
    grid: TileGridPlan,
    blend_mode: SpatialBlendMode,
    pix_w: usize,
    out_hw: usize,
    planes: usize,
    plane_sh: Vec<usize>,
    out_sh: Vec<usize>,
    out: Vec<f32>,
    weight_acc: Vec<f32>,
}

impl SpatialTileAccumulator {
    fn new(grid: TileGridPlan, blend_mode: SpatialBlendMode, first_sh: &[usize]) -> AuthorResult<Self> {
        let ndim = first_sh.len();
        if ndim < 3 {
            return Err(tiled_err("stitch", format!("expected rank >= 3, got {first_sh:?}")));
        }
        let (&yl, &ylen) = (
            grid.y.starts.last().ok_or_else(|| tiled_err("stitch", "empty Y axis"))?,
            grid.y.lengths.last().ok_or_else(|| tiled_err("stitch", "empty Y axis"))?,
        );
        let (&xl, &xlen) = (
            grid.x.starts.last().ok_or_else(|| tiled_err("stitch", "empty X axis"))?,
            grid.x.lengths.last().ok_or_else(|| tiled_err("stitch", "empty X axis"))?,
        );
        let (pix_h, pix_w) = (yl + ylen, xl + xlen);
        let out_hw = pix_h * pix_w;
        let plane_sh = first_sh[..ndim - 2].to_vec();
        let planes: usize = plane_sh.iter().copied().product();
        let mut out_sh = first_sh.to_vec();
        out_sh[ndim - 2] = pix_h;
        out_sh[ndim - 1] = pix_w;
        let weight_acc = if blend_mode == SpatialBlendMode::HaloCrop { Vec::new() } else { vec![0.0_f32; out_hw] };
        Ok(Self { grid, blend_mode, pix_w, out_hw, planes, plane_sh, out_sh, out: vec![0.0_f32; planes * out_hw], weight_acc })
    }

    fn push_tile(&mut self, r: usize, c: usize, buf: &[f32], sh: &[usize]) -> AuthorResult<()> {
        let (ys, th) = (self.grid.y.starts[r], self.grid.y.lengths[r]);
        let (xs, tw) = (self.grid.x.starts[c], self.grid.x.lengths[c]);
        let ndim = sh.len();
        if ndim != self.out_sh.len() || sh[..ndim - 2] != self.plane_sh || sh[ndim - 2] != th || sh[ndim - 1] != tw {
            return Err(tiled_err("stitch", format!("tile ({r},{c}) shape {sh:?} != expected [.., {th}, {tw}]")));
        }
        let tile_hw = th * tw;
        if self.blend_mode == SpatialBlendMode::HaloCrop {
            let (ylo, yhi) = halo_crop_bounds(r, self.grid.num_rows(), th, &self.grid.y.overlaps)?;
            let (xlo, xhi) = halo_crop_bounds(c, self.grid.num_cols(), tw, &self.grid.x.overlaps)?;
            let keep_w = xhi - xlo;
            for p in 0..self.planes {
                let (ps, pd) = (p * tile_hw, p * self.out_hw);
                for ly in ylo..yhi {
                    let src = ps + ly * tw + xlo;
                    let dst = pd + (ys + ly) * self.pix_w + (xs + xlo);
                    self.out[dst..dst + keep_w].copy_from_slice(&buf[src..src + keep_w]);
                }
            }
            return Ok(());
        }
        let cosine = self.blend_mode == SpatialBlendMode::CosineFeather;
        let wy = feather_1d(th, if r > 0 { self.grid.y.overlaps[r - 1] } else { 0 }, if r + 1 < self.grid.num_rows() { self.grid.y.overlaps[r] } else { 0 }, cosine);
        let wx = feather_1d(tw, if c > 0 { self.grid.x.overlaps[c - 1] } else { 0 }, if c + 1 < self.grid.num_cols() { self.grid.x.overlaps[c] } else { 0 }, cosine);
        for p in 0..self.planes {
            let (ps, pd) = (p * tile_hw, p * self.out_hw);
            for (dy, &wy_v) in wy.iter().enumerate() {
                let (sr, dr) = (ps + dy * tw, pd + (ys + dy) * self.pix_w + xs);
                for (dx, &wx_v) in wx.iter().enumerate() {
                    self.out[dr + dx] += buf[sr + dx] * (wy_v * wx_v);
                }
            }
        }
        for (dy, &wy_v) in wy.iter().enumerate() {
            let dr = (ys + dy) * self.pix_w + xs;
            for (dx, &wx_v) in wx.iter().enumerate() {
                self.weight_acc[dr + dx] += wy_v * wx_v;
            }
        }
        Ok(())
    }

    fn finish(mut self) -> (Vec<f32>, Vec<usize>) {
        if self.blend_mode != SpatialBlendMode::HaloCrop {
            for p in 0..self.planes {
                let base = p * self.out_hw;
                for px in 0..self.out_hw {
                    self.out[base + px] /= self.weight_acc[px].max(1e-8);
                }
            }
        }
        (self.out, self.out_sh)
    }
}

/// Stitch a batched `[num_rows * num_cols, ...]` [`HostTensor`] tile grid into `[1, ...]` `f32`
/// using `EndpointRamp` (zero-copy Rayon 16-bit fast path for `BF16`/`FP16`), `FeatherAccum`,
/// `CosineFeather`, or `HaloCrop`.
pub fn stitch_host_tiles(
    out_h: &HostTensor,
    grid: &TileGridPlan,
    blend_mode: SpatialBlendMode,
) -> AuthorResult<(Vec<f32>, Vec<usize>)> {
    let (num_rows, num_cols) = (grid.num_rows(), grid.num_cols());
    if blend_mode == SpatialBlendMode::EndpointRamp {
        if matches!(out_h.dtype(), DType::Bf16 | DType::Fp16) {
            return stitch_batched_tiles_16bit_to_ncthw_f32(
                out_h.bytes(),
                out_h.dtype() == DType::Fp16,
                out_h.shape(),
                num_rows,
                num_cols,
                &grid.y.overlaps,
                &grid.x.overlaps,
            )
            .map_err(|e| tiled_err("stitch_host_tiles", e));
        }
        let (out_f32, out_sh) = (out_h.to_f32()?, out_h.shape().to_vec());
        let mut rows = Vec::with_capacity(num_rows);
        for r in 0..num_rows {
            let mut row = Vec::with_capacity(num_cols);
            for c in 0..num_cols {
                row.push(slice_axis_f32(&out_f32, &out_sh, 0, r * num_cols + c, 1).map_err(|e| tiled_err("stitch_host_tiles", e))?);
            }
            rows.push(row);
        }
        return stitch_tiles_f32(&rows, &grid.y.overlaps, &grid.x.overlaps).map_err(|e| tiled_err("stitch_host_tiles", e));
    }

    let (out_f32, out_sh) = (out_h.to_f32()?, out_h.shape());
    if out_sh.first().copied() != Some(num_rows * num_cols) {
        return Err(tiled_err("stitch_host_tiles", format!("batched shape {out_sh:?} != {num_rows}x{num_cols}")));
    }
    let mut single_sh = out_sh.to_vec();
    single_sh[0] = 1;
    let tile_elems: usize = single_sh.iter().copied().product();
    let mut acc = SpatialTileAccumulator::new(grid.clone(), blend_mode, &single_sh)?;
    for r in 0..num_rows {
        for c in 0..num_cols {
            let i = r * num_cols + c;
            acc.push_tile(r, c, &out_f32[i * tile_elems..(i + 1) * tile_elems], &single_sh)?;
        }
    }
    Ok(acc.finish())
}

// ============================================================================
// 2. Chunked Tile-Batch Runner & Layer-1 Spatial Tiled Decode with OOM Retry
// ============================================================================

async fn run_chunked_tile_batch_host<'r, S, F>(
    req: &mut Request<'r>,
    tiles_f32: &[f32],
    tile_shape: &[usize],
    max_batch: usize,
    state: &mut S,
    decode_tile_batch: &mut F,
) -> AuthorResult<HostTensor>
where
    F: AsyncFnMut(&mut Request<'r>, &mut S, &[f32], &[usize]) -> AuthorResult<HostTensor>,
{
    let tiles = tile_shape[0];
    let eff_batch = TiledVaePlan::balanced_tile_batch(tiles, max_batch);
    if tiles <= eff_batch {
        req.check_cancelled()?;
        return decode_tile_batch(req, state, tiles_f32, tile_shape).await;
    }

    let (mut raw_bytes, mut raw_sh, mut raw_dt) = (Vec::<u8>::new(), None::<Vec<usize>>, None::<DType>);
    let (mut chunks, mut uniform_raw, mut start) = (Vec::<(Vec<f32>, Vec<usize>)>::new(), true, 0usize);
    while start < tiles {
        req.check_cancelled()?;
        let len = (tiles - start).min(eff_batch);
        let (sub_buf, sub_sh) = slice_axis_f32(tiles_f32, tile_shape, 0, start, len).map_err(|e| tiled_err("slice_chunk", e))?;
        let host = decode_tile_batch(req, state, &sub_buf, &sub_sh).await?;
        let hdt = host.dtype();
        if uniform_raw && matches!(hdt, DType::Bf16 | DType::Fp16) && raw_dt.is_none_or(|p| p == hdt) {
            if raw_dt.is_none() {
                let per_tile_bytes = host.bytes().len() / host.shape()[0].max(1);
                raw_bytes.reserve(per_tile_bytes.saturating_mul(tiles));
            }
            raw_dt = Some(hdt);
            raw_bytes.extend_from_slice(host.bytes());
            match &mut raw_sh {
                Some(sh) => sh[0] += host.shape()[0],
                None => raw_sh = Some(host.shape().to_vec()),
            }
        } else {
            if uniform_raw && let (Some(sh), Some(dt)) = (raw_sh.take(), raw_dt.take()) {
                let prev = HostTensor::from_raw(TensorDesc::contiguous(sh, dt), std::mem::take(&mut raw_bytes))?;
                let psh = prev.shape().to_vec();
                chunks.push((prev.to_f32()?, psh));
            }
            uniform_raw = false;
            let sh = host.shape().to_vec();
            chunks.push((host.to_f32()?, sh));
        }
        start += len;
    }
    if uniform_raw && let (Some(sh), Some(dt)) = (raw_sh, raw_dt) {
        return HostTensor::from_raw(TensorDesc::contiguous(sh, dt), raw_bytes);
    }
    let refs: Vec<(&[f32], &[usize])> = chunks.iter().map(|(d, s)| (d.as_slice(), s.as_slice())).collect();
    let (cat_f32, cat_sh) = concat_axis_f32(&refs, 0).map_err(|e| tiled_err("concat_chunks", e))?;
    HostTensor::from_f32(&cat_f32, cat_sh)
}

fn stitch_decoded_tile_list(
    decoded: &[(Vec<f32>, Vec<usize>)],
    grid: &TileGridPlan,
    blend_mode: SpatialBlendMode,
) -> AuthorResult<(Vec<f32>, Vec<usize>)> {
    let (nr, nc) = (grid.num_rows(), grid.num_cols());
    if blend_mode == SpatialBlendMode::EndpointRamp {
        let rows: Vec<_> = (0..nr).map(|r| decoded[r * nc..(r + 1) * nc].to_vec()).collect();
        return stitch_tiles_f32(&rows, &grid.y.overlaps, &grid.x.overlaps).map_err(|e| tiled_err("stitch_tiles", e));
    }
    let mut acc = SpatialTileAccumulator::new(grid.clone(), blend_mode, &decoded[0].1)?;
    for r in 0..nr {
        for c in 0..nc {
            let (d, s) = &decoded[r * nc + c];
            acc.push_tile(r, c, d, s)?;
        }
    }
    Ok(acc.finish())
}

async fn decode_spatial_clip_f32<'r, S, F>(
    req: &mut Request<'r>,
    plan: &TiledVaePlan,
    z_f32: &[f32],
    shape: &[usize],
    state: &mut S,
    decode_tile_batch: &mut F,
) -> AuthorResult<(Vec<f32>, Vec<usize>)>
where
    F: AsyncFnMut(&mut Request<'r>, &mut S, &[f32], &[usize]) -> AuthorResult<HostTensor>,
{
    let Some(grid) = plan.spatial_grid()? else {
        let h = run_chunked_tile_batch_host(req, z_f32, shape, plan.tile_batch_size, state, decode_tile_batch).await?;
        let sh = h.shape().to_vec();
        return Ok((h.to_f32()?, sh));
    };

    let world_size = req.distributed().rank().world_size.max(1);
    let (batch, ratio) = (shape[0], plan.spatial_ratio);
    let (num_rows, num_cols) = (grid.num_rows(), grid.num_cols());

    // Stream tile-by-tile into accumulator when `tile_batch_size <= 1` and feather/halo blending
    // so 4K convolutional VAEs (e.g. SeedVR2) never hold all decoded tiles in host RAM at once.
    if batch == 1 && plan.tile_batch_size <= 1 && plan.blend_mode != SpatialBlendMode::EndpointRamp {
        let mut acc: Option<SpatialTileAccumulator> = None;
        for r in 0..num_rows {
            let (ys, yl) = (grid.y.starts[r], grid.y.lengths[r]);
            for c in 0..num_cols {
                req.check_cancelled()?;
                let (xs, xl) = (grid.x.starts[c], grid.x.lengths[c]);
                let (zt, zsh) = with_bounded_media_pool(world_size, || {
                    let (yt, ysh) = slice_axis_f32(z_f32, shape, -2, ys / ratio, yl / ratio)?;
                    slice_axis_f32(&yt, &ysh, -1, xs / ratio, xl / ratio)
                })
                .map_err(|e| tiled_err("slice_tile", e))?;
                let h = decode_tile_batch(req, state, &zt, &zsh).await?;
                let (sh, f32s) = (h.shape().to_vec(), h.to_f32()?);
                let a = match acc.as_mut() {
                    Some(a) => a,
                    None => acc.insert(SpatialTileAccumulator::new(grid.clone(), plan.blend_mode, &sh)?),
                };
                a.push_tile(r, c, &f32s, &sh)?;
            }
        }
        return Ok(acc.expect("grid has >= 2 tiles").finish());
    }

    let flat_tiles = with_bounded_media_pool(world_size, || {
        let mut tiles = Vec::with_capacity(grid.num_tiles());
        for (&ys, &yl) in grid.y.starts.iter().zip(&grid.y.lengths) {
            for (&xs, &xl) in grid.x.starts.iter().zip(&grid.x.lengths) {
                let (yt, ysh) = slice_axis_f32(z_f32, shape, -2, ys / ratio, yl / ratio)?;
                tiles.push(slice_axis_f32(&yt, &ysh, -1, xs / ratio, xl / ratio)?);
            }
        }
        Ok::<_, strassen_media::MediaError>(tiles)
    })
    .map_err(|e| tiled_err("slice_tiles", e))?;

    if grid.all_tiles_same_size() {
        let (batched, bsh) = with_bounded_media_pool(world_size, || {
            let refs: Vec<(&[f32], &[usize])> = flat_tiles.iter().map(|(d, s)| (d.as_slice(), s.as_slice())).collect();
            concat_axis_f32(&refs, 0)
        })
        .map_err(|e| tiled_err("concat_tiles", e))?;
        let out_h = run_chunked_tile_batch_host(req, &batched, &bsh, plan.tile_batch_size, state, decode_tile_batch).await?;
        return with_bounded_media_pool(world_size, || {
            if batch == 1 {
                stitch_host_tiles(&out_h, &grid, plan.blend_mode)
            } else {
                let (out_f32, out_sh) = (out_h.to_f32()?, out_h.shape().to_vec());
                let split: AuthorResult<Vec<_>> = (0..flat_tiles.len())
                    .map(|i| slice_axis_f32(&out_f32, &out_sh, 0, i * batch, batch).map_err(|e| tiled_err("split_tiles", e)))
                    .collect();
                stitch_decoded_tile_list(&split?, &grid, plan.blend_mode)
            }
        });
    }

    let mut decoded = Vec::with_capacity(flat_tiles.len());
    for (td, ts) in &flat_tiles {
        let h = run_chunked_tile_batch_host(req, td, ts, plan.tile_batch_size, state, decode_tile_batch).await?;
        let sh = h.shape().to_vec();
        decoded.push((h.to_f32()?, sh));
    }
    with_bounded_media_pool(world_size, || stitch_decoded_tile_list(&decoded, &grid, plan.blend_mode))
}

/// Layer 1: Single-clip / single-rank 2D spatial tiled decode with VRAM probe, `MemoryPhase`
/// relief, and automatic OOM batch-halving / tile-halving retry. `on_reset` gets the plan of the retry.
#[allow(clippy::too_many_arguments)]
pub async fn decode_spatial_tiled_with_oom_retry<'r, S, F>(
    req: &mut Request<'r>,
    plan: &TiledVaePlan,
    oom: &TiledVaeOomPolicy,
    z_f32: &[f32],
    shape: &[usize],
    state: &mut S,
    mut on_reset: impl FnMut(&mut S, &TiledVaePlan) -> AuthorResult<()>,
    mut decode_tile_batch: F,
) -> AuthorResult<(Vec<f32>, Vec<usize>)>
where
    F: AsyncFnMut(&mut Request<'r>, &mut S, &[f32], &[usize]) -> AuthorResult<HostTensor>,
{
    req.check_cancelled()?;
    if (shape.len() != 4 && shape.len() != 5) || z_f32.len() != shape.iter().copied().product::<usize>() {
        return Err(tiled_err("decode_spatial_tiled", format!("invalid latent shape {shape:?} for len {}", z_f32.len())));
    }
    if !oom.vram_already_prepared {
        let _ = probe_and_prepare_vram(req, oom);
    }
    let (mut cur_plan, mut relieved, mut attempt) = (plan.clone(), false, 0usize);
    loop {
        req.check_cancelled()?;
        if attempt > 0 {
            on_reset(state, &cur_plan)?;
        }
        match decode_spatial_clip_f32(req, &cur_plan, z_f32, shape, state, &mut decode_tile_batch).await {
            Ok(out) => return Ok(out),
            Err(err) if is_cancelled_error(&err) => return Err(err),
            Err(err) if err.is_oom() && attempt < oom.max_retries => {
                req.check_cancelled()?;
                let stepped = cur_plan.step_down_on_oom(oom);
                if stepped.is_none() && relieved {
                    return Err(err);
                }
                let next = stepped.as_ref().unwrap_or(&cur_plan);
                log_tile_step_down(req.distributed().rank().rank, false, attempt, cur_plan.tiles(), next.tiles(), &err);
                relieved = true;
                let _ = req.memory_phase(MemoryPhase::PreDecode { min_free_bytes: oom.min_free_vram_bytes, aggressive: true });
                if let Some(next) = stepped {
                    cur_plan = next;
                }
                attempt += 1;
            }
            Err(other) => return Err(other),
        }
    }
}

// ============================================================================
// 3. Temporal Window Partition, Seam Assembly & Background Stitch Pipeline
// ============================================================================

/// Contiguous slice of temporal decode windows `[window_start, window_end)` owned by `rank`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TemporalWindowSlice {
    rank: usize,
    window_start: usize,
    window_end: usize,
}

impl TemporalWindowSlice {
    #[inline]
    const fn all(num_windows: usize) -> Self {
        Self { rank: 0, window_start: 0, window_end: num_windows }
    }
    #[cfg(test)]
    #[inline]
    const fn len(&self) -> usize {
        self.window_end.saturating_sub(self.window_start)
    }
    #[inline]
    const fn is_empty(&self) -> bool {
        self.window_start >= self.window_end
    }
}

/// Deterministic contiguous partition of `0..num_windows` across `world_size` ranks.
/// When `num_windows > world_size` with a remainder, rank 0 receives `base` windows so it finishes
/// first and streams immediately into `on_frames`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct TemporalWindowPlan {
    num_windows: usize,
    world_size: usize,
    slices: Vec<TemporalWindowSlice>,
}

impl TemporalWindowPlan {
    fn build(num_windows: usize, world_size: usize) -> Self {
        let w = world_size.max(1);
        let (base, rem) = (num_windows / w, num_windows % w);
        let (mut slices, mut cursor) = (Vec::with_capacity(w), 0usize);
        for rank in 0..w {
            let count = if base == 0 {
                usize::from(rank < rem)
            } else if rem > 0 && (1..=rem).contains(&rank) {
                base + 1
            } else {
                base
            };
            slices.push(TemporalWindowSlice { rank, window_start: cursor, window_end: cursor + count });
            cursor += count;
        }
        debug_assert_eq!(cursor, num_windows);
        Self { num_windows, world_size: w, slices }
    }

    #[inline]
    fn active_ranks(&self) -> usize {
        self.num_windows.min(self.world_size)
    }

    #[inline]
    fn slice_for_rank(&self, rank: usize) -> TemporalWindowSlice {
        self.slices.get(rank).copied().unwrap_or(TemporalWindowSlice {
            rank,
            window_start: self.num_windows,
            window_end: self.num_windows,
        })
    }
}

/// Exact deterministic frame and byte layout produced by one rank's [`TemporalWindowSlice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SliceFrameLayout {
    head_f32_frames: usize,
    rgb8_frames: usize,
    tail_f32_frames: usize,
    head_f32_bytes: usize,
    rgb8_bytes: usize,
    tail_f32_bytes: usize,
}

#[inline]
fn window_frame_geometry(plan: &CausalTemporalDecodePlan) -> (usize, usize, bool) {
    let clip_t = plan.windows.first().map_or(0, |w| w.latent_len()).saturating_mul(plan.temporal_ratio);
    let t0 = plan.chunk_num_frames.min(clip_t).saturating_sub(plan.frame_pre_padding);
    let t1 = if plan.token_drop > 0 {
        plan.chunk_num_frames.saturating_mul(2).min(clip_t).saturating_sub(plan.chunk_num_frames).saturating_sub(plan.frame_pre_padding)
    } else {
        0
    };
    (t0, t1, plan.token_drop > 0 && t1 > 0)
}

impl SliceFrameLayout {
    fn compute(
        plan: &CausalTemporalDecodePlan,
        pix_h: usize,
        pix_w: usize,
        out_channels: usize,
        slice: &TemporalWindowSlice,
    ) -> AuthorResult<Self> {
        let (t0, t1, has_ov) = window_frame_geometry(plan);
        let f32_fb = out_channels.checked_mul(pix_h).and_then(|v| v.checked_mul(pix_w)).and_then(|v| v.checked_mul(4))
            .ok_or_else(|| tiled_err("SliceFrameLayout", "f32 frame byte overflow"))?;
        let rgb_fb = pix_h.checked_mul(pix_w).and_then(|v| v.checked_mul(3))
            .ok_or_else(|| tiled_err("SliceFrameLayout", "rgb8 frame byte overflow"))?;
        let (mut head_f32_frames, mut rgb8_frames, mut tail_f32_frames) = (0, 0, 0);
        if !slice.is_empty() && t0 > 0 {
            for w in slice.window_start..slice.window_end {
                let rem = plan.output_frames.saturating_sub(w.saturating_mul(t0));
                let keep0 = t0.min(rem);
                if slice.rank > 0 && w == slice.window_start && has_ov && plan.frame_overlap > 0 {
                    if rem > 0 {
                        head_f32_frames = plan.frame_overlap.min(t0);
                        rgb8_frames += keep0.saturating_sub(head_f32_frames);
                    }
                } else {
                    rgb8_frames += keep0;
                }
            }
            if has_ov {
                if slice.window_end == plan.windows.len() {
                    rgb8_frames += t1.min(plan.output_frames.saturating_sub(plan.windows.len().saturating_mul(t0)));
                } else if plan.frame_overlap > 0 && plan.output_frames > slice.window_end.saturating_mul(t0) {
                    tail_f32_frames = t1;
                }
            }
        }
        Ok(Self {
            head_f32_frames,
            rgb8_frames,
            tail_f32_frames,
            head_f32_bytes: head_f32_frames.checked_mul(f32_fb).ok_or_else(|| tiled_err("SliceFrameLayout", "head overflow"))?,
            rgb8_bytes: rgb8_frames.checked_mul(rgb_fb).ok_or_else(|| tiled_err("SliceFrameLayout", "rgb8 overflow"))?,
            tail_f32_bytes: tail_f32_frames.checked_mul(f32_fb).ok_or_else(|| tiled_err("SliceFrameLayout", "tail overflow"))?,
        })
    }
}

fn emit_ncthw_f32_to_rgb8(
    piece: (Vec<f32>, Vec<usize>),
    rem: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> AuthorResult<Option<Rgb8FrameChunk>> {
    if rem == 0 {
        return Ok(None);
    }
    let take = piece.1[2].min(rem);
    let ready = if take == piece.1[2] {
        piece
    } else {
        slice_axis_f32(&piece.0, &piece.1, 2, 0, take).map_err(|e| tiled_err("slice_rgb8", e))?
    };
    let (t, h, w) = (ready.1[2], ready.1[3], ready.1[4]);
    let data = denormalize_ncthw_to_rgb8_frames(&ready.0, t, h, w, mean, std).map_err(|e| tiled_err("denorm_rgb8", e))?;
    Ok(Some(Rgb8FrameChunk { num_frames: t, height: h, width: w, data }))
}

/// Completed boundary tensors and tail chunks returned by [`WindowSliceAssembler::finish`].
struct SliceFinish {
    head_f32: Option<(Vec<f32>, Vec<usize>)>,
    tail_chunks: Vec<Rgb8FrameChunk>,
    tail_f32: Option<(Vec<f32>, Vec<usize>)>,
}

/// Stateful per-rank streaming assembler for [`CausalTemporalDecodePlan`] windows.
struct WindowSliceAssembler {
    plan: CausalTemporalDecodePlan,
    slice: TemporalWindowSlice,
    pixel_mean: [f32; 3],
    pixel_std: [f32; 3],
    next_win: usize,
    trimmed0_len: usize,
    has_ov: bool,
    prev_ov: Option<(Vec<f32>, Vec<usize>)>,
    head_f32: Option<(Vec<f32>, Vec<usize>)>,
}

impl WindowSliceAssembler {
    fn new(plan: CausalTemporalDecodePlan, slice: TemporalWindowSlice, pixel_mean: [f32; 3], pixel_std: [f32; 3]) -> Self {
        let (trimmed0_len, _, has_ov) = window_frame_geometry(&plan);
        Self { plan, slice, pixel_mean, pixel_std, next_win: slice.window_start, trimmed0_len, has_ov, prev_ov: None, head_f32: None }
    }

    fn push_clip(&mut self, clip: Vec<f32>, clip_sh: Vec<usize>) -> AuthorResult<Vec<Rgb8FrameChunk>> {
        if self.next_win >= self.slice.window_end {
            return Err(tiled_err("assembler", format!("rank {} extra clip past {}", self.slice.rank, self.slice.window_end)));
        }
        let w = self.next_win;
        self.next_win += 1;
        let num_sub = usize::from(self.plan.token_drop > 0) + 1;
        let mut chunks = Vec::new();
        for j in 0..num_sub {
            let f_start = j * self.plan.chunk_num_frames;
            let raw_len = (f_start + self.plan.chunk_num_frames).min(clip_sh[2]).saturating_sub(f_start);
            if raw_len <= self.plan.frame_pre_padding {
                continue;
            }
            let trimmed = slice_axis_f32(&clip, &clip_sh, 2, f_start + self.plan.frame_pre_padding, raw_len - self.plan.frame_pre_padding)
                .map_err(|e| tiled_err("assembler", e))?;
            if j == 0 {
                let rem = self.plan.output_frames.saturating_sub(w.saturating_mul(self.trimmed0_len));
                if self.slice.rank > 0 && w == self.slice.window_start && self.has_ov && self.plan.frame_overlap > 0 {
                    if rem > 0 {
                        let head_len = self.plan.frame_overlap.min(trimmed.1[2]);
                        self.head_f32 = Some(if head_len == trimmed.1[2] {
                            trimmed.clone()
                        } else {
                            slice_axis_f32(&trimmed.0, &trimmed.1, 2, 0, head_len).map_err(|e| tiled_err("assembler", e))?
                        });
                        let mid_len = trimmed.1[2].min(rem).saturating_sub(head_len);
                        if mid_len > 0 {
                            let mid = slice_axis_f32(&trimmed.0, &trimmed.1, 2, head_len, mid_len).map_err(|e| tiled_err("assembler", e))?;
                            if let Some(ch) = emit_ncthw_f32_to_rgb8(mid, mid_len, self.pixel_mean, self.pixel_std)? {
                                chunks.push(ch);
                            }
                        }
                    }
                } else {
                    let piece = match self.prev_ov.take() {
                        Some((ob, osh)) => blend_f32(&ob, &osh, &trimmed.0, &trimmed.1, self.plan.frame_overlap, -3).map_err(|e| tiled_err("assembler", e))?,
                        None => trimmed,
                    };
                    if let Some(ch) = emit_ncthw_f32_to_rgb8(piece, rem, self.pixel_mean, self.pixel_std)? {
                        chunks.push(ch);
                    }
                }
            } else {
                self.prev_ov = Some(trimmed);
            }
        }
        Ok(chunks)
    }

    fn finish(mut self) -> AuthorResult<SliceFinish> {
        if self.next_win != self.slice.window_end {
            return Err(tiled_err("assembler", format!("rank {} finished at {} != {}", self.slice.rank, self.next_win, self.slice.window_end)));
        }
        let (mut tail_chunks, mut tail_f32) = (Vec::new(), None);
        if let Some(ov) = self.prev_ov.take() {
            if self.slice.window_end == self.plan.windows.len() {
                let rem = self.plan.output_frames.saturating_sub(self.plan.windows.len().saturating_mul(self.trimmed0_len));
                if let Some(ch) = emit_ncthw_f32_to_rgb8(ov, rem, self.pixel_mean, self.pixel_std)? {
                    tail_chunks.push(ch);
                }
            } else if self.has_ov && self.plan.frame_overlap > 0 && self.plan.output_frames > self.slice.window_end.saturating_mul(self.trimmed0_len) {
                tail_f32 = Some(ov);
            }
        }
        Ok(SliceFinish { head_f32: self.head_f32.take(), tail_chunks, tail_f32 })
    }
}

struct SliceStitchOutput {
    emitted_rgb8_frames: usize,
    head_f32: Option<(Vec<f32>, Vec<usize>)>,
    tail_f32: Option<(Vec<f32>, Vec<usize>)>,
}

enum SliceWorkerOut {
    Window(Vec<Rgb8FrameChunk>),
    Finished(SliceFinish),
}

struct SliceStitchPipeline {
    tx_in: Option<SyncSender<HostTensor>>,
    rx_out: Option<Receiver<AuthorResult<SliceWorkerOut>>>,
    worker: Option<JoinHandle<()>>,
    emitted_rgb8_frames: usize,
    head_f32: Option<(Vec<f32>, Vec<usize>)>,
    tail_f32: Option<(Vec<f32>, Vec<usize>)>,
}

impl Drop for SliceStitchPipeline {
    fn drop(&mut self) {
        drop(self.tx_in.take());
        drop(self.rx_out.take());
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

impl SliceStitchPipeline {
    fn spawn(
        temporal: CausalTemporalDecodePlan,
        slice: TemporalWindowSlice,
        world_size: usize,
        grid: TileGridPlan,
        blend_mode: SpatialBlendMode,
        pixel_mean: [f32; 3],
        pixel_std: [f32; 3],
    ) -> Self {
        let (tx_in, rx_in) = std::sync::mpsc::sync_channel::<HostTensor>(1);
        let (tx_out, rx_out) = std::sync::mpsc::sync_channel::<AuthorResult<SliceWorkerOut>>(2);
        let worker = std::thread::spawn(move || {
            let mut asm = WindowSliceAssembler::new(temporal, slice, pixel_mean, pixel_std);
            while let Ok(out_h) = rx_in.recv() {
                let res = with_bounded_media_pool(world_size, || {
                    let (clip, sh) = stitch_host_tiles(&out_h, &grid, blend_mode)?;
                    Ok(SliceWorkerOut::Window(asm.push_clip(clip, sh)?))
                });
                let err = res.is_err();
                if tx_out.send(res).is_err() || err {
                    return;
                }
            }
            let _ = tx_out.send(with_bounded_media_pool(world_size, || Ok(SliceWorkerOut::Finished(asm.finish()?))));
        });
        Self { tx_in: Some(tx_in), rx_out: Some(rx_out), worker: Some(worker), emitted_rgb8_frames: 0, head_f32: None, tail_f32: None }
    }

    fn apply<S>(&mut self, item: AuthorResult<SliceWorkerOut>, st: &mut S, on_frames: &mut impl FnMut(&mut S, Rgb8FrameChunk) -> AuthorResult<()>) -> AuthorResult<()> {
        let chunks = match item? {
            SliceWorkerOut::Window(c) => c,
            SliceWorkerOut::Finished(fin) => {
                self.head_f32 = fin.head_f32;
                self.tail_f32 = fin.tail_f32;
                fin.tail_chunks
            }
        };
        for ch in chunks {
            self.emitted_rgb8_frames += ch.num_frames;
            on_frames(st, ch)?;
        }
        Ok(())
    }

    fn drain_ready<S>(&mut self, st: &mut S, on_frames: &mut impl FnMut(&mut S, Rgb8FrameChunk) -> AuthorResult<()>) -> AuthorResult<()> {
        while let Some(item) = self.rx_out.as_ref().and_then(|rx| rx.try_recv().ok()) {
            self.apply(item, st, on_frames)?;
        }
        Ok(())
    }

    fn finish<S>(mut self, st: &mut S, on_frames: &mut impl FnMut(&mut S, Rgb8FrameChunk) -> AuthorResult<()>) -> AuthorResult<SliceStitchOutput> {
        drop(self.tx_in.take());
        let mut first_err = None;
        if let Some(rx) = self.rx_out.take() {
            for item in rx {
                if first_err.is_none() && let Err(e) = self.apply(item, st, on_frames) {
                    first_err = Some(e);
                }
            }
        }
        let join = self.worker.take().map(JoinHandle::join);
        if let Some(e) = first_err {
            return Err(e);
        }
        if matches!(join, Some(Err(_))) {
            return Err(tiled_err("SliceStitchPipeline", "background stitch worker panicked"));
        }
        Ok(SliceStitchOutput { emitted_rgb8_frames: self.emitted_rgb8_frames, head_f32: self.head_f32.take(), tail_f32: self.tail_f32.take() })
    }
}

#[allow(clippy::too_many_arguments)]
async fn decode_temporal_slice<'r, S, F>(
    req: &mut Request<'r>,
    plan: &TiledVaePlan,
    temporal: &CausalTemporalDecodePlan,
    slice: TemporalWindowSlice,
    z_denorm: &[f32],
    shape: [usize; 5],
    state: &mut S,
    on_frames: &mut impl FnMut(&mut S, Rgb8FrameChunk) -> AuthorResult<()>,
    decode_tile_batch: &mut F,
) -> AuthorResult<SliceStitchOutput>
where
    F: AsyncFnMut(&mut Request<'r>, &mut S, &[f32], &[usize]) -> AuthorResult<HostTensor>,
{
    if slice.is_empty() {
        return Ok(SliceStitchOutput { emitted_rgb8_frames: 0, head_f32: None, tail_f32: None });
    }
    let z_pad = pad_temporal_latents_f32(z_denorm, &shape, temporal.windows[slice.window_end - 1].latent_end)
        .map_err(|e| tiled_err("pad_temporal", e))?;
    let (zp, zpsh): (&[f32], &[usize]) = z_pad.as_ref().map_or((z_denorm, &shape), |(b, s)| (b, s));
    let world_size = req.distributed().rank().world_size.max(1);
    let pipelined = plan.spatial_grid()?.filter(|g| g.all_tiles_same_size() && (plan.blend_mode == SpatialBlendMode::EndpointRamp || plan.tile_batch_size > 1));

    if let Some(grid) = pipelined {
        let ratio = plan.spatial_ratio;
        let mut pipe = SliceStitchPipeline::spawn(temporal.clone(), slice, world_size, grid.clone(), plan.blend_mode, plan.pixel_mean, plan.pixel_std);
        for win in &temporal.windows[slice.window_start..slice.window_end] {
            req.check_cancelled()?;
            pipe.drain_ready(state, on_frames)?;
            let (batched, bsh) = with_bounded_media_pool(world_size, || {
                let (zw, zwsh) = slice_axis_f32(zp, zpsh, 2, win.latent_start, win.latent_len())?;
                let mut tiles = Vec::with_capacity(grid.num_tiles());
                for (&ys, &yl) in grid.y.starts.iter().zip(&grid.y.lengths) {
                    for (&xs, &xl) in grid.x.starts.iter().zip(&grid.x.lengths) {
                        let (yt, ysh) = slice_axis_f32(&zw, &zwsh, -2, ys / ratio, yl / ratio)?;
                        tiles.push(slice_axis_f32(&yt, &ysh, -1, xs / ratio, xl / ratio)?);
                    }
                }
                let refs: Vec<(&[f32], &[usize])> = tiles.iter().map(|(d, s)| (d.as_slice(), s.as_slice())).collect();
                concat_axis_f32(&refs, 0)
            })
            .map_err(|e| tiled_err("slice_window_tiles", e))?;
            let out_h = run_chunked_tile_batch_host(req, &batched, &bsh, plan.tile_batch_size, state, decode_tile_batch).await?;
            if pipe.tx_in.as_ref().is_none_or(|tx| tx.send(out_h).is_err()) {
                pipe.drain_ready(state, on_frames)?;
                return Err(tiled_err("SliceStitchPipeline", "background stitch worker exited unexpectedly"));
            }
        }
        return pipe.finish(state, on_frames);
    }

    let mut emitted = 0usize;
    let mut asm = WindowSliceAssembler::new(temporal.clone(), slice, plan.pixel_mean, plan.pixel_std);
    for win in &temporal.windows[slice.window_start..slice.window_end] {
        req.check_cancelled()?;
        let (zw, zwsh) = with_bounded_media_pool(world_size, || slice_axis_f32(zp, zpsh, 2, win.latent_start, win.latent_len()))
            .map_err(|e| tiled_err("slice_window", e))?;
        let (clip, clip_sh) = decode_spatial_clip_f32(req, plan, &zw, &zwsh, state, decode_tile_batch).await?;
        for ch in with_bounded_media_pool(world_size, || asm.push_clip(clip, clip_sh))? {
            emitted += ch.num_frames;
            on_frames(state, ch)?;
        }
    }
    let fin = with_bounded_media_pool(world_size, || asm.finish())?;
    for ch in fin.tail_chunks {
        emitted += ch.num_frames;
        on_frames(state, ch)?;
    }
    Ok(SliceStitchOutput { emitted_rgb8_frames: emitted, head_f32: fin.head_f32, tail_f32: fin.tail_f32 })
}

// ============================================================================
// 4. Bounded `<= 64 MiB` Direct P2P Gather & Layer-2 Distributed Entrypoint
// ============================================================================

struct FollowerSlicePayload {
    head_f32: Vec<f32>,
    rgb8: Vec<u8>,
    rgb8_frames: usize,
    tail_f32: Vec<f32>,
}

impl FollowerSlicePayload {
    fn validate(&self, layout: &SliceFrameLayout, rank: usize) -> AuthorResult<()> {
        if self.head_f32.len().saturating_mul(4) != layout.head_f32_bytes
            || self.rgb8_frames != layout.rgb8_frames
            || self.rgb8.len() != layout.rgb8_bytes
            || self.tail_f32.len().saturating_mul(4) != layout.tail_f32_bytes
        {
            return Err(tiled_err("p2p_gather", format!("follower rank {rank} payload layout mismatch")));
        }
        Ok(())
    }
}

fn send_f32_p2p(req: &mut Request<'_>, vals: &[f32], scratch: &mut Vec<u8>) -> AuthorResult<()> {
    let chunk = (TILED_VAE_GATHER_CHUNK_BYTES / 4).max(1);
    let mut sent = 0usize;
    while sent < vals.len() {
        req.check_cancelled()?;
        let take = (vals.len() - sent).min(chunk);
        scratch.resize(take * 4, 0);
        for (dst, &v) in scratch.chunks_exact_mut(4).zip(&vals[sent..sent + take]) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        req.distributed().send_bytes(0, scratch)?;
        sent += take;
    }
    Ok(())
}

fn recv_f32_p2p(req: &mut Request<'_>, peer: usize, total_elems: usize, label: &str) -> AuthorResult<Vec<f32>> {
    let chunk = (TILED_VAE_GATHER_CHUNK_BYTES / 4).max(1);
    let (mut out, mut recvd) = (Vec::with_capacity(total_elems), 0usize);
    while recvd < total_elems {
        req.check_cancelled()?;
        let take = (total_elems - recvd).min(chunk);
        let raw = req.distributed().recv_bytes(peer, take * 4)?;
        if raw.len() != take * 4 {
            return Err(tiled_err("p2p_gather", format!("peer {peer} {label} len {} != {}", raw.len(), take * 4)));
        }
        out.extend(raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
        recvd += take;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn gather_follower_slices<S>(
    req: &mut Request<'_>,
    plan: &TiledVaePlan,
    temporal: &CausalTemporalDecodePlan,
    win_plan: &TemporalWindowPlan,
    mut emitted: usize,
    mut prev_ov: Option<(Vec<f32>, Vec<usize>)>,
    state: &mut S,
    on_frames: &mut impl FnMut(&mut S, Rgb8FrameChunk) -> AuthorResult<()>,
) -> AuthorResult<usize> {
    let (pix_h, pix_w, out_c) = (plan.pix_h, plan.pix_w, plan.out_channels);
    let frame_bytes = pix_h.saturating_mul(pix_w).saturating_mul(3).max(1);
    let frames_per_chunk = (TILED_VAE_GATHER_CHUNK_BYTES / frame_bytes).max(1);
    let t_start = Instant::now();
    // Defer local blend/denorm/sink errors until ALL followers' deterministic P2P sends have been
    // drained via matching `recv_bytes` calls so no follower can deadlock inside `ncclSend`.
    let mut sink_err: Option<AuthorError> = None;

    for peer in 1..win_plan.active_ranks() {
        let layout = SliceFrameLayout::compute(temporal, pix_h, pix_w, out_c, &win_plan.slice_for_rank(peer))?;
        if layout.head_f32_frames > 0 {
            let head_f32 = recv_f32_p2p(req, peer, layout.head_f32_bytes / 4, "head_f32")?;
            if sink_err.is_none() {
                match prev_ov.take() {
                    Some(prev) => {
                        let head_sh = [1, out_c, layout.head_f32_frames, pix_h, pix_w];
                        match with_bounded_media_pool(win_plan.world_size, || {
                            let blended = blend_f32(&prev.0, &prev.1, &head_f32, &head_sh, temporal.frame_overlap, -3)
                                .map_err(|e| tiled_err("blend_seam", e))?;
                            emit_ncthw_f32_to_rgb8(
                                blended,
                                temporal.output_frames.saturating_sub(emitted),
                                plan.pixel_mean,
                                plan.pixel_std,
                            )
                        }) {
                            Ok(Some(ch)) => {
                                emitted += ch.num_frames;
                                if let Err(err) = on_frames(state, ch) {
                                    sink_err = Some(err);
                                }
                            }
                            Ok(None) => {}
                            Err(err) => sink_err = Some(err),
                        }
                    }
                    None => {
                        sink_err = Some(tiled_err("p2p_gather", format!("missing overlap before peer {peer}")));
                    }
                }
            }
        }
        let mut recvd = 0usize;
        while recvd < layout.rgb8_frames {
            req.check_cancelled()?;
            let take = (layout.rgb8_frames - recvd).min(frames_per_chunk);
            let raw = req.distributed().recv_bytes(peer, take * frame_bytes)?;
            if raw.len() != take * frame_bytes {
                return Err(tiled_err("p2p_gather", format!("peer {peer} RGB8 len {} != {}", raw.len(), take * frame_bytes)));
            }
            if sink_err.is_none() {
                emitted += take;
                if let Err(err) = on_frames(state, Rgb8FrameChunk { num_frames: take, height: pix_h, width: pix_w, data: raw }) {
                    sink_err = Some(err);
                }
            }
            recvd += take;
        }
        if layout.tail_f32_frames > 0 {
            let tail = recv_f32_p2p(req, peer, layout.tail_f32_bytes / 4, "tail_f32")?;
            if sink_err.is_none() {
                prev_ov = Some((tail, vec![1, out_c, layout.tail_f32_frames, pix_h, pix_w]));
            }
        }
    }
    if let Some(err) = sink_err {
        return Err(err);
    }
    if let Some(ov) = prev_ov.take()
        && let Some(ch) = with_bounded_media_pool(win_plan.world_size, || {
            emit_ncthw_f32_to_rgb8(ov, temporal.output_frames.saturating_sub(emitted), plan.pixel_mean, plan.pixel_std)
        })?
    {
        emitted += ch.num_frames;
        on_frames(state, ch)?;
    }
    tracing::info!(
        world_size = win_plan.world_size,
        active_ranks = win_plan.active_ranks(),
        total_frames = emitted,
        gather_total_ms = format_args!("{:.2}", t_start.elapsed().as_secs_f64() * 1000.0),
        "tiled_vae multi-GPU P2P gather + cross-fade complete"
    );
    Ok(emitted)
}

#[derive(Serialize, Deserialize)]
struct DistributedTiledVaeMeta {
    plan: TiledVaePlan,
    oom: TiledVaeOomPolicy,
}

enum LocalSliceDone {
    Leader { emitted_frames: usize, tail_overlap: Option<(Vec<f32>, Vec<usize>)> },
    Follower(FollowerSlicePayload),
    Idle,
}

/// Layer 2: Unified symmetric single-GPU & multi-GPU distributed temporal+spatial tiled VAE decode.
/// Called identically by **rank 0 AND every follower rank** (zero separate follower entrypoint).
#[allow(clippy::too_many_arguments)]
pub async fn decode_tiled_distributed<'r, S, F>(
    req: &mut Request<'r>,
    rank0_plan: Option<TiledVaePlan>,
    rank0_oom: Option<TiledVaeOomPolicy>,
    local_vae_ready: bool,
    wire_dtype: DType,
    rank0_z_denorm_f32: Option<(&[f32], [usize; 5])>,
    state: &mut S,
    mut on_reset: impl FnMut(&mut S) -> AuthorResult<()>,
    mut on_frames: impl FnMut(&mut S, Rgb8FrameChunk) -> AuthorResult<()>,
    mut decode_tile_batch: F,
) -> AuthorResult<usize>
where
    F: AsyncFnMut(&mut Request<'r>, &mut S, &[f32], &[usize]) -> AuthorResult<HostTensor>,
{
    req.check_cancelled()?;
    let rank_cfg = req.distributed().rank();
    let (is_dist, is_leader, world_size) = (rank_cfg.is_distributed(), rank_cfg.rank == 0, rank_cfg.world_size.max(1));

    // Validate ALL rank-0 inputs and pre-build the broadcast wire tensor BEFORE entering the
    // `all_true` collective so any rank-0 validation or dtype-cast error broadcasts `false` to
    // unblock followers cleanly instead of deadlocking NCCL.
    let rank0_prep = if is_leader {
        (|| {
            let plan = rank0_plan.ok_or_else(|| tiled_err("decode_tiled_distributed", "rank 0 missing rank0_plan"))?;
            let (z_f32, shape) = rank0_z_denorm_f32.ok_or_else(|| tiled_err("decode_tiled_distributed", "rank 0 missing rank0_z_denorm_f32"))?;
            let expected_len = shape
                .iter()
                .copied()
                .try_fold(1usize, usize::checked_mul)
                .ok_or_else(|| tiled_err("decode_tiled_distributed", format!("latent shape {shape:?} overflow")))?;
            if plan.temporal.is_none()
                || plan.out_channels != 3
                || plan.pix_h == 0
                || plan.pix_w == 0
                || shape[0] != 1
                || z_f32.len() != expected_len
                || !plan.pixel_mean.iter().chain(&plan.pixel_std).all(|v| v.is_finite())
            {
                return Err(tiled_err(
                    "decode_tiled_distributed",
                    "invalid rank0 temporal plan, out_channels, batch, latent len, or non-finite pixel stats",
                ));
            }
            let _ = plan.spatial_grid()?;
            let wants_dist = local_vae_ready && plan.temporal.as_ref().is_some_and(|t| t.windows.len() >= 2);
            let wire_tensor = if is_dist && wants_dist {
                Some(HostTensor::from_f32_as(z_f32, shape.to_vec(), wire_dtype)?)
            } else {
                None
            };
            Ok(Some((plan, rank0_oom.unwrap_or_default(), shape, wants_dist, wire_tensor)))
        })()
    } else {
        Ok(None)
    };
    let rank0_prep = match rank0_prep {
        Ok(p) => p,
        Err(err) => {
            if is_dist {
                let _ = req.distributed().all_true(false);
            }
            return Err(err);
        }
    };
    let rank0_wants_dist = rank0_prep.as_ref().is_some_and(|p| p.3);

    let distributed_active = is_dist
        && req.distributed().all_true(if is_leader { rank0_wants_dist } else { local_vae_ready })?;
    if !is_leader && !distributed_active {
        return Ok(0);
    }
    if is_leader && is_dist && rank0_wants_dist && !distributed_active {
        tracing::warn!(world_size, "multi-GPU tiled VAE fallback to single-GPU rank 0: follower not ready");
    }

    let (initial_plan, oom, z_shape, z_denorm_owned) = if distributed_active {
        if is_leader {
            let (plan, oom, shape, _, wire_tensor) = rank0_prep.expect("validated leader");
            let wire = DistributedPlan::new(DistributedTiledVaeMeta { plan, oom })
                .with_tensor(wire_tensor.expect("pre-built when is_dist && wants_dist"));
            let sent = req.distributed().broadcast_plan(Some(wire))?;
            (sent.meta.plan, sent.meta.oom, shape, None)
        } else {
            let mut recv = req.distributed().broadcast_plan::<DistributedTiledVaeMeta>(None)?;
            if recv.tensors.len() != 1 {
                return Err(tiled_err("decode_tiled_distributed", format!("expected 1 broadcast tensor, got {}", recv.tensors.len())));
            }
            let z_ht = recv.tensors.pop().expect("len == 1");
            let shape: [usize; 5] = z_ht.shape().try_into()
                .map_err(|_| tiled_err("decode_tiled_distributed", format!("expected 5D latent, got {:?}", z_ht.shape())))?;
            (recv.meta.plan, recv.meta.oom, shape, Some(z_ht.to_f32()?))
        }
    } else {
        let (plan, oom, shape, _, _) = rank0_prep.expect("validated leader");
        (plan, oom, shape, None)
    };

    let temporal = initial_plan.temporal.clone().ok_or_else(|| tiled_err("decode_tiled_distributed", "missing temporal plan"))?;
    let win_plan = TemporalWindowPlan::build(temporal.windows.len(), if distributed_active { world_size } else { 1 });
    let my_slice = if distributed_active { win_plan.slice_for_rank(rank_cfg.rank) } else { TemporalWindowSlice::all(temporal.windows.len()) };

    if !my_slice.is_empty() {
        if !is_leader {
            req.stage("decoding");
        }
        if !oom.vram_already_prepared {
            let _ = probe_and_prepare_vram(req, &oom);
        }
    }

    let z_slice: &[f32] = match (&z_denorm_owned, rank0_z_denorm_f32) {
        (Some(owned), _) => owned,
        (None, Some((borrowed, _))) => borrowed,
        (None, None) => unreachable!("validated above"),
    };

    let (mut cur_plan, mut relieved, mut attempt) = (initial_plan, false, 0usize);
    let local_done = loop {
        req.check_cancelled()?;
        let attempt_res: AuthorResult<LocalSliceDone> = async {
            if attempt > 0 {
                on_reset(state)?;
            }
            if my_slice.is_empty() {
                return Ok(LocalSliceDone::Idle);
            }
            if is_leader {
                let out = decode_temporal_slice(req, &cur_plan, &temporal, my_slice, z_slice, z_shape, state, &mut on_frames, &mut decode_tile_batch).await?;
                Ok(LocalSliceDone::Leader { emitted_frames: out.emitted_rgb8_frames, tail_overlap: out.tail_f32 })
            } else {
                let layout = SliceFrameLayout::compute(&temporal, cur_plan.pix_h, cur_plan.pix_w, cur_plan.out_channels, &my_slice)?;
                let (mut rgb8, mut rgb8_frames) = (Vec::with_capacity(layout.rgb8_bytes), 0usize);
                let out = decode_temporal_slice(req, &cur_plan, &temporal, my_slice, z_slice, z_shape, state, &mut |_, ch| {
                    rgb8_frames += ch.num_frames;
                    rgb8.extend_from_slice(&ch.data);
                    Ok(())
                }, &mut decode_tile_batch).await?;
                let payload = FollowerSlicePayload {
                    head_f32: out.head_f32.map_or_else(Vec::new, |(b, _)| b),
                    rgb8,
                    rgb8_frames,
                    tail_f32: out.tail_f32.map_or_else(Vec::new, |(b, _)| b),
                };
                payload.validate(&layout, my_slice.rank)?;
                Ok(LocalSliceDone::Follower(payload))
            }
        }
        .await;

        if let Err(ref err) = attempt_res && is_cancelled_error(err) {
            return Err(attempt_res.err().unwrap());
        }
        let all_ok = if distributed_active { req.distributed().all_true(attempt_res.is_ok())? } else { attempt_res.is_ok() };
        if all_ok {
            break attempt_res.expect("all_ok guarantees Ok");
        }
        let ok_or_oom = attempt_res.as_ref().map_or_else(AuthorError::is_oom, |_| true);
        let all_ok_or_oom = if distributed_active { req.distributed().all_true(ok_or_oom)? } else { ok_or_oom };
        if !all_ok_or_oom {
            return match attempt_res {
                Err(e) => Err(e),
                Ok(_) if is_leader => Err(tiled_err("decode_tiled_distributed", "peer rank failed during distributed tiled VAE decode")),
                Ok(_) => Err(AuthorError::Cancelled),
            };
        }

        req.check_cancelled()?;
        let stepped = cur_plan.step_down_on_oom(&oom);
        if attempt >= oom.max_retries || (stepped.is_none() && relieved) {
            return match attempt_res {
                Err(e) => Err(e),
                Ok(_) if is_leader => Err(AuthorError::Strassen(strassen::Error::OutOfMemory(OutOfMemory {
                    short: Shortage::of(Memory::Gpu, ShortAt::OtherGpu),
                    detail: "peer rank exhausted VRAM OOM retries".into(),
                }))),
                Ok(_) => Err(AuthorError::Cancelled),
            };
        }
        if let Err(ref err) = attempt_res {
            let next = stepped.as_ref().unwrap_or(&cur_plan);
            log_tile_step_down(rank_cfg.rank, distributed_active, attempt, cur_plan.tiles(), next.tiles(), err);
        }
        relieved = true;
        let _ = req.memory_phase(MemoryPhase::PreDecode { min_free_bytes: oom.min_free_vram_bytes, aggressive: true });
        if let Some(next) = stepped {
            cur_plan = next;
        }
        attempt += 1;
    };

    drop(z_denorm_owned);
    if distributed_active && !my_slice.is_empty() && oom.gather_ephemera_headroom_bytes > 0 {
        let snap = req.memory_phase(MemoryPhase::Inspect);
        if (snap.vram_budget_bytes > 0 || snap.free_vram_bytes > 0)
            && should_release_ephemera_for_vram(snap.free_vram_bytes, 0, oom.gather_ephemera_headroom_bytes)
        {
            let _ = req.memory_phase(MemoryPhase::ReleaseEphemera);
        }
    }

    match local_done {
        LocalSliceDone::Idle => Ok(0),
        LocalSliceDone::Follower(payload) => {
            let mut scratch = Vec::new();
            send_f32_p2p(req, &payload.head_f32, &mut scratch)?;
            let frame_bytes = cur_plan.pix_h.saturating_mul(cur_plan.pix_w).saturating_mul(3).max(1);
            let fpc = (TILED_VAE_GATHER_CHUNK_BYTES / frame_bytes).max(1);
            let mut sent = 0usize;
            while sent < payload.rgb8_frames {
                req.check_cancelled()?;
                let take = (payload.rgb8_frames - sent).min(fpc);
                req.distributed().send_bytes(0, &payload.rgb8[sent * frame_bytes..(sent + take) * frame_bytes])?;
                sent += take;
            }
            send_f32_p2p(req, &payload.tail_f32, &mut scratch)?;
            Ok(0)
        }
        LocalSliceDone::Leader { emitted_frames, tail_overlap } => {
            if !distributed_active {
                debug_assert!(tail_overlap.is_none());
                return Ok(emitted_frames);
            }
            gather_follower_slices(req, &cur_plan, &temporal, &win_plan, emitted_frames, tail_overlap, state, &mut on_frames)
        }
    }
}

// ============================================================================
// 5. Distributed Tiled VAE Decode -> MP4 Sink
// ============================================================================

/// Rank-0 MP4 streaming sink configuration for [`decode_tiled_distributed_to_mp4`].
pub struct DistributedMp4Sink<'a> {
    /// Its `output_path` lies in a folder of the run's own: a file there is overwritten, and gone if the run fails.
    pub mp4_cfg: Mp4StreamWriterConfig,
    /// Optional stereo F32 PCM (`(left, right)`) aligned to `[deliver_start_frame..deliver_end_frame)`.
    pub audio: Option<(&'a [f32], &'a [f32])>,
    /// Inclusive first decoded frame index to deliver (`0 <= deliver_start_frame < deliver_end_frame`).
    pub deliver_start_frame: usize,
    /// Exclusive last decoded frame index to deliver (`<= temporal.output_frames`).
    /// When `None`, delivers through `temporal.output_frames`.
    pub deliver_end_frame: Option<usize>,
}

impl<'a> DistributedMp4Sink<'a> {
    pub fn new(mp4_cfg: Mp4StreamWriterConfig) -> Self {
        Self {
            mp4_cfg,
            audio: None,
            deliver_start_frame: 0,
            deliver_end_frame: None,
        }
    }

    pub fn with_audio(mut self, audio: Option<(&'a [f32], &'a [f32])>) -> Self {
        self.audio = audio;
        self
    }

    pub fn with_frame_range(mut self, start_frame: usize, end_frame: usize) -> Self {
        self.deliver_start_frame = start_frame;
        self.deliver_end_frame = Some(end_frame);
        self
    }
}

/// Deletes an MP4 that never got finished.
struct UnfinishedMp4(Option<PathBuf>);

impl Drop for UnfinishedMp4 {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn start_mp4(cfg: &Mp4StreamWriterConfig, audio: Option<(&[f32], &[f32])>) -> AuthorResult<Mp4StreamWriter> {
    let path = &cfg.output_path;
    if path.as_os_str().is_empty() || path.is_dir() {
        return Err(tiled_err("decode_tiled_distributed_to_mp4", format!("the MP4 needs a file to go to, not {path:?}")));
    }
    Mp4StreamWriter::start(cfg.clone(), audio).map_err(|e| tiled_err("Mp4StreamWriter::start", e))
}

/// Active rank-0 streaming MP4 state. `writer` drops before `unfinished`, so that ffmpeg has ended when its file goes.
struct ActiveMp4Sink<'a> {
    mp4_cfg: Mp4StreamWriterConfig,
    audio: Option<(&'a [f32], &'a [f32])>,
    deliver_start_u32: u32,
    deliver_end_u32: u32,
    sample_frames_u32: u32,
    expected_delivered: usize,
    slicer: DeliveredFrameSlicer,
    writer: Option<Mp4StreamWriter>,
    unfinished: UnfinishedMp4,
}

impl<'a> ActiveMp4Sink<'a> {
    fn start(sink: DistributedMp4Sink<'a>, sample_frames: usize) -> AuthorResult<Self> {
        if !ffmpeg_available() {
            return Err(tiled_err(
                "decode_tiled_distributed_to_mp4",
                "ffmpeg is required on PATH for BT.709 H.264/AAC MP4 muxing",
            ));
        }
        let deliver_start = sink.deliver_start_frame;
        let deliver_end = sink.deliver_end_frame.unwrap_or(sample_frames);
        if deliver_start >= deliver_end || deliver_end > sample_frames {
            return Err(tiled_err(
                "decode_tiled_distributed_to_mp4",
                format!(
                    "invalid delivered frame window [{deliver_start}..{deliver_end}) for sample_frames={sample_frames}"
                ),
            ));
        }
        let deliver_start_u32 = u32::try_from(deliver_start).map_err(|_| {
            tiled_err("decode_tiled_distributed_to_mp4", "deliver_start_frame overflows u32")
        })?;
        let deliver_end_u32 = u32::try_from(deliver_end).map_err(|_| {
            tiled_err("decode_tiled_distributed_to_mp4", "deliver_end_frame overflows u32")
        })?;
        let sample_frames_u32 = u32::try_from(sample_frames).map_err(|_| {
            tiled_err("decode_tiled_distributed_to_mp4", "sample_frames overflows u32")
        })?;
        let writer = start_mp4(&sink.mp4_cfg, sink.audio)?;

        Ok(Self {
            unfinished: UnfinishedMp4(Some(sink.mp4_cfg.output_path.clone())),
            mp4_cfg: sink.mp4_cfg,
            audio: sink.audio,
            deliver_start_u32,
            deliver_end_u32,
            sample_frames_u32,
            expected_delivered: deliver_end - deliver_start,
            slicer: DeliveredFrameSlicer::new(deliver_start_u32, deliver_end_u32, sample_frames_u32),
            writer: Some(writer),
        })
    }

    fn reset_for_retry(&mut self) -> AuthorResult<()> {
        self.slicer = DeliveredFrameSlicer::new(
            self.deliver_start_u32,
            self.deliver_end_u32,
            self.sample_frames_u32,
        );
        // The ffmpeg before has to end first: the next one writes to the same file.
        drop(self.writer.take());
        self.writer = Some(start_mp4(&self.mp4_cfg, self.audio)?);
        Ok(())
    }

    fn finish(mut self) -> AuthorResult<Mp4WriteSummary> {
        let delivered = self
            .slicer
            .finish()
            .map_err(|e| tiled_err("DeliveredFrameSlicer::finish", e))? as usize;
        if delivered != self.expected_delivered {
            return Err(tiled_err(
                "decode_tiled_distributed_to_mp4",
                format!("delivered {delivered} frames != expected {}", self.expected_delivered),
            ));
        }
        let summary = self
            .writer
            .take()
            .expect("Mp4StreamWriter active on finish")
            .finish_verified(self.expected_delivered)
            .map_err(|e| tiled_err("Mp4StreamWriter::finish_verified", e))?;
        self.unfinished.0 = None;
        Ok(summary)
    }
}

/// Distributed temporal+spatial tiled VAE decode streaming directly into a BT.709 H.264/AAC MP4 on rank 0 (and returning
/// `Ok(None)` on followers).
///
/// Validates frame range, ffmpeg availability, and output path upfront (signalling `all_true(false)` on distributed rank-0
/// error so followers never hang), runs `Mp4StreamWriter` on the request thread to preserve `Sign::of_this_run()` progress
/// accounting, and starts slicer and MP4 anew on any collective rank-0/follower OOM retry. The file is deleted unless
/// `slicer.finish()` and `writer.finish_verified()` both succeed.
#[allow(clippy::too_many_arguments)]
pub async fn decode_tiled_distributed_to_mp4<'r, 'm, S, F>(
    req: &mut Request<'r>,
    rank0_plan: Option<TiledVaePlan>,
    rank0_oom: Option<TiledVaeOomPolicy>,
    local_vae_ready: bool,
    wire_dtype: DType,
    rank0_z_denorm_f32: Option<(&[f32], [usize; 5])>,
    rank0_mp4: Option<DistributedMp4Sink<'m>>,
    state: &mut S,
    mut on_reset: impl FnMut(&mut S) -> AuthorResult<()>,
    mut on_delivered_chunk: impl FnMut(&mut S, Rgb8FrameChunk) -> AuthorResult<Rgb8FrameChunk>,
    mut decode_tile_batch: F,
) -> AuthorResult<Option<Mp4WriteSummary>>
where
    F: AsyncFnMut(&mut Request<'r>, &mut S, &[f32], &[usize]) -> AuthorResult<HostTensor>,
{
    req.check_cancelled()?;
    let rank_cfg = req.distributed().rank();
    let (is_dist, is_leader) = (rank_cfg.is_distributed(), rank_cfg.rank == 0);

    let active_mp4 = if is_leader {
        let init = (|| {
            let sink = rank0_mp4.ok_or_else(|| {
                tiled_err("decode_tiled_distributed_to_mp4", "rank 0 missing rank0_mp4")
            })?;
            let plan = rank0_plan.as_ref().ok_or_else(|| {
                tiled_err("decode_tiled_distributed_to_mp4", "rank 0 missing rank0_plan")
            })?;
            let temporal = plan.temporal.as_ref().ok_or_else(|| {
                tiled_err("decode_tiled_distributed_to_mp4", "rank 0 missing temporal plan")
            })?;
            ActiveMp4Sink::start(sink, temporal.output_frames)
        })();
        match init {
            Ok(active) => Some(active),
            Err(err) => {
                if is_dist {
                    let _ = req.distributed().all_true(false);
                }
                return Err(err);
            }
        }
    } else {
        None
    };

    struct Mp4DecodeState<'m, 'u, S> {
        mp4: Option<ActiveMp4Sink<'m>>,
        user: &'u mut S,
    }

    let mut mp4_state = Mp4DecodeState {
        mp4: active_mp4,
        user: state,
    };

    let _ = decode_tiled_distributed(
        req,
        rank0_plan,
        rank0_oom,
        local_vae_ready,
        wire_dtype,
        rank0_z_denorm_f32,
        &mut mp4_state,
        |st| {
            on_reset(st.user)?;
            if let Some(mp4) = st.mp4.as_mut() {
                mp4.reset_for_retry()?;
            }
            Ok(())
        },
        |st, chunk| {
            let Some(mp4) = st.mp4.as_mut() else {
                return Ok(());
            };
            let chunk_frames = u32::try_from(chunk.num_frames).map_err(|_| {
                tiled_err("decode_tiled_distributed_to_mp4", "decoded chunk frame count overflows u32")
            })?;
            let range = mp4.slicer.push_range(chunk_frames);
            if range.is_empty() {
                return Ok(());
            }
            let delivered_chunk = if range.start == 0 && range.end == chunk.num_frames {
                chunk
            } else {
                let frame_bytes = chunk
                    .width
                    .checked_mul(chunk.height)
                    .and_then(|px| px.checked_mul(3))
                    .ok_or_else(|| {
                        tiled_err("decode_tiled_distributed_to_mp4", "chunk RGB8 frame byte size overflow")
                    })?;
                let lo = range.start.checked_mul(frame_bytes).ok_or_else(|| {
                    tiled_err("decode_tiled_distributed_to_mp4", "chunk RGB8 slice start overflow")
                })?;
                let hi = range.end.checked_mul(frame_bytes).ok_or_else(|| {
                    tiled_err("decode_tiled_distributed_to_mp4", "chunk RGB8 slice end overflow")
                })?;
                let slice = chunk.data.get(lo..hi).ok_or_else(|| {
                    tiled_err(
                        "decode_tiled_distributed_to_mp4",
                        format!("chunk RGB8 len {} < [{lo}..{hi})", chunk.data.len()),
                    )
                })?;
                Rgb8FrameChunk {
                    num_frames: range.len(),
                    width: chunk.width,
                    height: chunk.height,
                    data: slice.to_vec(),
                }
            };
            let out_chunk = on_delivered_chunk(st.user, delivered_chunk)?;
            if out_chunk.num_frames != range.len() {
                return Err(tiled_err(
                    "decode_tiled_distributed_to_mp4",
                    format!(
                        "on_delivered_chunk changed frame count from {} to {}",
                        range.len(),
                        out_chunk.num_frames
                    ),
                ));
            }
            mp4.writer
                .as_mut()
                .expect("Mp4StreamWriter initialized before streaming decode")
                .push_rgb8_chunk_owned(out_chunk.data, out_chunk.num_frames)
                .map_err(|e| tiled_err("Mp4StreamWriter::push_rgb8_chunk_owned", e))
        },
        async |req, st, tiles, tile_shape| decode_tile_batch(req, st.user, tiles, tile_shape).await,
    )
    .await?;

    match mp4_state.mp4.take() {
        Some(mp4) => Ok(Some(mp4.finish()?)),
        None => Ok(None),
    }
}

// ============================================================================
// 6. Causal-3D Temporal + Spatial Tiled VAE Encode with Optional OOM Retry
// ============================================================================

/// Model-agnostic causal-3D temporal + 2D spatial tiled VAE encode plan (`cr-499`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiledVaeEncodePlan {
    pub in_channels: usize,
    pub spatial_ratio: usize,
    pub clip_length: usize,
    pub token_drop: usize,
    /// `None` = single untiled encode; `Some(px)` = 2D spatial tile size in pixels.
    pub tile_size_px: Option<usize>,
    pub min_overlap_px: usize,
    pub tile_batch_size: usize,
    pub blend_mode: SpatialBlendMode,
    pub allow_oom_tile_halving: bool,
    pub min_tile_px: usize,
    pub max_oom_retries: usize,
}

impl TiledVaeEncodePlan {
    fn step_down_on_oom(&self, t: usize, pix_h: usize, pix_w: usize) -> Option<Self> {
        let ratio = self.spatial_ratio.max(1);
        let grid = self
            .tile_size_px
            .and_then(|px| TileGridPlan::build(pix_h, pix_w, px, self.min_overlap_px, ratio).ok());
        let cur_batch = match &grid {
            Some(g) if t == 1 && g.all_tiles_same_size() => {
                self.tile_batch_size.min(g.num_tiles()).max(1)
            }
            _ => 1,
        };
        if cur_batch > 1 {
            return Some(Self {
                tile_batch_size: (cur_batch / 2).max(1),
                ..self.clone()
            });
        }
        if !self.allow_oom_tile_halving {
            return None;
        }
        let floor_px = self
            .min_tile_px
            .max(ratio.saturating_mul(2))
            .div_ceil(ratio)
            .saturating_mul(ratio);
        let cur_tile_px = self.tile_size_px.unwrap_or_else(|| pix_h.max(pix_w));
        if cur_tile_px <= floor_px {
            return None;
        }
        let next_tile_px = (((cur_tile_px / 2).max(floor_px) / ratio) * ratio).max(floor_px);
        if next_tile_px >= cur_tile_px {
            return None;
        }
        let max_ov = ((next_tile_px / 2) / ratio) * ratio;
        let next_overlap = if self.min_overlap_px < next_tile_px
            && self.min_overlap_px.is_multiple_of(ratio)
        {
            self.min_overlap_px.min(max_ov)
        } else {
            max_ov
        };
        Some(Self {
            tile_size_px: Some(next_tile_px),
            min_overlap_px: next_overlap,
            tile_batch_size: 1,
            ..self.clone()
        })
    }
}

fn latent_grid_for_encode(grid: &TileGridPlan, ratio: usize) -> AuthorResult<TileGridPlan> {
    let scale_axis = |a: &AxisTilePlan| -> AuthorResult<AxisTilePlan> {
        let overlaps = a
            .latent_overlaps(ratio)
            .map_err(|e| tiled_err("encode_causal_3d_tiled", e))?;
        Ok(AxisTilePlan {
            starts: a.starts.iter().map(|&s| s / ratio).collect(),
            lengths: a.lengths.iter().map(|&l| l / ratio).collect(),
            overlaps,
        })
    };
    Ok(TileGridPlan {
        y: scale_axis(&grid.y)?,
        x: scale_axis(&grid.x)?,
    })
}

async fn encode_causal_3d_clip_once<'r, F>(
    req: &mut Request<'r>,
    plan: &TiledVaeEncodePlan,
    ncthw: &[f32],
    shape: [usize; 5],
    act_dtype: DType,
    encode_tile_batch: &mut F,
) -> AuthorResult<(Vec<f32>, [usize; 5])>
where
    F: AsyncFnMut(&mut Request<'r>, &Tensor<'r>) -> AuthorResult<Tensor<'r>>,
{
    req.check_cancelled()?;
    let [b, c, t, h, w] = shape;
    if c != plan.in_channels {
        return Err(tiled_err(
            "encode_causal_3d_tiled",
            format!("input channels {c} != expected {}", plan.in_channels),
        ));
    }
    let ratio = plan.spatial_ratio;
    let grid = if let Some(tile_px) = plan.tile_size_px {
        if ratio == 0 || !h.is_multiple_of(ratio) || !w.is_multiple_of(ratio) {
            return Err(tiled_err(
                "encode_causal_3d_tiled",
                format!("spatial dims ({h}, {w}) must be divisible by spatial_ratio {ratio}"),
            ));
        }
        let g = TileGridPlan::build(h, w, tile_px, plan.min_overlap_px, ratio)
            .map_err(|e| tiled_err("encode_causal_3d_tiled", e))?;
        (g.num_tiles() > 1).then_some(g)
    } else {
        None
    };

    let Some(grid) = grid else {
        let x = req
            .import(HostTensor::from_f32_as(ncthw, shape.to_vec(), act_dtype)?)
            .await?;
        let out = encode_tile_batch(req, &x).await?;
        let host = req.readback(&out).await?;
        let out_sh: [usize; 5] = host.shape().try_into().map_err(|_| {
            tiled_err(
                "encode_causal_3d_tiled",
                format!("expected 5D encoded moments, got {:?}", host.shape()),
            )
        })?;
        return Ok((host.to_f32()?, out_sh));
    };

    let mut tile_coords = Vec::with_capacity(grid.num_tiles());
    for (&ys, &yl) in grid.y.starts.iter().zip(grid.y.lengths.iter()) {
        for (&xs, &xl) in grid.x.starts.iter().zip(grid.x.lengths.iter()) {
            tile_coords.push((ys, yl, xs, xl));
        }
    }

    // Upload the clip once and slice tiles on-device so every tile shares one recorded graph.
    let clip = req
        .import(HostTensor::from_f32_as(ncthw, shape.to_vec(), act_dtype)?)
        .await?;
    let batch = if t == 1 && grid.all_tiles_same_size() {
        plan.tile_batch_size.max(1)
    } else {
        1
    };
    let cut = req
        .compute_many(&clip, |ops, clip| {
            let tile = |&(ys, yl, xs, xl): &(usize, usize, usize, usize)| {
                ops.slice(ops.slice(clip, 3, ys, yl)?, 4, xs, xl)
            };
            let together = |tiles: &[(usize, usize, usize, usize)]| match tiles {
                [one] => tile(one),
                _ => ops.concat(
                    &tiles.iter().map(tile).collect::<AuthorResult<Vec<_>>>()?,
                    0,
                ),
            };
            tile_coords.chunks(batch).map(together).collect()
        })
        .await?;
    drop(clip);

    let mut encoded_tiles: Vec<(Vec<f32>, Vec<usize>)> = Vec::with_capacity(tile_coords.len());
    for row in cut.chunks(grid.num_cols().max(1)) {
        req.check_cancelled()?;
        let mut encoded = Vec::with_capacity(row.len());
        for tiles in row {
            encoded.push(encode_tile_batch(req, tiles).await?);
        }
        for host in req
            .readback_many(&encoded.iter().collect::<Vec<_>>())
            .await?
        {
            let (values, sh) = (host.to_f32()?, host.shape().to_vec());
            for at in (0..sh[0]).step_by(b) {
                encoded_tiles.push(
                    slice_axis_f32(&values, &sh, 0, at, b)
                        .map_err(|e| tiled_err("encode_causal_3d_tiled", e))?,
                );
            }
        }
    }

    let lat_grid = latent_grid_for_encode(&grid, ratio)?;
    let (stitched, st_sh) = stitch_decoded_tile_list(&encoded_tiles, &lat_grid, plan.blend_mode)?;
    let st5: [usize; 5] = st_sh.try_into().map_err(|_| {
        tiled_err(
            "encode_causal_3d_tiled",
            "stitched encoded moments were not 5D",
        )
    })?;
    Ok((stitched, st5))
}

async fn encode_causal_3d_clip_with_oom_retry<'r, F>(
    req: &mut Request<'r>,
    plan: &mut TiledVaeEncodePlan,
    ncthw: &[f32],
    shape: [usize; 5],
    act_dtype: DType,
    encode_tile_batch: &mut F,
) -> AuthorResult<(Vec<f32>, [usize; 5])>
where
    F: AsyncFnMut(&mut Request<'r>, &Tensor<'r>) -> AuthorResult<Tensor<'r>>,
{
    let (mut relieved, mut attempt) = (false, 0usize);
    loop {
        req.check_cancelled()?;
        match encode_causal_3d_clip_once(req, plan, ncthw, shape, act_dtype, encode_tile_batch)
            .await
        {
            Ok(out) => return Ok(out),
            Err(err) if is_cancelled_error(&err) => return Err(err),
            Err(err) if err.is_oom() && attempt < plan.max_oom_retries => {
                req.check_cancelled()?;
                let stepped = plan.step_down_on_oom(shape[2], shape[3], shape[4]);
                if stepped.is_none() && relieved {
                    return Err(err);
                }
                let next_tiles = stepped
                    .as_ref()
                    .map_or((plan.tile_batch_size, plan.tile_size_px), |n| {
                        (n.tile_batch_size, n.tile_size_px)
                    });
                log_tile_step_down(
                    req.distributed().rank().rank,
                    false,
                    attempt,
                    (plan.tile_batch_size, plan.tile_size_px),
                    next_tiles,
                    &err,
                );
                relieved = true;
                let _ = req.memory_phase(MemoryPhase::PreDecode {
                    min_free_bytes: 0,
                    aggressive: true,
                });
                if let Some(next) = stepped {
                    *plan = next;
                }
                attempt += 1;
            }
            Err(other) => return Err(other),
        }
    }
}

/// Encode a 1-frame image (`T == 1`) or multi-frame video (`T >= 1`) through a causal-3D VAE
/// encoder in `clip_length`-frame chunks (tail-padded with the final frame), with on-device 2D
/// spatial tiling, [`SpatialBlendMode`] / [`feather_1d`] stitching, trailing `token_drop`
/// trimming, cancellation checks, per-clip progress reporting, and optional OOM tile-halving.
pub async fn encode_causal_3d_tiled<'r, F>(
    req: &mut Request<'r>,
    plan: &TiledVaeEncodePlan,
    ncthw: &[f32],
    shape: [usize; 5],
    act_dtype: DType,
    progress_stage: &str,
    mut encode_tile_batch: F,
) -> AuthorResult<(Vec<f32>, [usize; 5])>
where
    F: AsyncFnMut(&mut Request<'r>, &Tensor<'r>) -> AuthorResult<Tensor<'r>>,
{
    req.check_cancelled()?;
    let expected_elems = shape
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .ok_or_else(|| tiled_err("encode_causal_3d_tiled", "input shape overflow"))?;
    if ncthw.len() != expected_elems {
        return Err(tiled_err(
            "encode_causal_3d_tiled",
            format!("input len {} != shape {shape:?} ({expected_elems})", ncthw.len()),
        ));
    }
    let num_frames = shape[2];
    let temp_plan = CausalTemporalEncodePlan::build(num_frames, plan.clip_length, plan.token_drop)
        .map_err(|e| tiled_err("encode_causal_3d_tiled", e))?;
    let mut active_plan = plan.clone();
    if temp_plan.single_frame {
        return encode_causal_3d_clip_with_oom_retry(
            req,
            &mut active_plan,
            ncthw,
            shape,
            act_dtype,
            &mut encode_tile_batch,
        )
        .await;
    }

    let t_start = Instant::now();
    if !progress_stage.is_empty() {
        req.stage(progress_stage);
    }

    let mut clip_moments: Vec<(Vec<f32>, Vec<usize>)> = Vec::with_capacity(temp_plan.num_clips);
    for c in 0..temp_plan.num_clips {
        req.check_cancelled()?;
        let start = c * temp_plan.clip_length;
        let available = num_frames.saturating_sub(start).min(temp_plan.clip_length);
        let (clip, csh) = if available == temp_plan.clip_length {
            slice_axis_f32(ncthw, &shape, 2, start, temp_plan.clip_length)
                .map_err(|e| tiled_err("encode_causal_3d_tiled", e))?
        } else {
            let pad = temp_plan.clip_length - available;
            let (head, head_sh) = slice_axis_f32(ncthw, &shape, 2, start, available)
                .map_err(|e| tiled_err("encode_causal_3d_tiled", e))?;
            let (last_f, last_sh) = slice_axis_f32(ncthw, &shape, 2, num_frames - 1, 1)
                .map_err(|e| tiled_err("encode_causal_3d_tiled", e))?;
            let mut parts: Vec<(&[f32], &[usize])> = Vec::with_capacity(1 + pad);
            parts.push((head.as_slice(), head_sh.as_slice()));
            for _ in 0..pad {
                parts.push((last_f.as_slice(), last_sh.as_slice()));
            }
            concat_axis_f32(&parts, 2).map_err(|e| tiled_err("encode_causal_3d_tiled", e))?
        };
        let csh5: [usize; 5] = csh.try_into().expect("sliced clip is 5D");
        let (m, msh) = encode_causal_3d_clip_with_oom_retry(
            req,
            &mut active_plan,
            &clip,
            csh5,
            act_dtype,
            &mut encode_tile_batch,
        )
        .await?;
        clip_moments.push((m, msh.to_vec()));
        req.progress(c + 1, temp_plan.num_clips, progress_stage);
    }

    let (all_m, all_sh) = if clip_moments.len() == 1 {
        clip_moments.into_iter().next().unwrap()
    } else {
        let refs: Vec<(&[f32], &[usize])> = clip_moments
            .iter()
            .map(|(d, s)| (d.as_slice(), s.as_slice()))
            .collect();
        concat_axis_f32(&refs, 2).map_err(|e| tiled_err("encode_causal_3d_tiled", e))?
    };

    let result = if temp_plan.token_drop > 0 {
        let t_lat = all_sh[2];
        if t_lat <= temp_plan.token_drop {
            return Err(tiled_err(
                "encode_causal_3d_tiled",
                format!(
                    "encoded latent length {t_lat} <= token_drop {}",
                    temp_plan.token_drop
                ),
            ));
        }
        let (trimmed, tr_sh) = slice_axis_f32(&all_m, &all_sh, 2, 0, t_lat - temp_plan.token_drop)
            .map_err(|e| tiled_err("encode_causal_3d_tiled", e))?;
        (trimmed, tr_sh.try_into().expect("trimmed moments are 5D"))
    } else {
        (all_m, all_sh.try_into().expect("moments are 5D"))
    };
    tracing::info!(
        num_frames,
        num_clips = temp_plan.num_clips,
        clip_length = temp_plan.clip_length,
        height = shape[3],
        width = shape[4],
        tiled = active_plan.tile_size_px.is_some(),
        total_ms = format_args!("{:.2}", t_start.elapsed().as_secs_f64() * 1000.0),
        "causal-3d tiled VAE encode complete"
    );
    Ok(result)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, VecDeque};
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::Duration;

    use strassen::author::facade::{SessionRequestHost, UlyssesTransport, with_request};
    use strassen::author::{AuthorSession, MemoryWeightResolver, OperationId, RequestSpec};
    use strassen::exec::ulysses::UlyssesRankConfig;
    use strassen::exec::{ExecError, HardwareBudget};

    use super::*;

    fn block_on<F: std::future::Future>(fut: F) -> F::Output {
        use std::task::{Context, Poll, Wake, Waker};
        struct NoopWake;
        impl Wake for NoopWake { fn wake(self: Arc<Self>) {} }
        let waker = Waker::from(Arc::new(NoopWake));
        let mut fut = std::pin::pin!(fut);
        match fut.as_mut().poll(&mut Context::from_waker(&waker)) {
            Poll::Ready(v) => v,
            Poll::Pending => panic!("tiled_vae test future yielded Pending"),
        }
    }

    struct TestGangBus {
        world_size: usize,
        bcasts: Mutex<Vec<Option<Vec<u8>>>>,
        bcast_cv: Condvar,
        gathers: Mutex<Vec<Vec<Option<Vec<u8>>>>>,
        gather_cv: Condvar,
        p2p: Mutex<BTreeMap<(usize, usize), VecDeque<Vec<u8>>>>,
        p2p_cv: Condvar,
        p2p_sends: AtomicUsize,
    }

    impl TestGangBus {
        fn new(world_size: usize) -> Arc<Self> {
            Arc::new(Self {
                world_size,
                bcasts: Mutex::new(Vec::new()),
                bcast_cv: Condvar::new(),
                gathers: Mutex::new(Vec::new()),
                gather_cv: Condvar::new(),
                p2p: Mutex::new(BTreeMap::new()),
                p2p_cv: Condvar::new(),
                p2p_sends: AtomicUsize::new(0),
            })
        }
        fn broadcast(&self, rank: usize, seq: usize, payload: Option<&[u8]>) -> AuthorResult<Vec<u8>> {
            let mut rounds = self.bcasts.lock().unwrap();
            while rounds.len() <= seq { rounds.push(None); }
            if rank == 0 {
                let bytes = payload.expect("rank 0 payload").to_vec();
                rounds[seq] = Some(bytes.clone());
                self.bcast_cv.notify_all();
                return Ok(bytes);
            }
            let (guard, t) = self.bcast_cv.wait_timeout_while(rounds, Duration::from_secs(5), |r| r[seq].is_none()).unwrap();
            assert!(!t.timed_out(), "rank {rank} bcast timeout seq {seq}");
            Ok(guard[seq].clone().unwrap())
        }
        fn gather_ragged(&self, rank: usize, seq: usize, local: &[u8], counts: &[usize]) -> AuthorResult<Option<Vec<u8>>> {
            let mut rounds = self.gathers.lock().unwrap();
            while rounds.len() <= seq { rounds.push(vec![None; self.world_size]); }
            rounds[seq][rank] = Some(local.to_vec());
            self.gather_cv.notify_all();
            if rank == 0 {
                let (guard, t) = self.gather_cv.wait_timeout_while(rounds, Duration::from_secs(5), |r| r[seq].iter().any(Option::is_none)).unwrap();
                assert!(!t.timed_out(), "rank 0 gather timeout seq {seq}");
                let mut out = Vec::new();
                for (r, &exp) in counts.iter().enumerate() {
                    let p = guard[seq][r].as_ref().unwrap();
                    assert_eq!(p.len(), exp);
                    out.extend_from_slice(p);
                }
                Ok(Some(out))
            } else {
                Ok(None)
            }
        }
        fn send_p2p(&self, src: usize, dst: usize, payload: &[u8]) -> AuthorResult<()> {
            self.p2p_sends.fetch_add(1, Ordering::SeqCst);
            self.p2p.lock().unwrap().entry((src, dst)).or_default().push_back(payload.to_vec());
            self.p2p_cv.notify_all();
            Ok(())
        }
        fn recv_p2p(&self, src: usize, dst: usize, byte_len: usize) -> AuthorResult<Vec<u8>> {
            let (mut guard, t) = self.p2p_cv.wait_timeout_while(
                self.p2p.lock().unwrap(),
                Duration::from_secs(5),
                |m| m.get(&(src, dst)).is_none_or(VecDeque::is_empty),
            ).unwrap();
            assert!(!t.timed_out(), "rank {dst} p2p recv timeout from {src}");
            let msg = guard.get_mut(&(src, dst)).unwrap().pop_front().unwrap();
            assert_eq!(msg.len(), byte_len);
            Ok(msg)
        }
    }

    struct TestGangTransport {
        rank_cfg: UlyssesRankConfig,
        bus: Arc<TestGangBus>,
        bcast_seq: usize,
        gather_seq: usize,
    }

    impl UlyssesTransport for TestGangTransport {
        fn ulysses_rank(&self) -> UlyssesRankConfig { self.rank_cfg }
        fn ulysses_broadcast_bytes(&mut self, p: Option<&[u8]>) -> AuthorResult<Vec<u8>> {
            let s = self.bcast_seq;
            self.bcast_seq += 1;
            self.bus.broadcast(self.rank_cfg.rank, s, p)
        }
        fn ulysses_gather_bytes_ragged(&mut self, local: &[u8], counts: &[usize]) -> AuthorResult<Option<Vec<u8>>> {
            let s = self.gather_seq;
            self.gather_seq += 1;
            self.bus.gather_ragged(self.rank_cfg.rank, s, local, counts)
        }
        fn ulysses_send_bytes(&mut self, dst: usize, payload: &[u8]) -> AuthorResult<()> {
            self.bus.send_p2p(self.rank_cfg.rank, dst, payload)
        }
        fn ulysses_recv_bytes(&mut self, src: usize, len: usize) -> AuthorResult<Vec<u8>> {
            self.bus.recv_p2p(src, self.rank_cfg.rank, len)
        }
    }

    fn run_gang<R: Send>(world_size: usize, f: impl Fn(usize, &mut Request<'_>) -> R + Sync) -> (Vec<R>, Arc<TestGangBus>, Vec<Arc<AtomicUsize>>, Vec<Arc<AtomicUsize>>) {
        let bus = TestGangBus::new(world_size);
        let reliefs: Vec<_> = (0..world_size).map(|_| Arc::new(AtomicUsize::new(0))).collect();
        let inspects: Vec<_> = (0..world_size).map(|_| Arc::new(AtomicUsize::new(0))).collect();
        let results = std::thread::scope(|s| {
            let handles: Vec<_> = (0..world_size).map(|rank| {
                let (bus, relief, inspect, f) = (Arc::clone(&bus), Arc::clone(&reliefs[rank]), Arc::clone(&inspects[rank]), &f);
                s.spawn(move || {
                    let resolver = MemoryWeightResolver::new();
                    let spec = RequestSpec::new(100 + rank as u64, OperationId::new("test", "tiled_vae"), HardwareBudget {
                        usable_vram_bytes: 1 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0,
                    });
                    let mut session = AuthorSession::new(strassen::Engine::cpu(strassen::SmArch::Sm89), spec);
                    let mut host = SessionRequestHost::new(&mut session)
                        .with_resolver(&resolver)
                        .with_ulysses_transport(TestGangTransport {
                            rank_cfg: UlyssesRankConfig { rank, world_size },
                            bus, bcast_seq: 0, gather_seq: 0,
                        })
                        .with_memory_phase_observer(move |phase| match phase {
                            MemoryPhase::Inspect => { inspect.fetch_add(1, Ordering::SeqCst); }
                            MemoryPhase::PreDecode { aggressive: true, .. } => { relief.fetch_add(1, Ordering::SeqCst); }
                            _ => {}
                        });
                    with_request(&mut host, |req| f(rank, req))
                })
            }).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        (results, bus, reliefs, inspects)
    }

    fn synthetic_decode_5d(tiles_f32: &[f32], sh: &[usize], sr: usize, tr: usize) -> HostTensor {
        let ([b, c, t, h, w], ot, oh, ow) = ([sh[0], sh[1], sh[2], sh[3], sh[4]], sh[2] * tr, sh[3] * sr, sh[4] * sr);
        let mut out = vec![0.0_f32; b * 3 * ot * oh * ow];
        for bi in 0..b {
            for oc in 0..3 {
                for ti in 0..ot {
                    for y in 0..oh {
                        for x in 0..ow {
                            let src = (((bi * c + (oc % c)) * t + ti / tr) * h + y / sr) * w + x / sr;
                            out[(((bi * 3 + oc) * ot + ti) * oh + y) * ow + x] = tiles_f32[src] + 0.01 * (ti % tr) as f32;
                        }
                    }
                }
            }
        }
        HostTensor::from_f32_as(&out, [b, 3, ot, oh, ow], DType::Bf16).unwrap()
    }

    #[test]
    fn temporal_window_plan_covers_all_degrees_and_ragged_tails() {
        for &n in &[1usize, 2, 7, 14, 21] {
            for &w in &[1usize, 2, 4, 7, 8] {
                let p = TemporalWindowPlan::build(n, w);
                assert_eq!((p.num_windows, p.world_size, p.active_ranks()), (n, w, n.min(w)));
                let seen: Vec<usize> = p.slices.iter().flat_map(|s| s.window_start..s.window_end).collect();
                assert_eq!(seen, (0..n).collect::<Vec<_>>());
                if n > w && !n.is_multiple_of(w) {
                    assert_eq!(p.slices[0].len(), n / w);
                }
            }
        }
        let lens = |n, w| TemporalWindowPlan::build(n, w).slices.into_iter().map(|s| s.len()).collect::<Vec<_>>();
        assert_eq!(lens(7, 4), vec![1, 2, 2, 2]);
        assert_eq!(lens(7, 8), vec![1, 1, 1, 1, 1, 1, 1, 0]);
        assert_eq!(lens(21, 8), vec![2, 3, 3, 3, 3, 3, 2, 2]);
    }

    #[test]
    fn spatial_blend_modes_preserve_constant_fields_and_seam_continuity() {
        let grid = TileGridPlan::build(20, 28, 12, 4, 2).unwrap();
        let (nr, nc, th, tw) = (grid.num_rows(), grid.num_cols(), grid.y.lengths[0], grid.x.lengths[0]);
        for cosine in [false, true] {
            let (wl, wr) = (feather_1d(12, 0, 4, cosine), feather_1d(12, 4, 0, cosine));
            for k in 0..4 {
                assert!(((wl[8 + k] + wr[k]) - 1.0).abs() < 1e-6);
            }
        }
        let const_tile = vec![0.375_f32; nr * nc * 3 * th * tw];
        let ht_f32 = HostTensor::from_f32(&const_tile, [nr * nc, 3, th, tw]).unwrap();
        let ht_bf16 = HostTensor::from_f32_as(&const_tile, [nr * nc, 3, th, tw], DType::Bf16).unwrap();
        for mode in [SpatialBlendMode::EndpointRamp, SpatialBlendMode::FeatherAccum, SpatialBlendMode::CosineFeather, SpatialBlendMode::HaloCrop] {
            for ht in [&ht_f32, &ht_bf16] {
                let (out, sh) = stitch_host_tiles(ht, &grid, mode).unwrap();
                assert_eq!(sh, vec![1, 3, 20, 28]);
                assert!(out.iter().all(|&v| (v - 0.375).abs() < 1e-5));
            }
        }
        let mut ramp = vec![0.0_f32; nr * nc * 3 * th * tw];
        for r in 0..nr {
            for c in 0..nc {
                let base = (r * nc + c) * 3 * th * tw;
                ramp[base..base + 3 * th * tw].fill((r * 10 + c) as f32);
            }
        }
        let ramp_ht = HostTensor::from_f32(&ramp, [nr * nc, 3, th, tw]).unwrap();
        for mode in [SpatialBlendMode::FeatherAccum, SpatialBlendMode::CosineFeather] {
            let (stitched, _) = stitch_host_tiles(&ramp_ht, &grid, mode).unwrap();
            for x in 1..28 {
                assert!(stitched[x] + 1e-5 >= stitched[x - 1]);
            }
            assert!((stitched[0] - 0.0).abs() < 1e-5 && (stitched[27] - (nc - 1) as f32).abs() < 1e-5);
        }
    }

    #[test]
    fn step_down_on_oom_ladders_batch_spatial_halving_and_vram_gating() {
        // 2x2 grid (num_tiles = 4) with oversized tile_batch_size = 16: must clamp to eff_cur = 4
        // and step straight 16 -> 2 -> 1 without burning retries on no-op 8 or 4 halvings.
        let base_2x2 = TiledVaePlan {
            pix_h: 960, pix_w: 960, out_channels: 3, spatial_ratio: 8, tile_size_px: Some(512),
            min_overlap_px: 64, blend_mode: SpatialBlendMode::FeatherAccum, tile_batch_size: 16,
            temporal: None, pixel_mean: [0.5; 3], pixel_std: [0.5; 3],
        };
        assert_eq!(base_2x2.spatial_grid().unwrap().unwrap().num_tiles(), 4);
        let fixed = TiledVaeOomPolicy { min_tile_batch: 1, allow_tile_halving: false, min_tile_px: 128, max_retries: 3, ..Default::default() };
        let p1 = base_2x2.step_down_on_oom(&fixed).unwrap();
        let p2 = p1.step_down_on_oom(&fixed).unwrap();
        assert_eq!((p1.tile_batch_size, p2.tile_batch_size, p2.tile_size_px), (2, 1, Some(512)));
        assert!(p2.step_down_on_oom(&fixed).is_none());

        let halving = TiledVaeOomPolicy { allow_tile_halving: true, ..fixed };
        let t1 = p2.step_down_on_oom(&halving).unwrap();
        let t2 = t1.step_down_on_oom(&halving).unwrap();
        assert_eq!((t1.tile_size_px, t2.tile_size_px, t2.min_overlap_px), (Some(256), Some(128), 64));
        assert!(t2.step_down_on_oom(&halving).is_none());

        // Untiled (num_tiles = 1) with tile_batch_size = 8 must skip batch halvings and halve tile_size_px directly.
        let untiled_hi_batch = TiledVaePlan { pix_h: 1024, pix_w: 1024, tile_size_px: None, tile_batch_size: 8, ..base_2x2 };
        assert_eq!(untiled_hi_batch.step_down_on_oom(&halving).unwrap().tile_size_px, Some(512));
        assert!(untiled_hi_batch.step_down_on_oom(&fixed).is_none());

        let gib = 1024 * 1024 * 1024_u64;
        assert!(should_release_ephemera_for_vram(0, 2 * gib, DEFAULT_RETAIN_EPHEMERA_HEADROOM_BYTES));
        assert!(should_release_ephemera_for_vram(0, 0, DEFAULT_GATHER_EPHEMERA_HEADROOM_BYTES));
        assert!(should_release_ephemera_for_vram(3 * gib, 2 * gib, DEFAULT_RETAIN_EPHEMERA_HEADROOM_BYTES));
        assert!(!should_release_ephemera_for_vram(4 * gib, 2 * gib, DEFAULT_RETAIN_EPHEMERA_HEADROOM_BYTES));
        assert!(should_release_ephemera_for_vram(100 * gib, u64::MAX, DEFAULT_RETAIN_EPHEMERA_HEADROOM_BYTES));
    }

    #[test]
    fn layer1_spatial_tiled_oom_retry_steps_down_tiles_and_never_retries_cancel() {
        let plan = TiledVaePlan {
            pix_h: 32, pix_w: 32, out_channels: 3, spatial_ratio: 2, tile_size_px: Some(32),
            min_overlap_px: 4, blend_mode: SpatialBlendMode::FeatherAccum, tile_batch_size: 1,
            temporal: None, pixel_mean: [0.5; 3], pixel_std: [0.5; 3],
        };
        let oom = TiledVaeOomPolicy { min_tile_batch: 1, allow_tile_halving: true, min_tile_px: 8, max_retries: 3, ..Default::default() };
        let z = vec![0.25_f32; 3 * 16 * 16];

        let (res, _, reliefs, _) = run_gang(1, |_, req| {
            let mut st = (Vec::<usize>::new(), 0usize);
            let (out, out_sh) = block_on(decode_spatial_tiled_with_oom_retry(
                req, &plan, &oom, &z, &[1, 3, 16, 16],
                &mut st,
                |s, plan| { s.1 += 1; assert_eq!(plan.num_tiles(), 9); Ok(()) },
                async |_, s, tiles, sh| {
                    s.0.push(sh[2] * 2);
                    if sh[2] > 8 {
                        return Err(AuthorError::Exec(ExecError::OutOfMemory { location: "l1_oom".into(), requested_bytes: 512 << 20, available_bytes: 128 << 20, short: Shortage::of(Memory::Gpu, ShortAt::Step) }));
                    }
                    let (oh, ow) = (sh[2] * 2, sh[3] * 2);
                    let mut out = vec![0.0_f32; sh[0] * 3 * oh * ow];
                    for c in 0..3 { for y in 0..oh { for x in 0..ow { out[(c * oh + y) * ow + x] = tiles[(c * sh[2] + y / 2) * sh[3] + x / 2]; } } }
                    HostTensor::from_f32(&out, [sh[0], 3, oh, ow])
                },
            ))?;
            Ok::<_, AuthorError>((out, out_sh, st.0, st.1))
        });
        let (out, out_sh, seen_h, resets) = res.into_iter().next().unwrap().unwrap();
        assert_eq!((out_sh, resets, reliefs[0].load(Ordering::SeqCst), seen_h[0]), (vec![1, 3, 32, 32], 1, 1, 32));
        assert!(seen_h[1..].iter().all(|&h| h == 16) && out.iter().all(|&v| (v - 0.25).abs() < 1e-5));

        let (cres, _, creliefs, _) = run_gang(1, |_, req| {
            let mut st = (0usize, 0usize);
            let r = block_on(decode_spatial_tiled_with_oom_retry(
                req, &plan, &oom, &z, &[1, 3, 16, 16],
                &mut st,
                |s, _| { s.1 += 1; Ok(()) },
                async |_, s, _, _| { s.0 += 1; Err(AuthorError::Cancelled) },
            ));
            (r, st.0, st.1)
        });
        let (cr, attempts, resets) = cres.into_iter().next().unwrap();
        assert!(matches!(cr, Err(AuthorError::Cancelled)));
        assert_eq!((attempts, resets, creliefs[0].load(Ordering::SeqCst)), (1, 0, 0));
    }

    #[test]
    fn distributed_tiled_decode_is_bit_exact_and_recovers_collectively_from_rank_k_oom() {
        let temporal = CausalTemporalDecodePlan::with_params(17, 17, 4, 3).unwrap();
        let latent_shape = [1usize, 3, 17, 10, 14];
        let z_raw: Vec<f32> = (0..latent_shape.iter().product()).map(|i| ((i as f32) * 0.137).sin() * 1.5).collect();
        let z_ref = HostTensor::from_f32_as(&z_raw, latent_shape.to_vec(), DType::Bf16).unwrap().to_f32().unwrap();
        let plan = TiledVaePlan {
            pix_h: 20, pix_w: 28, out_channels: 3, spatial_ratio: 2, tile_size_px: Some(12),
            min_overlap_px: 4, blend_mode: SpatialBlendMode::EndpointRamp, tile_batch_size: 4,
            temporal: Some(temporal.clone()), pixel_mean: [0.485, 0.456, 0.406], pixel_std: [0.229, 0.224, 0.225],
        };
        let oom = TiledVaeOomPolicy { min_tile_batch: 1, max_retries: 2, gather_ephemera_headroom_bytes: 0, vram_already_prepared: true, ..Default::default() };

        let (ref_res, ref_bus, _, ref_inspects) = run_gang(1, |_, req| {
            let mut rgb = Vec::new();
            let f = block_on(decode_tiled_distributed(
                req, Some(plan.clone()), Some(oom), true, DType::Bf16, Some((&z_ref, latent_shape)),
                &mut rgb, |b| { b.clear(); Ok(()) }, |b, ch| { b.extend_from_slice(&ch.data); Ok(()) },
                async |_, _, tiles, sh| Ok(synthetic_decode_5d(tiles, sh, 2, 4)),
            ))?;
            Ok::<_, AuthorError>((f, rgb))
        });
        assert_eq!((ref_bus.p2p_sends.load(Ordering::SeqCst), ref_inspects[0].load(Ordering::SeqCst)), (0, 0));
        let (ref_frames, ref_rgb) = ref_res.into_iter().next().unwrap().unwrap();
        assert_eq!((ref_frames, ref_rgb.len()), (temporal.output_frames, temporal.output_frames * 20 * 28 * 3));

        for &w in &[2usize, 4usize] {
            let (oom_once, r0_resets) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let (res, bus, reliefs, inspects) = run_gang(w, |rank, req| {
                let mut st = (Vec::<u8>::new(), Vec::<usize>::new());
                let f = block_on(decode_tiled_distributed(
                    req, (rank == 0).then(|| plan.clone()), (rank == 0).then_some(oom), true, DType::Bf16,
                    (rank == 0).then_some((&z_ref, latent_shape)), &mut st,
                    |s| { s.0.clear(); if rank == 0 { r0_resets.fetch_add(1, Ordering::SeqCst); } Ok(()) },
                    |s, ch| { s.0.extend_from_slice(&ch.data); Ok(()) },
                    async |_, s, tiles, sh| {
                        s.1.push(sh[0]);
                        if w == 4 && rank == 1 && oom_once.fetch_add(1, Ordering::SeqCst) == 0 {
                            return Err(AuthorError::Exec(ExecError::OutOfMemory { location: "r1_oom".into(), requested_bytes: 512 << 20, available_bytes: 64 << 20, short: Shortage::of(Memory::Gpu, ShortAt::Step) }));
                        }
                        Ok(synthetic_decode_5d(tiles, sh, 2, 4))
                    },
                ))?;
                Ok::<_, AuthorError>((f, st.0, st.1))
            });
            assert!(bus.p2p_sends.load(Ordering::SeqCst) > 0);
            // Rank 0 skipped duplicate initial probe (`vram_already_prepared: true`), while active
            // followers deserialized `vram_already_prepared == false` and ran their own probe once.
            assert_eq!((inspects[0].load(Ordering::SeqCst), inspects[1].load(Ordering::SeqCst)), (0, 1));
            let (f0, rgb0, batches0) = res[0].as_ref().unwrap();
            assert_eq!((*f0, rgb0), (ref_frames, &ref_rgb));
            assert!(res[1..].iter().all(|r| r.as_ref().unwrap().0 == 0));
            if w == 4 {
                assert_eq!(r0_resets.load(Ordering::SeqCst), 1);
                assert!(reliefs.iter().all(|c| c.load(Ordering::SeqCst) == 1));
                assert_eq!((batches0.first().copied(), batches0.last().copied()), (Some(3), Some(1)));
            }
        }
    }

    #[test]
    fn distributed_not_ready_fallback_and_non_oom_peer_failure_never_hang() {
        let temporal = CausalTemporalDecodePlan::with_params(12, 17, 4, 3).unwrap();
        let shape = [1usize, 3, 12, 4, 4];
        let z = vec![0.1_f32; shape.iter().product()];
        let plan = TiledVaePlan {
            pix_h: 8, pix_w: 8, out_channels: 3, spatial_ratio: 2, tile_size_px: None, min_overlap_px: 0,
            blend_mode: SpatialBlendMode::EndpointRamp, tile_batch_size: 1, temporal: Some(temporal.clone()),
            pixel_mean: [0.5; 3], pixel_std: [0.5; 3],
        };
        let oom = TiledVaeOomPolicy { gather_ephemera_headroom_bytes: 0, ..Default::default() };

        let follower_calls = AtomicUsize::new(0);
        let (res, bus, _, _) = run_gang(2, |rank, req| {
            block_on(decode_tiled_distributed(
                req, (rank == 0).then(|| plan.clone()), (rank == 0).then_some(oom), rank == 0, DType::Bf16,
                (rank == 0).then_some((&z, shape)), &mut (), |_| Ok(()), |_, _| Ok(()),
                async |_, _, tiles, sh| {
                    if rank > 0 { follower_calls.fetch_add(1, Ordering::SeqCst); }
                    Ok(synthetic_decode_5d(tiles, sh, 2, 4))
                },
            ))
        });
        assert_eq!((res[0].as_ref().unwrap(), res[1].as_ref().unwrap(), follower_calls.load(Ordering::SeqCst), bus.p2p_sends.load(Ordering::SeqCst)), (&temporal.output_frames, &0, 0, 0));

        let (err_res, _, _, _) = run_gang(2, |rank, req| {
            block_on(decode_tiled_distributed(
                req, (rank == 0).then(|| plan.clone()), (rank == 0).then_some(oom), true, DType::Bf16,
                (rank == 0).then_some((&z, shape)), &mut (), |_| Ok(()), |_, _| Ok(()),
                async |_, _, tiles, sh| {
                    if rank == 1 { return Err(AuthorError::MissingWeight { slot: "vae".into(), key: "decoder.conv_out".into() }); }
                    Ok(synthetic_decode_5d(tiles, sh, 2, 4))
                },
            ))
        });
        assert!(matches!(err_res[0], Err(AuthorError::InvalidOp { .. })));
        assert!(matches!(err_res[1], Err(AuthorError::MissingWeight { .. })));
    }

    #[test]
    fn distributed_rank0_upfront_validation_reset_failure_and_cancel_never_hang() {
        let temporal = CausalTemporalDecodePlan::with_params(12, 17, 4, 3).unwrap();
        let shape = [1usize, 3, 12, 4, 4];
        let z = vec![0.1_f32; shape.iter().product()];
        let base_plan = TiledVaePlan {
            pix_h: 8, pix_w: 8, out_channels: 3, spatial_ratio: 2, tile_size_px: None, min_overlap_px: 0,
            blend_mode: SpatialBlendMode::EndpointRamp, tile_batch_size: 1, temporal: Some(temporal),
            pixel_mean: [0.5; 3], pixel_std: [0.5; 3],
        };
        let oom = TiledVaeOomPolicy { max_retries: 2, gather_ephemera_headroom_bytes: 0, ..Default::default() };

        // 1. W = 1 upfront batch != 1 fails fast before any GPU decode call.
        let b2_shape = [2usize, 3, 12, 4, 4];
        let z_b2 = vec![0.1_f32; b2_shape.iter().product()];
        let decode_calls = AtomicUsize::new(0);
        let (w1_res, _, _, _) = run_gang(1, |_, req| {
            block_on(decode_tiled_distributed(
                req, Some(base_plan.clone()), Some(oom), true, DType::Bf16, Some((&z_b2, b2_shape)),
                &mut (), |_| Ok(()), |_, _| Ok(()),
                async |_, _, tiles, sh| { decode_calls.fetch_add(1, Ordering::SeqCst); Ok(synthetic_decode_5d(tiles, sh, 2, 4)) },
            ))
        });
        assert!(matches!(w1_res[0], Err(AuthorError::InvalidOp { .. })));
        assert_eq!(decode_calls.load(Ordering::SeqCst), 0);

        // 2. W = 2 rank-0 upfront validation errors (non-finite stats, batch != 1, missing plan,
        //    and unsupported wire_dtype cast) all signal `all_true(false)` so followers exit Ok(0).
        let bad_cases: Vec<(Option<TiledVaePlan>, DType, &[f32], [usize; 5])> = vec![
            (Some(TiledVaePlan { pixel_mean: [f32::NAN, 0.5, 0.5], ..base_plan.clone() }), DType::Bf16, &z, shape),
            (Some(base_plan.clone()), DType::Bf16, &z_b2, b2_shape),
            (None, DType::Bf16, &z, shape),
            (Some(base_plan.clone()), DType::I32, &z, shape),
        ];
        for (bad_plan, wire_dt, bad_z, bad_sh) in bad_cases {
            let (res, bus, _, _) = run_gang(2, |rank, req| {
                block_on(decode_tiled_distributed(
                    req, if rank == 0 { bad_plan.clone() } else { None }, (rank == 0).then_some(oom), true, wire_dt,
                    (rank == 0).then_some((bad_z, bad_sh)), &mut (), |_| Ok(()), |_, _| Ok(()),
                    async |_, _, _, _| -> AuthorResult<HostTensor> {
                        panic!("decode_tile_batch must not run on upfront error")
                    },
                ))
            });
            assert!(matches!(res[0], Err(AuthorError::InvalidOp { .. })));
            assert_eq!(res[1].as_ref().unwrap(), &0);
            assert_eq!(bus.p2p_sends.load(Ordering::SeqCst), 0);
        }

        // 3. W = 2 rank-0 `on_reset` failure during collective OOM retry unblocks follower cleanly.
        let oom_once = AtomicUsize::new(0);
        let (reset_err, _, _, _) = run_gang(2, |rank, req| {
            block_on(decode_tiled_distributed(
                req, (rank == 0).then(|| base_plan.clone()), (rank == 0).then_some(oom), true, DType::Bf16,
                (rank == 0).then_some((&z, shape)), &mut (),
                |_| {
                    if rank == 0 {
                        Err(AuthorError::InvalidOp { op: "mp4_restart".into(), detail: "disk full".into() })
                    } else {
                        Ok(())
                    }
                },
                |_, _| Ok(()),
                async |_, _, tiles, sh| {
                    if rank == 1 && oom_once.fetch_add(1, Ordering::SeqCst) == 0 {
                        return Err(AuthorError::Exec(ExecError::OutOfMemory { location: "r1_oom".into(), requested_bytes: 512 << 20, available_bytes: 64 << 20, short: Shortage::of(Memory::Gpu, ShortAt::Step) }));
                    }
                    Ok(synthetic_decode_5d(tiles, sh, 2, 4))
                },
            ))
        });
        assert!(matches!(reset_err[0], Err(AuthorError::InvalidOp { ref op, .. }) if op == "mp4_restart"));
        assert!(matches!(reset_err[1], Err(AuthorError::Cancelled)));

        // 4. Layer-2 cancellation (`AuthorError::Cancelled`) propagates immediately with 0 retries/reliefs.
        let (cancel_resets, cancel_attempts) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let (cancel_res, cancel_bus, cancel_reliefs, _) = run_gang(2, |rank, req| {
            block_on(decode_tiled_distributed(
                req, (rank == 0).then(|| base_plan.clone()), (rank == 0).then_some(oom), true, DType::Bf16,
                (rank == 0).then_some((&z, shape)), &mut (),
                |_| { cancel_resets.fetch_add(1, Ordering::SeqCst); Ok(()) },
                |_, _| Ok(()),
                async |_, _, _, _| { cancel_attempts.fetch_add(1, Ordering::SeqCst); Err(AuthorError::Cancelled) },
            ))
        });
        assert!(matches!(cancel_res[0], Err(AuthorError::Cancelled)));
        assert!(matches!(cancel_res[1], Err(AuthorError::Cancelled)));
        assert_eq!((cancel_attempts.load(Ordering::SeqCst), cancel_resets.load(Ordering::SeqCst), cancel_bus.p2p_sends.load(Ordering::SeqCst)), (2, 0, 0));
        assert!(cancel_reliefs.iter().all(|c| c.load(Ordering::SeqCst) == 0));
    }

    #[test]
    fn stitch_host_tiles_f32_endpoint_ramp_matches_stitch_tiles_f32() {
        let grid = TileGridPlan::build(20, 24, 12, 4, 4).unwrap();
        let (nr, nc) = (grid.num_rows(), grid.num_cols());
        let (th, tw) = (grid.y.lengths[0], grid.x.lengths[0]);
        assert!(grid.all_tiles_same_size());
        let shape = vec![nr * nc, 3, th, tw];
        let vals: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|i| ((i as f32 * 0.173).cos()) * 1.5 + (i as f32) * 1e-6)
            .collect();
        let host = HostTensor::from_f32(&vals, shape.clone()).unwrap();
        let (fast, fast_sh) = stitch_host_tiles(&host, &grid, SpatialBlendMode::EndpointRamp).unwrap();

        let mut rows = Vec::with_capacity(nr);
        for r in 0..nr {
            let mut row = Vec::with_capacity(nc);
            for c in 0..nc {
                row.push(slice_axis_f32(&vals, &shape, 0, r * nc + c, 1).unwrap());
            }
            rows.push(row);
        }
        let (ref_vals, ref_sh) = stitch_tiles_f32(&rows, &grid.y.overlaps, &grid.x.overlaps).unwrap();
        assert_eq!(fast_sh, ref_sh);
        assert_eq!(fast.len(), ref_vals.len());
        for (i, (&a, &b)) in fast.iter().zip(&ref_vals).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "F32 stitch_host_tiles mismatch at {i}: {a} vs {b}");
        }
    }

    #[test]
    fn distributed_mp4_sink_recovers_from_follower_oom_rejects_empty_and_leaves_no_unfinished_file() {
        use strassen_media::mux::{Mp4AudioConfig, Mp4Reader};

        if !ffmpeg_available() {
            return;
        }
        let temporal = CausalTemporalDecodePlan::with_params(12, 17, 4, 3).unwrap();
        let total_frames = temporal.output_frames; // 39 frames across 2 windows
        let shape = [1usize, 3, 12, 4, 4];
        let z = vec![0.15_f32; shape.iter().product()];
        let plan = TiledVaePlan {
            pix_h: 64,
            pix_w: 64,
            out_channels: 3,
            spatial_ratio: 16,
            tile_size_px: None,
            min_overlap_px: 0,
            blend_mode: SpatialBlendMode::EndpointRamp,
            tile_batch_size: 1,
            temporal: Some(temporal),
            pixel_mean: [0.5; 3],
            pixel_std: [0.5; 3],
        };
        let oom = TiledVaeOomPolicy {
            max_retries: 2,
            gather_ephemera_headroom_bytes: 0,
            ..Default::default()
        };
        let list_dir_entries = |dir: &Path| -> Vec<String> {
            let mut names: Vec<String> = std::fs::read_dir(dir)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            names.sort();
            names
        };

        // (a) W=2 follower OOM triggers collective retry resetting slicer & MP4 writer with exact
        //     non-duplicate sliced frame count and audio.
        let dir_ok = tempfile::tempdir().unwrap();
        let out_ok = dir_ok.path().join("ok.mp4");
        let (deliver_start, deliver_end) = (5usize, total_frames - 4);
        let expected_delivered = deliver_end - deliver_start;
        let audio_len = ((expected_delivered as f64 / 24.0) * 32_000.0).round() as usize;
        let left = vec![0.1_f32; audio_len];
        let right = vec![-0.1_f32; audio_len];
        let follower_oom_once = AtomicUsize::new(0);
        let r0_resets = AtomicUsize::new(0);

        let (res, _, _, _) = run_gang(2, |rank, req| {
            let mut cfg = Mp4StreamWriterConfig::new(&out_ok, 64, 64).with_preset("ultrafast");
            cfg.fps = 24;
            cfg.audio = Mp4AudioConfig { sample_rate: 32_000, bitrate_kbps: 128 };
            let sink = DistributedMp4Sink::new(cfg)
                .with_audio(Some((&left, &right)))
                .with_frame_range(deliver_start, deliver_end);
            block_on(decode_tiled_distributed_to_mp4(
                req,
                (rank == 0).then(|| plan.clone()),
                (rank == 0).then_some(oom),
                true,
                DType::Bf16,
                (rank == 0).then_some((&z, shape)),
                (rank == 0).then_some(sink),
                &mut 0usize,
                |seen| {
                    *seen = 0;
                    if rank == 0 {
                        r0_resets.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(())
                },
                |seen, ch| {
                    *seen += ch.num_frames;
                    Ok(ch)
                },
                async |_, _, _, sh| {
                    if rank == 1 && follower_oom_once.fetch_add(1, Ordering::SeqCst) == 0 {
                        return Err(AuthorError::Exec(ExecError::OutOfMemory {
                            location: "follower_mp4_oom".into(),
                            requested_bytes: 512 << 20,
                            available_bytes: 64 << 20,
                            short: Shortage::of(Memory::Gpu, ShortAt::Step),
                        }));
                    }
                    let ot = sh[2] * 4;
                    HostTensor::from_f32(
                        &vec![0.0_f32; sh[0] * 3 * ot * 64 * 64],
                        [sh[0], 3, ot, 64, 64],
                    )
                },
            ))
        });
        assert_eq!(r0_resets.load(Ordering::SeqCst), 1);
        let summary = res[0].as_ref().unwrap().as_ref().expect("rank 0 summary");
        assert!(res[1].as_ref().unwrap().is_none(), "follower returns Ok(None)");
        assert_eq!(summary.output_path, out_ok);
        assert_eq!(summary.frames_written, expected_delivered);
        assert_eq!(summary.audio_samples_written, audio_len);
        assert!(summary.has_audio);
        let probe = Mp4Reader::probe(&out_ok).unwrap();
        assert_eq!(probe.frame_count, Some(expected_delivered as u64));
        assert!(probe.has_audio);
        assert_eq!(list_dir_entries(dir_ok.path()), vec!["ok.mp4".to_owned()]);

        // (b) Zero-delivered-frame and out-of-range windows fail fast on W=2 without hanging
        //     followers and without creating a file.
        for (s, e) in [(0usize, 0usize), (10, 10), (0, total_frames + 1)] {
            let dir_bad = tempfile::tempdir().unwrap();
            let out_bad = dir_bad.path().join("bad.mp4");
            let (bad_res, _, _, _) = run_gang(2, |rank, req| {
                let sink = DistributedMp4Sink::new(
                    Mp4StreamWriterConfig::new(&out_bad, 64, 64).with_preset("ultrafast"),
                )
                .with_frame_range(s, e);
                block_on(decode_tiled_distributed_to_mp4(
                    req,
                    (rank == 0).then(|| plan.clone()),
                    (rank == 0).then_some(oom),
                    true,
                    DType::Bf16,
                    (rank == 0).then_some((&z, shape)),
                    (rank == 0).then_some(sink),
                    &mut (),
                    |_| Ok(()),
                    |_, ch| Ok(ch),
                    async |_, _, _, _| -> AuthorResult<HostTensor> {
                        panic!("decode must not run on invalid delivery range")
                    },
                ))
            });
            assert!(matches!(bad_res[0], Err(AuthorError::InvalidOp { .. })));
            assert!(matches!(bad_res[1], Ok(None)));
            assert!(!out_bad.exists());
            assert!(list_dir_entries(dir_bad.path()).is_empty());
        }

        // (c) The unfinished file is gone after OOM exhaustion, cancellation, or chunk-transform failure.
        for fail_mode in ["oom_exhausted", "cancelled", "chunk_err"] {
            let dir_fail = tempfile::tempdir().unwrap();
            let out_fail = dir_fail.path().join("never_finished.mp4");
            let oom_0 = TiledVaeOomPolicy { max_retries: 0, ..oom };
            let (fail_res, _, _, _) = run_gang(2, |rank, req| {
                let sink = DistributedMp4Sink::new(
                    Mp4StreamWriterConfig::new(&out_fail, 64, 64).with_preset("ultrafast"),
                );
                block_on(decode_tiled_distributed_to_mp4(
                    req,
                    (rank == 0).then(|| plan.clone()),
                    (rank == 0).then_some(oom_0),
                    true,
                    DType::Bf16,
                    (rank == 0).then_some((&z, shape)),
                    (rank == 0).then_some(sink),
                    &mut (),
                    |_| Ok(()),
                    |_, ch| {
                        if fail_mode == "chunk_err" {
                            Err(tiled_err("test_chunk", "injected mux sink error"))
                        } else {
                            Ok(ch)
                        }
                    },
                    async |_, _, _, sh| {
                        match fail_mode {
                            "oom_exhausted" if rank == 1 => Err(AuthorError::Exec(
                                ExecError::OutOfMemory {
                                    location: "exhaust".into(),
                                    requested_bytes: 512 << 20,
                                    available_bytes: 0,
                                    short: Shortage::of(Memory::Gpu, ShortAt::Step),
                                },
                            )),
                            "cancelled" => Err(AuthorError::Cancelled),
                            _ => {
                                let ot = sh[2] * 4;
                                HostTensor::from_f32(
                                    &vec![0.0_f32; sh[0] * 3 * ot * 64 * 64],
                                    [sh[0], 3, ot, 64, 64],
                                )
                            }
                        }
                    },
                ))
            });
            assert!(fail_res[0].is_err(), "{fail_mode} must fail on rank 0");
            assert!(
                list_dir_entries(dir_fail.path()).is_empty(),
                "{fail_mode} must leave nothing behind, found {:?}",
                list_dir_entries(dir_fail.path())
            );
        }

        // (d) Upfront path hardening: empty path and existing directory fail fast on W=2 before
        //     any GPU decode and without hanging followers.
        let dir_path_check = tempfile::tempdir().unwrap();
        for bad_path in [PathBuf::new(), dir_path_check.path().to_path_buf()] {
            let (path_res, path_bus, _, _) = run_gang(2, |rank, req| {
                let sink = DistributedMp4Sink::new(
                    Mp4StreamWriterConfig::new(&bad_path, 64, 64).with_preset("ultrafast"),
                );
                block_on(decode_tiled_distributed_to_mp4(
                    req,
                    (rank == 0).then(|| plan.clone()),
                    (rank == 0).then_some(oom),
                    true,
                    DType::Bf16,
                    (rank == 0).then_some((&z, shape)),
                    (rank == 0).then_some(sink),
                    &mut (),
                    |_| Ok(()),
                    |_, ch| Ok(ch),
                    async |_, _, _, _| -> AuthorResult<HostTensor> {
                        panic!("decode must not run on invalid final output path")
                    },
                ))
            });
            assert!(matches!(path_res[0], Err(AuthorError::InvalidOp { .. })));
            assert!(matches!(path_res[1], Ok(None)));
            assert_eq!(path_bus.p2p_sends.load(Ordering::SeqCst), 0);
            assert!(list_dir_entries(dir_path_check.path()).is_empty());
        }

        // (e) W=2 P2P drain safety: rank-0 sink error during peer 1's slice (`deliver_start_frame`
        //     past rank 0's 17-frame window, hitting both peer 1's seam at 17 and RGB8 at 22) must
        //     still drain ALL of peer 1's deterministic P2P sends so peer 1 finishes cleanly with
        //     0 leftover queue items and no unfinished file.
        for deliver_start in [17usize, 22usize] {
            let dir_drain = tempfile::tempdir().unwrap();
            let out_drain = dir_drain.path().join("peer1_sink_err.mp4");
            let (drain_res, drain_bus, _, _) = run_gang(2, |rank, req| {
                let sink = DistributedMp4Sink::new(
                    Mp4StreamWriterConfig::new(&out_drain, 64, 64).with_preset("ultrafast"),
                )
                .with_frame_range(deliver_start, total_frames);
                block_on(decode_tiled_distributed_to_mp4(
                    req,
                    (rank == 0).then(|| plan.clone()),
                    (rank == 0).then_some(oom),
                    true,
                    DType::Bf16,
                    (rank == 0).then_some((&z, shape)),
                    (rank == 0).then_some(sink),
                    &mut (),
                    |_| Ok(()),
                    |_, _| Err(tiled_err("peer1_sink", "injected sink failure on peer 1")),
                    async |_, _, _, sh| {
                        let ot = sh[2] * 4;
                        HostTensor::from_f32(
                            &vec![0.0_f32; sh[0] * 3 * ot * 64 * 64],
                            [sh[0], 3, ot, 64, 64],
                        )
                    },
                ))
            });
            assert!(
                matches!(
                    drain_res[0],
                    Err(AuthorError::InvalidOp { ref op, .. }) if op == "tiled_vae::peer1_sink"
                ),
                "rank 0 must return peer1_sink error for deliver_start={deliver_start}, got {:?}",
                drain_res[0]
            );
            assert!(
                matches!(drain_res[1], Ok(None)),
                "peer 1 must finish all P2P sends cleanly without hanging for deliver_start={deliver_start}"
            );
            assert!(
                drain_bus.p2p_sends.load(Ordering::SeqCst) >= 2,
                "peer 1 must send both head_f32 and rgb8"
            );
            assert!(
                drain_bus
                    .p2p
                    .lock()
                    .unwrap()
                    .values()
                    .all(VecDeque::is_empty),
                "rank 0 must drain every peer-1 P2P send cleanly with 0 leftover queue items"
            );
            assert!(
                list_dir_entries(dir_drain.path()).is_empty(),
                "must leave nothing behind, found {:?}",
                list_dir_entries(dir_drain.path())
            );
        }
    }

    #[test]
    fn encode_causal_3d_tiled_chunks_blends_and_recovers_from_oom_via_tile_halving() {
        // 1. Multi-clip (35 frames -> 3 clips of 17, token_drop=3) + spatial tiling on EndpointRamp & FeatherAccum.
        let shape = [1usize, 3, 35, 16, 16];
        let data = vec![0.25_f32; shape.iter().product()];
        for blend_mode in [SpatialBlendMode::EndpointRamp, SpatialBlendMode::FeatherAccum] {
            let plan = TiledVaeEncodePlan {
                in_channels: 3,
                spatial_ratio: 2,
                clip_length: 17,
                token_drop: 3,
                tile_size_px: Some(12),
                min_overlap_px: 4,
                tile_batch_size: 2,
                blend_mode,
                allow_oom_tile_halving: false,
                min_tile_px: 4,
                max_oom_retries: 1,
            };
            let (res, _, _, _) = run_gang(1, |_, req| {
                block_on(encode_causal_3d_tiled(
                    req,
                    &plan,
                    &data,
                    shape,
                    DType::F32,
                    "encoding",
                    async |req, tile| {
                        let host = req.readback(tile).await?;
                        let vals = host.to_f32()?;
                        let sh = host.shape();
                        let ([b, c, t, h, w], oh, ow) =
                            ([sh[0], sh[1], sh[2], sh[3], sh[4]], sh[3] / 2, sh[4] / 2);
                        let mut out = vec![0.0_f32; b * c * t * oh * ow];
                        for bi in 0..b {
                            for ci in 0..c {
                                for ti in 0..t {
                                    for y in 0..oh {
                                        for x in 0..ow {
                                            out[(((bi * c + ci) * t + ti) * oh + y) * ow + x] =
                                                vals[(((bi * c + ci) * t + ti) * h + y * 2) * w
                                                    + x * 2];
                                        }
                                    }
                                }
                            }
                        }
                        req.import(HostTensor::from_f32(&out, [b, c, t, oh, ow])?)
                            .await
                    },
                ))
            });
            let (out, out_sh) = res.into_iter().next().unwrap().unwrap();
            assert_eq!(out_sh, [1, 3, 3 * 17 - 3, 8, 8]);
            assert!(out.iter().all(|&v| (v - 0.25).abs() < 1e-5));
        }

        // 2. OOM tile halving: untiled 16x16 OOMs -> steps down to 8x8 tiles and succeeds; cancel never retries.
        let oom_plan = TiledVaeEncodePlan {
            in_channels: 3,
            spatial_ratio: 2,
            clip_length: 17,
            token_drop: 0,
            tile_size_px: None,
            min_overlap_px: 4,
            tile_batch_size: 1,
            blend_mode: SpatialBlendMode::EndpointRamp,
            allow_oom_tile_halving: true,
            min_tile_px: 8,
            max_oom_retries: 2,
        };
        let img = vec![0.5_f32; 3 * 16 * 16];
        let (oom_res, _, reliefs, _) = run_gang(1, |_, req| {
            let mut seen_h = Vec::new();
            let r = block_on(encode_causal_3d_tiled(
                req,
                &oom_plan,
                &img,
                [1, 3, 1, 16, 16],
                DType::F32,
                "",
                async |req, tile| {
                    let sh = tile.shape().to_vec();
                    seen_h.push(sh[3]);
                    if sh[3] > 8 {
                        return Err(AuthorError::Exec(ExecError::OutOfMemory {
                            location: "enc_oom".into(),
                            requested_bytes: 512 << 20,
                            available_bytes: 64 << 20,
                            short: Shortage::of(Memory::Gpu, ShortAt::Step),
                        }));
                    }
                    let (oh, ow) = (sh[3] / 2, sh[4] / 2);
                    req.import(HostTensor::from_f32(
                        &vec![0.5_f32; sh[0] * 3 * sh[2] * oh * ow],
                        [sh[0], 3, sh[2], oh, ow],
                    )?)
                    .await
                },
            ))?;
            Ok::<_, AuthorError>((r, seen_h))
        });
        let ((out, out_sh), seen_h) = oom_res.into_iter().next().unwrap().unwrap();
        assert_eq!((out_sh, reliefs[0].load(Ordering::SeqCst), seen_h[0]), ([1, 3, 1, 8, 8], 1, 16));
        assert!(seen_h[1..].iter().all(|&h| h == 8) && out.iter().all(|&v| (v - 0.5).abs() < 1e-5));

        let (cancel_res, _, cancel_reliefs, _) = run_gang(1, |_, req| {
            let mut calls = 0usize;
            let r = block_on(encode_causal_3d_tiled(
                req,
                &oom_plan,
                &img,
                [1, 3, 1, 16, 16],
                DType::F32,
                "",
                async |_, _| {
                    calls += 1;
                    Err(AuthorError::Cancelled)
                },
            ));
            (r, calls)
        });
        let (cr, calls) = cancel_res.into_iter().next().unwrap();
        assert!(matches!(cr, Err(AuthorError::Cancelled)));
        assert_eq!((calls, cancel_reliefs[0].load(Ordering::SeqCst)), (1, 0));
    }
}
