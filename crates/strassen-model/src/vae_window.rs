//! Shared windowed video VAE decoding, 5D temporal window runner, and bounded LRU [`ReferenceMemo`].
#![forbid(unsafe_code)]

use std::{collections::HashMap, hash::Hash, sync::Arc};
use strassen::{StepCtx, nn::{cat, copy_into}, tensor::{DType, Tensor}};
use strassen_media::tiling::{CausalTemporalDecodePlan, TileGridPlan, linear_blend_weights, temporal_blend_weights};
use crate::{ctx::RunCtx, error::{ModelError, Result}, vram::run_vae_with_oom_retry};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlendMode { #[default] Linear, Hann }
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rgb8Chunk { pub num_frames: usize, pub height: usize, pub width: usize, pub data: Vec<u8> }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpatialTileConfig { pub tile_size: usize, pub min_overlap: usize, pub max_batch: usize }
impl SpatialTileConfig { pub const fn new(tile_size: usize, min_overlap: usize, max_batch: usize) -> Self { Self { tile_size, min_overlap, max_batch } } }

/// Model-agnostic video VAE hook consumed by [`WindowedVaeDecoder::decode_streaming_rgb8`].
pub trait TiledVideoVae {
    fn spatial_stride(&self) -> usize;
    fn temporal_plan(&self, num_latents: usize) -> Result<CausalTemporalDecodePlan>;
    fn decode_tile_batch(&mut self, ctx: &mut StepCtx, tiles: &[Tensor]) -> Result<Vec<Tensor>>;
    fn normalize_to_rgb8(&self, ctx: &StepCtx, chunk: &Tensor) -> Result<Vec<u8>>;
}

/// Streaming causal-temporal + spatially-tiled video VAE decoder with automatic OOM fallback ladder.
#[derive(Debug, Clone)]
pub struct WindowedVaeDecoder { pub blend: BlendMode, pub ladder: Vec<SpatialTileConfig>, pub min_free_bytes: u64 }
impl WindowedVaeDecoder {
    pub fn new(primary: SpatialTileConfig, blend: BlendMode) -> Self {
        let mut ladder = vec![primary];
        let hb = (primary.max_batch / 2).max(1);
        if hb < primary.max_batch { ladder.push(SpatialTileConfig { max_batch: hb, ..primary }); }
        let smaller = (primary.tile_size / 2).max(primary.min_overlap.saturating_mul(2));
        if primary.tile_size > 0 && smaller < primary.tile_size && smaller > primary.min_overlap { ladder.push(SpatialTileConfig::new(smaller, primary.min_overlap, 1)); }
        else if ladder.last().is_none_or(|c| c.max_batch > 1) { ladder.push(SpatialTileConfig { max_batch: 1, ..primary }); }
        Self { blend, ladder, min_free_bytes: 0 }
    }
    pub fn with_min_free_bytes(mut self, min_free_bytes: u64) -> Self { self.min_free_bytes = min_free_bytes; self }
    pub fn with_ladder(ladder: Vec<SpatialTileConfig>, blend: BlendMode) -> Result<Self> {
        if ladder.is_empty() { return Err(ModelError::InvalidInput("empty VAE fallback ladder".into())); }
        Ok(Self { blend, ladder, min_free_bytes: 0 })
    }

    pub fn decode_streaming_rgb8<S>(&self, ctx: &mut RunCtx<'_>, vae: &mut impl TiledVideoVae, z: &Tensor, state: &mut S, mut on_reset: impl FnMut(&mut S), mut on_chunk: impl FnMut(&mut S, Rgb8Chunk) -> Result<()>) -> Result<usize> {
        let (engine, first_fb, mut attempt) = (Arc::clone(ctx.engine()), usize::from(self.ladder.len() > 1), 0usize);
        let first = run_vae_with_oom_retry(ctx, &engine, self.min_free_bytes, |rc, tight| {
            if attempt > 0 { on_reset(state); }
            attempt += 1;
            self.decode_once(rc.step_ctx_mut(), vae, z, self.ladder[if tight { first_fb } else { 0 }], state, &mut on_chunk)
        });
        let Err(ModelError::Strassen(err)) = first else { return first; };
        if !err.is_oom() { return Err(ModelError::Strassen(err)); }
        let mut last_err = ModelError::Strassen(err);
        for &cfg in self.ladder.get(first_fb + 1..).unwrap_or(&[]) {
            if ctx.is_cancelled() { return Err(ModelError::Cancelled); }
            on_reset(state);
            ctx.relieve_vram_for_decode(&engine, self.min_free_bytes, true);
            let _ = engine.release_cudnn_scratch();
            match self.decode_once(ctx.step_ctx_mut(), vae, z, cfg, state, &mut on_chunk) {
                Ok(n) => return Ok(n), Err(ModelError::Strassen(e)) if e.is_oom() => last_err = ModelError::Strassen(e), Err(other) => return Err(other),
            }
        }
        Err(last_err)
    }

    fn decode_once<S>(&self, ctx: &mut StepCtx, vae: &mut impl TiledVideoVae, z: &Tensor, cfg: SpatialTileConfig, state: &mut S, on_chunk: &mut impl FnMut(&mut S, Rgb8Chunk) -> Result<()>) -> Result<usize> {
        if z.ndim() != 5 || z.dim(0)? != 1 { return Err(ModelError::InvalidInput("expected 5D [1,C,T,H,W] latent".into())); }
        let (stride, t_lat, h_lat, w_lat) = (vae.spatial_stride().max(1), z.dim(2)?, z.dim(3)?, z.dim(4)?);
        let plan = vae.temporal_plan(t_lat)?;
        let z_pad = if plan.pad_tokens > 0 {
            let last = z.narrow(2, t_lat - 1, 1)?;
            cat(ctx, &std::iter::once(z).chain(std::iter::repeat_n(&last, plan.pad_tokens)).collect::<Vec<_>>(), 2)?
        } else { z.clone() };
        let (pix_h, pix_w) = (h_lat * stride, w_lat * stride);
        let grid = (cfg.tile_size > 0 && (pix_h > cfg.tile_size || pix_w > cfg.tile_size)).then(|| TileGridPlan::build(pix_h, pix_w, cfg.tile_size, cfg.min_overlap, stride)).transpose()?;
        let (num_sub, mut emitted, mut overlap) = (usize::from(plan.token_drop > 0) + 1, 0usize, None::<Tensor>);
        for win in &plan.windows {
            let z_win = z_pad.narrow(2, win.latent_start, win.latent_len())?.contiguous(ctx)?;
            let clip = self.decode_window(ctx, vae, &z_win, grid.as_ref(), stride, cfg.max_batch.max(1))?;
            let clip_t = clip.dim(2)?;
            for j in 0..num_sub {
                let f0 = j * plan.chunk_num_frames;
                let raw = (f0 + plan.chunk_num_frames).min(clip_t).saturating_sub(f0);
                if raw <= plan.frame_pre_padding { continue; }
                let trimmed = clip.narrow(2, f0 + plan.frame_pre_padding, raw - plan.frame_pre_padding)?.contiguous(ctx)?;
                if j == 0 {
                    let piece = match overlap.take() { Some(p) => blend_tensors_host(ctx, &p, &trimmed, plan.frame_overlap, 2, self.blend)?, None => trimmed };
                    emitted += emit_trimmed(ctx, vae, &piece, plan.output_frames.saturating_sub(emitted), state, on_chunk)?;
                } else { let mut p = ctx.alloc_persistent(trimmed.dim_vec(), trimmed.dtype())?; copy_into(ctx, &trimmed, &mut p)?; overlap = Some(p); }
            }
        }
        if let Some(tail) = overlap { emitted += emit_trimmed(ctx, vae, &tail, plan.output_frames.saturating_sub(emitted), state, on_chunk)?; }
        Ok(emitted)
    }
    fn decode_window(&self, ctx: &mut StepCtx, vae: &mut impl TiledVideoVae, z_win: &Tensor, grid: Option<&TileGridPlan>, stride: usize, max_batch: usize) -> Result<Tensor> {
        let Some(grid) = grid else { return vae.decode_tile_batch(ctx, std::slice::from_ref(z_win))?.into_iter().next().ok_or_else(|| ModelError::Execution("empty tile batch".into())); };
        let mut slices = Vec::with_capacity(grid.num_tiles());
        for (&ys, &yl) in grid.y.starts.iter().zip(&grid.y.lengths) { for (&xs, &xl) in grid.x.starts.iter().zip(&grid.x.lengths) { slices.push(z_win.narrow(3, ys / stride, yl / stride)?.narrow(4, xs / stride, xl / stride)?.contiguous(ctx)?); } }
        let mut decoded = Vec::with_capacity(slices.len());
        for batch in slices.chunks(max_batch) {
            let out = vae.decode_tile_batch(ctx, batch)?;
            if out.len() != batch.len() { return Err(ModelError::Execution("decode_tile_batch len mismatch".into())); }
            decoded.extend(out);
        }
        stitch_grid_host(ctx, &decoded.chunks(grid.num_cols()).map(<[Tensor]>::to_vec).collect::<Vec<_>>(), &grid.y.overlaps, &grid.x.overlaps, self.blend)
    }
}

fn emit_trimmed<S>(ctx: &StepCtx, vae: &impl TiledVideoVae, piece: &Tensor, rem: usize, state: &mut S, on_chunk: &mut impl FnMut(&mut S, Rgb8Chunk) -> Result<()>) -> Result<usize> {
    if rem == 0 { return Ok(0); }
    let take = piece.dim(2)?.min(rem);
    let ready = if take == piece.dim(2)? { piece.clone() } else { piece.narrow(2, 0, take)?.contiguous(ctx)? };
    on_chunk(state, Rgb8Chunk { num_frames: take, height: ready.dim(3)?, width: ready.dim(4)?, data: vae.normalize_to_rgb8(ctx, &ready)? })?;
    Ok(take)
}
#[inline] fn hann_ramp(num: usize, den: usize) -> f32 { (0.5 * (1.0 - (std::f64::consts::PI * (num as f64) / (den as f64)).cos())) as f32 }
fn blend_tensors_host(ctx: &StepCtx, a: &Tensor, b: &Tensor, extent: usize, axis: usize, mode: BlendMode) -> Result<Tensor> {
    let (a_len, b_len) = (a.shape()[axis], b.shape()[axis]);
    let ext = extent.min(a_len).min(b_len);
    if ext == 0 { return Ok(b.clone()); }
    let (a_v, b_v) = (ctx.to_host_f32(&a.narrow(axis as isize, a_len - ext, ext)?.contiguous(ctx)?)?, ctx.to_host_f32(&b.narrow(axis as isize, 0, ext)?.contiguous(ctx)?)?);
    let (outer, inner): (usize, usize) = (a.shape()[..axis].iter().product(), a.shape()[axis + 1..].iter().product());
    let (wa, wb) = match mode { BlendMode::Linear => linear_blend_weights(ext), BlendMode::Hann => { let wb: Vec<f32> = (0..ext).map(|i| hann_ramp(i, ext)).collect(); (wb.iter().map(|&v| 1.0 - v).collect(), wb) } };
    let mut out = vec![0.0_f32; outer * ext * inner];
    for o in 0..outer { for p in 0..ext { let base = (o * ext + p) * inner; for k in 0..inner { out[base + k] = a_v[base + k] * wa[p] + b_v[base + k] * wb[p]; } } }
    let mut shape = a.shape().to_vec();
    shape[axis] = ext;
    let bt = if b.dtype() == DType::Bf16 { ctx.from_host_f32_as_bf16(&out, shape.as_slice())? } else { ctx.from_host_f32(&out, shape.as_slice())? };
    if ext == b_len { Ok(bt) } else { Ok(cat(ctx, &[&bt, &b.narrow(axis as isize, ext, b_len - ext)?], axis as isize)?) }
}
fn stitch_grid_host(ctx: &StepCtx, tiles: &[Vec<Tensor>], h_ov: &[usize], w_ov: &[usize], mode: BlendMode) -> Result<Tensor> {
    let (nr, nc, ndim, mut rows) = (tiles.len(), tiles[0].len(), tiles[0][0].ndim(), Vec::with_capacity(tiles.len()));
    for i in 0..nr {
        let mut row = Vec::with_capacity(nc);
        for j in 0..nc {
            let mut t = tiles[i][j].clone();
            if i > 0 { t = blend_tensors_host(ctx, &tiles[i - 1][j], &t, h_ov[i - 1], ndim - 2, mode)?; }
            if j > 0 { t = blend_tensors_host(ctx, &tiles[i][j - 1], &t, w_ov[j - 1], ndim - 1, mode)?; }
            if i + 1 < nr { t = t.narrow(-2, 0, t.dim(-2)? - h_ov[i])?; }
            if j + 1 < nc { t = t.narrow(-1, 0, t.dim(-1)? - w_ov[j])?; }
            row.push(t);
        }
        rows.push(if row.len() == 1 { row.pop().unwrap() } else { cat(ctx, &row.iter().collect::<Vec<_>>(), -1)? });
    }
    Ok(if rows.len() == 1 { rows.pop().unwrap() } else { cat(ctx, &rows.iter().collect::<Vec<_>>(), -2)? })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TemporalWindowSlice { pub index: usize, pub start: usize, pub end: usize }
impl TemporalWindowSlice {
    #[inline] pub const fn len(&self) -> usize { self.end - self.start }
    #[inline] pub const fn is_empty(&self) -> bool { self.end == self.start }
}

/// Shared overlapping temporal window runner + Linear/Hann 5D blender (`[B, C, T, H, W]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TemporalWindowRunner { pub blend: BlendMode }
impl TemporalWindowRunner {
    pub const fn new(blend: BlendMode) -> Self { Self { blend } }
    pub fn plan_windows(total_t: usize, window_t: usize, overlap_t: usize, align_t: usize) -> Result<Vec<TemporalWindowSlice>> {
        if total_t == 0 || align_t == 0 { return Err(ModelError::InvalidInput("total_t and align_t must be > 0".into())); }
        if window_t == 0 || total_t <= window_t { return Ok(vec![TemporalWindowSlice { index: 0, start: 0, end: total_t }]); }
        if overlap_t >= window_t { return Err(ModelError::InvalidInput("overlap_t must be < window_t".into())); }
        let (stride, mut out, mut start) = (((window_t - overlap_t) / align_t).max(1) * align_t, Vec::<TemporalWindowSlice>::new(), 0usize);
        loop {
            let end = (start + window_t).min(total_t);
            if end == total_t && start > 0 {
                let (ideal, prev) = ((total_t.saturating_sub(window_t) / align_t) * align_t, out.last().copied().unwrap());
                out.push(TemporalWindowSlice { index: out.len(), start: if ideal > prev.start && ideal <= prev.end { ideal } else { start }, end: total_t });
                break;
            }
            out.push(TemporalWindowSlice { index: out.len(), start, end });
            if end == total_t { break; }
            start += stride;
        }
        Ok(out)
    }

    pub fn run_windowed_5d<F>(&self, total_t: usize, window_t: usize, overlap_t: usize, align_t: usize, mut run_window: F) -> Result<([usize; 5], Vec<f32>)>
    where F: FnMut(TemporalWindowSlice) -> Result<([usize; 5], Vec<f32>)> {
        let slices = Self::plan_windows(total_t, window_t, overlap_t, align_t)?;
        let (mut results, mut base) = (Vec::with_capacity(slices.len()), None::<[usize; 5]>);
        for &w in &slices {
            let (shape, data) = run_window(w)?;
            if shape[2] != w.len() || data.len() != shape.iter().product::<usize>() { return Err(ModelError::InvalidInput("window shape/data mismatch".into())); }
            if let Some(b) = base && [b[0], b[1], b[3], b[4]] != [shape[0], shape[1], shape[3], shape[4]] { return Err(ModelError::InvalidInput("inconsistent window shapes".into())); }
            base = Some(shape);
            results.push(data);
        }
        let s = base.unwrap();
        let spans: Vec<(usize, usize)> = slices.iter().map(|w| (w.start, w.len())).collect();
        let weights = normalized_window_weights(&spans, total_t, self.blend)?;
        let (outer, inner, mut out) = (s[0] * s[1], s[3] * s[4], vec![0.0_f32; s[0] * s[1] * total_t * s[3] * s[4]]);
        for ((w, buf), wts) in slices.iter().zip(&results).zip(&weights) {
            for o in 0..outer { for (k, &wt) in wts.iter().enumerate() { for (d, &v) in out[(o * total_t + w.start + k) * inner..(o * total_t + w.start + k + 1) * inner].iter_mut().zip(&buf[(o * w.len() + k) * inner..(o * w.len() + k + 1) * inner]) { *d += wt * v; } } }
        }
        Ok(([s[0], s[1], total_t, s[3], s[4]], out))
    }
}

fn normalized_window_weights(windows: &[(usize, usize)], total: usize, mode: BlendMode) -> Result<Vec<Vec<f32>>> {
    if mode == BlendMode::Linear { return Ok(temporal_blend_weights(windows, total)?); }
    let mut raw: Vec<Vec<f32>> = windows.iter().map(|&(_, len)| vec![1.0_f32; len]).collect();
    for (i, w) in raw.iter_mut().enumerate() {
        let (s, len) = windows[i];
        if i > 0 { let sh = (windows[i - 1].0 + windows[i - 1].1).saturating_sub(s); for (k, slot) in w.iter_mut().enumerate().take(sh.min(len)) { *slot = hann_ramp(k + 1, sh + 1); } }
        if i + 1 < windows.len() { let sh = (s + len).saturating_sub(windows[i + 1].0); for (k, slot) in w.iter_mut().skip(len.saturating_sub(sh)).enumerate().take(sh.min(len)) { *slot = slot.min(hann_ramp(sh - k, sh + 1)); } }
    }
    let mut denom = vec![0.0_f32; total];
    for (&(s, _), w) in windows.iter().zip(&raw) { for (k, &v) in w.iter().enumerate() { denom[s + k] += v; } }
    Ok(windows.iter().zip(raw).map(|(&(s, _), w)| w.into_iter().enumerate().map(|(k, v)| v / denom[s + k]).collect()).collect())
}

#[derive(Debug, Clone)]
struct MemoEntry<V> { value: V, byte_len: usize, last_used: u64 }

/// Bounded host-RAM LRU memo enforcing both maximum entry count and total byte footprint.
#[derive(Debug)]
pub struct ReferenceMemo<K, V> { entries: HashMap<K, MemoEntry<V>>, total_bytes: usize, max_entries: usize, max_bytes: usize, clock: u64, hits: u64, misses: u64 }
impl<K: Eq + Hash + Clone, V> ReferenceMemo<K, V> {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self { Self { entries: HashMap::new(), total_bytes: 0, max_entries, max_bytes, clock: 0, hits: 0, misses: 0 } }
    pub fn len(&self) -> usize { self.entries.len() }
    pub fn is_empty(&self) -> bool { self.entries.is_empty() }
    pub fn total_bytes(&self) -> usize { self.total_bytes }
    pub fn stats(&self) -> (u64, u64) { (self.hits, self.misses) }
    pub fn clear(&mut self) { self.entries.clear(); self.total_bytes = 0; }
    pub fn get_if_present(&mut self, key: &K) -> Option<&V> {
        let e = self.entries.get_mut(key)?;
        self.clock = self.clock.saturating_add(1); e.last_used = self.clock; self.hits = self.hits.saturating_add(1);
        Some(&e.value)
    }
    pub fn get(&mut self, key: &K) -> Option<&V> { if self.entries.contains_key(key) { self.get_if_present(key) } else { self.misses = self.misses.saturating_add(1); None } }
    pub fn remove(&mut self, key: &K) -> Option<V> { let old = self.entries.remove(key)?; self.total_bytes = self.total_bytes.saturating_sub(old.byte_len); Some(old.value) }
    pub fn insert(&mut self, key: K, value: V, byte_len: usize) -> bool {
        if self.max_entries == 0 || self.max_bytes == 0 || byte_len > self.max_bytes { return false; }
        let _ = self.remove(&key);
        while !self.entries.is_empty() && (self.entries.len() >= self.max_entries || self.total_bytes.saturating_add(byte_len) > self.max_bytes) {
            if let Some(k) = self.entries.iter().min_by_key(|(_, e)| e.last_used).map(|(k, _)| k.clone()) { let _ = self.remove(&k); } else { break; }
        }
        self.clock = self.clock.saturating_add(1); self.total_bytes = self.total_bytes.saturating_add(byte_len);
        self.entries.insert(key, MemoEntry { value, byte_len, last_used: self.clock });
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LocalRunHarness;

    #[test]
    fn temporal_window_runner_memo_and_vae_oom_ladder() {
        let wins = TemporalWindowRunner::plan_windows(22, 12, 5, 5).unwrap();
        assert!(wins.len() == 3 && wins[0].start == 0 && wins[2].end == 22 && wins.iter().all(|w| w.start % 5 == 0));
        for mode in [BlendMode::Linear, BlendMode::Hann] {
            let r = TemporalWindowRunner::new(mode);
            let (shape, flat) = r.run_windowed_5d(16, 10, 4, 2, |w| Ok(([1, 2, w.len(), 2, 2], vec![if w.index == 0 { 1.0 } else { 3.0 }; 2 * w.len() * 4]))).unwrap();
            let (_, cst) = r.run_windowed_5d(16, 10, 4, 2, |w| Ok(([1, 1, w.len(), 1, 1], vec![2.5_f32; w.len()]))).unwrap();
            assert!(shape == [1, 2, 16, 2, 2] && cst.iter().all(|&v| (v - 2.5).abs() < 1e-5) && (flat[0] - 1.0).abs() < 1e-5 && (flat[60] - 3.0).abs() < 1e-5 && (6..10).all(|t| flat[t * 4] >= flat[(t - 1) * 4] - 1e-5));
        }
        let mut memo = ReferenceMemo::new(2, 100);
        assert!(!memo.insert("huge", 0u8, 101) && memo.insert("a", 1u8, 40) && memo.insert("b", 2u8, 40) && memo.get(&"a").copied() == Some(1));
        assert!(memo.insert("c", 3u8, 40) && memo.get(&"b").is_none() && (memo.get(&"a").copied(), memo.len(), memo.total_bytes()) == (Some(1), 2, 80));
        assert!((memo.get(&"c").copied(), memo.stats()) == (Some(3), (3, 1)) && memo.insert("d", 4u8, 90) && (memo.len(), memo.total_bytes()) == (1, 90));

        struct MockVae { fail_gt: usize, calls: Vec<usize> }
        impl TiledVideoVae for MockVae {
            fn spatial_stride(&self) -> usize { 1 }
            fn temporal_plan(&self, n: usize) -> Result<CausalTemporalDecodePlan> { Ok(CausalTemporalDecodePlan::with_params(n, 4, 1, 1)?) }
            fn decode_tile_batch(&mut self, _ctx: &mut StepCtx, tiles: &[Tensor]) -> Result<Vec<Tensor>> {
                self.calls.push(tiles.len());
                if tiles.len() > self.fail_gt { Err(strassen::Error::OutOfMemory("mock".into()).into()) } else { Ok(tiles.to_vec()) }
            }
            fn normalize_to_rgb8(&self, _ctx: &StepCtx, c: &Tensor) -> Result<Vec<u8>> { Ok(vec![128u8; c.dim(2)? * c.dim(3)? * c.dim(4)? * 3]) }
        }
        let (mut harness, mut vae, mut state) = (LocalRunHarness::new(), MockVae { fail_gt: 1, calls: Vec::new() }, (0usize, 0usize));
        let mut ctx = harness.ctx().unwrap();
        let z = ctx.step_ctx().from_host_f32(&vec![0.5_f32; 3 * 5 * 6 * 6], [1, 3, 5, 6, 6]).unwrap();
        let emitted = WindowedVaeDecoder::new(SpatialTileConfig::new(4, 2, 4), BlendMode::Hann)
            .decode_streaming_rgb8(&mut ctx, &mut vae, &z, &mut state, |s| { s.0 += 1; s.1 = 0; }, |s, c| { s.1 += c.num_frames; Ok(()) }).unwrap();
        assert!(state.0 >= 1 && emitted > 0 && emitted == state.1 && vae.calls.contains(&4) && vae.calls.contains(&1));
    }
}
