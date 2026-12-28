//! Shared 1-D spatial tile range helpers, endpoint-ramp round-robin aligned tiling, causal
//! temporal VAE decode/encode window planners, normalized temporal window blending, generic N-D
//! axis slice/concat/linear-blend/stitch helpers (FP32 and zero-copy batched 16-bit), per-channel
//! latent statistics, NCTHW pixel normalization/denormalization, IEEE-754 FP16 round-trip, and
//! deterministic posterior sampling.
//!
//! Endpoint ramp (`i / extent`, [`linear_blend_weights`] + [`split_tiles_aligned`]):
//! MiniMax-H3 & LTX-2.5 3D/2D video/image VAEs.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{MediaError, Result};

/// Maximum Rayon worker threads per process for CPU-side tiled media stitching, seam blending,
/// and RGB8 conversion (`cr-469`). Caps high-core datacenter nodes (e.g. `8× H100` with 192
/// threads) so `W` concurrent GPU worker processes never oversubscribe CPU cores (`8 × 192 = 1536`
/// threads) or thrash NUMA caches.
pub const MAX_MEDIA_RAYON_THREADS: usize = 16;

/// Compute the deterministic per-process Rayon thread budget for media stitching/conversion given
/// `available_cpus`, `concurrent_workers` (e.g. active Ulysses `world_size`), and an optional
/// explicit `RAYON_NUM_THREADS` cap.
#[inline]
pub fn media_cpu_thread_budget_for(
    available_cpus: usize,
    concurrent_workers: usize,
    env_cap: Option<usize>,
) -> usize {
    let avail = available_cpus.max(1);
    let workers = concurrent_workers.max(1);
    let bounded = (avail / workers).clamp(1, MAX_MEDIA_RAYON_THREADS);
    match env_cap.filter(|&n| n > 0) {
        Some(cap) => bounded.min(cap).max(1),
        None => bounded,
    }
}

/// Resolve this process's bounded media Rayon thread budget for `concurrent_workers` active
/// sibling GPU processes, respecting `RAYON_NUM_THREADS` when set.
pub fn media_cpu_thread_budget(concurrent_workers: usize) -> usize {
    let avail = std::thread::available_parallelism().map_or(1, usize::from);
    let env_cap = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0);
    media_cpu_thread_budget_for(avail, concurrent_workers, env_cap)
}

fn cached_bounded_media_pool(threads: usize) -> Option<Arc<rayon::ThreadPool>> {
    static POOLS: OnceLock<Mutex<BTreeMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let num_threads = threads.max(1);
    let cache = POOLS.get_or_init(|| Mutex::new(BTreeMap::new()));
    if let Some(existing) = cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&num_threads)
        .cloned()
    {
        return Some(existing);
    }
    let built = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .thread_name(move |i| format!("cozy-media-{num_threads}-{i}"))
            .build()
            .ok()?,
    );
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    Some(Arc::clone(
        guard.entry(num_threads).or_insert_with(|| Arc::clone(&built)),
    ))
}

/// Execute `f` inside a lazily-cached, process-bounded Rayon [`rayon::ThreadPool`] sized for
/// `concurrent_workers` sibling processes (`cr-469`).
///
/// Always installs into the bounded pool (even when the budget is `1`) so nested `.par_iter()` /
/// `.par_chunks_mut()` calls inside `strassen-media` never escape to Rayon's unbounded global
/// `available_parallelism()` thread pool.
pub fn with_bounded_media_pool<R: Send>(
    concurrent_workers: usize,
    f: impl FnOnce() -> R + Send,
) -> R {
    let threads = media_cpu_thread_budget(concurrent_workers);
    match cached_bounded_media_pool(threads) {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

// ============================================================================
// 1. 1-D Overlapping Span Ranges (Shared MultiDiffusion / Adaptive VAE)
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
    if total <= tile || tile == 0 {
        return vec![(0, total)];
    }
    tile_spans_1d(total, tile, overlap)
        .into_iter()
        .map(|(start, len)| (start, start + len))
        .collect()
}

/// 1D centered linear feather weights (`(i + 0.5) / overlap`) for a tile of length `len` with
/// optional left and right overlap zones.
pub fn tile_feather_1d(len: usize, has_left: bool, has_right: bool, overlap: usize) -> Vec<f32> {
    let mut w = vec![1.0_f32; len];
    let ov = overlap.min(len / 2);
    if ov == 0 {
        return w;
    }
    if has_left {
        for (i, slot) in w.iter_mut().take(ov).enumerate() {
            *slot = (i as f32 + 0.5) / (ov as f32);
        }
    }
    if has_right {
        for i in 0..ov {
            let f = (i as f32 + 0.5) / (ov as f32);
            w[len - 1 - i] = w[len - 1 - i].min(f);
        }
    }
    w
}

/// Crossfade curve for blending overlapping RGB8 frames between consecutive temporal windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TemporalFadeMode {
    /// Linear ramp from previous window (`1.0`) to current window (`0.0`).
    Linear,
    /// Hann crossfade over `[1/3, 2/3]` for `overlap >= 3`, step for `< 3` (SeedVR2 upstream).
    HannThird,
}

/// Mirror `count` boundary items onto start (`prepend = true`) or end without repeating the edge
/// item; if `count >= items.len()`, also repeats the opposite boundary item as needed.
pub fn mirror_extend_slice<T: Clone>(items: &[T], count: usize, prepend: bool) -> Vec<T> {
    if count == 0 || items.is_empty() {
        return items.to_vec();
    }
    let n = items.len();
    if count >= n {
        let repeat_n = count - n + 1;
        let last = items[n - 1].clone();
        let mirror: Vec<T> = items[1..].iter().rev().cloned().collect();
        let mut out = Vec::with_capacity(n + count);
        if prepend {
            out.resize(repeat_n, last);
            out.extend(mirror);
            out.extend_from_slice(items);
        } else {
            out.extend_from_slice(items);
            out.extend(mirror);
            out.resize(n + count, last);
        }
        out
    } else if prepend {
        let mut out = Vec::with_capacity(n + count);
        for item in items[1..=count].iter().rev() {
            out.push(item.clone());
        }
        out.extend_from_slice(items);
        out
    } else {
        let mut out = Vec::with_capacity(n + count);
        out.extend_from_slice(items);
        let start = n - count - 1;
        for item in items[start..n - 1].iter().rev() {
            out.push(item.clone());
        }
        out
    }
}

/// Crossfade overlapping RGB8 tail/head frames of consecutive temporal windows.
pub fn crossfade_rgb8_overlap(
    prev_tail: &[crate::image::RgbImage],
    cur_head: &[crate::image::RgbImage],
    mode: TemporalFadeMode,
) -> Result<Vec<crate::image::RgbImage>> {
    let overlap = prev_tail.len().min(cur_head.len());
    let mut out = Vec::with_capacity(overlap);
    for i in 0..overlap {
        let a = &prev_tail[i];
        let b = &cur_head[i];
        a.validate()?;
        b.validate()?;
        if a.width != b.width || a.height != b.height {
            return Err(MediaError::Geometry(format!(
                "crossfade_rgb8_overlap frame {i} dimension mismatch: {}x{} vs {}x{}",
                a.width, a.height, b.width, b.height
            )));
        }
        let w_prev = match mode {
            TemporalFadeMode::HannThird => {
                if overlap >= 3 {
                    let t = i as f64 / (overlap - 1) as f64;
                    let u = ((t - 1.0 / 3.0) / (1.0 / 3.0)).clamp(0.0, 1.0);
                    0.5 + 0.5 * (std::f64::consts::PI * u).cos()
                } else if overlap == 2 {
                    if i == 0 { 1.0 } else { 0.0 }
                } else {
                    1.0
                }
            }
            TemporalFadeMode::Linear => {
                if overlap <= 1 {
                    0.5
                } else {
                    1.0 - (i as f64) / ((overlap - 1) as f64)
                }
            }
        };
        let w_cur = 1.0 - w_prev;
        let data: Vec<u8> = a
            .data
            .iter()
            .zip(b.data.iter())
            .map(|(&pa, &pb)| {
                let v = f64::from(pa) * w_prev + f64::from(pb) * w_cur;
                v.round().clamp(0.0, 255.0) as u8
            })
            .collect();
        out.push(crate::image::RgbImage {
            width: a.width,
            height: a.height,
            data,
        });
    }
    Ok(out)
}

// ============================================================================
// 2. Endpoint Ramp & Round-Robin Aligned Tiling (MiniMax-H3 & LTX-2.5 VAEs)
// ============================================================================

/// 1-D spatial tile decomposition returned by [`split_tiles_aligned`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxisTilePlan {
    /// Start coordinate (in pixels) of each tile along the axis.
    pub starts: Vec<usize>,
    /// Length (in pixels) of each tile along the axis.
    pub lengths: Vec<usize>,
    /// Overlap (in pixels) between tile `i` and tile `i + 1` (`len == starts.len() - 1`).
    pub overlaps: Vec<usize>,
}

impl AxisTilePlan {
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
    pub y: AxisTilePlan,
    pub x: AxisTilePlan,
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
) -> Result<AxisTilePlan> {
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
        return Ok(AxisTilePlan {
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

    Ok(AxisTilePlan {
        starts,
        lengths: vec![tile_size; num_tiles],
        overlaps,
    })
}

/// Convert contiguous 1-D `(start, len)` spans (such as from [`tile_spans_1d`]) into an
/// [`AxisTilePlan`], verifying strictly advancing starts/ends and non-negative overlaps.
pub fn axis_tile_plan_from_spans(spans: &[(usize, usize)]) -> Result<AxisTilePlan> {
    if spans.is_empty() {
        return Err(MediaError::Geometry(
            "axis_tile_plan_from_spans requires at least one span".into(),
        ));
    }
    let mut starts: Vec<usize> = Vec::with_capacity(spans.len());
    let mut lengths: Vec<usize> = Vec::with_capacity(spans.len());
    let mut overlaps: Vec<usize> = Vec::with_capacity(spans.len().saturating_sub(1));
    for (idx, &(start, len)) in spans.iter().enumerate() {
        if len == 0 {
            return Err(MediaError::Geometry(format!(
                "axis_tile_plan_from_spans span {idx} has zero length"
            )));
        }
        let end = start.checked_add(len).ok_or_else(|| {
            MediaError::Geometry("axis_tile_plan_from_spans span overflow".into())
        })?;
        if idx > 0 {
            let prev_start = starts[idx - 1];
            let prev_end = prev_start + lengths[idx - 1];
            if start <= prev_start || start > prev_end || end <= prev_end {
                return Err(MediaError::Geometry(format!(
                    "axis_tile_plan_from_spans span {idx} [{start}..{end}) invalid after [{prev_start}..{prev_end})"
                )));
            }
            overlaps.push(prev_end - start);
        }
        starts.push(start);
        lengths.push(len);
    }
    Ok(AxisTilePlan {
        starts,
        lengths,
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

/// How the numbers of decoded tiles lie in their bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileNumbers {
    Bf16,
    F16,
    F32,
}

impl TileNumbers {
    pub const fn bytes(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }

    /// The numbers in `bytes`.
    pub fn read(self, bytes: &[u8]) -> Vec<f32> {
        match self {
            Self::Bf16 => bytes.as_chunks().0.iter().map(|&two| f32::from_bits(u32::from(u16::from_le_bytes(two)) << 16)).collect(),
            Self::F16 => {
                let lut = f16_to_f32_lut();
                bytes.as_chunks().0.iter().map(|&two| lut[usize::from(u16::from_le_bytes(two))]).collect()
            }
            Self::F32 => bytes.as_chunks().0.iter().map(|&four| f32::from_le_bytes(four)).collect(),
        }
    }
}

/// The rows of pixels that one row of tiles adds to a picture or a clip, as [`stitch_tiles_f32`] makes them.
#[derive(Debug, Clone, Copy)]
pub struct TileRow<'a> {
    /// `[columns, planes, height, width]`
    pub tiles: &'a [u8],
    pub numbers: TileNumbers,
    pub planes: usize,
    pub tile: (usize, usize),
    /// The row of tiles above it, whose lowest rows of pixels lie under this one's first.
    pub above: Option<(&'a [u8], usize)>,
    /// So many of its lowest rows of pixels lie under the next row of tiles, which blends them.
    pub below: usize,
    pub width_overlaps: &'a [usize],
}

impl TileRow<'_> {
    /// `[planes, rows, width]`
    pub fn stitch(&self) -> Result<Vec<f32>> {
        let read_u16 = |bytes: &[u8], at: usize| u16::from_le_bytes([bytes[2 * at], bytes[2 * at + 1]]);
        match self.numbers {
            TileNumbers::Bf16 => self.stitch_with(|bytes, at| f32::from_bits(u32::from(read_u16(bytes, at)) << 16)),
            TileNumbers::F16 => {
                let lut = f16_to_f32_lut();
                self.stitch_with(|bytes, at| lut[usize::from(read_u16(bytes, at))])
            }
            TileNumbers::F32 => self.stitch_with(|bytes, at| f32::from_le_bytes([bytes[4 * at], bytes[4 * at + 1], bytes[4 * at + 2], bytes[4 * at + 3]])),
        }
    }

    fn stitch_with(&self, read: impl Fn(&[u8], usize) -> f32 + Sync) -> Result<Vec<f32>> {
        let (th, tw) = self.tile;
        let columns = self.width_overlaps.len() + 1;
        let hidden = self.above.map_or(0, |(_, rows)| rows);
        let bytes = [columns, self.planes, th, tw, self.numbers.bytes()].iter().try_fold(1usize, |all, &n| all.checked_mul(n));
        let fits = |tiles: &[u8]| Some(tiles.len()) == bytes;
        if self.below >= th || hidden > th || self.width_overlaps.iter().any(|&overlap| overlap >= tw) || !fits(self.tiles) || self.above.is_some_and(|(above, _)| !fits(above)) {
            return Err(MediaError::Geometry(format!(
                "a row of {columns} tiles of {th}x{tw} with {} planes, {hidden} rows under the one above and {} under the next, doesn't fit its {} bytes",
                self.planes,
                self.below,
                self.tiles.len()
            )));
        }
        let shown: Vec<usize> = (0..columns).map(|c| tw - self.width_overlaps.get(c).copied().unwrap_or(0)).collect();
        let (rows, width) = (th - self.below, shown.iter().sum::<usize>());
        let down = linear_blend_weights(hidden);
        let across: Vec<_> = self.width_overlaps.iter().map(|&overlap| linear_blend_weights(overlap)).collect();
        let tile_stride = self.planes * th * tw;
        let mut out = vec![0.0_f32; self.planes * rows * width];
        out.par_chunks_mut(rows * width).enumerate().for_each(|(plane, out)| {
            for (y, out) in out.chunks_exact_mut(width).enumerate() {
                let at = |c: usize, y: usize| c * tile_stride + (plane * th + y) * tw;
                let mut left = 0;
                for c in 0..columns {
                    let out = &mut out[left..left + shown[c]];
                    left += shown[c];
                    let here = at(c, y);
                    match self.above.filter(|_| y < hidden) {
                        Some((above, _)) => {
                            let (up, a, b) = (at(c, th - hidden + y), down.0[y], down.1[y]);
                            out.iter_mut().enumerate().for_each(|(x, out)| *out = read(above, up + x) * a + read(self.tiles, here + x) * b);
                        }
                        None => out.iter_mut().enumerate().for_each(|(x, out)| *out = read(self.tiles, here + x)),
                    }
                    if c > 0 {
                        let (overlap, (a, b)) = (self.width_overlaps[c - 1], &across[c - 1]);
                        let before = at(c - 1, y) + tw - overlap;
                        out.iter_mut().take(overlap).enumerate().for_each(|(x, out)| *out = read(self.tiles, before + x) * a[x] + *out * b[x]);
                    }
                }
            }
        });
        Ok(out)
    }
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
        let lut = crate::image::bf16_neg1_1_to_u8_lut();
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
/// `strassen::noise::DeterministicNormalRng`.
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
// 6. RGB8 Video Frame Chunk & Temporal Latent Edge Padding
// ============================================================================

/// Contiguous interleaved `RGB8` video frame chunk (`[num_frames, height, width, 3]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rgb8FrameChunk {
    pub num_frames: usize,
    pub height: usize,
    pub width: usize,
    pub data: Vec<u8>,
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

// ============================================================================
// 7. Latent-Diff ROI Tile Selector for Sparse Tiled VAE Decode (`cr-744`)
// ============================================================================

/// Minimum receptive-field pixel halo dilated around active latent cells (`>= 64 px`).
pub const DEFAULT_ROI_RECEPTIVE_FIELD_HALO_PX: usize = 64;
/// Default minimum normalized RMS L2 per-latent-cell diff threshold (`0.50`) for strong active
/// cores after subtracting per-channel 25%-trimmed mean (IQM) background DC bias.
pub const DEFAULT_ROI_CELL_ENERGY_THRESHOLD: f32 = 0.70;
/// Default minimum lower hysteresis & subtle-drift per-cell energy threshold (`0.25`). Connected
/// cells above the effective subtle threshold expand active cores to capture soft cast shadows,
/// while widespread background energy above it triggers global-edit auto-bypass.
pub const DEFAULT_ROI_SUBTLE_CELL_ENERGY_THRESHOLD: f32 = 0.25;
/// Default additive margin above the DC-centered median background noise floor (`p50_energy`)
/// required for a cell to qualify as a strong active core (`0.35`).
pub const DEFAULT_ROI_BG_CORE_MARGIN: f32 = 0.35;
/// Default additive margin above the DC-centered median background noise floor (`p50_energy`)
/// used for cast-shadow hysteresis expansion and inactive subtle-tail checks (`0.22`).
pub const DEFAULT_ROI_BG_SUBTLE_MARGIN: f32 = 0.22;
/// Default maximum RMS channel mean shift before auto-bypassing to `AllTiles` (`0.70`).
/// Calibrated on live RTX 5090 `minimax-h3-image` 4 MP edits: 6-step distilled localized/no-edit
/// runs exhibit `~0.35–0.45` intrinsic latent mean drift vs `H3VaeEncoder`, while global
/// color/lighting shifts measure `1.14–1.35`.
pub const DEFAULT_ROI_MAX_GLOBAL_MEAN_SHIFT: f32 = 0.70;
/// Default maximum single-channel normalized mean shift before auto-bypassing to `AllTiles`
/// (`1.60`), preventing 24/32-channel RMS dilution of 1-2 channel exposure/tint shifts while
/// accommodating `~0.85–1.09` intrinsic distilled-DiT single-channel DC bias (vs `2.44–3.43` on
/// global relights).
pub const DEFAULT_ROI_MAX_CHANNEL_MEAN_SHIFT: f32 = 1.60;
/// Default maximum DC-centered mean per-cell energy across skipped (`!dilated`) background cells
/// (`0.65`). Calibrated on live RTX 5090 `minimax-h3-image` 4 MP edits: 6-step distilled
/// localized/no-edit runs measure `p50 ≈ 0.50` (`p90 ≈ 0.70`) from DiT + stochastic VAE posterior
/// noise, while global relights measure `p50 ≈ 1.09` (`p90 ≈ 1.40`).
pub const DEFAULT_ROI_MAX_INACTIVE_MEAN_ENERGY: f32 = 0.65;
/// Default maximum fraction of skipped (`!dilated`) background cells exceeding the effective
/// subtle energy threshold before auto-bypassing to `AllTiles` (`0.25`).
pub const DEFAULT_ROI_MAX_INACTIVE_SUBTLE_FRACTION: f64 = 0.25;
/// Default maximum active tile fraction before auto-bypassing to `AllTiles` (`0.60`).
pub const DEFAULT_ROI_MAX_ACTIVE_TILE_FRACTION: f64 = 0.60;
/// Default maximum raw active latent cell fraction before auto-bypassing to `AllTiles` (`0.50`).
pub const DEFAULT_ROI_MAX_ACTIVE_CELL_FRACTION: f64 = 0.50;
/// Default max cell energy below which `0` active cells counts as exact latent identity.
pub const DEFAULT_ROI_IDENTITY_ENERGY_EPSILON: f32 = 1e-4;

/// Configuration for latent-space ROI tile selection (`cr-744` Level 1).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LatentRoiConfig {
    /// Minimum per-latent-cell DC-centered normalized RMS L2 diff energy threshold above which a
    /// cell is a strong core (effective threshold is `max(cell_energy_threshold, bg_floor + bg_core_margin)`).
    pub cell_energy_threshold: f32,
    /// Minimum lower hysteresis threshold (`<= cell_energy_threshold`): 8-connected neighbors above
    /// `max(subtle_cell_energy_threshold, bg_floor + bg_subtle_margin)` expand active cores
    /// (protecting soft cast shadows), and widespread inactive cells above it bypass to `AllTiles`.
    pub subtle_cell_energy_threshold: f32,
    /// Additive margin above the median background noise floor (`p50_energy`) for strong cores.
    pub bg_core_margin: f32,
    /// Additive margin above the median background noise floor (`p50_energy`) for subtle tails.
    pub bg_subtle_margin: f32,
    /// Maximum normalized RMS channel mean shift before bypassing to `AllTiles` (relight guard).
    pub max_global_mean_shift: f32,
    /// Maximum single-channel normalized mean shift before bypassing to `AllTiles` (guards
    /// against `1/sqrt(C)` dilution on 24/32-channel VAEs).
    pub max_channel_mean_shift: f32,
    /// Maximum DC-centered mean per-cell energy across inactive (`!dilated`) cells before bypassing.
    pub max_inactive_mean_energy: f32,
    /// Maximum fraction of inactive (`!dilated`) cells exceeding the effective subtle threshold
    /// before bypassing to `AllTiles`.
    pub max_inactive_subtle_fraction: f64,
    /// Maximum dilated active tile fraction (`0.0..=1.0`) before bypassing to `AllTiles`.
    pub max_active_tile_fraction: f64,
    /// Maximum raw (undilated) active latent cell fraction (`0.0..=1.0`) before bypassing.
    pub max_active_cell_fraction: f64,
    /// Minimum receptive-field pixel halo dilated on top of `cr-667` Snapback's boundary ring
    /// (clamped to `>= 64 px` to protect decoder receptive fields).
    pub receptive_field_halo_px: usize,
    /// Maximum per-cell energy (and global mean shift) below which `0` active cells counts as
    /// exact identity (skip all tiles); above this epsilon, `0` active cells conservatively
    /// bypasses to `AllTiles` so an ultra-subtle edit or tint is never clipped.
    pub identity_energy_epsilon: f32,
}

impl Default for LatentRoiConfig {
    fn default() -> Self {
        Self {
            cell_energy_threshold: DEFAULT_ROI_CELL_ENERGY_THRESHOLD,
            subtle_cell_energy_threshold: DEFAULT_ROI_SUBTLE_CELL_ENERGY_THRESHOLD,
            bg_core_margin: DEFAULT_ROI_BG_CORE_MARGIN,
            bg_subtle_margin: DEFAULT_ROI_BG_SUBTLE_MARGIN,
            max_global_mean_shift: DEFAULT_ROI_MAX_GLOBAL_MEAN_SHIFT,
            max_channel_mean_shift: DEFAULT_ROI_MAX_CHANNEL_MEAN_SHIFT,
            max_inactive_mean_energy: DEFAULT_ROI_MAX_INACTIVE_MEAN_ENERGY,
            max_inactive_subtle_fraction: DEFAULT_ROI_MAX_INACTIVE_SUBTLE_FRACTION,
            max_active_tile_fraction: DEFAULT_ROI_MAX_ACTIVE_TILE_FRACTION,
            max_active_cell_fraction: DEFAULT_ROI_MAX_ACTIVE_CELL_FRACTION,
            receptive_field_halo_px: DEFAULT_ROI_RECEPTIVE_FIELD_HALO_PX,
            identity_energy_epsilon: DEFAULT_ROI_IDENTITY_ENERGY_EPSILON,
        }
    }
}

/// Reason why [`select_active_tiles_from_latent_diff`] bypassed sparse ROI skipping and requested
/// full-frame decoding of all tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RoiBypassReason {
    /// Tile grid has `<= 1` tile (nothing to skip).
    SingleTile,
    /// Non-finite (`NaN`/`Inf`) element present in `z_out` or `z_src`.
    NonFiniteLatent,
    /// Global RMS or per-channel max mean shifted beyond threshold (relight / color grade).
    GlobalMeanShift,
    /// Raw or hysteresis-expanded active latent cell fraction exceeded `max_active_cell_fraction`.
    ActiveCellFractionExceeded,
    /// Subtle background / inactive-cell energy exceeded safe threshold (subtle relight/grade).
    BackgroundEnergyExceeded,
    /// Dilated active tile fraction exceeded `max_active_tile_fraction`.
    ActiveTileFractionExceeded,
    /// No cell crossed `cell_energy_threshold`, yet `max_cell_energy > identity_energy_epsilon`
    /// (fail-safe guard so ultra-subtle edits are never discarded).
    SubtleBelowThreshold,
}

impl RoiBypassReason {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SingleTile => "single_tile",
            Self::NonFiniteLatent => "non_finite_latent",
            Self::GlobalMeanShift => "global_mean_shift",
            Self::ActiveCellFractionExceeded => "active_cell_fraction_exceeded",
            Self::BackgroundEnergyExceeded => "background_energy_exceeded",
            Self::ActiveTileFractionExceeded => "active_tile_fraction_exceeded",
            Self::SubtleBelowThreshold => "subtle_below_threshold",
        }
    }
}

/// Diagnostic summary returned alongside [`RoiTileSelection`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoiTileSelectionStats {
    pub total_tiles: usize,
    pub active_tiles: usize,
    pub raw_active_cells: usize,
    pub dilated_active_cells: usize,
    pub total_cells: usize,
    pub global_mean_shift: f32,
    pub max_channel_mean_shift: f32,
    pub inactive_mean_energy: f32,
    pub p25_energy: f32,
    pub p50_energy: f32,
    pub p90_energy: f32,
    pub max_cell_energy: f32,
    pub total_pad_px: usize,
    pub pad_latent_cells: usize,
}

/// Result of latent-space ROI tile selection (`cr-744` Level 1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RoiTileSelection {
    /// Decode every tile identically to full-frame tiled decoding.
    AllTiles {
        reason: RoiBypassReason,
        stats: RoiTileSelectionStats,
    },
    /// Decode ONLY tiles where `active_tiles[row * num_cols + col] == true` and pull untouched
    /// pixels directly from the original native source image.
    Subset {
        active_tiles: Vec<bool>,
        stats: RoiTileSelectionStats,
    },
}

impl RoiTileSelection {
    #[inline]
    pub fn is_all_tiles(&self) -> bool {
        matches!(self, Self::AllTiles { .. })
    }

    #[inline]
    pub fn active_tiles(&self) -> Option<&[bool]> {
        match self {
            Self::Subset { active_tiles, .. } => Some(active_tiles),
            Self::AllTiles { .. } => None,
        }
    }

    #[inline]
    pub fn stats(&self) -> &RoiTileSelectionStats {
        match self {
            Self::AllTiles { stats, .. } | Self::Subset { stats, .. } => stats,
        }
    }

    #[inline]
    pub fn bypass_reason(&self) -> Option<RoiBypassReason> {
        match self {
            Self::AllTiles { reason, .. } => Some(*reason),
            Self::Subset { .. } => None,
        }
    }
}

/// Pixel width of `cr-667` Snapback's boundary ring (`KEEP_FEATHER_FRACTION` L2 EDT reach plus
/// `3σ` support of both the measurement blur `KEEP_BLUR_SIGMA` and 2-band low-pass blur
/// `KEEP_TWO_BAND_LOWPASS_SIGMA`) that must be decoded identically to full-frame decoding so
/// CIE-Lab shade matching and 2-band feather blending see exact VAE outputs.
pub fn snapback_boundary_ring_px(pix_h: usize, pix_w: usize) -> usize {
    let long_side = pix_h.max(pix_w) as f64;
    let blur_support = 3.0
        * (f64::from(crate::edit_preserve::KEEP_BLUR_SIGMA)
            + f64::from(crate::edit_preserve::KEEP_TWO_BAND_LOWPASS_SIGMA))
        / (crate::edit_preserve::KEEP_MEASURE_SIDE as f64);
    let reach_frac = crate::edit_preserve::KEEP_FEATHER_FRACTION + blur_support;
    (reach_frac * long_side).ceil().max(0.0) as usize
}

fn parse_single_image_latent_chw(shape: &[usize]) -> Result<(usize, usize, usize)> {
    match shape {
        &[c, h, w] => Ok((c, h, w)),
        &[1, c, h, w] => Ok((c, h, w)),
        &[1, c, 1, h, w] => Ok((c, h, w)),
        other => Err(MediaError::Geometry(format!(
            "select_active_tiles_from_latent_diff expects [C, H, W], [1, C, H, W], or [1, C, 1, H, W], got {other:?}"
        ))),
    }
}

fn validate_axis_for_latent_grid(
    axis: &AxisTilePlan,
    expected_pix: usize,
    spatial_ratio: usize,
    label: &str,
) -> Result<()> {
    if axis.starts.is_empty()
        || axis.starts.len() != axis.lengths.len()
        || axis.overlaps.len() + 1 != axis.starts.len()
    {
        return Err(MediaError::Geometry(format!(
            "select_active_tiles_from_latent_diff invalid {label} AxisTilePlan"
        )));
    }
    let mut max_end = 0usize;
    for (&s, &l) in axis.starts.iter().zip(axis.lengths.iter()) {
        if l == 0 || !s.is_multiple_of(spatial_ratio) || !l.is_multiple_of(spatial_ratio) {
            return Err(MediaError::Geometry(format!(
                "select_active_tiles_from_latent_diff {label} tile ({s}, {l}) not divisible by spatial_ratio {spatial_ratio}"
            )));
        }
        let end = s.checked_add(l).ok_or_else(|| {
            MediaError::Geometry(format!("select_active_tiles_from_latent_diff {label} overflow"))
        })?;
        max_end = max_end.max(end);
    }
    if max_end != expected_pix {
        return Err(MediaError::Geometry(format!(
            "select_active_tiles_from_latent_diff {label} extent {max_end} != latent*ratio {expected_pix}"
        )));
    }
    Ok(())
}

/// Exact `O(h * w)` separable 2D box dilation of a boolean mask by radius `pad` along both axes.
fn dilate_bool_mask_2d(mask: &[bool], h: usize, w: usize, pad: usize) -> Vec<bool> {
    if pad == 0 || h == 0 || w == 0 {
        return mask.to_vec();
    }
    let pad = pad.min(h.max(w));
    let mut horiz = vec![false; h * w];
    for y in 0..h {
        let row = &mask[y * w..(y + 1) * w];
        let dst = &mut horiz[y * w..(y + 1) * w];
        let mut count = 0usize;
        let init_hi = pad.min(w - 1);
        for &v in &row[..=init_hi] {
            count += usize::from(v);
        }
        for x in 0..w {
            dst[x] = count > 0;
            if x >= pad && row[x - pad] {
                count -= 1;
            }
            if x + pad + 1 < w && row[x + pad + 1] {
                count += 1;
            }
        }
    }
    let mut out = vec![false; h * w];
    let mut col_counts = vec![0usize; w];
    let init_hi = pad.min(h - 1);
    for y in 0..=init_hi {
        let row = &horiz[y * w..(y + 1) * w];
        for x in 0..w {
            col_counts[x] += usize::from(row[x]);
        }
    }
    for y in 0..h {
        let dst = &mut out[y * w..(y + 1) * w];
        for x in 0..w {
            dst[x] = col_counts[x] > 0;
        }
        if y >= pad {
            let leaving = &horiz[(y - pad) * w..(y - pad + 1) * w];
            for x in 0..w {
                col_counts[x] -= usize::from(leaving[x]);
            }
        }
        if y + pad + 1 < h {
            let entering = &horiz[(y + pad + 1) * w..(y + pad + 2) * w];
            for x in 0..w {
                col_counts[x] += usize::from(entering[x]);
            }
        }
    }
    out
}

/// 8-connected double-threshold hysteresis expansion from `core` across neighbors whose energy
/// exceeds `low_threshold` (captures soft cast shadows and lighting halos connected to edits).
fn hysteresis_expand_2d(
    core: &[bool],
    energy: &[f32],
    h: usize,
    w: usize,
    low_threshold: f32,
) -> (Vec<bool>, usize) {
    let mut active = core.to_vec();
    let mut queue = std::collections::VecDeque::new();
    let mut count = 0usize;
    for (idx, &is_core) in core.iter().enumerate() {
        if is_core {
            queue.push_back(idx);
            count += 1;
        }
    }
    while let Some(idx) = queue.pop_front() {
        let (y, x) = (idx / w, idx % w);
        let y_lo = y.saturating_sub(1);
        let y_hi = (y + 1).min(h - 1);
        let x_lo = x.saturating_sub(1);
        let x_hi = (x + 1).min(w - 1);
        for ny in y_lo..=y_hi {
            let row_off = ny * w;
            for nx in x_lo..=x_hi {
                let nidx = row_off + nx;
                if !active[nidx] && energy[nidx] > low_threshold {
                    active[nidx] = true;
                    count += 1;
                    queue.push_back(nidx);
                }
            }
        }
    }
    (active, count)
}

/// Exact `O(N)` 25%-trimmed interquartile mean (IQM) of a finite `f32` slice.
///
/// Discards the lowest 25% and highest 25% tails before averaging the middle 50% in FP64:
/// immune to strong localized edits covering up to ~25% of either sign, cancels uniform DiT
/// per-channel DC bias cleanly, and avoids the discontinuous jump of an unsmoothed median on
/// zero-mean bimodal perturbations.
pub fn trimmed_mean_f32_in_place(buf: &mut [f32]) -> f32 {
    let n = buf.len();
    if n == 0 {
        return 0.0;
    }
    if n < 4 {
        let sum: f64 = buf.iter().map(|&v| f64::from(v)).sum();
        return (sum / n as f64) as f32;
    }
    let lo = n / 4;
    let hi = (n * 3) / 4;
    buf.select_nth_unstable_by(hi, f32::total_cmp);
    buf[..hi].select_nth_unstable_by(lo, f32::total_cmp);
    let mid = &buf[lo..hi];
    let sum: f64 = mid.iter().map(|&v| f64::from(v)).sum();
    (sum / mid.len() as f64) as f32
}

/// Exact `O(N)` `(p25, p50, p90)` order statistics of a finite per-cell energy slice.
pub fn energy_percentiles_f32(energy: &[f32]) -> (f32, f32, f32) {
    let n = energy.len();
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    let mut buf = energy.to_vec();
    let idx90 = (n.saturating_mul(9) / 10).min(n - 1);
    let idx50 = (n / 2).min(idx90);
    let idx25 = (n / 4).min(idx50);
    let (lo90, p90_ref, _) = buf.select_nth_unstable_by(idx90, f32::total_cmp);
    let p90 = *p90_ref;
    let p50 = if idx50 == idx90 {
        p90
    } else {
        let (_, p50_ref, _) = lo90.select_nth_unstable_by(idx50, f32::total_cmp);
        *p50_ref
    };
    let p25 = if idx25 == idx50 {
        p50
    } else {
        let (_, p25_ref, _) = buf[..idx50].select_nth_unstable_by(idx25, f32::total_cmp);
        *p25_ref
    };
    (p25, p50, p90)
}

/// Select the minimal set of tiles in `grid` that must be decoded by the VAE given denoised
/// latent `z_out` and same-resolution source latent `z_src` (`cr-744` Level 1).
///
/// Guarantees:
/// - **Multi-rank support:** handles 2D `[C, H, W]` / `[1, C, H, W]` and 3D single-frame
///   `[1, C, 1, H, W]` latents seamlessly.
/// - **Strict Global-Edit Auto-Bypass:** returns [`RoiTileSelection::AllTiles`] whenever global
///   RMS or per-channel max mean shifts beyond threshold (relighting / color grade), active or
///   subtle cells exceed `cfg.max_active_cell_fraction`, DC-centered background / inactive-cell
///   energy exceeds safe thresholds, dilated active tiles exceed `cfg.max_active_tile_fraction`,
///   latents contain non-finite values, or subtle sub-threshold diffs exceed
///   `cfg.identity_energy_epsilon`.
/// - **Robust DC-bias & noise-floor calibration:** after enforcing the global mean-shift guard,
///   subtracts per-channel 25%-trimmed interquartile mean (IQM) diff (immune to strong localized
///   edits, cancelling intrinsic distilled-DiT uniform DC offsets cleanly) and adapts active-core /
///   hysteresis thresholds to the background median noise floor (`p50_energy`).
/// - **Cast-shadow hysteresis + receptive-field & Snapback boundary-ring coverage:** expands
///   strong active cores across 8-connected neighbors above the effective subtle threshold,
///   then dilates by `>= 64 px + snapback_boundary_ring_px(pix_h, pix_w)` and activates **every**
///   tile overlapping the dilated region so every pixel inside the edited ROI, connected cast
///   shadows, and `cr-667` CIE-Lab shade-match ring is decoded bit-identically to full-frame
///   tiled decoding.
pub fn select_active_tiles_from_latent_diff(
    z_out: &[f32],
    z_src: &[f32],
    shape: &[usize],
    grid: &TileGridPlan,
    spatial_ratio: usize,
    cfg: &LatentRoiConfig,
) -> Result<RoiTileSelection> {
    if spatial_ratio == 0 {
        return Err(MediaError::Geometry(
            "select_active_tiles_from_latent_diff spatial_ratio must be positive".into(),
        ));
    }
    if !cfg.cell_energy_threshold.is_finite()
        || cfg.cell_energy_threshold <= 0.0
        || !cfg.subtle_cell_energy_threshold.is_finite()
        || cfg.subtle_cell_energy_threshold <= 0.0
        || cfg.subtle_cell_energy_threshold > cfg.cell_energy_threshold
        || !cfg.bg_core_margin.is_finite()
        || cfg.bg_core_margin < 0.0
        || !cfg.bg_subtle_margin.is_finite()
        || cfg.bg_subtle_margin < 0.0
        || cfg.bg_subtle_margin > cfg.bg_core_margin
        || !cfg.max_global_mean_shift.is_finite()
        || cfg.max_global_mean_shift <= 0.0
        || !cfg.max_channel_mean_shift.is_finite()
        || cfg.max_channel_mean_shift <= 0.0
        || !cfg.max_inactive_mean_energy.is_finite()
        || cfg.max_inactive_mean_energy <= 0.0
        || !cfg.max_inactive_subtle_fraction.is_finite()
        || !(0.0..=1.0).contains(&cfg.max_inactive_subtle_fraction)
        || !cfg.max_active_tile_fraction.is_finite()
        || !(0.0..=1.0).contains(&cfg.max_active_tile_fraction)
        || !cfg.max_active_cell_fraction.is_finite()
        || !(0.0..=1.0).contains(&cfg.max_active_cell_fraction)
        || !cfg.identity_energy_epsilon.is_finite()
        || cfg.identity_energy_epsilon < 0.0
    {
        return Err(MediaError::Config(
            "select_active_tiles_from_latent_diff invalid LatentRoiConfig thresholds".into(),
        ));
    }

    let (channels, h_lat, w_lat) = parse_single_image_latent_chw(shape)?;
    if channels == 0 || h_lat == 0 || w_lat == 0 {
        return Err(MediaError::Geometry(format!(
            "select_active_tiles_from_latent_diff requires non-empty dims, got {shape:?}"
        )));
    }
    let total_cells = h_lat
        .checked_mul(w_lat)
        .ok_or_else(|| MediaError::Geometry("latent spatial cell count overflow".into()))?;
    let expected = channels
        .checked_mul(total_cells)
        .ok_or_else(|| MediaError::Geometry("latent element count overflow".into()))?;
    if z_out.len() != expected || z_src.len() != expected {
        return Err(MediaError::Geometry(format!(
            "select_active_tiles_from_latent_diff len mismatch: z_out={}, z_src={}, expected={expected}",
            z_out.len(),
            z_src.len()
        )));
    }
    let pix_h = h_lat
        .checked_mul(spatial_ratio)
        .ok_or_else(|| MediaError::Geometry("pix_h overflow".into()))?;
    let pix_w = w_lat
        .checked_mul(spatial_ratio)
        .ok_or_else(|| MediaError::Geometry("pix_w overflow".into()))?;
    validate_axis_for_latent_grid(&grid.y, pix_h, spatial_ratio, "y")?;
    validate_axis_for_latent_grid(&grid.x, pix_w, spatial_ratio, "x")?;

    let total_tiles = grid.num_tiles();
    let total_pad_px = cfg
        .receptive_field_halo_px
        .max(DEFAULT_ROI_RECEPTIVE_FIELD_HALO_PX)
        .saturating_add(snapback_boundary_ring_px(pix_h, pix_w));
    let pad_latent_cells = total_pad_px.div_ceil(spatial_ratio);

    let make_stats = |active_tiles,
                      raw_active_cells,
                      dilated_active_cells,
                      global_mean_shift,
                      max_channel_mean_shift,
                      inactive_mean_energy,
                      p25_energy,
                      p50_energy,
                      p90_energy,
                      max_cell_energy| {
        RoiTileSelectionStats {
            total_tiles,
            active_tiles,
            raw_active_cells,
            dilated_active_cells,
            total_cells,
            global_mean_shift,
            max_channel_mean_shift,
            inactive_mean_energy,
            p25_energy,
            p50_energy,
            p90_energy,
            max_cell_energy,
            total_pad_px,
            pad_latent_cells,
        }
    };

    if total_tiles <= 1 {
        return Ok(RoiTileSelection::AllTiles {
            reason: RoiBypassReason::SingleTile,
            stats: make_stats(total_tiles, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        });
    }

    // Pass 1: Finiteness guard + per-channel source mean/variance & output mean (FP64 accum).
    let inv_n = 1.0_f64 / (total_cells as f64);
    let mut mean_src = vec![0.0_f64; channels];
    let mut mean_out = vec![0.0_f64; channels];
    let mut var_src = vec![0.0_f64; channels];
    for ch in 0..channels {
        let base = ch * total_cells;
        let src_c = &z_src[base..base + total_cells];
        let out_c = &z_out[base..base + total_cells];
        let (mut sum_s, mut sum_o) = (0.0_f64, 0.0_f64);
        for (&s, &o) in src_c.iter().zip(out_c.iter()) {
            if !s.is_finite() || !o.is_finite() {
                return Ok(RoiTileSelection::AllTiles {
                    reason: RoiBypassReason::NonFiniteLatent,
                    stats: make_stats(
                        total_tiles,
                        0,
                        0,
                        f32::NAN,
                        f32::NAN,
                        f32::NAN,
                        f32::NAN,
                        f32::NAN,
                        f32::NAN,
                        f32::NAN,
                    ),
                });
            }
            sum_s += f64::from(s);
            sum_o += f64::from(o);
        }
        let ms = sum_s * inv_n;
        mean_src[ch] = ms;
        mean_out[ch] = sum_o * inv_n;
        let mut sq = 0.0_f64;
        for &s in src_c {
            let d = f64::from(s) - ms;
            sq += d * d;
        }
        var_src[ch] = sq * inv_n;
    }

    let global_std = (var_src.iter().sum::<f64>() / (channels as f64)).sqrt();
    let mut inv_scale = vec![0.0_f32; channels];
    let mut mean_shift_sq = 0.0_f64;
    let mut max_channel_mean_shift = 0.0_f32;
    for ch in 0..channels {
        // Scale-invariant across unit-std normalized latents, multi-std raw KL latents, and flat canvases.
        let scale = var_src[ch].sqrt().max(global_std * 0.25).max(0.5);
        inv_scale[ch] = (1.0 / scale) as f32;
        let dm = (mean_out[ch] - mean_src[ch]) / scale;
        mean_shift_sq += dm * dm;
        max_channel_mean_shift = max_channel_mean_shift.max(dm.abs() as f32);
    }
    let global_mean_shift = (mean_shift_sq / (channels as f64)).sqrt() as f32;

    // Pass 2: Per-channel 25%-trimmed-mean (IQM) DC-centered normalized RMS L2 diff energy +
    // energy quantiles. Computing Pass 2 before the `GlobalMeanShift` bypass ensures real-GPU
    // diagnostics always report exact `p25/p50/p90/max` and `raw_active_cells` even on global relights.
    let mut sum_sq = vec![0.0_f32; total_cells];
    let mut diff_scratch = vec![0.0_f32; total_cells];
    for ch in 0..channels {
        let base = ch * total_cells;
        let inv_s = inv_scale[ch];
        let src_c = &z_src[base..base + total_cells];
        let out_c = &z_out[base..base + total_cells];
        for i in 0..total_cells {
            diff_scratch[i] = out_c[i] - src_c[i];
        }
        let dc_bias = trimmed_mean_f32_in_place(&mut diff_scratch);
        for i in 0..total_cells {
            let d = (out_c[i] - src_c[i] - dc_bias) * inv_s;
            sum_sq[i] += d * d;
        }
    }
    let inv_c = 1.0_f32 / (channels as f32);
    let mut energy = vec![0.0_f32; total_cells];
    let mut max_cell_energy = 0.0_f32;
    for (i, &sq) in sum_sq.iter().enumerate() {
        let e = (sq * inv_c).sqrt();
        energy[i] = e;
        if e > max_cell_energy {
            max_cell_energy = e;
        }
    }
    let (p25_energy, p50_energy, p90_energy) = energy_percentiles_f32(&energy);

    let bg_floor = p50_energy.min(cfg.max_inactive_mean_energy);
    let eff_core_threshold = cfg
        .cell_energy_threshold
        .max(bg_floor + cfg.bg_core_margin);
    let eff_subtle_threshold = cfg
        .subtle_cell_energy_threshold
        .max(bg_floor + cfg.bg_subtle_margin)
        .min(eff_core_threshold);

    let mut raw_active = vec![false; total_cells];
    let mut raw_active_cells = 0usize;
    let mut base_core_cells = 0usize;
    for (i, &e) in energy.iter().enumerate() {
        if e > cfg.cell_energy_threshold {
            base_core_cells += 1;
        }
        if e > eff_core_threshold {
            raw_active[i] = true;
            raw_active_cells += 1;
        }
    }

    if global_mean_shift > cfg.max_global_mean_shift
        || max_channel_mean_shift > cfg.max_channel_mean_shift
    {
        return Ok(RoiTileSelection::AllTiles {
            reason: RoiBypassReason::GlobalMeanShift,
            stats: make_stats(
                total_tiles,
                raw_active_cells,
                0,
                global_mean_shift,
                max_channel_mean_shift,
                p50_energy,
                p25_energy,
                p50_energy,
                p90_energy,
                max_cell_energy,
            ),
        });
    }

    if p50_energy > cfg.max_inactive_mean_energy {
        let mean_all = (energy.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_n) as f32;
        let reason =
            if (base_core_cells as f64 / total_cells as f64) > cfg.max_active_cell_fraction {
                RoiBypassReason::ActiveCellFractionExceeded
            } else {
                RoiBypassReason::BackgroundEnergyExceeded
            };
        return Ok(RoiTileSelection::AllTiles {
            reason,
            stats: make_stats(
                total_tiles,
                base_core_cells,
                0,
                global_mean_shift,
                max_channel_mean_shift,
                mean_all,
                p25_energy,
                p50_energy,
                p90_energy,
                max_cell_energy,
            ),
        });
    }

    if (raw_active_cells as f64 / total_cells as f64) > cfg.max_active_cell_fraction {
        return Ok(RoiTileSelection::AllTiles {
            reason: RoiBypassReason::ActiveCellFractionExceeded,
            stats: make_stats(
                total_tiles,
                raw_active_cells,
                0,
                global_mean_shift,
                max_channel_mean_shift,
                p50_energy,
                p25_energy,
                p50_energy,
                p90_energy,
                max_cell_energy,
            ),
        });
    }

    if raw_active_cells == 0 {
        if max_cell_energy > cfg.identity_energy_epsilon
            || global_mean_shift > cfg.identity_energy_epsilon
        {
            return Ok(RoiTileSelection::AllTiles {
                reason: RoiBypassReason::SubtleBelowThreshold,
                stats: make_stats(
                    total_tiles,
                    0,
                    0,
                    global_mean_shift,
                    max_channel_mean_shift,
                    p50_energy,
                    p25_energy,
                    p50_energy,
                    p90_energy,
                    max_cell_energy,
                ),
            });
        }
        return Ok(RoiTileSelection::Subset {
            active_tiles: vec![false; total_tiles],
            stats: make_stats(
                0,
                0,
                0,
                global_mean_shift,
                max_channel_mean_shift,
                0.0,
                p25_energy,
                p50_energy,
                p90_energy,
                max_cell_energy,
            ),
        });
    }

    // Pass 2b: Despeckle isolated 1-2 cell stochastic VAE posterior noise outliers before
    // hysteresis & 224 px halo dilation. Keep any cell with >= 2 active 8-neighbors (any >= 2x2
    // edit patch) OR a genuinely strong spike (`> eff_core_threshold + 0.65`, preserving real
    // 1-cell specular highlights/dots while stopping random background specks from inflating 10x).
    let strong_singleton_threshold = eff_core_threshold + 0.65;
    let mut despeckled = vec![false; total_cells];
    let mut despeckled_cells = 0usize;
    for y in 0..h_lat {
        let y_lo = y.saturating_sub(1);
        let y_hi = (y + 1).min(h_lat - 1);
        for x in 0..w_lat {
            let idx = y * w_lat + x;
            if !raw_active[idx] {
                continue;
            }
            if energy[idx] > strong_singleton_threshold {
                despeckled[idx] = true;
                despeckled_cells += 1;
                continue;
            }
            let x_lo = x.saturating_sub(1);
            let x_hi = (x + 1).min(w_lat - 1);
            let mut active_nb = 0usize;
            for ny in y_lo..=y_hi {
                for nx in x_lo..=x_hi {
                    if (ny != y || nx != x) && raw_active[ny * w_lat + nx] {
                        active_nb += 1;
                    }
                }
            }
            if active_nb >= 2 {
                despeckled[idx] = true;
                despeckled_cells += 1;
            }
        }
    }
    if despeckled_cells == 0 {
        return Ok(RoiTileSelection::AllTiles {
            reason: RoiBypassReason::SubtleBelowThreshold,
            stats: make_stats(
                total_tiles,
                0,
                0,
                global_mean_shift,
                max_channel_mean_shift,
                p50_energy,
                p25_energy,
                p50_energy,
                p90_energy,
                max_cell_energy,
            ),
        });
    }

    // Pass 3a: 8-connected hysteresis expansion from despeckled cores across soft cast-shadow tails.
    let (hysteresis_active, hysteresis_cells) =
        hysteresis_expand_2d(&despeckled, &energy, h_lat, w_lat, eff_subtle_threshold);
    if (hysteresis_cells as f64 / total_cells as f64) > cfg.max_active_cell_fraction {
        return Ok(RoiTileSelection::AllTiles {
            reason: RoiBypassReason::ActiveCellFractionExceeded,
            stats: make_stats(
                total_tiles,
                hysteresis_cells,
                0,
                global_mean_shift,
                max_channel_mean_shift,
                p50_energy,
                p25_energy,
                p50_energy,
                p90_energy,
                max_cell_energy,
            ),
        });
    }

    // Pass 3b: Dilate hysteresis-active latent mask by receptive-field halo + Snapback boundary ring.
    let dilated = dilate_bool_mask_2d(&hysteresis_active, h_lat, w_lat, pad_latent_cells);
    let dilated_active_cells = dilated.iter().filter(|&&v| v).count();

    // Pass 3c: Background / inactive-cell subtle-relight energy guard across skipped `!dilated` cells.
    let (mut inactive_count, mut inactive_subtle_count, mut inactive_energy_sum) =
        (0usize, 0usize, 0.0_f64);
    for (i, &is_dil) in dilated.iter().enumerate() {
        if !is_dil {
            let e = energy[i];
            inactive_count += 1;
            inactive_energy_sum += f64::from(e);
            if e > eff_subtle_threshold {
                inactive_subtle_count += 1;
            }
        }
    }
    let inactive_mean_energy = if inactive_count > 0 {
        (inactive_energy_sum / inactive_count as f64) as f32
    } else {
        0.0
    };
    let inactive_subtle_frac = if inactive_count > 0 {
        inactive_subtle_count as f64 / inactive_count as f64
    } else {
        0.0
    };
    if inactive_mean_energy > cfg.max_inactive_mean_energy
        || inactive_subtle_frac > cfg.max_inactive_subtle_fraction
    {
        return Ok(RoiTileSelection::AllTiles {
            reason: RoiBypassReason::BackgroundEnergyExceeded,
            stats: make_stats(
                total_tiles,
                hysteresis_cells,
                dilated_active_cells,
                global_mean_shift,
                max_channel_mean_shift,
                inactive_mean_energy,
                p25_energy,
                p50_energy,
                p90_energy,
                max_cell_energy,
            ),
        });
    }

    // Pass 4: Integral image for O(1) tile intersection queries across `grid`.
    let stride = w_lat + 1;
    let mut integral = vec![0usize; (h_lat + 1) * stride];
    for y in 0..h_lat {
        let mut row_acc = 0usize;
        for x in 0..w_lat {
            row_acc += usize::from(dilated[y * w_lat + x]);
            integral[(y + 1) * stride + (x + 1)] = integral[y * stride + (x + 1)] + row_acc;
        }
    }
    let rect_has_active = |y0: usize, y1: usize, x0: usize, x1: usize| -> bool {
        let sum = integral[y1 * stride + x1] + integral[y0 * stride + x0]
            - integral[y0 * stride + x1]
            - integral[y1 * stride + x0];
        sum > 0
    };

    let (num_rows, num_cols) = (grid.num_rows(), grid.num_cols());
    let mut active_tiles = Vec::with_capacity(total_tiles);
    let mut active_tile_count = 0usize;
    for r in 0..num_rows {
        let ty0 = grid.y.starts[r] / spatial_ratio;
        let ty1 = (grid.y.starts[r] + grid.y.lengths[r]) / spatial_ratio;
        for c in 0..num_cols {
            let tx0 = grid.x.starts[c] / spatial_ratio;
            let tx1 = (grid.x.starts[c] + grid.x.lengths[c]) / spatial_ratio;
            let is_active = rect_has_active(ty0, ty1, tx0, tx1);
            active_tiles.push(is_active);
            active_tile_count += usize::from(is_active);
        }
    }

    let stats = make_stats(
        active_tile_count,
        hysteresis_cells,
        dilated_active_cells,
        global_mean_shift,
        max_channel_mean_shift,
        inactive_mean_energy,
        p25_energy,
        p50_energy,
        p90_energy,
        max_cell_energy,
    );
    if (active_tile_count as f64 / total_tiles as f64) > cfg.max_active_tile_fraction {
        return Ok(RoiTileSelection::AllTiles {
            reason: RoiBypassReason::ActiveTileFractionExceeded,
            stats,
        });
    }
    Ok(RoiTileSelection::Subset {
        active_tiles,
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_ranges_and_endpoint_ramp_preserve_exact_formulas() {
        // 1. Overlapping 1-D ranges clamp final span flush to total
        let ranges = compute_tile_ranges(100, 64, 32);
        assert_eq!(ranges, vec![(0, 64), (32, 96), (36, 100)]);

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
    fn blend_f32_and_a_row_of_tiles_match_stitch_tiles_f32_bit_exact() {
        // Direct blend_f32 exact formula check
        let a = vec![10.0_f32, 20.0, 30.0, 40.0];
        let b = vec![1.0_f32, 2.0, 3.0, 4.0];
        let (blended, bsh) = blend_f32(&a, &[1, 4], &b, &[1, 4], 2, -1).unwrap();
        assert_eq!(bsh, vec![1, 4]);
        // i=0: wa=1.0, wb=0.0 -> 30.0*1.0 + 1.0*0.0 = 30.0
        // i=1: wa=0.5, wb=0.5 -> 40.0*0.5 + 2.0*0.5 = 21.0
        assert_eq!(blended, vec![30.0, 21.0, 3.0, 4.0]);
        assert_eq!(blend_f32(&a, &[1, 4], &b, &[1, 4], 0, -1).unwrap().0, b);

        // The middle row and column show less than what lies under the one before.
        let (height_overlaps, width_overlaps) = ([4usize, 3], [5usize, 4]);
        let (rows, columns, tile) = (3, 3, (6usize, 8usize));
        for frames in [1usize, 2] {
            for numbers in [TileNumbers::Bf16, TileNumbers::F16, TileNumbers::F32] {
                let planes = 3 * frames;
                let shape = [rows * columns, planes, tile.0, tile.1];
                let (mut raw, mut values) = (Vec::new(), Vec::new());
                for i in 0..shape.iter().product::<usize>() {
                    let v = (i as f32 * 0.137).sin() * 1.75 - 0.25;
                    let v = match numbers {
                        TileNumbers::Bf16 => f32::from_bits(v.to_bits() & 0xFFFF_0000),
                        TileNumbers::F16 => f16_bits_to_f32(f32_to_f16_bits(v)),
                        TileNumbers::F32 => v,
                    };
                    match numbers {
                        TileNumbers::Bf16 => raw.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes()),
                        TileNumbers::F16 => raw.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes()),
                        TileNumbers::F32 => raw.extend_from_slice(&v.to_le_bytes()),
                    }
                    values.push(v);
                }
                let tile_of = |r: usize, c: usize| slice_axis_f32(&values, &shape, 0, r * columns + c, 1).unwrap();
                let grid: Vec<Vec<_>> = (0..rows).map(|r| (0..columns).map(|c| tile_of(r, c)).collect()).collect();
                let (whole, whole_shape) = stitch_tiles_f32(&grid, &height_overlaps, &width_overlaps).unwrap();
                let row_of = |r: usize| &raw[r * raw.len() / rows..(r + 1) * raw.len() / rows];
                let mut top = 0;
                for r in 0..rows {
                    let above = r.checked_sub(1).map(|up| (row_of(up), height_overlaps[up]));
                    let below = height_overlaps.get(r).copied().unwrap_or(0);
                    let row = TileRow { tiles: row_of(r), numbers, planes, tile, above, below, width_overlaps: &width_overlaps };
                    let (made, tall) = (row.stitch().unwrap(), tile.0 - below);
                    let (expected, _) = slice_axis_f32(&whole, &whole_shape, 2, top, tall).unwrap();
                    assert!(made.iter().map(|v| v.to_bits()).eq(expected.iter().map(|v| v.to_bits())), "{numbers:?}, {frames} frames, row {r}");
                    top += tall;
                }
                assert_eq!(top, whole_shape[2]);
                let short = TileRow { tiles: &raw[..1], numbers, planes, tile, above: None, below: 2, width_overlaps: &width_overlaps };
                assert!(short.stitch().is_err());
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
    fn media_cpu_thread_budget_bounds_multi_worker_oversubscription() {
        for &avail in &[4usize, 8, 16, 32, 64, 192] {
            for &workers in &[1usize, 2, 4, 7, 8] {
                let budget = media_cpu_thread_budget_for(avail, workers, None);
                assert!((1..=MAX_MEDIA_RAYON_THREADS).contains(&budget));
                if avail >= workers {
                    assert!(
                        budget * workers <= avail,
                        "avail={avail}, workers={workers}, budget={budget} oversubscribes CPUs"
                    );
                }
            }
        }
        // Concrete 8x H100 (192 threads) and smaller workstation checks:
        assert_eq!(media_cpu_thread_budget_for(192, 1, None), 16);
        assert_eq!(media_cpu_thread_budget_for(192, 7, None), 16);
        assert_eq!(media_cpu_thread_budget_for(192, 8, None), 16);
        assert_eq!(media_cpu_thread_budget_for(64, 8, None), 8);
        assert_eq!(media_cpu_thread_budget_for(16, 8, None), 2);
        assert_eq!(media_cpu_thread_budget_for(4, 8, None), 1);
        // Respect explicit RAYON_NUM_THREADS cap and ignore zero/degenerate inputs:
        assert_eq!(media_cpu_thread_budget_for(192, 1, Some(4)), 4);
        assert_eq!(media_cpu_thread_budget_for(192, 8, Some(6)), 6);
        assert_eq!(media_cpu_thread_budget_for(16, 8, Some(10)), 2);
        assert_eq!(media_cpu_thread_budget_for(0, 0, Some(0)), 1);
    }

    #[test]
    fn with_bounded_media_pool_installs_exact_worker_count() {
        for &workers in &[1usize, 4, 8] {
            let expected = media_cpu_thread_budget(workers);
            let observed = with_bounded_media_pool(workers, rayon::current_num_threads);
            assert_eq!(observed, expected);
        }
        // Single-thread pool still traps nested par_iter without escaping to global pool:
        let pool1 = cached_bounded_media_pool(1).expect("build 1-thread pool");
        let observed = pool1.install(|| {
            (0..8usize)
                .into_par_iter()
                .map(|_| rayon::current_num_threads())
                .max()
                .unwrap()
        });
        assert_eq!(observed, 1);
    }

    #[test]
    fn mirror_extend_tile_feather_and_crossfade_rgb8_invariants() {
        assert_eq!(mirror_extend_slice(&[0, 1, 2], 2, false), vec![0, 1, 2, 1, 0]);
        assert_eq!(mirror_extend_slice(&[0, 1, 2], 2, true), vec![2, 1, 0, 1, 2]);
        assert_eq!(mirror_extend_slice(&[7], 3, false), vec![7, 7, 7, 7]);
        assert_eq!(mirror_extend_slice(&[1, 2], 4, true), vec![2, 2, 2, 2, 1, 2]);
        assert_eq!(mirror_extend_slice::<u8>(&[], 3, false), Vec::<u8>::new());

        let w = tile_feather_1d(8, true, true, 2);
        assert_eq!(w, vec![0.25, 0.75, 1.0, 1.0, 1.0, 1.0, 0.75, 0.25]);
        assert_eq!(tile_feather_1d(4, false, false, 2), vec![1.0; 4]);
        assert_eq!(compute_tile_ranges(10, 0, 2), vec![(0, 10)]);

        let a = vec![crate::image::RgbImage::new(2, 2, vec![0; 12]).unwrap(); 3];
        let b = vec![crate::image::RgbImage::new(2, 2, vec![200; 12]).unwrap(); 3];
        let hann = crossfade_rgb8_overlap(&a, &b, TemporalFadeMode::HannThird).unwrap();
        assert_eq!(hann[0].data[0], 0);
        assert_eq!(hann[1].data[0], 100);
        assert_eq!(hann[2].data[0], 200);

        let lin = crossfade_rgb8_overlap(&a, &b, TemporalFadeMode::Linear).unwrap();
        assert_eq!(lin[0].data[0], 0);
        assert_eq!(lin[1].data[0], 100);
        assert_eq!(lin[2].data[0], 200);

        let mismatched = vec![crate::image::RgbImage::new(3, 2, vec![0; 18]).unwrap()];
        assert!(crossfade_rgb8_overlap(&a, &mismatched, TemporalFadeMode::HannThird).is_err());
    }

    #[test]
    fn roi_tile_selector_covers_halo_snapback_ring_2d_3d_and_global_bypasses() {
        // 1024x1024 canvas @ spatial_ratio=16 -> 64x64 latents, 256x256 tiles (64 px overlap -> 5x5 = 25 tiles).
        let (c, h_lat, w_lat, ratio) = (4usize, 64usize, 64usize, 16usize);
        let (pix_h, pix_w) = (h_lat * ratio, w_lat * ratio);
        let grid = TileGridPlan::build(pix_h, pix_w, 256, 64, ratio).unwrap();
        assert_eq!((grid.num_rows(), grid.num_cols(), grid.num_tiles()), (5, 5, 25));

        // Deterministic unit-variance textured source latent [1, 4, 64, 64].
        let mut z_src = vec![0.0_f32; c * h_lat * w_lat];
        for (i, slot) in z_src.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.37).sin() * 1.414;
        }
        let cfg = LatentRoiConfig::default();

        // 1. Exact identity -> Subset with 0 active tiles (skip entire VAE decode).
        let id_sel = select_active_tiles_from_latent_diff(
            &z_src,
            &z_src,
            &[1, c, h_lat, w_lat],
            &grid,
            ratio,
            &cfg,
        )
        .unwrap();
        assert_eq!(id_sel.active_tiles(), Some(vec![false; 25].as_slice()));
        assert_eq!(id_sel.stats().active_tiles, 0);

        // 2. Corner localized edit (4x4 latent patch = 64x64 px at top-left [0..4, 0..4]):
        //    Works identically on 3D [C,H,W], 4D [1,C,H,W], and 5D [1,C,1,H,W]!
        let mut z_corner = z_src.clone();
        for ch in 0..c {
            for y in 0..4 {
                for x in 0..4 {
                    z_corner[(ch * h_lat + y) * w_lat + x] += 1.5;
                }
            }
        }
        let sel_4d = select_active_tiles_from_latent_diff(
            &z_corner,
            &z_src,
            &[1, c, h_lat, w_lat],
            &grid,
            ratio,
            &cfg,
        )
        .unwrap();
        let sel_3d = select_active_tiles_from_latent_diff(
            &z_corner,
            &z_src,
            &[c, h_lat, w_lat],
            &grid,
            ratio,
            &cfg,
        )
        .unwrap();
        let sel_5d = select_active_tiles_from_latent_diff(
            &z_corner,
            &z_src,
            &[1, c, 1, h_lat, w_lat],
            &grid,
            ratio,
            &cfg,
        )
        .unwrap();
        assert_eq!(sel_4d, sel_3d);
        assert_eq!(sel_4d, sel_5d);
        let mask = sel_4d.active_tiles().expect("corner edit should select sparse subset");
        // Expected pad >= 64 px + snapback_boundary_ring_px(1024, 1024) (43 px) = 107 px -> 7 latent cells.
        // Edited patch [0..4) dilated by 7 -> [0..11) latent cells -> [0..176) px.
        // Tile starts: [0, 192, 384, 576, 768]. Only tile (0, 0) [0..256) intersects [0..176)!
        assert!(sel_4d.stats().total_pad_px >= 64 + snapback_boundary_ring_px(pix_h, pix_w));
        assert_eq!(sel_4d.stats().active_tiles, 1);
        assert!(mask[0]);
        assert!(mask[1..].iter().all(|&a| !a));

        // 3. Receptive-field + Snapback boundary-ring coverage theorem:
        //    Place a single edited latent cell at (20, 20) (pixel [320..336) x [320..336)).
        //    Verify EVERY pixel within `64 + snapback_boundary_ring_px` has ALL covering tiles active!
        let mut z_mid = z_src.clone();
        for ch in 0..c {
            z_mid[(ch * h_lat + 20) * w_lat + 20] += 2.0;
        }
        let sel_mid = select_active_tiles_from_latent_diff(
            &z_mid,
            &z_src,
            &[1, c, h_lat, w_lat],
            &grid,
            ratio,
            &cfg,
        )
        .unwrap();
        let mid_mask = sel_mid.active_tiles().expect("single mid edit should select subset");
        assert!(sel_mid.stats().active_tiles < 15);
        let required_margin = 64 + snapback_boundary_ring_px(pix_h, pix_w);
        let check_y0 = (20 * ratio).saturating_sub(required_margin);
        let check_y1 = (21 * ratio + required_margin).min(pix_h);
        let check_x0 = (20 * ratio).saturating_sub(required_margin);
        let check_x1 = (21 * ratio + required_margin).min(pix_w);
        for py in (check_y0..check_y1).step_by(8) {
            for px in (check_x0..check_x1).step_by(8) {
                for r in 0..grid.num_rows() {
                    let (ys, ye) = (grid.y.starts[r], grid.y.starts[r] + grid.y.lengths[r]);
                    if py < ys || py >= ye {
                        continue;
                    }
                    for col in 0..grid.num_cols() {
                        let (xs, xe) = (grid.x.starts[col], grid.x.starts[col] + grid.x.lengths[col]);
                        if px >= xs && px < xe {
                            assert!(
                                mid_mask[r * grid.num_cols() + col],
                                "tile ({r},{col}) covering ring pixel ({py},{px}) must be active"
                            );
                        }
                    }
                }
            }
        }

        // 4. Disjoint opposite-corner edits skip the center (unlike single-bbox dilation!).
        let mut z_two = z_corner.clone();
        for ch in 0..c {
            for y in (h_lat - 4)..h_lat {
                for x in (w_lat - 4)..w_lat {
                    z_two[(ch * h_lat + y) * w_lat + x] += 1.5;
                }
            }
        }
        let sel_two = select_active_tiles_from_latent_diff(
            &z_two,
            &z_src,
            &[1, c, h_lat, w_lat],
            &grid,
            ratio,
            &cfg,
        )
        .unwrap();
        let two_mask = sel_two.active_tiles().expect("two corner edits should skip center");
        assert!(two_mask[0] && two_mask[24]);
        assert!(!two_mask[12], "center tile (2,2) must remain inactive");
        assert!(sel_two.stats().active_tiles <= 4);

        // 5. Global-Edit Auto-Bypass: global relight / channel mean shift.
        let z_relight: Vec<f32> = z_src.iter().map(|&v| v + 0.95).collect();
        let relight_sel = select_active_tiles_from_latent_diff(
            &z_relight,
            &z_src,
            &[1, c, h_lat, w_lat],
            &grid,
            ratio,
            &cfg,
        )
        .unwrap();
        assert_eq!(relight_sel.bypass_reason(), Some(RoiBypassReason::GlobalMeanShift));

        // 6. Global-Edit Auto-Bypass: zero-mean contrast/checkerboard edit across >50% of cells.
        let mut z_contrast = z_src.clone();
        for ch in 0..c {
            for y in 0..h_lat {
                for x in 0..w_lat {
                    let sign = if (y + x) % 2 == 0 { 0.8 } else { -0.8 };
                    z_contrast[(ch * h_lat + y) * w_lat + x] += sign;
                }
            }
        }
        let contrast_sel = select_active_tiles_from_latent_diff(
            &z_contrast,
            &z_src,
            &[1, c, h_lat, w_lat],
            &grid,
            ratio,
            &cfg,
        )
        .unwrap();
        assert_eq!(contrast_sel.bypass_reason(), Some(RoiBypassReason::ActiveCellFractionExceeded));

        // 7. Global-Edit Auto-Bypass: large zero-mean edit pushing dilated active tiles > 60%
        //    without tripping `GlobalMeanShift` first.
        let mut z_large = z_src.clone();
        for ch in 0..c {
            for y in 12..52 {
                for x in 12..52 {
                    let sign = if (x + y) % 2 == 0 { 1.0 } else { -1.0 };
                    z_large[(ch * h_lat + y) * w_lat + x] += 1.5 * sign;
                }
            }
        }
        let large_sel = select_active_tiles_from_latent_diff(
            &z_large,
            &z_src,
            &[1, c, h_lat, w_lat],
            &grid,
            ratio,
            &cfg,
        )
        .unwrap();
        assert_eq!(large_sel.bypass_reason(), Some(RoiBypassReason::ActiveTileFractionExceeded));

        // 8. Fail-safe bypasses: subtle sub-threshold edit & NaN latent.
        let mut z_subtle = z_src.clone();
        for ch in 0..c {
            z_subtle[(ch * h_lat + 10) * w_lat + 10] += 0.10;
        }
        let subtle_sel = select_active_tiles_from_latent_diff(
            &z_subtle,
            &z_src,
            &[1, c, h_lat, w_lat],
            &grid,
            ratio,
            &cfg,
        )
        .unwrap();
        assert_eq!(subtle_sel.bypass_reason(), Some(RoiBypassReason::SubtleBelowThreshold));

        let mut z_nan = z_src.clone();
        z_nan[7] = f32::NAN;
        let nan_sel = select_active_tiles_from_latent_diff(
            &z_nan,
            &z_src,
            &[1, c, h_lat, w_lat],
            &grid,
            ratio,
            &cfg,
        )
        .unwrap();
        assert_eq!(nan_sel.bypass_reason(), Some(RoiBypassReason::NonFiniteLatent));

        // 9. Scale-invariance across denormalized latents (3x scale) & flat solid canvases (std=0).
        let z_src_3x: Vec<f32> = z_src.iter().map(|&v| v * 3.0).collect();
        let z_corner_3x: Vec<f32> = z_corner.iter().map(|&v| v * 3.0).collect();
        let sel_3x = select_active_tiles_from_latent_diff(
            &z_corner_3x,
            &z_src_3x,
            &[1, c, h_lat, w_lat],
            &grid,
            ratio,
            &cfg,
        )
        .unwrap();
        assert_eq!(sel_3x.active_tiles(), sel_4d.active_tiles());

        let z_flat = vec![0.0_f32; c * h_lat * w_lat];
        let mut z_flat_edit = z_flat.clone();
        for ch in 0..c {
            z_flat_edit[ch * h_lat * w_lat] = 1.0;
        }
        let flat_sel = select_active_tiles_from_latent_diff(
            &z_flat_edit,
            &z_flat,
            &[1, c, h_lat, w_lat],
            &grid,
            ratio,
            &cfg,
        )
        .unwrap();
        assert_eq!(flat_sel.stats().active_tiles, 1);

        // 10. axis_tile_plan_from_spans round-trip + degenerate/nested span rejection.
        let spans = tile_spans_1d(100, 64, 32);
        let axis = axis_tile_plan_from_spans(&spans).unwrap();
        assert_eq!(axis.starts, vec![0, 32, 36]);
        assert_eq!(axis.lengths, vec![64, 64, 64]);
        assert_eq!(axis.overlaps, vec![32, 60]);
        assert!(axis_tile_plan_from_spans(&[]).is_err());
        assert!(axis_tile_plan_from_spans(&[(0, 64), (0, 64)]).is_err()); // duplicate start
        assert!(axis_tile_plan_from_spans(&[(0, 64), (16, 32)]).is_err()); // nested span
        assert!(axis_tile_plan_from_spans(&[(0, 32), (40, 32)]).is_err()); // gap
        // Mismatched overlaps count rejected by validate_axis_for_latent_grid.
        let bad_grid = TileGridPlan {
            y: AxisTilePlan { starts: vec![0, 512], lengths: vec![512, 512], overlaps: vec![] },
            x: grid.x.clone(),
        };
        assert!(select_active_tiles_from_latent_diff(
            &z_corner,
            &z_src,
            &[1, c, h_lat, w_lat],
            &bad_grid,
            ratio,
            &cfg,
        ).is_err());

        // 11. Per-channel max mean shift catches 2-channel tint/exposure shift on 24-ch latent
        //     even when RMS global_mean_shift is diluted by 1/sqrt(24) below max_global_mean_shift!
        let c24 = 24usize;
        let mut z24_src = vec![0.0_f32; c24 * h_lat * w_lat];
        for (i, slot) in z24_src.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.29).sin() * 1.414;
        }
        let mut z24_tint = z24_src.clone();
        for ch in 0..2 {
            for cell in 0..(h_lat * w_lat) {
                z24_tint[ch * h_lat * w_lat + cell] += 2.0;
            }
        }
        let tint_sel = select_active_tiles_from_latent_diff(
            &z24_tint,
            &z24_src,
            &[1, c24, h_lat, w_lat],
            &grid,
            ratio,
            &cfg,
        )
        .unwrap();
        assert_eq!(tint_sel.bypass_reason(), Some(RoiBypassReason::GlobalMeanShift));
        assert!(tint_sel.stats().global_mean_shift < cfg.max_global_mean_shift);
        assert!(tint_sel.stats().max_channel_mean_shift > cfg.max_channel_mean_shift);

        // 12a. Background / inactive-cell subtle-relight bypass (widespread > 50% subtle drift
        //      between max_inactive_mean_energy=0.65 and cell_energy_threshold=0.70).
        let mut z_subtle_bg = z_corner.clone();
        for ch in 0..c {
            for y in 0..h_lat {
                for x in 0..w_lat {
                    if y < 4 && x < 4 {
                        continue;
                    }
                    let sign = if (y + x) % 2 == 0 { 0.67 } else { -0.67 };
                    z_subtle_bg[(ch * h_lat + y) * w_lat + x] += sign;
                }
            }
        }
        let bg_sel = select_active_tiles_from_latent_diff(
            &z_subtle_bg,
            &z_src,
            &[1, c, h_lat, w_lat],
            &grid,
            ratio,
            &cfg,
        )
        .unwrap();
        assert_eq!(bg_sel.bypass_reason(), Some(RoiBypassReason::BackgroundEnergyExceeded));

        // 12b. Disconnected partial-background subtle drift (37.5% of canvas <= 50%, so only
        //      Pass 3c's `!dilated` inactive-cell energy guard catches it!).
        let mut z_partial_bg = z_corner.clone();
        for ch in 0..c {
            for y in 0..h_lat {
                for x in 40..w_lat {
                    let sign = if (y + x) % 2 == 0 { 0.32 } else { -0.32 };
                    z_partial_bg[(ch * h_lat + y) * w_lat + x] += sign;
                }
            }
        }
        let partial_bg_sel = select_active_tiles_from_latent_diff(
            &z_partial_bg,
            &z_src,
            &[1, c, h_lat, w_lat],
            &grid,
            ratio,
            &cfg,
        )
        .unwrap();
        assert_eq!(partial_bg_sel.bypass_reason(), Some(RoiBypassReason::BackgroundEnergyExceeded));

        // 13. Soft cast-shadow hysteresis expansion: a connected tail of `e = 0.32` cells extending
        //     from the top-left core `[0..4, 0..4]` horizontally to `x = 20` (pixel 320, inside
        //     tile (0, 1) `[192..448)`) pulls tile (0, 1) into the active mask!
        let mut z_shadow = z_corner.clone();
        for ch in 0..c {
            for y in 0..2 {
                for x in 4..21 {
                    z_shadow[(ch * h_lat + y) * w_lat + x] += 0.32;
                }
            }
        }
        let shadow_sel = select_active_tiles_from_latent_diff(
            &z_shadow,
            &z_src,
            &[1, c, h_lat, w_lat],
            &grid,
            ratio,
            &cfg,
        )
        .unwrap();
        let shadow_mask = shadow_sel.active_tiles().expect("corner + soft shadow stays sparse");
        assert!(shadow_mask[0] && shadow_mask[1], "tile (0,1) covering cast shadow tail must be active");
        assert!(shadow_sel.stats().active_tiles > sel_4d.stats().active_tiles);

        // 14. Real-GPU calibrated H3 4 MP scenario: 24-ch latent with intrinsic 6-step distilled
        //     DiT per-channel DC bias (~0.45 RMS, ~1.09 max channel) + background regeneration
        //     noise (~0.25 median) + localized bow-tie edit MUST activate sparse ROI and skip >70%
        //     of the 121 tiles, while a pure uniform subtle global tint (+0.30, zero spatial edit)
        //     must conservatively bypass via `SubtleBelowThreshold`.
        let (h4, w4) = (128usize, 128usize);
        let grid_4mp = TileGridPlan::build(h4 * ratio, w4 * ratio, 256, 64, ratio).unwrap();
        assert_eq!(grid_4mp.num_tiles(), 121);
        let mut z_h3_src = vec![0.0_f32; c24 * h4 * w4];
        for (i, slot) in z_h3_src.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.23).sin() * 1.414;
        }
        let mut z_h3_bowtie = z_h3_src.clone();
        for ch in 0..c24 {
            // Channel 0 gets +1.08 DC offset, remaining channels get ±0.40 -> ~0.45 RMS, ~1.08 max.
            let dc = if ch == 0 {
                1.08
            } else if ch % 2 == 0 {
                0.40
            } else {
                -0.40
            };
            for y in 0..h4 {
                for x in 0..w4 {
                    let idx = (ch * h4 + y) * w4 + x;
                    // Realistic RTX 5090 H3-Image background noise floor (`p50 ≈ 0.50`).
                    let noise = if (y + x + ch) % 2 == 0 { 0.50 } else { -0.50 };
                    z_h3_bowtie[idx] += dc + noise;
                    if (56..68).contains(&y) && (56..68).contains(&x) {
                        z_h3_bowtie[idx] += if (y + x + ch) % 3 == 0 { 2.5 } else { -2.2 };
                    }
                }
            }
        }
        let bowtie_sel = select_active_tiles_from_latent_diff(
            &z_h3_bowtie,
            &z_h3_src,
            &[1, c24, h4, w4],
            &grid_4mp,
            ratio,
            &cfg,
        )
        .unwrap();
        assert!(
            bowtie_sel.active_tiles().is_some(),
            "H3 localized bow-tie edit with ~0.45 DC bias and ~0.24 bg noise must activate sparse ROI, got {bowtie_sel:?}"
        );
        assert!(
            bowtie_sel.stats().active_tiles <= 36,
            "expected >70% tile savings on 121-tile 4 MP bow-tie edit, got {}/121",
            bowtie_sel.stats().active_tiles
        );
        assert!(bowtie_sel.stats().p50_energy > 0.15 && bowtie_sel.stats().max_cell_energy > 1.5);

        let z_uniform_tint: Vec<f32> = z_src.iter().map(|&v| v + 0.30).collect();
        let uniform_tint_sel = select_active_tiles_from_latent_diff(
            &z_uniform_tint,
            &z_src,
            &[1, c, h_lat, w_lat],
            &grid,
            ratio,
            &cfg,
        )
        .unwrap();
        assert_eq!(
            uniform_tint_sel.bypass_reason(),
            Some(RoiBypassReason::SubtleBelowThreshold)
        );
    }
}
