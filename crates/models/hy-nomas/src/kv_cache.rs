//! Persistent multi-turn KV cache (`HyNomasKvCache`) across all 54 `MMDoubleStreamBlock`s:
//! - Optional **INT8 per-`(batch, token, head)`** symmetric KV quantization (`KvStorageDtype::Int8`)
//!   for single-4090 24 GB VRAM (`scale = max(|x|) / 127.0`, round-half-away-from-zero).
//! - **`temporal_context(past_frames = 18, gamma = 2.0)`** sliding-window eviction with exact
//!   mirrored power spacing (`uniform_history_cache.py`).
//! - **CPU archive ring** per committed segment enabling instant turn rollback (`rollback_last_turn`
//!   / `rollback_to_turns`).
//! - **Cross-segment action-tail hiding** (`cross_segment_text_head_only`): masks out past
//!   segment action-tail tokens at KV-assembly time so CUDA attention requires **zero `row_bias`**.
//! - **Post-segment noised KV write** helper (`cache_noise_sigma = 0.206897`, `t = 206.897`).

use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn;
use strassen::tensor::{DType, Tensor};
use strassen::{Error, Result};

use crate::config::{
    HY_NOMAS_CACHE_NOISE_SIGMA, HY_NOMAS_PAST_FRAMES, HY_NOMAS_TEMPORAL_CONTEXT_GAMMA,
};

/// Globally unique monotonic counter stamped on [`HyNomasKvCache`] whenever active GPU KV buffers
/// are allocated, rebuilt, reset, or released so `StepGraph` geometry hashes never alias freed VAs
/// across sessions, evictions, or turn rollbacks.
static NEXT_KV_BUFFER_GEN: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_kv_buffer_gen() -> u64 {
    NEXT_KV_BUFFER_GEN.fetch_add(1, Ordering::Relaxed)
}

/// Active KV cache storage precision.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvStorageDtype {
    /// Store active KV history in full model float dtype (`BF16`/`F32`).
    #[default]
    Float,
    /// Per-`(batch, token, head)` symmetric INT8 quantization (`I8` values + `F32` scales),
    /// halving KV VRAM to ~1.9 GB at 720p (`past_frames = 18`, 54 layers) for single-4090 mode.
    Int8,
}

/// Configuration for [`HyNomasKvCache`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvCacheConfig {
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    /// Maximum retained latent frames in active history (`18` canonical).
    pub past_frames: usize,
    /// Power spacing exponent for `temporal_context` eviction (`2.0` canonical).
    pub temporal_context_gamma: f64,
    /// Active storage precision (`Float` or `Int8` for 24 GB single-4090).
    pub storage: KvStorageDtype,
    /// Hide past-segment action-tail text tokens on subsequent turns (`true` canonical).
    pub cross_segment_text_head_only: bool,
    /// Post-segment KV write noise level (`0.206897` canonical -> `t_cache = 206.897`).
    pub cache_noise_sigma: f32,
}

impl KvCacheConfig {
    pub fn canonical(num_layers: usize, num_heads: usize, head_dim: usize) -> Self {
        Self {
            num_layers,
            num_heads,
            head_dim,
            past_frames: HY_NOMAS_PAST_FRAMES,
            temporal_context_gamma: HY_NOMAS_TEMPORAL_CONTEXT_GAMMA,
            storage: KvStorageDtype::Float,
            cross_segment_text_head_only: true,
            cache_noise_sigma: HY_NOMAS_CACHE_NOISE_SIGMA,
        }
    }
}

/// Compute exact `temporal_context` retained latent frame indices in chronological order
/// (`uniform_history_cache.py`, `past_frames = K`, `gamma = 2.0`).
///
/// Formula:
/// - If `total_frames <= past_frames`: returns `0..total_frames`.
/// - Otherwise `N = past_frames` (when `N == 1`, returns `[total_frames - 1]`):
///   `u_i = i / (N - 1)`,
///   `d_i = i + rint((total_frames - N) * u_i^gamma)`,
///   `frame_ids = [total_frames - 1 - d_{N-1}, ..., total_frames - 1 - d_0]`.
///
/// Guarantees strictly increasing indices in `0..total_frames`, always anchoring frame `0`
/// and the newest frame `total_frames - 1` while concentrating density on recent frames.
pub fn temporal_context_frame_indices(
    total_frames: usize,
    past_frames: usize,
    gamma: f64,
) -> Vec<usize> {
    if total_frames == 0 || past_frames == 0 {
        return Vec::new();
    }
    if total_frames <= past_frames {
        return (0..total_frames).collect();
    }
    if past_frames == 1 {
        return vec![total_frames - 1];
    }
    let n = past_frames;
    let span = (total_frames - n) as f64;
    let denom = (n - 1) as f64;
    let mut distances = Vec::with_capacity(n);
    for i in 0..n {
        let u = (i as f64) / denom;
        // NumPy/PyTorch `rint`: round-half-to-even; f64::round_ties_even() matches IEEE-754 rint.
        let offset = (span * u.powf(gamma)).round_ties_even() as usize;
        distances.push((i + offset).min(total_frames - 1));
    }
    // Reverse to chronological order `[T - 1 - d_{N-1}, ..., T - 1 - d_0]`.
    let mut out: Vec<usize> = distances
        .into_iter()
        .rev()
        .map(|d| total_frames - 1 - d)
        .collect();
    // Deduplicate in the unlikely case of extreme gamma rounding collisions while keeping order.
    out.dedup();
    out
}

/// Symmetric per-`(batch, token, head)` INT8 quantization matching `int8_kv_cache.py`:
/// `scale = max(|x|) / 127.0`, `q = clamp(round_half_away_from_zero(x / scale), -127, 127)`.
#[derive(Debug, Clone)]
pub struct Int8QuantizedKv {
    pub batch: usize,
    pub seq_len: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// Quantized values `[batch * seq_len * heads * head_dim]`.
    pub q: Vec<i8>,
    /// Per-`(batch, token, head)` scale `[batch * seq_len * heads]`.
    pub scales: Vec<f32>,
}

impl Int8QuantizedKv {
    /// Quantize FP32 `[B, S, H, D]` data into symmetric per-`(batch, token, head)` INT8.
    pub fn quantize(
        data: &[f32],
        batch: usize,
        seq_len: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let expected = batch * seq_len * heads * head_dim;
        if data.len() != expected {
            return Err(Error::Config(format!(
                "Int8QuantizedKv::quantize len {} != expected {expected}",
                data.len()
            )));
        }
        let n_rows = batch * seq_len * heads;
        let mut q = vec![0i8; expected];
        let mut scales = vec![0.0f32; n_rows];

        for (r, scale_slot) in scales.iter_mut().enumerate().take(n_rows) {
            let base = r * head_dim;
            let row = &data[base..base + head_dim];
            let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            *scale_slot = scale;
            let inv = 1.0 / scale;
            for d in 0..head_dim {
                // Rust's `f32::round` is round-half-away-from-zero, matching `int8_kv_cache.py`.
                let v = (row[d] * inv).round().clamp(-127.0, 127.0) as i8;
                q[base + d] = v;
            }
        }
        Ok(Self {
            batch,
            seq_len,
            heads,
            head_dim,
            q,
            scales,
        })
    }

    /// Dequantize into FP32 `[B, S, H, D]`.
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.q.len()];
        let n_rows = self.batch * self.seq_len * self.heads;
        for r in 0..n_rows {
            let s = self.scales[r];
            let base = r * self.head_dim;
            for d in 0..self.head_dim {
                out[base + d] = f32::from(self.q[base + d]) * s;
            }
        }
        out
    }

    /// Slice token range `start..end` along axis `1` (`seq_len`).
    pub fn slice_tokens(&self, start: usize, end: usize) -> Vec<f32> {
        let count = end.saturating_sub(start);
        let mut out = vec![0.0f32; self.batch * count * self.heads * self.head_dim];
        for b in 0..self.batch {
            for t in 0..count {
                let src_t = start + t;
                for h in 0..self.heads {
                    let src_row = (b * self.seq_len + src_t) * self.heads + h;
                    let dst_row = (b * count + t) * self.heads + h;
                    let s = self.scales[src_row];
                    let sb = src_row * self.head_dim;
                    let db = dst_row * self.head_dim;
                    for d in 0..self.head_dim {
                        out[db + d] = f32::from(self.q[sb + d]) * s;
                    }
                }
            }
        }
        out
    }

    pub fn byte_size(&self) -> usize {
        self.q.len() + self.scales.len() * std::mem::size_of::<f32>()
    }
}

/// CPU-archived per-layer K/V payload for one committed segment (used for both
/// `temporal_context` sliding-window rebuild and instant multi-turn rollback).
#[derive(Debug, Clone)]
pub enum ArchivedLayerKv {
    Float {
        batch: usize,
        seq_len: usize,
        heads: usize,
        head_dim: usize,
        k: Vec<f32>,
        v: Vec<f32>,
    },
    Int8 {
        k: Int8QuantizedKv,
        v: Int8QuantizedKv,
    },
}

impl ArchivedLayerKv {
    fn from_f32(
        storage: KvStorageDtype,
        k: Vec<f32>,
        v: Vec<f32>,
        batch: usize,
        seq_len: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        match storage {
            KvStorageDtype::Float => Ok(Self::Float {
                batch,
                seq_len,
                heads,
                head_dim,
                k,
                v,
            }),
            KvStorageDtype::Int8 => Ok(Self::Int8 {
                k: Int8QuantizedKv::quantize(&k, batch, seq_len, heads, head_dim)?,
                v: Int8QuantizedKv::quantize(&v, batch, seq_len, heads, head_dim)?,
            }),
        }
    }

    fn gather_tokens_f32(&self, token_indices: &[usize]) -> (Vec<f32>, Vec<f32>) {
        match self {
            Self::Float {
                batch,
                seq_len,
                heads,
                head_dim,
                k,
                v,
            } => {
                let count = token_indices.len();
                let mut out_k = Vec::with_capacity(batch * count * heads * head_dim);
                let mut out_v = Vec::with_capacity(batch * count * heads * head_dim);
                let tok_stride = heads * head_dim;
                for b in 0..*batch {
                    for &ti in token_indices {
                        let base = (b * seq_len + ti) * tok_stride;
                        out_k.extend_from_slice(&k[base..base + tok_stride]);
                        out_v.extend_from_slice(&v[base..base + tok_stride]);
                    }
                }
                (out_k, out_v)
            }
            Self::Int8 { k, v } => {
                let count = token_indices.len();
                let tok_stride = k.heads * k.head_dim;
                let mut out_k = vec![0.0f32; k.batch * count * tok_stride];
                let mut out_v = vec![0.0f32; k.batch * count * tok_stride];
                for b in 0..k.batch {
                    for (dst_t, &src_t) in token_indices.iter().enumerate() {
                        for h in 0..k.heads {
                            let src_row = (b * k.seq_len + src_t) * k.heads + h;
                            let dst_row = (b * count + dst_t) * k.heads + h;
                            let sk = k.scales[src_row];
                            let sv = v.scales[src_row];
                            let sb = src_row * k.head_dim;
                            let db = dst_row * k.head_dim;
                            for d in 0..k.head_dim {
                                out_k[db + d] = f32::from(k.q[sb + d]) * sk;
                                out_v[db + d] = f32::from(v.q[sb + d]) * sv;
                            }
                        }
                    }
                }
                (out_k, out_v)
            }
        }
    }

    pub fn byte_size(&self) -> usize {
        match self {
            Self::Float { k, v, .. } => (k.len() + v.len()) * std::mem::size_of::<f32>(),
            Self::Int8 { k, v } => k.byte_size() + v.byte_size(),
        }
    }
}

/// One committed autoregressive segment stored in the CPU archive ring.
#[derive(Debug, Clone)]
pub struct ArchivedSegment {
    /// Turn index (`0, 1, 2, ...`).
    pub turn_index: usize,
    /// Starting global latent frame index for this segment.
    pub frame_start: usize,
    /// Number of latent frames in this segment (`T_lat`).
    pub num_frames: usize,
    /// Spatial tokens per latent frame (`H_lat * W_lat`).
    pub tokens_per_frame: usize,
    /// Total text tokens written for this segment (`L_txt_total`).
    pub text_tokens_total: usize,
    /// Number of leading text-head tokens retained for future segments
    /// (tokens in `text_head_len..text_tokens_total` are action-tail tokens hidden
    /// across segments when `cross_segment_text_head_only == true`).
    pub text_head_len: usize,
    /// Valid text token mask (`len == text_tokens_total`).
    pub text_valid_mask: Vec<bool>,
    /// Per-layer archived K/V (`len == num_layers`), token layout `[img (num_frames * tokens_per_frame) | txt (text_tokens_total)]`.
    pub layers: Vec<ArchivedLayerKv>,
}

/// Active per-layer KV history materialized for fast attention reads on the current turn.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
enum ActiveLayerBuffer {
    Empty,
    Float {
        k: Tensor,
        v: Tensor,
    },
    Int8 {
        k: Int8QuantizedKv,
        v: Int8QuantizedKv,
    },
}

/// Persistent 54-layer multi-turn KV cache for Hy-Nomas interactive generation.
///
/// Tracks `global_frame_counter`, archives every committed segment on CPU for lossless
/// rollback and `temporal_context(past_frames=18, gamma=2.0)` SWA eviction, and maintains
/// compact active per-layer KV history (in either `Float` or `Int8` per-token-head format)
/// with past action-tail tokens already excluded so CUDA attention runs with **zero `row_bias`**.
pub struct HyNomasKvCache {
    config: KvCacheConfig,
    batch: usize,
    global_frame_counter: usize,
    active_token_len: usize,
    active_frame_ids: Vec<usize>,
    active_layers: Vec<ActiveLayerBuffer>,
    /// Globally unique buffer generation bumped on `new`, `reset`, `rebuild_active_from_archive`,
    /// and `release_gpu_active` to guarantee CUDA `StepGraph` invalidation whenever backing VAs change.
    buffer_generation: u64,
    /// `true` after [`Self::release_gpu_active`] dropped resident GPU KV buffers while retaining
    /// the CPU archive; triggers transparent lazy rebuild on [`Self::ensure_active_ready`].
    active_gpu_dirty: bool,
    /// Staging buffers populated during the post-segment noised KV write pass (`update_cache = true`).
    staging_layers: Vec<Option<ArchivedLayerKv>>,
    /// CPU archive of every committed segment (supports SWA rebuild + instant turn rollback).
    archive: Vec<ArchivedSegment>,
}

impl HyNomasKvCache {
    pub fn new(config: KvCacheConfig, batch: usize) -> Result<Self> {
        if config.num_layers == 0 || config.num_heads == 0 || config.head_dim == 0 || batch == 0 {
            return Err(Error::Config(
                "HyNomasKvCache requires positive num_layers, num_heads, head_dim, and batch"
                    .into(),
            ));
        }
        let n = config.num_layers;
        Ok(Self {
            config,
            batch,
            global_frame_counter: 0,
            active_token_len: 0,
            active_frame_ids: Vec::new(),
            active_layers: vec![ActiveLayerBuffer::Empty; n],
            buffer_generation: next_kv_buffer_gen(),
            active_gpu_dirty: false,
            staging_layers: vec![None; n],
            archive: Vec::new(),
        })
    }

    /// Globally unique generation identifying the current resident active KV buffer VAs.
    #[inline]
    pub fn buffer_generation(&self) -> u64 {
        self.buffer_generation
    }

    #[inline]
    pub fn config(&self) -> &KvCacheConfig {
        &self.config
    }

    #[inline]
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Total latent frames committed across all turns so far (used as 3D RoPE `time_offset`).
    #[inline]
    pub fn global_frame_counter(&self) -> usize {
        self.global_frame_counter
    }

    /// Number of committed turns currently in the archive.
    #[inline]
    pub fn committed_turns(&self) -> usize {
        self.archive.len()
    }

    /// Current active KV history token length attended to by the next turn.
    #[inline]
    pub fn active_token_len(&self) -> usize {
        self.active_token_len
    }

    /// Global latent frame indices currently retained in the active sliding-window cache.
    #[inline]
    pub fn active_frame_ids(&self) -> &[usize] {
        &self.active_frame_ids
    }

    /// Read-only view of CPU-archived committed segments.
    #[inline]
    pub fn archived_segments(&self) -> &[ArchivedSegment] {
        &self.archive
    }

    /// Clear all cached history and reset `global_frame_counter = 0`.
    pub fn reset(&mut self) {
        self.global_frame_counter = 0;
        self.active_token_len = 0;
        self.active_frame_ids.clear();
        self.active_layers.fill(ActiveLayerBuffer::Empty);
        self.staging_layers.fill(None);
        self.archive.clear();
        self.active_gpu_dirty = false;
        self.buffer_generation = next_kv_buffer_gen();
    }

    /// Number of retained non-image text-head tokens in active history given `tokens_per_frame`.
    #[inline]
    pub fn retained_text_tokens(&self, tokens_per_frame: usize) -> usize {
        self.active_token_len
            .saturating_sub(self.active_frame_ids.len().saturating_mul(tokens_per_frame))
    }

    /// Switch active KV storage precision (e.g. automatic `Float` -> `Int8` fallback under tight
    /// VRAM), releasing any resident GPU Float buffers while preserving the CPU archive for lazy
    /// rebuild on the next [`Self::ensure_active_ready`] call.
    pub fn set_storage(&mut self, storage: KvStorageDtype) {
        if self.config.storage == storage {
            return;
        }
        self.config.storage = storage;
        self.active_layers.fill(ActiveLayerBuffer::Empty);
        self.active_gpu_dirty = !self.archive.is_empty();
        self.buffer_generation = next_kv_buffer_gen();
    }

    /// Release resident GPU active KV tensors (e.g. on `Map(Level::Ram)` / `release_gpu_ephemera`)
    /// while preserving the CPU archive and `global_frame_counter` so the next turn lazily rebuilds
    /// GPU buffers transparently via [`Self::ensure_active_ready`].
    pub fn release_gpu_active(&mut self) {
        for buf in &mut self.active_layers {
            if matches!(buf, ActiveLayerBuffer::Float { .. }) {
                *buf = ActiveLayerBuffer::Empty;
            }
        }
        self.active_gpu_dirty = !self.archive.is_empty();
        self.buffer_generation = next_kv_buffer_gen();
    }

    /// Lazily restore resident GPU active KV buffers from the CPU archive if [`Self::release_gpu_active`]
    /// previously evicted them.
    pub fn ensure_active_ready(&mut self, ctx: &StepCtx, active_dtype: DType) -> Result<()> {
        if self.active_gpu_dirty {
            self.rebuild_active_from_archive(ctx, active_dtype)?;
        }
        Ok(())
    }

    /// Approximate active KV storage bytes across all layers.
    pub fn active_storage_bytes(&self) -> usize {
        self.active_layers
            .iter()
            .map(|buf| match buf {
                ActiveLayerBuffer::Empty => 0,
                ActiveLayerBuffer::Float { k, v } => {
                    k.numel() * dtype_byte_size(k.dtype()) + v.numel() * dtype_byte_size(v.dtype())
                }
                ActiveLayerBuffer::Int8 { k, v } => k.byte_size() + v.byte_size(),
            })
            .sum()
    }

    /// Materialize the active history `(k_hist, v_hist)` (`[B, L_hist, H, D]` in `target_dtype`)
    /// for `layer_idx` inside the current `StepCtx` scratch scope.
    ///
    /// - For `KvStorageDtype::Float`: returns zero-copy clones of the active persistent tensors
    ///   (cast only if dtype differs).
    /// - For `KvStorageDtype::Int8`: dequantizes ONLY the valid active prefix into a transient
    ///   scratch tensor in `target_dtype`, keeping persistent storage at ~1 byte/element!
    pub fn read_layer_history(
        &self,
        ctx: &StepCtx,
        layer_idx: usize,
        target_dtype: DType,
    ) -> Result<Option<(Tensor, Tensor)>> {
        if layer_idx >= self.active_layers.len() {
            return Err(Error::Config(format!(
                "HyNomasKvCache layer_idx {layer_idx} out of bounds (num_layers={})",
                self.active_layers.len()
            )));
        }
        match &self.active_layers[layer_idx] {
            ActiveLayerBuffer::Empty => Ok(None),
            ActiveLayerBuffer::Float { k, v } => {
                let kf = if k.dtype() == target_dtype {
                    k.clone()
                } else {
                    nn::to_dtype(ctx, k, target_dtype)?
                };
                let vf = if v.dtype() == target_dtype {
                    v.clone()
                } else {
                    nn::to_dtype(ctx, v, target_dtype)?
                };
                Ok(Some((kf, vf)))
            }
            ActiveLayerBuffer::Int8 { k, v } => {
                let k_f32 = k.dequantize();
                let v_f32 = v.dequantize();
                let shape = [k.batch, k.seq_len, k.heads, k.head_dim];
                let kf = upload_f32_as_dtype(ctx, &k_f32, shape, target_dtype)?;
                let vf = upload_f32_as_dtype(ctx, &v_f32, shape, target_dtype)?;
                Ok(Some((kf, vf)))
            }
        }
    }

    /// Record one layer's current-segment `[img_k, txt_k]` / `[img_v, txt_v]` during the
    /// post-segment noised KV write pass (`cache_noise_sigma = 0.206897`).
    ///
    /// After all `num_layers` blocks have called `stage_layer_kv`, call [`Self::commit_staged_segment`]
    /// to append the segment to the CPU archive, run `temporal_context(past_frames, gamma)` SWA
    /// eviction, rebuild the active cache, and advance `global_frame_counter`.
    pub fn stage_layer_kv(
        &mut self,
        ctx: &StepCtx,
        layer_idx: usize,
        k_seg: &Tensor,
        v_seg: &Tensor,
    ) -> Result<()> {
        if layer_idx >= self.staging_layers.len() {
            return Err(Error::Config(format!(
                "HyNomasKvCache::stage_layer_kv layer {layer_idx} out of bounds"
            )));
        }
        let (b, s, h, d) = (k_seg.dim(0)?, k_seg.dim(1)?, k_seg.dim(2)?, k_seg.dim(3)?);
        if b != self.batch || h != self.config.num_heads || d != self.config.head_dim {
            return Err(Error::Config(format!(
                "HyNomasKvCache::stage_layer_kv shape mismatch {:?} vs expected [{}, *, {}, {}]",
                k_seg.shape(),
                self.batch,
                self.config.num_heads,
                self.config.head_dim
            )));
        }
        let k_vals = ctx.to_host_f32(k_seg)?;
        let v_vals = ctx.to_host_f32(v_seg)?;
        let archived = ArchivedLayerKv::from_f32(
            self.config.storage,
            k_vals,
            v_vals,
            b,
            s,
            h,
            d,
        )?;
        self.staging_layers[layer_idx] = Some(archived);
        Ok(())
    }

    /// Commit the staged segment across all layers into the CPU archive, advance
    /// `global_frame_counter += num_frames`, and rebuild the active KV cache using
    /// `temporal_context(past_frames, gamma)` SWA eviction + cross-segment action-tail hiding.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_staged_segment(
        &mut self,
        ctx: &StepCtx,
        num_frames: usize,
        tokens_per_frame: usize,
        text_tokens_total: usize,
        text_head_len: usize,
        text_valid_mask: Option<&[bool]>,
        active_dtype: DType,
    ) -> Result<()> {
        let mut layers = Vec::with_capacity(self.config.num_layers);
        for (idx, slot) in self.staging_layers.iter_mut().enumerate() {
            let layer_kv = slot.take().ok_or_else(|| {
                Error::Config(format!(
                    "HyNomasKvCache::commit_staged_segment missing staged KV for layer {idx}"
                ))
            })?;
            layers.push(layer_kv);
        }

        let mask = match text_valid_mask {
            Some(m) if m.len() == text_tokens_total => m.to_vec(),
            Some(m) => {
                return Err(Error::Config(format!(
                    "HyNomasKvCache text_valid_mask len {} != text_tokens_total {text_tokens_total}",
                    m.len()
                )));
            }
            None => vec![true; text_tokens_total],
        };

        let seg = ArchivedSegment {
            turn_index: self.archive.len(),
            frame_start: self.global_frame_counter,
            num_frames,
            tokens_per_frame,
            text_tokens_total,
            text_head_len: text_head_len.min(text_tokens_total),
            text_valid_mask: mask,
            layers,
        };
        self.global_frame_counter += num_frames;
        self.archive.push(seg);
        self.rebuild_active_from_archive(ctx, active_dtype)
    }

    /// Roll back the last committed turn from the CPU archive and rebuild active KV history.
    pub fn rollback_last_turn(&mut self, ctx: &StepCtx, active_dtype: DType) -> Result<bool> {
        if self.archive.is_empty() {
            return Ok(false);
        }
        let target = self.archive.len() - 1;
        self.rollback_to_turns(ctx, target, active_dtype)?;
        Ok(true)
    }

    /// Roll back to exactly `target_turns` committed turns (restoring `global_frame_counter` and
    /// active SWA KV history cleanly from the CPU archive).
    pub fn rollback_to_turns(
        &mut self,
        ctx: &StepCtx,
        target_turns: usize,
        active_dtype: DType,
    ) -> Result<()> {
        if target_turns > self.archive.len() {
            return Err(Error::Config(format!(
                "HyNomasKvCache::rollback_to_turns({target_turns}) exceeds committed_turns ({})",
                self.archive.len()
            )));
        }
        self.archive.truncate(target_turns);
        self.global_frame_counter = self.archive.iter().map(|s| s.num_frames).sum();
        self.rebuild_active_from_archive(ctx, active_dtype)
    }

    /// Rebuild active per-layer KV buffers from `self.archive` using
    /// `temporal_context(past_frames, gamma)` eviction and cross-segment action-tail hiding.
    fn rebuild_active_from_archive(&mut self, ctx: &StepCtx, active_dtype: DType) -> Result<()> {
        let selected_frames = temporal_context_frame_indices(
            self.global_frame_counter,
            self.config.past_frames,
            self.config.temporal_context_gamma,
        );
        self.active_frame_ids = selected_frames.clone();

        self.active_gpu_dirty = false;
        self.buffer_generation = next_kv_buffer_gen();

        if selected_frames.is_empty() || self.archive.is_empty() {
            self.active_token_len = 0;
            self.active_layers.fill(ActiveLayerBuffer::Empty);
            return Ok(());
        }

        // For each archived segment, determine which local token indices (selected frames +
        // segment text head tokens if >= 1 frame from that segment survived SWA eviction) are kept.
        let mut seg_selections: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut total_tokens = 0usize;
        for (seg_idx, seg) in self.archive.iter().enumerate() {
            let seg_end = seg.frame_start + seg.num_frames;
            let local_frames: Vec<usize> = selected_frames
                .iter()
                .copied()
                .filter(|&gf| gf >= seg.frame_start && gf < seg_end)
                .map(|gf| gf - seg.frame_start)
                .collect();
            if local_frames.is_empty() {
                continue;
            }
            let img_len = seg.num_frames * seg.tokens_per_frame;
            let mut tok_ids = Vec::with_capacity(
                local_frames.len() * seg.tokens_per_frame + seg.text_tokens_total,
            );
            for lf in local_frames {
                let start = lf * seg.tokens_per_frame;
                for offset in 0..seg.tokens_per_frame {
                    tok_ids.push(start + offset);
                }
            }
            // Append segment text tokens: exclude action tail on cross-segment history when
            // `cross_segment_text_head_only == true`, and skip invalid padded text slots.
            let txt_limit = if self.config.cross_segment_text_head_only {
                seg.text_head_len
            } else {
                seg.text_tokens_total
            };
            for t in 0..txt_limit {
                if seg.text_valid_mask[t] {
                    tok_ids.push(img_len + t);
                }
            }
            total_tokens += tok_ids.len();
            seg_selections.push((seg_idx, tok_ids));
        }

        self.active_token_len = total_tokens;
        if total_tokens == 0 {
            self.active_layers.fill(ActiveLayerBuffer::Empty);
            return Ok(());
        }

        let b = self.batch;
        let h = self.config.num_heads;
        let d = self.config.head_dim;
        let tok_stride = h * d;

        for layer_idx in 0..self.config.num_layers {
            let mut k_all = vec![0.0f32; b * total_tokens * tok_stride];
            let mut v_all = vec![0.0f32; b * total_tokens * tok_stride];
            let mut dst_tok_offset = 0usize;

            for (seg_idx, tok_ids) in &seg_selections {
                let count = tok_ids.len();
                let (sk, sv) = self.archive[*seg_idx].layers[layer_idx].gather_tokens_f32(tok_ids);
                for bi in 0..b {
                    let src_b = bi * count * tok_stride;
                    let dst_b = (bi * total_tokens + dst_tok_offset) * tok_stride;
                    k_all[dst_b..dst_b + count * tok_stride]
                        .copy_from_slice(&sk[src_b..src_b + count * tok_stride]);
                    v_all[dst_b..dst_b + count * tok_stride]
                        .copy_from_slice(&sv[src_b..src_b + count * tok_stride]);
                }
                dst_tok_offset += count;
            }

            self.active_layers[layer_idx] = match self.config.storage {
                KvStorageDtype::Float => {
                    let k_t = upload_persistent_f32(ctx, &k_all, [b, total_tokens, h, d], active_dtype)?;
                    let v_t = upload_persistent_f32(ctx, &v_all, [b, total_tokens, h, d], active_dtype)?;
                    ActiveLayerBuffer::Float { k: k_t, v: v_t }
                }
                KvStorageDtype::Int8 => ActiveLayerBuffer::Int8 {
                    k: Int8QuantizedKv::quantize(&k_all, b, total_tokens, h, d)?,
                    v: Int8QuantizedKv::quantize(&v_all, b, total_tokens, h, d)?,
                },
            };
        }

        Ok(())
    }
}

/// Apply post-segment noised KV cache corruption in FP32:
/// `x_cache = (1 - sigma) * x_0 + sigma * eps`, with canonical `sigma = 0.206897` (`t = 206.897`).
pub fn apply_cache_noise_f32(x0: &[f32], eps: &[f32], sigma: f32) -> Result<Vec<f32>> {
    if x0.len() != eps.len() {
        return Err(Error::Config(format!(
            "apply_cache_noise_f32 length mismatch: x0={} vs eps={}",
            x0.len(),
            eps.len()
        )));
    }
    let keep = 1.0 - sigma;
    Ok(x0
        .iter()
        .zip(eps.iter())
        .map(|(&x, &e)| keep * x + sigma * e)
        .collect())
}

fn dtype_byte_size(dt: DType) -> usize {
    match dt {
        DType::F32 | DType::I32 => 4,
        DType::Bf16 | DType::Fp16 => 2,
        _ => 1,
    }
}

fn upload_f32_as_dtype(
    ctx: &StepCtx,
    vals: &[f32],
    shape: [usize; 4],
    dtype: DType,
) -> Result<Tensor> {
    match dtype {
        DType::Bf16 => ctx.from_host_f32_as_bf16(vals, shape),
        DType::F32 => ctx.from_host_f32(vals, shape),
        other => {
            let t = ctx.from_host_f32(vals, shape)?;
            nn::to_dtype(ctx, &t, other)
        }
    }
}

fn upload_persistent_f32(
    ctx: &StepCtx,
    vals: &[f32],
    shape: [usize; 4],
    dtype: DType,
) -> Result<Tensor> {
    let mut persistent = ctx.alloc_persistent(shape, dtype)?;
    ctx.scope(|s| {
        let scratch = upload_f32_as_dtype(s, vals, shape, dtype)?;
        nn::copy_into(s, &scratch, &mut persistent)
    })?;
    Ok(persistent)
}
