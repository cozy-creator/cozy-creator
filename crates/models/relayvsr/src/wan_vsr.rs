//! `WanVSR` (834-tensor one-step distilled Wan2.2-TI2V-5B keyframe denoiser) on `strassen::v1`.
//!
//! Converts a 4× bilinearly upsampled frame `[B, 3, H, W]` in `[-1, 1]` and Gaussian noise
//! `[B, 48, H/16, W/16]` into a 48-channel keyframe latent `[B, 48, H/16, W/16]` in a single
//! step (`t = 1000.0`, `latent = noise - velocity`), attending to the last `ring_keyframes` (`4`)
//! keyframes through an unrotated KV ring cache (`KvRingCache`) and shifted-inward 2D
//! [`window_attention`].

use std::collections::{BTreeMap, HashMap};

use strassen::ctx::StepCtx;
use strassen::graph::{GraphStats, StepGraph, geometry_hash};
use strassen::nn::{
    self, AttnSpec, Attention, Conv2d, Conv2dConfig, Conv3d, Conv3dConfig, LayerNorm, Linear,
    LinearPrologue, RMSNorm, RMSNorm2d, RopeLayout, RopeTable, UlyssesMode,
};
use strassen::tensor::{DType, Layout, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightTensor};
use strassen::{Error, Result};

use crate::attention::{persist_tensor, upload_f32_in_dtype, window_attention};
use crate::config::{WAN_LQ_UNSHUFFLE_FACTOR, WanVsrConfig};

/// Cached static prompt conditioning, per-layer cross-attention `(K, V)`, and per-layer static
/// AdaLN modulation chunks reused across all keyframes in a video stream (`prompt_embeds` and
/// `fixed_timestep = 1000.0` are invariant across keyframes and streams).
#[derive(Debug, Clone)]
struct StaticPromptKvCache {
    batch: usize,
    dtype: DType,
    temb: Tensor,
    projected: Tensor,
    out_shift: Tensor,
    out_scale: Tensor,
    cross_kv: Vec<(Tensor, Tensor)>,
    block_mods: Vec<[Tensor; 6]>,
}

/// Exclusive `StepGraph` slot-namespace base for [`WanKeyframeCache`] (`0x8000..=0xFFFF`),
/// disjoint from `FlashDecodeCache` (`0x0000..0x4000`) and `FlashConditionCache` (`0x4000..0x8000`).
const WAN_KEYFRAME_NS_BASE: u16 = 0x8000;

/// CUDA VMM physical allocation granularity (`2 MiB`) used when estimating persistent ring KV cost.
const WAN_VMM_PAGE_BYTES: u64 = 2 * 1024 * 1024;
/// Threshold above which `varena::PersistentPool` allocates dedicated 2 MiB-aligned VMM ranges.
const WAN_VMM_LARGE_ALLOC_THRESHOLD: u64 = 1024 * 1024;

/// Storage residency mode for [`WanKeyframeCache`]'s `context`-slot unrotated KV ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WanKvRingStorageMode {
    /// Retain all `context` fixed-VA ring slots (`cur_slot` + `context - 1` `prev_slots`) in
    /// persistent GPU memory and capture per-ring-depth `StepGraph`s (fastest when VRAM is ample).
    GpuResident,
    /// Store prior ring KV slots in host RAM and stream each block's ring `(K, V)` directly into
    /// bounded per-block GPU scratch inside `ctx.scope` (`0 B` persistent GPU ring KV; disables
    /// multi-slot `StepGraph` capture).
    HostStreamed,
}

#[inline]
fn align_wan_persistent_tensor_bytes(logical_bytes: u64) -> u64 {
    if logical_bytes > WAN_VMM_LARGE_ALLOC_THRESHOLD {
        logical_bytes
            .div_ceil(WAN_VMM_PAGE_BYTES)
            .saturating_mul(WAN_VMM_PAGE_BYTES)
    } else {
        logical_bytes
    }
}

/// Estimated persistent GPU VRAM bytes for ONE `WanVSR` ring slot (`num_layers × 2` `(K, V)`
/// tensors, accounting for `varena`'s 2 MiB VMM alignment on `> 1 MiB` persistent allocations).
pub fn wan_keyframe_kv_slot_bytes(
    cfg: &WanVsrConfig,
    batch: usize,
    ph: usize,
    pw: usize,
    dtype: DType,
) -> u64 {
    let seq_len = (ph as u64).saturating_mul(pw as u64);
    let tensor_logical = (batch as u64)
        .saturating_mul(seq_len)
        .saturating_mul(cfg.num_heads as u64)
        .saturating_mul(cfg.head_dim as u64)
        .saturating_mul(dtype.byte_size() as u64);
    let tensor_phys = align_wan_persistent_tensor_bytes(tensor_logical);
    (cfg.num_layers as u64)
        .saturating_mul(2)
        .saturating_mul(tensor_phys)
}

/// Total persistent GPU VRAM bytes required by a fully GPU-resident `context`-slot
/// [`WanKeyframeCache`] (`cur_slot` + `context - 1` `prev_slots`).
pub fn wan_keyframe_gpu_ring_bytes(
    cfg: &WanVsrConfig,
    context: usize,
    batch: usize,
    ph: usize,
    pw: usize,
    dtype: DType,
) -> u64 {
    (context as u64).saturating_mul(wan_keyframe_kv_slot_bytes(cfg, batch, ph, pw, dtype))
}

/// Choose [`WanKvRingStorageMode::HostStreamed`] whenever keeping all `context` ring KV slots
/// resident on GPU would exceed one third of `vram_budget_bytes` (leaving room for Wan5B weights,
/// per-block attention/FFN scratch, `FlashVSR` caches, and CUDA runtime overhead).
///
/// For `1344×768 -> 4×` (`5376×3072`, `ph=96, pw=168`, `16,128` tokens/keyframe), an eager
/// 4-slot GPU ring consumes `23,040 MiB` (`22.5 GiB` aligned; `96 MiB`/tensor), which exceeds
/// `budget / 3` on both `32 GiB` (RTX 5090) and `6 GiB` caps and selects `HostStreamed` (`0 B`
/// persistent GPU ring KV), while still permitting `GpuResident` on `80+ GiB` GPUs and lower
/// resolutions.
pub fn select_wan_kv_ring_storage_mode(
    cfg: &WanVsrConfig,
    context: usize,
    batch: usize,
    ph: usize,
    pw: usize,
    dtype: DType,
    vram_budget_bytes: u64,
) -> WanKvRingStorageMode {
    if vram_budget_bytes == 0 {
        return WanKvRingStorageMode::GpuResident;
    }
    let ring_bytes = wan_keyframe_gpu_ring_bytes(cfg, context, batch, ph, pw, dtype);
    if ring_bytes > vram_budget_bytes / 3 {
        WanKvRingStorageMode::HostStreamed
    } else {
        WanKvRingStorageMode::GpuResident
    }
}

/// Upload raw little-endian tensor bytes (`Bf16` or `F32`) into a contiguous scratch or persistent
/// destination tensor of matching dtype.
fn upload_raw_kv_bytes_into(
    ctx: &StepCtx,
    dst: &mut Tensor,
    raw: &[u8],
    dtype: DType,
) -> Result<()> {
    match dtype {
        DType::Bf16 => ctx.upload_bf16_into(dst, raw),
        DType::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(Error::Config(format!(
                    "host-streamed F32 KV byte length {} is not a multiple of 4",
                    raw.len()
                )));
            }
            let vals: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            ctx.scope(|s| {
                let tmp = s.from_host_f32(&vals, dst.shape())?;
                nn::copy_into(s, &tmp, dst)
            })
        }
        other => Err(Error::Unsupported(format!(
            "WanKeyframeCache host-streamed KV only supports BF16 and F32, got {other}"
        ))),
    }
}

fn download_contiguous_kv_bytes(ctx: &StepCtx, tensor: &Tensor) -> Result<Vec<u8>> {
    if tensor.is_contiguous() {
        ctx.to_host_bytes(tensor)
    } else {
        ctx.scope(|s| {
            let c = nn::contiguous(s, tensor)?;
            s.to_host_bytes(&c)
        })
    }
}

/// Geometry + storage-mode key identifying a [`WanKeyframeState`] allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct WanKeyframeGeomKey {
    batch: usize,
    ph: usize,
    pw: usize,
    dtype: DType,
    storage_mode: WanKvRingStorageMode,
}

/// Field declaration order is safety-critical: `graphs` MUST drop before persistent tensors so
/// `cuGraphExecDestroy` always runs before freeing any device VAs baked into the graphs.
#[derive(Debug)]
struct WanKeyframeState {
    graphs: HashMap<usize, StepGraph>,
    key: WanKeyframeGeomKey,
    x: Tensor,
    /// Up to `context - 1` fixed-VA GPU ring slots (`[slot][block_idx] -> (k, v)`), populated only
    /// when `key.storage_mode == WanKvRingStorageMode::GpuResident`.
    prev_slots: Vec<Vec<(Tensor, Tensor)>>,
    /// Fixed-VA GPU output buffer for the current keyframe's unrotated `(k, v)` per block,
    /// populated only when `key.storage_mode == WanKvRingStorageMode::GpuResident`.
    cur_slot: Vec<(Tensor, Tensor)>,
    /// Up to `context - 1` host-RAM ring slots (`[slot][block_idx] -> (k_bytes, v_bytes)`),
    /// populated only when `key.storage_mode == WanKvRingStorageMode::HostStreamed`.
    prev_host_slots: Vec<Vec<(Vec<u8>, Vec<u8>)>>,
    /// Fixed-VA 1-frame query RoPE tables per `num_slots` (invariant for `num_slots in 1..4`,
    /// updated in-place only when `q_rel` changes so warm runs do zero RoPE H2D syncs).
    q_ropes: HashMap<usize, RopeTable>,
    /// Last temporal frame index materialized into `q_ropes[&num_slots]`.
    q_rope_frames: HashMap<usize, usize>,
    /// Fixed-VA `num_slots`-frame key RoPE tables updated in-place only when `k_frames` change.
    k_ropes: HashMap<usize, RopeTable>,
    /// Last temporal frame indices materialized into `k_ropes[&num_slots]`.
    k_rope_frames: HashMap<usize, Vec<usize>>,
    /// Global keyframe indices currently stored in `prev_slots[0..prev_frame_ids.len()]` (or
    /// `prev_host_slots` in `HostStreamed` mode).
    prev_frame_ids: Vec<usize>,
    /// Ring cursor for overwriting the oldest entry in `prev_slots` / `prev_host_slots` once full.
    next_evict_slot: usize,
    /// Global keyframe counter within the active video stream.
    count: usize,
}

/// Persistent fixed-VA state, static prompt KV cache, and per-ring-depth `StepGraph` cache for
/// [`WanVsr::keyframe_cached`].
///
/// Automatically chooses between:
/// - [`WanKvRingStorageMode::GpuResident`]: retains `context` (`4`) fixed-VA GPU ring slots and
///   captures one CUDA graph per active ring depth `num_slots in 1..=context`, and
/// - [`WanKvRingStorageMode::HostStreamed`]: stores the `(context - 1)` ring history slots in
///   host RAM and streams each block's ring `(K, V)` directly into bounded per-block GPU scratch
///   (`0 B` persistent GPU ring KV, disabling multi-slot `StepGraph` capture) whenever an eager
///   GPU ring would exceed one third of `engine.vram_budget_bytes()`.
///
/// Field declaration order is safety-critical: `state` (owning `StepGraph`s) drops BEFORE
/// `static_prompt` (whose fixed VAs are read inside captured graphs).
#[derive(Debug)]
pub struct WanKeyframeCache {
    state: Option<WanKeyframeState>,
    static_prompt: Option<StaticPromptKvCache>,
    context: usize,
    use_graphs: bool,
}

impl WanKeyframeCache {
    /// Create a fresh keyframe cache retaining at most `context` (`4`) keyframes.
    pub fn new(context: usize, use_graphs: bool) -> Result<Self> {
        if context == 0 {
            return Err(Error::Config(
                "WanKeyframeCache context must be >= 1".into(),
            ));
        }
        Ok(Self {
            state: None,
            static_prompt: None,
            context,
            use_graphs,
        })
    }

    /// True when no persistent GPU state or static prompt KV is currently cached.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.state.is_none() && self.static_prompt.is_none()
    }

    /// Active KV ring storage mode once initialized, or `None` before the first keyframe.
    #[inline]
    pub fn storage_mode(&self) -> Option<WanKvRingStorageMode> {
        self.state.as_ref().map(|st| st.key.storage_mode)
    }

    /// Total logical bytes currently held in persistent GPU ring KV tensors (`cur_slot` +
    /// `prev_slots`). Always `0` in [`WanKvRingStorageMode::HostStreamed`] mode.
    pub fn persistent_gpu_kv_bytes(&self) -> u64 {
        let Some(ref st) = self.state else {
            return 0;
        };
        let cur: u64 = st
            .cur_slot
            .iter()
            .map(|(k, v)| (k.byte_len() as u64).saturating_add(v.byte_len() as u64))
            .sum();
        let prev: u64 = st
            .prev_slots
            .iter()
            .flat_map(|slot| slot.iter())
            .map(|(k, v)| (k.byte_len() as u64).saturating_add(v.byte_len() as u64))
            .sum();
        cur.saturating_add(prev)
    }

    /// Total host-RAM bytes currently stored in host-streamed ring KV slots (`0` in `GpuResident`
    /// mode or after [`Self::release_host_ring`] / [`Self::reset_stream`]).
    pub fn host_ring_bytes(&self) -> u64 {
        let Some(ref st) = self.state else {
            return 0;
        };
        st.prev_host_slots
            .iter()
            .flat_map(|slot| slot.iter())
            .map(|(k, v)| (k.len() as u64).saturating_add(v.len() as u64))
            .sum()
    }

    /// Number of completed keyframes generated in the current video stream.
    #[inline]
    pub fn count(&self) -> usize {
        self.state.as_ref().map_or(0, |st| st.count)
    }

    /// Drop host-RAM ring KV buffers while retaining `static_prompt` and GPU `x` for warm invokes.
    pub fn release_host_ring(&mut self) {
        if let Some(ref mut st) = self.state {
            st.prev_host_slots.clear();
            st.prev_host_slots.shrink_to_fit();
            if st.key.storage_mode == WanKvRingStorageMode::HostStreamed {
                st.prev_frame_ids.clear();
                st.next_evict_slot = 0;
                st.count = 0;
            }
        }
    }

    /// Reset per-video streaming state (`count = 0`, empty ring history) WITHOUT dropping
    /// persistent fixed-VA GPU buffers, static prompt KV, or captured `StepGraph`s so warm
    /// requests at matching resolution immediately reuse them. Releases host-streamed ring
    /// buffers so idle host RAM is not pinned between videos.
    pub fn reset_stream(&mut self) {
        if let Some(ref mut st) = self.state {
            st.prev_frame_ids.clear();
            st.next_evict_slot = 0;
            st.count = 0;
            if st.key.storage_mode == WanKvRingStorageMode::HostStreamed {
                st.prev_host_slots.clear();
                st.prev_host_slots.shrink_to_fit();
            }
        }
    }

    /// Invalidate all captured `StepGraph`s and release all persistent GPU & host buffers cleanly.
    pub fn clear(&mut self) {
        if let Some(ref mut st) = self.state {
            for g in st.graphs.values_mut() {
                g.invalidate_all();
            }
            st.graphs.clear();
        }
        self.state = None;
        self.static_prompt = None;
    }

    /// Return aggregate `StepGraph` statistics for `num_slots` (`1..=context`), if allocated.
    pub fn graph_stats(&self, num_slots: usize) -> Option<GraphStats> {
        self.state
            .as_ref()
            .and_then(|st| st.graphs.get(&num_slots))
            .map(StepGraph::stats)
    }

    /// Return the unique `StepGraph` slot namespace assigned to `num_slots`, if allocated.
    pub fn slot_namespace(&self, num_slots: usize) -> Option<u16> {
        self.state
            .as_ref()
            .and_then(|st| st.graphs.get(&num_slots))
            .map(StepGraph::slot_namespace)
    }

    fn ensure_state(
        &mut self,
        ctx: &StepCtx,
        cfg: &WanVsrConfig,
        key: WanKeyframeGeomKey,
        num_slots: usize,
        q_rel: usize,
        k_frames: &[usize],
    ) -> Result<()> {
        let needs_rebuild = match self.state.as_ref() {
            Some(st) => st.key != key,
            None => true,
        };
        if needs_rebuild {
            if self.state.is_some() {
                if ctx.engine().is_cuda() {
                    ctx.engine().sync_compute()?;
                }
                if let Some(ref mut st) = self.state {
                    for g in st.graphs.values_mut() {
                        g.invalidate_all();
                    }
                    st.graphs.clear();
                }
                self.state = None;
            }
            let seq_len = key.ph * key.pw;
            let x = ctx.alloc_persistent([key.batch, seq_len, cfg.dim], key.dtype)?;
            let cur_slot = if key.storage_mode == WanKvRingStorageMode::GpuResident {
                let mut slots = Vec::with_capacity(cfg.num_layers);
                for _ in 0..cfg.num_layers {
                    slots.push((
                        ctx.alloc_persistent(
                            [key.batch, seq_len, cfg.num_heads, cfg.head_dim],
                            key.dtype,
                        )?,
                        ctx.alloc_persistent(
                            [key.batch, seq_len, cfg.num_heads, cfg.head_dim],
                            key.dtype,
                        )?,
                    ));
                }
                slots
            } else {
                Vec::new()
            };
            let max_prev = self.context.saturating_sub(1);
            self.state = Some(WanKeyframeState {
                graphs: HashMap::new(),
                key,
                x,
                prev_slots: if key.storage_mode == WanKvRingStorageMode::GpuResident {
                    Vec::with_capacity(max_prev)
                } else {
                    Vec::new()
                },
                cur_slot,
                prev_host_slots: if key.storage_mode == WanKvRingStorageMode::HostStreamed {
                    Vec::with_capacity(max_prev)
                } else {
                    Vec::new()
                },
                q_ropes: HashMap::new(),
                q_rope_frames: HashMap::new(),
                k_ropes: HashMap::new(),
                k_rope_frames: HashMap::new(),
                prev_frame_ids: Vec::with_capacity(max_prev),
                next_evict_slot: 0,
                count: 0,
            });
        }

        let st = self.state.as_mut().expect("WanKeyframeState ensured");
        // In HostStreamed mode, avoid retaining stale multi-slot RoPE tables / StepGraphs across
        // ring depths (1..=context) so only the active `num_slots` RoPE tables occupy VRAM.
        if key.storage_mode == WanKvRingStorageMode::HostStreamed {
            st.q_ropes.retain(|&s, _| s == num_slots);
            st.q_rope_frames.retain(|&s, _| s == num_slots);
            st.k_ropes.retain(|&s, _| s == num_slots);
            st.k_rope_frames.retain(|&s, _| s == num_slots);
            st.graphs.retain(|&s, _| s == num_slots);
        }
        if let std::collections::hash_map::Entry::Vacant(e) = st.q_ropes.entry(num_slots) {
            let qr = ctx.scope(|s| {
                let r = build_wan_rope_table(s, cfg.rope_spans, key.ph, key.pw, &[q_rel])?;
                strassen_components::rope::persist_rope(s, &r)
            })?;
            e.insert(qr);
            st.q_rope_frames.insert(num_slots, q_rel);
        }
        if let std::collections::hash_map::Entry::Vacant(e) = st.k_ropes.entry(num_slots) {
            let kr = ctx.scope(|s| {
                let r = build_wan_rope_table(s, cfg.rope_spans, key.ph, key.pw, k_frames)?;
                strassen_components::rope::persist_rope(s, &r)
            })?;
            e.insert(kr);
            st.k_rope_frames.insert(num_slots, k_frames.to_vec());
        }
        if let std::collections::hash_map::Entry::Vacant(e) = st.graphs.entry(num_slots) {
            let offset = u16::try_from(num_slots.saturating_sub(1)).map_err(|_| {
                Error::Schedule("WanKeyframeCache num_slots exceeds u16 namespace range".into())
            })?;
            let ns = WAN_KEYFRAME_NS_BASE.checked_add(offset).ok_or_else(|| {
                Error::Schedule("WanKeyframeCache exhausted StepGraph slot namespaces".into())
            })?;
            let graph_enabled =
                self.use_graphs && key.storage_mode == WanKvRingStorageMode::GpuResident;
            e.insert(StepGraph::with_slot_namespace(graph_enabled, ns));
        }
        Ok(())
    }

    fn advance_ring(&mut self, ctx: &StepCtx, cfg: &WanVsrConfig, seq_len: usize) -> Result<()> {
        let max_prev = self.context.saturating_sub(1);
        let st = self.state.as_mut().expect("WanKeyframeState present");
        let f = st.count;
        if max_prev > 0 {
            match st.key.storage_mode {
                WanKvRingStorageMode::GpuResident => {
                    if st.prev_frame_ids.len() < max_prev {
                        let slot_idx = st.prev_frame_ids.len();
                        if st.prev_slots.len() <= slot_idx {
                            let mut slot_kv = Vec::with_capacity(cfg.num_layers);
                            for _ in 0..cfg.num_layers {
                                slot_kv.push((
                                    ctx.alloc_persistent(
                                        [st.key.batch, seq_len, cfg.num_heads, cfg.head_dim],
                                        st.key.dtype,
                                    )?,
                                    ctx.alloc_persistent(
                                        [st.key.batch, seq_len, cfg.num_heads, cfg.head_dim],
                                        st.key.dtype,
                                    )?,
                                ));
                            }
                            st.prev_slots.push(slot_kv);
                        }
                        for (dst, src) in st.prev_slots[slot_idx].iter_mut().zip(st.cur_slot.iter())
                        {
                            nn::copy_into(ctx, &src.0, &mut dst.0)?;
                            nn::copy_into(ctx, &src.1, &mut dst.1)?;
                        }
                        st.prev_frame_ids.push(f);
                    } else {
                        let target = st.next_evict_slot;
                        for (dst, src) in st.prev_slots[target].iter_mut().zip(st.cur_slot.iter()) {
                            nn::copy_into(ctx, &src.0, &mut dst.0)?;
                            nn::copy_into(ctx, &src.1, &mut dst.1)?;
                        }
                        st.prev_frame_ids[target] = f;
                        st.next_evict_slot = (target + 1) % max_prev;
                    }
                }
                WanKvRingStorageMode::HostStreamed => {
                    // Per-block unrotated `(k_cur, v_cur)` bytes were already written directly
                    // into `prev_host_slots[write_slot]` during the block pass; commit metadata.
                    if st.prev_frame_ids.len() < max_prev {
                        st.prev_frame_ids.push(f);
                    } else {
                        let target = st.next_evict_slot;
                        st.prev_frame_ids[target] = f;
                        st.next_evict_slot = (target + 1) % max_prev;
                    }
                }
            }
        }
        st.count += 1;
        Ok(())
    }
}

/// Unrotated key/value ring cache holding up to `context` (`4`) recent keyframes across all
/// `WanVSR` transformer layers, matching upstream's slot-ordered ring (`f % context`).
#[derive(Debug, Clone)]
pub struct KvRingCache {
    context: usize,
    /// Map from global keyframe index -> per-block persistent `(k, v)` tensors `[B, N, H, D]`.
    frames: BTreeMap<usize, Vec<(Tensor, Tensor)>>,
    count: usize,
    static_prompt_kv: Option<StaticPromptKvCache>,
}

impl KvRingCache {
    /// Create an empty KV ring cache retaining at most `context` keyframes (current included).
    pub fn new(context: usize) -> Result<Self> {
        if context == 0 {
            return Err(Error::Config(
                "KvRingCache context must be >= 1".into(),
            ));
        }
        Ok(Self {
            context,
            frames: BTreeMap::new(),
            count: 0,
            static_prompt_kv: None,
        })
    }

    /// Maximum keyframes retained (current keyframe included).
    #[inline]
    pub fn context(&self) -> usize {
        self.context
    }

    /// Number of completed keyframes pushed so far (also the index of the keyframe being generated).
    #[inline]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Number of previously generated keyframes currently stored in the ring.
    #[inline]
    pub fn stored_frames(&self) -> usize {
        self.frames.len()
    }

    /// Keyframe indices participating in attention for the keyframe currently being generated
    /// (in upstream slot order `0..min(f + 1, context)`).
    pub fn slots(&self) -> Vec<usize> {
        let f = self.count;
        let len = (f + 1).min(self.context);
        (0..len)
            .map(|slot| f - ((f - slot) % self.context))
            .collect()
    }

    /// Borrow persistent unrotated `(k, v)` for cached keyframe `frame` and layer `block`.
    pub fn kv(&self, frame: usize, block: usize) -> Result<(&Tensor, &Tensor)> {
        let per_block = self.frames.get(&frame).ok_or_else(|| {
            Error::Config(format!(
                "KvRingCache missing cached keyframe {frame} (count={})",
                self.count
            ))
        })?;
        let (k, v) = per_block.get(block).ok_or_else(|| {
            Error::Config(format!(
                "KvRingCache keyframe {frame} missing block {block} (blocks={})",
                per_block.len()
            ))
        })?;
        Ok((k, v))
    }

    /// Store the newly generated keyframe's persistent per-block `(k, v)` pairs and evict any
    /// keyframe that has left the `context` window.
    pub fn keep(&mut self, kv: Vec<(Tensor, Tensor)>) {
        let f = self.count;
        self.frames.insert(f, kv);
        if f >= self.context {
            let cutoff = f - self.context;
            self.frames.retain(|&idx, _| idx > cutoff);
        }
        self.count += 1;
    }

    /// Drop all retained keyframe tensors and reset the counter.
    pub fn clear(&mut self) {
        self.frames.clear();
        self.count = 0;
        self.static_prompt_kv = None;
    }
}

/// Build `WanVSR`'s 3D interleaved RoPE table (`spans = [44, 42, 42]`, `theta = 10000.0`) for
/// `frames`, `0..height`, `0..width`.
pub fn build_wan_rope_table(
    ctx: &StepCtx,
    rope_spans: [usize; 3],
    height: usize,
    width: usize,
    frames: &[usize],
) -> Result<RopeTable> {
    let frames_f32: Vec<f32> = frames.iter().map(|&t| t as f32).collect();
    strassen_components::rope::build_3d_grid_rope(
        ctx,
        &frames_f32,
        height,
        width,
        rope_spans,
        10_000.0,
        RopeLayout::Interleaved,
    )
}

/// Low-quality frame token projection (`lq_proj`):
/// `pixel_unshuffle_2d(16)` -> `conv1(1×1)` -> `norm1(RMSNorm2d)` -> `silu`
/// -> `conv2(3×3, stride=2, pad=1)` -> `norm2(RMSNorm2d)` -> `silu` -> `out_proj`.
#[derive(Debug)]
pub struct WanLqProj {
    pub conv1: Conv2d,
    pub norm1: RMSNorm2d,
    pub conv2: Conv2d,
    pub norm2: RMSNorm2d,
    pub out_proj: Linear,
}

impl WanLqProj {
    fn load(loader: &WeightLoader, cfg: &WanVsrConfig) -> Result<Self> {
        let l = loader.pp("lq_proj");
        let unshuffled_c = 3usize
            .checked_mul(WAN_LQ_UNSHUFFLE_FACTOR)
            .and_then(|v| v.checked_mul(WAN_LQ_UNSHUFFLE_FACTOR))
            .ok_or_else(|| Error::Config("WanLqProj unshuffled channels overflow".into()))?;
        let conv1 = l.conv2d(
            "conv1",
            Conv2dConfig::new(unshuffled_c, cfg.lq_proj_hidden_dim1, (1, 1))
                .with_stride((1, 1))
                .with_padding((0, 0))
                .with_bias(true),
        )?;
        let norm1_w = l.tensor("norm1.weight", [cfg.lq_proj_hidden_dim1, 1, 1])?;
        let norm1 = RMSNorm2d::from_weight(norm1_w, cfg.lq_proj_hidden_dim1, cfg.eps)?;
        let conv2 = l.conv2d(
            "conv2",
            Conv2dConfig::new(cfg.lq_proj_hidden_dim1, cfg.lq_proj_hidden_dim2, (3, 3))
                .with_stride((2, 2))
                .with_padding((1, 1))
                .with_bias(true),
        )?;
        let norm2_w = l.tensor("norm2.weight", [cfg.lq_proj_hidden_dim2, 1, 1])?;
        let norm2 = RMSNorm2d::from_weight(norm2_w, cfg.lq_proj_hidden_dim2, cfg.eps)?;
        let out_proj = l.linear_bias_no_quant("out_proj", cfg.lq_proj_hidden_dim2, cfg.dim)?;
        Ok(Self {
            conv1,
            norm1,
            conv2,
            norm2,
            out_proj,
        })
    }

    /// Forward pass: `[B, 3, H, W]` -> `[B, (H/32)*(W/32), dim]` plus spatial `(ph, pw)`.
    pub fn forward(&self, ctx: &StepCtx, frame: &Tensor) -> Result<(Tensor, usize, usize)> {
        frame.validate_live()?;
        if frame.ndim() != 4 || frame.dim(1)? != 3 {
            return Err(Error::Config(format!(
                "WanLqProj expects 4D [B, 3, H, W] frame, got {:?}",
                frame.shape()
            )));
        }
        let batch = frame.dim(0)?;
        let x = nn::pixel_unshuffle_2d(ctx, frame, WAN_LQ_UNSHUFFLE_FACTOR)?;
        let x = self.conv1.forward(ctx, &x)?;
        let x = self.norm1.forward(ctx, &x)?;
        let x = nn::silu(ctx, &x)?;
        let x = self.conv2.forward(ctx, &x)?;
        let x = self.norm2.forward(ctx, &x)?;
        let x = nn::silu(ctx, &x)?;
        let (c_out, ph, pw) = (x.dim(1)?, x.dim(2)?, x.dim(3)?);
        let tokens = ph
            .checked_mul(pw)
            .ok_or_else(|| Error::Config("WanLqProj ph * pw overflow".into()))?;
        let flat = nn::contiguous(ctx, &x.view([batch, c_out, tokens])?.transpose(1, 2)?)?;
        let out = self.out_proj.forward(ctx, &flat)?;
        Ok((out, ph, pw))
    }
}

/// Timestep + static prompt embedder (`condition_embedder`).
#[derive(Debug)]
pub struct WanConditionEmbedder {
    pub freq_dim: usize,
    pub dim: usize,
    pub time_linear_1: Linear,
    pub time_linear_2: Linear,
    pub time_proj: Linear,
    pub text_linear_1: Linear,
    pub text_linear_2: Linear,
}

impl WanConditionEmbedder {
    fn load(loader: &WeightLoader, cfg: &WanVsrConfig) -> Result<Self> {
        let ce = loader.pp("condition_embedder");
        let te = ce.pp("time_embedder");
        let time_linear_1 = te.linear_bias_no_quant("linear_1", cfg.freq_dim, cfg.dim)?;
        let time_linear_2 = te.linear_bias_no_quant("linear_2", cfg.dim, cfg.dim)?;
        let mod_dim = cfg
            .dim
            .checked_mul(6)
            .ok_or_else(|| Error::Config("WanConditionEmbedder 6 * dim overflow".into()))?;
        let time_proj = ce.linear_bias_no_quant("time_proj", cfg.dim, mod_dim)?;
        let txe = ce.pp("text_embedder");
        let text_linear_1 = txe.linear_bias_no_quant("linear_1", cfg.text_dim, cfg.dim)?;
        let text_linear_2 = txe.linear_bias_no_quant("linear_2", cfg.dim, cfg.dim)?;
        Ok(Self {
            freq_dim: cfg.freq_dim,
            dim: cfg.dim,
            time_linear_1,
            time_linear_2,
            time_proj,
            text_linear_1,
            text_linear_2,
        })
    }

    /// Compute `(temb [1, 1, dim], projected [1, 6, dim], text [1, text_tokens, dim])` at `timestep`.
    pub fn forward(
        &self,
        ctx: &StepCtx,
        prompt: &Tensor,
        timestep: f64,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let dtype = prompt.dtype();
        let half = self.freq_dim / 2;
        let ln_10000 = 10_000.0_f64.ln();
        let mut steps_f32 = vec![0.0f32; self.freq_dim];
        for i in 0..half {
            let exp_val = (-ln_10000 * (i as f64) / (half as f64)).exp();
            let angle = timestep * exp_val;
            // flip_sin_to_cos: cosine half first, sine half second.
            steps_f32[i] = angle.cos() as f32;
            steps_f32[half + i] = angle.sin() as f32;
        }
        let steps = upload_f32_in_dtype(ctx, &steps_f32, &[1, 1, self.freq_dim], dtype)?;
        let h = nn::silu(ctx, &self.time_linear_1.forward(ctx, &steps)?)?;
        let temb = self.time_linear_2.forward(ctx, &h)?;
        let proj_flat = self.time_proj.forward(ctx, &nn::silu(ctx, &temb)?)?;
        let projected = proj_flat.view([1, 6, self.dim])?;

        let tx_h = nn::gelu_tanh(ctx, &self.text_linear_1.forward(ctx, prompt)?)?;
        let text = self.text_linear_2.forward(ctx, &tx_h)?;
        Ok((temb, projected, text))
    }
}

/// Full-width QK-RMSNorm attention module (`attn1` self-attention or `attn2` cross-attention).
#[derive(Debug)]
pub struct WanAttention {
    pub heads: usize,
    pub head_dim: usize,
    pub to_q: Linear,
    pub to_k: Linear,
    pub to_v: Linear,
    pub to_out: Linear,
    pub norm_q: RMSNorm,
    pub norm_k: RMSNorm,
}

impl WanAttention {
    fn load(loader: &WeightLoader, name: &str, cfg: &WanVsrConfig) -> Result<Self> {
        let l = loader.pp(name);
        let to_q = l.linear_bias("to_q", cfg.dim, cfg.dim)?;
        let to_k = l.linear_bias("to_k", cfg.dim, cfg.dim)?;
        let to_v = l.linear_bias("to_v", cfg.dim, cfg.dim)?;
        let to_out = l.pp("to_out").linear_bias("0", cfg.dim, cfg.dim)?;
        let norm_q = l.rms_norm("norm_q", cfg.dim, cfg.eps)?;
        let norm_k = l.rms_norm("norm_k", cfg.dim, cfg.eps)?;
        Ok(Self {
            heads: cfg.num_heads,
            head_dim: cfg.head_dim,
            to_q,
            to_k,
            to_v,
            to_out,
            norm_q,
            norm_k,
        })
    }

    /// Project and full-width RMSNorm queries -> `[B, N, heads, head_dim]`.
    fn query(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, n) = (x.dim(0)?, x.dim(1)?);
        let q = self.to_q.forward(ctx, x)?;
        let q = self.norm_q.forward(ctx, &q)?;
        q.view([b, n, self.heads, self.head_dim])
    }

    /// Project and full-width RMSNorm self-attention Q/K/V sharing one ConvRot-256 INT8 activation
    /// quantization across `to_q`, `to_k`, `to_v` (zero overhead on BF16/FP8/CPU).
    fn qkv(&self, ctx: &StepCtx, x: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, n) = (x.dim(0)?, x.dim(1)?);
        let prep = Linear::prepare_int8_input(ctx, x, &[&self.to_q, &self.to_k, &self.to_v])?;
        let q = self.to_q.forward_prepared(ctx, &prep)?;
        let q = self.norm_q.forward(ctx, &q)?;
        let k = self.to_k.forward_prepared(ctx, &prep)?;
        let k = self.norm_k.forward(ctx, &k)?;
        let v = self.to_v.forward_prepared(ctx, &prep)?;
        Ok((
            q.view([b, n, self.heads, self.head_dim])?,
            k.view([b, n, self.heads, self.head_dim])?,
            v.view([b, n, self.heads, self.head_dim])?,
        ))
    }

    /// Project and full-width RMSNorm keys + values -> `([B, N, heads, head_dim], [B, N, heads, head_dim])`.
    fn keys_values(&self, ctx: &StepCtx, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, n) = (x.dim(0)?, x.dim(1)?);
        let prep = Linear::prepare_int8_input(ctx, x, &[&self.to_k, &self.to_v])?;
        let k = self.to_k.forward_prepared(ctx, &prep)?;
        let k = self.norm_k.forward(ctx, &k)?;
        let v = self.to_v.forward_prepared(ctx, &prep)?;
        Ok((
            k.view([b, n, self.heads, self.head_dim])?,
            v.view([b, n, self.heads, self.head_dim])?,
        ))
    }

    fn out_proj(&self, ctx: &StepCtx, y: &Tensor) -> Result<Tensor> {
        let (b, n) = (y.dim(0)?, y.dim(1)?);
        let dim = self.heads * self.head_dim;
        let flat = nn::contiguous(ctx, y)?.view([b, n, dim])?;
        self.to_out.forward(ctx, &flat)
    }
}

/// One `WanVSR` transformer block (`blocks.{i}`, 27 tensors).
#[derive(Debug)]
pub struct WanBlock {
    pub norm1: LayerNorm,
    pub attn1: WanAttention,
    pub attn2: WanAttention,
    pub norm2: LayerNorm,
    pub ffn_proj: Linear,
    pub ffn_out: Linear,
    pub norm3: LayerNorm,
    pub scale_shift_table: WeightTensor,
}

impl WanBlock {
    fn load(loader: &WeightLoader, cfg: &WanVsrConfig) -> Result<Self> {
        let norm1 = LayerNorm::no_affine(cfg.dim, cfg.eps);
        let attn1 = WanAttention::load(loader, "attn1", cfg)?;
        let attn2 = WanAttention::load(loader, "attn2", cfg)?;
        let norm2 = loader.layer_norm("norm2", cfg.dim, cfg.eps, true)?;
        let ffn = loader.pp("ffn").pp("net");
        let ffn_proj = ffn.pp("0").linear_bias("proj", cfg.dim, cfg.ffn_dim)?;
        let ffn_out = ffn.linear_bias("2", cfg.ffn_dim, cfg.dim)?;
        let norm3 = LayerNorm::no_affine(cfg.dim, cfg.eps);
        let scale_shift_table = loader.tensor("scale_shift_table", [1, 6, cfg.dim])?;
        Ok(Self {
            norm1,
            attn1,
            attn2,
            norm2,
            ffn_proj,
            ffn_out,
            norm3,
            scale_shift_table,
        })
    }
}

/// Pinned non-block shared modules of `WanVSR` (24 tensors).
#[derive(Debug)]
pub struct WanShared {
    pub patch_embedding: Conv3d,
    pub condition_embedder: WanConditionEmbedder,
    pub lq_proj: WanLqProj,
    pub norm_out: LayerNorm,
    pub proj_out: Linear,
    pub scale_shift_table: WeightTensor,
    pub prompt_embeds: WeightTensor,
}

/// Complete 834-tensor `WanVSR` keyframe denoiser.
#[derive(Debug)]
pub struct WanVsr {
    pub config: WanVsrConfig,
    pub shared: PinnedModule<WanShared>,
    pub blocks: StreamedBlocks<WanBlock>,
}

impl WanVsr {
    /// Load `WanVSR` weights through `strassen::v1::weights::WeightLoader` (exact 834 tensors
    /// for [`WanVsrConfig::canonical`]).
    pub fn load(loader: &WeightLoader, config: &WanVsrConfig) -> Result<Self> {
        config.validate()?;
        let proj_out_dim = config.proj_out_dim()?;
        let [pt, ph, pw] = config.patch_size;

        let shared = loader.pinned_group("wan_shared", |l| {
            let patch_embedding = l.conv3d(
                "patch_embedding",
                Conv3dConfig::symmetric(config.in_channels, config.dim, (pt, ph, pw), (0, 0, 0))
                    .with_stride((pt, ph, pw))
                    .with_bias(true),
            )?;
            let condition_embedder = WanConditionEmbedder::load(l, config)?;
            let lq_proj = WanLqProj::load(l, config)?;
            let norm_out = LayerNorm::no_affine(config.dim, config.eps);
            let proj_out = l.linear_bias_no_quant("proj_out", config.dim, proj_out_dim)?;
            let scale_shift_table = l.tensor("scale_shift_table", [1, 2, config.dim])?;
            let prompt_embeds =
                l.tensor("prompt_embeds", [1, config.text_tokens, config.text_dim])?;
            Ok(WanShared {
                patch_embedding,
                condition_embedder,
                lq_proj,
                norm_out,
                proj_out,
                scale_shift_table,
                prompt_embeds,
            })
        })?;

        let blocks = loader.streamed_blocks(
            config.num_layers,
            |i| format!("blocks.{i}"),
            |i, l| WanBlock::load(&l.pp(format!("blocks.{i}")), config),
        )?;

        Ok(Self {
            config: config.clone(),
            shared,
            blocks,
        })
    }

    /// Create a fresh [`KvRingCache`] sized to `config.ring_keyframes`.
    pub fn new_ring(&self) -> Result<KvRingCache> {
        KvRingCache::new(self.config.ring_keyframes)
    }

    /// Run one-step distilled `WanVSR` inference for a single keyframe:
    ///
    /// - `upsampled`: 4× bilinearly upsampled RGB frame `[B, 3, H, W]` in `[-1, 1]`
    ///   (`H` and `W` positive multiples of `32`).
    /// - `noise`: Gaussian noise `[B, in_channels, H/16, W/16]`.
    /// - `ring`: mutable 4-keyframe unrotated KV ring cache (updated in-place with the new
    ///   keyframe's persistent per-block `(k, v)` pairs).
    ///
    /// Returns denoised keyframe latent `[B, out_channels, H/16, W/16]` in `upsampled.dtype()`.
    pub fn keyframe(
        &mut self,
        ctx: &mut StepCtx,
        upsampled: &Tensor,
        noise: &Tensor,
        ring: &mut KvRingCache,
    ) -> Result<Tensor> {
        upsampled.validate_live()?;
        noise.validate_live()?;
        if upsampled.ndim() != 4 || noise.ndim() != 4 {
            return Err(Error::Config(format!(
                "WanVsr::keyframe expects 4D upsampled and noise tensors, got upsampled={:?}, noise={:?}",
                upsampled.shape(),
                noise.shape()
            )));
        }
        let (batch, c_img, h_img, w_img) = (
            upsampled.dim(0)?,
            upsampled.dim(1)?,
            upsampled.dim(2)?,
            upsampled.dim(3)?,
        );
        let (bn, c_noise, lh, lw) = (noise.dim(0)?, noise.dim(1)?, noise.dim(2)?, noise.dim(3)?);
        if batch == 0 || bn != batch {
            return Err(Error::Config(format!(
                "WanVsr::keyframe batch mismatch: upsampled={batch}, noise={bn}"
            )));
        }
        if c_img != 3 {
            return Err(Error::Config(format!(
                "WanVsr::keyframe upsampled must have 3 RGB channels, got {c_img}"
            )));
        }
        if c_noise != self.config.in_channels {
            return Err(Error::Config(format!(
                "WanVsr::keyframe noise channels {c_noise} != configured {}",
                self.config.in_channels
            )));
        }
        if h_img == 0
            || w_img == 0
            || !h_img.is_multiple_of(WAN_LQ_UNSHUFFLE_FACTOR)
            || !w_img.is_multiple_of(WAN_LQ_UNSHUFFLE_FACTOR)
        {
            return Err(Error::Config(format!(
                "WanVsr::keyframe upsampled spatial size ({h_img}, {w_img}) must be positive multiples of {WAN_LQ_UNSHUFFLE_FACTOR}"
            )));
        }
        if lh != h_img / WAN_LQ_UNSHUFFLE_FACTOR || lw != w_img / WAN_LQ_UNSHUFFLE_FACTOR {
            return Err(Error::Config(format!(
                "WanVsr::keyframe noise spatial size ({lh}, {lw}) != upsampled/{WAN_LQ_UNSHUFFLE_FACTOR} ({}, {})",
                h_img / WAN_LQ_UNSHUFFLE_FACTOR,
                w_img / WAN_LQ_UNSHUFFLE_FACTOR
            )));
        }
        let [_, patch_h, patch_w] = self.config.patch_size;
        if !lh.is_multiple_of(patch_h) || !lw.is_multiple_of(patch_w) {
            return Err(Error::Config(format!(
                "WanVsr::keyframe latent spatial size ({lh}, {lw}) must be divisible by patch_size ({patch_h}, {patch_w})"
            )));
        }
        let ph = lh / patch_h;
        let pw = lw / patch_w;
        let seq_len = ph
            .checked_mul(pw)
            .ok_or_else(|| Error::Config("WanVsr::keyframe ph * pw overflow".into()))?;
        let dtype = upsampled.dtype();
        let dim = self.config.dim;

        // 1. Pinned embedders + patch_embedding + lq_proj (reusing cached static `temb`/`projected`
        //    and per-layer cross-attention K/V when `(batch, dtype)` match across keyframes!).
        let cached_static = ring.static_prompt_kv.as_ref().and_then(|c| {
            (c.batch == batch && c.dtype == dtype && c.cross_kv.len() == self.config.num_layers)
                .then_some(c)
        });
        let mut x = ctx.alloc([batch, seq_len, dim], dtype)?;
        let (temb, projected, text_b_opt) = self.shared.with_pinned(ctx, |shared| {
            let (temb, projected, text_b_opt) = if let Some(cached) = cached_static {
                (cached.temb.clone(), cached.projected.clone(), None)
            } else {
                let prompt_cast = nn::to_dtype(ctx, shared.prompt_embeds.as_tensor(), dtype)?;
                let (temb_s, proj_s, text_1) = shared.condition_embedder.forward(
                    ctx,
                    &prompt_cast,
                    self.config.fixed_timestep,
                )?;
                let text_b = if batch == 1 {
                    text_1
                } else {
                    let reps: Vec<&Tensor> = vec![&text_1; batch];
                    nn::cat(ctx, &reps, 0)?
                };
                (
                    persist_tensor(ctx, &temb_s)?,
                    persist_tensor(ctx, &proj_s)?,
                    Some(text_b),
                )
            };

            let noise_cast = nn::to_dtype(ctx, noise, dtype)?;
            let noise_5d = nn::contiguous(ctx, &noise_cast)?.view([batch, c_noise, 1, lh, lw])?;
            let patched = shared.patch_embedding.forward(ctx, &noise_5d)?;
            let patched_tokens = nn::contiguous(
                ctx,
                &patched.view([batch, dim, seq_len])?.transpose(1, 2)?,
            )?;

            let (lq_tokens, lq_ph, lq_pw) = shared.lq_proj.forward(ctx, upsampled)?;
            if lq_ph != ph || lq_pw != pw {
                return Err(Error::Config(format!(
                    "WanVsr::keyframe lq_proj grid ({lq_ph}, {lq_pw}) != patch grid ({ph}, {pw})"
                )));
            }
            nn::copy_into(ctx, &patched_tokens, &mut x)?;
            nn::add_in_place(ctx, &mut x, &lq_tokens)?;
            Ok((temb, projected, text_b_opt))
        })?;

        // 2. Build 3D RoPE tables for current query keyframe and slot-ordered ring keyframes.
        let f = ring.count();
        let slots = ring.slots();
        let origin = f.saturating_sub(self.config.temporal_rope_training_frames.saturating_sub(1));
        let q_rel = f.checked_sub(origin).ok_or_else(|| {
            Error::Config(format!(
                "WanVsr::keyframe temporal RoPE underflow: frame={f} < origin={origin}"
            ))
        })?;
        let q_frames = [q_rel];
        let k_frames: Vec<usize> = slots
            .iter()
            .map(|&s| {
                s.checked_sub(origin).ok_or_else(|| {
                    Error::Config(format!(
                        "WanVsr::keyframe temporal RoPE underflow: slot={s} < origin={origin} (ring.context={}, temporal_rope_training_frames={})",
                        ring.context(),
                        self.config.temporal_rope_training_frames
                    ))
                })
            })
            .collect::<Result<Vec<usize>>>()?;
        let q_rope = build_wan_rope_table(ctx, self.config.rope_spans, ph, pw, &q_frames)?;
        let k_rope = build_wan_rope_table(ctx, self.config.rope_spans, ph, pw, &k_frames)?;

        let eff_window = [
            self.config.window_size[0].min(ph),
            self.config.window_size[1].min(pw),
        ];
        let heads = self.config.num_heads;
        let head_dim = self.config.head_dim;
        let cross_attn = Attention::new(heads, head_dim);

        // 3. Streamed transformer blocks with bounded per-block scratch via `s.scope(...)`.
        let mut made: Vec<(Tensor, Tensor)> = Vec::with_capacity(self.config.num_layers);
        let mut made_cross_kv: Option<Vec<(Tensor, Tensor)>> = text_b_opt
            .as_ref()
            .map(|_| Vec::with_capacity(self.config.num_layers));
        self.blocks.for_each(ctx, None, |s, block_idx, block| {
            s.scope(|bs| {
                // Six AdaLN modulation vectors: shift, scale, gate, c_shift, c_scale, c_gate.
                let mut mod6 = bs.alloc([1, 6, dim], dtype)?;
                nn::copy_into(bs, &projected, &mut mod6)?;
                let table = nn::to_dtype(bs, block.scale_shift_table.as_tensor(), dtype)?;
                nn::add_in_place(bs, &mut mod6, &table)?;
                let chunks = mod6.chunk(6, 1)?;
                let mod_vec = |idx: usize| -> Result<Tensor> {
                    if chunks[idx].is_contiguous() {
                        chunks[idx].view([1, dim])
                    } else {
                        nn::contiguous(bs, &chunks[idx])?.view([1, dim])
                    }
                };
                let shift = mod_vec(0)?;
                let scale = mod_vec(1)?;
                let gate = mod_vec(2)?;
                let c_shift = mod_vec(3)?;
                let c_scale = mod_vec(4)?;
                let c_gate = mod_vec(5)?;

                // Self-attention with shared QKV pre-quantization + unrotated ring KV cache + 3D RoPE + 2D window attention.
                let h1 = block.norm1.forward_adaln(bs, &x, &shift, &scale)?;
                let (mut q, k_cur, v_cur) = block.attn1.qkv(bs, &h1)?;
                // Persist unrotated (k_cur, v_cur) before applying RoPE.
                made.push((persist_tensor(bs, &k_cur)?, persist_tensor(bs, &v_cur)?));

                let mut k_parts: Vec<&Tensor> = Vec::with_capacity(slots.len());
                let mut v_parts: Vec<&Tensor> = Vec::with_capacity(slots.len());
                for &slot_frame in &slots {
                    if slot_frame == f {
                        k_parts.push(&k_cur);
                        v_parts.push(&v_cur);
                    } else {
                        let (rk, rv) = ring.kv(slot_frame, block_idx)?;
                        k_parts.push(rk);
                        v_parts.push(rv);
                    }
                }
                let mut k_all = if k_parts.len() == 1 {
                    nn::contiguous(bs, k_parts[0])?
                } else {
                    nn::cat(bs, &k_parts, 1)?
                };
                let v_all = if v_parts.len() == 1 {
                    nn::contiguous(bs, v_parts[0])?
                } else {
                    nn::cat(bs, &v_parts, 1)?
                };

                q_rope.apply_in_place(bs, &mut q, None)?;
                k_rope.apply_in_place(bs, &mut k_all, None)?;

                let y_self = window_attention(bs, &q, &k_all, &v_all, ph, pw, eff_window)?;
                let attn1_out = block.attn1.out_proj(bs, &y_self)?;
                nn::gate_residual_in_place(bs, &mut x, &attn1_out, Some(&gate))?;

                // Dense cross-attention against static `prompt_embeds` (reusing cached K/V!).
                let h2 = block.norm2.forward(bs, &x)?;
                let q_cross = block.attn2.query(bs, &h2)?;
                let (ck, cv) = if let Some(ref text_b) = text_b_opt {
                    let (ck, cv) = block.attn2.keys_values(bs, text_b)?;
                    let pk = persist_tensor(bs, &ck)?;
                    let pv = persist_tensor(bs, &cv)?;
                    if let Some(ref mut vec) = made_cross_kv {
                        vec.push((pk.clone(), pv.clone()));
                    }
                    (pk, pv)
                } else {
                    let cached = cached_static.expect("static prompt KV cache present");
                    let (k, v) = &cached.cross_kv[block_idx];
                    (k.clone(), v.clone())
                };
                let y_cross = cross_attn.forward(
                    bs,
                    &q_cross,
                    &ck,
                    &cv,
                    AttnSpec::new().with_ulysses(UlyssesMode::Disabled),
                )?;
                let attn2_out = block.attn2.out_proj(bs, &y_cross)?;
                nn::add_in_place(bs, &mut x, &attn2_out)?;

                // Modulated GELU(tanh) FFN (fused AdaLN + GELU(tanh) prologues on quantized lanes).
                let ff = block.ffn_proj.forward_with_prologue(
                    bs,
                    &x,
                    LinearPrologue::AdaLnLayerNorm {
                        shift: &c_shift,
                        scale: &c_scale,
                        eps: block.norm3.eps,
                    },
                )?;
                let ff = block
                    .ffn_out
                    .forward_with_prologue(bs, &ff, LinearPrologue::GeluTanh)?;
                nn::gate_residual_in_place(bs, &mut x, &ff, Some(&c_gate))?;
                Ok(())
            })
        })?;

        if let Some(cross_kv) = made_cross_kv {
            let (out_shift, out_scale) = self.shared.with_pinned(ctx, |shared| {
                ctx.scope(|s| {
                    let mut out_mod = nn::cat(s, &[&temb, &temb], 1)?;
                    let table = nn::to_dtype(s, shared.scale_shift_table.as_tensor(), dtype)?;
                    nn::add_in_place(s, &mut out_mod, &table)?;
                    let chunks = out_mod.chunk(2, 1)?;
                    Ok((
                        persist_tensor(s, &nn::contiguous(s, &chunks[0])?.view([1, dim])?)?,
                        persist_tensor(s, &nn::contiguous(s, &chunks[1])?.view([1, dim])?)?,
                    ))
                })
            })?;
            ring.static_prompt_kv = Some(StaticPromptKvCache {
                batch,
                dtype,
                temb: temb.clone(),
                projected: projected.clone(),
                out_shift,
                out_scale,
                cross_kv,
                block_mods: Vec::new(),
            });
        }

        ring.keep(made);

        // 4. Final output modulation, unpatchify, and one-step denoising (noise - velocity).
        let out_channels = self.config.out_channels;
        self.shared.with_pinned(ctx, |shared| {
            ctx.scoped_out([batch, out_channels, lh, lw], dtype, |s, out| {
                let mut out_mod = nn::cat(s, &[&temb, &temb], 1)?;
                let table = nn::to_dtype(s, shared.scale_shift_table.as_tensor(), dtype)?;
                nn::add_in_place(s, &mut out_mod, &table)?;
                let chunks = out_mod.chunk(2, 1)?;
                let shift = nn::contiguous(s, &chunks[0])?.view([1, dim])?;
                let scale = nn::contiguous(s, &chunks[1])?.view([1, dim])?;

                let h_out = shared.norm_out.forward_adaln(s, &x, &shift, &scale)?;
                let proj = shared.proj_out.forward(s, &h_out)?;
                let unpatched = proj
                    .view([batch, ph, pw, patch_h, patch_w, out_channels])?
                    .permute(&[0, 5, 1, 3, 2, 4])?;
                let velocity =
                    nn::contiguous(s, &unpatched)?.view([batch, out_channels, lh, lw])?;

                // One-step rectified flow at t = 1000.0 (sigma = 1.0): latent = noise - velocity.
                let noise_cast = nn::to_dtype(s, noise, dtype)?;
                nn::copy_into(s, &nn::contiguous(s, &noise_cast)?, out)?;
                nn::euler_step_in_place(s, out, &velocity, -1.0)
            })
            .map(|t| t.with_layout(Layout::Nchw))
        })
    }

    /// Run one-step distilled `WanVSR` inference for a single keyframe using a reusable
    /// [`WanKeyframeCache`] (persistent static prompt KV across streams, fixed-VA ring slots with
    /// zero per-keyframe `cuMemAlloc` churn, and per-ring-depth `StepGraph` CUDA graph
    /// capture/replay).
    pub fn keyframe_cached(
        &mut self,
        ctx: &mut StepCtx,
        upsampled: &Tensor,
        noise: &Tensor,
        cache: &mut WanKeyframeCache,
    ) -> Result<Tensor> {
        upsampled.validate_live()?;
        noise.validate_live()?;
        if upsampled.ndim() != 4 || noise.ndim() != 4 {
            return Err(Error::Config(format!(
                "WanVsr::keyframe_cached expects 4D upsampled and noise tensors, got upsampled={:?}, noise={:?}",
                upsampled.shape(),
                noise.shape()
            )));
        }
        let (batch, c_img, h_img, w_img) = (
            upsampled.dim(0)?,
            upsampled.dim(1)?,
            upsampled.dim(2)?,
            upsampled.dim(3)?,
        );
        let (bn, c_noise, lh, lw) = (noise.dim(0)?, noise.dim(1)?, noise.dim(2)?, noise.dim(3)?);
        if batch == 0 || bn != batch {
            return Err(Error::Config(format!(
                "WanVsr::keyframe_cached batch mismatch: upsampled={batch}, noise={bn}"
            )));
        }
        if c_img != 3 {
            return Err(Error::Config(format!(
                "WanVsr::keyframe_cached upsampled must have 3 RGB channels, got {c_img}"
            )));
        }
        if c_noise != self.config.in_channels {
            return Err(Error::Config(format!(
                "WanVsr::keyframe_cached noise channels {c_noise} != configured {}",
                self.config.in_channels
            )));
        }
        if h_img == 0
            || w_img == 0
            || !h_img.is_multiple_of(WAN_LQ_UNSHUFFLE_FACTOR)
            || !w_img.is_multiple_of(WAN_LQ_UNSHUFFLE_FACTOR)
        {
            return Err(Error::Config(format!(
                "WanVsr::keyframe_cached upsampled spatial size ({h_img}, {w_img}) must be positive multiples of {WAN_LQ_UNSHUFFLE_FACTOR}"
            )));
        }
        if lh != h_img / WAN_LQ_UNSHUFFLE_FACTOR || lw != w_img / WAN_LQ_UNSHUFFLE_FACTOR {
            return Err(Error::Config(format!(
                "WanVsr::keyframe_cached noise spatial size ({lh}, {lw}) != upsampled/{WAN_LQ_UNSHUFFLE_FACTOR} ({}, {})",
                h_img / WAN_LQ_UNSHUFFLE_FACTOR,
                w_img / WAN_LQ_UNSHUFFLE_FACTOR
            )));
        }
        let [_, patch_h, patch_w] = self.config.patch_size;
        if !lh.is_multiple_of(patch_h) || !lw.is_multiple_of(patch_w) {
            return Err(Error::Config(format!(
                "WanVsr::keyframe_cached latent spatial size ({lh}, {lw}) must be divisible by patch_size ({patch_h}, {patch_w})"
            )));
        }
        let ph = lh / patch_h;
        let pw = lw / patch_w;
        let seq_len = ph
            .checked_mul(pw)
            .ok_or_else(|| Error::Config("WanVsr::keyframe_cached ph * pw overflow".into()))?;
        let dtype = upsampled.dtype();
        let dim = self.config.dim;

        let storage_mode = select_wan_kv_ring_storage_mode(
            &self.config,
            cache.context,
            batch,
            ph,
            pw,
            dtype,
            ctx.engine().vram_budget_bytes(),
        );
        let geom_key = WanKeyframeGeomKey {
            batch,
            ph,
            pw,
            dtype,
            storage_mode,
        };
        let (f, prev_count, k_frames, q_rel) = {
            let existing = cache.state.as_ref().filter(|st| st.key == geom_key);
            let f = existing.map_or(0, |st| st.count);
            let prev_ids: &[usize] = existing.map_or(&[], |st| st.prev_frame_ids.as_slice());
            let origin =
                f.saturating_sub(self.config.temporal_rope_training_frames.saturating_sub(1));
            let q_rel = f.checked_sub(origin).ok_or_else(|| {
                Error::Config(format!(
                    "WanVsr::keyframe_cached temporal RoPE underflow: frame={f} < origin={origin}"
                ))
            })?;
            let mut k_frames: Vec<usize> = Vec::with_capacity(prev_ids.len() + 1);
            for &prev_f in prev_ids {
                let rel = prev_f.checked_sub(origin).ok_or_else(|| {
                    Error::Config(format!(
                        "WanVsr::keyframe_cached temporal RoPE underflow: prev={prev_f} < origin={origin}"
                    ))
                })?;
                k_frames.push(rel);
            }
            k_frames.push(q_rel);
            (f, prev_ids.len(), k_frames, q_rel)
        };
        let _ = f;
        let num_slots = prev_count + 1;
        cache.ensure_state(ctx, &self.config, geom_key, num_slots, q_rel, &k_frames)?;

        // 1. Ensure static prompt KV, per-block static AdaLN modulations, and final output
        //    modulations exist for `(batch, dtype)` ONCE so even keyframe 0 of the first run
        //    warms up `StepGraph` directly instead of taking an un-graphed eager fallback pass.
        let has_static_prompt = cache.static_prompt.as_ref().is_some_and(|c| {
            c.batch == batch
                && c.dtype == dtype
                && c.cross_kv.len() == self.config.num_layers
                && c.block_mods.len() == self.config.num_layers
        });
        if !has_static_prompt {
            let (temb, projected, text_b, out_shift, out_scale) =
                self.shared.with_pinned(ctx, |shared| {
                    ctx.scope(|s| {
                        let prompt_cast =
                            nn::to_dtype(s, shared.prompt_embeds.as_tensor(), dtype)?;
                        let (temb_s, proj_s, text_1) = shared.condition_embedder.forward(
                            s,
                            &prompt_cast,
                            self.config.fixed_timestep,
                        )?;
                        let text_b = if batch == 1 {
                            text_1
                        } else {
                            let reps: Vec<&Tensor> = vec![&text_1; batch];
                            nn::cat(s, &reps, 0)?
                        };
                        let mut out_mod = nn::cat(s, &[&temb_s, &temb_s], 1)?;
                        let out_table =
                            nn::to_dtype(s, shared.scale_shift_table.as_tensor(), dtype)?;
                        nn::add_in_place(s, &mut out_mod, &out_table)?;
                        let out_chunks = out_mod.chunk(2, 1)?;
                        let out_shift = persist_tensor(
                            s,
                            &nn::contiguous(s, &out_chunks[0])?.view([1, dim])?,
                        )?;
                        let out_scale = persist_tensor(
                            s,
                            &nn::contiguous(s, &out_chunks[1])?.view([1, dim])?,
                        )?;
                        Ok((
                            persist_tensor(s, &temb_s)?,
                            persist_tensor(s, &proj_s)?,
                            persist_tensor(s, &text_b)?,
                            out_shift,
                            out_scale,
                        ))
                    })
                })?;

            let mut made_cross_kv: Vec<(Tensor, Tensor)> =
                Vec::with_capacity(self.config.num_layers);
            let mut made_block_mods: Vec<[Tensor; 6]> =
                Vec::with_capacity(self.config.num_layers);
            self.blocks.for_each(ctx, None, |s, _block_idx, block| {
                s.scope(|bs| {
                    let (ck, cv) = block.attn2.keys_values(bs, &text_b)?;
                    made_cross_kv.push((persist_tensor(bs, &ck)?, persist_tensor(bs, &cv)?));

                    let mut mod6 = bs.alloc([1, 6, dim], dtype)?;
                    nn::copy_into(bs, &projected, &mut mod6)?;
                    let table = nn::to_dtype(bs, block.scale_shift_table.as_tensor(), dtype)?;
                    nn::add_in_place(bs, &mut mod6, &table)?;
                    let chunks = mod6.chunk(6, 1)?;
                    let persist_chunk = |idx: usize| -> Result<Tensor> {
                        let v = if chunks[idx].is_contiguous() {
                            chunks[idx].view([1, dim])?
                        } else {
                            nn::contiguous(bs, &chunks[idx])?.view([1, dim])?
                        };
                        persist_tensor(bs, &v)
                    };
                    made_block_mods.push([
                        persist_chunk(0)?,
                        persist_chunk(1)?,
                        persist_chunk(2)?,
                        persist_chunk(3)?,
                        persist_chunk(4)?,
                        persist_chunk(5)?,
                    ]);
                    Ok(())
                })
            })?;

            if let Some(ref mut st) = cache.state {
                for g in st.graphs.values_mut() {
                    g.invalidate_all();
                }
            }
            cache.static_prompt = Some(StaticPromptKvCache {
                batch,
                dtype,
                temb,
                projected,
                out_shift,
                out_scale,
                cross_kv: made_cross_kv,
                block_mods: made_block_mods,
            });
        }

        // 2. Encode patch_embedding + lq_proj -> fixed-VA `state.x` inside a bounded scratch scope
        //    so the scratch cursor entering `for_each_with_geometry` is invariant.
        self.shared.with_pinned(ctx, |shared| {
            ctx.scope(|s| {
                let noise_cast = nn::to_dtype(s, noise, dtype)?;
                let noise_5d =
                    nn::contiguous(s, &noise_cast)?.view([batch, c_noise, 1, lh, lw])?;
                let patched = shared.patch_embedding.forward(s, &noise_5d)?;
                let patched_tokens = nn::contiguous(
                    s,
                    &patched.view([batch, dim, seq_len])?.transpose(1, 2)?,
                )?;

                let (lq_tokens, lq_ph, lq_pw) = shared.lq_proj.forward(s, upsampled)?;
                if lq_ph != ph || lq_pw != pw {
                    return Err(Error::Config(format!(
                        "WanVsr::keyframe_cached lq_proj grid ({lq_ph}, {lq_pw}) != patch grid ({ph}, {pw})"
                    )));
                }
                let st = cache.state.as_mut().expect("WanKeyframeState ensured");
                nn::copy_into(s, &patched_tokens, &mut st.x)?;
                nn::add_in_place(s, &mut st.x, &lq_tokens)
            })
        })?;

        // 3. Update fixed-VA `q_rope` / `k_rope` tables in-place ONLY when temporal indices differ
        //    from what is already resident (zero RoPE CPU trig & zero H2D syncs on warm runs!).
        {
            let st = cache.state.as_mut().expect("WanKeyframeState ensured");
            let need_q = st.q_rope_frames.get(&num_slots).copied() != Some(q_rel);
            let need_k = st.k_rope_frames.get(&num_slots).map(Vec::as_slice)
                != Some(k_frames.as_slice());
            if need_q || need_k {
                ctx.scope(|s| {
                    if need_q {
                        let qr_tmp =
                            build_wan_rope_table(s, self.config.rope_spans, ph, pw, &[q_rel])?;
                        st.q_ropes
                            .get_mut(&num_slots)
                            .expect("q_rope ensured")
                            .copy_from(s, &qr_tmp)?;
                        st.q_rope_frames.insert(num_slots, q_rel);
                    }
                    if need_k {
                        let kr_tmp =
                            build_wan_rope_table(s, self.config.rope_spans, ph, pw, &k_frames)?;
                        st.k_ropes
                            .get_mut(&num_slots)
                            .expect("k_rope ensured")
                            .copy_from(s, &kr_tmp)?;
                        st.k_rope_frames.insert(num_slots, k_frames);
                    }
                    Ok(())
                })?;
            }
        }

        let eff_window = [
            self.config.window_size[0].min(ph),
            self.config.window_size[1].min(pw),
        ];
        let heads = self.config.num_heads;
        let head_dim = self.config.head_dim;
        let cross_attn = Attention::new(heads, head_dim);

        // 4. Streamed transformer blocks:
        //    - `GpuResident`: `StepGraph` over 100% fixed-VA persistent GPU ring slots.
        //    - `HostStreamed`: streams each block's ring `(K, V)` from host RAM directly into
        //      bounded per-block GPU scratch (`0 B` persistent GPU ring KV) and writes unrotated
        //      `(k_cur, v_cur)` straight to host RAM before applying RoPE.
        let blocks_res: Result<()> = {
            let static_prompt = cache
                .static_prompt
                .as_ref()
                .expect("static_prompt ensured above");
            let max_prev = cache.context.saturating_sub(1);
            let st = cache.state.as_mut().expect("WanKeyframeState ensured");
            let cross_kv = &static_prompt.cross_kv;
            let block_mods = &static_prompt.block_mods;
            let arena_id = ctx.scratch().arena_id();
            let geom = geometry_hash(&[
                (arena_id & 0xffff_ffff) as usize,
                (arena_id >> 32) as usize,
                ctx.scratch().capacity_bytes(),
                ctx.scratch().cursor(),
                batch,
                ph,
                pw,
                num_slots,
                dim,
                self.config.num_layers,
            ]);

            let write_slot = if prev_count < max_prev {
                prev_count
            } else {
                st.next_evict_slot
            };
            if storage_mode == WanKvRingStorageMode::HostStreamed
                && max_prev > 0
                && st.prev_host_slots.len() <= write_slot
            {
                st.prev_host_slots.resize_with(write_slot + 1, || {
                    vec![(Vec::new(), Vec::new()); self.config.num_layers]
                });
            }

            let state_x = &mut st.x;
            let prev_slots = &st.prev_slots;
            let cur_slot = &mut st.cur_slot;
            let prev_host_slots = &mut st.prev_host_slots;
            let q_rope = st.q_ropes.get(&num_slots).expect("q_rope ensured");
            let k_rope = st.k_ropes.get(&num_slots).expect("k_rope ensured");
            let graph = if storage_mode == WanKvRingStorageMode::GpuResident {
                Some(st.graphs.get_mut(&num_slots).expect("graph ensured"))
            } else {
                None
            };

            self.blocks
                .for_each_with_geometry(ctx, geom, graph, |s, block_idx, block| {
                    s.scope(|bs| {
                        let [ref shift, ref scale, ref gate, ref c_shift, ref c_scale, ref c_gate] =
                            block_mods[block_idx];

                        let h1 = block.norm1.forward_adaln(bs, state_x, shift, scale)?;
                        let (mut q, k_cur, v_cur) = block.attn1.qkv(bs, &h1)?;

                        let (mut k_all, v_all) = match storage_mode {
                            WanKvRingStorageMode::GpuResident => {
                                nn::copy_into(bs, &k_cur, &mut cur_slot[block_idx].0)?;
                                nn::copy_into(bs, &v_cur, &mut cur_slot[block_idx].1)?;
                                if prev_count == 0 {
                                    (k_cur, v_cur)
                                } else {
                                    let mut k_parts: Vec<&Tensor> = Vec::with_capacity(num_slots);
                                    let mut v_parts: Vec<&Tensor> = Vec::with_capacity(num_slots);
                                    for slot in prev_slots.iter().take(prev_count) {
                                        k_parts.push(&slot[block_idx].0);
                                        v_parts.push(&slot[block_idx].1);
                                    }
                                    k_parts.push(&k_cur);
                                    v_parts.push(&v_cur);
                                    (nn::cat(bs, &k_parts, 1)?, nn::cat(bs, &v_parts, 1)?)
                                }
                            }
                            WanKvRingStorageMode::HostStreamed => {
                                let (k_all, v_all) = if prev_count == 0 {
                                    (k_cur, v_cur)
                                } else if batch == 1 {
                                    let total_seq = num_slots.checked_mul(seq_len).ok_or_else(
                                        || {
                                            Error::Config(
                                                "WanVsr::keyframe_cached host-streamed seq overflow"
                                                    .into(),
                                            )
                                        },
                                    )?;
                                    let k_buf =
                                        bs.alloc([1, total_seq, heads, head_dim], dtype)?;
                                    let v_buf =
                                        bs.alloc([1, total_seq, heads, head_dim], dtype)?;
                                    for (slot_idx, slot) in
                                        prev_host_slots.iter().take(prev_count).enumerate()
                                    {
                                        let (ref hk, ref hv) = slot[block_idx];
                                        let mut kd =
                                            k_buf.narrow(1, slot_idx * seq_len, seq_len)?;
                                        let mut vd =
                                            v_buf.narrow(1, slot_idx * seq_len, seq_len)?;
                                        upload_raw_kv_bytes_into(bs, &mut kd, hk, dtype)?;
                                        upload_raw_kv_bytes_into(bs, &mut vd, hv, dtype)?;
                                    }
                                    let mut kd_cur =
                                        k_buf.narrow(1, prev_count * seq_len, seq_len)?;
                                    let mut vd_cur =
                                        v_buf.narrow(1, prev_count * seq_len, seq_len)?;
                                    nn::copy_into(bs, &k_cur, &mut kd_cur)?;
                                    nn::copy_into(bs, &v_cur, &mut vd_cur)?;
                                    (k_buf, v_buf)
                                } else {
                                    let mut uploaded: Vec<(Tensor, Tensor)> =
                                        Vec::with_capacity(prev_count);
                                    for slot in prev_host_slots.iter().take(prev_count) {
                                        let (ref hk, ref hv) = slot[block_idx];
                                        let mut kt =
                                            bs.alloc([batch, seq_len, heads, head_dim], dtype)?;
                                        let mut vt =
                                            bs.alloc([batch, seq_len, heads, head_dim], dtype)?;
                                        upload_raw_kv_bytes_into(bs, &mut kt, hk, dtype)?;
                                        upload_raw_kv_bytes_into(bs, &mut vt, hv, dtype)?;
                                        uploaded.push((kt, vt));
                                    }
                                    let mut k_parts: Vec<&Tensor> = Vec::with_capacity(num_slots);
                                    let mut v_parts: Vec<&Tensor> = Vec::with_capacity(num_slots);
                                    for (kt, vt) in &uploaded {
                                        k_parts.push(kt);
                                        v_parts.push(vt);
                                    }
                                    k_parts.push(&k_cur);
                                    v_parts.push(&v_cur);
                                    (nn::cat(bs, &k_parts, 1)?, nn::cat(bs, &v_parts, 1)?)
                                };

                                // Save unrotated current `(k, v)` to host RAM strictly AFTER
                                // reading `prev_host_slots[write_slot][block_idx]` and BEFORE
                                // `k_rope.apply_in_place` mutates `k_all`.
                                if max_prev > 0 {
                                    prev_host_slots[write_slot][block_idx] =
                                        (Vec::new(), Vec::new());
                                    let (k_src, v_src) = if prev_count == 0 {
                                        (k_all.clone(), v_all.clone())
                                    } else {
                                        (
                                            k_all.narrow(1, prev_count * seq_len, seq_len)?,
                                            v_all.narrow(1, prev_count * seq_len, seq_len)?,
                                        )
                                    };
                                    prev_host_slots[write_slot][block_idx] = (
                                        download_contiguous_kv_bytes(bs, &k_src)?,
                                        download_contiguous_kv_bytes(bs, &v_src)?,
                                    );
                                }
                                (k_all, v_all)
                            }
                        };

                        q_rope.apply_in_place(bs, &mut q, None)?;
                        k_rope.apply_in_place(bs, &mut k_all, None)?;

                        let y_self = window_attention(bs, &q, &k_all, &v_all, ph, pw, eff_window)?;
                        let attn1_out = block.attn1.out_proj(bs, &y_self)?;
                        nn::gate_residual_in_place(bs, state_x, &attn1_out, Some(gate))?;

                        let h2 = block.norm2.forward(bs, state_x)?;
                        let q_cross = block.attn2.query(bs, &h2)?;
                        let (ref ck, ref cv) = cross_kv[block_idx];
                        let y_cross = cross_attn.forward(
                            bs,
                            &q_cross,
                            ck,
                            cv,
                            AttnSpec::new().with_ulysses(UlyssesMode::Disabled),
                        )?;
                        let attn2_out = block.attn2.out_proj(bs, &y_cross)?;
                        nn::add_in_place(bs, state_x, &attn2_out)?;

                        let ff = block.ffn_proj.forward_with_prologue(
                            bs,
                            state_x,
                            LinearPrologue::AdaLnLayerNorm {
                                shift: c_shift,
                                scale: c_scale,
                                eps: block.norm3.eps,
                            },
                        )?;
                        let ff = block
                            .ffn_out
                            .forward_with_prologue(bs, &ff, LinearPrologue::GeluTanh)?;
                        nn::gate_residual_in_place(bs, state_x, &ff, Some(c_gate))?;
                        Ok(())
                    })
                })
        };
        if let Err(err) = blocks_res {
            if storage_mode == WanKvRingStorageMode::HostStreamed {
                cache.reset_stream();
            }
            return Err(err);
        }

        // 5. Advance ring buffer (async D2D copy of `cur_slot` -> next `prev_slots` entry).
        cache.advance_ring(ctx, &self.config, seq_len)?;

        // 6. Final output modulation (using precomputed `out_shift`/`out_scale`), unpatchify, and
        //    one-step denoising (`noise - velocity`).
        let out_channels = self.config.out_channels;
        let state_x = &cache.state.as_ref().expect("WanKeyframeState present").x;
        let static_prompt = cache
            .static_prompt
            .as_ref()
            .expect("static_prompt present");
        let out_shift = &static_prompt.out_shift;
        let out_scale = &static_prompt.out_scale;
        self.shared.with_pinned(ctx, |shared| {
            ctx.scoped_out([batch, out_channels, lh, lw], dtype, |s, out| {
                let h_out = shared.norm_out.forward_adaln(s, state_x, out_shift, out_scale)?;
                let proj = shared.proj_out.forward(s, &h_out)?;
                let unpatched = proj
                    .view([batch, ph, pw, patch_h, patch_w, out_channels])?
                    .permute(&[0, 5, 1, 3, 2, 4])?;
                let velocity =
                    nn::contiguous(s, &unpatched)?.view([batch, out_channels, lh, lw])?;

                let noise_cast = nn::to_dtype(s, noise, dtype)?;
                nn::copy_into(s, &nn::contiguous(s, &noise_cast)?, out)?;
                nn::euler_step_in_place(s, out, &velocity, -1.0)
            })
            .map(|t| t.with_layout(Layout::Nchw))
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use strassen::engine::Engine;
    use strassen::{QuantLane, SmArch};

    use super::*;

    #[test]
    fn wan_kv_ring_mode_selects_host_streamed_for_1344x768_4x_under_32gib_and_6gib() {
        let (gib, mib) = (1u64 << 30, 1u64 << 20);
        let cfg = WanVsrConfig::canonical();
        // 1344x768 -> 4x (5376x3072) -> lh=192, lw=336 -> ph=96, pw=168 (16,128 tokens):
        // 94.5 MiB -> 96 MiB VMM-aligned/tensor; 30x2x96 MiB = 5,760 MiB/slot; 4 slots = 22.5 GiB.
        assert_eq!(wan_keyframe_kv_slot_bytes(&cfg, 1, 96, 168, DType::Bf16), 30 * 2 * 96 * mib);
        assert_eq!(
            wan_keyframe_gpu_ring_bytes(&cfg, cfg.ring_keyframes, 1, 96, 168, DType::Bf16),
            4 * 30 * 2 * 96 * mib
        );
        assert_eq!(
            select_wan_kv_ring_storage_mode(&cfg, cfg.ring_keyframes, 1, 96, 168, DType::Bf16, 32 * gib),
            WanKvRingStorageMode::HostStreamed
        );
        assert_eq!(
            select_wan_kv_ring_storage_mode(&cfg, cfg.ring_keyframes, 1, 96, 168, DType::Bf16, 6 * gib),
            WanKvRingStorageMode::HostStreamed
        );
        assert_eq!(
            select_wan_kv_ring_storage_mode(&cfg, cfg.ring_keyframes, 1, 96, 168, DType::Bf16, 80 * gib),
            WanKvRingStorageMode::GpuResident
        );
        // 480x272 -> 1920x1088 (ph=34, pw=60): HostStreamed on 6 GiB, GpuResident on 24 GiB.
        assert_eq!(
            select_wan_kv_ring_storage_mode(&cfg, cfg.ring_keyframes, 1, 34, 60, DType::Bf16, 6 * gib),
            WanKvRingStorageMode::HostStreamed
        );
        assert_eq!(
            select_wan_kv_ring_storage_mode(&cfg, cfg.ring_keyframes, 1, 34, 60, DType::Bf16, 24 * gib),
            WanKvRingStorageMode::GpuResident
        );
    }

    #[test]
    fn wan_keyframe_cached_host_streamed_matches_gpu_resident_and_eager_across_ring_wrap() {
        let cfg = WanVsrConfig::tiny_test();
        let (h_img, w_img) = (64, 64);
        let (lh, lw) = (h_img / WAN_LQ_UNSHUFFLE_FACTOR, w_img / WAN_LQ_UNSHUFFLE_FACTOR);

        for dtype in [DType::F32, DType::Bf16] {
            let gpu_eng = Engine::cpu_with_vram_budget(SmArch::Sm89, 24 * (1u64 << 30));
            let tight_eng = Engine::cpu_with_vram_budget(SmArch::Sm89, 512);
            let load = |e: &Arc<Engine>| {
                WanVsr::load(&WeightLoader::synthetic_on(Arc::clone(e), QuantLane::Bf16, 77), &cfg)
                    .unwrap()
            };
            let (mut wan_gpu, mut wan_host, mut wan_eager) =
                (load(&gpu_eng), load(&tight_eng), load(&gpu_eng));
            let mut ctx_gpu = StepCtx::with_engine(Arc::clone(&gpu_eng), 8 * 1024 * 1024).unwrap();
            let mut ctx_host =
                StepCtx::with_engine(Arc::clone(&tight_eng), 8 * 1024 * 1024).unwrap();
            let mut ctx_eager =
                StepCtx::with_engine(Arc::clone(&gpu_eng), 8 * 1024 * 1024).unwrap();
            let mut cache_gpu = WanKeyframeCache::new(cfg.ring_keyframes, false).unwrap();
            let mut cache_host = WanKeyframeCache::new(cfg.ring_keyframes, true).unwrap();
            let mut ring_eager = wan_eager.new_ring().unwrap();

            for f in 0..6usize {
                ctx_gpu.begin_step();
                ctx_host.begin_step();
                ctx_eager.begin_step();
                let up_vals: Vec<f32> = (0..(3 * h_img * w_img))
                    .map(|i| (((i + f * 37) % 101) as f32) / 50.0 - 1.0)
                    .collect();
                let noise_vals: Vec<f32> = (0..(cfg.in_channels * lh * lw))
                    .map(|i| (((i * 13 + f * 29) % 89) as f32) / 44.0 - 1.0)
                    .collect();
                let mk = |c: &StepCtx| {
                    (
                        upload_f32_in_dtype(c, &up_vals, &[1, 3, h_img, w_img], dtype).unwrap(),
                        upload_f32_in_dtype(c, &noise_vals, &[1, cfg.in_channels, lh, lw], dtype)
                            .unwrap(),
                    )
                };
                let (up_g, n_g) = mk(&ctx_gpu);
                let (up_h, n_h) = mk(&ctx_host);
                let (up_e, n_e) = mk(&ctx_eager);

                let b_gpu = ctx_gpu
                    .scope_mut(|s| {
                        let out = wan_gpu.keyframe_cached(s, &up_g, &n_g, &mut cache_gpu)?;
                        s.to_host_bytes(&out)
                    })
                    .unwrap();
                let b_host = ctx_host
                    .scope_mut(|s| {
                        let out = wan_host.keyframe_cached(s, &up_h, &n_h, &mut cache_host)?;
                        s.to_host_bytes(&out)
                    })
                    .unwrap();
                let b_eager = ctx_eager
                    .scope_mut(|s| {
                        let out = wan_eager.keyframe(s, &up_e, &n_e, &mut ring_eager)?;
                        s.to_host_bytes(&out)
                    })
                    .unwrap();

                assert_eq!(cache_gpu.storage_mode(), Some(WanKvRingStorageMode::GpuResident));
                assert_eq!(cache_host.storage_mode(), Some(WanKvRingStorageMode::HostStreamed));
                assert_eq!(cache_host.persistent_gpu_kv_bytes(), 0);
                assert!(cache_gpu.persistent_gpu_kv_bytes() > 0);
                assert_eq!(ctx_host.scratch().cursor(), 0);
                assert_eq!(b_host, b_gpu, "HostStreamed != GpuResident on frame {f} ({dtype})");
                assert_eq!(b_host, b_eager, "HostStreamed != eager KvRingCache on frame {f} ({dtype})");
            }
            assert!(cache_host.host_ring_bytes() > 0);
            cache_host.release_host_ring();
            assert_eq!(cache_host.host_ring_bytes(), 0);
            assert_eq!(cache_host.count(), 0);
        }
    }
}
