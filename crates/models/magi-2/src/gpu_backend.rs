//! Real CUDA GPU backend (`RealMagi2GpuBackend`) and checkpoint converter (`RealMagi2Converter`)
//! for MAGI-2 (`cr-805` Phase 2B).
//!
//! Connects `magi_2::pipeline` (`Magi2GpuBackend`, `Magi2CheckpointConverter`) directly to:
//! - [`crate::convert::convert_magi2_checkpoint`] & [`crate::convert::Magi2CheckpointStore`]
//! - [`strassen::DitMoeGpuExecutor`] & [`strassen::ThreeTierWeightBank`]
//! - [`strassen_model::DitMoeResidencyPlan`] & [`strassen_model::plan_head_tiling`]
//! - [`platform::durable::DirectSlabReader`] (`io_uring` `O_DIRECT` Tier-2 streaming)
//!
//! Supports **all three MAGI-2 variants** (`Preview114B`, `Refiner7B`, `Flagship482B`) across
//! **both single-GPU (`gpus == 1`, including `--vram-cap-gib 6`) and multi-GPU (`gpus == 2, 4, 8`
//! via Ulysses SP + Head-EP)** in one unified `#![forbid(unsafe_code)]` runtime.

#![forbid(unsafe_code)]

use std::fmt;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use strassen::{DitAttentionBackend, Engine};

use crate::config::{
    LocalWindowAttnConfig, Magi2Config, Magi2Error, Magi2Variant, NUM_MODALITY, Result,
};
use crate::convert::{Magi2ConvertOptions, Magi2QuantTarget, convert_magi2_checkpoint};
use crate::dit::refiner_3d_block_window_visible;
use crate::pipeline::{
    Magi2CheckpointConverter, Magi2ConvertReport, Magi2ConvertRequest, Magi2DistTopology,
    Magi2GpuBackend, Magi2KernelParityItem, Magi2LoadedModelInfo, Magi2QuantFormat, Magi2StepInput,
    Magi2StepOutput,
};
use crate::NonCommercialAttestation;

// ============================================================================
// Real Checkpoint Converter (`Magi2CheckpointConverter` -> `convert.rs`)
// ============================================================================

/// Production checkpoint converter translating [`Magi2ConvertRequest`] to
/// [`convert_magi2_checkpoint`] (`cozytensors/2` with 4 KiB-aligned paired routed slabs).
#[derive(Debug, Clone, Copy, Default)]
pub struct RealMagi2Converter;

/// Map CLI [`Magi2QuantFormat`] to canonical `cozytensors/2` [`Magi2QuantTarget`].
#[inline]
pub const fn quant_format_to_target(quant: Magi2QuantFormat) -> Magi2QuantTarget {
    match quant {
        Magi2QuantFormat::Nvfp4 => Magi2QuantTarget::NvFp4,
        Magi2QuantFormat::W4a8 => Magi2QuantTarget::W4a8ConvRot,
        Magi2QuantFormat::Int8 => Magi2QuantTarget::Int8ConvRot,
        Magi2QuantFormat::Bf16 => Magi2QuantTarget::Bf16,
        Magi2QuantFormat::Int4 => Magi2QuantTarget::Int4ConvRot,
    }
}

impl Magi2CheckpointConverter for RealMagi2Converter {
    fn converter_name(&self) -> &'static str {
        "real-magi2-cozytensors-v2-converter"
    }

    fn convert(&self, req: &Magi2ConvertRequest) -> Result<Magi2ConvertReport> {
        let t0 = Instant::now();
        let cfg = match req.variant {
            Magi2Variant::Preview114B => Magi2Config::preview_114b(),
            Magi2Variant::Refiner7B => Magi2Config::refiner_7b(),
            Magi2Variant::Flagship482B => Magi2Config::flagship_482b(),
        };
        let target = quant_format_to_target(req.quant);
        let mut opts = Magi2ConvertOptions::new(cfg, target);
        opts.rest_target = quant_format_to_target(req.rest);
        opts.attestation = req.attestation.clone();
        opts.delete_source_shards = req.delete_source_shards;

        let report = convert_magi2_checkpoint(&req.input_dir, &req.output_path, opts)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(Magi2ConvertReport {
            variant: report.variant,
            arch: report.arch,
            quant: req.quant,
            input_dir: req.input_dir.clone(),
            output_path: report.output_path,
            total_tensors: report.non_routed_tensor_count + report.routed_slab_count * 2,
            routed_slabs: report.routed_slab_count,
            output_bytes: report.output_bytes,
            deleted_shards: report.deleted_source_shards.len(),
            elapsed_ms,
        })
    }
}

// ============================================================================
// Pure-Rust Layout, Sharding & Refiner 3D Block-Window Planners
// ============================================================================

/// Balanced contiguous shard range matching `UlyssesPlan::seq_offset(rank)..seq_offset(rank)+seq_count(rank)`.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
#[inline]
pub(crate) fn balanced_shard_range(total: usize, rank: usize, world_size: usize) -> Range<usize> {
    if world_size == 0 || rank >= world_size || total == 0 {
        return 0..0;
    }
    let base = total / world_size;
    let rem = total % world_size;
    let start = rank * base + rank.min(rem);
    let count = base + usize::from(rank < rem);
    start..(start + count)
}

/// Contiguous rank slice of one `[Video | Audio | Text]` branch sequence.
///
/// Because global branch rows are ordered `(Video, Audio, Text)`, any contiguous shard `[start..end)`
/// preserves the exact `(Video, Audio, Text)` modality grouping with zero row permutation.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BranchShardPlan {
    pub global_total: usize,
    pub global_range: Range<usize>,
    pub local_len: usize,
    pub video_global: Range<usize>,
    pub audio_global: Range<usize>,
    pub text_global: Range<usize>,
    pub modality_sizes: [usize; NUM_MODALITY],
}

#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(crate) fn plan_branch_shard(
    video_tokens: usize,
    audio_tokens: usize,
    text_tokens: usize,
    rank: usize,
    world_size: usize,
) -> BranchShardPlan {
    let global_total = video_tokens + audio_tokens + text_tokens;
    let global_range = balanced_shard_range(global_total, rank, world_size);
    let s = global_range.start;
    let e = global_range.end;

    let intersect = |lo: usize, hi: usize| -> Range<usize> {
        let a = s.max(lo);
        let b = e.min(hi);
        if a < b { (a - lo)..(b - lo) } else { 0..0 }
    };

    let video_global = intersect(0, video_tokens);
    let audio_global = intersect(video_tokens, video_tokens + audio_tokens);
    let text_global = intersect(video_tokens + audio_tokens, global_total);
    let modality_sizes = [video_global.len(), audio_global.len(), text_global.len()];

    BranchShardPlan {
        global_total,
        global_range,
        local_len: e.saturating_sub(s),
        video_global,
        audio_global,
        text_global,
        modality_sizes,
    }
}

/// Transpose channel-first video latents `[C, T, H, W]` into token-first `[T*H*W, C]`.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(crate) fn video_ncthw_to_tokens_f32(ncthw: &[f32], shape: [usize; 4]) -> Result<Vec<f32>> {
    let [c, t, h, w] = shape;
    let n = t * h * w;
    if ncthw.len() != c * n {
        return Err(Magi2Error::Shape(format!(
            "video_ncthw_to_tokens_f32 len {} != {c}*{t}*{h}*{w}",
            ncthw.len()
        )));
    }
    let mut out = vec![0.0_f32; n * c];
    for ch in 0..c {
        let plane = &ncthw[ch * n..(ch + 1) * n];
        for tok in 0..n {
            out[tok * c + ch] = plane[tok];
        }
    }
    Ok(out)
}

/// Transpose token-first video latents `[T*H*W, C]` back to channel-first `[C, T, H, W]`.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(crate) fn video_tokens_to_ncthw_f32(tokens: &[f32], shape: [usize; 4]) -> Result<Vec<f32>> {
    let [c, t, h, w] = shape;
    let n = t * h * w;
    if tokens.len() != n * c {
        return Err(Magi2Error::Shape(format!(
            "video_tokens_to_ncthw_f32 len {} != {t}*{h}*{w}*{c}",
            tokens.len()
        )));
    }
    let mut out = vec![0.0_f32; c * n];
    for tok in 0..n {
        let row = &tokens[tok * c..(tok + 1) * c];
        for ch in 0..c {
            out[ch * n + tok] = row[ch];
        }
    }
    Ok(out)
}

/// Precomputed 3D local block-window permutation and neighbor table for Refiner 7B.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) struct RefinerBlockWindowPlan {
    /// Length `video_tokens`: maps block-ordered index -> original `[T, H, W]` video token index.
    pub block_to_raster: Vec<usize>,
    /// Length `video_tokens`: maps original `[T, H, W]` video token index -> block-ordered index.
    #[allow(dead_code)]
    pub raster_to_block: Vec<usize>,
    pub block_q_starts: Vec<usize>,
    pub block_q_counts: Vec<usize>,
    /// For each 3D block: indices in block-ordered `[Video | Text]` that are visible keys/values.
    pub block_kv_indices: Vec<Vec<i32>>,
    pub text_q_start: usize,
    pub text_q_count: usize,
}

#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(crate) fn build_refiner_block_window_plan(
    grid: [usize; 3],
    text_len: usize,
    lw: &LocalWindowAttnConfig,
) -> RefinerBlockWindowPlan {
    let [t_len, h_len, w_len] = grid;
    let bt = lw.block_t_size.max(1);
    let bs = lw.block_size.max(1);
    let n_bt = t_len.div_ceil(bt);
    let n_bh = h_len.div_ceil(bs);
    let n_bw = w_len.div_ceil(bs);
    let video_tokens = t_len * h_len * w_len;

    let mut block_to_raster = Vec::with_capacity(video_tokens);
    let mut raster_to_block = vec![0usize; video_tokens];
    let mut block_coords: Vec<[usize; 3]> = Vec::new();
    let mut block_q_starts: Vec<usize> = Vec::new();
    let mut block_q_counts: Vec<usize> = Vec::new();

    for bti in 0..n_bt {
        let t0 = bti * bt;
        let t1 = (t0 + bt).min(t_len);
        for bhi in 0..n_bh {
            let h0 = bhi * bs;
            let h1 = (h0 + bs).min(h_len);
            for bwi in 0..n_bw {
                let w0 = bwi * bs;
                let w1 = (w0 + bs).min(w_len);
                let start = block_to_raster.len();
                for ti in t0..t1 {
                    for hi in h0..h1 {
                        for wi in w0..w1 {
                            let raster = (ti * h_len + hi) * w_len + wi;
                            let pos = block_to_raster.len();
                            block_to_raster.push(raster);
                            raster_to_block[raster] = pos;
                        }
                    }
                }
                let count = block_to_raster.len() - start;
                if count > 0 {
                    block_coords.push([t0, h0, w0]);
                    block_q_starts.push(start);
                    block_q_counts.push(count);
                }
            }
        }
    }

    let num_blocks = block_coords.len();
    let mut block_kv_indices = Vec::with_capacity(num_blocks);
    for bi in 0..num_blocks {
        let mut kv = Vec::new();
        for bj in 0..num_blocks {
            if refiner_3d_block_window_visible(block_coords[bi], block_coords[bj], lw) {
                let st = block_q_starts[bj];
                let cnt = block_q_counts[bj];
                for pos in st..(st + cnt) {
                    kv.push(pos as i32);
                }
            }
        }
        // Video queries also attend globally to all text tokens.
        for ti in 0..text_len {
            kv.push((video_tokens + ti) as i32);
        }
        block_kv_indices.push(kv);
    }

    RefinerBlockWindowPlan {
        block_to_raster,
        raster_to_block,
        block_q_starts,
        block_q_counts,
        block_kv_indices,
        text_q_start: video_tokens,
        text_q_count: text_len,
    }
}

// ============================================================================
// Backend Configuration & Public Handle (`RealMagi2GpuBackend`)
// ============================================================================

/// Runtime options for [`RealMagi2GpuBackend`].
#[derive(Clone, Default)]
pub struct RealMagi2GpuConfig {
    /// Explicit per-SM kernel sidecar path (`./libstrassen_kernels_sm{arch}.so`).
    pub sidecar_path: Option<PathBuf>,
    /// Attention kernel backend (`FlashBf16Lse` default, `SageInt8Dense`, or `SageFp8Dense`).
    pub attention_backend: DitAttentionBackend,
    /// Optional BYO non-commercial attestation (required for `Flagship482B`).
    pub attestation: Option<NonCommercialAttestation>,
    /// Optional pre-initialized rank-0 CUDA [`Engine`] (shared with VAE / text encoder).
    pub rank0_engine: Option<Arc<Engine>>,
    /// Optional override for node-wide Tier-1 pinned host RAM weight budget (bytes).
    pub host_pinned_budget_bytes: Option<u64>,
    /// On one card: writes the state before the layers (`state_in.bin`), after each layer
    /// (`state_LL.bin`, bf16) and each token's experts (`experts_LL.bin`, i32, head after head).
    pub states_dir: Option<PathBuf>,
}

impl fmt::Debug for RealMagi2GpuConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RealMagi2GpuConfig")
            .field("sidecar_path", &self.sidecar_path)
            .field("attention_backend", &self.attention_backend)
            .field("has_attestation", &self.attestation.is_some())
            .field("has_rank0_engine", &self.rank0_engine.is_some())
            .field("host_pinned_budget_bytes", &self.host_pinned_budget_bytes)
            .finish()
    }
}

/// Real CUDA GPU backend implementing [`Magi2GpuBackend`] across single-GPU (`gpus == 1`,
/// including `--vram-cap-gib 6`) and multi-GPU (`gpus == 2, 4, 8` via Ulysses SP + Head-EP).
pub struct RealMagi2GpuBackend {
    config: RealMagi2GpuConfig,
    peak_vram_mib: f64,
    #[cfg(feature = "cuda")]
    session: std::sync::Mutex<Option<cuda_impl::LoadedModelSession>>,
}

impl RealMagi2GpuBackend {
    /// Create a new real GPU backend with the supplied configuration.
    pub fn new(config: RealMagi2GpuConfig) -> Self {
        Self {
            config,
            peak_vram_mib: 0.0,
            #[cfg(feature = "cuda")]
            session: std::sync::Mutex::new(None),
        }
    }

    /// Access the backend configuration.
    pub fn config(&self) -> &RealMagi2GpuConfig {
        &self.config
    }
}

impl Magi2GpuBackend for RealMagi2GpuBackend {
    fn backend_name(&self) -> &'static str {
        #[cfg(feature = "cuda")]
        {
            "real-magi2-dit-moe-cuda"
        }
        #[cfg(not(feature = "cuda"))]
        {
            "real-magi2-dit-moe-cuda (cuda feature disabled)"
        }
    }

    fn load_model(
        &mut self,
        variant: Magi2Variant,
        config: &Magi2Config,
        checkpoint: &Path,
        topology: &Magi2DistTopology,
        vram_cap_bytes: Option<u64>,
    ) -> Result<Magi2LoadedModelInfo> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (variant, config, checkpoint, topology, vram_cap_bytes);
            Err(Magi2Error::Runtime(
                "RealMagi2GpuBackend requires --features cuda".into(),
            ))
        }
        #[cfg(feature = "cuda")]
        {
            // Drop any previously loaded model cleanly (e.g. Preview -> Stage-2 Refiner handoff)
            // so VRAM, pinned host memory, and NCCL communicators are released before loading.
            let slot = self
                .session
                .get_mut()
                .map_err(|_| Magi2Error::Runtime("MAGI-2 GPU session lock poisoned".into()))?;
            *slot = None;
            let (session, info) = cuda_impl::LoadedModelSession::load(
                &self.config,
                variant,
                config,
                checkpoint,
                topology,
                vram_cap_bytes,
            )?;
            self.peak_vram_mib = self.peak_vram_mib.max(info.resident_vram_mib);
            *slot = Some(session);
            Ok(info)
        }
    }

    fn denoise_step(&mut self, input: &Magi2StepInput<'_>) -> Result<Magi2StepOutput> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = input;
            Err(Magi2Error::Runtime(
                "RealMagi2GpuBackend requires --features cuda".into(),
            ))
        }
        #[cfg(feature = "cuda")]
        {
            let slot = self
                .session
                .get_mut()
                .map_err(|_| Magi2Error::Runtime("MAGI-2 GPU session lock poisoned".into()))?;
            let session = slot.as_mut().ok_or_else(|| {
                Magi2Error::Runtime("RealMagi2GpuBackend::denoise_step called before load_model".into())
            })?;
            let out = session.denoise_step(input)?;
            self.peak_vram_mib = self.peak_vram_mib.max(out.peak_vram_mib);
            Ok(out)
        }
    }

    fn run_extra_kernel_parity(&self, device: i32) -> Result<Vec<Magi2KernelParityItem>> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = device;
            Ok(Vec::new())
        }
        #[cfg(feature = "cuda")]
        {
            cuda_impl::run_dit_moe_kernel_parity(&self.config, device)
        }
    }

    fn unload_model(&mut self) {
        #[cfg(feature = "cuda")]
        if let Ok(mut guard) = self.session.lock() {
            *guard = None;
        }
    }

    fn peak_vram_mib(&self) -> f64 {
        self.peak_vram_mib
    }
}

// ============================================================================
// CUDA Execution Engine (`#[cfg(feature = "cuda")]`)
// ============================================================================

#[cfg(feature = "cuda")]
mod cuda_impl {
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Barrier, mpsc};
    use std::thread::{self, JoinHandle};
    use std::time::Instant;

    use cozytensors::format::Dtype;
    use platform::contain::host_memory;
    use platform::durable::DirectSlabReader;
    use strassen::engine::{EngineConfig, NcclProcessRankComm, NcclUniqueId, nccl_generate_unique_id};
    use strassen::exec::dit_moe_kernels::{bf16_to_f32, f32_to_bf16_rn};
    use strassen::{
        DitAttentionBackend, DitAttentionConfig, DitGpuBuf, DitMoeGpuExecutor, DitQuantFormat,
        DitStepMetrics, Engine, MoeExpertSlabBatch, MoeExpertSlabLayout, MoeHeadConfig,
        QuantMatrixSlabLayout, SlabWeightHandle, ThreeTierWeightBank,
    };
    use strassen_model::{
        DitMoeParallelRank, DitMoeResidencyBudget, DitMoeResidencyPlan, DitMoeTierPlan,
        ExpertSlabLocation, per_rank_host_budget,
    };

    use super::{
        BranchShardPlan, RealMagi2GpuConfig, RefinerBlockWindowPlan,
        build_refiner_block_window_plan, plan_branch_shard, video_ncthw_to_tokens_f32,
        video_tokens_to_ncthw_f32,
    };
    use crate::config::{
        Magi2Config, Magi2Error, Magi2Variant, MhcStyle, NUM_MODALITY, Result, SwiGlu7Layout,
    };
    use crate::context::build_step_time_features;
    use crate::convert::{
        ExpertSlabLayout, MAGI2_COMPONENT_NAME, Magi2CheckpointStore, Magi2LoadedTensor,
        SlabMatrixLayout, tile_nvfp4_cublas_128x4,
    };
    use crate::dit::MAGI2_NORM_EPS;
    use crate::pipeline::{
        Magi2DistTopology, Magi2KernelParityItem, Magi2LoadedModelInfo, Magi2StepInput,
        Magi2StepOutput, merge_cfg_step_velocities,
    };
    use crate::rope::{
        FourierRope, MagiClock, ReferenceCoordSpecs, build_grid_coords_3axis,
        build_multimodal_coords,
    };
    use crate::sampler::{MagCacheConfig, MagCacheController, MagCacheDecision};

    const SLAB_PACK_ALIGN: usize = 256;
    static NCCL_GEN_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn map_strassen(e: strassen::Error) -> Magi2Error {
        Magi2Error::Runtime(format!("strassen CUDA error: {e}"))
    }

    fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn le_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn f32_to_bf16_le_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_bf16_rn(v).to_le_bytes());
        }
        out
    }

    fn i32_to_le_bytes(vals: &[i32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Query conservative node-wide pinned host RAM budget available for Tier-1 weight slabs.
    fn compute_node_pinned_host_budget(override_bytes: Option<u64>) -> u64 {
        if let Some(b) = override_bytes {
            return b;
        }
        let hm = host_memory::read();
        let room = hm.room();
        if room <= 0 {
            return 0;
        }
        // Leave >= 8 GiB or 25% of live host room unpinned for OS, VAE, and scratch buffers.
        let room_u64 = room as u64;
        let reserve = (room_u64 / 4).max(8 * 1024 * 1024 * 1024);
        room_u64.saturating_sub(reserve)
    }

    // ------------------------------------------------------------------------
    // Slab Packing Helpers (Non-Routed Layer Slabs & Routed Expert Slabs)
    // ------------------------------------------------------------------------

    struct SlabPacker {
        buf: Vec<u8>,
    }

    impl SlabPacker {
        fn new() -> Self {
            Self { buf: Vec::new() }
        }

        fn push_aligned(&mut self, bytes: &[u8]) -> usize {
            let off = self.buf.len().next_multiple_of(SLAB_PACK_ALIGN);
            if off > self.buf.len() {
                self.buf.resize(off, 0);
            }
            self.buf.extend_from_slice(bytes);
            off
        }

        fn finish(mut self) -> Vec<u8> {
            let len = self.buf.len().max(SLAB_PACK_ALIGN).next_multiple_of(SLAB_PACK_ALIGN);
            self.buf.resize(len, 0);
            self.buf
        }
    }

    fn tensor_exists(store: &Magi2CheckpointStore, key: &str) -> bool {
        store.header().tensor(MAGI2_COMPONENT_NAME, key).is_some()
    }

    fn read_first_existing(store: &Magi2CheckpointStore, keys: &[String]) -> Result<Magi2LoadedTensor> {
        for k in keys {
            if tensor_exists(store, k) {
                return store.read_non_routed_tensor(k);
            }
        }
        Err(Magi2Error::Convert(format!(
            "checkpoint missing all candidate keys: {keys:?}"
        )))
    }

    fn read_f32_first_existing(store: &Magi2CheckpointStore, keys: &[String]) -> Result<Vec<f32>> {
        read_first_existing(store, keys)?.decode_f32()
    }

    /// Pack a `[num_slices * slice_len]` F32 norm weight into BF16 slices inside `packer`.
    fn pack_norm_bf16_slices(
        packer: &mut SlabPacker,
        vals_f32: &[f32],
        dim: usize,
        expected_slices: usize,
    ) -> Result<Vec<usize>> {
        if dim == 0 || !vals_f32.len().is_multiple_of(dim) {
            return Err(Magi2Error::Shape(format!(
                "norm weight len {} not divisible by dim {dim}",
                vals_f32.len()
            )));
        }
        let actual_slices = vals_f32.len() / dim;
        if actual_slices != 1 && actual_slices != expected_slices {
            return Err(Magi2Error::Shape(format!(
                "norm weight has {actual_slices} slices, expected 1 or {expected_slices}"
            )));
        }
        let mut offs = Vec::with_capacity(actual_slices);
        for s in 0..actual_slices {
            let bf16 = f32_to_bf16_le_bytes(&vals_f32[s * dim..(s + 1) * dim]);
            offs.push(packer.push_aligned(&bf16));
        }
        Ok(offs)
    }

    /// Pack a `[num_slices * slice_len]` F32 norm weight into F32 slices inside `packer`.
    fn pack_norm_f32_slices(
        packer: &mut SlabPacker,
        vals_f32: &[f32],
        dim: usize,
    ) -> Result<Vec<usize>> {
        if dim == 0 || !vals_f32.len().is_multiple_of(dim) {
            return Err(Magi2Error::Shape(format!(
                "F32 norm weight len {} not divisible by dim {dim}",
                vals_f32.len()
            )));
        }
        let slices = vals_f32.len() / dim;
        let mut offs = Vec::with_capacity(slices);
        for s in 0..slices {
            offs.push(packer.push_aligned(&f32_to_le_bytes(&vals_f32[s * dim..(s + 1) * dim])));
        }
        Ok(offs)
    }

    /// Pack a 2D plain or quantized `Magi2LoadedTensor` of shape `[num_slices * out_per_slice, in_features]`
    /// into `num_slices` independent [`QuantMatrixSlabLayout`] entries inside `packer`.
    ///
    /// For `nvfp4`, automatically tiles each modality slice's canonical `row_major` scales into
    /// cuBLASLt `cublas_128x4` order once at load time (`scale_is_row_major = false`).
    fn pack_quant_linear_slices(
        packer: &mut SlabPacker,
        tensor: &Magi2LoadedTensor,
        num_slices: usize,
        out_per_slice: usize,
        in_features: usize,
    ) -> Result<Vec<QuantMatrixSlabLayout>> {
        if tensor.shape.len() != 2 {
            return Err(Magi2Error::Shape(format!(
                "linear tensor {:?} expected rank 2, got {:?}",
                tensor.key, tensor.shape
            )));
        }
        let total_rows = tensor.shape[0] as usize;
        let cols = tensor.shape[1] as usize;
        if total_rows != num_slices * out_per_slice || cols != in_features {
            return Err(Magi2Error::Shape(format!(
                "linear tensor {:?} shape [{total_rows}, {cols}] != [{} * {out_per_slice}, {in_features}]",
                tensor.key, num_slices
            )));
        }

        let mut layouts = Vec::with_capacity(num_slices);
        match &tensor.encoding {
            None => {
                let raw = tensor.raw_plain_bytes().ok_or_else(|| {
                    Magi2Error::Convert(format!("plain tensor {:?} missing bytes", tensor.key))
                })?;
                match tensor.dtype {
                    Dtype::BF16 => {
                        let slice_bytes = out_per_slice * in_features * 2;
                        for s in 0..num_slices {
                            let w_off = packer.push_aligned(&raw[s * slice_bytes..(s + 1) * slice_bytes]);
                            layouts.push(QuantMatrixSlabLayout {
                                format: DitQuantFormat::Bf16,
                                out_features: out_per_slice,
                                in_features,
                                weight_offset: w_off,
                                scale_offset: None,
                                aux_offset: None,
                                codebook_offset: None,
                                bias_offset: None,
                                scale_is_row_major: false,
                            });
                        }
                    }
                    Dtype::F32 => {
                        let slice_bytes = out_per_slice * in_features * 4;
                        for s in 0..num_slices {
                            let w_off = packer.push_aligned(&raw[s * slice_bytes..(s + 1) * slice_bytes]);
                            layouts.push(QuantMatrixSlabLayout {
                                format: DitQuantFormat::F32,
                                out_features: out_per_slice,
                                in_features,
                                weight_offset: w_off,
                                scale_offset: None,
                                aux_offset: None,
                                codebook_offset: None,
                                bias_offset: None,
                                scale_is_row_major: false,
                            });
                        }
                    }
                    _ => {
                        let f32s = tensor.decode_f32()?;
                        let slice_elems = out_per_slice * in_features;
                        for s in 0..num_slices {
                            let bf16 = f32_to_bf16_le_bytes(&f32s[s * slice_elems..(s + 1) * slice_elems]);
                            let w_off = packer.push_aligned(&bf16);
                            layouts.push(QuantMatrixSlabLayout {
                                format: DitQuantFormat::Bf16,
                                out_features: out_per_slice,
                                in_features,
                                weight_offset: w_off,
                                scale_offset: None,
                                aux_offset: None,
                                codebook_offset: None,
                                bias_offset: None,
                                scale_is_row_major: false,
                            });
                        }
                    }
                }
            }
            Some(enc) => match enc.scheme.as_str() {
                "nvfp4" => {
                    let w_part = tensor.part("weight").ok_or_else(|| {
                        Magi2Error::Convert(format!("nvfp4 {:?} missing weight part", tensor.key))
                    })?;
                    let s_part = tensor.part("scale").ok_or_else(|| {
                        Magi2Error::Convert(format!("nvfp4 {:?} missing scale part", tensor.key))
                    })?;
                    let s2_part = tensor.part("scale_2").ok_or_else(|| {
                        Magi2Error::Convert(format!("nvfp4 {:?} missing scale_2 part", tensor.key))
                    })?;
                    let s2_off = packer.push_aligned(&s2_part.bytes);
                    let w_slice = out_per_slice * (in_features / 2);
                    let s_slice = out_per_slice * (in_features / 16);
                    for s in 0..num_slices {
                        let w_off = packer.push_aligned(&w_part.bytes[s * w_slice..(s + 1) * w_slice]);
                        let tiled = tile_nvfp4_cublas_128x4(
                            &s_part.bytes[s * s_slice..(s + 1) * s_slice],
                            out_per_slice,
                            in_features,
                        )?;
                        let sc_off = packer.push_aligned(&tiled);
                        layouts.push(QuantMatrixSlabLayout {
                            format: DitQuantFormat::NvFp4,
                            out_features: out_per_slice,
                            in_features,
                            weight_offset: w_off,
                            scale_offset: Some(sc_off),
                            aux_offset: Some(s2_off),
                            codebook_offset: None,
                            bias_offset: None,
                            scale_is_row_major: false,
                        });
                    }
                }
                "w4a8.convrot" => {
                    let w_part = tensor.part("weight").ok_or_else(|| {
                        Magi2Error::Convert(format!("w4a8 {:?} missing weight part", tensor.key))
                    })?;
                    let gs_part = tensor.part("group_scale").ok_or_else(|| {
                        Magi2Error::Convert(format!("w4a8 {:?} missing group_scale part", tensor.key))
                    })?;
                    let sc_part = tensor.part("scale").ok_or_else(|| {
                        Magi2Error::Convert(format!("w4a8 {:?} missing scale part", tensor.key))
                    })?;
                    let cb_part = tensor.part("codebook").ok_or_else(|| {
                        Magi2Error::Convert(format!("w4a8 {:?} missing codebook part", tensor.key))
                    })?;
                    let cb_off = packer.push_aligned(&cb_part.bytes);
                    let w_slice = out_per_slice * (in_features / 2);
                    let gs_slice = out_per_slice * (in_features / 16);
                    let sc_slice = out_per_slice * 4;
                    for s in 0..num_slices {
                        let w_off = packer.push_aligned(&w_part.bytes[s * w_slice..(s + 1) * w_slice]);
                        let gs_off = packer.push_aligned(&gs_part.bytes[s * gs_slice..(s + 1) * gs_slice]);
                        let sc_off = packer.push_aligned(&sc_part.bytes[s * sc_slice..(s + 1) * sc_slice]);
                        layouts.push(QuantMatrixSlabLayout {
                            format: DitQuantFormat::W4a8ConvRot,
                            out_features: out_per_slice,
                            in_features,
                            weight_offset: w_off,
                            scale_offset: Some(sc_off),
                            aux_offset: Some(gs_off),
                            codebook_offset: Some(cb_off),
                            bias_offset: None,
                            scale_is_row_major: false,
                        });
                    }
                }
                "int8.convrot" => {
                    let w_part = tensor.part("weight").ok_or_else(|| {
                        Magi2Error::Convert(format!("int8 {:?} missing weight part", tensor.key))
                    })?;
                    let sc_part = tensor.part("scale").ok_or_else(|| {
                        Magi2Error::Convert(format!("int8 {:?} missing scale part", tensor.key))
                    })?;
                    let w_slice = out_per_slice * in_features;
                    let sc_slice = out_per_slice * 4;
                    for s in 0..num_slices {
                        let w_off = packer.push_aligned(&w_part.bytes[s * w_slice..(s + 1) * w_slice]);
                        let sc_off = packer.push_aligned(&sc_part.bytes[s * sc_slice..(s + 1) * sc_slice]);
                        layouts.push(QuantMatrixSlabLayout {
                            format: DitQuantFormat::Int8ConvRot,
                            out_features: out_per_slice,
                            in_features,
                            weight_offset: w_off,
                            scale_offset: Some(sc_off),
                            aux_offset: None,
                            codebook_offset: None,
                            bias_offset: None,
                            scale_is_row_major: false,
                        });
                    }
                }
                "int4.convrot" => {
                    let w_part = tensor.part("weight").ok_or_else(|| {
                        Magi2Error::Convert(format!("int4 {:?} missing weight part", tensor.key))
                    })?;
                    let sc_part = tensor.part("scale").ok_or_else(|| {
                        Magi2Error::Convert(format!("int4 {:?} missing scale part", tensor.key))
                    })?;
                    let w_slice = out_per_slice * (in_features / 2);
                    let sc_slice = out_per_slice * 4;
                    for s in 0..num_slices {
                        let w_off = packer.push_aligned(&w_part.bytes[s * w_slice..(s + 1) * w_slice]);
                        let sc_off = packer.push_aligned(&sc_part.bytes[s * sc_slice..(s + 1) * sc_slice]);
                        layouts.push(QuantMatrixSlabLayout {
                            format: DitQuantFormat::Int4ConvRot,
                            out_features: out_per_slice,
                            in_features,
                            weight_offset: w_off,
                            scale_offset: Some(sc_off),
                            aux_offset: None,
                            codebook_offset: None,
                            bias_offset: None,
                            scale_is_row_major: false,
                        });
                    }
                }
                other => {
                    return Err(Magi2Error::Convert(format!(
                        "unsupported non-routed tensor encoding {other:?} on {:?}",
                        tensor.key
                    )));
                }
            },
        }
        Ok(layouts)
    }

    /// Translate one expert's [`SlabMatrixLayout`] inside an on-disk `cozytensors/2` paired slab
    /// into a [`QuantMatrixSlabLayout`] (`scale_is_row_major = true` for direct-disk NVFP4).
    fn disk_matrix_layout_for_expert(
        matrix: &SlabMatrixLayout,
        local_expert: usize,
    ) -> Result<QuantMatrixSlabLayout> {
        let out_features = matrix.logical_shape[1] as usize;
        let in_features = matrix.logical_shape[2] as usize;
        match &matrix.encoding {
            None => {
                let p = matrix.parts.first().ok_or_else(|| {
                    Magi2Error::Convert(format!("slab matrix {:?} missing data part", matrix.tensor_key))
                })?;
                let (w_off, _) = p.expert_range(local_expert);
                let format = match matrix.logical_dtype {
                    Dtype::F32 => DitQuantFormat::F32,
                    _ => DitQuantFormat::Bf16,
                };
                Ok(QuantMatrixSlabLayout {
                    format,
                    out_features,
                    in_features,
                    weight_offset: w_off,
                    scale_offset: None,
                    aux_offset: None,
                    codebook_offset: None,
                    bias_offset: None,
                    scale_is_row_major: false,
                })
            }
            Some(enc) => match enc.scheme.as_str() {
                "nvfp4" => {
                    let (w_off, _) = matrix
                        .part("weight")
                        .ok_or_else(|| Magi2Error::Convert("nvfp4 slab missing weight".into()))?
                        .expert_range(local_expert);
                    let (s_off, _) = matrix
                        .part("scale")
                        .ok_or_else(|| Magi2Error::Convert("nvfp4 slab missing scale".into()))?
                        .expert_range(local_expert);
                    let (s2_off, _) = matrix
                        .part("scale_2")
                        .ok_or_else(|| Magi2Error::Convert("nvfp4 slab missing scale_2".into()))?
                        .expert_range(local_expert);
                    Ok(QuantMatrixSlabLayout {
                        format: DitQuantFormat::NvFp4,
                        out_features,
                        in_features,
                        weight_offset: w_off,
                        scale_offset: Some(s_off),
                        aux_offset: Some(s2_off),
                        codebook_offset: None,
                        bias_offset: None,
                        scale_is_row_major: true,
                    })
                }
                "w4a8.convrot" => {
                    let (w_off, _) = matrix
                        .part("weight")
                        .ok_or_else(|| Magi2Error::Convert("w4a8 slab missing weight".into()))?
                        .expert_range(local_expert);
                    let (gs_off, _) = matrix
                        .part("group_scale")
                        .ok_or_else(|| Magi2Error::Convert("w4a8 slab missing group_scale".into()))?
                        .expert_range(local_expert);
                    let (sc_off, _) = matrix
                        .part("scale")
                        .ok_or_else(|| Magi2Error::Convert("w4a8 slab missing scale".into()))?
                        .expert_range(local_expert);
                    let (cb_off, _) = matrix
                        .part("codebook")
                        .ok_or_else(|| Magi2Error::Convert("w4a8 slab missing codebook".into()))?
                        .expert_range(local_expert);
                    Ok(QuantMatrixSlabLayout {
                        format: DitQuantFormat::W4a8ConvRot,
                        out_features,
                        in_features,
                        weight_offset: w_off,
                        scale_offset: Some(sc_off),
                        aux_offset: Some(gs_off),
                        codebook_offset: Some(cb_off),
                        bias_offset: None,
                        scale_is_row_major: false,
                    })
                }
                "int8.convrot" => {
                    let (w_off, _) = matrix
                        .part("weight")
                        .ok_or_else(|| Magi2Error::Convert("int8 slab missing weight".into()))?
                        .expert_range(local_expert);
                    let (sc_off, _) = matrix
                        .part("scale")
                        .ok_or_else(|| Magi2Error::Convert("int8 slab missing scale".into()))?
                        .expert_range(local_expert);
                    Ok(QuantMatrixSlabLayout {
                        format: DitQuantFormat::Int8ConvRot,
                        out_features,
                        in_features,
                        weight_offset: w_off,
                        scale_offset: Some(sc_off),
                        aux_offset: None,
                        codebook_offset: None,
                        bias_offset: None,
                        scale_is_row_major: false,
                    })
                }
                "int4.convrot" => {
                    let (w_off, _) = matrix
                        .part("weight")
                        .ok_or_else(|| Magi2Error::Convert("int4 slab missing weight".into()))?
                        .expert_range(local_expert);
                    let (sc_off, _) = matrix
                        .part("scale")
                        .ok_or_else(|| Magi2Error::Convert("int4 slab missing scale".into()))?
                        .expert_range(local_expert);
                    Ok(QuantMatrixSlabLayout {
                        format: DitQuantFormat::Int4ConvRot,
                        out_features,
                        in_features,
                        weight_offset: w_off,
                        scale_offset: Some(sc_off),
                        aux_offset: None,
                        codebook_offset: None,
                        bias_offset: None,
                        scale_is_row_major: false,
                    })
                }
                other => Err(Magi2Error::Convert(format!(
                    "unsupported routed slab encoding {other:?}"
                ))),
            },
        }
    }

    fn has_nvfp4(layout: &ExpertSlabLayout) -> bool {
        [&layout.w_gate_up, &layout.w_down]
            .iter()
            .any(|m| m.encoding.as_ref().is_some_and(|e| e.scheme == "nvfp4"))
    }

    /// The slab's experts where the file has them.
    fn stored_experts(layout: &ExpertSlabLayout) -> Result<Vec<MoeExpertSlabLayout>> {
        (0..layout.expert_count)
            .map(|local_e| {
                Ok(MoeExpertSlabLayout {
                    expert_index: layout.expert_start + local_e,
                    gate_up: disk_matrix_layout_for_expert(&layout.w_gate_up, local_e)?,
                    down: disk_matrix_layout_for_expert(&layout.w_down, local_e)?,
                })
            })
            .collect()
    }

    /// Repack an in-memory paired routed slab whose matrices use `nvfp4` so all scales are
    /// pre-tiled into cuBLASLt `cublas_128x4` order (`scale_is_row_major = false`) for Tier-0/1.
    fn maybe_retile_nvfp4_slab_for_resident(
        layout: &ExpertSlabLayout,
        raw_slab: Vec<u8>,
    ) -> Result<(Vec<u8>, Vec<MoeExpertSlabLayout>)> {
        if !has_nvfp4(layout) {
            return Ok((raw_slab, stored_experts(layout)?));
        }

        let mut packer = SlabPacker::new();
        let mut experts = Vec::with_capacity(layout.expert_count);
        let pack_mat = |packer: &mut SlabPacker,
                        mat: &SlabMatrixLayout,
                        local_e: usize|
         -> Result<QuantMatrixSlabLayout> {
            let mut q = disk_matrix_layout_for_expert(mat, local_e)?;
            let out_f = q.out_features;
            let in_f = q.in_features;
            if q.format == DitQuantFormat::NvFp4 {
                let (w_o, w_l) = mat.part("weight").expect("weight").expert_range(local_e);
                let (s_o, s_l) = mat.part("scale").expect("scale").expert_range(local_e);
                let (s2_o, s2_l) = mat.part("scale_2").expect("scale_2").expert_range(local_e);
                let tiled = tile_nvfp4_cublas_128x4(&raw_slab[s_o..s_o + s_l], out_f, in_f)?;
                q.weight_offset = packer.push_aligned(&raw_slab[w_o..w_o + w_l]);
                q.scale_offset = Some(packer.push_aligned(&tiled));
                q.aux_offset = Some(packer.push_aligned(&raw_slab[s2_o..s2_o + s2_l]));
                q.scale_is_row_major = false;
            } else {
                // Copy raw parts verbatim for non-NVFP4 companion matrix.
                let mut part_offs = Vec::new();
                for p in &mat.parts {
                    let (po, pl) = p.expert_range(local_e);
                    part_offs.push((p.role.as_str(), packer.push_aligned(&raw_slab[po..po + pl])));
                }
                let find = |role: &str| part_offs.iter().find(|(r, _)| *r == role).map(|(_, o)| *o);
                q.weight_offset = find("weight").or_else(|| find("")).unwrap_or(0);
                q.scale_offset = find("scale");
                q.aux_offset = find("group_scale").or_else(|| find("scale_2"));
                q.codebook_offset = find("codebook");
                q.scale_is_row_major = false;
            }
            Ok(q)
        };

        for local_e in 0..layout.expert_count {
            let gate_up = pack_mat(&mut packer, &layout.w_gate_up, local_e)?;
            let down = pack_mat(&mut packer, &layout.w_down, local_e)?;
            experts.push(MoeExpertSlabLayout {
                expert_index: layout.expert_start + local_e,
                gate_up,
                down,
            });
        }
        Ok((packer.finish(), experts))
    }

    // ------------------------------------------------------------------------
    // GPU Model Layout Descriptors
    // ------------------------------------------------------------------------

    struct PreAdapterGpu {
        video_w: DitGpuBuf,
        video_b: DitGpuBuf,
        audio_w: Option<DitGpuBuf>,
        audio_b: Option<DitGpuBuf>,
        text_w: DitGpuBuf,
        text_b: DitGpuBuf,
    }

    struct PostAdapterGpu {
        final_norm_video: Option<DitGpuBuf>,
        final_norm_audio: Option<DitGpuBuf>,
        final_linear_video: DitGpuBuf,
        final_linear_audio: Option<DitGpuBuf>,
    }

    struct MhcBranchLayout {
        zero_centered_norm: bool,
        row_softmax_init: bool,
        norm_weight_f32: Option<Vec<usize>>,
        proj_f32: Vec<usize>,
        bias_f32: usize,
    }

    struct MhcPairLayout {
        attn: MhcBranchLayout,
        mlp: MhcBranchLayout,
    }

    struct AttnLayerLayout {
        pre_norm_bf16: Vec<usize>,
        linear_qkv: Vec<QuantMatrixSlabLayout>,
        linear_g: Option<Vec<QuantMatrixSlabLayout>>,
        q_norm_bf16: Vec<usize>,
        k_norm_bf16: Vec<usize>,
        sinks_f32: Option<usize>,
        linear_proj: Vec<QuantMatrixSlabLayout>,
    }

    enum MlpLayerLayout {
        Dense {
            pre_norm_bf16: Vec<usize>,
            gate_up: Vec<QuantMatrixSlabLayout>,
            down: Vec<QuantMatrixSlabLayout>,
            interleaved: bool,
        },
        MoE {
            pre_norm_bf16: Vec<usize>,
            split_linear: Option<QuantMatrixSlabLayout>,
            merge_linear: Option<QuantMatrixSlabLayout>,
            /// Router weights `[E, d_head]` for THIS rank's `head_range`.
            router_weights: Vec<QuantMatrixSlabLayout>,
            /// Optional expert biases `[E]` F32 for THIS rank's `head_range`.
            expert_biases_f32: Option<Vec<usize>>,
            shared_gate_up: QuantMatrixSlabLayout,
            shared_down: QuantMatrixSlabLayout,
            modality_gate_up: Vec<QuantMatrixSlabLayout>,
            modality_down: Vec<QuantMatrixSlabLayout>,
            shared_interleaved: bool,
        },
    }

    struct LayerNonRoutedLayout {
        slab_handle: SlabWeightHandle,
        mhc: Option<MhcPairLayout>,
        attn: AttnLayerLayout,
        mlp: MlpLayerLayout,
    }

    fn build_mhc_branch_layout(
        store: &Magi2CheckpointStore,
        packer: &mut SlabPacker,
        cfg: &Magi2Config,
        layer: usize,
        branch: &str,
        shared_norm_offs: Option<&Vec<usize>>,
    ) -> Result<MhcBranchLayout> {
        let n = cfg.mhc.num_stream;
        let width = cfg.residual_width();
        let hc_out = 2 * n + n * n;
        let prefix = format!("block.layers.{layer}");

        match cfg.mhc.style {
            MhcStyle::Flagship => {
                let m = if cfg.is_mm_layer(layer) { NUM_MODALITY } else { 1 };
                let proj = store.read_non_routed_f32(&format!("{prefix}.mhc_{branch}.proj.weight"))?;
                let bias = store.read_non_routed_f32(&format!("{prefix}.mhc_{branch}.bias"))?;
                if proj.len() != m * hc_out * width || bias.len() != hc_out {
                    return Err(Magi2Error::Shape(format!(
                        "layer {layer} flagship mhc_{branch} shape mismatch"
                    )));
                }
                let mut proj_offs = Vec::with_capacity(m);
                let slice_elems = hc_out * width;
                for s in 0..m {
                    proj_offs.push(packer.push_aligned(&f32_to_le_bytes(
                        &proj[s * slice_elems..(s + 1) * slice_elems],
                    )));
                }
                let bias_off = packer.push_aligned(&f32_to_le_bytes(&bias));
                Ok(MhcBranchLayout {
                    zero_centered_norm: false,
                    row_softmax_init: true,
                    norm_weight_f32: None,
                    proj_f32: proj_offs,
                    bias_f32: bias_off,
                })
            }
            MhcStyle::PreviewAffine => {
                let phi_t = store.read_non_routed_tensor(&format!("{prefix}.mhc_phi_fused_{branch}"))?;
                let phi_vals = phi_t.decode_f32()?;
                // Upstream Preview stores `mhc_phi_fused` transposed as `[width, hc_out]`; convert
                // to row-major `[hc_out, width]` and fold `alpha_{pre,post,res} / sqrt(width)`
                // directly into the rows so Preview & Flagship share one exact GPU mHC kernel chain!
                let mut proj = vec![0.0_f32; hc_out * width];
                if phi_t.shape.len() == 2 && phi_t.shape[0] == width as u64 && phi_t.shape[1] == hc_out as u64 {
                    for r in 0..width {
                        for c in 0..hc_out {
                            proj[c * width + r] = phi_vals[r * hc_out + c];
                        }
                    }
                } else if phi_vals.len() == hc_out * width {
                    proj.copy_from_slice(&phi_vals);
                } else {
                    return Err(Magi2Error::Shape(format!(
                        "layer {layer} mhc_phi_fused_{branch} shape {:?} incompatible with [{width}, {hc_out}]",
                        phi_t.shape
                    )));
                }

                let inv_sqrt = (width as f32).sqrt().recip();
                let a_pre = store
                    .read_non_routed_f32(&format!("{prefix}.mhc_alpha_pre_{branch}"))?[0]
                    * inv_sqrt;
                let a_post = store
                    .read_non_routed_f32(&format!("{prefix}.mhc_alpha_post_{branch}"))?[0]
                    * inv_sqrt;
                let a_res = store
                    .read_non_routed_f32(&format!("{prefix}.mhc_alpha_res_{branch}"))?[0]
                    * inv_sqrt;

                for row in 0..n {
                    for v in &mut proj[row * width..(row + 1) * width] {
                        *v *= a_pre;
                    }
                }
                for row in n..(2 * n) {
                    for v in &mut proj[row * width..(row + 1) * width] {
                        *v *= a_post;
                    }
                }
                for row in (2 * n)..hc_out {
                    for v in &mut proj[row * width..(row + 1) * width] {
                        *v *= a_res;
                    }
                }

                let b_pre = store.read_non_routed_f32(&format!("{prefix}.mhc_bias_pre_{branch}"))?;
                let b_post = store.read_non_routed_f32(&format!("{prefix}.mhc_bias_post_{branch}"))?;
                let b_res = store.read_non_routed_f32(&format!("{prefix}.mhc_bias_res_{branch}"))?;
                let mut bias = Vec::with_capacity(hc_out);
                bias.extend_from_slice(&b_pre);
                bias.extend_from_slice(&b_post);
                bias.extend_from_slice(&b_res);
                if bias.len() != hc_out {
                    return Err(Magi2Error::Shape(format!(
                        "layer {layer} preview mhc_{branch} combined bias len {} != {hc_out}",
                        bias.len()
                    )));
                }

                let proj_off = packer.push_aligned(&f32_to_le_bytes(&proj));
                let bias_off = packer.push_aligned(&f32_to_le_bytes(&bias));
                Ok(MhcBranchLayout {
                    zero_centered_norm: true,
                    row_softmax_init: false,
                    norm_weight_f32: shared_norm_offs.cloned(),
                    proj_f32: vec![proj_off],
                    bias_f32: bias_off,
                })
            }
            MhcStyle::None => Err(Magi2Error::Config("mHC disabled".into())),
        }
    }

    // ------------------------------------------------------------------------
    // Per-Rank Live Runtime (used inline for P=1, or 1 per worker thread for P>1)
    // ------------------------------------------------------------------------

    struct RankStepPayload {
        step_idx: usize,
        total_steps: usize,
        video_shape: [usize; 4],
        audio_shape: [usize; 2],
        video_t: f32,
        audio_t: f32,
        fps: f64,
        /// Token-first `[V, C_v]` F32 (already 3D-block-permuted for Refiner).
        video_tokens: Arc<Vec<f32>>,
        audio_latent: Arc<Vec<f32>>,
        prompt_embeds: Arc<Vec<f32>>,
        prompt_seq_len: usize,
        null_prompt_embeds: Option<Arc<Vec<f32>>>,
        null_prompt_seq_len: usize,
        use_cfg: bool,
        magcache_skip_allowed: bool,
        /// Per-branch Refiner 3D local block-window plans (`[cond, optional uncond]` — handles
        /// unequal `prompt_seq_len` vs `null_prompt_seq_len` cleanly).
        refiner_plans: Vec<Arc<RefinerBlockWindowPlan>>,
        /// Optional cross-rank MagCache decision sync (`None` on single-GPU).
        magcache_sync: Option<Arc<MagCacheRankSync>>,
    }

    struct MagCacheRankSync {
        barrier: Barrier,
        skip_moe: AtomicBool,
    }

    struct RankStepOutput {
        cond_shard: BranchShardPlan,
        uncond_shard: Option<BranchShardPlan>,
        cond_video_tokens: Vec<f32>,
        cond_audio_tokens: Vec<f32>,
        uncond_video_tokens: Vec<f32>,
        uncond_audio_tokens: Vec<f32>,
        layer1_probe: Option<Vec<f32>>,
        moe_skipped: bool,
        metrics: DitStepMetrics,
    }

    struct RankRuntime {
        rank: usize,
        world_size: usize,
        cfg: Magi2Config,
        attention_backend: DitAttentionBackend,
        head_range: std::ops::Range<usize>,
        exec: DitMoeGpuExecutor,
        pre_adapter: PreAdapterGpu,
        post_adapter: PostAdapterGpu,
        non_routed_bank: ThreeTierWeightBank,
        routed_bank: ThreeTierWeightBank,
        layers: Vec<LayerNonRoutedLayout>,
        /// Indexed by `[layer][local_head_idx]` (empty for dense layers).
        routed_slabs: Vec<Vec<Vec<MoeExpertSlabBatch>>>,
        /// Rank-0 synchronized `MagCacheController` (mirrors `pipeline.rs` verbatim).
        magcache: Option<MagCacheController>,
        /// Host-BF16 cached `h_38 - h_2` residual delta for this rank's local shard.
        cached_moe_residual_bf16: Option<Vec<u8>>,
        cached_moe_residual_elems: usize,
        /// Run CFG cond + uncond sequentially when VRAM cap cannot fit merged `batch=2` activations.
        sequential_cfg: bool,
        /// Drop attention scratch before allocating MoE scratch on tight VRAM caps (`<= 10 GiB`).
        scoped_low_vram: bool,
        /// Token chunk size for F32 `PreAdapter`/`mHC`/`PostAdapter` scratch buffers.
        f32_chunk_tokens: usize,
        /// Token chunk size for Dense/Shared/Modality FFN scratch buffers.
        ffn_chunk_tokens: usize,
        tier_plan: Option<DitMoeTierPlan>,
        resident_vram_mib: f64,
        states_dir: Option<std::path::PathBuf>,
    }

    #[allow(clippy::too_many_arguments)]
    fn estimate_step_vram_bytes(
        cfg: &Magi2Config,
        local_seq: usize,
        global_seq: usize,
        world_size: usize,
        owned_h: usize,
        batch_factor: usize,
        max_layer_slab: u64,
        max_routed_slab: u64,
        f32_chunk: usize,
        ffn_chunk: usize,
        scoped_low_vram: bool,
        effective_vram_cap: u64,
    ) -> u64 {
        let c = cfg.hidden_size;
        let d = cfg.head_dim;
        let hq = cfg.num_heads_q;
        let hkv = cfg.num_heads_kv;
        let q_size = hq * d;
        let kv_size = hkv * d;
        let total_qkv = q_size + 2 * kv_size;
        let width = cfg.residual_width();
        let n_streams = cfg.mhc.num_stream;
        let hc_out = 2 * n_streams + n_streams * n_streams;
        let max_inter = cfg.moe.as_ref().map_or(cfg.intermediate_size, |m| {
            cfg.intermediate_size
                .max(m.shared_expert_intermediate_size)
                .max(m.modality_specific_expert_intermediate_size)
        });

        let s_max = local_seq.saturating_mul(batch_factor) as u64;
        let g_max = global_seq.saturating_mul(batch_factor) as u64;

        let streams_bf16 = s_max * (width as u64) * 2;
        let branch_bufs = 3 * s_max * (c as u64) * 2;
        let f32_chunks = 2 * (f32_chunk as u64) * (width as u64) * 4;
        let ffn_chunks = (ffn_chunk as u64) * ((3 * max_inter + c) as u64) * 2;
        let mhc_small = if cfg.mhc.style != MhcStyle::None {
            s_max * ((hc_out + 2 * n_streams + 2 * n_streams * n_streams) as u64) * 4
        } else {
            0
        };

        // The executor keeps keys and values repeated to every query head.
        let repeated_kv = if hq == hkv { 0 } else { 2 * q_size };
        let attn_base = s_max * (((total_qkv + 2 * q_size + 2 * kv_size + repeated_kv) * 2 + hq * 4) as u64);
        let ulysses_ws = if world_size > 1 {
            6 * (local_seq as u64) * (q_size as u64) * 2
        } else {
            0
        };
        let attn_bytes = attn_base + ulysses_ws;

        let moe_bytes = if let Some(ref moe) = cfg.moe {
            let mid = moe.moe_hidden_size(c) as u64;
            let d_head = moe.head_dim(c) as u64;
            let split_merge = 2 * s_max * mid * 2;
            let ep_and_head = if owned_h == 0 {
                0
            } else if world_size > 1 {
                2 * g_max * ((owned_h + 1) as u64) * d_head * 2
            } else if owned_h > 1 {
                2 * g_max * d_head * 2
            } else {
                0
            };
            let moe_exec_scratch = g_max
                * ((2 * moe.top_k * moe.head_dim(c) * 2
                    + moe.num_experts * 4
                    + moe.top_k * 20
                    + moe.head_dim(c) * 4) as u64)
                + 384 * 1024 * 1024;
            split_merge + ep_and_head + moe_exec_scratch
        } else {
            0
        };

        let working = if scoped_low_vram {
            attn_bytes.max(moe_bytes)
        } else {
            attn_bytes + moe_bytes
        };
        let layer_staging = 2 * max_layer_slab;
        let routed_staging = 2 * (max_routed_slab.saturating_mul(3) / 2);
        let quant_act_scratch = s_max * (c as u64) * 2 + 256 * 1024 * 1024_u64;
        let slack = if effective_vram_cap <= 8 * 1024 * 1024 * 1024 {
            512 * 1024 * 1024_u64
        } else {
            1_536 * 1024 * 1024_u64
        };

        streams_bf16
            .saturating_add(branch_bufs)
            .saturating_add(f32_chunks)
            .saturating_add(ffn_chunks)
            .saturating_add(mhc_small)
            .saturating_add(working)
            .saturating_add(layer_staging)
            .saturating_add(routed_staging)
            .saturating_add(quant_act_scratch)
            .saturating_add(slack)
    }

    impl RankRuntime {
        #[allow(clippy::too_many_arguments)]
        fn init(
            rank: usize,
            world_size: usize,
            engine: Arc<Engine>,
            nccl_comm: Option<Arc<NcclProcessRankComm>>,
            store_path: &Path,
            attestation: Option<&crate::NonCommercialAttestation>,
            attention_backend: DitAttentionBackend,
            seq_len_hint: usize,
            vram_cap_bytes: Option<u64>,
            per_rank_pinned_budget: u64,
        ) -> Result<Self> {
            let store = Magi2CheckpointStore::open(store_path, attestation)?;
            let cfg = store.config().clone();
            let c = cfg.hidden_size;
            let d = cfg.head_dim;
            let hq = cfg.num_heads_q;
            let hkv = cfg.num_heads_kv;
            let q_size = hq * d;
            let kv_size = hkv * d;
            let width = cfg.residual_width();

            let mut exec = DitMoeGpuExecutor::new(Arc::clone(&engine)).map_err(map_strassen)?;
            if let Some(comm) = nccl_comm {
                exec = exec.with_nccl_comm(comm);
                exec.warm_connect_nccl().map_err(map_strassen)?;
            }

            let max_layer_slab = store.max_layer_slab_bytes();
            let max_routed_slab_u64 = store
                .all_slab_layouts()
                .iter()
                .map(|s| s.read_bytes)
                .max()
                .unwrap_or(0);

            // Compute static 3-tier plan & exact activation-aware safe VRAM weight budget.
            let effective_vram_cap = vram_cap_bytes.unwrap_or_else(|| engine.vram_budget_bytes());
            let local_seq = seq_len_hint.div_ceil(world_size.max(1)).max(1);
            let global_seq = seq_len_hint.max(1);
            let par = DitMoeParallelRank::new(rank, world_size)?;
            let owned_h_hint = cfg
                .moe
                .as_ref()
                .and_then(|m| par.head_range(m.num_heads).ok())
                .map(|r| r.len())
                .unwrap_or(0);

            let mut sequential_cfg = false;
            let mut scoped_low_vram = effective_vram_cap <= 10 * 1024 * 1024 * 1024;
            let mut f32_chunk_tokens = if scoped_low_vram { 1024 } else { 2048 };
            let mut ffn_chunk_tokens = if scoped_low_vram { 2048 } else { 4096 };
            let mut batch_factor = if cfg.eval.use_cfg { 2 } else { 1 };

            let mut act_reserve = estimate_step_vram_bytes(
                &cfg,
                local_seq,
                global_seq,
                world_size,
                owned_h_hint,
                batch_factor,
                max_layer_slab,
                max_routed_slab_u64,
                f32_chunk_tokens,
                ffn_chunk_tokens,
                scoped_low_vram,
                effective_vram_cap,
            );
            if cfg.eval.use_cfg && act_reserve > (effective_vram_cap * 65) / 100 {
                sequential_cfg = true;
                batch_factor = 1;
                scoped_low_vram = true;
                f32_chunk_tokens = 1024;
                ffn_chunk_tokens = 2048;
                act_reserve = estimate_step_vram_bytes(
                    &cfg,
                    local_seq,
                    global_seq,
                    world_size,
                    owned_h_hint,
                    batch_factor,
                    max_layer_slab,
                    max_routed_slab_u64,
                    f32_chunk_tokens,
                    ffn_chunk_tokens,
                    scoped_low_vram,
                    effective_vram_cap,
                );
            } else if !scoped_low_vram && act_reserve > (effective_vram_cap * 75) / 100 {
                scoped_low_vram = true;
                f32_chunk_tokens = 1024;
                ffn_chunk_tokens = 2048;
                act_reserve = estimate_step_vram_bytes(
                    &cfg,
                    local_seq,
                    global_seq,
                    world_size,
                    owned_h_hint,
                    batch_factor,
                    max_layer_slab,
                    max_routed_slab_u64,
                    f32_chunk_tokens,
                    ffn_chunk_tokens,
                    scoped_low_vram,
                    effective_vram_cap,
                );
            }

            let safe_vram_weights = {
                let (pre_used, total_hw) = exec.engine().mem_info().unwrap_or((0, effective_vram_cap));
                let eff_cap = effective_vram_cap.min(total_hw);
                eff_cap.saturating_sub(pre_used).saturating_sub(act_reserve)
            };
            let (tier_plan, head_range, vram_weight_budget, non_routed_in_vram) =
                if let Some(spec) = store.dit_moe_layout_spec() {
                    let budget = DitMoeResidencyBudget::new(safe_vram_weights, per_rank_pinned_budget);
                    let plan = DitMoeResidencyPlan::plan_for_rank(&spec, budget, par)?;
                    let hr = plan.head_range.clone();
                    (Some(plan), hr, safe_vram_weights, safe_vram_weights > 0)
                } else {
                    (None, 0..0, safe_vram_weights, safe_vram_weights > 0)
                };

            // 1. Upload PreAdapter & PostAdapter to Tier-0 VRAM (tiny, always hot).
            let upload_f32 = |key: &str| -> Result<DitGpuBuf> {
                let vals = store.read_non_routed_f32(key)?;
                exec.upload_buf(&f32_to_le_bytes(&vals)).map_err(map_strassen)
            };
            let upload_opt_f32 = |key: &str| -> Result<Option<DitGpuBuf>> {
                if tensor_exists(&store, key) {
                    Ok(Some(upload_f32(key)?))
                } else {
                    Ok(None)
                }
            };
            let pre_adapter = PreAdapterGpu {
                video_w: upload_f32("pre_adapter.video_embedder.weight")?,
                video_b: upload_f32("pre_adapter.video_embedder.bias")?,
                audio_w: upload_opt_f32("pre_adapter.audio_embedder.weight")?,
                audio_b: upload_opt_f32("pre_adapter.audio_embedder.bias")?,
                text_w: upload_f32("pre_adapter.text_embedder.weight")?,
                text_b: upload_f32("pre_adapter.text_embedder.bias")?,
            };
            let post_adapter = PostAdapterGpu {
                final_norm_video: upload_opt_f32("post_adapter.final_norm_video.weight")?,
                final_norm_audio: upload_opt_f32("post_adapter.final_norm_audio.weight")?,
                final_linear_video: upload_f32("post_adapter.final_linear_video.weight")?,
                final_linear_audio: upload_opt_f32("post_adapter.final_linear_audio.weight")?,
            };



            // 2. Open DirectSlabReader for Tier-2 NVMe streaming and create dual ThreeTierWeightBanks.
            let disk_reader = Arc::new(DirectSlabReader::open_path(store_path).map_err(|e| {
                Magi2Error::Io(format!("DirectSlabReader::open_path {}: {e}", store_path.display()))
            })?);
            let mut non_routed_bank = ThreeTierWeightBank::new(Arc::clone(&engine), None)
                .map_err(map_strassen)?;
            let max_routed_slab = store
                .all_slab_layouts()
                .iter()
                .map(|s| s.read_bytes as usize)
                .max()
                .unwrap_or(0);
            let mut routed_bank = ThreeTierWeightBank::with_staging_capacity(
                Arc::clone(&engine),
                Some(disk_reader),
                max_routed_slab,
            )
            .map_err(map_strassen)?;

            // 3. Pack and place all non-routed layers (`0..num_layers`).
            let mut vram_used: u64 = 0;
            let mut pinned_used: u64 = 0;
            let mut layers = Vec::with_capacity(cfg.num_layers);

            for layer in 0..cfg.num_layers {
                let prefix = format!("block.layers.{layer}");
                let mut packer = SlabPacker::new();
                let m = if cfg.is_mm_layer(layer) { NUM_MODALITY } else { 1 };

                // mHC
                let mhc = match cfg.mhc.style {
                    MhcStyle::None => None,
                    MhcStyle::Flagship => {
                        let attn = build_mhc_branch_layout(&store, &mut packer, &cfg, layer, "attn", None)?;
                        let mlp = build_mhc_branch_layout(&store, &mut packer, &cfg, layer, "mlp", None)?;
                        Some(MhcPairLayout { attn, mlp })
                    }
                    MhcStyle::PreviewAffine => {
                        let norm_vals = store.read_non_routed_f32(&format!("{prefix}.mhc_norm.weight"))?;
                        let norm_offs = pack_norm_f32_slices(&mut packer, &norm_vals, width)?;
                        let attn = build_mhc_branch_layout(
                            &store,
                            &mut packer,
                            &cfg,
                            layer,
                            "attn",
                            Some(&norm_offs),
                        )?;
                        let mlp = build_mhc_branch_layout(
                            &store,
                            &mut packer,
                            &cfg,
                            layer,
                            "mlp",
                            Some(&norm_offs),
                        )?;
                        Some(MhcPairLayout { attn, mlp })
                    }
                };

                // Attention
                let attn_pre_norm = pack_norm_bf16_slices(
                    &mut packer,
                    &store.read_non_routed_f32(&format!("{prefix}.attention.pre_norm.weight"))?,
                    c,
                    m,
                )?;
                let qkv_t = store.read_non_routed_tensor(&format!("{prefix}.attention.linear_qkv.weight"))?;
                let linear_qkv =
                    pack_quant_linear_slices(&mut packer, &qkv_t, m, q_size + 2 * kv_size, c)?;
                let linear_g = if cfg.enable_attn_gating
                    && tensor_exists(&store, &format!("{prefix}.attention.linear_g.weight"))
                {
                    let g_t =
                        store.read_non_routed_tensor(&format!("{prefix}.attention.linear_g.weight"))?;
                    Some(pack_quant_linear_slices(&mut packer, &g_t, m, hq, c)?)
                } else {
                    None
                };
                let q_norm = pack_norm_bf16_slices(
                    &mut packer,
                    &store.read_non_routed_f32(&format!("{prefix}.attention.q_norm.weight"))?,
                    d,
                    m,
                )?;
                let k_norm = pack_norm_bf16_slices(
                    &mut packer,
                    &store.read_non_routed_f32(&format!("{prefix}.attention.k_norm.weight"))?,
                    d,
                    m,
                )?;
                let sinks_f32 = if cfg.sink_token_num > 0
                    && tensor_exists(&store, &format!("{prefix}.attention.sinks"))
                {
                    let sv = store.read_non_routed_f32(&format!("{prefix}.attention.sinks"))?;
                    if sv.len() < hq {
                        return Err(Magi2Error::Shape(format!(
                            "layer {layer} attention.sinks len {} < heads_q {hq}",
                            sv.len()
                        )));
                    }
                    Some(packer.push_aligned(&f32_to_le_bytes(&sv[..hq])))
                } else {
                    None
                };
                let proj_t =
                    store.read_non_routed_tensor(&format!("{prefix}.attention.linear_proj.weight"))?;
                let linear_proj = pack_quant_linear_slices(&mut packer, &proj_t, m, c, q_size)?;

                let attn = AttnLayerLayout {
                    pre_norm_bf16: attn_pre_norm,
                    linear_qkv,
                    linear_g,
                    q_norm_bf16: q_norm,
                    k_norm_bf16: k_norm,
                    sinks_f32,
                    linear_proj,
                };

                // MLP (Dense or Multi-Head MoE)
                let mlp = if let Some(moe) = cfg.moe.as_ref().filter(|_| cfg.is_moe_layer(layer)) {
                    let mid = moe.moe_hidden_size(c);
                    let d_head = moe.head_dim(c);
                    let sh_inter = moe.shared_expert_intermediate_size;
                    let mod_inter = moe.modality_specific_expert_intermediate_size;

                    let pre_norm_vals =
                        store.read_non_routed_f32(&format!("{prefix}.mlp.pre_norm.weight"))?;
                    let pre_norm_bf16 =
                        pack_norm_bf16_slices(&mut packer, &pre_norm_vals, c, NUM_MODALITY)?;

                    let split_linear = if moe.has_split_merge_linear
                        && tensor_exists(&store, &format!("{prefix}.mlp.split_linear.weight"))
                    {
                        let st =
                            store.read_non_routed_tensor(&format!("{prefix}.mlp.split_linear.weight"))?;
                        Some(pack_quant_linear_slices(&mut packer, &st, 1, mid, c)?.remove(0))
                    } else {
                        None
                    };
                    let merge_linear = if moe.has_split_merge_linear
                        && tensor_exists(&store, &format!("{prefix}.mlp.merge_linear.weight"))
                    {
                        let mt =
                            store.read_non_routed_tensor(&format!("{prefix}.mlp.merge_linear.weight"))?;
                        Some(pack_quant_linear_slices(&mut packer, &mt, 1, c, mid)?.remove(0))
                    } else {
                        None
                    };

                    // Router weights sliced strictly to THIS rank's `head_range`.
                    let router_all = read_f32_first_existing(
                        &store,
                        &[
                            format!("{prefix}.mlp.moe_mlp.router.weight"),
                            format!("{prefix}.mlp.moe_mlp.gate"),
                        ],
                    )?;
                    let head_router_elems = moe.num_experts * d_head;
                    let mut router_weights = Vec::with_capacity(head_range.len());
                    for h in head_range.clone() {
                        let start = h * head_router_elems;
                        let off = packer.push_aligned(&f32_to_le_bytes(
                            &router_all[start..start + head_router_elems],
                        ));
                        router_weights.push(QuantMatrixSlabLayout {
                            format: DitQuantFormat::F32,
                            out_features: moe.num_experts,
                            in_features: d_head,
                            weight_offset: off,
                            scale_offset: None,
                            aux_offset: None,
                            codebook_offset: None,
                            bias_offset: None,
                            scale_is_row_major: false,
                        });
                    }

                    // Prefer `expert_bias_ema` over `expert_bias` (verbatim
                    // `magi2_checkpointing.py::_apply_router_bias_ema`).
                    let bias_key = if tensor_exists(
                        &store,
                        &format!("{prefix}.mlp.moe_mlp.router.expert_bias_ema"),
                    ) {
                        Some(format!("{prefix}.mlp.moe_mlp.router.expert_bias_ema"))
                    } else if tensor_exists(
                        &store,
                        &format!("{prefix}.mlp.moe_mlp.router.expert_bias"),
                    ) {
                        Some(format!("{prefix}.mlp.moe_mlp.router.expert_bias"))
                    } else {
                        None
                    };
                    let expert_biases_f32 = if let Some(ref key) = bias_key {
                        let bias_all = store.read_non_routed_f32(key)?;
                        let mut b_offs = Vec::with_capacity(head_range.len());
                        for h in head_range.clone() {
                            let start = h * moe.num_experts;
                            b_offs.push(packer.push_aligned(&f32_to_le_bytes(
                                &bias_all[start..start + moe.num_experts],
                            )));
                        }
                        Some(b_offs)
                    } else {
                        None
                    };

                    let sh_gu_t = read_first_existing(
                        &store,
                        &[
                            format!("{prefix}.mlp.shared_gate_up_proj.weight"),
                            format!("{prefix}.mlp.shared_expert_fc1.weight"),
                        ],
                    )?;
                    let sh_dn_t = read_first_existing(
                        &store,
                        &[
                            format!("{prefix}.mlp.shared_down_proj.weight"),
                            format!("{prefix}.mlp.shared_expert_fc2.weight"),
                        ],
                    )?;
                    let mod_gu_t = read_first_existing(
                        &store,
                        &[
                            format!("{prefix}.mlp.modality_gate_up_proj.weight"),
                            format!("{prefix}.mlp.modality_specific_shared_expert_fc1.weight"),
                        ],
                    )?;
                    let mod_dn_t = read_first_existing(
                        &store,
                        &[
                            format!("{prefix}.mlp.modality_down_proj.weight"),
                            format!("{prefix}.mlp.modality_specific_shared_expert_fc2.weight"),
                        ],
                    )?;

                    MlpLayerLayout::MoE {
                        pre_norm_bf16,
                        split_linear,
                        merge_linear,
                        router_weights,
                        expert_biases_f32,
                        shared_gate_up: pack_quant_linear_slices(
                            &mut packer,
                            &sh_gu_t,
                            1,
                            2 * sh_inter,
                            c,
                        )?
                        .remove(0),
                        shared_down: pack_quant_linear_slices(
                            &mut packer,
                            &sh_dn_t,
                            1,
                            c,
                            sh_inter,
                        )?
                        .remove(0),
                        modality_gate_up: pack_quant_linear_slices(
                            &mut packer,
                            &mod_gu_t,
                            NUM_MODALITY,
                            2 * mod_inter,
                            c,
                        )?,
                        modality_down: pack_quant_linear_slices(
                            &mut packer,
                            &mod_dn_t,
                            NUM_MODALITY,
                            c,
                            mod_inter,
                        )?,
                        shared_interleaved: cfg.swiglu7_layout == SwiGlu7Layout::Interleaved,
                    }
                } else {
                    let pre_norm_bf16 = pack_norm_bf16_slices(
                        &mut packer,
                        &store.read_non_routed_f32(&format!("{prefix}.mlp.pre_norm.weight"))?,
                        c,
                        m,
                    )?;
                    let gu_t = read_first_existing(
                        &store,
                        &[
                            format!("{prefix}.mlp.gate_up_proj.weight"),
                            format!("{prefix}.mlp.up_gate_proj.weight"),
                        ],
                    )?;
                    let dn_t =
                        store.read_non_routed_tensor(&format!("{prefix}.mlp.down_proj.weight"))?;
                    MlpLayerLayout::Dense {
                        pre_norm_bf16,
                        gate_up: pack_quant_linear_slices(
                            &mut packer,
                            &gu_t,
                            m,
                            2 * cfg.intermediate_size,
                            c,
                        )?,
                        down: pack_quant_linear_slices(
                            &mut packer,
                            &dn_t,
                            m,
                            c,
                            cfg.intermediate_size,
                        )?,
                        interleaved: cfg.swiglu7_layout == SwiGlu7Layout::Interleaved,
                    }
                };

                let slab_bytes = packer.finish();
                let slab_len = slab_bytes.len() as u64;
                let slab_id = layer as u32;
                let try_vram =
                    non_routed_in_vram && vram_used.saturating_add(slab_len) <= vram_weight_budget;

                let slab_handle = if try_vram {
                    match non_routed_bank.upload_vram_slab(slab_id, &slab_bytes) {
                        Ok(h) => {
                            vram_used = vram_used.saturating_add(slab_len);
                            h
                        }
                        Err(_) => {
                            let h = non_routed_bank
                                .load_pinned_ram_slab(slab_id, &slab_bytes)
                                .map_err(map_strassen)?;
                            pinned_used = pinned_used.saturating_add(slab_len);
                            h
                        }
                    }
                } else {
                    let h = non_routed_bank
                        .load_pinned_ram_slab(slab_id, &slab_bytes)
                        .map_err(map_strassen)?;
                    pinned_used = pinned_used.saturating_add(slab_len);
                    h
                };

                layers.push(LayerNonRoutedLayout {
                    slab_handle,
                    mhc,
                    attn,
                    mlp,
                });
            }


            // 4. Register routed MoE slabs strictly for THIS rank's disjoint `head_range` across
            //    Tier-0 VRAM -> Tier-1 PinnedHostRam -> Tier-2 DirectDisk!
            let owned_heads = head_range.len();
            let mut routed_slabs: Vec<Vec<Vec<MoeExpertSlabBatch>>> =
                (0..cfg.num_layers).map(|_| vec![Vec::new(); owned_heads]).collect();

            let mut next_routed_slab_id = 1u32;
            for slab_layout in store.all_slab_layouts() {
                if !head_range.contains(&slab_layout.head) {
                    continue;
                }
                let local_head = slab_layout.head - head_range.start;
                let slab_id = next_routed_slab_id;
                next_routed_slab_id = next_routed_slab_id.wrapping_add(1).max(1);
                let slab_disk_bytes = slab_layout.read_bytes;

                // Prefer Tier-0 VRAM, then Tier-1 PinnedHostRam, else Tier-2 DirectDisk.
                let planned_tier = if vram_used.saturating_add(slab_disk_bytes) <= vram_weight_budget
                {
                    ExpertSlabLocation::VramPinned
                } else if pinned_used.saturating_add(slab_disk_bytes) <= per_rank_pinned_budget {
                    ExpertSlabLocation::PinnedHostRam
                } else {
                    ExpertSlabLocation::DirectDisk
                };

                let batch = match planned_tier {
                    ExpertSlabLocation::VramPinned => {
                        let raw = store.read_slab_bytes(slab_layout)?;
                        let (packed, experts) =
                            maybe_retile_nvfp4_slab_for_resident(slab_layout, raw)?;
                        let plen = packed.len() as u64;
                        match routed_bank.upload_vram_slab(slab_id, &packed) {
                            Ok(handle) => {
                                vram_used = vram_used.saturating_add(plen);
                                MoeExpertSlabBatch { slab: handle, experts }
                            }
                            Err(_) => {
                                // Graceful demotion to Tier-1 PinnedHostRam, or Tier-2 DirectDisk.
                                if let Ok(handle) = routed_bank.load_pinned_ram_slab(slab_id, &packed)
                                {
                                    pinned_used = pinned_used.saturating_add(plen);
                                    MoeExpertSlabBatch { slab: handle, experts }
                                } else {
                                    Self::make_disk_batch(&mut routed_bank, slab_id, slab_layout)?
                                }
                            }
                        }
                    }
                    ExpertSlabLocation::PinnedHostRam if !has_nvfp4(slab_layout) => {
                        match routed_bank.read_pinned_ram_slab(
                            slab_id,
                            slab_layout.file_offset,
                            slab_disk_bytes as usize,
                        ) {
                            Ok(slab) => {
                                pinned_used = pinned_used.saturating_add(slab_disk_bytes);
                                MoeExpertSlabBatch { slab, experts: stored_experts(slab_layout)? }
                            }
                            Err(_) => Self::make_disk_batch(&mut routed_bank, slab_id, slab_layout)?,
                        }
                    }
                    ExpertSlabLocation::PinnedHostRam => {
                        let raw = store.read_slab_bytes(slab_layout)?;
                        let (packed, experts) =
                            maybe_retile_nvfp4_slab_for_resident(slab_layout, raw)?;
                        let plen = packed.len() as u64;
                        match routed_bank.load_pinned_ram_slab(slab_id, &packed) {
                            Ok(handle) => {
                                pinned_used = pinned_used.saturating_add(plen);
                                MoeExpertSlabBatch { slab: handle, experts }
                            }
                            Err(_) => Self::make_disk_batch(&mut routed_bank, slab_id, slab_layout)?,
                        }
                    }
                    ExpertSlabLocation::DirectDisk => {
                        Self::make_disk_batch(&mut routed_bank, slab_id, slab_layout)?
                    }
                };

                routed_slabs[slab_layout.layer][local_head].push(batch);
            }


            exec.sample_vram_peak();
            let resident_vram_mib = exec
                .engine()
                .mem_info()
                .map(|(used, _)| used as f64 / (1024.0 * 1024.0))
                .unwrap_or(0.0);
            eprintln!(
                "[magi2 rank {rank}/{world_size}] loaded: vram_slabs={} ({:.2} GiB) ram_slabs={} ({:.2} GiB) disk_slabs={} | seq_cfg={} low_vram={} act_reserve={:.2} GiB budget={:.2} GiB resident={:.2} GiB",
                non_routed_bank.vram_slab_count() + routed_bank.vram_slab_count(),
                vram_used as f64 / (1024.0 * 1024.0 * 1024.0),
                non_routed_bank.ram_slab_count() + routed_bank.ram_slab_count(),
                pinned_used as f64 / (1024.0 * 1024.0 * 1024.0),
                routed_bank.disk_slab_count(),
                sequential_cfg,
                scoped_low_vram,
                act_reserve as f64 / (1024.0 * 1024.0 * 1024.0),
                vram_weight_budget as f64 / (1024.0 * 1024.0 * 1024.0),
                resident_vram_mib / 1024.0,
            );

            Ok(Self {
                rank,
                world_size,
                cfg,
                attention_backend,
                head_range,
                exec,
                pre_adapter,
                post_adapter,
                non_routed_bank,
                routed_bank,
                layers,
                routed_slabs,
                magcache: None,
                cached_moe_residual_bf16: None,
                cached_moe_residual_elems: 0,
                sequential_cfg,
                scoped_low_vram,
                f32_chunk_tokens,
                ffn_chunk_tokens,
                tier_plan,
                resident_vram_mib,
                states_dir: None,
            })
        }

        /// Writes the streams of all tokens, for a comparison with the original layer by layer.
        fn write_state(&self, name: &str, streams: &DitGpuBuf, bytes: usize) -> Result<()> {
            let Some(dir) = &self.states_dir else { return Ok(()) };
            let mut raw = vec![0u8; bytes];
            self.exec.download_from(streams, 0, &mut raw).map_err(map_strassen)?;
            Ok(std::fs::write(dir.join(name), raw)?)
        }

        fn make_disk_batch(
            routed_bank: &mut ThreeTierWeightBank,
            slab_id: u32,
            layout: &ExpertSlabLayout,
        ) -> Result<MoeExpertSlabBatch> {
            let handle = routed_bank.register_disk_slab(
                slab_id,
                layout.file_offset,
                layout.read_bytes as usize,
            );
            Ok(MoeExpertSlabBatch { slab: handle, experts: stored_experts(layout)? })
        }

        // --------------------------------------------------------------------
        // Per-Branch & Per-Modality GPU Dispatch Helpers
        // --------------------------------------------------------------------

        /// Run per-modality RMSNorm (BF16) across `[cond_shard | optional uncond_shard]`.
        #[allow(clippy::too_many_arguments)]
        fn run_modality_rms_norm_bf16(
            exec: &DitMoeGpuExecutor,
            x_ptr: u64,
            out_ptr: u64,
            slab_base: u64,
            weight_offs: &[usize],
            branches: &[BranchShardPlan],
            rows_per_token: usize,
            dim: usize,
            zero_centered: bool,
        ) -> Result<()> {
            let total_tokens: usize = branches.iter().map(|b| b.local_len).sum();
            if total_tokens == 0 {
                return Ok(());
            }
            if weight_offs.len() == 1 {
                let w_ptr = slab_base + weight_offs[0] as u64;
                return exec
                    .rms_norm_bf16(
                        x_ptr,
                        Some(w_ptr),
                        out_ptr,
                        total_tokens * rows_per_token,
                        dim,
                        MAGI2_NORM_EPS,
                        zero_centered,
                    )
                    .map_err(map_strassen);
            }
            let tok_bytes = (rows_per_token * dim * 2) as u64;
            let mut tok_cursor = 0usize;
            for branch in branches {
                for (m, &cnt) in branch.modality_sizes.iter().enumerate() {
                    if cnt == 0 {
                        continue;
                    }
                    let off = (tok_cursor as u64) * tok_bytes;
                    let w_ptr = slab_base + weight_offs[m.min(weight_offs.len() - 1)] as u64;
                    exec.rms_norm_bf16(
                        x_ptr + off,
                        Some(w_ptr),
                        out_ptr + off,
                        cnt * rows_per_token,
                        dim,
                        MAGI2_NORM_EPS,
                        zero_centered,
                    )
                    .map_err(map_strassen)?;
                    tok_cursor += cnt;
                }
            }
            Ok(())
        }

        /// Run per-modality or shared quantized linear across `[cond_shard | optional uncond_shard]`
        /// with automatic **Audio/Text BF16 Outlier Protection** on ConvRot-INT8 family weights.
        #[allow(clippy::too_many_arguments)]
        fn run_grouped_linear(
            exec: &mut DitMoeGpuExecutor,
            x_ptr: u64,
            y_ptr: u64,
            slab_base: u64,
            mats: &[QuantMatrixSlabLayout],
            branches: &[BranchShardPlan],
        ) -> Result<()> {
            let total_tokens: usize = branches.iter().map(|b| b.local_len).sum();
            if total_tokens == 0 || mats.is_empty() {
                return Ok(());
            }
            let in_f = mats[0].in_features;
            let out_f = mats[0].out_features;
            let in_row_bytes = (in_f * 2) as u64;
            let out_row_bytes = (out_f * 2) as u64;

            // Fast single-GEMM path when shared across modalities AND weight format does not need
            // ConvRot-INT8 audio/text outlier protection (`Bf16`, `F32`, or microscaled `NvFp4`).
            if mats.len() == 1 && !mats[0].format.is_convrot_int8_family() {
                let w = mats[0].resolve(slab_base);
                return exec
                    .linear_quantized(x_ptr, &w, y_ptr, total_tokens)
                    .map_err(map_strassen);
            }

            let mut tok_cursor = 0usize;
            for branch in branches {
                for (m, &cnt) in branch.modality_sizes.iter().enumerate() {
                    if cnt == 0 {
                        continue;
                    }
                    let mat = &mats[m.min(mats.len() - 1)];
                    let w = mat.resolve(slab_base);
                    let x_off = (tok_cursor as u64) * in_row_bytes;
                    let y_off = (tok_cursor as u64) * out_row_bytes;
                    if m == 0 {
                        exec.linear_quantized(x_ptr + x_off, &w, y_ptr + y_off, cnt)
                            .map_err(map_strassen)?;
                    } else {
                        // Audio (`m == 1`) & Text (`m == 2`): 2-plane residual outlier protection
                        // on ConvRot-INT8 family weights (no-op fast path for BF16/NVFP4).
                        exec.linear_quantized_outlier_protected(
                            x_ptr + x_off,
                            &w,
                            y_ptr + y_off,
                            cnt,
                        )
                        .map_err(map_strassen)?;
                    }
                    tok_cursor += cnt;
                }
            }
            Ok(())
        }

        /// Compute F32 attention output gate logits `[S_local, H_q]` for `linear_g`.
        #[allow(clippy::too_many_arguments)]
        fn run_linear_g_to_f32(
            exec: &mut DitMoeGpuExecutor,
            x_bf16_ptr: u64,
            f32_chunk_scratch: u64,
            f32_chunk_cap_tokens: usize,
            gate_f32_ptr: u64,
            slab_base: u64,
            mats: &[QuantMatrixSlabLayout],
            branches: &[BranchShardPlan],
        ) -> Result<()> {
            let total_tokens: usize = branches.iter().map(|b| b.local_len).sum();
            if total_tokens == 0 || mats.is_empty() {
                return Ok(());
            }
            let c = mats[0].in_features;
            let hq = mats[0].out_features;

            let dispatch_slice = |exec: &mut DitMoeGpuExecutor,
                                  mat: &QuantMatrixSlabLayout,
                                  tok_off: usize,
                                  cnt: usize|
             -> Result<()> {
                let w = mat.resolve(slab_base);
                let x_off_bf16 = (tok_off * c * 2) as u64;
                let g_off_f32 = (tok_off * hq * 4) as u64;
                match w.format {
                    DitQuantFormat::Bf16 => exec
                        .linear_bf16_to_f32(
                            x_bf16_ptr + x_off_bf16,
                            w.weight_ptr,
                            gate_f32_ptr + g_off_f32,
                            cnt,
                            hq,
                            c,
                        )
                        .map_err(map_strassen),
                    DitQuantFormat::F32 => {
                        let step = f32_chunk_cap_tokens.max(1);
                        let mut off = 0usize;
                        while off < cnt {
                            let take = (cnt - off).min(step);
                            let bx = x_bf16_ptr + ((tok_off + off) * c * 2) as u64;
                            let bg = gate_f32_ptr + ((tok_off + off) * hq * 4) as u64;
                            exec.cast_bf16_to_f32(bx, f32_chunk_scratch, take * c)
                                .map_err(map_strassen)?;
                            exec.linear_f32(f32_chunk_scratch, w.weight_ptr, bg, take, hq, c)
                                .map_err(map_strassen)?;
                            off += take;
                        }
                        Ok(())
                    }
                    _ => {
                        // Quantized linear_g fallback: compute BF16 then cast to F32.
                        let tmp = exec.alloc_buf(cnt * hq * 2).map_err(map_strassen)?;
                        exec.linear_quantized(x_bf16_ptr + x_off_bf16, &w, tmp.ptr(), cnt)
                            .map_err(map_strassen)?;
                        exec.cast_bf16_to_f32(tmp.ptr(), gate_f32_ptr + g_off_f32, cnt * hq)
                            .map_err(map_strassen)
                    }
                }
            };

            if mats.len() == 1 {
                return dispatch_slice(exec, &mats[0], 0, total_tokens);
            }
            let mut tok_cursor = 0usize;
            for branch in branches {
                for (m, &cnt) in branch.modality_sizes.iter().enumerate() {
                    if cnt == 0 {
                        continue;
                    }
                    dispatch_slice(exec, &mats[m.min(mats.len() - 1)], tok_cursor, cnt)?;
                    tok_cursor += cnt;
                }
            }
            Ok(())
        }

        /// Chunked Dense / Shared / Modality SwiGLU7 FFN (`gate_up -> swiglu7 -> down`), saving
        /// multi-GiB activation buffers while preserving Audio/Text BF16 outlier protection.
        #[allow(clippy::too_many_arguments)]
        fn run_chunked_swiglu_ffn(
            exec: &mut DitMoeGpuExecutor,
            x_ptr: u64,
            out_ptr: u64,
            gu_chunk_ptr: u64,
            act_chunk_ptr: u64,
            aux_chunk_ptr: u64,
            chunk_cap: usize,
            slab_base: u64,
            gate_up_mats: &[QuantMatrixSlabLayout],
            down_mats: &[QuantMatrixSlabLayout],
            branches: &[BranchShardPlan],
            inter: usize,
            interleaved: bool,
            accumulate: bool,
        ) -> Result<()> {
            let total_tokens: usize = branches.iter().map(|b| b.local_len).sum();
            if total_tokens == 0 || gate_up_mats.is_empty() || down_mats.is_empty() {
                return Ok(());
            }
            let c = gate_up_mats[0].in_features;
            let row_bytes = (c * 2) as u64;
            let step = chunk_cap.max(1);

            let run_seg = |exec: &mut DitMoeGpuExecutor,
                           tok_start: usize,
                           cnt: usize,
                           m: usize|
             -> Result<()> {
                let gu_mat = &gate_up_mats[m.min(gate_up_mats.len() - 1)];
                let dn_mat = &down_mats[m.min(down_mats.len() - 1)];
                let gu_w = gu_mat.resolve(slab_base);
                let dn_w = dn_mat.resolve(slab_base);
                let protect = m > 0;
                let mut off = 0usize;
                while off < cnt {
                    let take = (cnt - off).min(step);
                    let x_sub = x_ptr + ((tok_start + off) as u64) * row_bytes;
                    let y_sub = out_ptr + ((tok_start + off) as u64) * row_bytes;
                    if protect {
                        exec.linear_quantized_outlier_protected(x_sub, &gu_w, gu_chunk_ptr, take)
                            .map_err(map_strassen)?;
                    } else {
                        exec.linear_quantized(x_sub, &gu_w, gu_chunk_ptr, take)
                            .map_err(map_strassen)?;
                    }
                    exec.swiglu7_bf16(gu_chunk_ptr, act_chunk_ptr, take, inter, interleaved)
                        .map_err(map_strassen)?;
                    let dst = if accumulate { aux_chunk_ptr } else { y_sub };
                    if protect {
                        exec.linear_quantized_outlier_protected(act_chunk_ptr, &dn_w, dst, take)
                            .map_err(map_strassen)?;
                    } else {
                        exec.linear_quantized(act_chunk_ptr, &dn_w, dst, take)
                            .map_err(map_strassen)?;
                    }
                    if accumulate {
                        exec.add_residual_bf16(y_sub, aux_chunk_ptr, take, c)
                            .map_err(map_strassen)?;
                    }
                    off += take;
                }
                Ok(())
            };

            if gate_up_mats.len() == 1
                && down_mats.len() == 1
                && !gate_up_mats[0].format.is_convrot_int8_family()
                && !down_mats[0].format.is_convrot_int8_family()
            {
                return run_seg(exec, 0, total_tokens, 0);
            }

            let mut tok_cursor = 0usize;
            for branch in branches {
                for (m, &cnt) in branch.modality_sizes.iter().enumerate() {
                    if cnt == 0 {
                        continue;
                    }
                    run_seg(exec, tok_cursor, cnt, m)?;
                    tok_cursor += cnt;
                }
            }
            Ok(())
        }

        /// Compute GPU mHC pre-mix (`h_pre`, `h_post`, `h_res`, `branch_in`) for 4 streams using
        /// fixed-size F32 scratch chunks (`f32_chunk_a`, `f32_chunk_b`) instead of full-sequence F32.
        #[allow(clippy::too_many_arguments)]
        fn run_mhc_pre(
            exec: &mut DitMoeGpuExecutor,
            streams_bf16: u64,
            f32_chunk_a: u64,
            f32_chunk_b: u64,
            f32_chunk_cap: usize,
            h_all_f32: u64,
            h_pre_f32: u64,
            h_post_f32: u64,
            res_logits_f32: u64,
            h_res_f32: u64,
            branch_in_bf16: u64,
            slab_base: u64,
            mhc: &MhcBranchLayout,
            branches: &[BranchShardPlan],
            c: usize,
            n: usize,
        ) -> Result<()> {
            let total_tokens: usize = branches.iter().map(|b| b.local_len).sum();
            if total_tokens == 0 {
                return Ok(());
            }
            let width = n * c;
            let hc_out = 2 * n + n * n;
            let step = f32_chunk_cap.max(1);

            // 1 & 2. Chunked BF16->F32 cast + RMSNorm across `width` + linear `[chunk, width] -> [chunk, 2n+n^2]`.
            let run_mhc_seg = |exec: &mut DitMoeGpuExecutor,
                               tok_start: usize,
                               cnt: usize,
                               m: usize|
             -> Result<()> {
                let norm_w_ptr = mhc.norm_weight_f32.as_ref().map(|offs| {
                    slab_base + offs[m.min(offs.len() - 1)] as u64
                });
                let proj_w_ptr =
                    slab_base + mhc.proj_f32[m.min(mhc.proj_f32.len() - 1)] as u64;
                let mut off = 0usize;
                while off < cnt {
                    let take = (cnt - off).min(step);
                    let src_bf16 = streams_bf16 + ((tok_start + off) * width * 2) as u64;
                    let dst_all = h_all_f32 + ((tok_start + off) * hc_out * 4) as u64;
                    exec.cast_bf16_to_f32(src_bf16, f32_chunk_a, take * width)
                        .map_err(map_strassen)?;
                    exec.rms_norm_f32(
                        f32_chunk_a,
                        norm_w_ptr,
                        f32_chunk_b,
                        take,
                        width,
                        MAGI2_NORM_EPS,
                        if norm_w_ptr.is_some() {
                            mhc.zero_centered_norm
                        } else {
                            false
                        },
                    )
                    .map_err(map_strassen)?;
                    exec.linear_f32(f32_chunk_b, proj_w_ptr, dst_all, take, hc_out, width)
                        .map_err(map_strassen)?;
                    off += take;
                }
                Ok(())
            };

            let shared_norm = mhc
                .norm_weight_f32
                .as_ref()
                .is_none_or(|offs| offs.len() == 1);
            if shared_norm && mhc.proj_f32.len() == 1 {
                run_mhc_seg(exec, 0, total_tokens, 0)?;
            } else {
                let mut tok_cursor = 0usize;
                for branch in branches {
                    for (m, &cnt) in branch.modality_sizes.iter().enumerate() {
                        if cnt == 0 {
                            continue;
                        }
                        run_mhc_seg(exec, tok_cursor, cnt, m)?;
                        tok_cursor += cnt;
                    }
                }
            }
            exec.add_bias_f32(h_all_f32, slab_base + mhc.bias_f32 as u64, total_tokens, hc_out)
                .map_err(map_strassen)?;

            // 3. Slice `[S_local, 24]` -> `pre [S_local, 4]`, `post [S_local, 4]`, `res [S_local, 16]`
            let s64 = total_tokens as i64;
            let stride64 = hc_out as i64;
            exec.copy_strided(h_all_f32, h_pre_f32, &[s64, n as i64], &[stride64, 1], 4)
                .map_err(map_strassen)?;
            exec.copy_strided(
                h_all_f32 + (n * 4) as u64,
                h_post_f32,
                &[s64, n as i64],
                &[stride64, 1],
                4,
            )
            .map_err(map_strassen)?;
            exec.copy_strided(
                h_all_f32 + (2 * n * 4) as u64,
                res_logits_f32,
                &[s64, (n * n) as i64],
                &[stride64, 1],
                4,
            )
            .map_err(map_strassen)?;

            // 4. `h_pre = sigmoid(pre)`, `h_post = 2*sigmoid(post)`, `h_res = sinkhorn20(res)`,
            //    `branch_in = mhc_pre_mix4(streams, h_pre)`.
            exec.sigmoid_f32(h_pre_f32, h_pre_f32, total_tokens * n, false)
                .map_err(map_strassen)?;
            exec.sigmoid_f32(h_post_f32, h_post_f32, total_tokens * n, true)
                .map_err(map_strassen)?;
            exec.mhc_sinkhorn20_4x4(
                res_logits_f32,
                h_res_f32,
                total_tokens,
                mhc.row_softmax_init,
            )
            .map_err(map_strassen)?;
            exec.mhc_pre_mix4(streams_bf16, h_pre_f32, branch_in_bf16, total_tokens, c)
                .map_err(map_strassen)?;
            Ok(())
        }

        /// Build per-branch local RoPE `(cos, sin)` F32 tables matching `cfg.use_multimodal_rope`
        /// (4-axis Flagship or 3-axis Preview/Refiner, pre-permuted for Refiner block order).
        fn build_branch_rope_cos_sin(
            &self,
            grid: [usize; 3],
            fps: f64,
            audio_len: usize,
            text_len: usize,
            shard: &BranchShardPlan,
            refiner_plan: Option<&RefinerBlockWindowPlan>,
        ) -> Result<(Vec<f32>, Vec<f32>, usize)> {
            let rope = FourierRope::new(self.cfg.rope_input_dim(), self.cfg.use_multimodal_rope)?;
            let stride = rope.coord_stride();
            let rot_dim = rope.feature_dim();
            let dp = &self.cfg.eval.data_proxy;
            let t_stride = self.cfg.eval.vae_stride[0];

            let mut full_coords = if self.cfg.use_multimodal_rope {
                build_multimodal_coords(
                    dp,
                    grid,
                    fps,
                    t_stride,
                    audio_len,
                    text_len,
                    &ReferenceCoordSpecs::default(),
                    0,
                )?
            } else {
                // Verbatim `SandAI-org/MAGI-2-preview/inference/pipeline/preview_data_proxy.py:283-305`:
                // - video: integer `0..T-1`, `ref = grid` (`spatial_rope_interpolation = "extra"`)
                // - audio: integer `0..A-1`, `ref_t = (A - 1) / 8 + 1`
                // - text:  `ref = (1, 1, 1)`, `offset_t = -text_len` (Preview) or `0` (Refiner)
                let mut all = Vec::new();
                all.extend(build_grid_coords_3axis(grid, grid, None)?);
                if audio_len > 0 {
                    let magic_audio_ref_t = (audio_len.saturating_sub(1)) / 8 + 1;
                    all.extend(build_grid_coords_3axis(
                        [audio_len, 1, 1],
                        [magic_audio_ref_t, 1, 1],
                        None,
                    )?);
                }
                if text_len > 0 {
                    let t_offset = if self.cfg.variant == Magi2Variant::Refiner7B {
                        0.0_f32
                    } else {
                        -(text_len as f32)
                    };
                    let text_t: Vec<f32> = (0..text_len).map(|i| (i as f32) + t_offset).collect();
                    all.extend(build_grid_coords_3axis(
                        [text_len, 1, 1],
                        [1, 1, 1],
                        Some(&text_t),
                    )?);
                }
                all
            };

            // If Refiner 3D block-window permutation is active, permute video coordinate rows identically.
            if let Some(rp) = refiner_plan {
                let v_tok = rp.block_to_raster.len();
                let mut permuted = full_coords.clone();
                for (blk_pos, &raster_pos) in rp.block_to_raster.iter().enumerate() {
                    permuted[blk_pos * stride..(blk_pos + 1) * stride].copy_from_slice(
                        &full_coords[raster_pos * stride..(raster_pos + 1) * stride],
                    );
                }
                full_coords[..v_tok * stride].copy_from_slice(&permuted[..v_tok * stride]);
            }

            let s = shard.global_range.start;
            let e = shard.global_range.end;
            let local_coords = &full_coords[s * stride..e * stride];
            let (cos, sin) = rope.forward_cos_sin(local_coords)?;
            Ok((cos, sin, rot_dim))
        }

        // --------------------------------------------------------------------
        // Complete Single-Step Denoising Forward Pass (PreAdapter -> L0..N -> PostAdapter)
        // --------------------------------------------------------------------

        fn run_step(&mut self, payload: &RankStepPayload) -> Result<RankStepOutput> {
            let [_vc, vt, vh, vw] = payload.video_shape;
            let video_tokens = vt * vh * vw;
            let audio_tokens = payload.audio_shape[0];
            let cond_shard = plan_branch_shard(
                video_tokens,
                audio_tokens,
                payload.prompt_seq_len,
                self.rank,
                self.world_size,
            );
            let uncond_shard = if payload.use_cfg {
                Some(plan_branch_shard(
                    video_tokens,
                    audio_tokens,
                    payload.null_prompt_seq_len,
                    self.rank,
                    self.world_size,
                ))
            } else {
                None
            };

            if payload.use_cfg && self.sequential_cfg {
                let u_shard = uncond_shard.clone().expect("use_cfg implies uncond_shard");
                let mut out_c = self.run_step_branches(payload, &[(0usize, cond_shard.clone())], false)?;
                let out_u = self.run_step_branches(payload, &[(1usize, u_shard)], false)?;
                out_c.uncond_shard = uncond_shard;
                out_c.uncond_video_tokens = out_u.uncond_video_tokens;
                out_c.uncond_audio_tokens = out_u.uncond_audio_tokens;
                out_c.metrics.step_ms += out_u.metrics.step_ms;
                out_c.metrics.attn_ms += out_u.metrics.attn_ms;
                out_c.metrics.moe_ms += out_u.metrics.moe_ms;
                out_c.metrics.comm_ms += out_u.metrics.comm_ms;
                out_c.metrics.disk_read_bytes += out_u.metrics.disk_read_bytes;
                out_c.metrics.h2d_bytes += out_u.metrics.h2d_bytes;
                out_c.metrics.peak_vram_bytes =
                    out_c.metrics.peak_vram_bytes.max(out_u.metrics.peak_vram_bytes);
                out_c.metrics.disk_streamed_slabs += out_u.metrics.disk_streamed_slabs;
                return Ok(out_c);
            }

            let mut specs = Vec::with_capacity(2);
            specs.push((0usize, cond_shard.clone()));
            if let Some(ref u) = uncond_shard {
                specs.push((1usize, u.clone()));
            }
            let mut out = self.run_step_branches(payload, &specs, payload.magcache_skip_allowed)?;
            out.cond_shard = cond_shard;
            out.uncond_shard = uncond_shard;
            Ok(out)
        }

        fn run_step_branches(
            &mut self,
            payload: &RankStepPayload,
            branch_specs: &[(usize, BranchShardPlan)],
            magcache_allowed: bool,
        ) -> Result<RankStepOutput> {
            let t_step = Instant::now();
            self.exec.take_metrics(); // reset counters for this pass

            let c = self.cfg.hidden_size;
            let d = self.cfg.head_dim;
            let hq = self.cfg.num_heads_q;
            let hkv = self.cfg.num_heads_kv;
            let q_size = hq * d;
            let kv_size = hkv * d;
            let total_qkv = q_size + 2 * kv_size;
            let n_streams = self.cfg.mhc.num_stream;
            let width = self.cfg.residual_width();
            let zero_centered = self.cfg.zero_centered_rms_norm;

            let [_vc, vt, vh, vw] = payload.video_shape;
            let audio_tokens = payload.audio_shape[0];
            let branches: Vec<BranchShardPlan> =
                branch_specs.iter().map(|(_, b)| b.clone()).collect();
            let s_local: usize = branches.iter().map(|b| b.local_len).sum();
            let attn_scale = (d as f32).sqrt().recip();

            // Fixed-size F32 & FFN scratch chunks (saves ~17 GiB vs full-sequence F32 buffers!).
            let f32_chunk_cap = self.f32_chunk_tokens.min(s_local.max(1));
            let f32_chunk_a = self
                .exec
                .alloc_buf(f32_chunk_cap * width * 4)
                .map_err(map_strassen)?;
            let f32_chunk_b = self
                .exec
                .alloc_buf(f32_chunk_cap * width * 4)
                .map_err(map_strassen)?;

            // 1. Chunked PreAdapter on GPU (F32) + channel `0..64` sinusoidal time overwrite -> BF16 streams.
            let streams_bf16 = self.exec.alloc_buf(s_local * width * 2).map_err(map_strassen)?;

            let time_dim = self.cfg.eval.data_proxy.time_channel_dim;
            let video_t_per_frame = vec![payload.video_t; vt];
            let video_tokens = vt * vh * vw;

            let mut row_cursor = 0usize;
            for (orig_b_idx, branch) in branch_specs {
                let b_idx = *orig_b_idx;
                let text_src: &[f32] = if b_idx == 0 {
                    &payload.prompt_embeds
                } else {
                    payload.null_prompt_embeds.as_deref().ok_or_else(|| {
                        Magi2Error::Config("use_cfg=true requires null_prompt_embeds".into())
                    })?
                };
                let text_len = if b_idx == 0 {
                    payload.prompt_seq_len
                } else {
                    payload.null_prompt_seq_len
                };

                // Exact step sinusoidal time features sliced to this rank's shard.
                let full_tf = build_step_time_features(
                    time_dim,
                    &video_t_per_frame,
                    vh * vw,
                    audio_tokens,
                    payload.audio_t,
                    video_tokens + audio_tokens + text_len,
                    video_tokens + audio_tokens + text_len,
                )?;
                let mut tf_for_branch = full_tf;
                if let Some(rp) = payload.refiner_plans.get(b_idx) {
                    let mut perm_tf = tf_for_branch.clone();
                    for (blk_pos, &raster_pos) in rp.block_to_raster.iter().enumerate() {
                        perm_tf[blk_pos * time_dim..(blk_pos + 1) * time_dim].copy_from_slice(
                            &tf_for_branch[raster_pos * time_dim..(raster_pos + 1) * time_dim],
                        );
                    }
                    tf_for_branch = perm_tf;
                }
                let branch_tf = &tf_for_branch[branch.global_range.start * time_dim
                    ..branch.global_range.end * time_dim];
                let mut branch_row = 0usize;

                // Helper to chunked-embed a modality slice, overwrite time channels, and cast to streams_bf16.
                let mut embed_modality_chunks = |src_f32: &[f32],
                                                 in_ch: usize,
                                                 cnt: usize,
                                                 w_ptr: u64,
                                                 b_ptr: u64|
                 -> Result<()> {
                    let mut off = 0usize;
                    while off < cnt {
                        let take = (cnt - off).min(f32_chunk_cap);
                        let sub = &src_f32[off * in_ch..(off + take) * in_ch];
                        let d_in = self.exec.upload_buf(&f32_to_le_bytes(sub)).map_err(map_strassen)?;
                        self.exec
                            .linear_f32(d_in.ptr(), w_ptr, f32_chunk_a.ptr(), take, width, in_ch)
                            .map_err(map_strassen)?;
                        self.exec
                            .add_bias_f32(f32_chunk_a.ptr(), b_ptr, take, width)
                            .map_err(map_strassen)?;
                        if time_dim > 0 {
                            let tf_sub = &branch_tf
                                [(branch_row + off) * time_dim..(branch_row + off + take) * time_dim];
                            let d_tf = self
                                .exec
                                .upload_buf(&f32_to_le_bytes(tf_sub))
                                .map_err(map_strassen)?;
                            self.exec
                                .memcpy_2d_dtod(
                                    f32_chunk_a.ptr(),
                                    width * 4,
                                    d_tf.ptr(),
                                    time_dim * 4,
                                    time_dim * 4,
                                    take,
                                )
                                .map_err(map_strassen)?;
                        }
                        let dst_bf16 =
                            streams_bf16.ptr() + ((row_cursor + off) * width * 2) as u64;
                        self.exec
                            .cast_f32_to_bf16(f32_chunk_a.ptr(), dst_bf16, take * width)
                            .map_err(map_strassen)?;
                        off += take;
                    }
                    row_cursor += cnt;
                    branch_row += cnt;
                    Ok(())
                };

                // Video embedder
                if !branch.video_global.is_empty() {
                    let v_cnt = branch.video_global.len();
                    let v_ch = self.cfg.video_in_channels;
                    let v_slice = &payload.video_tokens
                        [branch.video_global.start * v_ch..branch.video_global.end * v_ch];
                    embed_modality_chunks(
                        v_slice,
                        v_ch,
                        v_cnt,
                        self.pre_adapter.video_w.ptr(),
                        self.pre_adapter.video_b.ptr(),
                    )?;
                }
                // Audio embedder
                if !branch.audio_global.is_empty() {
                    let a_cnt = branch.audio_global.len();
                    let a_ch = self.cfg.audio_in_channels;
                    let a_w = self.pre_adapter.audio_w.as_ref().ok_or_else(|| {
                        Magi2Error::Config("checkpoint missing pre_adapter.audio_embedder.weight".into())
                    })?;
                    let a_b = self.pre_adapter.audio_b.as_ref().ok_or_else(|| {
                        Magi2Error::Config("checkpoint missing pre_adapter.audio_embedder.bias".into())
                    })?;
                    let a_slice = &payload.audio_latent
                        [branch.audio_global.start * a_ch..branch.audio_global.end * a_ch];
                    embed_modality_chunks(a_slice, a_ch, a_cnt, a_w.ptr(), a_b.ptr())?;
                }
                // Text embedder
                if !branch.text_global.is_empty() {
                    let t_cnt = branch.text_global.len();
                    let t_ch = self.cfg.text_in_channels;
                    let t_slice =
                        &text_src[branch.text_global.start * t_ch..branch.text_global.end * t_ch];
                    embed_modality_chunks(
                        t_slice,
                        t_ch,
                        t_cnt,
                        self.pre_adapter.text_w.ptr(),
                        self.pre_adapter.text_b.ptr(),
                    )?;
                }
            }

            // 2. Build & upload per-branch RoPE `(cos, sin)` tables once for all layers.
            let mut branch_ropes: Vec<(DitGpuBuf, DitGpuBuf, usize)> =
                Vec::with_capacity(branch_specs.len());
            for (orig_b_idx, branch) in branch_specs {
                let b_idx = *orig_b_idx;
                let text_len = if b_idx == 0 {
                    payload.prompt_seq_len
                } else {
                    payload.null_prompt_seq_len
                };
                let (cos, sin, rot_dim) = self.build_branch_rope_cos_sin(
                    [vt, vh, vw],
                    payload.fps,
                    audio_tokens,
                    text_len,
                    branch,
                    payload.refiner_plans.get(b_idx).map(Arc::as_ref),
                )?;
                let d_cos = self.exec.upload_buf(&f32_to_le_bytes(&cos)).map_err(map_strassen)?;
                let d_sin = self.exec.upload_buf(&f32_to_le_bytes(&sin)).map_err(map_strassen)?;
                branch_ropes.push((d_cos, d_sin, rot_dim));
            }

            // Optional Refiner 3D block-window GPU neighbor index buffers (per branch, once per step).
            let mut refiner_kv_bufs_per_branch: Vec<Vec<DitGpuBuf>> =
                Vec::with_capacity(payload.refiner_plans.len());
            let mut refiner_kv_ptrs_per_branch: Vec<Vec<u64>> =
                Vec::with_capacity(payload.refiner_plans.len());
            let mut refiner_kv_counts_per_branch: Vec<Vec<usize>> =
                Vec::with_capacity(payload.refiner_plans.len());
            for rp in &payload.refiner_plans {
                let bufs: Vec<DitGpuBuf> = rp
                    .block_kv_indices
                    .iter()
                    .map(|idx| self.exec.upload_buf(&i32_to_le_bytes(idx)).map_err(map_strassen))
                    .collect::<Result<Vec<_>>>()?;
                let ptrs: Vec<u64> = bufs.iter().map(DitGpuBuf::ptr).collect();
                let cnts: Vec<usize> = rp.block_kv_indices.iter().map(Vec::len).collect();
                refiner_kv_bufs_per_branch.push(bufs);
                refiner_kv_ptrs_per_branch.push(ptrs);
                refiner_kv_counts_per_branch.push(cnts);
            }
            let _keep_refiner_kv_bufs_alive = &refiner_kv_bufs_per_branch;

            // 3. Allocate reusable per-step activation buffers (strictly sized to local shard!).
            let branch_in = self.exec.alloc_buf(s_local * c * 2).map_err(map_strassen)?;
            let x_norm = self.exec.alloc_buf(s_local * c * 2).map_err(map_strassen)?;
            let branch_out = self.exec.alloc_buf(s_local * c * 2).map_err(map_strassen)?;

            let alloc_attn_bufs = |exec: &DitMoeGpuExecutor| -> Result<(
                DitGpuBuf,
                DitGpuBuf,
                DitGpuBuf,
                DitGpuBuf,
                DitGpuBuf,
                DitGpuBuf,
            )> {
                Ok((
                    exec.alloc_buf(s_local * total_qkv * 2).map_err(map_strassen)?,
                    exec.alloc_buf(s_local * q_size * 2).map_err(map_strassen)?,
                    exec.alloc_buf(s_local * kv_size * 2).map_err(map_strassen)?,
                    exec.alloc_buf(s_local * kv_size * 2).map_err(map_strassen)?,
                    exec.alloc_buf(s_local * q_size * 2).map_err(map_strassen)?,
                    exec.alloc_buf(s_local * hq * 4).map_err(map_strassen)?,
                ))
            };
            let persistent_attn_bufs = if !self.scoped_low_vram {
                Some(alloc_attn_bufs(&self.exec)?)
            } else {
                None
            };

            // mHC small control buffers (only allocated when mHC is enabled)
            let mhc_enabled = self.cfg.mhc.style != MhcStyle::None;
            let hc_out = 2 * n_streams + n_streams * n_streams;
            let mhc_all_f32 = if mhc_enabled {
                Some(self.exec.alloc_buf(s_local * hc_out * 4).map_err(map_strassen)?)
            } else {
                None
            };
            let mhc_pre_f32 = if mhc_enabled {
                Some(self.exec.alloc_buf(s_local * n_streams * 4).map_err(map_strassen)?)
            } else {
                None
            };
            let mhc_post_f32 = if mhc_enabled {
                Some(self.exec.alloc_buf(s_local * n_streams * 4).map_err(map_strassen)?)
            } else {
                None
            };
            let mhc_res_logits_f32 = if mhc_enabled {
                Some(self.exec.alloc_buf(s_local * n_streams * n_streams * 4).map_err(map_strassen)?)
            } else {
                None
            };
            let mhc_res_f32 = if mhc_enabled {
                Some(self.exec.alloc_buf(s_local * n_streams * n_streams * 4).map_err(map_strassen)?)
            } else {
                None
            };

            // Fixed-size chunked Dense / Shared / Modality FFN scratch buffers (saves ~4.7 GiB!)
            let max_inter = self
                .cfg
                .moe
                .as_ref()
                .map_or(self.cfg.intermediate_size, |m| {
                    self.cfg
                        .intermediate_size
                        .max(m.shared_expert_intermediate_size)
                        .max(m.modality_specific_expert_intermediate_size)
                });
            let ffn_chunk_cap = self.ffn_chunk_tokens.min(s_local.max(1));
            let ffn_gu_buf = self
                .exec
                .alloc_buf(ffn_chunk_cap * 2 * max_inter * 2)
                .map_err(map_strassen)?;
            let ffn_act_buf = self
                .exec
                .alloc_buf(ffn_chunk_cap * max_inter * 2)
                .map_err(map_strassen)?;
            let ffn_aux_out = self
                .exec
                .alloc_buf(ffn_chunk_cap * c * 2)
                .map_err(map_strassen)?;

            // MoE Head-EP buffers (zero-copy `world_size == 1`, scoped under `scoped_low_vram`!)
            let alloc_moe_bufs = |exec: &DitMoeGpuExecutor| -> Result<Option<(
                DitGpuBuf,
                DitGpuBuf,
                Option<DitGpuBuf>,
                Option<DitGpuBuf>,
                Option<DitGpuBuf>,
                Option<DitGpuBuf>,
            )>> {
                if let Some(ref moe) = self.cfg.moe {
                    let mid = moe.moe_hidden_size(c);
                    let d_head = moe.head_dim(c);
                    let owned_h = self.head_range.len();
                    let global_tokens_all: usize = branches.iter().map(|b| b.global_total).sum();
                    let split_buf = exec.alloc_buf(s_local * mid * 2).map_err(map_strassen)?;
                    let merge_in_buf = exec.alloc_buf(s_local * mid * 2).map_err(map_strassen)?;
                    let need_ep = owned_h > 0 && self.world_size > 1;
                    let ep_in = if need_ep {
                        Some(
                            exec.alloc_buf(global_tokens_all * owned_h * d_head * 2)
                                .map_err(map_strassen)?,
                        )
                    } else {
                        None
                    };
                    let ep_out = if need_ep {
                        Some(
                            exec.alloc_buf(global_tokens_all * owned_h * d_head * 2)
                                .map_err(map_strassen)?,
                        )
                    } else {
                        None
                    };
                    let need_contig = owned_h > 1;
                    let head_x_contig = if need_contig {
                        Some(
                            exec.alloc_buf(global_tokens_all * d_head * 2)
                                .map_err(map_strassen)?,
                        )
                    } else {
                        None
                    };
                    let head_y_contig = if need_contig {
                        Some(
                            exec.alloc_buf(global_tokens_all * d_head * 2)
                                .map_err(map_strassen)?,
                        )
                    } else {
                        None
                    };
                    Ok(Some((
                        split_buf,
                        merge_in_buf,
                        ep_in,
                        ep_out,
                        head_x_contig,
                        head_y_contig,
                    )))
                } else {
                    Ok(None)
                }
            };
            let persistent_moe_bufs = if !self.scoped_low_vram {
                alloc_moe_bufs(&self.exec)?
            } else {
                None
            };

            // 4. Initialize synchronized Rank-0 MagCache controller on step 0 if enabled.
            if magcache_allowed && self.rank == 0 && payload.step_idx == 0 {
                let mc_cfg = match self.cfg.variant {
                    Magi2Variant::Preview114B => MagCacheConfig::conservative_preview(),
                    Magi2Variant::Flagship482B => MagCacheConfig::conservative_flagship(),
                    Magi2Variant::Refiner7B => MagCacheConfig::disabled(),
                };
                self.magcache = Some(MagCacheController::new(mc_cfg, payload.total_steps));
                self.cached_moe_residual_bf16 = None;
                self.cached_moe_residual_elems = 0;
            } else if payload.step_idx == 0 {
                self.cached_moe_residual_bf16 = None;
                self.cached_moe_residual_elems = 0;
            }

            let num_layers = self.layers.len();
            if num_layers > 0 {
                let h0 = self.layers[0].slab_handle;
                self.non_routed_bank.prefetch_slab(h0, 0).map_err(map_strassen)?;
            }

            let mut layer1_probe: Option<Vec<f32>> = None;
            let mut moe_skipped = false;
            let mut h2_snapshot_bf16: Option<Vec<u8>> = None;
            let mut layer_idx = 0usize;
            self.write_state("state_in.bin", &streams_bf16, s_local * width * 2)?;

            // 5. Transformer Layer Loop (`0..num_layers`, with First-Block Residual Cache `--magcache`).
            while layer_idx < num_layers {
                let slot = layer_idx & 1;
                if layer_idx + 1 < num_layers {
                    let next_h = self.layers[layer_idx + 1].slab_handle;
                    self.non_routed_bank
                        .prefetch_slab(next_h, (layer_idx + 1) & 1)
                        .map_err(map_strassen)?;
                }

                let slab_handle = self.layers[layer_idx].slab_handle;
                let slab_base = self
                    .non_routed_bank
                    .acquire_slab_device_ptr(slab_handle, slot)
                    .map_err(map_strassen)?;

                // --- 5a. Attention mHC pre-mix (or identity for Refiner) ---
                let attn_x_ptr = if let Some(ref mhc) = self.layers[layer_idx].mhc {
                    Self::run_mhc_pre(
                        &mut self.exec,
                        streams_bf16.ptr(),
                        f32_chunk_a.ptr(),
                        f32_chunk_b.ptr(),
                        f32_chunk_cap,
                        mhc_all_f32.as_ref().expect("mhc_all").ptr(),
                        mhc_pre_f32.as_ref().expect("mhc_pre").ptr(),
                        mhc_post_f32.as_ref().expect("mhc_post").ptr(),
                        mhc_res_logits_f32.as_ref().expect("mhc_res_logits").ptr(),
                        mhc_res_f32.as_ref().expect("mhc_res").ptr(),
                        branch_in.ptr(),
                        slab_base,
                        &mhc.attn,
                        &branches,
                        c,
                        n_streams,
                    )?;
                    branch_in.ptr()
                } else {
                    streams_bf16.ptr()
                };

                // --- 5b. MagiAttention ---
                {
                    let scoped_attn = if persistent_attn_bufs.is_none() {
                        Some(alloc_attn_bufs(&self.exec)?)
                    } else {
                        None
                    };
                    let (qkv_buf, q_buf, k_buf, v_buf, attn_out, gate_f32) = persistent_attn_bufs
                        .as_ref()
                        .or(scoped_attn.as_ref())
                        .expect("attn_bufs");

                    let attn = &self.layers[layer_idx].attn;
                    Self::run_modality_rms_norm_bf16(
                        &self.exec,
                        attn_x_ptr,
                        x_norm.ptr(),
                        slab_base,
                        &attn.pre_norm_bf16,
                        &branches,
                        1,
                        c,
                        zero_centered,
                    )?;
                    if let Some(ref lin_g) = attn.linear_g {
                        Self::run_linear_g_to_f32(
                            &mut self.exec,
                            x_norm.ptr(),
                            f32_chunk_a.ptr(),
                            f32_chunk_cap,
                            gate_f32.ptr(),
                            slab_base,
                            lin_g,
                            &branches,
                        )?;
                    }
                    Self::run_grouped_linear(
                        &mut self.exec,
                        x_norm.ptr(),
                        qkv_buf.ptr(),
                        slab_base,
                        &attn.linear_qkv,
                        &branches,
                    )?;

                    // De-interleave QKV `[S_local, q_size + 2*kv_size]` -> Q, K, V
                    let s64 = s_local as i64;
                    let qkv_stride = total_qkv as i64;
                    if s_local > 0 {
                        self.exec
                            .copy_strided(
                                qkv_buf.ptr(),
                                q_buf.ptr(),
                                &[s64, q_size as i64],
                                &[qkv_stride, 1],
                                2,
                            )
                            .map_err(map_strassen)?;
                        self.exec
                            .copy_strided(
                                qkv_buf.ptr() + (q_size * 2) as u64,
                                k_buf.ptr(),
                                &[s64, kv_size as i64],
                                &[qkv_stride, 1],
                                2,
                            )
                            .map_err(map_strassen)?;
                        self.exec
                            .copy_strided(
                                qkv_buf.ptr() + ((q_size + kv_size) * 2) as u64,
                                v_buf.ptr(),
                                &[s64, kv_size as i64],
                                &[qkv_stride, 1],
                                2,
                            )
                            .map_err(map_strassen)?;
                    }

                    // Per-modality Q/K head RMSNorm
                    Self::run_modality_rms_norm_bf16(
                        &self.exec,
                        q_buf.ptr(),
                        q_buf.ptr(),
                        slab_base,
                        &attn.q_norm_bf16,
                        &branches,
                        hq,
                        d,
                        zero_centered,
                    )?;
                    Self::run_modality_rms_norm_bf16(
                        &self.exec,
                        k_buf.ptr(),
                        k_buf.ptr(),
                        slab_base,
                        &attn.k_norm_bf16,
                        &branches,
                        hkv,
                        d,
                        zero_centered,
                    )?;

                    // Per-branch RoPE + Attention (isolated per CFG branch so cond & uncond NEVER attend!)
                    let sinks_ptr = attn.sinks_f32.map(|off| slab_base + off as u64);
                    let has_gate = attn.linear_g.is_some();
                    let is_local_window = self.cfg.is_local_attn_layer(layer_idx)
                        && !payload.refiner_plans.is_empty();

                    let mut b_tok_off = 0usize;
                    for (local_b_idx, (orig_b_idx, branch)) in branch_specs.iter().enumerate() {
                        let (d_cos, d_sin, rot_dim) = &branch_ropes[local_b_idx];
                        let rot_dim = *rot_dim;
                        let q_b = q_buf.ptr() + (b_tok_off * q_size * 2) as u64;
                        let k_b = k_buf.ptr() + (b_tok_off * kv_size * 2) as u64;
                        let v_b = v_buf.ptr() + (b_tok_off * kv_size * 2) as u64;
                        let o_b = attn_out.ptr() + (b_tok_off * q_size * 2) as u64;
                        let g_b = if has_gate {
                            Some(gate_f32.ptr() + (b_tok_off * hq * 4) as u64)
                        } else {
                            None
                        };

                        if branch.local_len > 0 {
                            self.exec
                                .partial_rope_bf16(
                                    q_b,
                                    d_cos.ptr(),
                                    d_sin.ptr(),
                                    1,
                                    branch.local_len,
                                    hq,
                                    d,
                                    rot_dim,
                                )
                                .map_err(map_strassen)?;
                            self.exec
                                .partial_rope_bf16(
                                    k_b,
                                    d_cos.ptr(),
                                    d_sin.ptr(),
                                    1,
                                    branch.local_len,
                                    hkv,
                                    d,
                                    rot_dim,
                                )
                                .map_err(map_strassen)?;
                        }

                        let attn_cfg = DitAttentionConfig {
                            backend: self.attention_backend,
                            batch: 1,
                            heads_q: hq,
                            heads_kv: hkv,
                            seq_q: branch.global_total,
                            seq_k: branch.global_total,
                            head_dim: d,
                            scale: attn_scale,
                            causal: false,
                            gate_is_f32: true,
                            gate_per_head: true,
                            use_ulysses_sp: self.world_size > 1,
                        };

                        if is_local_window {
                            let rp = &payload.refiner_plans[*orig_b_idx];
                            self.exec
                                .attention_block_window_bf16(
                                    q_b,
                                    k_b,
                                    v_b,
                                    o_b,
                                    g_b,
                                    attn_cfg,
                                    &rp.block_q_starts,
                                    &rp.block_q_counts,
                                    &refiner_kv_ptrs_per_branch[*orig_b_idx],
                                    &refiner_kv_counts_per_branch[*orig_b_idx],
                                    rp.text_q_start,
                                    rp.text_q_count,
                                )
                                .map_err(map_strassen)?;
                        } else {
                            self.exec
                                .attention_with_sinks_gate(
                                    q_b,
                                    k_b,
                                    v_b,
                                    o_b,
                                    sinks_ptr,
                                    g_b,
                                    attn_cfg,
                                )
                                .map_err(map_strassen)?;
                        }
                        b_tok_off += branch.local_len;
                    }

                    // Output projection `linear_proj`
                    Self::run_grouped_linear(
                        &mut self.exec,
                        attn_out.ptr(),
                        branch_out.ptr(),
                        slab_base,
                        &attn.linear_proj,
                        &branches,
                    )?;
                    if scoped_attn.is_some() {
                        self.exec.sync_compute().map_err(map_strassen)?;
                    }
                }

                // --- 5c. Attention mHC post-update (or standard residual for Refiner) ---
                if self.layers[layer_idx].mhc.is_some() {
                    self.exec
                        .mhc_post_update4(
                            streams_bf16.ptr(),
                            branch_out.ptr(),
                            mhc_res_f32.as_ref().expect("mhc_res").ptr(),
                            mhc_post_f32.as_ref().expect("mhc_post").ptr(),
                            streams_bf16.ptr(),
                            s_local,
                            c,
                        )
                        .map_err(map_strassen)?;
                } else {
                    self.exec
                        .add_residual_bf16(streams_bf16.ptr(), branch_out.ptr(), s_local, c)
                        .map_err(map_strassen)?;
                }

                // --- 5d. MLP mHC pre-mix ---
                let mlp_x_ptr = if let Some(ref mhc) = self.layers[layer_idx].mhc {
                    Self::run_mhc_pre(
                        &mut self.exec,
                        streams_bf16.ptr(),
                        f32_chunk_a.ptr(),
                        f32_chunk_b.ptr(),
                        f32_chunk_cap,
                        mhc_all_f32.as_ref().expect("mhc_all").ptr(),
                        mhc_pre_f32.as_ref().expect("mhc_pre").ptr(),
                        mhc_post_f32.as_ref().expect("mhc_post").ptr(),
                        mhc_res_logits_f32.as_ref().expect("mhc_res_logits").ptr(),
                        mhc_res_f32.as_ref().expect("mhc_res").ptr(),
                        branch_in.ptr(),
                        slab_base,
                        &mhc.mlp,
                        &branches,
                        c,
                        n_streams,
                    )?;
                    branch_in.ptr()
                } else {
                    streams_bf16.ptr()
                };

                // --- 5e. MLP (Dense or Multi-Head MoE with Head-EP) ---
                match &self.layers[layer_idx].mlp {
                    MlpLayerLayout::Dense {
                        pre_norm_bf16,
                        gate_up,
                        down,
                        interleaved,
                    } => {
                        let inter = self.cfg.intermediate_size;
                        Self::run_modality_rms_norm_bf16(
                            &self.exec,
                            mlp_x_ptr,
                            x_norm.ptr(),
                            slab_base,
                            pre_norm_bf16,
                            &branches,
                            1,
                            c,
                            zero_centered,
                        )?;
                        Self::run_chunked_swiglu_ffn(
                            &mut self.exec,
                            x_norm.ptr(),
                            branch_out.ptr(),
                            ffn_gu_buf.ptr(),
                            ffn_act_buf.ptr(),
                            ffn_aux_out.ptr(),
                            ffn_chunk_cap,
                            slab_base,
                            gate_up,
                            down,
                            &branches,
                            inter,
                            *interleaved,
                            false,
                        )?;
                    }
                    MlpLayerLayout::MoE {
                        pre_norm_bf16,
                        split_linear,
                        merge_linear,
                        router_weights,
                        expert_biases_f32,
                        shared_gate_up,
                        shared_down,
                        modality_gate_up,
                        modality_down,
                        shared_interleaved,
                    } => {
                        let moe_cfg = self.cfg.moe.as_ref().expect("MoE config");
                        let mid = moe_cfg.moe_hidden_size(c);
                        let d_head = moe_cfg.head_dim(c);
                        let num_heads = moe_cfg.num_heads;
                        let owned_h = self.head_range.len();
                        let global_tokens_all: usize =
                            branches.iter().map(|b| b.global_total).sum();

                        Self::run_modality_rms_norm_bf16(
                            &self.exec,
                            mlp_x_ptr,
                            x_norm.ptr(),
                            slab_base,
                            pre_norm_bf16,
                            &branches,
                            1,
                            c,
                            zero_centered,
                        )?;

                        let scoped_moe = if persistent_moe_bufs.is_none() {
                            alloc_moe_bufs(&self.exec)?
                        } else {
                            None
                        };
                        let (
                            split_buf,
                            merge_in_buf,
                            ep_in_opt,
                            ep_out_opt,
                            head_x_opt,
                            head_y_opt,
                        ) = persistent_moe_bufs
                            .as_ref()
                            .or(scoped_moe.as_ref())
                            .expect("moe_bufs");

                        // 1. Optional `split_linear`
                        let split_out_ptr = if let Some(sl) = split_linear {
                            Self::run_grouped_linear(
                                &mut self.exec,
                                x_norm.ptr(),
                                split_buf.ptr(),
                                slab_base,
                                &[*sl],
                                &branches,
                            )?;
                            split_buf.ptr()
                        } else {
                            x_norm.ptr()
                        };

                        // 2. Head-EP All-to-All forward (zero-copy alias when `world_size == 1`!)
                        if owned_h > 0 {
                            let (heads_in_base, heads_out_base) = if self.world_size > 1 {
                                let ep_in = ep_in_opt.as_ref().expect("ep_in");
                                let ep_out = ep_out_opt.as_ref().expect("ep_out");
                                let mut local_off = 0usize;
                                let mut global_off = 0usize;
                                for branch in &branches {
                                    self.exec
                                        .moe_head_ep_all_to_all_fwd(
                                            split_out_ptr + (local_off * mid * 2) as u64,
                                            ep_in.ptr()
                                                + (global_off * owned_h * d_head * 2) as u64,
                                            branch.global_total,
                                            num_heads,
                                            d_head,
                                        )
                                        .map_err(map_strassen)?;
                                    local_off += branch.local_len;
                                    global_off += branch.global_total;
                                }
                                (ep_in.ptr(), ep_out.ptr())
                            } else {
                                (split_out_ptr, merge_in_buf.ptr())
                            };

                            // 3. Execute each owned MoE head via `DitMoeGpuExecutor::moe_head_forward`
                            //    over double-buffered `ThreeTierWeightBank` slabs!
                            let head_cfg = MoeHeadConfig {
                                num_tokens: global_tokens_all,
                                d_head,
                                inter_dim: moe_cfg.expert_intermediate_size,
                                num_experts: moe_cfg.num_experts,
                                top_k: moe_cfg.top_k,
                                route_scale: moe_cfg.route_scale,
                                gate_first: true,
                            };

                            let mut chosen = Vec::new();
                            for local_h in 0..owned_h {
                                let head_in_ptr = if owned_h == 1 {
                                    heads_in_base
                                } else {
                                    let head_x = head_x_opt.as_ref().expect("head_x");
                                    self.exec
                                        .copy_strided(
                                            heads_in_base + (local_h * d_head * 2) as u64,
                                            head_x.ptr(),
                                            &[global_tokens_all as i64, d_head as i64],
                                            &[(owned_h * d_head) as i64, 1],
                                            2,
                                        )
                                        .map_err(map_strassen)?;
                                    head_x.ptr()
                                };
                                let head_out_ptr = if owned_h == 1 {
                                    heads_out_base
                                } else {
                                    head_y_opt.as_ref().expect("head_y").ptr()
                                };

                                let router_w = router_weights[local_h].resolve(slab_base);
                                let bias_ptr = expert_biases_f32
                                    .as_ref()
                                    .map(|offs| slab_base + offs[local_h] as u64);
                                let batches = &self.routed_slabs[layer_idx][local_h];

                                self.exec
                                    .moe_head_forward(
                                        head_in_ptr,
                                        &router_w,
                                        bias_ptr,
                                        batches,
                                        &mut self.routed_bank,
                                        head_out_ptr,
                                        head_cfg,
                                    )
                                    .map_err(map_strassen)?;
                                if self.states_dir.is_some() {
                                    let n = global_tokens_all * moe_cfg.top_k;
                                    chosen.extend(self.exec.moe_last_experts(n).map_err(map_strassen)?);
                                }

                                if owned_h > 1 {
                                    self.exec
                                        .memcpy_2d_dtod(
                                            heads_out_base + (local_h * d_head * 2) as u64,
                                            owned_h * d_head * 2,
                                            head_out_ptr,
                                            d_head * 2,
                                            d_head * 2,
                                            global_tokens_all,
                                        )
                                        .map_err(map_strassen)?;
                                }
                            }

                            if let Some(dir) = &self.states_dir {
                                std::fs::write(dir.join(format!("experts_{layer_idx:02}.bin")), chosen)?;
                            }

                            // 4. Head-EP All-to-All backward per branch (no-op when `world_size == 1`)
                            if self.world_size > 1 {
                                let ep_out = ep_out_opt.as_ref().expect("ep_out");
                                let mut local_off = 0usize;
                                let mut global_off = 0usize;
                                for branch in &branches {
                                    self.exec
                                        .moe_head_ep_all_to_all_bwd(
                                            ep_out.ptr()
                                                + (global_off * owned_h * d_head * 2) as u64,
                                            merge_in_buf.ptr() + (local_off * mid * 2) as u64,
                                            branch.global_total,
                                            num_heads,
                                            d_head,
                                        )
                                        .map_err(map_strassen)?;
                                    local_off += branch.local_len;
                                    global_off += branch.global_total;
                                }
                            }
                        } else {
                            // Rank owns 0 MoE heads (`world_size > num_heads`): still participates
                            // in NCCL Head-EP All-to-All with 0 head count.
                            let mut local_off = 0usize;
                            for branch in &branches {
                                let off_bytes = (local_off * mid * 2) as u64;
                                self.exec
                                    .moe_head_ep_all_to_all_fwd(
                                        split_out_ptr + off_bytes,
                                        merge_in_buf.ptr() + off_bytes,
                                        branch.global_total,
                                        num_heads,
                                        d_head,
                                    )
                                    .map_err(map_strassen)?;
                                self.exec
                                    .moe_head_ep_all_to_all_bwd(
                                        merge_in_buf.ptr() + off_bytes,
                                        merge_in_buf.ptr() + off_bytes,
                                        branch.global_total,
                                        num_heads,
                                        d_head,
                                    )
                                    .map_err(map_strassen)?;
                                local_off += branch.local_len;
                            }
                        }

                        // 5. Optional `merge_linear` -> `branch_out`
                        if let Some(ml) = merge_linear {
                            Self::run_grouped_linear(
                                &mut self.exec,
                                merge_in_buf.ptr(),
                                branch_out.ptr(),
                                slab_base,
                                &[*ml],
                                &branches,
                            )?;
                        } else {
                            self.exec
                                .dtod_copy(branch_out.ptr(), merge_in_buf.ptr(), s_local * c * 2)
                                .map_err(map_strassen)?;
                        }

                        if scoped_moe.is_some() {
                            self.exec.sync_compute().map_err(map_strassen)?;
                        }

                        // 6. Chunked Shared expert -> accumulate into `branch_out`
                        let sh_inter = moe_cfg.shared_expert_intermediate_size;
                        Self::run_chunked_swiglu_ffn(
                            &mut self.exec,
                            x_norm.ptr(),
                            branch_out.ptr(),
                            ffn_gu_buf.ptr(),
                            ffn_act_buf.ptr(),
                            ffn_aux_out.ptr(),
                            ffn_chunk_cap,
                            slab_base,
                            &[*shared_gate_up],
                            &[*shared_down],
                            &branches,
                            sh_inter,
                            *shared_interleaved,
                            true,
                        )?;

                        // 7. Chunked Modality-specific shared experts -> accumulate into `branch_out`
                        let mod_inter = moe_cfg.modality_specific_expert_intermediate_size;
                        Self::run_chunked_swiglu_ffn(
                            &mut self.exec,
                            x_norm.ptr(),
                            branch_out.ptr(),
                            ffn_gu_buf.ptr(),
                            ffn_act_buf.ptr(),
                            ffn_aux_out.ptr(),
                            ffn_chunk_cap,
                            slab_base,
                            modality_gate_up,
                            modality_down,
                            &branches,
                            mod_inter,
                            *shared_interleaved,
                            true,
                        )?;
                    }
                }

                // --- 5f. MLP mHC post-update (or standard residual for Refiner) ---
                if self.layers[layer_idx].mhc.is_some() {
                    self.exec
                        .mhc_post_update4(
                            streams_bf16.ptr(),
                            branch_out.ptr(),
                            mhc_res_f32.as_ref().expect("mhc_res").ptr(),
                            mhc_post_f32.as_ref().expect("mhc_post").ptr(),
                            streams_bf16.ptr(),
                            s_local,
                            c,
                        )
                        .map_err(map_strassen)?;
                } else {
                    self.exec
                        .add_residual_bf16(streams_bf16.ptr(), branch_out.ptr(), s_local, c)
                        .map_err(map_strassen)?;
                }

                self.non_routed_bank
                    .release_slab_slot(slab_handle, slot)
                    .map_err(map_strassen)?;
                let name = format!("state_{layer_idx:02}.bin");
                self.write_state(&name, &streams_bf16, s_local * width * 2)?;

                // --- 5g. First-Block Residual Cache (`--magcache`) right after Layer 1 ---
                let tail_dense_start = num_layers.saturating_sub(2);
                let last_moe_layer = num_layers.saturating_sub(3);
                if magcache_allowed
                    && layer_idx == 1
                    && num_layers >= 5
                    && self.cfg.moe.is_some()
                {
                    let elems = s_local * width;
                    let can_reuse = self.cached_moe_residual_bf16.is_some()
                        && self.cached_moe_residual_elems == elems;

                    if self.rank == 0 {
                        let probe_tokens = s_local.min(256);
                        let mut probe_raw = vec![0u8; probe_tokens * width * 2];
                        self.exec
                            .download_from(&streams_bf16, 0, &mut probe_raw)
                            .map_err(map_strassen)?;
                        let probe: Vec<f32> = probe_raw
                            .chunks_exact(2)
                            .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                            .collect();
                        let skip = if let Some(ref mut mc) = self.magcache {
                            let dec = mc.decide_after_layer1(payload.step_idx, &probe)?;
                            matches!(dec, MagCacheDecision::SkipMoe { .. }) && can_reuse
                        } else {
                            false
                        };
                        layer1_probe = Some(probe);
                        if let Some(ref sync) = payload.magcache_sync {
                            sync.skip_moe.store(skip, Ordering::Release);
                        } else {
                            moe_skipped = skip;
                        }
                    }

                    if let Some(ref sync) = payload.magcache_sync {
                        sync.barrier.wait();
                        moe_skipped = sync.skip_moe.load(Ordering::Acquire) && can_reuse;
                    }

                    if moe_skipped {
                        let resid_bytes = self
                            .cached_moe_residual_bf16
                            .as_ref()
                            .expect("checked can_reuse");
                        let d_resid = self.exec.upload_buf(resid_bytes).map_err(map_strassen)?;
                        self.exec
                            .add_residual_bf16(streams_bf16.ptr(), d_resid.ptr(), s_local, width)
                            .map_err(map_strassen)?;
                        // Jump straight to tail dense layers (e.g. layer 38 — zero MoE disk/compute)!
                        layer_idx = tail_dense_start;
                        let h_tail = self.layers[layer_idx].slab_handle;
                        self.non_routed_bank
                            .prefetch_slab(h_tail, layer_idx & 1)
                            .map_err(map_strassen)?;
                        continue;
                    } else {
                        // Snapshot `h_2` on host BF16 so we can record `R = h_tail - h_2` after last MoE layer.
                        let mut snap = vec![0u8; elems * 2];
                        self.exec
                            .download_from(&streams_bf16, 0, &mut snap)
                            .map_err(map_strassen)?;
                        h2_snapshot_bf16 = Some(snap);
                    }
                }

                // After last MoE layer completes on a full sweep, record `R = h_tail - h_2` in host BF16.
                if layer_idx == last_moe_layer
                    && let Some(h2_bytes) = h2_snapshot_bf16.take()
                {
                    let elems = s_local * width;
                    let mut h38_bytes = vec![0u8; elems * 2];
                    self.exec
                        .download_from(&streams_bf16, 0, &mut h38_bytes)
                        .map_err(map_strassen)?;
                    let mut delta_bf16 = Vec::with_capacity(elems * 2);
                    for (a, b) in h38_bytes.chunks_exact(2).zip(h2_bytes.chunks_exact(2)) {
                        let v38 = bf16_to_f32(u16::from_le_bytes([a[0], a[1]]));
                        let v2 = bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                        delta_bf16.extend_from_slice(&f32_to_bf16_rn(v38 - v2).to_le_bytes());
                    }
                    self.cached_moe_residual_bf16 = Some(delta_bf16);
                    self.cached_moe_residual_elems = elems;
                    if let Some(ref mut mc) = self.magcache {
                        mc.update_cached_delta(vec![1.0]);
                    }
                }

                layer_idx += 1;
            }

            // Free per-layer attention/MoE buffers before chunked PostAdapter.
            drop(persistent_attn_bufs);
            drop(persistent_moe_bufs);

            // 6. Chunked PostAdapter on GPU (F32) -> download ONLY this rank's local video & audio velocities.
            let v_out_ch = self.cfg.video_in_channels;
            let a_out_ch = self.cfg.audio_in_channels;
            let d_out_chunk = self
                .exec
                .alloc_buf(f32_chunk_cap * v_out_ch.max(a_out_ch) * 4)
                .map_err(map_strassen)?;

            let mut cond_video_tokens = Vec::new();
            let mut cond_audio_tokens = Vec::new();
            let mut uncond_video_tokens = Vec::new();
            let mut uncond_audio_tokens = Vec::new();

            let mut tok_cursor = 0usize;
            for (orig_b_idx, branch) in branch_specs {
                let b_idx = *orig_b_idx;
                let v_cnt = branch.video_global.len();
                let a_cnt = branch.audio_global.len();
                let t_cnt = branch.text_global.len();

                if v_cnt > 0 {
                    let norm_w = self.post_adapter.final_norm_video.as_ref().map(DitGpuBuf::ptr);
                    let lin_w = self.post_adapter.final_linear_video.ptr();
                    let mut out_vals = Vec::with_capacity(v_cnt * v_out_ch);
                    let mut off = 0usize;
                    while off < v_cnt {
                        let take = (v_cnt - off).min(f32_chunk_cap);
                        let src_bf16 =
                            streams_bf16.ptr() + ((tok_cursor + off) * width * 2) as u64;
                        self.exec
                            .cast_bf16_to_f32(src_bf16, f32_chunk_a.ptr(), take * width)
                            .map_err(map_strassen)?;
                        self.exec
                            .rms_norm_f32(
                                f32_chunk_a.ptr(),
                                norm_w,
                                f32_chunk_b.ptr(),
                                take,
                                width,
                                MAGI2_NORM_EPS,
                                zero_centered,
                            )
                            .map_err(map_strassen)?;
                        self.exec
                            .linear_f32(
                                f32_chunk_b.ptr(),
                                lin_w,
                                d_out_chunk.ptr(),
                                take,
                                v_out_ch,
                                width,
                            )
                            .map_err(map_strassen)?;
                        let mut raw = vec![0u8; take * v_out_ch * 4];
                        self.exec
                            .download_from(&d_out_chunk, 0, &mut raw)
                            .map_err(map_strassen)?;
                        out_vals.extend_from_slice(&le_bytes_to_f32(&raw));
                        off += take;
                    }
                    if b_idx == 0 {
                        cond_video_tokens = out_vals;
                    } else {
                        uncond_video_tokens = out_vals;
                    }
                }
                tok_cursor += v_cnt;

                if a_cnt > 0 {
                    let a_lin = self.post_adapter.final_linear_audio.as_ref().ok_or_else(|| {
                        Magi2Error::Config(
                            "checkpoint missing post_adapter.final_linear_audio.weight".into(),
                        )
                    })?;
                    let norm_w = self.post_adapter.final_norm_audio.as_ref().map(DitGpuBuf::ptr);
                    let mut out_vals = Vec::with_capacity(a_cnt * a_out_ch);
                    let mut off = 0usize;
                    while off < a_cnt {
                        let take = (a_cnt - off).min(f32_chunk_cap);
                        let src_bf16 =
                            streams_bf16.ptr() + ((tok_cursor + off) * width * 2) as u64;
                        self.exec
                            .cast_bf16_to_f32(src_bf16, f32_chunk_a.ptr(), take * width)
                            .map_err(map_strassen)?;
                        self.exec
                            .rms_norm_f32(
                                f32_chunk_a.ptr(),
                                norm_w,
                                f32_chunk_b.ptr(),
                                take,
                                width,
                                MAGI2_NORM_EPS,
                                zero_centered,
                            )
                            .map_err(map_strassen)?;
                        self.exec
                            .linear_f32(
                                f32_chunk_b.ptr(),
                                a_lin.ptr(),
                                d_out_chunk.ptr(),
                                take,
                                a_out_ch,
                                width,
                            )
                            .map_err(map_strassen)?;
                        let mut raw = vec![0u8; take * a_out_ch * 4];
                        self.exec
                            .download_from(&d_out_chunk, 0, &mut raw)
                            .map_err(map_strassen)?;
                        out_vals.extend_from_slice(&le_bytes_to_f32(&raw));
                        off += take;
                    }
                    if b_idx == 0 {
                        cond_audio_tokens = out_vals;
                    } else {
                        uncond_audio_tokens = out_vals;
                    }
                }
                tok_cursor += a_cnt + t_cnt;
            }

            self.exec.sync_compute().map_err(map_strassen)?;
            self.non_routed_bank.flush_metrics(self.exec.metrics_mut());
            self.routed_bank.flush_metrics(self.exec.metrics_mut());
            let mut metrics = self.exec.take_metrics();
            metrics.step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
            // Report combined residency slab counts across both banks.
            metrics.vram_resident_slabs =
                self.non_routed_bank.vram_slab_count() + self.routed_bank.vram_slab_count();
            metrics.ram_resident_slabs =
                self.non_routed_bank.ram_slab_count() + self.routed_bank.ram_slab_count();

            let first_shard = branch_specs[0].1.clone();
            let second_shard = branch_specs.get(1).map(|(_, b)| b.clone());
            Ok(RankStepOutput {
                cond_shard: first_shard,
                uncond_shard: second_shard,
                cond_video_tokens,
                cond_audio_tokens,
                uncond_video_tokens,
                uncond_audio_tokens,
                layer1_probe,
                moe_skipped,
                metrics,
            })
        }
    }

    // ------------------------------------------------------------------------
    // Persistent Multi-GPU Worker Pool + Single-GPU Inline Session
    // ------------------------------------------------------------------------

    enum WorkerCmd {
        Step(Arc<RankStepPayload>),
        Shutdown,
    }

    struct WorkerHandle {
        tx: mpsc::Sender<WorkerCmd>,
        rx: mpsc::Receiver<Result<RankStepOutput>>,
        join: Option<JoinHandle<()>>,
    }

    enum SessionMode {
        Single(Box<RankRuntime>),
        Multi { workers: Vec<WorkerHandle> },
    }

    pub(super) struct LoadedModelSession {
        cfg: Magi2Config,
        world_size: usize,
        mode: SessionMode,
    }

    impl Drop for LoadedModelSession {
        fn drop(&mut self) {
            if let SessionMode::Multi { workers } = &mut self.mode {
                for w in workers.iter() {
                    let _ = w.tx.send(WorkerCmd::Shutdown);
                }
                for w in workers.iter_mut() {
                    if let Some(j) = w.join.take() {
                        let _ = j.join();
                    }
                }
            } else if let SessionMode::Single(rt) = &self.mode {
                let _ = rt.exec.engine().flush_pending_persistent_vram();
            }
        }
    }

    impl LoadedModelSession {
        pub(super) fn load(
            backend_cfg: &RealMagi2GpuConfig,
            variant: Magi2Variant,
            _expected_cfg: &Magi2Config,
            checkpoint: &Path,
            topology: &Magi2DistTopology,
            vram_cap_bytes: Option<u64>,
        ) -> Result<(Self, Magi2LoadedModelInfo)> {
            // Quick header validation before spawning GPU workers.
            let probe_store =
                Magi2CheckpointStore::open(checkpoint, backend_cfg.attestation.as_ref())?;
            if probe_store.variant() != variant {
                return Err(Magi2Error::Config(format!(
                    "checkpoint {} variant {:?} does not match requested {variant:?}",
                    checkpoint.display(),
                    probe_store.variant()
                )));
            }
            let ckpt_cfg = probe_store.config().clone();
            drop(probe_store);

            let world_size = topology.world_size;
            let node_pinned_budget =
                compute_node_pinned_host_budget(backend_cfg.host_pinned_budget_bytes);
            let per_rank_pinned = per_rank_host_budget(node_pinned_budget, world_size);
            let seq_hint = topology.seq_len.max(1);

            if world_size == 1 {
                let engine = Self::acquire_engine(
                    0,
                    vram_cap_bytes,
                    backend_cfg.sidecar_path.as_deref(),
                    backend_cfg.rank0_engine.as_ref(),
                )?;
                let mut rt = RankRuntime::init(
                    0,
                    1,
                    engine,
                    None,
                    checkpoint,
                    backend_cfg.attestation.as_ref(),
                    backend_cfg.attention_backend,
                    seq_hint,
                    vram_cap_bytes,
                    per_rank_pinned,
                )?;
                rt.states_dir = backend_cfg.states_dir.clone();
                let info = Magi2LoadedModelInfo {
                    variant,
                    backend_name: "real-magi2-dit-moe-cuda".into(),
                    checkpoint_path: checkpoint.to_path_buf(),
                    tier_plan: rt.tier_plan.clone(),
                    resident_vram_mib: rt.resident_vram_mib,
                };
                return Ok((
                    Self {
                        cfg: ckpt_cfg,
                        world_size: 1,
                        mode: SessionMode::Single(Box::new(rt)),
                    },
                    info,
                ));
            }

            // Multi-GPU Ulysses SP + Head-EP (`world_size > 1`):
            // Generate ONE NCCL unique ID and initialize `world_size` persistent rank worker threads.
            let uid: NcclUniqueId = nccl_generate_unique_id().map_err(map_strassen)?;
            let comm_gen = NCCL_GEN_COUNTER.fetch_add(1, Ordering::Relaxed);
            let phys_ranks: Vec<u32> = (0..world_size).map(|r| r as u32).collect();

            let mut init_rxs = Vec::with_capacity(world_size);
            let mut workers = Vec::with_capacity(world_size);

            for rank in 0..world_size {
                let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
                let (res_tx, res_rx) = mpsc::channel::<Result<RankStepOutput>>();
                let (init_tx, init_rx) =
                    mpsc::channel::<Result<(Option<DitMoeTierPlan>, f64)>>();

                let ckpt_path = checkpoint.to_path_buf();
                let sidecar = backend_cfg.sidecar_path.clone();
                let att = backend_cfg.attestation.clone();
                let attn_backend = backend_cfg.attention_backend;
                let rank0_eng = if rank == 0 {
                    backend_cfg.rank0_engine.clone()
                } else {
                    None
                };
                let phys = phys_ranks.clone();

                let join = thread::Builder::new()
                    .name(format!("magi2-gpu-rank{rank}"))
                    .spawn(move || {
                        let init_res = (|| -> Result<RankRuntime> {
                            let engine = Self::acquire_engine(
                                rank as i32,
                                vram_cap_bytes,
                                sidecar.as_deref(),
                                rank0_eng.as_ref(),
                            )?;
                            let comm = Arc::new(
                                NcclProcessRankComm::init_rank_with_physical_ranks(
                                    comm_gen,
                                    world_size,
                                    rank,
                                    rank as i32,
                                    phys,
                                    uid,
                                )
                                .map_err(map_strassen)?,
                            );
                            RankRuntime::init(
                                rank,
                                world_size,
                                engine,
                                Some(comm),
                                &ckpt_path,
                                att.as_ref(),
                                attn_backend,
                                seq_hint,
                                vram_cap_bytes,
                                per_rank_pinned,
                            )
                        })();

                        let mut runtime = match init_res {
                            Ok(rt) => {
                                let _ = init_tx.send(Ok((rt.tier_plan.clone(), rt.resident_vram_mib)));
                                rt
                            }
                            Err(e) => {
                                let _ = init_tx.send(Err(e));
                                return;
                            }
                        };

                        while let Ok(cmd) = cmd_rx.recv() {
                            match cmd {
                                WorkerCmd::Step(payload) => {
                                    let out = runtime.run_step(&payload);
                                    if res_tx.send(out).is_err() {
                                        break;
                                    }
                                }
                                WorkerCmd::Shutdown => break,
                            }
                        }
                        let eng = Arc::clone(runtime.exec.engine());
                        drop(runtime);
                        let _ = eng.flush_pending_persistent_vram();
                    })
                    .map_err(|e| Magi2Error::Runtime(format!("spawn rank {rank} worker: {e}")))?;

                init_rxs.push(init_rx);
                workers.push(WorkerHandle {
                    tx: cmd_tx,
                    rx: res_rx,
                    join: Some(join),
                });
            }

            let mut rank0_plan: Option<DitMoeTierPlan> = None;
            let mut max_resident_mib = 0.0_f64;
            let mut init_err: Option<Magi2Error> = None;
            for (rank, rx) in init_rxs.into_iter().enumerate() {
                match rx.recv() {
                    Ok(Ok((plan, mib))) => {
                        if rank == 0 {
                            rank0_plan = plan;
                        }
                        max_resident_mib = max_resident_mib.max(mib);
                    }
                    Ok(Err(e)) => {
                        if init_err.is_none() {
                            init_err = Some(e);
                        }
                    }
                    Err(e) => {
                        if init_err.is_none() {
                            init_err = Some(Magi2Error::Runtime(format!(
                                "rank {rank} worker exited during init: {e}"
                            )));
                        }
                    }
                }
            }
            if let Some(err) = init_err {
                for w in &workers {
                    let _ = w.tx.send(WorkerCmd::Shutdown);
                }
                for w in &mut workers {
                    if let Some(j) = w.join.take() {
                        let _ = j.join();
                    }
                }
                return Err(err);
            }

            let info = Magi2LoadedModelInfo {
                variant,
                backend_name: "real-magi2-dit-moe-cuda".into(),
                checkpoint_path: checkpoint.to_path_buf(),
                tier_plan: rank0_plan,
                resident_vram_mib: max_resident_mib,
            };
            Ok((
                Self {
                    cfg: ckpt_cfg,
                    world_size,
                    mode: SessionMode::Multi { workers },
                },
                info,
            ))
        }

        fn acquire_engine(
            device: i32,
            vram_cap_bytes: Option<u64>,
            sidecar: Option<&Path>,
            reuse: Option<&Arc<Engine>>,
        ) -> Result<Arc<Engine>> {
            if let Some(eng) = reuse
                && eng.is_cuda()
                && eng.device_ordinal() == device
            {
                return Ok(Arc::clone(eng));
            }
            let mut cfg = EngineConfig::new()
                .with_device(device)
                .with_optional_vram_budget_bytes(vram_cap_bytes);
            if let Some(sc) = sidecar {
                cfg = cfg.with_sidecar_path(sc);
            }
            Engine::cuda(cfg).map_err(map_strassen)
        }

        pub(super) fn denoise_step(&mut self, input: &Magi2StepInput<'_>) -> Result<Magi2StepOutput> {
            let t_wall = Instant::now();
            let [vc, vt, vh, vw] = input.video_shape;
            let video_tokens_n = vt * vh * vw;
            let audio_tokens_n = input.audio_shape[0];
            let ac = input.audio_shape[1];

            // Transpose video latent `[C, T, H, W]` -> token-first `[T*H*W, C]`.
            let mut video_tokens = video_ncthw_to_tokens_f32(input.video_latent, input.video_shape)?;

            // Refiner 7B: permute video tokens into 3D block order once at step entry so every
            // local-window attention layer runs zero-copy on both 1 GPU and multi-GPU Ulysses SP!
            let mut refiner_plans: Vec<Arc<RefinerBlockWindowPlan>> = Vec::new();
            if let Some(ref lw) = self.cfg.local_window {
                let cond_plan = Arc::new(build_refiner_block_window_plan(
                    [vt, vh, vw],
                    input.prompt_seq_len,
                    lw,
                ));
                let mut permuted = vec![0.0_f32; video_tokens.len()];
                for (blk_pos, &raster_pos) in cond_plan.block_to_raster.iter().enumerate() {
                    permuted[blk_pos * vc..(blk_pos + 1) * vc]
                        .copy_from_slice(&video_tokens[raster_pos * vc..(raster_pos + 1) * vc]);
                }
                video_tokens = permuted;
                refiner_plans.push(Arc::clone(&cond_plan));
                if input.use_cfg {
                    if input.null_prompt_seq_len == input.prompt_seq_len {
                        refiner_plans.push(cond_plan);
                    } else {
                        refiner_plans.push(Arc::new(build_refiner_block_window_plan(
                            [vt, vh, vw],
                            input.null_prompt_seq_len,
                            lw,
                        )));
                    }
                }
            }
            let refiner_video_perm = refiner_plans.first().cloned();

            let magcache_sync = if self.world_size > 1 && input.magcache_skip_allowed {
                Some(Arc::new(MagCacheRankSync {
                    barrier: Barrier::new(self.world_size),
                    skip_moe: AtomicBool::new(false),
                }))
            } else {
                None
            };

            let payload = Arc::new(RankStepPayload {
                step_idx: input.step_idx,
                total_steps: input.total_steps,
                video_shape: input.video_shape,
                audio_shape: input.audio_shape,
                video_t: input.video_t,
                audio_t: input.audio_t,
                fps: input.fps,
                video_tokens: Arc::new(video_tokens),
                audio_latent: Arc::new(input.audio_latent.to_vec()),
                prompt_embeds: Arc::new(input.prompt_embeds.to_vec()),
                prompt_seq_len: input.prompt_seq_len,
                null_prompt_embeds: input.null_prompt_embeds.map(|s| Arc::new(s.to_vec())),
                null_prompt_seq_len: input.null_prompt_seq_len,
                use_cfg: input.use_cfg,
                magcache_skip_allowed: input.magcache_skip_allowed,
                refiner_plans,
                magcache_sync,
            });

            let rank_outputs: Vec<RankStepOutput> = match &mut self.mode {
                SessionMode::Single(rt) => vec![rt.run_step(&payload)?],
                SessionMode::Multi { workers } => {
                    for w in workers.iter() {
                        w.tx.send(WorkerCmd::Step(Arc::clone(&payload)))
                            .map_err(|e| Magi2Error::Runtime(format!("send step to worker: {e}")))?;
                    }
                    let mut outs = Vec::with_capacity(workers.len());
                    let mut first_err: Option<Magi2Error> = None;
                    for (r, w) in workers.iter().enumerate() {
                        match w.rx.recv() {
                            Ok(Ok(o)) => outs.push(o),
                            Ok(Err(e)) => {
                                if first_err.is_none() {
                                    first_err = Some(e);
                                }
                            }
                            Err(e) => {
                                if first_err.is_none() {
                                    first_err = Some(Magi2Error::Runtime(format!(
                                        "rank {r} worker dropped step channel: {e}"
                                    )));
                                }
                            }
                        }
                    }
                    if let Some(err) = first_err {
                        return Err(err);
                    }
                    outs
                }
            };

            // Assemble global video & audio velocities from per-rank shards + aggregate DitStepMetrics.
            let mut cond_v_tok = vec![0.0_f32; video_tokens_n * vc];
            let mut cond_a_tok = vec![0.0_f32; audio_tokens_n * ac];
            let mut uncond_v_tok = if input.use_cfg {
                vec![0.0_f32; video_tokens_n * vc]
            } else {
                Vec::new()
            };
            let mut uncond_a_tok = if input.use_cfg {
                vec![0.0_f32; audio_tokens_n * ac]
            } else {
                Vec::new()
            };

            let mut agg_metrics = DitStepMetrics::default();
            let mut layer1_probe: Option<Vec<f32>> = None;
            let mut moe_skipped = false;

            for (r_idx, out) in rank_outputs.into_iter().enumerate() {
                if !out.cond_shard.video_global.is_empty() {
                    let g = &out.cond_shard.video_global;
                    cond_v_tok[g.start * vc..g.end * vc].copy_from_slice(&out.cond_video_tokens);
                }
                if !out.cond_shard.audio_global.is_empty() {
                    let g = &out.cond_shard.audio_global;
                    cond_a_tok[g.start * ac..g.end * ac].copy_from_slice(&out.cond_audio_tokens);
                }
                if let Some(ref us) = out.uncond_shard {
                    if !us.video_global.is_empty() {
                        let g = &us.video_global;
                        uncond_v_tok[g.start * vc..g.end * vc]
                            .copy_from_slice(&out.uncond_video_tokens);
                    }
                    if !us.audio_global.is_empty() {
                        let g = &us.audio_global;
                        uncond_a_tok[g.start * ac..g.end * ac]
                            .copy_from_slice(&out.uncond_audio_tokens);
                    }
                }
                if r_idx == 0 {
                    layer1_probe = out.layer1_probe;
                    moe_skipped = out.moe_skipped;
                }
                // Wall-clock step/attn/moe/comm = max across ranks; I/O bytes & slab counts = sum.
                agg_metrics.step_ms = agg_metrics.step_ms.max(out.metrics.step_ms);
                agg_metrics.attn_ms = agg_metrics.attn_ms.max(out.metrics.attn_ms);
                agg_metrics.moe_ms = agg_metrics.moe_ms.max(out.metrics.moe_ms);
                agg_metrics.comm_ms = agg_metrics.comm_ms.max(out.metrics.comm_ms);
                agg_metrics.disk_read_bytes = agg_metrics
                    .disk_read_bytes
                    .saturating_add(out.metrics.disk_read_bytes);
                agg_metrics.disk_read_ms = agg_metrics.disk_read_ms.max(out.metrics.disk_read_ms);
                agg_metrics.h2d_bytes = agg_metrics.h2d_bytes.saturating_add(out.metrics.h2d_bytes);
                agg_metrics.h2d_ms = agg_metrics.h2d_ms.max(out.metrics.h2d_ms);
                agg_metrics.peak_vram_bytes = agg_metrics
                    .peak_vram_bytes
                    .max(out.metrics.peak_vram_bytes);
                agg_metrics.vram_resident_slabs = agg_metrics
                    .vram_resident_slabs
                    .saturating_add(out.metrics.vram_resident_slabs);
                agg_metrics.ram_resident_slabs = agg_metrics
                    .ram_resident_slabs
                    .saturating_add(out.metrics.ram_resident_slabs);
                agg_metrics.disk_streamed_slabs = agg_metrics
                    .disk_streamed_slabs
                    .saturating_add(out.metrics.disk_streamed_slabs);
            }

            // Un-permute Refiner video velocity back from 3D block order to `[T, H, W]` raster order.
            let unpermute_video = |v_blk: Vec<f32>| -> Vec<f32> {
                if let Some(ref rp) = refiner_video_perm {
                    let mut raster = vec![0.0_f32; v_blk.len()];
                    for (blk_pos, &raster_pos) in rp.block_to_raster.iter().enumerate() {
                        raster[raster_pos * vc..(raster_pos + 1) * vc]
                            .copy_from_slice(&v_blk[blk_pos * vc..(blk_pos + 1) * vc]);
                    }
                    raster
                } else {
                    v_blk
                }
            };
            let cond_v_ncthw =
                video_tokens_to_ncthw_f32(&unpermute_video(cond_v_tok), input.video_shape)?;
            let (video_velocity, audio_velocity) = if input.use_cfg {
                let uncond_v_ncthw =
                    video_tokens_to_ncthw_f32(&unpermute_video(uncond_v_tok), input.video_shape)?;
                merge_cfg_step_velocities(
                    &cond_v_ncthw,
                    &uncond_v_ncthw,
                    &cond_a_tok,
                    &uncond_a_tok,
                    input.video_cfg,
                    input.audio_cfg,
                    input.cfg_rescale,
                )?
            } else {
                (cond_v_ncthw, cond_a_tok)
            };

            let step_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
            agg_metrics.step_ms = agg_metrics.step_ms.max(step_ms);
            let peak_vram_mib = agg_metrics.peak_vram_bytes as f64 / (1024.0 * 1024.0);
            let moe_residual_delta = if input.magcache_skip_allowed && !moe_skipped {
                Some(vec![1.0_f32])
            } else {
                None
            };

            Ok(Magi2StepOutput {
                video_velocity,
                audio_velocity,
                layer1_residual_probe: layer1_probe,
                moe_residual_delta,
                moe_skipped,
                step_ms,
                peak_vram_mib,
                dit_metrics: Some(agg_metrics),
            })
        }
    }

    /// Execute the full 10-kernel MAGI-2 CUDA parity + CUDA Graph replay bit-equivalence suite
    /// through [`DitMoeGpuExecutor::run_kernel_parity_suite`].
    pub(super) fn run_dit_moe_kernel_parity(
        backend_cfg: &RealMagi2GpuConfig,
        device: i32,
    ) -> Result<Vec<Magi2KernelParityItem>> {
        let engine = LoadedModelSession::acquire_engine(
            device,
            None,
            backend_cfg.sidecar_path.as_deref(),
            backend_cfg.rank0_engine.as_ref(),
        )?;
        let mut exec = DitMoeGpuExecutor::new(engine).map_err(map_strassen)?;
        let report = exec.run_kernel_parity_suite().map_err(map_strassen)?;

        let mut items: Vec<Magi2KernelParityItem> = report
            .entries
            .into_iter()
            .map(|e| Magi2KernelParityItem {
                kernel: format!("dit_moe_gpu::{}", e.kernel_name),
                passed: e.passed,
                max_abs_diff: f64::from(e.max_abs_err),
                tolerance: f64::from(e.tolerance),
                graph_replay_bit_exact: report.cuda_graph_bit_exact,
                detail: e.detail,
            })
            .collect();
        items.push(Magi2KernelParityItem {
            kernel: "dit_moe_gpu::cuda_graph_replay_all_10".into(),
            passed: report.cuda_graph_bit_exact,
            max_abs_diff: if report.cuda_graph_bit_exact { 0.0 } else { 1.0 },
            tolerance: 0.0,
            graph_replay_bit_exact: report.cuda_graph_bit_exact,
            detail: report.cuda_graph_detail,
        });
        Ok(items)
    }
}

// ============================================================================
// Pure-Rust Invariant Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use strassen::dist::UlyssesPlan;

    use super::*;

    #[test]
    fn quant_format_maps_all_five_lanes_cleanly() {
        assert_eq!(quant_format_to_target(Magi2QuantFormat::Nvfp4), Magi2QuantTarget::NvFp4);
        assert_eq!(quant_format_to_target(Magi2QuantFormat::W4a8), Magi2QuantTarget::W4a8ConvRot);
        assert_eq!(quant_format_to_target(Magi2QuantFormat::Int8), Magi2QuantTarget::Int8ConvRot);
        assert_eq!(quant_format_to_target(Magi2QuantFormat::Bf16), Magi2QuantTarget::Bf16);
        assert_eq!(quant_format_to_target(Magi2QuantFormat::Int4), Magi2QuantTarget::Int4ConvRot);
    }

    #[test]
    fn branch_shard_plan_matches_ulysses_plan_and_partitions_modalities_exactly() {
        let (v, a, t) = (1024usize, 125usize, 77usize);
        let total = v + a + t;
        for world_size in [1usize, 2, 4, 8] {
            let ulysses = UlyssesPlan::new(world_size, total, 24, 128).unwrap();
            let (mut sum_v, mut sum_a, mut sum_t) = (0usize, 0usize, 0usize);
            for rank in 0..world_size {
                let shard = plan_branch_shard(v, a, t, rank, world_size);
                assert_eq!(shard.global_range.start, ulysses.seq_offset(rank));
                assert_eq!(shard.local_len, ulysses.seq_count(rank));
                assert_eq!(shard.modality_sizes.iter().sum::<usize>(), shard.local_len);
                sum_v += shard.video_global.len();
                sum_a += shard.audio_global.len();
                sum_t += shard.text_global.len();
            }
            assert_eq!((sum_v, sum_a, sum_t), (v, a, t));
        }
    }

    #[test]
    fn video_ncthw_token_transpose_roundtrips_bit_exact() {
        let shape = [48usize, 3, 4, 5];
        let src: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|i| (i as f32) * 0.25 - 10.0)
            .collect();
        let toks = video_ncthw_to_tokens_f32(&src, shape).unwrap();
        assert_eq!(toks.len(), src.len());
        let back = video_tokens_to_ncthw_f32(&toks, shape).unwrap();
        assert_eq!(back, src);
    }

    #[test]
    fn refiner_3d_block_window_plan_is_bijective_and_includes_text_globally() {
        let lw = LocalWindowAttnConfig {
            block_t_size: 2,
            block_size: 2,
            block_t_radius: 1,
            block_h_radius: 1,
            block_w_radius: 1,
            win_size: 32,
            local_attn_layers: vec![0],
        };
        let grid = [3, 4, 4];
        let v_tok = 3 * 4 * 4;
        let text_len = 5;
        let plan = build_refiner_block_window_plan(grid, text_len, &lw);

        assert_eq!(plan.block_to_raster.len(), v_tok);
        assert_eq!(plan.raster_to_block.len(), v_tok);
        for (blk, &ras) in plan.block_to_raster.iter().enumerate() {
            assert_eq!(plan.raster_to_block[ras], blk);
        }
        assert_eq!(plan.block_q_counts.iter().sum::<usize>(), v_tok);
        assert_eq!(plan.text_q_start, v_tok);
        assert_eq!(plan.text_q_count, text_len);

        // Every block's KV index list contains all global text indices `[v_tok..v_tok + text_len)`.
        for kv in &plan.block_kv_indices {
            for ti in 0..text_len {
                assert!(kv.contains(&((v_tok + ti) as i32)));
            }
        }
    }
}
