//! General static 3-tier DiT MoE residency & low-VRAM head-tiling planner (`cr-805`).
//!
//! Model-agnostic across any multi-head or single-head Diffusion Transformer Mixture-of-Experts
//! topology (e.g., 482B / 114B multi-head DiT MoE with 4-stream `mHC` hyper-connections or
//! standard single-stream residual).
//!
//! Why **static 3-tier pinning** instead of LRU expert caching:
//! - In dense-batch video DiT (`S = 27k..227k` tokens per step, `top_k = 6..8`, `E = 256`),
//!   expected tokens per expert are `~600..7000`, so `~99.9–100%` of every routed expert bank
//!   activates on every denoising step. An LRU cache smaller than the full model suffers a ~0%
//!   hit rate due to sequential thrashing.
//! - Static tiering eliminates all thrashing:
//!   1. Pin 100% of non-routed weights (`dense`, `attention`, `shared`, `modality`, `adapters`,
//!      `routers`) into **Tier 0 (VRAM)** when budget permits, else **Tier 1 (Pinned Host RAM)**,
//!      else **Tier 2 (Direct Disk)**.
//!   2. Assign contiguous `(layer, head, expert_batch)` slabs statically to remaining Tier 0 VRAM,
//!      then Tier 1 `PinnedHostBudget` (`LockedCopies`), leaving the tail to double-buffered
//!      sequential `DirectSlabReader` (`Tier 2`) in deterministic execution order.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::error::{ModelError, Result};

/// Default `cozytensors/2` direct-I/O slab boundary alignment (4 KiB).
pub const DEFAULT_SLAB_ALIGN_BYTES: u64 = 4096;

/// Default `cozytensors/2` maximum physical transfer slab size (64 MiB).
pub const DEFAULT_MAX_SLAB_BYTES: u64 = 64 * 1024 * 1024;

/// Transient dense/attention weight streaming window reserved in VRAM when non-routed weights
/// are not statically VRAM-resident.
const TRANSIENT_DENSE_WINDOW_BYTES: u64 = 128 * 1024 * 1024;

/// Online-softmax / kernel workspace allowance during attention.
const ATTN_WORKSPACE_BYTES: u64 = 32 * 1024 * 1024;

/// Static residency tier assigned to a weight bank or contiguous expert slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertSlabLocation {
    /// Tier 0: permanently resident in GPU VRAM (`varena` pinned).
    VramPinned,
    /// Tier 1: permanently resident in page-locked host RAM (`PinnedHostBudget` / `LockedCopies`)
    /// for zero-copy PCIe DMA without touching disk.
    PinnedHostRam,
    /// Tier 2: streamed sequentially from NVMe via double-buffered `DirectSlabReader`
    /// (`O_DIRECT` / `io_uring`) into transient pinned staging slots.
    DirectDisk,
}

/// Deterministic coordinate of one contiguous routed-expert slab `(layer, head, expert_batch)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ExpertSlabCoord {
    pub layer: usize,
    pub head: usize,
    pub expert_start: usize,
    pub expert_count: usize,
}

/// Concrete placement of one contiguous routed-expert slab in the 3-tier memory hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExpertSlabPlacement {
    pub coord: ExpertSlabCoord,
    /// Slab byte footprint on disk / in RAM / in VRAM (aligned up to `slab_align_bytes`).
    pub bytes: u64,
    pub location: ExpertSlabLocation,
    /// Deterministic byte offset within the slab's assigned tier (`VramPinned`, `PinnedHostRam`,
    /// or `DirectDisk`).
    pub tier_offset: u64,
}

/// Model-agnostic layout & byte-footprint specification for a DiT MoE architecture.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DitMoeLayoutSpec {
    /// Total number of transformer layers (dense + MoE).
    pub num_layers: usize,
    /// Strictly ascending 0-based layer indices that contain routed MoE banks.
    pub moe_layer_indices: Vec<usize>,
    /// Number of independent MoE heads per MoE layer (`1` for standard single-head MoE).
    pub moe_heads: usize,
    /// Number of routed experts per MoE head.
    pub experts_per_head: usize,
    /// Active routed experts selected per token per MoE head (`1..=experts_per_head`).
    pub top_k: usize,
    /// Model hidden dimension (`C`).
    pub hidden_dim: usize,
    /// Per-head MoE token dimension (`d_head`).
    pub moe_head_dim: usize,
    /// Per-expert intermediate SwiGLU/FFN dimension (`d_exp`).
    pub expert_inter_dim: usize,
    /// Number of attention query heads (`H_q`).
    pub num_q_heads: usize,
    /// Number of attention key/value heads (`H_kv`, must divide `H_q`).
    pub num_kv_heads: usize,
    /// Per-head attention dimension (`D`).
    pub attn_head_dim: usize,
    /// Number of residual streams (`4` for `mHC` hyper-connections, `1` for standard residual).
    pub mhc_streams: usize,
    /// Whether the MoE block uses explicit `split_linear` / `merge_linear` projections around
    /// the multi-head expert bank.
    pub has_split_merge: bool,
    /// Total stored byte size of all non-routed weights across the model (dense layers,
    /// attention, shared/modality experts, split/merge projections, adapters, routers, norms).
    pub non_routed_bytes: u64,
    /// Stored quantized byte size of one paired routed expert `(W_gate_up, W_down, scales)`.
    pub expert_bytes: u64,
    /// Physical slab alignment in bytes (power of two; default 4 KiB).
    pub slab_align_bytes: u64,
    /// Maximum physical slab transfer size in bytes (default 64 MiB).
    pub max_slab_bytes: u64,
}

impl DitMoeLayoutSpec {
    /// Validate geometry and byte-accounting invariants.
    pub fn validate(&self) -> Result<()> {
        if self.num_layers == 0 {
            return Err(ModelError::InvalidInput("DitMoeLayoutSpec.num_layers must be > 0".into()));
        }
        if self.moe_layer_indices.is_empty() {
            return Err(ModelError::InvalidInput(
                "DitMoeLayoutSpec.moe_layer_indices must not be empty".into(),
            ));
        }
        let mut prev: Option<usize> = None;
        for &layer in &self.moe_layer_indices {
            if layer >= self.num_layers {
                return Err(ModelError::InvalidInput(format!(
                    "MoE layer index {layer} out of range 0..{}",
                    self.num_layers
                )));
            }
            if let Some(p) = prev
                && layer <= p
            {
                return Err(ModelError::InvalidInput(format!(
                    "DitMoeLayoutSpec.moe_layer_indices must be strictly ascending (got {layer} after {p})"
                )));
            }
            prev = Some(layer);
        }
        if self.moe_heads == 0 || self.experts_per_head == 0 {
            return Err(ModelError::InvalidInput(
                "DitMoeLayoutSpec.moe_heads and experts_per_head must be > 0".into(),
            ));
        }
        if self.top_k == 0 || self.top_k > self.experts_per_head {
            return Err(ModelError::InvalidInput(format!(
                "DitMoeLayoutSpec.top_k ({}) must be in 1..={}",
                self.top_k, self.experts_per_head
            )));
        }
        if self.hidden_dim == 0
            || self.moe_head_dim == 0
            || self.expert_inter_dim == 0
            || self.num_q_heads == 0
            || self.num_kv_heads == 0
            || self.attn_head_dim == 0
            || self.mhc_streams == 0
        {
            return Err(ModelError::InvalidInput(
                "DitMoeLayoutSpec dimensions and mhc_streams must all be > 0".into(),
            ));
        }
        if !self.num_q_heads.is_multiple_of(self.num_kv_heads) {
            return Err(ModelError::InvalidInput(format!(
                "num_q_heads ({}) must be a multiple of num_kv_heads ({})",
                self.num_q_heads, self.num_kv_heads
            )));
        }
        if self.expert_bytes == 0 {
            return Err(ModelError::InvalidInput(
                "DitMoeLayoutSpec.expert_bytes must be > 0".into(),
            ));
        }
        if self.slab_align_bytes == 0 || !self.slab_align_bytes.is_power_of_two() {
            return Err(ModelError::InvalidInput(format!(
                "slab_align_bytes ({}) must be a non-zero power of two",
                self.slab_align_bytes
            )));
        }
        if self.max_slab_bytes < self.slab_align_bytes {
            return Err(ModelError::InvalidInput(format!(
                "max_slab_bytes ({}) must be >= slab_align_bytes ({})",
                self.max_slab_bytes, self.slab_align_bytes
            )));
        }
        Ok(())
    }

    /// Number of MoE transformer layers.
    #[inline]
    pub fn moe_layer_count(&self) -> usize {
        self.moe_layer_indices.len()
    }

    /// Total routed experts across all MoE layers and MoE heads.
    #[inline]
    pub fn total_routed_experts(&self) -> usize {
        self.moe_layer_indices.len() * self.moe_heads * self.experts_per_head
    }

    /// Choose the largest clean contiguous expert batch size (`1..=experts_per_head`) whose
    /// aligned slab footprint fits within `max_slab_bytes`, preferring a divisor of
    /// `experts_per_head` so every head partitions into uniform slabs.
    pub fn experts_per_slab(&self) -> usize {
        let max_by_cap = (self.max_slab_bytes / self.expert_bytes).clamp(1, self.experts_per_head as u64) as usize;
        // Prefer the largest divisor of `experts_per_head` whose aligned slab fits `<= max_slab_bytes`.
        for candidate in (1..=max_by_cap).rev() {
            if self.experts_per_head.is_multiple_of(candidate)
                && self.aligned_slab_bytes(candidate) <= self.max_slab_bytes
            {
                return candidate;
            }
        }
        // Fallback when `experts_per_head` is prime/indivisible or a single expert exceeds `max_slab_bytes`.
        for candidate in (1..=max_by_cap).rev() {
            if self.aligned_slab_bytes(candidate) <= self.max_slab_bytes {
                return candidate;
            }
        }
        1
    }

    /// Aligned byte size of a contiguous slab holding `expert_count` routed experts.
    #[inline]
    pub fn aligned_slab_bytes(&self, expert_count: usize) -> u64 {
        align_up(
            self.expert_bytes.saturating_mul(expert_count as u64),
            self.slab_align_bytes,
        )
    }

    /// Aligned byte size of all non-routed weights.
    #[inline]
    pub fn aligned_non_routed_bytes(&self) -> u64 {
        align_up(self.non_routed_bytes, self.slab_align_bytes)
    }
}

/// Complete static 3-tier residency plan produced by [`plan_dit_moe_residency`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DitMoeTierPlan {
    /// Static residency tier for all non-routed weights (`dense`, `attention`, `shared`,
    /// `modality`, `adapters`, `routers`).
    pub non_routed_location: ExpertSlabLocation,
    /// Aligned byte footprint of non-routed weights.
    pub non_routed_bytes: u64,
    /// Contiguous routed experts packed into each physical transfer slab.
    pub experts_per_slab: usize,
    /// Exact static tier placement of every routed expert slab in `(layer, head, expert_start)` order.
    pub slabs: Vec<ExpertSlabPlacement>,
    /// Total Tier 0 static bytes pinned in GPU VRAM (`<= vram_budget_bytes`).
    pub vram_pinned_bytes: u64,
    /// Total Tier 1 static bytes pinned in page-locked host RAM (`<= pinned_ram_budget_bytes`).
    pub pinned_host_ram_bytes: u64,
    /// Total Tier 2 bytes streamed sequentially from NVMe per denoising step.
    pub direct_disk_bytes: u64,
    /// Deterministic sequential prefetch order `(layer, head, expert_start)` for Tier 2 disk slabs.
    pub disk_prefetch_order: Vec<ExpertSlabCoord>,
    /// Transient double-buffered pinned DMA staging bytes (`2 × max_slab_bytes` when any Tier 1/2
    /// streaming occurs; `0` when the entire model fits statically in VRAM).
    pub double_buffer_staging_bytes: u64,
    /// Total aligned model weight bytes (`vram_pinned_bytes + pinned_host_ram_bytes + direct_disk_bytes`).
    pub total_model_bytes: u64,
}

impl DitMoeTierPlan {
    /// Count of routed expert slabs assigned to `(VramPinned, PinnedHostRam, DirectDisk)`.
    pub fn tier_slab_counts(&self) -> (usize, usize, usize) {
        let (mut vram, mut ram, mut disk) = (0, 0, 0);
        for slab in &self.slabs {
            match slab.location {
                ExpertSlabLocation::VramPinned => vram += 1,
                ExpertSlabLocation::PinnedHostRam => ram += 1,
                ExpertSlabLocation::DirectDisk => disk += 1,
            }
        }
        (vram, ram, disk)
    }

    /// Look up the static residency tier of routed expert `(layer, head, expert)`.
    pub fn location_of(&self, layer: usize, head: usize, expert: usize) -> Option<ExpertSlabLocation> {
        self.slabs
            .iter()
            .find(|s| {
                s.coord.layer == layer
                    && s.coord.head == head
                    && expert >= s.coord.expert_start
                    && expert < s.coord.expert_start + s.coord.expert_count
            })
            .map(|s| s.location)
    }

    /// Total bytes streamed from NVMe disk per denoising step (`0` when fully RAM+VRAM resident).
    #[inline]
    pub fn disk_bytes_per_step(&self) -> u64 {
        self.direct_disk_bytes
    }

    /// Total bytes transferred across PCIe H2D per denoising step (`Tier 1 + Tier 2`).
    #[inline]
    pub fn pcie_bytes_per_step(&self) -> u64 {
        self.pinned_host_ram_bytes.saturating_add(self.direct_disk_bytes)
    }
}

/// Build a deterministic static 3-tier residency plan for a DiT MoE model given its weight
/// residency budgets in VRAM (`Tier 0`) and page-locked host RAM (`Tier 1`).
///
/// Placement priority:
/// 1. Pin 100% of non-routed weights (`dense`, `attention`, `shared`, `modality`, `adapters`,
///    `routers`) in Tier 0 VRAM when `non_routed_bytes <= vram_budget_bytes`, else Tier 1 Pinned
///    Host RAM when `non_routed_bytes <= pinned_ram_budget_bytes`, else Tier 2 Direct Disk.
/// 2. Assign contiguous `(layer, head, expert_batch)` routed expert slabs statically in
///    execution order to remaining Tier 0 VRAM, then remaining Tier 1 Pinned Host RAM, leaving
///    all remaining slabs to Tier 2 `DirectSlabReader` with deterministic sequential prefetch.
pub fn plan_dit_moe_residency(
    spec: &DitMoeLayoutSpec,
    vram_budget_bytes: u64,
    pinned_ram_budget_bytes: u64,
) -> Result<DitMoeTierPlan> {
    spec.validate()?;

    let non_routed_bytes = spec.aligned_non_routed_bytes();
    let experts_per_slab = spec.experts_per_slab();

    let mut vram_used = 0u64;
    let mut ram_used = 0u64;
    let mut disk_used = 0u64;

    // 1. Pin 100% of non-routed weights into the highest tier that fits them whole.
    let non_routed_location = if non_routed_bytes <= vram_budget_bytes {
        vram_used += non_routed_bytes;
        ExpertSlabLocation::VramPinned
    } else if non_routed_bytes <= pinned_ram_budget_bytes {
        ram_used += non_routed_bytes;
        ExpertSlabLocation::PinnedHostRam
    } else {
        disk_used += non_routed_bytes;
        ExpertSlabLocation::DirectDisk
    };

    // 2. Statically assign contiguous `(layer, head, expert_start..)` routed expert slabs.
    let slabs_per_head = spec.experts_per_head.div_ceil(experts_per_slab);
    let total_slabs = spec.moe_layer_indices.len() * spec.moe_heads * slabs_per_head;
    let mut slabs = Vec::with_capacity(total_slabs);
    let mut disk_prefetch_order = Vec::new();
    let mut max_streamed_slab = 0u64;

    for &layer in &spec.moe_layer_indices {
        for head in 0..spec.moe_heads {
            let mut expert_start = 0usize;
            while expert_start < spec.experts_per_head {
                let expert_count = (spec.experts_per_head - expert_start).min(experts_per_slab);
                let bytes = spec.aligned_slab_bytes(expert_count);
                let coord = ExpertSlabCoord {
                    layer,
                    head,
                    expert_start,
                    expert_count,
                };

                let (location, tier_offset) =
                    if vram_used.saturating_add(bytes) <= vram_budget_bytes {
                        let off = vram_used;
                        vram_used += bytes;
                        (ExpertSlabLocation::VramPinned, off)
                    } else if ram_used.saturating_add(bytes) <= pinned_ram_budget_bytes {
                        let off = ram_used;
                        ram_used += bytes;
                        max_streamed_slab = max_streamed_slab.max(bytes);
                        (ExpertSlabLocation::PinnedHostRam, off)
                    } else {
                        let off = disk_used;
                        disk_used += bytes;
                        max_streamed_slab = max_streamed_slab.max(bytes);
                        disk_prefetch_order.push(coord);
                        (ExpertSlabLocation::DirectDisk, off)
                    };

                slabs.push(ExpertSlabPlacement {
                    coord,
                    bytes,
                    location,
                    tier_offset,
                });
                expert_start += expert_count;
            }
        }
    }

    let double_buffer_staging_bytes = if max_streamed_slab > 0 {
        max_streamed_slab.saturating_mul(2)
    } else if non_routed_location != ExpertSlabLocation::VramPinned {
        non_routed_bytes.min(spec.max_slab_bytes).saturating_mul(2)
    } else {
        0
    };

    let total_model_bytes = vram_used
        .saturating_add(ram_used)
        .saturating_add(disk_used);

    Ok(DitMoeTierPlan {
        non_routed_location,
        non_routed_bytes,
        experts_per_slab,
        slabs,
        vram_pinned_bytes: vram_used,
        pinned_host_ram_bytes: ram_used,
        direct_disk_bytes: disk_used,
        disk_prefetch_order,
        double_buffer_staging_bytes,
        total_model_bytes,
    })
}

/// Safe head-tiling & chunking plan computed by [`plan_head_tiling`] so peak VRAM never exceeds
/// the active VRAM cap (including 6 GiB laptops).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DitMoeTilingPlan {
    /// GQA-aligned attention head-group count (`1..=num_kv_heads`, compatible with `exec/heads.rs`).
    pub attn_head_groups: usize,
    /// Query heads processed concurrently per attention head group.
    pub q_heads_per_group: usize,
    /// KV heads processed concurrently per attention head group.
    pub kv_heads_per_group: usize,
    /// Sequence token chunk size for head-tiled MoE `split_linear`/`merge_linear` & routing.
    pub token_chunk: usize,
    /// Contiguous routed experts streamed per double-buffered GPU batch.
    pub experts_per_batch: usize,
    /// Whether all `mhc_streams` residual streams remain resident in VRAM (`false` indicates
    /// offloading inactive `mhc_streams - 1` streams to host RAM when the 4-stream residual alone
    /// exceeds the VRAM cap, e.g., 482B 720p 10s under 6 GiB).
    pub mhc_streams_resident: bool,
    /// Estimated peak VRAM bytes (residual + max(attention, MoE) activations + staging weights).
    pub peak_vram_bytes: u64,
    /// Persistent residual stream footprint in VRAM.
    pub residual_bytes: u64,
    /// Peak non-residual activation footprint (max of attention phase and MoE phase).
    pub peak_activation_bytes: u64,
    /// Transient double-buffered GPU weight staging footprint.
    pub weight_staging_bytes: u64,
    /// Remaining VRAM budget strictly below `vram_cap_bytes` available for Tier-0 static pinning.
    pub remaining_weight_vram_bytes: u64,
}

/// Compute a safe `(attn_head_groups, token_chunk, experts_per_batch, mhc_streams_resident)`
/// tiling plan for `(spec, seq_len)` that strictly obeys `peak_vram_bytes <= vram_cap_bytes`.
///
/// Prefers the highest-throughput configuration that fits under `vram_cap_bytes`:
/// 1. Keep `mhc_streams` resident in VRAM when possible (`true`), stepping down to single-stream
///    VRAM residency (`false`, inactive streams streamed from host RAM) only when needed.
/// 2. Minimize `attn_head_groups` (prefer `1` full attention when headroom allows; tile up to
///    `num_kv_heads` GQA-aligned groups under tight caps such as 6 GiB).
/// 3. Maximize `experts_per_batch` (up to `spec.experts_per_slab()`) and `token_chunk` (up to
///    `seq_len`) to maximize Tensor Core utilization and NVMe/PCIe burst efficiency.
pub fn plan_head_tiling(
    spec: &DitMoeLayoutSpec,
    seq_len: usize,
    vram_cap_bytes: u64,
) -> Result<DitMoeTilingPlan> {
    spec.validate()?;
    if seq_len == 0 {
        return Err(ModelError::InvalidInput("seq_len must be > 0".into()));
    }
    if vram_cap_bytes == 0 {
        return Err(ModelError::InvalidInput("vram_cap_bytes must be > 0".into()));
    }

    // Valid GQA-aligned head-group counts: all divisors of `num_kv_heads` (ascending 1..=H_kv).
    let head_group_candidates: Vec<usize> = (1..=spec.num_kv_heads)
        .filter(|&g| spec.num_kv_heads.is_multiple_of(g))
        .collect();

    // Valid expert batch sizes: divisors of `experts_per_slab` (and powers of two) descending down to 1.
    let max_batch = spec.experts_per_slab();
    let mut batch_candidates: Vec<usize> = (1..=max_batch)
        .rev()
        .filter(|&b| max_batch.is_multiple_of(b) || b.is_power_of_two())
        .collect();
    if !batch_candidates.contains(&1) {
        batch_candidates.push(1);
    }

    // Token chunk candidates: full sequence first, then halving down to 512 (clamped to seq_len).
    let mut chunk_candidates = vec![seq_len];
    let mut c = seq_len / 2;
    while c >= 512 {
        chunk_candidates.push(c);
        c /= 2;
    }
    if *chunk_candidates.last().unwrap_or(&0) > 512 {
        chunk_candidates.push(512.min(seq_len));
    }

    let residency_modes: &[bool] = if spec.mhc_streams > 1 {
        &[true, false]
    } else {
        &[true]
    };

    for &mhc_streams_resident in residency_modes {
        for &attn_head_groups in &head_group_candidates {
            for &experts_per_batch in &batch_candidates {
                for &token_chunk in &chunk_candidates {
                    let candidate = evaluate_tiling_candidate(
                        spec,
                        seq_len,
                        attn_head_groups,
                        token_chunk,
                        experts_per_batch,
                        mhc_streams_resident,
                        vram_cap_bytes,
                    );
                    if candidate.peak_vram_bytes <= vram_cap_bytes {
                        return Ok(candidate);
                    }
                }
            }
        }
    }

    // Return a clear diagnostic error reporting the minimum achievable peak VRAM.
    let min_candidate = evaluate_tiling_candidate(
        spec,
        seq_len,
        *head_group_candidates.last().unwrap_or(&1),
        *chunk_candidates.last().unwrap_or(&seq_len),
        1,
        false,
        vram_cap_bytes,
    );
    Err(ModelError::InvalidInput(format!(
        "sequence length {seq_len} cannot fit within VRAM cap {} MiB even with maximal tiling \
         (minimum peak {} MiB)",
        vram_cap_bytes / (1024 * 1024),
        min_candidate.peak_vram_bytes.div_ceil(1024 * 1024),
    )))
}

fn evaluate_tiling_candidate(
    spec: &DitMoeLayoutSpec,
    seq_len: usize,
    attn_head_groups: usize,
    token_chunk: usize,
    experts_per_batch: usize,
    mhc_streams_resident: bool,
    vram_cap_bytes: u64,
) -> DitMoeTilingPlan {
    let s = seq_len as u64;
    let c = spec.hidden_dim as u64;
    let m = spec.mhc_streams as u64;
    let q_per_group = (spec.num_q_heads / attn_head_groups) as u64;
    let kv_per_group = (spec.num_kv_heads / attn_head_groups) as u64;
    let d = spec.attn_head_dim as u64;

    // 1. Persistent residual stream bytes (`[S, mhc_streams, C]` BF16, or 1 active stream when offloaded).
    let residual_bytes = if mhc_streams_resident {
        s * m * c * 2
    } else {
        s * c * 2 + (token_chunk as u64) * c * 2
    };

    // Shared layer pre-mix hidden `[S, C]` + branch output accumulator `[S, C]` (BF16).
    let layer_io_bytes = 2 * s * c * 2;
    // mHC per-token Sinkhorn/pre/post weights `[S, M*M + 2*M]` FP32.
    let mhc_coeff_bytes = s * (m * m + 2 * m) * 4;

    // 2. Attention phase activations (with `attn_head_groups` GQA-aligned head grouping).
    let qo_group_bytes = 2 * s * q_per_group * d * 2;
    let kv_group_bytes = 2 * s * kv_per_group * d * 2;
    // Per-head sigmoid gate + natural-log LSE (`FP32` each) + RoPE cos/sin table (`FP32`).
    let sink_gate_rope_bytes = s * q_per_group * 8 + s * d * 8;
    let attn_activation_bytes =
        layer_io_bytes + mhc_coeff_bytes + qo_group_bytes + kv_group_bytes + sink_gate_rope_bytes + ATTN_WORKSPACE_BYTES;

    // 3. MoE phase activations (head-tiled single-head slice `[token_chunk, d_head]`, never full
    //    `[S, moe_heads * d_head]`!).
    let tc = token_chunk as u64;
    let d_head = spec.moe_head_dim as u64;
    let d_exp = spec.expert_inter_dim as u64;
    let e_per_head = spec.experts_per_head as u64;
    let k = spec.top_k as u64;
    let batch_e = experts_per_batch as u64;

    // Single-head split input + merged output accumulator (`[token_chunk, d_head]` BF16 each).
    let head_tile_io_bytes = 2 * tc * d_head * 2;
    // Router logits `[tc, E]` FP32 + top-k indices/weights/perm tables (`16 B` per assignment).
    let router_bytes = tc * e_per_head * 4 + tc * k * 16;
    // Expected active token rows in this expert batch with 1.5x load-imbalance safety margin.
    let expected_rows = (tc * k * batch_e).div_ceil(e_per_head);
    let batch_rows = ((expected_rows * 3).div_ceil(2)).min(tc * k);
    // Permuted input BF16 (2B) + quantized act (1B) + gate/up SwiGLU7 BF16 (2B) + rotated INT8 (1B) + output BF16 (2B).
    let batch_act_bytes = batch_rows * (d_head * 5 + d_exp * 3);
    let moe_activation_bytes =
        layer_io_bytes + mhc_coeff_bytes + head_tile_io_bytes + router_bytes + batch_act_bytes;

    let peak_activation_bytes = attn_activation_bytes.max(moe_activation_bytes);

    // 4. Double-buffered GPU weight staging (2 × active expert batch slab + transient dense/attn window).
    let expert_ping_pong_bytes = spec.aligned_slab_bytes(experts_per_batch).saturating_mul(2);
    let dense_window_bytes = spec.aligned_non_routed_bytes().min(TRANSIENT_DENSE_WINDOW_BYTES);
    let weight_staging_bytes = expert_ping_pong_bytes.saturating_add(dense_window_bytes);

    let peak_vram_bytes = residual_bytes
        .saturating_add(peak_activation_bytes)
        .saturating_add(weight_staging_bytes);

    DitMoeTilingPlan {
        attn_head_groups,
        q_heads_per_group: q_per_group as usize,
        kv_heads_per_group: kv_per_group as usize,
        token_chunk,
        experts_per_batch,
        mhc_streams_resident,
        peak_vram_bytes,
        residual_bytes,
        peak_activation_bytes,
        weight_staging_bytes,
        remaining_weight_vram_bytes: vram_cap_bytes.saturating_sub(peak_vram_bytes),
    }
}

#[inline]
const fn align_up(bytes: u64, align: u64) -> u64 {
    if align <= 1 {
        return bytes;
    }
    let mask = align - 1;
    bytes.saturating_add(mask) & !mask
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;
    const GB: u64 = 1_000_000_000;

    /// Reference 482B Flagship DiT MoE geometry (`INT4-ConvRot`, `244.85 GB` / `228.04 GiB`,
    /// `10.2 GB` non-routed, 36 MoE layers × 16 heads × 256 experts).
    fn flagship_482b_int4_spec() -> DitMoeLayoutSpec {
        // 3 * 2048 * 512 = 3,145,728 params/expert; 4-bit + row scales ≈ 1,591,808 B/expert
        // Total routed = 36 * 16 * 256 * 1,591,808 = 234.71 GB; + 10.2 GB non-routed = 244.9 GB.
        DitMoeLayoutSpec {
            num_layers: 40,
            moe_layer_indices: (2..38).collect(),
            moe_heads: 16,
            experts_per_head: 256,
            top_k: 8,
            hidden_dim: 6144,
            moe_head_dim: 512,
            expert_inter_dim: 2048,
            num_q_heads: 64,
            num_kv_heads: 8,
            attn_head_dim: 128,
            mhc_streams: 4,
            has_split_merge: true,
            non_routed_bytes: 10_200_000_000,
            expert_bytes: 1_591_808,
            slab_align_bytes: DEFAULT_SLAB_ALIGN_BYTES,
            max_slab_bytes: DEFAULT_MAX_SLAB_BYTES,
        }
    }

    /// Reference 482B Flagship DiT MoE geometry (`NVFP4`, `272.25 GB` / `253.55 GiB`,
    /// `11.3 GB` non-routed, 36 MoE layers × 16 heads × 256 experts).
    fn flagship_482b_nvfp4_spec() -> DitMoeLayoutSpec {
        // 3 * 2048 * 512 = 3,145,728 params/expert * 0.5625 B = 1,769,472 B/expert
        // Total routed = 36 * 16 * 256 * 1,769,472 = 260.91 GB; + 11.3 GB non-routed = 272.2 GB.
        DitMoeLayoutSpec {
            non_routed_bytes: 11_300_000_000,
            expert_bytes: 1_769_472,
            ..flagship_482b_int4_spec()
        }
    }

    /// Reference 114B Preview DiT MoE geometry (Apache-2.0, `W4A8-ConvRot` / `NVFP4`,
    /// `~63.9 GB` / `59.5 GiB`, `~5.2 GB` non-routed, 36 MoE layers × 12 heads × 256 experts).
    fn preview_114b_4bit_spec() -> DitMoeLayoutSpec {
        // 3 * 1280 * 256 = 983,040 params/expert * 0.5625 B = 552,960 B/expert
        // Total routed = 36 * 12 * 256 * 552,960 = 61.15 GB; + 2.8 GB non-routed ≈ 63.95 GB.
        DitMoeLayoutSpec {
            num_layers: 40,
            moe_layer_indices: (2..38).collect(),
            moe_heads: 12,
            experts_per_head: 256,
            top_k: 6,
            hidden_dim: 3072,
            moe_head_dim: 256,
            expert_inter_dim: 1280,
            num_q_heads: 24,
            num_kv_heads: 24,
            attn_head_dim: 128,
            mhc_streams: 4,
            has_split_merge: false,
            non_routed_bytes: 2_800_000_000,
            expert_bytes: 552_960,
            slab_align_bytes: DEFAULT_SLAB_ALIGN_BYTES,
            max_slab_bytes: DEFAULT_MAX_SLAB_BYTES,
        }
    }

    #[test]
    fn flagship_482b_and_preview_114b_6gib_laptop_zero_oom() {
        let flagship = flagship_482b_int4_spec();
        let preview = preview_114b_4bit_spec();

        // (a1) Flagship 482B @ 480p 5s (S = 27,391) under 6 GiB cap:
        //      mHC stays VRAM-resident, peak ~2.6 GiB (well below 6 GiB, zero OOM!).
        let tile_480p = plan_head_tiling(&flagship, 27_391, 6 * GIB).expect("480p 5s fits 6 GiB");
        assert!(tile_480p.mhc_streams_resident);
        assert!(
            tile_480p.peak_vram_bytes <= 6 * GIB,
            "480p 5s peak {} exceeds 6 GiB",
            tile_480p.peak_vram_bytes
        );
        // Tight check against the ~2.67 GiB head-tiled target when head-grouping is selected:
        let tight_480p =
            plan_head_tiling(&flagship, 27_391, 3 * GIB).expect("480p 5s fits <= 3 GiB tiled");
        assert!(tight_480p.mhc_streams_resident);
        assert!(tight_480p.attn_head_groups >= 2);
        assert!(
            tight_480p.peak_vram_bytes <= 2_900_000_000,
            "480p 5s head-tiled peak {} B unexpectedly high",
            tight_480p.peak_vram_bytes
        );

        // (a2) Flagship 482B @ 720p 5s (S = 61,561) under 6 GiB cap:
        //      requires head-grouping (`attn_head_groups > 1`) and fits <= 6 GiB with mHC resident!
        let tile_720p_5s =
            plan_head_tiling(&flagship, 61_561, 6 * GIB).expect("720p 5s fits 6 GiB tiled");
        assert!(tile_720p_5s.mhc_streams_resident);
        assert!(tile_720p_5s.attn_head_groups > 1);
        assert!(tile_720p_5s.peak_vram_bytes <= 6 * GIB);

        // (a3) Flagship 482B @ 720p 10s (S = 115,768) under 6 GiB cap:
        //      4-stream mHC residual alone is 5.30 GiB, so planner automatically offloads inactive
        //      mHC streams (`mhc_streams_resident == false`) to stay strictly <= 6 GiB!
        let tile_720p_10s =
            plan_head_tiling(&flagship, 115_768, 6 * GIB).expect("720p 10s fits 6 GiB via mHC offload");
        assert!(!tile_720p_10s.mhc_streams_resident);
        assert!(tile_720p_10s.peak_vram_bytes <= 6 * GIB);

        // (a4) Laptop 6 GiB VRAM / 16 GiB pinned RAM residency split:
        //      non-routed (10.2 GB) pinned 100% in Tier 1 PinnedHostRam (never touches disk!).
        let laptop_plan =
            plan_dit_moe_residency(&flagship, tile_480p.remaining_weight_vram_bytes, 16 * GIB)
                .expect("laptop residency plan");
        assert_eq!(laptop_plan.non_routed_location, ExpertSlabLocation::PinnedHostRam);
        assert!(laptop_plan.vram_pinned_bytes <= tile_480p.remaining_weight_vram_bytes);
        assert!(laptop_plan.pinned_host_ram_bytes <= 16 * GIB);
        assert!(laptop_plan.direct_disk_bytes > 200 * GB);
        assert_eq!(
            laptop_plan.vram_pinned_bytes
                + laptop_plan.pinned_host_ram_bytes
                + laptop_plan.direct_disk_bytes,
            laptop_plan.total_model_bytes
        );

        // (a5) Preview 114B @ 512x896 10s (S = 30,464) under 6 GiB cap:
        //      fits comfortably with mHC resident and >= 3 GiB margin!
        let preview_tile =
            plan_head_tiling(&preview, 30_464, 6 * GIB).expect("Preview 114B 10s fits 6 GiB");
        assert!(preview_tile.mhc_streams_resident);
        assert!(
            preview_tile.peak_vram_bytes <= 2_300_000_000,
            "Preview 114B peak {} B unexpectedly high",
            preview_tile.peak_vram_bytes
        );
        assert!(preview_tile.remaining_weight_vram_bytes >= 3 * GIB);
    }

    #[test]
    fn flagship_482b_and_preview_114b_desktop_24g_64g_and_workstation_32g_128g() {
        let flagship_int4 = flagship_482b_int4_spec();
        let flagship_nvfp4 = flagship_482b_nvfp4_spec();
        let preview = preview_114b_4bit_spec();

        // (b) 24G VRAM / 64G RAM desktop (12 GiB VRAM weight budget, 40 GiB pinned RAM budget):
        //     Non-routed weights (10.2 GB) fit 100% in Tier 0 VRAM; remaining ~2.6 GB VRAM +
        //     40 GiB RAM hold contiguous expert slabs; tail streams deterministically from NVMe.
        let desktop_482b =
            plan_dit_moe_residency(&flagship_int4, 12 * GIB, 40 * GIB).expect("24G/64G desktop");
        assert_eq!(desktop_482b.experts_per_slab, 32);
        assert_eq!(desktop_482b.non_routed_location, ExpertSlabLocation::VramPinned);
        assert!(desktop_482b.vram_pinned_bytes <= 12 * GIB);
        assert!(desktop_482b.pinned_host_ram_bytes <= 40 * GIB);
        let (v_cnt, r_cnt, d_cnt) = desktop_482b.tier_slab_counts();
        assert!(v_cnt > 0 && r_cnt > 0 && d_cnt > 0);
        assert_eq!(desktop_482b.disk_prefetch_order.len(), d_cnt);
        // Verify strictly ascending deterministic sequential prefetch order `(layer, head, expert_start)`.
        for pair in desktop_482b.disk_prefetch_order.windows(2) {
            assert!(pair[0] < pair[1], "prefetch order must be strictly ascending");
        }
        // Verify every slab is <= 64 MiB and 4 KiB-aligned.
        for slab in &desktop_482b.slabs {
            assert!(slab.bytes <= DEFAULT_MAX_SLAB_BYTES);
            assert_eq!(slab.bytes % DEFAULT_SLAB_ALIGN_BYTES, 0);
            assert_eq!(slab.tier_offset % DEFAULT_SLAB_ALIGN_BYTES, 0);
        }

        // Preview 114B (63.95 GB ≈ 59.6 GiB) on 24G VRAM / 64G RAM (14 GiB VRAM + 48 GiB RAM = 62 GiB):
        // fits 100% in VRAM + Pinned Host RAM with ZERO disk streaming!
        let desktop_114b =
            plan_dit_moe_residency(&preview, 14 * GIB, 48 * GIB).expect("Preview on 24G/64G");
        assert_eq!(desktop_114b.non_routed_location, ExpertSlabLocation::VramPinned);
        assert_eq!(desktop_114b.direct_disk_bytes, 0);
        assert!(desktop_114b.disk_prefetch_order.is_empty());

        // (c) 32G VRAM / 128G RAM workstation (18 GiB VRAM weight budget, 96 GiB pinned RAM budget):
        let ws_482b =
            plan_dit_moe_residency(&flagship_nvfp4, 18 * GIB, 96 * GIB).expect("32G/128G workstation");
        assert_eq!(ws_482b.experts_per_slab, 32);
        assert_eq!(ws_482b.non_routed_location, ExpertSlabLocation::VramPinned);
        assert!(ws_482b.vram_pinned_bytes <= 18 * GIB);
        assert!(ws_482b.pinned_host_ram_bytes <= 96 * GIB);
        assert!(ws_482b.direct_disk_bytes < 160 * GB);
        assert!(ws_482b.direct_disk_bytes > 130 * GB);
        assert_eq!(
            ws_482b.location_of(2, 0, 0),
            Some(ExpertSlabLocation::VramPinned)
        );
        assert_eq!(
            ws_482b.location_of(37, 15, 255),
            Some(ExpertSlabLocation::DirectDisk)
        );
    }

    #[test]
    fn flagship_482b_and_preview_114b_pro_6000_96g_256g_zero_disk_bytes() {
        let flagship_nvfp4 = flagship_482b_nvfp4_spec();
        let flagship_int4 = flagship_482b_int4_spec();
        let preview = preview_114b_4bit_spec();

        // (d) 96G VRAM / 256G RAM PRO 6000 (`76 GiB` VRAM weight cache + `196 GiB` pinned host RAM = `272 GiB`):
        //     ZERO bytes read from disk for both Flagship 482B NVFP4 (253.6 GiB) and INT4 (228.0 GiB)!
        for spec in [&flagship_nvfp4, &flagship_int4] {
            let plan = plan_dit_moe_residency(spec, 76 * GIB, 196 * GIB)
                .expect("PRO 6000 96G/256G plan");
            assert_eq!(plan.non_routed_location, ExpertSlabLocation::VramPinned);
            assert_eq!(plan.direct_disk_bytes, 0, "PRO 6000 must read 0 bytes from disk");
            assert_eq!(plan.disk_bytes_per_step(), 0);
            assert!(plan.disk_prefetch_order.is_empty());
            assert!(plan.vram_pinned_bytes <= 76 * GIB);
            assert!(plan.pinned_host_ram_bytes <= 196 * GIB);
            assert_eq!(
                plan.vram_pinned_bytes + plan.pinned_host_ram_bytes,
                plan.total_model_bytes
            );
            assert_eq!(plan.pcie_bytes_per_step(), plan.pinned_host_ram_bytes);
        }

        // Preview 114B (59.6 GiB) fits 100% inside 76 GiB VRAM on PRO 6000 — ZERO disk AND ZERO PCIe!
        let preview_pro =
            plan_dit_moe_residency(&preview, 76 * GIB, 196 * GIB).expect("Preview on PRO 6000");
        assert_eq!(preview_pro.direct_disk_bytes, 0);
        assert_eq!(preview_pro.pinned_host_ram_bytes, 0);
        assert_eq!(preview_pro.pcie_bytes_per_step(), 0);
        assert_eq!(preview_pro.double_buffer_staging_bytes, 0);
    }

    #[test]
    fn planner_validation_rejects_invalid_specs_and_impossible_caps() {
        let mut bad = flagship_482b_int4_spec();
        bad.moe_layer_indices = vec![5, 5];
        assert!(plan_dit_moe_residency(&bad, 0, 0).is_err());

        let mut bad_gqa = flagship_482b_int4_spec();
        bad_gqa.num_q_heads = 63;
        assert!(plan_head_tiling(&bad_gqa, 1024, 6 * GIB).is_err());

        // Tiny impossible VRAM cap fails loudly instead of silently exceeding cap.
        let flagship = flagship_482b_int4_spec();
        assert!(plan_head_tiling(&flagship, 27_391, 64 * 1024 * 1024).is_err());
    }
}
