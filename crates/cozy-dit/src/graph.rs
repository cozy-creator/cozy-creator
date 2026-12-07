//! Explicit per-block `CUgraphExec` capture + `cuGraphLaunch` + async copy-stream `varena`
//! VMM prefetch & eviction scheduler (`xs-232`).
//!
//! Why per-block `CUgraphExec` instead of one monolithic full-model CUDA graph:
//! 1. **6 GiB consumer GPU streaming:** Weights + activations exceed VRAM; each DiT block gets
//!    its own stable `varena` VMM virtual-address range (`va[i]`), allowing `graph_block[i]` to
//!    bake `va[i]` once while physical pages stream in on `copy_stream` for `block[i+1]` and
//!    unmap behind `compute_done[i-1]` for `block[i-1]`.
//! 2. **Windows WDDM safety:** Each `cuGraphLaunch(graph_block[i])` runs ~1–15 ms, safely below
//!    Windows WDDM's 2 s TDR timeout (`WDDM_TDR_GUARD_MS`).
//! 3. **Instant cancellation:** Rust polls the atomic cancel flag between every block boundary
//!    before issuing the next `cuGraphLaunch`.
//! 4. **Full-residency fast path:** When all blocks + pinned weights + activations fit in VRAM,
//!    zero evictions are scheduled and per-block `cuGraphLaunch` sequences run back-to-back.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::weights::QuantLane;
use crate::{Error, Result};

/// Windows WDDM TDR safety budget per single `CUgraphExec` launch (well below 2,000 ms TDR).
pub const WDDM_TDR_GUARD_MS: f64 = 250.0;

/// One kernel operation inside a per-block `CUgraphExec` capture specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum BlockKernelOp {
    /// AdaLN-Zero / LayerNorm + modulation shift/scale/gate preparation.
    ModulatedNorm {
        label: String,
        hidden_dim: usize,
        fused_with_quant: bool,
    },
    /// Quantized or dense linear projection (`cozy_int8`, `cozy_fp8`, `cozy_svdq`, `cuBLASLt`).
    Linear {
        label: String,
        weight_key: String,
        in_features: usize,
        out_features: usize,
        lane: QuantLane,
    },
    /// Fused Q/K RMSNorm + 4D RoPE (`launch_rms_rope_kernel`).
    QkRmsNormRope {
        label: String,
        heads: usize,
        head_dim: usize,
        interleaved: bool,
    },
    /// Joint or self attention (`sage3`, `fa3`, or `attn4`).
    Attention {
        label: String,
        heads: usize,
        head_dim: usize,
        seq_len: usize,
    },
    /// Gated SwiGLU / GeGLU activation + residual gate add.
    GatedMlpResidual {
        label: String,
        hidden_dim: usize,
        ff_dim: usize,
    },
}

/// Complete capture specification for one per-block `CUgraphExec` (`graph_block[i]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlockGraphSpec {
    pub block_index: usize,
    pub name: String,
    /// Aligned `varena` `Region` size in bytes for this block's weights.
    pub region_bytes: u64,
    /// Estimated single-block GPU duration in ms (checked against `WDDM_TDR_GUARD_MS`).
    pub estimated_ms: f64,
    /// Ordered kernel sequence captured inside `graph_block[block_index]`.
    pub ops: Vec<BlockKernelOp>,
}

/// VRAM budget breakdown for a single GPU (e.g. 6 GiB consumer GPU or 24 GiB workstation GPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VmmBudget {
    pub capacity_bytes: u64,
    pub pinned_resident_bytes: u64,
    pub activation_scratch_bytes: u64,
    /// Remaining physical VRAM available for resident DiT block weights.
    pub stream_window_bytes: u64,
}

impl VmmBudget {
    /// Compute the block streaming window, failing loudly if pinned shared weights + activation
    /// scratch already exceed device capacity.
    pub fn new(
        capacity_bytes: u64,
        pinned_resident_bytes: u64,
        activation_scratch_bytes: u64,
    ) -> Result<Self> {
        let fixed = pinned_resident_bytes
            .checked_add(activation_scratch_bytes)
            .ok_or_else(|| Error::Schedule("fixed VRAM footprint overflow".into()))?;
        if fixed >= capacity_bytes {
            return Err(Error::Schedule(format!(
                "pinned ({pinned_resident_bytes} B) + activations ({activation_scratch_bytes} B) >= capacity ({capacity_bytes} B)"
            )));
        }
        Ok(Self {
            capacity_bytes,
            pinned_resident_bytes,
            activation_scratch_bytes,
            stream_window_bytes: capacity_bytes - fixed,
        })
    }

    /// Fixed baseline VRAM footprint (`pinned + activation_scratch`).
    pub fn fixed_bytes(&self) -> u64 {
        self.pinned_resident_bytes + self.activation_scratch_bytes
    }
}

/// Logical CUDA event identifier connecting `copy_stream` and `compute_stream`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StreamEventId {
    CopyDone { block: usize },
    ComputeDone { block: usize },
}

/// Execution mode chosen from model size vs `VmmBudget`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyMode {
    /// All blocks fit simultaneously in VRAM: zero copy-stream evictions during steps.
    FullResident,
    /// Double-buffered (or multi-slot) overlapped copy/compute VMM streaming.
    DoubleBufferedStreaming,
    /// Tight single-block window: sequential prefetch -> launch -> evict (still stays under cap).
    SingleSlotStreaming,
}

/// One deterministic step in the per-block `cuGraphLaunch` + async VMM pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ScheduleOp {
    /// Poll atomic cancellation flag at block boundary before submitting GPU work.
    CancelCheck { block: usize },
    /// Map physical pages for `block` into its stable `varena` VA on `copy_stream`,
    /// then record `signal_event` (`CopyDone { block }`).
    PrefetchBlock {
        block: usize,
        bytes: u64,
        signal_event: StreamEventId,
    },
    /// `cuStreamWaitEvent(compute_stream, wait_event)` so `cuGraphLaunch` never reads unmapped pages.
    WaitPrefetchReady {
        block: usize,
        wait_event: StreamEventId,
    },
    /// `cuGraphLaunch(graph_block[block], compute_stream)` over stable `varena` VAs.
    LaunchBlockGraph {
        block: usize,
        op_count: usize,
    },
    /// `cuEventRecord(ComputeDone { block }, compute_stream)`.
    RecordComputeDone {
        block: usize,
        signal_event: StreamEventId,
    },
    /// Unmap physical pages of `block` behind `wait_event` (`ComputeDone { block }`),
    /// preserving the stable virtual address reservation in `varena`.
    EvictBlock {
        block: usize,
        bytes: u64,
        wait_event: StreamEventId,
    },
}

/// Complete ordered execution schedule for one denoising step across all DiT blocks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockStreamSchedule {
    pub mode: ResidencyMode,
    pub block_count: usize,
    pub max_concurrent_blocks: usize,
    pub peak_resident_block_bytes: u64,
    pub peak_total_vram_bytes: u64,
    pub ops: Vec<ScheduleOp>,
}

/// Compact summary of a schedule for CLI / telemetry reporting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamingPlanSummary {
    pub mode: ResidencyMode,
    pub block_count: usize,
    pub max_concurrent_blocks: usize,
    pub peak_resident_block_bytes: u64,
    pub peak_total_vram_bytes: u64,
    pub prefetch_ops: usize,
    pub launch_ops: usize,
    pub evict_ops: usize,
    pub cancel_checks: usize,
}

impl BlockStreamSchedule {
    pub fn summary(&self) -> StreamingPlanSummary {
        let mut prefetch_ops = 0;
        let mut launch_ops = 0;
        let mut evict_ops = 0;
        let mut cancel_checks = 0;
        for op in &self.ops {
            match op {
                ScheduleOp::PrefetchBlock { .. } => prefetch_ops += 1,
                ScheduleOp::LaunchBlockGraph { .. } => launch_ops += 1,
                ScheduleOp::EvictBlock { .. } => evict_ops += 1,
                ScheduleOp::CancelCheck { .. } => cancel_checks += 1,
                ScheduleOp::WaitPrefetchReady { .. } | ScheduleOp::RecordComputeDone { .. } => {}
            }
        }
        StreamingPlanSummary {
            mode: self.mode,
            block_count: self.block_count,
            max_concurrent_blocks: self.max_concurrent_blocks,
            peak_resident_block_bytes: self.peak_resident_block_bytes,
            peak_total_vram_bytes: self.peak_total_vram_bytes,
            prefetch_ops,
            launch_ops,
            evict_ops,
            cancel_checks,
        }
    }
}

/// Verification receipt proving every safety and overlap invariant of a [`BlockStreamSchedule`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduleVerification {
    pub blocks_launched: usize,
    pub overlapped_prefetches: usize,
    pub peak_total_vram_bytes: u64,
    pub capacity_bytes: u64,
    pub wddm_safe: bool,
    pub zero_use_before_ready: bool,
    pub zero_budget_overflow: bool,
}

/// Build an explicit per-block `cuGraphLaunch` + async copy-stream VMM prefetch/eviction
/// schedule that strictly respects `budget` and maximizes copy/compute overlap.
pub fn build_block_stream_schedule(
    blocks: &[BlockGraphSpec],
    budget: &VmmBudget,
) -> Result<BlockStreamSchedule> {
    if blocks.is_empty() {
        return Err(Error::Schedule("cannot schedule zero DiT blocks".into()));
    }
    for b in blocks {
        if b.region_bytes > budget.stream_window_bytes {
            return Err(Error::Schedule(format!(
                "block {} ({}) requires {} B, exceeding available VMM stream window {} B",
                b.block_index, b.name, b.region_bytes, budget.stream_window_bytes
            )));
        }
        if b.estimated_ms > WDDM_TDR_GUARD_MS {
            return Err(Error::Schedule(format!(
                "block {} ({}) estimated {:.1} ms exceeds WDDM TDR safety guard {:.1} ms",
                b.block_index, b.name, b.estimated_ms, WDDM_TDR_GUARD_MS
            )));
        }
    }

    let total_block_bytes: u64 = blocks.iter().map(|b| b.region_bytes).sum();
    let max_two_adjacent: u64 = blocks
        .windows(2)
        .map(|w| w[0].region_bytes + w[1].region_bytes)
        .max()
        .unwrap_or(blocks[0].region_bytes);

    let mode = if total_block_bytes <= budget.stream_window_bytes {
        ResidencyMode::FullResident
    } else if max_two_adjacent <= budget.stream_window_bytes {
        ResidencyMode::DoubleBufferedStreaming
    } else {
        ResidencyMode::SingleSlotStreaming
    };

    let mut ops = Vec::with_capacity(blocks.len() * 6);
    let mut resident: BTreeMap<usize, u64> = BTreeMap::new();
    let mut resident_bytes = 0u64;
    let mut peak_resident_block_bytes = 0u64;
    let mut max_concurrent_blocks = 0usize;

    let record_peak = |resident: &BTreeMap<usize, u64>,
                       resident_bytes: u64,
                       peak_bytes: &mut u64,
                       max_blocks: &mut usize| {
        if resident_bytes > *peak_bytes {
            *peak_bytes = resident_bytes;
        }
        if resident.len() > *max_blocks {
            *max_blocks = resident.len();
        }
    };

    match mode {
        ResidencyMode::FullResident => {
            // Prefetch all blocks once; stay resident with zero evictions across steps.
            for b in blocks {
                ops.push(ScheduleOp::PrefetchBlock {
                    block: b.block_index,
                    bytes: b.region_bytes,
                    signal_event: StreamEventId::CopyDone {
                        block: b.block_index,
                    },
                });
                resident.insert(b.block_index, b.region_bytes);
                resident_bytes += b.region_bytes;
                record_peak(
                    &resident,
                    resident_bytes,
                    &mut peak_resident_block_bytes,
                    &mut max_concurrent_blocks,
                );
            }
            for b in blocks {
                ops.push(ScheduleOp::CancelCheck {
                    block: b.block_index,
                });
                ops.push(ScheduleOp::WaitPrefetchReady {
                    block: b.block_index,
                    wait_event: StreamEventId::CopyDone {
                        block: b.block_index,
                    },
                });
                ops.push(ScheduleOp::LaunchBlockGraph {
                    block: b.block_index,
                    op_count: b.ops.len(),
                });
                ops.push(ScheduleOp::RecordComputeDone {
                    block: b.block_index,
                    signal_event: StreamEventId::ComputeDone {
                        block: b.block_index,
                    },
                });
            }
        }
        ResidencyMode::DoubleBufferedStreaming => {
            // Double-buffered sliding window:
            //   1. Prefetch block[0].
            //   2. For each block i:
            //      - CancelCheck(i)
            //      - WaitPrefetchReady(i)
            //      - Evict oldest completed blocks if needed to make room for block[i+1]
            //      - PrefetchBlock(i+1) on copy_stream (overlaps with LaunchBlockGraph(i)!)
            //      - LaunchBlockGraph(i) on compute_stream
            //      - RecordComputeDone(i)
            //      - If i > 0 and block[i-1] is still resident and window is tight, evict block[i-1]
            let mut completed_fifo: Vec<usize> = Vec::new();
            let first = &blocks[0];
            ops.push(ScheduleOp::PrefetchBlock {
                block: first.block_index,
                bytes: first.region_bytes,
                signal_event: StreamEventId::CopyDone {
                    block: first.block_index,
                },
            });
            resident.insert(first.block_index, first.region_bytes);
            resident_bytes += first.region_bytes;
            record_peak(
                &resident,
                resident_bytes,
                &mut peak_resident_block_bytes,
                &mut max_concurrent_blocks,
            );

            for i in 0..blocks.len() {
                let cur = &blocks[i];
                ops.push(ScheduleOp::CancelCheck {
                    block: cur.block_index,
                });
                ops.push(ScheduleOp::WaitPrefetchReady {
                    block: cur.block_index,
                    wait_event: StreamEventId::CopyDone {
                        block: cur.block_index,
                    },
                });

                // Issue overlapped prefetch for block[i + 1] before launching block[i].
                if let Some(next) = blocks.get(i + 1)
                    && !resident.contains_key(&next.block_index)
                {
                    while resident_bytes + next.region_bytes > budget.stream_window_bytes {
                        let evict_idx = completed_fifo.remove(0);
                        let evicted_bytes = resident.remove(&evict_idx).ok_or_else(|| {
                            Error::Schedule(format!(
                                "cannot reclaim completed block {evict_idx} for block {}",
                                next.block_index
                            ))
                        })?;
                        resident_bytes -= evicted_bytes;
                        ops.push(ScheduleOp::EvictBlock {
                            block: evict_idx,
                            bytes: evicted_bytes,
                            wait_event: StreamEventId::ComputeDone { block: evict_idx },
                        });
                    }
                    ops.push(ScheduleOp::PrefetchBlock {
                        block: next.block_index,
                        bytes: next.region_bytes,
                        signal_event: StreamEventId::CopyDone {
                            block: next.block_index,
                        },
                    });
                    resident.insert(next.block_index, next.region_bytes);
                    resident_bytes += next.region_bytes;
                    record_peak(
                        &resident,
                        resident_bytes,
                        &mut peak_resident_block_bytes,
                        &mut max_concurrent_blocks,
                    );
                }

                ops.push(ScheduleOp::LaunchBlockGraph {
                    block: cur.block_index,
                    op_count: cur.ops.len(),
                });
                ops.push(ScheduleOp::RecordComputeDone {
                    block: cur.block_index,
                    signal_event: StreamEventId::ComputeDone {
                        block: cur.block_index,
                    },
                });
                completed_fifo.push(cur.block_index);
            }
        }
        ResidencyMode::SingleSlotStreaming => {
            // Ultra-tight window (only 1 block fits at a time): prefetch -> wait -> launch -> evict.
            for b in blocks {
                ops.push(ScheduleOp::CancelCheck {
                    block: b.block_index,
                });
                ops.push(ScheduleOp::PrefetchBlock {
                    block: b.block_index,
                    bytes: b.region_bytes,
                    signal_event: StreamEventId::CopyDone {
                        block: b.block_index,
                    },
                });
                resident.insert(b.block_index, b.region_bytes);
                resident_bytes += b.region_bytes;
                record_peak(
                    &resident,
                    resident_bytes,
                    &mut peak_resident_block_bytes,
                    &mut max_concurrent_blocks,
                );
                ops.push(ScheduleOp::WaitPrefetchReady {
                    block: b.block_index,
                    wait_event: StreamEventId::CopyDone {
                        block: b.block_index,
                    },
                });
                ops.push(ScheduleOp::LaunchBlockGraph {
                    block: b.block_index,
                    op_count: b.ops.len(),
                });
                ops.push(ScheduleOp::RecordComputeDone {
                    block: b.block_index,
                    signal_event: StreamEventId::ComputeDone {
                        block: b.block_index,
                    },
                });
                ops.push(ScheduleOp::EvictBlock {
                    block: b.block_index,
                    bytes: b.region_bytes,
                    wait_event: StreamEventId::ComputeDone {
                        block: b.block_index,
                    },
                });
                resident.remove(&b.block_index);
                resident_bytes -= b.region_bytes;
            }
        }
    }

    Ok(BlockStreamSchedule {
        mode,
        block_count: blocks.len(),
        max_concurrent_blocks,
        peak_resident_block_bytes,
        peak_total_vram_bytes: budget.fixed_bytes() + peak_resident_block_bytes,
        ops,
    })
}

/// Deterministically verify every safety, synchronization, and memory-cap invariant of a
/// [`BlockStreamSchedule`]:
/// - Zero use-before-ready (every `LaunchBlockGraph(i)` is preceded by `PrefetchBlock(i)` and
///   `WaitPrefetchReady(i)` while `i` remains resident).
/// - Zero premature eviction (every `EvictBlock(i)` waits on an already-recorded `ComputeDone(i)`).
/// - Memory cap never exceeded (`fixed_bytes + sum(resident_blocks) <= capacity_bytes` at every op).
/// - Every block `0..N` is launched exactly once.
/// - Every block's estimated runtime stays under `WDDM_TDR_GUARD_MS`.
pub fn verify_schedule(
    schedule: &BlockStreamSchedule,
    blocks: &[BlockGraphSpec],
    budget: &VmmBudget,
) -> Result<ScheduleVerification> {
    let block_sizes: BTreeMap<usize, u64> = blocks
        .iter()
        .map(|b| (b.block_index, b.region_bytes))
        .collect();
    let wddm_safe = blocks.iter().all(|b| b.estimated_ms <= WDDM_TDR_GUARD_MS);
    if !wddm_safe {
        return Err(Error::Schedule(
            "one or more blocks exceed WDDM TDR guard".into(),
        ));
    }

    let mut resident: BTreeMap<usize, u64> = BTreeMap::new();
    let mut resident_bytes = 0u64;
    let mut peak_total = budget.fixed_bytes();
    let mut signaled_events: BTreeSet<StreamEventId> = BTreeSet::new();
    let mut waited_ready: BTreeSet<usize> = BTreeSet::new();
    let mut launched: BTreeSet<usize> = BTreeSet::new();
    let mut overlapped_prefetches = 0usize;
    let mut pending_next_launch_idx: usize = 0;

    for op in &schedule.ops {
        match *op {
            ScheduleOp::CancelCheck { block } => {
                if !block_sizes.contains_key(&block) {
                    return Err(Error::Schedule(format!(
                        "CancelCheck references unknown block {block}"
                    )));
                }
            }
            ScheduleOp::PrefetchBlock {
                block,
                bytes,
                signal_event,
            } => {
                let expected = *block_sizes
                    .get(&block)
                    .ok_or_else(|| Error::Schedule(format!("unknown block {block}")))?;
                if bytes != expected {
                    return Err(Error::Schedule(format!(
                        "PrefetchBlock({block}) size {bytes} != {expected}"
                    )));
                }
                if resident.contains_key(&block) {
                    return Err(Error::Schedule(format!(
                        "double prefetch of already-resident block {block}"
                    )));
                }
                if block > pending_next_launch_idx
                    && resident.contains_key(&pending_next_launch_idx)
                    && !launched.contains(&pending_next_launch_idx)
                {
                    overlapped_prefetches += 1;
                }
                resident.insert(block, bytes);
                resident_bytes += bytes;
                let total = budget.fixed_bytes() + resident_bytes;
                if total > budget.capacity_bytes {
                    return Err(Error::Schedule(format!(
                        "VRAM cap exceeded at PrefetchBlock({block}): {total} > {}",
                        budget.capacity_bytes
                    )));
                }
                if total > peak_total {
                    peak_total = total;
                }
                signaled_events.insert(signal_event);
            }
            ScheduleOp::WaitPrefetchReady { block, wait_event } => {
                if !resident.contains_key(&block) {
                    return Err(Error::Schedule(format!(
                        "WaitPrefetchReady({block}) while block is not resident"
                    )));
                }
                if !signaled_events.contains(&wait_event) {
                    return Err(Error::Schedule(format!(
                        "WaitPrefetchReady({block}) waiting on unsignaled event {wait_event:?}"
                    )));
                }
                waited_ready.insert(block);
            }
            ScheduleOp::LaunchBlockGraph { block, .. } => {
                if !resident.contains_key(&block) {
                    return Err(Error::Schedule(format!(
                        "use-before-ready: LaunchBlockGraph({block}) while not resident"
                    )));
                }
                if !waited_ready.contains(&block) {
                    return Err(Error::Schedule(format!(
                        "use-before-ready: LaunchBlockGraph({block}) without WaitPrefetchReady"
                    )));
                }
                if !launched.insert(block) {
                    return Err(Error::Schedule(format!(
                        "block {block} launched more than once in one step"
                    )));
                }
                pending_next_launch_idx = block + 1;
            }
            ScheduleOp::RecordComputeDone {
                block,
                signal_event,
            } => {
                if !launched.contains(&block) {
                    return Err(Error::Schedule(format!(
                        "RecordComputeDone({block}) before LaunchBlockGraph({block})"
                    )));
                }
                signaled_events.insert(signal_event);
            }
            ScheduleOp::EvictBlock {
                block,
                bytes,
                wait_event,
            } => {
                if !launched.contains(&block) {
                    return Err(Error::Schedule(format!(
                        "premature eviction of unlaunched block {block}"
                    )));
                }
                if !signaled_events.contains(&wait_event) {
                    return Err(Error::Schedule(format!(
                        "EvictBlock({block}) waiting on unsignaled compute event {wait_event:?}"
                    )));
                }
                let removed = resident.remove(&block).ok_or_else(|| {
                    Error::Schedule(format!("EvictBlock({block}) on non-resident block"))
                })?;
                if removed != bytes {
                    return Err(Error::Schedule(format!(
                        "EvictBlock({block}) size {bytes} != {removed}"
                    )));
                }
                resident_bytes -= removed;
                waited_ready.remove(&block);
            }
        }
    }

    if launched.len() != blocks.len() {
        return Err(Error::Schedule(format!(
            "launched {} blocks, expected {}",
            launched.len(),
            blocks.len()
        )));
    }

    Ok(ScheduleVerification {
        blocks_launched: launched.len(),
        overlapped_prefetches,
        peak_total_vram_bytes: peak_total,
        capacity_bytes: budget.capacity_bytes,
        wddm_safe,
        zero_use_before_ready: true,
        zero_budget_overflow: peak_total <= budget.capacity_bytes,
    })
}

#[cfg(feature = "cuda")]
pub mod cuda_runtime {
    //! Live CUDA Driver `CUgraphExec` capture/launch + `copy_stream`/`compute_stream` holder.

    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::cuda_ffi::{
        CU_EVENT_DISABLE_TIMING, CU_STREAM_NON_BLOCKING, CuEvent, CuGraphExec, CuStream,
        CudaDriver,
    };
    use crate::{Error, Result};

    /// Owns the two non-blocking CUDA streams (`compute_stream` + `copy_stream`) and
    /// instantiated per-block `CUgraphExec` handles for zero-overhead `cuGraphLaunch` replay.
    pub struct CudaBlockGraphRuntime {
        driver: CudaDriver,
        compute_stream: CuStream,
        copy_stream: CuStream,
        copy_done_events: Vec<CuEvent>,
        compute_done_events: Vec<CuEvent>,
        block_graphs: Vec<Option<CuGraphExec>>,
    }

    impl CudaBlockGraphRuntime {
        pub fn new(block_count: usize) -> Result<Self> {
            let driver = CudaDriver::load()?;
            let compute_stream = driver.stream_create(CU_STREAM_NON_BLOCKING)?;
            let copy_stream = driver.stream_create(CU_STREAM_NON_BLOCKING)?;
            let mut copy_done_events = Vec::with_capacity(block_count);
            let mut compute_done_events = Vec::with_capacity(block_count);
            for _ in 0..block_count {
                copy_done_events.push(driver.event_create(CU_EVENT_DISABLE_TIMING)?);
                compute_done_events.push(driver.event_create(CU_EVENT_DISABLE_TIMING)?);
            }
            Ok(Self {
                driver,
                compute_stream,
                copy_stream,
                copy_done_events,
                compute_done_events,
                block_graphs: vec![None; block_count],
            })
        }

        pub fn compute_stream(&self) -> CuStream {
            self.compute_stream
        }

        pub fn copy_stream(&self) -> CuStream {
            self.copy_stream
        }

        pub fn driver(&self) -> &CudaDriver {
            &self.driver
        }

        pub fn block_count(&self) -> usize {
            self.block_graphs.len()
        }

        pub fn copy_done_event(&self, block: usize) -> Option<CuEvent> {
            self.copy_done_events.get(block).copied()
        }

        pub fn compute_done_event(&self, block: usize) -> Option<CuEvent> {
            self.compute_done_events.get(block).copied()
        }

        pub fn block_graph(&self, block: usize) -> Option<CuGraphExec> {
            self.block_graphs.get(block).copied().flatten()
        }

        pub fn check_cancelled(cancel: &AtomicBool, block: usize) -> Result<()> {
            if cancel.load(Ordering::Acquire) {
                Err(Error::Schedule(format!(
                    "cancelled cleanly at block boundary {block}"
                )))
            } else {
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_blocks(count: usize, bytes_each: u64) -> Vec<BlockGraphSpec> {
        (0..count)
            .map(|i| BlockGraphSpec {
                block_index: i,
                name: format!("block_{i}"),
                region_bytes: bytes_each,
                estimated_ms: 4.5,
                ops: vec![BlockKernelOp::Attention {
                    label: "attn".into(),
                    heads: 48,
                    head_dim: 128,
                    seq_len: 4608,
                }],
            })
            .collect()
    }

    #[test]
    fn six_gib_double_buffered_streaming_preserves_all_invariants() {
        // 56 blocks * 550 MiB (~30.8 GiB model) streamed inside a 6 GiB consumer GPU!
        // Pinned = 700 MiB, activations = 1.2 GiB -> ~4.1 GiB streaming window (fits 7 blocks!).
        let mib = 1024 * 1024_u64;
        let blocks = synthetic_blocks(56, 550 * mib);
        let budget = VmmBudget::new(6 * 1024 * mib, 700 * mib, 1200 * mib).unwrap();

        let sched = build_block_stream_schedule(&blocks, &budget).unwrap();
        assert_eq!(sched.mode, ResidencyMode::DoubleBufferedStreaming);
        assert!(sched.peak_total_vram_bytes <= budget.capacity_bytes);

        let receipt = verify_schedule(&sched, &blocks, &budget).unwrap();
        assert_eq!(receipt.blocks_launched, 56);
        assert!(receipt.zero_use_before_ready);
        assert!(receipt.zero_budget_overflow);
        assert!(receipt.wddm_safe);
        // Every block transition 0..55 should overlap prefetch(i+1) with launch(i).
        assert_eq!(receipt.overlapped_prefetches, 55);
    }

    #[test]
    fn tight_six_gib_two_slot_overlap_never_exceeds_cap() {
        // 16 blocks * 1.5 GiB each, 6 GiB GPU with 2.5 GiB fixed -> 3.5 GiB window (exact 2 slots).
        let mib = 1024 * 1024_u64;
        let blocks = synthetic_blocks(16, 1536 * mib);
        let budget = VmmBudget::new(6 * 1024 * mib, 1024 * mib, 1536 * mib).unwrap();

        let sched = build_block_stream_schedule(&blocks, &budget).unwrap();
        assert_eq!(sched.mode, ResidencyMode::DoubleBufferedStreaming);
        assert_eq!(sched.max_concurrent_blocks, 2);
        assert_eq!(sched.peak_total_vram_bytes, 5632 * mib);
        let receipt = verify_schedule(&sched, &blocks, &budget).unwrap();
        assert_eq!(receipt.overlapped_prefetches, 15);
    }

    #[test]
    fn full_residency_on_24gib_has_zero_evictions() {
        let mib = 1024 * 1024_u64;
        let blocks = synthetic_blocks(12, 512 * mib);
        let budget = VmmBudget::new(24 * 1024 * mib, 1024 * mib, 2048 * mib).unwrap();

        let sched = build_block_stream_schedule(&blocks, &budget).unwrap();
        assert_eq!(sched.mode, ResidencyMode::FullResident);
        assert_eq!(sched.summary().evict_ops, 0);
        let receipt = verify_schedule(&sched, &blocks, &budget).unwrap();
        assert_eq!(receipt.blocks_launched, 12);
        assert!(receipt.zero_budget_overflow);
    }

    #[test]
    fn verifier_rejects_use_before_ready_and_budget_overflow() {
        let mib = 1024 * 1024_u64;
        let blocks = synthetic_blocks(2, 1024 * mib);
        let budget = VmmBudget::new(3 * 1024 * mib, 512 * mib, 512 * mib).unwrap();

        // Bad schedule: launches block 0 without WaitPrefetchReady.
        let bad = BlockStreamSchedule {
            mode: ResidencyMode::DoubleBufferedStreaming,
            block_count: 2,
            max_concurrent_blocks: 1,
            peak_resident_block_bytes: 1024 * mib,
            peak_total_vram_bytes: 2048 * mib,
            ops: vec![
                ScheduleOp::PrefetchBlock {
                    block: 0,
                    bytes: 1024 * mib,
                    signal_event: StreamEventId::CopyDone { block: 0 },
                },
                ScheduleOp::LaunchBlockGraph {
                    block: 0,
                    op_count: 1,
                },
            ],
        };
        assert!(verify_schedule(&bad, &blocks, &budget).is_err());

        // Bad schedule: prefetches both 1 GiB blocks + 1 GiB fixed + 1 GiB extra? Here window is 2 GiB,
        // tighten budget to 1.5 GiB window so double prefetch overflows.
        let tight = VmmBudget::new(2560 * mib, 512 * mib, 512 * mib).unwrap();
        let overflow = BlockStreamSchedule {
            mode: ResidencyMode::DoubleBufferedStreaming,
            block_count: 2,
            max_concurrent_blocks: 2,
            peak_resident_block_bytes: 2048 * mib,
            peak_total_vram_bytes: 3072 * mib,
            ops: vec![
                ScheduleOp::PrefetchBlock {
                    block: 0,
                    bytes: 1024 * mib,
                    signal_event: StreamEventId::CopyDone { block: 0 },
                },
                ScheduleOp::PrefetchBlock {
                    block: 1,
                    bytes: 1024 * mib,
                    signal_event: StreamEventId::CopyDone { block: 1 },
                },
            ],
        };
        assert!(verify_schedule(&overflow, &blocks, &tight).is_err());
    }
}
