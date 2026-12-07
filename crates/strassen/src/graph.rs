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

pub use crate::kernels::BlockKernelOp;

use crate::{Error, Result};

/// Windows WDDM TDR safety budget per single `CUgraphExec` launch (well below 2,000 ms TDR).
pub const WDDM_TDR_GUARD_MS: f64 = 250.0;

/// VRAM cap threshold (`6.25 GiB`) below which large DiT blocks (`> 512 MiB`, e.g., FLUX.2
/// `klein-9b`'s 910 MiB double blocks) automatically switch to strict single-slot demand
/// eviction (`lookahead_depth = 1`) so exact `--vram-gib 6.0` runs stay strictly under cap.
pub const STRICT_SINGLE_SLOT_VRAM_CAP_BYTES: u64 = 6_710_886_400; // 6.25 GiB

/// Largest-block threshold (`512 MiB`) paired with [`STRICT_SINGLE_SLOT_VRAM_CAP_BYTES`].
pub const STRICT_SINGLE_SLOT_BLOCK_BYTES: u64 = 512 * 1024 * 1024;

/// Recommended `varena` lookahead/prefetch depth for live GPU streaming given an optional
/// VRAM cap and the largest DiT block size.
///
/// Returns `1` (strict single-slot demand eviction; background `varena-ahead` lookahead
/// disabled) when `vram_limit_bytes <= 6.25 GiB` and `max_block_bytes > 512 MiB`, otherwise
/// `2` (overlapped double-buffered lookahead).
pub fn recommended_varena_lookahead_depth(
    vram_limit_bytes: Option<u64>,
    max_block_bytes: u64,
) -> usize {
    match vram_limit_bytes {
        Some(limit)
            if limit <= STRICT_SINGLE_SLOT_VRAM_CAP_BYTES
                && max_block_bytes > STRICT_SINGLE_SLOT_BLOCK_BYTES =>
        {
            1
        }
        _ => 2,
    }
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

/// Complete ordered execution schedule for denoising steps across all DiT blocks.
///
/// - `warmup_ops` executes **once** before step `0` (e.g. `FullResident` one-time weight upload).
/// - `ops` executes **once per denoising step** `0..S` without redundant prefetches or VRAM leaks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockStreamSchedule {
    pub mode: ResidencyMode,
    pub block_count: usize,
    pub max_concurrent_blocks: usize,
    pub peak_resident_block_bytes: u64,
    pub peak_total_vram_bytes: u64,
    #[serde(default)]
    pub warmup_ops: Vec<ScheduleOp>,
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
    pub warmup_prefetch_ops: usize,
    pub prefetch_ops: usize,
    pub launch_ops: usize,
    pub evict_ops: usize,
    pub cancel_checks: usize,
}

impl BlockStreamSchedule {
    pub fn summary(&self) -> StreamingPlanSummary {
        let mut warmup_prefetch_ops = 0;
        for op in &self.warmup_ops {
            if matches!(op, ScheduleOp::PrefetchBlock { .. }) {
                warmup_prefetch_ops += 1;
            }
        }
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
            warmup_prefetch_ops,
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
    build_block_stream_schedule_with_lookahead(blocks, budget, 2)
}

/// Variant of [`build_block_stream_schedule`] with an explicit lookahead depth cap
/// (`<= 1` forces [`ResidencyMode::SingleSlotStreaming`] whenever the model does not fit
/// fully resident in `budget.stream_window_bytes`).
pub fn build_block_stream_schedule_with_lookahead(
    blocks: &[BlockGraphSpec],
    budget: &VmmBudget,
    max_lookahead_depth: usize,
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
    } else if max_lookahead_depth > 1 && max_two_adjacent <= budget.stream_window_bytes {
        ResidencyMode::DoubleBufferedStreaming
    } else {
        ResidencyMode::SingleSlotStreaming
    };

    let mut warmup_ops = Vec::new();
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
            // One-time warm-load: prefetch all blocks into stable VAs and synchronize compute_stream
            // once before step 0 so steps 0..S replay `ops` with zero redundant prefetches or evictions.
            warmup_ops.reserve(blocks.len() * 2);
            for b in blocks {
                warmup_ops.push(ScheduleOp::PrefetchBlock {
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
                warmup_ops.push(ScheduleOp::WaitPrefetchReady {
                    block: b.block_index,
                    wait_event: StreamEventId::CopyDone {
                        block: b.block_index,
                    },
                });
            }
            // Per-step replay schedule: blocks remain permanently resident across all denoising steps.
            for b in blocks {
                ops.push(ScheduleOp::CancelCheck {
                    block: b.block_index,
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
            //   3. At step end, drain/evict all remaining resident blocks behind their ComputeDone
            //      events so step `t+1` starts from a clean VMM window without overflowing VRAM.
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

            // Explicitly evict all remaining resident blocks at step end so consecutive denoising
            // steps wrap cleanly back to block[0] without exceeding the VRAM budget.
            for evict_idx in completed_fifo.drain(..) {
                if let Some(evicted_bytes) = resident.remove(&evict_idx) {
                    resident_bytes -= evicted_bytes;
                    ops.push(ScheduleOp::EvictBlock {
                        block: evict_idx,
                        bytes: evicted_bytes,
                        wait_event: StreamEventId::ComputeDone { block: evict_idx },
                    });
                }
            }
            if resident_bytes != 0 || !resident.is_empty() {
                return Err(Error::Schedule(format!(
                    "internal error: {resident_bytes} B remained resident at end of DoubleBufferedStreaming step"
                )));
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
        warmup_ops,
        ops,
    })
}

/// Deterministically verify every safety, synchronization, and memory-cap invariant of a
/// [`BlockStreamSchedule`] for a single denoising step (one-time `warmup_ops` + one `ops` pass).
pub fn verify_schedule(
    schedule: &BlockStreamSchedule,
    blocks: &[BlockGraphSpec],
    budget: &VmmBudget,
) -> Result<ScheduleVerification> {
    verify_multi_step_schedule(schedule, blocks, budget, 1)
}

/// Deterministically verify every safety, synchronization, and memory-cap invariant of a
/// [`BlockStreamSchedule`] across `steps` consecutive denoising steps (`warmup_ops` once,
/// followed by `steps` consecutive executions of `ops`):
/// - Zero use-before-ready (every `LaunchBlockGraph(i)` is preceded by `PrefetchBlock(i)` and
///   `WaitPrefetchReady(i)` while `i` remains resident).
/// - Zero premature eviction (every `EvictBlock(i)` waits on a `ComputeDone(i)` recorded in the
///   same step).
/// - Memory cap never exceeded (`fixed_bytes + sum(resident_blocks) <= capacity_bytes` at every op
///   across all `steps` including step-to-step wraparound).
/// - Every block `0..N` is launched exactly once per step.
/// - Every block's estimated runtime stays under `WDDM_TDR_GUARD_MS`.
pub fn verify_multi_step_schedule(
    schedule: &BlockStreamSchedule,
    blocks: &[BlockGraphSpec],
    budget: &VmmBudget,
    steps: usize,
) -> Result<ScheduleVerification> {
    if steps == 0 {
        return Err(Error::Schedule(
            "must verify at least one denoising step".into(),
        ));
    }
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
    let mut total_blocks_launched = 0usize;
    let mut overlapped_prefetches = 0usize;

    // 1. Execute one-time warmup ops (must only warm-load/synchronize, never launch graphs).
    for op in &schedule.warmup_ops {
        match op {
            &ScheduleOp::PrefetchBlock {
                block,
                bytes,
                signal_event,
            } => {
                let expected = *block_sizes
                    .get(&block)
                    .ok_or_else(|| Error::Schedule(format!("unknown block {block}")))?;
                if bytes != expected {
                    return Err(Error::Schedule(format!(
                        "warmup PrefetchBlock({block}) size {bytes} != {expected}"
                    )));
                }
                if resident.contains_key(&block) {
                    return Err(Error::Schedule(format!(
                        "warmup double prefetch of already-resident block {block}"
                    )));
                }
                resident.insert(block, bytes);
                resident_bytes += bytes;
                let total = budget.fixed_bytes() + resident_bytes;
                if total > budget.capacity_bytes {
                    return Err(Error::Schedule(format!(
                        "VRAM cap exceeded at warmup PrefetchBlock({block}): {total} > {}",
                        budget.capacity_bytes
                    )));
                }
                if total > peak_total {
                    peak_total = total;
                }
                signaled_events.insert(signal_event);
            }
            &ScheduleOp::WaitPrefetchReady { block, wait_event } => {
                if !resident.contains_key(&block) {
                    return Err(Error::Schedule(format!(
                        "warmup WaitPrefetchReady({block}) while block is not resident"
                    )));
                }
                if !signaled_events.contains(&wait_event) {
                    return Err(Error::Schedule(format!(
                        "warmup WaitPrefetchReady({block}) waiting on unsignaled event {wait_event:?}"
                    )));
                }
                waited_ready.insert(block);
            }
            other => {
                return Err(Error::Schedule(format!(
                    "unexpected op {other:?} inside warmup_ops"
                )));
            }
        }
    }

    // 2. Execute `steps` consecutive per-step replay passes, carrying residency across boundaries.
    for step in 0..steps {
        // ComputeDone events are strictly per-step so step `t` cannot evict on step `t-1`'s event.
        signaled_events.retain(|ev| !matches!(ev, StreamEventId::ComputeDone { .. }));
        let mut launched: BTreeSet<usize> = BTreeSet::new();
        let mut pending_next_launch_idx: usize = 0;

        for op in &schedule.ops {
            match *op {
                ScheduleOp::CancelCheck { block } => {
                    if !block_sizes.contains_key(&block) {
                        return Err(Error::Schedule(format!(
                            "step {step}: CancelCheck references unknown block {block}"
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
                            "step {step}: PrefetchBlock({block}) size {bytes} != {expected}"
                        )));
                    }
                    if resident.contains_key(&block) {
                        return Err(Error::Schedule(format!(
                            "step {step}: double prefetch of already-resident block {block}"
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
                            "step {step}: VRAM cap exceeded at PrefetchBlock({block}): {total} > {}",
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
                            "step {step}: WaitPrefetchReady({block}) while block is not resident"
                        )));
                    }
                    if !signaled_events.contains(&wait_event) {
                        return Err(Error::Schedule(format!(
                            "step {step}: WaitPrefetchReady({block}) waiting on unsignaled event {wait_event:?}"
                        )));
                    }
                    waited_ready.insert(block);
                }
                ScheduleOp::LaunchBlockGraph { block, .. } => {
                    if !resident.contains_key(&block) {
                        return Err(Error::Schedule(format!(
                            "step {step}: use-before-ready: LaunchBlockGraph({block}) while not resident"
                        )));
                    }
                    if !waited_ready.contains(&block) {
                        return Err(Error::Schedule(format!(
                            "step {step}: use-before-ready: LaunchBlockGraph({block}) without WaitPrefetchReady"
                        )));
                    }
                    if !launched.insert(block) {
                        return Err(Error::Schedule(format!(
                            "step {step}: block {block} launched more than once in one step"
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
                            "step {step}: RecordComputeDone({block}) before LaunchBlockGraph({block})"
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
                            "step {step}: premature eviction of unlaunched block {block}"
                        )));
                    }
                    if !signaled_events.contains(&wait_event) {
                        return Err(Error::Schedule(format!(
                            "step {step}: EvictBlock({block}) waiting on unsignaled compute event {wait_event:?}"
                        )));
                    }
                    let removed = resident.remove(&block).ok_or_else(|| {
                        Error::Schedule(format!(
                            "step {step}: EvictBlock({block}) on non-resident block"
                        ))
                    })?;
                    if removed != bytes {
                        return Err(Error::Schedule(format!(
                            "step {step}: EvictBlock({block}) size {bytes} != {removed}"
                        )));
                    }
                    resident_bytes -= removed;
                    waited_ready.remove(&block);
                    signaled_events.remove(&StreamEventId::CopyDone { block });
                }
            }
        }

        if launched.len() != blocks.len() {
            return Err(Error::Schedule(format!(
                "step {step}: launched {} blocks, expected {}",
                launched.len(),
                blocks.len()
            )));
        }
        total_blocks_launched += launched.len();
    }

    Ok(ScheduleVerification {
        blocks_launched: total_blocks_launched,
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
    //! Live CUDA Driver `CUgraphExec` capture/launch + `copy_stream`/`compute_stream` holder
    //! (implemented in `cuda_ffi` so all `unsafe` CUDA FFI remains strictly isolated there).

    pub use crate::cuda_ffi::CudaBlockGraphRuntime;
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
        let summary = sched.summary();
        assert_eq!(summary.evict_ops, 0);
        assert_eq!(summary.warmup_prefetch_ops, 12);
        assert_eq!(summary.prefetch_ops, 0);
        let receipt = verify_schedule(&sched, &blocks, &budget).unwrap();
        assert_eq!(receipt.blocks_launched, 12);
        assert!(receipt.zero_budget_overflow);
    }

    #[test]
    fn multi_step_double_buffered_streaming_three_steps_never_overflows() {
        let mib = 1024 * 1024_u64;

        // Case 1: 56 blocks * 550 MiB inside a 6 GiB GPU (~7-block sliding window).
        let blocks_56 = synthetic_blocks(56, 550 * mib);
        let budget_6g = VmmBudget::new(6 * 1024 * mib, 700 * mib, 1200 * mib).unwrap();
        let sched_56 = build_block_stream_schedule(&blocks_56, &budget_6g).unwrap();
        assert_eq!(sched_56.mode, ResidencyMode::DoubleBufferedStreaming);
        assert_eq!(sched_56.summary().evict_ops, 56);
        let receipt_56 = verify_multi_step_schedule(&sched_56, &blocks_56, &budget_6g, 3).unwrap();
        assert_eq!(receipt_56.blocks_launched, 56 * 3);
        assert_eq!(receipt_56.overlapped_prefetches, 55 * 3);
        assert!(receipt_56.zero_use_before_ready);
        assert!(receipt_56.zero_budget_overflow);
        assert!(receipt_56.peak_total_vram_bytes <= budget_6g.capacity_bytes);

        // Case 2: tight 2-slot double-buffered window (16 blocks * 1.5 GiB inside 6 GiB GPU).
        let blocks_16 = synthetic_blocks(16, 1536 * mib);
        let budget_tight = VmmBudget::new(6 * 1024 * mib, 1024 * mib, 1536 * mib).unwrap();
        let sched_16 = build_block_stream_schedule(&blocks_16, &budget_tight).unwrap();
        assert_eq!(sched_16.mode, ResidencyMode::DoubleBufferedStreaming);
        assert_eq!(sched_16.max_concurrent_blocks, 2);
        assert_eq!(sched_16.summary().evict_ops, 16);
        let receipt_16 =
            verify_multi_step_schedule(&sched_16, &blocks_16, &budget_tight, 3).unwrap();
        assert_eq!(receipt_16.blocks_launched, 16 * 3);
        assert_eq!(receipt_16.overlapped_prefetches, 15 * 3);
        assert_eq!(receipt_16.peak_total_vram_bytes, 5632 * mib);
        assert!(receipt_16.zero_use_before_ready);
        assert!(receipt_16.zero_budget_overflow);
    }

    #[test]
    fn multi_step_full_residency_three_steps_zero_redundant_prefetches() {
        let mib = 1024 * 1024_u64;
        let blocks = synthetic_blocks(12, 512 * mib);
        let budget = VmmBudget::new(24 * 1024 * mib, 1024 * mib, 2048 * mib).unwrap();

        let sched = build_block_stream_schedule(&blocks, &budget).unwrap();
        assert_eq!(sched.mode, ResidencyMode::FullResident);
        assert_eq!(sched.summary().warmup_prefetch_ops, 12);
        assert_eq!(sched.summary().prefetch_ops, 0);
        assert_eq!(sched.summary().evict_ops, 0);

        let receipt = verify_multi_step_schedule(&sched, &blocks, &budget, 3).unwrap();
        assert_eq!(receipt.blocks_launched, 36);
        assert!(receipt.zero_use_before_ready);
        assert!(receipt.zero_budget_overflow);
        assert!(receipt.peak_total_vram_bytes <= budget.capacity_bytes);
    }

    #[test]
    fn multi_step_single_slot_streaming_three_steps_preserves_invariants() {
        let mib = 1024 * 1024_u64;
        // 4 blocks * 2 GiB each, 4 GiB GPU with 1.5 GiB fixed -> 2.5 GiB window (1 slot only).
        let blocks = synthetic_blocks(4, 2048 * mib);
        let budget = VmmBudget::new(4 * 1024 * mib, 512 * mib, 1024 * mib).unwrap();

        let sched = build_block_stream_schedule(&blocks, &budget).unwrap();
        assert_eq!(sched.mode, ResidencyMode::SingleSlotStreaming);
        assert_eq!(sched.max_concurrent_blocks, 1);

        let receipt = verify_multi_step_schedule(&sched, &blocks, &budget, 3).unwrap();
        assert_eq!(receipt.blocks_launched, 12);
        assert!(receipt.zero_use_before_ready);
        assert!(receipt.zero_budget_overflow);
        assert!(receipt.peak_total_vram_bytes <= budget.capacity_bytes);
    }

    #[test]
    fn multi_step_verifier_catches_missing_step_end_eviction_wraparound() {
        let mib = 1024 * 1024_u64;
        let blocks = synthetic_blocks(4, 1536 * mib);
        let budget = VmmBudget::new(6 * 1024 * mib, 1024 * mib, 1536 * mib).unwrap();

        let mut leaky = build_block_stream_schedule(&blocks, &budget).unwrap();
        // Drop the trailing step-end evictions to simulate the wraparound bug.
        while matches!(leaky.ops.last(), Some(ScheduleOp::EvictBlock { .. })) {
            leaky.ops.pop();
        }
        // Single step still passes, but consecutive step wraparound MUST fail!
        assert!(verify_schedule(&leaky, &blocks, &budget).is_ok());
        assert!(verify_multi_step_schedule(&leaky, &blocks, &budget, 2).is_err());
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
            warmup_ops: vec![],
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
            warmup_ops: vec![],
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

    #[test]
    fn klein_9b_at_exact_6gib_selects_strict_single_slot_lookahead_depth_1() {
        let mib = 1024 * 1024_u64;
        let gib = 1024 * mib;
        // klein-9b double blocks (~910 MiB) at exact 6.0 GiB cap -> depth 1 (strict demand eviction).
        assert_eq!(recommended_varena_lookahead_depth(Some(6 * gib), 910 * mib), 1);
        // At 6.25 GiB boundary -> still depth 1.
        assert_eq!(
            recommended_varena_lookahead_depth(Some(STRICT_SINGLE_SLOT_VRAM_CAP_BYTES), 910 * mib),
            1
        );
        // At 6.5 GiB or 8.0 GiB -> depth 2 (overlapped double-buffered lookahead).
        assert_eq!(
            recommended_varena_lookahead_depth(Some(6 * gib + 512 * mib), 910 * mib),
            2
        );
        assert_eq!(recommended_varena_lookahead_depth(Some(8 * gib), 910 * mib), 2);
        // Smaller blocks (<= 512 MiB, e.g. klein-4b ~350 MiB) at 6.0 GiB -> depth 2.
        assert_eq!(recommended_varena_lookahead_depth(Some(6 * gib), 512 * mib), 2);
        // Uncapped -> depth 2.
        assert_eq!(recommended_varena_lookahead_depth(None, 910 * mib), 2);

        // Schedule builder respects lookahead depth 1 by enforcing single-slot streaming.
        let blocks = synthetic_blocks(8, 910 * mib);
        let budget = VmmBudget::new(6 * gib, 500 * mib, 600 * mib).unwrap();
        let depth = recommended_varena_lookahead_depth(Some(budget.capacity_bytes), 910 * mib);
        assert_eq!(depth, 1);
        let sched = build_block_stream_schedule_with_lookahead(&blocks, &budget, depth).unwrap();
        assert_eq!(sched.mode, ResidencyMode::SingleSlotStreaming);
        assert_eq!(sched.max_concurrent_blocks, 1);
        let receipt = verify_multi_step_schedule(&sched, &blocks, &budget, 2).unwrap();
        assert!(receipt.zero_budget_overflow);
    }
}
