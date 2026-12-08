//! Transparent per-block CUDA Graph capture/replay state machine (`strassen::v1::graph`).
//!
//! Tracks the exact lifecycle `Warmup -> Captured -> Replayed` per `(block_id, phase_id)`,
//! invalidates captured entries automatically when `geometry_hash` changes, and enforces
//! capture-mode guards (forbidding host transfers and scratch slab growth during capture).

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};

use crate::v1::ctx::{ScratchArena, StepCtx};
use crate::{Error, Result};

/// Unique capture key for one per-block (or sub-phase) CUDA graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GraphKey {
    pub block_id: usize,
    pub phase_id: u16,
    pub geometry_hash: u64,
}

impl GraphKey {
    #[inline]
    pub const fn new(block_id: usize, phase_id: u16, geometry_hash: u64) -> Self {
        Self {
            block_id,
            phase_id,
            geometry_hash,
        }
    }
}

/// Deterministic 64-bit FNV-1a hash over integer geometry dimensions (`batch, seq, h, w, ...`).
pub fn geometry_hash(dims: &[usize]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = OFFSET_BASIS;
    for &d in dims {
        for b in (d as u64).to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(PRIME);
        }
    }
    h
}

/// Lifecycle state of a tracked `(block_id, phase_id)` slot inside [`StepGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum GraphState {
    /// Step-0 warmup completed for the active geometry; next call will capture.
    WarmedUp,
    /// Graph captured at fixed scratch cursor; subsequent calls replay directly.
    Captured,
}

/// Outcome returned by [`StepGraph::run`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum GraphRunOutcome {
    /// Graphs disabled: executed eagerly without capture.
    Eager,
    /// First invocation for this `(block_id, phase_id, geometry_hash)`: warmed up eagerly.
    Warmup,
    /// Second invocation: captured under strict capture-mode guards.
    Captured,
    /// Subsequent invocation: replayed captured graph directly without re-recording.
    Replayed,
}

/// Aggregate counters for [`StepGraph`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GraphStats {
    pub warmups: u64,
    pub captures: u64,
    pub replays: u64,
    pub eager_runs: u64,
    pub invalidations: u64,
}

#[derive(Debug, Clone)]
struct GraphEntry {
    geometry_hash: u64,
    state: GraphState,
    cursor_start: usize,
    cursor_end: usize,
    replays: u64,
    #[cfg(feature = "cuda")]
    cuda_slot: Option<usize>,
}

/// RAII guard ensuring `capturing` and scratch-arena `frozen` flags are always cleared
/// when leaving a capture region (even on error).
struct CaptureGuard {
    scratch: ScratchArena,
    capturing: Arc<AtomicBool>,
}

impl CaptureGuard {
    fn enter(ctx: &StepCtx) -> Result<Self> {
        let scratch = ctx.scratch().clone();
        let capturing = ctx.capturing_flag();
        if capturing
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(Error::Schedule(
                "nested StepGraph capture is forbidden; already capturing on this StepCtx".into(),
            ));
        }
        scratch.freeze();
        Ok(Self { scratch, capturing })
    }
}

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        self.capturing.store(false, Ordering::Release);
        self.scratch.unfreeze();
    }
}

/// Safe, zero-unsafe per-block capture/replay coordinator.
#[derive(Debug, Clone)]
pub struct StepGraph {
    enabled: bool,
    entries: HashMap<(usize, u16), GraphEntry>,
    stats: GraphStats,
}

impl Default for StepGraph {
    fn default() -> Self {
        Self::new(true)
    }
}

impl StepGraph {
    /// Construct a new `StepGraph` (`enabled = false` bypasses capture/replay cleanly).
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            entries: HashMap::new(),
            stats: GraphStats::default(),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Number of currently tracked `(block_id, phase_id)` graph slots.
    #[inline]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Current lifecycle state for `(block_id, phase_id)`, if any.
    pub fn state_of(&self, block_id: usize, phase_id: u16) -> Option<GraphState> {
        self.entries.get(&(block_id, phase_id)).map(|e| e.state)
    }

    /// Active geometry hash for `(block_id, phase_id)`, if any.
    pub fn geometry_of(&self, block_id: usize, phase_id: u16) -> Option<u64> {
        self.entries
            .get(&(block_id, phase_id))
            .map(|e| e.geometry_hash)
    }

    /// Aggregate warmup / capture / replay / invalidation statistics.
    #[inline]
    pub fn stats(&self) -> GraphStats {
        self.stats
    }

    /// Invalidate every captured/warmed graph entry (e.g., after LoRA hot-swap or re-bake).
    pub fn invalidate_all(&mut self) {
        if !self.entries.is_empty() {
            self.stats.invalidations += self.entries.len() as u64;
            self.entries.clear();
        }
    }

    /// Invalidate all entries not matching `geometry_hash`.
    pub fn invalidate_except_geometry(&mut self, geometry_hash: u64) {
        let before = self.entries.len();
        self.entries.retain(|_, e| e.geometry_hash == geometry_hash);
        let removed = before - self.entries.len();
        self.stats.invalidations += removed as u64;
    }

    /// Execute one block/phase under the `Warmup -> Captured -> Replayed` state machine.
    ///
    /// - When disabled, runs `record(ctx)` eagerly.
    /// - On first call for `(block_id, phase_id, geometry_hash)`, warms up eagerly (allowing
    ///   one-time scratch slab sizing).
    /// - On second call for the same geometry, enables capture mode (`ctx.is_capturing() == true`,
    ///   frozen scratch slab), rejecting any host transfers or dynamic slab growth.
    /// - On third and subsequent calls for the same geometry, validates deterministic scratch
    ///   cursor alignment and replays directly without re-recording `record`.
    /// - If `geometry_hash` changes, automatically invalidates the stale entry and re-warms.
    pub fn run(
        &mut self,
        ctx: &mut StepCtx,
        key: GraphKey,
        record: impl FnOnce(&mut StepCtx) -> Result<()>,
    ) -> Result<GraphRunOutcome> {
        ctx.check_cancelled()?;
        if !self.enabled {
            record(ctx)?;
            self.stats.eager_runs += 1;
            return Ok(GraphRunOutcome::Eager);
        }

        let slot = (key.block_id, key.phase_id);
        let geometry_changed = self
            .entries
            .get(&slot)
            .is_some_and(|e| e.geometry_hash != key.geometry_hash);
        if geometry_changed {
            self.entries.remove(&slot);
            self.stats.invalidations += 1;
        }

        match self.entries.get_mut(&slot) {
            None => {
                // Step 0: Warmup eagerly (unfrozen scratch may grow once to high-water mark).
                let cursor_start = ctx.scratch().cursor();
                record(ctx)?;
                let cursor_end = ctx.scratch().cursor();
                self.entries.insert(
                    slot,
                    GraphEntry {
                        geometry_hash: key.geometry_hash,
                        state: GraphState::WarmedUp,
                        cursor_start,
                        cursor_end,
                        replays: 0,
                        #[cfg(feature = "cuda")]
                        cuda_slot: None,
                    },
                );
                self.stats.warmups += 1;
                Ok(GraphRunOutcome::Warmup)
            }
            Some(entry) if entry.state == GraphState::WarmedUp => {
                // Step 1: Capture under strict capture-mode guards (+ live `CUgraphExec` +
                // `varena::enter_capture` when backed by a live CUDA `Engine`).
                let cursor_start = ctx.scratch().cursor();
                #[cfg(feature = "cuda")]
                let captured_cuda_slot = if ctx.engine().is_cuda() {
                    let engine = Arc::clone(ctx.engine());
                    let cuda = engine.cuda_inner()?;
                    let slot_idx = cuda.graph_slot_for(slot)?;
                    let capture_result = {
                        let _guard = CaptureGuard::enter(ctx)?;
                        cuda.capture_and_launch_graph(slot_idx, || {
                            record(ctx)?;
                            let cursor_end = ctx.scratch().cursor();
                            if cursor_end != cursor_start {
                                return Err(Error::Schedule(format!(
                                    "StepGraph capture for block {} phase {} left scratch cursor at {cursor_end} B != start {cursor_start} B (wrap block intermediates in ctx.scope)",
                                    key.block_id, key.phase_id
                                )));
                            }
                            Ok(())
                        })
                    };
                    capture_result?;
                    Some(slot_idx)
                } else {
                    let capture_result = {
                        let _guard = CaptureGuard::enter(ctx)?;
                        record(ctx)
                    };
                    capture_result?;
                    None
                };
                #[cfg(not(feature = "cuda"))]
                {
                    let capture_result = {
                        let _guard = CaptureGuard::enter(ctx)?;
                        record(ctx)
                    };
                    capture_result?;
                }
                let cursor_end = ctx.scratch().cursor();
                if cursor_end != cursor_start {
                    return Err(Error::Schedule(format!(
                        "StepGraph capture for block {} phase {} left scratch cursor at {cursor_end} B != start {cursor_start} B (wrap block intermediates in ctx.scope)",
                        key.block_id, key.phase_id
                    )));
                }
                entry.state = GraphState::Captured;
                entry.cursor_start = cursor_start;
                entry.cursor_end = cursor_end;
                #[cfg(feature = "cuda")]
                {
                    entry.cuda_slot = captured_cuda_slot;
                }
                self.stats.captures += 1;
                ctx.record_graph_capture();
                Ok(GraphRunOutcome::Captured)
            }
            Some(entry) => {
                // Step 2+: Replay directly; verify deterministic scratch cursor alignment!
                let cursor_now = ctx.scratch().cursor();
                if cursor_now != entry.cursor_start {
                    return Err(Error::Schedule(format!(
                        "StepGraph replay for block {} phase {} observed scratch cursor {cursor_now} B != captured {} B (non-deterministic bump offset)",
                        key.block_id, key.phase_id, entry.cursor_start
                    )));
                }
                if entry.cursor_end != entry.cursor_start {
                    return Err(Error::Schedule(format!(
                        "StepGraph replay for block {} phase {} cannot replay an un-scoped graph that left scratch cursor at {} B != start {} B",
                        key.block_id, key.phase_id, entry.cursor_end, entry.cursor_start
                    )));
                }
                #[cfg(feature = "cuda")]
                if let Some(cuda_slot) = entry.cuda_slot {
                    let cuda = ctx.engine().cuda_inner()?;
                    cuda.launch_graph(cuda_slot)?;
                }
                entry.replays += 1;
                self.stats.replays += 1;
                ctx.record_graph_replay();
                Ok(GraphRunOutcome::Replayed)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v1::tensor::DType;

    #[test]
    fn step_graph_warmup_capture_replay_and_geometry_invalidation() {
        let mut ctx = StepCtx::new(64 * 1024);
        let mut graph = StepGraph::new(true);
        let geom_a = geometry_hash(&[1, 4096, 3072]);
        let geom_b = geometry_hash(&[1, 1024, 3072]);
        assert_ne!(geom_a, geom_b);

        let mut record_invocations = 0usize;
        let key_a = GraphKey::new(0, 0, geom_a);

        // Step 0 -> Warmup (record executes, capturing == false)
        ctx.begin_step();
        let o0 = graph
            .run(&mut ctx, key_a, |c| {
                assert!(!c.is_capturing());
                record_invocations += 1;
                c.scope(|s| {
                    let _t = s.alloc([64, 64], DType::Bf16)?;
                    Ok(())
                })
            })
            .unwrap();
        assert_eq!(o0, GraphRunOutcome::Warmup);
        assert_eq!(graph.state_of(0, 0), Some(GraphState::WarmedUp));
        assert_eq!(record_invocations, 1);

        // Step 1 -> Capture (record executes, capturing == true, scratch frozen)
        ctx.begin_step();
        let o1 = graph
            .run(&mut ctx, key_a, |c| {
                assert!(c.is_capturing());
                assert!(c.scratch().is_frozen());
                record_invocations += 1;
                c.scope(|s| {
                    let _t = s.alloc([64, 64], DType::Bf16)?;
                    Ok(())
                })
            })
            .unwrap();
        assert_eq!(o1, GraphRunOutcome::Captured);
        assert!(!ctx.is_capturing());
        assert!(!ctx.scratch().is_frozen());
        assert_eq!(graph.state_of(0, 0), Some(GraphState::Captured));
        assert_eq!(record_invocations, 2);

        // Step 2 -> Replay (record closure is NOT re-run!)
        ctx.begin_step();
        let o2 = graph
            .run(&mut ctx, key_a, |_| {
                record_invocations += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(o2, GraphRunOutcome::Replayed);
        assert_eq!(record_invocations, 2);

        // Geometry change -> automatic invalidation and fresh Warmup!
        let key_b = GraphKey::new(0, 0, geom_b);
        ctx.begin_step();
        let o3 = graph
            .run(&mut ctx, key_b, |c| {
                assert!(!c.is_capturing());
                record_invocations += 1;
                c.scope(|s| {
                    let _t = s.alloc([32, 64], DType::Bf16)?;
                    Ok(())
                })
            })
            .unwrap();
        assert_eq!(o3, GraphRunOutcome::Warmup);
        assert_eq!(graph.geometry_of(0, 0), Some(geom_b));
        assert_eq!(graph.stats().invalidations, 1);
        assert_eq!(record_invocations, 3);
    }

    #[test]
    fn step_graph_rejects_host_transfers_and_scratch_growth_during_capture() {
        let mut ctx = StepCtx::new(4096);
        let mut graph = StepGraph::new(true);
        let key = GraphKey::new(1, 0, geometry_hash(&[1, 64]));

        // Step 0 warmup succeeds
        ctx.begin_step();
        graph.run(&mut ctx, key, |_| Ok(())).unwrap();

        // Step 1 capture rejects host transfer loudly AND cleans up capture flag on error!
        ctx.begin_step();
        let err = graph.run(&mut ctx, key, |c| {
            let _bad = c.from_host_f32(&[1.0, 2.0, 3.0, 4.0], [4])?;
            Ok(())
        });
        assert!(err.is_err());
        assert!(!ctx.is_capturing(), "capture flag must be cleared on error");
        assert!(
            !ctx.scratch().is_frozen(),
            "scratch freeze must be cleared on error"
        );
        assert_eq!(
            graph.state_of(1, 0),
            Some(GraphState::WarmedUp),
            "failed capture must not mark graph Captured"
        );

        // Capture also rejects scratch slab overflow when frozen!
        ctx.begin_step();
        let err_grow = graph.run(&mut ctx, key, |c| {
            c.scope(|s| {
                let _too_big = s.alloc([1024, 1024], DType::F32)?;
                Ok(())
            })
        });
        assert!(err_grow.is_err());
        assert!(!ctx.is_capturing());
        assert!(!ctx.scratch().is_frozen());

        // Capture also rejects alloc_persistent and to_host_bytes!
        let host_t = ctx.from_host_f32(&[1.0, 2.0], [2]).unwrap();
        ctx.begin_step();
        let err_dl = graph.run(&mut ctx, key, |c| {
            let _b = c.to_host_bytes(&host_t)?;
            Ok(())
        });
        assert!(err_dl.is_err());

        ctx.begin_step();
        let err_p = graph.run(&mut ctx, key, |c| {
            let _p = c.alloc_persistent([4], DType::Bf16)?;
            Ok(())
        });
        assert!(err_p.is_err());

        // Disabled StepGraph runs eagerly without setting capturing flag
        let mut eager = StepGraph::new(false);
        ctx.begin_step();
        let out = eager
            .run(&mut ctx, key, |c| {
                assert!(!c.is_capturing());
                Ok(())
            })
            .unwrap();
        assert_eq!(out, GraphRunOutcome::Eager);
        assert_eq!(eager.stats().eager_runs, 1);

        // Un-scoped capture (cursor_end != cursor_start) fails IMMEDIATELY at capture time
        // and stays WarmedUp instead of transitioning to Captured!
        let unscoped_key = GraphKey::new(2, 0, geometry_hash(&[1, 16]));
        ctx.begin_step();
        assert_eq!(
            graph.run(&mut ctx, unscoped_key, |_| Ok(())).unwrap(),
            GraphRunOutcome::Warmup
        );
        ctx.begin_step();
        let err_unscoped = graph.run(&mut ctx, unscoped_key, |c| {
            let _leaked = c.alloc([16, 16], DType::Bf16)?;
            Ok(())
        });
        assert!(err_unscoped.is_err());
        assert_eq!(graph.state_of(2, 0), Some(GraphState::WarmedUp));

        // Nested capture on the same StepCtx is rejected loudly via compare_exchange!
        let mut inner_graph = StepGraph::new(true);
        let inner_key = GraphKey::new(9, 0, geometry_hash(&[1, 8]));
        ctx.begin_step();
        inner_graph.run(&mut ctx, inner_key, |_| Ok(())).unwrap(); // warm up inner_graph
        ctx.begin_step();
        let err_nested = graph.run(&mut ctx, unscoped_key, |c| {
            inner_graph.run(c, inner_key, |_| Ok(()))?;
            Ok(())
        });
        assert!(err_nested.is_err());
        assert!(!ctx.is_capturing());
        assert!(!ctx.scratch().is_frozen());
    }
}
