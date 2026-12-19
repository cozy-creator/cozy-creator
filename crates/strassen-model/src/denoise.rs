//! Unified `DenoiseLoop` + fixed-VA `SlotPool` giving 100% of migrated models `StepYieldGate`
//! preemption, progress reporting, live `LatentRgbPreviewer` previews, and RAII `GraphCache`
//! capture/replay by construction (`cr-402`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use strassen::diffusion::TimestepSchedule;
use strassen::graph_cache::{GraphCache, GraphKey, GraphLookupOutcome, GraphOwner};
use strassen::plan::{ExecutedOp, StepVerifier};
use strassen::{DType, StepCtx, Tensor};

use crate::ctx::RunCtx;
use crate::error::{ModelError, Result};
use crate::preview::{LatentRgbPreviewer, PreviewFrame};

/// Named persistent fixed-VA tensor slots owned by a warm [`DenoiseLoop`] or model runner.
///
/// Warm second calls with matching `(shape, dtype)` reuse the exact same persistent [`Tensor`]
/// handle (preserving its fixed device VA so [`GraphCache`] hits on Step 0!).
#[derive(Debug, Default)]
pub struct SlotPool {
    slots: BTreeMap<String, Tensor>,
    epoch: u64,
}

impl SlotPool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Monotonic epoch bumped whenever any slot is allocated, replaced, or cleared.
    #[inline]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Number of named persistent slots currently allocated.
    #[inline]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Look up an existing persistent slot by `name`.
    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.slots.get(name)
    }

    /// Reuse the existing fixed-VA persistent slot `name` if `(shape, dtype)` matches, or
    /// allocate a fresh persistent tensor and bump [`Self::epoch`].
    ///
    /// Returns `(tensor, reused_same_va)`.
    pub fn allocate_or_reuse(
        &mut self,
        ctx: &StepCtx,
        name: &str,
        shape: &[usize],
        dtype: DType,
    ) -> Result<(Tensor, bool)> {
        if let Some(existing) = self.slots.get(name)
            && existing.shape() == shape
            && existing.dtype() == dtype
        {
            return Ok((existing.clone(), true));
        }
        let fresh = ctx.alloc_persistent(shape, dtype)?;
        self.slots.insert(name.to_owned(), fresh.clone());
        self.epoch = self.epoch.wrapping_add(1);
        Ok((fresh, false))
    }

    /// Drop all persistent slots and bump [`Self::epoch`].
    pub fn clear(&mut self) {
        if !self.slots.is_empty() {
            self.slots.clear();
            self.epoch = self.epoch.wrapping_add(1);
        }
    }
}

/// Metadata passed into the caller's per-step callback during [`DenoiseLoop::run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenoiseStep {
    pub step_index: usize,
    pub total_steps: usize,
    pub sigma_now: f64,
    pub sigma_next: f64,
    pub slot_pool_epoch: u64,
}

/// Output returned by one step iteration of [`DenoiseLoop`].
#[derive(Debug, Default)]
pub struct DenoiseStepOutput {
    /// Optional `[1, C, H, W]` or `[C, H, W]` clean-latent estimate to render via
    /// [`LatentRgbPreviewer`].
    pub preview_latent: Option<Tensor>,
    /// Optional executed op records for Stage-3 [`StepVerifier`] checks (`cr-415`).
    pub executed_ops: Vec<ExecutedOp>,
    /// Optional observed live peak bytes for Stage-3 [`StepVerifier`] checks (`cr-415`).
    pub observed_peak_bytes: Option<u64>,
}

/// Configuration for [`DenoiseLoop`].
#[derive(Debug, Clone)]
pub struct DenoiseConfig {
    /// Emit a live RGB preview every `N` steps when a [`LatentRgbPreviewer`] is attached (`None`
    /// disables previews; `Some(1)` emits every step).
    pub preview_every: Option<usize>,
    /// Multi-GPU gang world size for `StepYieldGate::bind_gang` (`1` for single-GPU).
    pub world_size: usize,
}

impl Default for DenoiseConfig {
    fn default() -> Self {
        Self {
            preview_every: Some(1),
            world_size: 1,
        }
    }
}

/// Execution telemetry returned by [`DenoiseLoop::run`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DenoiseStats {
    pub steps_completed: usize,
    pub yields_completed: usize,
    pub previews_emitted: usize,
    pub graph_captures: usize,
    pub graph_replays: usize,
    pub steps_verified: usize,
}

/// Unified denoising loop driver providing `SlotPool`, `StepYieldGate` preemption, cooperative
/// cancellation, 1-based progress reporting, live `LatentRgbPreviewer` previews, optional RAII
/// `GraphCache` capture/replay, and optional `StepVerifier` checks by construction.
pub struct DenoiseLoop {
    config: DenoiseConfig,
    slots: SlotPool,
    previewer: Option<LatentRgbPreviewer>,
    graph_owner: Option<GraphOwner<()>>,
}

impl Default for DenoiseLoop {
    fn default() -> Self {
        Self::new(DenoiseConfig::default())
    }
}

impl DenoiseLoop {
    pub fn new(config: DenoiseConfig) -> Self {
        Self {
            config,
            slots: SlotPool::new(),
            previewer: None,
            graph_owner: None,
        }
    }

    /// Attach a pre-existing fixed-VA [`SlotPool`] (e.g. persisted on a warm [`crate::ModelSession`]
    /// so warm invocations reuse identical device VAs on Step 0).
    pub fn with_slots(mut self, slots: SlotPool) -> Self {
        self.slots = slots;
        self
    }

    /// Consume this loop driver and reclaim its fixed-VA [`SlotPool`] for warm reuse.
    pub fn into_slots(self) -> SlotPool {
        self.slots
    }

    /// Attach a [`LatentRgbPreviewer`] for automatic live RGB step previews.
    pub fn with_previewer(mut self, previewer: LatentRgbPreviewer) -> Self {
        self.previewer = Some(previewer);
        self
    }

    /// Attach an RAII [`GraphCache`] owner for automatic step graph capture/replay.
    pub fn with_graph_cache(mut self, cache: &GraphCache<()>) -> Self {
        self.graph_owner = Some(cache.create_owner());
        self
    }

    /// Inspect the owned fixed-VA [`SlotPool`].
    #[inline]
    pub fn slots(&self) -> &SlotPool {
        &self.slots
    }

    /// Mutably borrow the owned fixed-VA [`SlotPool`].
    #[inline]
    pub fn slots_mut(&mut self) -> &mut SlotPool {
        &mut self.slots
    }

    /// Run a complete denoising loop over `schedule`, driving:
    /// - `StepYieldGate` loop/gang guards and inter-step preemption suspension/resumption;
    /// - Cooperative cancellation before every step and across yields;
    /// - 1-based progress reporting with active sigma;
    /// - Automatic [`LatentRgbPreviewer`] live preview rendering;
    /// - Optional RAII [`GraphCache`] key lookup/capture/replay via `graph_key_fn`;
    /// - Optional Stage-3 [`StepVerifier`] op-sequence & peak-bytes checking (`cr-415`).
    pub fn run<F, G, S, R>(
        &mut self,
        ctx: &mut RunCtx<'_>,
        schedule: &TimestepSchedule,
        mut verifier: Option<&mut StepVerifier>,
        mut graph_key_fn: Option<G>,
        mut on_suspend: S,
        mut on_resume: R,
        mut step_fn: F,
    ) -> Result<DenoiseStats>
    where
        F: FnMut(&mut RunCtx<'_>, &mut SlotPool, &DenoiseStep) -> Result<DenoiseStepOutput>,
        G: FnMut(&DenoiseStep) -> GraphKey,
        S: FnMut(&mut RunCtx<'_>) -> strassen::Result<u64>,
        R: FnMut(&mut RunCtx<'_>) -> strassen::Result<()>,
    {
        let total_steps = schedule.steps();
        if total_steps == 0 {
            return Ok(DenoiseStats::default());
        }

        let yield_gate = ctx.yield_gate().cloned();
        let _loop_guard = yield_gate.as_ref().map(|g| g.enter_loop());
        let _gang_guard = yield_gate.as_ref().and_then(|g| {
            if self.config.world_size > 1 {
                Some(g.bind_gang(self.config.world_size))
            } else {
                None
            }
        });

        let mut stats = DenoiseStats::default();
        let cancel = Arc::clone(ctx.cancellation());

        for step_index in 0..total_steps {
            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            let (sigma_now, sigma_next) = schedule.step_pair(step_index).ok_or_else(|| {
                ModelError::Execution(format!("schedule missing step pair {step_index}"))
            })?;

            let step_info = DenoiseStep {
                step_index,
                total_steps,
                sigma_now,
                sigma_next,
                slot_pool_epoch: self.slots.epoch(),
            };

            let step_out = if let (Some(owner), Some(key_fn)) =
                (self.graph_owner.as_ref(), graph_key_fn.as_mut())
            {
                let key = key_fn(&step_info);
                let mut state = (&mut *ctx, &mut self.slots, &mut step_fn);
                let (outcome, out) = owner.get_or_capture_with(
                    key,
                    &mut state,
                    |_slot, (c, slots, f)| {
                        let out = f(c, slots, &step_info)
                            .map_err(|e| strassen::Error::Runtime(e.to_string()))?;
                        Ok(((), out))
                    },
                    |_slot, _, (c, slots, f)| {
                        f(c, slots, &step_info)
                            .map_err(|e| strassen::Error::Runtime(e.to_string()))
                    },
                )?;
                match outcome {
                    GraphLookupOutcome::Captured { .. } => stats.graph_captures += 1,
                    GraphLookupOutcome::Hit { .. } => stats.graph_replays += 1,
                }
                out
            } else {
                step_fn(ctx, &mut self.slots, &step_info)?
            };

            if let Some(v) = verifier.as_deref_mut() {
                v.begin_step(step_index);
                for op in &step_out.executed_ops {
                    v.record_op(op.clone());
                }
                if let Some(bytes) = step_out.observed_peak_bytes {
                    v.observe_live_bytes(bytes);
                }
                v.verify_step()?;
                stats.steps_verified += 1;
            }

            let step_1based = step_index + 1;
            ctx.progress_with_sigma(step_1based, total_steps, sigma_now);

            if let (Some(previewer), Some(every), Some(latent)) = (
                self.previewer.as_ref(),
                self.config.preview_every.filter(|&n| n > 0),
                step_out.preview_latent.as_ref(),
            ) && (step_1based.is_multiple_of(every) || step_1based == total_steps)
            {
                let (width, height, rgb8) = previewer.render_tensor(ctx.step_ctx(), latent)?;
                ctx.preview(PreviewFrame {
                    step: step_1based,
                    total_steps,
                    width,
                    height,
                    rgb8,
                });
                stats.previews_emitted += 1;
            }

            stats.steps_completed += 1;

            // Cooperative Tier-2 step-boundary yield between steps (`xs-262`).
            if step_1based < total_steps
                && let Some(gate) = yield_gate.as_ref()
            {
                let yielded = gate.maybe_yield_at_step_boundary_with(
                    step_index,
                    Some(cancel.as_ref()),
                    ctx,
                    |c| on_suspend(c),
                    |c| on_resume(c),
                )?;
                if yielded {
                    stats.yields_completed += 1;
                }
            }
        }

        Ok(stats)
    }
}
