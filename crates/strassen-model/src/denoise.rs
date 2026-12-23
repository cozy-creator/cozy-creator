//! Unified `DenoiseLoop` + fixed-VA `SlotPool` giving 100% of migrated models `StepYieldGate`
//! preemption, monotonic progress reporting, and live `LatentRgbPreviewer` previews by
//! construction (`cr-402`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use strassen::diffusion::TimestepSchedule;
use strassen::tensor::Tensor;
use strassen::{DType, StepCtx};

use crate::ctx::RunCtx;
use crate::error::{ModelError, Result};
use crate::preview::{LatentRgbPreviewer, PreviewFrame};

/// Forward image steps into one progress interval without taking ownership of
/// the session. The same cancellation token and yield gate reach the model.
pub struct BatchProgress<'a> {
    pub sink: &'a mut dyn crate::RunProgressSink,
    pub cancel: Arc<std::sync::atomic::AtomicBool>,
    pub yield_gate: Option<Arc<strassen::StepYieldGate>>,
    pub step_offset: usize,
    pub total_steps: usize,
}

impl strassen::model::RunCallbacks for BatchProgress<'_> {
    fn cancel_token(&self) -> Arc<std::sync::atomic::AtomicBool> {
        Arc::clone(&self.cancel)
    }

    fn yield_gate(&self) -> Option<Arc<strassen::StepYieldGate>> {
        self.yield_gate.clone()
    }

    fn on_progress(&mut self, step: usize, _total_steps: usize, sigma: f64) {
        self.sink
            .on_progress(self.step_offset + step.max(1), self.total_steps, Some(sigma));
    }
}

/// Followers share cancellation and yields without double-reporting rank zero's progress.
pub fn follower_callbacks(
    cancel: Arc<std::sync::atomic::AtomicBool>,
    gate: Option<Arc<strassen::StepYieldGate>>,
) -> strassen::model::NoopCallbacks {
    let cb = strassen::model::NoopCallbacks::with_cancel(cancel);
    if let Some(gate) = gate { cb.with_yield_gate(gate) } else { cb }
}

/// Named persistent fixed-VA tensor slots owned by a warm [`DenoiseLoop`] or model runner.
///
/// Warm second calls with matching `(shape, dtype)` reuse the exact same persistent [`Tensor`]
/// handle (preserving its fixed device VA for warm `StepGraph` replay on Step 0).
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

/// Progress, yields and previews observed by DenoiseLoop::run.
/// Step callbacks may run eagerly or launch several graphs. Their completion
/// is never counted as evidence of a backend graph replay.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DenoiseStats {
    pub steps_completed: usize,
    pub yields_completed: usize,
    pub previews_emitted: usize,
}

/// Unified denoising loop driver providing `SlotPool`, `StepYieldGate` preemption, cooperative
/// cancellation, 1-based (and multi-image batch-offset) progress reporting, and live
/// `LatentRgbPreviewer` previews by construction.
pub struct DenoiseLoop {
    config: DenoiseConfig,
    slots: SlotPool,
    previewer: Option<LatentRgbPreviewer>,
    step_offset: usize,
    total_steps_all: Option<usize>,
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
            step_offset: 0,
            total_steps_all: None,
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

    /// Offset added to 1-based step indices reported via `ctx.progress_with_sigma` and
    /// `PreviewFrame::step` (defaults to `0`; used by multi-image batches for monotonic progress).
    pub fn with_step_offset(mut self, step_offset: usize) -> Self {
        self.step_offset = step_offset;
        self
    }

    /// Optional global total step count reported via `ctx.progress_with_sigma` and
    /// `PreviewFrame::total_steps` (defaults to `None`, which uses `schedule.steps()`).
    pub fn with_total_steps_all(mut self, total_steps_all: Option<usize>) -> Self {
        self.total_steps_all = total_steps_all;
        self
    }

    /// Update the active global progress window (`step_offset`, `total_steps_all`) between
    /// consecutive invocations in a multi-image batch while preserving warm [`SlotPool`] state.
    pub fn set_progress_window(&mut self, step_offset: usize, total_steps_all: Option<usize>) {
        self.step_offset = step_offset;
        self.total_steps_all = total_steps_all;
    }

    /// Inspect the current global step offset (`0` for single-image runs).
    #[inline]
    pub const fn step_offset(&self) -> usize {
        self.step_offset
    }

    /// Inspect the optional global total step count (`None` uses the active schedule's steps).
    #[inline]
    pub const fn total_steps_all(&self) -> Option<usize> {
        self.total_steps_all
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
    /// - 1-based (or globally offset multi-image) progress reporting with active sigma;
    /// - Automatic [`LatentRgbPreviewer`] live preview rendering;
    /// - Direct eager invocation of `step_fn` preserving the original [`ModelError`] variant
    ///   (including `ModelError::Strassen(strassen::Error::OutOfMemory(_))`).
    pub fn run<F, S, R>(
        &mut self,
        ctx: &mut RunCtx<'_>,
        schedule: &TimestepSchedule,
        mut on_suspend: S,
        mut on_resume: R,
        mut step_fn: F,
    ) -> Result<DenoiseStats>
    where
        F: FnMut(&mut RunCtx<'_>, &mut SlotPool, &DenoiseStep) -> Result<DenoiseStepOutput>,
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

            let step_out = step_fn(ctx, &mut self.slots, &step_info)?;

            let step_1based = step_index + 1;
            let global_step = self.step_offset.saturating_add(step_1based);
            let global_total = self.total_steps_all.unwrap_or(total_steps).max(global_step);
            ctx.progress_with_sigma(global_step, global_total, sigma_now);

            if let (Some(previewer), Some(every), Some(latent)) = (
                self.previewer.as_ref(),
                self.config.preview_every.filter(|&n| n > 0),
                step_out.preview_latent.as_ref(),
            ) && (step_1based.is_multiple_of(every) || step_1based == total_steps)
            {
                let (width, height, rgb8) = previewer.render_tensor(ctx.step_ctx(), latent)?;
                ctx.preview(PreviewFrame {
                    step: global_step,
                    total_steps: global_total,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctx::LocalRunHarness;

    #[test]
    fn denoise_loop_preserves_out_of_memory_error_intact() {
        let mut harness = LocalRunHarness::new();
        let schedule = TimestepSchedule::linear(3);
        let mut denoiser = DenoiseLoop::new(DenoiseConfig::default());

        let err = {
            let mut ctx = harness.ctx().unwrap();
            denoiser
                .run(
                    &mut ctx,
                    &schedule,
                    |_c| Ok(0),
                    |_c| Ok(()),
                    |_c, _slots, _step| {
                        Err(ModelError::Strassen(strassen::Error::OutOfMemory(
                            "simulated GPU OOM inside denoise step".into(),
                        )))
                    },
                )
                .unwrap_err()
        };

        assert!(
            matches!(
                err,
                ModelError::Strassen(strassen::Error::OutOfMemory(ref msg))
                    if msg.contains("simulated GPU OOM")
            ),
            "DenoiseLoop must preserve strassen::Error::OutOfMemory intact (never erasing to Runtime), got {err:?}"
        );
    }

    #[test]
    fn denoise_loop_emits_monotonic_global_progress_with_step_offset_and_total_steps_all() {
        let mut harness = LocalRunHarness::new();
        let schedule = TimestepSchedule::linear(3);
        let mut denoiser = DenoiseLoop::new(DenoiseConfig {
            preview_every: Some(1),
            world_size: 1,
        })
        .with_previewer(LatentRgbPreviewer::identity_rgb())
        .with_step_offset(0)
        .with_total_steps_all(Some(6));

        let init = vec![0.25_f32; 3 * 2 * 2];
        {
            let mut ctx = harness.ctx().unwrap();
            for img_idx in 0..2usize {
                denoiser.set_progress_window(img_idx * 3, Some(6));
                assert_eq!(denoiser.step_offset(), img_idx * 3);
                assert_eq!(denoiser.total_steps_all(), Some(6));
                let stats = denoiser
                    .run(
                        &mut ctx,
                        &schedule,
                        |_c| Ok(0),
                        |_c| Ok(()),
                        |c, _slots, _step| {
                            let preview = c.step_ctx().from_host_f32(&init, [1, 3, 2, 2])?;
                            Ok(DenoiseStepOutput {
                                preview_latent: Some(preview),
                            })
                        },
                    )
                    .unwrap();
                assert_eq!(stats.steps_completed, 3);
                assert_eq!(stats.previews_emitted, 3);
            }
        }

        let got_steps: Vec<(usize, usize)> = harness
            .sink
            .progress_events
            .iter()
            .map(|&(step, total, _)| (step, total))
            .collect();
        assert_eq!(
            got_steps,
            vec![(1, 6), (2, 6), (3, 6), (4, 6), (5, 6), (6, 6)]
        );
        let got_previews: Vec<(usize, usize)> = harness
            .sink
            .previews
            .iter()
            .map(|p| (p.step, p.total_steps))
            .collect();
        assert_eq!(
            got_previews,
            vec![(1, 6), (2, 6), (3, 6), (4, 6), (5, 6), (6, 6)]
        );
    }
}
