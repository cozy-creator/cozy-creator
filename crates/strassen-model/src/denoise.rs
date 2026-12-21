//! Unified `DenoiseLoop` + fixed-VA `SlotPool` giving 100% of migrated models `StepYieldGate`
//! preemption, monotonic progress reporting, and live `LatentRgbPreviewer` previews by
//! construction (`cr-402`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use strassen::diffusion::TimestepSchedule;
use strassen::plan::{
    DevicePrepPlan, DryRunTape, DynamicBound, StepVerificationMode, StepVerificationReport,
    StepVerifier,
};
use strassen::{DType, StepCtx, Tensor};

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

/// Schedule configuring live [`StepVerifier`] checks inside [`DenoiseLoop::run`] (`cr-415`).
///
/// Always verifies step `0` (eager warmup) and every declared regime-transition step (collected
/// automatically from [`DynamicBound::RegimeTransition`] entries on `default_tape` and/or added
/// explicitly via [`Self::with_regime_transition`] / [`Self::with_regime_transition_plan`]).
#[derive(Debug, Clone)]
pub struct StepVerifierSchedule {
    pub default_tape: DryRunTape,
    pub default_plan: DevicePrepPlan,
    pub rank: usize,
    pub transition_steps: BTreeMap<usize, Option<(DryRunTape, DevicePrepPlan)>>,
    /// Explicit enforcement mode override; `None` inherits [`strassen::StepCtx::step_verification_mode`].
    pub mode: Option<StepVerificationMode>,
}

impl StepVerifierSchedule {
    /// Construct a rank-0 live verification schedule from `(tape, plan)`, automatically
    /// registering any [`DynamicBound::RegimeTransition`] `transition_step` declared on `tape`.
    pub fn new(tape: DryRunTape, plan: DevicePrepPlan) -> Self {
        Self::for_rank(tape, plan, 0)
    }

    /// Construct a rank-specific live verification schedule from `(tape, plan, rank)`.
    pub fn for_rank(tape: DryRunTape, plan: DevicePrepPlan, rank: usize) -> Self {
        let mut transition_steps = BTreeMap::new();
        for op in &tape.ops {
            if let Some(DynamicBound::RegimeTransition {
                transition_step, ..
            }) = op.dynamic_bound
                && transition_step > 0
            {
                transition_steps.insert(transition_step, None);
            }
        }
        Self {
            default_tape: tape,
            default_plan: plan,
            rank,
            transition_steps,
            mode: None,
        }
    }

    /// Override the [`StepVerificationMode`] for verifiers built from this schedule.
    pub fn with_mode(mut self, mode: StepVerificationMode) -> Self {
        self.mode = Some(mode);
        self
    }

    /// Also verify `step_index` against `(default_tape, default_plan)`.
    pub fn with_regime_transition(mut self, step_index: usize) -> Self {
        self.transition_steps.entry(step_index).or_insert(None);
        self
    }

    /// Verify `step_index` against a dedicated regime-specific `(tape, plan)` pair.
    pub fn with_regime_transition_plan(
        mut self,
        step_index: usize,
        tape: DryRunTape,
        plan: DevicePrepPlan,
    ) -> Self {
        self.transition_steps
            .insert(step_index, Some((tape, plan)));
        self
    }

    fn verifier_for_step(
        &self,
        step_index: usize,
        ctx_mode: StepVerificationMode,
    ) -> Option<StepVerifier> {
        let eff_mode = match (self.mode, ctx_mode) {
            (_, StepVerificationMode::Strict) | (Some(StepVerificationMode::Strict), _) => {
                StepVerificationMode::Strict
            }
            (Some(m), _) => m,
            (None, m) => m,
        };
        if let Some(override_pair) = self.transition_steps.get(&step_index) {
            return match override_pair {
                Some((tape, plan)) => Some(
                    StepVerifier::for_rank(tape, plan, self.rank)
                        .with_mode(eff_mode)
                        .with_schedule_step(step_index as u64),
                ),
                None => Some(
                    StepVerifier::for_rank(&self.default_tape, &self.default_plan, self.rank)
                        .with_mode(eff_mode)
                        .with_schedule_step(step_index as u64),
                ),
            };
        }
        if step_index == 0 {
            return Some(
                StepVerifier::for_rank(&self.default_tape, &self.default_plan, self.rank)
                    .with_mode(eff_mode)
                    .with_schedule_step(step_index as u64),
            );
        }
        None
    }
}

/// Unified denoising loop driver providing `SlotPool`, `StepYieldGate` preemption, cooperative
/// cancellation, 1-based (and multi-image batch-offset) progress reporting, live
/// `LatentRgbPreviewer` previews, and real anti-cheat [`StepVerifier`] enforcement on step 0 and
/// regime transitions by construction.
pub struct DenoiseLoop {
    config: DenoiseConfig,
    slots: SlotPool,
    previewer: Option<LatentRgbPreviewer>,
    step_offset: usize,
    total_steps_all: Option<usize>,
    verifier: Option<StepVerifierSchedule>,
    verification_reports: Vec<StepVerificationReport>,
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
            verifier: None,
            verification_reports: Vec::new(),
        }
    }

    /// Attach a real live [`StepVerifier`] backed by `(tape, plan)` (rank 0) enforced on step 0
    /// and any declared [`DynamicBound::RegimeTransition`] step (`cr-415`).
    pub fn with_step_verifier(mut self, tape: DryRunTape, plan: DevicePrepPlan) -> Self {
        self.verifier = Some(StepVerifierSchedule::new(tape, plan));
        self
    }

    /// Attach a rank-specific live [`StepVerifier`] backed by `(tape, plan, rank)` (`cr-415`).
    pub fn with_step_verifier_for_rank(
        mut self,
        tape: DryRunTape,
        plan: DevicePrepPlan,
        rank: usize,
    ) -> Self {
        self.verifier = Some(StepVerifierSchedule::for_rank(tape, plan, rank));
        self
    }

    /// Attach a custom [`StepVerifierSchedule`] (including optional per-regime plans).
    pub fn with_step_verifier_schedule(mut self, schedule: StepVerifierSchedule) -> Self {
        self.verifier = Some(schedule);
        self
    }

    /// Live [`StepVerificationReport`]s captured during the most recent [`Self::run`] call.
    #[inline]
    pub fn verification_reports(&self) -> &[StepVerificationReport] {
        &self.verification_reports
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
        self.verification_reports.clear();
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

            let verifier_attached = if let Some(verifier) = self
                .verifier
                .as_ref()
                .and_then(|sched| sched.verifier_for_step(step_index, ctx.step_ctx().step_verification_mode()))
            {
                ctx.step_ctx().attach_step_verifier(verifier);
                true
            } else {
                false
            };

            let step_out = match step_fn(ctx, &mut self.slots, &step_info) {
                Ok(out) => out,
                Err(err) => {
                    if verifier_attached {
                        let _ = ctx.step_ctx().detach_step_verifier();
                    }
                    return Err(err);
                }
            };

            if verifier_attached {
                let report = ctx
                    .step_ctx()
                    .finish_step_verification()
                    .map_err(|failure| ModelError::Strassen(failure.into()))?;
                self.verification_reports.push(report);
            }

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

    #[test]
    fn denoise_loop_live_step_verifier_passes_step0_and_regime_transition_and_catches_cheating() {
        use strassen::plan::{DynamicBound, MapWorkspaceResolver};
        use strassen::{Engine, QuantLane, SmArch, WeightLoader, nn};

        let run_step_ops = |s: &StepCtx, lin: &nn::Linear, x: &mut Tensor, sparse_regime: bool| {
            s.begin_step();
            s.scope(|sc| {
                let h = lin.forward(sc, x)?;
                let act = if sparse_regime {
                    nn::gelu_tanh(sc, &h)?
                } else {
                    nn::silu(sc, &h)?
                };
                nn::add_in_place(sc, x, &act)
            })
        };

        // 1. Record real Engine::dry_run tape declaring a RegimeTransition at step 2.
        let tape = crate::record_dry_run_tape("denoise-loop-test", SmArch::Sm89, 1, 0, |dry_ctx| {
            let wl = WeightLoader::synthetic_on(Arc::clone(dry_ctx.engine()), QuantLane::Bf16, 7);
            let lin = wl.linear("proj", 32, 32)?;
            let mut x = dry_ctx.alloc_persistent([1, 16, 32], DType::Bf16)?;
            dry_ctx.declare_dynamic_bound(DynamicBound::RegimeTransition {
                regime_name: "sparse_step2".into(),
                transition_step: 2,
                worst_case_batch: 1,
                extra_bytes: 0,
            });
            run_step_ops(dry_ctx, &lin, &mut x, false)?;
            Ok(())
        })
        .unwrap();
        let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1);
        assert!(plan.activation_peak_bytes > 0);

        // 2. Real CPU DenoiseLoop over 3 steps (step 0 dense + step 2 regime transition) PASSES.
        let engine = Engine::cpu(SmArch::Sm89);
        engine.set_step_verification_mode(StepVerificationMode::Strict);
        let wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 7);
        let lin = wl.linear("proj", 32, 32).unwrap();
        let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&engine));
        let schedule = TimestepSchedule::linear(3);
        let mut denoiser =
            DenoiseLoop::new(DenoiseConfig::default()).with_step_verifier(tape.clone(), plan.clone());
        {
            let mut ctx = harness.ctx().unwrap();
            let mut x = ctx.step_ctx().alloc_persistent([1, 16, 32], DType::Bf16).unwrap();
            let stats = denoiser
                .run(
                    &mut ctx,
                    &schedule,
                    |_c| Ok(0),
                    |_c| Ok(()),
                    |c, _slots, step| {
                        run_step_ops(c.step_ctx(), &lin, &mut x, step.step_index >= 2)?;
                        Ok(DenoiseStepOutput::default())
                    },
                )
                .expect("matching real CPU DenoiseLoop must pass StepVerifier on step 0 and regime step 2");
            assert_eq!(stats.steps_completed, 3);
            assert!(!ctx.step_ctx().has_step_verifier());
        }
        assert_eq!(
            denoiser.verification_reports().len(),
            2,
            "must verify step 0 and regime-transition step 2"
        );
        assert_eq!(
            denoiser.verification_reports()[0].observed_op_fingerprint,
            denoiser.verification_reports()[0].expected_op_fingerprint
        );
        assert!(denoiser.verification_reports()[0].observed_bytes <= denoiser.verification_reports()[0].planned_bytes);

        // 3. Anti-cheat negative test A: extra unrecorded op on step 0 MUST fail loudly!
        let mut denoiser_bad_op =
            DenoiseLoop::new(DenoiseConfig::default()).with_step_verifier(tape.clone(), plan.clone());
        {
            let mut ctx = harness.ctx().unwrap();
            let mut x = ctx.step_ctx().alloc_persistent([1, 16, 32], DType::Bf16).unwrap();
            let err = denoiser_bad_op
                .run(
                    &mut ctx,
                    &schedule,
                    |_c| Ok(0),
                    |_c| Ok(()),
                    |c, _slots, step| {
                        run_step_ops(c.step_ctx(), &lin, &mut x, false)?;
                        if step.step_index == 0 {
                            let _ = nn::silu(c.step_ctx(), &x)?;
                        }
                        Ok(DenoiseStepOutput::default())
                    },
                )
                .expect_err("extra undeclared op must fail live StepVerifier");
            assert!(
                err.to_string().contains("op_mismatch") || err.to_string().contains("op count mismatch"),
                "expected honest op mismatch failure, got: {err}"
            );
            assert!(!ctx.step_ctx().has_step_verifier());
        }

        // 4. Anti-cheat negative test B: unbudgeted scratch overshoot on regime transition step 2
        //    MUST STILL fail loudly (never clamped or bypassed by RegimeTransition!).
        let overshoot_elems = (plan.max_rank_peak_bytes() as usize / 2) + 1024 * 1024;
        let mut denoiser_bad_mem =
            DenoiseLoop::new(DenoiseConfig::default()).with_step_verifier(tape.clone(), plan.clone());
        {
            let mut ctx = harness.ctx().unwrap();
            let mut x = ctx.step_ctx().alloc_persistent([1, 16, 32], DType::Bf16).unwrap();
            let err = denoiser_bad_mem
                .run(
                    &mut ctx,
                    &schedule,
                    |_c| Ok(0),
                    |_c| Ok(()),
                    |c, _slots, step| {
                        run_step_ops(c.step_ctx(), &lin, &mut x, step.step_index >= 2)?;
                        if step.step_index == 2 {
                            c.step_ctx()
                                .scope(|s| s.alloc([overshoot_elems], DType::Bf16).map(|_| ()))?;
                        }
                        Ok(DenoiseStepOutput::default())
                    },
                )
                .expect_err("unbudgeted memory overshoot on regime step must fail StepVerifier");
            assert!(
                err.to_string().contains("step verification failed"),
                "expected honest StepVerifier memory failure, got: {err}"
            );
            assert!(!ctx.step_ctx().has_step_verifier());
        }

        // 5. Error inside step_fn cleanly detaches StepVerifier without leaking active state.
        let mut denoiser_err =
            DenoiseLoop::new(DenoiseConfig::default()).with_step_verifier(tape, plan);
        {
            let mut ctx = harness.ctx().unwrap();
            let _ = denoiser_err
                .run(
                    &mut ctx,
                    &schedule,
                    |_c| Ok(0),
                    |_c| Ok(()),
                    |_c, _slots, _step| Err(ModelError::Cancelled),
                )
                .unwrap_err();
            assert!(!ctx.step_ctx().has_step_verifier());
        }
    }
}
