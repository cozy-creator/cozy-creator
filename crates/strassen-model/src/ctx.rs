//! Execution context (`RunCtx<'a>`) passed into every [`crate::ModelPlugin::run`].
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `cozy-runtime` dependency.

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cozy_plugin_spec::StagedInputs;
use strassen::{Engine, StepCtx, StepYieldGate};

use crate::oracle::{OracleReport, TapRecorder, TapSample};
use crate::preview::PreviewFrame;
use crate::text_encoder::{NullTextEncoder, TextEncoderService};
use crate::weights::WeightSlots;

/// Host callback sink for progress reporting and live RGB preview frames.
pub trait RunProgressSink: Send {
    fn on_progress(&mut self, step: usize, total: usize, sigma: Option<f64>);
    fn on_preview(&mut self, _frame: PreviewFrame) {}
}

/// Default no-op progress/preview sink (useful in headless runs and unit tests).
#[derive(Debug, Default)]
pub struct NoopProgressSink;

impl RunProgressSink for NoopProgressSink {
    fn on_progress(&mut self, _step: usize, _total: usize, _sigma: Option<f64>) {}
}

/// Recording progress/preview sink for deterministic testing and telemetry inspection.
#[derive(Debug, Default)]
pub struct RecordingProgressSink {
    pub progress_events: Vec<(usize, usize, Option<f64>)>,
    pub previews: Vec<PreviewFrame>,
}

impl RunProgressSink for RecordingProgressSink {
    fn on_progress(&mut self, step: usize, total: usize, sigma: Option<f64>) {
        self.progress_events.push((step, total, sigma));
    }

    fn on_preview(&mut self, frame: PreviewFrame) {
        self.previews.push(frame);
    }
}

/// Model-author execution context exposing Strassen engine, weights, text encoder, parity taps,
/// progress/preview hooks, Tier-2 preemption yield gate, and cancellation token.
pub struct RunCtx<'a> {
    engine: Arc<Engine>,
    step_ctx: StepCtx,
    weights: &'a WeightSlots,
    text_encoder: &'a dyn TextEncoderService,
    staged_inputs: &'a StagedInputs,
    sink: &'a mut dyn RunProgressSink,
    tap_recorder: TapRecorder,
    yield_gate: Option<Arc<StepYieldGate>>,
    cancel: Arc<AtomicBool>,
}

impl<'a> RunCtx<'a> {
    /// Construct a new [`RunCtx`] directly from its component services.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        engine: Arc<Engine>,
        step_ctx: StepCtx,
        weights: &'a WeightSlots,
        text_encoder: &'a dyn TextEncoderService,
        staged_inputs: &'a StagedInputs,
        sink: &'a mut dyn RunProgressSink,
        tap_recorder: TapRecorder,
        yield_gate: Option<Arc<StepYieldGate>>,
        cancel: Arc<AtomicBool>,
    ) -> Self {
        Self {
            engine,
            step_ctx,
            weights,
            text_encoder,
            staged_inputs,
            sink,
            tap_recorder,
            yield_gate,
            cancel,
        }
    }

    /// Strassen execution engine backing this invocation.
    #[inline]
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    /// Borrow the active Strassen [`StepCtx`].
    #[inline]
    pub fn step_ctx(&self) -> &StepCtx {
        &self.step_ctx
    }

    /// Mutably borrow the active Strassen [`StepCtx`].
    #[inline]
    pub fn step_ctx_mut(&mut self) -> &mut StepCtx {
        &mut self.step_ctx
    }

    /// Named weight slots bound for this model invocation.
    #[inline]
    pub fn weights(&self) -> &WeightSlots {
        self.weights
    }

    /// Text encoder service wired into this context (`cr-401`).
    #[inline]
    pub fn text_encoder(&self) -> &dyn TextEncoderService {
        self.text_encoder
    }

    /// Resolved staged input media registry for this invocation.
    #[inline]
    pub fn staged_inputs(&self) -> &StagedInputs {
        self.staged_inputs
    }

    /// 0 ns atomic fast-path check whether parity tap recording is enabled (`cr-420`).
    #[inline]
    pub fn tap_enabled(&self) -> bool {
        self.tap_recorder.is_enabled()
    }

    /// Record a parity oracle tap sample (`cr-420`). Zero-cost no-op when disabled.
    #[inline]
    pub fn tap(&mut self, name: &str, stats: TapSample) {
        self.tap_recorder.record(stats, Some(name));
    }

    /// Convenience helper to record a float slice tap directly when enabled.
    #[inline]
    pub fn tap_f32(&mut self, name: &str, step: Option<usize>, shape: Vec<usize>, values: &[f32]) {
        self.tap_recorder.record_f32(name, step, shape, values);
    }

    /// Access the underlying [`TapRecorder`].
    #[inline]
    pub fn tap_recorder(&self) -> &TapRecorder {
        &self.tap_recorder
    }

    /// Mutably access the underlying [`TapRecorder`].
    #[inline]
    pub fn tap_recorder_mut(&mut self) -> &mut TapRecorder {
        &mut self.tap_recorder
    }

    /// Export a finalized [`OracleReport`] from recorded taps.
    pub fn oracle_report(&self, model_id: &str, lane: &str, seed: u64) -> OracleReport {
        self.tap_recorder.to_report(model_id, lane, seed)
    }

    /// Emit 1-based step progress `(step, total)`.
    pub fn progress(&mut self, step: usize, total: usize) {
        self.sink.on_progress(step, total, None);
    }

    /// Emit 1-based step progress `(step, total)` with the active sigma.
    pub fn progress_with_sigma(&mut self, step: usize, total: usize, sigma: f64) {
        self.sink.on_progress(step, total, Some(sigma));
    }

    /// Emit a live RGB8 preview frame.
    pub fn preview(&mut self, frame: PreviewFrame) {
        self.sink.on_preview(frame);
    }

    /// Optional Tier-2 preemption yield gate (`StepYieldGate`).
    #[inline]
    pub fn yield_gate(&self) -> Option<&Arc<StepYieldGate>> {
        self.yield_gate.as_ref()
    }

    /// Cooperative cancellation flag.
    #[inline]
    pub fn cancellation(&self) -> &Arc<AtomicBool> {
        &self.cancel
    }

    /// Returns `true` when cancellation has been requested.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }
}

/// Owned test/standalone harness holding backing services to construct a [`RunCtx`] ergonomically.
pub struct LocalRunHarness {
    pub engine: Arc<Engine>,
    pub weights: WeightSlots,
    pub text_encoder: Box<dyn TextEncoderService>,
    pub staged_inputs: StagedInputs,
    pub sink: RecordingProgressSink,
    pub tap_recorder: TapRecorder,
    pub yield_gate: Option<Arc<StepYieldGate>>,
    pub cancel: Arc<AtomicBool>,
}

impl Default for LocalRunHarness {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalRunHarness {
    pub fn new() -> Self {
        Self {
            engine: Engine::cpu(strassen::SmArch::Sm89),
            weights: WeightSlots::new(),
            text_encoder: Box::new(NullTextEncoder),
            staged_inputs: StagedInputs::default(),
            sink: RecordingProgressSink::default(),
            tap_recorder: TapRecorder::disabled(),
            yield_gate: None,
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn with_text_encoder(mut self, enc: impl TextEncoderService + 'static) -> Self {
        self.text_encoder = Box::new(enc);
        self
    }

    pub fn with_yield_gate(mut self, gate: Arc<StepYieldGate>) -> Self {
        self.yield_gate = Some(gate);
        self
    }

    pub fn with_taps_enabled(mut self) -> Self {
        self.tap_recorder = TapRecorder::enabled();
        self
    }

    /// Borrow a live [`RunCtx`] over this harness's services.
    pub fn ctx(&mut self) -> crate::error::Result<RunCtx<'_>> {
        let step_ctx = StepCtx::with_engine(Arc::clone(&self.engine), 4 * 1024 * 1024)?;
        Ok(RunCtx::new(
            Arc::clone(&self.engine),
            step_ctx,
            &self.weights,
            self.text_encoder.as_ref(),
            &self.staged_inputs,
            &mut self.sink,
            self.tap_recorder.clone(),
            self.yield_gate.clone(),
            Arc::clone(&self.cancel),
        ))
    }
}
