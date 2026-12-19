//! Execution context (`RunCtx<'a>`) passed into every [`crate::ModelPlugin::run`].
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `cozy-runtime` dependency.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cozy_plugin_spec::{ImageArtifact, ImageFormat, StagedInputs, VideoArtifact};
use serde_json::Value;
use strassen::adapter::{AttentionBackend, InferenceProfile, LoraSet, QuantPolicy};
use strassen::{Engine, StepCtx, StepYieldGate};

use crate::error::{ModelError, Result};
use crate::oracle::{OracleReport, TapRecorder, TapSample};
use crate::plugin::ModelSession;
use crate::preview::PreviewFrame;
use crate::text_encoder::{NullTextEncoder, TextEncoderService};
use crate::weights::WeightSlots;

/// Host callback sink for progress reporting and live RGB preview frames.
pub trait RunProgressSink: Send {
    fn on_stage(&mut self, _stage: &str) {}
    fn on_progress(&mut self, step: usize, total: usize, sigma: Option<f64>);
    fn on_preview(&mut self, _frame: PreviewFrame) {}
    /// Whether the host currently wants live RGB previews emitted during denoising.
    fn wants_previews(&self) -> bool {
        false
    }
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
    pub stages: Vec<String>,
    pub progress_events: Vec<(usize, usize, Option<f64>)>,
    pub previews: Vec<PreviewFrame>,
}

impl RunProgressSink for RecordingProgressSink {
    fn on_stage(&mut self, stage: &str) {
        self.stages.push(stage.to_owned());
    }

    fn on_progress(&mut self, step: usize, total: usize, sigma: Option<f64>) {
        self.progress_events.push((step, total, sigma));
    }

    fn on_preview(&mut self, frame: PreviewFrame) {
        self.previews.push(frame);
    }

    fn wants_previews(&self) -> bool {
        true
    }
}

/// Encoded image artifact + raw container bytes emitted via [`RunCtx::emit_image`].
#[derive(Debug, Clone)]
pub struct EmittedImage {
    pub artifact: ImageArtifact,
    pub bytes: Vec<u8>,
}

/// Encoded video artifact + raw container bytes emitted via [`RunCtx::emit_video`].
#[derive(Debug, Clone)]
pub struct EmittedVideo {
    pub artifact: VideoArtifact,
    pub bytes: Vec<u8>,
}

/// Content-addressed reference image provenance recorded in [`RunArtifactMeta::references`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundReferenceRecord {
    pub digest: String,
    pub role: String,
}

/// Structured execution metadata attached to a completed plugin run for host spool manifests.
#[derive(Debug, Clone, Default)]
pub struct RunArtifactMeta {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub guidance_scale: f32,
    pub seed: u64,
    pub format: ImageFormat,
    pub has_alpha: bool,
    pub single_image_result: bool,
    pub image_collection_result: bool,
    pub per_image_meta: Vec<BTreeMap<String, Value>>,
    pub references: Vec<BoundReferenceRecord>,
    pub peak_vram_bytes: u64,
    pub adjustments: Vec<Value>,
    pub audio_sample_rate: u32,
    pub model_override: Option<String>,
    pub video_fields: BTreeMap<String, Value>,
    pub extra_doc_fields: BTreeMap<String, Value>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    tensorfs::sha256::hex_digest(bytes)
}

/// Model-author execution context exposing Strassen engine, weights, warm session, text encoder,
/// parity taps, progress/preview hooks, artifact collector, Tier-2 preemption yield gate, and
/// cancellation token.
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
    session: Option<&'a mut dyn ModelSession>,
    local_session: Option<Box<dyn ModelSession>>,
    profile: InferenceProfile,
    attention_backend: Option<AttentionBackend>,
    quant_policy: QuantPolicy,
    loras: Arc<LoraSet>,
    max_output_bytes: u64,
    total_emitted_bytes: u64,
    emitted_images: Vec<EmittedImage>,
    emitted_videos: Vec<EmittedVideo>,
    work_dir: Option<PathBuf>,
    run_meta: RunArtifactMeta,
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
            session: None,
            local_session: None,
            profile: InferenceProfile::Quality,
            attention_backend: None,
            quant_policy: QuantPolicy::auto(),
            loras: LoraSet::empty_arc(),
            max_output_bytes: 0,
            total_emitted_bytes: 0,
            emitted_images: Vec::new(),
            emitted_videos: Vec::new(),
            work_dir: None,
            run_meta: RunArtifactMeta::default(),
        }
    }

    /// Attach a host-managed temporary scratch working directory for video/audio muxing.
    pub fn with_work_dir(mut self, work_dir: impl Into<PathBuf>) -> Self {
        self.work_dir = Some(work_dir.into());
        self
    }

    /// Borrow the host-managed scratch working directory, if attached.
    #[inline]
    pub fn work_dir(&self) -> Option<&Path> {
        self.work_dir.as_deref()
    }

    /// Attach a warm host-managed [`ModelSession`].
    pub fn with_session(mut self, session: &'a mut dyn ModelSession) -> Self {
        self.session = Some(session);
        self
    }

    /// Configure execution precision/attention/quantization policies.
    pub fn with_policies(
        mut self,
        profile: InferenceProfile,
        attention_backend: Option<AttentionBackend>,
        quant_policy: QuantPolicy,
    ) -> Self {
        self.profile = profile;
        self.attention_backend = attention_backend;
        self.quant_policy = quant_policy;
        self
    }

    /// Attach active runtime LoRAs.
    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self {
        self.loras = loras;
        self
    }

    /// Enforce an aggregate maximum output byte budget (`0` = unlimited).
    pub fn with_max_output_bytes(mut self, max_output_bytes: u64) -> Self {
        self.max_output_bytes = max_output_bytes;
        self
    }

    /// Alias for [`Self::with_work_dir`] for intermediate container muxing.
    pub fn with_scratch_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.work_dir = Some(dir.into());
        self
    }

    /// Alias for [`Self::work_dir`].
    #[inline]
    pub fn scratch_dir(&self) -> Option<&Path> {
        self.work_dir.as_deref()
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

    /// Attach a cold/local owned [`ModelSession`] when running outside a warm host cache.
    pub fn set_local_session(&mut self, session: Box<dyn ModelSession>) {
        self.local_session = Some(session);
    }

    /// Mutably borrow the attached warm [`ModelSession`] (or local fallback session).
    #[inline]
    pub fn session_mut(&mut self) -> Option<&mut dyn ModelSession> {
        if let Some(s) = self.session.as_deref_mut() {
            Some(s)
        } else {
            self.local_session.as_deref_mut()
        }
    }

    /// Mutably borrow BOTH `step_ctx` and `session` disjointly (avoids split-borrow boilerplate).
    #[inline]
    pub fn step_ctx_and_session_mut(&mut self) -> (&mut StepCtx, Option<&mut dyn ModelSession>) {
        let sess = if let Some(s) = self.session.as_deref_mut() {
            Some(s)
        } else {
            self.local_session.as_deref_mut()
        };
        (&mut self.step_ctx, sess)
    }

    /// Disjointly borrow the active [`ModelSession`], live [`RunProgressSink`], and
    /// [`TapRecorder`] so multi-stage video pipelines stream progress, previews, and parity taps
    /// in real time while mutably driving their warm session.
    #[inline]
    pub fn split_session_sink_and_taps_mut(
        &mut self,
    ) -> (
        Option<&mut dyn ModelSession>,
        &mut dyn RunProgressSink,
        &mut TapRecorder,
    ) {
        let sess = if let Some(s) = self.session.as_deref_mut() {
            Some(s)
        } else {
            self.local_session.as_deref_mut()
        };
        (sess, self.sink, &mut self.tap_recorder)
    }

    /// Mutably borrow `step_ctx`, `session`, and the progress `sink` disjointly so pipelines
    /// with step callbacks can stream live progress without holding `&mut RunCtx`.
    #[inline]
    pub fn run_parts_mut(
        &mut self,
    ) -> (
        &mut StepCtx,
        Option<&mut dyn ModelSession>,
        &mut dyn RunProgressSink,
    ) {
        let sess = if let Some(s) = self.session.as_deref_mut() {
            Some(s)
        } else {
            self.local_session.as_deref_mut()
        };
        (&mut self.step_ctx, sess, self.sink)
    }

    /// Named weight slots & shared sub-model resources bound for this invocation.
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

    /// Active inference precision profile (`Exact`, `Quality`, `Fast`, `Aggressive`).
    #[inline]
    pub fn profile(&self) -> InferenceProfile {
        self.profile
    }

    /// Optional explicit attention backend override requested by the host/caller.
    #[inline]
    pub fn attention_backend(&self) -> Option<AttentionBackend> {
        self.attention_backend
    }

    /// Active quantization lane policy.
    #[inline]
    pub fn quant_policy(&self) -> &QuantPolicy {
        &self.quant_policy
    }

    /// Active runtime LoRA stack.
    #[inline]
    pub fn loras(&self) -> &Arc<LoraSet> {
        &self.loras
    }

    /// Whether the host currently wants live RGB previews rendered during denoising.
    #[inline]
    pub fn wants_previews(&self) -> bool {
        self.sink.wants_previews()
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

    /// Notify the progress sink that execution has entered `stage` (e.g. `"denoising"`, `"decoding"`).
    pub fn set_stage(&mut self, stage: &str) {
        self.sink.on_stage(stage);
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

    /// Record an encoded image artifact and return its canonical [`ImageArtifact`] descriptor.
    pub fn emit_image(
        &mut self,
        bytes: Vec<u8>,
        format: ImageFormat,
        width: u32,
        height: u32,
        seed: Option<u64>,
        prompt: Option<String>,
    ) -> Result<ImageArtifact> {
        let byte_len = bytes.len() as u64;
        let next_total = self.total_emitted_bytes.saturating_add(byte_len);
        if self.max_output_bytes > 0 && next_total > self.max_output_bytes {
            return Err(ModelError::Execution(format!(
                "encoded output bytes ({next_total}) exceed max_output_bytes ({})",
                self.max_output_bytes
            )));
        }
        self.total_emitted_bytes = next_total;
        let sha256 = sha256_hex(&bytes);
        let idx = self.emitted_images.len();
        let artifact = ImageArtifact {
            id: format!("image-{idx}"),
            format,
            width,
            height,
            seed,
            prompt,
            byte_len,
            sha256: Some(sha256.clone()),
        };
        if self.tap_recorder.is_enabled() && idx == 0 {
            self.tap_recorder
                .set_output_digest(format!("sha256:{sha256}"));
        }
        self.emitted_images.push(EmittedImage {
            artifact: artifact.clone(),
            bytes,
        });
        Ok(artifact)
    }

    /// Inspect all encoded image artifacts emitted during this run.
    #[inline]
    pub fn emitted_images(&self) -> &[EmittedImage] {
        &self.emitted_images
    }

    /// Drain all encoded image artifacts emitted during this run (for host spool writing).
    pub fn take_emitted_images(&mut self) -> Vec<EmittedImage> {
        std::mem::take(&mut self.emitted_images)
    }

    /// Record an encoded video artifact and return its canonical [`VideoArtifact`] descriptor.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_video(
        &mut self,
        bytes: Vec<u8>,
        media_type: impl Into<String>,
        width: u32,
        height: u32,
        fps: f64,
        frame_count: u32,
        has_audio: bool,
        seed: Option<u64>,
        prompt: Option<String>,
    ) -> Result<VideoArtifact> {
        let byte_len = bytes.len() as u64;
        let next_total = self.total_emitted_bytes.saturating_add(byte_len);
        if self.max_output_bytes > 0 && next_total > self.max_output_bytes {
            return Err(ModelError::Execution(format!(
                "encoded output bytes ({next_total}) exceed max_output_bytes ({})",
                self.max_output_bytes
            )));
        }
        self.total_emitted_bytes = next_total;
        let sha256 = sha256_hex(&bytes);
        let idx = self.emitted_videos.len();
        let artifact = VideoArtifact {
            id: format!("video-{idx}"),
            media_type: media_type.into(),
            width,
            height,
            fps,
            frame_count,
            has_audio,
            seed,
            prompt,
            byte_len,
            sha256: Some(sha256.clone()),
        };
        if self.tap_recorder.is_enabled() && idx == 0 {
            self.tap_recorder
                .set_output_digest(format!("sha256:{sha256}"));
        }
        self.emitted_videos.push(EmittedVideo {
            artifact: artifact.clone(),
            bytes,
        });
        Ok(artifact)
    }

    /// Inspect all encoded video artifacts emitted during this run.
    #[inline]
    pub fn emitted_videos(&self) -> &[EmittedVideo] {
        &self.emitted_videos
    }

    /// Drain all encoded video artifacts emitted during this run (for host spool writing).
    pub fn take_emitted_videos(&mut self) -> Vec<EmittedVideo> {
        std::mem::take(&mut self.emitted_videos)
    }

    /// Structured run metadata recorded by the plugin for the host's result manifest.
    #[inline]
    pub fn run_meta(&self) -> &RunArtifactMeta {
        &self.run_meta
    }

    /// Mutably borrow structured run metadata recorded by the plugin.
    #[inline]
    pub fn run_meta_mut(&mut self) -> &mut RunArtifactMeta {
        &mut self.run_meta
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
    pub session: Option<Box<dyn ModelSession>>,
    pub profile: InferenceProfile,
    pub attention_backend: Option<AttentionBackend>,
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
            session: None,
            profile: InferenceProfile::Quality,
            attention_backend: None,
        }
    }

    pub fn with_engine(mut self, engine: Arc<Engine>) -> Self {
        self.engine = engine;
        self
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

    pub fn with_staged_inputs(mut self, staged: StagedInputs) -> Self {
        self.staged_inputs = staged;
        self
    }

    pub fn with_session(mut self, session: Box<dyn ModelSession>) -> Self {
        self.session = Some(session);
        self
    }

    /// Borrow a live [`RunCtx`] over this harness's services.
    pub fn ctx(&mut self) -> Result<RunCtx<'_>> {
        let step_ctx = StepCtx::with_engine(Arc::clone(&self.engine), 4 * 1024 * 1024)?;
        let mut ctx = RunCtx::new(
            Arc::clone(&self.engine),
            step_ctx,
            &self.weights,
            self.text_encoder.as_ref(),
            &self.staged_inputs,
            &mut self.sink,
            self.tap_recorder.clone(),
            self.yield_gate.clone(),
            Arc::clone(&self.cancel),
        )
        .with_policies(self.profile, self.attention_backend, QuantPolicy::auto());
        if let Some(ref mut sess) = self.session {
            ctx = ctx.with_session(sess.as_mut());
        }
        Ok(ctx)
    }
}
