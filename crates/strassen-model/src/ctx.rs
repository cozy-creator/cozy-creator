//! Execution context (`RunCtx<'a>`) passed into every [`crate::ModelPlugin::run`].
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `cozy-runtime` dependency.

#![forbid(unsafe_code)]

mod image_collection;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cozy_plugin_spec::{ImageArtifact, ImageFormat, StagedInputs, VideoArtifact};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use strassen::adapter::{AttentionBackend, InferenceProfile, LoraSet, QuantPolicy};
use strassen::author::{
    CancelToken, Child, ChildDispatcher, ChildWaitPermit, Operation, PermitReleaseGuard,
    spawn_via_dispatcher,
};
use strassen::engine::ProcessGroup;
use strassen::{Engine, StepCtx, StepYieldGate};

use crate::error::{ModelError, Result};
use crate::oracle::{OracleReport, TapRecorder, TapSample};
use crate::plugin::ModelSession;
use crate::preview::PreviewFrame;
use crate::text_encoder::{NullTextEncoder, TextEncodeOutput, TextEncodeRequest, TextEncoderService};
use crate::weights::WeightSlots;

/// Host callback sink for progress reporting and live RGB preview frames.
pub trait RunProgressSink: Send {
    fn on_stage(&mut self, _stage: &str) {}
    /// Notify the host of a stage transition with an explicit phase hint (e.g. `"peak_decode"`).
    fn on_stage_with_phase(&mut self, stage: &str, _phase: Option<&str>) {
        self.on_stage(stage);
    }
    fn on_progress(&mut self, step: usize, total: usize, sigma: Option<f64>);
    fn on_preview(&mut self, _frame: PreviewFrame) {}
    /// Stream incremental visible text output for a text/VLM generation field (`cr-401`).
    fn on_text_delta(&mut self, _output: &str, _index: u32, _delta: &str) {}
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
    pub text_deltas: Vec<(String, u32, String)>,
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

    fn on_text_delta(&mut self, output: &str, index: u32, delta: &str) {
        self.text_deltas
            .push((output.to_owned(), index, delta.to_owned()));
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

/// Companion sidecar binary artifact spooled alongside an emitted video or image output
/// (e.g. MiniMax-H3 `AVContext` v3 `tensor-av_context.safetensors` or OTIO timeline sidecar).
#[derive(Debug, Clone)]
pub struct EmittedSidecar {
    pub output_id: String,
    pub ref_name: String,
    pub spool_filename: String,
    pub kind: String,
    pub media_type: String,
    pub bytes: Vec<u8>,
    pub extra_fields: BTreeMap<String, Value>,
}

/// Host-injected VRAM relief callback used prior to peak-VRAM VAE decode and on recoverable OOM
/// retries so model crates never invoke host VRAM reclamation APIs directly (`cr-368`, `cr-402`).
pub trait VramReliever: Send + Sync {
    /// Release ephemeral GPU scratch buffers and trim allocator caches without evicting warm weights.
    fn release_ephemera(&self, engine: &Engine);

    /// Staged pre-decode / OOM-retry relief targeting at least `min_free_bytes` free VRAM on
    /// `engine`'s device (`force_aggressive = true` also evicts idle text encoders / VMM pages).
    fn relieve_for_decode(&self, engine: &Engine, min_free_bytes: u64, force_aggressive: bool);
}

/// Per-GPU Option B multi-GPU Ulysses Sequence Parallelism context wrapping this worker's
/// [`ProcessGroup`] (`cl-1444`, `var-047`, Owner decision D2).
#[derive(Debug, Clone)]
pub struct UlyssesContext {
    pg: Arc<ProcessGroup>,
}

impl UlyssesContext {
    pub fn new(pg: Arc<ProcessGroup>) -> Self { Self { pg } }
    pub fn single() -> Self { Self { pg: ProcessGroup::single() } }
    #[inline] pub fn process_group(&self) -> &Arc<ProcessGroup> { &self.pg }
    #[inline] pub fn rank(&self) -> usize { self.pg.rank() }
    #[inline] pub fn world_size(&self) -> usize { self.pg.world_size() }
    #[inline] pub fn is_distributed(&self) -> bool { self.pg.is_distributed() }
    #[inline] pub fn is_rank0(&self) -> bool { self.pg.rank() == 0 }
    #[inline] pub fn is_follower(&self) -> bool { self.pg.is_distributed() && self.pg.rank() > 0 }
    #[inline] pub fn comm_generation(&self) -> u64 { self.pg.comm_generation() }
    #[inline] pub fn ordered_physical_ranks(&self) -> &[u32] { self.pg.ordered_physical_ranks() }
    #[inline] pub fn nccl_version(&self) -> Option<i32> { self.pg.nccl_version() }

    /// Broadcast a variable-length host byte packet from rank 0 to every rank over NCCL.
    pub fn broadcast_host_bytes(&self, engine: &Arc<Engine>, rank0_payload: Option<&[u8]>) -> Result<Vec<u8>> {
        Ok(self.pg.broadcast_host_bytes(engine, rank0_payload, 0)?)
    }
}

/// Safe (`#![forbid(unsafe_code)]`) framing writer `[u32 json_len][json_meta][u64 blob_len][raw_bytes]...`
/// for bit-exact rank-0 host conditioning broadcasts across Option B Ulysses workers.
#[derive(Debug, Default)]
pub struct BinaryPacketWriter {
    buf: Vec<u8>,
}

impl BinaryPacketWriter {
    pub fn new<T: Serialize>(meta: &T) -> Result<Self> {
        let json = serde_json::to_vec(meta)
            .map_err(|e| ModelError::Execution(format!("BinaryPacketWriter meta encode failed: {e}")))?;
        let json_len = u32::try_from(json.len())
            .map_err(|_| ModelError::Execution("BinaryPacketWriter json meta exceeds u32".into()))?;
        let mut buf = Vec::with_capacity(4 + json.len());
        buf.extend_from_slice(&json_len.to_le_bytes());
        buf.extend_from_slice(&json);
        Ok(Self { buf })
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        self.buf.extend_from_slice(bytes);
    }

    pub fn push_f32_slice(&mut self, vals: &[f32]) {
        self.buf.extend_from_slice(&((vals.len() * 4) as u64).to_le_bytes());
        self.buf.reserve(vals.len() * 4);
        for &v in vals { self.buf.extend_from_slice(&v.to_le_bytes()); }
    }

    pub fn push_f64_slice(&mut self, vals: &[f64]) {
        self.buf.extend_from_slice(&((vals.len() * 8) as u64).to_le_bytes());
        self.buf.reserve(vals.len() * 8);
        for &v in vals { self.buf.extend_from_slice(&v.to_le_bytes()); }
    }

    pub fn finish(self) -> Vec<u8> { self.buf }
}

/// Safe (`#![forbid(unsafe_code)]`) reader matching [`BinaryPacketWriter`].
#[derive(Debug)]
pub struct BinaryPacketReader<'a> {
    rest: &'a [u8],
}

impl<'a> BinaryPacketReader<'a> {
    pub fn open<T: DeserializeOwned>(buf: &'a [u8]) -> Result<(T, Self)> {
        if buf.len() < 4 {
            return Err(ModelError::Execution("BinaryPacketReader truncated json length header".into()));
        }
        let json_len = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
        let end = 4usize.checked_add(json_len).filter(|&e| e <= buf.len())
            .ok_or_else(|| ModelError::Execution("BinaryPacketReader truncated json meta".into()))?;
        let meta: T = serde_json::from_slice(&buf[4..end])
            .map_err(|e| ModelError::Execution(format!("BinaryPacketReader meta decode failed: {e}")))?;
        Ok((meta, Self { rest: &buf[end..] }))
    }

    pub fn next_bytes(&mut self) -> Result<&'a [u8]> {
        if self.rest.len() < 8 {
            return Err(ModelError::Execution("BinaryPacketReader truncated blob length".into()));
        }
        let len_u64 = u64::from_le_bytes(self.rest[..8].try_into().expect("8 bytes"));
        let len = usize::try_from(len_u64)
            .map_err(|_| ModelError::Execution("BinaryPacketReader blob length overflows usize".into()))?;
        let end = 8usize.checked_add(len).filter(|&e| e <= self.rest.len())
            .ok_or_else(|| ModelError::Execution("BinaryPacketReader truncated blob payload".into()))?;
        let slice = &self.rest[8..end];
        self.rest = &self.rest[end..];
        Ok(slice)
    }

    pub fn next_f32_vec(&mut self) -> Result<Vec<f32>> {
        let bytes = self.next_bytes()?;
        if !bytes.len().is_multiple_of(4) {
            return Err(ModelError::Execution("BinaryPacketReader f32 blob length not multiple of 4".into()));
        }
        Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    pub fn next_f64_vec(&mut self) -> Result<Vec<f64>> {
        let bytes = self.next_bytes()?;
        if !bytes.len().is_multiple_of(8) {
            return Err(ModelError::Execution("BinaryPacketReader f64 blob length not multiple of 8".into()));
        }
        Ok(bytes.chunks_exact(8).map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])).collect())
    }

    pub fn finish(self) -> Result<()> {
        if !self.rest.is_empty() {
            return Err(ModelError::Execution(format!(
                "BinaryPacketReader {} unexpected trailing bytes", self.rest.len()
            )));
        }
        Ok(())
    }
}

/// Host-injected TensorFS LoRA checkpoint loader (`cr-402`) so plugins with conditional or
/// stage-specific adapter slots can load a bound [`tensorfs::store::Checkpoint`] into a runtime
/// [`LoraSet`] on demand without leaking model-specific branches into `PluginHost`.
pub trait LoraLoader: Send + Sync {
    fn load_checkpoint_lora(
        &self,
        label: &str,
        slot_name: &str,
        checkpoint: &Arc<tensorfs::store::Checkpoint>,
        strength: f32,
    ) -> Result<Arc<LoraSet>>;
}

/// Generic per-invoke host metadata attached to [`RunCtx::invoke_meta`] (active model variant
/// name, optional software VRAM cap, explicitly unbound per-invoke slot diagnostics, and live
/// request/operation identity).
#[derive(Debug, Clone, Default)]
pub struct InvokeMeta {
    pub variant_name: String,
    pub vram_cap_bytes: Option<u64>,
    pub invoke_unbound: BTreeMap<String, (String, String)>,
    pub request_id: Option<String>,
    pub operation_package: Option<String>,
    pub operation_name: Option<String>,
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
    pub warnings: Vec<Value>,
}

impl RunArtifactMeta {
    /// Writes request field `name` into the result document as the run used it (`steps`, `guidance`): the model's own
    /// field names, so a result says what its request said.
    pub fn echo_input(&mut self, name: &str, value: impl Into<Value>) {
        self.extra_doc_fields.insert(name.to_owned(), value.into());
    }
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
    cancel_token: CancelToken,
    child_dispatcher: Option<Arc<dyn ChildDispatcher>>,
    wait_permit: Option<Arc<dyn ChildWaitPermit>>,
    next_child_index: AtomicU64,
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
    emitted_sidecars: Vec<EmittedSidecar>,
    work_dir: Option<PathBuf>,
    vram_reliever: Option<&'a dyn VramReliever>,
    vram_monitor: Option<&'a crate::VramHighWaterMonitor>,
    ulysses: Option<UlyssesContext>,
    lora_loader: Option<&'a dyn LoraLoader>,
    invoke_meta: InvokeMeta,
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
        let cancel_token = CancelToken::from_flag(Arc::clone(&cancel));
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
            cancel_token,
            child_dispatcher: None,
            wait_permit: None,
            next_child_index: AtomicU64::new(0),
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
            emitted_sidecars: Vec::new(),
            work_dir: None,
            vram_reliever: None,
            vram_monitor: None,
            ulysses: None,
            lora_loader: None,
            invoke_meta: InvokeMeta::default(),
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

    /// Attach a host-owned VRAM relief callback for pre-decode headroom guards & OOM retries.
    pub fn with_vram_reliever(mut self, reliever: &'a dyn VramReliever) -> Self {
        self.vram_reliever = Some(reliever);
        self
    }

    /// Attach an Option B multi-GPU [`UlyssesContext`] when executing across a distributed gang.
    pub fn with_ulysses(mut self, ulysses: UlyssesContext) -> Self {
        self.ulysses = Some(ulysses);
        self
    }

    /// Attach a host-owned TensorFS LoRA checkpoint loader for stage-conditional adapters.
    pub fn with_lora_loader(mut self, loader: &'a dyn LoraLoader) -> Self {
        self.lora_loader = Some(loader);
        self
    }

    /// Attach generic per-invoke host metadata (variant name, VRAM cap, unbound slot reasons).
    pub fn with_invoke_meta(mut self, meta: InvokeMeta) -> Self {
        self.invoke_meta = meta;
        self
    }

    /// Attach an asynchronous [`ChildDispatcher`] wired to `Engine::calls` (`cr-434` §8).
    pub fn with_child_dispatcher(mut self, dispatcher: Arc<dyn ChildDispatcher>) -> Self {
        self.child_dispatcher = Some(dispatcher); self
    }
    /// Attach a parent [`ChildWaitPermit`] hook released while awaiting pending children.
    pub fn with_wait_permit(mut self, permit: Arc<dyn ChildWaitPermit>) -> Self {
        self.wait_permit = Some(permit); self
    }
    #[inline] pub fn child_dispatcher(&self) -> Option<&Arc<dyn ChildDispatcher>> { self.child_dispatcher.as_ref() }
    #[inline] pub fn wait_permit(&self) -> Option<&Arc<dyn ChildWaitPermit>> { self.wait_permit.as_ref() }
    /// Release the parent worker's exclusive GPU/compute permit before parking on a child wait.
    pub fn suspend_for_child_wait(&self) -> strassen::author::AuthorResult<PermitReleaseGuard> {
        if let Some(p) = self.wait_permit.as_deref() {
            return p.suspend_for_child_wait();
        }
        if let Some(p) = self.child_dispatcher.as_deref().and_then(|d| d.wait_permit()) {
            return p.suspend_for_child_wait();
        }
        Ok(PermitReleaseGuard::noop())
    }
    /// Eagerly enqueue a typed child operation via the wired [`ChildDispatcher`] (`cr-434` §8).
    pub fn spawn<I: Serialize, O: DeserializeOwned + 'a>(&mut self, op: Operation<I, O>, args: I) -> Child<'a, O> {
        let idx = self
            .child_dispatcher
            .as_deref()
            .and_then(|d| d.next_call_index())
            .unwrap_or_else(|| self.next_child_index.fetch_add(1, Ordering::Relaxed));
        spawn_via_dispatcher(idx, op, args, &self.cancel_token, self.child_dispatcher.as_deref(), self.wait_permit.clone())
    }

    /// Optional host-owned VRAM reliever for pre-decode headroom guards & OOM retries.
    #[inline]
    pub fn vram_reliever(&self) -> Option<&'a dyn VramReliever> {
        self.vram_reliever
    }

    /// Optional Option B multi-GPU [`UlyssesContext`].
    #[inline]
    pub fn ulysses(&self) -> Option<&UlyssesContext> {
        self.ulysses.as_ref()
    }

    /// Active distributed [`ProcessGroup`] when executing under an Option B [`UlyssesContext`].
    #[inline]
    pub fn process_group(&self) -> Option<&Arc<ProcessGroup>> {
        self.ulysses.as_ref().map(UlyssesContext::process_group)
    }

    /// Returns `true` when this worker is a distributed follower rank (`world_size > 1 && rank > 0`).
    #[inline]
    pub fn is_ulysses_follower(&self) -> bool {
        self.ulysses.as_ref().is_some_and(UlyssesContext::is_follower)
    }

    /// Distributed Ulysses world size (`1` for single-GPU invocations).
    #[inline]
    pub fn ulysses_world_size(&self) -> usize {
        self.ulysses.as_ref().map_or(1, UlyssesContext::world_size)
    }

    /// Distributed Ulysses rank (`0` for single-GPU invocations).
    #[inline]
    pub fn ulysses_rank(&self) -> usize {
        self.ulysses.as_ref().map_or(0, UlyssesContext::rank)
    }

    /// Generic per-invoke host metadata (variant name, optional VRAM cap, unbound slots).
    #[inline]
    pub fn invoke_meta(&self) -> &InvokeMeta {
        &self.invoke_meta
    }

    /// Load a standalone or composed TensorFS LoRA checkpoint into a runtime [`LoraSet`] via the
    /// host-attached [`LoraLoader`].
    pub fn load_lora_checkpoint(
        &self,
        label: &str,
        slot_name: &str,
        checkpoint: &Arc<tensorfs::store::Checkpoint>,
        strength: f32,
    ) -> Result<Arc<LoraSet>> {
        let loader = self.lora_loader.ok_or_else(|| {
            ModelError::Weights(format!(
                "cannot load LoRA slot `{slot_name}` ({label}): no host LoraLoader attached to RunCtx"
            ))
        })?;
        loader.load_checkpoint_lora(label, slot_name, checkpoint, strength)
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

    /// Consume this [`RunCtx`] and return its owned [`StepCtx`] so warm host runners can persist
    /// the exact same [`strassen::ctx::ScratchArena`] virtual address across invocations.
    #[inline]
    pub fn into_step_ctx(self) -> StepCtx {
        self.step_ctx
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

    /// Temporarily detach the active [`ModelSession`] so a plugin can pass `&mut dyn ModelSession`
    /// and `&mut RunCtx` side-by-side to execution helpers, restoring the session unconditionally
    /// even if `f` returns an error or unwinds.
    pub fn with_session_split<R>(
        &mut self,
        f: impl FnOnce(&mut dyn ModelSession, &mut RunCtx<'_>) -> R,
    ) -> Option<R> {
        if let Some(sess) = self.session.take() {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&mut *sess, self)));
            self.session = Some(sess);
            match res {
                Ok(v) => Some(v),
                Err(payload) => std::panic::resume_unwind(payload),
            }
        } else if let Some(mut sess) = self.local_session.take() {
            let res =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&mut *sess, self)));
            self.local_session = Some(sess);
            match res {
                Ok(v) => Some(v),
                Err(payload) => std::panic::resume_unwind(payload),
            }
        } else {
            None
        }
    }

    /// Share a single request monitor across the outer runner and its host session.
    pub fn with_vram_monitor(mut self, monitor: &'a crate::VramHighWaterMonitor) -> Self {
        self.vram_monitor = Some(monitor);
        self
    }

    pub(crate) fn vram_monitor(&self) -> Option<&'a crate::VramHighWaterMonitor> {
        self.vram_monitor
    }

    /// Named weight slots & shared sub-model resources bound for this invocation.
    #[inline]
    pub fn weights(&self) -> &'a WeightSlots {
        self.weights
    }

    /// Text encoder service wired into this context (`cr-401`).
    #[inline]
    pub fn text_encoder(&self) -> &dyn TextEncoderService {
        self.text_encoder
    }

    /// Disjointly borrow the [`TextEncoderService`] and [`RunProgressSink`] (enables overlapping
    /// text encoding with reference media decoding/VAE encoding inside `std::thread::scope`).
    #[inline]
    pub fn text_encoder_and_sink_mut(
        &mut self,
    ) -> (&'a dyn TextEncoderService, &mut dyn RunProgressSink) {
        (self.text_encoder, &mut *self.sink)
    }

    /// Encode `req` via the wired [`TextEncoderService`] while forwarding live stage updates
    /// (e.g. `"loading text encoder (...)"`, `"encoding prompt"`) directly into the progress sink.
    pub fn encode_text_with_tags_staged(
        &mut self,
        req: &TextEncodeRequest,
    ) -> Result<(TextEncodeOutput, Vec<u8>)> {
        let te = self.text_encoder;
        let sink = &mut *self.sink;
        te.encode_with_tags_and_stage(req, &mut |stage| sink.on_stage(stage))
    }

    /// Release ephemeral buffers on `engine` via the host [`VramReliever`] (or `engine` directly
    /// when running in an offline harness).
    pub fn release_ephemera_on(&self, engine: &Engine) {
        if let Some(reliever) = self.vram_reliever {
            reliever.release_ephemera(engine);
        } else {
            engine.release_ephemeral_buffers();
        }
    }

    /// Request staged pre-decode or OOM-retry VRAM relief on `engine` via the host [`VramReliever`].
    pub fn relieve_vram_for_decode(
        &self,
        engine: &Engine,
        min_free_bytes: u64,
        force_aggressive: bool,
    ) {
        if let Some(reliever) = self.vram_reliever {
            reliever.relieve_for_decode(engine, min_free_bytes, force_aggressive);
        } else {
            engine.release_ephemeral_buffers();
        }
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

    /// Notify the progress sink that execution has entered `stage` with an explicit host phase
    /// (e.g. `set_stage_phase("decoding", "peak_decode")`).
    pub fn set_stage_phase(&mut self, stage: &str, phase: &str) {
        self.sink.on_stage_with_phase(stage, Some(phase));
    }

    /// Record a structured warning/adjustment to attach to the host run record.
    pub fn warn(&mut self, warning: Value) {
        self.run_meta.warnings.push(warning);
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

    /// Emit an incremental text delta chunk for streaming LLM/VLM outputs (`cr-401`).
    pub fn emit_text_delta(&mut self, output: &str, index: u32, delta: &str) {
        self.sink.on_text_delta(output, index, delta);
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

    /// Record a companion sidecar binary artifact (e.g. `AVContext` v3 or OTIO timeline).
    pub fn emit_sidecar(&mut self, sidecar: EmittedSidecar) {
        self.emitted_sidecars.push(sidecar);
    }

    /// Inspect all companion sidecar artifacts emitted during this run.
    #[inline]
    pub fn emitted_sidecars(&self) -> &[EmittedSidecar] {
        &self.emitted_sidecars
    }

    /// Drain all companion sidecar artifacts emitted during this run.
    pub fn take_emitted_sidecars(&mut self) -> Vec<EmittedSidecar> {
        std::mem::take(&mut self.emitted_sidecars)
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

    /// Hierarchical cancellation token for deriving child-scoped tokens (downward only).
    #[inline]
    pub fn cancel_token(&self) -> CancelToken {
        self.cancel_token.clone()
    }

    /// Returns `true` when cancellation has been requested.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel_token.is_cancelled()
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
    pub child_dispatcher: Option<Arc<dyn ChildDispatcher>>,
    pub wait_permit: Option<Arc<dyn ChildWaitPermit>>,
    pub session: Option<Box<dyn ModelSession>>,
    pub ulysses: Option<UlyssesContext>,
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
            child_dispatcher: None,
            wait_permit: None,
            session: None,
            ulysses: None,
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

    pub fn with_child_dispatcher(mut self, d: Arc<dyn ChildDispatcher>) -> Self { self.child_dispatcher = Some(d); self }
    pub fn with_wait_permit(mut self, p: Arc<dyn ChildWaitPermit>) -> Self { self.wait_permit = Some(p); self }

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

    pub fn with_ulysses(mut self, ulysses: UlyssesContext) -> Self {
        self.ulysses = Some(ulysses);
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
        if let Some(ref dispatcher) = self.child_dispatcher {
            ctx = ctx.with_child_dispatcher(Arc::clone(dispatcher));
        }
        if let Some(ref permit) = self.wait_permit {
            ctx = ctx.with_wait_permit(Arc::clone(permit));
        }
        if let Some(ref ulysses) = self.ulysses {
            ctx = ctx.with_ulysses(ulysses.clone());
        }
        if let Some(ref mut sess) = self.session {
            ctx = ctx.with_session(sess.as_mut());
        }
        Ok(ctx)
    }
}
