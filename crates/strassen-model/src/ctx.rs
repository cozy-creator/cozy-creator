//! Lean invocation environment (`InvocationEnv<'a>`) and direct execution outcome
//! (`ExecOutcome<T>`) for host `#[entrypoint]` execution (`HostAuthorSession`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `cozy-runtime` dependency.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use cozy_plugin_spec::{ImageArtifact, ImageFormat, VideoArtifact};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use strassen::adapter::{AttentionBackend, InferenceProfile, LoraSet, QuantPolicy};
use strassen::author::{CancelToken, ChildDispatcher, ChildWaitPermit};
use strassen::engine::ProcessGroup;
use strassen::{Engine, StepYieldGate};

use crate::error::{ModelError, Result};
use crate::text_encoder::{NullTextEncoder, TextEncoderService};
use crate::weights::WeightSlots;

/// One RGB8 live denoising preview frame emitted during host execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreviewFrame {
    pub step: usize,
    pub total_steps: usize,
    pub width: u32,
    pub height: u32,
    pub rgb8: Vec<u8>,
}

/// Host callback sink for progress reporting and live RGB preview frames.
pub trait RunProgressSink: Send {
    fn on_stage(&mut self, _stage: &str) {}
    /// Notify the host of a stage transition with an explicit phase hint (e.g. `"peak_decode"`).
    fn on_stage_with_phase(&mut self, stage: &str, _phase: Option<&str>) {
        self.on_stage(stage);
    }
    fn on_progress(&mut self, step: usize, total: usize, sigma: Option<f64>);
    /// A step of a loop that can pause after it (`RequestHost::on_step`).
    fn on_step(&mut self, step: usize, total: usize) {
        self.on_progress(step, total, None);
    }
    /// A stage's count of something other than steps (`strassen::author::Request::count`).
    fn on_count(&mut self, _done: usize, _total: usize, _unit: &str) {}
    /// The run goes on within what it last named (`strassen::exec::signs`).
    fn on_sign(&mut self) {}
    fn on_preview(&mut self, _frame: PreviewFrame) {}
    /// Stream incremental visible text output for a text/VLM generation field (`cr-401`).
    fn on_text_delta(&mut self, _output: &str, _index: u32, _delta: &str) {}
    /// Stream one committed structured text delta preserving item, part, sequence, and byte offset.
    #[allow(clippy::too_many_arguments)]
    fn on_committed_text_delta(
        &mut self,
        output: &str,
        index: u32,
        _part_index: u32,
        part_kind: &str,
        _sequence: u64,
        _byte_offset: u64,
        delta: &str,
    ) {
        if part_kind.is_empty() || part_kind == "text" {
            self.on_text_delta(output, index, delta);
        }
    }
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
    /// Those of `progress_events` a run can pause after.
    pub steps: Vec<(usize, usize)>,
    pub previews: Vec<PreviewFrame>,
    pub text_deltas: Vec<(String, u32, String)>,
    pub signs: usize,
}

impl RunProgressSink for RecordingProgressSink {
    fn on_stage(&mut self, stage: &str) {
        self.stages.push(stage.to_owned());
    }

    fn on_progress(&mut self, step: usize, total: usize, sigma: Option<f64>) {
        self.progress_events.push((step, total, sigma));
    }

    fn on_step(&mut self, step: usize, total: usize) {
        self.steps.push((step, total));
        self.on_progress(step, total, None);
    }

    fn on_sign(&mut self) {
        self.signs += 1;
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

/// Encoded image artifact + raw container bytes returned inside [`ExecOutcome::emitted_images`].
#[derive(Debug, Clone)]
pub struct EmittedImage {
    pub artifact: ImageArtifact,
    pub bytes: Vec<u8>,
}

/// Encoded video artifact + raw container bytes returned inside [`ExecOutcome::emitted_videos`].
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
    pub fn new(pg: Arc<ProcessGroup>) -> Self {
        Self { pg }
    }
    pub fn single() -> Self {
        Self {
            pg: ProcessGroup::single(),
        }
    }
    #[inline]
    pub fn process_group(&self) -> &Arc<ProcessGroup> {
        &self.pg
    }
    #[inline]
    pub fn rank(&self) -> usize {
        self.pg.rank()
    }
    #[inline]
    pub fn world_size(&self) -> usize {
        self.pg.world_size()
    }
    #[inline]
    pub fn is_distributed(&self) -> bool {
        self.pg.is_distributed()
    }
    #[inline]
    pub fn is_rank0(&self) -> bool {
        self.pg.rank() == 0
    }
    #[inline]
    pub fn is_follower(&self) -> bool {
        self.pg.is_distributed() && self.pg.rank() > 0
    }
    #[inline]
    pub fn comm_generation(&self) -> u64 {
        self.pg.comm_generation()
    }
    #[inline]
    pub fn ordered_physical_ranks(&self) -> &[u32] {
        self.pg.ordered_physical_ranks()
    }
    #[inline]
    pub fn nccl_version(&self) -> Option<i32> {
        self.pg.nccl_version()
    }

    /// Broadcast a variable-length host byte packet from rank 0 to every rank over NCCL.
    pub fn broadcast_host_bytes(
        &self,
        engine: &Arc<Engine>,
        rank0_payload: Option<&[u8]>,
    ) -> Result<Vec<u8>> {
        Ok(self.pg.broadcast_host_bytes(engine, rank0_payload, 0)?)
    }

    /// Gather uneven (possibly zero-length) host byte shards from every rank onto rank 0 over NCCL.
    pub fn gather_host_bytes_ragged(
        &self,
        engine: &Arc<Engine>,
        local_bytes: &[u8],
        rank_byte_counts: &[usize],
    ) -> Result<Option<Vec<u8>>> {
        Ok(self
            .pg
            .gather_host_bytes_ragged(engine, local_bytes, rank_byte_counts, 0)?)
    }
}

/// Safe (`#![forbid(unsafe_code)]`) framing writer `[u32 json_len][json_meta][u64 blob_len][raw_bytes]...`
/// used internally by [`crate::step_checkpoint`] for bit-exact checkpoint/broadcast packets.
#[derive(Debug, Default)]
pub(crate) struct BinaryPacketWriter {
    buf: Vec<u8>,
}

impl BinaryPacketWriter {
    #[cfg(test)]
    pub(crate) fn new<T: Serialize>(meta: &T) -> Result<Self> {
        Self::new_with_prefix(&[], meta, 0)
    }

    /// Construct a framed packet with an upfront fixed binary `prefix` and pre-reserved payload
    /// capacity (`extra_capacity`) so callers avoid copying the finished payload buffer.
    pub(crate) fn new_with_prefix<T: Serialize>(
        prefix: &[u8],
        meta: &T,
        extra_capacity: usize,
    ) -> Result<Self> {
        let json = serde_json::to_vec(meta).map_err(|e| {
            ModelError::Execution(format!("BinaryPacketWriter meta encode failed: {e}"))
        })?;
        let json_len = u32::try_from(json.len()).map_err(|_| {
            ModelError::Execution("BinaryPacketWriter json meta exceeds u32".into())
        })?;
        let mut buf = Vec::with_capacity(
            prefix
                .len()
                .saturating_add(4)
                .saturating_add(json.len())
                .saturating_add(extra_capacity),
        );
        buf.extend_from_slice(prefix);
        buf.extend_from_slice(&json_len.to_le_bytes());
        buf.extend_from_slice(&json);
        Ok(Self { buf })
    }

    pub(crate) fn push_bytes(&mut self, bytes: &[u8]) {
        self.buf
            .extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        self.buf.extend_from_slice(bytes);
    }

    #[cfg(test)]
    pub(crate) fn push_f32_slice(&mut self, vals: &[f32]) {
        self.buf
            .extend_from_slice(&((vals.len() * 4) as u64).to_le_bytes());
        self.buf.reserve(vals.len() * 4);
        for &v in vals {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    #[cfg(test)]
    pub(crate) fn push_f64_slice(&mut self, vals: &[f64]) {
        self.buf
            .extend_from_slice(&((vals.len() * 8) as u64).to_le_bytes());
        self.buf.reserve(vals.len() * 8);
        for &v in vals {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    pub(crate) fn finish(self) -> Vec<u8> {
        self.buf
    }
}

/// Safe (`#![forbid(unsafe_code)]`) reader matching [`BinaryPacketWriter`].
#[derive(Debug)]
pub(crate) struct BinaryPacketReader<'a> {
    rest: &'a [u8],
}

impl<'a> BinaryPacketReader<'a> {
    pub(crate) fn open<T: DeserializeOwned>(buf: &'a [u8]) -> Result<(T, Self)> {
        if buf.len() < 4 {
            return Err(ModelError::Execution(
                "BinaryPacketReader truncated json length header".into(),
            ));
        }
        let json_len = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
        let end = 4usize
            .checked_add(json_len)
            .filter(|&e| e <= buf.len())
            .ok_or_else(|| {
                ModelError::Execution("BinaryPacketReader truncated json meta".into())
            })?;
        let meta: T = serde_json::from_slice(&buf[4..end]).map_err(|e| {
            ModelError::Execution(format!("BinaryPacketReader meta decode failed: {e}"))
        })?;
        Ok((meta, Self { rest: &buf[end..] }))
    }

    pub(crate) fn next_bytes(&mut self) -> Result<&'a [u8]> {
        if self.rest.len() < 8 {
            return Err(ModelError::Execution(
                "BinaryPacketReader truncated blob length".into(),
            ));
        }
        let len_u64 = u64::from_le_bytes(self.rest[..8].try_into().expect("8 bytes"));
        let len = usize::try_from(len_u64).map_err(|_| {
            ModelError::Execution("BinaryPacketReader blob length overflows usize".into())
        })?;
        let end = 8usize
            .checked_add(len)
            .filter(|&e| e <= self.rest.len())
            .ok_or_else(|| {
                ModelError::Execution("BinaryPacketReader truncated blob payload".into())
            })?;
        let slice = &self.rest[8..end];
        self.rest = &self.rest[end..];
        Ok(slice)
    }

    #[cfg(test)]
    pub(crate) fn next_f32_vec(&mut self) -> Result<Vec<f32>> {
        let bytes = self.next_bytes()?;
        if !bytes.len().is_multiple_of(4) {
            return Err(ModelError::Execution(
                "BinaryPacketReader f32 blob length not multiple of 4".into(),
            ));
        }
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    #[cfg(test)]
    pub(crate) fn next_f64_vec(&mut self) -> Result<Vec<f64>> {
        let bytes = self.next_bytes()?;
        if !bytes.len().is_multiple_of(8) {
            return Err(ModelError::Execution(
                "BinaryPacketReader f64 blob length not multiple of 8".into(),
            ));
        }
        Ok(bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect())
    }

    pub(crate) fn finish(self) -> Result<()> {
        if !self.rest.is_empty() {
            return Err(ModelError::Execution(format!(
                "BinaryPacketReader {} unexpected trailing bytes",
                self.rest.len()
            )));
        }
        Ok(())
    }
}

/// Generic per-invoke host metadata attached to [`InvocationEnv::invoke_meta`] (active model
/// variant name, optional software VRAM cap, explicitly unbound per-invoke slot diagnostics, and
/// live request/operation identity).
#[derive(Debug, Clone, Default)]
pub struct InvokeMeta {
    pub variant_name: String,
    pub vram_cap_bytes: Option<u64>,
    pub invoke_unbound: BTreeMap<String, (String, String)>,
    pub request_id: Option<String>,
    pub operation_package: Option<String>,
    pub operation_name: Option<String>,
    /// Explicit project / authority scope isolating cross-request reusable LLM KV prefixes.
    pub authority_scope: Option<String>,
    /// The state a paused call goes on from (`cr-497`).
    pub resume_checkpoint: Option<Arc<[u8]>>,
}

/// Content-addressed reference image provenance recorded in [`RunArtifactMeta::references`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundReferenceRecord {
    pub digest: String,
    pub role: String,
}

/// Structured execution metadata returned in [`ExecOutcome::meta`] for host spool manifests.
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
    /// Ordered output fields for a record with named images. Empty for single/list image results.
    pub named_image_outputs: Vec<String>,
    pub per_image_meta: Vec<BTreeMap<String, Value>>,
    pub references: Vec<BoundReferenceRecord>,
    pub peak_vram_bytes: u64,
    pub adjustments: Vec<Value>,
    pub audio_sample_rate: u32,
    pub model_override: Option<String>,
    pub video_fields: BTreeMap<String, Value>,
    pub extra_doc_fields: BTreeMap<String, Value>,
    pub warnings: Vec<Value>,
    /// Optional declared text output selector (`"text"` or `"texts"`) used to route committed
    /// streaming [`strassen::llm::prelude::TextDelta`] events onto the matching IPC output field.
    pub text_output_field: Option<String>,
}

impl RunArtifactMeta {
    /// Writes request field `name` into the result document as the run used it (`steps`,
    /// `guidance`): the model's own field names, so a result says what its request said.
    pub fn echo_input(&mut self, name: &str, value: impl Into<Value>) {
        self.extra_doc_fields.insert(name.to_owned(), value.into());
    }
}

/// Direct execution outcome returned by [`crate::HostAuthorSession::run_entrypoint`] and
/// [`crate::HostAuthorSession::run_entrypoint_with_resources`].
#[derive(Debug, Clone)]
pub struct ExecOutcome<T> {
    pub value: T,
    pub emitted_images: Vec<EmittedImage>,
    pub emitted_videos: Vec<EmittedVideo>,
    pub emitted_sidecars: Vec<EmittedSidecar>,
    pub meta: RunArtifactMeta,
    pub peak_vram_bytes: u64,
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    tensorfs::sha256::hex_digest(bytes)
}

impl<T> ExecOutcome<T> {
    /// Construct an outcome from its return value, metadata, and peak VRAM measurement.
    pub fn new(value: T, meta: RunArtifactMeta, peak_vram_bytes: u64) -> Self {
        Self {
            value,
            emitted_images: Vec::new(),
            emitted_videos: Vec::new(),
            emitted_sidecars: Vec::new(),
            meta,
            peak_vram_bytes,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_image(
        &mut self,
        bytes: Vec<u8>,
        format: ImageFormat,
        width: u32,
        height: u32,
        seed: Option<u64>,
        prompt: Option<String>,
        max_output_bytes: u64,
        total_emitted_bytes: &mut u64,
    ) -> Result<()> {
        let byte_len = bytes.len() as u64;
        let next_total = total_emitted_bytes.saturating_add(byte_len);
        if max_output_bytes > 0 && next_total > max_output_bytes {
            return Err(ModelError::Execution(format!(
                "encoded output bytes ({next_total}) exceed max_output_bytes ({max_output_bytes})"
            )));
        }
        *total_emitted_bytes = next_total;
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
            sha256: Some(sha256),
        };
        self.emitted_images.push(EmittedImage { artifact, bytes });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_video(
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
        max_output_bytes: u64,
        total_emitted_bytes: &mut u64,
    ) -> Result<()> {
        let byte_len = bytes.len() as u64;
        let next_total = total_emitted_bytes.saturating_add(byte_len);
        if max_output_bytes > 0 && next_total > max_output_bytes {
            return Err(ModelError::Execution(format!(
                "encoded output bytes ({next_total}) exceed max_output_bytes ({max_output_bytes})"
            )));
        }
        *total_emitted_bytes = next_total;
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
            sha256: Some(sha256),
        };
        self.emitted_videos.push(EmittedVideo { artifact, bytes });
        Ok(())
    }
}

/// Lean borrowed per-invocation host environment passed into [`crate::HostAuthorSession`].
///
/// Carries only host services and execution policies; all emitted outputs, sidecars, metadata,
/// and peak VRAM are returned directly in [`ExecOutcome`].
pub struct InvocationEnv<'a> {
    engine: Arc<Engine>,
    weights: &'a WeightSlots,
    text_encoder: &'a dyn TextEncoderService,
    sink: &'a mut dyn RunProgressSink,
    yield_gate: Option<Arc<StepYieldGate>>,
    cancel: Arc<AtomicBool>,
    cancel_token: CancelToken,
    child_dispatcher: Option<Arc<dyn ChildDispatcher>>,
    wait_permit: Option<Arc<dyn ChildWaitPermit>>,
    profile: InferenceProfile,
    attention_backend: Option<AttentionBackend>,
    quant_policy: QuantPolicy,
    loras: Arc<LoraSet>,
    max_output_bytes: u64,
    work_dir: Option<PathBuf>,
    vram_reliever: Option<&'a dyn VramReliever>,
    vram_monitor: Option<&'a crate::author_host::VramHighWaterMonitor>,
    ulysses: Option<UlyssesContext>,
    invoke_meta: InvokeMeta,
}

impl<'a> InvocationEnv<'a> {
    /// Construct a new [`InvocationEnv`] directly from its host services.
    pub fn new(
        engine: Arc<Engine>,
        weights: &'a WeightSlots,
        text_encoder: &'a dyn TextEncoderService,
        sink: &'a mut dyn RunProgressSink,
        yield_gate: Option<Arc<StepYieldGate>>,
        cancel: Arc<AtomicBool>,
    ) -> Self {
        let cancel_token = CancelToken::from_flag(Arc::clone(&cancel));
        Self {
            engine,
            weights,
            text_encoder,
            sink,
            yield_gate,
            cancel,
            cancel_token,
            child_dispatcher: None,
            wait_permit: None,
            profile: InferenceProfile::Quality,
            attention_backend: None,
            quant_policy: QuantPolicy::auto(),
            loras: LoraSet::empty_arc(),
            max_output_bytes: 0,
            work_dir: None,
            vram_reliever: None,
            vram_monitor: None,
            ulysses: None,
            invoke_meta: InvokeMeta::default(),
        }
    }

    pub fn with_work_dir(mut self, work_dir: impl Into<PathBuf>) -> Self {
        self.work_dir = Some(work_dir.into());
        self
    }

    pub fn with_vram_monitor(
        mut self,
        monitor: &'a crate::author_host::VramHighWaterMonitor,
    ) -> Self {
        self.vram_monitor = Some(monitor);
        self
    }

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

    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self {
        self.loras = loras;
        self
    }

    pub fn with_max_output_bytes(mut self, max_output_bytes: u64) -> Self {
        self.max_output_bytes = max_output_bytes;
        self
    }

    pub fn with_vram_reliever(mut self, reliever: &'a dyn VramReliever) -> Self {
        self.vram_reliever = Some(reliever);
        self
    }

    pub fn with_ulysses(mut self, ulysses: UlyssesContext) -> Self {
        self.ulysses = Some(ulysses);
        self
    }

    pub fn with_invoke_meta(mut self, meta: InvokeMeta) -> Self {
        self.invoke_meta = meta;
        self
    }

    pub fn with_child_dispatcher(mut self, dispatcher: Arc<dyn ChildDispatcher>) -> Self {
        self.child_dispatcher = Some(dispatcher);
        self
    }

    pub fn with_wait_permit(mut self, permit: Arc<dyn ChildWaitPermit>) -> Self {
        self.wait_permit = Some(permit);
        self
    }

    #[inline]
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    #[inline]
    pub fn weights(&self) -> &'a WeightSlots {
        self.weights
    }

    #[inline]
    pub fn text_encoder(&self) -> &'a dyn TextEncoderService {
        self.text_encoder
    }

    #[inline]
    pub fn text_encoder_and_sink_mut(
        &mut self,
    ) -> (&'a dyn TextEncoderService, &mut dyn RunProgressSink) {
        (self.text_encoder, &mut *self.sink)
    }

    #[inline]
    pub fn vram_monitor(&self) -> Option<&'a crate::author_host::VramHighWaterMonitor> {
        self.vram_monitor
    }

    #[inline]
    pub fn work_dir(&self) -> Option<&Path> {
        self.work_dir.as_deref()
    }

    #[inline]
    pub fn vram_reliever(&self) -> Option<&'a dyn VramReliever> {
        self.vram_reliever
    }

    #[inline]
    pub fn ulysses(&self) -> Option<&UlyssesContext> {
        self.ulysses.as_ref()
    }

    #[inline]
    pub fn process_group(&self) -> Option<&Arc<ProcessGroup>> {
        self.ulysses.as_ref().map(UlyssesContext::process_group)
    }

    #[inline]
    pub fn is_ulysses_follower(&self) -> bool {
        self.ulysses.as_ref().is_some_and(UlyssesContext::is_follower)
    }

    #[inline]
    pub fn ulysses_world_size(&self) -> usize {
        self.ulysses.as_ref().map_or(1, UlyssesContext::world_size)
    }

    #[inline]
    pub fn ulysses_rank(&self) -> usize {
        self.ulysses.as_ref().map_or(0, UlyssesContext::rank)
    }

    #[inline]
    pub fn invoke_meta(&self) -> &InvokeMeta {
        &self.invoke_meta
    }

    #[inline]
    pub fn profile(&self) -> InferenceProfile {
        self.profile
    }

    #[inline]
    pub fn attention_backend(&self) -> Option<AttentionBackend> {
        self.attention_backend
    }

    #[inline]
    pub fn quant_policy(&self) -> &QuantPolicy {
        &self.quant_policy
    }

    #[inline]
    pub fn loras(&self) -> &Arc<LoraSet> {
        &self.loras
    }

    #[inline]
    pub fn max_output_bytes(&self) -> u64 {
        self.max_output_bytes
    }

    #[inline]
    pub fn yield_gate(&self) -> Option<&Arc<StepYieldGate>> {
        self.yield_gate.as_ref()
    }

    #[inline]
    pub fn cancellation(&self) -> &Arc<AtomicBool> {
        &self.cancel
    }

    #[inline]
    pub fn cancel_token(&self) -> CancelToken {
        self.cancel_token.clone()
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel_token.is_cancelled()
    }

    #[inline]
    pub fn child_dispatcher(&self) -> Option<&Arc<dyn ChildDispatcher>> {
        self.child_dispatcher.as_ref()
    }

    #[inline]
    pub fn wait_permit(&self) -> Option<&Arc<dyn ChildWaitPermit>> {
        self.wait_permit.as_ref()
    }
}

/// Owned test/standalone harness holding backing services to construct an [`InvocationEnv`]
/// ergonomically.
pub struct LocalRunHarness {
    pub engine: Arc<Engine>,
    pub weights: WeightSlots,
    pub text_encoder: Box<dyn TextEncoderService>,
    pub sink: RecordingProgressSink,
    pub yield_gate: Option<Arc<StepYieldGate>>,
    pub cancel: Arc<AtomicBool>,
    pub child_dispatcher: Option<Arc<dyn ChildDispatcher>>,
    pub wait_permit: Option<Arc<dyn ChildWaitPermit>>,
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
            sink: RecordingProgressSink::default(),
            yield_gate: None,
            cancel: Arc::new(AtomicBool::new(false)),
            child_dispatcher: None,
            wait_permit: None,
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

    pub fn with_child_dispatcher(mut self, d: Arc<dyn ChildDispatcher>) -> Self {
        self.child_dispatcher = Some(d);
        self
    }

    pub fn with_wait_permit(mut self, p: Arc<dyn ChildWaitPermit>) -> Self {
        self.wait_permit = Some(p);
        self
    }

    pub fn with_ulysses(mut self, ulysses: UlyssesContext) -> Self {
        self.ulysses = Some(ulysses);
        self
    }

    /// Borrow a live [`InvocationEnv`] over this harness's services.
    pub fn env(&mut self) -> InvocationEnv<'_> {
        let mut env = InvocationEnv::new(
            Arc::clone(&self.engine),
            &self.weights,
            self.text_encoder.as_ref(),
            &mut self.sink,
            self.yield_gate.clone(),
            Arc::clone(&self.cancel),
        )
        .with_policies(self.profile, self.attention_backend, QuantPolicy::auto());
        if let Some(ref dispatcher) = self.child_dispatcher {
            env = env.with_child_dispatcher(Arc::clone(dispatcher));
        }
        if let Some(ref permit) = self.wait_permit {
            env = env.with_wait_permit(Arc::clone(permit));
        }
        if let Some(ref ulysses) = self.ulysses {
            env = env.with_ulysses(ulysses.clone());
        }
        env
    }
}
