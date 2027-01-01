//! Host-owned `cr-434` / `cr-444` execution bridge (`HostAuthorSession`) connecting
//! [`InvocationEnv`] to lifetime-branded [`strassen::prelude::Request<'r>`] via generative
//! [`with_request`] without exposing `CudaExecBackend`, `HardwareBudget`, `OomStepDownRunner`,
//! or `PlanLadder` to model code.
//!
//! Composes [`ExecHostCore`] as the single authority for `Engine` / `AuthorSession` /
//! `CheckpointWeightStore` / `BakedWeightCache` / residency atomics / LoRA synchronization /
//! idle cache reclamation.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `gpu-worker` dependency.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::path::Path;
use std::pin::{Pin, pin};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, JoinHandle, Thread};
use std::time::Duration;

use cozy_plugin_spec::ImageFormat;
use serde::Serialize;
use strassen::Engine;
use strassen::adapter::LoraSet;
use strassen::author::facade::with_request;
use strassen::author::{
    AdapterOverlay, Artifact, ArtifactStore, AuthorError, AuthorResult, CheckpointMount,
    CheckpointWeightStore, EncodedHostOutput, HostTensor, LayerPack, Media, OperationId,
    OperationRegistry, RequestSpec, SidecarArtifactSpec, Tap, Template, TextEncode,
    TextEncoderRole, TextMeta, TokenKind, Video, WeightInvalidationSummary,
};
use strassen::engine::WarmCacheReclaimGuard;
use strassen::exec::{BakedWeightCacheStats, HardwareBudget, LiveBackendStats};
use strassen::llm::prelude::{Part, TextDelta};
use strassen::prelude::{DType, Image, Images, Request, TensorDesc};
use strassen::tokenizer::Tokenizer;

use crate::ctx::{EmittedSidecar, ExecOutcome, InvocationEnv, PreviewFrame, RunProgressSink};
use crate::entrypoint_pkg::{EntrypointMountPlan, EntrypointPrepareHints, SlotMountKind};
use crate::error::{ModelError, Result};
#[doc(hidden)]
pub use crate::exec_core::build_engine_budget;
use crate::exec_core::{
    CPU_TEST_DEFAULT_BUDGET_BYTES, ExecHostCore, build_budget_with_grant, initial_request_spec, map_author_error,
    stage_entrypoint_media_into_store,
};
use crate::native_llm::{
    MountedNativeLlm, inspect_cozytensors_te_arch, mount_cozytensors_llm_into_store,
};
use crate::text_encoder::{
    TextEncodeOutput, TextEncodeRefMedia, TextEncodeRequest, TextEncodeRgbImage,
    TextEncodeVideoClip, TextEncoderService,
};
use crate::weights::{VRAM_BUDGET_BYTES_RESOURCE_KEY, VRAM_CAP_BYTES_RESOURCE_KEY, WeightSlots};

const CTX_LORA_ADAPTER_NAME: &str = "__ctx_loras__";
const DEFAULT_TEXT_ROLE: &str = "text_encoder";

/// Parking waker replacing busy-spin polling in `block_on` (`review-5400-author.md` S4).
struct ThreadWake(Thread);

impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: Future>(fut: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::park(),
        }
    }
}

fn resolve_vram_cap(env: &InvocationEnv<'_>) -> Option<u64> {
    let meta_cap = env.invoke_meta().vram_cap_bytes.filter(|&b| b > 0);
    let res_cap = env
        .weights()
        .resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY)
        .map(|v| *v)
        .filter(|&b| b > 0);
    match (meta_cap, res_cap) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn build_real_budget(
    env: &InvocationEnv<'_>,
    engine: &Engine,
    vram_cap_bytes: Option<u64>,
    steps_hint: usize,
) -> Result<HardwareBudget> {
    let env_grant = env
        .weights()
        .resource::<u64>(VRAM_BUDGET_BYTES_RESOURCE_KEY)
        .map(|v| *v)
        .filter(|&b| b > 0);
    build_budget_with_grant(engine, env_grant, vram_cap_bytes, steps_hint)
}

fn derive_request_id(meta_id: Option<&str>, fallback: u64) -> u64 {
    let Some(raw) = meta_id.map(str::trim).filter(|s| !s.is_empty()) else {
        return fallback.max(1);
    };
    if let Ok(parsed) = raw.parse::<u64>()
        && parsed != 0
    {
        return parsed;
    }
    // Stable FNV-1a 64-bit hash for opaque UUID / string request IDs from Engine/Calcifer.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in raw.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    if h == 0 { 1 } else { h }
}

fn operation_label_from_env(env: &InvocationEnv<'_>) -> Option<(String, String)> {
    let meta = env.invoke_meta();
    match (
        meta.operation_package
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty()),
        meta.operation_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty()),
    ) {
        (Some(pkg), Some(op)) => Some((pkg.to_owned(), op.to_owned())),
        (Some(pkg), None) => Some((pkg.to_owned(), "invoke".to_owned())),
        (None, Some(op)) => Some(("strassen".to_owned(), op.to_owned())),
        (None, None) => {
            let v = meta.variant_name.trim();
            (!v.is_empty()).then(|| (v.to_owned(), "invoke".to_owned()))
        }
    }
}

fn text_output_to_encoded_host(
    role: &str,
    backend_id: &str,
    spec: &TextEncode<'_>,
    out: TextEncodeOutput,
    token_tags: Option<&[u8]>,
) -> AuthorResult<EncodedHostOutput> {
    let hidden = if let Some(bf16_bytes) = out.hidden_states_bf16 {
        HostTensor::from_raw(
            TensorDesc::contiguous(out.shape.clone(), DType::Bf16),
            bf16_bytes,
        )?
    } else {
        HostTensor::from_f32(&out.hidden_states, out.shape.clone())?
    };

    let mask = match out.attention_mask {
        Some(ref mask_bytes) => Some(HostTensor::from_raw(
            TensorDesc::contiguous(vec![1, mask_bytes.len()], DType::U8),
            mask_bytes.clone(),
        )?),
        None => None,
    };

    let pooled = match out.pooled {
        Some(ref pooled_vals) => Some(HostTensor::from_f32(
            pooled_vals,
            vec![1, pooled_vals.len()],
        )?),
        None => None,
    };

    let image_spans = out
        .image_pad_mask
        .as_deref()
        .map(TextMeta::spans_from_image_pad_mask)
        .unwrap_or_default();

    let token_count = out.token_count;
    let mut kinds = Vec::with_capacity(token_count);
    for idx in 0..token_count {
        let is_pad = out
            .attention_mask
            .as_deref()
            .and_then(|m| m.get(idx))
            .is_some_and(|&v| v == 0);
        let is_vision = token_tags
            .and_then(|t| t.get(idx))
            .is_some_and(|&v| v == 0)
            || out
                .image_pad_mask
                .as_deref()
                .and_then(|m| m.get(idx))
                .copied()
                .unwrap_or(false);
        let kind = if is_pad {
            TokenKind::Pad
        } else if is_vision {
            TokenKind::Vision
        } else {
            TokenKind::Text
        };
        kinds.push(kind);
    }

    let meta = TextMeta {
        token_count,
        effective_prompt: spec.text.to_owned(),
        image_spans,
        kinds,
        image_pad_mask: out.image_pad_mask,
        reference_digests: spec.reference_digests(),
        conditioning_digest: spec.conditioning_digest(role, backend_id),
        backend_id: backend_id.to_owned(),
    };

    Ok(EncodedHostOutput {
        hidden,
        layers: Vec::new(),
        mask,
        pooled,
        meta,
    })
}

fn build_text_encode_request(
    spec: &TextEncode<'_>,
    template: Option<&TextEncodeRequest>,
    artifacts: &ArtifactStore,
) -> AuthorResult<TextEncodeRequest> {
    let mut req = match template {
        Some(tpl) => {
            let mut cloned = tpl.clone();
            cloned.prompt = spec.text.to_owned();
            if let Some(max_tok) = spec.max_tokens {
                cloned.max_tokens = max_tok as usize;
            }
            cloned
        }
        None => TextEncodeRequest::new(spec.text, spec.max_tokens.map_or(0, |m| m as usize)),
    };

    req.add_special_tokens = spec.special.add_special;
    req.parse_special = spec.special.parse_special;
    req.fail_on_overflow = spec.overflow == strassen::prelude::Overflow::Fail;
    if spec.drop_prefix > 0 {
        req.drop_idx = spec.drop_prefix as usize;
        req.drop_prefix = None;
    } else {
        req.drop_idx = 0;
    }
    if let Some(pad_to) = spec.pad_to {
        req.pad_multiple = Some(pad_to as usize);
    }

    match spec.template {
        Template::Raw => {
            req.system_prompt = None;
        }
        Template::Chat { system, .. } => {
            if let Some(sys) = system {
                req.system_prompt = Some(sys.to_owned());
            }
        }
    }

    let mut layer_indices = Vec::new();
    let mut saw_final_norm = false;
    let mut saw_pre_final_norm = false;
    for tap in &spec.taps.ordered {
        match tap {
            Tap::FinalNorm => saw_final_norm = true,
            Tap::PreFinalNorm => saw_pre_final_norm = true,
            Tap::BlockOut(i) | Tap::AfterMedia(i) => layer_indices.push(*i as i32),
            Tap::Embedding | Tap::Named(_, _) => {}
        }
    }
    if saw_final_norm {
        req.include_final_norm = true;
        req.pre_final_norm = false;
    } else if saw_pre_final_norm {
        req.pre_final_norm = true;
        req.include_final_norm = false;
    }
    if !layer_indices.is_empty() {
        if !saw_final_norm
            && !saw_pre_final_norm
            && req.max_layer.is_none()
            && layer_indices.iter().all(|&l| l >= 0)
            && let Some(max_idx) = layer_indices.iter().copied().max()
        {
            req.max_layer = Some((max_idx as usize) + 1);
        }
        req.layer_indices = layer_indices;
        req.hf_hidden_state_index = false;
        match spec.taps.pack {
            LayerPack::Concat => {
                req.concat_layers = true;
            }
            LayerPack::Stack => {
                req.concat_layers = false;
            }
            LayerPack::Interleaved => {
                req.concat_layers = true;
                req.packing = Some("gemma_interleaved".into());
            }
        }
    }

    // Resolve ordered reference handles through ArtifactStore preserving exact index order!
    if !spec.media.is_empty() {
        req.return_image_pad_mask = true;
        let mut ref_media = Vec::with_capacity(spec.media.len());
        for media in spec.media {
            match media {
                Media::Image(img) => {
                    let host_img = artifacts.resolve_image(img)?;
                    let rgb = host_img.to_rgb8()?;
                    let mut rgb_entry =
                        TextEncodeRgbImage::validated(host_img.width(), host_img.height(), rgb)
                            .map_err(|e| AuthorError::InvalidOp {
                                op: "Request::encode_text".into(),
                                detail: e.to_string(),
                            })?;
                    rgb_entry.id = Some(img.artifact_id().to_owned());
                    ref_media.push(TextEncodeRefMedia::Image(rgb_entry));
                }
                Media::Video {
                    video,
                    fps,
                    frame_times,
                } => {
                    let (w, h, src_fps, frames_rgb, has_audio) =
                        artifacts.resolve_video_rgb8_frames(video)?;
                    let mut frames = Vec::with_capacity(frames_rgb.len());
                    for rgb in frames_rgb {
                        frames.push(TextEncodeRgbImage::validated(w, h, rgb).map_err(|e| {
                            AuthorError::InvalidOp {
                                op: "Request::encode_text".into(),
                                detail: e.to_string(),
                            }
                        })?);
                    }
                    ref_media.push(TextEncodeRefMedia::Video(TextEncodeVideoClip {
                        frames,
                        has_audio,
                        source_fps: Some(src_fps.as_f64()),
                        sample_fps: f64::from(*fps),
                        temporal_patch: 2,
                        timestamps_sec: (!frame_times.is_empty()).then(|| frame_times.clone()),
                    }));
                }
                Media::Audio(_) => {
                    ref_media.push(TextEncodeRefMedia::Audio);
                }
            }
        }
        req.images.clear();
        req.references = ref_media;
    }

    Ok(req)
}

type SharedSinkState<'a> = (&'a mut dyn RunProgressSink, usize, usize, String);

/// Scoped bridge exposing [`InvocationEnv::text_encoder`] as a role-bound [`TextEncoderRole`]
/// preserving exact ordered references, masks, pooled states, modality tags, visual-encoder
/// progress updates, and image spans (`cr-444` Spec #2, A10).
struct EnvTextEncoderRole<'a, 's, 'm> {
    service: &'a dyn TextEncoderService,
    template: Option<TextEncodeRequest>,
    backend_id: String,
    sink: &'s Mutex<SharedSinkState<'a>>,
    vram_monitor: &'m VramHighWaterMonitor,
}

impl TextEncoderRole for EnvTextEncoderRole<'_, '_, '_> {
    fn backend_id(&self) -> &str {
        &self.backend_id
    }

    fn encode(
        &self,
        role: &str,
        spec: &TextEncode<'_>,
        artifacts: &ArtifactStore,
    ) -> AuthorResult<EncodedHostOutput> {
        self.encode_scoped(role, spec, artifacts, None)
    }

    fn encode_scoped(
        &self,
        role: &str,
        spec: &TextEncode<'_>,
        artifacts: &ArtifactStore,
        parent: Option<&mut strassen::author::session::EncoderParent<'_>>,
    ) -> AuthorResult<EncodedHostOutput> {
        let enc_req = build_text_encode_request(spec, self.template.as_ref(), artifacts)?;
        let sink = self.sink;
        let vram_monitor = self.vram_monitor;
        let mut on_stage = |stage: &str| {
            vram_monitor.sample_now();
            if let Ok(mut guard) = sink.lock() {
                guard.0.on_stage(stage);
                guard.3.clear();
                guard.3.push_str(stage);
            }
        };
        let (out, tags) = self
            .service
            .encode_with_tags_scoped(&enc_req, &mut on_stage, parent)
            .map_err(|e| match e {
                ModelError::Cancelled => AuthorError::Cancelled,
                other => AuthorError::InvalidOp {
                    op: "Request::encode_text".into(),
                    detail: other.to_string(),
                },
            })?;
        text_output_to_encoded_host(role, &self.backend_id, spec, out, Some(&tags))
    }

    fn encode_batch(
        &self,
        role: &str,
        specs: &[TextEncode<'_>],
        artifacts: &ArtifactStore,
    ) -> AuthorResult<Vec<EncodedHostOutput>> {
        self.encode_batch_scoped(role, specs, artifacts, None)
    }

    fn encode_batch_scoped(
        &self,
        role: &str,
        specs: &[TextEncode<'_>],
        artifacts: &ArtifactStore,
        parent: Option<&mut strassen::author::session::EncoderParent<'_>>,
    ) -> AuthorResult<Vec<EncodedHostOutput>> {
        let mut reqs = Vec::with_capacity(specs.len());
        for spec in specs {
            reqs.push(build_text_encode_request(
                spec,
                self.template.as_ref(),
                artifacts,
            )?);
        }
        let outs = self
            .service
            .encode_batch_scoped(&reqs, parent)
            .map_err(|e| match e {
                ModelError::Cancelled => AuthorError::Cancelled,
                other => AuthorError::InvalidOp {
                    op: "Request::encode_texts".into(),
                    detail: other.to_string(),
                },
            })?;
        if outs.len() != specs.len() {
            return Err(AuthorError::InvalidOp {
                op: "Request::encode_texts".into(),
                detail: format!(
                    "text encoder returned {} outputs for {} requests",
                    outs.len(),
                    specs.len()
                ),
            });
        }
        specs
            .iter()
            .zip(outs)
            .map(|(spec, out)| text_output_to_encoded_host(role, &self.backend_id, spec, out, None))
            .collect()
    }
}

/// Default background high-water VRAM polling interval (`S5`, 50 ms).
pub const DEFAULT_VRAM_SAMPLING_INTERVAL_MS: u64 = 50;

/// Request VRAM telemetry (`S5` / `cr-449`). Driver observations are sampled; the static
/// planner peak bound is reported separately (`peak_plan_vram_bytes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct RequestVramTelemetry {
    pub peak_vram_bytes: u64,
    pub peak_plan_vram_bytes: u64,
    pub end_residency_bytes: u64,
    pub total_vram_bytes: u64,
    pub end_resident_pinned_bytes: u64,
    pub vram_cap_bytes: Option<u64>,
    pub sample_source: &'static str,
    pub sample_interval: &'static str,
    pub sampling_interval_ms: u64,
    pub sample_count: u64,
}

/// Lightweight high-water GPU VRAM monitor polling `Engine::mem_info()` (`(used, total)`)
/// at `interval_ms` while a request executes (`S5` / `cr-449`). Spawns no thread on CPU engines.
pub struct VramHighWaterMonitor {
    engine: Arc<Engine>,
    sampling_source: &'static str,
    interval_ms: u64,
    peak_used: Arc<AtomicU64>,
    peak_plan: AtomicU64,
    total_vram: Arc<AtomicU64>,
    samples: Arc<AtomicU64>,
    stop: Arc<(Mutex<bool>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

impl VramHighWaterMonitor {
    /// Start monitoring GPU high-water usage on `engine` every `interval_ms` milliseconds.
    pub fn start(engine: Arc<Engine>, interval_ms: u64) -> Self {
        let interval_ms = interval_ms.max(10);
        let initial = engine.mem_info();
        let sampling_source = if initial.is_none() {
            "none"
        } else if engine.is_cuda() {
            "cuMemGetInfo"
        } else {
            "metal_pool"
        };
        let (init_used, init_total) = initial.unwrap_or((0, 0));
        let peak_used = Arc::new(AtomicU64::new(init_used));
        let total_vram = Arc::new(AtomicU64::new(init_total));
        let samples = Arc::new(AtomicU64::new(u64::from(initial.is_some())));
        let stop = Arc::new((Mutex::new(false), Condvar::new()));

        let thread = if initial.is_some() {
            let eng = Arc::clone(&engine);
            let peak = Arc::clone(&peak_used);
            let total = Arc::clone(&total_vram);
            let count = Arc::clone(&samples);
            let stop_c = Arc::clone(&stop);
            thread::Builder::new()
                .name("strassen-vram-hwm".into())
                .spawn(move || {
                    let dur = Duration::from_millis(interval_ms);
                    let (lock, cvar) = &*stop_c;
                    let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while !*done {
                        let (guard, _) = cvar
                            .wait_timeout(done, dur)
                            .unwrap_or_else(|e| e.into_inner());
                        done = guard;
                        if *done {
                            break;
                        }
                        if let Some((u, t)) = eng.mem_info() {
                            peak.fetch_max(u, Ordering::AcqRel);
                            total.store(t, Ordering::Release);
                            count.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                })
                .ok()
        } else {
            None
        };

        Self {
            engine,
            sampling_source,
            interval_ms: if thread.is_some() { interval_ms } else { 0 },
            peak_used,
            peak_plan: AtomicU64::new(0),
            total_vram,
            samples,
            stop,
            thread,
        }
    }

    /// Take an immediate synchronous sample (e.g. at a stage or step boundary).
    pub fn sample_now(&self) {
        if let Some((u, t)) = self.engine.mem_info() {
            self.peak_used.fetch_max(u, Ordering::AcqRel);
            self.total_vram.store(t, Ordering::Release);
            self.samples.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record a planner peak VRAM bound separately from observed driver VRAM.
    pub fn record_plan_peak(&self, bytes: u64) {
        self.peak_plan.fetch_max(bytes, Ordering::AcqRel);
    }

    /// Stop background sampling, take one final end-of-request sample, and return telemetry.
    pub fn finish(
        mut self,
        end_resident_pinned_bytes: u64,
        vram_cap_bytes: Option<u64>,
    ) -> RequestVramTelemetry {
        self.stop_worker();
        self.snapshot(end_resident_pinned_bytes, vram_cap_bytes)
    }

    pub(crate) fn snapshot(
        &self,
        end_resident_pinned_bytes: u64,
        vram_cap_bytes: Option<u64>,
    ) -> RequestVramTelemetry {
        let (end_used_bytes, end_total) = self.engine.mem_info().unwrap_or((0, 0));
        if end_total > 0 {
            self.peak_used.fetch_max(end_used_bytes, Ordering::AcqRel);
            self.total_vram.store(end_total, Ordering::Release);
            self.samples.fetch_add(1, Ordering::Relaxed);
        }
        RequestVramTelemetry {
            peak_vram_bytes: self.peak_used.load(Ordering::Acquire),
            peak_plan_vram_bytes: self.peak_plan.load(Ordering::Acquire),
            end_residency_bytes: end_used_bytes,
            total_vram_bytes: self.total_vram.load(Ordering::Acquire),
            end_resident_pinned_bytes,
            vram_cap_bytes,
            sample_source: self.sampling_source,
            sample_interval: "request_start,pre_settle,post_settle",
            sampling_interval_ms: self.interval_ms,
            sample_count: self.samples.load(Ordering::Acquire),
        }
    }

    fn stop_worker(&mut self) {
        let (lock, cvar) = &*self.stop;
        if let Ok(mut done) = lock.lock() {
            *done = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for VramHighWaterMonitor {
    fn drop(&mut self) {
        self.stop_worker();
    }
}

struct RequestCollectedMeta {
    output_meta: BTreeMap<String, serde_json::Value>,
    video_meta: BTreeMap<String, serde_json::Value>,
    model_override: Option<String>,
    warnings: Vec<serde_json::Value>,
    sidecars: Vec<SidecarArtifactSpec>,
}

/// RAII cleanup guard (`S3`) removing every artifact registered in `ArtifactStore` during one
/// request upon normal completion, error, cancellation, or unwind.
struct ArtifactCleanupGuard {
    store: Arc<Mutex<ArtifactStore>>,
    baseline_ids: BTreeSet<String>,
}

impl ArtifactCleanupGuard {
    fn arm(store: Arc<Mutex<ArtifactStore>>) -> Self {
        let baseline_ids = store
            .lock()
            .map(|s| s.snapshot_ids())
            .unwrap_or_default();
        Self {
            store,
            baseline_ids,
        }
    }
}

impl Drop for ArtifactCleanupGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.store.lock() {
            let current = guard.snapshot_ids();
            for id in current.difference(&self.baseline_ids) {
                guard.remove(id);
            }
        }
    }
}

fn image_format_from_media_type(media_type: &str) -> ImageFormat {
    match media_type {
        "image/webp" => ImageFormat::Webp,
        "image/jpeg" | "image/jpg" => ImageFormat::Jpeg,
        _ => ImageFormat::Png,
    }
}

/// Host-owned execution session powering pure `#[entrypoint]` packages (`cr-434` / `cr-444` /
/// `Owner decision 2026-12-22`).
///
/// Composes [`ExecHostCore`] together with an invocation [`ArtifactStore`], text-encoder role
/// bridges, and a `varena::HookPriority::WarmCache` reclaim hook so models run end-to-end through
/// [`Request<'r>`].
///
/// Field drop order is load-bearing: `_reclaim_guard` MUST drop BEFORE `core` so the
/// `varena` WarmCache hook unregisters before `AuthorSession` tears down, and `engine` stays
/// alive through teardown.
pub struct HostAuthorSession {
    _reclaim_guard: WarmCacheReclaimGuard,
    core: ExecHostCore,
    last_executed_kernels: BTreeSet<String>,
    last_request_spec: RequestSpec,
    last_vram_telemetry: RequestVramTelemetry,
    last_request_id: Option<String>,
    artifacts: Arc<Mutex<ArtifactStore>>,
    text_encoder_roles: BTreeSet<String>,
    custom_text_roles: BTreeMap<String, Arc<dyn TextEncoderRole>>,
    native_text_encoders: BTreeMap<String, MountedNativeLlm>,
    role_adapters: BTreeMap<String, Vec<String>>,
    next_request_id: u64,
    text_encode_template: Option<TextEncodeRequest>,
    text_backend_id: String,
    /// Each slot of the plan with what it was mounted from.
    mounted: BTreeMap<String, Option<String>>,
}

impl HostAuthorSession {
    fn from_core(core: ExecHostCore, spec: RequestSpec) -> Self {
        let reclaim_guard = core.register_reclaim_hook("host_author_session");
        let mut text_encoder_roles = BTreeSet::new();
        text_encoder_roles.insert(DEFAULT_TEXT_ROLE.to_owned());
        Self {
            _reclaim_guard: reclaim_guard,
            core,
            last_executed_kernels: BTreeSet::new(),
            last_request_spec: spec,
            last_vram_telemetry: RequestVramTelemetry::default(),
            last_request_id: None,
            artifacts: Arc::new(Mutex::new(ArtifactStore::new())),
            text_encoder_roles,
            custom_text_roles: BTreeMap::new(),
            native_text_encoders: BTreeMap::new(),
            role_adapters: BTreeMap::new(),
            next_request_id: 1,
            text_encode_template: None,
            text_backend_id: "run-ctx-text-encoder".to_owned(),
            mounted: BTreeMap::new(),
        }
    }

    /// Open a live CUDA-backed [`HostAuthorSession`] from `env` and `store`.
    pub fn open(env: &InvocationEnv<'_>, store: Arc<CheckpointWeightStore>) -> Result<Self> {
        Self::open_inner(env, store, true)
    }

    /// Open a CPU-backed [`HostAuthorSession`] for CPU-only workflow packages (e.g. orchestrators
    /// spawning typed GPU children via `req.spawn`) and unit tests.
    pub fn open_cpu(engine: Arc<Engine>, store: Arc<CheckpointWeightStore>) -> Result<Self> {
        Self::open_for_cpu_test(engine, None, store)
    }

    /// Open a CPU-backed [`HostAuthorSession`] for deterministic in-memory unit tests in model
    /// crates (production entrypoints MUST call [`Self::open`] / [`Self::open_for_session`]).
    #[doc(hidden)]
    pub fn open_for_cpu_test(
        engine: Arc<Engine>,
        vram_cap_bytes: Option<u64>,
        store: Arc<CheckpointWeightStore>,
    ) -> Result<Self> {
        let cap = vram_cap_bytes.filter(|&b| b > 0);
        let usable = cap.unwrap_or(CPU_TEST_DEFAULT_BUDGET_BYTES);
        let budget = HardwareBudget {
            usable_vram_bytes: usable,
            vram_cap_bytes: cap,
            steps: 1,
        };
        let spec = initial_request_spec("strassen", "cpu_test", budget);
        let core = ExecHostCore::open_with_store(
            engine,
            false,
            cap,
            false,
            None,
            spec.clone(),
            store,
            None,
            true,
            None,
        )?;
        Ok(Self::from_core(core, spec))
    }

    /// Open a live CUDA-backed [`HostAuthorSession`] directly from `(engine, vram_cap_bytes, store)`
    /// for warm host session caching.
    pub fn open_for_engine(
        engine: Arc<Engine>,
        vram_cap_bytes: Option<u64>,
        store: Arc<CheckpointWeightStore>,
    ) -> Result<Self> {
        let cap = vram_cap_bytes.filter(|&b| b > 0);
        let budget = build_engine_budget(&engine, cap, 1)?;
        let spec = initial_request_spec("strassen", "session", budget);
        let core = ExecHostCore::open_with_store(
            engine,
            true,
            cap,
            true,
            None,
            spec.clone(),
            store,
            None,
            true,
            None,
        )?;
        Ok(Self::from_core(core, spec))
    }

    /// Open a live CUDA-backed [`HostAuthorSession`] from `(engine, weights, store)` reading
    /// VRAM cap/budget resources from `weights`.
    pub fn open_for_session(
        engine: Arc<Engine>,
        weights: &WeightSlots,
        store: Arc<CheckpointWeightStore>,
    ) -> Result<Self> {
        let cap = weights
            .resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY)
            .map(|v| *v)
            .filter(|&b| b > 0);
        Self::open_for_engine(engine, cap, store)
    }

    /// Borrow the owning [`Engine`].
    #[inline]
    pub fn engine(&self) -> &Arc<Engine> {
        self.core.engine()
    }

    /// Unique non-marker kernel IDs executed across plans during the most recent request.
    pub fn executed_kernels(&self) -> BTreeSet<String> {
        self.last_executed_kernels.clone()
    }

    /// Last settled residency, including scratch, staging, and cached device tensors
    /// (lock-free atomic view).
    #[inline]
    pub fn resident_gpu_bytes(&self) -> u64 {
        self.core.resident_gpu_bytes()
    }

    /// Resident pinned GPU weight bytes currently held by this session (lock-free atomic view).
    #[inline]
    pub fn resident_pinned_bytes(&self) -> u64 {
        self.core.resident_pinned_bytes()
    }

    /// Whether it keeps anything in the computer's RAM besides the GPU (cr-514): the state of earlier
    /// chats moved off a full card, the experts of a mixture, a LoRA, or the weights one was worked into.
    pub fn keeps_host_ram(&self) -> bool {
        self.core.keeps_host_ram()
    }

    /// True if this session currently holds resident pinned weights on the GPU.
    #[inline]
    pub fn has_resident_gpu_weights(&self) -> bool {
        self.core.has_resident_gpu_weights()
    }

    /// Take the most recent request's VRAM telemetry when it matches `request_id`.
    pub fn take_vram_telemetry_for_request(
        &mut self,
        request_id: &str,
    ) -> Option<(RequestVramTelemetry, Option<u64>)> {
        if self.last_request_id.as_deref() != Some(request_id) {
            return None;
        }
        self.last_request_id = None;
        let pinned_up = {
            let sess = self.core.session.lock().unwrap_or_else(|e| e.into_inner());
            Some(sess.backend().stats().pinned_bytes_uploaded_last_run)
        };
        Some((self.last_vram_telemetry, pinned_up))
    }

    /// Whether this session currently holds any resident GPU weights or arena allocations.
    pub fn has_mapped_gpu_weights(&self) -> bool {
        self.core.has_mapped_gpu_weights()
    }

    /// Evict cached reusable LLM prefixes scoped to `project` while preserving other projects'
    /// prefixes and warm model weights.
    pub fn forget_project(&mut self, project: &str) -> usize {
        self.core.forget_project(project)
    }

    /// Release ephemeral GPU scratch buffers while preserving warm pinned weights (safe on
    /// cancel/failure and Tier-2 preemption yields).
    pub fn release_scratch(&mut self) {
        self.core.release_scratch();
    }

    /// Demote all resident GPU weights & ephemeral buffers to host RAM (releasing pinned
    /// `DeviceBuf`s, CUDA arena and captured graphs, and flushing pending `PersistentPool`
    /// fences).
    pub fn demote_to_host(&mut self) {
        self.core.demote();
    }

    /// Alias of [`Self::demote_to_host`] for warm-session eviction hooks.
    pub fn demote(&mut self) {
        self.core.demote();
    }

    /// Attach or clear a shared [`strassen::LiveVramCapController`] on this session.
    pub fn set_vram_cap_controller(
        &mut self,
        controller: Option<Arc<strassen::LiveVramCapController>>,
    ) {
        self.core.set_vram_cap_controller(controller);
    }

    /// Immediately apply a live VRAM cap change while idle, returning
    /// `(actual_vram_bytes, invalidated_graphs)`.
    pub fn apply_live_vram_cap(&mut self, cap_bytes: Option<u64>) -> (u64, u64) {
        self.core.apply_live_vram_cap(cap_bytes)
    }

    /// Synchronize any pending or sibling-committed live VRAM cap onto this session.
    pub fn apply_pending_live_vram_cap(&mut self) -> bool {
        self.core.apply_pending_live_vram_cap()
    }

    /// Current live software VRAM cap configured on this session (`None` when uncapped).
    pub fn applied_vram_cap_bytes(&self) -> Option<u64> {
        self.core.applied_vram_cap_bytes()
    }

    /// Execute a declarative [`EntrypointMountPlan`] against `weights`, mounting checkpoints,
    /// unified `AutoencoderKLFlux2` VAEs, and native `strassen-llm` text encoders into this
    /// session's single shared [`CheckpointWeightStore`].
    ///
    /// On a session that's in use already it mounts only the slots that `weights` have from another checkpoint, or that were
    /// missing so far, and leaves the others on the GPU.
    pub fn mount_plan(&mut self, weights: &WeightSlots, plan: &EntrypointMountPlan) -> Result<()> {
        let mut missing = Vec::new();
        for slot in &plan.slots {
            let from = slot.source(weights)?;
            if !self.mounted.get(&slot.slot_name).is_some_and(|held| from.is_none() || *held == from) {
                missing.push((slot, from));
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        if !plan.default_slot.is_empty() {
            self.core.default_slot = plan.default_slot.clone();
        }
        for (slot, from) in &missing {
            // It counts as mounted once all of them are: what an error leaves half done is made anew.
            self.mounted.remove(&slot.slot_name);
            if from.is_some() {
                self.core.store.unmount(&slot.slot_name);
            }
            match &slot.kind {
                SlotMountKind::CheckpointComponent {
                    align_dense_float_to,
                    key_filter,
                    validate_config_json,
                    extract_slot_config,
                    ..
                } => {
                    let Some((ckpt, comp_name)) =
                        crate::entrypoint_pkg::resolve_checkpoint_component_slot(weights, slot)?
                    else {
                        continue;
                    };
                    let comp = ckpt.header().component(&comp_name).ok_or_else(|| {
                        ModelError::Weights(format!(
                            "component `{comp_name}` missing in slot `{}`",
                            slot.slot_name
                        ))
                    })?;
                    let cfg_json = match extract_slot_config {
                        Some(f) => f(&ckpt, &comp_name)?,
                        None => serde_json::to_value(&comp.config).map_err(|e| {
                            ModelError::Weights(format!(
                                "slot `{}` config json failed: {e}",
                                slot.slot_name
                            ))
                        })?,
                    };
                    if let Some(validate) = validate_config_json {
                        validate(&cfg_json)?;
                    }
                    let mut mount =
                        CheckpointMount::new(&slot.slot_name, Arc::clone(&ckpt), &comp_name);
                    if let Some(filter) = *key_filter {
                        mount = mount.with_key_filter(filter);
                    }
                    self.core.store.mount(mount).map_err(map_author_error)?;
                    if let Some(target_fn) = *align_dense_float_to {
                        let filter = *key_filter;
                        for meta in &comp.tensors {
                            if !matches!(meta.body, tensorfs::format::Body::Data(_))
                                || !matches!(
                                    meta.dtype,
                                    tensorfs::format::Dtype::F32
                                        | tensorfs::format::Dtype::F16
                                        | tensorfs::format::Dtype::BF16
                                )
                                || !filter.is_none_or(|f| f(&meta.key))
                            {
                                continue;
                            }
                            let target_dt = target_fn(&meta.key);
                            if !matches!(target_dt, DType::Bf16 | DType::Fp16 | DType::F32) {
                                return Err(ModelError::Weights(format!(
                                    "slot `{}` unsupported align_dense_float_to dtype {target_dt} for `{}`",
                                    slot.slot_name, meta.key
                                )));
                            }
                        }
                        crate::weights::align_checkpoint_tensors_on_store(
                            &self.core.store,
                            &slot.slot_name,
                            &ckpt,
                            &comp_name,
                            |meta| {
                                if !filter.is_none_or(|f| f(&meta.key)) {
                                    return None;
                                }
                                if !matches!(
                                    meta.dtype,
                                    tensorfs::format::Dtype::F32
                                        | tensorfs::format::Dtype::F16
                                        | tensorfs::format::Dtype::BF16
                                ) {
                                    return None;
                                }
                                let desired = match target_fn(&meta.key) {
                                    DType::Bf16 => tensorfs::format::Dtype::BF16,
                                    DType::Fp16 => tensorfs::format::Dtype::F16,
                                    DType::F32 => tensorfs::format::Dtype::F32,
                                    _ => return None,
                                };
                                (meta.dtype != desired).then_some(desired)
                            },
                        )?;
                    }
                    self.core.declared_roles.insert(slot.slot_name.clone());
                    self.core.slot_configs.insert(slot.slot_name.clone(), cfg_json);
                }
                SlotMountKind::NativeTextEncoder {
                    max_layers,
                    fallback_template,
                } => {
                    let mut mounted_info: Option<MountedNativeLlm> = None;
                    if let Some(ckpt) = slot.bound_checkpoint(weights) {
                        if !ckpt.header().is_v2() {
                            return Err(ModelError::Weights(
                                tensorfs::format::V2_REQUIRED_ERROR.to_owned(),
                            ));
                        }
                        let comp = weights.component_name(&slot.weight_slot);
                        if inspect_cozytensors_te_arch(ckpt, comp)
                            .is_ok_and(|probe| probe.is_registered())
                        {
                            let m = self.mount_native_text_encoder_checkpoint(
                                &slot.slot_name,
                                Arc::clone(ckpt),
                                comp,
                            )?;
                            mounted_info = Some(m);
                        }
                    }
                    if mounted_info.is_none() {
                        for (_, ckpt) in weights.checkpoints() {
                            if ckpt.header().component("text_encoder").is_some() {
                                if !ckpt.header().is_v2() {
                                    return Err(ModelError::Weights(
                                        tensorfs::format::V2_REQUIRED_ERROR.to_owned(),
                                    ));
                                }
                                if inspect_cozytensors_te_arch(ckpt, Some("text_encoder"))
                                    .is_ok_and(|probe| probe.is_registered())
                                {
                                    let m = self.mount_native_text_encoder_checkpoint(
                                        &slot.slot_name,
                                        Arc::clone(ckpt),
                                        Some("text_encoder"),
                                    )?;
                                    mounted_info = Some(m);
                                    break;
                                }
                            }
                        }
                    }
                    if let Some(mounted) = mounted_info {
                        if let Some(max_l) = *max_layers {
                            self.core.slot_configs.insert(
                                slot.slot_name.clone(),
                                mounted.config_json_for_depth(max_l),
                            );
                        }
                    } else if let Some(tpl_fn) = fallback_template {
                        self.text_encode_template = Some(tpl_fn());
                        self.core.declared_roles.insert(slot.slot_name.clone());
                    } else if slot.required {
                        return Err(ModelError::Weights(format!(
                            "missing required native text encoder slot `{}`",
                            slot.slot_name
                        )));
                    }
                }
                SlotMountKind::Custom { mount } => {
                    mount(
                        &self.core.engine,
                        &self.core.store,
                        weights,
                        &mut self.core.slot_configs,
                        &mut self.core.session_resources,
                    )?;
                    self.core.declared_roles.insert(slot.slot_name.clone());
                }
                SlotMountKind::NativeLlm => {
                    let ckpt_and_comp = weights
                        .checkpoint_and_component_by_leaf(&slot.weight_slot)
                        .or_else(|| {
                            slot.fallback_weight_slots
                                .iter()
                                .find_map(|s| weights.checkpoint_and_component_by_leaf(s))
                        });
                    let Some((ckpt, comp)) = ckpt_and_comp else {
                        if slot.required {
                            return Err(ModelError::Weights(format!(
                                "missing required native LLM checkpoint slot `{}`",
                                slot.weight_slot
                            )));
                        }
                        continue;
                    };
                    self.core
                        .mount_native_llm_slot(&slot.slot_name, ckpt, comp, false)?;
                }
            }
        }
        for (role, cfg) in &plan.extra_slot_configs {
            self.core.declared_roles.insert(role.clone());
            self.core.slot_configs.insert(role.clone(), cfg.clone());
        }
        for (key, res) in &plan.extra_resources {
            self.core
                .session_resources
                .insert(key.clone(), Arc::clone(res));
        }
        if let Some(ref tpl) = plan.text_encode_template {
            self.text_encode_template = Some(tpl.clone());
        }
        for role in &plan.declared_roles {
            self.core.declared_roles.insert(role.clone());
        }
        self.core.rebind_weights();
        self.mounted.extend(missing.into_iter().map(|(slot, from)| (slot.slot_name.clone(), from)));
        Ok(())
    }

    fn open_inner(
        env: &InvocationEnv<'_>,
        store: Arc<CheckpointWeightStore>,
        require_cuda: bool,
    ) -> Result<Self> {
        let engine = Arc::clone(env.engine());
        let vram_cap_bytes = resolve_vram_cap(env);
        let budget = build_real_budget(env, &engine, vram_cap_bytes, 1)?;
        let request_id = derive_request_id(env.invoke_meta().request_id.as_deref(), 1);
        let mut spec =
            RequestSpec::new(request_id, OperationId::new("strassen", "session"), budget)
                .with_cancel_token(env.cancel_token());
        if let Some(ref raw_id) = env.invoke_meta().request_id {
            spec = spec.with_engine_request_id(raw_id.clone());
        }
        if let Some((pkg, op)) = operation_label_from_env(env) {
            spec = spec.with_operation_label(pkg, op);
        }
        let core = ExecHostCore::open_with_store(
            engine,
            true,
            vram_cap_bytes,
            require_cuda,
            env.process_group().cloned(),
            spec.clone(),
            store,
            None,
            false,
            None,
        )?;
        let mut host = Self::from_core(core, spec);
        host.core.active_lora_fp = None;
        let _ = host.sync_env_loras(env)?;
        let _ = host.try_mount_native_text_encoder_from_env(env, DEFAULT_TEXT_ROLE);
        Ok(host)
    }

    /// Borrow the underlying [`CheckpointWeightStore`].
    #[inline]
    pub fn store(&self) -> &Arc<CheckpointWeightStore> {
        self.core.store()
    }

    /// Borrow the host-owned [`ArtifactStore`] for staging input artifacts and reading outputs.
    #[inline]
    pub fn artifact_store(&self) -> &Arc<Mutex<ArtifactStore>> {
        &self.artifacts
    }

    /// Configure the default weight slot name used by `Ops<'g>` recordings inside [`Self::run_request`].
    pub fn with_default_slot(mut self, slot: impl Into<String>) -> Self {
        self.core.default_slot = slot.into();
        self
    }

    /// Update the default weight slot name used by `Ops<'g>` recordings inside [`Self::run_request`].
    pub fn set_default_slot(&mut self, slot: impl Into<String>) {
        self.core.default_slot = slot.into();
    }

    /// Bind an additional text-encoder role name to `InvocationEnv::text_encoder()`.
    pub fn with_text_encoder_role_name(mut self, role: impl Into<String>) -> Self {
        let role = role.into();
        self.core.declared_roles.insert(role.clone());
        self.text_encoder_roles.insert(role);
        self
    }

    /// Remove `role` from the `InvocationEnv::text_encoder()` bridge so `req.encode_text(role, ...)`
    /// executes natively on-device via the linked `strassen::llm::prelude::Lm` (e.g. `qwen3_vl`).
    pub fn without_text_encoder_role(mut self, role: &str) -> Self {
        self.text_encoder_roles.remove(role);
        self
    }

    /// Bind a custom [`TextEncoderRole`] implementation for `role`.
    pub fn with_custom_text_role<E: TextEncoderRole + 'static>(
        mut self,
        role: impl Into<String>,
        encoder: E,
    ) -> Self {
        let role = role.into();
        self.core.declared_roles.insert(role.clone());
        self.custom_text_roles.insert(role, Arc::new(encoder));
        self
    }

    /// Mount a TensorFS `.cozytensors` text-encoder checkpoint (`Qwen3`, `Qwen3-VL`, or `Qwen3.5`)
    /// directly onto `role` inside this session's [`CheckpointWeightStore`].
    pub fn mount_native_text_encoder_checkpoint(
        &mut self,
        role: impl Into<String>,
        checkpoint: Arc<tensorfs::store::Checkpoint>,
        component: Option<&str>,
    ) -> Result<MountedNativeLlm> {
        let role = role.into();
        let mounted =
            mount_cozytensors_llm_into_store(&self.core.store, &role, &checkpoint, component, true)?;
        self.register_mounted_native_text_encoder(role, mounted.clone());
        Ok(mounted)
    }

    fn register_mounted_native_text_encoder(&mut self, role: String, mounted: MountedNativeLlm) {
        self.core.declared_roles.insert(role.clone());
        self.text_encoder_roles.remove(&role);
        self.custom_text_roles.remove(&role);
        self.core
            .slot_configs
            .insert(role.clone(), mounted.config_json.clone());
        self.core
            .tokenizers
            .insert(role.clone(), mounted.tokenizer.clone());
        self.native_text_encoders.insert(role, mounted);
        self.text_backend_id = "strassen-llm".to_owned();
        self.core.rebind_weights();
    }

    /// Inspect `weights` for a bound TensorFS `cozytensors/2` text-encoder checkpoint on `role`
    /// (or by leaf name / embedded `"text_encoder"` component) and mount it natively when it uses
    /// a qualified `strassen-llm` architecture.
    pub fn try_mount_native_text_encoder_from_weights(
        &mut self,
        weights: &WeightSlots,
        role: &str,
    ) -> Result<Option<MountedNativeLlm>> {
        if let Some(ck) = weights
            .checkpoint(role)
            .or_else(|| weights.checkpoint_by_leaf(role))
        {
            let comp = weights.component_name(role);
            if inspect_cozytensors_te_arch(ck, comp).is_ok_and(|probe| probe.is_registered()) {
                let mounted =
                    self.mount_native_text_encoder_checkpoint(role, Arc::clone(ck), comp)?;
                return Ok(Some(mounted));
            }
        }
        for (_, ck) in weights.checkpoints() {
            if ck.header().component("text_encoder").is_some()
                && inspect_cozytensors_te_arch(ck, Some("text_encoder"))
                    .is_ok_and(|probe| probe.is_registered())
            {
                let mounted = self.mount_native_text_encoder_checkpoint(
                    role,
                    Arc::clone(ck),
                    Some("text_encoder"),
                )?;
                return Ok(Some(mounted));
            }
        }
        Ok(None)
    }

    /// Inspect `env.weights()` for a bound text-encoder checkpoint and mount it natively onto
    /// `role` when qualified.
    pub fn try_mount_native_text_encoder_from_env(
        &mut self,
        env: &InvocationEnv<'_>,
        role: &str,
    ) -> Result<Option<MountedNativeLlm>> {
        self.try_mount_native_text_encoder_from_weights(env.weights(), role)
    }

    /// True if `role` is bound to a mounted native on-device `strassen-llm` text encoder.
    #[inline]
    pub fn has_native_text_encoder(&self, role: &str) -> bool {
        self.native_text_encoders.contains_key(role)
    }

    /// Inspect metadata for a mounted native on-device `strassen-llm` text encoder on `role`.
    #[inline]
    pub fn native_text_encoder(&self, role: &str) -> Option<&MountedNativeLlm> {
        self.native_text_encoders.get(role)
    }

    /// Set the canonical backend identity recorded in [`TextMeta::backend_id`] and conditioning
    /// cache digests (e.g. `"strassen-llm"`, `"clip-text"`).
    pub fn with_text_backend_id(mut self, backend_id: impl Into<String>) -> Self {
        self.text_backend_id = backend_id.into();
        self
    }

    /// Bind a typed slot configuration returned by `req.config::<C>(role)?`.
    pub fn with_slot_config<C: Serialize>(
        mut self,
        role: impl Into<String>,
        cfg: &C,
    ) -> Result<Self> {
        let val = serde_json::to_value(cfg)
            .map_err(|e| ModelError::InvalidInput(format!("slot config serialize failed: {e}")))?;
        let role = role.into();
        self.core.declared_roles.insert(role.clone());
        self.core.slot_configs.insert(role, val);
        Ok(self)
    }

    /// Bind a [`Tokenizer`] returned by `req.tokenizer(role)?` and `req.tokenize(role, ...)`.
    pub fn with_tokenizer(mut self, role: impl Into<String>, tokenizer: Tokenizer) -> Self {
        let role = role.into();
        self.core.declared_roles.insert(role.clone());
        self.core.tokenizers.insert(role, tokenizer);
        self
    }

    /// Declare an active slot role so `req.has_role(role)` returns `true`.
    pub fn with_declared_role(mut self, role: impl Into<String>) -> Self {
        self.core.declared_roles.insert(role.into());
        self
    }

    /// Declare adapter names available on `role` for `req.adapter_set(role, names)?`.
    pub fn with_role_adapters(
        mut self,
        role: impl Into<String>,
        names: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        let role = role.into();
        self.core.declared_roles.insert(role.clone());
        self.role_adapters
            .insert(role, names.into_iter().map(Into::into).collect());
        self
    }

    /// Configure an optional [`TextEncodeRequest`] template merged with [`TextEncode`] calls.
    pub fn with_text_encode_template(mut self, template: TextEncodeRequest) -> Self {
        self.text_encode_template = Some(template);
        self
    }

    /// Update or clear the [`TextEncodeRequest`] template merged with [`TextEncode`] calls.
    pub fn set_text_encode_template(&mut self, template: Option<TextEncodeRequest>) {
        self.text_encode_template = template;
    }

    /// Replace all active adapter overlays on this session's weight store.
    pub fn set_adapters(&mut self, overlay: impl Into<AdapterOverlay>) -> Result<u64> {
        self.core.set_adapters(overlay)
    }

    /// Atomically replace the entire named adapter stack on this session's weight store.
    /// If validation fails, the previous stack stays.
    pub fn set_adapter_stack(&mut self, stack: Vec<(String, AdapterOverlay)>) -> Result<u64> {
        self.core.set_adapter_stack(stack)
    }

    /// Atomically replace the named adapter stack together with optional dim-0 slice overrides on a
    /// companion slot (e.g. Fun-Acc PDD heads).
    pub fn set_adapter_stack_with_dim0_slices(
        &mut self,
        stack: Vec<(String, AdapterOverlay)>,
        slot_slices: Option<(&str, &str, Option<&HostTensor>)>,
    ) -> Result<u64> {
        self.core
            .set_adapter_stack_with_dim0_slices(stack, slot_slices)
    }

    /// Push or update a named adapter overlay on this session's weight store.
    pub fn push_adapter(
        &mut self,
        name: impl Into<String>,
        overlay: impl Into<AdapterOverlay>,
    ) -> Result<u64> {
        self.core.push_adapter(name, overlay)
    }

    /// Remove a named adapter overlay from this session's weight store.
    pub fn remove_adapter(&mut self, name: &str) -> Result<(bool, u64)> {
        self.core.remove_adapter(name)
    }

    /// Clear all active adapter overlays, reset cached baked LoRA entries for this store, and
    /// invalidate backend weight bindings.
    pub fn clear_adapters(&mut self) -> u64 {
        self.core.clear_adapters()
    }

    /// Bind a raw JSON slot config returned by `req.config::<C>(role)?`.
    pub fn with_slot_config_json(
        mut self,
        role: impl Into<String>,
        cfg: serde_json::Value,
    ) -> Self {
        self.set_slot_config_json(role, cfg);
        self
    }

    /// Insert or update a raw JSON slot config returned by `req.config::<C>(role)?`.
    pub fn set_slot_config_json(&mut self, role: impl Into<String>, cfg: serde_json::Value) {
        let role = role.into();
        self.core.declared_roles.insert(role.clone());
        self.core.slot_configs.insert(role, cfg);
    }

    /// Execute an `#[entrypoint]` end-to-end with host-managed staged media binding, RAII
    /// artifact cleanup (`S3`), attention-precision forwarding (`S4`), high-water peak VRAM
    /// telemetry (`S5`), output artifact extraction, and structured output metadata returned
    /// directly in [`ExecOutcome`].
    #[allow(clippy::too_many_arguments)]
    pub fn run_entrypoint(
        &mut self,
        env: &mut InvocationEnv<'_>,
        registry: &OperationRegistry,
        package: &str,
        entrypoint: &str,
        expected_schema_hash: Option<u64>,
        hints: &EntrypointPrepareHints,
        dense_attention: strassen::prelude::DenseAttention,
    ) -> Result<ExecOutcome<serde_json::Value>> {
        let empty = BTreeMap::new();
        self.run_entrypoint_with_resources(
            env,
            registry,
            package,
            entrypoint,
            expected_schema_hash,
            hints,
            dense_attention,
            &empty,
        )
    }

    /// Like [`Self::run_entrypoint`], also exposing request-scoped immutable host resources (such
    /// as custom adapter heads/tables) via `req.host_resource::<T>(key)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_entrypoint_with_resources(
        &mut self,
        env: &mut InvocationEnv<'_>,
        registry: &OperationRegistry,
        package: &str,
        entrypoint: &str,
        expected_schema_hash: Option<u64>,
        hints: &EntrypointPrepareHints,
        dense_attention: strassen::prelude::DenseAttention,
        extra_resources: &BTreeMap<String, Arc<dyn Any + Send + Sync>>,
    ) -> Result<ExecOutcome<serde_json::Value>> {
        // Reset per-request telemetry at entrypoint entry so media staging errors or early cancels
        // never expose a prior request's stale VRAM telemetry.
        self.last_request_id = None;
        self.last_vram_telemetry = RequestVramTelemetry::default();

        let _artifact_cleanup = ArtifactCleanupGuard::arm(Arc::clone(&self.artifacts));

        // 1. Stage declared reference / input images & timestamped videos into ArtifactStore ONCE
        //    under their exact IDs (preserving RGBA alpha when unresized; cleaned up automatically
        //    by `_artifact_cleanup` on drop).
        let default_vision_fps = self.core.default_vision_fps();
        self.artifacts.lock().unwrap_or_else(|e| e.into_inner()).set_folder(env.work_dir().map(Path::to_path_buf));
        stage_entrypoint_media_into_store(
            &self.artifacts,
            &hints.staged_media,
            &hints.staged_media_digests,
            hints.staged_image_max_edge,
            &hints.staged_videos,
            default_vision_fps,
            env.cancellation(),
        )?;

        // 2. Seed structured output metadata directly from prepared hints.
        let mut meta = hints.output_meta.clone();
        let max_output_bytes = env.max_output_bytes();

        // 3. Dispatch registered #[entrypoint] through OperationRegistry with per-request configs,
        //    typed prepared resources (`req.prepared::<T>()`), host resources, and zero-reparse
        //    typed input dispatch (`cr-455`) when `hints.decoded_input` is populated.
        let mut merged_resources = hints.prepared_resources.clone();
        for (k, v) in extra_resources {
            merged_resources.insert(k.clone(), Arc::clone(v));
        }
        let decoded_input = hints.take_decoded_input();
        let token = self
            .core
            .session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .dispatch_token();
        let (raw_output, req_meta, peak_vram_bytes) = self.run_request_configured(
            env,
            hints.steps_hint.max(1),
            dense_attention,
            meta.text_output_field.as_deref(),
            &hints.resolved_slot_configs,
            &merged_resources,
            &(
                registry,
                token,
                package,
                entrypoint,
                expected_schema_hash,
                &hints.payload,
            ),
            move |req, (reg, tok, pkg, op, hash, body)| match decoded_input {
                Some(decoded) => reg.dispatch_decoded(tok, pkg, op, *hash, req, decoded),
                None => reg.dispatch(tok, pkg, op, *hash, req, (*body).clone()),
            },
        )?;

        // 4. Merge output metadata, video metadata, warnings, and peak VRAM into ExecOutcome.
        meta.peak_vram_bytes = meta.peak_vram_bytes.max(peak_vram_bytes);
        for (k, v) in req_meta.output_meta {
            meta.extra_doc_fields.insert(k, v);
        }
        for (k, v) in req_meta.video_meta {
            if k == "audio_sample_rate"
                && let Some(sr) = v.as_u64()
            {
                meta.audio_sample_rate = sr as u32;
            }
            meta.video_fields.insert(k, v);
        }
        if let Some(model_ov) = req_meta.model_override {
            meta.model_override = Some(model_ov);
        }
        meta.warnings.extend(req_meta.warnings);

        let mut outcome = ExecOutcome::new(raw_output, meta, peak_vram_bytes);
        for sidecar in req_meta.sidecars {
            outcome.emitted_sidecars.push(EmittedSidecar {
                output_id: sidecar.output_id,
                ref_name: sidecar.ref_name,
                spool_filename: sidecar.spool_filename,
                kind: sidecar.kind,
                media_type: sidecar.media_type,
                bytes: sidecar.bytes,
                extra_fields: sidecar.extra_fields,
            });
        }

        // 5. Extract emitted Video or Image / Images / Vec<Image> artifacts from ArtifactStore
        //    into ExecOutcome BEFORE `_artifact_cleanup` drops and removes all request-scoped entries.
        //    IMPORTANT: test Video BEFORE Image because Video contains all Image fields plus
        //    `fps`/`frame_count`/`duration_ms`/`has_audio`.
        let mut total_emitted_bytes = 0u64;
        if let Ok(vid) = serde_json::from_value::<Video>(outcome.value.clone()) {
            if !vid.is_follower_noop() {
                let bytes = {
                    let store = self.artifacts.lock().unwrap_or_else(|e| e.into_inner());
                    store
                        .resolve_video_encoded_bytes(&vid)
                        .map_err(map_author_error)?
                        .to_vec()
                };
                let prompt_opt = (!outcome.meta.prompt.is_empty())
                    .then(|| outcome.meta.prompt.clone());
                let seed_opt = (outcome.meta.seed != 0).then_some(outcome.meta.seed);
                outcome.push_video(
                    bytes,
                    vid.media_type().to_owned(),
                    vid.width(),
                    vid.height(),
                    vid.fps().as_f64(),
                    vid.frame_count(),
                    vid.has_audio(),
                    seed_opt,
                    prompt_opt,
                    max_output_bytes,
                    &mut total_emitted_bytes,
                )?;
                if outcome.meta.width == 0 {
                    outcome.meta.width = vid.width();
                }
                if outcome.meta.height == 0 {
                    outcome.meta.height = vid.height();
                }
            }
        } else {
            let extracted_images: Vec<Image> =
                if let Ok(single) = serde_json::from_value::<Image>(outcome.value.clone()) {
                    vec![single]
                } else if let Ok(coll) = serde_json::from_value::<Images>(outcome.value.clone()) {
                    coll.0
                } else if let Some(record) = outcome.value.as_object()
                    && let Some(desc) = registry.describe(package, entrypoint)
                    && desc.output_schema["kind"] == "record"
                    && let Some(fields) = desc.output_schema["fields"].as_array()
                {
                    // Only declared Image fields convey an artifact. An arbitrary
                    // JSON object with image-shaped metadata remains plain JSON.
                    let mut images = Vec::new();
                    for field in fields {
                        let (single, listed) = (field["schema"]["asset"] == "image", field["schema"]["list"]["asset"] == "image");
                        if !single && !listed { continue }
                        let name = field["name"].as_str().ok_or_else(|| {
                            ModelError::Execution("image output is missing its field name".into())
                        })?;
                        let missing = || ModelError::Execution(format!("missing image output {name:?}"));
                        let value = record.get(name).ok_or_else(missing)?;
                        let items = match listed {
                            true => value.as_array().ok_or_else(missing)?.iter().enumerate().map(|(n, item)| (format!("{name}[{n}]"), item)).collect(),
                            false => vec![(name.to_owned(), value)],
                        };
                        for (name, item) in items {
                            images.push(serde_json::from_value::<Image>(item.clone()).map_err(|_| missing())?);
                            outcome.meta.named_image_outputs.push(name);
                        }
                    }
                    images
                } else {
                    serde_json::from_value::<Vec<Image>>(outcome.value.clone()).unwrap_or_default()
                };

            if !extracted_images.is_empty() {
                let prompt_opt = (!outcome.meta.prompt.is_empty())
                    .then(|| outcome.meta.prompt.clone());
                let seed_opt = (outcome.meta.seed != 0).then_some(outcome.meta.seed);
                for img in &extracted_images {
                    let bytes = {
                        let store = self.artifacts.lock().unwrap_or_else(|e| e.into_inner());
                        store
                            .resolve_image_encoded_bytes(img)
                            .map_err(map_author_error)?
                            .to_vec()
                    };
                    let fmt = image_format_from_media_type(img.media_type());
                    outcome.push_image(
                        bytes,
                        fmt,
                        img.width(),
                        img.height(),
                        seed_opt,
                        prompt_opt.clone(),
                        max_output_bytes,
                        &mut total_emitted_bytes,
                    )?;
                    if outcome.meta.width == 0 {
                        outcome.meta.width = img.width();
                    }
                    if outcome.meta.height == 0 {
                        outcome.meta.height = img.height();
                    }
                    outcome.meta.format = fmt;
                }
            }
        }

        Ok(outcome)
    }

    /// Execute an async `cr-434` / `cr-444` model body through a fresh generative [`Request<'r>`].
    pub fn run_request<T, F>(
        &mut self,
        env: &mut InvocationEnv<'_>,
        steps_hint: usize,
        f: F,
    ) -> Result<T>
    where
        F: for<'a, 'r> FnOnce(
            &'a mut Request<'r>,
        ) -> Pin<Box<dyn Future<Output = AuthorResult<T>> + 'a>>,
    {
        self.run_request_with(env, steps_hint, &(), |req, _| f(req))
    }

    /// Dispatch a registered `#[entrypoint]` operation through [`OperationRegistry`] using the
    /// host-sealed `DispatchToken` and a fresh generative [`Request<'r>`] (`cr-444` Spec #1).
    pub fn run_operation(
        &mut self,
        env: &mut InvocationEnv<'_>,
        registry: &OperationRegistry,
        package: &str,
        name: &str,
        expected_schema_hash: Option<u64>,
        payload: serde_json::Value,
    ) -> Result<serde_json::Value> {
        let token = self
            .core
            .session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .dispatch_token();
        self.run_request_with(
            env,
            1,
            &(
                registry,
                token,
                package,
                name,
                expected_schema_hash,
                payload,
            ),
            |req, (reg, tok, pkg, op, hash, body)| {
                reg.dispatch(tok, pkg, op, *hash, req, body.clone())
            },
        )
    }

    /// Like [`Self::run_request`], also forwarding a borrowed argument reference `arg` into the
    /// request closure with zero cloning.
    pub fn run_request_with<'arg, E, T, F>(
        &mut self,
        env: &mut InvocationEnv<'_>,
        steps_hint: usize,
        arg: &'arg E,
        f: F,
    ) -> Result<T>
    where
        E: ?Sized,
        F: for<'a, 'r> FnOnce(
            &'a mut Request<'r>,
            &'a E,
        ) -> Pin<Box<dyn Future<Output = AuthorResult<T>> + 'a>>,
    {
        let empty_cfg = BTreeMap::new();
        let empty_res = BTreeMap::new();
        let (val, _, _) = self.run_request_configured(
            env,
            steps_hint,
            Default::default(),
            None,
            &empty_cfg,
            &empty_res,
            arg,
            f,
        )?;
        Ok(val)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_request_configured<'arg, E, T, F>(
        &mut self,
        env: &mut InvocationEnv<'_>,
        steps_hint: usize,
        dense_attention: strassen::prelude::DenseAttention,
        text_output_field: Option<&str>,
        extra_slot_configs: &BTreeMap<String, serde_json::Value>,
        extra_resources: &BTreeMap<String, Arc<dyn Any + Send + Sync>>,
        arg: &'arg E,
        f: F,
    ) -> Result<(T, RequestCollectedMeta, u64)>
    where
        E: ?Sized,
        F: for<'a, 'r> FnOnce(
            &'a mut Request<'r>,
            &'a E,
        ) -> Pin<Box<dyn Future<Output = AuthorResult<T>> + 'a>>,
    {
        // Reset per-request telemetry BEFORE early cancel checks so a cancelled or refused run
        // never leaks a previous request's stale VRAM telemetry.
        self.last_request_id = None;
        self.last_vram_telemetry = RequestVramTelemetry::default();

        if env.is_cancelled() {
            self.core.release_scratch();
            return Err(ModelError::Cancelled);
        }

        let adapter_switched = self.sync_env_loras(env)?;

        let engine = Arc::clone(env.engine());
        // Drain any live ShrinkVram/ExpandVram committed before `run_request_configured` and
        // reconcile `vram_cap_bytes` + `HardwareBudget` against the live controller so stale
        // `InvokeMeta` / `WeightSlots` values from before setup never clobber a live cap change.
        if self.core.vram_cap_controller().is_some() {
            let _ = self.core.apply_pending_live_vram_cap();
        }
        let live_cap_override = self
            .core
            .vram_cap_controller()
            .and_then(|ctrl| ctrl.live_cap_override());
        // Respect any explicit per-stage cap strictly tighter than `InvokeMeta.vram_cap_bytes`
        // (e.g., a sub-stage resource override), while never letting a stale pre-shrink or
        // pre-expand `InvokeMeta` value clobber a committed `LiveVramCapController` cap.
        let stage_tighter_cap = match (
            env.invoke_meta().vram_cap_bytes.filter(|&b| b > 0),
            env.weights()
                .resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY)
                .map(|v| *v)
                .filter(|&b| b > 0),
        ) {
            (Some(meta), Some(res)) if res < meta => Some(res),
            _ => None,
        };
        let vram_cap_bytes = match live_cap_override {
            Some(live_cap) => match (live_cap, stage_tighter_cap) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            },
            None => resolve_vram_cap(env),
        };
        let cancel_flag = Arc::clone(env.cancellation());
        let cancel_token = env.cancel_token();
        let child_dispatcher = env.child_dispatcher().cloned();
        let wait_permit = env.wait_permit().cloned();
        let yield_gate = env.yield_gate().cloned();
        let process_group = env.process_group().cloned();
        let raw_request_id = env.invoke_meta().request_id.clone();
        let authority_scope = env.invoke_meta().authority_scope.clone();
        let resume_checkpoint = env.invoke_meta().resume_checkpoint.clone();
        let text_output_field = text_output_field.unwrap_or("text").to_owned();
        let op_label = operation_label_from_env(env);
        let profile = env.profile();
        let attention_backend = env.attention_backend();
        let work_dir = env.work_dir().map(Path::to_path_buf);
        let loras = Arc::clone(env.loras());
        let vram_reliever = env.vram_reliever();
        let bound_weight_slots: Vec<String> = env
            .weights()
            .slot_names()
            .into_iter()
            .map(str::to_owned)
            .collect();

        // When a live `SetVramCap` override is active, trust `engine.vram_budget_bytes()` +
        // `live_cap` rather than a potentially pre-expand/pre-shrink `VRAM_BUDGET_BYTES_RESOURCE_KEY`.
        let budget = if live_cap_override.is_some() {
            build_budget_with_grant(&engine, None, vram_cap_bytes, steps_hint)?
        } else {
            build_real_budget(env, &engine, vram_cap_bytes, steps_hint)?
        };

        let fallback_id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1).max(1);
        let request_id = derive_request_id(raw_request_id.as_deref(), fallback_id);
        let mut spec = RequestSpec::new(request_id, OperationId::new("strassen", "invoke"), budget)
            .with_cancel_token(cancel_token);
        if let Some(ref raw_id) = raw_request_id {
            spec = spec.with_engine_request_id(raw_id.clone());
        }
        if let Some((pkg, op)) = op_label {
            spec = spec.with_operation_label(pkg, op);
        }
        self.last_request_spec = spec.clone();

        let text_template = self.text_encode_template.clone();
        let text_backend_id = self.text_backend_id.clone();
        let text_encoder_roles = self.text_encoder_roles.clone();
        let custom_text_roles = self.custom_text_roles.clone();
        let role_adapters = self.role_adapters.clone();
        let artifacts = Arc::clone(&self.artifacts);
        let _yield_loop_guard = yield_gate.as_ref().map(|g| g.enter_loop());

        // One monitor spans the entire host invocation, even when it executes multiple forwards.
        let local_monitor;
        let vram_monitor = if let Some(monitor) = env.vram_monitor() {
            monitor
        } else {
            local_monitor =
                VramHighWaterMonitor::start(Arc::clone(&engine), DEFAULT_VRAM_SAMPLING_INTERVAL_MS);
            &local_monitor
        };

        let (res, req_meta, peak_plan_vram_bytes, executed_kernels, end_resident_pinned) = {
            let mut sess_guard = self.core.session.lock().unwrap_or_else(|e| e.into_inner());
            let _ = sess_guard.apply_pending_live_vram_cap();
            let mut effective_cap = vram_cap_bytes;
            let mut effective_spec = spec;
            if let Some(live_cap) = sess_guard.live_vram_cap_override() {
                let reconciled = match (live_cap, stage_tighter_cap) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) | (None, Some(a)) => Some(a),
                    (None, None) => None,
                };
                if reconciled != effective_cap
                    || effective_spec.hw_budget.vram_cap_bytes != reconciled
                {
                    effective_cap = reconciled;
                    if let Ok(rebuilt) =
                        build_budget_with_grant(&engine, None, effective_cap, steps_hint)
                    {
                        effective_spec.hw_budget = rebuilt;
                    } else {
                        effective_spec.hw_budget.vram_cap_bytes = effective_cap;
                    }
                }
            }
            {
                let backend = sess_guard.backend_mut();
                backend.config_mut().oom_limit_bytes = effective_cap;
                backend.set_process_group(process_group);
            }
            sess_guard.clear_peak_plan_vram_bytes();
            sess_guard.clear_executed_kernels();
            self.last_request_spec = effective_spec.clone();
            sess_guard.set_request_spec(effective_spec);
            let signs = sess_guard.backend().engine().signs();

            let (text_encoder, sink) = env.text_encoder_and_sink_mut();
            let wants_previews = sink.wants_previews();
            let sink_mutex: Mutex<SharedSinkState<'_>> =
                Mutex::new((sink, 0usize, 0usize, String::new()));
            let sink_ref = &sink_mutex;

            let progress = |pausable: bool| {
                move |step: usize, total: usize, msg: &str| {
                    vram_monitor.sample_now();
                    if let Ok(mut guard) = sink_ref.lock() {
                        if !msg.is_empty() && guard.3 != msg {
                            guard.0.on_stage(msg);
                            guard.3.clear();
                            guard.3.push_str(msg);
                        }
                        if total > 0 || step > 0 {
                            guard.1 = step;
                            guard.2 = total;
                            if pausable {
                                guard.0.on_step(step, total);
                            } else {
                                guard.0.on_progress(step, total, None);
                            }
                        }
                    }
                }
            };

            let mut host = self
                .core
                .build_base_request_host(&mut sess_guard)
                .with_artifact_store(artifacts)
                .with_dense_attention(dense_attention)
                .with_authority_scope(authority_scope)
                .with_inference_profile(profile)
                .with_attention_backend(attention_backend)
                .with_text_delta_cb(move |delta: &TextDelta| {
                    let (part_kind, chunk) = match &delta.part {
                        Part::Text(s) => ("text", s.as_str()),
                        Part::Thinking(s) => ("thinking", s.as_str()),
                        Part::ToolCall { .. } => return,
                    };
                    if chunk.is_empty() {
                        return;
                    }
                    let index = if text_output_field == "texts" {
                        (delta.item as u32).saturating_add(1)
                    } else {
                        0
                    };
                    if let Ok(mut guard) = sink_ref.lock() {
                        guard.0.on_committed_text_delta(
                            &text_output_field,
                            index,
                            delta.part_index as u32,
                            part_kind,
                            delta.seq,
                            delta.byte_offset as u64,
                            chunk,
                        );
                    }
                })
                .with_stage_cb(move |stage| {
                    vram_monitor.sample_now();
                    if let Ok(mut guard) = sink_ref.lock() {
                        if stage == crate::diffusion::STAGE_DECODING {
                            guard.0.on_stage_with_phase(stage, Some("peak_decode"));
                        } else {
                            guard.0.on_stage(stage);
                        }
                        guard.3.clear();
                        guard.3.push_str(stage);
                    }
                })
                .with_progress_cb(progress(false))
                .with_step_cb(progress(true))
                .with_count_cb(move |done, total, unit| {
                    vram_monitor.sample_now();
                    if let Ok(mut guard) = sink_ref.lock() {
                        guard.0.on_count(done, total, unit);
                    }
                });
            host = host.with_host_resource_any(crate::weights::LORAS_RESOURCE_KEY, loras);
            if let Some(dir) = work_dir {
                host = host.with_host_resource_any(crate::weights::WORK_DIR_RESOURCE_KEY, Arc::new(dir));
            }
            {
                let eng_ephem = Arc::clone(&engine);
                host = host.with_release_ephemera_cb(move || {
                    if let Some(reliever) = vram_reliever {
                        reliever.release_ephemera(&eng_ephem);
                    } else {
                        eng_ephem.trim_vram();
                    }
                });
            }
            {
                let eng_relieve = Arc::clone(&engine);
                host = host.with_relieve_vram_cb(move |min_free, force_aggressive| {
                    if let Some(reliever) = vram_reliever {
                        reliever.relieve_for_decode(&eng_relieve, min_free, force_aggressive);
                    } else {
                        eng_relieve.trim_vram();
                    }
                });
            }
            if let Some(gate) = yield_gate {
                host = host.with_yield_gate(gate);
            }
            if let Some(ckpt) = resume_checkpoint {
                host = host.with_resume_checkpoint(ckpt);
            }

            if wants_previews {
                host = host.with_preview_sink(move |artifact, store| {
                    let (width, height, rgb8) = store.resolve_preview_rgb8(artifact)?;
                    if let Ok(mut guard) = sink_ref.lock() {
                        let (step, total_steps) = (guard.1, guard.2);
                        guard.0.on_preview(PreviewFrame {
                            step,
                            total_steps,
                            width,
                            height,
                            rgb8,
                        });
                    }
                    Ok(())
                });
            }

            for role in bound_weight_slots {
                host = host.with_declared_role(role);
            }
            for role in text_encoder_roles {
                host = host.with_text_role_scoped(
                    role,
                    EnvTextEncoderRole {
                        service: text_encoder,
                        template: text_template.clone(),
                        backend_id: text_backend_id.clone(),
                        sink: sink_ref,
                        vram_monitor,
                    },
                );
            }
            for (role, enc) in custom_text_roles {
                host = host.with_text_role_arc(role, enc);
            }
            for (role, cfg) in extra_slot_configs {
                host = host.with_slot_config_json(role, cfg.clone());
            }
            for (key, res) in extra_resources {
                host = host.with_host_resource_any(key.clone(), Arc::clone(res));
            }
            for (role, names) in role_adapters {
                host = host.with_role_adapters(role, names);
            }
            if let Some(dispatcher) = child_dispatcher {
                host = host.with_child_dispatcher(dispatcher);
            }
            if let Some(permit) = wait_permit {
                host = host.with_wait_permit(permit);
            }

            let goes_on = || {
                if let Ok(mut guard) = sink_ref.lock() {
                    guard.0.on_sign();
                }
            };
            let out = signs.with(goes_on, || {
                strassen::exec::with_request_cancellation(cancel_flag, || {
                    with_request(&mut host, |req| block_on(f(req, arg)))
                })
            });
            vram_monitor.sample_now();
            let collected = RequestCollectedMeta {
                output_meta: host.take_output_meta(),
                video_meta: host.take_video_meta(),
                model_override: host.take_model_override(),
                warnings: host.take_warnings(),
                sidecars: host.take_sidecars(),
            };
            drop(host);

            let clean_exit = out.is_ok() || matches!(out, Err(AuthorError::Paused { .. }));
            if clean_exit {
                // It ends with another stage than the next one starts with, which would have to give its memory back first.
                sess_guard.settle_request_keep_warm(false);
            } else {
                sess_guard.drain_ephemeral_keep_pinned();
            }
            let plan_peak = sess_guard.peak_plan_vram_bytes();
            let kernels = sess_guard.executed_kernels().clone();
            let pinned_end = sess_guard.backend().resident_pinned_bytes();
            self.core.sync_residency_locked(&sess_guard);
            if adapter_switched && !clean_exit {
                self.core
                    .rollback_lora_locked(&mut sess_guard, CTX_LORA_ADAPTER_NAME);
            }
            (out, collected, plan_peak, kernels, pinned_end)
        };

        if adapter_switched && res.is_err() && !matches!(res, Err(AuthorError::Paused { .. })) {
            self.core.active_lora_fp = Some([0u8; 32]);
        }
        self.last_executed_kernels = executed_kernels;
        vram_monitor.record_plan_peak(peak_plan_vram_bytes);
        let mut vram = vram_monitor.snapshot(end_resident_pinned, vram_cap_bytes);
        vram.sample_interval = "request_start,every_stage_and_step,pre_settle,post_settle";
        if vram.sample_count == 0 {
            vram.sample_source = "author_session.plan_and_backend";
            vram.end_residency_bytes = self.resident_gpu_bytes();
            vram.peak_vram_bytes = peak_plan_vram_bytes.max(vram.end_residency_bytes);
        }
        self.last_vram_telemetry = vram;
        self.last_request_id = raw_request_id;
        let peak_vram = vram.peak_vram_bytes;
        let val = res.map_err(map_author_error)?;
        Ok((val, req_meta, peak_vram))
    }

    /// Structured high-water peak VRAM, post-settle end residency, and cap telemetry from the most
    /// recent [`Self::run_request_with`] call (`S5`).
    #[inline]
    pub fn last_request_vram_telemetry(&self) -> RequestVramTelemetry {
        self.last_vram_telemetry
    }

    /// Snapshot of live backend execution telemetry (CUDA Graph captures/replays, DMA bytes, allocs).
    pub fn backend_stats(&self) -> LiveBackendStats {
        self.core.backend_stats()
    }

    /// Drain in-flight work and ephemeral arena/staging buffers on Tier-2 yield while preserving
    /// warm pinned weights (`cr-434` §6 rule 6).
    pub fn drain_for_yield(&mut self) {
        self.core.release_scratch();
    }

    /// Release all GPU backing (arena, staging slots, pinned weights) and clear the baked LoRA
    /// host cache on full session eviction / VRAM release.
    pub fn drain_all_for_release(&mut self) {
        self.core.drain_all();
    }

    /// Number of pinned weights currently resident on device.
    pub fn resident_pinned_weight_count(&self) -> usize {
        self.core.resident_pinned_weight_count()
    }

    /// Honest invalidation summary from the most recent weight/adapter rebind on this session.
    pub fn last_weight_invalidation(&self) -> WeightInvalidationSummary {
        self.core.last_weight_invalidation()
    }

    /// Snapshot of the host [`BakedWeightCache`] telemetry.
    pub fn baked_cache_stats(&self) -> BakedWeightCacheStats {
        self.core.baked_cache_stats()
    }

    /// Active request spec recorded on the underlying [`AuthorSession`] (host diagnostics only).
    pub fn active_request_spec(&self) -> RequestSpec {
        self.core.active_request_spec()
    }

    /// Synchronize an explicit [`LoraSet`] onto `self.store` atomically.
    pub fn sync_loras(&mut self, loras: &Arc<LoraSet>) -> Result<bool> {
        self.core.sync_loras(loras, CTX_LORA_ADAPTER_NAME)
    }

    /// Synchronize an explicit [`LoraSet`] together with optional companion dim-0 slice overrides
    /// (e.g. Fun-Acc PDD per-step heads) and companion slot config in one atomic transaction.
    pub fn sync_loras_with_dim0_slices(
        &mut self,
        loras: &Arc<LoraSet>,
        slot_slices: Option<(&str, &str, Option<&HostTensor>)>,
        slot_config: Option<(&str, Option<serde_json::Value>)>,
    ) -> Result<bool> {
        self.core
            .sync_loras_with_dim0_slices(loras, CTX_LORA_ADAPTER_NAME, slot_slices, slot_config)
    }

    /// Synchronize `env.loras()` onto `self.store` atomically (`A8`). Returns `Ok(true)` if the
    /// active adapter state changed on this call.
    fn sync_env_loras(&mut self, env: &InvocationEnv<'_>) -> Result<bool> {
        self.core.sync_loras(env.loras(), CTX_LORA_ADAPTER_NAME)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctx::{InvokeMeta, LocalRunHarness, NoopProgressSink};
    use crate::entrypoint_pkg::StagedMediaRegistration;
    use crate::exec_core::{compute_monotonic_usable_vram, idle_session_bytes, reclaim_idle_session};
    use crate::text_encoder::TextEncoderService;
    use strassen::WeightResolver;
    use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
    use strassen::llm::prelude::{Cache, GenerateOptions, Generated, Kv, Lm, LmOut, Pos, Toks};
    use strassen::prelude::{Attn, Causal, ImageEncode, Media, Ops, TextEncode, Tokens};

    fn test_stub_lm_forward<'g>(
        _o: &Ops<'g>,
        _t: &Toks<'g>,
        _p: &Pos<'g>,
        _kv: &mut Kv<'g>,
    ) -> AuthorResult<LmOut<'g>> {
        Ok(LmOut {
            logits: None,
            hidden: None,
        })
    }

    const TEST_LM: Lm = Lm {
        forward: test_stub_lm_forward,
        media: None,
        draft: None,
        chat_dialect: None,
    };

    struct MultimodalEchoEncoder;

    impl TextEncoderService for MultimodalEchoEncoder {
        fn encode(&self, req: &TextEncodeRequest) -> Result<TextEncodeOutput> {
            // Encode prompt + ordered reference digests/widths deterministically so swapping
            // reference[0] and reference[1] changes both hidden states and image_pad_mask!
            let images: Vec<_> = req
                .references
                .iter()
                .map(|r| match r {
                    TextEncodeRefMedia::Image(img) => img,
                    other => panic!("unexpected reference {other:?}"),
                })
                .collect();
            let ref_sig: f32 = images
                .iter()
                .enumerate()
                .map(|(idx, img)| ((idx + 1) as f32) * (f32::from(img.rgb[0]) + 1.0))
                .sum();
            let hidden = vec![1.0 + ref_sig, 2.0, 3.0, 4.0];
            let image_pad_mask = if images.is_empty() {
                None
            } else {
                let mut m = vec![false];
                for _ in &images {
                    m.push(true);
                    m.push(true);
                    m.push(false);
                }
                Some(m)
            };
            let tok_len = image_pad_mask.as_ref().map_or(1, Vec::len);
            Ok(TextEncodeOutput {
                hidden_states: hidden,
                hidden_states_bf16: None,
                shape: vec![1, 4],
                attention_mask: Some(vec![1u8; tok_len]),
                image_pad_mask,
                pooled: Some(vec![0.5, 0.25]),
                token_count: tok_len,
            })
        }
    }

    #[test]
    fn busy_reclaim_preserves_weights_and_idle_release_credits_no_pending_bytes() {
        let mut harness = LocalRunHarness::new();
        let env = harness.env();
        let monitor = VramHighWaterMonitor::start(Arc::clone(env.engine()), 50);
        let mut env = env.with_vram_monitor(&monitor);
        let store = Arc::new(CheckpointWeightStore::new());
        store
            .insert_f32("model", "proj.weight", [4, 4], &[1.0; 16])
            .unwrap();
        let mut host = HostAuthorSession::open_inner(&env, store, false).unwrap();
        let result = host
            .run_request(&mut env, 1, |req| {
                Box::pin(async move {
                    let x = req.import(HostTensor::from_f32(&[1.0; 4], [1, 4])?).await?;
                    let y = req.compute(&x, |ops, v| ops.linear("proj", v, 4)).await?;
                    req.readback(&y).await
                })
            })
            .unwrap();
        assert_eq!(result.to_f32().unwrap(), vec![4.0; 4]);
        let receipt = host.last_request_vram_telemetry();
        assert!(receipt.peak_plan_vram_bytes > 0);
        assert_eq!(
            monitor.snapshot(0, None).peak_plan_vram_bytes,
            receipt.peak_plan_vram_bytes
        );
        let reclaim = || {
            reclaim_idle_session(usize::MAX, &host.core.session, &host.core.residency)
        };
        let idle = || idle_session_bytes(&host.core.session, &host.core.residency) as u64;
        assert!(idle() > 0 && idle() == host.resident_gpu_bytes());
        let busy = host.core.session.lock().unwrap();
        assert_eq!((reclaim(), idle()), (0, 0));
        assert!(host.has_resident_gpu_weights());
        drop(busy);
        assert_eq!(
            reclaim(),
            0,
            "only the pool can credit retired DeviceBuf slabs"
        );
        assert_eq!(host.resident_gpu_bytes(), 0);
        assert_eq!(host.resident_pinned_weight_count(), 0);
    }

    #[test]
    fn finite_reclaim_releases_idle_llm_prefix_cache_and_tensor_store_before_pinned_weights() {
        fn tiny_kv_lm_forward<'g>(
            o: &Ops<'g>,
            t: &Toks<'g>,
            p: &Pos<'g>,
            kv: &mut Kv<'g>,
        ) -> AuthorResult<LmOut<'g>> {
            let emb = t.embed(o, "token_embd", 1.0)?;
            let seq_len = o.shape(emb)?[0];
            let x = o.reshape(emb, [1, seq_len, 4])?;
            let q = o.reshape(x, [1, seq_len, 1, 4])?;
            let k = o.reshape(x, [1, seq_len, 1, 4])?;
            let v = o.reshape(x, [1, seq_len, 1, 4])?;
            let mut attn = Attn::new(1, 1, 4);
            attn.causal = Causal::BottomRight;
            let y = kv.attend(o, 0, Cache::Full, q, Some((k, v)), &attn)?;
            let y_flat = o.reshape(y, [1, seq_len, 4])?;
            let logits = if p.needs_logits() {
                let selected = o.gather_rows(y_flat, p.outputs(), 1)?;
                Some(o.linear("output", selected, 8)?)
            } else {
                None
            };
            Ok(LmOut {
                logits,
                hidden: None,
            })
        }

        const TINY_KV_LM: Lm = Lm {
            forward: tiny_kv_lm_forward,
            media: None,
            draft: None,
            chat_dialect: None,
        };

        let mut harness = LocalRunHarness::new();
        let mut env = harness.env();
        let store = Arc::new(CheckpointWeightStore::new());
        store
            .insert_f32("model", "token_embd.weight", [8, 4], &[0.25_f32; 32])
            .unwrap();
        store
            .insert_f32("model", "output.weight", [8, 4], &[0.5_f32; 32])
            .unwrap();
        let mut host = HostAuthorSession::open_inner(&env, store, false)
            .unwrap()
            .with_slot_config("model", &serde_json::json!({}))
            .unwrap()
            .with_tokenizer(
                "model",
                Tokenizer::from_whitespace_vocab(&[
                    "t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7",
                ]),
            );

        fn run_reusable_turn(host: &mut HostAuthorSession, env: &mut InvocationEnv<'_>) -> Generated {
            host.run_request(env, 1, |req| {
                Box::pin(async move {
                    let mut s = req.session("model").reusable();
                    let prompt = Tokens::from_ids(&[0, 1, 2, 3]);
                    let opts = GenerateOptions {
                        max_tokens: 1,
                        ..Default::default()
                    };
                    req.generate(&mut s, &prompt, &TINY_KV_LM, &opts).await
                })
            })
            .unwrap()
        }

        let gen1 = run_reusable_turn(&mut host, &mut env);
        assert_eq!(gen1.usage.cached, 0);
        let pinned_before = host.resident_pinned_bytes();
        let pinned_count_before = host.resident_pinned_weight_count();
        let scratch_before = host.core.residency.scratch_bytes();
        let tensors_before = host.core.residency.tensor_bytes();
        assert!(pinned_before > 0 && pinned_count_before >= 2);
        assert!(
            tensors_before > 0,
            "reusable LLM turn must retain KV prefix tensors in tensor_store"
        );
        assert_eq!(
            host.resident_gpu_bytes(),
            pinned_before
                .saturating_add(scratch_before)
                .saturating_add(tensors_before)
        );

        let target_prefix = scratch_before.saturating_add(tensors_before) as usize;
        assert_eq!(
            reclaim_idle_session(target_prefix, &host.core.session, &host.core.residency),
            0
        );
        assert_eq!(host.core.residency.scratch_bytes(), 0);
        assert_eq!(host.core.residency.tensor_bytes(), 0);
        assert_eq!(
            host.core
                .session
                .lock()
                .unwrap()
                .tensor_store()
                .resident_tensor_bytes(),
            0,
            "finite reclaim must release cached LLM prefix tensors from tensor_store"
        );
        assert_eq!(
            host.resident_pinned_bytes(),
            pinned_before,
            "pinned weights must stay warm when scratch + prefix cache satisfy target"
        );

        let gen2 = run_reusable_turn(&mut host, &mut env);
        assert_eq!(
            gen2.usage.cached, 0,
            "finite reclaim must clear llm_prefix_cache so stale KV prefixes are not stranded"
        );
        let scratch2 = host.core.residency.scratch_bytes();
        let tensors2 = host.core.residency.tensor_bytes();
        assert!(tensors2 > 0);

        let target_spill = scratch2.saturating_add(tensors2) as usize + 1;
        assert_eq!(
            reclaim_idle_session(target_spill, &host.core.session, &host.core.residency),
            0
        );
        assert_eq!(host.core.residency.tensor_bytes(), 0);
        assert_eq!(
            host.core
                .session
                .lock()
                .unwrap()
                .tensor_store()
                .resident_tensor_bytes(),
            0
        );
        assert_eq!(host.resident_pinned_weight_count(), pinned_count_before - 1);
        assert!(host.resident_pinned_bytes() > 0 && host.resident_pinned_bytes() < pinned_before);

        // A full card moves the chat's state into the computer's RAM, and the model says so (cr-514).
        run_reusable_turn(&mut host, &mut env);
        assert!(!host.keeps_host_ram());
        {
            let mut session = host.core.session.lock().unwrap();
            let full = session.tensor_store().resident_tensor_bytes();
            session.backend_mut().config_mut().oom_limit_bytes = Some(full);
            let one = TensorDesc::contiguous([1], DType::F32);
            session.import_tensor(one, &[0; 4]).unwrap();
        }
        assert!(host.keeps_host_ram());
    }

    #[test]
    fn open_refuses_cpu_engine_loudly_per_mf10() {
        let mut harness = LocalRunHarness::new();
        let env = harness.env();
        let store = Arc::new(CheckpointWeightStore::new());
        let err = match HostAuthorSession::open(&env, store) {
            Ok(_) => panic!("HostAuthorSession::open must loudly refuse non-CUDA engines"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("CUDA execution required"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn host_author_session_preserves_multimodal_conditioning_reference_order_real_identity_previews_and_clears_reopened_overlays()
     {
        let mut harness = LocalRunHarness::new().with_text_encoder(MultimodalEchoEncoder);
        harness.weights.insert_resource(
            VRAM_BUDGET_BYTES_RESOURCE_KEY,
            Arc::new(128 * 1024 * 1024u64),
        );
        let store = Arc::new(CheckpointWeightStore::new());
        let mut eye = vec![0.0_f32; 16];
        for i in 0..4 {
            eye[i * 4 + i] = 1.0;
        }
        store
            .insert_f32("model", "proj.weight", [4, 4], &eye)
            .unwrap();

        let mut env = harness.env().with_invoke_meta(InvokeMeta {
            variant_name: "base".into(),
            vram_cap_bytes: Some(96 * 1024 * 1024),
            invoke_unbound: BTreeMap::new(),
            request_id: Some("req-998877".into()),
            operation_package: Some("_/probe".into()),
            operation_name: Some("generate".into()),
            authority_scope: None,
            resume_checkpoint: None,
        });
        let mut host = HostAuthorSession::open_inner(&env, Arc::clone(&store), false).unwrap();

        let (img_a, img_b) = {
            let mut art = host.artifact_store().lock().unwrap();
            let a = art.register_image_rgb8(2, 2, vec![10u8; 12]).unwrap();
            let b = art.register_image_rgb8(2, 2, vec![200u8; 12]).unwrap();
            (a, b)
        };

        let (res_ab, res_ba, res_empty, preview_ok) = host
            .run_request_with(
                &mut env,
                4,
                &(img_a.clone(), img_b.clone()),
                |req, (a, b)| {
                    Box::pin(async move {
                        let refs_ab = [Media::Image(a.clone()), Media::Image(b.clone())];
                        let enc_ab = req
                            .encode_text(
                                "text_encoder",
                                &TextEncode::chat(&TEST_LM, "a fox with refs").with_media(&refs_ab),
                            )
                            .await?;
                        let mask_ab = req
                            .readback(enc_ab.mask.as_ref().expect("mask preserved"))
                            .await?;
                        let pooled_ab = req
                            .readback(enc_ab.pooled.as_ref().expect("pooled preserved"))
                            .await?;
                        let hidden_ab = req
                            .compute(&enc_ab.hidden, |ops, x| ops.linear("proj", x, 4))
                            .await?;
                        let hidden_ab_rb = req.readback(&hidden_ab).await?;

                        let refs_ba = [Media::Image(b.clone()), Media::Image(a.clone())];
                        let enc_ba = req
                            .encode_text(
                                "text_encoder",
                                &TextEncode::chat(&TEST_LM, "a fox with refs").with_media(&refs_ba),
                            )
                            .await?;
                        let hidden_ba_rb = req.readback(&enc_ba.hidden).await?;

                        let enc_empty = req
                            .encode_text("text_encoder", &TextEncode::raw(&TEST_LM, ""))
                            .await?;

                        assert!(req.preview_available());
                        let px = req
                            .import(HostTensor::from_f32(&[0.0; 12], [1, 3, 2, 2])?)
                            .await?;
                        let prev_img = req.image(&px, &ImageEncode::png()).await?;
                        req.preview(&prev_img)?;

                        Ok((
                            (
                                hidden_ab_rb.to_f32()?,
                                mask_ab.bytes().to_vec(),
                                pooled_ab.to_f32()?,
                                enc_ab.meta,
                            ),
                            (hidden_ba_rb.to_f32()?, enc_ba.meta),
                            enc_empty.meta,
                            true,
                        ))
                    })
                },
            )
            .unwrap();

        assert!(preview_ok);
        assert_eq!(host.resident_pinned_weight_count(), 1);
        assert_eq!(
            host.core
                .session
                .lock()
                .unwrap()
                .backend()
                .allocated_arena_bytes(),
            0
        );
        assert_eq!(
            host.core
                .session
                .lock()
                .unwrap()
                .tensor_store()
                .live_tensor_count(),
            0
        );

        let err_res: Result<HostTensor> = host.run_request(&mut env, 4, |req| {
            Box::pin(async move {
                let x = req.import(HostTensor::from_f32(&[1.0; 4], [1, 4])?).await?;
                let _ = req.compute(&x, |ops, v| ops.linear("proj", v, 4)).await?;
                Err(AuthorError::InvalidOp {
                    op: "test_fail".into(),
                    detail: "intentional error".into(),
                })
            })
        });
        assert!(err_res.is_err());
        assert_eq!(host.resident_pinned_weight_count(), 1);
        assert_eq!(
            host.core
                .session
                .lock()
                .unwrap()
                .backend()
                .allocated_arena_bytes(),
            0
        );
        assert_eq!(
            host.core
                .session
                .lock()
                .unwrap()
                .tensor_store()
                .live_tensor_count(),
            0
        );

        assert_eq!(
            host.active_request_spec().hw_budget.usable_vram_bytes,
            96 * 1024 * 1024
        );
        assert_eq!(
            host.active_request_spec().engine_request_id.as_deref(),
            Some("req-998877")
        );
        assert_eq!(
            host.active_request_spec().operation_display(),
            "_/probe.generate"
        );
        assert_eq!(res_ab.1.len(), 7);
        assert_eq!(res_ab.2, vec![0.5, 0.25]);
        assert_eq!(res_ab.3.image_spans.len(), 2);
        assert_eq!(res_ab.3.reference_digests.len(), 2);
        assert_ne!(res_ab.0[0], res_ba.0[0]);
        assert_ne!(res_ab.3.reference_digests, res_ba.1.reference_digests);
        assert_ne!(res_ab.3.conditioning_digest, res_ba.1.conditioning_digest);
        assert!(res_empty.image_spans.is_empty());
        assert!(res_empty.reference_digests.is_empty());

        let layer = LoraLayerDelta::new(
            "proj",
            4,
            4,
            1,
            1.0,
            vec![1.0, 0.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0, 0.0],
            None,
            LoraFormat::StandardLora,
        )
        .unwrap();
        let loras = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "boost",
            LoraFormat::StandardLora,
            1.0,
            vec![layer],
        )));
        assert!(!host.keeps_host_ram());
        host.push_adapter("boost", loras).unwrap();
        host.core.baked_cache.invalidate_source(host.store().source_id());
        assert_eq!(host.baked_cache_stats().current_bytes, 0);
        assert!(host.keeps_host_ram(), "the LoRA itself is in RAM too");
        let boosted = host
            .run_request(&mut env, 4, |req| {
                Box::pin(async move {
                    let enc = req
                        .encode_text("text_encoder", &TextEncode::raw(&TEST_LM, "boost"))
                        .await?;
                    let y = req
                        .compute(&enc.hidden, |ops, x| ops.linear("proj", x, 4))
                        .await?;
                    req.readback(&y).await
                })
            })
            .unwrap();
        assert_eq!(boosted.to_f32().unwrap(), vec![2.0, 2.0, 3.0, 4.0]);
        assert!(host.baked_cache_stats().bakes >= 1);
        drop(host);

        let mut host_b = HostAuthorSession::open_inner(&env, Arc::clone(&store), false).unwrap();
        let clean = host_b
            .run_request(&mut env, 4, |req| {
                Box::pin(async move {
                    let enc = req
                        .encode_text(
                            "text_encoder",
                            &TextEncode::raw(&TEST_LM, "clean session b"),
                        )
                        .await?;
                    let y = req
                        .compute(&enc.hidden, |ops, x| ops.linear("proj", x, 4))
                        .await?;
                    req.readback(&y).await
                })
            })
            .unwrap();
        assert_eq!(
            clean.to_f32().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0],
            "reopening session B with no adapters must clear prior session A overlay"
        );
        drop(env);
        assert_eq!(harness.sink.previews.len(), 1);
        assert_eq!(
            (
                harness.sink.previews[0].width,
                harness.sink.previews[0].height
            ),
            (2, 2)
        );
    }

    #[test]
    fn preview_refuses_explicitly_when_host_sink_disables_previews() {
        let engine = strassen::Engine::cpu(strassen::SmArch::Sm89);
        let weights = crate::weights::WeightSlots::new();
        let mut sink = NoopProgressSink;
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let te = MultimodalEchoEncoder;
        let mut env = InvocationEnv::new(
            Arc::clone(&engine),
            &weights,
            &te,
            &mut sink,
            None,
            cancel,
        );
        let store = Arc::new(CheckpointWeightStore::new());
        let mut host = HostAuthorSession::open_inner(&env, store, false).unwrap();
        let img = host
            .artifact_store()
            .lock()
            .unwrap()
            .register_image_rgb8(2, 2, vec![42u8; 12])
            .unwrap();
        let outcome = host
            .run_request_with(&mut env, 1, &img, |req, img| {
                Box::pin(async move {
                    assert!(!req.preview_available());
                    let err = req.preview(img).unwrap_err();
                    Ok(matches!(err, AuthorError::Unsupported { .. }))
                })
            })
            .unwrap();
        assert!(
            outcome,
            "explicit preview must return AuthorError::Unsupported"
        );
    }

    #[test]
    fn parking_block_on_wakes_cleanly_and_child_cancelled_never_cancels_parent() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Duration;

        struct DelayedReady {
            ready: Arc<AtomicBool>,
            waker: Arc<Mutex<Option<Waker>>>,
        }
        impl Future for DelayedReady {
            type Output = u32;
            fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<u32> {
                if self.ready.load(Ordering::Acquire) {
                    return Poll::Ready(77);
                }
                *self.waker.lock().unwrap() = Some(cx.waker().clone());
                if self.ready.load(Ordering::Acquire) {
                    Poll::Ready(77)
                } else {
                    Poll::Pending
                }
            }
        }
        let ready = Arc::new(AtomicBool::new(false));
        let waker_slot: Arc<Mutex<Option<Waker>>> = Arc::new(Mutex::new(None));
        let (r2, w2) = (Arc::clone(&ready), Arc::clone(&waker_slot));
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            r2.store(true, Ordering::Release);
            if let Some(w) = w2.lock().unwrap().take() {
                w.wake();
            }
        });
        assert_eq!(
            block_on(DelayedReady {
                ready,
                waker: waker_slot
            }),
            77
        );
        t.join().unwrap();

        assert!(matches!(
            map_author_error(AuthorError::Cancelled),
            ModelError::Cancelled
        ));
        assert!(matches!(
            map_author_error(AuthorError::ChildCancelled { call_index: 3 }),
            ModelError::Execution(ref msg) if msg.contains("child operation 3 cancelled")
        ));
        // The runtime tells a function's own no by this beginning (`cl-1827`).
        assert!(matches!(
            map_author_error(AuthorError::Refused("Describe the new Look.".into())),
            ModelError::InvalidInput(ref no) if no == "request_refused: Describe the new Look."
        ));
    }

    /// A GPU that wasn't given back after a call is no want of memory, and which memory was short survives a ladder's end.
    #[test]
    fn only_a_want_of_memory_is_told_as_one() {
        use strassen::{Memory, ShortAt, Shortage, exec::ExecError};
        let lost = map_author_error(AuthorError::ResourceExhausted("gpu_release_refused".into()));
        assert!(matches!(&lost, ModelError::Strassen(strassen::Error::GpuHandover(why)) if why == "gpu_release_refused"), "{lost}");
        for memory in [Memory::Gpu, Memory::Ram] {
            let short = Shortage { asked: Some(5), limit: Some(4), ..Shortage::of(memory, ShortAt::HostRamTier) };
            let (location, last_error) = (String::from("tensor 7"), String::from("OOM"));
            for err in [
                ExecError::OutOfMemory { location, requested_bytes: 5, available_bytes: 0, short },
                ExecError::LadderExhausted { attempted: 3, last_error, short },
            ] {
                let ended = map_author_error(AuthorError::Exec(err));
                assert!(matches!(&ended, ModelError::Strassen(strassen::Error::OutOfMemory(full)) if full.short == short), "{ended}");
            }
        }
    }

    #[test]
    fn failed_lora_switch_rolls_back_and_subsequent_request_renders_requested_lora_cleanly() {
        let mut harness = LocalRunHarness::new().with_text_encoder(MultimodalEchoEncoder);
        let store = Arc::new(CheckpointWeightStore::new());
        let mut eye = vec![0.0_f32; 16];
        for i in 0..4 {
            eye[i * 4 + i] = 1.0;
        }
        store
            .insert_f32("model", "proj.weight", [4, 4], &eye)
            .unwrap();

        let fmt = LoraFormat::StandardLora;
        let lora_a = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "lora_a",
            fmt,
            1.0,
            vec![
                LoraLayerDelta::new(
                    "proj",
                    4,
                    4,
                    1,
                    1.0,
                    vec![1.0, 0.0, 0.0, 0.0],
                    vec![5.0, 0.0, 0.0, 0.0],
                    None,
                    fmt,
                )
                .unwrap(),
            ],
        )));
        let lora_b_bad = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "lora_b_bad",
            fmt,
            1.0,
            vec![
                LoraLayerDelta::new(
                    "proj",
                    4,
                    3,
                    1,
                    1.0,
                    vec![1.0, 0.0, 0.0, 0.0],
                    vec![100.0, 0.0, 0.0],
                    None,
                    fmt,
                )
                .unwrap(),
            ],
        )));

        let env_open = harness.env();
        let mut host = HostAuthorSession::open_inner(&env_open, Arc::clone(&store), false).unwrap();
        drop(env_open);

        let run_once =
            |host: &mut HostAuthorSession, env: &mut InvocationEnv<'_>| -> Result<Vec<f32>> {
                let out = host.run_request(env, 1, |req| {
                    Box::pin(async move {
                        let x = req
                            .import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [1, 4])?)
                            .await?;
                        let y = req.compute(&x, |ops, v| ops.linear("proj", v, 4)).await?;
                        req.readback(&y).await
                    })
                })?;
                Ok(out.to_f32().unwrap())
            };

        let mut env_a1 = harness.env().with_loras(Arc::clone(&lora_a));
        assert_eq!(
            run_once(&mut host, &mut env_a1).unwrap(),
            vec![6.0, 2.0, 3.0, 4.0]
        );
        drop(env_a1);

        let mut env_b = harness.env().with_loras(Arc::clone(&lora_b_bad));
        assert!(run_once(&mut host, &mut env_b).is_err());
        drop(env_b);

        let mut env_a2 = harness.env().with_loras(Arc::clone(&lora_a));
        assert_eq!(
            run_once(&mut host, &mut env_a2).unwrap(),
            vec![6.0, 2.0, 3.0, 4.0]
        );
        drop(env_a2);

        let mut env_empty = harness.env();
        assert_eq!(
            run_once(&mut host, &mut env_empty).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn a_lora_replaces_only_the_weights_it_changes_and_leaves_the_model_as_it_was() {
        let fmt = LoraFormat::StandardLora;
        let lora = |name: &str, layers: &[(&str, f32)]| {
            let layers = layers.iter().map(|&(layer, by)| {
                LoraLayerDelta::new(layer, 4, 4, 1, 1.0, vec![1.0, 0.0, 0.0, 0.0], vec![by, 0.0, 0.0, 0.0], None, fmt).unwrap()
            });
            Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(name, fmt, 1.0, layers.collect())))
        };
        let none = Arc::new(LoraSet::empty());
        let (a, b) = (lora("a", &[("first", 5.0)]), lora("b", &[("first", 0.3), ("second", 7.0)]));
        let words = lora("words", &[("words", 0.7), ("first", 2.0)]);
        let store = || {
            let store = CheckpointWeightStore::new();
            for (layer, by) in [("first", 1.0), ("second", 0.1), ("third", 3.0)] {
                let eye: Vec<f32> = (0..16).map(|i| if i % 5 == 0 { by } else { 0.0 }).collect();
                store.insert_f32("model", format!("{layer}.weight"), [4, 4], &eye).unwrap();
            }
            store.insert_f32("text_encoder", "words.weight", [4, 4], &[0.5; 16]).unwrap();
            Arc::new(store)
        };
        let mut harness = LocalRunHarness::new();
        let open = |env: &InvocationEnv<'_>| HostAuthorSession::open_inner(env, store(), false).unwrap();
        let run = |host: &mut HostAuthorSession, env: &mut InvocationEnv<'_>| -> Vec<u32> {
            let out = host.run_request(env, 1, |req| {
                Box::pin(async move {
                    let x = req.import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [1, 4])?).await?;
                    // As a prompt is encoded: kept for the next run.
                    let words = req.reusable().compute(&x, |ops, v| ops.slot("text_encoder")?.linear("words", v, 4)).await?;
                    let y = req
                        .compute(&words, |ops, v| {
                            let first = ops.linear("first", v, 4)?;
                            let second = ops.linear("second", first, 4)?;
                            ops.linear("third", second, 4)
                        })
                        .await?;
                    req.readback(&y).await
                })
            });
            out.unwrap().to_f32().unwrap().into_iter().map(f32::to_bits).collect()
        };
        let mut shared = open(&harness.env());
        // What each of them changes, or changed, leaves. The last three change the text encoder, and back.
        for (loras, gone) in [(&a, 0), (&none, 1), (&b, 2), (&a, 2), (&none, 1), (&words, 2), (&none, 2), (&words, 2)] {
            let mut env = harness.env().with_loras(Arc::clone(loras));
            let got = run(&mut shared, &mut env);
            let left = shared.last_weight_invalidation();
            assert_eq!(left.evicted_pinned_weights, gone);
            assert_eq!(got, run(&mut open(&env), &mut env), "as in a session that held nothing before");
        }
    }

    #[test]
    fn host_author_session_auto_mounts_registered_llm_arch_and_encodes_on_device() {
        use crate::llm_arch::register_global_llm_arch;
        use crate::native_llm::{
            CozytensorsConfigCtx, LlmArchSpec, MountedArchFacts, ParsedLlmConfig,
        };
        use strassen::llm::prelude::{Kv, Lm, LmOut, Pos, Toks};
        use strassen::prelude::Ops;
        use tensorfs::format::{
            ALIGN, Body, ClassRef, Component, Dtype as CozyDtype, Header, Location, Metadata,
            Tensor as CozyTensor,
        };

        fn tiny_embed_forward<'g>(
            o: &Ops<'g>,
            t: &Toks<'g>,
            _p: &Pos<'g>,
            _kv: &mut Kv<'g>,
        ) -> strassen::prelude::Result<LmOut<'g>> {
            let emb = t.embed(o, "token_embd", 1.0)?;
            let shape = o.shape(emb)?;
            let x = o.reshape(emb, [1, shape[0], shape[1]])?;
            let x = o.tap_layer("l_out", Some(0), x);
            let x = o.tap_layer("result_pre_norm", None, x);
            let _z = o.tap_layer("result_norm", None, x);
            Ok(LmOut {
                logits: None,
                hidden: None,
            })
        }

        const TINY_LM: Lm = Lm {
            forward: tiny_embed_forward,
            media: None,
            draft: None,
            chat_dialect: None,
        };

        struct TinyTeArchSpec;
        impl LlmArchSpec for TinyTeArchSpec {
            fn id(&self) -> &'static str {
                "tiny_test_te"
            }
            fn arch(&self) -> &'static str {
                "test.tiny_te/1"
            }
            fn model(&self) -> &'static Lm {
                &TINY_LM
            }
            fn parse_cozytensors_config(
                &self,
                _ctx: &CozytensorsConfigCtx<'_>,
            ) -> strassen::Result<ParsedLlmConfig> {
                Ok(ParsedLlmConfig {
                    config_json: serde_json::json!({ "layers": 1 }),
                    facts: MountedArchFacts {
                        declared_layers: 1,
                        retained_layers: 1,
                        hidden_size: 8,
                        kv_heads: 1,
                        vocab_size: 16,
                        has_vision: false,
                        video_sample_fps: None,
                        eos_token_ids: vec![],
                        has_mtp_draft: false,
                    },
                })
            }
        }
        static TINY_TE_ARCH: TinyTeArchSpec = TinyTeArchSpec;

        let dir = tempfile::tempdir().unwrap();
        let store_fs = tensorfs::store::Store::shared(dir.path()).unwrap();

        let mut chunk_bytes: Vec<u8> = Vec::new();
        let mut tensors = Vec::new();
        let mut push_f32 = |key: &str, shape: Vec<u64>, val: f32| {
            let aligned = (chunk_bytes.len() as u64).next_multiple_of(ALIGN);
            chunk_bytes.resize(aligned as usize, 0);
            let offset = chunk_bytes.len() as u64;
            let numel: usize = shape.iter().map(|&d| d as usize).product();
            for i in 0..numel {
                let v = val + ((i % 7) as f32) * 0.01;
                chunk_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let length = (numel * 4) as u64;
            tensors.push(CozyTensor {
                key: key.to_owned(),
                dtype: CozyDtype::F32,
                shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset,
                    length,
                }),
            });
        };

        push_f32("token_embd.weight", vec![16, 8], 0.1);
        push_f32("model.layers.0.input_layernorm.weight", vec![8], 1.0);
        let final_len = (chunk_bytes.len() as u64).next_multiple_of(ALIGN);
        chunk_bytes.resize(final_len as usize, 0);
        let chunk_ref = store_fs.put_bytes(&chunk_bytes).unwrap();

        let cfg_map = serde_json::json!({
            "architectures": ["TinyTestTe"],
            "model_type": "tiny_test_te",
            "num_hidden_layers": 1,
            "hidden_size": 8,
            "vocab_size": 16
        })
        .as_object()
        .unwrap()
        .clone();
        let vocab_bytes = serde_json::to_vec(&serde_json::json!({
            "h": 0, "e": 1, "l": 2, "o": 3, "he": 4, "ll": 5, "hello": 6, "Ġ": 7, "w": 8,
            "r": 9, "d": 10, "a": 11, "b": 12, "c": 13, "x": 14, "y": 15
        }))
        .unwrap();
        let merges_bytes = b"#version: 0.2\nh e\nl l\n".to_vec();

        let mut assets = BTreeMap::new();
        assets.insert(
            "processor/vocab.json".into(),
            store_fs.put_bytes(&vocab_bytes).unwrap(),
        );
        assets.insert(
            "processor/merges.txt".into(),
            store_fs.put_bytes(&merges_bytes).unwrap(),
        );

        let te_comp = Component {
            name: "text_encoder".into(),
            class: ClassRef::new("transformers", "4.57.0", "TinyTestTe"),
            config: cfg_map,
            tensors,
            assets,
            config_file: None,
        };
        let tensor_groups = vec![tensorfs::format::GROUP_PINNED_SHARED; te_comp.tensors.len()];
        let groups = BTreeMap::from([(
            tensorfs::format::GROUP_PINNED_SHARED,
            tensorfs::format::GroupMeta {
                kind: tensorfs::format::GroupKind::PinnedShared,
                aligned_bytes: chunk_ref.length,
            },
        )]);
        let hdr = Header::new_v2(
            vec![chunk_ref],
            None,
            vec![tensorfs::format::ComponentV2 {
                component: te_comp,
                arch: "test.tiny_te/1".into(),
                groups,
                tensor_groups,
            }],
            Metadata::new(),
        )
        .unwrap();
        let href = store_fs.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let ckpt = Arc::new(store_fs.checkpoint(&href).unwrap());

        register_global_llm_arch(&TINY_TE_ARCH);
        let mut weights = WeightSlots::new();
        weights.insert_checkpoint("text_encoder", ckpt, Some("text_encoder".into()));

        let ws = Arc::new(CheckpointWeightStore::new());
        let mut eye = vec![0.0_f32; 64];
        for i in 0..8 {
            eye[i * 8 + i] = 1.0;
        }
        ws.insert_f32("model", "dit_proj.weight", [8, 8], &eye)
            .unwrap();
        let mut harness = LocalRunHarness::new();
        let mut env = harness.env();
        let mut host = HostAuthorSession::open_inner(&env, Arc::clone(&ws), false).unwrap();
        let mounted = host
            .try_mount_native_text_encoder_from_weights(&weights, "text_encoder")
            .unwrap()
            .expect("registered text encoder must be discovered through the production host");
        assert_eq!(mounted.arch_id, "tiny_test_te");
        assert!(host.has_native_text_encoder("text_encoder"));
        assert!(ws.contains("text_encoder", "token_embd.weight"));

        let (backend_id, shape, vals) = host
            .run_request(&mut env, 1, |req| {
                Box::pin(async move {
                    let enc = req
                        .encode_text(
                            "text_encoder",
                            &TextEncode::raw(&TINY_LM, "he").with_special(false, false),
                        )
                        .await?;
                    let y = req
                        .compute(&enc.hidden, |ops, h| ops.linear("dit_proj", h, 8))
                        .await?;
                    let rb = req.readback(&y).await?;
                    Ok((enc.meta.backend_id, rb.desc().shape.clone(), rb.to_f32()?))
                })
            })
            .unwrap();

        assert_eq!(backend_id, "strassen-llm");
        assert_eq!(shape, vec![1, 1, 8]);
        assert!(vals.iter().all(|v| v.is_finite()));
        assert!(vals.iter().any(|&v| v.abs() > 1e-4));
    }

    #[test]
    fn monotonic_usable_vram_has_no_cliff_across_12gib_boundary() {
        const MIB: u64 = 1024 * 1024;
        let ws = 32 * MIB;
        let mut prev = 0u64;
        for gib_tenths in (10..=960).step_by(2) {
            let total = (gib_tenths as u64 * 1024 * MIB) / 10;
            let u = compute_monotonic_usable_vram(true, ws, total, None);
            assert!(
                u >= prev,
                "non-monotonic usable VRAM: {total} B gave {u} < prev {prev}"
            );
            assert!(u <= total);
            prev = u;
        }
        let u_12_0 = compute_monotonic_usable_vram(true, ws, 12 * 1024 * MIB, None);
        let u_12_4 = compute_monotonic_usable_vram(true, ws, (124 * 1024 * MIB) / 10, None);
        assert!(
            u_12_4 > u_12_0,
            "12.4 GiB ({u_12_4}) must exceed 12.0 GiB ({u_12_0})"
        );
        let u_6_cap =
            compute_monotonic_usable_vram(true, ws, 24 * 1024 * MIB, Some(6 * 1024 * MIB));
        assert!(u_6_cap < 6 * 1024 * MIB && u_6_cap >= 5 * 1024 * MIB);
    }

    #[test]
    fn build_real_budget_takes_strictest_positive_bound() {
        const MIB: u64 = 1024 * 1024;
        let run = |ctx_grant: Option<u64>, engine_budget: u64, cap: Option<u64>| -> u64 {
            let engine =
                strassen::Engine::cpu_with_vram_budget(strassen::SmArch::Sm89, engine_budget);
            let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&engine));
            if let Some(g) = ctx_grant {
                harness
                    .weights
                    .insert_resource(VRAM_BUDGET_BYTES_RESOURCE_KEY, Arc::new(g));
            }
            let env = harness.env();
            build_real_budget(&env, &engine, cap, 1)
                .unwrap()
                .usable_vram_bytes
        };

        assert_eq!(run(Some(256 * MIB), 128 * MIB, None), 128 * MIB);
        assert_eq!(run(Some(128 * MIB), 256 * MIB, None), 128 * MIB);
        assert_eq!(run(Some(0), 192 * MIB, None), 192 * MIB);
        assert_eq!(run(Some(192 * MIB), 0, None), 192 * MIB);
        assert_eq!(run(None, 0, Some(96 * MIB)), 96 * MIB);
        assert_eq!(run(None, 0, None), CPU_TEST_DEFAULT_BUDGET_BYTES);
    }

    #[test]
    fn stage_entrypoint_media_preserves_rgba_and_alpha_under_max_edge() {
        let dir = tempfile::tempdir().unwrap();
        let img_path = dir.path().join("alpha.png");
        let mut rgba = Vec::with_capacity(16 * 8 * 4);
        for _y in 0..8 {
            for x in 0..16 {
                if x < 8 {
                    rgba.extend_from_slice(&[255, 0, 0, 255]);
                } else {
                    rgba.extend_from_slice(&[0, 0, 0, 0]);
                }
            }
        }
        std::fs::write(
            &img_path,
            strassen_media::image::encode_png_rgba(&rgba, 16, 8).unwrap(),
        )
        .unwrap();

        let store = Arc::new(Mutex::new(ArtifactStore::new()));
        let staged = vec![StagedMediaRegistration {
            artifact_id: "img0".into(),
            path: img_path,
            media_type: "image/png".into(),
        }];
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        stage_entrypoint_media_into_store(
            &store,
            &staged,
            &BTreeMap::new(),
            Some(8),
            &[],
            2.0,
            &cancel,
        )
        .unwrap();
        let guard = store.lock().unwrap();
        let handle = guard.get_image_handle("img0").unwrap();
        let host = guard.resolve_image(&handle).unwrap();
        assert_eq!(host.size(), [8, 4]);
        assert_eq!(host.format(), strassen::prelude::HostPixelFormat::Rgba8);
        let mut saw_opaque = false;
        let mut saw_transparent = false;
        for px in host.bytes().chunks_exact(4) {
            if px[3] > 0 {
                saw_opaque = true;
                assert!(
                    px[0] >= 250 && px[1] == 0 && px[2] == 0,
                    "dark fringe in {px:?}"
                );
            } else {
                saw_transparent = true;
                assert_eq!(px, &[0u8, 0, 0, 0][..]);
            }
        }
        assert!(saw_opaque && saw_transparent);
    }

    #[test]
    fn staged_pictures_keep_their_order_and_the_first_unreadable_one_is_named() {
        let dir = tempfile::tempdir().unwrap();
        let staged = |broken: &[u8]| -> Vec<StagedMediaRegistration> {
            (0..6u8)
                .map(|n| {
                    let path = dir.path().join(format!("{n}.png"));
                    let png = strassen_media::image::encode_png_rgba(&[n, n, n, 255].repeat(4 * 4), 4, 4).unwrap();
                    std::fs::write(&path, if broken.contains(&n) { b"no picture".to_vec() } else { png }).unwrap();
                    StagedMediaRegistration { artifact_id: format!("img{n}"), path, media_type: "image/png".into() }
                })
                .collect()
        };
        let stage = |staged: &[StagedMediaRegistration], canceled: bool| {
            let store = Arc::new(Mutex::new(ArtifactStore::new()));
            let cancel = Arc::new(std::sync::atomic::AtomicBool::new(canceled));
            stage_entrypoint_media_into_store(&store, staged, &BTreeMap::new(), None, &[], 2.0, &cancel).map(|()| store)
        };

        let store = stage(&staged(&[]), false).unwrap();
        let guard = store.lock().unwrap();
        for n in 0..6u8 {
            let handle = guard.get_image_handle(&format!("img{n}")).unwrap();
            assert_eq!(&guard.resolve_image(&handle).unwrap().bytes()[..4], &[n, n, n, 255]);
        }

        let said = stage(&staged(&[2, 5]), false).err().unwrap().to_string();
        assert!(said.contains("img2") && !said.contains("img5"), "{said}");
        assert!(matches!(stage(&staged(&[]), true), Err(ModelError::Cancelled)));
    }

    fn small_checkpoint(
        tfs: &tensorfs::store::Store,
        v2: bool,
        comp_name: &str,
        arch: &str,
        entries: &[(&str, tensorfs::format::Dtype, &[f32])],
    ) -> Arc<tensorfs::store::Checkpoint> {
        use tensorfs::format::{
            Body, ClassRef, Component, ComponentV2, Config, Dtype, GROUP_PINNED_SHARED, GroupKind,
            GroupMeta, Header, Location, Metadata, Tensor,
        };
        let align = tensorfs::format::ALIGN as usize;
        let mut chunk = Vec::new();
        let mut tensors = Vec::new();
        for &(key, ref dt, vals) in entries {
            let rem = chunk.len() % align;
            if rem != 0 {
                chunk.resize(chunk.len() + (align - rem), 0);
            }
            let offset = chunk.len() as u64;
            let s_dt = match dt {
                Dtype::F32 => DType::F32,
                Dtype::F16 => DType::Fp16,
                Dtype::BF16 => DType::Bf16,
                _ => unreachable!(),
            };
            let raw = strassen::author::encode_f32_slice(vals, s_dt).unwrap();
            let len = raw.len() as u64;
            chunk.extend_from_slice(&raw);
            tensors.push(Tensor {
                key: key.into(),
                dtype: dt.clone(),
                shape: vec![vals.len() as u64],
                body: Body::Data(Location {
                    chunk: 0,
                    offset,
                    length: len,
                }),
            });
        }
        let rem = chunk.len() % align;
        if rem != 0 {
            chunk.resize(chunk.len() + (align - rem), 0);
        }
        let obj = tfs.put_bytes(&chunk).unwrap();
        let n = tensors.len();
        let comp = Component {
            name: comp_name.into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let hdr = if v2 {
            Header::new_v2(
                vec![obj.clone()],
                None,
                vec![ComponentV2 {
                    component: comp,
                    arch: arch.into(),
                    groups: BTreeMap::from([(
                        GROUP_PINNED_SHARED,
                        GroupMeta {
                            kind: GroupKind::PinnedShared,
                            aligned_bytes: obj.length,
                        },
                    )]),
                    tensor_groups: vec![GROUP_PINNED_SHARED; n],
                }],
                Metadata::new(),
            )
            .unwrap()
        } else {
            Header::new(vec![obj], None, vec![comp], Metadata::new()).unwrap()
        };
        let href = tfs.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        Arc::new(tfs.checkpoint(&href).unwrap())
    }

    #[test]
    fn a_loaded_session_gets_the_part_it_lacks_and_keeps_the_rest() {
        use strassen::author::WeightResolver as _;
        use tensorfs::format::Dtype;
        use crate::entrypoint_pkg::{EntrypointMountPlan, EntrypointSlotMount, SlotMountKind};

        let dir = tempfile::tempdir().unwrap();
        let tfs = tensorfs::store::Store::shared(dir.path()).unwrap();
        let checkpoint = |key: &str, value: f32| small_checkpoint(&tfs, true, "part", "cozy.test/1", &[(key, Dtype::F32, &[value])]);
        let (model, first, second) = (checkpoint("a", 1.0), checkpoint("a", 2.0), checkpoint("b", 3.0));
        let with = |upscaler: Option<&Arc<tensorfs::store::Checkpoint>>| {
            let mut weights = WeightSlots::new();
            weights.insert_checkpoint("model", Arc::clone(&model), None);
            if let Some(ck) = upscaler {
                weights.insert_checkpoint("upscaler", Arc::clone(ck), None);
            }
            weights
        };
        let slot = |name: &str, required| EntrypointSlotMount {
            slot_name: name.into(),
            weight_slot: name.into(),
            fallback_weight_slots: Vec::new(),
            required,
            kind: SlotMountKind::Custom {
                mount: Arc::new({
                    let name = name.to_owned();
                    move |_, store, weights, _, _| {
                        if let Some(ck) = weights.checkpoint(&name) {
                            store.mount(strassen::author::CheckpointMount::new(&name, Arc::clone(ck), "part")).map_err(map_author_error)?;
                        }
                        Ok(())
                    }
                }),
            },
        };
        let plan = EntrypointMountPlan { default_slot: "model".into(), slots: vec![slot("model", true), slot("upscaler", false)], ..Default::default() };
        let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
        let mut host = HostAuthorSession::open_cpu(strassen::Engine::cpu(strassen::SmArch::Sm89), Arc::clone(&store)).unwrap();

        // A video with a LoRA, its upscale without one and the next video, as one loaded model serves them. The LoRA is a view over the model.
        let view = Arc::new(tensorfs::store::Checkpoint::clone(&small_checkpoint(&tfs, true, "part", "cozy.test/1", &[("a", Dtype::F32, &[1.0]), ("lora", Dtype::F32, &[5.0])])).over(&model.id().sha256));
        let mut video = with(None);
        video.insert_checkpoint("model", view, None);
        host.mount_plan(&video, &plan).unwrap();
        let loaded = store.slot_revisions()["model"];
        assert!(store.resolve("upscaler", "a").is_err());
        host.mount_plan(&with(Some(&first)), &plan).unwrap();
        assert!(store.resolve("upscaler", "a").is_ok());
        let all = store.revision();
        host.mount_plan(&with(None), &plan).unwrap();
        host.mount_plan(&with(Some(&first)), &plan).unwrap();
        assert_eq!(store.revision(), all, "nothing is mounted twice");
        // Another upscaler leaves nothing of the first one.
        host.mount_plan(&with(Some(&second)), &plan).unwrap();
        assert!(store.resolve("upscaler", "a").is_err() && store.resolve("upscaler", "b").is_ok());
        // One that can't be mounted isn't taken for mounted.
        let broken = small_checkpoint(&tfs, true, "another", "cozy.test/1", &[("a", Dtype::F32, &[4.0])]);
        for _ in 0..2 {
            assert!(host.mount_plan(&with(Some(&broken)), &plan).is_err());
        }
        host.mount_plan(&with(Some(&second)), &plan).unwrap();
        assert!(store.resolve("upscaler", "b").is_ok());
        assert_eq!(store.slot_revisions()["model"], loaded, "the model stays as it was loaded");
    }

    #[test]
    fn declarative_checkpoint_component_resolves_arch_aligns_per_key_filters_and_refuses_v1() {
        use strassen::author::WeightResolver as _;
        use strassen::exec::graph::WeightEncoding;
        use tensorfs::format::{Dtype, V2_REQUIRED_ERROR};
        use crate::entrypoint_pkg::{EntrypointMountPlan, EntrypointSlotMount, SlotMountKind};

        let dir = tempfile::tempdir().unwrap();
        let tfs = tensorfs::store::Store::shared(dir.path()).unwrap();

        let make_ckpt = |v2: bool, comp_name: &str, arch: &str, entries: &[(&str, Dtype, &[f32])]| small_checkpoint(&tfs, v2, comp_name, arch, entries);

        let primary_ck = make_ckpt(
            true,
            "main",
            "cozy.test.primary/1",
            &[
                ("conv.weight", Dtype::F16, &[1.0, -2.0]),
                ("rpb.table", Dtype::F16, &[0.25, 0.75]),
                ("train.unused", Dtype::F16, &[9.0, 9.0]),
            ],
        );
        let companion_ck = make_ckpt(
            true,
            "sidecar_vae",
            "cozy.test.vae/1",
            &[("vae.weight", Dtype::BF16, &[0.5, 1.5])],
        );

        let mut weights = WeightSlots::new();
        weights.insert_checkpoint("primary", Arc::clone(&primary_ck), Some("main".into()));
        weights.insert_checkpoint("aux.bundle", Arc::clone(&companion_ck), None);

        let plan = EntrypointMountPlan {
            default_slot: "model".into(),
            slots: vec![
                EntrypointSlotMount {
                    slot_name: "model".into(),
                    weight_slot: "model".into(),
                    fallback_weight_slots: vec!["primary".into()],
                    required: true,
                    kind: SlotMountKind::CheckpointComponent {
                        preferred_components: vec!["model".into()],
                        expected_arch: Some("cozy.test.primary/1"),
                        allow_fallback_component: false,
                        align_dense_float_to: Some(|k| {
                            if k.ends_with(".table") {
                                DType::F32
                            } else {
                                DType::Bf16
                            }
                        }),
                        key_filter: Some(|k| !k.starts_with("train.")),
                        validate_config_json: None,
                        extract_slot_config: None,
                    },
                },
                EntrypointSlotMount {
                    slot_name: "vae".into(),
                    weight_slot: "vae".into(),
                    fallback_weight_slots: vec!["model".into()],
                    required: true,
                    kind: SlotMountKind::CheckpointComponent {
                        preferred_components: vec!["vae".into()],
                        expected_arch: Some("cozy.test.vae/1"),
                        allow_fallback_component: false,
                        align_dense_float_to: Some(|_| DType::Fp16),
                        key_filter: None,
                        validate_config_json: None,
                        extract_slot_config: None,
                    },
                },
            ],
            declared_roles: vec!["model".into(), "vae".into()],
            ..EntrypointMountPlan::default()
        }
        .with_warm_key_from_slots(&weights);

        let wk = plan.warm_key.as_ref().expect("warm_key populated");
        assert_eq!(wk.primary_sha.as_deref(), Some(primary_ck.id().sha256.as_str()));
        assert_eq!(
            wk.vae_tag.as_deref(),
            Some(format!("{}:sidecar_vae", companion_ck.id().sha256).as_str())
        );

        let ws = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
        let mut host = HostAuthorSession::open_cpu(
            strassen::Engine::cpu(strassen::SmArch::Sm89),
            Arc::clone(&ws),
        )
        .unwrap();
        host.mount_plan(&weights, &plan).unwrap();

        assert_eq!(ws.resolve("model", "conv.weight").unwrap().encoding, WeightEncoding::Bf16);
        assert_eq!(ws.resolve("model", "rpb.table").unwrap().encoding, WeightEncoding::F32);
        assert!(ws.resolve("model", "train.unused").is_err());
        assert_eq!(ws.resolve("vae", "vae.weight").unwrap().encoding, WeightEncoding::F16);

        // Fallback slot honors its bound component hint even when `expected_arch` is None.
        let mut hint_weights = WeightSlots::new();
        hint_weights.insert_checkpoint("fallback.leaf", Arc::clone(&primary_ck), Some("main".into()));
        let hint_plan = EntrypointMountPlan {
            default_slot: "model".into(),
            slots: vec![EntrypointSlotMount {
                slot_name: "model".into(),
                weight_slot: "model".into(),
                fallback_weight_slots: vec!["leaf".into()],
                required: true,
                kind: SlotMountKind::CheckpointComponent {
                    preferred_components: vec!["absent".into()],
                    expected_arch: None,
                    allow_fallback_component: false,
                    align_dense_float_to: None,
                    key_filter: None,
                    validate_config_json: None,
                    extract_slot_config: None,
                },
            }],
            ..EntrypointMountPlan::default()
        };
        let mut host_hint = HostAuthorSession::open_cpu(
            strassen::Engine::cpu(strassen::SmArch::Sm89),
            Arc::new(CheckpointWeightStore::new().with_strict_slots(true)),
        )
        .unwrap();
        host_hint.mount_plan(&hint_weights, &hint_plan).unwrap();

        // Wrong v2 arch is refused loudly.
        let mut wrong_arch_plan = plan.clone();
        if let SlotMountKind::CheckpointComponent { expected_arch, .. } =
            &mut wrong_arch_plan.slots[0].kind
        {
            *expected_arch = Some("cozy.test.nonexistent/1");
        }
        let err = host.mount_plan(&weights, &wrong_arch_plan).unwrap_err();
        assert!(err.to_string().contains("cozy.test.nonexistent/1"), "{err}");

        // Legacy v1 checkpoint is refused loudly with V2_REQUIRED_ERROR.
        let v1_ck = make_ckpt(false, "main", "", &[("conv.weight", Dtype::F16, &[1.0])]);
        let mut v1_weights = WeightSlots::new();
        v1_weights.insert_checkpoint("model", v1_ck, None);
        let v1_err = host.mount_plan(&v1_weights, &plan).unwrap_err();
        assert!(v1_err.to_string().contains(V2_REQUIRED_ERROR), "{v1_err}");
    }

    #[test]
    fn build_text_encode_request_propagates_overflow_policy() {
        use strassen::llm::prelude::{Kv, Lm, LmOut, Pos, Toks};
        use strassen::prelude::{Ops, Overflow, TextEncode};
        fn dummy_forward<'g>(
            _ops: &Ops<'g>,
            _toks: &Toks<'g>,
            _pos: &Pos<'g>,
            _kv: &mut Kv<'g>,
        ) -> strassen::prelude::Result<LmOut<'g>> {
            Ok(LmOut {
                logits: None,
                hidden: None,
            })
        }
        static DUMMY_LM: Lm = Lm {
            forward: dummy_forward,
            media: None,
            draft: None,
            chat_dialect: None,
        };
        let artifacts = ArtifactStore::new();
        let spec_fail = TextEncode::raw(&DUMMY_LM, "hello")
            .with_max_tokens(2048)
            .with_overflow(Overflow::Fail);
        let req_fail = build_text_encode_request(&spec_fail, None, &artifacts).unwrap();
        assert_eq!(req_fail.max_tokens, 2048);
        assert!(req_fail.fail_on_overflow);

        let spec_trunc = TextEncode::raw(&DUMMY_LM, "hello")
            .with_max_tokens(2048)
            .with_overflow(Overflow::Truncate);
        let req_trunc = build_text_encode_request(&spec_trunc, None, &artifacts).unwrap();
        assert!(!req_trunc.fail_on_overflow);
    }

    /// Regression for MUST-FIX #1: a live `ShrinkVram` or `ExpandVram` committed before
    /// `HostAuthorSession::run_request_configured` (or still pending on `LiveVramCapController`)
    /// must NOT be clobbered back to stale `InvokeMeta.vram_cap_bytes` / `WeightSlots` values.
    #[test]
    fn run_request_configured_reconciles_mid_setup_shrink_and_expand_over_stale_invoke_meta() {
        const GIB: u64 = 1 << 30;
        let engine = strassen::Engine::cpu_with_vram_budget(strassen::SmArch::Sm120, 96 * GIB);
        let store = Arc::new(CheckpointWeightStore::new());
        store
            .insert_f32("model", "proj.weight", [4, 4], &[1.0; 16])
            .unwrap();

        let ctrl = strassen::LiveVramCapController::new_arc();
        let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&engine));
        harness
            .weights
            .insert_resource(VRAM_CAP_BYTES_RESOURCE_KEY, Arc::new(94 * GIB));
        harness
            .weights
            .insert_resource(VRAM_BUDGET_BYTES_RESOURCE_KEY, Arc::new(94 * GIB));

        let mut env = harness.env().with_invoke_meta(InvokeMeta {
            vram_cap_bytes: Some(94 * GIB),
            ..Default::default()
        });
        let mut host = HostAuthorSession::open_inner(&env, store, false).unwrap();
        host.set_vram_cap_controller(Some(Arc::clone(&ctrl)));

        // 1. Mid-setup ShrinkVram(47 GiB) committed before `run_request_configured` while `env`
        //    still holds stale `94 GiB` in `InvokeMeta` and `WeightSlots`.
        ctrl.request_cap(Some(47 * GIB), 1);
        assert!(host.apply_pending_live_vram_cap());
        assert_eq!(host.applied_vram_cap_bytes(), Some(47 * GIB));
        assert_eq!(engine.vram_budget_bytes(), 47 * GIB);

        let res1 = host
            .run_request(&mut env, 1, |req| {
                Box::pin(async move {
                    let x = req.import(HostTensor::from_f32(&[1.0; 4], [1, 4])?).await?;
                    let y = req.compute(&x, |ops, v| ops.linear("proj", v, 4)).await?;
                    req.readback(&y).await
                })
            })
            .unwrap();
        assert_eq!(res1.to_f32().unwrap(), vec![4.0; 4]);
        assert_eq!(
            host.applied_vram_cap_bytes(),
            Some(47 * GIB),
            "stale 94 GiB InvokeMeta must not clobber committed 47 GiB ShrinkVram"
        );
        assert_eq!(engine.vram_budget_bytes(), 47 * GIB);
        assert_eq!(
            host.core.session.lock().unwrap().backend().oom_limit_bytes(),
            Some(47 * GIB)
        );
        assert_eq!(host.last_request_spec.hw_budget.vram_cap_bytes, Some(47 * GIB));
        assert_eq!(host.last_request_spec.hw_budget.usable_vram_bytes, 47 * GIB);

        // 2. Mid-setup ExpandVram(94 GiB) pending/committed while a new `env` still carries stale
        //    `47 GiB` in `InvokeMeta` and `WeightSlots`: must widen cleanly to `94 GiB`.
        let mut harness2 = LocalRunHarness::new().with_engine(Arc::clone(&engine));
        harness2
            .weights
            .insert_resource(VRAM_CAP_BYTES_RESOURCE_KEY, Arc::new(47 * GIB));
        harness2
            .weights
            .insert_resource(VRAM_BUDGET_BYTES_RESOURCE_KEY, Arc::new(47 * GIB));
        let mut env2 = harness2.env().with_invoke_meta(InvokeMeta {
            vram_cap_bytes: Some(47 * GIB),
            ..Default::default()
        });

        ctrl.request_cap(Some(94 * GIB), 2);
        let res2 = host
            .run_request(&mut env2, 1, |req| {
                Box::pin(async move {
                    let x = req.import(HostTensor::from_f32(&[1.0; 4], [1, 4])?).await?;
                    let y = req.compute(&x, |ops, v| ops.linear("proj", v, 4)).await?;
                    req.readback(&y).await
                })
            })
            .unwrap();
        assert_eq!(res2.to_f32().unwrap(), vec![4.0; 4]);
        assert_eq!(
            host.applied_vram_cap_bytes(),
            Some(94 * GIB),
            "stale 47 GiB InvokeMeta must not block pending 94 GiB ExpandVram"
        );
        assert_eq!(engine.vram_budget_bytes(), 94 * GIB);
        assert_eq!(
            host.core.session.lock().unwrap().backend().oom_limit_bytes(),
            Some(94 * GIB)
        );
        assert_eq!(host.last_request_spec.hw_budget.vram_cap_bytes, Some(94 * GIB));
        assert_eq!(host.last_request_spec.hw_budget.usable_vram_bytes, 94 * GIB);
    }
}
