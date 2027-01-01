//! Unified Strassen execution host core (`ExecHostCore`) shared by [`crate::HostAuthorSession`]
//! and [`crate::WorkerLlmHost`].
//!
//! Single authority for:
//! - `Engine` / `CheckpointWeightStore` / `BakedWeightCache` / `AuthorSession` / `LiveExecBackend`
//!   lifecycle and monotonic hardware VRAM budgeting.
//! - Mounted slot registry (`default_slot`, `slot_configs`, `session_resources`, `tokenizers`,
//!   `declared_roles`, `native_llm_slot`).
//! - Atomic LoRA / DoRA / companion-slice synchronization (`active_lora_fp`, `sync_loras`,
//!   canonical HF→GGUF key mapping, and failure rollback).
//! - Lock-free residency telemetry atomics ([`ResidencyAtomics`]) and deterministic idle
//!   reclamation (`WarmCacheReclaimGuard`, [`reclaim_idle_session`], `forget_project`,
//!   `release_scratch`, `demote`, `reclaim_idle`).
//! - Base [`SessionRequestHost`] builder and staged media registration.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `gpu-worker` dependency.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::Value;
use strassen::Engine;
use strassen::adapter::{LoraAdapter, LoraSet};
use strassen::author::facade::SessionRequestHost;
use strassen::author::{
    AdapterOverlay, ArtifactStore, AuthorError, AuthorResult, AuthorSession, CheckpointWeightStore, ComputeHost,
    HostTensor, OperationId, RequestSpec, WeightInvalidationSummary, WeightResolver, WeightSlot,
};
use strassen::engine::{ProcessGroup, WarmCacheReclaimGuard};
use strassen::exec::{
    BakedWeightCache, BakedWeightCacheStats, ExecError, HardwareBudget, LiveBackendConfig,
    LiveBackendStats, LiveExecBackend, PinnedDmaConfig, compute_lora_set_digest,
};
use strassen::author::{StagedVideo, UnpackedVideo};
use strassen::prelude::{DType, HostImage, RationalFps, TensorDesc, VideoSpec};
use strassen::tokenizer::Tokenizer;
use strassen_media::image::{decode_image_file_rgba, probe_file};
use strassen_media::mux::Mp4Reader;
use strassen_media::resize::fit_resize_rgba8_lanczos;

use crate::entrypoint_pkg::{StagedMediaRegistration, StagedVideoRegistration};
use crate::error::{ModelError, Result};
use crate::native_llm::{
    DEFAULT_VIDEO_SAMPLE_FPS, LLM_RUNTIME_RESOURCE_KEY, MountedLlmRuntime, MountedNativeLlm,
    check_generative_llm_checkpoint_header, load_checkpoint_prompt_formatter,
    load_checkpoint_system_prompt, mount_cozytensors_llm_into_store,
};

pub(crate) const CPU_TEST_DEFAULT_BUDGET_BYTES: u64 = 64 * 1024 * 1024;

/// Lock-free GPU residency counters mirrored from [`AuthorSession`] for `varena` `WarmCache`
/// estimation and host status queries without acquiring the session mutex.
#[derive(Debug, Default)]
pub(crate) struct ResidencyAtomics {
    pinned_bytes: AtomicU64,
    scratch_bytes: AtomicU64,
    tensor_bytes: AtomicU64,
    host_ram_tier_in_use: AtomicBool,
}

impl ResidencyAtomics {
    /// Snapshot residency counters from a locked [`AuthorSession`].
    pub(crate) fn sync_from_session(&self, sess: &AuthorSession) {
        self.pinned_bytes
            .store(sess.backend().resident_pinned_bytes(), Ordering::Release);
        self.scratch_bytes.store(
            sess.backend().idle_scratch_bytes() as u64,
            Ordering::Release,
        );
        self.tensor_bytes.store(
            sess.tensor_store().resident_tensor_bytes(),
            Ordering::Release,
        );
        self.host_ram_tier_in_use.store(
            sess.tensor_store().host_ram_tier_bytes() > 0 || sess.backend().keeps_experts_in_ram(),
            Ordering::Release,
        );
    }

    #[inline]
    pub(crate) fn pinned_bytes(&self) -> u64 {
        self.pinned_bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn scratch_bytes(&self) -> u64 {
        self.scratch_bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn tensor_bytes(&self) -> u64 {
        self.tensor_bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn host_ram_tier_in_use(&self) -> bool {
        self.host_ram_tier_in_use.load(Ordering::Acquire)
    }

    /// Total settled GPU bytes across pinned weights, idle scratch/arena, and cached device tensors.
    #[inline]
    pub(crate) fn total_gpu_bytes(&self) -> u64 {
        self.pinned_bytes()
            .saturating_add(self.scratch_bytes())
            .saturating_add(self.tensor_bytes())
    }
}

/// Exact GPU memory reclamation breakdown returned by idle reclaim hooks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IdleReclaimReport {
    /// Pinned weight bytes retired from `LiveExecBackend` (`before - after`).
    pub retired_pinned_bytes: usize,
    /// Activation arena / scratch bytes retired from `LiveExecBackend` (`before - after`).
    pub retired_arena_bytes: usize,
    /// Cached LLM prefix / device tensor bytes released from `DeviceTensorStore` (`before - after`).
    pub retired_tensor_bytes: usize,
}

impl IdleReclaimReport {
    /// Total bytes released across backend pinned/arena/tensor storage.
    #[inline]
    pub const fn total_released_bytes(&self) -> usize {
        self.retired_pinned_bytes
            .saturating_add(self.retired_arena_bytes)
            .saturating_add(self.retired_tensor_bytes)
    }
}

pub(crate) fn map_author_error(err: AuthorError) -> ModelError {
    if let Some(full) = err.out_of_memory() {
        return ModelError::Strassen(strassen::Error::OutOfMemory(full));
    }
    match err {
        AuthorError::Cancelled
        | AuthorError::Exec(ExecError::Cancelled)
        | AuthorError::Strassen(strassen::Error::Cancelled) => ModelError::Cancelled,
        AuthorError::Paused {
            state,
            next_step,
            total_steps,
        } => ModelError::Paused {
            state,
            next_step,
            total_steps,
        },
        // Child-local cancel MUST NOT be conflated with parent request cancellation (R-A S9).
        AuthorError::ChildCancelled { call_index } => {
            ModelError::Execution(format!("child operation {call_index} cancelled"))
        }
        AuthorError::ResourceExhausted(msg) => ModelError::Strassen(strassen::Error::GpuHandover(msg)),
        AuthorError::Exec(ExecError::Backend { context, detail }) => {
            ModelError::Strassen(strassen::Error::Kernel(format!("{context}: {detail}")))
        }
        err @ AuthorError::ContextLengthExceeded { .. } => ModelError::InvalidInput(err.to_string()),
        AuthorError::Refused(words) => ModelError::InvalidInput(format!("{}: {words}", AuthorError::REFUSED)),
        AuthorError::Unsupported { op, detail } => {
            ModelError::Strassen(strassen::Error::Unsupported(format!("{op}: {detail}")))
        }
        AuthorError::Exec(ExecError::Unsupported { context, detail }) => {
            ModelError::Strassen(strassen::Error::Unsupported(format!("{context}: {detail}")))
        }
        AuthorError::Strassen(e) => ModelError::from(e),
        other => ModelError::Execution(other.to_string()),
    }
}

/// A call's input video, unpacked with its real `ffprobe` FPS and per-frame times when it's asked for.
#[derive(Debug)]
struct InputVideo {
    staged: StagedVideoRegistration,
    default_vision_fps: f64,
    cancel: Arc<AtomicBool>,
}

impl StagedVideo for InputVideo {
    fn unpack(&self) -> AuthorResult<UnpackedVideo> {
        let vid = &self.staged;
        let failed = |detail: String| AuthorError::InvalidOp { op: format!("decode staged video `{}`", vid.artifact_id), detail };
        let source_fps = Mp4Reader::probe(&vid.path)
            .ok()
            .filter(|p| p.fps_num > 0 && p.fps_den > 0)
            .map(|p| RationalFps::new(p.fps_num, p.fps_den))
            .unwrap_or_else(|| RationalFps::new((self.default_vision_fps * 1000.0).round().max(1.0) as u32, 1000));
        let (frames, frame_times_secs) = Mp4Reader::sample_video_frames_rgb8(
            &vid.path,
            vid.fps,
            vid.min_frames,
            vid.max_frames,
            vid.max_edge,
            vid.video_end,
            Some(&self.cancel),
        )
        .map_err(|e| match self.cancel.load(Ordering::Acquire) {
            true => AuthorError::Cancelled,
            false => failed(format!("{}: {e}", vid.path.display())),
        })?;
        let first = frames.first().ok_or_else(|| failed("it has no frames".into()))?;
        let spec = VideoSpec::mp4(first.width as u32, first.height as u32, source_fps);
        let frames = frames
            .into_iter()
            .map(|f| HostTensor::from_raw(TensorDesc::contiguous(vec![f.height, f.width, 3], DType::U8), f.data))
            .collect::<AuthorResult<_>>()?;
        Ok(UnpackedVideo { spec, frames, frame_times_secs })
    }
}

/// How many staged pictures are decoded side by side, and their pixels in all: each pixel takes up to 8 bytes meanwhile.
const PICTURES_AT_ONCE: usize = 4;
const PIXELS_AT_ONCE: u64 = 50_000_000;

/// How many of `images`, from the first, are decoded side by side. Always one: a picture too large, or of no known size, goes alone.
fn side_by_side(images: &[&StagedMediaRegistration]) -> usize {
    let mut room = PIXELS_AT_ONCE;
    let fit = images.iter().take(PICTURES_AT_ONCE).take_while(|staged| {
        let pixels = probe_file(&staged.path).map(|header| header.pixels());
        let left = pixels.and_then(|pixels| room.checked_sub(pixels));
        room = left.unwrap_or(0);
        left.is_some()
    });
    fit.count().max(1)
}

/// Stage declared images as RGBA8 (with optional premultiplied-alpha Lanczos3 max-edge resize) into the
/// caller-owned artifact store, and videos as [`InputVideo`]s.
pub(crate) fn stage_entrypoint_media_into_store(
    artifacts: &Arc<Mutex<ArtifactStore>>,
    images: &[StagedMediaRegistration],
    image_digests: &BTreeMap<String, String>,
    image_max_edge: Option<u32>,
    videos: &[StagedVideoRegistration],
    default_vision_fps: f64,
    cancel: &Arc<AtomicBool>,
) -> Result<()> {
    let images: Vec<_> = images
        .iter()
        .filter(|staged| staged.media_type.is_empty() || staged.media_type.starts_with("image/"))
        .collect();
    let mut rest = images.as_slice();
    while !rest.is_empty() {
        if cancel.load(Ordering::Acquire) {
            return Err(ModelError::Cancelled);
        }
        let (some, later) = rest.split_at(side_by_side(rest));
        rest = later;
        let decoded: Vec<_> = std::thread::scope(|scope| {
            let each: Vec<_> = some
                .iter()
                .map(|staged| scope.spawn(|| decode_staged_image(staged, image_digests, image_max_edge)))
                .collect();
            each.into_iter()
                .map(|one| one.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
                .collect()
        });
        for (staged, picture) in some.iter().zip(decoded) {
            let (host_img, precomputed_digest) = picture?;
            artifacts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .register_staged_image_with_digest(
                    &staged.artifact_id,
                    &staged.media_type,
                    host_img,
                    precomputed_digest,
                )
                .map_err(map_author_error)?;
        }
    }
    let mut store = artifacts.lock().unwrap_or_else(|e| e.into_inner());
    for staged in videos {
        let video = InputVideo { staged: staged.clone(), default_vision_fps, cancel: Arc::clone(cancel) };
        store.stage_video(&staged.artifact_id, Arc::new(video)).map_err(map_author_error)?;
    }
    Ok(())
}

/// A staged picture's pixels, no longer than `max_edge`, with its file's digest while they are the file's own.
fn decode_staged_image(
    staged: &StagedMediaRegistration,
    digests: &BTreeMap<String, String>,
    max_edge: Option<u32>,
) -> Result<(HostImage, Option<[u8; 32]>)> {
    let (width, height, rgba) = decode_image_file_rgba(&staged.path).map_err(|e| {
        ModelError::Execution(format!(
            "decode staged image `{}` ({}): {e}",
            staged.artifact_id,
            staged.path.display()
        ))
    })?;
    let (width, height, rgba, digest) = match max_edge {
        Some(lim) if lim > 0 && width.max(height) > lim => {
            let (dw, dh, resized) =
                fit_resize_rgba8_lanczos(rgba, width, height, lim).map_err(|e| {
                    ModelError::Execution(format!(
                        "resize staged image `{}` to max_edge={lim}: {e}",
                        staged.artifact_id
                    ))
                })?;
            (dw, dh, resized, None)
        }
        _ => {
            let digest = digests.get(&staged.artifact_id);
            (width, height, rgba, digest.and_then(|s| crate::staged_media::parse_sha256_bytes(s)))
        }
    };
    Ok((HostImage::from_rgba8(width, height, rgba).map_err(map_author_error)?, digest))
}

/// Canonicalize & validate requested LLM LoRA adapters (e.g. `magic_prompt_lora`) against mounted
/// weights in `store`, mapping HF PEFT keys -> mounted GGUF/Strassen keys and refusing empty or
/// unmatched adapters loudly (NEVER silently ignoring LoRAs).
pub(crate) fn canonicalize_llm_lora_set(
    store: &CheckpointWeightStore,
    slot_name: &str,
    mounted: &MountedNativeLlm,
    loras: &LoraSet,
) -> Result<LoraSet> {
    let arch_label = mounted.arch_id;
    let key_map = mounted.spec.weight_key_map();
    let resolve_stem = |raw_target: &str| -> Option<String> {
        let trimmed = raw_target.trim().trim_end_matches(".weight");
        if store.contains(slot_name, &format!("{trimmed}.weight")) {
            return Some(trimmed.to_owned());
        }
        let stripped = trimmed
            .strip_prefix("base_model.model.")
            .or_else(|| trimmed.strip_prefix("base_model."))
            .unwrap_or(trimmed);
        if store.contains(slot_name, &format!("{stripped}.weight")) {
            return Some(stripped.to_owned());
        }
        if let Some(mapped) = key_map.and_then(|map| map(&format!("{stripped}.weight")))
            && store.contains(slot_name, &mapped)
        {
            return Some(mapped.trim_end_matches(".weight").to_owned());
        }
        None
    };

    let mut canonical = LoraSet::empty();
    for adapter in loras.adapters() {
        if adapter.is_empty() {
            return Err(ModelError::Strassen(strassen::Error::Unsupported(format!(
                "LLM LoRA `{}` contains 0 layer deltas; refusing to ignore empty LoRA",
                adapter.name
            ))));
        }
        let mut unmatched = Vec::new();
        let mut mapped_layers = Vec::with_capacity(adapter.len());
        for target_key in adapter.target_modules() {
            let Some(delta) = adapter.get(target_key) else {
                continue;
            };
            if let Some(stem) = resolve_stem(&delta.target_module) {
                if let Some(why) = mounted.spec.refuses_lora(&mounted.config_json, &stem) {
                    return Err(ModelError::Strassen(strassen::Error::Unsupported(format!(
                        "LLM LoRA `{}` changes `{}`: {why}",
                        adapter.name, delta.target_module
                    ))));
                }
                let mut d = delta.clone();
                d.target_module = stem;
                mapped_layers.push(d);
            } else if unmatched.len() < 8 {
                unmatched.push(delta.target_module.clone());
            }
        }
        if !unmatched.is_empty() {
            return Err(ModelError::Strassen(strassen::Error::Unsupported(format!(
                "LLM LoRA `{}` targets unmatched weight(s) absent from mounted `{arch_label}` checkpoint: {:?}; refusing to ignore unsupported LoRA",
                adapter.name, unmatched
            ))));
        }
        canonical.push(LoraAdapter::from_layers(
            adapter.name.clone(),
            adapter.format,
            adapter.strength,
            mapped_layers,
        ));
    }
    Ok(canonical)
}

/// Mount a generative native LLM checkpoint slot into `store` with upfront header validation
/// and build the typed, session-scoped runtime used by all entrypoints.
pub(crate) fn mount_native_llm_checkpoint_slot(
    store: &CheckpointWeightStore,
    slot_name: &str,
    ckpt: &Arc<tensorfs::store::Checkpoint>,
    component: Option<&str>,
) -> Result<(MountedNativeLlm, MountedLlmRuntime)> {
    let (_spec, comp_name) =
        check_generative_llm_checkpoint_header(ckpt, component).map_err(|e| match e {
            strassen::Error::Unsupported(_) => {
                ModelError::LlmUnavailable(cozy_plugin_spec::LlmUnavailable)
            }
            other => ModelError::Strassen(other),
        })?;
    let mounted = mount_cozytensors_llm_into_store(store, slot_name, ckpt, Some(&comp_name), false)
        .map_err(|e| match e {
            strassen::Error::Unsupported(_) => {
                ModelError::LlmUnavailable(cozy_plugin_spec::LlmUnavailable)
            }
            other => ModelError::Strassen(other),
        })?;
    let default_system_prompt = load_checkpoint_system_prompt(ckpt, Some(&comp_name));
    let prompt_formatter = load_checkpoint_prompt_formatter(ckpt, Some(&comp_name));
    let runtime = mounted.runtime(slot_name, default_system_prompt, prompt_formatter);
    Ok((mounted, runtime))
}

/// Compute strictly monotonic usable VRAM for CUDA planning after reserving measured cuBLAS
/// workspace + CUDA context/cuDNN runtime headroom (`#5415` review #8).
pub(crate) fn compute_monotonic_usable_vram(
    is_cuda: bool,
    measured_ws_bytes: u64,
    raw_usable: u64,
    vram_cap_bytes: Option<u64>,
) -> u64 {
    const MIB: u64 = 1024 * 1024;
    const MIN_CUDA_OVERHEAD: u64 = 384 * MIB;
    const MAX_CUDA_RESERVE: u64 = 1536 * MIB;

    let capped = match vram_cap_bytes {
        Some(cap) if cap > 0 => raw_usable.min(cap),
        _ => raw_usable,
    };
    if !is_cuda {
        return capped;
    }
    let base_floor = measured_ws_bytes.saturating_add(MIN_CUDA_OVERHEAD);
    let proportional = capped / 16;
    let reserve = proportional
        .max(base_floor)
        .min(MAX_CUDA_RESERVE)
        .min(capped / 4);
    capped.saturating_sub(reserve)
}

/// Apply the same device budget and measured workspace allowance for nested services.
#[doc(hidden)]
pub fn build_engine_budget(
    engine: &Engine,
    vram_cap_bytes: Option<u64>,
    steps_hint: usize,
) -> Result<HardwareBudget> {
    build_budget_with_grant(engine, None, vram_cap_bytes, steps_hint)
}

pub(crate) fn build_budget_with_grant(
    engine: &Engine,
    grant_bytes: Option<u64>,
    vram_cap_bytes: Option<u64>,
    steps_hint: usize,
) -> Result<HardwareBudget> {
    let grant = grant_bytes.filter(|&b| b > 0);
    let engine_budget = Some(engine.vram_budget_bytes()).filter(|&b| b > 0);
    let live_free = engine
        .mem_info()
        .map(|(used, total)| total.saturating_sub(used))
        .filter(|&b| b > 0);

    let raw_usable = match [grant, engine_budget]
        .into_iter()
        .flatten()
        .min()
        .or(live_free)
    {
        Some(bytes) => bytes,
        None if engine.is_cuda() => {
            return Err(ModelError::Execution(
                "cannot resolve real GPU VRAM grant: InvocationEnv grant, Engine::vram_budget_bytes(), and Engine::mem_info() all reported 0"
                    .into(),
            ));
        }
        None => vram_cap_bytes.unwrap_or(CPU_TEST_DEFAULT_BUDGET_BYTES),
    };

    let usable_vram_bytes = compute_monotonic_usable_vram(
        engine.is_cuda(),
        engine.cuda_workspace_overhead_bytes(),
        raw_usable,
        vram_cap_bytes,
    );
    Ok(HardwareBudget {
        usable_vram_bytes,
        vram_cap_bytes,
        steps: steps_hint.max(1),
    })
}

pub(crate) fn build_live_backend(
    engine: Arc<Engine>,
    enable_cuda_graphs: bool,
    oom_limit_bytes: Option<u64>,
    require_cuda: bool,
    process_group: Option<Arc<ProcessGroup>>,
) -> Result<LiveExecBackend> {
    let config = LiveBackendConfig {
        enable_cuda_graphs,
        oom_limit_bytes,
    };
    let mut backend = if require_cuda {
        LiveExecBackend::with_config_cuda(engine, config)
            .map_err(|e| ModelError::Execution(e.to_string()))?
    } else {
        LiveExecBackend::with_config(engine, config)
    };
    backend.set_pinned_dma_config(PinnedDmaConfig::default());
    backend.set_retain_pinned_within_budget(true);
    if let Some(pg) = process_group {
        backend.set_process_group(Some(pg));
    }
    Ok(backend)
}

/// What [`reclaim_idle_session`] could give back now: nothing while the session runs.
pub(crate) fn idle_session_bytes(session: &Mutex<AuthorSession>, residency: &ResidencyAtomics) -> usize {
    session.try_lock().map_or(0, |_| residency.total_gpu_bytes() as usize)
}

/// Non-blocking idle-session reclaim callback invoked from `varena::HookPriority::WarmCache`.
///
/// Uses `try_lock` so active execution paths never recursively deadlock; `DeviceBuf` drops
/// enqueue stream-fenced `PersistentPool` retirements credited by `varena` after the callback.
pub(crate) fn reclaim_idle_session(
    target: usize,
    session: &Mutex<AuthorSession>,
    residency: &ResidencyAtomics,
) -> usize {
    let Ok(mut sess) = session.try_lock() else {
        return 0;
    };
    let before = (sess.backend().resident_pinned_bytes() as usize)
        .saturating_add(sess.backend().idle_scratch_bytes())
        .saturating_add(sess.tensor_store().resident_tensor_bytes() as usize);
    if before > 0 && target > 0 {
        sess.reclaim_idle_storage(target);
    }
    residency.sync_from_session(&sess);
    // DeviceBuf drops enqueue stream-fenced PersistentPool retirements. Varena credits
    // the actual slabs after this callback, once their retirement fences have completed.
    0
}

/// Lets go of weights with a LoRA worked in that an idle session keeps in RAM, as much as the computer is `short` of: they can be made
/// again. They don't count in the budget for page-locked RAM, so with enough RAM nothing would be gained. Says whether any went.
fn give_idle_ram(session: &Mutex<AuthorSession>, copies: &BakedWeightCache, short: &dyn Fn() -> u64) -> bool {
    let Ok(_idle) = session.try_lock() else {
        return false;
    };
    let mut gave = 0;
    while let lacks @ 1.. = short() {
        match copies.give_ram(lacks) {
            0 => break,
            more => gave += more,
        }
    }
    if gave > 0 {
        tracing::info!(gave_mib = gave >> 20, "an idle model's weights with a LoRA worked in make way in RAM");
    }
    gave > 0
}

fn compute_companion_slices_digest(
    slot_slices: Option<(&str, &str, Option<&HostTensor>)>,
    slot_config: Option<&(&str, Option<Value>)>,
) -> [u8; 32] {
    let mut h = tensorfs::sha256::Sha256::new();
    h.update(b"strassen_model.companion_slices/1:");
    match slot_slices {
        None => h.update(&[0]),
        Some((slot, prefix, maybe_tensor)) => {
            h.update(&[1]);
            h.update(&(slot.len() as u64).to_le_bytes());
            h.update(slot.as_bytes());
            h.update(&(prefix.len() as u64).to_le_bytes());
            h.update(prefix.as_bytes());
            match maybe_tensor {
                None => h.update(&[0]),
                Some(t) => {
                    h.update(&[1]);
                    let dt = format!("{:?}", t.dtype());
                    h.update(&(dt.len() as u64).to_le_bytes());
                    h.update(dt.as_bytes());
                    h.update(&(t.shape().len() as u64).to_le_bytes());
                    for &dim in t.shape() {
                        h.update(&(dim as u64).to_le_bytes());
                    }
                    h.update(t.bytes());
                }
            }
        }
    }
    match slot_config {
        None => h.update(&[0]),
        Some((slot, maybe_cfg)) => {
            h.update(&[1]);
            h.update(&(slot.len() as u64).to_le_bytes());
            h.update(slot.as_bytes());
            match maybe_cfg {
                None => h.update(&[0]),
                Some(v) => {
                    h.update(&[1]);
                    if let Ok(bytes) = serde_json::to_vec(v) {
                        h.update(&bytes);
                    }
                }
            }
        }
    }
    h.finish()
}

/// Shared execution-host state composed by both [`crate::HostAuthorSession`] and
/// [`crate::WorkerLlmHost`].
pub(crate) struct ExecHostCore {
    pub(crate) session: Arc<Mutex<AuthorSession>>,
    pub(crate) engine: Arc<Engine>,
    pub(crate) store: Arc<CheckpointWeightStore>,
    pub(crate) baked_cache: Arc<BakedWeightCache>,
    pub(crate) residency: Arc<ResidencyAtomics>,
    pub(crate) default_slot: String,
    pub(crate) slot_configs: BTreeMap<String, Value>,
    pub(crate) session_resources: BTreeMap<String, Arc<dyn Any + Send + Sync>>,
    pub(crate) tokenizers: BTreeMap<String, Tokenizer>,
    pub(crate) declared_roles: BTreeSet<String>,
    pub(crate) native_llm_slot: Option<(String, MountedNativeLlm)>,
    pub(crate) active_lora_fp: Option<[u8; 32]>,
    pub(crate) active_companion_slices_fp: Option<[u8; 32]>,
}

impl ExecHostCore {
    /// Wrap an initialized [`LiveExecBackend`], [`CheckpointWeightStore`], and [`BakedWeightCache`]
    /// into a unified [`ExecHostCore`].
    pub(crate) fn from_backend(
        engine: Arc<Engine>,
        backend: LiveExecBackend,
        spec: RequestSpec,
        store: Arc<CheckpointWeightStore>,
        baked_cache: Arc<BakedWeightCache>,
        residency: Option<Arc<ResidencyAtomics>>,
    ) -> Self {
        let mut session = AuthorSession::with_backend(backend, spec);
        session.rebind_weights(Arc::clone(&store));
        let residency = residency.unwrap_or_else(|| Arc::new(ResidencyAtomics::default()));
        residency.sync_from_session(&session);
        Self {
            session: Arc::new(Mutex::new(session)),
            engine,
            store,
            baked_cache,
            residency,
            default_slot: WeightSlot::DEFAULT.to_owned(),
            slot_configs: BTreeMap::new(),
            session_resources: BTreeMap::new(),
            tokenizers: BTreeMap::new(),
            declared_roles: BTreeSet::new(),
            native_llm_slot: None,
            active_lora_fp: Some([0u8; 32]),
            active_companion_slices_fp: Some([0u8; 32]),
        }
    }

    /// Open an [`ExecHostCore`] with a fresh `BakedWeightCache` attached to `store` and cleared
    /// adapters.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_with_store(
        engine: Arc<Engine>,
        enable_cuda_graphs: bool,
        oom_limit_bytes: Option<u64>,
        require_cuda: bool,
        process_group: Option<Arc<ProcessGroup>>,
        spec: RequestSpec,
        store: Arc<CheckpointWeightStore>,
        baked_cache: Option<Arc<BakedWeightCache>>,
        clear_store_adapters: bool,
        residency: Option<Arc<ResidencyAtomics>>,
    ) -> Result<Self> {
        let backend = build_live_backend(
            Arc::clone(&engine),
            enable_cuda_graphs,
            oom_limit_bytes,
            require_cuda,
            process_group,
        )?;
        if clear_store_adapters {
            store.clear_adapters();
        }
        let baked_cache = match baked_cache {
            Some(c) => c,
            None => {
                let c = Arc::new(BakedWeightCache::default());
                store.attach_baked_cache(Arc::clone(&c));
                c
            }
        };
        Ok(Self::from_backend(
            engine,
            backend,
            spec,
            store,
            baked_cache,
            residency,
        ))
    }

    /// Register a `varena` `WarmCache` reclaim hook bound to this core's session & residency
    /// atomics. Callers MUST store the returned [`WarmCacheReclaimGuard`] in a field dropped
    /// BEFORE this [`ExecHostCore`].
    pub(crate) fn register_reclaim_hook(&self, tag: &str) -> WarmCacheReclaimGuard {
        let dev = self.engine.device_ordinal();
        let weak_sess = Arc::downgrade(&self.session);
        let est_sess = weak_sess.clone();
        let est_res = Arc::clone(&self.residency);
        let reclaim_res = Arc::clone(&self.residency);
        let (ram_sess, copies) = (weak_sess.clone(), Arc::downgrade(&self.baked_cache));
        self.engine.register_idle_model(
            format!("gpu{dev}:{tag}"),
            move || est_sess.upgrade().map_or(0, |sess| idle_session_bytes(&sess, &est_res)),
            move |target_bytes| {
                let Some(sess_arc) = weak_sess.upgrade() else {
                    return 0;
                };
                reclaim_idle_session(target_bytes, &sess_arc, &reclaim_res)
            },
            move |short| ram_sess.upgrade().zip(copies.upgrade()).is_some_and(|(sess, copies)| give_idle_ram(&sess, &copies, short)),
        )
    }

    #[inline]
    pub(crate) fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    #[inline]
    pub(crate) fn store(&self) -> &Arc<CheckpointWeightStore> {
        &self.store
    }

    #[inline]
    pub(crate) fn sync_residency_locked(&self, sess: &AuthorSession) {
        self.residency.sync_from_session(sess);
    }

    #[inline]
    pub(crate) fn resident_pinned_bytes(&self) -> u64 {
        self.residency.pinned_bytes()
    }

    #[inline]
    pub(crate) fn resident_gpu_bytes(&self) -> u64 {
        self.residency.total_gpu_bytes()
    }

    #[inline]
    pub(crate) fn has_resident_gpu_weights(&self) -> bool {
        self.resident_pinned_bytes() > 0
    }

    #[inline]
    pub(crate) fn has_mapped_gpu_weights(&self) -> bool {
        self.resident_gpu_bytes() > 0
    }

    /// Whether this host keeps anything in host RAM besides GPU residency (`cr-514`):
    /// offloaded chat prefix state, the experts of a mixture, mounted LoRA adapters, or baked adapter weights.
    pub(crate) fn keeps_host_ram(&self) -> bool {
        let session = self.session.lock().unwrap_or_else(|e| e.into_inner());
        session.tensor_store().host_ram_tier_bytes() > 0
            || session.backend().keeps_experts_in_ram()
            || !self.store.adapter_names().is_empty()
            || self.baked_cache.stats().current_bytes > 0
    }

    #[inline]
    pub(crate) fn default_vision_fps(&self) -> f64 {
        self.native_llm_slot
            .as_ref()
            .map(|(_, mounted)| mounted.effective_video_sample_fps())
            .unwrap_or(DEFAULT_VIDEO_SAMPLE_FPS)
    }

    pub(crate) fn resident_pinned_weight_count(&self) -> usize {
        self.session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .backend()
            .resident_pinned_weight_count()
    }

    pub(crate) fn backend_stats(&self) -> LiveBackendStats {
        self.session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .backend()
            .stats()
            .clone()
    }

    pub(crate) fn last_weight_invalidation(&self) -> WeightInvalidationSummary {
        self.session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_weight_invalidation()
            .clone()
    }

    pub(crate) fn baked_cache_stats(&self) -> BakedWeightCacheStats {
        self.baked_cache.stats()
    }

    pub(crate) fn active_request_spec(&self) -> RequestSpec {
        self.session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .request_spec()
            .clone()
    }

    /// Rebind `self.store` onto the underlying [`AuthorSession`].
    pub(crate) fn rebind_weights(&mut self) {
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        sess.rebind_weights(Arc::clone(&self.store));
        self.residency.sync_from_session(&sess);
    }

    /// Mount a generative native LLM checkpoint slot onto `slot_name` inside `self.store` and
    /// register its config, runtime resource, tokenizer, and `native_llm_slot`.
    pub(crate) fn mount_native_llm_slot(
        &mut self,
        slot_name: &str,
        ckpt: &Arc<tensorfs::store::Checkpoint>,
        comp: Option<&str>,
        set_as_default: bool,
    ) -> Result<()> {
        let (mounted, runtime) =
            mount_native_llm_checkpoint_slot(&self.store, slot_name, ckpt, comp)?;
        if set_as_default {
            self.default_slot = slot_name.to_owned();
        }
        self.declared_roles.insert(slot_name.to_owned());
        self.slot_configs
            .insert(slot_name.to_owned(), mounted.config_json.clone());
        self.session_resources
            .insert(LLM_RUNTIME_RESOURCE_KEY.to_owned(), Arc::new(runtime));
        self.tokenizers
            .insert(slot_name.to_owned(), mounted.tokenizer.clone());
        self.native_llm_slot = Some((slot_name.to_owned(), mounted));
        // Remounting a native LLM slot invalidates any cached LoRA fingerprint.
        self.active_lora_fp = None;
        Ok(())
    }

    /// Evict cached reusable LLM prefixes scoped strictly to `project`.
    pub(crate) fn forget_project(&mut self, project: &str) -> usize {
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let dropped = sess.forget_llm_prefix_scope(project);
        self.residency.sync_from_session(&sess);
        dropped
    }

    /// See [`AuthorSession::copy_chats_ahead`].
    pub(crate) fn copy_chats_ahead(&mut self) -> bool {
        self.session.lock().unwrap_or_else(|e| e.into_inner()).copy_chats_ahead()
    }

    /// Release ephemeral GPU scratch buffers while preserving warm pinned weights.
    pub(crate) fn release_scratch(&mut self) {
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        sess.drain_ephemeral_keep_pinned();
        self.residency.sync_from_session(&sess);
    }

    /// Release all GPU backing (arena, staging slots, pinned weights) and invalidate the baked
    /// LoRA host cache for this store.
    pub(crate) fn drain_all(&mut self) {
        {
            let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
            sess.drain_ephemeral();
            self.residency.sync_from_session(&sess);
        }
        self.baked_cache.invalidate_source(self.store.source_id());
    }

    /// Demote all resident GPU weights, ephemeral buffers and pending `PersistentPool` fences
    /// back to host RAM.
    pub(crate) fn demote(&mut self) {
        self.drain_all();
        self.engine.trim_vram();
        let _ = self.engine.flush_pending_persistent_vram();
    }

    /// Attach or clear a shared [`strassen::LiveVramCapController`] on the underlying
    /// `AuthorSession` so step-boundary `ShrinkVram` / `ExpandVram` transitions apply live.
    pub(crate) fn set_vram_cap_controller(
        &mut self,
        controller: Option<Arc<strassen::LiveVramCapController>>,
    ) {
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        sess.set_vram_cap_controller(controller);
    }

    /// Immediately apply a live VRAM cap change on an idle session, returning
    /// `(actual_vram_bytes, invalidated_graphs)`.
    pub(crate) fn apply_live_vram_cap(&mut self, cap_bytes: Option<u64>) -> (u64, u64) {
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let out = sess.apply_live_vram_cap(cap_bytes);
        self.residency.sync_from_session(&sess);
        out
    }

    /// Synchronize any pending or sibling-committed live VRAM cap onto the underlying session.
    pub(crate) fn apply_pending_live_vram_cap(&mut self) -> bool {
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let changed = sess.apply_pending_live_vram_cap();
        if changed {
            self.residency.sync_from_session(&sess);
        }
        changed
    }

    /// Current live software VRAM cap configured on the underlying session (`None` when uncapped).
    pub(crate) fn applied_vram_cap_bytes(&self) -> Option<u64> {
        let sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        sess.applied_vram_cap_bytes()
    }

    /// Attached live VRAM cap controller on the underlying session, if any.
    pub(crate) fn vram_cap_controller(&self) -> Option<Arc<strassen::LiveVramCapController>> {
        let sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        sess.vram_cap_controller().cloned()
    }

    /// Deterministically reclaim idle pinned weights, arena/scratch buffers and cached prefix
    /// tensors, returning the exact freed-byte breakdown.
    pub(crate) fn reclaim_idle(&mut self, target_bytes: usize) -> IdleReclaimReport {
        if target_bytes == 0 {
            return IdleReclaimReport::default();
        }
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let pinned_before = sess.backend().resident_pinned_bytes() as usize;
        let arena_before = sess.backend().idle_scratch_bytes();
        let tensors_before = sess.tensor_store().resident_tensor_bytes() as usize;
        if pinned_before > 0 || arena_before > 0 || tensors_before > 0 {
            sess.reclaim_idle_storage(target_bytes);
        }
        let pinned_after = sess.backend().resident_pinned_bytes() as usize;
        let arena_after = sess.backend().idle_scratch_bytes();
        let tensors_after = sess.tensor_store().resident_tensor_bytes() as usize;
        let retired_pinned_bytes = pinned_before.saturating_sub(pinned_after);
        let retired_arena_bytes = arena_before.saturating_sub(arena_after);
        let retired_tensor_bytes = tensors_before.saturating_sub(tensors_after);
        self.residency.sync_from_session(&sess);
        IdleReclaimReport {
            retired_pinned_bytes,
            retired_arena_bytes,
            retired_tensor_bytes,
        }
    }

    /// Replace all active adapter overlays on this core's weight store.
    pub(crate) fn set_adapters(&mut self, overlay: impl Into<AdapterOverlay>) -> Result<u64> {
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let res = sess.set_adapters(overlay).map_err(map_author_error);
        self.residency.sync_from_session(&sess);
        res
    }

    /// Atomically replace the entire named adapter stack on this core's weight store.
    pub(crate) fn set_adapter_stack(&mut self, stack: Vec<(String, AdapterOverlay)>) -> Result<u64> {
        self.set_adapter_stack_with_dim0_slices(stack, None)
    }

    /// Atomically replace the named adapter stack together with optional dim-0 slice overrides on
    /// a companion slot.
    pub(crate) fn set_adapter_stack_with_dim0_slices(
        &mut self,
        stack: Vec<(String, AdapterOverlay)>,
        slot_slices: Option<(&str, &str, Option<&HostTensor>)>,
    ) -> Result<u64> {
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let res = sess
            .set_adapter_stack_with_dim0_slices(stack, slot_slices)
            .map_err(map_author_error);
        self.residency.sync_from_session(&sess);
        res
    }

    /// Push or update a named adapter overlay on this core's weight store.
    pub(crate) fn push_adapter(
        &mut self,
        name: impl Into<String>,
        overlay: impl Into<AdapterOverlay>,
    ) -> Result<u64> {
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let res = sess.push_adapter(name, overlay).map_err(map_author_error);
        self.residency.sync_from_session(&sess);
        res
    }

    /// Remove a named adapter overlay from this core's weight store.
    pub(crate) fn remove_adapter(&mut self, name: &str) -> Result<(bool, u64)> {
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let res = sess.remove_adapter(name).map_err(map_author_error);
        self.residency.sync_from_session(&sess);
        res
    }

    /// Clear all active adapter overlays and invalidate backend weight bindings.
    pub(crate) fn clear_adapters(&mut self) -> u64 {
        let digest = self.store.clear_adapters();
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        sess.rebind_weights(Arc::clone(&self.store));
        self.residency.sync_from_session(&sess);
        drop(sess);
        self.active_lora_fp = None;
        digest
    }

    /// Synchronize an explicit [`LoraSet`] onto `self.store` atomically under `adapter_name`,
    /// rolling back & invalidating bindings on failure. Returns `Ok(true)` if the active adapter
    /// state changed.
    pub(crate) fn sync_loras(&mut self, loras: &Arc<LoraSet>, adapter_name: &str) -> Result<bool> {
        let incoming_fp = compute_lora_set_digest(loras);
        // O(1) warm-hit fast path: avoid deep-cloning LLM LoRA weight buffers when unchanged.
        if self.active_lora_fp == Some(incoming_fp) {
            return Ok(false);
        }
        let is_empty = loras.is_empty() || incoming_fp == [0u8; 32];

        let effective_loras: Arc<LoraSet> = if !is_empty
            && let Some((ref llm_slot, ref mounted)) = self.native_llm_slot
        {
            Arc::new(canonicalize_llm_lora_set(
                &self.store,
                llm_slot,
                mounted,
                loras,
            )?)
        } else {
            Arc::clone(loras)
        };

        if self.active_lora_fp.is_none() {
            if is_empty {
                self.store.clear_adapters();
                self.rebind_weights();
            } else {
                self.store.clear_adapters();
                if let Err(err) = self.push_adapter(
                    adapter_name,
                    AdapterOverlay::from_lora_set(Arc::clone(&effective_loras)),
                ) {
                    self.active_lora_fp = None;
                    self.rebind_weights();
                    return Err(err);
                }
            }
            self.active_lora_fp = Some(incoming_fp);
            return Ok(true);
        }

        let res = if is_empty {
            self.remove_adapter(adapter_name).map(|_| ())
        } else {
            self.push_adapter(
                adapter_name,
                AdapterOverlay::from_lora_set(Arc::clone(&effective_loras)),
            )
            .map(|_| ())
        };
        if let Err(err) = res {
            self.active_lora_fp = None;
            self.rebind_weights();
            return Err(err);
        }
        self.active_lora_fp = Some(incoming_fp);
        Ok(true)
    }

    /// Synchronize an explicit [`LoraSet`] together with optional companion dim-0 slice overrides
    /// (e.g. Fun-Acc PDD per-step heads) and companion slot config in one atomic transaction.
    pub(crate) fn sync_loras_with_dim0_slices(
        &mut self,
        loras: &Arc<LoraSet>,
        adapter_name: &str,
        slot_slices: Option<(&str, &str, Option<&HostTensor>)>,
        slot_config: Option<(&str, Option<Value>)>,
    ) -> Result<bool> {
        let incoming_lora_fp = compute_lora_set_digest(loras);
        let incoming_slices_fp =
            compute_companion_slices_digest(slot_slices, slot_config.as_ref());
        if self.active_lora_fp == Some(incoming_lora_fp)
            && self.active_companion_slices_fp == Some(incoming_slices_fp)
        {
            return Ok(false);
        }

        let is_empty = loras.is_empty() || incoming_lora_fp == [0u8; 32];
        let stack = if is_empty {
            Vec::new()
        } else {
            vec![(
                adapter_name.to_owned(),
                AdapterOverlay::from_lora_set(Arc::clone(loras)),
            )]
        };

        self.set_adapter_stack_with_dim0_slices(stack, slot_slices)?;

        if let Some((slot_name, maybe_cfg)) = slot_config {
            match maybe_cfg {
                Some(cfg_val) => {
                    self.declared_roles.insert(slot_name.to_owned());
                    self.slot_configs.insert(slot_name.to_owned(), cfg_val);
                }
                None => {
                    self.declared_roles.remove(slot_name);
                    self.slot_configs.remove(slot_name);
                }
            }
        }
        self.active_lora_fp = Some(incoming_lora_fp);
        self.active_companion_slices_fp = Some(incoming_slices_fp);
        Ok(true)
    }

    /// Roll back an adapter pushed for a failed request on an already-locked [`AuthorSession`].
    pub(crate) fn rollback_lora_locked(&self, sess: &mut AuthorSession, adapter_name: &str) {
        let _ = self.store.remove_adapter(adapter_name);
        sess.rebind_weights(Arc::clone(&self.store));
        self.residency.sync_from_session(sess);
    }

    /// Build the base [`SessionRequestHost`] wired with this core's `default_slot`,
    /// `slot_configs`, `session_resources`, `tokenizers`, and `declared_roles`.
    pub(crate) fn build_base_request_host<'a>(
        &self,
        session: &'a mut AuthorSession,
    ) -> SessionRequestHost<'a> {
        let mut host =
            SessionRequestHost::new(session).with_default_slot(self.default_slot.clone());
        for (role, cfg) in &self.slot_configs {
            host = host.with_slot_config_json(role, cfg.clone());
        }
        for (key, res) in &self.session_resources {
            host = host.with_host_resource_any(key.clone(), Arc::clone(res));
        }
        for (role, tok) in &self.tokenizers {
            host = host.with_tokenizer(role, tok.clone());
        }
        for role in &self.declared_roles {
            host = host.with_declared_role(role);
        }
        host
    }
}

/// Build an initial [`RequestSpec`] for opening a new [`ExecHostCore`].
pub(crate) fn initial_request_spec(
    package: &'static str,
    name: &'static str,
    budget: HardwareBudget,
) -> RequestSpec {
    RequestSpec::new(1, OperationId::new(package, name), budget)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_idle_session_gives_as_many_merged_weights_as_the_computer_lacks_ram_for() {
        let budget = HardwareBudget { usable_vram_bytes: 1 << 30, vram_cap_bytes: None, steps: 1 };
        let spec = RequestSpec::new(1, OperationId::new("test", "idle"), budget);
        let session = Mutex::new(AuthorSession::new(Engine::cpu(strassen::SmArch::Sm89), spec));
        let copies = BakedWeightCache::new(64);
        let key = |n| strassen::exec::BakedWeightKey::new(n, 1, "model", "proj", 0, [0; 32], strassen::exec::graph::WeightEncoding::Int8, 0);
        (0..4).for_each(|n| copies.insert(key(n), Arc::new(vec![0; 8])));
        let kept = || copies.stats().current_bytes as u64;
        let gives = |short: u64| give_idle_ram(&session, &copies, &|| (kept() + short).saturating_sub(32));
        let runs = session.lock().unwrap();
        assert!(!gives(12) && kept() == 32, "it runs");
        drop(runs);
        assert!(!gives(0) && kept() == 32, "there is enough RAM, so a budget's limit was reached");
        assert!(gives(12) && kept() == 16, "no more than it takes");
        assert!(gives(100) && kept() == 0);
        assert!(!gives(100), "nothing is left");
    }

    #[test]
    fn large_pictures_are_decoded_one_by_one() {
        let dir = tempfile::tempdir().unwrap();
        // A PNG's size is in its header: no pixels needed.
        let together = |sizes: &[(u32, u32)]| {
            let staged: Vec<_> = (sizes.iter().enumerate())
                .map(|(n, (width, height))| {
                    let path = dir.path().join(format!("{n}.png"));
                    let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
                    png.extend([width.to_be_bytes(), height.to_be_bytes()].concat());
                    png.extend([8, 6, 0, 0, 0, 0, 0, 0, 0]);
                    std::fs::write(&path, png).unwrap();
                    StagedMediaRegistration { artifact_id: n.to_string(), path, media_type: "image/png".into() }
                })
                .collect();
            side_by_side(&staged.iter().collect::<Vec<_>>())
        };
        assert_eq!(together(&[(4000, 3000); 6]), 4);
        assert_eq!(together(&[(6000, 5000); 2]), 1);
        assert_eq!(together(&[(10_000, 6000), (100, 100)]), 1);
        assert_eq!(together(&[(100, 100), (10_000, 6000)]), 1);
        assert_eq!(together(&[(0, 0)]), 1);
    }
}
