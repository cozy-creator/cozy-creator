//! Host-owned `cr-434` / `cr-444` execution bridge (`HostAuthorSession`) connecting [`RunCtx`]
//! to lifetime-branded [`strassen::prelude::Request<'r>`] via generative [`with_request`]
//! without exposing `CudaExecBackend`, `HardwareBudget`, `OomStepDownRunner`, or `PlanLadder` to
//! model code.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `cozy-runtime` dependency.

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
use strassen::adapter::{LoraAdapter, LoraSet};
use strassen::engine::WarmCacheReclaimGuard;
use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::{
    AdapterOverlay, Artifact, ArtifactStore, AuthorError, AuthorResult, AuthorSession,
    CheckpointMount, CheckpointWeightStore, ComputeHost, EncodedHostOutput, HostTensor, LayerPack,
    Media, OperationId, OperationRegistry, RequestSpec, SidecarArtifactSpec, Tap, Template,
    TextEncode, TextEncoderRole, TextMeta, TokenKind, Video, WeightResolver, WeightSlot,
};
use strassen::exec::{
    BakedWeightCache, ExecError, HardwareBudget, LiveBackendConfig, LiveExecBackend,
    PinnedDmaConfig, compute_lora_set_digest,
};
use strassen::prelude::{DType, HostImage, Image, Images, Part, RationalFps, Request, TensorDesc, TextDelta, VideoSpec};
use strassen::tokenizer::Tokenizer;
use strassen_components::vae::autoencoder_kl_net::mount_autoencoder_kl_slot;
use strassen_components::vae::{QwenImage21VaeConfig, mount_qwen_image_vae_bf16};
use strassen_media::image::decode_image_file_rgba;
use strassen_media::mux::Mp4Reader;
use strassen_media::resize::fit_resize_rgba8_lanczos;

use crate::ctx::{EmittedSidecar, PreviewFrame, RunCtx, RunProgressSink};
use crate::entrypoint_pkg::{
    EntrypointMountPlan, EntrypointPrepareHints, SlotMountKind, StagedMediaRegistration,
    StagedVideoRegistration,
};
use crate::error::{ModelError, Result};
use crate::native_llm::{
    DEFAULT_VIDEO_SAMPLE_FPS, LLM_RUNTIME_RESOURCE_KEY, MountedLlmRuntime, MountedNativeLlm,
    check_generative_llm_checkpoint_header, find_sibling_mmproj_gguf,
    inspect_cozytensors_te_arch, inspect_gguf_te_arch, load_checkpoint_prompt_formatter,
    load_checkpoint_system_prompt, mount_cozytensors_llm_into_store, mount_gguf_llm_into_store,
};
use crate::text_encoder::{
    TextEncodeOutput, TextEncodeRefMedia, TextEncodeRequest, TextEncodeRgbImage,
    TextEncodeVideoClip, TextEncoderService,
};
use crate::weights::{VRAM_BUDGET_BYTES_RESOURCE_KEY, VRAM_CAP_BYTES_RESOURCE_KEY, WeightSlots};

const CTX_LORA_ADAPTER_NAME: &str = "__ctx_loras__";
const DEFAULT_TEXT_ROLE: &str = "text_encoder";
const CPU_TEST_DEFAULT_BUDGET_BYTES: u64 = 64 * 1024 * 1024;
const UNMEASURED_PCIE_H2D_GBPS: f64 = 16.0;
const UNMEASURED_BLOCK_COMPUTE_MS: f64 = 1.0;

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

pub(crate) fn map_author_error(err: AuthorError) -> ModelError {
    match err {
        AuthorError::Cancelled
        | AuthorError::Exec(ExecError::Cancelled)
        | AuthorError::Strassen(strassen::Error::Cancelled) => ModelError::Cancelled,
        // Child-local cancel MUST NOT be conflated with parent request cancellation (R-A S9).
        AuthorError::ChildCancelled { call_index } => {
            ModelError::Execution(format!("child operation {call_index} cancelled"))
        }
        AuthorError::Exec(
            err @ (ExecError::OutOfMemory { .. } | ExecError::LadderExhausted { .. }),
        ) => ModelError::Strassen(strassen::Error::OutOfMemory(err.to_string())),
        AuthorError::ResourceExhausted(msg) => {
            ModelError::Strassen(strassen::Error::OutOfMemory(msg))
        }
        AuthorError::Exec(ExecError::Backend { context, detail }) => {
            ModelError::Strassen(strassen::Error::Kernel(format!("{context}: {detail}")))
        }
        err @ AuthorError::ContextLengthExceeded { .. } => ModelError::InvalidInput(err.to_string()),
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

/// Stage declared images as RGBA8 (with optional premultiplied-alpha Lanczos3 max-edge resize)
/// and videos (with real `ffprobe` source FPS + per-frame `frame_times`) into the caller-owned
/// artifact store.
pub(crate) fn stage_entrypoint_media_into_store(
    artifacts: &Arc<Mutex<ArtifactStore>>,
    images: &[StagedMediaRegistration],
    image_digests: &BTreeMap<String, String>,
    image_max_edge: Option<u32>,
    videos: &[StagedVideoRegistration],
    default_vision_fps: f64,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<()> {
    for staged in images {
        if !staged.media_type.is_empty() && !staged.media_type.starts_with("image/") {
            continue;
        }
        let lookup_digest = || {
            image_digests
                .get(&staged.artifact_id)
                .and_then(|s| crate::media::parse_sha256_bytes(s))
        };
        let (width, height, rgba) = decode_image_file_rgba(&staged.path).map_err(|e| {
            ModelError::Execution(format!(
                "decode staged image `{}` ({}): {e}",
                staged.artifact_id,
                staged.path.display()
            ))
        })?;
        let (width, height, rgba, precomputed_digest) = match image_max_edge {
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
            _ => (width, height, rgba, lookup_digest()),
        };
        let host_img = HostImage::from_rgba8(width, height, rgba).map_err(map_author_error)?;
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
    for vid in videos {
        let source_fps = Mp4Reader::probe(&vid.path)
            .ok()
            .filter(|p| p.fps_num > 0 && p.fps_den > 0)
            .map(|p| RationalFps::new(p.fps_num, p.fps_den))
            .unwrap_or_else(|| {
                let fps_num = ((default_vision_fps * 1000.0).round().max(1.0)) as u32;
                RationalFps::new(fps_num, 1000)
            });
        let (frames, frame_times) = Mp4Reader::sample_video_frames_rgb8(
            &vid.path,
            vid.fps,
            vid.min_frames,
            vid.max_frames,
            vid.max_edge,
            vid.video_end,
            Some(cancel),
        )
        .map_err(|e| {
            ModelError::Execution(format!(
                "decode staged video `{}` ({}): {e}",
                vid.artifact_id,
                vid.path.display()
            ))
        })?;
        let first = frames.first().ok_or_else(|| {
            ModelError::Execution(format!(
                "staged video `{}` decoded 0 frames",
                vid.artifact_id
            ))
        })?;
        let (w, h) = (first.width as u32, first.height as u32);
        let host_frames: Vec<HostTensor> = frames
            .into_iter()
            .map(|f| {
                HostTensor::from_raw(
                    TensorDesc::contiguous(vec![f.height, f.width, 3], DType::U8),
                    f.data,
                )
                .map_err(map_author_error)
            })
            .collect::<Result<_>>()?;
        let spec = VideoSpec::mp4(w, h, source_fps);
        artifacts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .register_staged_video_with_id(&vid.artifact_id, &spec, host_frames, &frame_times, None)
            .map_err(map_author_error)?;
    }
    Ok(())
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

fn resolve_vram_cap(ctx: &RunCtx<'_>) -> Option<u64> {
    let meta_cap = ctx.invoke_meta().vram_cap_bytes.filter(|&b| b > 0);
    let res_cap = ctx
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

/// Compute strictly monotonic usable VRAM for CUDA planning after reserving measured cuBLAS
/// workspace + CUDA context/cuDNN runtime headroom (`#5415` review #8: more memory must NEVER
/// produce less usable memory, eliminating the abrupt 2 GiB drop above 12 GiB).
fn compute_monotonic_usable_vram(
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
    let engine_budget = Some(engine.vram_budget_bytes()).filter(|&b| b > 0);
    let live_free = engine
        .mem_info()
        .map(|(used, total)| total.saturating_sub(used))
        .filter(|&b| b > 0);
    let raw_usable = match engine_budget.or(live_free).or(vram_cap_bytes) {
        Some(bytes) => bytes,
        None if engine.is_cuda() => {
            return Err(ModelError::Execution(
                "cannot resolve real GPU VRAM grant: Engine::vram_budget_bytes() and Engine::mem_info() both reported 0"
                    .into(),
            ));
        }
        None => CPU_TEST_DEFAULT_BUDGET_BYTES,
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
        pcie_h2d_gbps: UNMEASURED_PCIE_H2D_GBPS,
        steps: steps_hint.max(1),
        block_compute_ms_hint: UNMEASURED_BLOCK_COMPUTE_MS,
    })
}

fn build_real_budget(
    ctx: &RunCtx<'_>,
    engine: &Engine,
    vram_cap_bytes: Option<u64>,
    steps_hint: usize,
) -> Result<HardwareBudget> {
    let ctx_grant = ctx
        .weights()
        .resource::<u64>(VRAM_BUDGET_BYTES_RESOURCE_KEY)
        .map(|v| *v)
        .filter(|&b| b > 0);
    let engine_budget = Some(engine.vram_budget_bytes()).filter(|&b| b > 0);
    let live_free = engine
        .mem_info()
        .map(|(used, total)| total.saturating_sub(used))
        .filter(|&b| b > 0);

    let raw_usable = match [ctx_grant, engine_budget]
        .into_iter()
        .flatten()
        .min()
        .or(live_free)
    {
        Some(bytes) => bytes,
        None if engine.is_cuda() => {
            return Err(ModelError::Execution(
                "cannot resolve real GPU VRAM grant: RunCtx grant, Engine::vram_budget_bytes(), and Engine::mem_info() all reported 0"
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
        pcie_h2d_gbps: UNMEASURED_PCIE_H2D_GBPS,
        steps: steps_hint.max(1),
        block_compute_ms_hint: UNMEASURED_BLOCK_COMPUTE_MS,
    })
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

fn operation_label_from_ctx(ctx: &RunCtx<'_>) -> Option<(String, String)> {
    let meta = ctx.invoke_meta();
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
    req.drop_idx = spec.drop_prefix as usize;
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
        let mut rgb_images = Vec::with_capacity(spec.media.len());
        let mut ref_media = Vec::with_capacity(spec.media.len());
        let mut has_non_image_media = false;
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
                    ref_media.push(TextEncodeRefMedia::Image(rgb_entry.clone()));
                    rgb_images.push(rgb_entry);
                }
                Media::Video {
                    video,
                    fps,
                    frame_times,
                } => {
                    has_non_image_media = true;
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
                    has_non_image_media = true;
                    ref_media.push(TextEncodeRefMedia::Audio);
                }
            }
        }
        if matches!(spec.template, Template::Raw)
            && (has_non_image_media || spec.text.contains("<__media__>"))
            && req.qwen3vl_mode.is_none()
        {
            req.qwen3vl_mode = Some("preformatted".to_owned());
        }
        if req.qwen3vl_mode.is_some() || has_non_image_media {
            req.images.clear();
            req.references = ref_media;
        } else {
            req.images = rgb_images;
            req.references.clear();
        }
    }

    Ok(req)
}

type SharedSinkState<'a> = (&'a mut dyn RunProgressSink, usize, usize, String);

/// Scoped bridge exposing [`RunCtx::text_encoder`] as a role-bound [`TextEncoderRole`] preserving
/// exact ordered references, masks, pooled states, modality tags, visual-encoder progress updates,
/// and image spans (`cr-444` Spec #2, A10).
struct RunCtxTextEncoderRole<'a, 's, 'm> {
    service: &'a dyn TextEncoderService,
    template: Option<TextEncodeRequest>,
    backend_id: String,
    sink: &'s Mutex<SharedSinkState<'a>>,
    vram_monitor: &'m VramHighWaterMonitor,
}

impl TextEncoderRole for RunCtxTextEncoderRole<'_, '_, '_> {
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
        let outs = self.service.encode_batch_scoped(&reqs, parent).map_err(|e| match e {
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

fn reclaim_idle_session(
    target: usize,
    session: &Mutex<AuthorSession>,
    pinned: &AtomicU64,
    scratch: &AtomicU64,
    tensors: &AtomicU64,
) -> usize {
    // Allocations on the active execution path can call us recursively.
    let Ok(mut sess) = session.try_lock() else {
        return 0;
    };
    let before = (sess.backend().resident_pinned_bytes() as usize)
        .saturating_add(sess.backend().idle_scratch_bytes())
        .saturating_add(sess.tensor_store().resident_tensor_bytes() as usize);
    if before > 0 && target > 0 {
        sess.reclaim_idle_storage(target);
    }
    pinned.store(sess.backend().resident_pinned_bytes(), Ordering::Release);
    scratch.store(
        sess.backend().idle_scratch_bytes() as u64,
        Ordering::Release,
    );
    tensors.store(
        sess.tensor_store().resident_tensor_bytes(),
        Ordering::Release,
    );
    // DeviceBuf drops enqueue stream-fenced PersistentPool retirements. Varena credits
    // the actual slabs after this callback, once their retirement fences have completed.
    0
}

fn register_host_session_reclaim_hook(
    engine: &Engine,
    session: &Arc<Mutex<AuthorSession>>,
    pinned_atomic: &Arc<AtomicU64>,
    scratch_atomic: &Arc<AtomicU64>,
    tensor_atomic: &Arc<AtomicU64>,
) -> WarmCacheReclaimGuard {
    let dev = engine.device_ordinal();
    let weak_sess = Arc::downgrade(session);
    let pinned_for_est = Arc::clone(pinned_atomic);
    let scratch_for_est = Arc::clone(scratch_atomic);
    let tensor_for_est = Arc::clone(tensor_atomic);
    let pinned_for_reclaim = Arc::clone(pinned_atomic);
    let scratch_for_reclaim = Arc::clone(scratch_atomic);
    let tensor_for_reclaim = Arc::clone(tensor_atomic);
    engine.register_warm_cache_reclaim_hook(
        format!("gpu{dev}:host_author_session"),
        move || {
            pinned_for_est
                .load(Ordering::Acquire)
                .saturating_add(scratch_for_est.load(Ordering::Acquire))
                .saturating_add(tensor_for_est.load(Ordering::Acquire)) as usize
        },
        move |target_bytes| {
            let Some(sess_arc) = weak_sess.upgrade() else {
                return 0;
            };
            reclaim_idle_session(
                target_bytes,
                &sess_arc,
                &pinned_for_reclaim,
                &scratch_for_reclaim,
                &tensor_for_reclaim,
            )
        },
    )
}

/// Host-owned execution session powering pure `#[entrypoint]` packages (`cr-434` / `cr-444` /
/// `Owner decision 2026-12-22`).
///
/// Wraps [`AuthorSession`], [`CheckpointWeightStore`], [`BakedWeightCache`], [`ArtifactStore`],
/// and a `varena::HookPriority::WarmCache` reclaim hook so models run end-to-end through
/// [`Request<'r>`] with **zero** `ModelPlugin`/`ModelSession` boilerplate and zero direct access
/// to `CudaExecBackend`, `HardwareBudget`, `OomStepDownRunner`, or `PlanLadder`.
///
/// Field drop order is load-bearing: `_reclaim_guard` MUST drop BEFORE `session` so the
/// `varena` WarmCache hook unregisters before `AuthorSession` tears down, and `engine` stays
/// alive through teardown.
pub struct HostAuthorSession {
    _reclaim_guard: WarmCacheReclaimGuard,
    session: Arc<Mutex<AuthorSession>>,
    engine: Arc<Engine>,
    resident_pinned_bytes_atomic: Arc<AtomicU64>,
    resident_scratch_bytes_atomic: Arc<AtomicU64>,
    resident_tensor_bytes_atomic: Arc<AtomicU64>,
    last_executed_kernels: BTreeSet<String>,
    last_request_spec: RequestSpec,
    last_vram_telemetry: RequestVramTelemetry,
    last_request_id: Option<String>,
    store: Arc<CheckpointWeightStore>,
    artifacts: Arc<Mutex<ArtifactStore>>,
    baked_cache: Arc<BakedWeightCache>,
    default_slot: String,
    text_encoder_roles: BTreeSet<String>,
    custom_text_roles: BTreeMap<String, Arc<dyn TextEncoderRole>>,
    native_text_encoders: BTreeMap<String, MountedNativeLlm>,
    native_llm_slot: Option<(String, MountedNativeLlm)>,
    slot_configs: BTreeMap<String, serde_json::Value>,
    session_resources: BTreeMap<String, Arc<dyn Any + Send + Sync>>,
    tokenizers: BTreeMap<String, Tokenizer>,
    declared_roles: BTreeSet<String>,
    role_adapters: BTreeMap<String, Vec<String>>,
    next_request_id: u64,
    /// Explicit active `ctx.loras()` fingerprint (`None` before initial open sync so reopening a
    /// new session with no adapters on a reused store ALWAYS clears prior overlays & invalidates
    /// backend bindings; `cr-444` P0-1).
    active_adapter_fingerprint: Option<[u8; 32]>,
    active_companion_slices_fingerprint: Option<[u8; 32]>,
    text_encode_template: Option<TextEncodeRequest>,
    text_backend_id: String,
}

impl HostAuthorSession {
    fn sync_residency_atomics_locked(&self, sess: &AuthorSession) {
        self.resident_pinned_bytes_atomic
            .store(sess.backend().resident_pinned_bytes(), Ordering::Release);
        self.resident_scratch_bytes_atomic.store(
            sess.backend().idle_scratch_bytes() as u64,
            Ordering::Release,
        );
        self.resident_tensor_bytes_atomic.store(
            sess.tensor_store().resident_tensor_bytes(),
            Ordering::Release,
        );
    }

    fn from_backend(
        engine: Arc<Engine>,
        backend: LiveExecBackend,
        spec: RequestSpec,
        store: Arc<CheckpointWeightStore>,
        baked_cache: Arc<BakedWeightCache>,
    ) -> Self {
        let mut session = AuthorSession::with_backend(backend, spec.clone());
        session.rebind_weights(Arc::clone(&store));
        let pinned_atomic = Arc::new(AtomicU64::new(session.backend().resident_pinned_bytes()));
        let scratch_atomic = Arc::new(AtomicU64::new(
            session.backend().idle_scratch_bytes() as u64,
        ));
        let tensor_atomic = Arc::new(AtomicU64::new(
            session.tensor_store().resident_tensor_bytes(),
        ));
        let session = Arc::new(Mutex::new(session));
        let reclaim_guard = register_host_session_reclaim_hook(
            &engine,
            &session,
            &pinned_atomic,
            &scratch_atomic,
            &tensor_atomic,
        );
        let mut text_encoder_roles = BTreeSet::new();
        text_encoder_roles.insert(DEFAULT_TEXT_ROLE.to_owned());
        Self {
            _reclaim_guard: reclaim_guard,
            session,
            engine,
            resident_pinned_bytes_atomic: pinned_atomic,
            resident_scratch_bytes_atomic: scratch_atomic,
            resident_tensor_bytes_atomic: tensor_atomic,
            last_executed_kernels: BTreeSet::new(),
            last_request_spec: spec,
            last_vram_telemetry: RequestVramTelemetry::default(),
            last_request_id: None,
            store,
            artifacts: Arc::new(Mutex::new(ArtifactStore::new())),
            baked_cache,
            default_slot: WeightSlot::DEFAULT.to_owned(),
            text_encoder_roles,
            custom_text_roles: BTreeMap::new(),
            native_text_encoders: BTreeMap::new(),
            native_llm_slot: None,
            slot_configs: BTreeMap::new(),
            session_resources: BTreeMap::new(),
            tokenizers: BTreeMap::new(),
            declared_roles: BTreeSet::new(),
            role_adapters: BTreeMap::new(),
            next_request_id: 1,
            active_adapter_fingerprint: Some([0u8; 32]),
            active_companion_slices_fingerprint: Some([0u8; 32]),
            text_encode_template: None,
            text_backend_id: "run-ctx-text-encoder".to_owned(),
        }
    }

    /// Open a live CUDA-backed [`HostAuthorSession`] from `ctx` and `store`.
    pub fn open(ctx: &RunCtx<'_>, store: Arc<CheckpointWeightStore>) -> Result<Self> {
        Self::open_inner(ctx, store, true)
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
        let config = LiveBackendConfig {
            enable_cuda_graphs: false,
            oom_limit_bytes: cap,
        };
        let mut backend = LiveExecBackend::with_config(Arc::clone(&engine), config);
        backend.set_pinned_dma_config(PinnedDmaConfig::default());
        backend.set_retain_pinned_within_budget(true);
        store.clear_adapters();
        let baked_cache = Arc::new(BakedWeightCache::default());
        store.attach_baked_cache(Arc::clone(&baked_cache), Some(Arc::clone(&engine)));
        let usable = cap.unwrap_or(CPU_TEST_DEFAULT_BUDGET_BYTES);
        let budget = HardwareBudget {
            usable_vram_bytes: usable,
            vram_cap_bytes: cap,
            pcie_h2d_gbps: UNMEASURED_PCIE_H2D_GBPS,
            steps: 1,
            block_compute_ms_hint: UNMEASURED_BLOCK_COMPUTE_MS,
        };
        let spec = RequestSpec::new(1, OperationId::new("strassen", "cpu_test"), budget);
        Ok(Self::from_backend(engine, backend, spec, store, baked_cache))
    }

    /// Open a live CUDA-backed [`HostAuthorSession`] directly from `(engine, vram_cap_bytes, store)`
    /// for warm host session caching.
    pub fn open_for_engine(
        engine: Arc<Engine>,
        vram_cap_bytes: Option<u64>,
        store: Arc<CheckpointWeightStore>,
    ) -> Result<Self> {
        let cap = vram_cap_bytes.filter(|&b| b > 0);
        let config = LiveBackendConfig {
            enable_cuda_graphs: true,
            oom_limit_bytes: cap,
        };
        let mut backend = LiveExecBackend::with_config_cuda(Arc::clone(&engine), config)
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        backend.set_pinned_dma_config(PinnedDmaConfig::default());
        backend.set_retain_pinned_within_budget(true);

        store.clear_adapters();
        let baked_cache = Arc::new(BakedWeightCache::default());
        store.attach_baked_cache(Arc::clone(&baked_cache), Some(Arc::clone(&engine)));

        let budget = build_engine_budget(&engine, cap, 1)?;
        let spec = RequestSpec::new(1, OperationId::new("strassen", "session"), budget);
        Ok(Self::from_backend(engine, backend, spec, store, baked_cache))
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
        &self.engine
    }

    /// Unique non-marker kernel IDs executed across plans during the most recent request.
    pub fn executed_kernels(&self) -> BTreeSet<String> {
        self.last_executed_kernels.clone()
    }

    /// Last settled residency, including scratch, staging, and cached device tensors
    /// (lock-free atomic view).
    #[inline]
    pub fn resident_gpu_bytes(&self) -> u64 {
        self.resident_pinned_bytes()
            .saturating_add(self.resident_scratch_bytes_atomic.load(Ordering::Acquire))
            .saturating_add(self.resident_tensor_bytes_atomic.load(Ordering::Acquire))
    }

    /// Resident pinned GPU weight bytes currently held by this session (lock-free atomic view).
    #[inline]
    pub fn resident_pinned_bytes(&self) -> u64 {
        self.resident_pinned_bytes_atomic.load(Ordering::Acquire)
    }

    /// True if this session currently holds resident pinned weights on the GPU.
    #[inline]
    pub fn has_resident_gpu_weights(&self) -> bool {
        self.resident_pinned_bytes() > 0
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
            let sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
            Some(sess.backend().stats().pinned_bytes_uploaded_last_run)
        };
        Some((self.last_vram_telemetry, pinned_up))
    }

    /// Whether this session currently holds any resident GPU weights, arena allocations, or
    /// mapped VMM weight pages.
    pub fn has_mapped_gpu_weights(&self) -> bool {
        self.resident_gpu_bytes() > 0 || self.engine.vmm_weight_vram_bytes() > 0
    }

    /// Evict cached reusable LLM prefixes scoped to `project` while preserving other projects'
    /// prefixes and warm model weights.
    pub fn forget_project(&mut self, project: &str) -> usize {
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let dropped = sess.forget_llm_prefix_scope(project);
        self.sync_residency_atomics_locked(&sess);
        dropped
    }

    /// Release ephemeral GPU scratch buffers while preserving warm pinned weights (safe on
    /// cancel/failure and Tier-2 preemption yields).
    pub fn release_scratch(&mut self) {
        self.drain_for_yield();
    }

    /// Demote all resident GPU weights & ephemeral buffers to host RAM (`WarmResidency::HostRam`):
    /// captures resident pinned weights into [`strassen::exec::HostWeightSlabPool`] within
    /// `varena::PinnedHostBudget`, releases all GPU backing (`DeviceBuf`s, CUDA arena, captured
    /// graphs, VMM pages, pending `PersistentPool` fences), and preserves persistent
    /// `PinnedDmaRing`, materialized `HostWeightSlabPool` slabs, and `BakedWeightCache` entries
    /// so model swaps (`MiniMax-H3 <-> Qwen-4`) re-upload straight from pinned host RAM (`var-051`).
    pub fn demote_to_host(&mut self) {
        {
            let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
            sess.backend_mut().demote_to_host_ram();
            sess.drain_ephemeral();
            self.sync_residency_atomics_locked(&sess);
        }
        self.engine.release_ephemeral_buffers();
        let _ = self.engine.reclaim_own_vmm_weights();
        let _ = self.engine.flush_pending_persistent_vram();
    }

    /// Alias of [`Self::demote_to_host`] for warm-session eviction hooks.
    pub fn demote(&mut self) {
        self.demote_to_host();
    }

    /// Execute a declarative [`EntrypointMountPlan`] against `weights`, mounting checkpoints,
    /// unified `AutoencoderKLFlux2` VAEs, and native `strassen-llm` text encoders into this
    /// session's single shared [`CheckpointWeightStore`].
    pub fn mount_plan(&mut self, weights: &WeightSlots, plan: &EntrypointMountPlan) -> Result<()> {
        if !plan.default_slot.is_empty() {
            self.default_slot = plan.default_slot.clone();
        }
        for slot in &plan.slots {
            let resolve_ckpt = || {
                weights
                    .checkpoint(&slot.weight_slot)
                    .or_else(|| weights.checkpoint_by_leaf(&slot.weight_slot))
                    .or_else(|| {
                        slot.fallback_weight_slots.iter().find_map(|s| {
                            weights.checkpoint(s).or_else(|| weights.checkpoint_by_leaf(s))
                        })
                    })
            };
            match &slot.kind {
                SlotMountKind::CheckpointComponent {
                    preferred_components,
                    allow_fallback_component,
                    validate_config_json,
                    extract_slot_config,
                } => {
                    let Some(ckpt) = resolve_ckpt() else {
                        if slot.required {
                            return Err(ModelError::Weights(format!(
                                "missing required checkpoint slot `{}` (mapped to `{}`)",
                                slot.weight_slot, slot.slot_name
                            )));
                        }
                        continue;
                    };
                    let comp_name = preferred_components
                        .iter()
                        .find(|c| ckpt.header().component(c).is_some())
                        .cloned()
                        .or_else(|| {
                            weights
                                .component_name(&slot.weight_slot)
                                .filter(|c| ckpt.header().component(c).is_some())
                                .map(str::to_owned)
                        })
                        .or_else(|| {
                            (*allow_fallback_component)
                                .then(|| ckpt.components().first().map(|c| c.name.clone()))
                                .flatten()
                        })
                        .ok_or_else(|| {
                            ModelError::Weights(format!(
                                "slot `{}` checkpoint has none of expected components {:?}",
                                slot.slot_name, preferred_components
                            ))
                        })?;
                    let comp = ckpt.header().component(&comp_name).ok_or_else(|| {
                        ModelError::Weights(format!(
                            "component `{comp_name}` missing in slot `{}`",
                            slot.slot_name
                        ))
                    })?;
                    let cfg_json = match extract_slot_config {
                        Some(f) => f(ckpt, &comp_name)?,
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
                    self.store
                        .mount(CheckpointMount::new(
                            &slot.slot_name,
                            Arc::clone(ckpt),
                            &comp_name,
                        ))
                        .map_err(map_author_error)?;
                    self.declared_roles.insert(slot.slot_name.clone());
                    self.slot_configs.insert(slot.slot_name.clone(), cfg_json);
                }
                SlotMountKind::Flux2Vae {
                    preferred_components,
                    fallback_from_primary,
                } => {
                    let ckpt_opt = resolve_ckpt().or_else(|| {
                        (*fallback_from_primary).then(|| weights.checkpoint("model")).flatten()
                    });
                    let Some(ckpt) = ckpt_opt else {
                        if slot.required {
                            return Err(ModelError::Weights(format!(
                                "missing required VAE checkpoint slot `{}`",
                                slot.weight_slot
                            )));
                        }
                        continue;
                    };
                    let comp_name = preferred_components
                        .iter()
                        .find(|c| ckpt.header().component(c).is_some())
                        .map(String::as_str)
                        .or_else(|| {
                            weights
                                .component_name(&slot.weight_slot)
                                .filter(|c| ckpt.header().component(c).is_some())
                        })
                        .unwrap_or("vae");
                    let vae_cfg = mount_autoencoder_kl_slot(
                        &self.store,
                        &slot.slot_name,
                        Arc::clone(ckpt),
                        comp_name,
                    )
                    .map_err(|e| {
                        ModelError::Weights(format!(
                            "mount AutoencoderKLFlux2 slot `{}`: {e}",
                            slot.slot_name
                        ))
                    })?;
                    let vae_cfg_json = serde_json::to_value(&vae_cfg).map_err(|e| {
                        ModelError::Weights(format!("serialize VAE config: {e}"))
                    })?;
                    self.declared_roles.insert(slot.slot_name.clone());
                    self.slot_configs
                        .insert(slot.slot_name.clone(), vae_cfg_json);
                }
                SlotMountKind::QwenImageVae {
                    preferred_components,
                    fallback_from_primary,
                } => {
                    let ckpt_opt = resolve_ckpt().or_else(|| {
                        (*fallback_from_primary)
                            .then(|| {
                                weights
                                    .checkpoint("transformer")
                                    .or_else(|| weights.checkpoint("model"))
                            })
                            .flatten()
                    });
                    let Some(ckpt) = ckpt_opt else {
                        if slot.required {
                            return Err(ModelError::Weights(format!(
                                "missing required Qwen-Image VAE checkpoint slot `{}`",
                                slot.weight_slot
                            )));
                        }
                        continue;
                    };
                    let comp_name = preferred_components
                        .iter()
                        .find(|c| ckpt.header().component(c).is_some())
                        .map(String::as_str)
                        .or_else(|| {
                            weights
                                .component_name(&slot.weight_slot)
                                .filter(|c| ckpt.header().component(c).is_some())
                        })
                        .unwrap_or("vae");
                    let vae_cfg = ckpt
                        .component(comp_name)
                        .ok()
                        .and_then(|c| QwenImage21VaeConfig::from_component(c).ok())
                        .unwrap_or_else(QwenImage21VaeConfig::qwen_image_21);
                    mount_qwen_image_vae_bf16(
                        &self.store,
                        &slot.slot_name,
                        Arc::clone(ckpt),
                        comp_name,
                    )
                    .map_err(|e| {
                        ModelError::Weights(format!(
                            "mount Qwen-Image VAE slot `{}`: {e}",
                            slot.slot_name
                        ))
                    })?;
                    let vae_cfg_json = serde_json::to_value(&vae_cfg).map_err(|e| {
                        ModelError::Weights(format!("serialize Qwen-Image VAE config: {e}"))
                    })?;
                    self.declared_roles.insert(slot.slot_name.clone());
                    self.slot_configs
                        .insert(slot.slot_name.clone(), vae_cfg_json);
                }
                SlotMountKind::NativeTextEncoder {
                    max_layers,
                    fallback_template,
                } => {
                    let mut mounted_info: Option<MountedNativeLlm> = None;
                    if let Some(ckpt) = resolve_ckpt() {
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
                    if mounted_info.is_none()
                        && let Some(path) = weights.path(&slot.weight_slot).or_else(|| {
                            slot.fallback_weight_slots
                                .iter()
                                .find_map(|s| weights.path(s))
                        })
                        && path.is_file()
                        && path
                            .extension()
                            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                        && inspect_gguf_te_arch(path)
                            .is_ok_and(|probe| probe.is_registered())
                    {
                        let mmproj = find_sibling_mmproj_gguf(path);
                        let m = self.mount_native_text_encoder_gguf(
                            &slot.slot_name,
                            path,
                            mmproj.as_deref(),
                        )?;
                        mounted_info = Some(m);
                    }
                    if mounted_info.is_none() {
                        for (_, ckpt) in weights.checkpoints() {
                            if ckpt.header().component("text_encoder").is_some()
                                && inspect_cozytensors_te_arch(ckpt, Some("text_encoder"))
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
                    if let Some(mounted) = mounted_info {
                        if let Some(max_l) = *max_layers {
                            self.slot_configs.insert(
                                slot.slot_name.clone(),
                                mounted.config_json_for_depth(max_l),
                            );
                        }
                    } else if let Some(tpl_fn) = fallback_template {
                        self.text_encode_template = Some(tpl_fn());
                        self.declared_roles.insert(slot.slot_name.clone());
                    } else if slot.required {
                        return Err(ModelError::Weights(format!(
                            "missing required native text encoder slot `{}`",
                            slot.slot_name
                        )));
                    }
                }
                SlotMountKind::Custom { mount } => {
                    mount(
                        &self.engine,
                        &self.store,
                        weights,
                        &mut self.slot_configs,
                        &mut self.session_resources,
                    )?;
                    self.declared_roles.insert(slot.slot_name.clone());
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
                    let (mounted, runtime) = mount_native_llm_checkpoint_slot(
                        &self.store,
                        &slot.slot_name,
                        ckpt,
                        comp,
                    )?;
                    self.declared_roles.insert(slot.slot_name.clone());
                    self.slot_configs
                        .insert(slot.slot_name.clone(), mounted.config_json.clone());
                    self.session_resources
                        .insert(LLM_RUNTIME_RESOURCE_KEY.to_owned(), Arc::new(runtime));
                    self.tokenizers
                        .insert(slot.slot_name.clone(), mounted.tokenizer.clone());
                    self.native_llm_slot = Some((slot.slot_name.clone(), mounted));
                }
            }
        }
        for (role, cfg) in &plan.extra_slot_configs {
            self.declared_roles.insert(role.clone());
            self.slot_configs.insert(role.clone(), cfg.clone());
        }
        for (key, res) in &plan.extra_resources {
            self.session_resources.insert(key.clone(), Arc::clone(res));
        }
        if let Some(ref tpl) = plan.text_encode_template {
            self.text_encode_template = Some(tpl.clone());
        }
        for role in &plan.declared_roles {
            self.declared_roles.insert(role.clone());
        }
        self.session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rebind_weights(Arc::clone(&self.store));
        Ok(())
    }

    fn open_inner(
        ctx: &RunCtx<'_>,
        store: Arc<CheckpointWeightStore>,
        require_cuda: bool,
    ) -> Result<Self> {
        let engine = Arc::clone(ctx.engine());
        let vram_cap_bytes = resolve_vram_cap(ctx);
        let config = LiveBackendConfig {
            enable_cuda_graphs: true,
            oom_limit_bytes: vram_cap_bytes,
        };
        let mut backend = if require_cuda {
            LiveExecBackend::with_config_cuda(Arc::clone(&engine), config)
                .map_err(|e| ModelError::Execution(e.to_string()))?
        } else {
            LiveExecBackend::with_config(Arc::clone(&engine), config)
        };
        backend.set_pinned_dma_config(PinnedDmaConfig::default());
        backend.set_retain_pinned_within_budget(true);
        if let Some(pg) = ctx.process_group() {
            backend.set_process_group(Some(Arc::clone(pg)));
        }

        let baked_cache = Arc::new(BakedWeightCache::default());
        store.attach_baked_cache(Arc::clone(&baked_cache), Some(Arc::clone(&engine)));

        let budget = build_real_budget(ctx, &engine, vram_cap_bytes, 1)?;
        let request_id = derive_request_id(ctx.invoke_meta().request_id.as_deref(), 1);
        let mut spec =
            RequestSpec::new(request_id, OperationId::new("strassen", "session"), budget)
                .with_cancel_token(ctx.cancel_token());
        if let Some(ref raw_id) = ctx.invoke_meta().request_id {
            spec = spec.with_engine_request_id(raw_id.clone());
        }
        if let Some((pkg, op)) = operation_label_from_ctx(ctx) {
            spec = spec.with_operation_label(pkg, op);
        }
        let mut host = Self::from_backend(engine, backend, spec, store, baked_cache);
        host.active_adapter_fingerprint = None;
        let _ = host.sync_ctx_loras(ctx)?;
        let _ = host.try_mount_native_text_encoder_from_ctx(ctx, DEFAULT_TEXT_ROLE);
        Ok(host)
    }

    /// Borrow the underlying [`CheckpointWeightStore`].
    #[inline]
    pub fn store(&self) -> &Arc<CheckpointWeightStore> {
        &self.store
    }

    /// Borrow the host-owned [`ArtifactStore`] for staging input artifacts and reading outputs.
    #[inline]
    pub fn artifact_store(&self) -> &Arc<Mutex<ArtifactStore>> {
        &self.artifacts
    }

    /// Configure the default weight slot name used by `Ops<'g>` recordings inside [`Self::run_request`].
    pub fn with_default_slot(mut self, slot: impl Into<String>) -> Self {
        self.default_slot = slot.into();
        self
    }

    /// Update the default weight slot name used by `Ops<'g>` recordings inside [`Self::run_request`].
    pub fn set_default_slot(&mut self, slot: impl Into<String>) {
        self.default_slot = slot.into();
    }

    /// Bind an additional text-encoder role name to `RunCtx::text_encoder()`.
    pub fn with_text_encoder_role_name(mut self, role: impl Into<String>) -> Self {
        let role = role.into();
        self.declared_roles.insert(role.clone());
        self.text_encoder_roles.insert(role);
        self
    }

    /// Remove `role` from the `RunCtx::text_encoder()` bridge so `req.encode_text(role, ...)`
    /// executes natively on-device via the linked `strassen::prelude::Lm` (e.g. `qwen3_vl`).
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
        self.declared_roles.insert(role.clone());
        self.custom_text_roles.insert(role, Arc::new(encoder));
        self
    }

    /// Mount a TensorFS `.cozytensors` text-encoder checkpoint (`Qwen3`, `Qwen3-VL`, or `Qwen3.5`)
    /// directly onto `role` inside this session's [`CheckpointWeightStore`] with HF↔GGUF aliases,
    /// headless LM-head stripping, `config.json`, and `tokenizer.json` / `vocab.json`+`merges.txt`.
    ///
    /// Removes any legacy host [`TextEncoderRole`] bridge on `role` so
    /// `req.encode_text(role, &TextEncode::chat(&qwen3_vl::MODEL, ...))` runs 100% on-device
    /// inside `varena` with zero D2H/H2D copy to downstream DiT ops (`cr-445`).
    pub fn mount_native_text_encoder_checkpoint(
        &mut self,
        role: impl Into<String>,
        checkpoint: Arc<tensorfs::store::Checkpoint>,
        component: Option<&str>,
    ) -> Result<MountedNativeLlm> {
        let role = role.into();
        let mounted = mount_cozytensors_llm_into_store(
            &self.store,
            &role,
            &checkpoint,
            component,
            true,
        )?;
        self.register_mounted_native_text_encoder(role, mounted.clone());
        Ok(mounted)
    }

    /// Mount a standalone `.gguf` (+ optional `mmproj*.gguf`) text encoder directly onto `role`
    /// inside this session's [`CheckpointWeightStore`] so `req.encode_text(role, ...)` runs
    /// 100% on-device inside `varena` with zero D2H/H2D copy (`cr-445`).
    pub fn mount_native_text_encoder_gguf(
        &mut self,
        role: impl Into<String>,
        gguf_path: impl AsRef<std::path::Path>,
        mmproj_path: Option<&std::path::Path>,
    ) -> Result<MountedNativeLlm> {
        let role = role.into();
        let mounted = mount_gguf_llm_into_store(
            &self.store,
            &role,
            gguf_path.as_ref(),
            mmproj_path,
            true,
        )?;
        self.register_mounted_native_text_encoder(role, mounted.clone());
        Ok(mounted)
    }

    fn register_mounted_native_text_encoder(&mut self, role: String, mounted: MountedNativeLlm) {
        self.declared_roles.insert(role.clone());
        self.text_encoder_roles.remove(&role);
        self.custom_text_roles.remove(&role);
        self.slot_configs
            .insert(role.clone(), mounted.config_json.clone());
        self.tokenizers
            .insert(role.clone(), mounted.tokenizer.clone());
        self.native_text_encoders.insert(role, mounted);
        self.text_backend_id = "strassen-llm".to_owned();
        self.session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rebind_weights(Arc::clone(&self.store));
    }

    /// Inspect `weights` for a bound text-encoder checkpoint (TensorFS `.cozytensors` or
    /// standalone `.gguf`) on `role` (or by leaf name / embedded `"text_encoder"` component) and
    /// mount it natively when it uses a qualified `strassen-llm` architecture (`Qwen3`,
    /// `Qwen3-VL`, or `Qwen3.5`).
    ///
    /// Returns `Ok(None)` cleanly when no text-encoder checkpoint is bound or its architecture is
    /// not natively qualified (leaving the legacy host bridge untouched).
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
            if inspect_cozytensors_te_arch(ck, comp)
                .is_ok_and(|probe| probe.is_registered())
            {
                let mounted =
                    self.mount_native_text_encoder_checkpoint(role, Arc::clone(ck), comp)?;
                return Ok(Some(mounted));
            }
        }
        if let Some(path) = weights.path(role)
            && path.is_file()
            && path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            && inspect_gguf_te_arch(path)
                .is_ok_and(|probe| probe.is_registered())
        {
            let mmproj = find_sibling_mmproj_gguf(path);
            let mounted = self.mount_native_text_encoder_gguf(role, path, mmproj.as_deref())?;
            return Ok(Some(mounted));
        }
        // Fallback: unified checkpoint (e.g. `anima`) carrying an embedded `text_encoder` component.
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

    /// Inspect `ctx.weights()` for a bound text-encoder checkpoint and mount it natively onto
    /// `role` when qualified (delegates to [`Self::try_mount_native_text_encoder_from_weights`]).
    pub fn try_mount_native_text_encoder_from_ctx(
        &mut self,
        ctx: &RunCtx<'_>,
        role: &str,
    ) -> Result<Option<MountedNativeLlm>> {
        self.try_mount_native_text_encoder_from_weights(ctx.weights(), role)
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
        self.declared_roles.insert(role.clone());
        self.slot_configs.insert(role, val);
        Ok(self)
    }

    /// Bind a [`Tokenizer`] returned by `req.tokenizer(role)?` and `req.tokenize(role, ...)`.
    pub fn with_tokenizer(mut self, role: impl Into<String>, tokenizer: Tokenizer) -> Self {
        let role = role.into();
        self.declared_roles.insert(role.clone());
        self.tokenizers.insert(role, tokenizer);
        self
    }

    /// Declare an active slot role so `req.has_role(role)` returns `true`.
    pub fn with_declared_role(mut self, role: impl Into<String>) -> Self {
        self.declared_roles.insert(role.into());
        self
    }

    /// Declare adapter names available on `role` for `req.adapter_set(role, names)?`.
    pub fn with_role_adapters(
        mut self,
        role: impl Into<String>,
        names: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        let role = role.into();
        self.declared_roles.insert(role.clone());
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
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let res = sess.set_adapters(overlay).map_err(map_author_error);
        self.sync_residency_atomics_locked(&sess);
        res
    }

    /// Atomically replace the entire named adapter stack on this session's weight store.
    /// If validation or GPU prebake fails, rolls back to the exact previous stack (`§1.5`).
    pub fn set_adapter_stack(
        &mut self,
        stack: Vec<(String, AdapterOverlay)>,
    ) -> Result<u64> {
        self.set_adapter_stack_with_dim0_slices(stack, None)
    }

    /// Atomically replace the named adapter stack together with optional dim-0 slice overrides on a
    /// companion slot (e.g. Fun-Acc PDD heads). Validation and rollback cover adapters, companion
    /// slot overrides, and store revision together as one transaction.
    pub fn set_adapter_stack_with_dim0_slices(
        &mut self,
        stack: Vec<(String, AdapterOverlay)>,
        slot_slices: Option<(&str, &str, Option<&HostTensor>)>,
    ) -> Result<u64> {
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let res = sess
            .set_adapter_stack_with_dim0_slices(stack, slot_slices)
            .map_err(map_author_error);
        self.sync_residency_atomics_locked(&sess);
        res
    }

    /// Push or update a named adapter overlay on this session's weight store.
    pub fn push_adapter(
        &mut self,
        name: impl Into<String>,
        overlay: impl Into<AdapterOverlay>,
    ) -> Result<u64> {
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let res = sess.push_adapter(name, overlay).map_err(map_author_error);
        self.sync_residency_atomics_locked(&sess);
        res
    }

    /// Remove a named adapter overlay from this session's weight store.
    pub fn remove_adapter(&mut self, name: &str) -> Result<(bool, u64)> {
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let res = sess.remove_adapter(name).map_err(map_author_error);
        self.sync_residency_atomics_locked(&sess);
        res
    }

    /// Clear all active adapter overlays, reset cached baked LoRA entries for this store, and
    /// invalidate backend weight bindings.
    pub fn clear_adapters(&mut self) -> u64 {
        let digest = self.store.clear_adapters();
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        sess.rebind_weights(Arc::clone(&self.store));
        self.sync_residency_atomics_locked(&sess);
        drop(sess);
        self.active_adapter_fingerprint = None;
        digest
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
        self.declared_roles.insert(role.clone());
        self.slot_configs.insert(role, cfg);
    }

    /// Execute an `#[entrypoint]` end-to-end with host-managed staged media binding, RAII
    /// artifact cleanup (`S3`), attention-precision forwarding (`S4`), high-water peak VRAM
    /// telemetry (`S5`), output artifact extraction, and structured output metadata.
    #[allow(clippy::too_many_arguments)]
    pub fn run_entrypoint(
        &mut self,
        ctx: &mut RunCtx<'_>,
        registry: &OperationRegistry,
        package: &str,
        entrypoint: &str,
        expected_schema_hash: Option<u64>,
        hints: &EntrypointPrepareHints,
        dense_attention: strassen::prelude::DenseAttention,
    ) -> Result<(serde_json::Value, u64)> {
        let empty = BTreeMap::new();
        self.run_entrypoint_with_resources(
            ctx,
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
        ctx: &mut RunCtx<'_>,
        registry: &OperationRegistry,
        package: &str,
        entrypoint: &str,
        expected_schema_hash: Option<u64>,
        hints: &EntrypointPrepareHints,
        dense_attention: strassen::prelude::DenseAttention,
        extra_resources: &BTreeMap<String, Arc<dyn Any + Send + Sync>>,
    ) -> Result<(serde_json::Value, u64)> {
        let _artifact_cleanup = ArtifactCleanupGuard::arm(Arc::clone(&self.artifacts));

        // 1. Stage declared reference / input images & timestamped videos into ArtifactStore ONCE
        //    under their exact IDs (preserving RGBA alpha when unresized; cleaned up automatically
        //    by `_artifact_cleanup` on drop).
        let default_vision_fps = self.native_llm_slot.as_ref()
            .map(|(_, mounted)| mounted.effective_video_sample_fps())
            .unwrap_or(DEFAULT_VIDEO_SAMPLE_FPS);
        let cancel_ref = ctx.cancellation();
        stage_entrypoint_media_into_store(
            &self.artifacts,
            &hints.staged_media,
            &hints.staged_media_digests,
            hints.staged_image_max_edge,
            &hints.staged_videos,
            default_vision_fps,
            cancel_ref,
        )?;

        // 2. Initialize ctx.run_meta from prepared hints.
        {
            let rm = ctx.run_meta_mut();
            if !hints.output_meta.prompt.is_empty() {
                rm.prompt = hints.output_meta.prompt.clone();
            }
            if hints.output_meta.width > 0 {
                rm.width = hints.output_meta.width;
            }
            if hints.output_meta.height > 0 {
                rm.height = hints.output_meta.height;
            }
            if hints.output_meta.seed != 0 {
                rm.seed = hints.output_meta.seed;
            }
            rm.format = hints.output_meta.format;
            rm.has_alpha = hints.output_meta.has_alpha;
            rm.single_image_result = hints.output_meta.single_image_result;
            rm.image_collection_result = hints.output_meta.image_collection_result;
            rm.references = hints.output_meta.references.clone();
            rm.adjustments = hints.output_meta.adjustments.clone();
            if hints.output_meta.text_output_field.is_some() {
                rm.text_output_field = hints.output_meta.text_output_field.clone();
            }
            for (k, v) in &hints.output_meta.extra_doc_fields {
                rm.extra_doc_fields.insert(k.clone(), v.clone());
            }
            for (k, v) in &hints.output_meta.video_fields {
                rm.video_fields.insert(k.clone(), v.clone());
            }
            if hints.output_meta.audio_sample_rate > 0 {
                rm.audio_sample_rate = hints.output_meta.audio_sample_rate;
            }
            if hints.output_meta.model_override.is_some() {
                rm.model_override = hints.output_meta.model_override.clone();
            }
        }

        // 3. Dispatch registered #[entrypoint] through OperationRegistry with per-request configs,
        //    typed prepared resources (`req.prepared::<T>()`), host resources, and zero-reparse
        //    typed input dispatch (`cr-455`) when `hints.decoded_input` is populated.
        let mut merged_resources = hints.prepared_resources.clone();
        for (k, v) in extra_resources {
            merged_resources.insert(k.clone(), Arc::clone(v));
        }
        let decoded_input = hints.take_decoded_input();
        let token = self
            .session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .dispatch_token();
        let (raw_output, req_meta, peak_vram_bytes) = self.run_request_configured(
            ctx,
            hints.steps_hint.max(1),
            dense_attention,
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

        // 4. Merge output metadata, video metadata, warnings, sidecars, and peak VRAM onto RunCtx.
        {
            let rm = ctx.run_meta_mut();
            rm.peak_vram_bytes = rm.peak_vram_bytes.max(peak_vram_bytes);
            for (k, v) in req_meta.output_meta {
                rm.extra_doc_fields.insert(k, v);
            }
            for (k, v) in req_meta.video_meta {
                if k == "audio_sample_rate"
                    && let Some(sr) = v.as_u64()
                {
                    rm.audio_sample_rate = sr as u32;
                }
                rm.video_fields.insert(k, v);
            }
            if let Some(model_ov) = req_meta.model_override {
                rm.model_override = Some(model_ov);
            }
            rm.warnings.extend(req_meta.warnings);
        }
        for sidecar in req_meta.sidecars {
            ctx.emit_sidecar(EmittedSidecar {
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
        //    into RunCtx BEFORE `_artifact_cleanup` drops and removes all request-scoped entries.
        //    IMPORTANT: test Video BEFORE Image because Video contains all Image fields plus
        //    `fps`/`frame_count`/`duration_ms`/`has_audio`.
        if let Ok(vid) = serde_json::from_value::<Video>(raw_output.clone()) {
            if !vid.is_follower_noop() {
                let bytes = {
                    let store = self.artifacts.lock().unwrap_or_else(|e| e.into_inner());
                    store
                        .resolve_video_encoded_bytes(&vid)
                        .map_err(map_author_error)?
                        .to_vec()
                };
                let prompt_opt = (!ctx.run_meta().prompt.is_empty())
                    .then(|| ctx.run_meta().prompt.clone());
                let seed_opt = (ctx.run_meta().seed != 0).then_some(ctx.run_meta().seed);
                ctx.emit_video(
                    bytes,
                    vid.media_type().to_owned(),
                    vid.width(),
                    vid.height(),
                    vid.fps().as_f64(),
                    vid.frame_count(),
                    vid.has_audio(),
                    seed_opt,
                    prompt_opt,
                )?;
                let rm = ctx.run_meta_mut();
                if rm.width == 0 {
                    rm.width = vid.width();
                }
                if rm.height == 0 {
                    rm.height = vid.height();
                }
            }
        } else {
            let extracted_images: Vec<Image> =
                if let Ok(single) = serde_json::from_value::<Image>(raw_output.clone()) {
                    vec![single]
                } else if let Ok(coll) = serde_json::from_value::<Images>(raw_output.clone()) {
                    coll.0
                } else if let Ok(list) = serde_json::from_value::<Vec<Image>>(raw_output.clone()) {
                    list
                } else {
                    Vec::new()
                };

            if !extracted_images.is_empty() {
                let prompt_opt = (!ctx.run_meta().prompt.is_empty())
                    .then(|| ctx.run_meta().prompt.clone());
                let seed_opt = (ctx.run_meta().seed != 0).then_some(ctx.run_meta().seed);
                for img in &extracted_images {
                    let bytes = {
                        let store = self.artifacts.lock().unwrap_or_else(|e| e.into_inner());
                        store
                            .resolve_image_encoded_bytes(img)
                            .map_err(map_author_error)?
                            .to_vec()
                    };
                    let fmt = image_format_from_media_type(img.media_type());
                    ctx.emit_image(
                        bytes,
                        fmt,
                        img.width(),
                        img.height(),
                        seed_opt,
                        prompt_opt.clone(),
                    )?;
                    let rm = ctx.run_meta_mut();
                    if rm.width == 0 {
                        rm.width = img.width();
                    }
                    if rm.height == 0 {
                        rm.height = img.height();
                    }
                    rm.format = fmt;
                }
            }
        }

        Ok((raw_output, peak_vram_bytes))
    }

    /// Execute an async `cr-434` / `cr-444` model body through a fresh generative [`Request<'r>`].
    pub fn run_request<T, F>(&mut self, ctx: &mut RunCtx<'_>, steps_hint: usize, f: F) -> Result<T>
    where
        F: for<'a, 'r> FnOnce(
            &'a mut Request<'r>,
        ) -> Pin<Box<dyn Future<Output = AuthorResult<T>> + 'a>>,
    {
        self.run_request_with(ctx, steps_hint, &(), |req, _| f(req))
    }

    /// Dispatch a registered `#[entrypoint]` operation through [`OperationRegistry`] using the
    /// host-sealed `DispatchToken` and a fresh generative [`Request<'r>`] (`cr-444` Spec #1).
    pub fn run_operation(
        &mut self,
        ctx: &mut RunCtx<'_>,
        registry: &OperationRegistry,
        package: &str,
        name: &str,
        expected_schema_hash: Option<u64>,
        payload: serde_json::Value,
    ) -> Result<serde_json::Value> {
        let token = self
            .session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .dispatch_token();
        self.run_request_with(
            ctx,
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

    /// Like [`Self::run_request`], also forwarding a borrowed environment reference `env` into the
    /// request closure with zero cloning.
    pub fn run_request_with<'env, E, T, F>(
        &mut self,
        ctx: &mut RunCtx<'_>,
        steps_hint: usize,
        env: &'env E,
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
            ctx,
            steps_hint,
            Default::default(),
            &empty_cfg,
            &empty_res,
            env,
            f,
        )?;
        Ok(val)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_request_configured<'env, E, T, F>(
        &mut self,
        ctx: &mut RunCtx<'_>,
        steps_hint: usize,
        dense_attention: strassen::prelude::DenseAttention,
        extra_slot_configs: &BTreeMap<String, serde_json::Value>,
        extra_resources: &BTreeMap<String, Arc<dyn Any + Send + Sync>>,
        env: &'env E,
        f: F,
    ) -> Result<(T, RequestCollectedMeta, u64)>
    where
        E: ?Sized,
        F: for<'a, 'r> FnOnce(
            &'a mut Request<'r>,
            &'a E,
        ) -> Pin<Box<dyn Future<Output = AuthorResult<T>> + 'a>>,
    {
        if ctx.is_cancelled() {
            let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
            sess.drain_ephemeral_keep_pinned();
            self.sync_residency_atomics_locked(&sess);
            return Err(ModelError::Cancelled);
        }

        // Reset per-request telemetry before preparation so a refused run never leaks stale stats.
        self.last_request_id = None;
        self.last_vram_telemetry = RequestVramTelemetry::default();

        let adapter_switched = self.sync_ctx_loras(ctx)?;

        let engine = Arc::clone(ctx.engine());
        let vram_cap_bytes = resolve_vram_cap(ctx);
        let cancel_flag = Arc::clone(ctx.cancellation());
        let cancel_token = ctx.cancel_token();
        let child_dispatcher = ctx.child_dispatcher().cloned();
        let wait_permit = ctx.wait_permit().cloned();
        let yield_gate = ctx.yield_gate().cloned();
        let process_group = ctx.process_group().cloned();
        let raw_request_id = ctx.invoke_meta().request_id.clone();
        let authority_scope = ctx.invoke_meta().authority_scope.clone();
        let text_output_field = ctx
            .run_meta()
            .text_output_field
            .clone()
            .unwrap_or_else(|| "text".to_owned());
        let op_label = operation_label_from_ctx(ctx);
        let profile = ctx.profile();
        let attention_backend = ctx.attention_backend();
        let work_dir = ctx.work_dir().map(Path::to_path_buf);
        let vram_reliever = ctx.vram_reliever();
        let bound_weight_slots: Vec<String> = ctx
            .weights()
            .slot_names()
            .into_iter()
            .map(str::to_owned)
            .collect();

        let budget = build_real_budget(ctx, &engine, vram_cap_bytes, steps_hint)?;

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

        let default_slot = self.default_slot.clone();
        let text_template = self.text_encode_template.clone();
        let text_backend_id = self.text_backend_id.clone();
        let text_encoder_roles = self.text_encoder_roles.clone();
        let custom_text_roles = self.custom_text_roles.clone();
        let mut slot_configs = self.slot_configs.clone();
        for (k, v) in extra_slot_configs {
            slot_configs.insert(k.clone(), v.clone());
        }
        let mut host_resources = self.session_resources.clone();
        for (k, v) in extra_resources {
            host_resources.insert(k.clone(), Arc::clone(v));
        }
        let tokenizers = self.tokenizers.clone();
        let declared_roles = self.declared_roles.clone();
        let role_adapters = self.role_adapters.clone();
        let artifacts = Arc::clone(&self.artifacts);
        let _yield_loop_guard = yield_gate.as_ref().map(|g| g.enter_loop());

        // One monitor spans the entire host invocation, even when it executes multiple forwards.
        let local_monitor;
        let vram_monitor = if let Some(monitor) = ctx.vram_monitor() {
            monitor
        } else {
            local_monitor =
                VramHighWaterMonitor::start(Arc::clone(&engine), DEFAULT_VRAM_SAMPLING_INTERVAL_MS);
            &local_monitor
        };

        let (res, req_meta, peak_plan_vram_bytes, executed_kernels, end_resident_pinned) = {
            let mut sess_guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
            {
                let backend = sess_guard.backend_mut();
                backend.config_mut().oom_limit_bytes = vram_cap_bytes;
                backend.set_process_group(process_group);
            }
            sess_guard.clear_peak_plan_vram_bytes();
            sess_guard.clear_executed_kernels();
            sess_guard.set_request_spec(spec);

            let (text_encoder, sink) = ctx.text_encoder_and_sink_mut();
            let wants_previews = sink.wants_previews();
            let sink_mutex: Mutex<SharedSinkState<'_>> =
                Mutex::new((sink, 0usize, 0usize, String::new()));
            let sink_ref = &sink_mutex;

            let mut host = SessionRequestHost::new(&mut sess_guard)
                .with_default_slot(default_slot)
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
                        guard.0.on_stage(stage);
                        guard.3.clear();
                        guard.3.push_str(stage);
                    }
                })
                .with_stage_phase_cb(move |stage, phase| {
                    vram_monitor.sample_now();
                    if let Ok(mut guard) = sink_ref.lock() {
                        guard.0.on_stage_with_phase(stage, Some(phase));
                        guard.3.clear();
                        guard.3.push_str(stage);
                    }
                })
                .with_progress_cb(move |step, total, msg| {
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
                            guard.0.on_progress(step, total, None);
                        }
                    }
                })
                .with_progress_sigma_cb(move |step, total, sigma| {
                    vram_monitor.sample_now();
                    if let Ok(mut guard) = sink_ref.lock() {
                        guard.1 = step;
                        guard.2 = total;
                        guard.0.on_progress(step, total, sigma);
                    }
                });
            if let Some(dir) = work_dir {
                host = host.with_work_dir(dir);
            }
            {
                let eng_ephem = Arc::clone(&engine);
                host = host.with_release_ephemera_cb(move || {
                    if let Some(reliever) = vram_reliever {
                        reliever.release_ephemera(&eng_ephem);
                    } else {
                        eng_ephem.release_ephemeral_buffers();
                    }
                });
            }
            {
                let eng_relieve = Arc::clone(&engine);
                host = host.with_relieve_vram_cb(move |min_free, force_aggressive| {
                    if let Some(reliever) = vram_reliever {
                        reliever.relieve_for_decode(&eng_relieve, min_free, force_aggressive);
                    } else {
                        eng_relieve.release_ephemeral_buffers();
                    }
                });
            }
            if let Some(gate) = yield_gate {
                host = host.with_yield_gate(gate);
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
            for role in declared_roles {
                host = host.with_declared_role(role);
            }
            for role in text_encoder_roles {
                host = host.with_text_role_scoped(
                    role,
                    RunCtxTextEncoderRole {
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
            for (role, cfg) in slot_configs {
                host = host.with_slot_config_json(role, cfg);
            }
            for (key, res) in host_resources {
                host = host.with_host_resource_any(key, res);
            }
            for (role, tok) in tokenizers {
                host = host.with_tokenizer(role, tok);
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

            let out = strassen::exec::with_request_cancellation(cancel_flag, || {
                with_request(&mut host, |req| block_on(f(req, env)))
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

            if out.is_ok() {
                sess_guard.settle_request_keep_warm();
            } else {
                sess_guard.drain_ephemeral_keep_pinned();
            }
            let plan_peak = sess_guard.peak_plan_vram_bytes();
            let kernels = sess_guard.executed_kernels().clone();
            let pinned_end = sess_guard.backend().resident_pinned_bytes();
            self.sync_residency_atomics_locked(&sess_guard);
            if adapter_switched && out.is_err() {
                let _ = self.store.remove_adapter(CTX_LORA_ADAPTER_NAME);
                sess_guard.rebind_weights(Arc::clone(&self.store));
                self.sync_residency_atomics_locked(&sess_guard);
            }
            (out, collected, plan_peak, kernels, pinned_end)
        };

        if adapter_switched && res.is_err() {
            self.active_adapter_fingerprint = Some([0u8; 32]);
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
    pub fn backend_stats(&self) -> strassen::exec::LiveBackendStats {
        self.session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .backend()
            .stats()
            .clone()
    }

    /// Drain in-flight work and ephemeral arena/staging buffers on Tier-2 yield while preserving
    /// warm pinned weights (`cr-434` §6 rule 6).
    pub fn drain_for_yield(&mut self) {
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        sess.drain_ephemeral_keep_pinned();
        self.sync_residency_atomics_locked(&sess);
    }

    /// Release all GPU backing (arena, staging slots, pinned weights) and clear the baked LoRA
    /// host cache on full session eviction / VRAM release.
    pub fn drain_all_for_release(&mut self) {
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        sess.drain_ephemeral();
        self.sync_residency_atomics_locked(&sess);
        drop(sess);
        self.baked_cache.invalidate_source(self.store.source_id());
    }

    /// Number of pinned weights currently resident on device.
    pub fn resident_pinned_weight_count(&self) -> usize {
        self.session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .backend()
            .resident_pinned_weight_count()
    }

    /// Honest invalidation summary from the most recent weight/adapter rebind on this session.
    pub fn last_weight_invalidation(&self) -> strassen::author::WeightInvalidationSummary {
        self.session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_weight_invalidation()
            .clone()
    }

    /// Snapshot of the host [`BakedWeightCache`] telemetry.
    pub fn baked_cache_stats(&self) -> strassen::exec::BakedWeightCacheStats {
        self.baked_cache.stats()
    }

    /// Snapshot of the unified [`strassen::exec::HostWeightSlabPool`] telemetry (`var-051`).
    pub fn host_slab_pool_stats(&self) -> strassen::exec::HostSlabPoolStats {
        self.session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .backend()
            .host_slab_pool()
            .stats()
    }

    /// Active request spec recorded on the underlying [`AuthorSession`] (host diagnostics only).
    pub fn active_request_spec(&self) -> RequestSpec {
        self.session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .request_spec()
            .clone()
    }

    /// Synchronize an explicit [`LoraSet`] onto `self.store` atomically.
    pub fn sync_loras(&mut self, loras: &Arc<LoraSet>) -> Result<bool> {
        self.sync_lora_set(loras)
    }

    /// Synchronize an explicit [`LoraSet`] together with optional companion dim-0 slice overrides
    /// (e.g. Fun-Acc PDD per-step heads) and companion slot config in one atomic transaction.
    pub fn sync_loras_with_dim0_slices(
        &mut self,
        loras: &Arc<LoraSet>,
        slot_slices: Option<(&str, &str, Option<&HostTensor>)>,
        slot_config: Option<(&str, Option<serde_json::Value>)>,
    ) -> Result<bool> {
        let incoming_lora_fp = compute_lora_set_digest(loras);
        let incoming_slices_fp =
            compute_companion_slices_digest(slot_slices, slot_config.as_ref());
        if self.active_adapter_fingerprint == Some(incoming_lora_fp)
            && self.active_companion_slices_fingerprint == Some(incoming_slices_fp)
        {
            return Ok(false);
        }

        let is_empty = loras.is_empty() || incoming_lora_fp == [0u8; 32];
        let stack = if is_empty {
            Vec::new()
        } else {
            vec![(
                CTX_LORA_ADAPTER_NAME.to_owned(),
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
        self.active_adapter_fingerprint = Some(incoming_lora_fp);
        self.active_companion_slices_fingerprint = Some(incoming_slices_fp);
        Ok(true)
    }

    /// Synchronize `ctx.loras()` onto `self.store` atomically (`A8`). Returns `Ok(true)` if the
    /// active adapter state changed on this call.
    fn sync_ctx_loras(&mut self, ctx: &RunCtx<'_>) -> Result<bool> {
        self.sync_lora_set(ctx.loras())
    }

    fn sync_lora_set(&mut self, loras: &Arc<LoraSet>) -> Result<bool> {
        let incoming_fp = compute_lora_set_digest(loras);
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

        if self.active_adapter_fingerprint.is_none() {
            if is_empty {
                self.store.clear_adapters();
                self.session
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .rebind_weights(Arc::clone(&self.store));
            } else {
                self.store.clear_adapters();
                if let Err(err) = self.push_adapter(
                    CTX_LORA_ADAPTER_NAME,
                    AdapterOverlay::from_lora_set(Arc::clone(&effective_loras)),
                ) {
                    self.active_adapter_fingerprint = None;
                    self.session
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .rebind_weights(Arc::clone(&self.store));
                    return Err(err);
                }
            }
            self.active_adapter_fingerprint = Some(incoming_fp);
            return Ok(true);
        }

        if self.active_adapter_fingerprint == Some(incoming_fp) {
            return Ok(false);
        }

        let res = if is_empty {
            self.remove_adapter(CTX_LORA_ADAPTER_NAME).map(|_| ())
        } else {
            self.push_adapter(
                CTX_LORA_ADAPTER_NAME,
                AdapterOverlay::from_lora_set(Arc::clone(&effective_loras)),
            )
            .map(|_| ())
        };
        if let Err(err) = res {
            self.active_adapter_fingerprint = None;
            self.session
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .rebind_weights(Arc::clone(&self.store));
            return Err(err);
        }
        self.active_adapter_fingerprint = Some(incoming_fp);
        Ok(true)
    }
}

fn compute_companion_slices_digest(
    slot_slices: Option<(&str, &str, Option<&HostTensor>)>,
    slot_config: Option<&(&str, Option<serde_json::Value>)>,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctx::{InvokeMeta, LocalRunHarness, NoopProgressSink};
    use crate::text_encoder::TextEncoderService;
    use strassen::WeightResolver;
    use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
    use strassen::prelude::{
        Attn, Cache, Causal, GenerateOptions, Generated, ImageEncode, Kv, Lm, LmOut, Media, Ops,
        Pos, TextEncode, Tokens, Toks,
    };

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
    };

    struct MultimodalEchoEncoder;

    impl TextEncoderService for MultimodalEchoEncoder {
        fn encode(&self, req: &TextEncodeRequest) -> Result<TextEncodeOutput> {
            // Encode prompt + ordered reference digests/widths deterministically so swapping
            // reference[0] and reference[1] changes both hidden states and image_pad_mask!
            let ref_sig: f32 = req
                .images
                .iter()
                .enumerate()
                .map(|(idx, img)| ((idx + 1) as f32) * (f32::from(img.rgb[0]) + 1.0))
                .sum();
            let hidden = vec![1.0 + ref_sig, 2.0, 3.0, 4.0];
            let image_pad_mask = if req.images.is_empty() {
                None
            } else {
                let mut m = vec![false];
                for _ in &req.images {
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
        let ctx = harness.ctx().unwrap();
        let monitor = VramHighWaterMonitor::start(Arc::clone(ctx.engine()), 50);
        let mut ctx = ctx.with_vram_monitor(&monitor);
        let store = Arc::new(CheckpointWeightStore::new());
        store
            .insert_f32("model", "proj.weight", [4, 4], &[1.0; 16])
            .unwrap();
        let mut host = HostAuthorSession::open_inner(&ctx, store, false).unwrap();
        let result = host
            .run_request(&mut ctx, 1, |req| {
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
            reclaim_idle_session(
                usize::MAX,
                &host.session,
                &host.resident_pinned_bytes_atomic,
                &host.resident_scratch_bytes_atomic,
                &host.resident_tensor_bytes_atomic,
            )
        };
        let busy = host.session.lock().unwrap();
        assert_eq!(reclaim(), 0);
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
        };

        let mut harness = LocalRunHarness::new();
        let mut ctx = harness.ctx().unwrap();
        let store = Arc::new(CheckpointWeightStore::new());
        store
            .insert_f32("model", "token_embd.weight", [8, 4], &[0.25_f32; 32])
            .unwrap();
        store
            .insert_f32("model", "output.weight", [8, 4], &[0.5_f32; 32])
            .unwrap();
        let mut host = HostAuthorSession::open_inner(&ctx, store, false)
            .unwrap()
            .with_slot_config("model", &serde_json::json!({}))
            .unwrap()
            .with_tokenizer(
                "model",
                Tokenizer::from_whitespace_vocab(&[
                    "t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7",
                ]),
            );

        fn run_reusable_turn(host: &mut HostAuthorSession, ctx: &mut RunCtx<'_>) -> Generated {
            host.run_request(ctx, 1, |req| {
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

        // Turn 1 populates both pinned weights (256 B) and reusable LLM KV prefix tensors in
        // `DeviceTensorStore`.
        let gen1 = run_reusable_turn(&mut host, &mut ctx);
        assert_eq!(gen1.usage.cached, 0);
        let pinned_before = host.resident_pinned_bytes();
        let pinned_count_before = host.resident_pinned_weight_count();
        let scratch_before = host.resident_scratch_bytes_atomic.load(Ordering::Acquire);
        let tensors_before = host.resident_tensor_bytes_atomic.load(Ordering::Acquire);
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

        // Finite reclaim sized to scratch + cached KV prefix tensors releases them without
        // stranding `tensor_store` residency or needlessly evicting pinned weights.
        let target_prefix = scratch_before.saturating_add(tensors_before) as usize;
        assert_eq!(
            reclaim_idle_session(
                target_prefix,
                &host.session,
                &host.resident_pinned_bytes_atomic,
                &host.resident_scratch_bytes_atomic,
                &host.resident_tensor_bytes_atomic,
            ),
            0
        );
        assert_eq!(host.resident_scratch_bytes_atomic.load(Ordering::Acquire), 0);
        assert_eq!(host.resident_tensor_bytes_atomic.load(Ordering::Acquire), 0);
        assert_eq!(
            host.session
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

        // Turn 2 with the identical prompt misses the cleared prefix cache (`usage.cached == 0`)
        // and repopulates `llm_prefix_cache`.
        let gen2 = run_reusable_turn(&mut host, &mut ctx);
        assert_eq!(
            gen2.usage.cached, 0,
            "finite reclaim must clear llm_prefix_cache so stale KV prefixes are not stranded"
        );
        let scratch2 = host.resident_scratch_bytes_atomic.load(Ordering::Acquire);
        let tensors2 = host.resident_tensor_bytes_atomic.load(Ordering::Acquire);
        assert!(tensors2 > 0);

        // Finite reclaim exceeding scratch + prefix cache by 1 byte clears prefix tensors first
        // and evicts ONLY the remaining shortfall from cold pinned weights (1 of 2 weights).
        let target_spill = scratch2.saturating_add(tensors2) as usize + 1;
        assert_eq!(
            reclaim_idle_session(
                target_spill,
                &host.session,
                &host.resident_pinned_bytes_atomic,
                &host.resident_scratch_bytes_atomic,
                &host.resident_tensor_bytes_atomic,
            ),
            0
        );
        assert_eq!(host.resident_tensor_bytes_atomic.load(Ordering::Acquire), 0);
        assert_eq!(
            host.session
                .lock()
                .unwrap()
                .tensor_store()
                .resident_tensor_bytes(),
            0
        );
        assert_eq!(host.resident_pinned_weight_count(), pinned_count_before - 1);
        assert!(host.resident_pinned_bytes() > 0 && host.resident_pinned_bytes() < pinned_before);
    }

    #[test]
    fn open_refuses_cpu_engine_loudly_per_mf10() {
        let mut harness = LocalRunHarness::new();
        let ctx = harness.ctx().unwrap();
        let store = Arc::new(CheckpointWeightStore::new());
        let err = match HostAuthorSession::open(&ctx, store) {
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

        let mut ctx = harness.ctx().unwrap().with_invoke_meta(InvokeMeta {
            variant_name: "base".into(),
            vram_cap_bytes: Some(96 * 1024 * 1024),
            invoke_unbound: BTreeMap::new(),
            request_id: Some("req-998877".into()),
            operation_package: Some("_/probe".into()),
            operation_name: Some("generate".into()),
            authority_scope: None,
        });
        let mut host = HostAuthorSession::open_inner(&ctx, Arc::clone(&store), false).unwrap();

        // Register 2 distinct immutable Image handles in the host ArtifactStore.
        let (img_a, img_b) = {
            let mut art = host.artifact_store().lock().unwrap();
            let a = art.register_image_rgb8(2, 2, vec![10u8; 12]).unwrap();
            let b = art.register_image_rgb8(2, 2, vec![200u8; 12]).unwrap();
            (a, b)
        };

        let (res_ab, res_ba, res_empty, preview_ok) = host
            .run_request_with(
                &mut ctx,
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

                        // Empty prompt & zero-reference run must still succeed cleanly.
                        let enc_empty = req
                            .encode_text("text_encoder", &TextEncode::raw(&TEST_LM, ""))
                            .await?;

                        // RecordingProgressSink wants_previews() == true -> preview succeeds!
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
        // Request scratch settled on success while pinned weight stays warm!
        assert_eq!(host.resident_pinned_weight_count(), 1);
        assert_eq!(
            host.session.lock().unwrap().backend().allocated_arena_bytes(),
            0
        );
        assert_eq!(
            host.session.lock().unwrap().tensor_store().live_tensor_count(),
            0
        );

        // Request scratch also settles on ordinary error while keeping pinned weight warm.
        let err_res: Result<HostTensor> = host.run_request(&mut ctx, 4, |req| {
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
            host.session.lock().unwrap().backend().allocated_arena_bytes(),
            0
        );
        assert_eq!(
            host.session.lock().unwrap().tensor_store().live_tensor_count(),
            0
        );

        // Real grant clamped by vram_cap_bytes (96 MiB < 128 MiB), NOT hardcoded 24 GiB!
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
        // Mask, pooled, image_spans, and ordered reference digests preserved!
        assert_eq!(res_ab.1.len(), 7);
        assert_eq!(res_ab.2, vec![0.5, 0.25]);
        assert_eq!(res_ab.3.image_spans.len(), 2);
        assert_eq!(res_ab.3.reference_digests.len(), 2);
        // Swapping reference [0] and [1] changes hidden, reference_digests, AND conditioning_digest!
        assert_ne!(res_ab.0[0], res_ba.0[0]);
        assert_ne!(res_ab.3.reference_digests, res_ba.1.reference_digests);
        assert_ne!(res_ab.3.conditioning_digest, res_ba.1.conditioning_digest);
        // Empty prompt / zero references has empty image_spans & reference_digests.
        assert!(res_empty.image_spans.is_empty());
        assert!(res_empty.reference_digests.is_empty());

        // Verify adapter push uses BakedWeightCache and updates output deterministically.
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
        host.push_adapter("boost", loras).unwrap();
        let boosted = host
            .run_request(&mut ctx, 4, |req| {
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

        // Reopen Session B on the SAME store with empty ctx.loras() (both initial & incoming epochs 0):
        // MUST clear Session A's overlay and produce unadapted base output [1, 2, 3, 4]!
        let mut host_b = HostAuthorSession::open_inner(&ctx, Arc::clone(&store), false).unwrap();
        let clean = host_b
            .run_request(&mut ctx, 4, |req| {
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
        drop(ctx);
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
        let step_ctx =
            strassen::StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
        let weights = crate::weights::WeightSlots::new();
        let staged = cozy_plugin_spec::StagedInputs::default();
        let mut sink = NoopProgressSink;
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let te = MultimodalEchoEncoder;
        let mut ctx = RunCtx::new(
            Arc::clone(&engine),
            step_ctx,
            &weights,
            &te,
            &staged,
            &mut sink,
            None,
            cancel,
        );
        let store = Arc::new(CheckpointWeightStore::new());
        let mut host = HostAuthorSession::open_inner(&ctx, store, false).unwrap();
        let img = host
            .artifact_store()
            .lock()
            .unwrap()
            .register_image_rgb8(2, 2, vec![42u8; 12])
            .unwrap();
        let outcome = host
            .run_request_with(&mut ctx, 1, &img, |req, img| {
                Box::pin(async move {
                    assert!(!req.preview_available());
                    // offer_preview is a no-op when previews are off.
                    req.offer_preview(&(), |_ops, ()| {
                        Err(AuthorError::InvalidOp {
                            op: "should_not_run".into(),
                            detail: "offer_preview ran when preview_available == false".into(),
                        })
                    })?;
                    // explicit req.preview must return Unsupported (NEVER silent Ok!).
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

        // 1. Verify parking `block_on` parks the thread until woken by a background thread.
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

        // 2. ChildCancelled must NOT map to ModelError::Cancelled (only parent Cancelled does).
        assert!(matches!(
            map_author_error(AuthorError::Cancelled),
            ModelError::Cancelled
        ));
        assert!(matches!(
            map_author_error(AuthorError::ChildCancelled { call_index: 3 }),
            ModelError::Execution(ref msg) if msg.contains("child operation 3 cancelled")
        ));
    }

    #[test]
    fn failed_lora_switch_rolls_back_and_subsequent_request_renders_requested_lora_cleanly() {
        // A8: Request 1 (LoRA A) -> Request 2 (failing LoRA B) -> Request 3 (LoRA A)
        // must render A cleanly (and Request 4 empty renders base).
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
        // Failing LoRA B has invalid output dimension [3, 4] vs checkpoint [4, 4].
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

        let ctx_open = harness.ctx().unwrap();
        let mut host = HostAuthorSession::open_inner(&ctx_open, Arc::clone(&store), false).unwrap();
        drop(ctx_open);

        let run_once = |host: &mut HostAuthorSession, ctx: &mut RunCtx<'_>| -> Result<Vec<f32>> {
            let out = host.run_request(ctx, 1, |req| {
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

        // Request 1: LoRA A -> [1 + 5, 2, 3, 4] = [6, 2, 3, 4].
        let mut ctx_a1 = harness.ctx().unwrap().with_loras(Arc::clone(&lora_a));
        assert_eq!(
            run_once(&mut host, &mut ctx_a1).unwrap(),
            vec![6.0, 2.0, 3.0, 4.0]
        );
        drop(ctx_a1);

        // Request 2: failing LoRA B -> MUST fail and roll back cleanly.
        let mut ctx_b = harness.ctx().unwrap().with_loras(Arc::clone(&lora_b_bad));
        assert!(run_once(&mut host, &mut ctx_b).is_err());
        drop(ctx_b);

        // Request 3: LoRA A -> MUST re-apply and render A cleanly ([6, 2, 3, 4]).
        let mut ctx_a2 = harness.ctx().unwrap().with_loras(Arc::clone(&lora_a));
        assert_eq!(
            run_once(&mut host, &mut ctx_a2).unwrap(),
            vec![6.0, 2.0, 3.0, 4.0]
        );
        drop(ctx_a2);

        // Request 4: empty adapters -> renders unadapted base ([1, 2, 3, 4]).
        let mut ctx_empty = harness.ctx().unwrap();
        assert_eq!(
            run_once(&mut host, &mut ctx_empty).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn host_author_session_auto_mounts_registered_llm_arch_and_encodes_on_device() {
        use strassen::prelude::{Kv, Lm, LmOut, Ops, Pos, Toks};
        use tensorfs::format::{
            ALIGN, Body, ClassRef, Component, Dtype as CozyDtype, Header, Location, Metadata,
            Tensor as CozyTensor,
        };
        use crate::native_llm::{
            CozytensorsConfigCtx, GgufConfigCtx, LlmArchSpec, MountedArchFacts,
            ParsedLlmConfig, compact_arch_tag, register_global_llm_arch,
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
        };

        struct TinyTeArchSpec;
        impl LlmArchSpec for TinyTeArchSpec {
            fn id(&self) -> &'static str {
                "tiny_test_te"
            }
            fn matches_tag(&self, raw_tag: &str) -> bool {
                compact_arch_tag(raw_tag) == "tinytestte"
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
            fn parse_gguf_config(
                &self,
                _ctx: &GgufConfigCtx<'_>,
            ) -> strassen::Result<ParsedLlmConfig> {
                Err(strassen::Error::Unsupported("unused".into()))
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
        let hdr = Header::new(vec![chunk_ref], None, vec![te_comp], Metadata::new()).unwrap();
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
        let mut ctx = harness.ctx().unwrap();
        let mut host = HostAuthorSession::open_inner(&ctx, Arc::clone(&ws), false).unwrap();
        let mounted = host.try_mount_native_text_encoder_from_weights(&weights, "text_encoder")
            .unwrap().expect("registered text encoder must be discovered through the production host");
        assert_eq!(mounted.arch_id, "tiny_test_te");
        assert!(host.has_native_text_encoder("text_encoder"));
        assert!(ws.contains("text_encoder", "token_embd.weight"));

        let (backend_id, shape, vals) = host
            .run_request(&mut ctx, 1, |req| {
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
        // Specific #5415 review #8 regression check: 12.4 GiB MUST be strictly greater than 12.0 GiB!
        let u_12_0 = compute_monotonic_usable_vram(true, ws, 12 * 1024 * MIB, None);
        let u_12_4 = compute_monotonic_usable_vram(true, ws, (124 * 1024 * MIB) / 10, None);
        assert!(
            u_12_4 > u_12_0,
            "12.4 GiB ({u_12_4}) must exceed 12.0 GiB ({u_12_0})"
        );
        // Explicit 6 GiB cap leaves realistic driver/context headroom so NVML peak stays <= 6 GiB.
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
            let ctx = harness.ctx().unwrap();
            build_real_budget(&ctx, &engine, cap, 1)
                .unwrap()
                .usable_vram_bytes
        };

        // Strictest positive bound wins in BOTH orderings.
        assert_eq!(run(Some(256 * MIB), 128 * MIB, None), 128 * MIB);
        assert_eq!(run(Some(128 * MIB), 256 * MIB, None), 128 * MIB);
        // Zero values are treated as unset, never collapsing budget to 0.
        assert_eq!(run(Some(0), 192 * MIB, None), 192 * MIB);
        assert_eq!(run(Some(192 * MIB), 0, None), 192 * MIB);
        // Both unset falls back to vram_cap_bytes or CPU default.
        assert_eq!(run(None, 0, Some(96 * MIB)), 96 * MIB);
        assert_eq!(run(None, 0, None), CPU_TEST_DEFAULT_BUDGET_BYTES);
    }

    #[test]
    fn demote_to_host_preserves_host_slab_pool_and_baked_cache() {
        let store = Arc::new(CheckpointWeightStore::new());
        let mut eye = vec![0.0_f32; 16];
        for i in 0..4 {
            eye[i * 4 + i] = 1.0;
        }
        store
            .insert_f32("model", "proj.weight", [4, 4], &eye)
            .unwrap();

        let mut harness = LocalRunHarness::new();
        let mut ctx = harness.ctx().unwrap();
        let engine = Engine::cpu(strassen::SmArch::Sm120);
        let mut host = HostAuthorSession::open_for_cpu_test(engine, None, Arc::clone(&store))
            .unwrap();
        let budget = varena::PinnedHostBudget::with_limit(64 * 1024);
        let isolated_pool = Arc::new(strassen::exec::HostWeightSlabPool::with_budget(
            Arc::clone(&budget),
            strassen::exec::HostSlabPoolConfig {
                max_bytes: None,
                promote_after_fills: 1,
                enforce_live_admission: false,
            },
        ));
        host.session
            .lock()
            .unwrap()
            .backend_mut()
            .set_host_slab_pool(Arc::clone(&isolated_pool));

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
        host.push_adapter("boost", loras).unwrap();

        let run1 = host
            .run_request(&mut ctx, 1, |req| {
                Box::pin(async move {
                    let x = req
                        .import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [1, 4])?)
                        .await?;
                    let y = req.compute(&x, |ops, v| ops.linear("proj", v, 4)).await?;
                    req.readback(&y).await
                })
            })
            .unwrap();
        assert_eq!(run1.to_f32().unwrap(), vec![2.0, 2.0, 3.0, 4.0]);
        let bakes_before = host.baked_cache_stats().bakes;
        assert!(bakes_before >= 1);
        assert!(host.resident_pinned_bytes() > 0);

        // Demote to host RAM (`WarmResidency::HostRam`):
        // - releases 100% of device/pinned residency,
        // - captures pinned weights into HostWeightSlabPool,
        // - preserves BakedWeightCache (does NOT blindly invalidate baked LoRAs!).
        host.demote_to_host();
        assert_eq!(host.resident_pinned_bytes(), 0);
        assert_eq!(host.host_slab_pool_stats().demote_captures, 1);
        assert!(host.baked_cache_stats().entries >= 1);

        // Next request after swap-back hits both HostWeightSlabPool and BakedWeightCache (0 re-bakes).
        let run2 = host
            .run_request(&mut ctx, 1, |req| {
                Box::pin(async move {
                    let x = req
                        .import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [1, 4])?)
                        .await?;
                    let y = req.compute(&x, |ops, v| ops.linear("proj", v, 4)).await?;
                    req.readback(&y).await
                })
            })
            .unwrap();
        assert_eq!(run2.to_f32().unwrap(), vec![2.0, 2.0, 3.0, 4.0]);
        assert_eq!(host.baked_cache_stats().bakes, bakes_before);
        assert!(host.backend_stats().host_slab_hits_total >= 1);

        isolated_pool.clear();
        assert_eq!(budget.used_bytes(), 0);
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
        let cancel = std::sync::atomic::AtomicBool::new(false);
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
                assert!(px[0] >= 250 && px[1] == 0 && px[2] == 0, "dark fringe in {px:?}");
            } else {
                saw_transparent = true;
                assert_eq!(px, &[0u8, 0, 0, 0][..]);
            }
        }
        assert!(saw_opaque && saw_transparent);
    }
}
