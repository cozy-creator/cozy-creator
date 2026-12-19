//! Strassen v1 [`ModelPlugin`] and warm [`ModelSession`] for **`Hy-Nomas`** (`_/hy-nomas`,
//! `cr-407` Wave 2B).
//!
//! Single-source-of-truth schema flattened directly from [`cozy_model_catalog::models::hy_nomas`],
//! compiled under `#![forbid(unsafe_code)]`, `#![deny(unused_variables)]`, and
//! `#![deny(clippy::rest_pat_in_fully_bound_structs)]` so every advertised field is guaranteed to
//! be consumed.

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cozy_model_catalog::models::hy_nomas::{
    GenerateInput, GenerateInputFields, SPEC as HY_NOMAS_SPEC,
};
use cozy_plugin_spec::{
    AspectRatio, MediaKind, ModelInputs, ModelOutput, ModelSpec, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
use strassen::adapter::{AttentionPolicy, LoraSet, ModelWorkload};
#[cfg(feature = "cuda")]
use strassen::adapter::QuantPolicy;
use strassen::engine::Engine;
use strassen::graph_cache::{ExecutionRegime, GraphCache, GraphKey, RefSegmentMeta};
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
use strassen::yield_gate::StepYieldGate;
use strassen::DenoiseGeometry;
use strassen_model::{
    ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation, Result, RunCtx,
    RunProgressSink, TextEncodeRequest, WeightSlots,
};
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

use crate::camera::{CameraExtrinsics, CameraPreset, CameraTrajectory, WasdCameraInput};
use crate::config::{
    DecoderKind, HY_NOMAS_DEFAULT_FRAMES, HY_NOMAS_FLOW_SHIFT, HY_NOMAS_FPS, HY_NOMAS_MAX_FRAMES,
    HY_NOMAS_MAX_SIDE, HY_NOMAS_MAX_TEXT_TOKENS, HY_NOMAS_QWEN25_VL_LAYER_OUT,
    HY_NOMAS_QWEN25_VL_MAX_LAYER, HY_NOMAS_SPATIAL_COMPRESSION, HY_NOMAS_SYSTEM_PROMPT_DROP_IDX,
    HY_NOMAS_TEMPORAL_COMPRESSION, HyNomasConfig, hy_nomas_format_qwen_prompt,
    resolve_hy_nomas_canvas,
};
use crate::dcae_v::{DcaeV, DcaeVConfig};
use crate::dit::HyNomasDiT;
use crate::kv_cache::KvStorageDtype;
use crate::pipeline::{
    HyNomasCallback, HyNomasConditioning, HyNomasNoiseSource, HyNomasParityTaps, HyNomasPipeline,
    HyNomasSession, HyNomasTurnParams, HyNomasVideoDecoder, encode_rgb_frames_to_mp4,
};
use crate::pixelumm::{PixelUmmConfig, PixelUmmDecoder};

static NEXT_SESSION_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

/// Maximum number of concurrent warm Hy-Nomas interactive sessions retained per runner
/// (LRU eviction prevents unbounded VRAM growth across distinct `session_id`s).
pub const HY_NOMAS_MAX_WARM_SESSIONS: usize = 8;

// ============================================================================
// Typed `#[derive(ModelInputs)]` Entrypoint Contract (Single Source of Truth)
// ============================================================================

/// Wire input contract for `hy-nomas/generate` (flattens catalog [`GenerateInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "Hy-Nomas (tencent/Hy-Nomas, Apache 2.0 8.55B 8-step segment-autoregressive interactive world model): 720p 24fps T2V, I2V reference seeding, and persistent multi-turn KV continuation with SE(3) camera control."
)]
pub struct HyNomasGenerateInputs {
    #[cozy(flatten)]
    pub catalog: GenerateInput,
    pub num_frames: Option<u64>,
    pub fps: Option<f64>,
    pub aspect_ratio: Option<AspectRatio>,
    pub flow_shift: Option<f64>,
}

// ============================================================================
// Normalized Internal Request & Qwen2.5-VL Text Encode Builder
// ============================================================================

#[derive(Debug, Clone)]
struct NormalizedHyNomasRequest {
    prompt: String,
    width: u32,
    height: u32,
    num_frames: u32,
    fps: f64,
    steps: usize,
    flow_shift: f64,
    seed: u64,
    session_id: String,
    reset_session: bool,
    rollback_turn: bool,
    camera: CameraTrajectory,
    decoder: DecoderKind,
    kv_storage: KvStorageDtype,
    first_frame: Option<StagedMedia>,
    explicit_dimensions: bool,
    warnings: Vec<String>,
    adjustments: Vec<Value>,
}

/// Build the canonical `Qwen2.5-VL-7B` [`TextEncodeRequest`] for Hy-Nomas (`hidden_states[-3]` =
/// `l_out-25`, `max_layer = 26`, `drop_idx = 108`, NO final norm, `PROMPT_TEMPLATE_ENCODE_VIDEO_JSON`).
pub fn hy_nomas_text_encode_request(
    prompt: &str,
    turn_index: usize,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let formatted = hy_nomas_format_qwen_prompt(prompt, turn_index, true);
    let mut req = TextEncodeRequest::new(
        formatted,
        HY_NOMAS_MAX_TEXT_TOKENS + HY_NOMAS_SYSTEM_PROMPT_DROP_IDX,
    )
    .with_layer_indices(vec![HY_NOMAS_QWEN25_VL_LAYER_OUT as i32])
    .with_max_layer(HY_NOMAS_QWEN25_VL_MAX_LAYER)
    .with_drop_idx(HY_NOMAS_SYSTEM_PROMPT_DROP_IDX)
    .with_include_final_norm(false)
    .with_hf_hidden_state_index(false)
    .with_concat_layers(false)
    .with_chat_template_tokens(false, true);
    if let Some(dim) = expected_hidden_dim {
        req = req.with_expected_hidden_dim(dim);
    }
    req
}

fn snap_multiple(val: u32, mult: u32) -> u32 {
    if mult <= 1 {
        return val;
    }
    val.div_ceil(mult)
        .checked_mul(mult)
        .unwrap_or_else(|| (u32::MAX / mult) * mult)
}

fn parse_camera_trajectory(
    camera_preset: &str,
    camera_extrinsics: Option<Vec<Value>>,
    camera_wasd: Option<Value>,
) -> Result<CameraTrajectory> {
    if let Some(ext_vals) = camera_extrinsics {
        let poses: Vec<CameraExtrinsics> = serde_json::from_value(Value::Array(ext_vals))
            .map_err(|e| ModelError::InvalidInput(format!("invalid `camera_extrinsics`: {e}")))?;
        return Ok(CameraTrajectory::Extrinsics { poses });
    }
    if let Some(wasd_val) = camera_wasd {
        let input: WasdCameraInput = serde_json::from_value(wasd_val)
            .map_err(|e| ModelError::InvalidInput(format!("invalid `camera_wasd`: {e}")))?;
        return Ok(CameraTrajectory::Wasd { input });
    }
    let trimmed = camera_preset.trim().to_ascii_lowercase();
    if trimmed.is_empty() || trimmed == "none" {
        return Ok(CameraTrajectory::None);
    }
    let preset = CameraPreset::parse_str(&trimmed).map_err(ModelError::Strassen)?;
    Ok(CameraTrajectory::Preset { preset })
}

fn consume_generate_inputs(
    inputs: HyNomasGenerateInputs,
    explicit_width: bool,
    explicit_height: bool,
    explicit_duration: bool,
) -> Result<NormalizedHyNomasRequest> {
    let HyNomasGenerateInputsFields {
        catalog,
        num_frames: num_frames_opt,
        fps: fps_opt,
        aspect_ratio,
        flow_shift: flow_shift_opt,
    } = inputs.into_fields();
    let GenerateInputFields {
        prompt,
        first_frame,
        session_id,
        reset_session,
        rollback_turn,
        camera_preset,
        decoder: decoder_str,
        kv_precision,
        duration_s,
        width: raw_width,
        height: raw_height,
        steps: raw_steps,
        seed: seed_opt,
        camera_extrinsics,
        camera_wasd,
    } = catalog.into_fields();

    let aspect_pair = aspect_ratio
        .as_ref()
        .map(|ar| (ar.width_part(), ar.height_part()));
    let (default_w, default_h) = resolve_hy_nomas_canvas(aspect_pair, None);

    if explicit_width && raw_width <= 0 {
        return Err(ModelError::InvalidInput(
            "`width` must be a positive integer".into(),
        ));
    }
    if explicit_height && raw_height <= 0 {
        return Err(ModelError::InvalidInput(
            "`height` must be a positive integer".into(),
        ));
    }

    let explicit_dimensions = explicit_width || explicit_height || aspect_ratio.is_some();
    let mut warnings = Vec::new();
    let mut adjustments = Vec::new();
    let (width, height) = if explicit_width || explicit_height {
        let req_w = if explicit_width {
            raw_width as u64
        } else {
            u64::from(default_w)
        };
        let req_h = if explicit_height {
            raw_height as u64
        } else {
            u64::from(default_h)
        };
        // Safe u64 clamp + snap via shared SizeRule (no `u64 as u32` truncation, cr-366).
        let rule = strassen_media::fit::SizeRule::new(
            HY_NOMAS_SPATIAL_COMPRESSION,
            64,
            HY_NOMAS_MAX_SIDE,
        );
        let (w, h, warn) = rule.snap_explicit_size(req_w, req_h);
        if let Some(msg) = warn {
            adjustments.push(json!({
                "field": "size",
                "kind": "adjusted",
                "requested": format!("{req_w}x{req_h}"),
                "applied": format!("{w}x{h}"),
                "reason": msg,
                "source": "handler",
            }));
            warnings.push(msg);
        }
        (w, h)
    } else {
        (default_w, default_h)
    };

    let fps = match fps_opt {
        Some(v) if v.is_finite() && v > 0.0 => v,
        Some(_) => {
            return Err(ModelError::InvalidInput(
                "`fps` must be finite and positive".into(),
            ));
        }
        None => HY_NOMAS_FPS,
    };

    let num_frames_raw = match num_frames_opt {
        Some(raw) => {
            if raw == 0 {
                return Err(ModelError::InvalidInput(
                    "`num_frames` must be a positive integer".into(),
                ));
            }
            let nf = u32::try_from(raw).map_err(|_| {
                ModelError::InvalidInput(format!(
                    "`num_frames` ({raw}) exceeds maximum supported frame count ({HY_NOMAS_MAX_FRAMES})"
                ))
            })?;
            if nf > HY_NOMAS_MAX_FRAMES {
                return Err(ModelError::InvalidInput(format!(
                    "`num_frames` ({nf}) exceeds maximum supported frame count ({HY_NOMAS_MAX_FRAMES})"
                )));
            }
            nf
        }
        None => {
            if explicit_duration || (duration_s - 5.0).abs() > 1e-9 {
                let dur_clamped = if duration_s.is_finite() {
                    duration_s.clamp(0.5, 20.0)
                } else {
                    5.0
                };
                (dur_clamped * fps).round().clamp(
                    f64::from(HY_NOMAS_TEMPORAL_COMPRESSION),
                    f64::from(HY_NOMAS_MAX_FRAMES),
                ) as u32
            } else {
                HY_NOMAS_DEFAULT_FRAMES
            }
        }
    };
    let num_frames = snap_multiple(
        num_frames_raw.clamp(HY_NOMAS_TEMPORAL_COMPRESSION, HY_NOMAS_MAX_FRAMES),
        HY_NOMAS_TEMPORAL_COMPRESSION,
    )
    .min(HY_NOMAS_MAX_FRAMES);

    let steps = (raw_steps as usize).clamp(1, 50);
    let flow_shift = match flow_shift_opt {
        Some(v) if v.is_finite() && v > 0.0 => v,
        Some(_) => {
            return Err(ModelError::InvalidInput(
                "`flow_shift` must be finite and positive".into(),
            ));
        }
        None => HY_NOMAS_FLOW_SHIFT,
    };

    let seed = seed_opt.unwrap_or(42);
    let session_id = {
        let trimmed = session_id.trim();
        if trimmed.is_empty() {
            "default".to_owned()
        } else {
            trimmed.to_owned()
        }
    };

    let decoder = DecoderKind::parse_str(&decoder_str).map_err(ModelError::Strassen)?;
    let kv_storage = match kv_precision.trim().to_ascii_lowercase().as_str() {
        "" | "float" | "bf16" | "fp16" => KvStorageDtype::Float,
        "int8" => KvStorageDtype::Int8,
        other => {
            return Err(ModelError::InvalidInput(format!(
                "unsupported Hy-Nomas `kv_precision` {other:?} (expected `float` or `int8`)"
            )));
        }
    };

    let camera = parse_camera_trajectory(&camera_preset, camera_extrinsics, camera_wasd)?;

    Ok(NormalizedHyNomasRequest {
        prompt,
        width,
        height,
        num_frames,
        fps,
        steps,
        flow_shift,
        seed,
        session_id,
        reset_session,
        rollback_turn,
        camera,
        decoder,
        kv_storage,
        first_frame,
        explicit_dimensions,
        warnings,
        adjustments,
    })
}

fn build_prepared_invocation(
    req: NormalizedHyNomasRequest,
    meta: &PrepareMeta,
) -> PreparedInvocation {
    let mut features = BTreeMap::new();
    features.insert("width".into(), Value::from(req.width));
    features.insert("height".into(), Value::from(req.height));
    features.insert("num_frames".into(), Value::from(req.num_frames));
    features.insert("fps".into(), Value::from(req.fps));
    features.insert("steps".into(), Value::from(req.steps));
    features.insert("session_id".into(), Value::from(req.session_id.clone()));
    features.insert("decoder".into(), Value::from(req.decoder.as_str()));
    features.insert(
        "decoder_commercial_clean".into(),
        Value::from(req.decoder.is_commercial_clean()),
    );
    features.insert(
        "kv_precision".into(),
        Value::from(match req.kv_storage {
            KvStorageDtype::Float => "float",
            KvStorageDtype::Int8 => "int8",
        }),
    );
    features.insert("i2v".into(), Value::from(req.first_frame.is_some()));
    features.insert("has_camera".into(), Value::from(req.camera.is_active()));
    features.insert("block_count".into(), Value::from(meta.block_count));
    if let Some(ref mode) = meta.residency_mode {
        features.insert("residency_mode".into(), mode.clone());
    }
    if !req.warnings.is_empty() {
        features.insert("warnings".into(), json!(req.warnings));
    }

    let geometry = DenoiseGeometry::video(req.width, req.height, req.num_frames)
        .with_reference_tokens(u32::from(req.first_frame.is_some()));

    let adjustments = req.adjustments.clone();
    PreparedInvocation {
        entrypoint: "generate".to_owned(),
        request: Box::new(req),
        features,
        geometry: Some(geometry),
        adjustments,
        text_pre_encode: None,
        turbo: false,
        variant_override: None,
        lora_activations: BTreeMap::new(),
        session_key_tags: BTreeMap::new(),
    }
}

/// Build the structural [`GraphKey`] (`cr-416`) identifying a Hy-Nomas step geometry
/// (latent `[T, H, W]`, text length, history KV length, camera active flag, LoRA epoch, and
/// attention policy).
#[allow(clippy::too_many_arguments)]
pub fn build_hy_nomas_graph_key(
    instance_id: u64,
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
    txt_tokens: usize,
    kv_history_tokens: usize,
    has_camera: bool,
    kv_storage: KvStorageDtype,
    lora_epoch: u64,
    attn_policy_hash: u64,
) -> GraphKey {
    let tag = match (has_camera, kv_storage) {
        (true, KvStorageDtype::Int8) => "cam_kv_int8",
        (true, KvStorageDtype::Float) => "cam_kv_float",
        (false, KvStorageDtype::Int8) => "nocam_kv_int8",
        (false, KvStorageDtype::Float) => "nocam_kv_float",
    };
    let img_tokens = t_lat.saturating_mul(h_lat).saturating_mul(w_lat);
    let segs = vec![
        RefSegmentMeta {
            role_tag: 1,
            token_len: img_tokens,
            start_offset: 0,
        },
        RefSegmentMeta {
            role_tag: 2,
            token_len: txt_tokens,
            start_offset: img_tokens,
        },
        RefSegmentMeta {
            role_tag: 3,
            token_len: kv_history_tokens,
            start_offset: img_tokens + txt_tokens,
        },
        RefSegmentMeta {
            role_tag: 0x484E_0000 | (((t_lat as u32) & 0xff) << 8) | ((h_lat as u32) & 0xff),
            token_len: w_lat,
            start_offset: 0,
        },
    ];
    let regime = ExecutionRegime::new(tag).with_segments(segs);
    GraphKey::builder(0, 0)
        .model_instance_id(instance_id)
        .regime(&regime)
        .lora_epoch(lora_epoch)
        .attention_policy_hash(attn_policy_hash)
        .build()
}

// ============================================================================
// Bounded LRU Multi-Turn Session Pool & Warm ModelSession
// ============================================================================

/// Bounded LRU map used by [`HyNomasPluginSession`] to cap concurrent interactive KV sessions.
pub struct BoundedSessionPool<V> {
    cap: usize,
    entries: HashMap<String, V>,
    lru: VecDeque<String>,
}

impl<V> BoundedSessionPool<V> {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            entries: HashMap::new(),
            lru: VecDeque::new(),
        }
    }

    pub fn take(&mut self, key: &str) -> Option<V> {
        let val = self.entries.remove(key)?;
        if let Some(pos) = self.lru.iter().position(|k| k == key) {
            self.lru.remove(pos);
        }
        Some(val)
    }

    pub fn remove(&mut self, key: &str) -> Option<V> {
        self.take(key)
    }

    /// Insert `key -> value`, evicting the least-recently-used entry if at capacity.
    pub fn insert(&mut self, key: String, value: V) -> Option<(String, V)> {
        let _ = self.take(&key);
        let mut evicted = None;
        while self.entries.len() >= self.cap {
            if let Some(oldest) = self.lru.pop_front()
                && let Some(old_val) = self.entries.remove(&oldest)
            {
                evicted = Some((oldest, old_val));
                break;
            }
        }
        self.lru.push_back(key.clone());
        self.entries.insert(key, value);
        evicted
    }

    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut V> {
        self.entries.values_mut()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }
}

/// Resident warm GPU/CPU session for `Hy-Nomas`, preserving a bounded LRU pool of per-`session_id`
/// multi-turn persistent KV caches.
///
/// Field declaration order is safety-critical: `sessions` and `pipeline` drop BEFORE `engine`.
pub struct HyNomasPluginSession {
    pub sessions: BoundedSessionPool<HyNomasSession>,
    pub pipeline: HyNomasPipeline,
    pub dit_lane: strassen::QuantLane,
    pub graph_cache: GraphCache<()>,
    pub lora_epoch: u64,
    pub instance_id: u64,
    pub engine: Arc<Engine>,
}

impl HyNomasPluginSession {
    pub fn new(
        engine: Arc<Engine>,
        pipeline: HyNomasPipeline,
        dit_lane: strassen::QuantLane,
    ) -> Self {
        Self {
            sessions: BoundedSessionPool::new(HY_NOMAS_MAX_WARM_SESSIONS),
            pipeline,
            dit_lane,
            graph_cache: GraphCache::new(16),
            lora_epoch: 0,
            instance_id: NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            engine,
        }
    }

    /// Lazily switch the active video decoder (`PixelUmm` <-> `DcAeV`) on a warm session without
    /// reloading the 8.5B DiT.
    #[cfg(feature = "cuda")]
    fn ensure_decoder(&mut self, requested: DecoderKind, weights: &WeightSlots) -> Result<()> {
        if self.pipeline.decoder.kind() == requested {
            return Ok(());
        }
        let quant_policy = weights
            .resource::<QuantPolicy>("quant_policy")
            .map(|q| (*q).clone())
            .unwrap_or_else(QuantPolicy::auto);
        let (video_decoder, dcae_encoder) = load_cuda_codec(
            Arc::clone(&self.engine),
            requested,
            weights,
            &quant_policy,
        )?;
        self.pipeline.set_decoder(video_decoder);
        if dcae_encoder.is_some() {
            self.pipeline.set_dcae_encoder(dcae_encoder);
        }
        Ok(())
    }

    #[cfg(not(feature = "cuda"))]
    fn ensure_decoder(&mut self, requested: DecoderKind, _weights: &WeightSlots) -> Result<()> {
        if self.pipeline.decoder.kind() != requested {
            return Err(ModelError::Execution(format!(
                "Hy-Nomas switching to decoder `{}` requires CUDA checkpoint loading",
                requested.as_str()
            )));
        }
        Ok(())
    }
}

impl ModelSession for HyNomasPluginSession {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> Result<()> {
        let opt = (!loras.is_empty()).then_some(loras);
        self.pipeline.set_loras(opt);
        self.lora_epoch = self.lora_epoch.wrapping_add(1);
        Ok(())
    }

    fn release_scratch(&mut self) {
        for session in self.sessions.values_mut() {
            session.kv_cache.release_gpu_active();
        }
        self.pipeline.release_gpu_ephemera();
        self.engine.release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// HyNomasPlugin (`ModelPlugin` on Strassen v1)
// ============================================================================

struct PluginCallback<'a> {
    cancel_flag: Arc<AtomicBool>,
    yield_gate: Option<Arc<StepYieldGate>>,
    sink: &'a mut dyn RunProgressSink,
}

impl HyNomasCallback for PluginCallback<'_> {
    fn on_step(&mut self, step: usize, total_steps: usize) {
        self.sink
            .on_progress(step.max(1), total_steps.max(step.max(1)), None);
    }

    fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::Acquire)
    }

    fn cancel_token(&self) -> Option<Arc<AtomicBool>> {
        Some(Arc::clone(&self.cancel_flag))
    }

    fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
        self.yield_gate.clone()
    }
}

/// Strassen v1 [`ModelPlugin`] implementation for `_/hy-nomas`.
#[derive(Debug, Clone)]
pub struct HyNomasPlugin {
    noise_source: HyNomasNoiseSource,
}

impl Default for HyNomasPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl HyNomasPlugin {
    pub fn new() -> Self {
        Self {
            noise_source: HyNomasNoiseSource::SplitMix64Legacy,
        }
    }

    /// Select initial latent noise PRNG (`SplitMix64Legacy` default vs `TorchCpu` parity).
    pub fn with_noise_source(mut self, source: HyNomasNoiseSource) -> Self {
        self.noise_source = source;
        self
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedHyNomasRequest,
    ) -> Result<ModelOutput> {
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
        if ctx.session_mut().is_none() {
            let loaded = self.load_session(Arc::clone(ctx.engine()), ctx.weights())?;
            ctx.set_local_session(loaded);
        }

        // Resolve decoder, LoRAs, attention policy, and session state.
        let weights = ctx.weights().clone();
        let engine = Arc::clone(ctx.engine());
        let quant_policy = ctx.quant_policy().clone();
        let profile = ctx.profile();
        let attn_backend = ctx.attention_backend();
        let ctx_loras = Arc::clone(ctx.loras());
        let noise_source = self.noise_source;

        let (text_embed_dim, mut session, lora_epoch, instance_id, attn_policy_hash) = {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<HyNomasPluginSession>())
                .ok_or_else(|| {
                    ModelError::Execution("RunCtx session is not a HyNomasPluginSession".into())
                })?;
            sess.ensure_decoder(req.decoder, &weights)?;
            sess.pipeline.kv_storage = req.kv_storage;
            sess.pipeline.set_noise_source(noise_source);

            let resolved_lane = quant_policy.resolve_lane("", sess.dit_lane, engine.arch());
            let mut attn_policy = AttentionPolicy::from_table_for_lane(
                ModelWorkload::ImageDit,
                profile,
                engine.arch(),
                resolved_lane,
            );
            if let Some(backend) = attn_backend {
                attn_policy = attn_policy.with_validated_backend(backend, engine.arch())?;
            }
            let attn_hash = hash_attention_policy(&attn_policy);
            sess.pipeline.set_attention_policy(attn_policy);

            if !ctx_loras.is_empty() {
                sess.pipeline.set_loras(Some(ctx_loras));
            }

            if req.reset_session {
                sess.sessions.remove(&req.session_id);
            }
            let mut session = match sess.sessions.take(&req.session_id) {
                Some(s) => s,
                None => sess.pipeline.new_session()?,
            };
            if req.rollback_turn {
                let _ = sess.pipeline.rollback_last_turn(&mut session)?;
            }
            (
                sess.pipeline.dit.config.text_embed_dim,
                session,
                sess.lora_epoch,
                sess.instance_id,
                attn_hash,
            )
        };

        let turn_idx = session.committed_turns();
        let kv_hist_tokens = session.kv_cache.global_frame_counter();

        // 1. Extract real `Qwen2.5-VL-7B` hidden states via `ctx.text_encoder()`.
        let text_out = ctx
            .text_encoder()
            .encode(&hy_nomas_text_encode_request(
                &req.prompt,
                turn_idx,
                Some(text_embed_dim),
            ))?;
        if text_out.shape.len() != 2 || text_out.shape[0] == 0 || text_out.shape[1] != text_embed_dim
        {
            return Err(ModelError::TextEncoder(format!(
                "Hy-Nomas Qwen2.5-VL hidden states shape {:?} != expected [S>0, {text_embed_dim}]",
                text_out.shape
            )));
        }
        let seq_len = text_out.shape[0];
        let hs_f32 = text_out.to_f32_vec();
        if ctx.tap_enabled() {
            ctx.tap_f32("text.hidden", None, vec![seq_len, text_embed_dim], &hs_f32);
        }
        let cond = HyNomasConditioning::new(hs_f32, seq_len, text_embed_dim)?;

        let _step_graph_key = build_hy_nomas_graph_key(
            instance_id,
            (req.num_frames / HY_NOMAS_TEMPORAL_COMPRESSION).max(1) as usize,
            (req.width / HY_NOMAS_SPATIAL_COMPRESSION).max(1) as usize,
            (req.height / HY_NOMAS_SPATIAL_COMPRESSION).max(1) as usize,
            seq_len,
            kv_hist_tokens,
            req.camera.is_active(),
            req.kv_storage,
            lora_epoch,
            attn_policy_hash,
        );

        // 2. Optional Turn-0 I2V `first_frame` reference seeding via `DC-AE-V` encoder.
        let mut effective_w = req.width;
        let mut effective_h = req.height;
        if turn_idx == 0
            && let Some(ref ff) = req.first_frame
        {
            let (iw, ih, irgb) = decode_staged_image_rgb(ff)?;
            if !req.explicit_dimensions {
                let (w, h) = resolve_hy_nomas_canvas(None, Some((iw, ih)));
                effective_w = w;
                effective_h = h;
            }
            let resized = strassen_media::fit::cover(&irgb, iw, ih, effective_w, effective_h)
                .map_err(|e| {
                    ModelError::Execution(format!("Hy-Nomas first_frame cover-crop failed: {e}"))
                })?;
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<HyNomasPluginSession>())
                .ok_or_else(|| {
                    ModelError::Execution("RunCtx session is not a HyNomasPluginSession".into())
                })?;
            let _ = sess.pipeline.seed_reference_image(
                &mut session,
                &resized,
                effective_w,
                effective_h,
                req.num_frames,
                &cond,
                req.seed,
            )?;
        }

        // 3. Denoise & decode segment turn with `StepYieldGate` + `TapRecorder`.
        let turn_params = HyNomasTurnParams {
            width: effective_w,
            height: effective_h,
            num_frames: req.num_frames,
            fps: req.fps,
            steps: req.steps,
            flow_shift: req.flow_shift,
            seed: req.seed,
            camera: req.camera.clone(),
            update_kv_cache: true,
        };

        let tap_enabled = ctx.tap_enabled();
        let mut parity_taps = tap_enabled.then(HyNomasParityTaps::default);
        let cancel_flag = Arc::clone(ctx.cancellation());
        let yield_gate = ctx.yield_gate().cloned();

        ctx.set_stage("denoising");
        let turn_res = {
            let (_step_ctx, sess_opt, sink) = ctx.run_parts_mut();
            let sess = sess_opt
                .and_then(|s| s.as_any_mut().downcast_mut::<HyNomasPluginSession>())
                .ok_or_else(|| {
                    ModelError::Execution("RunCtx session is not a HyNomasPluginSession".into())
                })?;
            let mut cb = PluginCallback {
                cancel_flag: Arc::clone(&cancel_flag),
                yield_gate,
                sink,
            };
            let res = sess.pipeline.generate_turn_with_taps(
                &mut session,
                &turn_params,
                &cond,
                Some(&mut cb),
                parity_taps.as_mut(),
            );
            // Always return interactive session to bounded LRU pool even on cancellation/error.
            sess.sessions.insert(req.session_id.clone(), session);
            res
        };

        let peak_vram_bytes = engine.mem_info().map_or(0, |(used, _)| used);
        let res = match turn_res {
            Ok(r) => r,
            Err(_) if cancel_flag.load(Ordering::Acquire) => return Err(ModelError::Cancelled),
            Err(err) => return Err(ModelError::Strassen(err)),
        };

        if let Some(taps) = parity_taps {
            if let Some((shape, vals)) = taps.v_step0 {
                ctx.tap_f32("v.step0", Some(0), shape, &vals);
            }
            if let Some((shape, vals)) = taps.latent_final {
                ctx.tap_f32("latent.final", None, shape, &vals);
            }
            let frame_bytes = (res.width as usize) * (res.height as usize) * 3;
            if res.rgb_frames.len() >= frame_bytes {
                ctx.tap_recorder_mut()
                    .set_decoded_rgb(res.rgb_frames[..frame_bytes].to_vec());
            }
        }

        // 4. Mux RGB8 frames to H.264 MP4 inside host scratch dir (or temp file with cleanup).
        let (mp4_path, cleanup_file) = if let Some(dir) = ctx.scratch_dir() {
            (dir.join("hy_nomas_out.mp4"), false)
        } else {
            let unique = NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
            (
                std::env::temp_dir().join(format!(
                    "hy_nomas_out_{}_{unique}.mp4",
                    std::process::id()
                )),
                true,
            )
        };
        encode_rgb_frames_to_mp4(
            &mp4_path,
            res.width,
            res.height,
            res.fps,
            res.num_frames,
            &res.rgb_frames,
        )?;
        let mp4_bytes = std::fs::read(&mp4_path).map_err(|e| {
            ModelError::Execution(format!("read muxed MP4 {}: {e}", mp4_path.display()))
        })?;
        if cleanup_file {
            let _ = std::fs::remove_file(&mp4_path);
        }

        let mut video_fields = BTreeMap::new();
        video_fields.insert("frame_count".into(), json!(res.num_frames));
        video_fields.insert("fps".into(), json!(res.fps));
        video_fields.insert("seed".into(), json!(req.seed));

        let mut extra_doc_fields = BTreeMap::new();
        extra_doc_fields.insert("width".into(), json!(res.width));
        extra_doc_fields.insert("height".into(), json!(res.height));
        extra_doc_fields.insert("fps".into(), json!(res.fps));
        extra_doc_fields.insert("frame_count".into(), json!(res.num_frames));
        extra_doc_fields.insert("seed".into(), json!(req.seed));
        extra_doc_fields.insert("prompt".into(), json!(req.prompt));
        extra_doc_fields.insert("session_id".into(), json!(req.session_id));
        extra_doc_fields.insert("turn_index".into(), json!(res.turn_index));
        extra_doc_fields.insert("global_frame_start".into(), json!(res.global_frame_start));
        extra_doc_fields.insert("global_frame_end".into(), json!(res.global_frame_end));
        extra_doc_fields.insert("decoder".into(), json!(res.decoder_kind.as_str()));

        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = req.prompt.clone();
        meta_mut.width = res.width;
        meta_mut.height = res.height;
        meta_mut.steps = req.steps;
        meta_mut.seed = req.seed;
        meta_mut.peak_vram_bytes = peak_vram_bytes;
        meta_mut.adjustments = req.adjustments;
        meta_mut.video_fields = video_fields;
        meta_mut.extra_doc_fields = extra_doc_fields;

        let artifact = ctx.emit_video(
            mp4_bytes,
            "video/mp4",
            res.width,
            res.height,
            res.fps,
            res.num_frames,
            false,
            Some(req.seed),
            Some(req.prompt),
        )?;
        Ok(ModelOutput::Video(artifact))
    }
}

impl ModelPlugin for HyNomasPlugin {
    type Inputs = HyNomasGenerateInputs;

    fn spec(&self) -> &'static ModelSpec {
        &HY_NOMAS_SPEC
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        if let Some(dit_ckpt) = weights
            .checkpoint("transformer")
            .or_else(|| weights.checkpoint("model"))
        {
            #[cfg(feature = "cuda")]
            {
                let quant_policy = weights
                    .resource::<QuantPolicy>("quant_policy")
                    .map(|q| (*q).clone())
                    .unwrap_or_else(QuantPolicy::auto);
                // Fail fast on missing required video codec BEFORE allocating 8.5B DiT GPU VRAM.
                let initial_decoder = if find_pixelumm_source(weights).is_some() {
                    DecoderKind::PixelUmm
                } else if find_dcae_v_source(weights).is_some() {
                    DecoderKind::DcAeV
                } else {
                    return Err(ModelError::Weights(
                        "Hy-Nomas requires a `decoder` (PixelUMM) or `vae` (DC-AE-V) component"
                            .into(),
                    ));
                };

                let dit_comp_name = if dit_ckpt.header().component("transformer").is_some() {
                    "transformer"
                } else {
                    "model"
                };
                let dit_comp = dit_ckpt
                    .component(dit_comp_name)
                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                let mut dit_cfg = HyNomasConfig::from_component(dit_comp)?;
                dit_cfg.decoder_kind = initial_decoder;

                let dit_loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(dit_ckpt),
                    dit_comp_name,
                    quant_policy.clone(),
                )?
                .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
                let dit = HyNomasDiT::load(&dit_cfg, &dit_loader)?;
                let dit_lane = dit_loader.dominant_lane();

                let (video_decoder, dcae_encoder) = load_cuda_codec(
                    Arc::clone(&engine),
                    initial_decoder,
                    weights,
                    &quant_policy,
                )?;
                let pipeline = HyNomasPipeline::new(
                    Arc::clone(&engine),
                    dit,
                    video_decoder,
                    dcae_encoder,
                )
                .with_quant_policy(quant_policy);
                return Ok(Box::new(HyNomasPluginSession::new(
                    engine, pipeline, dit_lane,
                )));
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = dit_ckpt;
                return Err(ModelError::Execution(
                    "Hy-Nomas live checkpoint loading requires a CUDA build (`--features cuda`)"
                        .into(),
                ));
            }
        }

        if let Some(dit_loader) = weights.loader("transformer") {
            let dit_cfg = weights
                .resource::<HyNomasConfig>("transformer_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(HyNomasConfig::tiny_test);
            let dit = HyNomasDiT::load(&dit_cfg, dit_loader)?;
            let dit_lane = dit_loader.dominant_lane();
            let (video_decoder, dcae_encoder) = if let Some(px_loader) = weights.loader("decoder") {
                let px_cfg = weights
                    .resource::<PixelUmmConfig>("decoder_config")
                    .map(|c| (*c).clone())
                    .unwrap_or_else(PixelUmmConfig::tiny_test);
                let px = PixelUmmDecoder::load(&px_cfg, px_loader)?;
                let enc = if let Some(vae_loader) = weights.loader("vae") {
                    let vae_cfg = weights
                        .resource::<DcaeVConfig>("vae_config")
                        .map(|c| (*c).clone())
                        .unwrap_or_else(DcaeVConfig::tiny_test);
                    DcaeV::load_encoder_only(&vae_cfg, vae_loader)?.encoder
                } else {
                    None
                };
                (HyNomasVideoDecoder::PixelUmm(px), enc)
            } else if let Some(vae_loader) = weights.loader("vae") {
                let vae_cfg = weights
                    .resource::<DcaeVConfig>("vae_config")
                    .map(|c| (*c).clone())
                    .unwrap_or_else(DcaeVConfig::tiny_test);
                let vae = DcaeV::load_full(&vae_cfg, vae_loader)?;
                (
                    HyNomasVideoDecoder::DcAeV(vae.decoder.ok_or_else(|| {
                        ModelError::Weights("DcaeV decoder missing".into())
                    })?),
                    vae.encoder,
                )
            } else {
                return Err(ModelError::Weights(
                    "Hy-Nomas requires a `decoder` (PixelUMM) or `vae` (DC-AE-V) loader slot"
                        .into(),
                ));
            };
            let pipeline =
                HyNomasPipeline::new(Arc::clone(&engine), dit, video_decoder, dcae_encoder);
            return Ok(Box::new(HyNomasPluginSession::new(
                engine, pipeline, dit_lane,
            )));
        }

        Err(ModelError::Weights(
            "Hy-Nomas requires `transformer` checkpoint or WeightLoader slot".into(),
        ))
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        if !entrypoint.is_empty() && entrypoint != "generate" {
            return Err(ModelError::InvalidInput(format!(
                "plugin `{}` does not support entrypoint `{entrypoint}` (supported: generate)",
                HY_NOMAS_SPEC.id
            )));
        }
        let mut normalized = if payload.is_null() {
            json!({})
        } else {
            payload
        };

        // Normalize Calcifer structured prompt objects (`{"text": "..."}`) to plain string
        // before strict typed `ModelInputs` deserialization.
        let (explicit_width, explicit_height, explicit_duration) =
            if let Some(obj) = normalized.as_object_mut() {
                for key in ["prompt", "instructions"] {
                    if let Some(Value::Object(map)) = obj.get(key) {
                        let text = match map.get("text") {
                            None | Some(Value::Null) => String::new(),
                            Some(Value::String(s)) => s.clone(),
                            Some(_) => {
                                return Err(ModelError::InvalidInput(format!(
                                    "`{key}.text` must be a string"
                                )));
                            }
                        };
                        obj.insert(key.to_owned(), Value::String(text));
                    }
                }
                (
                    obj.get("width").is_some_and(|v| !v.is_null()),
                    obj.get("height").is_some_and(|v| !v.is_null()),
                    obj.get("duration_s").is_some_and(|v| !v.is_null()),
                )
            } else {
                (false, false, false)
            };

        let parsed = HyNomasGenerateInputs::from_wire_value(normalized)?;
        let req = consume_generate_inputs(
            parsed,
            explicit_width,
            explicit_height,
            explicit_duration,
        )?;
        Ok(build_prepared_invocation(req, meta))
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared
            .request
            .downcast_mut::<NormalizedHyNomasRequest>()
            .ok_or_else(|| {
                ModelError::InvalidInput("Hy-Nomas received mismatched prepared request type".into())
            })?;

        if req.first_frame.is_none() {
            if staged.get("first_frame").is_some() {
                req.first_frame = Some(StagedMedia::from_wire_value(
                    "first_frame",
                    Value::String("first_frame".to_owned()),
                )?);
            } else if staged.get("image").is_some() {
                req.first_frame = Some(StagedMedia::from_wire_value(
                    "first_frame",
                    Value::String("image".to_owned()),
                )?);
            }
        }

        if let Some(ref mut ff) = req.first_frame {
            ff.resolve("first_frame", MediaKind::Image, staged)?;
            // cr-357: inherit portrait/landscape canvas aspect from `first_frame` when neither
            // `aspect_ratio` nor explicit `width`/`height` was provided.
            if !req.explicit_dimensions
                && let Some(path) = ff.resolved().and_then(|r| r.path())
                && let Some(hdr) = strassen_media::image::probe_file(path)
                && hdr.width > 0
                && hdr.height > 0
            {
                let (w, h) = resolve_hy_nomas_canvas(None, Some((hdr.width, hdr.height)));
                req.width = w;
                req.height = h;
                prepared.features.insert("width".into(), Value::from(w));
                prepared.features.insert("height".into(), Value::from(h));
                prepared.features.insert("i2v".into(), Value::from(true));
                prepared.geometry =
                    Some(DenoiseGeometry::video(w, h, req.num_frames).with_reference_tokens(1));
            }
        }
        Ok(())
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        let req = *prepared
            .request
            .downcast::<NormalizedHyNomasRequest>()
            .map_err(|_| {
                ModelError::InvalidInput("Hy-Nomas received mismatched prepared request type".into())
            })?;
        self.execute_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let mut req = consume_generate_inputs(inputs, false, false, false)?;
        if let Some(ref mut ff) = req.first_frame {
            ff.resolve("first_frame", MediaKind::Image, ctx.staged_inputs())?;
        }
        self.execute_normalized(ctx, req)
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

#[cfg(feature = "cuda")]
fn has_pixelumm_component(ck: &Checkpoint) -> bool {
    ck.header().component("decoder").is_some()
        || ck.header().components().iter().any(|c| {
            c.tensors
                .iter()
                .any(|t| t.key == "decoder.cond_proj.weight")
        })
}

#[cfg(feature = "cuda")]
fn has_dcae_v_component(ck: &Checkpoint) -> bool {
    ck.header().component("vae").is_some()
        || ck.header().components().iter().any(|c| {
            c.tensors
                .iter()
                .any(|t| t.key == "decoder.project_out.conv.conv.weight")
        })
}

#[cfg(feature = "cuda")]
fn resolve_comp_name(ck: &Checkpoint, preferred: &[&str]) -> Option<String> {
    preferred
        .iter()
        .find(|&&name| ck.header().component(name).is_some())
        .map(|&s| s.to_owned())
        .or_else(|| ck.header().components().first().map(|c| c.name.clone()))
}

#[cfg(feature = "cuda")]
fn find_pixelumm_source(weights: &WeightSlots) -> Option<(Arc<Checkpoint>, String)> {
    let ck = weights
        .checkpoint("decoder")
        .filter(|c| has_pixelumm_component(c))
        .or_else(|| {
            weights
                .checkpoints()
                .find(|(_, c)| has_pixelumm_component(c))
                .map(|(_, c)| c)
        })
        .or_else(|| {
            weights
                .checkpoint("vae")
                .filter(|c| has_pixelumm_component(c))
        })
        .or_else(|| {
            weights
                .checkpoint("transformer")
                .filter(|c| has_pixelumm_component(c))
        })?;
    let comp = resolve_comp_name(ck, &["decoder", "vae", "model"])?;
    Some((Arc::clone(ck), comp))
}

#[cfg(feature = "cuda")]
fn find_dcae_v_source(weights: &WeightSlots) -> Option<(Arc<Checkpoint>, String)> {
    let ck = weights
        .checkpoint("vae")
        .filter(|c| has_dcae_v_component(c))
        .or_else(|| {
            weights
                .checkpoint("transformer")
                .filter(|c| has_dcae_v_component(c))
        })
        .or_else(|| {
            weights
                .checkpoints()
                .find(|(_, c)| has_dcae_v_component(c))
                .map(|(_, c)| c)
        })?;
    let comp = resolve_comp_name(ck, &["vae", "model"])?;
    Some((Arc::clone(ck), comp))
}

#[cfg(feature = "cuda")]
fn load_cuda_codec(
    engine: Arc<Engine>,
    requested: DecoderKind,
    weights: &WeightSlots,
    quant_policy: &QuantPolicy,
) -> Result<(HyNomasVideoDecoder, Option<crate::dcae_v::DcaeVEncoder>)> {
    match requested {
        DecoderKind::DcAeV => {
            let (src, vae_comp) = find_dcae_v_source(weights).ok_or_else(|| {
                ModelError::Weights(
                    "Hy-Nomas `dcae_v` decoder requires a `vae` component".into(),
                )
            })?;
            let loader = WeightLoader::from_checkpoint_live(
                engine,
                src,
                &vae_comp,
                QuantPolicy::force_bf16(),
            )?;
            let vae = DcaeV::load_full(&DcaeVConfig::f32t4c32(), &loader)?;
            Ok((
                HyNomasVideoDecoder::DcAeV(vae.decoder.ok_or_else(|| {
                    ModelError::Weights("Hy-Nomas DC-AE-V checkpoint missing decoder".into())
                })?),
                vae.encoder,
            ))
        }
        DecoderKind::PixelUmm => {
            let (px_src, px_comp) = find_pixelumm_source(weights).ok_or_else(|| {
                ModelError::Weights(
                    "Hy-Nomas default PixelUMM decoder requires a `decoder` component (pass `decoder: \"dcae_v\"` to decode with DC-AE-V)"
                        .into(),
                )
            })?;
            let px_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                px_src,
                &px_comp,
                quant_policy.clone(),
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let px_dec = PixelUmmDecoder::load(&PixelUmmConfig::qwen3_8b(), &px_loader)?;
            let enc = if let Some((vae_src, _)) = find_dcae_v_source(weights)
                && vae_src.header().components().iter().any(|c| {
                    c.tensors
                        .iter()
                        .any(|t| t.key == "encoder.project_in.conv.conv.weight")
                })
            {
                let enc_comp = resolve_comp_name(&vae_src, &["vae", "model"])
                    .unwrap_or_else(|| "vae".to_owned());
                let enc_loader = WeightLoader::from_checkpoint_live(
                    engine,
                    vae_src,
                    &enc_comp,
                    QuantPolicy::force_bf16(),
                )?;
                DcaeV::load_encoder_only(&DcaeVConfig::f32t4c32(), &enc_loader)?.encoder
            } else {
                None
            };
            Ok((HyNomasVideoDecoder::PixelUmm(px_dec), enc))
        }
    }
}

fn decode_staged_image_rgb(media: &StagedMedia) -> Result<(u32, u32, Vec<u8>)> {
    let resolved = media.resolved().ok_or_else(|| {
        ModelError::InvalidInput(format!("staged image `{}` was not resolved", media.id()))
    })?;
    let path = resolved.path().ok_or_else(|| {
        ModelError::InvalidInput(format!(
            "staged image `{}` has no backing file path",
            media.id()
        ))
    })?;
    strassen_media::image::decode_image_file_rgb(path).map_err(|e| {
        ModelError::Execution(format!("decode staged image {}: {e}", path.display()))
    })
}

fn hash_attention_policy(policy: &AttentionPolicy) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let repr = format!("{policy:?}");
    let mut h = FNV_OFFSET;
    for &b in repr.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::build_hy_nomas_step_tape;
    use strassen::plan::{DevicePrepPlan, DynamicBound, OfflineUnknownResolver};
    use strassen_model::TapRecorder;

    #[test]
    fn model_spec_and_inputs_field_parity() {
        let plugin = HyNomasPlugin::new();
        let spec = plugin.spec();
        assert_eq!(spec.id, "_/hy-nomas");
        assert_eq!(spec.family, "hy-nomas");
        let ep = spec.entrypoint("generate").expect("generate entrypoint");
        for cat_field in ep.fields {
            assert!(
                HyNomasGenerateInputs::FIELDS
                    .iter()
                    .any(|f| f.name == cat_field.name),
                "HyNomasGenerateInputs missing catalog field {:?}",
                cat_field.name
            );
        }
    }

    #[test]
    fn prepare_defaults_camera_dcae_v_and_unknown_refusal() {
        let plugin = HyNomasPlugin::new();
        let meta = PrepareMeta::default();
        let prep = plugin
            .prepare(
                "generate",
                json!({
                    "prompt": "A neon-lit Tokyo alley at midnight",
                    "camera_preset": "dolly_in",
                    "kv_precision": "int8",
                    "session_id": "world-1",
                }),
                &meta,
            )
            .unwrap();
        let req = prep.request.downcast_ref::<NormalizedHyNomasRequest>().unwrap();
        assert_eq!(req.decoder, DecoderKind::PixelUmm);
        assert_eq!(req.kv_storage, KvStorageDtype::Int8);
        assert_eq!(req.session_id, "world-1");
        assert_eq!(req.width, 1280);
        assert_eq!(req.height, 704);
        assert_eq!(req.num_frames, 120);
        assert_eq!(req.steps, 8);
        assert_eq!(
            req.camera,
            CameraTrajectory::Preset {
                preset: CameraPreset::DollyIn
            }
        );

        let unknown = plugin
            .prepare("generate", json!({"prompt": "hi", "rogue_field": true}), &meta)
            .unwrap_err();
        assert!(matches!(
            unknown,
            ModelError::Schema(cozy_plugin_spec::SchemaError::UnknownField { .. })
        ));
    }

    #[test]
    fn cr357_portrait_first_frame_and_cr366_safe_u64_size_clamping() {
        let plugin = HyNomasPlugin::new();
        let meta = PrepareMeta::default();

        // cr-357: portrait first_frame inherits 9:16 canvas on resolve_staged_prepared.
        let dir = tempfile::tempdir().unwrap();
        let portrait_png = dir.path().join("portrait_1080x1920.png");
        let rgb = vec![200u8; 1080 * 1920 * 3];
        let png_bytes = strassen_media::image::encode_png_rgb(&rgb, 1080, 1920).unwrap();
        std::fs::write(&portrait_png, png_bytes).unwrap();
        let mut staged = StagedInputs::new();
        staged.insert(cozy_plugin_spec::ResolvedStagedMedia::from_path(
            "first_frame",
            MediaKind::Image,
            portrait_png,
        ));

        let mut prep = plugin
            .prepare(
                "generate",
                json!({"prompt": "a dancer spinning", "first_frame": "first_frame"}),
                &meta,
            )
            .unwrap();
        plugin.resolve_staged_prepared(&mut prep, &staged).unwrap();
        let req = prep.request.downcast_ref::<NormalizedHyNomasRequest>().unwrap();
        assert!(req.height > req.width, "got {}x{}", req.width, req.height);
        assert_eq!(req.width % HY_NOMAS_SPATIAL_COMPRESSION, 0);
        assert_eq!(req.height % HY_NOMAS_SPATIAL_COMPRESSION, 0);

        // cr-366: huge width clamps safely to 4096 without u32 wraparound.
        let huge = (1u64 << 32) + 128;
        let prep_huge = plugin
            .prepare(
                "generate",
                json!({"prompt": "wide shot", "width": huge, "height": 725}),
                &meta,
            )
            .unwrap();
        let clamped = prep_huge
            .request
            .downcast_ref::<NormalizedHyNomasRequest>()
            .unwrap();
        assert_eq!(clamped.width, 4096);
        assert_eq!(clamped.height, 736);
        assert!(!clamped.warnings.is_empty());
        assert!(!prep_huge.adjustments.is_empty());
    }

    #[test]
    fn qwen25_vl_text_encode_request_matches_canonical_contract() {
        let r0 = hy_nomas_text_encode_request("A mountain lake", 0, Some(3584));
        assert_eq!(r0.layer_indices, vec![25]);
        assert_eq!(r0.max_layer, Some(26));
        assert_eq!(r0.drop_idx, 108);
        assert_eq!(r0.max_tokens, 1280 + 108);
        assert!(!r0.include_final_norm);
        assert!(!r0.hf_hidden_state_index);
        assert!(!r0.concat_layers);
        assert_eq!(r0.expected_hidden_dim, Some(3584));
        assert!(r0.prompt.contains("visual_description_long"));

        let r1 = hy_nomas_text_encode_request("Camera pans left", 1, Some(3584));
        assert!(r1.prompt.contains("description_change"));
    }

    #[test]
    fn dry_run_tape_models_kv_growth_bound() {
        let cfg = HyNomasConfig::canonical();
        let tape = build_hy_nomas_step_tape(&cfg, 1, 120, 704, 1280, 256);
        let bound = tape
            .ops
            .iter()
            .find_map(|op| op.dynamic_bound.as_ref())
            .expect("Hy-Nomas DryRunTape must declare DynamicBound::KvGrowthBound");
        match bound {
            DynamicBound::KvGrowthBound {
                initial_tokens,
                max_tokens,
                bytes_per_token,
            } => {
                assert!(*max_tokens > *initial_tokens);
                assert!(*bytes_per_token > 0);
            }
            other => panic!("expected KvGrowthBound, got {other:?}"),
        }
        let plan = DevicePrepPlan::prepare(&tape, &OfflineUnknownResolver, 1);
        assert!(plan.dynamic_bound_peak_bytes > 0);
        assert!(plan.persistent_state_bytes > 0);
    }

    #[test]
    fn graph_key_and_tap_recorder_and_lru_pool() {
        let k0 = build_hy_nomas_graph_key(1, 30, 22, 40, 128, 0, false, KvStorageDtype::Float, 0, 1);
        let k_same =
            build_hy_nomas_graph_key(1, 30, 22, 40, 128, 0, false, KvStorageDtype::Float, 0, 1);
        let k_hist =
            build_hy_nomas_graph_key(1, 30, 22, 40, 128, 400, false, KvStorageDtype::Float, 0, 1);
        let k_cam =
            build_hy_nomas_graph_key(1, 30, 22, 40, 128, 0, true, KvStorageDtype::Float, 0, 1);
        let k_lora =
            build_hy_nomas_graph_key(1, 30, 22, 40, 128, 0, false, KvStorageDtype::Float, 1, 1);
        assert_eq!(k0, k_same);
        assert_ne!(k0, k_hist);
        assert_ne!(k0, k_cam);
        assert_ne!(k0, k_lora);

        let mut pool = BoundedSessionPool::new(2);
        assert!(pool.insert("s1".into(), 1u32).is_none());
        assert!(pool.insert("s2".into(), 2u32).is_none());
        assert_eq!(pool.take("s1"), Some(1));
        assert!(pool.insert("s1".into(), 10).is_none());
        assert_eq!(pool.insert("s3".into(), 3), Some(("s2".into(), 2)));

        let mut rec = TapRecorder::enabled();
        rec.record_f32("v.step0", Some(0), vec![1, 4, 2, 2, 2], &[0.25_f32; 32]);
        assert!(rec.samples().iter().any(|s| s.name == "v.step0"));
    }
}
