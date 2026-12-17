//! Real prompt-conditioned Hy-Nomas (`ModelFamily::HyNomas`) interactive world-model handler.
//!
//! Wires `cozy-runtime`'s `ModelFamily::HyNomas` execution (`generate` canvas tool) to:
//! - Live `cozy-llama` IPC `Qwen2.5-VL-7B` (`hidden_states[-3]` = `l_out-25`, 3584-dim, NO final
//!   norm, `PROMPT_TEMPLATE_ENCODE_VIDEO_JSON`) via [`crate::llm_client::resolve_hidden_states_cached`].
//! - [`hy_nomas::HyNomasPipeline`]: 8.553B 54-layer `MMDoubleStreamBlock` + 54 `ActionModule`
//!   DiT, 8-step distilled Euler (`shift = 5.0, CFG = 1.0`), post-segment noised KV write
//!   (`cache_noise_sigma = 0.206897, t = 206.897`), persistent per-`session_id` multi-turn
//!   [`hy_nomas::HyNomasSession`] KV cache (with INT8 option, `temporal_context(18, 2.0)` SWA
//!   eviction, and CPU archive rollback).
//! - **Default Apache/MIT-clean `DC-AE-V` (`DecoderKind::DcAeV`)** encoder (I2V 120× repeated
//!   reference seeding) and decoder; **explicit opt-in `PixelUMM` (`DecoderKind::PixelUmm`)**
//!   36-layer 1-step DMD2 decoder (clearly marked NVIDIA One-Way Noncommercial).
//! - 24 fps H.264 MP4 muxing via `hy_nomas::encode_rgb_frames_to_mp4` (`strassen-media`).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use executor_api::{Output, RESULT_DOCUMENT, ResultRef};
use hy_nomas::{
    CameraExtrinsics, CameraPreset, CameraTrajectory, DecoderKind, HY_NOMAS_DEFAULT_FRAMES,
    HY_NOMAS_DEFAULT_HEIGHT, HY_NOMAS_DEFAULT_STEPS, HY_NOMAS_DEFAULT_WIDTH, HY_NOMAS_FLOW_SHIFT,
    HY_NOMAS_FPS, HY_NOMAS_SPATIAL_COMPRESSION, HY_NOMAS_TEMPORAL_COMPRESSION,
    HY_NOMAS_TEXT_EMBED_DIM, KvStorageDtype, WasdCameraInput, encode_rgb_frames_to_mp4,
};
#[cfg(feature = "cuda")]
use hy_nomas::{
    DcaeV, DcaeVConfig, HyNomasCallback, HyNomasConditioning, HyNomasConfig, HyNomasDiT,
    HyNomasPipeline, HyNomasSession, HyNomasTurnParams, HyNomasVideoDecoder, PixelUmmConfig,
    PixelUmmDecoder,
};
use serde_json::{Value, json};
use strassen::adapter::QuantPolicy;
use crate::dispatch::ModelFamily;
#[cfg(feature = "cuda")]
use strassen::Error;
use strassen::Result;
use tensorfs::sha256::hex_digest;

use crate::llm_client::{
    LlmClientConfig, LlmHiddenStateQuery, SharedLlmClientCache, resolve_hidden_states_cached,
};
use crate::media_io::{ImageInputSource, StagedInputError, StagedInputs};
use crate::server::{
    send_progress_frame, validate_spool_dir_pub, write_spool_file_checked_pub,
};
use crate::warm_cache::WarmRunnerKey;
#[cfg(feature = "cuda")]
use crate::warm_cache::{ConstructionWarmCache, WarmAdapterKey, WarmRunner};

#[cfg(feature = "cuda")]
use strassen::engine::{Engine, EngineConfig};
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

/// Validated Hy-Nomas generation / continuation request parsed during `PrepareRequest` / `Invoke`.
#[derive(Debug, Clone)]
pub struct HyNomasRequest {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: f64,
    pub steps: usize,
    pub flow_shift: f64,
    pub seed: u64,
    pub session_id: String,
    pub reset_session: bool,
    pub rollback_turn: bool,
    pub camera: CameraTrajectory,
    /// Video decoder backend (`DcAeV` default Apache/MIT; `PixelUmm` explicit opt-in non-commercial).
    pub decoder: DecoderKind,
    pub kv_storage: KvStorageDtype,
    pub first_frame: Option<ImageInputSource>,
    pub explicit_dimensions: bool,
    pub warnings: Vec<String>,
}

/// Resolve Hy-Nomas canvas dimensions from an optional `aspect_ratio` or `first_frame` via
/// [`strassen_media::fit::video_canvas`] (`cr-357`).
pub fn resolve_hy_nomas_canvas(
    aspect: Option<(f64, f64)>,
    first_frame: Option<(u32, u32)>,
) -> (u32, u32) {
    let rule = strassen_media::fit::VideoCanvasRule::new(
        strassen_media::fit::SizeRule::new(HY_NOMAS_SPATIAL_COMPRESSION, 64, 4096),
        HY_NOMAS_DEFAULT_WIDTH,
        HY_NOMAS_DEFAULT_HEIGHT,
    );
    strassen_media::fit::video_canvas(rule, aspect, first_frame)
}

impl HyNomasRequest {
    /// Parse a Hy-Nomas request payload from `PrepareRequest` / `Invoke`.
    pub fn from_payload(
        payload: &Value,
        _entrypoint: &str,
        staged: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        let empty = serde_json::Map::new();
        let obj = match payload {
            Value::Object(m) => m,
            Value::Null => &empty,
            _ => return Err("Hy-Nomas request payload must be a JSON object".into()),
        };

        let extracted_prompt = crate::media_io::extract_prompt_and_references(obj, staged)?;
        let prompt = extracted_prompt.text;

        let first_frame = match obj
            .get("first_frame")
            .or_else(|| obj.get("image"))
            .filter(|v| !v.is_null())
        {
            Some(v) => Some(ImageInputSource::from_json(v, staged, "first_frame")?),
            None => staged
                .get("first_frame")
                .or_else(|| staged.get("image"))
                .map(|p| ImageInputSource::Staged(p.to_path_buf())),
        };
        let first_frame_wh = first_frame.as_ref().and_then(ImageInputSource::probe_dimensions);

        let aspect_ratio = match obj.get("aspect_ratio") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
            Some(Value::String(_)) => None,
            Some(_) => return Err("`aspect_ratio` must be a string like \"16:9\"".into()),
        };
        let aspect_pair = match aspect_ratio.as_deref() {
            Some(ar) => Some(
                strassen_media::aspect::parse_aspect_pair(ar).map_err(|e| e.to_string())?,
            ),
            None => None,
        };
        let (default_w, default_h) = resolve_hy_nomas_canvas(aspect_pair, first_frame_wh);

        let explicit_w = match obj.get("width").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let n = v
                    .as_u64()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "`width` must be a positive integer".to_owned())?;
                Some(n)
            }
        };
        let explicit_h = match obj.get("height").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let n = v
                    .as_u64()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "`height` must be a positive integer".to_owned())?;
                Some(n)
            }
        };
        let explicit_dimensions =
            explicit_w.is_some() || explicit_h.is_some() || aspect_ratio.is_some();
        let mut warnings = Vec::new();
        let (width, height) = if explicit_w.is_some() || explicit_h.is_some() {
            // Safe u64 clamp + snap via shared SizeRule (fixes unbounded `u64 as u32` truncation, cr-366).
            let rule = strassen_media::fit::SizeRule::new(HY_NOMAS_SPATIAL_COMPRESSION, 64, 4096);
            let (w, h, warn) = rule.snap_explicit_size(
                explicit_w.unwrap_or(u64::from(default_w)),
                explicit_h.unwrap_or(u64::from(default_h)),
            );
            if let Some(msg) = warn {
                tracing::warn!(model = "hy-nomas", "{msg}");
                warnings.push(msg);
            }
            (w, h)
        } else {
            (default_w, default_h)
        };

        let fps = obj
            .get("fps")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(HY_NOMAS_FPS);

        let num_frames_raw = if let Some(nf) = obj.get("num_frames").and_then(Value::as_u64) {
            nf as u32
        } else if let Some(dur) = obj.get("duration_s").and_then(Value::as_f64) {
            ((dur.clamp(0.5, 20.0)) * fps).round() as u32
        } else {
            HY_NOMAS_DEFAULT_FRAMES
        };
        let num_frames = snap_multiple(num_frames_raw.max(4), HY_NOMAS_TEMPORAL_COMPRESSION);

        let steps = obj
            .get("steps")
            .and_then(Value::as_u64)
            .map(|v| (v as usize).clamp(1, 50))
            .unwrap_or(HY_NOMAS_DEFAULT_STEPS);
        let flow_shift = obj
            .get("flow_shift")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(HY_NOMAS_FLOW_SHIFT);

        let seed = obj
            .get("seed")
            .and_then(Value::as_u64)
            .unwrap_or(42);

        let session_id = obj
            .get("session_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default")
            .to_owned();
        let reset_session = obj
            .get("reset_session")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let rollback_turn = obj
            .get("rollback_turn")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let decoder = match obj.get("decoder").and_then(Value::as_str) {
            None => DecoderKind::DcAeV,
            Some(raw) => DecoderKind::parse_str(raw).map_err(|e| e.to_string())?,
        };

        let kv_storage = match obj.get("kv_precision").and_then(Value::as_str) {
            None | Some("") | Some("float") | Some("bf16") | Some("fp16") => KvStorageDtype::Float,
            Some("int8") => KvStorageDtype::Int8,
            Some(other) => {
                return Err(format!(
                    "unsupported Hy-Nomas `kv_precision` {other:?} (expected `float` or `int8`)"
                ));
            }
        };

        let camera = parse_camera_trajectory(obj)?;

        Ok(Self {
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
        })
    }

    pub fn resolve_inputs(
        &mut self,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        if let Some(ref mut ff) = self.first_frame {
            ff.resolve_inputs(staged)?;
            if !self.explicit_dimensions
                && let Some(wh) = ff.probe_dimensions()
            {
                let (w, h) = resolve_hy_nomas_canvas(None, Some(wh));
                self.width = w;
                self.height = h;
            }
        }
        Ok(())
    }

    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut m = BTreeMap::new();
        m.insert("width".into(), Value::from(self.width));
        m.insert("height".into(), Value::from(self.height));
        m.insert("num_frames".into(), Value::from(self.num_frames));
        m.insert("fps".into(), Value::from(self.fps));
        m.insert("steps".into(), Value::from(self.steps));
        m.insert("session_id".into(), Value::from(self.session_id.clone()));
        m.insert("decoder".into(), Value::from(self.decoder.as_str()));
        m.insert(
            "decoder_commercial_clean".into(),
            Value::from(self.decoder.is_commercial_clean()),
        );
        m.insert(
            "kv_precision".into(),
            Value::from(match self.kv_storage {
                KvStorageDtype::Float => "float",
                KvStorageDtype::Int8 => "int8",
            }),
        );
        m.insert("i2v".into(), Value::from(self.first_frame.is_some()));
        m.insert("has_camera".into(), Value::from(self.camera.is_active()));
        m
    }
}

fn snap_multiple(val: u32, mult: u32) -> u32 {
    if mult <= 1 {
        return val;
    }
    val.div_ceil(mult) * mult
}

fn parse_camera_trajectory(
    obj: &serde_json::Map<String, Value>,
) -> std::result::Result<CameraTrajectory, String> {
    if let Some(ext_val) = obj.get("camera_extrinsics").filter(|v| !v.is_null()) {
        let poses: Vec<CameraExtrinsics> = serde_json::from_value(ext_val.clone())
            .map_err(|e| format!("invalid `camera_extrinsics`: {e}"))?;
        return Ok(CameraTrajectory::Extrinsics { poses });
    }
    if let Some(wasd_val) = obj.get("camera_wasd").filter(|v| !v.is_null()) {
        let input: WasdCameraInput = serde_json::from_value(wasd_val.clone())
            .map_err(|e| format!("invalid `camera_wasd`: {e}"))?;
        return Ok(CameraTrajectory::Wasd { input });
    }
    if let Some(preset_raw) = obj.get("camera_preset").and_then(Value::as_str) {
        let trimmed = preset_raw.trim().to_ascii_lowercase();
        if trimmed.is_empty() || trimmed == "none" {
            return Ok(CameraTrajectory::None);
        }
        let preset = CameraPreset::parse_str(&trimmed).map_err(|e| e.to_string())?;
        return Ok(CameraTrajectory::Preset { preset });
    }
    Ok(CameraTrajectory::None)
}

/// Completed Hy-Nomas generation output ready for spooling.
#[derive(Debug, Clone)]
pub struct HyNomasOutput {
    pub mp4_bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: f64,
    pub seed: u64,
    pub prompt: String,
    pub session_id: String,
    pub turn_index: usize,
    pub global_frame_start: usize,
    pub global_frame_end: usize,
    pub decoder: DecoderKind,
    pub cancelled: bool,
    pub peak_vram_bytes: u64,
}

/// Build the [`WarmRunnerKey`] for Hy-Nomas (keyed on DiT SHA, codec SHA, decoder kind, KV precision, QuantPolicy).
pub fn build_hy_nomas_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    dit_sha256: &str,
    codec_tag: &str,
    decoder: DecoderKind,
    kv_storage: KvStorageDtype,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    let kv_tag = match kv_storage {
        KvStorageDtype::Float => "kv_float",
        KvStorageDtype::Int8 => "kv_int8",
    };
    let variant_tag = format!("{}:{}:{kv_tag}", decoder.as_str(), codec_tag);
    WarmRunnerKey::new(
        ModelFamily::HyNomas,
        device,
        vram_budget_bytes,
        dit_sha256,
        variant_tag,
        quant_policy,
    )
}

/// Maximum number of concurrent warm Hy-Nomas interactive sessions retained per runner
/// (LRU eviction prevents unbounded VRAM growth across distinct `session_id`s).
pub const HY_NOMAS_MAX_WARM_SESSIONS: usize = 4;

/// Bounded LRU map used by [`WarmHyNomasRunner`] to cap concurrent interactive KV sessions.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct BoundedSessionPool<V> {
    cap: usize,
    entries: HashMap<String, V>,
    lru: VecDeque<String>,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl<V> BoundedSessionPool<V> {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            entries: HashMap::new(),
            lru: VecDeque::new(),
        }
    }

    pub(crate) fn take(&mut self, key: &str) -> Option<V> {
        let val = self.entries.remove(key)?;
        if let Some(pos) = self.lru.iter().position(|k| k == key) {
            self.lru.remove(pos);
        }
        Some(val)
    }

    pub(crate) fn remove(&mut self, key: &str) -> Option<V> {
        self.take(key)
    }

    /// Insert `key -> value`, evicting the least-recently-used entry if at capacity.
    pub(crate) fn insert(&mut self, key: String, value: V) -> Option<(String, V)> {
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

    #[cfg(feature = "cuda")]
    pub(crate) fn values_mut(&mut self) -> impl Iterator<Item = &mut V> {
        self.entries.values_mut()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(crate) fn contains_key(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }
}

/// Resident GPU runner for `ModelFamily::HyNomas` cached across warm invokes on
/// `LoadedConstruction`, preserving a bounded LRU pool of per-`session_id` multi-turn KV caches!
///
/// Field declaration order is safety-critical: `sessions` and `pipeline` drop BEFORE `engine`.
#[cfg(feature = "cuda")]
pub(crate) struct WarmHyNomasRunner {
    sessions: BoundedSessionPool<HyNomasSession>,
    pipeline: HyNomasPipeline,
    active_adapters: Vec<WarmAdapterKey>,
    engine: Arc<Engine>,
}

#[cfg(feature = "cuda")]
impl WarmHyNomasRunner {
    pub(crate) fn release_gpu_ephemera(&mut self) {
        // Release active GPU KV buffers on every cached session while preserving CPU archives so
        // the next turn lazily rebuilds GPU buffers transparently on resume.
        for session in self.sessions.values_mut() {
            session.kv_cache.release_gpu_active();
        }
        self.pipeline.release_gpu_ephemera();
        self.engine.release_ephemeral_buffers();
        self.engine.reclaim_own_vmm_weights();
    }

    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }
}

#[cfg(feature = "cuda")]
struct RuntimeProgressCb<'a, W: Write + Send> {
    request_id: &'a str,
    cancel_flag: Arc<AtomicBool>,
    writer: &'a mut W,
    started: Instant,
}

#[cfg(feature = "cuda")]
impl<W: Write + Send> HyNomasCallback for RuntimeProgressCb<'_, W> {
    fn on_step(&mut self, step: usize, total_steps: usize) {
        let _ = send_progress_frame(
            self.writer,
            self.request_id,
            "denoising",
            step as u64,
            total_steps as u64,
            self.started.elapsed().as_secs_f64() * 1000.0,
            1,
        );
    }

    fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::Acquire)
    }
}

/// CPU smoke / synthetic pipeline for `--smoke` and offline integration tests.
pub fn run_hy_nomas_synthetic_pipeline<W: Write + Send>(
    request_id: &str,
    req: &HyNomasRequest,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<HyNomasOutput> {
    let started = Instant::now();
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(HyNomasOutput {
            mp4_bytes: Vec::new(),
            width: req.width,
            height: req.height,
            num_frames: req.num_frames,
            fps: req.fps,
            seed: req.seed,
            prompt: req.prompt.clone(),
            session_id: req.session_id.clone(),
            turn_index: 0,
            global_frame_start: 0,
            global_frame_end: 0,
            decoder: req.decoder,
            cancelled: true,
            peak_vram_bytes: 0,
        });
    }

    // Exercise the Qwen2.5-VL-7B hidden-state resolution path (or synthetic fallback when allowed).
    let _hs = resolve_hidden_states_cached(
        llm_cfg,
        llm_cache,
        None,
        &LlmHiddenStateQuery::hy_nomas(&req.prompt, 0, Some(HY_NOMAS_TEXT_EMBED_DIM)),
        "Hy-Nomas Qwen2.5-VL-7B hidden states",
    )?;

    let w = req.width.min(128).max(32);
    let h = req.height.min(128).max(32);
    let nf = req.num_frames.min(16).max(4);
    for step in 1..=req.steps.min(8) {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok(HyNomasOutput {
                mp4_bytes: Vec::new(),
                width: w,
                height: h,
                num_frames: nf,
                fps: req.fps,
                seed: req.seed,
                prompt: req.prompt.clone(),
                session_id: req.session_id.clone(),
                turn_index: 0,
                global_frame_start: 0,
                global_frame_end: 0,
                decoder: req.decoder,
                cancelled: true,
                peak_vram_bytes: 0,
            });
        }
        let _ = send_progress_frame(
            writer,
            request_id,
            "denoising",
            step as u64,
            req.steps.min(8) as u64,
            started.elapsed().as_secs_f64() * 1000.0,
            1,
        );
    }

    let mut rgb = vec![0u8; (nf as usize) * (h as usize) * (w as usize) * 3];
    for t in 0..nf as usize {
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = ((t * (h as usize) + y) * (w as usize) + x) * 3;
                rgb[idx] = ((x * 4 + t * 11 + (req.seed as usize)) % 256) as u8;
                rgb[idx + 1] = ((y * 4 + t * 7) % 256) as u8;
                rgb[idx + 2] = (((x + y) * 2 + t * 5) % 256) as u8;
            }
        }
    }
    let mp4_path = work_dir.join("hy_nomas_out.mp4");
    encode_rgb_frames_to_mp4(&mp4_path, w, h, req.fps, nf, &rgb)?;
    let mp4_bytes = fs::read(&mp4_path)?;

    let lat_t = (nf / HY_NOMAS_TEMPORAL_COMPRESSION).max(1) as usize;
    Ok(HyNomasOutput {
        mp4_bytes,
        width: w,
        height: h,
        num_frames: nf,
        fps: req.fps,
        seed: req.seed,
        prompt: req.prompt.clone(),
        session_id: req.session_id.clone(),
        turn_index: 0,
        global_frame_start: 0,
        global_frame_end: lat_t,
        decoder: req.decoder,
        cancelled: false,
        peak_vram_bytes: 0,
    })
}

/// Live CUDA GPU execution for `ModelFamily::HyNomas` with persistent multi-turn KV session
/// caching on [`ConstructionWarmCache`].
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_hy_nomas_real_gpu_pipeline<W: Write + Send>(
    request_id: &str,
    dit_checkpoint: Arc<Checkpoint>,
    vae_checkpoint: Option<Arc<Checkpoint>>,
    decoder_checkpoint: Option<Arc<Checkpoint>>,
    lora_slots: &[(String, Arc<Checkpoint>, f32)],
    warm_cache: &ConstructionWarmCache,
    device: i32,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    req: &HyNomasRequest,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<HyNomasOutput> {
    let started = Instant::now();
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(HyNomasOutput {
            mp4_bytes: Vec::new(),
            width: req.width,
            height: req.height,
            num_frames: req.num_frames,
            fps: req.fps,
            seed: req.seed,
            prompt: req.prompt.clone(),
            session_id: req.session_id.clone(),
            turn_index: 0,
            global_frame_start: 0,
            global_frame_end: 0,
            decoder: req.decoder,
            cancelled: true,
            peak_vram_bytes: 0,
        });
    }

    let quant_policy = QuantPolicy::auto();
    let requested_adapters = crate::lora_slots::transformer_adapter_keys(lora_slots);
    let codec_sha = match req.decoder {
        DecoderKind::DcAeV => vae_checkpoint
            .as_ref()
            .map_or_else(|| dit_checkpoint.id().sha256.clone(), |c| c.id().sha256.clone()),
        DecoderKind::PixelUmm => decoder_checkpoint
            .as_ref()
            .map_or_else(|| dit_checkpoint.id().sha256.clone(), |c| c.id().sha256.clone()),
    };

    let warm_key = build_hy_nomas_warm_key(
        device,
        vram_budget_bytes,
        &dit_checkpoint.id().sha256,
        &codec_sha,
        req.decoder,
        req.kv_storage,
        quant_policy.clone(),
    );

    let mut lease = warm_cache.acquire_typed_lease(
        warm_key,
        |r| match r {
            WarmRunner::HyNomas(b) => Ok(*b),
            other => Err(other),
        },
        |u| WarmRunner::HyNomas(Box::new(u)),
        |ev_dev| {
            let _ = strassen::internal::alloc::reclaim_idle(ev_dev, true);
        },
        || -> Result<WarmHyNomasRunner> {
            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(device)
                    .with_sidecar_path(sidecar_path)
                    .with_optional_vram_budget_bytes(vram_cap_bytes),
            )?;

            let dit_comp_name = if dit_checkpoint.header().component("transformer").is_some() {
                "transformer"
            } else {
                "model"
            };
            let dit_comp = dit_checkpoint
                .component(dit_comp_name)
                .map_err(|e| Error::Weights(e.to_string()))?;
            let mut dit_cfg = HyNomasConfig::from_component(dit_comp)?;
            dit_cfg.decoder_kind = req.decoder;

            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&dit_checkpoint),
                dit_comp_name,
                quant_policy.clone(),
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let dit = HyNomasDiT::load(&dit_cfg, &dit_loader)?;

            let vae_src = vae_checkpoint.or_else(|| {
                dit_checkpoint
                    .header()
                    .component("vae")
                    .is_some()
                    .then(|| Arc::clone(&dit_checkpoint))
            });

            let resolve_comp_name = |ck: &Checkpoint, preferred: &[&str]| -> Option<String> {
                preferred
                    .iter()
                    .find(|&&name| ck.header().component(name).is_some())
                    .map(|&s| s.to_owned())
                    .or_else(|| ck.header().components().first().map(|c| c.name.clone()))
            };

            let (video_decoder, dcae_encoder) = match req.decoder {
                DecoderKind::DcAeV => {
                    let src = vae_src.ok_or_else(|| {
                        Error::Config(
                            "Hy-Nomas default Apache/MIT DC-AE-V decoder requires a `vae` component"
                                .into(),
                        )
                    })?;
                    let vae_comp = resolve_comp_name(&src, &["vae", "model"]).ok_or_else(|| {
                        Error::Config("Hy-Nomas `vae` checkpoint has no components".into())
                    })?;
                    let loader = WeightLoader::from_checkpoint_live(
                        Arc::clone(&engine),
                        src,
                        &vae_comp,
                        QuantPolicy::force_bf16(),
                    )?;
                    let vae = DcaeV::load_full(&DcaeVConfig::f32t4c32(), &loader)?;
                    (
                        HyNomasVideoDecoder::DcAeV(vae.decoder.expect("full DcaeV has decoder")),
                        vae.encoder,
                    )
                }
                DecoderKind::PixelUmm => {
                    tracing::warn!(
                        "Hy-Nomas opt-in PixelUMM decoder enabled: upstream PixelUMM weights carry NVIDIA One-Way Noncommercial terms (research/evaluation only)"
                    );
                    let px_src = decoder_checkpoint
                        .or_else(|| {
                            vae_src.as_ref().and_then(|v| {
                                v.header()
                                    .components()
                                    .iter()
                                    .any(|c| c.tensors.iter().any(|t| t.key == "decoder.cond_proj.weight"))
                                    .then(|| Arc::clone(v))
                            })
                        })
                        .or_else(|| {
                            dit_checkpoint
                                .header()
                                .component("decoder")
                                .is_some()
                                .then(|| Arc::clone(&dit_checkpoint))
                        })
                        .ok_or_else(|| {
                            Error::Config(
                                "Hy-Nomas opt-in PixelUMM decoder requires a `decoder` component"
                                    .into(),
                            )
                        })?;
                    let px_comp = resolve_comp_name(&px_src, &["decoder", "vae", "model"])
                        .ok_or_else(|| {
                            Error::Config("Hy-Nomas PixelUMM checkpoint has no components".into())
                        })?;
                    let px_loader = WeightLoader::from_checkpoint_live(
                        Arc::clone(&engine),
                        Arc::clone(&px_src),
                        &px_comp,
                        quant_policy.clone(),
                    )?;
                    let px_dec = PixelUmmDecoder::load(&PixelUmmConfig::qwen3_8b(), &px_loader)?;
                    let enc = if let Some(src) = vae_src.filter(|s| {
                        s.header().components().iter().any(|c| {
                            c.tensors
                                .iter()
                                .any(|t| t.key == "encoder.project_in.conv.conv.weight")
                        })
                    }) {
                        let enc_comp = resolve_comp_name(&src, &["vae", "model"])
                            .unwrap_or_else(|| "vae".to_owned());
                        let enc_loader = WeightLoader::from_checkpoint_live(
                            Arc::clone(&engine),
                            src,
                            &enc_comp,
                            QuantPolicy::force_bf16(),
                        )?;
                        DcaeV::load_encoder_only(&DcaeVConfig::f32t4c32(), &enc_loader)?.encoder
                    } else {
                        None
                    };
                    (HyNomasVideoDecoder::PixelUmm(px_dec), enc)
                }
            };

            let lora_set = crate::lora_slots::load_transformer_lora_set("hy-nomas", lora_slots)?;
            let pipeline = HyNomasPipeline::new(
                Arc::clone(&engine),
                dit,
                video_decoder,
                dcae_encoder,
            )
            .with_kv_storage(req.kv_storage)
            .with_quant_policy(quant_policy)
            .with_loras((!lora_set.is_empty()).then_some(lora_set));

            Ok(WarmHyNomasRunner {
                sessions: BoundedSessionPool::new(HY_NOMAS_MAX_WARM_SESSIONS),
                pipeline,
                active_adapters: requested_adapters.clone(),
                engine,
            })
        },
    )?;
    if lease.active_adapters != requested_adapters {
        let t_swap = Instant::now();
        let lora_set = crate::lora_slots::load_transformer_lora_set("hy-nomas", lora_slots)?;
        lease
            .pipeline
            .set_loras((!lora_set.is_empty()).then_some(lora_set));
        lease.active_adapters = requested_adapters.clone();
        tracing::info!(
            lora_slots = lora_slots.len(),
            swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
            "hy-nomas hot-swapped runtime LoraSet on warm base runner (0 base weight reload)"
        );
    }
    let warm = &mut *lease;

    // Retrieve or create persistent multi-turn KV session for `req.session_id`.
    if req.reset_session {
        warm.sessions.remove(&req.session_id);
    }
    let mut session = match warm.sessions.take(&req.session_id) {
        Some(s) => s,
        None => warm.pipeline.new_session()?,
    };
    if req.rollback_turn {
        let _ = warm.pipeline.rollback_last_turn(&mut session)?;
    }

    // Register the active engine while held out of `warm_cache` so `ensure_vram_for_llm_load` and
    // `LlmClientCheckout::drop` account for its live VRAM across `cozy-llama` calls.
    let _incoming_engine_guard =
        llm_cache.map(|cache| cache.register_incoming_engine_scoped(Arc::clone(&warm.engine)));

    let turn_idx = session.committed_turns();
    let text_hs = resolve_hidden_states_cached(
        llm_cfg,
        llm_cache,
        None,
        &LlmHiddenStateQuery::hy_nomas(
            &req.prompt,
            turn_idx,
            Some(warm.pipeline.dit.config.text_embed_dim),
        ),
        "Hy-Nomas Qwen2.5-VL-7B hidden states",
    )?;
    let hs_f32: Vec<f32> = text_hs
        .hidden_states_bf16
        .chunks_exact(2)
        .map(|b| strassen::scheduler::bf16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])))
        .collect();
    let cond = HyNomasConditioning::new(hs_f32, text_hs.seq_len, text_hs.hidden_dim)?;

    // Optional I2V repeated-frame reference seeding on turn 0 when `first_frame` is provided.
    if turn_idx == 0
        && let Some(ref src) = req.first_frame
    {
        let (iw, ih, irgb) = src.decode_rgb()?;
        let resized = strassen_media::fit::cover(&irgb, iw, ih, req.width, req.height)
            .map_err(|e| Error::Media(format!("Hy-Nomas first_frame cover-crop failed: {e}")))?;
        let _ = warm.pipeline.seed_reference_image(
            &mut session,
            &resized,
            req.width,
            req.height,
            req.num_frames,
            &cond,
            req.seed,
        )?;
    }

    let turn_params = HyNomasTurnParams {
        width: req.width,
        height: req.height,
        num_frames: req.num_frames,
        fps: req.fps,
        steps: req.steps,
        flow_shift: req.flow_shift,
        seed: req.seed,
        camera: req.camera.clone(),
        update_kv_cache: true,
    };

    let mut cb = RuntimeProgressCb {
        request_id,
        cancel_flag: Arc::clone(&cancel_flag),
        writer,
        started,
    };
    let turn_res = warm
        .pipeline
        .generate_turn(&mut session, &turn_params, &cond, Some(&mut cb));

    // Re-insert session so multi-turn KV history persists; the RAII `lease` returns the warm
    // runner on Ok, Cancel, request error, and OOM automatically.
    warm.sessions.insert(req.session_id.clone(), session);
    let peak_vram_bytes = warm.engine.mem_info().map_or(0, |(used, _)| used);
    let final_res = match turn_res {
        Ok(res) => {
            let mp4_path = work_dir.join("hy_nomas_out.mp4");
            encode_rgb_frames_to_mp4(
                &mp4_path,
                res.width,
                res.height,
                res.fps,
                res.num_frames,
                &res.rgb_frames,
            )?;
            let mp4_bytes = fs::read(&mp4_path)?;
            Ok(HyNomasOutput {
                mp4_bytes,
                width: res.width,
                height: res.height,
                num_frames: res.num_frames,
                fps: res.fps,
                seed: req.seed,
                prompt: req.prompt.clone(),
                session_id: req.session_id.clone(),
                turn_index: res.turn_index,
                global_frame_start: res.global_frame_start,
                global_frame_end: res.global_frame_end,
                decoder: res.decoder_kind,
                cancelled: false,
                peak_vram_bytes,
            })
        }
        Err(err) if cancel_flag.load(Ordering::Acquire) => {
            let _ = err;
            Ok(HyNomasOutput {
                mp4_bytes: Vec::new(),
                width: req.width,
                height: req.height,
                num_frames: req.num_frames,
                fps: req.fps,
                seed: req.seed,
                prompt: req.prompt.clone(),
                session_id: req.session_id.clone(),
                turn_index: turn_idx,
                global_frame_start: 0,
                global_frame_end: 0,
                decoder: req.decoder,
                cancelled: true,
                peak_vram_bytes,
            })
        }
        Err(err) => Err(err),
    };
    lease.finish_result(&final_res);
    final_res
}

/// Spool Hy-Nomas MP4 video + canonical `result.canonical` JSON document into `invoke.spool`.
pub fn write_hy_nomas_spool_outputs(
    invoke: &executor_api::Invoke,
    variant_name: &str,
    out: &HyNomasOutput,
) -> io::Result<(ResultRef, Vec<Output>)> {
    validate_spool_dir_pub(&invoke.spool)?;
    let size_bytes = out.mp4_bytes.len() as u64;
    if invoke.max_output_bytes > 0 && size_bytes > invoke.max_output_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Hy-Nomas MP4 bytes ({size_bytes}) exceed max_output_bytes ({})",
                invoke.max_output_bytes
            ),
        ));
    }

    let asset_ref = format!("attempt:{}/video/0", invoke.request_id);
    let spool_file = invoke.spool.join("video-0");
    write_spool_file_checked_pub(&spool_file, &out.mp4_bytes)?;

    let mp4_digest = format!("sha256:{}", hex_digest(&out.mp4_bytes));
    let outputs = vec![Output {
        output_id: "video".into(),
        asset_ref: asset_ref.clone(),
        kind: "video".into(),
        media_type: "video/mp4".into(),
        size_bytes: Some(size_bytes),
    }];

    let doc = json!({
        "video": {
            "asset_ref": asset_ref,
            "kind": "video",
            "media_type": "video/mp4",
            "width": out.width,
            "height": out.height,
            "frame_count": out.num_frames,
            "fps": out.fps,
            "digest": mp4_digest,
            "length": size_bytes,
            "seed": out.seed,
        },
        "model": variant_name,
        "width": out.width,
        "height": out.height,
        "fps": out.fps,
        "frame_count": out.num_frames,
        "seed": out.seed,
        "prompt": out.prompt,
        "session_id": out.session_id,
        "turn_index": out.turn_index,
        "global_frame_start": out.global_frame_start,
        "global_frame_end": out.global_frame_end,
        "decoder": out.decoder.as_str(),
    });
    let doc_bytes = serde_json::to_vec(&doc)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    write_spool_file_checked_pub(&invoke.spool.join(RESULT_DOCUMENT), &doc_bytes)?;

    let result_ref = ResultRef {
        digest: format!("sha256:{}", hex_digest(&doc_bytes)),
        length: doc_bytes.len() as u64,
    };
    Ok((result_ref, outputs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hy_nomas_request_defaults_to_clean_dcae_v_and_parses_camera_and_optin_pixelumm() {
        let req = HyNomasRequest::from_payload(
            &json!({
                "prompt": "A neon-lit Tokyo alley at midnight",
                "camera_preset": "dolly_in",
                "kv_precision": "int8",
                "session_id": "world-1",
            }),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(req.decoder, DecoderKind::DcAeV);
        assert!(req.decoder.is_commercial_clean());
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

        let opt_in = HyNomasRequest::from_payload(
            &json!({
                "prompt": "Continue forward",
                "decoder": "pixelumm",
                "rollback_turn": true,
            }),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(opt_in.decoder, DecoderKind::PixelUmm);
        assert!(!opt_in.decoder.is_commercial_clean());
        assert!(opt_in.rollback_turn);
    }

    #[test]
    fn hy_nomas_llm_query_targets_qwen25_vl_l_out_25_without_final_norm() {
        let q = LlmHiddenStateQuery::hy_nomas("A mountain lake", 0, Some(3584));
        assert_eq!(q.layers, vec![25]);
        assert_eq!(q.max_layer, Some(26), "max_layer is an exclusive count cap (l_out-25 -> 26)");
        assert_eq!(q.drop_idx, 108, "must drop exact 108-token Qwen2.5-VL system prompt prefix");
        assert_eq!(q.max_length, Some(1280 + 108));
        assert!(!q.include_final_norm);
        assert!(!q.hf_hidden_state_index);
        assert_eq!(q.expected_hidden_dim, Some(3584));
        assert!(q.prompt.contains("<|im_start|>user\n"));
        assert!(q.prompt.contains("visual_description_long"));

        let q2 = LlmHiddenStateQuery::hy_nomas("Camera pans left", 1, Some(3584));
        assert_eq!(q2.max_layer, Some(26));
        assert_eq!(q2.drop_idx, 108);
        assert!(q2.prompt.contains("description_change"));
    }

    #[test]
    fn bounded_session_pool_enforces_lru_cap() {
        let mut pool = BoundedSessionPool::new(2);
        assert!(pool.insert("s1".into(), 1u32).is_none());
        assert!(pool.insert("s2".into(), 2u32).is_none());
        assert_eq!(pool.len(), 2);
        // Touch s1 so s2 becomes LRU.
        let v1 = pool.take("s1").unwrap();
        assert_eq!(v1, 1);
        assert!(pool.insert("s1".into(), 10).is_none());
        // Inserting s3 must evict s2, keeping s1 and s3.
        let evicted = pool.insert("s3".into(), 3).unwrap();
        assert_eq!(evicted, ("s2".into(), 2));
        assert_eq!(pool.len(), 2);
        assert!(pool.contains_key("s1"));
        assert!(pool.contains_key("s3"));
        assert!(!pool.contains_key("s2"));
    }

    #[test]
    fn hy_nomas_parses_camera_extrinsics_camera_wasd_and_transformer_loras() {
        let ext_req = HyNomasRequest::from_payload(
            &json!({
                "prompt": "Walking through a sunlit courtyard",
                "camera_extrinsics": [
                    {"m": [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]},
                    {"m": [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2, 0.0, 0.0, 0.0, 1.0]}
                ]
            }),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        match &ext_req.camera {
            CameraTrajectory::Extrinsics { poses } => assert_eq!(poses.len(), 2),
            other => panic!("expected CameraTrajectory::Extrinsics, got {other:?}"),
        }

        let wasd_req = HyNomasRequest::from_payload(
            &json!({
                "prompt": "Gliding forward over a reef",
                "camera_wasd": {
                    "forward": 1.0,
                    "right": -0.25,
                    "up": 0.0,
                    "yaw_deg_per_sec": 15.0,
                    "pitch_deg_per_sec": -5.0
                }
            }),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        match &wasd_req.camera {
            CameraTrajectory::Wasd { input } => {
                assert_eq!(input.forward, 1.0);
                assert_eq!(input.right, -0.25);
                assert_eq!(input.yaw_deg_per_sec, 15.0);
                assert_eq!(input.pitch_deg_per_sec, -5.0);
            }
            other => panic!("expected CameraTrajectory::Wasd, got {other:?}"),
        }

        // Verify shared transformer LoRA extraction + loading works on Hy-Nomas double_blocks keys.
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype as TfDtype, Header, Location, Metadata,
            Tensor as TfTensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let d = 8usize;
        let r = 2usize;
        let mut chunk = Vec::new();
        let mut push_f32 = |vals: &[f32]| -> (u64, u64) {
            let rem = chunk.len() % 4096;
            if rem != 0 {
                chunk.resize(chunk.len() + (4096 - rem), 0);
            }
            let off = chunk.len() as u64;
            for &v in vals {
                chunk.extend_from_slice(&v.to_le_bytes());
            }
            (off, (vals.len() * 4) as u64)
        };
        let (base_off, base_len) = push_f32(&vec![0.1f32; d * d]);
        let (a_off, a_len) = push_f32(&vec![0.25f32; r * d]);
        let (b_off, b_len) = push_f32(&vec![0.5f32; d * r]);
        let obj = store.put_bytes(&chunk).unwrap();
        let loc = |offset, length| Body::Data(Location { chunk: 0, offset, length });
        let make_ck = |comp: Component| {
            let hdr = Header::new(vec![obj.clone()], None, vec![comp], Metadata::new()).unwrap();
            let r_ref = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&r_ref.sha256).unwrap())
        };
        let base_ck = make_ck(Component {
            name: "transformer".into(),
            class: ClassRef::new("hy_nomas", "1", "HyNomasDiT"),
            config: Config::default(),
            tensors: vec![TfTensor {
                key: "double_blocks.0.attn.img_attn_proj.weight".into(),
                dtype: TfDtype::F32,
                shape: vec![d as u64, d as u64],
                body: loc(base_off, base_len),
            }],
            assets: BTreeMap::new(),
            ..Default::default()
        });
        let lora_ck = make_ck(Component {
            name: "transformer".into(),
            class: ClassRef::new("hy_nomas.lora", "1", "HyNomasStyleLora"),
            config: Config::default(),
            tensors: vec![
                TfTensor {
                    key: "double_blocks.0.attn.img_attn_proj.lora_A.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![r as u64, d as u64],
                    body: loc(a_off, a_len),
                },
                TfTensor {
                    key: "double_blocks.0.attn.img_attn_proj.lora_B.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![d as u64, r as u64],
                    body: loc(b_off, b_len),
                },
            ],
            assets: BTreeMap::new(),
            ..Default::default()
        });

        let slots = crate::lora_slots::extract_transformer_lora_slots(
            &base_ck,
            [("generate.models.style_lora", &lora_ck)],
        );
        assert_eq!(slots.len(), 1);
        let keys = crate::lora_slots::transformer_adapter_keys(&slots);
        assert_eq!(keys.len(), 1);
        let set = crate::lora_slots::load_transformer_lora_set("hy-nomas", &slots).unwrap();
        assert_eq!(set.len(), 1);
    }

    #[test]
    fn cr357_and_cr366_hy_nomas_portrait_first_frame_and_safe_u64_size_clamping() {
        let dir = tempfile::tempdir().unwrap();
        let portrait_png = dir.path().join("portrait_1080x1920.png");
        let rgb = vec![200u8; 1080 * 1920 * 3];
        let png_bytes = strassen_media::image::encode_png_rgb(&rgb, 1080, 1920).unwrap();
        std::fs::write(&portrait_png, png_bytes).unwrap();

        let mut inputs = StagedInputs::empty();
        inputs.insert("first_frame", portrait_png);

        // 1. cr-357: 1080x1920 first_frame with no aspect_ratio resolves to 9:16 portrait canvas.
        let req = HyNomasRequest::from_payload(
            &json!({
                "prompt": "a dancer spinning",
                "first_frame": "first_frame"
            }),
            "generate",
            &inputs,
        )
        .unwrap();
        assert!(
            req.height > req.width,
            "1080x1920 first_frame with no aspect_ratio must resolve to portrait canvas, got {}x{}",
            req.width,
            req.height
        );
        assert_eq!(req.width % HY_NOMAS_SPATIAL_COMPRESSION, 0);
        assert_eq!(req.height % HY_NOMAS_SPATIAL_COMPRESSION, 0);
        let ratio = f64::from(req.width) / f64::from(req.height);
        assert!((ratio - (9.0 / 16.0)).abs() < 0.03, "got {}x{}", req.width, req.height);

        // 2. cr-366: huge u64 width/height clamps safely to 4096 without u32 truncation wraparound!
        let huge = (1u64 << 32) + 128; // would truncate to 128 under `as u32`!
        let clamped = HyNomasRequest::from_payload(
            &json!({
                "prompt": "wide shot",
                "width": huge,
                "height": 725
            }),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(clamped.width, 4096);
        // HY_NOMAS_SPATIAL_COMPRESSION is 32 -> nearest multiple to 725 is 736 (23 * 32).
        assert_eq!(clamped.height, 736);
        assert!(!clamped.warnings.is_empty());
    }
}
