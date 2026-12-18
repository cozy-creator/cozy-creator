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

use std::any::Any;
use std::collections::{BTreeMap, HashMap, VecDeque};
#[cfg(feature = "cuda")]
use std::fs;
use std::io;
#[cfg(feature = "cuda")]
use std::io::Write;
use std::sync::Arc;
#[cfg(feature = "cuda")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "cuda")]
use std::time::Instant;

use executor_api::{Output, RESULT_DOCUMENT, ResultRef};
use hy_nomas::{
    CameraExtrinsics, CameraPreset, CameraTrajectory, DecoderKind, HY_NOMAS_DEFAULT_FRAMES,
    HY_NOMAS_DEFAULT_HEIGHT, HY_NOMAS_DEFAULT_STEPS, HY_NOMAS_DEFAULT_WIDTH, HY_NOMAS_FLOW_SHIFT,
    HY_NOMAS_FPS, HY_NOMAS_MAX_FRAMES, HY_NOMAS_SPATIAL_COMPRESSION, HY_NOMAS_TEMPORAL_COMPRESSION,
    KvStorageDtype, WasdCameraInput,
};
#[cfg(feature = "cuda")]
use hy_nomas::{
    DcaeV, DcaeVConfig, HyNomasCallback, HyNomasConditioning, HyNomasConfig, HyNomasDiT,
    HyNomasPipeline, HyNomasSession, HyNomasTurnParams, HyNomasVideoDecoder, PixelUmmConfig,
    PixelUmmDecoder, encode_rgb_frames_to_mp4,
};
use serde::Deserialize;
use serde_json::{Value, json};
use strassen::adapter::{LoraSet, QuantPolicy};
use strassen::engine::Engine;
use crate::dispatch::ModelFamily;
use strassen::{DenoiseGeometry, Error, Result};
use tensorfs::sha256::hex_digest;
use tensorfs::store::Checkpoint;

use crate::llm_client::LlmHiddenStateQuery;
#[cfg(feature = "cuda")]
use crate::llm_client::resolve_hidden_states_cached;
use crate::media_io::{ImageInputSource, StagedInputError, StagedInputs};
use crate::model_app::{
    AppBinding, AppInfo, AppOutputs, EntrypointSchema, LoadCtx, ModelApp, PrepareMeta, RunCtx,
    Runner, strip_unconsumed_host_fields,
};
use crate::server::{validate_spool_dir_pub, write_spool_file_checked_pub};
#[cfg(feature = "cuda")]
use crate::server::send_progress_frame;
use crate::warm_cache::WarmRunnerKey;
#[cfg(feature = "cuda")]
use crate::warm_cache::WarmAdapterKey;

#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;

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

        let num_frames_raw = match obj.get("num_frames").filter(|v| !v.is_null()) {
            Some(v) => {
                let raw = v
                    .as_u64()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "`num_frames` must be a positive integer".to_owned())?;
                let nf = u32::try_from(raw).map_err(|_| {
                    format!(
                        "`num_frames` ({raw}) exceeds maximum supported frame count ({HY_NOMAS_MAX_FRAMES})"
                    )
                })?;
                if nf > HY_NOMAS_MAX_FRAMES {
                    return Err(format!(
                        "`num_frames` ({nf}) exceeds maximum supported frame count ({HY_NOMAS_MAX_FRAMES})"
                    ));
                }
                nf
            }
            None => {
                if let Some(dur) = obj.get("duration_s").and_then(Value::as_f64) {
                    let dur_clamped = if dur.is_finite() {
                        dur.clamp(0.5, 20.0)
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
    val.div_ceil(mult)
        .checked_mul(mult)
        .unwrap_or_else(|| (u32::MAX / mult) * mult)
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
pub const HY_NOMAS_MAX_WARM_SESSIONS: usize = 8;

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
pub struct WarmHyNomasRunner {
    #[cfg(feature = "cuda")]
    sessions: BoundedSessionPool<HyNomasSession>,
    #[cfg(feature = "cuda")]
    pipeline: HyNomasPipeline,
    #[cfg(feature = "cuda")]
    active_adapters: Vec<WarmAdapterKey>,
    #[cfg(feature = "cuda")]
    engine: Arc<Engine>,
}

impl Runner for WarmHyNomasRunner {
    fn engines(&self) -> Vec<Arc<Engine>> {
        #[cfg(feature = "cuda")]
        {
            vec![Arc::clone(&self.engine)]
        }
        #[cfg(not(feature = "cuda"))]
        {
            Vec::new()
        }
    }

    fn supports_host_ram_demotion(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.engine.use_vmm_streaming()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    fn set_loras(&mut self, set: Option<Arc<LoraSet>>) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            self.pipeline.set_loras(set);
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = set;
        }
        Ok(())
    }

    fn release_ephemera(&mut self) {
        #[cfg(feature = "cuda")]
        {
            // Release active GPU KV buffers on every cached session while preserving CPU archives
            // so the next turn lazily rebuilds GPU buffers transparently on resume.
            for session in self.sessions.values_mut() {
                session.kv_cache.release_gpu_active();
            }
            self.pipeline.release_gpu_ephemera();
            self.engine.release_ephemeral_buffers();
            self.engine.reclaim_own_vmm_weights();
        }
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

#[cfg(feature = "cuda")]
struct RuntimeProgressCb<'a, W: Write + Send + ?Sized> {
    request_id: &'a str,
    cancel_flag: Arc<AtomicBool>,
    writer: &'a mut W,
    started: Instant,
}

#[cfg(feature = "cuda")]
impl<W: Write + Send + ?Sized> HyNomasCallback for RuntimeProgressCb<'_, W> {
    fn on_step(&mut self, step: usize, total_steps: usize) {
        let one_based = (step as u64).max(1);
        let one_based_total = (total_steps as u64).max(one_based);
        let _ = send_progress_frame(
            self.writer,
            self.request_id,
            "denoising",
            one_based,
            one_based_total,
            self.started.elapsed().as_secs_f64() * 1000.0,
            1,
        );
    }

    fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::Acquire)
    }
}

fn has_pixelumm_component(ck: &Checkpoint) -> bool {
    ck.header().component("decoder").is_some()
        || ck.header().components().iter().any(|c| {
            c.tensors
                .iter()
                .any(|t| t.key == "decoder.cond_proj.weight")
        })
}

fn resolve_hy_nomas_decoder_checkpoint(bind: &AppBinding<'_>) -> Option<Arc<Checkpoint>> {
    bind.active_slots()
        .find(|(_, ck)| has_pixelumm_component(ck))
        .map(|(_, ck)| Arc::clone(ck))
        .or_else(|| {
            bind.vae_checkpoint
                .as_ref()
                .filter(|c| has_pixelumm_component(c))
                .cloned()
        })
        .or_else(|| {
            has_pixelumm_component(&bind.primary_checkpoint)
                .then(|| Arc::clone(&bind.primary_checkpoint))
        })
}

/// Strict serde wire schema for `hy-nomas` (`#[serde(deny_unknown_fields)]`, `cr-362`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct HyNomasWireRequest {
    #[serde(default)]
    prompt: Option<Value>,
    #[serde(default)]
    instructions: Option<Value>,
    #[serde(default)]
    first_frame: Option<Value>,
    #[serde(default)]
    image: Option<Value>,
    #[serde(default)]
    session_id: Option<Value>,
    #[serde(default)]
    reset_session: Option<Value>,
    #[serde(default)]
    rollback_turn: Option<Value>,
    #[serde(default)]
    camera_preset: Option<Value>,
    #[serde(default)]
    camera_extrinsics: Option<Value>,
    #[serde(default)]
    camera_wasd: Option<Value>,
    #[serde(default)]
    decoder: Option<Value>,
    #[serde(default)]
    kv_precision: Option<Value>,
    #[serde(default)]
    duration_s: Option<Value>,
    #[serde(default)]
    num_frames: Option<Value>,
    #[serde(default)]
    fps: Option<Value>,
    #[serde(default)]
    aspect_ratio: Option<Value>,
    #[serde(default)]
    width: Option<Value>,
    #[serde(default)]
    height: Option<Value>,
    #[serde(default)]
    steps: Option<Value>,
    #[serde(default)]
    flow_shift: Option<Value>,
    #[serde(default)]
    seed: Option<Value>,
}

impl<'de> Deserialize<'de> for HyNomasRequest {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = Value::deserialize(deserializer)?;
        let normalized = if raw.is_null() { json!({}) } else { raw };
        let sanitized = strip_unconsumed_host_fields(&normalized, &[]);
        let _wire: HyNomasWireRequest =
            serde_json::from_value(sanitized.clone()).map_err(serde::de::Error::custom)?;
        Self::from_payload(&sanitized, "generate", &StagedInputs::empty())
            .map_err(serde::de::Error::custom)
    }
}

/// `ModelApp` implementation for `hy-nomas` (`cr-362`).
pub struct HyNomasApp;

const HY_NOMAS_FIELDS: &[&str] = &[
    "prompt",
    "instructions",
    "first_frame",
    "image",
    "session_id",
    "reset_session",
    "rollback_turn",
    "camera_preset",
    "camera_extrinsics",
    "camera_wasd",
    "decoder",
    "kv_precision",
    "duration_s",
    "num_frames",
    "fps",
    "aspect_ratio",
    "width",
    "height",
    "steps",
    "flow_shift",
    "seed",
];

const HY_NOMAS_ENTRYPOINTS: &[EntrypointSchema] = &[EntrypointSchema {
    name: "generate",
    aliases: &[""],
    fields: HY_NOMAS_FIELDS,
}];

impl ModelApp for HyNomasApp {
    const FAMILY: &'static str = "hy-nomas";
    type Request = HyNomasRequest;
    type Runner = WarmHyNomasRunner;

    fn info() -> AppInfo {
        AppInfo {
            family: Self::FAMILY,
            entrypoints: HY_NOMAS_ENTRYPOINTS,
            supports_host_ram_demotion: true,
            parallel_degrees: &[1],
            latent_space: None,
        }
    }

    fn parse_request(
        entrypoint: &str,
        payload: &Value,
        staged: &StagedInputs,
        _meta: &PrepareMeta<'_>,
    ) -> std::result::Result<(Self::Request, Vec<Value>, Option<LlmHiddenStateQuery>), String> {
        let normalized = if payload.is_null() {
            json!({})
        } else {
            payload.clone()
        };
        let _wire: HyNomasWireRequest = serde_json::from_value(normalized.clone())
            .map_err(|e| format!("invalid hy-nomas request: {e}"))?;
        let req = HyNomasRequest::from_payload(&normalized, entrypoint, staged)?;
        Ok((req, Vec::new(), None))
    }

    fn resolve_inputs(
        req: &mut Self::Request,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        req.resolve_inputs(staged)
    }

    fn denoise_geometry(req: &Self::Request) -> Option<DenoiseGeometry> {
        Some(
            DenoiseGeometry::video(req.width, req.height, req.num_frames)
                .with_reference_tokens(u32::from(req.first_frame.is_some())),
        )
    }

    fn summary_features(req: &Self::Request, meta: &PrepareMeta<'_>) -> BTreeMap<String, Value> {
        let mut features = req.summary_features();
        features.insert("block_count".into(), Value::from(meta.block_count));
        if let Some(ref mode) = meta.residency_mode {
            features.insert("residency_mode".into(), mode.clone());
        }
        features
    }

    fn key(bind: &AppBinding<'_>, req: &Self::Request, ctx: &LoadCtx<'_>) -> WarmRunnerKey {
        let decoder_ckpt = resolve_hy_nomas_decoder_checkpoint(bind);
        let codec_sha = match req.decoder {
            DecoderKind::DcAeV => bind
                .vae_checkpoint
                .as_ref()
                .map_or_else(
                    || bind.primary_checkpoint.id().sha256.clone(),
                    |c| c.id().sha256.clone(),
                ),
            DecoderKind::PixelUmm => decoder_ckpt
                .as_ref()
                .map_or_else(
                    || bind.primary_checkpoint.id().sha256.clone(),
                    |c| c.id().sha256.clone(),
                ),
        };
        let kv_tag = match req.kv_storage {
            KvStorageDtype::Float => "float",
            KvStorageDtype::Int8 => "int8",
        };
        build_hy_nomas_warm_key(
            ctx.device,
            ctx.vram_budget_bytes,
            &bind.primary_checkpoint.id().sha256,
            &codec_sha,
            req.decoder,
            req.kv_storage,
            QuantPolicy::auto(),
        )
        .with_flag("decoder", req.decoder.as_str())
        .with_flag("kv_storage", kv_tag)
    }

    fn load(bind: &AppBinding<'_>, key: &WarmRunnerKey, ctx: &LoadCtx<'_>) -> Result<Self::Runner> {
        #[cfg(feature = "cuda")]
        {
            let decoder = key
                .extra_flags
                .iter()
                .find(|(k, _)| k == "decoder")
                .and_then(|(_, v)| DecoderKind::parse_str(v).ok())
                .unwrap_or(DecoderKind::DcAeV);
            let kv_storage = key
                .extra_flags
                .iter()
                .find(|(k, _)| k == "kv_storage")
                .map(|(_, v)| match v.as_str() {
                    "int8" => KvStorageDtype::Int8,
                    _ => KvStorageDtype::Float,
                })
                .unwrap_or(KvStorageDtype::Float);

            let dit_checkpoint = Arc::clone(&bind.primary_checkpoint);
            let vae_src = bind.vae_checkpoint.clone().or_else(|| {
                dit_checkpoint
                    .header()
                    .component("vae")
                    .is_some()
                    .then(|| Arc::clone(&dit_checkpoint))
            });
            let decoder_checkpoint = resolve_hy_nomas_decoder_checkpoint(bind);

            let resolve_comp_name = |ck: &Checkpoint, preferred: &[&str]| -> Option<String> {
                preferred
                    .iter()
                    .find(|&&name| ck.header().component(name).is_some())
                    .map(|&s| s.to_owned())
                    .or_else(|| ck.header().components().first().map(|c| c.name.clone()))
            };

            // Fail fast on missing required video codec BEFORE allocating 8.5B DiT GPU VRAM.
            let (dcae_src_and_comp, px_src_and_comp) = match decoder {
                DecoderKind::DcAeV => {
                    let src = vae_src.clone().ok_or_else(|| {
                        Error::Config(
                            "Hy-Nomas default Apache/MIT DC-AE-V decoder requires a `vae` component"
                                .into(),
                        )
                    })?;
                    let comp = resolve_comp_name(&src, &["vae", "model"]).ok_or_else(|| {
                        Error::Config("Hy-Nomas `vae` checkpoint has no components".into())
                    })?;
                    (Some((src, comp)), None)
                }
                DecoderKind::PixelUmm => {
                    let px_src = decoder_checkpoint
                        .or_else(|| {
                            vae_src.as_ref().and_then(|v| {
                                v.header()
                                    .components()
                                    .iter()
                                    .any(|c| {
                                        c.tensors
                                            .iter()
                                            .any(|t| t.key == "decoder.cond_proj.weight")
                                    })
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
                    let comp = resolve_comp_name(&px_src, &["decoder", "vae", "model"])
                        .ok_or_else(|| {
                            Error::Config("Hy-Nomas PixelUMM checkpoint has no components".into())
                        })?;
                    (None, Some((px_src, comp)))
                }
            };

            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(ctx.device)
                    .with_sidecar_path(ctx.sidecar_path)
                    .with_optional_vram_budget_bytes(ctx.vram_cap_bytes),
            )?;
            let quant_policy = QuantPolicy::auto();

            let dit_comp_name = if dit_checkpoint.header().component("transformer").is_some() {
                "transformer"
            } else {
                "model"
            };
            let dit_comp = dit_checkpoint
                .component(dit_comp_name)
                .map_err(|e| Error::Weights(e.to_string()))?;
            let mut dit_cfg = HyNomasConfig::from_component(dit_comp)?;
            dit_cfg.decoder_kind = decoder;

            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&dit_checkpoint),
                dit_comp_name,
                quant_policy.clone(),
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let dit = HyNomasDiT::load(&dit_cfg, &dit_loader)?;

            let (video_decoder, dcae_encoder) = match decoder {
                DecoderKind::DcAeV => {
                    let (src, vae_comp) = dcae_src_and_comp.expect("validated above");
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
                    let (px_src, px_comp) = px_src_and_comp.expect("validated above");
                    let px_loader = WeightLoader::from_checkpoint_live(
                        Arc::clone(&engine),
                        px_src,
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

            let pipeline = HyNomasPipeline::new(
                Arc::clone(&engine),
                dit,
                video_decoder,
                dcae_encoder,
            )
            .with_kv_storage(kv_storage)
            .with_quant_policy(quant_policy);

            Ok(WarmHyNomasRunner {
                sessions: BoundedSessionPool::new(HY_NOMAS_MAX_WARM_SESSIONS),
                pipeline,
                active_adapters: Vec::new(),
                engine,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (bind, key, ctx);
            Err(Error::Unsupported(
                "hy-nomas requires a CUDA build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }

    fn run(
        runner: &mut Self::Runner,
        req: Self::Request,
        ctx: &mut RunCtx<'_>,
    ) -> Result<AppOutputs> {
        #[cfg(feature = "cuda")]
        {
            let started = Instant::now();
            if ctx.is_cancelled() {
                return Ok(AppOutputs::Cancelled { peak_vram_bytes: 0 });
            }
            let bind = ctx.binding();
            let lora_slots = crate::lora_slots::extract_transformer_lora_slots(
                &bind.primary_checkpoint,
                bind.active_slots()
                    .filter(|(k, _)| !matches!(k.rsplit('.').next().unwrap_or(k), "full" | "model")),
            );
            let requested_adapters = crate::lora_slots::transformer_adapter_keys(&lora_slots);
            if runner.active_adapters != requested_adapters {
                let t_swap = Instant::now();
                let lora_set =
                    crate::lora_slots::load_transformer_lora_set("hy-nomas", &lora_slots)?;
                runner
                    .pipeline
                    .set_loras((!lora_set.is_empty()).then_some(lora_set));
                runner.active_adapters = requested_adapters;
                tracing::info!(
                    lora_slots = lora_slots.len(),
                    swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
                    "hy-nomas hot-swapped runtime LoraSet on warm base runner (0 base weight reload)"
                );
            }

            if req.reset_session {
                runner.sessions.remove(&req.session_id);
            }
            let mut session = match runner.sessions.take(&req.session_id) {
                Some(s) => s,
                None => runner.pipeline.new_session()?,
            };
            if req.rollback_turn {
                let _ = runner.pipeline.rollback_last_turn(&mut session)?;
            }

            let llm_cfg = ctx
                .llm_cfg()
                .ok_or_else(|| Error::Config("hy-nomas RunCtx missing llm_cfg".into()))?
                .clone();
            let llm_cache = ctx.llm_cache();
            let _incoming_engine_guard = llm_cache
                .map(|cache| cache.register_incoming_engine_scoped(Arc::clone(&runner.engine)));

            let turn_idx = session.committed_turns();
            let text_hs = resolve_hidden_states_cached(
                &llm_cfg,
                llm_cache,
                ctx.precomputed_override(),
                &LlmHiddenStateQuery::hy_nomas(
                    &req.prompt,
                    turn_idx,
                    Some(runner.pipeline.dit.config.text_embed_dim),
                ),
                "Hy-Nomas Qwen2.5-VL-7B hidden states",
            )?;
            let hs_f32: Vec<f32> = text_hs
                .hidden_states_bf16
                .chunks_exact(2)
                .map(|b| strassen::scheduler::bf16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect();
            let cond = HyNomasConditioning::new(hs_f32, text_hs.seq_len, text_hs.hidden_dim)?;

            if turn_idx == 0
                && let Some(ref src) = req.first_frame
            {
                let (iw, ih, irgb) = src.decode_rgb()?;
                let resized = strassen_media::fit::cover(&irgb, iw, ih, req.width, req.height)
                    .map_err(|e| {
                        Error::Media(format!("Hy-Nomas first_frame cover-crop failed: {e}"))
                    })?;
                let _ = runner.pipeline.seed_reference_image(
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

            let work_dir = ctx.create_work_dir()?;
            let request_id = ctx.request_id().to_owned();
            let cancel_flag = ctx.cancel_token();
            let turn_res = {
                let mut cb = RuntimeProgressCb {
                    request_id: &request_id,
                    cancel_flag: Arc::clone(&cancel_flag),
                    writer: ctx.writer_mut(),
                    started,
                };
                runner
                    .pipeline
                    .generate_turn(&mut session, &turn_params, &cond, Some(&mut cb))
            };

            runner.sessions.insert(req.session_id.clone(), session);
            let peak_vram_bytes = runner.engine.mem_info().map_or(0, |(used, _)| used);
            match turn_res {
                Ok(res) => {
                    let mp4_path = work_dir.path().join("hy_nomas_out.mp4");
                    encode_rgb_frames_to_mp4(
                        &mp4_path,
                        res.width,
                        res.height,
                        res.fps,
                        res.num_frames,
                        &res.rgb_frames,
                    )?;
                    let mp4_bytes = fs::read(&mp4_path)?;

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
                    extra_doc_fields
                        .insert("global_frame_start".into(), json!(res.global_frame_start));
                    extra_doc_fields.insert("global_frame_end".into(), json!(res.global_frame_end));
                    extra_doc_fields.insert("decoder".into(), json!(res.decoder_kind.as_str()));

                    Ok(AppOutputs::Video {
                        bytes: mp4_bytes,
                        media_type: "video/mp4",
                        width: res.width,
                        height: res.height,
                        model_override: None,
                        video_fields,
                        sidecars: Vec::new(),
                        extra_doc_fields,
                        peak_vram_bytes,
                    })
                }
                Err(_) if cancel_flag.load(Ordering::Acquire) => {
                    Ok(AppOutputs::Cancelled { peak_vram_bytes })
                }
                Err(err) => Err(err),
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (runner, req, ctx);
            Err(Error::Unsupported(
                "hy-nomas requires a CUDA build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }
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
