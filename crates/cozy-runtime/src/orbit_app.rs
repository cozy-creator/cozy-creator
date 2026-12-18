//! Pure-orchestration `orbit` (`orb360`) 360-degree clockwise looping turntable handler over
//! MiniMax-H3 (`xs-238` Tier 1).
//!
//! Orchestrates `minimax-h3` (`orb360` LoRA + MiniMax-H3 video DiT, zero new model weights):
//! - Classifies subject backdrop (`White` / `Black` / `Scene`) via [`minimax_h3::classify_backdrop`].
//! - Plans exact 4-milestone 6-section `ORB360_CW.` prompt and 161->160 loop schedule via
//!   [`minimax_h3::plan_orbit_turn`].
//! - Delegates video generation to MiniMax-H3 (via [`crate::minimax_h3_app`] without modifying it!)
//!   with pinned first/last frame (`OrbitLoopMode::Pinned`) or bridged seam pass
//!   (`OrbitLoopMode::Bridged`), computes `seam_psnr_db` via [`minimax_h3::compute_seam_psnr_db`],
//!   and muxes silent all-intra (`GOP = 1`) 24 fps BT.709 MP4 via [`minimax_h3::orbit_mp4_config`]
//!   carrying exact `{"orbit": {"degrees": 360, "direction": "cw", "loops": true}}` container
//!   metadata and `result.canonical` output metadata.

use std::collections::BTreeMap;
use std::fs;
use std::io;
#[cfg(feature = "cuda")]
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(feature = "cuda")]
use std::sync::atomic::AtomicBool;
#[cfg(feature = "cuda")]
use std::time::Instant;

use executor_api::{Output, RESULT_DOCUMENT, ResultRef};
#[cfg(feature = "cuda")]
use strassen_media::mux::Mp4Reader;
use strassen_media::mux::Mp4StreamWriter;
#[cfg(feature = "cuda")]
use minimax_h3::orbit::{compute_seam_psnr_db, plan_bridged_loop, plan_pinned_loop};
use minimax_h3::orbit::{
    ORBIT_GENERATED_FRAMES, ORBIT_LOOP_FRAMES, ORBIT_LORA_REF, OrbitBackdrop, OrbitLoopMode,
    OrbitOrchestrationPlan, orbit_metadata_json, orbit_mp4_config, plan_orbit_turn,
};
use minimax_h3::ref2va::within_ratio;
use minimax_h3::{
    CanvasSize, H3_CANVAS_MULTIPLE, H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH, resolve_canvas_size,
};
use serde::Deserialize;
use serde_json::{Value, json};
use strassen::{Error, Result};
use tensorfs::sha256::hex_digest;

#[cfg(feature = "cuda")]
use crate::llm_client::{LlmClientConfig, SharedLlmClientCache};
use crate::media_io::{ImageInputSource, StagedInputError, StagedInputs};
use crate::minimax_h3_app::{MinimaxH3Request, fit_cover_center_crop_rgb8};
use crate::model_app::{AppBinding, AppOutputs, strip_unconsumed_host_fields};
use crate::server::{validate_spool_dir_pub, write_spool_file_checked_pub};
#[cfg(feature = "cuda")]
use crate::server::send_progress_frame;

#[cfg(feature = "cuda")]
use crate::minimax_h3_app::{
    MinimaxH3Checkpoints, WarmMinimaxH3Runner, execute_minimax_h3_on_warm_runner,
};
#[cfg(feature = "cuda")]
use crate::ulysses_runtime::UlyssesRuntime;

/// Detect whether an incoming request targets the `orbit` (`orb360`) turntable orchestrator.
pub fn is_orbit_request(application: &str, entrypoint: &str, payload: &Value) -> bool {
    if application.to_ascii_lowercase().contains("orbit") {
        return true;
    }
    let ep = entrypoint.trim().to_ascii_lowercase();
    if matches!(ep.as_str(), "orbit" | "orb360" | "turntable" | "turn")
        || ep.contains("orbit")
    {
        return true;
    }
    if let Some(obj) = payload.as_object() {
        if obj.get("orbit").and_then(Value::as_bool) == Some(true) {
            return true;
        }
        if obj
            .get("mode")
            .and_then(Value::as_str)
            .is_some_and(|m| m.eq_ignore_ascii_case("orbit"))
        {
            return true;
        }
    }
    false
}

/// Resolve the default MiniMax-H3 canvas for an `orbit` turn from the subject image's
/// `(width, height)`, clamping extreme aspect ratios into H3's `[1/4, 4]` envelope and snapping
/// onto H3's `32`-pixel grid (`short edge 768`, `max pixels 768 * 1344`) so portrait and square
/// subjects keep their shape instead of being forced into `1344x768` (`cm-004`).
fn resolve_orbit_subject_canvas(subject_w: u32, subject_h: u32) -> CanvasSize {
    if subject_w == 0 || subject_h == 0 {
        return CanvasSize {
            width: H3_DEFAULT_WIDTH,
            height: H3_DEFAULT_HEIGHT,
        };
    }
    let (cw, ch) = within_ratio(subject_w, subject_h);
    resolve_canvas_size(f64::from(cw), f64::from(ch)).unwrap_or(CanvasSize {
        width: H3_DEFAULT_WIDTH,
        height: H3_DEFAULT_HEIGHT,
    })
}

/// Validated `orbit` turntable request parsed during `PrepareRequest` / `Invoke`.
#[derive(Debug, Clone)]
pub struct OrbitRequest {
    pub subject: ImageInputSource,
    pub subject_mention: String,
    pub instructions: String,
    pub loop_mode: OrbitLoopMode,
    pub width: u32,
    pub height: u32,
    pub explicit_dimensions: bool,
    pub seed: u64,
    pub turbo: bool,
    /// Internal worker-only path populated strictly from `Invoke.sources["lora"]` /
    /// `loaded.slots["lora"]` (never parsed from untrusted request JSON).
    pub orb360_lora_path: Option<PathBuf>,
    pub aspect_ratio: Option<String>,
}

impl OrbitRequest {
    /// Parse and validate an `orbit` request payload.
    pub fn from_payload(
        payload: &Value,
        _entrypoint: &str,
        staged_inputs: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        let obj = payload
            .as_object()
            .ok_or_else(|| "orbit request payload must be a JSON object".to_owned())?;

        let extracted = crate::media_io::extract_prompt_and_references(obj, staged_inputs)?;

        let (subject, default_mention) = if let Some(subject_val) = obj
            .get("subject")
            .or_else(|| obj.get("image"))
            .or_else(|| obj.get("first_frame"))
            .or_else(|| obj.get("reference"))
            .filter(|v| !v.is_null())
        {
            (
                ImageInputSource::from_json(subject_val, staged_inputs, "subject")?,
                None,
            )
        } else if let Some((ref_key, ref_src)) = extracted.image_references.into_iter().next() {
            (ref_src, Some(ref_key))
        } else {
            return Err(
                "orbit requires a subject image (`subject`, `image`, `first_frame`, `reference`, or `instructions.references`)"
                    .to_owned(),
            );
        };

        let subject_mention = obj
            .get("subject_mention")
            .or_else(|| obj.get("subject_name"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                default_mention
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| "subject".to_owned());

        let instructions = extracted.text;

        let loop_mode = match obj.get("loop_mode").and_then(Value::as_str) {
            None | Some("") | Some("pinned") => OrbitLoopMode::Pinned,
            Some("bridged") => OrbitLoopMode::Bridged,
            Some(other) => {
                return Err(format!(
                    "unsupported orbit `loop_mode` {other:?} (expected `pinned` or `bridged`)"
                ));
            }
        };

        let subject_wh = subject.probe_dimensions();

        let aspect_ratio = match obj.get("aspect_ratio") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
            Some(Value::String(_)) => None,
            Some(_) => return Err("`aspect_ratio` must be a string like \"16:9\"".into()),
        };

        let (default_w, default_h) = match aspect_ratio.as_deref() {
            Some(ar) => {
                let (aw, ah) =
                    strassen_media::aspect::parse_aspect_pair(ar).map_err(|e| e.to_string())?;
                let canvas = resolve_canvas_size(aw, ah).map_err(|e| e.to_string())?;
                (canvas.width, canvas.height)
            }
            None => match subject_wh {
                Some((sw, sh)) => {
                    let canvas = resolve_orbit_subject_canvas(sw, sh);
                    (canvas.width, canvas.height)
                }
                None => (H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT),
            },
        };

        let explicit_w = match obj.get("width").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => Some(
                v.as_u64()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "`width` must be a positive integer".to_owned())?,
            ),
        };
        let explicit_h = match obj.get("height").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => Some(
                v.as_u64()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "`height` must be a positive integer".to_owned())?,
            ),
        };
        let explicit_dimensions =
            explicit_w.is_some() || explicit_h.is_some() || aspect_ratio.is_some();
        let (width, height) = if explicit_w.is_some() || explicit_h.is_some() {
            let rule = strassen_media::fit::SizeRule::new(H3_CANVAS_MULTIPLE, 64, 4096);
            let (w, h, warn) = rule.snap_explicit_size(
                explicit_w.unwrap_or(u64::from(default_w)),
                explicit_h.unwrap_or(u64::from(default_h)),
            );
            if let Some(msg) = warn {
                tracing::warn!(model = "orbit", "{msg}");
            }
            (w, h)
        } else {
            (default_w, default_h)
        };

        let seed = match obj.get("seed").filter(|v| !v.is_null()) {
            None => 42u64,
            Some(v) => v
                .as_u64()
                .or_else(|| v.as_i64().filter(|&n| n >= 0).map(|n| n as u64))
                .ok_or_else(|| "`seed` must be a non-negative integer".to_owned())?,
        };

        let turbo = obj.get("turbo").and_then(Value::as_bool).unwrap_or(true);

        Ok(Self {
            subject,
            subject_mention,
            instructions,
            loop_mode,
            width,
            height,
            explicit_dimensions,
            seed,
            turbo,
            orb360_lora_path: None,
            aspect_ratio,
        })
    }

    pub fn resolve_inputs(
        &mut self,
        staged_inputs: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        self.subject.resolve_inputs(staged_inputs)?;
        if !self.explicit_dimensions
            && let Some((sw, sh)) = self.subject.probe_dimensions()
        {
            let canvas = resolve_orbit_subject_canvas(sw, sh);
            self.width = canvas.width;
            self.height = canvas.height;
        }
        Ok(())
    }

    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut f = BTreeMap::new();
        f.insert("mode".into(), Value::from("orbit"));
        f.insert("width".into(), Value::from(self.width));
        f.insert("height".into(), Value::from(self.height));
        f.insert("generated_frames".into(), Value::from(ORBIT_GENERATED_FRAMES));
        f.insert("loop_frames".into(), Value::from(ORBIT_LOOP_FRAMES));
        f.insert("seed".into(), Value::from(self.seed));
        f.insert("turbo".into(), Value::from(self.turbo));
        f.insert("lora_ref".into(), Value::from(ORBIT_LORA_REF));
        f.insert(
            "loop_mode".into(),
            Value::from(match self.loop_mode {
                OrbitLoopMode::Pinned => "pinned",
                OrbitLoopMode::Bridged => "bridged",
            }),
        );
        if let Some(ref ar) = self.aspect_ratio {
            f.insert("aspect_ratio".into(), json!(ar));
        }
        f.insert("orbit".into(), orbit_metadata_json()["orbit"].clone());
        f
    }
}

/// Output produced by an `orbit` turntable generation.
#[derive(Debug, Clone)]
pub struct OrbitOutput {
    pub mp4_bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub loop_frames: u32,
    pub backdrop: OrbitBackdrop,
    pub loop_mode: OrbitLoopMode,
    pub seam_psnr_db: f64,
    pub caption: String,
    pub seed: u64,
    pub cancelled: bool,
    pub peak_vram_bytes: u64,
}

/// Decoded RGB8 subject image tuple `(width, height, rgb_bytes)`.
pub type DecodedRgb8 = (u32, u32, Vec<u8>);

/// Decode subject image and produce the exact [`OrbitOrchestrationPlan`] (`backdrop`, `caption`,
/// `milestones`, `generated_frames = 161`, `loop_frames = 160`, `metadata_json`).
pub fn prepare_orbit_plan(req: &OrbitRequest) -> Result<(DecodedRgb8, OrbitOrchestrationPlan)> {
    let (sw, sh, srgb) = req.subject.decode_rgb()?;
    let plan = plan_orbit_turn(
        &req.subject_mention,
        &req.instructions,
        &srgb,
        sw as usize,
        sh as usize,
        req.loop_mode,
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    Ok(((sw, sh, srgb), plan))
}

/// Build the underlying [`MinimaxH3Request`] used to drive MiniMax-H3 for an `orbit` turn.
///
/// Matches `packages/orbit/orbit/__init__.py::orbit_shot`:
/// - Passes the subject picture as `<Picture 1>` in `images` so MiniMax-H3 routes to
///   `Ref2va` (`transformer_ref` — the trunk `matlowai/orb360@0.1.1` was trained on!) and
///   Qwen3-VL receives `<Picture 1>` in `Ref2va` mode matching `plan.caption`.
/// - Pins the subject picture as `first_frame` + `last_frame` in `OrbitLoopMode::Pinned`
///   (and `first_frame` only in `OrbitLoopMode::Bridged`).
pub fn build_orbit_h3_request(
    req: &OrbitRequest,
    plan: &OrbitOrchestrationPlan,
    subject_rgb: &[u8],
    subject_w: u32,
    subject_h: u32,
) -> Result<MinimaxH3Request> {
    let (target_w, target_h) = if req.explicit_dimensions {
        (req.width, req.height)
    } else {
        let canvas = resolve_orbit_subject_canvas(subject_w, subject_h);
        (canvas.width, canvas.height)
    };
    let fitted = fit_cover_center_crop_rgb8(subject_rgb, subject_w, subject_h, target_w, target_h);
    MinimaxH3Request::for_orbit(
        &plan.caption,
        subject_rgb.to_vec(),
        subject_w,
        subject_h,
        fitted,
        target_w,
        target_h,
        plan.generated_frames,
        req.seed,
        req.turbo,
        req.loop_mode == OrbitLoopMode::Pinned,
        req.orb360_lora_path.clone(),
    )
}

/// Serialize an `orb360` LoRA TensorFS checkpoint (e.g. `matlowai/orb360@0.1.1` delivered via
/// `Invoke.sources["lora"]`) into standard safetensors bytes so MiniMax-H3's adapter loader
/// applies it cleanly on `transformer_ref`.
pub fn extract_orb360_lora_safetensors(
    checkpoint: &tensorfs::store::Checkpoint,
) -> Result<Vec<u8>> {
    const PREFERRED_COMPONENTS: &[&str] = &[
        "lora",
        "orb360",
        "adapter",
        "transformer_ref",
        "transformer",
        "model",
    ];
    let comp = PREFERRED_COMPONENTS
        .iter()
        .find_map(|name| {
            checkpoint
                .component(name)
                .ok()
                .filter(|c| !c.tensors.is_empty())
        })
        .or_else(|| {
            checkpoint
                .components()
                .iter()
                .find(|c| !c.tensors.is_empty())
        })
        .ok_or_else(|| {
            Error::Weights("orb360 LoRA checkpoint contains no tensor components".into())
        })?;

    let mut header = BTreeMap::<String, Value>::new();
    let mut payload = Vec::new();
    let mut cursor = 0usize;
    for tensor in &comp.tensors {
        if header.contains_key(&tensor.key) {
            return Err(Error::Weights(format!(
                "duplicate tensor key `{}` in orb360 LoRA component `{}`",
                tensor.key, comp.name
            )));
        }
        let raw = checkpoint
            .read(&comp.name, &tensor.key)
            .map_err(|e| Error::Weights(format!("read orb360 {}.{}: {e}", comp.name, tensor.key)))?;
        let start = cursor;
        cursor = cursor
            .checked_add(raw.len())
            .ok_or_else(|| Error::Weights("orb360 LoRA safetensors payload overflow".into()))?;
        header.insert(
            tensor.key.clone(),
            json!({
                "dtype": tensor.dtype.name(),
                "shape": tensor.shape,
                "data_offsets": [start, cursor],
            }),
        );
        payload.extend_from_slice(&raw);
    }

    let header_bytes = serde_json::to_vec(&header)?;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    Ok(out)
}

fn mux_silent_orbit_mp4(
    work_dir: &Path,
    width: u32,
    height: u32,
    frames_rgb: &[u8],
    frame_count: usize,
) -> Result<Vec<u8>> {
    let mp4_path = work_dir.join("orbit_loop.mp4");
    let cfg = orbit_mp4_config(&mp4_path, width, height).with_preset("ultrafast");
    let mut writer =
        Mp4StreamWriter::start(cfg).map_err(|e| Error::Kernel(format!("orbit MP4 start: {e}")))?;
    writer
        .push_rgb8_chunk(frames_rgb, frame_count)
        .map_err(|e| Error::Kernel(format!("orbit MP4 push: {e}")))?;
    let _summary = writer
        .finish()
        .map_err(|e| Error::Kernel(format!("orbit MP4 finish: {e}")))?;
    Ok(fs::read(&mp4_path)?)
}

/// Strict serde wire schema for `orbit` (`#[serde(deny_unknown_fields)]`, `cr-362`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct OrbitWireRequest {
    #[serde(default)]
    instructions: Option<Value>,
    #[serde(default)]
    prompt: Option<Value>,
    #[serde(default)]
    subject: Option<Value>,
    #[serde(default)]
    image: Option<Value>,
    #[serde(default)]
    first_frame: Option<Value>,
    #[serde(default)]
    reference: Option<Value>,
    #[serde(default)]
    subject_mention: Option<Value>,
    #[serde(default)]
    subject_name: Option<Value>,
    #[serde(default)]
    loop_mode: Option<Value>,
    #[serde(default)]
    aspect_ratio: Option<Value>,
    #[serde(default)]
    width: Option<Value>,
    #[serde(default)]
    height: Option<Value>,
    #[serde(default)]
    seed: Option<Value>,
    #[serde(default)]
    turbo: Option<Value>,
    #[serde(default)]
    orbit: Option<Value>,
    #[serde(default)]
    mode: Option<Value>,
}

pub(crate) const ORBIT_FIELDS: &[&str] = &[
    "instructions",
    "prompt",
    "subject",
    "image",
    "first_frame",
    "reference",
    "subject_mention",
    "subject_name",
    "loop_mode",
    "aspect_ratio",
    "width",
    "height",
    "seed",
    "turbo",
    "orbit",
    "mode",
];

pub(crate) fn parse_orbit_wire_request(
    payload: &Value,
    entrypoint: &str,
    staged_inputs: &StagedInputs,
) -> std::result::Result<OrbitRequest, String> {
    let normalized = if payload.is_null() {
        json!({})
    } else {
        payload.clone()
    };
    let _wire: OrbitWireRequest = serde_json::from_value(normalized.clone())
        .map_err(|e| format!("invalid orbit request: {e}"))?;
    OrbitRequest::from_payload(&normalized, entrypoint, staged_inputs)
}

impl<'de> Deserialize<'de> for OrbitRequest {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = Value::deserialize(deserializer)?;
        let normalized = if raw.is_null() { json!({}) } else { raw };
        let sanitized = strip_unconsumed_host_fields(&normalized, &[]);
        parse_orbit_wire_request(&sanitized, "orbit", &StagedInputs::empty())
            .map_err(serde::de::Error::custom)
    }
}

/// Locate and open the bound `matlowai/orb360` LoRA checkpoint from [`AppBinding`]
/// (`Invoke.sources["lora"]` or `bind.active_slots()["lora"]`), explicitly refusing when unbound.
pub(crate) fn resolve_orbit_orb360_lora_checkpoint_from_binding(
    bind: &AppBinding<'_>,
) -> Result<Arc<tensorfs::store::Checkpoint>> {
    let source_slots = bind.open_invoke_source_checkpoints()?;
    let is_orb_slot = |k: &str| {
        matches!(
            k.rsplit('.').next().unwrap_or(k),
            "lora" | "orb360" | "orb360_lora"
        )
    };
    source_slots
        .iter()
        .find(|(k, _)| is_orb_slot(k))
        .map(|(_, ck)| Arc::clone(ck))
        .or_else(|| {
            bind.active_slots()
                .find(|(k, _)| is_orb_slot(k))
                .map(|(_, ck)| Arc::clone(ck))
        })
        .ok_or_else(|| {
            Error::Config(
                "orbit GPU execution requires a bound `matlowai/orb360` LoRA (`Invoke.sources[\"lora\"]` or `loaded.slots[\"lora\"]`); refusing to silently render a non-orbit video"
                    .into(),
            )
        })
}

/// Resolve and require the `matlowai/orb360` LoRA path for live GPU orbit execution from
/// [`AppBinding`]: extracts `Invoke.sources["lora"]` (or `bind.active_slots()["lora"]`) into
/// `work_dir/orb360_lora.safetensors`, and explicitly refuses when unbound.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(crate) fn require_orbit_orb360_lora_path_from_binding(
    bind: &AppBinding<'_>,
    work_dir: &Path,
) -> Result<PathBuf> {
    let lora_ck = resolve_orbit_orb360_lora_checkpoint_from_binding(bind)?;
    let bytes = extract_orb360_lora_safetensors(&lora_ck)?;
    let out_path = work_dir.join("orb360_lora.safetensors");
    fs::write(&out_path, &bytes).map_err(|e| {
        Error::Io(io::Error::other(format!(
            "failed to write extracted orb360 LoRA safetensors {}: {e}",
            out_path.display()
        )))
    })?;
    Ok(out_path)
}

/// Convert a completed [`OrbitOutput`] into unified [`AppOutputs::Video`] preserving 100% wire
/// parity with [`write_orbit_spool_outputs`].
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn orbit_output_to_app_outputs(
    active_variant_name: String,
    out: OrbitOutput,
) -> AppOutputs {
    if out.cancelled {
        return AppOutputs::Cancelled {
            peak_vram_bytes: out.peak_vram_bytes,
        };
    }
    let orbit_meta = orbit_metadata_json();
    let mut video_fields = BTreeMap::new();
    video_fields.insert("num_frames".into(), json!(out.loop_frames));
    video_fields.insert("fps".into(), json!(24));
    video_fields.insert("has_audio".into(), json!(false));
    video_fields.insert("keyframe_interval".into(), json!(1));
    video_fields.insert("seed".into(), json!(out.seed));
    video_fields.insert("metadata".into(), orbit_meta.clone());

    let mut extra_doc_fields = BTreeMap::new();
    extra_doc_fields.insert("orbit".into(), orbit_meta["orbit"].clone());
    extra_doc_fields.insert("backdrop".into(), json!(out.backdrop.as_str()));
    extra_doc_fields.insert(
        "loop_mode".into(),
        json!(match out.loop_mode {
            OrbitLoopMode::Pinned => "pinned",
            OrbitLoopMode::Bridged => "bridged",
        }),
    );
    extra_doc_fields.insert("seam_psnr_db".into(), json!(out.seam_psnr_db));
    extra_doc_fields.insert("caption".into(), json!(out.caption));
    extra_doc_fields.insert("seed".into(), json!(out.seed));

    AppOutputs::Video {
        bytes: out.mp4_bytes,
        media_type: "video/mp4",
        width: out.width,
        height: out.height,
        model_override: Some(active_variant_name),
        video_fields,
        sidecars: Vec::new(),
        extra_doc_fields,
        peak_vram_bytes: out.peak_vram_bytes,
    }
}

/// Live CUDA GPU execution for `orbit` over an already-leased [`WarmMinimaxH3Runner`].
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_orbit_on_warm_runner<W: Write + Send + ?Sized>(
    request_id: &str,
    req: &OrbitRequest,
    checkpoints: &MinimaxH3Checkpoints,
    warm: &mut WarmMinimaxH3Runner,
    target_devices: &[i32],
    ulysses_runtime: Option<Arc<UlyssesRuntime>>,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<OrbitOutput> {
    let ((sw, sh, srgb), plan) = prepare_orbit_plan(req)?;
    let h3_req = build_orbit_h3_request(req, &plan, &srgb, sw, sh)?;
    let h3_out = execute_minimax_h3_on_warm_runner(
        request_id,
        &h3_req,
        checkpoints,
        warm,
        target_devices,
        ulysses_runtime,
        vram_budget_bytes,
        vram_cap_bytes,
        sidecar_path,
        llm_cfg,
        llm_cache,
        None,
        work_dir,
        Arc::clone(&cancel_flag),
        writer,
    )?;
    if h3_out.cancelled {
        return Ok(OrbitOutput {
            mp4_bytes: Vec::new(),
            width: h3_req.width,
            height: h3_req.height,
            loop_frames: plan.loop_frames,
            backdrop: plan.backdrop,
            loop_mode: req.loop_mode,
            seam_psnr_db: 0.0,
            caption: plan.caption,
            seed: req.seed,
            cancelled: true,
            peak_vram_bytes: h3_out.peak_vram_bytes,
        });
    }

    // Read back generated frames from the MiniMax-H3 MP4, drop duplicate seam frame (161 -> 160),
    // compute seam PSNR, and remux silent all-intra GOP=1 MP4 with exact orbit container metadata.
    let raw_mp4_path = work_dir.join("orbit_raw_h3.mp4");
    fs::write(&raw_mp4_path, &h3_out.mp4_bytes)?;
    let probe = Mp4Reader::probe(&raw_mp4_path)
        .map_err(|e| Error::Kernel(format!("orbit probe generated MP4: {e}")))?;
    let decoded = Mp4Reader::read_video_frames_rgb8(&raw_mp4_path, 0, None)
        .map_err(|e| Error::Kernel(format!("orbit read generated frames: {e}")))?;
    let frame_bytes = (probe.width as usize) * (probe.height as usize) * 3;
    let total_frames = decoded.frame_count.min(decoded.data.len() / frame_bytes.max(1));
    if total_frames < 2 {
        return Err(Error::Kernel(format!(
            "orbit expected >= 2 generated frames, got {total_frames}"
        )));
    }
    let first_frame = &decoded.data[..frame_bytes];
    let last_frame = &decoded.data[(total_frames - 1) * frame_bytes..total_frames * frame_bytes];
    let seam_psnr_db = compute_seam_psnr_db(
        first_frame,
        last_frame,
        probe.width as usize,
        probe.height as usize,
    )
    .map_err(|e| Error::Kernel(e.to_string()))?;

    let loop_frame_count = match req.loop_mode {
        OrbitLoopMode::Pinned => {
            let p = plan_pinned_loop(
                total_frames,
                first_frame,
                last_frame,
                probe.width as usize,
                probe.height as usize,
            )
            .map_err(|e| Error::Config(e.to_string()))?;
            p.keep_frames
        }
        OrbitLoopMode::Bridged => {
            let frame_slices: Vec<&[u8]> = (0..total_frames)
                .map(|i| &decoded.data[i * frame_bytes..(i + 1) * frame_bytes])
                .collect();
            let b = plan_bridged_loop(&frame_slices, probe.width as usize, probe.height as usize)
                .map_err(|e| Error::Config(e.to_string()))?;
            b.turn_frame.min(total_frames - 1).max(1)
        }
    };
    let loop_bytes = &decoded.data[..loop_frame_count * frame_bytes];

    let mux_t0 = Instant::now();
    let mp4_bytes =
        mux_silent_orbit_mp4(work_dir, probe.width, probe.height, loop_bytes, loop_frame_count)?;
    let mux_ms = mux_t0.elapsed().as_secs_f64() * 1000.0;
    send_progress_frame(writer, request_id, "muxing", 1, 1, mux_ms, 100)?;

    Ok(OrbitOutput {
        mp4_bytes,
        width: probe.width,
        height: probe.height,
        loop_frames: loop_frame_count as u32,
        backdrop: plan.backdrop,
        loop_mode: req.loop_mode,
        seam_psnr_db,
        caption: plan.caption,
        seed: req.seed,
        cancelled: false,
        peak_vram_bytes: h3_out.peak_vram_bytes,
    })
}

/// Write `orbit` silent all-intra MP4 artifact into `<spool>/video-0` and canonical
/// `result.canonical` carrying exact `{"orbit": {"degrees": 360, "direction": "cw", "loops": true}}`.
pub fn write_orbit_spool_outputs(
    invoke: &executor_api::Invoke,
    variant_name: &str,
    out: &OrbitOutput,
) -> io::Result<(ResultRef, Vec<Output>)> {
    validate_spool_dir_pub(&invoke.spool)?;
    let size_bytes = out.mp4_bytes.len() as u64;
    if invoke.max_output_bytes > 0 && size_bytes > invoke.max_output_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "orbit MP4 bytes ({size_bytes}) exceed max_output_bytes ({})",
                invoke.max_output_bytes
            ),
        ));
    }

    let asset_ref = format!("attempt:{}/video/0", invoke.request_id);
    let spool_file = invoke.spool.join("video-0");
    write_spool_file_checked_pub(&spool_file, &out.mp4_bytes)?;

    let mp4_digest = format!("sha256:{}", hex_digest(&out.mp4_bytes));
    let orbit_meta = orbit_metadata_json();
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
            "num_frames": out.loop_frames,
            "fps": 24,
            "has_audio": false,
            "keyframe_interval": 1,
            "digest": mp4_digest,
            "length": size_bytes,
            "seed": out.seed,
            "metadata": orbit_meta,
        },
        "orbit": orbit_meta["orbit"],
        "model": variant_name,
        "backdrop": out.backdrop.as_str(),
        "loop_mode": match out.loop_mode {
            OrbitLoopMode::Pinned => "pinned",
            OrbitLoopMode::Bridged => "bridged",
        },
        "seam_psnr_db": out.seam_psnr_db,
        "caption": out.caption,
        "seed": out.seed,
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
    fn orbit_detection_plan_and_h3_request_construction() {
        assert!(is_orbit_request("cozy-creator/orbit", "generate", &json!({})));
        assert!(is_orbit_request("minimax-h3", "orbit", &json!({})));
        assert!(is_orbit_request("minimax-h3", "generate", &json!({"orbit": true})));
        assert!(!is_orbit_request("minimax-h3", "generate", &json!({"prompt": "cat"})));

        // White-backdrop 32x32 subject image staged via `StagedInputs`.
        let dir = tempfile::tempdir().unwrap();
        let white_rgb = vec![250u8; 32 * 32 * 3];
        let subject_png = dir.path().join("statue.png");
        fs::write(&subject_png, sdxl::png::encode_png_rgb(&white_rgb, 32, 32).unwrap()).unwrap();
        let mut staged = StagedInputs::empty();
        staged.insert("subject", subject_png);
        let payload = json!({
            "subject": "subject",
            "subject_mention": "statue",
            "instructions": "<statue> marble finish",
            "loop_mode": "pinned",
            "seed": 123,
            // Legacy raw-path fields are ignored (never opened).
            "orb360_lora": "/etc/passwd",
            "lora_path": "/etc/passwd",
            "hidden_states_path": "/etc/passwd",
        });
        let req = OrbitRequest::from_payload(&payload, "orbit", &staged).unwrap();
        assert!(req.orb360_lora_path.is_none());
        let ((sw, sh, srgb), plan) = prepare_orbit_plan(&req).unwrap();
        assert_eq!((sw, sh), (32, 32));
        assert_eq!(plan.backdrop, OrbitBackdrop::White);
        assert!(plan.caption.contains("ORB360_CW."));
        assert_eq!(plan.generated_frames, ORBIT_GENERATED_FRAMES);
        assert_eq!(plan.loop_frames, ORBIT_LOOP_FRAMES);
        assert_eq!(
            plan.metadata_json,
            json!({"orbit": {"degrees": 360, "direction": "cw", "loops": true}})
        );

        let h3_req = build_orbit_h3_request(&req, &plan, &srgb, sw, sh).unwrap();
        assert_eq!(h3_req.num_frames, ORBIT_GENERATED_FRAMES);
        assert_eq!(
            h3_req.references.len(),
            1,
            "orbit MUST pass subject as <Picture 1> reference so MiniMax-H3 runs Ref2VA (not FL2VA)"
        );
        assert_eq!(h3_req.target_trunk(), minimax_h3::MinimaxH3Variant::Ref2va);
        assert_eq!(h3_req.qwen3vl_mode(), crate::llm_client::Qwen3VlMode::Ref2va);
        assert!(h3_req.first_frame.is_some());
        assert!(h3_req.last_frame.is_some());
        assert!(h3_req.effective_prompt.contains("ORB360_CW."));

        // Unstaged raw path fails with `input_not_staged`.
        let mut raw_req = OrbitRequest::from_payload(
            &json!({"subject": "/etc/passwd"}),
            "orbit",
            &StagedInputs::empty(),
        )
        .unwrap();
        let err = raw_req.resolve_inputs(&StagedInputs::empty()).unwrap_err();
        assert_eq!(err.code(), executor_api::INPUT_NOT_STAGED_CODE);

        // Missing subject must be refused loudly.
        assert!(OrbitRequest::from_payload(&json!({}), "orbit", &StagedInputs::empty()).is_err());
    }

    #[test]
    fn orbit_accepts_calcifer_instructions_references_and_extracts_orb360_lora_checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        let white_rgb = vec![245u8; 16 * 16 * 3];
        let hero_png = dir.path().join("hero.png");
        fs::write(&hero_png, sdxl::png::encode_png_rgb(&white_rgb, 16, 16).unwrap()).unwrap();
        let mut staged = StagedInputs::empty();
        staged.insert("instructions.references.0.file", hero_png.clone());
        let payload = json!({
            "instructions": {
                "text": "Smooth studio turn around <hero>",
                "references": [{
                    "key": "hero",
                    "type": "image",
                    "file": "instructions.references.0.file"
                }]
            },
            "seed": 77
        });
        let req = OrbitRequest::from_payload(&payload, "orbit", &staged).unwrap();
        assert_eq!(req.subject_mention, "hero");
        assert_eq!(req.instructions, "Smooth studio turn around <hero>");
        let ((sw, sh, _), plan) = prepare_orbit_plan(&req).unwrap();
        assert_eq!((sw, sh), (16, 16));
        assert!(plan.caption.contains("ORB360_CW."));

        // Extract synthetic TensorFS `orb360` LoRA checkpoint into valid safetensors bytes.
        let store = tensorfs::store::Store::open(dir.path()).unwrap();
        let raw_a = vec![0u8; 8 * 4]; // [4, 2] f32
        let ref_a = store.put_bytes(&raw_a).unwrap();
        let header = tensorfs::format::Header::new(
            vec![ref_a],
            None,
            vec![tensorfs::format::Component {
                name: "lora".into(),
                class: tensorfs::format::ClassRef::new("cozy", "0", "lora"),
                config: tensorfs::format::Config::new(),
                tensors: vec![tensorfs::format::Tensor {
                    key: "orb360.blocks.0.attn.to_q.lora_A.weight".into(),
                    dtype: tensorfs::format::Dtype::F32,
                    shape: vec![4, 2],
                    body: tensorfs::format::Body::Data(tensorfs::format::Location {
                        chunk: 0,
                        offset: 0,
                        length: raw_a.len() as u64,
                    }),
                }],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&header_ref).unwrap();

        let st_bytes = extract_orb360_lora_safetensors(&ck).unwrap();
        let header_len = u64::from_le_bytes(st_bytes[..8].try_into().unwrap()) as usize;
        let st_header: Value = serde_json::from_slice(&st_bytes[8..8 + header_len]).unwrap();
        assert_eq!(
            st_header["orb360.blocks.0.attn.to_q.lora_A.weight"]["shape"],
            json!([4, 2])
        );
        assert_eq!(st_bytes.len(), 8 + header_len + raw_a.len());

        // Map-shaped `references` with `"image"` and array-shaped with `"id"` (P2-3).
        let mut map_staged = StagedInputs::empty();
        map_staged.insert("instructions.references.bust.file", hero_png.clone());
        let map_payload = json!({
            "instructions": {
                "text": "Turn around <bust>",
                "references": {
                    "bust": {
                        "type": "image",
                        "image": "instructions.references.bust.file"
                    }
                }
            }
        });
        let map_req = OrbitRequest::from_payload(&map_payload, "orbit", &map_staged).unwrap();
        assert_eq!(map_req.subject_mention, "bust");

        let mut id_staged = StagedInputs::empty();
        id_staged.insert("instructions.references.0.file", hero_png);
        let id_payload = json!({
            "instructions": {
                "text": "Turn around <vase>",
                "references": [{
                    "id": "vase",
                    "type": "image",
                    "file": "instructions.references.0.file"
                }]
            }
        });
        let id_req = OrbitRequest::from_payload(&id_payload, "orbit", &id_staged).unwrap();
        assert_eq!(id_req.subject_mention, "vase");

        // Duplicate tensor key in orb360 checkpoint is rejected loudly at header construction (P2-3).
        let dup_ref = store.put_bytes(&raw_a).unwrap();
        let dup_hdr = tensorfs::format::Header::new(
            vec![dup_ref],
            None,
            vec![tensorfs::format::Component {
                name: "lora".into(),
                class: tensorfs::format::ClassRef::new("cozy", "0", "lora"),
                config: tensorfs::format::Config::new(),
                tensors: vec![
                    tensorfs::format::Tensor {
                        key: "orb360.dup.weight".into(),
                        dtype: tensorfs::format::Dtype::F32,
                        shape: vec![4, 2],
                        body: tensorfs::format::Body::Data(tensorfs::format::Location {
                            chunk: 0,
                            offset: 0,
                            length: raw_a.len() as u64,
                        }),
                    },
                    tensorfs::format::Tensor {
                        key: "orb360.dup.weight".into(),
                        dtype: tensorfs::format::Dtype::F32,
                        shape: vec![4, 2],
                        body: tensorfs::format::Body::Data(tensorfs::format::Location {
                            chunk: 0,
                            offset: 0,
                            length: raw_a.len() as u64,
                        }),
                    },
                ],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        );
        assert!(dup_hdr.is_err());
    }
}
