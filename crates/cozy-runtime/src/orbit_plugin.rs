//! Strassen v1 [`ModelPlugin`] implementation for **Orbit** (`_/orbit` / `orb360`, `cr-409` Wave 4).
//!
//! Orchestrates `minimax-h3` (`matlowai/orb360@0.1.1` LoRA + MiniMax-H3 `Ref2va` video DiT, zero
//! new model weights):
//! - Classifies subject backdrop (`White` / `Black` / `Scene`) via [`minimax_h3::orbit::plan_orbit_turn`].
//! - Plans exact 4-milestone 6-section `ORB360_CW.` prompt and 161->160 loop schedule.
//! - Delegates video generation via [`OrbitHostBridge`] (backed by `WarmMinimaxH3Runner` in live
//!   GPU runs, or injectable in tests) with pinned first/last frame (`OrbitLoopMode::Pinned`) or
//!   bridged seam pass (`OrbitLoopMode::Bridged`).
//! - Computes `seam_psnr_db` via [`minimax_h3::orbit::compute_seam_psnr_db`], trims duplicate seam
//!   frame (`161 -> 160`), and muxes silent all-intra (`GOP = 1`) 24 fps BT.709 MP4 via
//!   [`minimax_h3::orbit::orbit_mp4_config`] carrying exact
//!   `{"orbit": {"degrees": 360, "direction": "cw", "loops": true}}` metadata.

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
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

use cozy_model_catalog::models::orbit::{OrbitInput, OrbitInputFields, SPEC as ORBIT_SPEC};
use cozy_plugin_spec::{
    InputFieldSpec, MediaKind, ModelInputs, ModelOutput, ModelSpec, StagedInputs as PluginStagedInputs,
    StagedMedia,
};
use minimax_h3::orbit::{
    ORBIT_GENERATED_FRAMES, ORBIT_LOOP_FRAMES, ORBIT_LORA_REF, OrbitBackdrop, OrbitLoopMode,
    OrbitOrchestrationPlan, compute_seam_psnr_db, orbit_metadata_json, orbit_mp4_config,
    plan_bridged_loop, plan_orbit_turn, plan_pinned_loop,
};
use minimax_h3::ref2va::within_ratio;
use minimax_h3::{
    CanvasSize, H3_CANVAS_MULTIPLE, H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH, resolve_canvas_size,
};
use serde::Deserialize;
use serde_json::{Value, json};
use strassen::engine::Engine;
use strassen::plan::{DryRunTape, DynamicBound, TapeOp};
use strassen::tensor::DType;
use strassen::{Error, Result};
use strassen_media::image::decode_image_file_rgb;
use strassen_media::mux::{Mp4Reader, Mp4StreamWriter};
use strassen_model::{
    ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation, Result as ModelResult,
    RunCtx as PluginRunCtx, WeightSlots,
};

#[cfg(feature = "cuda")]
use crate::llm_client::{LlmClientConfig, SharedLlmClientCache};
use crate::media_io::{ImageInputSource, StagedInputError, StagedInputs};
use crate::minimax_h3_app::{MinimaxH3Request, fit_cover_center_crop_rgb8};
#[cfg(feature = "cuda")]
use crate::minimax_h3_app::{
    MinimaxH3App, MinimaxH3AppRequest, MinimaxH3Checkpoints, WarmMinimaxH3Runner,
    execute_minimax_h3_on_warm_runner, select_minimax_h3_checkpoints_from_binding,
};
use crate::model_app::{AppBinding, AppOutputs, strip_unconsumed_host_fields};
#[cfg(feature = "cuda")]
use crate::model_app::{LoadCtx, ModelApp, RunCtx as HostRunCtx, Runner, WarmModelAppRunner};
#[cfg(feature = "cuda")]
use crate::server::send_progress_frame;
#[cfg(feature = "cuda")]
use crate::ulysses_runtime::UlyssesRuntime;
#[cfg(feature = "cuda")]
use crate::warm_cache::{ConstructionWarmCache, WarmRunner};

/// Resource key in [`WeightSlots`] carrying an injectable [`OrbitHostBridge`] for
/// [`OrbitPlugin`].
pub const ORBIT_HOST_BRIDGE_RESOURCE_KEY: &str = "orbit_host_bridge";

/// Decoded RGB8 subject image tuple `(width, height, rgb_bytes)`.
pub type DecodedRgb8 = (u32, u32, Vec<u8>);

// ============================================================================
// Typed Wire Input Contract (flattening cozy-model-catalog::models::orbit)
// ============================================================================

/// Wire input contract for `orbit/orbit` (flattens catalog [`OrbitInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "orbit",
    summary = "The first picture the instructions mention, seen from all the way round: one clockwise camera turn around it, frozen in time, that loops."
)]
pub struct OrbitInputs {
    #[cozy(flatten)]
    pub catalog: OrbitInput,
    #[cozy(
        staged_media(image),
        alias = "image",
        alias = "first_frame",
        alias = "reference"
    )]
    pub subject: Option<StagedMedia>,
    #[cozy(alias = "subject_name")]
    pub subject_mention: Option<String>,
    pub loop_mode: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub turbo: Option<bool>,
    pub orbit: Option<bool>,
    pub mode: Option<String>,
}

/// Detect whether an incoming request targets the `orbit` (`orb360`) turntable orchestrator.
pub fn is_orbit_request(application: &str, entrypoint: &str, payload: &Value) -> bool {
    if application.to_ascii_lowercase().contains("orbit") {
        return true;
    }
    let ep = entrypoint.trim().to_ascii_lowercase();
    if matches!(ep.as_str(), "orbit" | "orb360" | "turntable" | "turn") || ep.contains("orbit") {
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
/// onto H3's `32`-pixel grid (`short edge 768`, `max pixels 768 * 1344`).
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

/// Build a Stage-1 [`DryRunTape`] describing Orbit's orchestration + frame loop trim + all-intra
/// MP4 mux memory envelope (`cr-415`, zero hand-rolled VRAM formulas).
pub fn build_orbit_dry_run_tape(width: u32, height: u32, loop_mode: OrbitLoopMode) -> DryRunTape {
    let w = width.max(64) as usize;
    let h = height.max(64) as usize;
    let frames = ORBIT_GENERATED_FRAMES as usize;
    let loop_frames = ORBIT_LOOP_FRAMES as usize;
    let mut tape = DryRunTape::new("orbit");
    tape.record_op(TapeOp::new(
        "orbit.classify_backdrop",
        vec![vec![1, h, w, 3]],
        vec![vec![1, 3]],
        DType::F32,
    ));
    let mut gen_op = TapeOp::new(
        "orbit.delegate_minimax_h3_ref2va",
        vec![vec![1, h, w, 3]],
        vec![vec![frames, h, w, 3]],
        DType::Bf16,
    );
    if loop_mode == OrbitLoopMode::Bridged {
        let seam_bytes = (frames as u64)
            .saturating_mul(h as u64)
            .saturating_mul(w as u64)
            .saturating_mul(3);
        gen_op = gen_op.with_dynamic_bound(DynamicBound::RegimeTransition {
            regime_name: "orbit_bridged_seam".into(),
            transition_step: 0,
            worst_case_batch: 1,
            extra_bytes: seam_bytes,
        });
    }
    tape.record_op(gen_op);
    tape.record_op(TapeOp::new(
        "orbit.trim_and_mux_mp4",
        vec![vec![loop_frames, h, w, 3]],
        vec![vec![loop_frames, h, w, 3]],
        DType::Bf16,
    ));
    tape
}

// ============================================================================
// Host Bridge for Delegated MiniMax-H3 Generation
// ============================================================================

/// Raw video frames produced by the delegated MiniMax-H3 Ref2VA + ORB360 pass.
#[derive(Debug, Clone)]
pub struct GeneratedOrbitFrames {
    pub width: u32,
    pub height: u32,
    pub frames_rgb: Vec<u8>,
    pub frame_count: usize,
    pub peak_vram_bytes: u64,
    pub model_override: Option<String>,
}

/// Host-supplied frame generation callback allowing [`OrbitPlugin`] to execute live MiniMax-H3
/// passes via `PluginHost` while keeping `OrbitPlugin` cleanly testable offline.
pub type OrbitGenerateFn = dyn Fn(
        &OrbitRequest,
        &OrbitOrchestrationPlan,
        &[u8],
        u32,
        u32,
        &Path,
    ) -> ModelResult<GeneratedOrbitFrames>
    + Send
    + Sync;

/// Injectable resource carrying the host MiniMax-H3 frame generator for [`OrbitPlugin`].
pub struct OrbitHostBridge {
    generate: Box<OrbitGenerateFn>,
}

impl OrbitHostBridge {
    pub fn new<F>(f: F) -> Self
    where
        F: Fn(
                &OrbitRequest,
                &OrbitOrchestrationPlan,
                &[u8],
                u32,
                u32,
                &Path,
            ) -> ModelResult<GeneratedOrbitFrames>
            + Send
            + Sync
            + 'static,
    {
        Self {
            generate: Box::new(f),
        }
    }

    pub fn generate(
        &self,
        req: &OrbitRequest,
        plan: &OrbitOrchestrationPlan,
        subject_rgb: &[u8],
        subject_w: u32,
        subject_h: u32,
        work_dir: &Path,
    ) -> ModelResult<GeneratedOrbitFrames> {
        (self.generate)(req, plan, subject_rgb, subject_w, subject_h, work_dir)
    }
}

// ============================================================================
// OrbitRequest & Shared Helpers (used by OrbitPlugin + minimax_h3_app compat)
// ============================================================================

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
        build_orbit_summary_features(
            self.width,
            self.height,
            self.seed,
            self.turbo,
            self.loop_mode,
            self.aspect_ratio.as_deref(),
        )
    }
}

fn build_orbit_summary_features(
    width: u32,
    height: u32,
    seed: u64,
    turbo: bool,
    loop_mode: OrbitLoopMode,
    aspect_ratio: Option<&str>,
) -> BTreeMap<String, Value> {
    let mut f = BTreeMap::new();
    f.insert("mode".into(), Value::from("orbit"));
    f.insert("width".into(), Value::from(width));
    f.insert("height".into(), Value::from(height));
    f.insert("generated_frames".into(), Value::from(ORBIT_GENERATED_FRAMES));
    f.insert("loop_frames".into(), Value::from(ORBIT_LOOP_FRAMES));
    f.insert("seed".into(), Value::from(seed));
    f.insert("turbo".into(), Value::from(turbo));
    f.insert("lora_ref".into(), Value::from(ORBIT_LORA_REF));
    f.insert(
        "loop_mode".into(),
        Value::from(match loop_mode {
            OrbitLoopMode::Pinned => "pinned",
            OrbitLoopMode::Bridged => "bridged",
        }),
    );
    if let Some(ar) = aspect_ratio {
        f.insert("aspect_ratio".into(), json!(ar));
    }
    f.insert("orbit".into(), orbit_metadata_json()["orbit"].clone());
    f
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

/// Decode subject image and produce the exact [`OrbitOrchestrationPlan`].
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

/// Serialize an `orb360` LoRA TensorFS checkpoint into standard safetensors bytes.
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

fn trim_frames_and_mux_orbit_loop(
    work_dir: &Path,
    width: u32,
    height: u32,
    frames_rgb: &[u8],
    total_frames_hint: usize,
    loop_mode: OrbitLoopMode,
) -> Result<(Vec<u8>, usize, f64)> {
    let frame_bytes = (width as usize) * (height as usize) * 3;
    let total_frames = total_frames_hint.min(frames_rgb.len() / frame_bytes.max(1));
    if total_frames < 2 {
        return Err(Error::Kernel(format!(
            "orbit expected >= 2 generated frames, got {total_frames}"
        )));
    }
    let first_frame = &frames_rgb[..frame_bytes];
    let last_frame = &frames_rgb[(total_frames - 1) * frame_bytes..total_frames * frame_bytes];
    let seam_psnr_db =
        compute_seam_psnr_db(first_frame, last_frame, width as usize, height as usize)
            .map_err(|e| Error::Kernel(e.to_string()))?;

    let loop_frame_count = match loop_mode {
        OrbitLoopMode::Pinned => {
            let p = plan_pinned_loop(
                total_frames,
                first_frame,
                last_frame,
                width as usize,
                height as usize,
            )
            .map_err(|e| Error::Config(e.to_string()))?;
            p.keep_frames
        }
        OrbitLoopMode::Bridged => {
            let frame_slices: Vec<&[u8]> = (0..total_frames)
                .map(|i| &frames_rgb[i * frame_bytes..(i + 1) * frame_bytes])
                .collect();
            let b = plan_bridged_loop(&frame_slices, width as usize, height as usize)
                .map_err(|e| Error::Config(e.to_string()))?;
            b.turn_frame.min(total_frames - 1).max(1)
        }
    };
    let loop_bytes = &frames_rgb[..loop_frame_count * frame_bytes];
    let mp4_bytes = mux_silent_orbit_mp4(work_dir, width, height, loop_bytes, loop_frame_count)?;
    Ok((mp4_bytes, loop_frame_count, seam_psnr_db))
}

/// Decode an MP4 generated by MiniMax-H3 into contiguous RGB8 frames.
#[cfg(any(test, feature = "cuda"))]
pub(crate) fn decode_h3_mp4_frames(
    work_dir: &Path,
    raw_mp4_bytes: &[u8],
) -> Result<(u32, u32, Vec<u8>, usize)> {
    let raw_mp4_path = work_dir.join("orbit_raw_h3.mp4");
    fs::write(&raw_mp4_path, raw_mp4_bytes)?;
    let probe = Mp4Reader::probe(&raw_mp4_path)
        .map_err(|e| Error::Kernel(format!("orbit probe generated MP4: {e}")))?;
    let decoded = Mp4Reader::read_video_frames_rgb8(&raw_mp4_path, 0, None)
        .map_err(|e| Error::Kernel(format!("orbit read generated frames: {e}")))?;
    Ok((probe.width, probe.height, decoded.data, decoded.frame_count))
}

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

/// Locate and open the bound `matlowai/orb360` LoRA checkpoint from [`AppBinding`].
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
/// [`AppBinding`].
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

/// Convert a completed [`OrbitOutput`] into unified [`AppOutputs::Video`].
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

    let (w, h, frames_rgb, frame_count) = decode_h3_mp4_frames(work_dir, &h3_out.mp4_bytes)?;
    let mux_t0 = Instant::now();
    let (mp4_bytes, loop_frame_count, seam_psnr_db) = trim_frames_and_mux_orbit_loop(
        work_dir,
        w,
        h,
        &frames_rgb,
        frame_count,
        req.loop_mode,
    )?;
    let mux_ms = mux_t0.elapsed().as_secs_f64() * 1000.0;
    send_progress_frame(writer, request_id, "muxing", 1, 1, mux_ms, 100)?;

    Ok(OrbitOutput {
        mp4_bytes,
        width: w,
        height: h,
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

// ============================================================================
// Strassen v1 ModelSession & ModelPlugin (`OrbitSession`, `OrbitPlugin`)
// ============================================================================

#[derive(Debug, Clone)]
struct NormalizedOrbitRequest {
    subject: StagedMedia,
    subject_mention: String,
    instructions: String,
    loop_mode: OrbitLoopMode,
    width: u32,
    height: u32,
    explicit_dimensions: bool,
    seed: u64,
    turbo: bool,
    aspect_ratio: Option<String>,
}

fn normalize_orbit_inputs(inputs: OrbitInputs) -> ModelResult<NormalizedOrbitRequest> {
    let OrbitInputsFields {
        catalog,
        subject,
        subject_mention,
        loop_mode,
        width: explicit_w,
        height: explicit_h,
        turbo,
        orbit: _orbit,
        mode: _mode,
    } = inputs.into_fields();
    let OrbitInputFields {
        instructions: prompt_input,
        aspect_ratio,
        seed,
    } = catalog.into_fields();

    let instructions_text = prompt_input.text;
    let mut prompt_refs = prompt_input.references.into_iter();
    let (subject_media, default_mention) = if let Some(s) = subject {
        (s, None)
    } else if let Some(r) = prompt_refs.find(|r| r.media.kind() != Some(MediaKind::Video) && r.media.kind() != Some(MediaKind::Audio)) {
        (r.media, Some(r.name))
    } else {
        return Err(ModelError::InvalidInput(
            "orbit requires a subject image (`subject`, `image`, `first_frame`, `reference`, or `instructions.references`)"
                .into(),
        ));
    };

    let mention = subject_mention
        .as_deref()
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

    let resolved_loop_mode = match loop_mode.as_deref().map(str::trim) {
        None | Some("") | Some("pinned") => OrbitLoopMode::Pinned,
        Some("bridged") => OrbitLoopMode::Bridged,
        Some(other) => {
            return Err(ModelError::InvalidInput(format!(
                "unsupported orbit `loop_mode` {other:?} (expected `pinned` or `bridged`)"
            )));
        }
    };

    let aspect_ratio_str = aspect_ratio.as_ref().map(|a| a.as_str().to_owned());
    let (default_w, default_h) = match aspect_ratio_str.as_deref() {
        Some(ar) => {
            let (aw, ah) = strassen_media::aspect::parse_aspect_pair(ar)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            let canvas = resolve_canvas_size(aw, ah)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            (canvas.width, canvas.height)
        }
        None => (H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT),
    };

    let explicit_dimensions =
        explicit_w.is_some() || explicit_h.is_some() || aspect_ratio_str.is_some();
    let (width, height) = if explicit_w.is_some() || explicit_h.is_some() {
        let req_w = u64::from(explicit_w.unwrap_or(default_w));
        let req_h = u64::from(explicit_h.unwrap_or(default_h));
        if req_w == 0 || req_h == 0 {
            return Err(ModelError::InvalidInput(
                "`width` and `height` must be positive integers".into(),
            ));
        }
        let rule = strassen_media::fit::SizeRule::new(H3_CANVAS_MULTIPLE, 64, 4096);
        let (w, h, _warn) = rule.snap_explicit_size(req_w, req_h);
        (w, h)
    } else {
        (default_w, default_h)
    };

    Ok(NormalizedOrbitRequest {
        subject: subject_media,
        subject_mention: mention,
        instructions: instructions_text,
        loop_mode: resolved_loop_mode,
        width,
        height,
        explicit_dimensions,
        seed: seed.unwrap_or(42),
        turbo: turbo.unwrap_or(true),
        aspect_ratio: aspect_ratio_str,
    })
}

/// Stateless warm session for [`OrbitPlugin`] (delegates GPU residency to MiniMax-H3).
pub struct OrbitSession {
    engine: Arc<Engine>,
}

impl ModelSession for OrbitSession {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn supports_host_ram_demotion(&self) -> bool {
        true
    }

    fn release_scratch(&mut self) {
        self.engine.release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Strassen v1 [`ModelPlugin`] for **Orbit** (`_/orbit`).
#[derive(Debug, Default)]
pub struct OrbitPlugin;

impl OrbitPlugin {
    pub fn new() -> Self {
        Self
    }

    fn execute_normalized_with<F>(
        &self,
        ctx: &mut PluginRunCtx<'_>,
        req: NormalizedOrbitRequest,
        generator: F,
    ) -> ModelResult<ModelOutput>
    where
        F: FnOnce(
            &OrbitRequest,
            &OrbitOrchestrationPlan,
            &[u8],
            u32,
            u32,
            &Path,
        ) -> ModelResult<GeneratedOrbitFrames>,
    {
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        let subject_path = req
            .subject
            .resolved()
            .and_then(|r| r.path())
            .ok_or_else(|| {
                ModelError::InvalidInput(format!(
                    "orbit subject `{}` is not resolved to a local file",
                    req.subject.id()
                ))
            })?
            .to_path_buf();
        let (sw, sh, srgb) = decode_image_file_rgb(&subject_path)
            .map_err(|e| ModelError::InvalidInput(format!("orbit subject decode failed: {e}")))?;

        let plan = plan_orbit_turn(
            &req.subject_mention,
            &req.instructions,
            &srgb,
            sw as usize,
            sh as usize,
            req.loop_mode,
        )
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;

        let (target_w, target_h) = if req.explicit_dimensions {
            (req.width, req.height)
        } else {
            let canvas = resolve_orbit_subject_canvas(sw, sh);
            (canvas.width, canvas.height)
        };

        if ctx.tap_enabled() {
            let rgb_f32: Vec<f32> = srgb.iter().map(|&v| f32::from(v) / 255.0).collect();
            ctx.tap_f32(
                "orbit.subject",
                None,
                vec![sh as usize, sw as usize, 3],
                &rgb_f32,
            );
        }

        struct LocalTempDir(PathBuf);
        impl Drop for LocalTempDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let owned_temp = if ctx.work_dir().is_none() {
            static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let seq = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "cozy-orbit-{}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).map_err(|e| ModelError::Execution(e.to_string()))?;
            Some(LocalTempDir(dir))
        } else {
            None
        };
        let work_dir: PathBuf = ctx
            .work_dir()
            .map(Path::to_path_buf)
            .or_else(|| owned_temp.as_ref().map(|d| d.0.clone()))
            .expect("work_dir initialized above");

        let orbit_req = OrbitRequest {
            subject: ImageInputSource::Staged(subject_path),
            subject_mention: req.subject_mention,
            instructions: req.instructions,
            loop_mode: req.loop_mode,
            width: target_w,
            height: target_h,
            explicit_dimensions: req.explicit_dimensions,
            seed: req.seed,
            turbo: req.turbo,
            orb360_lora_path: None,
            aspect_ratio: req.aspect_ratio,
        };

        ctx.set_stage("denoising");
        let generated = generator(&orbit_req, &plan, &srgb, sw, sh, &work_dir)?;
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        ctx.set_stage("muxing");
        let (mp4_bytes, loop_frame_count, seam_psnr_db) = trim_frames_and_mux_orbit_loop(
            &work_dir,
            generated.width,
            generated.height,
            &generated.frames_rgb,
            generated.frame_count,
            req.loop_mode,
        )?;
        ctx.progress(1, 1);

        if ctx.tap_enabled() {
            ctx.tap_f32("orbit.seam_psnr", None, vec![1], &[seam_psnr_db as f32]);
        }

        let artifact = ctx.emit_video(
            mp4_bytes,
            "video/mp4",
            generated.width,
            generated.height,
            24.0,
            loop_frame_count as u32,
            false,
            Some(req.seed),
            Some(plan.caption.clone()),
        )?;

        let orbit_meta = orbit_metadata_json();
        {
            let meta = ctx.run_meta_mut();
            meta.width = generated.width;
            meta.height = generated.height;
            meta.seed = req.seed;
            meta.peak_vram_bytes = generated.peak_vram_bytes;
            meta.model_override = generated.model_override;
            meta.video_fields
                .insert("num_frames".into(), json!(loop_frame_count as u32));
            meta.video_fields.insert("fps".into(), json!(24));
            meta.video_fields.insert("has_audio".into(), json!(false));
            meta.video_fields
                .insert("keyframe_interval".into(), json!(1));
            meta.video_fields.insert("seed".into(), json!(req.seed));
            meta.video_fields
                .insert("metadata".into(), orbit_meta.clone());

            meta.extra_doc_fields
                .insert("orbit".into(), orbit_meta["orbit"].clone());
            meta.extra_doc_fields
                .insert("backdrop".into(), json!(plan.backdrop.as_str()));
            meta.extra_doc_fields.insert(
                "loop_mode".into(),
                json!(match req.loop_mode {
                    OrbitLoopMode::Pinned => "pinned",
                    OrbitLoopMode::Bridged => "bridged",
                }),
            );
            meta.extra_doc_fields
                .insert("seam_psnr_db".into(), json!(seam_psnr_db));
            meta.extra_doc_fields
                .insert("caption".into(), json!(plan.caption));
            meta.extra_doc_fields.insert("seed".into(), json!(req.seed));
        }

        Ok(ModelOutput::Video(artifact))
    }

    fn execute_normalized(
        &self,
        ctx: &mut PluginRunCtx<'_>,
        req: NormalizedOrbitRequest,
    ) -> ModelResult<ModelOutput> {
        let bridge = ctx
            .weights()
            .resource::<OrbitHostBridge>(ORBIT_HOST_BRIDGE_RESOURCE_KEY)
            .ok_or_else(|| {
                ModelError::Strassen(Error::Unsupported(
                    "orbit requires an attached MiniMax-H3 host bridge (CUDA runtime)".into(),
                ))
            })?;
        self.execute_normalized_with(ctx, req, |orbit_req, plan, srgb, sw, sh, work_dir| {
            bridge.generate(orbit_req, plan, srgb, sw, sh, work_dir)
        })
    }

    /// Execute a prepared Orbit invocation with a caller-supplied borrowed frame generator
    /// (used by [`execute_orbit_prepared`] on live CUDA runs).
    #[cfg(feature = "cuda")]
    pub(crate) fn run_prepared_with_generator<F>(
        &self,
        ctx: &mut PluginRunCtx<'_>,
        prepared: PreparedInvocation,
        generator: F,
    ) -> ModelResult<ModelOutput>
    where
        F: FnOnce(
            &OrbitRequest,
            &OrbitOrchestrationPlan,
            &[u8],
            u32,
            u32,
            &Path,
        ) -> ModelResult<GeneratedOrbitFrames>,
    {
        let req = prepared
            .request
            .downcast::<NormalizedOrbitRequest>()
            .map_err(|_| {
                ModelError::InvalidInput("mismatched prepared inputs type for orbit".into())
            })?;
        self.execute_normalized_with(ctx, *req, generator)
    }
}

#[cfg(feature = "cuda")]
struct OrbitPlaceholderRunner;

#[cfg(feature = "cuda")]
impl Runner for OrbitPlaceholderRunner {
    fn engines(&self) -> Vec<Arc<Engine>> {
        Vec::new()
    }

    fn supports_host_ram_demotion(&self) -> bool {
        false
    }

    fn release_scratch(&mut self) {}

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

/// Live CUDA GPU execution bridge for [`OrbitPlugin`] invoked from `PluginHost::execute_prepared`.
///
/// Leases the warm [`WarmMinimaxH3Runner`] from `warm_cache` (reusing the exact same warm
/// MiniMax-H3 Ref2VA weights across `minimax-h3` and `orbit` invocations), extracts
/// `matlowai/orb360` LoRA from `bind`, and executes [`OrbitPlugin::run_prepared_with_generator`].
#[cfg(feature = "cuda")]
pub(crate) fn execute_orbit_prepared(
    bind: &AppBinding<'_>,
    warm_cache: &ConstructionWarmCache,
    invocation: PreparedInvocation,
    load_ctx: &LoadCtx<'_>,
    run_ctx: &mut HostRunCtx<'_>,
) -> Result<(
    ModelOutput,
    Vec<strassen_model::EmittedImage>,
    Vec<strassen_model::EmittedVideo>,
    strassen_model::RunArtifactMeta,
    bool,
)> {
    let policies = run_ctx.policies().clone();
    let target_devices = run_ctx.target_devices();
    let effective_devices: Vec<i32> = if target_devices.is_empty() {
        vec![policies.device]
    } else {
        target_devices.to_vec()
    };
    let llm_cfg = run_ctx
        .llm_cfg()
        .ok_or_else(|| Error::Config("orbit RunCtx missing llm_cfg".into()))?
        .clone();
    let llm_cache = run_ctx.llm_cache();
    let ulysses = run_ctx.ulysses_runtime();
    let work_dir = run_ctx.create_work_dir()?;
    let request_id = run_ctx.request_id().to_owned();
    let cancel_flag = run_ctx.cancel_token();
    let fallback_variant = bind.variant_name.to_owned();

    let checkpoints =
        select_minimax_h3_checkpoints_from_binding(bind, minimax_h3::MinimaxH3Variant::Ref2va);
    let orb360_lora_path = require_orbit_orb360_lora_path_from_binding(bind, work_dir.path())?;
    let active_variant = crate::server::minimax_h3_active_variant_name_pub(
        &fallback_variant,
        minimax_h3::MinimaxH3Variant::Ref2va,
    );

    // Build the exact same `WarmRunnerKey` as `MinimaxH3App` for `Orbit` (Ref2VA trunk).
    let dummy_key_req = MinimaxH3AppRequest::Orbit(Box::new(OrbitRequest {
        subject: ImageInputSource::Ref {
            field: "subject".into(),
            value: String::new(),
        },
        subject_mention: "subject".into(),
        instructions: String::new(),
        loop_mode: OrbitLoopMode::Pinned,
        width: H3_DEFAULT_WIDTH,
        height: H3_DEFAULT_HEIGHT,
        explicit_dimensions: false,
        seed: 42,
        turbo: true,
        orb360_lora_path: None,
        aspect_ratio: None,
    }));
    let warm_key = MinimaxH3App::key(bind, &dummy_key_req, load_ctx);
    let mut h3_lease = warm_cache.acquire_typed_lease(
        warm_key.clone(),
        |r| {
            let WarmRunner::ModelApp(boxed) = r;
            let any_box: Box<dyn Any + Send> = boxed.0.into_any();
            match any_box.downcast::<WarmMinimaxH3Runner>() {
                Ok(runner) => Ok(*runner),
                Err(other) => {
                    drop(other);
                    Err(WarmRunner::ModelApp(Box::new(WarmModelAppRunner(Box::new(
                        OrbitPlaceholderRunner,
                    )))))
                }
            }
        },
        |runner| WarmRunner::ModelApp(Box::new(WarmModelAppRunner(Box::new(runner)))),
        |ev_dev| {
            let _ = crate::gpu_residency::reclaim_after_eviction(ev_dev);
        },
        || MinimaxH3App::load(bind, &warm_key, load_ctx),
    )?;

    let engine = Engine::cpu(strassen::SmArch::Sm90);
    let step_ctx = strassen::ctx::StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024)?;
    let empty_weights = WeightSlots::new();
    let fallback_te = strassen_model::NullTextEncoder;
    let empty_staged = PluginStagedInputs::new();
    let mut noop_sink = strassen_model::NoopProgressSink;
    let taps_enabled = std::env::var_os("COZY_ORACLE_TAPS")
        .is_some_and(|v| !v.is_empty() && v != "0" && v != "false");
    let mut plugin_ctx = PluginRunCtx::new(
        engine,
        step_ctx,
        &empty_weights,
        &fallback_te,
        &empty_staged,
        &mut noop_sink,
        strassen_model::TapRecorder::new(taps_enabled),
        None,
        Arc::clone(&cancel_flag),
    )
    .with_work_dir(work_dir.path());

    let mux_t0 = Instant::now();
    let mut was_cancelled = false;
    let run_res = OrbitPlugin::new().run_prepared_with_generator(
        &mut plugin_ctx,
        invocation,
        |orbit_req, plan, srgb, sw, sh, wd| {
            let mut req_with_lora = orbit_req.clone();
            req_with_lora.orb360_lora_path = Some(orb360_lora_path.clone());
            let h3_req = build_orbit_h3_request(&req_with_lora, plan, srgb, sw, sh)?;
            let h3_out = execute_minimax_h3_on_warm_runner(
                &request_id,
                &h3_req,
                &checkpoints,
                &mut *h3_lease,
                &effective_devices,
                ulysses.clone(),
                policies.vram_budget_bytes,
                policies.vram_cap_bytes,
                &policies.sidecar_path,
                &llm_cfg,
                llm_cache,
                None,
                wd,
                Arc::clone(&cancel_flag),
                run_ctx.writer_mut(),
            )?;
            if h3_out.cancelled {
                was_cancelled = true;
                return Err(ModelError::Cancelled);
            }
            let (w, h, frames_rgb, frame_count) = decode_h3_mp4_frames(wd, &h3_out.mp4_bytes)?;
            Ok(GeneratedOrbitFrames {
                width: w,
                height: h,
                frames_rgb,
                frame_count,
                peak_vram_bytes: h3_out.peak_vram_bytes,
                model_override: Some(active_variant.clone()),
            })
        },
    );

    let meta = plugin_ctx.run_meta().clone();
    let emitted_images = plugin_ctx.take_emitted_images();
    let emitted_videos = plugin_ctx.take_emitted_videos();
    drop(plugin_ctx);

    let result = match run_res {
        Ok(out) => {
            let mux_ms = mux_t0.elapsed().as_secs_f64() * 1000.0;
            let _ = send_progress_frame(
                run_ctx.writer_mut(),
                &request_id,
                "muxing",
                1,
                1,
                mux_ms,
                100,
            );
            Ok((out, emitted_images, emitted_videos, meta, false))
        }
        Err(ModelError::Cancelled) if was_cancelled || cancel_flag.load(std::sync::atomic::Ordering::Acquire) => {
            Ok((
                ModelOutput::Multi {
                    artifacts: Vec::new(),
                },
                Vec::new(),
                Vec::new(),
                meta,
                true,
            ))
        }
        Err(err) => Err(Error::Config(err.to_string())),
    };
    h3_lease.finish_result(&result);
    result
}

impl ModelPlugin for OrbitPlugin {
    type Inputs = OrbitInputs;

    fn spec(&self) -> &'static ModelSpec {
        &ORBIT_SPEC
    }

    fn wire_fields_for_entrypoint(&self, entrypoint: &str) -> Option<&'static [InputFieldSpec]> {
        match entrypoint {
            "" | "orbit" | "orb360" | "turntable" | "turn" => Some(OrbitInputs::FIELDS),
            _ => None,
        }
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        _weights: &WeightSlots,
    ) -> ModelResult<Box<dyn ModelSession>> {
        Ok(Box::new(OrbitSession { engine }))
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        _meta: &PrepareMeta,
    ) -> ModelResult<PreparedInvocation> {
        let ep = match entrypoint {
            "" | "generate" | "video" | "orbit" | "orb360" | "turntable" | "turn" => "orbit",
            other => other,
        };
        let mut normalized = if payload.is_null() {
            json!({})
        } else {
            payload
        };
        if let Some(obj) = normalized.as_object_mut()
            && obj
                .get("aspect_ratio")
                .and_then(Value::as_str)
                .is_some_and(|s| s.trim().is_empty())
        {
            obj.remove("aspect_ratio");
        }
        let inputs = OrbitInputs::from_wire_value(normalized)?;
        let req = normalize_orbit_inputs(inputs)?;
        let features = build_orbit_summary_features(
            req.width,
            req.height,
            req.seed,
            req.turbo,
            req.loop_mode,
            req.aspect_ratio.as_deref(),
        );
        let turbo = req.turbo;
        let geometry = strassen::DenoiseGeometry::video(
            req.width,
            req.height,
            ORBIT_GENERATED_FRAMES,
        )
        .with_reference_tokens(1);
        Ok(PreparedInvocation {
            entrypoint: ep.to_owned(),
            request: Box::new(req),
            features,
            geometry: Some(geometry),
            adjustments: Vec::new(),
            text_pre_encode: None,
            turbo,
            variant_override: Some("minimax-h3-ref2va".into()),
            lora_activations: BTreeMap::new(),
            session_key_tags: BTreeMap::new(),
        })
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &PluginStagedInputs,
    ) -> ModelResult<()> {
        let req = prepared
            .request
            .downcast_mut::<NormalizedOrbitRequest>()
            .ok_or_else(|| {
                ModelError::InvalidInput("mismatched prepared inputs type for orbit".into())
            })?;
        req.subject.resolve("subject", MediaKind::Image, staged)?;
        if !req.explicit_dimensions
            && let Some(path) = req.subject.resolved().and_then(|r| r.path())
            && let Some(hdr) = strassen_media::image::probe_file(path)
        {
            let canvas = resolve_orbit_subject_canvas(hdr.width, hdr.height);
            req.width = canvas.width;
            req.height = canvas.height;
            prepared
                .features
                .insert("width".into(), Value::from(canvas.width));
            prepared
                .features
                .insert("height".into(), Value::from(canvas.height));
            prepared.geometry = Some(
                strassen::DenoiseGeometry::video(
                    canvas.width,
                    canvas.height,
                    ORBIT_GENERATED_FRAMES,
                )
                .with_reference_tokens(1),
            );
        }
        Ok(())
    }

    fn run(&self, ctx: &mut PluginRunCtx<'_>, inputs: Self::Inputs) -> ModelResult<ModelOutput> {
        let mut req = normalize_orbit_inputs(inputs)?;
        let staged = ctx.staged_inputs().clone();
        req.subject.resolve("subject", MediaKind::Image, &staged)?;
        self.execute_normalized(ctx, req)
    }

    fn run_prepared(
        &self,
        ctx: &mut PluginRunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> ModelResult<ModelOutput> {
        let req = prepared
            .request
            .downcast::<NormalizedOrbitRequest>()
            .map_err(|_| {
                ModelError::InvalidInput("mismatched prepared inputs type for orbit".into())
            })?;
        self.execute_normalized(ctx, *req)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use cozy_plugin_spec::ResolvedStagedMedia;
    use strassen::ctx::StepCtx;
    use strassen::plan::{DevicePrepPlan, OfflineUnknownResolver};
    use strassen_model::{NoopProgressSink, NullTextEncoder, TapRecorder};

    use super::*;

    #[test]
    fn orbit_plugin_spec_parity_dry_run_tape_and_end_to_end_mux_with_tap_recorder() {
        let plugin = OrbitPlugin::new();
        let spec = plugin.spec();
        assert_eq!(spec.id, "_/orbit");
        assert_eq!(spec.family, "minimax-h3");
        assert_eq!(OrbitInputs::ENTRYPOINT, "orbit");

        // Stage-1 DryRunTape verification (zero hand-rolled VRAM formulas).
        let pinned_tape = build_orbit_dry_run_tape(768, 768, OrbitLoopMode::Pinned);
        let bridged_tape = build_orbit_dry_run_tape(768, 768, OrbitLoopMode::Bridged);
        let pinned_plan = DevicePrepPlan::prepare(&pinned_tape, &OfflineUnknownResolver, 1);
        let bridged_plan = DevicePrepPlan::prepare(&bridged_tape, &OfflineUnknownResolver, 1);
        assert!(pinned_plan.max_rank_peak_bytes() > 0);
        assert!(bridged_plan.dynamic_bound_peak_bytes > 0);

        // Full `OrbitPlugin` prepare -> resolve_inputs -> run_prepared with stub bridge & TapRecorder!
        let dir = tempfile::tempdir().unwrap();
        let subject_rgb = vec![245u8; 32 * 32 * 3];
        let subject_png = dir.path().join("statue.png");
        fs::write(
            &subject_png,
            sdxl::png::encode_png_rgb(&subject_rgb, 32, 32).unwrap(),
        )
        .unwrap();

        let mut staged = PluginStagedInputs::new();
        staged.insert(ResolvedStagedMedia::from_path(
            "instructions.references.0.file",
            MediaKind::Image,
            subject_png,
        ));
        let payload = json!({
            "instructions": {
                "text": "Smooth studio turn around <statue>",
                "references": [{
                    "key": "statue",
                    "type": "image",
                    "file": "instructions.references.0.file"
                }]
            },
            "seed": 99
        });
        let mut prepared = plugin
            .prepare("orbit", payload, &PrepareMeta::default())
            .unwrap();
        plugin
            .resolve_staged_prepared(&mut prepared, &staged)
            .unwrap();

        // Stub generator returning 4 identical 32x32 RGB frames so pinned loop trims 4 -> 3 cleanly.
        let bridge = Arc::new(OrbitHostBridge::new(
            |_req, plan, _rgb, _sw, _sh, _wd| {
                assert!(plan.caption.contains("ORB360_CW."));
                Ok(GeneratedOrbitFrames {
                    width: 32,
                    height: 32,
                    frames_rgb: vec![240u8; 4 * 32 * 32 * 3],
                    frame_count: 4,
                    peak_vram_bytes: 1234,
                    model_override: Some("minimax-h3-ref2va".into()),
                })
            },
        ));
        let mut weights = WeightSlots::new();
        weights.insert_resource(ORBIT_HOST_BRIDGE_RESOURCE_KEY, bridge);

        let engine = Engine::cpu(strassen::SmArch::Sm90);
        let step_ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
        let text_enc = NullTextEncoder;
        let mut sink = NoopProgressSink;
        let mut run_ctx = PluginRunCtx::new(
            engine,
            step_ctx,
            &weights,
            &text_enc,
            &staged,
            &mut sink,
            TapRecorder::enabled(),
            None,
            Arc::new(AtomicBool::new(false)),
        )
        .with_work_dir(dir.path());

        let out = plugin.run_prepared(&mut run_ctx, prepared).unwrap();
        match out {
            ModelOutput::Video(vid) => {
                assert_eq!(vid.width, 32);
                assert_eq!(vid.height, 32);
                assert_eq!(vid.frame_count, 3);
                assert!(!vid.has_audio);
                assert!(vid.byte_len > 0);
            }
            other => panic!("expected ModelOutput::Video, got {other:?}"),
        }
        assert!(
            run_ctx
                .tap_recorder()
                .samples()
                .iter()
                .any(|s| s.name == "orbit.subject")
        );
        assert!(
            run_ctx
                .tap_recorder()
                .samples()
                .iter()
                .any(|s| s.name == "orbit.seam_psnr")
        );
        assert_eq!(run_ctx.emitted_videos().len(), 1);
        assert_eq!(
            run_ctx.run_meta().model_override.as_deref(),
            Some("minimax-h3-ref2va")
        );
    }

    #[test]
    fn orbit_detection_plan_and_h3_request_construction() {
        assert!(is_orbit_request("cozy-creator/orbit", "generate", &json!({})));
        assert!(is_orbit_request("minimax-h3", "orbit", &json!({})));
        assert!(is_orbit_request("minimax-h3", "generate", &json!({"orbit": true})));
        assert!(!is_orbit_request("minimax-h3", "generate", &json!({"prompt": "cat"})));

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
        assert_eq!(h3_req.references.len(), 1);
        assert_eq!(h3_req.target_trunk(), minimax_h3::MinimaxH3Variant::Ref2va);
        assert_eq!(h3_req.qwen3vl_mode(), crate::llm_client::Qwen3VlMode::Ref2va);
        assert!(h3_req.first_frame.is_some());
        assert!(h3_req.last_frame.is_some());
        assert!(h3_req.effective_prompt.contains("ORB360_CW."));

        let mut raw_req = OrbitRequest::from_payload(
            &json!({"subject": "/etc/passwd"}),
            "orbit",
            &StagedInputs::empty(),
        )
        .unwrap();
        let err = raw_req.resolve_inputs(&StagedInputs::empty()).unwrap_err();
        assert_eq!(err.code(), executor_api::INPUT_NOT_STAGED_CODE);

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

        let store = tensorfs::store::Store::open(dir.path()).unwrap();
        let raw_a = vec![0u8; 8 * 4];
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
