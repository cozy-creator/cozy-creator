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
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "cuda")]
use std::time::Instant;

use executor_api::{Output, RESULT_DOCUMENT, ResultRef};
#[cfg(feature = "cuda")]
use minimax_h3::mux::Mp4Reader;
use minimax_h3::mux::Mp4StreamWriter;
#[cfg(feature = "cuda")]
use minimax_h3::orbit::plan_bridged_loop;
use minimax_h3::orbit::{
    ORBIT_GENERATED_FRAMES, ORBIT_LOOP_FRAMES, ORBIT_LORA_REF, OrbitBackdrop, OrbitLoopMode,
    OrbitOrchestrationPlan, compute_seam_psnr_db, orbit_metadata_json, orbit_mp4_config,
    plan_orbit_turn, plan_pinned_loop,
};
use minimax_h3::{H3_CANVAS_MULTIPLE, H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH, resolve_canvas_size};
use serde_json::{Value, json};
use strassen::{Error, Result};
use tensorfs::sha256::hex_digest;

#[cfg(feature = "cuda")]
use crate::llm_client::{CozyLlamaClient, LlmClientConfig};
use crate::llm_client::encode_base64;
use crate::media_io::ImageInputSource;
use crate::minimax_h3_app::{MinimaxH3Request, resize_rgb8};
use crate::server::{
    send_progress_frame, validate_spool_dir_pub, write_spool_file_checked_pub,
};

#[cfg(feature = "cuda")]
use crate::minimax_h3_app::{MinimaxH3Checkpoints, run_minimax_h3_gpu_pipeline};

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

/// Validated `orbit` turntable request parsed during `PrepareRequest` / `Invoke`.
#[derive(Debug, Clone)]
pub struct OrbitRequest {
    pub subject: ImageInputSource,
    pub subject_mention: String,
    pub instructions: String,
    pub loop_mode: OrbitLoopMode,
    pub width: u32,
    pub height: u32,
    pub seed: u64,
    pub turbo: bool,
    pub orb360_lora_path: Option<PathBuf>,
    pub hidden_states_path: Option<PathBuf>,
    pub aspect_ratio: Option<String>,
}

impl OrbitRequest {
    /// Parse and validate an `orbit` request payload.
    pub fn from_payload(
        payload: &Value,
        _entrypoint: &str,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        let obj = payload
            .as_object()
            .ok_or_else(|| "orbit request payload must be a JSON object".to_owned())?;

        let subject_val = obj
            .get("subject")
            .or_else(|| obj.get("image"))
            .or_else(|| obj.get("first_frame"))
            .or_else(|| obj.get("reference"))
            .filter(|v| !v.is_null())
            .ok_or_else(|| {
                "orbit requires a subject image (`subject`, `image`, `first_frame`, or `reference`)"
                    .to_owned()
            })?;
        let subject = ImageInputSource::from_json(subject_val, inputs_map, "subject")?;

        let subject_mention = obj
            .get("subject_mention")
            .or_else(|| obj.get("subject_name"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("subject")
            .to_owned();

        let instructions = obj
            .get("instructions")
            .or_else(|| obj.get("prompt"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();

        let loop_mode = match obj.get("loop_mode").and_then(Value::as_str) {
            None | Some("") | Some("pinned") => OrbitLoopMode::Pinned,
            Some("bridged") => OrbitLoopMode::Bridged,
            Some(other) => {
                return Err(format!(
                    "unsupported orbit `loop_mode` {other:?} (expected `pinned` or `bridged`)"
                ));
            }
        };

        let aspect_ratio = match obj.get("aspect_ratio") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
            Some(Value::String(_)) => None,
            Some(_) => return Err("`aspect_ratio` must be a string like \"16:9\"".into()),
        };

        let (default_w, default_h) = match aspect_ratio.as_deref() {
            Some(ar) => {
                let (aw, ah) = parse_aspect_pair(ar)?;
                resolve_canvas_size(aw, ah).map_err(|e| e.to_string())?
            }
            None => (H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT),
        };

        let width = match obj.get("width").filter(|v| !v.is_null()) {
            None => default_w,
            Some(v) => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| "`width` must be a positive integer".to_owned())?,
        };
        let height = match obj.get("height").filter(|v| !v.is_null()) {
            None => default_h,
            Some(v) => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| "`height` must be a positive integer".to_owned())?,
        };
        if !(64..=4096).contains(&width)
            || !(64..=4096).contains(&height)
            || !width.is_multiple_of(H3_CANVAS_MULTIPLE)
            || !height.is_multiple_of(H3_CANVAS_MULTIPLE)
        {
            return Err(format!(
                "orbit dimensions ({width}x{height}) must be multiples of {H3_CANVAS_MULTIPLE} in 64..=4096"
            ));
        }

        let seed = match obj.get("seed").filter(|v| !v.is_null()) {
            None => 42u64,
            Some(v) => v
                .as_u64()
                .or_else(|| v.as_i64().filter(|&n| n >= 0).map(|n| n as u64))
                .ok_or_else(|| "`seed` must be a non-negative integer".to_owned())?,
        };

        let turbo = obj.get("turbo").and_then(Value::as_bool).unwrap_or(true);

        let orb360_lora_path = obj
            .get("orb360_lora")
            .or_else(|| obj.get("lora_path"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        let hidden_states_path = obj
            .get("hidden_states_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        Ok(Self {
            subject,
            subject_mention,
            instructions,
            loop_mode,
            width,
            height,
            seed,
            turbo,
            orb360_lora_path,
            hidden_states_path,
            aspect_ratio,
        })
    }

    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        self.subject.resolve_inputs(inputs_map);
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
        f.insert("orbit".into(), orbit_metadata_json()["orbit"].clone());
        f
    }
}

fn parse_aspect_pair(raw: &str) -> std::result::Result<(f64, f64), String> {
    let Some((ws, hs)) = raw.split_once(':') else {
        return Err(format!("invalid `aspect_ratio` {raw:?}; expected `W:H`"));
    };
    let w: f64 = ws
        .trim()
        .parse()
        .map_err(|_| format!("invalid `aspect_ratio` width in {raw:?}"))?;
    let h: f64 = hs
        .trim()
        .parse()
        .map_err(|_| format!("invalid `aspect_ratio` height in {raw:?}"))?;
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return Err(format!(
            "`aspect_ratio` {raw:?} components must be finite and positive"
        ));
    }
    Ok((w, h))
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
    let ref_obj = json!({
        "width": subject_w,
        "height": subject_h,
        "rgb_base64": encode_base64(subject_rgb),
    });
    let resized = resize_rgb8(subject_rgb, subject_w, subject_h, req.width, req.height);
    let frame_obj = json!({
        "width": req.width,
        "height": req.height,
        "rgb_base64": encode_base64(&resized),
    });

    let mut payload = serde_json::Map::new();
    payload.insert("prompt".into(), json!(plan.caption));
    payload.insert("images".into(), json!([ref_obj]));
    payload.insert("width".into(), json!(req.width));
    payload.insert("height".into(), json!(req.height));
    payload.insert("num_frames".into(), json!(plan.generated_frames));
    payload.insert("seed".into(), json!(req.seed));
    payload.insert("turbo".into(), json!(req.turbo));
    payload.insert("first_frame".into(), frame_obj.clone());
    if req.loop_mode == OrbitLoopMode::Pinned {
        payload.insert("last_frame".into(), frame_obj);
    }
    if let Some(ref lora_path) = req.orb360_lora_path {
        payload.insert(
            "loras".into(),
            json!([{ "path": lora_path.to_string_lossy(), "kind": "orb360", "scale": 1.0 }]),
        );
    }
    if let Some(ref hs_path) = req.hidden_states_path {
        payload.insert(
            "hidden_states_path".into(),
            json!(hs_path.to_string_lossy()),
        );
    }

    MinimaxH3Request::from_payload(&Value::Object(payload), "generate", &BTreeMap::new())
        .map_err(Error::Config)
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

/// Live CUDA GPU execution for `orbit` over `minimax-h3`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_orbit_real_gpu_pipeline<W: Write + Send>(
    request_id: &str,
    req: &OrbitRequest,
    checkpoints: &MinimaxH3Checkpoints,
    device: i32,
    vram_budget_bytes: u64,
    sidecar_path: &Path,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&mut Option<CozyLlamaClient>>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<OrbitOutput> {
    let ((sw, sh, srgb), plan) = prepare_orbit_plan(req)?;
    let h3_req = build_orbit_h3_request(req, &plan, &srgb, sw, sh)?;
    let h3_out = run_minimax_h3_gpu_pipeline(
        request_id,
        &h3_req,
        checkpoints,
        device,
        vram_budget_bytes,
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
            width: req.width,
            height: req.height,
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

/// Explicit opt-in CPU smoke/contract execution for `ServerConfig.cpu_smoke_mode` (never used in
/// production GPU mode).
pub fn run_orbit_synthetic_pipeline<W: Write + Send>(
    request_id: &str,
    req: &OrbitRequest,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<OrbitOutput> {
    let ((sw, sh, srgb), plan) = prepare_orbit_plan(req)?;
    let _h3_req = build_orbit_h3_request(req, &plan, &srgb, sw, sh)?;

    let steps = 4u64;
    for s in 1..=steps {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok(OrbitOutput {
                mp4_bytes: Vec::new(),
                width: req.width,
                height: req.height,
                loop_frames: plan.loop_frames,
                backdrop: plan.backdrop,
                loop_mode: req.loop_mode,
                seam_psnr_db: 0.0,
                caption: plan.caption,
                seed: req.seed,
                cancelled: true,
                peak_vram_bytes: 0,
            });
        }
        send_progress_frame(writer, request_id, "denoising", s, steps, 0.2, s)?;
    }

    let smoke_w = req.width.clamp(32, 96) & !1;
    let smoke_h = req.height.clamp(32, 96) & !1;
    let smoke_gen_frames = 9usize; // 9 generated -> 8 loop frames in fast CPU smoke
    let base_frame = resize_rgb8(&srgb, sw, sh, smoke_w, smoke_h);
    let frame_bytes = (smoke_w as usize) * (smoke_h as usize) * 3;
    let mut all_frames = Vec::with_capacity(smoke_gen_frames * frame_bytes);
    for f in 0..smoke_gen_frames {
        if f == 0 || f == smoke_gen_frames - 1 {
            all_frames.extend_from_slice(&base_frame);
        } else {
            let shift = (f as u8).wrapping_mul(11);
            all_frames.extend(base_frame.iter().map(|&b| b.wrapping_add(shift)));
        }
    }
    let seam_psnr_db = compute_seam_psnr_db(
        &all_frames[..frame_bytes],
        &all_frames[(smoke_gen_frames - 1) * frame_bytes..],
        smoke_w as usize,
        smoke_h as usize,
    )
    .map_err(|e| Error::Kernel(e.to_string()))?;

    let pinned = plan_pinned_loop(
        smoke_gen_frames,
        &all_frames[..frame_bytes],
        &all_frames[(smoke_gen_frames - 1) * frame_bytes..],
        smoke_w as usize,
        smoke_h as usize,
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    let loop_frames = pinned.keep_frames;
    let mp4_bytes = mux_silent_orbit_mp4(
        work_dir,
        smoke_w,
        smoke_h,
        &all_frames[..loop_frames * frame_bytes],
        loop_frames,
    )?;
    send_progress_frame(writer, request_id, "muxing", 1, 1, 0.5, steps + 1)?;

    Ok(OrbitOutput {
        mp4_bytes,
        width: smoke_w,
        height: smoke_h,
        loop_frames: loop_frames as u32,
        backdrop: plan.backdrop,
        loop_mode: req.loop_mode,
        seam_psnr_db,
        caption: plan.caption,
        seed: req.seed,
        cancelled: false,
        peak_vram_bytes: 0,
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

        // White-backdrop 32x32 subject image.
        let white_rgb = vec![250u8; 32 * 32 * 3];
        let payload = json!({
            "subject": {
                "width": 32,
                "height": 32,
                "rgb_base64": encode_base64(&white_rgb),
            },
            "subject_mention": "statue",
            "instructions": "<statue> marble finish",
            "loop_mode": "pinned",
            "seed": 123,
        });
        let req = OrbitRequest::from_payload(&payload, "orbit", &BTreeMap::new()).unwrap();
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

        // Missing subject must be refused loudly.
        assert!(OrbitRequest::from_payload(&json!({}), "orbit", &BTreeMap::new()).is_err());
    }
}
