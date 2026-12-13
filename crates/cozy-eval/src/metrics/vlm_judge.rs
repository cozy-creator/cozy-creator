//! Native Rust **VIEScore (`SC` 0–10, `PQ` 0–10, `O = sqrt(SC * PQ)`)** VLM-as-Judge client.
//!
//! Provides:
//! - Exact VIEScore track-specific rubrics for `TextToImage` (with DPG-Bench checklist support),
//!   `ReferenceIdentity`, `ImageEdit`, and `VideoGeneration`.
//! - Strict JSON parser that strips `<think>...</think>` reasoning blocks and Markdown code
//!   fences cleanly before parsing, with deterministic clamping to `[0.0, 10.0]`.
//! - Pluggable [`VlmJudgeBackend`] trait.
//! - Built-in [`CozyLlamaJudge`] supporting both:
//!   1. Native `cozy-llama` `executor-api` IPC (`Hello -> Start -> [Load] -> PrepareRequest("generate")
//!      -> Invoke`) over `platform::ipc::LocalStream` (Unix socket / Windows Named Pipe) with
//!      `temperature = 0.0` — talks directly to `Qwen2.5-VL-7B` running in `cozy-llama`!
//!   2. OpenAI-compatible HTTP (`POST <base_url>/chat/completions`, `temperature = 0.0`) via
//!      workspace `reqwest` for local `llama-server` / vLLM / remote judge endpoints.

use std::collections::BTreeMap;
use std::io::BufReader;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use base64::Engine as _;
use executor_api::{
    Binding, Command, Frame, Invoke, Json, Load, PrepareRequest, RESULT_DOCUMENT, Start,
    read_frame, write_frame,
};
use platform::ipc::LocalStream;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strassen_media::{RgbImage, RoundingMode, encode_png_rgb, resize_lanczos3_rgb8};

use crate::manifest::{EvalItem, EvalTrack};
use crate::metrics::video::render_filmstrip;
use crate::{EvalError, Result};

static IPC_REQ_SEQ: AtomicU64 = AtomicU64::new(1);

/// Maximum image side (pixels) sent to the VLM judge (conserves visual token budget while
/// preserving detail).
pub const DEFAULT_VLM_MAX_SIDE: usize = 768;

/// Structured VIEScore output (`SC` 0–10, `PQ` 0–10, `O = sqrt(SC * PQ)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VieScore {
    /// Semantic Consistency (prompt following / identity + scene / edit accuracy) in `[0.0, 10.0]`.
    pub sc: f64,
    /// Perceptual Quality (sharpness, realism, anatomy, absence of artifacts) in `[0.0, 10.0]`.
    pub pq: f64,
    /// Composite VIEScore `O = sqrt(SC * PQ)` in `[0.0, 10.0]`.
    pub overall: f64,
    /// Whether the VLM judge explicitly flagged verbatim-copy or ignored-edit collapse.
    pub copy_paste_detected: bool,
    /// Concise judge rationale.
    pub rationale: String,
    /// Raw text returned by the VLM backend (for auditability).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub raw_response: String,
}

/// Image payload handed to a [`VlmJudgeBackend`].
#[derive(Debug, Clone)]
pub struct VlmImage {
    pub id: String,
    pub image: RgbImage,
}

/// Multimodal prompt request sent to a [`VlmJudgeBackend`].
#[derive(Debug, Clone)]
pub struct VlmRequest {
    pub prompt: String,
    pub images: Vec<VlmImage>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub seed: u32,
}

/// Pluggable multimodal VLM backend trait for VIEScore grading.
pub trait VlmJudgeBackend: Send + Sync {
    /// Human-readable backend name for protocol & scorecard reporting.
    fn name(&self) -> &str;

    /// Execute one deterministic multimodal completion and return the raw text response.
    fn complete(&self, request: &VlmRequest) -> Result<String>;
}

/// Build the track-specific VIEScore rubric prompt for `item`.
pub fn build_viescore_prompt(item: &EvalItem) -> String {
    let prompt_plain = item.effective_prompt_plain();

    match item.track {
        EvalTrack::TextToImage => {
            let mut extra = String::new();
            if !item.dpg_questions.is_empty() {
                extra.push_str("\nChecklist of key prompt propositions to verify:\n");
                for q in item.dpg_questions.iter().take(15) {
                    extra.push_str("  - ");
                    extra.push_str(&q.question);
                    extra.push('\n');
                }
            } else if !item.expected_checks.is_empty() {
                extra.push_str("\nKey visual checks to verify:\n");
                for check in item.expected_checks.iter().take(10) {
                    extra.push_str("  - ");
                    extra.push_str(check);
                    extra.push('\n');
                }
            }
            format!(
                "You are an expert image-generation evaluator following the VIEScore rubric.\n\
                 You are given ONE generated image and its text prompt.\n\
                 Prompt: {prompt_plain}\n\
                 {extra}\n\
                 Score TWO dimensions on a 0 to 10 scale (integers or 0.5 increments):\n\
                 1. SC (Semantic Consistency / Prompt Following, 0-10): How accurately does the image satisfy EVERY detail \
                 in the prompt (objects, exact counts, spatial positions, colors/attributes, text spelling if requested, style)? \
                 0 = completely unrelated; 5 = partial match with notable missing/wrong elements; 10 = exact match.\n\
                 2. PQ (Perceptual Quality, 0-10): Visual realism/aesthetics, sharpness, lighting coherence, absence of \
                 anatomical distortions, melted text, or AI artifacts. 0 = severely broken; 10 = publication-grade.\n\n\
                 Respond ONLY with a valid JSON object:\n\
                 {{\"SC\": <number 0-10>, \"PQ\": <number 0-10>, \"copy_paste_detected\": false, \"rationale\": \"<concise 1-2 sentence explanation>\"}}"
            )
        }
        EvalTrack::ReferenceIdentity => {
            format!(
                "You are an expert image-generation evaluator following the VIEScore subject-driven rubric.\n\
                 You are given TWO images:\n\
                   - Image 1: The INPUT REFERENCE subject (person, animal, or object).\n\
                   - Image 2: The GENERATED OUTPUT.\n\
                 Requested new scene / pose / outfit: {prompt_plain}\n\n\
                 Score TWO dimensions on a 0 to 10 scale:\n\
                 1. SC (Semantic Consistency: Identity Preservation + New Scene Following, 0-10):\n\
                    - Does Image 2 preserve the exact identity (facial features, hair, markings, or object design) of Image 1?\n\
                    - AND did Image 2 genuinely place the subject in the requested NEW scene, pose, lighting, or outfit?\n\
                    - CRITICAL FAILURE RULE: If Image 2 simply copies/pastes Image 1 with almost the same background/pose \
                 (ignoring the requested new scene), set copy_paste_detected=true and SC <= 1.\n\
                    - If Image 2 follows the scene but loses the person/subject identity, cap SC <= 4.\n\
                 2. PQ (Perceptual Quality, 0-10): Natural lighting integration, sharpness, anatomy, zero paste seams or artifacts.\n\n\
                 Respond ONLY with a valid JSON object:\n\
                 {{\"SC\": <number 0-10>, \"PQ\": <number 0-10>, \"copy_paste_detected\": <true|false>, \"rationale\": \"<concise 1-2 sentence explanation>\"}}"
            )
        }
        EvalTrack::ImageEdit => {
            format!(
                "You are an expert image-editing evaluator following the VIEScore editing rubric.\n\
                 You are given TWO images:\n\
                   - Image 1: The ORIGINAL input image.\n\
                   - Image 2: The EDITED output image.\n\
                 Edit instruction: {prompt_plain}\n\n\
                 Score TWO dimensions on a 0 to 10 scale:\n\
                 1. SC (Semantic Consistency: Edit Accuracy + Unedited Preservation, 0-10):\n\
                    - Was the requested edit executed accurately and completely?\n\
                    - Were regions NOT supposed to change kept faithful to Image 1?\n\
                    - CRITICAL FAILURE RULE: If Image 2 returned Image 1 virtually unchanged (ignoring the edit), \
                 set copy_paste_detected=true and SC <= 1.\n\
                 2. PQ (Perceptual Quality, 0-10): Clean blending, realistic lighting/shadows, crisp texture, no artifacts.\n\n\
                 Respond ONLY with a valid JSON object:\n\
                 {{\"SC\": <number 0-10>, \"PQ\": <number 0-10>, \"copy_paste_detected\": <true|false>, \"rationale\": \"<concise 1-2 sentence explanation>\"}}"
            )
        }
        EvalTrack::VideoGeneration => {
            format!(
                "You are an expert video-generation evaluator following the VIEScore rubric.\n\
                 You are given ordered frames or a keyframe strip from a generated video and its prompt.\n\
                 Prompt: {prompt_plain}\n\n\
                 Score TWO dimensions on a 0 to 10 scale:\n\
                 1. SC (Semantic Consistency & Motion Adherence, 0-10): Does the clip faithfully depict all requested subjects, \
                 actions, camera movement, and hold them consistently from start to end without dropping content?\n\
                 2. PQ (Perceptual & Temporal Quality, 0-10): Sharpness, physical plausibility, object coherence across frames, \
                 absence of warble, flicker, or melted anatomy.\n\n\
                 Respond ONLY with a valid JSON object:\n\
                 {{\"SC\": <number 0-10>, \"PQ\": <number 0-10>, \"copy_paste_detected\": false, \"rationale\": \"<concise 1-2 sentence explanation>\"}}"
            )
        }
    }
}

/// Remove `<think>...</think>` reasoning blocks (case-insensitive, including any unclosed trailing
/// `<think>` section) before JSON extraction.
pub fn strip_think_blocks(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    loop {
        let lower = rest.to_ascii_lowercase();
        let Some(start) = lower.find("<think>") else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..start]);
        let after_open = &rest[start + "<think>".len()..];
        let after_open_lower = after_open.to_ascii_lowercase();
        if let Some(end) = after_open_lower.find("</think>") {
            rest = &after_open[end + "</think>".len()..];
        } else {
            // Unclosed think block at end of output: drop the incomplete reasoning tail.
            break;
        }
    }
    out.trim().to_owned()
}

/// Collect all candidate balanced `{ ... }` JSON objects from `text`, trying fenced code blocks
/// first and then scanning the full string so non-JSON `{ref1}` tokens in preambles are skipped.
fn collect_json_candidates(text: &str) -> Vec<&str> {
    let mut candidates = Vec::new();
    let mut rest = text;
    while let Some(fence_start) = rest.find("```") {
        let after_fence = &rest[fence_start + 3..];
        let body_start = after_fence.find('\n').map_or(0, |i| i + 1);
        let body = &after_fence[body_start..];
        let (fenced_slice, next_rest) = match body.find("```") {
            Some(end) => (&body[..end], &body[end + 3..]),
            None => (body, ""),
        };
        collect_balanced_braces(fenced_slice, &mut candidates);
        rest = next_rest;
    }
    collect_balanced_braces(text, &mut candidates);
    candidates
}

fn collect_balanced_braces<'a>(s: &'a str, out: &mut Vec<&'a str>) {
    let bytes = s.as_bytes();
    let mut search_from = 0usize;
    while search_from < bytes.len() {
        let Some(rel_start) = s[search_from..].find('{') else {
            break;
        };
        let start = search_from + rel_start;
        let mut depth = 0usize;
        let mut in_string = false;
        let mut escaped = false;
        let mut matched_end = None;
        for (offset, ch) in s[start..].char_indices() {
            if in_string {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_string = false;
                }
                continue;
            }
            match ch {
                '"' => in_string = true,
                '{' => depth += 1,
                '}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        matched_end = Some(start + offset);
                        break;
                    }
                }
                _ => {}
            }
        }
        if let Some(end) = matched_end {
            let slice = &s[start..=end];
            if !out.contains(&slice) {
                out.push(slice);
            }
            search_from = end + 1;
        } else {
            search_from = start + 1;
        }
    }
}

/// Strictly parse a VIEScore JSON response (after stripping `<think>` blocks and Markdown fences)
/// and compute `O = sqrt(SC * PQ)`.
pub fn parse_viescore_response(raw: &str) -> Result<VieScore> {
    let cleaned = strip_think_blocks(raw);
    let candidates = collect_json_candidates(&cleaned);
    if candidates.is_empty() {
        return Err(EvalError::Judge(format!(
            "VLM response contained no JSON object: {}",
            truncate_chars(&cleaned, 240)
        )));
    }

    let mut last_err = None;
    for candidate in candidates {
        let val: Value = match serde_json::from_str(candidate) {
            Ok(v) => v,
            Err(e) => {
                last_err = Some(format!(
                    "failed to parse VIEScore JSON `{}`: {e}",
                    truncate_chars(candidate, 240)
                ));
                continue;
            }
        };
        let Some(obj) = val.as_object() else {
            last_err = Some("VIEScore JSON root must be an object".to_owned());
            continue;
        };
        let Some(sc_raw) = extract_numeric_field(obj, &["SC", "sc", "semantic_consistency"]) else {
            last_err = Some("VIEScore JSON missing numeric `SC` field".to_owned());
            continue;
        };
        let Some(pq_raw) = extract_numeric_field(obj, &["PQ", "pq", "perceptual_quality"]) else {
            last_err = Some("VIEScore JSON missing numeric `PQ` field".to_owned());
            continue;
        };

        if !sc_raw.is_finite() || !pq_raw.is_finite() {
            return Err(EvalError::Judge(
                "VIEScore SC/PQ must be finite numbers".into(),
            ));
        }

        let sc = round2(sc_raw.clamp(0.0, 10.0));
        let pq = round2(pq_raw.clamp(0.0, 10.0));
        let overall = round2((sc * pq).sqrt());
        let copy_paste_detected = obj
            .get("copy_paste_detected")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let rationale = obj
            .get("rationale")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("")
            .to_owned();

        return Ok(VieScore {
            sc,
            pq,
            overall,
            copy_paste_detected,
            rationale: truncate_chars(&rationale, 400),
            raw_response: truncate_chars(raw, 1000),
        });
    }

    Err(EvalError::Judge(last_err.unwrap_or_else(|| {
        format!(
            "VLM response contained no valid VIEScore JSON object: {}",
            truncate_chars(&cleaned, 240)
        )
    })))
}

fn extract_numeric_field(obj: &serde_json::Map<String, Value>, keys: &[&str]) -> Option<f64> {
    for &k in keys {
        if let Some(v) = obj.get(k) {
            if let Some(n) = v.as_f64() {
                return Some(n);
            }
            if let Some(s) = v.as_str()
                && let Ok(n) = s.trim().parse::<f64>()
            {
                return Some(n);
            }
        }
    }
    None
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for ch in s.chars().take(max_chars) {
        out.push(ch);
    }
    out
}

fn resize_for_vlm(img: &RgbImage, max_side: usize) -> Result<RgbImage> {
    img.validate()?;
    let longest = img.width.max(img.height);
    if longest <= max_side || max_side == 0 {
        return Ok(img.clone());
    }
    let scale = (max_side as f64) / (longest as f64);
    let nw = ((img.width as f64 * scale).round() as usize).max(1);
    let nh = ((img.height as f64 * scale).round() as usize).max(1);
    let data = resize_lanczos3_rgb8(
        &img.data,
        img.width,
        img.height,
        nw,
        nh,
        RoundingMode::HalfAwayFromZero,
    )?;
    Ok(RgbImage::new(nw, nh, data)?)
}

/// High-level VIEScore judge wrapping any [`VlmJudgeBackend`].
pub struct VieScoreJudge<B: VlmJudgeBackend> {
    backend: B,
    max_side: usize,
    max_tokens: u32,
}

impl<B: VlmJudgeBackend> VieScoreJudge<B> {
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            max_side: DEFAULT_VLM_MAX_SIDE,
            max_tokens: 384,
        }
    }

    pub fn with_max_side(mut self, max_side: usize) -> Self {
        self.max_side = max_side;
        self
    }

    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    pub fn backend_name(&self) -> &str {
        self.backend.name()
    }

    /// Judge an item using `output` (and optional `reference` for Ref-ID / Edit / I2V tracks).
    pub fn judge_item(
        &self,
        item: &EvalItem,
        output: &RgbImage,
        reference: Option<&RgbImage>,
    ) -> Result<VieScore> {
        let mut images = Vec::new();
        if let Some(ref_img) = reference {
            images.push(VlmImage {
                id: "ref".to_owned(),
                image: resize_for_vlm(ref_img, self.max_side)?,
            });
        }
        // Horizontal video filmstrips are much wider than square images; allow a wider max side so
        // each keyframe in an 8-frame strip stays legible to Qwen2.5-VL / cozy-llama.
        let out_max_side = if item.track == EvalTrack::VideoGeneration {
            self.max_side.max(1536)
        } else {
            self.max_side
        };
        images.push(VlmImage {
            id: "output".to_owned(),
            image: resize_for_vlm(output, out_max_side)?,
        });

        let request = VlmRequest {
            prompt: build_viescore_prompt(item),
            images,
            max_tokens: self.max_tokens,
            temperature: 0.0,
            seed: 0,
        };
        let raw = self.backend.complete(&request)?;
        parse_viescore_response(&raw)
    }

    /// Render an ordered keyframe sequence into a horizontal filmstrip and score it under the
    /// `EvalTrack::VideoGeneration` VIEScore rubric.
    pub fn judge_video_frames(
        &self,
        item: &EvalItem,
        frames: &[RgbImage],
        reference: Option<&RgbImage>,
    ) -> Result<VieScore> {
        let filmstrip = render_filmstrip(frames, 192, 0, 4)?;
        self.judge_item(item, &filmstrip, reference)
    }
}

/// Transport mode for [`CozyLlamaJudge`].
#[derive(Debug, Clone)]
pub enum CozyLlamaTransport {
    /// Direct native `cozy-llama` `executor-api` IPC over Unix domain socket / Windows Named Pipe.
    ExecutorIpc {
        endpoint: PathBuf,
        construction: String,
        devices: String,
        model_snapshot: Option<PathBuf>,
        model_store: Option<PathBuf>,
        model_component: Option<String>,
        timeout_secs: u64,
    },
    /// OpenAI-compatible HTTP endpoint (e.g. `http://127.0.0.1:8080/v1`, OpenRouter, OpenAI).
    OpenAiHttp {
        base_url: String,
        model: String,
        api_key: Option<String>,
        timeout_secs: u64,
    },
}

/// Built-in deterministic (`temperature = 0.0`) VLM judge backend speaking native `cozy-llama`
/// `executor-api` IPC or OpenAI-compatible HTTP.
#[derive(Debug, Clone)]
pub struct CozyLlamaJudge {
    label: String,
    transport: CozyLlamaTransport,
}

impl CozyLlamaJudge {
    /// Connect to a running `cozy-llama` IPC socket (`Qwen2.5-VL-7B` or any `libmtmd` VLM).
    pub fn from_ipc(endpoint: impl Into<PathBuf>, devices: impl Into<String>) -> Self {
        let endpoint = endpoint.into();
        let label = format!("cozy-llama-ipc:{}", endpoint.display());
        Self {
            label,
            transport: CozyLlamaTransport::ExecutorIpc {
                endpoint,
                construction: "default".to_owned(),
                devices: devices.into(),
                model_snapshot: None,
                model_store: None,
                model_component: None,
                timeout_secs: 120,
            },
        }
    }

    /// Connect to an OpenAI-compatible multimodal HTTP endpoint (`POST <base_url>/chat/completions`).
    pub fn from_openai_http(
        base_url: impl Into<String>,
        model: impl Into<String>,
        api_key: Option<String>,
    ) -> Self {
        let base_url = base_url.into().trim_end_matches('/').to_owned();
        let model = model.into();
        let label = format!("http:{model}@{base_url}");
        Self {
            label,
            transport: CozyLlamaTransport::OpenAiHttp {
                base_url,
                model,
                api_key,
                timeout_secs: 120,
            },
        }
    }

    /// Construct from an explicit [`CozyLlamaTransport`] configuration.
    pub fn with_transport(label: impl Into<String>, transport: CozyLlamaTransport) -> Self {
        Self {
            label: label.into(),
            transport,
        }
    }

    fn complete_via_ipc(&self, req: &VlmRequest) -> Result<String> {
        let CozyLlamaTransport::ExecutorIpc {
            endpoint,
            construction,
            devices,
            model_snapshot,
            model_store,
            model_component,
            timeout_secs,
        } = &self.transport
        else {
            unreachable!();
        };

        let stream = LocalStream::connect(endpoint).map_err(|e| {
            EvalError::Judge(format!(
                "failed to connect to cozy-llama IPC socket {}: {e}",
                endpoint.display()
            ))
        })?;
        #[cfg(unix)]
        {
            let timeout = Some(Duration::from_secs((*timeout_secs).max(1)));
            stream
                .set_read_timeout(timeout)
                .map_err(|e| EvalError::Judge(format!("ipc set_read_timeout failed: {e}")))?;
            stream
                .set_write_timeout(timeout)
                .map_err(|e| EvalError::Judge(format!("ipc set_write_timeout failed: {e}")))?;
        }
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut writer = stream;

        let seq = IPC_REQ_SEQ.fetch_add(1, Ordering::Relaxed);
        let req_id = format!("eval-vlm-{seq}");

        // 1. Hello
        write_frame(&mut writer, &Command::Hello)
            .map_err(|e| EvalError::Judge(format!("ipc write Hello failed: {e}")))?;
        read_reply(&mut reader, "hello")?;

        // 2. Start
        write_frame(
            &mut writer,
            &Command::Start(Start {
                devices: devices.clone(),
                application: "cozy-eval".to_owned(),
                package_interface: PathBuf::new(),
                sequence_parallel_degree: 1,
                import_only: false,
                call_interfaces: Vec::new(),
                constructions: Vec::new(),
                memo: None,
                gpu_memory_limit: None,
                shared: false,
                display_limit: Vec::new(),
                display_pace: None,
                dev: false,
                wasm_module: None,
                wasm_sha256: None,
            }),
        )
        .map_err(|e| EvalError::Judge(format!("ipc write Start failed: {e}")))?;
        read_reply(&mut reader, "start")?;

        // 3. Optional Load when caller specifies a checkpoint snapshot
        if let Some(snapshot) = model_snapshot {
            let components = model_component
                .as_deref()
                .filter(|c| !c.is_empty())
                .map(|c| vec![c.to_owned()])
                .unwrap_or_default();
            write_frame(
                &mut writer,
                &Command::Load(Box::new(Load {
                    construction: construction.clone(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: devices.clone(),
                    sequence_parallel_degree: 1,
                    models: vec![Binding {
                        model_class: "CozyLlama".to_owned(),
                        snapshot: snapshot.to_string_lossy().into_owned(),
                        store: model_store
                            .as_ref()
                            .map(|p| p.to_string_lossy().into_owned())
                            .unwrap_or_default(),
                        components,
                        ..Default::default()
                    }],
                    attention_pin: String::new(),
                })),
            )
            .map_err(|e| EvalError::Judge(format!("ipc write Load failed: {e}")))?;
            read_reply(&mut reader, "load")?;
        }

        // 4. PrepareRequest("generate") with exact `crates/llm/src/vision.rs` ImageInputPayload format
        let images_json: Vec<Value> = req
            .images
            .iter()
            .map(|img| {
                let b64 = base64::engine::general_purpose::STANDARD.encode(&img.image.data);
                json!({
                    "width": img.image.width as u32,
                    "height": img.image.height as u32,
                    "rgb_base64": b64,
                    "id": img.id,
                })
            })
            .collect();

        let payload_json = json!({
            "mode": "generate",
            "prompt": req.prompt,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "seed": req.seed,
            "images": images_json,
        });

        write_frame(
            &mut writer,
            &Command::PrepareRequest(PrepareRequest {
                request_id: req_id.clone(),
                construction: construction.clone(),
                entrypoint: "generate".to_owned(),
                payload: Json(payload_json),
                attention_kernel: String::new(),
                bits: 0,
                input_metadata: BTreeMap::new(),
            }),
        )
        .map_err(|e| EvalError::Judge(format!("ipc write PrepareRequest failed: {e}")))?;
        read_reply(&mut reader, "prepare_request")?;

        // 5. Invoke and collect streamed text deltas or `<spool>/result.canonical`
        let spool_dir = tempfile::Builder::new()
            .prefix("cozy_eval_vlm_spool_")
            .tempdir()?;
        let spool_path = spool_dir.path().to_path_buf();

        write_frame(
            &mut writer,
            &Command::Invoke(Box::new(Invoke {
                tensorfs: None,
                max_output_bytes: 16 * 1024 * 1024,
                request_id: req_id.clone(),
                construction: construction.clone(),
                entrypoint: "generate".to_owned(),
                spool: spool_path.clone(),
                deadline_s: Some((*timeout_secs).max(1) as f64),
                attention_kernel: String::new(),
                attention_capture: String::new(),
                bits: 0,
                inputs: BTreeMap::new(),
                trees: BTreeMap::new(),
                sources: BTreeMap::new(),
                unbound: BTreeMap::new(),
                weights: BTreeMap::new(),
                destination: String::new(),
                actor: String::new(),
                operation: String::new(),
                family: String::new(),
                display_limit: Vec::new(),
                scratch: None,
                store: None,
                target_devices: Vec::new(),
            })),
        )
        .map_err(|e| EvalError::Judge(format!("ipc write Invoke failed: {e}")))?;

        let mut accumulated = String::new();
        loop {
            let frame = read_next_frame(&mut reader, "invoke")?;
            if let Some(ref tf) = frame.text {
                accumulated.push_str(&tf.delta);
            }
            if frame.event.is_none() && !frame.ok {
                return Err(EvalError::Judge(format!(
                    "cozy-llama IPC invoke failed (reply=`{}`, code=`{}`): {}",
                    frame.reply, frame.code, frame.detail
                )));
            }
            if frame.reply == "invoke" {
                if !accumulated.is_empty() {
                    return Ok(accumulated);
                }
                let result_path = spool_path.join(RESULT_DOCUMENT);
                if result_path.is_file() {
                    let raw_doc = std::fs::read_to_string(&result_path)?;
                    if let Ok(doc) = serde_json::from_str::<Value>(&raw_doc)
                        && let Some(txt) = doc.get("text").and_then(Value::as_str)
                    {
                        return Ok(txt.to_owned());
                    }
                    return Ok(raw_doc);
                }
                return Err(EvalError::Judge(
                    "cozy-llama IPC invoke succeeded without emitting text deltas or result.canonical"
                        .into(),
                ));
            }
        }
    }

    fn complete_via_http(&self, req: &VlmRequest) -> Result<String> {
        let CozyLlamaTransport::OpenAiHttp {
            base_url,
            model,
            api_key,
            timeout_secs,
        } = &self.transport
        else {
            unreachable!();
        };

        let mut content = Vec::with_capacity(req.images.len() + 1);
        for img in &req.images {
            let png_bytes = encode_png_rgb(
                &img.image.data,
                img.image.width as u32,
                img.image.height as u32,
            )?;
            let b64 = base64::engine::general_purpose::STANDARD.encode(png_bytes);
            content.push(json!({
                "type": "image_url",
                "image_url": {
                    "url": format!("data:image/png;base64,{b64}")
                }
            }));
        }
        content.push(json!({
            "type": "text",
            "text": req.prompt,
        }));

        let url = format!("{base_url}/chat/completions");
        let body = json!({
            "model": model,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
            "seed": req.seed,
            "messages": [{
                "role": "user",
                "content": content,
            }],
        });

        let timeout = Duration::from_secs((*timeout_secs).max(1));
        let api_key_owned = api_key.clone();
        let run_http = move || -> Result<String> {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| EvalError::Judge(format!("failed to create tokio runtime: {e}")))?;

            rt.block_on(async move {
                let client = reqwest::Client::builder()
                    .timeout(timeout)
                    .build()
                    .map_err(|e| EvalError::Judge(format!("http client init failed: {e}")))?;

                let mut builder = client.post(&url).json(&body);
                if let Some(key) = api_key_owned
                    && !key.is_empty()
                {
                    builder = builder.bearer_auth(key);
                }

                let resp = builder.send().await.map_err(|e| {
                    EvalError::Judge(format!("HTTP VLM request to {url} failed: {e}"))
                })?;
                let status = resp.status();
                let text = resp
                    .text()
                    .await
                    .map_err(|e| EvalError::Judge(format!("failed to read HTTP VLM body: {e}")))?;
                if !status.is_success() {
                    return Err(EvalError::Judge(format!(
                        "HTTP VLM judge returned {status}: {}",
                        truncate_chars(&text, 300)
                    )));
                }
                let parsed: Value = serde_json::from_str(&text).map_err(|e| {
                    EvalError::Judge(format!("invalid JSON from HTTP VLM endpoint: {e}"))
                })?;
                let content_text = parsed
                    .pointer("/choices/0/message/content")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        EvalError::Judge(format!(
                            "HTTP VLM response missing /choices/0/message/content: {}",
                            truncate_chars(&text, 240)
                        ))
                    })?;
                Ok(content_text.to_owned())
            })
        };

        // Never panic if a caller invokes this synchronous trait inside an active Tokio runtime.
        if tokio::runtime::Handle::try_current().is_ok() {
            std::thread::spawn(run_http)
                .join()
                .map_err(|_| EvalError::Judge("HTTP VLM worker thread panicked".into()))?
        } else {
            run_http()
        }
    }
}

fn read_next_frame<R: std::io::Read>(reader: &mut R, stage: &str) -> Result<Frame> {
    let raw = read_frame(reader)
        .map_err(|e| EvalError::Judge(format!("ipc read during {stage} failed: {e}")))?
        .ok_or_else(|| {
            EvalError::Judge(format!("cozy-llama IPC closed unexpectedly during {stage}"))
        })?;
    serde_json::from_slice::<Frame>(&raw)
        .map_err(|e| EvalError::Judge(format!("invalid executor-api Frame during {stage}: {e}")))
}

pub(crate) fn read_reply<R: std::io::Read>(reader: &mut R, expected_reply: &str) -> Result<Frame> {
    loop {
        let frame = read_next_frame(reader, expected_reply)?;
        if frame.event.is_some() {
            continue;
        }
        if !frame.ok {
            return Err(EvalError::Judge(format!(
                "cozy-llama IPC `{expected_reply}` refused (reply=`{}`, code=`{}`): {}",
                frame.reply, frame.code, frame.detail
            )));
        }
        if frame.reply == expected_reply {
            return Ok(frame);
        }
    }
}

impl VlmJudgeBackend for CozyLlamaJudge {
    fn name(&self) -> &str {
        &self.label
    }

    fn complete(&self, request: &VlmRequest) -> Result<String> {
        match &self.transport {
            CozyLlamaTransport::ExecutorIpc { .. } => self.complete_via_ipc(request),
            CozyLlamaTransport::OpenAiHttp { .. } => self.complete_via_http(request),
        }
    }
}
