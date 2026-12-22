//! Native Rust **VIEScore (`SC` 0–10)** & frontier VLM-as-Judge client.
//!
//! Provides:
//! - Exact VIEScore track-specific rubrics for `TextToImage` (with DPG-Bench checklist support),
//!   `ReferenceIdentity`, `ImageEdit`, and `VideoGeneration`.
//! - Strict JSON parser that strips `<think>...</think>` reasoning blocks and Markdown code
//!   fences cleanly before parsing, with deterministic clamping to `[0.0, 10.0]`.
//! - Pluggable [`VlmJudgeBackend`] trait with [`HttpVlmJudge`]: OpenAI-compatible HTTP
//!   (`POST <base_url>/chat/completions`) against a separately run server such as stock
//!   `llama-server`, vLLM or a hosted API. The `cozy run` judge on cozy-llama was deleted
//!   (2026-12-22); other judge requests fail with [`VLM_JUDGE_UNAVAILABLE`] until the native judge
//!   lands (cr-434).

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strassen_media::{RgbImage, RoundingMode, encode_png_rgb, resize_lanczos3_rgb8};

use crate::manifest::{EvalItem, EvalTrack};
use crate::metrics::video::{
    VideoEvalConfig, VideoExtractionOutcome, extract_video_data, render_filmstrip,
};
use crate::{EvalError, Result};

/// Maximum image side (pixels) sent to the VLM judge (conserves visual token budget while
/// preserving detail).
pub const DEFAULT_VLM_MAX_SIDE: usize = 768;

/// Refusal for every VLM judge request until the native judge lands (cr-434).
pub const VLM_JUDGE_UNAVAILABLE: &str =
    "VLM judge unavailable: cozy-llama removed; native judge pending";

/// VLM evaluation rubric preset controlling prompt formatting and score parsing.
///
/// Every preset is a prompt rubric evaluated by the configured general VLM judge (never an
/// external reward model checkpoint).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VlmRubricPreset {
    /// Track-specific VIEScore Semantic Consistency (`SC` 0–10 + scene-aware `copy_paste_detected`).
    #[default]
    VieScore,
    /// Multi-dimensional VLM reward rubric (`alignment`, `coherence`, `style`, `overall`) &
    /// pairwise (`winner: 1|2|tie`) prompt across T2I, Ref-ID, Edit, and Video.
    VlmRewardRubric,
    /// Multi-dimensional VLM aesthetic & preference rubric (`preference_score` 0–10 +
    /// `aesthetic` + `alignment` + `artifact_free`).
    VlmAestheticRubric,
}

impl VlmRubricPreset {
    /// Canonical lowercase CLI slug (`"viescore"`, `"vlm-reward-rubric"`, `"vlm-aesthetic-rubric"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::VieScore => "viescore",
            Self::VlmRewardRubric => "vlm-reward-rubric",
            Self::VlmAestheticRubric => "vlm-aesthetic-rubric",
        }
    }
}

impl fmt::Display for VlmRubricPreset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for VlmRubricPreset {
    type Err = EvalError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "viescore" | "vie" | "vie-score" | "vie_score" => Ok(Self::VieScore),
            "vlm-reward-rubric" | "vlm_reward_rubric" => Ok(Self::VlmRewardRubric),
            "vlm-aesthetic-rubric" | "vlm_aesthetic_rubric" => Ok(Self::VlmAestheticRubric),
            "unified-reward" | "unified_reward" | "unifiedreward" | "unified-reward-2.0" => {
                Err(EvalError::Config(
                    "`--vlm-preset unified-reward` has been renamed to `vlm-reward-rubric`: \
                     this preset prompts a general VLM judge with a multi-dimensional rubric, \
                     not the UnifiedReward-2.0 reward model."
                        .into(),
                ))
            }
            "hpsv3" | "hps-v3" | "hps_v3" | "hpsv3++" => Err(EvalError::Config(
                "`--vlm-preset hpsv3` has been renamed to `vlm-aesthetic-rubric`: \
                 this preset prompts a general VLM judge with an aesthetic preference rubric, \
                 not the HPSv3 reward model."
                    .into(),
            )),
            other => Err(EvalError::Config(format!(
                "unknown --vlm-preset `{other}` (expected: viescore, vlm-reward-rubric, vlm-aesthetic-rubric)"
            ))),
        }
    }
}

/// Structured multi-dimensional VLM reward rubric output (all dimensions in `[0.0, 10.0]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VlmRewardRubricScore {
    pub alignment: f64,
    pub coherence: f64,
    pub style: f64,
    pub overall: f64,
    pub copy_paste_detected: bool,
    pub rationale: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub raw_response: String,
}

impl VlmRewardRubricScore {
    /// Convert to canonical [`VieScore`] (`sc = alignment`, `pq = Some(mean(coherence, style))`,
    /// `overall = overall`).
    pub fn to_viescore(&self) -> VieScore {
        VieScore {
            sc: self.alignment,
            pq: Some(round2((self.coherence + self.style) * 0.5)),
            overall: self.overall,
            copy_paste_detected: self.copy_paste_detected,
            rationale: self.rationale.clone(),
            raw_response: self.raw_response.clone(),
        }
    }

    /// Export named sub-component scores for `ItemEvalScore::extra_metrics`.
    pub fn to_components(&self) -> BTreeMap<String, f64> {
        let mut map = BTreeMap::new();
        map.insert("vlm_reward_rubric.alignment".to_owned(), self.alignment);
        map.insert("vlm_reward_rubric.coherence".to_owned(), self.coherence);
        map.insert("vlm_reward_rubric.style".to_owned(), self.style);
        map.insert("vlm_reward_rubric.overall".to_owned(), self.overall);
        map
    }
}

/// Structured VLM aesthetic & preference rubric output (all dimensions in `[0.0, 10.0]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VlmAestheticRubricScore {
    pub preference_score: f64,
    pub aesthetic: f64,
    pub alignment: f64,
    pub artifact_free: f64,
    pub copy_paste_detected: bool,
    pub rationale: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub raw_response: String,
}

impl VlmAestheticRubricScore {
    /// Convert to canonical [`VieScore`] (`sc = alignment`, `pq = Some(mean(aesthetic, artifact_free))`,
    /// `overall = preference_score`).
    pub fn to_viescore(&self) -> VieScore {
        VieScore {
            sc: self.alignment,
            pq: Some(round2((self.aesthetic + self.artifact_free) * 0.5)),
            overall: self.preference_score,
            copy_paste_detected: self.copy_paste_detected,
            rationale: self.rationale.clone(),
            raw_response: self.raw_response.clone(),
        }
    }

    /// Export named sub-component scores for `ItemEvalScore::extra_metrics`.
    pub fn to_components(&self) -> BTreeMap<String, f64> {
        let mut map = BTreeMap::new();
        map.insert(
            "vlm_aesthetic_rubric.preference_score".to_owned(),
            self.preference_score,
        );
        map.insert("vlm_aesthetic_rubric.aesthetic".to_owned(), self.aesthetic);
        map.insert("vlm_aesthetic_rubric.alignment".to_owned(), self.alignment);
        map.insert(
            "vlm_aesthetic_rubric.artifact_free".to_owned(),
            self.artifact_free,
        );
        map
    }
}

/// Blind pairwise winner choice returned by a VLM judge (`1`, `2`, or `tie`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PairwiseChoice {
    First,
    Second,
    Tie,
}

/// Parsed blind pairwise verdict from a VLM judge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairwiseVerdict {
    pub winner: PairwiseChoice,
    pub rationale: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub raw_response: String,
}

/// Hard upper bound on prompts packed into one judge call.
pub const MAX_VLM_BATCH_SIZE: usize = 16;

/// Default prompts packed into one judge call.
pub const DEFAULT_VLM_BATCH_SIZE: usize = 8;

/// Default max output tokens per VIEScore JSON verdict.
pub const DEFAULT_VLM_MAX_TOKENS: u32 = 512;

/// Default total attempts (initial call + retries) for transient VLM transport / JSON-parse errors.
pub const DEFAULT_VLM_MAX_RETRIES: usize = 3;

/// Exponential backoff delays (milliseconds) between VLM retry attempts (500ms, then 1500ms).
const VLM_RETRY_BACKOFF_MS: [u64; 2] = [500, 1500];

/// Structured VLM judge score (`SC` 0–10 primary adherence score; optional preset `pq`/`overall`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VieScore {
    /// Semantic Consistency (prompt following / identity + scene / edit accuracy) in `[0.0, 10.0]`.
    pub sc: f64,
    /// Optional legacy or preset-specific Perceptual Quality sub-score (`None` for SC-only VIEScore).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pq: Option<f64>,
    /// Primary summary score (`sc` for VIEScore; `preference_score` for `vlm-aesthetic-rubric`; `overall` for `vlm-reward-rubric`).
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
    /// Optional native video file paths (`.mp4`/`.mov`/`.webm`) passed directly to backends that
    /// support native video decoding.
    pub videos: Vec<PathBuf>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub seed: u32,
}

/// Pluggable multimodal VLM backend trait for VIEScore grading.
pub trait VlmJudgeBackend: Send + Sync {
    /// Human-readable backend name for protocol & scorecard reporting.
    fn name(&self) -> &str;

    /// Whether this backend natively accepts video file paths in [`VlmRequest::videos`].
    fn supports_native_video(&self) -> bool {
        false
    }

    /// Execute one deterministic multimodal completion and return the raw text response.
    fn complete(&self, request: &VlmRequest) -> Result<String>;

    /// Execute a batch of deterministic multimodal completions, preserving 1-to-1 ordering.
    ///
    /// Backends supporting native multi-prompt batching override this to pack up to
    /// [`MAX_VLM_BATCH_SIZE`] prompts per invocation.
    fn complete_batch(&self, requests: &[VlmRequest]) -> Result<Vec<String>> {
        requests.iter().map(|r| self.complete(r)).collect()
    }

    /// Maximum total attempts (initial attempt + retries) for transient VLM transport or
    /// JSON-parse failures.
    ///
    /// Defaults to `1` so deterministic mock/test backends never sleep or consume extra responses;
    /// [`HttpVlmJudge`] overrides this to [`DEFAULT_VLM_MAX_RETRIES`] (`3`).
    fn max_retry_attempts(&self) -> usize {
        1
    }

    /// Backoff delay before retry `retry_idx` (`0` = first retry at 500ms, `1` = second retry at 1500ms).
    fn retry_backoff(&self, retry_idx: usize) -> Duration {
        let ms = VLM_RETRY_BACKOFF_MS
            .get(retry_idx)
            .copied()
            .unwrap_or(1500);
        Duration::from_millis(ms)
    }
}

/// Execute one VLM request and parse its structured output, retrying up to
/// `backend.max_retry_attempts()` with exponential backoff when the VLM returns unparseable JSON.
///
/// Transport errors returned by `backend.complete` are propagated directly (transport backends
/// handle their own bounded HTTP/RPC retries so attempts never multiply).
pub(crate) fn complete_and_parse_with_retry<B, T, F>(
    backend: &B,
    request: &VlmRequest,
    mut parse: F,
) -> Result<T>
where
    B: VlmJudgeBackend,
    F: FnMut(&str) -> Result<T>,
{
    let max_attempts = backend.max_retry_attempts().max(1);
    let mut last_err: Option<EvalError> = None;
    for attempt in 0..max_attempts {
        if attempt > 0 {
            std::thread::sleep(backend.retry_backoff(attempt - 1));
        }
        let raw = if attempt == 0 {
            backend.complete(request)?
        } else {
            let mut retry_req = request.clone();
            retry_req.seed = request.seed.wrapping_add(attempt as u32);
            backend.complete(&retry_req)?
        };
        match parse(&raw) {
            Ok(parsed) => return Ok(parsed),
            Err(err) => {
                last_err = Some(err);
            }
        }
    }
    Err(last_err.unwrap_or_else(|| EvalError::Judge("VLM judge parse failed".into())))
}

/// Return `true` when `item` is a Reference-Identity item where one of the input reference images
/// IS the requested target scene/background (e.g. `omnicontext_scene_*`, `oc_scene_*`,
/// `scene_character`, `scene_object`, or `!item.expect_scene_change`).
///
/// On scene-reference items, matching the reference scene/background is expected and MUST NOT be
/// penalized as `copy_paste_detected`; instead, copy-paste applies only if the output returned an
/// unedited copy of a reference image without integrating the requested subject(s) or action.
pub fn is_scene_reference_item(item: &EvalItem) -> bool {
    if item.track != EvalTrack::ReferenceIdentity {
        return false;
    }
    if !item.expect_scene_change {
        return true;
    }
    let id_lower = item.id.to_ascii_lowercase();
    let cat_lower = item.category.to_ascii_lowercase();
    if cat_lower.starts_with("scene_")
        || cat_lower.contains("omnicontext_scene")
        || cat_lower.contains("scene_ref")
        || id_lower.starts_with("scene_")
        || id_lower.contains("omnicontext_scene")
        || id_lower.contains("oc_scene_")
    {
        return true;
    }
    !item.extra_references.is_empty()
        && (id_lower.contains("scene_") || cat_lower.contains("scene_"))
}

fn format_ref_image_list(ref_count: usize, output_label: &str, single_ref_desc: &str) -> String {
    let n = ref_count.max(1);
    if n == 1 {
        format!(
            "You are given TWO images:\n\
               - Image 1: {single_ref_desc}\n\
               - Image 2: {output_label}."
        )
    } else {
        let out_idx = n + 1;
        format!(
            "You are given {} images in order:\n\
               - Image 1..Image {n}: INPUT REFERENCES (Ref 1 through Ref {n}; inspect EVERY reference image, NOT only Image 1).\n\
               - Image {out_idx}: {output_label}.",
            out_idx
        )
    }
}

/// Build the track-specific VIEScore Semantic Consistency (`SC`) rubric prompt for `item` with
/// explicit `ref_count` (`Refs 1..N`).
pub fn build_viescore_prompt_with_refs(item: &EvalItem, ref_count: usize) -> String {
    let prompt_plain = item.effective_prompt_plain();

    match item.track {
        EvalTrack::TextToImage => {
            let mut extra = String::new();
            if !item.dpg_questions.is_empty() {
                extra.push_str("\nChecklist of key prompt propositions to verify:\n");
                for q in item.dpg_questions.iter().take(15) {
                    extra.push_str("  - ");
                    extra.push_str(&crate::protocols::format_dpg_question_for_vqa(q));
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
                 Score Semantic Consistency (`SC`) on a 0 to 10 scale (integers or 0.5 increments):\n\
                 - SC (Semantic Consistency / Prompt Following, 0-10): How accurately does the image satisfy EVERY detail \
                 in the prompt (objects, exact counts, spatial positions, colors/attributes, text spelling if requested, style)? \
                 0 = completely unrelated; 5 = partial match with notable missing/wrong elements; 10 = exact match.\n\n\
                 Respond ONLY with a valid JSON object:\n\
                 {{\"SC\": <number 0-10>, \"copy_paste_detected\": false, \"rationale\": \"<concise 1-2 sentence explanation>\"}}"
            )
        }
        EvalTrack::ReferenceIdentity => {
            let n = ref_count.max(1);
            let out_idx = n + 1;
            let media_header = format_ref_image_list(
                n,
                "The GENERATED OUTPUT",
                "The INPUT REFERENCE subject (person, animal, or object)",
            );
            let identity_rule = if n >= 2 {
                format!(
                    "- Does Image {out_idx} preserve the exact identity/appearance of EVERY requested subject, object, or scene across ALL input references (Image 1..Image {n})?"
                )
            } else {
                "- Does Image 2 preserve the exact identity (facial features, hair, markings, or object design) of Image 1?".to_owned()
            };
            let copy_paste_rule = if is_scene_reference_item(item) {
                format!(
                    "- SCENE-REFERENCE RULE: One of the input references IS the requested target scene/background — matching that scene/background is EXPECTED and MUST NOT be penalized as copy_paste_detected.\n\
                    - Set copy_paste_detected=true and SC <= 1 ONLY if Image {out_idx} returned an unedited copy of one of the reference images without placing/integrating the requested subject(s) or action."
                )
            } else {
                format!(
                    "- AND did Image {out_idx} genuinely place the subject(s) in the requested NEW scene, pose, lighting, or outfit?\n\
                    - CRITICAL FAILURE RULE: If Image {out_idx} simply copies/pastes an input reference with almost the same background/pose \
                 (ignoring the requested new scene), set copy_paste_detected=true and SC <= 1."
                )
            };
            format!(
                "You are an expert image-generation evaluator following the VIEScore subject-driven rubric.\n\
                 {media_header}\n\
                 Requested composition / scene / pose / outfit: {prompt_plain}\n\n\
                 Score Semantic Consistency (`SC`) on a 0 to 10 scale (integers or 0.5 increments):\n\
                 - SC (Semantic Consistency: Reference Fidelity + Prompt Following, 0-10):\n\
                    {identity_rule}\n\
                    {copy_paste_rule}\n\
                    - If Image {out_idx} follows the scene/action but loses the person/subject identity or omits a referenced element, cap SC <= 4.\n\n\
                 Respond ONLY with a valid JSON object:\n\
                 {{\"SC\": <number 0-10>, \"copy_paste_detected\": <true|false>, \"rationale\": \"<concise 1-2 sentence explanation>\"}}"
            )
        }
        EvalTrack::ImageEdit => {
            let n = ref_count.max(1);
            let out_idx = n + 1;
            let media_header = if n >= 2 {
                format!(
                    "You are given {out_idx} images in order:\n\
                       - Image 1: The ORIGINAL input image to edit.\n\
                       - Image 2..Image {n}: Additional INPUT REFERENCES referenced by the edit instruction (inspect ALL of them).\n\
                       - Image {out_idx}: The EDITED output image."
                )
            } else {
                "You are given TWO images:\n\
                   - Image 1: The ORIGINAL input image.\n\
                   - Image 2: The EDITED output image."
                    .to_owned()
            };
            let multi_ref_note = if n >= 2 {
                format!("\n                    - Were elements drawn from Image 2..Image {n} incorporated faithfully as instructed?")
            } else {
                String::new()
            };
            format!(
                "You are an expert image-editing evaluator following the VIEScore editing rubric.\n\
                 {media_header}\n\
                 Edit instruction: {prompt_plain}\n\n\
                 Score Semantic Consistency (`SC`) on a 0 to 10 scale (integers or 0.5 increments):\n\
                 - SC (Semantic Consistency: Edit Accuracy + Unedited Preservation, 0-10):\n\
                    - Was the requested edit executed accurately and completely?{multi_ref_note}\n\
                    - Were regions NOT supposed to change kept faithful to Image 1?\n\
                    - CRITICAL FAILURE RULE: If Image {out_idx} returned Image 1 virtually unchanged (ignoring the edit), \
                 set copy_paste_detected=true and SC <= 1.\n\n\
                 Respond ONLY with a valid JSON object:\n\
                 {{\"SC\": <number 0-10>, \"copy_paste_detected\": <true|false>, \"rationale\": \"<concise 1-2 sentence explanation>\"}}"
            )
        }
        EvalTrack::VideoGeneration => {
            format!(
                "You are an expert video-generation evaluator following the VIEScore rubric.\n\
                 You are given ordered frames or a keyframe strip from a generated video and its prompt.\n\
                 Prompt: {prompt_plain}\n\n\
                 Score Semantic Consistency (`SC`) on a 0 to 10 scale (integers or 0.5 increments):\n\
                 - SC (Semantic Consistency & Motion Adherence, 0-10): Does the clip faithfully depict all requested subjects, \
                 actions, camera movement, and hold them consistently from start to end without dropping content?\n\n\
                 Respond ONLY with a valid JSON object:\n\
                 {{\"SC\": <number 0-10>, \"copy_paste_detected\": false, \"rationale\": \"<concise 1-2 sentence explanation>\"}}"
            )
        }
    }
}

/// Build the track-specific VIEScore rubric prompt for `item`.
pub fn build_viescore_prompt(item: &EvalItem) -> String {
    build_viescore_prompt_with_refs(item, item.all_reference_paths().len())
}

pub use api::prompt_compiler::strip_think_blocks;

/// Collect all candidate balanced `{ ... }` JSON objects from `text`, trying fenced code blocks
/// first and then scanning the full string so non-JSON `{ref1}` tokens in preambles are skipped.
pub(crate) fn collect_json_candidates(text: &str) -> Vec<&str> {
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

/// Strictly parse a VIEScore JSON response (after stripping `<think>` blocks and Markdown fences).
///
/// Requires numeric `SC` (`0..=10`); optional `PQ` is parsed when present for backwards
/// compatibility, while `overall` equals `sc` directly.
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
        let pq_raw_opt = extract_numeric_field(obj, &["PQ", "pq", "perceptual_quality"]);

        if !sc_raw.is_finite() || pq_raw_opt.is_some_and(|p| !p.is_finite()) {
            return Err(EvalError::Judge(
                "VIEScore SC/PQ must be finite numbers".into(),
            ));
        }

        let sc = round2(sc_raw.clamp(0.0, 10.0));
        let pq = pq_raw_opt.map(|p| round2(p.clamp(0.0, 10.0)));
        let overall = sc;
        let copy_paste_detected = obj
            .get("copy_paste_detected")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let rationale = obj
            .get("rationale")
            .or_else(|| obj.get("reasoning"))
            .or_else(|| obj.get("explanation"))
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

/// Build the multi-dimensional VLM reward rubric prompt for `item` with `ref_count` references.
pub fn build_vlm_reward_rubric_prompt_with_refs(item: &EvalItem, ref_count: usize) -> String {
    let prompt_plain = item.effective_prompt_plain();
    let n = ref_count.max(1);
    let out_idx = n + 1;
    let media_intro = match item.track {
        EvalTrack::TextToImage => {
            "You are given ONE generated image and its text prompt.".to_owned()
        }
        EvalTrack::ReferenceIdentity => {
            let header = format_ref_image_list(
                n,
                "GENERATED OUTPUT",
                "INPUT REFERENCE subject",
            );
            let cp_note = if is_scene_reference_item(item) {
                format!(
                    "One of the input references IS the target scene/background — do NOT penalize matching that scene; set copy_paste_detected=true and alignment <= 1 ONLY if Image {out_idx} returned an unedited copy of a reference without integrating the requested subject(s)."
                )
            } else {
                format!(
                    "If Image {out_idx} merely copies an input reference without following the new scene, set copy_paste_detected=true and alignment <= 1."
                )
            };
            format!("{header}\n{cp_note}")
        }
        EvalTrack::ImageEdit => {
            let header = format_ref_image_list(n, "EDITED output image", "ORIGINAL input image");
            format!(
                "{header}\nVerify edit compliance across all references and preservation of unedited regions. If Image {out_idx} returned Image 1 virtually unchanged, set copy_paste_detected=true and alignment <= 1."
            )
        }
        EvalTrack::VideoGeneration => {
            "You are given a generated video (or ordered keyframe strip) and its prompt. Evaluate prompt alignment, spatio-temporal coherence across frames, and visual style/aesthetics.".to_owned()
        }
    };
    format!(
        "You are an expert multimodal quality evaluator using a multi-dimensional VLM quality rubric.\n\
         {media_intro}\n\
         Prompt: {prompt_plain}\n\n\
         Score FOUR dimensions on a 0 to 10 scale (integers or 0.5 increments):\n\
         1. alignment (0-10): Fidelity to the text prompt (and ALL reference inputs / edit instructions when applicable).\n\
         2. coherence (0-10): Physical, anatomical, spatial, and (for video) temporal coherence without artifacts.\n\
         3. style (0-10): Visual aesthetics, lighting, composition, texture, and stylistic fidelity.\n\
         4. overall (0-10): Holistic human-preference quality score combining alignment, coherence, and style.\n\n\
         Respond ONLY with a valid JSON object:\n\
         {{\"alignment\": <number 0-10>, \"coherence\": <number 0-10>, \"style\": <number 0-10>, \"overall\": <number 0-10>, \"copy_paste_detected\": <true|false>, \"rationale\": \"<concise 1-2 sentence explanation>\"}}"
    )
}

/// Build the multi-dimensional VLM reward rubric prompt for `item` across T2I, Ref-ID,
/// ImageEdit, and Video tracks.
pub fn build_vlm_reward_rubric_prompt(item: &EvalItem) -> String {
    build_vlm_reward_rubric_prompt_with_refs(item, item.all_reference_paths().len())
}

/// Build the VLM aesthetic & preference rubric prompt for `item` with `ref_count` references.
pub fn build_vlm_aesthetic_rubric_prompt_with_refs(item: &EvalItem, ref_count: usize) -> String {
    let prompt_plain = item.effective_prompt_plain();
    let n = ref_count.max(1);
    let out_idx = n + 1;
    let task_note = match item.track {
        EvalTrack::TextToImage => {
            "Evaluate the single generated image against the prompt.".to_owned()
        }
        EvalTrack::ReferenceIdentity => {
            let header = format_ref_image_list(n, "GENERATED OUTPUT", "INPUT REFERENCE subject");
            let cp_note = if is_scene_reference_item(item) {
                format!(
                    "One reference IS the target scene/background — do NOT penalize matching that scene; penalize identity loss or an unedited copy of a reference (copy_paste_detected=true) where Image {out_idx} omits the requested subject(s)."
                )
            } else {
                format!(
                    "Penalize identity loss or verbatim copy-paste of an input reference (set copy_paste_detected=true) in Image {out_idx}."
                )
            };
            format!("{header}\n{cp_note}")
        }
        EvalTrack::ImageEdit => {
            let header = format_ref_image_list(n, "EDITED output image", "ORIGINAL input image");
            format!(
                "{header}\nPenalize ignored edits in Image {out_idx} (set copy_paste_detected=true) or collateral distortion."
            )
        }
        EvalTrack::VideoGeneration => {
            "Evaluate the generated video (or ordered keyframe strip) for human visual preference, motion/temporal fidelity, and prompt alignment.".to_owned()
        }
    };
    format!(
        "You are an expert multimodal evaluator using a VLM aesthetic and human-preference rubric.\n\
         {task_note}\n\
         Prompt: {prompt_plain}\n\n\
         Score FOUR dimensions on a 0 to 10 scale (integers or 0.5 increments):\n\
         1. preference_score (0-10): Overall human preference score reflecting whether a discerning viewer would choose this output.\n\
         2. aesthetic (0-10): Composition, color harmony, lighting, detail, and artistic appeal.\n\
         3. alignment (0-10): Exact adherence to every entity, attribute, count, spatial relation, reference input, and text element in the prompt.\n\
         4. artifact_free (0-10): Absence of anatomical glitches, extra limbs, warped text, flicker, banding, or AI artifacts.\n\n\
         Respond ONLY with a valid JSON object:\n\
         {{\"preference_score\": <number 0-10>, \"aesthetic\": <number 0-10>, \"alignment\": <number 0-10>, \"artifact_free\": <number 0-10>, \"copy_paste_detected\": <true|false>, \"rationale\": \"<concise 1-2 sentence explanation>\"}}"
    )
}

/// Build the VLM aesthetic & preference rubric prompt for `item`.
pub fn build_vlm_aesthetic_rubric_prompt(item: &EvalItem) -> String {
    build_vlm_aesthetic_rubric_prompt_with_refs(item, item.all_reference_paths().len())
}

/// Build the pointwise prompt for `item` under the selected [`VlmRubricPreset`] and `ref_count`.
pub fn build_rubric_prompt_with_refs(
    item: &EvalItem,
    preset: VlmRubricPreset,
    ref_count: usize,
) -> String {
    match preset {
        VlmRubricPreset::VieScore => build_viescore_prompt_with_refs(item, ref_count),
        VlmRubricPreset::VlmRewardRubric => {
            build_vlm_reward_rubric_prompt_with_refs(item, ref_count)
        }
        VlmRubricPreset::VlmAestheticRubric => {
            build_vlm_aesthetic_rubric_prompt_with_refs(item, ref_count)
        }
    }
}

/// Build the pointwise prompt for `item` under the selected [`VlmRubricPreset`].
pub fn build_rubric_prompt(item: &EvalItem, preset: VlmRubricPreset) -> String {
    build_rubric_prompt_with_refs(item, preset, item.all_reference_paths().len())
}

/// Build a strictly blind pairwise comparison prompt supporting `0..=N` input references (`Images 1..N`)
/// followed by `CANDIDATE A` (`1`) and `CANDIDATE B` (`2`), never exposing model or checkpoint names.
pub fn build_pairwise_prompt_with_refs(
    item: &EvalItem,
    preset: VlmRubricPreset,
    ref_count: usize,
    is_video: bool,
) -> String {
    let prompt_plain = item.effective_prompt_plain();
    let kind = if is_video { "Video" } else { "Image" };
    let media_order = if ref_count >= 2 {
        let a_idx = ref_count + 1;
        let b_idx = ref_count + 2;
        format!(
            "You are given {} media inputs in order:\n\
               - Images 1..{ref_count}: INPUT REFERENCES (Ref 1 through Ref {ref_count}; inspect ALL references, NOT only Image 1).\n\
               - {kind} {a_idx} (CANDIDATE A, winner = 1): Candidate output 1.\n\
               - {kind} {b_idx} (CANDIDATE B, winner = 2): Candidate output 2.",
            b_idx
        )
    } else if ref_count == 1 {
        format!(
            "You are given THREE media inputs in order:\n\
               - Image 1: INPUT REFERENCE (original / subject reference image).\n\
               - {kind} 2 (CANDIDATE A, winner = 1): Candidate output 1.\n\
               - {kind} 3 (CANDIDATE B, winner = 2): Candidate output 2."
        )
    } else {
        format!(
            "You are given TWO candidate outputs in order:\n\
               - {kind} 1 (CANDIDATE A, winner = 1): Candidate output 1.\n\
               - {kind} 2 (CANDIDATE B, winner = 2): Candidate output 2."
        )
    };
    let criteria = match preset {
        VlmRubricPreset::VieScore => {
            "Compare Candidate A (1) and Candidate B (2) on Semantic Consistency (prompt/reference/edit fidelity, no verbatim copy-paste) AND overall visual realism, sharpness, anatomy, and absence of artifacts."
        }
        VlmRubricPreset::VlmRewardRubric => {
            "Compare Candidate A (1) and Candidate B (2) on multi-dimensional quality criteria: prompt/instruction alignment, visual/temporal coherence, aesthetic style, and overall human preference."
        }
        VlmRubricPreset::VlmAestheticRubric => {
            "Compare Candidate A (1) and Candidate B (2) on aesthetic preference criteria: overall human preference, aesthetic appeal, prompt alignment, and freedom from AI artifacts."
        }
    };
    let track_hint = match item.track {
        EvalTrack::TextToImage => "Task: Text-to-Image generation.",
        EvalTrack::ReferenceIdentity => {
            if is_scene_reference_item(item) {
                "Task: Multi-Reference Subject-in-Scene Composition (one reference IS the target scene/background — do NOT penalize matching that scene; verify ALL requested subjects/objects are faithfully preserved and naturally integrated rather than returning an unedited reference)."
            } else {
                "Task: Reference Subject Identity Preservation in a new scene (check ALL input references; penalize copy-paste or lost identity)."
            }
        }
        EvalTrack::ImageEdit => {
            "Task: Instruction-Based Image Editing (penalize ignored edits or distorted unedited regions)."
        }
        EvalTrack::VideoGeneration => {
            "Task: Video Generation (compare prompt fidelity, physical plausibility, temporal consistency, and visual quality)."
        }
    };
    format!(
        "You are an impartial blind pairwise evaluator comparing two generative outputs.\n\
         {track_hint}\n\
         {media_order}\n\
         Prompt: {prompt_plain}\n\n\
         {criteria}\n\
         ANTI-BIAS PROTOCOL: Evaluate Candidate A (1) and Candidate B (2) INDEPENDENTLY against the prompt and ALL input references BEFORE comparing them.\n\
         Do NOT favor Candidate B (2) / the later image due to recency, and do NOT favor minor sharpness or resolution differences.\n\
         Choose `1` if Candidate A is clearly better, `2` if Candidate B is clearly better, or `\"tie\"` if they are essentially equal.\n\n\
         Respond ONLY with a valid JSON object:\n\
         {{\"winner\": <1 | 2 | \"tie\">, \"rationale\": \"<concise 1-2 sentence explanation>\"}}"
    )
}

/// Build a strictly blind pairwise comparison prompt labeling the two candidates as
/// Candidate A (`1`) and Candidate B (`2`), never exposing model or checkpoint names.
pub fn build_pairwise_prompt(
    item: &EvalItem,
    preset: VlmRubricPreset,
    has_reference: bool,
    is_video: bool,
) -> String {
    let ref_count = if has_reference {
        item.all_reference_paths().len().max(1)
    } else {
        0
    };
    build_pairwise_prompt_with_refs(item, preset, ref_count, is_video)
}

/// Strictly parse a multi-dimensional VLM reward rubric JSON response.
pub fn parse_vlm_reward_rubric_response(raw: &str) -> Result<VlmRewardRubricScore> {
    let cleaned = strip_think_blocks(raw);
    let candidates = collect_json_candidates(&cleaned);
    if candidates.is_empty() {
        return Err(EvalError::Judge(format!(
            "vlm_reward_rubric response contained no JSON object: {}",
            truncate_chars(&cleaned, 240)
        )));
    }
    let mut last_err = None;
    for candidate in candidates {
        let val: Value = match serde_json::from_str(candidate) {
            Ok(v) => v,
            Err(e) => {
                last_err = Some(format!(
                    "failed to parse vlm_reward_rubric JSON `{}`: {e}",
                    truncate_chars(candidate, 240)
                ));
                continue;
            }
        };
        let Some(obj) = val.as_object() else {
            last_err = Some("vlm_reward_rubric JSON root must be an object".to_owned());
            continue;
        };
        let Some(align_raw) = extract_numeric_field(obj, &["alignment", "prompt_alignment", "SC", "sc"]) else {
            last_err = Some("vlm_reward_rubric JSON missing numeric `alignment` field".to_owned());
            continue;
        };
        let Some(coh_raw) = extract_numeric_field(obj, &["coherence", "visual_coherence", "PQ", "pq"]) else {
            last_err = Some("vlm_reward_rubric JSON missing numeric `coherence` field".to_owned());
            continue;
        };
        let Some(style_raw) = extract_numeric_field(obj, &["style", "aesthetics", "aesthetic"]) else {
            last_err = Some("vlm_reward_rubric JSON missing numeric `style` field".to_owned());
            continue;
        };
        let overall_raw = extract_numeric_field(obj, &["overall", "overall_score", "score"])
            .unwrap_or((align_raw + coh_raw + style_raw) / 3.0);

        if !align_raw.is_finite()
            || !coh_raw.is_finite()
            || !style_raw.is_finite()
            || !overall_raw.is_finite()
        {
            return Err(EvalError::Judge(
                "vlm_reward_rubric scores must be finite numbers".into(),
            ));
        }

        let alignment = round2(align_raw.clamp(0.0, 10.0));
        let coherence = round2(coh_raw.clamp(0.0, 10.0));
        let style = round2(style_raw.clamp(0.0, 10.0));
        let overall = round2(overall_raw.clamp(0.0, 10.0));
        let copy_paste_detected = obj
            .get("copy_paste_detected")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let rationale = obj
            .get("rationale")
            .or_else(|| obj.get("reasoning"))
            .or_else(|| obj.get("explanation"))
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("")
            .to_owned();

        return Ok(VlmRewardRubricScore {
            alignment,
            coherence,
            style,
            overall,
            copy_paste_detected,
            rationale: truncate_chars(&rationale, 400),
            raw_response: truncate_chars(raw, 1000),
        });
    }

    Err(EvalError::Judge(last_err.unwrap_or_else(|| {
        format!(
            "vlm_reward_rubric response contained no valid JSON object: {}",
            truncate_chars(&cleaned, 240)
        )
    })))
}

/// Strictly parse a VLM aesthetic & preference rubric JSON response.
pub fn parse_vlm_aesthetic_rubric_response(raw: &str) -> Result<VlmAestheticRubricScore> {
    let cleaned = strip_think_blocks(raw);
    let candidates = collect_json_candidates(&cleaned);
    if candidates.is_empty() {
        return Err(EvalError::Judge(format!(
            "vlm_aesthetic_rubric response contained no JSON object: {}",
            truncate_chars(&cleaned, 240)
        )));
    }
    let mut last_err = None;
    for candidate in candidates {
        let val: Value = match serde_json::from_str(candidate) {
            Ok(v) => v,
            Err(e) => {
                last_err = Some(format!(
                    "failed to parse vlm_aesthetic_rubric JSON `{}`: {e}",
                    truncate_chars(candidate, 240)
                ));
                continue;
            }
        };
        let Some(obj) = val.as_object() else {
            last_err = Some("vlm_aesthetic_rubric JSON root must be an object".to_owned());
            continue;
        };
        let Some(pref_raw) = extract_numeric_field(
            obj,
            &["preference_score", "preference", "overall"],
        ) else {
            last_err = Some("vlm_aesthetic_rubric JSON missing numeric `preference_score` field".to_owned());
            continue;
        };
        let Some(aes_raw) = extract_numeric_field(obj, &["aesthetic", "aesthetics"]) else {
            last_err = Some("vlm_aesthetic_rubric JSON missing numeric `aesthetic` field".to_owned());
            continue;
        };
        let Some(align_raw) = extract_numeric_field(obj, &["alignment", "prompt_alignment"]) else {
            last_err = Some("vlm_aesthetic_rubric JSON missing numeric `alignment` field".to_owned());
            continue;
        };
        let Some(art_raw) = extract_numeric_field(obj, &["artifact_free", "artifacts_free", "fidelity"]) else {
            last_err = Some("vlm_aesthetic_rubric JSON missing numeric `artifact_free` field".to_owned());
            continue;
        };

        if !pref_raw.is_finite()
            || !aes_raw.is_finite()
            || !align_raw.is_finite()
            || !art_raw.is_finite()
        {
            return Err(EvalError::Judge(
                "vlm_aesthetic_rubric scores must be finite numbers".into(),
            ));
        }

        let preference_score = round2(pref_raw.clamp(0.0, 10.0));
        let aesthetic = round2(aes_raw.clamp(0.0, 10.0));
        let alignment = round2(align_raw.clamp(0.0, 10.0));
        let artifact_free = round2(art_raw.clamp(0.0, 10.0));
        let copy_paste_detected = obj
            .get("copy_paste_detected")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let rationale = obj
            .get("rationale")
            .or_else(|| obj.get("reasoning"))
            .or_else(|| obj.get("explanation"))
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("")
            .to_owned();

        return Ok(VlmAestheticRubricScore {
            preference_score,
            aesthetic,
            alignment,
            artifact_free,
            copy_paste_detected,
            rationale: truncate_chars(&rationale, 400),
            raw_response: truncate_chars(raw, 1000),
        });
    }

    Err(EvalError::Judge(last_err.unwrap_or_else(|| {
        format!(
            "vlm_aesthetic_rubric response contained no valid JSON object: {}",
            truncate_chars(&cleaned, 240)
        )
    })))
}

/// Unified VLM score paired with optional preset-specific component metrics.
pub type ScoredWithComponents = (VieScore, BTreeMap<String, f64>);

/// Parse a pointwise VLM response according to `preset`, returning the unified [`VieScore`] plus
/// any preset-specific component breakdown map.
pub fn parse_rubric_response_with_components(
    raw: &str,
    preset: VlmRubricPreset,
) -> Result<ScoredWithComponents> {
    match preset {
        VlmRubricPreset::VieScore => Ok((parse_viescore_response(raw)?, BTreeMap::new())),
        VlmRubricPreset::VlmRewardRubric => {
            let ur = parse_vlm_reward_rubric_response(raw)?;
            Ok((ur.to_viescore(), ur.to_components()))
        }
        VlmRubricPreset::VlmAestheticRubric => {
            let aes = parse_vlm_aesthetic_rubric_response(raw)?;
            Ok((aes.to_viescore(), aes.to_components()))
        }
    }
}

/// Parse a pointwise VLM response according to `preset`, returning [`VieScore`].
pub fn parse_rubric_response(raw: &str, preset: VlmRubricPreset) -> Result<VieScore> {
    parse_rubric_response_with_components(raw, preset).map(|(score, _)| score)
}

/// Strictly parse a blind pairwise VLM verdict JSON (`{"winner": 1 | 2 | "tie", "rationale": ...}`).
pub fn parse_pairwise_verdict(raw: &str) -> Result<PairwiseVerdict> {
    let cleaned = strip_think_blocks(raw);
    let candidates = collect_json_candidates(&cleaned);
    if candidates.is_empty() {
        return Err(EvalError::Judge(format!(
            "pairwise VLM response contained no JSON object: {}",
            truncate_chars(&cleaned, 240)
        )));
    }
    let mut last_err = None;
    for candidate in candidates {
        let val: Value = match serde_json::from_str(candidate) {
            Ok(v) => v,
            Err(e) => {
                last_err = Some(format!(
                    "failed to parse pairwise JSON `{}`: {e}",
                    truncate_chars(candidate, 240)
                ));
                continue;
            }
        };
        let Some(obj) = val.as_object() else {
            last_err = Some("pairwise JSON root must be an object".to_owned());
            continue;
        };
        let Some(winner_val) = obj
            .get("winner")
            .or_else(|| obj.get("choice"))
            .or_else(|| obj.get("better"))
        else {
            last_err = Some("pairwise JSON missing `winner` field".to_owned());
            continue;
        };
        let winner = match winner_val {
            Value::Number(n) => match n.as_u64() {
                Some(1) => PairwiseChoice::First,
                Some(2) => PairwiseChoice::Second,
                Some(0) => PairwiseChoice::Tie,
                _ => {
                    last_err = Some(format!("invalid numeric pairwise winner `{n}`"));
                    continue;
                }
            },
            Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                "1" | "image 1" | "video 1" | "first" | "a" | "candidate 1" | "candidate a" => {
                    PairwiseChoice::First
                }
                "2" | "image 2" | "video 2" | "second" | "b" | "candidate 2" | "candidate b" => {
                    PairwiseChoice::Second
                }
                "tie" | "draw" | "equal" | "both" | "0" => PairwiseChoice::Tie,
                other => {
                    last_err = Some(format!("invalid string pairwise winner `{other}`"));
                    continue;
                }
            },
            _ => {
                last_err = Some("pairwise `winner` must be 1, 2, or \"tie\"".to_owned());
                continue;
            }
        };
        let rationale = obj
            .get("rationale")
            .or_else(|| obj.get("reasoning"))
            .or_else(|| obj.get("explanation"))
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("")
            .to_owned();
        return Ok(PairwiseVerdict {
            winner,
            rationale: truncate_chars(&rationale, 400),
            raw_response: truncate_chars(raw, 1000),
        });
    }

    Err(EvalError::Judge(last_err.unwrap_or_else(|| {
        format!(
            "pairwise VLM response contained no valid JSON verdict: {}",
            truncate_chars(&cleaned, 240)
        )
    })))
}

pub(crate) fn extract_numeric_field(obj: &serde_json::Map<String, Value>, keys: &[&str]) -> Option<f64> {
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

pub(crate) fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for ch in s.chars().take(max_chars) {
        out.push(ch);
    }
    out
}

pub(crate) fn resize_for_vlm(img: &RgbImage, max_side: usize) -> Result<RgbImage> {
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

/// Normalize two pairwise Arena candidate images to a shared maximum edge before VLM judging
/// so a higher-resolution render (e.g. 4 MP) never enjoys a resolution/sharpness advantage over
/// a lower-resolution render (e.g. 1 MP) on tied semantic quality.
pub fn normalize_pair_for_arena(
    first: &RgbImage,
    second: &RgbImage,
    max_side: usize,
) -> Result<(RgbImage, RgbImage)> {
    first.validate()?;
    second.validate()?;
    let edge_a = first.width.max(first.height);
    let edge_b = second.width.max(second.height);
    let common_edge = edge_a.min(edge_b);
    let target_edge = if max_side > 0 {
        common_edge.min(max_side)
    } else {
        common_edge
    };
    Ok((
        resize_for_vlm(first, target_edge)?,
        resize_for_vlm(second, target_edge)?,
    ))
}

/// Media payload for one item queued in [`VieScoreJudge::judge_batch`].
#[derive(Debug, Clone)]
pub enum VlmBatchMedia<'a> {
    /// Single rendered RGB image (T2I, Ref-ID, ImageEdit, or pre-rendered filmstrip).
    Image(&'a RgbImage),
    /// Ordered video keyframes rendered into a horizontal filmstrip before judging.
    VideoFrames(&'a [RgbImage]),
    /// Native video file path (`.mp4`/`.mov`/`.webm`). Sent directly in `videos: [path]` on
    /// backends supporting native video, or via keyframe filmstrip fallback
    /// on image-only backends.
    VideoFile(&'a Path),
}

/// One multimodal evaluation item queued for batched VIEScore judging via
/// [`VieScoreJudge::judge_batch`].
#[derive(Debug, Clone)]
pub struct VlmBatchItem<'a> {
    pub item: &'a EvalItem,
    pub media: VlmBatchMedia<'a>,
    /// All input reference images in binding order (`ref1`, `ref2`, ..., `refN`).
    pub references: Vec<&'a RgbImage>,
}

/// High-level VIEScore / VLM rubric judge wrapping any [`VlmJudgeBackend`].
pub struct VieScoreJudge<B: VlmJudgeBackend> {
    backend: B,
    preset: VlmRubricPreset,
    max_side: usize,
    max_tokens: u32,
}

impl<B: VlmJudgeBackend> VieScoreJudge<B> {
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            preset: VlmRubricPreset::VieScore,
            max_side: DEFAULT_VLM_MAX_SIDE,
            max_tokens: DEFAULT_VLM_MAX_TOKENS,
        }
    }

    pub fn with_preset(mut self, preset: VlmRubricPreset) -> Self {
        self.preset = preset;
        self
    }

    pub fn preset(&self) -> VlmRubricPreset {
        self.preset
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn max_side(&self) -> usize {
        self.max_side
    }

    pub fn max_tokens(&self) -> u32 {
        self.max_tokens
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

    pub fn supports_native_video(&self) -> bool {
        self.backend.supports_native_video()
    }

    fn build_image_request(
        &self,
        item: &EvalItem,
        output: &RgbImage,
        references: &[&RgbImage],
    ) -> Result<VlmRequest> {
        let mut images = Vec::with_capacity(references.len() + 1);
        for (idx, &ref_img) in references.iter().enumerate() {
            let id = if references.len() == 1 {
                "ref".to_owned()
            } else {
                format!("ref_{}", idx + 1)
            };
            images.push(VlmImage {
                id,
                image: resize_for_vlm(ref_img, self.max_side)?,
            });
        }
        // Horizontal video filmstrips are much wider than square images; allow a wider max side so
        // each keyframe in an 8-frame strip stays legible to Qwen-VL / Qwen3.5.
        let out_max_side = if item.track == EvalTrack::VideoGeneration {
            self.max_side.max(1536)
        } else {
            self.max_side
        };
        images.push(VlmImage {
            id: "output".to_owned(),
            image: resize_for_vlm(output, out_max_side)?,
        });

        Ok(VlmRequest {
            prompt: build_rubric_prompt_with_refs(item, self.preset, references.len()),
            images,
            videos: Vec::new(),
            max_tokens: self.max_tokens,
            temperature: 0.0,
            seed: 0,
        })
    }

    fn build_video_file_request(
        &self,
        item: &EvalItem,
        video_path: &Path,
        references: &[&RgbImage],
    ) -> Result<VlmRequest> {
        if !video_path.is_file() {
            return Err(EvalError::Judge(format!(
                "video file does not exist for VLM judging: {}",
                video_path.display()
            )));
        }
        if self.backend.supports_native_video() {
            let mut images = Vec::with_capacity(references.len());
            for (idx, &ref_img) in references.iter().enumerate() {
                let id = if references.len() == 1 {
                    "ref".to_owned()
                } else {
                    format!("ref_{}", idx + 1)
                };
                images.push(VlmImage {
                    id,
                    image: resize_for_vlm(ref_img, self.max_side)?,
                });
            }
            let abs_video = video_path
                .canonicalize()
                .or_else(|_| std::path::absolute(video_path))?;
            Ok(VlmRequest {
                prompt: build_rubric_prompt_with_refs(item, self.preset, references.len()),
                images,
                videos: vec![abs_video],
                max_tokens: self.max_tokens,
                temperature: 0.0,
                seed: 0,
            })
        } else {
            match extract_video_data(video_path, &VideoEvalConfig::default())? {
                VideoExtractionOutcome::Extracted(data) => {
                    let filmstrip = render_filmstrip(&data.keyframes, 192, 0, 4)?;
                    self.build_image_request(item, &filmstrip, references)
                }
                VideoExtractionOutcome::ToolUnavailable(reason) => Err(EvalError::Judge(format!(
                    "VLM backend `{}` does not support native video files and video decoding is unavailable ({reason}) for {}",
                    self.backend.name(),
                    video_path.display()
                ))),
            }
        }
    }

    fn build_batch_request(&self, entry: &VlmBatchItem<'_>) -> Result<VlmRequest> {
        match entry.media {
            VlmBatchMedia::Image(img) => self.build_image_request(entry.item, img, &entry.references),
            VlmBatchMedia::VideoFrames(frames) => {
                let filmstrip = render_filmstrip(frames, 192, 0, 4)?;
                self.build_image_request(entry.item, &filmstrip, &entry.references)
            }
            VlmBatchMedia::VideoFile(path) => {
                self.build_video_file_request(entry.item, path, &entry.references)
            }
        }
    }

    /// Judge an item using `output` and all input `references` (`Refs 1..N`).
    pub fn judge_item_with_refs(
        &self,
        item: &EvalItem,
        output: &RgbImage,
        references: &[&RgbImage],
    ) -> Result<VieScore> {
        let request = self.build_image_request(item, output, references)?;
        complete_and_parse_with_retry(&self.backend, &request, |raw| {
            parse_rubric_response(raw, self.preset)
        })
    }

    /// Judge an item using `output` (and optional single `reference` for Ref-ID / Edit / I2V tracks).
    pub fn judge_item(
        &self,
        item: &EvalItem,
        output: &RgbImage,
        reference: Option<&RgbImage>,
    ) -> Result<VieScore> {
        let refs: Vec<&RgbImage> = reference.into_iter().collect();
        self.judge_item_with_refs(item, output, &refs)
    }

    /// Judge an item and return both [`VieScore`] and any preset-specific component scores.
    pub fn judge_item_with_components(
        &self,
        item: &EvalItem,
        output: &RgbImage,
        reference: Option<&RgbImage>,
    ) -> Result<ScoredWithComponents> {
        let refs: Vec<&RgbImage> = reference.into_iter().collect();
        let request = self.build_image_request(item, output, &refs)?;
        complete_and_parse_with_retry(&self.backend, &request, |raw| {
            parse_rubric_response_with_components(raw, self.preset)
        })
    }

    /// Alias for [`VieScoreJudge::judge_item`] for image evaluation.
    pub fn judge_image(
        &self,
        item: &EvalItem,
        output: &RgbImage,
        reference: Option<&RgbImage>,
    ) -> Result<VieScore> {
        self.judge_item(item, output, reference)
    }

    /// Render an ordered keyframe sequence into a horizontal filmstrip and score it under the
    /// configured [`VlmRubricPreset`].
    pub fn judge_video_frames(
        &self,
        item: &EvalItem,
        frames: &[RgbImage],
        reference: Option<&RgbImage>,
    ) -> Result<VieScore> {
        let filmstrip = render_filmstrip(frames, 192, 0, 4)?;
        self.judge_item(item, &filmstrip, reference)
    }

    /// Judge a rendered video file (`.mp4`/`.mov`/`.webm`).
    ///
    /// On backends supporting native video,
    /// passes the video path directly via `videos: [path]`; on image-only backends, falls back to
    /// keyframe filmstrip extraction.
    pub fn judge_video_file(
        &self,
        item: &EvalItem,
        video_path: &Path,
        reference: Option<&RgbImage>,
    ) -> Result<VieScore> {
        let refs: Vec<&RgbImage> = reference.into_iter().collect();
        let request = self.build_video_file_request(item, video_path, &refs)?;
        complete_and_parse_with_retry(&self.backend, &request, |raw| {
            parse_rubric_response(raw, self.preset)
        })
    }

    /// Judge a batch of multimodal items, returning both [`VieScore`] and preset-specific component
    /// scores per item so a single malformed JSON response never aborts the rest of a batch.
    pub fn judge_batch_results_with_components(
        &self,
        batch: &[VlmBatchItem<'_>],
    ) -> Result<Vec<Result<ScoredWithComponents>>> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let mut requests = Vec::with_capacity(batch.len());
        for entry in batch {
            requests.push(self.build_batch_request(entry)?);
        }
        let raw_responses = self.backend.complete_batch(&requests)?;
        if raw_responses.len() != batch.len() {
            return Err(EvalError::Judge(format!(
                "VLM backend `{}` returned {} responses for {} batched items",
                self.backend.name(),
                raw_responses.len(),
                batch.len()
            )));
        }
        let max_attempts = self.backend.max_retry_attempts().max(1);
        Ok(batch
            .iter()
            .enumerate()
            .zip(raw_responses.iter())
            .map(|((idx, entry), raw)| {
                let first = parse_rubric_response_with_components(raw, self.preset);
                if first.is_ok() || max_attempts <= 1 {
                    return first.map_err(|err| {
                        EvalError::Judge(format!(
                            "VLM parse failed for batch[{idx}] item `{}`: {err}",
                            entry.item.id
                        ))
                    });
                }
                let mut last_err = first.unwrap_err();
                for attempt in 1..max_attempts {
                    std::thread::sleep(self.backend.retry_backoff(attempt - 1));
                    let mut retry_req = requests[idx].clone();
                    retry_req.seed = requests[idx].seed.wrapping_add(attempt as u32);
                    match self.backend.complete(&retry_req) {
                        Ok(retry_raw) => {
                            match parse_rubric_response_with_components(&retry_raw, self.preset) {
                                Ok(ok) => return Ok(ok),
                                Err(err) => last_err = err,
                            }
                        }
                        Err(err) => {
                            last_err = err;
                            break;
                        }
                    }
                }
                Err(EvalError::Judge(format!(
                    "VLM parse failed for batch[{idx}] item `{}`: {last_err}",
                    entry.item.id
                )))
            })
            .collect())
    }

    /// Judge a batch of multimodal items in one or more batched backend invocations,
    /// returning per-item [`Result<VieScore>`] so a single malformed JSON response never aborts
    /// the rest of a batch.
    pub fn judge_batch_results(&self, batch: &[VlmBatchItem<'_>]) -> Result<Vec<Result<VieScore>>> {
        Ok(self
            .judge_batch_results_with_components(batch)?
            .into_iter()
            .map(|r| r.map(|(score, _)| score))
            .collect())
    }

    /// Judge a batch of multimodal items, failing if any item in the batch fails to parse.
    pub fn judge_batch(&self, batch: &[VlmBatchItem<'_>]) -> Result<Vec<VieScore>> {
        self.judge_batch_results(batch)?
            .into_iter()
            .collect()
    }
}

/// Deterministic judge over an OpenAI-compatible endpoint (`POST <base_url>/chat/completions`)
/// served by a separate, unlinked process (stock `llama-server`, vLLM, hosted APIs). Sends
/// images only, so video is judged through keyframe filmstrips.
#[derive(Debug, Clone)]
pub struct HttpVlmJudge {
    label: String,
    base_url: String,
    model: String,
    api_key: Option<String>,
}

impl HttpVlmJudge {
    /// Judge with `model` at `base_url` (e.g. `http://127.0.0.1:8080/v1`).
    pub fn new(base_url: &str, model: &str, api_key: Option<String>) -> Self {
        let base_url = base_url.trim_end_matches('/').to_owned();
        Self {
            label: format!("http:{model}@{base_url}"),
            base_url,
            model: model.to_owned(),
            api_key,
        }
    }
}

impl VlmJudgeBackend for HttpVlmJudge {
    fn name(&self) -> &str {
        &self.label
    }

    fn complete(&self, req: &VlmRequest) -> Result<String> {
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

        let url = format!("{}/chat/completions", self.base_url);
        let body = json!({
            "model": self.model,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
            "seed": req.seed,
            "messages": [{
                "role": "user",
                "content": content,
            }],
        });

        let timeout = Duration::from_secs(120);
        let api_key_owned = self.api_key.clone();
        let max_attempts = DEFAULT_VLM_MAX_RETRIES;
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

                let mut last_err: Option<EvalError> = None;
                for attempt in 0..max_attempts {
                    if attempt > 0 {
                        let delay_ms = VLM_RETRY_BACKOFF_MS
                            .get(attempt - 1)
                            .copied()
                            .unwrap_or(1500);
                        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    }

                    let mut builder = client.post(&url).json(&body);
                    if let Some(ref key) = api_key_owned
                        && !key.is_empty()
                    {
                        builder = builder.bearer_auth(key);
                    }

                    let resp = match builder.send().await {
                        Ok(r) => r,
                        Err(e) => {
                            last_err = Some(EvalError::Judge(format!(
                                "HTTP VLM request to {url} failed: {e}"
                            )));
                            continue;
                        }
                    };
                    let status = resp.status();
                    let text = match resp.text().await {
                        Ok(t) => t,
                        Err(e) => {
                            last_err = Some(EvalError::Judge(format!(
                                "failed to read HTTP VLM body: {e}"
                            )));
                            continue;
                        }
                    };
                    if !status.is_success() {
                        let err = EvalError::Judge(format!(
                            "HTTP VLM judge returned {status}: {}",
                            truncate_chars(&text, 300)
                        ));
                        let retryable = status.is_server_error()
                            || status.as_u16() == 408
                            || status.as_u16() == 429;
                        if retryable {
                            last_err = Some(err);
                            continue;
                        }
                        return Err(err);
                    }
                    let parsed: Value = match serde_json::from_str(&text) {
                        Ok(v) => v,
                        Err(e) => {
                            last_err = Some(EvalError::Judge(format!(
                                "invalid JSON from HTTP VLM endpoint: {e}"
                            )));
                            continue;
                        }
                    };
                    if let Some(content_text) = parsed
                        .pointer("/choices/0/message/content")
                        .and_then(Value::as_str)
                    {
                        return Ok(content_text.to_owned());
                    }
                    last_err = Some(EvalError::Judge(format!(
                        "HTTP VLM response missing /choices/0/message/content: {}",
                        truncate_chars(&text, 240)
                    )));
                }
                Err(last_err.unwrap_or_else(|| {
                    EvalError::Judge(format!(
                        "HTTP VLM request to {url} failed after {max_attempts} attempt(s)"
                    ))
                }))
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

    fn max_retry_attempts(&self) -> usize {
        DEFAULT_VLM_MAX_RETRIES
    }
}

impl<B: VlmJudgeBackend + ?Sized> VlmJudgeBackend for &B {
    fn name(&self) -> &str {
        (**self).name()
    }

    fn supports_native_video(&self) -> bool {
        (**self).supports_native_video()
    }

    fn complete(&self, request: &VlmRequest) -> Result<String> {
        (**self).complete(request)
    }

    fn complete_batch(&self, requests: &[VlmRequest]) -> Result<Vec<String>> {
        (**self).complete_batch(requests)
    }

    fn max_retry_attempts(&self) -> usize {
        (**self).max_retry_attempts()
    }

    fn retry_backoff(&self, retry_idx: usize) -> Duration {
        (**self).retry_backoff(retry_idx)
    }
}

impl<B: VlmJudgeBackend + ?Sized> VlmJudgeBackend for Box<B> {
    fn name(&self) -> &str {
        (**self).name()
    }

    fn supports_native_video(&self) -> bool {
        (**self).supports_native_video()
    }

    fn complete(&self, request: &VlmRequest) -> Result<String> {
        (**self).complete(request)
    }

    fn complete_batch(&self, requests: &[VlmRequest]) -> Result<Vec<String>> {
        (**self).complete_batch(requests)
    }

    fn max_retry_attempts(&self) -> usize {
        (**self).max_retry_attempts()
    }

    fn retry_backoff(&self, retry_idx: usize) -> Duration {
        (**self).retry_backoff(retry_idx)
    }
}
