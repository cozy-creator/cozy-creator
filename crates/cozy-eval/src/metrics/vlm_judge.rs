//! Native Rust **VIEScore (`SC` 0–10)** & frontier VLM-as-Judge client.
//!
//! Provides:
//! - Exact VIEScore track-specific rubrics for `TextToImage` (with DPG-Bench checklist support),
//!   `ReferenceIdentity`, `ImageEdit`, and `VideoGeneration`.
//! - Strict JSON parser that strips `<think>...</think>` reasoning blocks and Markdown code
//!   fences cleanly before parsing, with deterministic clamping to `[0.0, 10.0]`.
//! - Pluggable [`VlmJudgeBackend`] trait.
//! - Built-in [`CozyLlamaJudge`] supporting:
//!   1. Native batched `cozy run qwen3.5/ask` (also supports `qwen3/ask` and `qwen3.6/ask`) via
//!      [`VlmBackend::CozyRun`] — runs directly on any Cozy machine (`--vlm-machine`), packing
//!      up to 16 multimodal prompts (images and/or native `.mp4` videos) per single GPU call!
//!   2. Native `cozy-llama` `executor-api` IPC (`Hello -> Start -> [Load] -> PrepareRequest("generate")
//!      -> Invoke`) over `platform::ipc::LocalStream` (Unix socket / Windows Named Pipe) with
//!      `temperature = 0.0` — talks directly to `Qwen2.5-VL-7B` running in `cozy-llama`!
//!   3. OpenAI-compatible HTTP (`POST <base_url>/chat/completions`, `temperature = 0.0`) via
//!      workspace `reqwest` for local `llama-server` / vLLM / remote judge endpoints.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::str::FromStr;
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
use crate::metrics::video::{
    VideoEvalConfig, VideoExtractionOutcome, extract_video_data, render_filmstrip,
};
use crate::runner::{ensure_isolated_project, resolve_cozy_bin, run_command_with_timeout};
use crate::{EvalError, Result};

static IPC_REQ_SEQ: AtomicU64 = AtomicU64::new(1);

/// Maximum image side (pixels) sent to the VLM judge (conserves visual token budget while
/// preserving detail).
pub const DEFAULT_VLM_MAX_SIDE: usize = 768;

/// Default Cozy built-in VLM entrypoint for `--vlm-machine`.
///
/// Recommended general multimodal judge (`Qwen3.6-35B-A3B` via `qwen3.6/ask`); still accepts
/// `qwen3.5/ask`, `qwen3/ask`, or any validated `<pkg>/<fn>` such as future `qwen4/ask`.
pub const DEFAULT_COZY_VLM_TARGET: &str = "qwen3.6/ask";

/// VLM evaluation rubric preset controlling prompt formatting and score parsing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VlmRubricPreset {
    /// Track-specific VIEScore Semantic Consistency (`SC` 0–10 + scene-aware `copy_paste_detected`).
    #[default]
    VieScore,
    /// `UnifiedReward-2.0-qwen` pointwise (`alignment`, `coherence`, `style`, `overall`) &
    /// pairwise (`winner: 1|2|tie`) rubric across T2I, Ref-ID, Edit, and Video.
    UnifiedReward,
    /// `HPSv3` / `HPSv3++` wide-spectrum human-preference rubric (`preference_score` 0–10 +
    /// `aesthetic` + `alignment` + `artifact_free`).
    HpsV3,
}

impl VlmRubricPreset {
    /// Canonical lowercase CLI slug (`"viescore"`, `"unified-reward"`, `"hpsv3"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::VieScore => "viescore",
            Self::UnifiedReward => "unified-reward",
            Self::HpsV3 => "hpsv3",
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
            "unified-reward" | "unified_reward" | "unifiedreward" | "unified-reward-2.0" => {
                Ok(Self::UnifiedReward)
            }
            "hpsv3" | "hps-v3" | "hps_v3" | "hpsv3++" => Ok(Self::HpsV3),
            other => Err(EvalError::Config(format!(
                "unknown --vlm-preset `{other}` (expected: viescore, unified-reward, hpsv3)"
            ))),
        }
    }
}

/// Structured `UnifiedReward-2.0-qwen` pointwise output (all dimensions in `[0.0, 10.0]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnifiedRewardScore {
    pub alignment: f64,
    pub coherence: f64,
    pub style: f64,
    pub overall: f64,
    pub copy_paste_detected: bool,
    pub rationale: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub raw_response: String,
}

impl UnifiedRewardScore {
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
        map.insert("unified_reward.alignment".to_owned(), self.alignment);
        map.insert("unified_reward.coherence".to_owned(), self.coherence);
        map.insert("unified_reward.style".to_owned(), self.style);
        map.insert("unified_reward.overall".to_owned(), self.overall);
        map
    }
}

/// Structured `HPSv3` / `HPSv3++` wide-spectrum human-preference output (all dimensions in `[0.0, 10.0]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HpsV3Score {
    pub preference_score: f64,
    pub aesthetic: f64,
    pub alignment: f64,
    pub artifact_free: f64,
    pub copy_paste_detected: bool,
    pub rationale: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub raw_response: String,
}

impl HpsV3Score {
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
            "hpsv3.preference_score".to_owned(),
            self.preference_score,
        );
        map.insert("hpsv3.aesthetic".to_owned(), self.aesthetic);
        map.insert("hpsv3.alignment".to_owned(), self.alignment);
        map.insert("hpsv3.artifact_free".to_owned(), self.artifact_free);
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

/// Hard upper bound on prompts per single `qwen3.5/ask` (`qwen3/ask`, `qwen3.6/ask`) call.
pub const MAX_COZY_RUN_BATCH_SIZE: usize = 16;

/// Default batch size for `--vlm-machine` judging.
pub const DEFAULT_COZY_VLM_BATCH_SIZE: usize = 8;

/// Default max output tokens per VIEScore JSON verdict.
pub const DEFAULT_VLM_MAX_TOKENS: u32 = 512;

/// Structured VLM judge score (`SC` 0–10 primary adherence score; optional preset `pq`/`overall`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VieScore {
    /// Semantic Consistency (prompt following / identity + scene / edit accuracy) in `[0.0, 10.0]`.
    pub sc: f64,
    /// Optional legacy or preset-specific Perceptual Quality sub-score (`None` for SC-only VIEScore).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pq: Option<f64>,
    /// Primary summary score (`sc` for VIEScore; `preference_score` for HPSv3; `overall` for UnifiedReward).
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
    /// support native video decoding (e.g. `VlmBackend::CozyRun` targeting `qwen3.5/ask`).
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
    /// Backends supporting native multi-prompt batching (such as [`VlmBackend::CozyRun`] calling
    /// `qwen3.5/ask`) override this method to pack up to 16 prompts per GPU invocation.
    fn complete_batch(&self, requests: &[VlmRequest]) -> Result<Vec<String>> {
        requests.iter().map(|r| self.complete(r)).collect()
    }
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

/// Format a VLM rubric prompt into Qwen3.5 / Qwen-VL ChatML with 1:1 `<__media__>` image markers
/// inside the user turn and an empty `<think>\n\n</think>\n\n` block (`enable_thinking=False`) so
/// reasoning-capable models such as `Qwen3.5-9B` emit the VIEScore JSON directly instead of
/// exhausting `max_tokens` inside `<think>`.
///
/// Leaves prompts that already contain `<|im_start|>` untouched.
pub fn format_ipc_vlm_chat_prompt(prompt: &str, image_count: usize) -> String {
    const MEDIA_MARKER: &str = "<__media__>";
    if prompt.contains("<|im_start|>") {
        return prompt.to_owned();
    }
    let mut media_prefix = String::with_capacity(image_count * MEDIA_MARKER.len());
    for _ in 0..image_count {
        media_prefix.push_str(MEDIA_MARKER);
    }
    let clean_prompt = prompt.replace(MEDIA_MARKER, "");
    format!(
        "<|im_start|>user\n{media_prefix}{clean_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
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

/// Build the `UnifiedReward-2.0-qwen` pointwise evaluation prompt for `item` with `ref_count` references.
pub fn build_unified_reward_prompt_with_refs(item: &EvalItem, ref_count: usize) -> String {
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
        "You are an expert multimodal quality evaluator using the UnifiedReward-2.0 rubric.\n\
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

/// Build the `UnifiedReward-2.0-qwen` pointwise evaluation prompt for `item` across T2I, Ref-ID,
/// ImageEdit, and Video tracks.
pub fn build_unified_reward_prompt(item: &EvalItem) -> String {
    build_unified_reward_prompt_with_refs(item, item.all_reference_paths().len())
}

/// Build the `HPSv3` / `HPSv3++` wide-spectrum human-preference rubric prompt for `item` with `ref_count` references.
pub fn build_hpsv3_prompt_with_refs(item: &EvalItem, ref_count: usize) -> String {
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
        "You are an expert human-preference evaluator following the HPSv3 / HPSv3++ wide-spectrum rubric.\n\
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

/// Build the `HPSv3` / `HPSv3++` wide-spectrum human-preference rubric prompt for `item`.
pub fn build_hpsv3_prompt(item: &EvalItem) -> String {
    build_hpsv3_prompt_with_refs(item, item.all_reference_paths().len())
}

/// Build the pointwise prompt for `item` under the selected [`VlmRubricPreset`] and `ref_count`.
pub fn build_rubric_prompt_with_refs(
    item: &EvalItem,
    preset: VlmRubricPreset,
    ref_count: usize,
) -> String {
    match preset {
        VlmRubricPreset::VieScore => build_viescore_prompt_with_refs(item, ref_count),
        VlmRubricPreset::UnifiedReward => build_unified_reward_prompt_with_refs(item, ref_count),
        VlmRubricPreset::HpsV3 => build_hpsv3_prompt_with_refs(item, ref_count),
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
        VlmRubricPreset::UnifiedReward => {
            "Compare Candidate A (1) and Candidate B (2) on UnifiedReward-2.0 criteria: prompt/instruction alignment, visual/temporal coherence, aesthetic style, and overall human preference."
        }
        VlmRubricPreset::HpsV3 => {
            "Compare Candidate A (1) and Candidate B (2) on HPSv3 wide-spectrum human preference criteria: overall human preference, aesthetic appeal, prompt alignment, and freedom from AI artifacts."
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

/// Strictly parse a `UnifiedReward-2.0-qwen` pointwise JSON response.
pub fn parse_unified_reward_response(raw: &str) -> Result<UnifiedRewardScore> {
    let cleaned = strip_think_blocks(raw);
    let candidates = collect_json_candidates(&cleaned);
    if candidates.is_empty() {
        return Err(EvalError::Judge(format!(
            "UnifiedReward response contained no JSON object: {}",
            truncate_chars(&cleaned, 240)
        )));
    }
    let mut last_err = None;
    for candidate in candidates {
        let val: Value = match serde_json::from_str(candidate) {
            Ok(v) => v,
            Err(e) => {
                last_err = Some(format!(
                    "failed to parse UnifiedReward JSON `{}`: {e}",
                    truncate_chars(candidate, 240)
                ));
                continue;
            }
        };
        let Some(obj) = val.as_object() else {
            last_err = Some("UnifiedReward JSON root must be an object".to_owned());
            continue;
        };
        let Some(align_raw) = extract_numeric_field(obj, &["alignment", "prompt_alignment", "SC", "sc"]) else {
            last_err = Some("UnifiedReward JSON missing numeric `alignment` field".to_owned());
            continue;
        };
        let Some(coh_raw) = extract_numeric_field(obj, &["coherence", "visual_coherence", "PQ", "pq"]) else {
            last_err = Some("UnifiedReward JSON missing numeric `coherence` field".to_owned());
            continue;
        };
        let Some(style_raw) = extract_numeric_field(obj, &["style", "aesthetics", "aesthetic"]) else {
            last_err = Some("UnifiedReward JSON missing numeric `style` field".to_owned());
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
                "UnifiedReward scores must be finite numbers".into(),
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

        return Ok(UnifiedRewardScore {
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
            "UnifiedReward response contained no valid JSON object: {}",
            truncate_chars(&cleaned, 240)
        )
    })))
}

/// Strictly parse an `HPSv3` / `HPSv3++` JSON response.
pub fn parse_hpsv3_response(raw: &str) -> Result<HpsV3Score> {
    let cleaned = strip_think_blocks(raw);
    let candidates = collect_json_candidates(&cleaned);
    if candidates.is_empty() {
        return Err(EvalError::Judge(format!(
            "HPSv3 response contained no JSON object: {}",
            truncate_chars(&cleaned, 240)
        )));
    }
    let mut last_err = None;
    for candidate in candidates {
        let val: Value = match serde_json::from_str(candidate) {
            Ok(v) => v,
            Err(e) => {
                last_err = Some(format!(
                    "failed to parse HPSv3 JSON `{}`: {e}",
                    truncate_chars(candidate, 240)
                ));
                continue;
            }
        };
        let Some(obj) = val.as_object() else {
            last_err = Some("HPSv3 JSON root must be an object".to_owned());
            continue;
        };
        let Some(pref_raw) = extract_numeric_field(
            obj,
            &["preference_score", "preference", "hpsv3", "overall"],
        ) else {
            last_err = Some("HPSv3 JSON missing numeric `preference_score` field".to_owned());
            continue;
        };
        let Some(aes_raw) = extract_numeric_field(obj, &["aesthetic", "aesthetics"]) else {
            last_err = Some("HPSv3 JSON missing numeric `aesthetic` field".to_owned());
            continue;
        };
        let Some(align_raw) = extract_numeric_field(obj, &["alignment", "prompt_alignment"]) else {
            last_err = Some("HPSv3 JSON missing numeric `alignment` field".to_owned());
            continue;
        };
        let Some(art_raw) = extract_numeric_field(obj, &["artifact_free", "artifacts_free", "fidelity"]) else {
            last_err = Some("HPSv3 JSON missing numeric `artifact_free` field".to_owned());
            continue;
        };

        if !pref_raw.is_finite()
            || !aes_raw.is_finite()
            || !align_raw.is_finite()
            || !art_raw.is_finite()
        {
            return Err(EvalError::Judge(
                "HPSv3 scores must be finite numbers".into(),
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

        return Ok(HpsV3Score {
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
            "HPSv3 response contained no valid JSON object: {}",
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
        VlmRubricPreset::UnifiedReward => {
            let ur = parse_unified_reward_response(raw)?;
            Ok((ur.to_viescore(), ur.to_components()))
        }
        VlmRubricPreset::HpsV3 => {
            let hps = parse_hpsv3_response(raw)?;
            Ok((hps.to_viescore(), hps.to_components()))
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
    let norm_a = if edge_a > common_edge {
        resize_for_vlm(first, common_edge)?
    } else {
        first.clone()
    };
    let norm_b = if edge_b > common_edge {
        resize_for_vlm(second, common_edge)?
    } else {
        second.clone()
    };
    Ok((
        resize_for_vlm(&norm_a, max_side)?,
        resize_for_vlm(&norm_b, max_side)?,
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
    /// backends supporting native video (`VlmBackend::CozyRun`), or via keyframe filmstrip fallback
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

/// High-level VIEScore / UnifiedReward / HPSv3 judge wrapping any [`VlmJudgeBackend`].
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
        let raw = self.backend.complete(&request)?;
        parse_rubric_response(&raw, self.preset)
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
        let raw = self.backend.complete(&request)?;
        parse_rubric_response_with_components(&raw, self.preset)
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
    /// On backends supporting native video (such as [`VlmBackend::CozyRun`] with `qwen3.6/ask`),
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
        let raw = self.backend.complete(&request)?;
        parse_rubric_response(&raw, self.preset)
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
        Ok(batch
            .iter()
            .enumerate()
            .zip(raw_responses.iter())
            .map(|((idx, entry), raw)| {
                parse_rubric_response_with_components(raw, self.preset).map_err(|err| {
                    EvalError::Judge(format!(
                        "VLM parse failed for batch[{idx}] item `{}`: {err}",
                        entry.item.id
                    ))
                })
            })
            .collect())
    }

    /// Judge a batch of multimodal items in one or more batched backend invocations (chunking up
    /// to 16 prompts per `cozy run qwen3.6/ask` call when backed by [`VlmBackend::CozyRun`]),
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

/// One prompt entry inside the `prompts` array of `qwen3.5/ask` (`qwen3/ask`, `qwen3.6/ask`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CozyRunPromptInput {
    pub text: String,
    #[serde(default)]
    pub images: Vec<PathBuf>,
    #[serde(default)]
    pub videos: Vec<PathBuf>,
}

/// Build the exact JSON input payload for `cozy run qwen3.5/ask` (`qwen3/ask`, `qwen3.6/ask`),
/// enforcing the entrypoint schema bounds (`1..=16` prompts, `<=16` images, `<=4` videos per prompt).
pub fn build_cozy_run_ask_payload(
    prompts: &[CozyRunPromptInput],
    system: &str,
    max_tokens: u32,
    temperature: f32,
    seed: u32,
) -> Result<Value> {
    if prompts.is_empty() {
        return Err(EvalError::Judge(
            "cozy run VLM batch must contain at least 1 prompt".into(),
        ));
    }
    if prompts.len() > MAX_COZY_RUN_BATCH_SIZE {
        return Err(EvalError::Judge(format!(
            "cozy run VLM batch size {} exceeds qwen3.5/ask maximum of {MAX_COZY_RUN_BATCH_SIZE}",
            prompts.len()
        )));
    }
    let mut prompt_vals = Vec::with_capacity(prompts.len());
    for (idx, p) in prompts.iter().enumerate() {
        if p.text.trim().is_empty() {
            return Err(EvalError::Judge(format!(
                "cozy run VLM prompt[{idx}] text must not be empty"
            )));
        }
        if p.images.len() > 16 {
            return Err(EvalError::Judge(format!(
                "cozy run VLM prompt[{idx}] has {} images (maximum 16)",
                p.images.len()
            )));
        }
        if p.videos.len() > 4 {
            return Err(EvalError::Judge(format!(
                "cozy run VLM prompt[{idx}] has {} videos (maximum 4)",
                p.videos.len()
            )));
        }
        let img_strs: Vec<String> = p
            .images
            .iter()
            .map(|path| path.to_string_lossy().into_owned())
            .collect();
        let vid_strs: Vec<String> = p
            .videos
            .iter()
            .map(|path| path.to_string_lossy().into_owned())
            .collect();
        prompt_vals.push(json!({
            "text": p.text,
            "images": img_strs,
            "videos": vid_strs,
        }));
    }

    Ok(json!({
        "prompts": prompt_vals,
        "system": system,
        "thinking": false,
        "max_tokens": max_tokens.clamp(1, 16384),
        "temperature": temperature.clamp(0.0, 2.0),
        "seed": seed,
    }))
}

/// Validate a CLI token such as `--vlm-target` or `--vlm-machine`, rejecting empty strings,
/// leading `-` (CLI flag injection), and any whitespace or control characters.
fn validate_cozy_cli_arg(flag: &str, value: &str) -> Result<()> {
    if value.trim().is_empty() {
        return Err(EvalError::Config(format!(
            "{flag} must not be empty or whitespace"
        )));
    }
    if value.starts_with('-') {
        return Err(EvalError::Config(format!(
            "{flag} `{value}` must not start with `-`"
        )));
    }
    if value.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(EvalError::Config(format!(
            "{flag} `{value}` must not contain whitespace or control characters"
        )));
    }
    Ok(())
}

/// Validate `--vlm-target` (e.g. `qwen3.5/ask`, `qwen3/ask`, `qwen3.6/ask`).
pub fn validate_vlm_target(target: &str) -> Result<()> {
    validate_cozy_cli_arg("--vlm-target", target)
}

/// Validate `--vlm-machine` (e.g. `kakeru`, `local`).
pub fn validate_vlm_machine(machine: &str) -> Result<()> {
    validate_cozy_cli_arg("--vlm-machine", machine)
}

/// Build the exact `cozy run <target> --input <req.json> --json -y [--on <machine>]` argv vector.
pub fn build_cozy_run_vlm_command(
    cozy_bin: &str,
    target: &str,
    request_path: &Path,
    machine: &str,
) -> Vec<String> {
    let mut cmd = vec![
        cozy_bin.to_owned(),
        "run".to_owned(),
        target.to_owned(),
        "--input".to_owned(),
        request_path.to_string_lossy().into_owned(),
        "--json".to_owned(),
        "-y".to_owned(),
    ];
    if !machine.trim().is_empty() {
        cmd.push("--on".to_owned());
        cmd.push(machine.trim().to_owned());
    }
    cmd
}

/// Parse the `texts` vector from `cozy run <target> --json` NDJSON stdout (or a standalone run /
/// result JSON object), enforcing exact `expected_count` parity.
pub fn parse_cozy_run_texts(stdout: &str, expected_count: usize) -> Result<Vec<String>> {
    let mut parsed_texts: Option<Vec<String>> = None;
    let mut failure_reason: Option<String> = None;

    let extract_from_value =
        |val: &Value, texts_out: &mut Option<Vec<String>>, err_out: &mut Option<String>| {
            if let Some(ev_type) = val.get("type").and_then(Value::as_str) {
                // Calcifer NDJSON `Event` envelope: ONLY inspect terminal lifecycle events.
                // Never read top-level `text` (which belongs to `run.log` events!).
                match ev_type {
                    "run.failed" | "run.canceled" => {
                        *texts_out = None;
                        let msg = val
                            .pointer("/run/reason/message")
                            .and_then(Value::as_str)
                            .or_else(|| val.pointer("/run/reason/code").and_then(Value::as_str))
                            .unwrap_or("cozy run failed");
                        *err_out = Some(msg.to_owned());
                    }
                    "run.completed" => {
                        if let Some(items) =
                            val.pointer("/run/result/texts").and_then(Value::as_array)
                        {
                            let strs: Option<Vec<String>> = items
                                .iter()
                                .map(|v| v.as_str().map(str::to_owned))
                                .collect();
                            if let Some(list) = strs {
                                *texts_out = Some(list);
                                return;
                            }
                        }
                        if expected_count == 1
                            && let Some(single) =
                                val.pointer("/run/result/text").and_then(Value::as_str)
                        {
                            *texts_out = Some(vec![single.to_owned()]);
                        }
                    }
                    _ => {}
                }
                return;
            }

            // Standalone JSON record / result object / CLI refusal envelope (no `type` tag).
            if let Some(msg) = val.pointer("/error/message").and_then(Value::as_str) {
                *texts_out = None;
                *err_out = Some(msg.to_owned());
                return;
            }

            let arr = val
                .pointer("/run/result/texts")
                .or_else(|| val.pointer("/result/texts"))
                .or_else(|| val.get("texts"))
                .and_then(Value::as_array);
            if let Some(items) = arr {
                let strs: Option<Vec<String>> = items
                    .iter()
                    .map(|v| v.as_str().map(str::to_owned))
                    .collect();
                if let Some(list) = strs {
                    *texts_out = Some(list);
                    return;
                }
            }

            if expected_count == 1
                && let Some(single) = val
                    .pointer("/run/result/text")
                    .or_else(|| val.pointer("/result/text"))
                    .or_else(|| val.get("text"))
                    .and_then(Value::as_str)
            {
                *texts_out = Some(vec![single.to_owned()]);
            }
        };

    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || !trimmed.starts_with('{') {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            extract_from_value(&val, &mut parsed_texts, &mut failure_reason);
        }
    }

    if parsed_texts.is_none()
        && failure_reason.is_none()
        && let Ok(val) = serde_json::from_str::<Value>(stdout.trim())
    {
        extract_from_value(&val, &mut parsed_texts, &mut failure_reason);
    }

    if let Some(reason) = failure_reason {
        return Err(EvalError::Judge(format!("cozy run VLM failed: {reason}")));
    }

    if let Some(texts) = parsed_texts {
        if texts.len() != expected_count {
            return Err(EvalError::Judge(format!(
                "cozy run VLM returned {} texts, expected {expected_count}",
                texts.len()
            )));
        }
        return Ok(texts);
    }

    Err(EvalError::Judge(format!(
        "cozy run VLM output missing result.texts (expected {expected_count} entries): {}",
        truncate_chars(stdout.trim(), 300)
    )))
}

/// Transport / execution backend for [`CozyLlamaJudge`] and [`VieScoreJudge`].
#[derive(Debug, Clone)]
pub enum VlmBackend {
    /// Native batched `cozy run qwen3.5/ask` (also supports `qwen3/ask` and `qwen3.6/ask`)
    /// executed inside an isolated scratch Cozy project on `--vlm-machine`.
    CozyRun {
        cozy_bin: PathBuf,
        machine: String,
        target: String,
        project_dir: PathBuf,
    },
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

/// Backwards-compatible alias for [`VlmBackend`].
pub type CozyLlamaTransport = VlmBackend;

/// Built-in deterministic (`temperature = 0.0`) VLM judge backend speaking native batched
/// `cozy run qwen3.5/ask`, `cozy-llama` `executor-api` IPC, or OpenAI-compatible HTTP.
#[derive(Debug, Clone)]
pub struct CozyLlamaJudge {
    label: String,
    transport: VlmBackend,
    batch_size: usize,
    timeout_secs: u64,
}

impl CozyLlamaJudge {
    /// Run VIEScore judging via native batched `cozy run <target> --on <machine>` (default target
    /// `qwen3.5/ask`; supports `qwen3/ask` and `qwen3.6/ask`).
    pub fn from_cozy_run(
        cozy_bin: impl Into<PathBuf>,
        machine: impl Into<String>,
        target: impl Into<String>,
        project_dir: impl Into<PathBuf>,
    ) -> Self {
        let cozy_bin = cozy_bin.into();
        let machine = machine.into();
        let target_raw = target.into();
        let target = if target_raw.trim().is_empty() {
            DEFAULT_COZY_VLM_TARGET.to_owned()
        } else {
            target_raw.trim().to_owned()
        };
        let project_dir = project_dir.into();
        let label = format!("cozy-run:{target}@{machine}");
        Self {
            label,
            transport: VlmBackend::CozyRun {
                cozy_bin,
                machine,
                target,
                project_dir,
            },
            batch_size: DEFAULT_COZY_VLM_BATCH_SIZE,
            timeout_secs: 300,
        }
    }

    /// Connect to a running `cozy-llama` IPC socket (`Qwen3.5-9B`, `Qwen2.5-VL-7B`, or any `libmtmd` VLM).
    pub fn from_ipc(endpoint: impl Into<PathBuf>, devices: impl Into<String>) -> Self {
        let endpoint = endpoint.into();
        let label = format!("cozy-llama-ipc:{}", endpoint.display());
        Self {
            label,
            transport: VlmBackend::ExecutorIpc {
                endpoint,
                construction: "default".to_owned(),
                devices: devices.into(),
                model_snapshot: None,
                model_store: None,
                model_component: None,
                timeout_secs: 300,
            },
            batch_size: 1,
            timeout_secs: 300,
        }
    }

    /// Attach an optional checkpoint snapshot, TensorFS store directory, and component name to
    /// load onto `VlmBackend::ExecutorIpc` via `Command::Load` before inference.
    pub fn with_ipc_model(
        mut self,
        model_snapshot: Option<PathBuf>,
        model_store: Option<PathBuf>,
        model_component: Option<String>,
    ) -> Self {
        if let VlmBackend::ExecutorIpc {
            model_snapshot: ref mut snap,
            model_store: ref mut store,
            model_component: ref mut comp,
            ..
        } = self.transport
        {
            *snap = model_snapshot;
            *store = model_store;
            *comp = model_component
                .map(|c| c.trim().to_owned())
                .filter(|c| !c.is_empty());
        }
        self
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
            transport: VlmBackend::OpenAiHttp {
                base_url,
                model,
                api_key,
                timeout_secs: 120,
            },
            batch_size: 1,
            timeout_secs: 120,
        }
    }

    /// Construct from an explicit [`VlmBackend`] configuration.
    pub fn with_transport(label: impl Into<String>, transport: VlmBackend) -> Self {
        let (batch_size, timeout_secs) = match &transport {
            VlmBackend::CozyRun { .. } => (DEFAULT_COZY_VLM_BATCH_SIZE, 300),
            VlmBackend::ExecutorIpc { timeout_secs, .. }
            | VlmBackend::OpenAiHttp { timeout_secs, .. } => (1, *timeout_secs),
        };
        Self {
            label: label.into(),
            transport,
            batch_size,
            timeout_secs,
        }
    }

    /// Set the per-call prompt batch size (clamped to `1..=16` for `qwen3.5/ask`).
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.clamp(1, MAX_COZY_RUN_BATCH_SIZE);
        self
    }

    /// Set the per-invocation wall-clock timeout in seconds.
    pub fn with_timeout_secs(mut self, timeout_secs: u64) -> Self {
        let secs = timeout_secs.max(1);
        self.timeout_secs = secs;
        match &mut self.transport {
            VlmBackend::ExecutorIpc { timeout_secs, .. }
            | VlmBackend::OpenAiHttp { timeout_secs, .. } => {
                *timeout_secs = secs;
            }
            VlmBackend::CozyRun { .. } => {}
        }
        self
    }

    /// Configured prompt batch size (`1..=16`).
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Borrow the underlying [`VlmBackend`].
    pub fn backend(&self) -> &VlmBackend {
        &self.transport
    }

    fn complete_batch_via_cozy_run(&self, requests: &[VlmRequest]) -> Result<Vec<String>> {
        let VlmBackend::CozyRun {
            cozy_bin,
            machine,
            target,
            project_dir,
        } = &self.transport
        else {
            unreachable!();
        };

        if requests.is_empty() {
            return Ok(Vec::new());
        }

        validate_vlm_target(target)?;
        validate_vlm_machine(machine)?;

        let cozy_bin_str = cozy_bin.to_string_lossy();
        // Enforce protected project path guard (`FORBIDDEN_PROJECT_SUBSTRINGS`) and initialize
        // scratch Cozy project when absent.
        ensure_isolated_project(project_dir, &cozy_bin_str, false)?;
        let resolved_bin = resolve_cozy_bin(&cozy_bin_str)?;

        let chunk_size = self.batch_size.clamp(1, MAX_COZY_RUN_BATCH_SIZE);
        let mut all_texts = Vec::with_capacity(requests.len());

        for chunk in requests.chunks(chunk_size) {
            let tmp_dir = tempfile::Builder::new()
                .prefix("cozy_eval_vlm_batch_")
                .tempdir()?;

            let mut prompt_inputs = Vec::with_capacity(chunk.len());
            let mut max_tokens = DEFAULT_VLM_MAX_TOKENS;
            let mut temperature = 0.0_f32;
            let mut seed = 0_u32;

            for (req_idx, req) in chunk.iter().enumerate() {
                if req_idx == 0 {
                    max_tokens = req.max_tokens;
                    temperature = req.temperature;
                    seed = req.seed;
                } else {
                    max_tokens = max_tokens.max(req.max_tokens);
                }

                let mut img_paths = Vec::with_capacity(req.images.len());
                for (img_idx, img) in req.images.iter().enumerate() {
                    let png_bytes = encode_png_rgb(
                        &img.image.data,
                        img.image.width as u32,
                        img.image.height as u32,
                    )?;
                    let safe_id: String = img
                        .id
                        .chars()
                        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                        .take(24)
                        .collect();
                    let png_path = tmp_dir
                        .path()
                        .join(format!("item_{req_idx:02}_img_{img_idx:02}_{safe_id}.png"));
                    fs::write(&png_path, png_bytes)?;
                    let abs_png = png_path
                        .canonicalize()
                        .unwrap_or_else(|_| png_path.clone());
                    img_paths.push(abs_png);
                }

                let mut vid_paths = Vec::with_capacity(req.videos.len());
                for (vid_idx, vid) in req.videos.iter().enumerate() {
                    if !vid.is_file() {
                        return Err(EvalError::Judge(format!(
                            "cozy run VLM video input does not exist: {}",
                            vid.display()
                        )));
                    }
                    // Stage under an anonymous path inside `tmp_dir` (hardlink, fallback to copy)
                    // so raw `<results_dir>/<model>/...` paths never leak into `request.json`.
                    let ext = vid
                        .extension()
                        .and_then(|e| e.to_str())
                        .filter(|e| e.chars().all(|c| c.is_ascii_alphanumeric()))
                        .unwrap_or("mp4");
                    let staged = tmp_dir
                        .path()
                        .join(format!("item_{req_idx:02}_vid_{vid_idx:02}.{ext}"));
                    if fs::hard_link(vid, &staged).is_err() {
                        fs::copy(vid, &staged)?;
                    }
                    let abs_vid = staged.canonicalize().unwrap_or(staged);
                    vid_paths.push(abs_vid);
                }

                prompt_inputs.push(CozyRunPromptInput {
                    text: req.prompt.clone(),
                    images: img_paths,
                    videos: vid_paths,
                });
            }

            let payload =
                build_cozy_run_ask_payload(&prompt_inputs, "", max_tokens, temperature, seed)?;
            let req_path = tmp_dir.path().join("request.json");
            fs::write(&req_path, serde_json::to_string_pretty(&payload)? + "\n")?;
            let abs_req_path = req_path
                .canonicalize()
                .unwrap_or_else(|_| req_path.clone());

            let argv = build_cozy_run_vlm_command(&resolved_bin, target, &abs_req_path, machine);
            let (exit_code, stdout, stderr, timed_out) = run_command_with_timeout(
                &argv,
                project_dir,
                Duration::from_secs(self.timeout_secs.max(1)),
            )?;
            if timed_out {
                return Err(EvalError::Judge(format!(
                    "`cozy run {target}` on `{machine}` timed out after {}s for batch of {} item(s)",
                    self.timeout_secs,
                    chunk.len()
                )));
            }
            if exit_code != Some(0) {
                // Still inspect stdout for a structured NDJSON refusal message when available.
                if let Err(parsed_err) = parse_cozy_run_texts(&stdout, chunk.len()) {
                    return Err(EvalError::Judge(format!(
                        "`cozy run {target}` on `{machine}` exited with {:?} ({parsed_err}); stderr: {}",
                        exit_code,
                        truncate_chars(stderr.trim(), 300)
                    )));
                }
                return Err(EvalError::Judge(format!(
                    "`cozy run {target}` on `{machine}` exited with {:?}; stderr: {}",
                    exit_code,
                    truncate_chars(stderr.trim(), 300)
                )));
            }

            let texts = parse_cozy_run_texts(&stdout, chunk.len())?;
            all_texts.extend(texts);
        }

        Ok(all_texts)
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

        let chat_prompt = format_ipc_vlm_chat_prompt(&req.prompt, req.images.len());
        let mut payload_obj = serde_json::Map::new();
        payload_obj.insert("mode".into(), json!("generate"));
        payload_obj.insert("prompt".into(), json!(chat_prompt));
        payload_obj.insert("max_tokens".into(), json!(req.max_tokens));
        payload_obj.insert("temperature".into(), json!(req.temperature));
        payload_obj.insert("seed".into(), json!(req.seed));
        payload_obj.insert("stop".into(), json!(["<|im_end|>", "<|endoftext|>"]));
        if !images_json.is_empty() {
            payload_obj.insert("images".into(), Value::Array(images_json));
        }
        let payload_json = Value::Object(payload_obj);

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
                let code = if !frame.code.is_empty() {
                    frame.code.as_str()
                } else {
                    frame
                        .outcome
                        .as_ref()
                        .map(|o| o.code.as_str())
                        .unwrap_or("")
                };
                let detail = if !frame.detail.is_empty() {
                    frame.detail.as_str()
                } else {
                    frame
                        .outcome
                        .as_ref()
                        .map(|o| o.message.as_str())
                        .unwrap_or("")
                };
                return Err(EvalError::Judge(format!(
                    "cozy-llama IPC invoke failed (reply=`{}`, code=`{code}`): {detail}",
                    frame.reply
                )));
            }
            if frame.reply == "invoke" {
                if let Some(ref outcome) = frame.outcome
                    && !outcome.terminal.is_empty()
                    && outcome.terminal != "succeeded"
                {
                    return Err(EvalError::Judge(format!(
                        "cozy-llama IPC invoke terminated with `{}` (code=`{}`): {}",
                        outcome.terminal, outcome.code, outcome.message
                    )));
                }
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

    fn supports_native_video(&self) -> bool {
        matches!(self.transport, VlmBackend::CozyRun { .. })
    }

    fn complete(&self, request: &VlmRequest) -> Result<String> {
        match &self.transport {
            VlmBackend::CozyRun { .. } => {
                let mut results = self.complete_batch_via_cozy_run(std::slice::from_ref(request))?;
                results.pop().ok_or_else(|| {
                    EvalError::Judge("cozy run VLM returned empty texts vector".into())
                })
            }
            VlmBackend::ExecutorIpc { .. } => self.complete_via_ipc(request),
            VlmBackend::OpenAiHttp { .. } => self.complete_via_http(request),
        }
    }

    fn complete_batch(&self, requests: &[VlmRequest]) -> Result<Vec<String>> {
        match &self.transport {
            VlmBackend::CozyRun { .. } => self.complete_batch_via_cozy_run(requests),
            VlmBackend::ExecutorIpc { .. } | VlmBackend::OpenAiHttp { .. } => {
                requests.iter().map(|r| self.complete(r)).collect()
            }
        }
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
}
