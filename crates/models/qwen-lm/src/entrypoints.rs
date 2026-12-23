//! Pure `#[entrypoint]` native LLM/VLM operations for `_/qwen3.5`, `_/qwen3`, and `_/qwen4`.
//!
//! Zero `ModelPlugin`, zero `ModelSession`, zero `unsafe`, zero direct hardware or scheduler
//! access: every operation executes through `strassen::prelude::*` (`Request::{template, session,
//! generate, staged_image, staged_video}`) and `strassen_llm::{qwen3, qwen3_vl, qwen3_5, qwen4}`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use cozy_model_catalog::models::{qwen3, qwen3_5, qwen4};
use cozy_plugin_spec::{
    MediaKind, ModelInputs, PromptInput, StagedInputs, StagedMedia,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strassen::prelude::*;
use strassen_llm::{
    qwen3 as qwen3_lm, qwen3_5 as qwen35_lm, qwen3_vl as qwen3vl_lm, qwen4 as qwen4_lm,
};
use strassen_model::entrypoint_pkg::{
    EntrypointMountPlan, EntrypointPackage, EntrypointPrepareHints, EntrypointSlotMount,
    PrepareMeta, SlotMountKind, StagedMediaRegistration, StagedVideoRegistration,
};
use strassen_model::native_llm::{H3ImagePeAssets, check_generative_llm_checkpoint_header};
use strassen_model::{ModelError, WeightSlots};

/// Default captioning question matching the built-in `qwen3` / `qwen3.5` packages.
pub const DEFAULT_CAPTION_PROMPT: &str = "Say what this shows, in one or two plain sentences, for someone who can't see it: who or what it is and how it looks. Say only what you can see.";

const MODEL_SLOT: &str = "model";
const LLM_META_SLOT: &str = "llm_meta";
const LLM_PLAN_SLOT: &str = "llm_plan";
const MEDIA_MARKER: &str = "<__media__>";

// The catalog classifies both envelopes as text. The child receives the
// complete JSON record, so selecting its inner field would break decoding.
macro_rules! text_record {
    ($name:ident, $field:ident: $ty:ty) => {
        #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
        pub struct $name {
            pub $field: $ty,
        }

        impl WireSchema for $name {
            fn wire_schema_json() -> Value {
                json!({
                    "kind": "record",
                    "fields": [{"name": stringify!($field), "schema": <$ty>::wire_schema_json()}],
                })
            }
            fn wire_output_kind() -> OperationOutputKind {
                OperationOutputKind::Text
            }
            fn wire_output_selector() -> Option<&'static str> {
                None
            }
        }
    };
}

text_record!(TextOutput, text: String);
text_record!(TextBatchOutput, texts: Vec<String>);

/// Runtime metadata injected into `req.config::<LlmSlotMeta>("llm_meta")` when mounting the LLM.
#[derive(Debug, Clone, Deserialize)]
struct LlmSlotMeta {
    arch: String,
    #[serde(default = "default_model_slot")]
    slot: String,
    #[serde(default)]
    has_vision: bool,
    #[serde(default)]
    default_system_prompt: Option<String>,
    #[serde(default)]
    h3_pe_assets: Option<H3ImagePeAssets>,
    #[serde(default = "default_vision_fps")]
    vision_sample_fps: f64,
}

fn default_model_slot() -> String {
    MODEL_SLOT.to_owned()
}

fn default_vision_fps() -> f64 {
    qwen3vl_lm::DEFAULT_VIDEO_SAMPLE_FPS
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum HistoryRole {
    User,
    Assistant,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum ResolvedMediaItem {
    Image { artifact_id: String },
    Video { artifact_id: String, fps: Option<f64> },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ResolvedTurnPlan {
    text: String,
    #[serde(default)]
    media: Vec<ResolvedMediaItem>,
    #[serde(default)]
    history: Vec<(HistoryRole, String)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LlmResolvedPlan {
    system: String,
    turns: Vec<ResolvedTurnPlan>,
    batch_output: bool,
    thinking: bool,
    reasoning_effort: Option<String>,
    max_tokens: u32,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    seed: u64,
    presence_penalty: f32,
    stop: Vec<String>,
    schema: Option<Value>,
    draft_policy: DraftPolicy,
}

// ============================================================================
// Pure `#[entrypoint]` Operations (`_/qwen3.5` and `_/qwen3`)
// ============================================================================

pub mod qwen3_5_ops {
    use super::*;

    #[entrypoint(package = "_/qwen3.5")]
    async fn ask(req: &mut Request<'_>, input: qwen3_5::AskInput) -> Result<TextBatchOutput> {
        let plan = resolve_or_build_qwen35_ask(req, input)?;
        let texts = run_llm_plan(req, &plan).await?;
        Ok(TextBatchOutput { texts })
    }

    #[entrypoint(package = "_/qwen3.5")]
    async fn caption(
        req: &mut Request<'_>,
        input: qwen3_5::CaptionInput,
    ) -> Result<TextBatchOutput> {
        let plan = resolve_or_build_qwen35_caption(req, input)?;
        let texts = run_llm_plan(req, &plan).await?;
        Ok(TextBatchOutput { texts })
    }

    #[entrypoint(package = "_/qwen3.5")]
    async fn write(req: &mut Request<'_>, input: qwen3_5::WriteInput) -> Result<TextOutput> {
        let plan = resolve_or_build_qwen35_write(req, input)?;
        let mut texts = run_llm_plan(req, &plan).await?;
        Ok(TextOutput {
            text: texts.pop().unwrap_or_default(),
        })
    }
}

pub mod qwen3_ops {
    use super::*;

    #[entrypoint(package = "_/qwen3")]
    async fn ask(req: &mut Request<'_>, input: qwen3::AskInput) -> Result<TextBatchOutput> {
        let plan = resolve_or_build_qwen3_ask(req, input)?;
        let texts = run_llm_plan(req, &plan).await?;
        Ok(TextBatchOutput { texts })
    }

    #[entrypoint(package = "_/qwen3")]
    async fn caption(req: &mut Request<'_>, input: qwen3::CaptionInput) -> Result<TextOutput> {
        let plan = resolve_or_build_qwen3_caption(req, input)?;
        let mut texts = run_llm_plan(req, &plan).await?;
        Ok(TextOutput {
            text: texts.pop().unwrap_or_default(),
        })
    }

    #[entrypoint(package = "_/qwen3")]
    async fn write(req: &mut Request<'_>, input: qwen3::WriteInput) -> Result<TextOutput> {
        let plan = resolve_or_build_qwen3_write(req, input)?;
        let mut texts = run_llm_plan(req, &plan).await?;
        Ok(TextOutput {
            text: texts.pop().unwrap_or_default(),
        })
    }
}

pub mod qwen4_ops {
    use super::*;

    #[entrypoint(package = "_/qwen4")]
    async fn ask(req: &mut Request<'_>, input: qwen4::AskInput) -> Result<TextBatchOutput> {
        let plan = resolve_or_build_qwen4_ask(req, input)?;
        let texts = run_llm_plan(req, &plan).await?;
        Ok(TextBatchOutput { texts })
    }

    #[entrypoint(package = "_/qwen4")]
    async fn caption(
        req: &mut Request<'_>,
        input: qwen4::CaptionInput,
    ) -> Result<TextBatchOutput> {
        let plan = resolve_or_build_qwen4_caption(req, input)?;
        let texts = run_llm_plan(req, &plan).await?;
        Ok(TextBatchOutput { texts })
    }

    #[entrypoint(package = "_/qwen4")]
    async fn write(req: &mut Request<'_>, input: qwen4::WriteInput) -> Result<TextOutput> {
        let plan = resolve_or_build_qwen4_write(req, input)?;
        let mut texts = run_llm_plan(req, &plan).await?;
        Ok(TextOutput {
            text: texts.pop().unwrap_or_default(),
        })
    }
}

// ============================================================================
// Pure Strassen Author Execution (`Request::{template, session, generate}`)
// ============================================================================

fn select_lm_model(arch: &str) -> Result<&'static Lm> {
    match arch {
        "qwen3" => Ok(&qwen3_lm::MODEL),
        "qwen3_vl" => Ok(&qwen3vl_lm::MODEL),
        "qwen3_5" => Ok(&qwen35_lm::MODEL),
        "qwen4" => Ok(&qwen4_lm::MODEL),
        other => Err(AuthorError::Unsupported {
            op: "qwen_lm::select_lm_model".into(),
            detail: format!("model architecture `{other}` is not supported by native Strassen LLM"),
        }),
    }
}

fn resolve_reasoning(arch: &str, thinking: bool, effort: Option<&str>) -> Reasoning {
    if let Some(raw) = effort.map(str::trim).filter(|s| !s.is_empty()) {
        return match raw.to_ascii_lowercase().as_str() {
            "minimal" => Reasoning::Minimal,
            "low" => Reasoning::Low,
            "medium" => Reasoning::Medium,
            "high" => Reasoning::High,
            "xhigh" => Reasoning::XHigh,
            _ => if thinking { Reasoning::On } else { Reasoning::Off },
        };
    }
    if thinking {
        Reasoning::On
    } else if arch == "qwen3_vl" {
        Reasoning::Default
    } else {
        Reasoning::Off
    }
}

fn stop_reason_wire(stop: &StopReason) -> &'static str {
    match stop {
        StopReason::Eos | StopReason::StopString(_) | StopReason::StopToken(_) => "stop",
        StopReason::MaxTokens => "length",
        StopReason::Capacity { .. } => "capacity",
        StopReason::Cancelled => "cancelled",
    }
}

/// Aggregate per-item finish reasons into a single backward-compatible top-level summary without
/// letting a later `"stop"` mask an earlier `"length"`, `"capacity"`, or `"cancelled"` item.
fn aggregate_finish_reason(reasons: &[&'static str]) -> &'static str {
    if reasons.contains(&"cancelled") {
        "cancelled"
    } else if reasons.contains(&"capacity") {
        "capacity"
    } else if reasons.contains(&"length") {
        "length"
    } else {
        reasons.last().copied().unwrap_or("stop")
    }
}

fn usage_wire_json(
    prompt: u32,
    cached: u32,
    generated: u32,
    drafted: u32,
    accepted: u32,
) -> Value {
    json!({
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "completion_tokens": generated,
        "total_tokens": prompt.saturating_add(generated),
        "drafted_tokens": drafted,
        "accepted_tokens": accepted,
    })
}

struct BatchCompletionSummary {
    finish_reason: &'static str,
    finish_reasons: Vec<&'static str>,
    items: Vec<Value>,
    usage: Value,
    single_json: Option<Value>,
    aligned_jsons: Option<Vec<Value>>,
}

fn summarize_batch_completion(
    batch_output: bool,
    has_schema: bool,
    item_finishes: Vec<&'static str>,
    item_usages: Vec<(u32, u32, u32, u32, u32)>,
    item_jsons: Vec<Option<Value>>,
) -> BatchCompletionSummary {
    let mut total_prompt: u32 = 0;
    let mut total_cached: u32 = 0;
    let mut total_generated: u32 = 0;
    let mut total_drafted: u32 = 0;
    let mut total_accepted: u32 = 0;
    let mut items = Vec::with_capacity(item_finishes.len());
    for (idx, ((&finish, &(p, c, g, d, a)), parsed)) in item_finishes
        .iter()
        .zip(item_usages.iter())
        .zip(item_jsons.iter())
        .enumerate()
    {
        total_prompt = total_prompt.saturating_add(p);
        total_cached = total_cached.saturating_add(c);
        total_generated = total_generated.saturating_add(g);
        total_drafted = total_drafted.saturating_add(d);
        total_accepted = total_accepted.saturating_add(a);
        let mut entry = json!({
            "index": idx,
            "finish_reason": finish,
            "usage": usage_wire_json(p, c, g, d, a),
        });
        if has_schema {
            entry["json"] = parsed.clone().unwrap_or(Value::Null);
        }
        items.push(entry);
    }
    let finish_reason = aggregate_finish_reason(&item_finishes);
    let usage = usage_wire_json(
        total_prompt,
        total_cached,
        total_generated,
        total_drafted,
        total_accepted,
    );
    let any_parsed = item_jsons.iter().any(Option::is_some);
    let (single_json, aligned_jsons) = if has_schema && any_parsed {
        if batch_output {
            let single = if item_jsons.len() == 1 {
                item_jsons[0].clone()
            } else {
                None
            };
            let aligned = item_jsons
                .into_iter()
                .map(|v| v.unwrap_or(Value::Null))
                .collect();
            (single, Some(aligned))
        } else {
            (item_jsons.into_iter().next().flatten(), None)
        }
    } else {
        (None, None)
    };
    BatchCompletionSummary {
        finish_reason,
        finish_reasons: item_finishes,
        items,
        usage,
        single_json,
        aligned_jsons,
    }
}

/// Interleave `text` segments with `media` handles at each `MEDIA_MARKER` position (1:1).
///
/// If `text` contains no `MEDIA_MARKER`, all media precede `text`. If `text` and `media` have
/// mismatched counts (e.g. direct `ask` calls with literal `<__media__>` text or extra media),
/// excess markers remain literal text and trailing media are appended rather than silently dropped.
fn interleave_media_parts<'a, T, Out>(
    text: &'a str,
    media: &'a [T],
    on_text: impl Fn(&'a str) -> Out,
    on_media: impl Fn(&'a T) -> Out,
) -> Vec<Out> {
    let mut parts = Vec::with_capacity(media.len() * 2 + 1);
    if media.is_empty() {
        parts.push(on_text(text));
    } else if text.contains(MEDIA_MARKER) {
        let mut segs = text.split(MEDIA_MARKER);
        if let Some(first) = segs.next()
            && !first.is_empty()
        {
            parts.push(on_text(first));
        }
        let mut media_iter = media.iter();
        for seg in segs {
            if let Some(media_item) = media_iter.next() {
                parts.push(on_media(media_item));
            } else {
                parts.push(on_text(MEDIA_MARKER));
            }
            if !seg.is_empty() {
                parts.push(on_text(seg));
            }
        }
        for trailing_media in media_iter {
            parts.push(on_media(trailing_media));
        }
    } else {
        for media_item in media {
            parts.push(on_media(media_item));
        }
        if !text.is_empty() {
            parts.push(on_text(text));
        }
    }
    parts
}

fn resolve_turn_system_and_text(
    plan_system: &str,
    default_system_prompt: Option<&str>,
    h3_pe_assets: Option<&H3ImagePeAssets>,
    turn: &ResolvedTurnPlan,
    media_sizes: &[(u32, u32)],
) -> (String, String) {
    if let Some(h3_pe) = h3_pe_assets
        && plan_system.trim().is_empty()
        && turn.history.is_empty()
        && !turn.text.contains(MEDIA_MARKER)
    {
        return h3_pe.format_turn(&turn.text, media_sizes);
    }
    let effective_system = if !plan_system.trim().is_empty() {
        plan_system
    } else {
        default_system_prompt.unwrap_or("")
    };
    (effective_system.to_owned(), turn.text.clone())
}

async fn run_llm_plan(req: &mut Request<'_>, plan: &LlmResolvedPlan) -> Result<Vec<String>> {
    let meta: LlmSlotMeta = req.config(LLM_META_SLOT)?;
    let model = select_lm_model(&meta.arch)?;
    let slot = meta.slot.as_str();
    let reasoning = resolve_reasoning(&meta.arch, plan.thinking, plan.reasoning_effort.as_deref());

    let sampling = if plan.temperature <= 0.0 {
        Sampling::Greedy
    } else {
        Sampling::Sample {
            temperature: plan.temperature,
            top_k: plan.top_k,
            top_p: plan.top_p,
            min_p: 0.0,
            seed: plan.seed,
        }
    };
    let penalties = Penalties {
        presence: plan.presence_penalty,
        frequency: 0.0,
        repeat: 1.0,
        last_n: u32::MAX,
    };
    let stop_bounded = Bounded::<String, 32>::new(plan.stop.clone())?;
    let grammar = plan
        .schema
        .as_ref()
        .map(|s| Grammar::JsonSchema(s.to_string()));
    let opts = GenerateOptions {
        sampling,
        penalties,
        max_tokens: plan.max_tokens,
        stop: stop_bounded,
        stop_tokens: Bounded::empty(),
        grammar,
        draft: plan.draft_policy,
        stream: Stream::Parts,
    };

    let mut texts = Vec::with_capacity(plan.turns.len());
    let mut item_finishes: Vec<&'static str> = Vec::with_capacity(plan.turns.len());
    let mut item_usages: Vec<(u32, u32, u32, u32, u32)> = Vec::with_capacity(plan.turns.len());
    let mut item_jsons: Vec<Option<Value>> = Vec::with_capacity(plan.turns.len());

    req.stage("answering");
    for (idx, turn) in plan.turns.iter().enumerate() {
        req.set_stream_item(idx);

        // Resolve staged images & timestamped videos through the author API (`ArtifactStore`).
        let mut media_handles: Vec<Media> = Vec::with_capacity(turn.media.len());
        let mut media_sizes: Vec<(u32, u32)> = Vec::with_capacity(turn.media.len());
        for m in &turn.media {
            if !meta.has_vision {
                return Err(AuthorError::Unsupported {
                    op: "qwen_lm::media".into(),
                    detail: format!(
                        "loaded `{}` checkpoint does not include a vision tower for image/video inputs",
                        meta.arch
                    ),
                });
            }
            match m {
                ResolvedMediaItem::Image { artifact_id } => {
                    let img = req.staged_image(artifact_id)?;
                    media_sizes.push((img.width(), img.height()));
                    media_handles.push(Media::Image(img));
                }
                ResolvedMediaItem::Video { artifact_id, fps } => {
                    let video = req.staged_video(artifact_id)?;
                    let sample_fps = fps.unwrap_or(meta.vision_sample_fps) as f32;
                    let frame_times = video.frame_times_secs();
                    media_sizes.push((video.width(), video.height()));
                    media_handles.push(Media::Video {
                        video,
                        fps: sample_fps,
                        frame_times,
                    });
                }
            }
        }

        let (turn_system, turn_text) = resolve_turn_system_and_text(
            &plan.system,
            meta.default_system_prompt.as_deref(),
            meta.h3_pe_assets.as_ref(),
            turn,
            &media_sizes,
        );

        // Build ordered multimodal `UserPart` segments preserving exact `<__media__>` positions.
        let user_parts = interleave_media_parts(
            turn_text.as_str(),
            media_handles.as_slice(),
            UserPart::Text,
            UserPart::Media,
        );

        // Build full conversation turns including optional prior multi-turn history.
        let hist_user_parts: Vec<Option<[UserPart<'_>; 1]>> = turn
            .history
            .iter()
            .map(|(role, text)| match role {
                HistoryRole::User => Some([UserPart::Text(text.as_str())]),
                HistoryRole::Assistant => None,
            })
            .collect();
        let hist_asst_parts: Vec<Option<[Part; 1]>> = turn
            .history
            .iter()
            .map(|(role, text)| match role {
                HistoryRole::Assistant => Some([Part::Text(text.clone())]),
                HistoryRole::User => None,
            })
            .collect();

        let mut turns: Vec<Turn<'_>> = Vec::with_capacity(turn.history.len() + 2);
        if !turn_system.is_empty() {
            turns.push(Turn::System(turn_system.as_str()));
        }
        for i in 0..turn.history.len() {
            if let Some(ref up) = hist_user_parts[i] {
                turns.push(Turn::User(up));
            } else if let Some(ref ap) = hist_asst_parts[i] {
                turns.push(Turn::Assistant(ap));
            }
        }
        turns.push(Turn::User(&user_parts));

        let chat = Chat {
            turns: &turns,
            generation_prompt: true,
            reasoning,
            tools: None,
        };
        let prompt_tokens = req.template(slot, model, &chat)?;
        let mut sess = req.session(slot).reusable();
        let generated = req.generate(&mut sess, &prompt_tokens, model, &opts).await?;

        let final_text = if plan.thinking {
            generated.text.trim_start().to_owned()
        } else {
            generated.text.clone()
        };
        let parsed_json = if plan.schema.is_some() && !matches!(generated.stop, StopReason::Cancelled)
        {
            serde_json::from_str::<Value>(final_text.trim()).ok()
        } else {
            None
        };
        let finish = stop_reason_wire(&generated.stop);
        item_finishes.push(finish);
        item_usages.push((
            generated.usage.prompt,
            generated.usage.cached,
            generated.usage.generated,
            generated.usage.drafted,
            generated.usage.accepted,
        ));
        item_jsons.push(parsed_json);
        texts.push(final_text);

        if matches!(generated.stop, StopReason::Cancelled) {
            break;
        }
    }

    let summary = summarize_batch_completion(
        plan.batch_output,
        plan.schema.is_some(),
        item_finishes,
        item_usages,
        item_jsons,
    );
    if let Some(j) = summary.single_json {
        req.set_output_meta("json", j);
    }
    if let Some(js) = summary.aligned_jsons {
        req.set_output_meta("jsons", Value::Array(js));
    }
    req.set_output_meta("finish_reason", json!(summary.finish_reason));
    if plan.batch_output || summary.finish_reasons.len() > 1 {
        req.set_output_meta("finish_reasons", json!(summary.finish_reasons));
    }
    req.set_output_meta("items", Value::Array(summary.items));
    req.set_output_meta("arch", json!(meta.arch));
    req.set_output_meta("backend", json!("strassen-llm"));
    req.set_output_meta("usage", summary.usage);
    Ok(texts)
}

// ============================================================================
// Pure Preparation & Staged Media Resolution (NO 700-line copy-pasted parser!)
// ============================================================================

fn parse_draft_policy(raw: Option<&str>) -> std::result::Result<DraftPolicy, ModelError> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        // Owner decision (2026-12-22): Default to `DraftPolicy::Auto` so Qwen3.5 gets automatic
        // MTP speculative decoding when eligible (with VRAM-headroom gating, lossless rejection
        // sampling, and adaptive backoff), while models without an MTP head stay cleanly lockstep.
        return Ok(DraftPolicy::Auto);
    };
    let lower = s.to_ascii_lowercase();
    match lower.as_str() {
        "auto" => Ok(DraftPolicy::Auto),
        "off" => Ok(DraftPolicy::Off),
        other => {
            if let Some(k_str) = other.strip_prefix("force:")
                && let Ok(k) = k_str.parse::<u32>()
                && (1..=16).contains(&k)
            {
                return Ok(DraftPolicy::Force(k));
            }
            Err(ModelError::InvalidInput(format!(
                "invalid `draft_policy` {other:?}; expected \"off\", \"auto\", or \"force:1..16\""
            )))
        }
    }
}

fn extract_messages_history(
    raw: Option<Value>,
) -> std::result::Result<(Option<String>, Vec<(HistoryRole, String)>, Option<String>), ModelError> {
    let Some(val) = raw.filter(|v| !v.is_null()) else {
        return Ok((None, Vec::new(), None));
    };
    let arr = val
        .as_array()
        .ok_or_else(|| ModelError::InvalidInput("`messages` must be a JSON array".into()))?;
    if arr.is_empty() {
        return Err(ModelError::InvalidInput(
            "`messages` array cannot be empty".into(),
        ));
    }
    let mut system_parts = Vec::new();
    let mut turns: Vec<(HistoryRole, String)> = Vec::new();
    for (idx, item) in arr.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| ModelError::InvalidInput(format!("`messages[{idx}]` must be an object")))?;
        let role = obj
            .get("role")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .ok_or_else(|| {
                ModelError::InvalidInput(format!("`messages[{idx}]` missing string `role`"))
            })?;
        let content = match obj.get("content") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => parts
                .iter()
                .filter_map(|p| {
                    p.as_str()
                        .or_else(|| p.get("text").and_then(Value::as_str))
                        .map(str::to_owned)
                })
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        match role.as_str() {
            "system" | "developer" => {
                if !content.trim().is_empty() {
                    system_parts.push(content);
                }
            }
            "user" => turns.push((HistoryRole::User, content)),
            "assistant" => turns.push((HistoryRole::Assistant, content)),
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "`messages[{idx}].role` {other:?} is unsupported (expected system/user/assistant)"
                )));
            }
        }
    }
    let Some((HistoryRole::User, last_user)) = turns.pop() else {
        return Err(ModelError::InvalidInput(
            "`messages` must end with a `user` turn".into(),
        ));
    };
    let sys = (!system_parts.is_empty()).then(|| system_parts.join("\n"));
    Ok((sys, turns, Some(last_user)))
}

#[derive(Default, Clone, Copy)]
struct VideoSamplingParams {
    fps: Option<f64>,
    min_frames: Option<usize>,
    max_frames: Option<usize>,
    max_edge: Option<u32>,
    video_end: Option<f64>,
}

fn register_staged_media(
    media: &mut StagedMedia,
    field: &str,
    expected_kind: Option<MediaKind>,
    artifact_id: String,
    staged: Option<&StagedInputs>,
    video_params: VideoSamplingParams,
    out_images: &mut Vec<StagedMediaRegistration>,
    out_videos: &mut Vec<StagedVideoRegistration>,
) -> std::result::Result<ResolvedMediaItem, ModelError> {
    let resolved_kind = if let Some(staged_in) = staged {
        match expected_kind {
            Some(k) => media.resolve(field, k, staged_in)?,
            None => media.resolve_any_of(field, &[MediaKind::Image, MediaKind::Video], staged_in)?,
        };
        let resolved = media.resolved().ok_or_else(|| {
            ModelError::InvalidInput(format!("staged media `{field}` did not resolve"))
        })?;
        let path = resolved
            .path()
            .ok_or_else(|| {
                ModelError::InvalidInput(format!("staged media `{field}` has no local file path"))
            })?
            .to_path_buf();
        match resolved.kind {
            MediaKind::Video => {
                out_videos.push(StagedVideoRegistration {
                    artifact_id: artifact_id.clone(),
                    path,
                    fps: video_params.fps,
                    min_frames: video_params.min_frames,
                    max_frames: video_params.max_frames,
                    max_edge: video_params.max_edge,
                    video_end: video_params.video_end,
                });
                MediaKind::Video
            }
            _ => {
                out_images.push(StagedMediaRegistration {
                    artifact_id: artifact_id.clone(),
                    path,
                    media_type: resolved.media_type.clone(),
                });
                MediaKind::Image
            }
        }
    } else {
        media.validate_ref(field)?;
        expected_kind.or(media.kind()).unwrap_or(MediaKind::Image)
    };
    Ok(match resolved_kind {
        MediaKind::Video => ResolvedMediaItem::Video {
            artifact_id,
            fps: video_params.fps,
        },
        _ => ResolvedMediaItem::Image { artifact_id },
    })
}

fn build_prompt_input_turn(
    mut prompt: PromptInput,
    _is_caption: bool,
    staged: Option<&StagedInputs>,
    out_images: &mut Vec<StagedMediaRegistration>,
    out_videos: &mut Vec<StagedVideoRegistration>,
) -> std::result::Result<ResolvedTurnPlan, ModelError> {
    if !prompt.references.is_empty() && prompt.text.contains(MEDIA_MARKER) {
        return Err(ModelError::InvalidInput(format!(
            "`prompt` must not contain `{MEDIA_MARKER}` with named references"
        )));
    }

    let mut registered: Vec<(String, Option<ResolvedMediaItem>)> =
        Vec::with_capacity(prompt.references.len());
    for (idx, pref) in prompt.references.iter_mut().enumerate() {
        let art_id = format!("llm_ref_{idx}");
        let field = format!("prompt.references[{idx}]");
        let item = register_staged_media(
            &mut pref.media,
            &field,
            None,
            art_id,
            staged,
            VideoSamplingParams::default(),
            out_images,
            out_videos,
        )?;
        registered.push((format!("<{}>", pref.name), Some(item)));
    }

    // Scan `prompt.text` left-to-right so inline `<__media__>` markers and attached media follow
    // exact first-appearance order in the prompt text (never swapping `"Compare <b> with <a>"`
    // when references arrive as `[a, b]`, and never duplicating a repeated mention).
    let raw_text = prompt.text;
    let mut cursor = 0usize;
    let mut body = String::with_capacity(raw_text.len());
    let mut has_non_empty_text = false;
    let mut mentioned_media = Vec::with_capacity(registered.len());

    loop {
        let rest = &raw_text[cursor..];
        let mut next_match: Option<(usize, usize, usize)> = None;
        for (ref_idx, (placeholder, item)) in registered.iter().enumerate() {
            if item.is_none() {
                continue;
            }
            if let Some(rel_pos) = rest.find(placeholder.as_str()) {
                let pat_len = placeholder.len();
                let is_better = match next_match {
                    None => true,
                    Some((best_pos, best_len, _)) => {
                        rel_pos < best_pos || (rel_pos == best_pos && pat_len > best_len)
                    }
                };
                if is_better {
                    next_match = Some((rel_pos, pat_len, ref_idx));
                }
            }
        }
        let Some((rel_pos, pat_len, ref_idx)) = next_match else {
            break;
        };
        let prefix = &rest[..rel_pos];
        if !prefix.trim().is_empty() {
            has_non_empty_text = true;
        }
        body.push_str(prefix);
        body.push_str(MEDIA_MARKER);
        mentioned_media.push(
            registered[ref_idx]
                .1
                .take()
                .expect("unconsumed reference item"),
        );
        cursor += rel_pos + pat_len;
    }

    let tail = &raw_text[cursor..];
    if !tail.trim().is_empty() {
        has_non_empty_text = true;
    }
    body.push_str(tail);

    // Prepend unmentioned references in their original reference list order with matching leading
    // `<__media__>` markers so every marker aligns 1:1 with `turn.media`.
    let mut media_items = Vec::with_capacity(registered.len());
    let mut unmentioned_count = 0usize;
    for (_, item) in registered {
        if let Some(item) = item {
            media_items.push(item);
            unmentioned_count += 1;
        }
    }
    media_items.extend(mentioned_media);

    if !has_non_empty_text {
        if media_items.is_empty() {
            return Err(ModelError::InvalidInput(
                "requires non-empty `prompt` or media references".into(),
            ));
        }
        if body.trim().is_empty() {
            body = DEFAULT_CAPTION_PROMPT.to_owned();
        } else {
            body.push('\n');
            body.push_str(DEFAULT_CAPTION_PROMPT);
        }
    }

    let text = if unmentioned_count == 0 {
        body
    } else {
        let mut combined =
            String::with_capacity(unmentioned_count * (MEDIA_MARKER.len() + 1) + body.len());
        for _ in 0..unmentioned_count {
            combined.push_str(MEDIA_MARKER);
            combined.push('\n');
        }
        combined.push_str(&body);
        combined
    };

    Ok(ResolvedTurnPlan {
        text,
        media: media_items,
        history: Vec::new(),
    })
}

#[allow(clippy::too_many_arguments)]
fn build_ask_turns(
    prompt: String,
    mut images: Vec<StagedMedia>,
    mut videos: Vec<StagedMedia>,
    prompts: Vec<Value>,
    messages_history: Vec<(HistoryRole, String)>,
    messages_user: Option<String>,
    is_caption: bool,
    staged: Option<&StagedInputs>,
    video_params: VideoSamplingParams,
    out_images: &mut Vec<StagedMediaRegistration>,
    out_videos: &mut Vec<StagedVideoRegistration>,
) -> std::result::Result<Vec<ResolvedTurnPlan>, ModelError> {
    if !prompts.is_empty() {
        if !prompt.trim().is_empty() || !images.is_empty() || !videos.is_empty() {
            return Err(ModelError::InvalidInput(
                "cannot combine `prompts` with top-level `prompt`, `images`, or `videos`".into(),
            ));
        }
        let mut turns = Vec::with_capacity(prompts.len());
        for (i, item) in prompts.into_iter().enumerate() {
            let obj = item.as_object().ok_or_else(|| {
                ModelError::InvalidInput(format!("`prompts[{i}]` must be a JSON object"))
            })?;
            let mut text = obj
                .get("text")
                .or_else(|| obj.get("prompt"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let mut media = Vec::new();
            if let Some(arr) = obj.get("images").and_then(Value::as_array) {
                for (j, mv) in arr.iter().enumerate() {
                    let field = format!("prompts.{i}.images.{j}");
                    let mut sm = StagedMedia::from_wire_value(&field, mv.clone())?;
                    media.push(register_staged_media(
                        &mut sm,
                        &field,
                        Some(MediaKind::Image),
                        format!("llm_p{i}_img_{j}"),
                        staged,
                        video_params,
                        out_images,
                        out_videos,
                    )?);
                }
            }
            if let Some(arr) = obj.get("videos").and_then(Value::as_array) {
                for (j, mv) in arr.iter().enumerate() {
                    let field = format!("prompts.{i}.videos.{j}");
                    let mut sm = StagedMedia::from_wire_value(&field, mv.clone())?;
                    media.push(register_staged_media(
                        &mut sm,
                        &field,
                        Some(MediaKind::Video),
                        format!("llm_p{i}_vid_{j}"),
                        staged,
                        video_params,
                        out_images,
                        out_videos,
                    )?);
                }
            }
            if text.trim().is_empty() {
                if is_caption && !media.is_empty() {
                    text = DEFAULT_CAPTION_PROMPT.to_owned();
                } else {
                    return Err(ModelError::InvalidInput(format!(
                        "`prompts[{i}].text` must be non-empty"
                    )));
                }
            }
            turns.push(ResolvedTurnPlan {
                text,
                media,
                history: Vec::new(),
            });
        }
        return Ok(turns);
    }

    let mut media = Vec::with_capacity(images.len() + videos.len());
    for (j, sm) in images.iter_mut().enumerate() {
        media.push(register_staged_media(
            sm,
            &format!("images.{j}"),
            Some(MediaKind::Image),
            format!("llm_img_{j}"),
            staged,
            video_params,
            out_images,
            out_videos,
        )?);
    }
    for (j, sm) in videos.iter_mut().enumerate() {
        media.push(register_staged_media(
            sm,
            &format!("videos.{j}"),
            Some(MediaKind::Video),
            format!("llm_vid_{j}"),
            staged,
            video_params,
            out_images,
            out_videos,
        )?);
    }
    let effective_text = if let Some(u) = messages_user {
        u
    } else if !prompt.trim().is_empty() {
        prompt
    } else if !media.is_empty() {
        DEFAULT_CAPTION_PROMPT.to_owned()
    } else {
        return Err(ModelError::InvalidInput(
            "requires non-empty `prompt`, `messages`, `images`, `videos`, or `prompts`".into(),
        ));
    };
    Ok(vec![ResolvedTurnPlan {
        text: effective_text,
        media,
        history: messages_history,
    }])
}

fn resolve_or_build_qwen35_ask(
    req: &Request<'_>,
    input: qwen3_5::AskInput,
) -> Result<LlmResolvedPlan> {
    if let Ok(plan) = req.config::<LlmResolvedPlan>(LLM_PLAN_SLOT) {
        return Ok(plan);
    }
    let f = input.into_fields();
    let mut imgs = Vec::new();
    let mut vids = Vec::new();
    let turns = build_ask_turns(
        f.prompt,
        f.images,
        f.videos,
        f.prompts,
        Vec::new(),
        None,
        false,
        None,
        VideoSamplingParams::default(),
        &mut imgs,
        &mut vids,
    )
    .map_err(|e| AuthorError::InvalidOp {
        op: "qwen3.5/ask".into(),
        detail: e.to_string(),
    })?;
    let draft_policy = parse_draft_policy(f.draft_policy.as_deref()).map_err(|e| {
        AuthorError::InvalidOp {
            op: "qwen3.5/ask".into(),
            detail: e.to_string(),
        }
    })?;
    Ok(LlmResolvedPlan {
        system: f.system,
        turns,
        batch_output: true,
        thinking: f.thinking,
        reasoning_effort: None,
        max_tokens: f.max_tokens.clamp(0, 32768) as u32,
        temperature: f.temperature as f32,
        top_p: f.top_p as f32,
        top_k: f.top_k.unwrap_or(0).max(0) as u32,
        seed: f.seed,
        presence_penalty: f.presence_penalty as f32,
        stop: f.stop,
        schema: f.schema,
        draft_policy,
    })
}

fn resolve_or_build_qwen35_caption(
    req: &Request<'_>,
    input: qwen3_5::CaptionInput,
) -> Result<LlmResolvedPlan> {
    if let Ok(plan) = req.config::<LlmResolvedPlan>(LLM_PLAN_SLOT) {
        return Ok(plan);
    }
    let f = input.into_fields();
    let mut imgs = Vec::new();
    let mut vids = Vec::new();
    let turns = build_ask_turns(
        f.prompt,
        f.images,
        f.videos,
        f.prompts,
        Vec::new(),
        None,
        true,
        None,
        VideoSamplingParams::default(),
        &mut imgs,
        &mut vids,
    )
    .map_err(|e| AuthorError::InvalidOp {
        op: "qwen3.5/caption".into(),
        detail: e.to_string(),
    })?;
    let draft_policy = parse_draft_policy(f.draft_policy.as_deref()).map_err(|e| {
        AuthorError::InvalidOp {
            op: "qwen3.5/caption".into(),
            detail: e.to_string(),
        }
    })?;
    Ok(LlmResolvedPlan {
        system: f.system,
        turns,
        batch_output: true,
        thinking: f.thinking,
        reasoning_effort: None,
        max_tokens: f.max_tokens.clamp(0, 32768) as u32,
        temperature: f.temperature as f32,
        top_p: f.top_p as f32,
        top_k: 0,
        seed: f.seed,
        presence_penalty: f.presence_penalty as f32,
        stop: f.stop,
        schema: None,
        draft_policy,
    })
}

fn resolve_or_build_qwen35_write(
    req: &Request<'_>,
    input: qwen3_5::WriteInput,
) -> Result<LlmResolvedPlan> {
    if let Ok(plan) = req.config::<LlmResolvedPlan>(LLM_PLAN_SLOT) {
        return Ok(plan);
    }
    let f = input.into_fields();
    let mut imgs = Vec::new();
    let mut vids = Vec::new();
    let turn = build_prompt_input_turn(f.prompt, false, None, &mut imgs, &mut vids).map_err(
        |e| AuthorError::InvalidOp {
            op: "qwen3.5/write".into(),
            detail: e.to_string(),
        },
    )?;
    let draft_policy = parse_draft_policy(f.draft_policy.as_deref()).map_err(|e| {
        AuthorError::InvalidOp {
            op: "qwen3.5/write".into(),
            detail: e.to_string(),
        }
    })?;
    Ok(LlmResolvedPlan {
        system: f.system,
        turns: vec![turn],
        batch_output: false,
        thinking: f.thinking,
        reasoning_effort: None,
        max_tokens: f.max_tokens.clamp(0, 32768) as u32,
        temperature: f.temperature as f32,
        top_p: f.top_p as f32,
        top_k: 0,
        seed: f.seed.unwrap_or(0),
        presence_penalty: f.presence_penalty as f32,
        stop: Vec::new(),
        schema: None,
        draft_policy,
    })
}

fn resolve_or_build_qwen3_ask(
    req: &Request<'_>,
    input: qwen3::AskInput,
) -> Result<LlmResolvedPlan> {
    if let Ok(plan) = req.config::<LlmResolvedPlan>(LLM_PLAN_SLOT) {
        return Ok(plan);
    }
    let f = input.into_fields();
    let mut imgs = Vec::new();
    let mut vids = Vec::new();
    let turns = build_ask_turns(
        f.prompt,
        f.images,
        f.videos,
        f.prompts,
        Vec::new(),
        None,
        false,
        None,
        VideoSamplingParams::default(),
        &mut imgs,
        &mut vids,
    )
    .map_err(|e| AuthorError::InvalidOp {
        op: "qwen3/ask".into(),
        detail: e.to_string(),
    })?;
    let draft_policy = parse_draft_policy(f.draft_policy.as_deref()).map_err(|e| {
        AuthorError::InvalidOp {
            op: "qwen3/ask".into(),
            detail: e.to_string(),
        }
    })?;
    Ok(LlmResolvedPlan {
        system: f.system,
        turns,
        batch_output: true,
        thinking: f.thinking,
        reasoning_effort: f.reasoning_effort,
        max_tokens: f.max_tokens.clamp(0, 32768) as u32,
        temperature: f.temperature.unwrap_or(0.0) as f32,
        top_p: f.top_p.unwrap_or(1.0) as f32,
        top_k: f.top_k.max(0) as u32,
        seed: f.seed.unwrap_or(0),
        presence_penalty: f.presence_penalty as f32,
        stop: f.stop,
        schema: f.schema,
        draft_policy,
    })
}

fn resolve_or_build_qwen3_caption(
    req: &Request<'_>,
    input: qwen3::CaptionInput,
) -> Result<LlmResolvedPlan> {
    if let Ok(plan) = req.config::<LlmResolvedPlan>(LLM_PLAN_SLOT) {
        return Ok(plan);
    }
    let f = input.into_fields();
    let mut imgs = Vec::new();
    let mut vids = Vec::new();
    let turn = build_prompt_input_turn(f.prompt, true, None, &mut imgs, &mut vids).map_err(
        |e| AuthorError::InvalidOp {
            op: "qwen3/caption".into(),
            detail: e.to_string(),
        },
    )?;
    let draft_policy = parse_draft_policy(f.draft_policy.as_deref()).map_err(|e| {
        AuthorError::InvalidOp {
            op: "qwen3/caption".into(),
            detail: e.to_string(),
        }
    })?;
    Ok(LlmResolvedPlan {
        system: f.system,
        turns: vec![turn],
        batch_output: false,
        thinking: f.thinking,
        reasoning_effort: f.reasoning_effort,
        max_tokens: f.max_tokens.clamp(0, 32768) as u32,
        temperature: f.temperature.unwrap_or(0.0) as f32,
        top_p: f.top_p.unwrap_or(1.0) as f32,
        top_k: f.top_k.max(0) as u32,
        seed: f.seed.unwrap_or(0),
        presence_penalty: f.presence_penalty as f32,
        stop: Vec::new(),
        schema: None,
        draft_policy,
    })
}

fn resolve_or_build_qwen3_write(
    req: &Request<'_>,
    input: qwen3::WriteInput,
) -> Result<LlmResolvedPlan> {
    if let Ok(plan) = req.config::<LlmResolvedPlan>(LLM_PLAN_SLOT) {
        return Ok(plan);
    }
    let f = input.into_fields();
    let mut imgs = Vec::new();
    let mut vids = Vec::new();
    let turn = build_prompt_input_turn(f.prompt, false, None, &mut imgs, &mut vids).map_err(
        |e| AuthorError::InvalidOp {
            op: "qwen3/write".into(),
            detail: e.to_string(),
        },
    )?;
    let draft_policy = parse_draft_policy(f.draft_policy.as_deref()).map_err(|e| {
        AuthorError::InvalidOp {
            op: "qwen3/write".into(),
            detail: e.to_string(),
        }
    })?;
    Ok(LlmResolvedPlan {
        system: f.system,
        turns: vec![turn],
        batch_output: false,
        thinking: f.thinking,
        reasoning_effort: f.reasoning_effort,
        max_tokens: f.max_tokens.clamp(0, 32768) as u32,
        temperature: f.temperature.unwrap_or(0.0) as f32,
        top_p: f.top_p.unwrap_or(1.0) as f32,
        top_k: f.top_k.max(0) as u32,
        seed: f.seed.unwrap_or(0),
        presence_penalty: f.presence_penalty as f32,
        stop: Vec::new(),
        schema: None,
        draft_policy,
    })
}

fn resolve_or_build_qwen4_ask(
    req: &Request<'_>,
    input: qwen4::AskInput,
) -> Result<LlmResolvedPlan> {
    if let Ok(plan) = req.config::<LlmResolvedPlan>(LLM_PLAN_SLOT) {
        return Ok(plan);
    }
    let f = input.into_fields();
    let mut imgs = Vec::new();
    let mut vids = Vec::new();
    let turns = build_ask_turns(
        f.prompt,
        f.images,
        f.videos,
        f.prompts,
        Vec::new(),
        None,
        false,
        None,
        VideoSamplingParams::default(),
        &mut imgs,
        &mut vids,
    )
    .map_err(|e| AuthorError::InvalidOp {
        op: "qwen4/ask".into(),
        detail: e.to_string(),
    })?;
    Ok(LlmResolvedPlan {
        system: f.system,
        turns,
        batch_output: true,
        thinking: f.thinking,
        reasoning_effort: None,
        max_tokens: f.max_tokens.clamp(0, 32768) as u32,
        temperature: f.temperature as f32,
        top_p: f.top_p as f32,
        top_k: f.top_k.unwrap_or(0).max(0) as u32,
        seed: f.seed,
        presence_penalty: f.presence_penalty as f32,
        stop: f.stop,
        schema: f.schema,
        draft_policy: DraftPolicy::Auto,
    })
}

fn resolve_or_build_qwen4_caption(
    req: &Request<'_>,
    input: qwen4::CaptionInput,
) -> Result<LlmResolvedPlan> {
    if let Ok(plan) = req.config::<LlmResolvedPlan>(LLM_PLAN_SLOT) {
        return Ok(plan);
    }
    let f = input.into_fields();
    let mut imgs = Vec::new();
    let mut vids = Vec::new();
    let turns = build_ask_turns(
        f.prompt,
        f.images,
        f.videos,
        f.prompts,
        Vec::new(),
        None,
        true,
        None,
        VideoSamplingParams::default(),
        &mut imgs,
        &mut vids,
    )
    .map_err(|e| AuthorError::InvalidOp {
        op: "qwen4/caption".into(),
        detail: e.to_string(),
    })?;
    Ok(LlmResolvedPlan {
        system: f.system,
        turns,
        batch_output: true,
        thinking: f.thinking,
        reasoning_effort: None,
        max_tokens: f.max_tokens.clamp(0, 32768) as u32,
        temperature: f.temperature as f32,
        top_p: f.top_p as f32,
        top_k: 0,
        seed: f.seed,
        presence_penalty: f.presence_penalty as f32,
        stop: f.stop,
        schema: None,
        draft_policy: DraftPolicy::Auto,
    })
}

fn resolve_or_build_qwen4_write(
    req: &Request<'_>,
    input: qwen4::WriteInput,
) -> Result<LlmResolvedPlan> {
    if let Ok(plan) = req.config::<LlmResolvedPlan>(LLM_PLAN_SLOT) {
        return Ok(plan);
    }
    let f = input.into_fields();
    let mut imgs = Vec::new();
    let mut vids = Vec::new();
    let turn = build_prompt_input_turn(f.prompt, false, None, &mut imgs, &mut vids).map_err(
        |e| AuthorError::InvalidOp {
            op: "qwen4/write".into(),
            detail: e.to_string(),
        },
    )?;
    Ok(LlmResolvedPlan {
        system: f.system,
        turns: vec![turn],
        batch_output: false,
        thinking: f.thinking,
        reasoning_effort: None,
        max_tokens: f.max_tokens.clamp(0, 32768) as u32,
        temperature: f.temperature as f32,
        top_p: f.top_p as f32,
        top_k: 0,
        seed: f.seed.unwrap_or(0),
        presence_penalty: f.presence_penalty as f32,
        stop: Vec::new(),
        schema: None,
        draft_policy: DraftPolicy::Auto,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetQwenPackage {
    Qwen3,
    Qwen35,
    Qwen4,
}

impl TargetQwenPackage {
    fn from_application(application: &str) -> Self {
        let lc = application.trim().to_ascii_lowercase();
        if lc == "qwen3:app" || lc == "_/qwen3" || lc == "qwen3" {
            Self::Qwen3
        } else if lc == "qwen4:app"
            || lc == "_/qwen4"
            || lc == "qwen4"
            || lc == "_/qwen-4"
            || lc == "qwen-4"
        {
            Self::Qwen4
        } else {
            Self::Qwen35
        }
    }

    const fn package_id(self) -> &'static str {
        match self {
            Self::Qwen3 => "_/qwen3",
            Self::Qwen35 => "_/qwen3.5",
            Self::Qwen4 => "_/qwen4",
        }
    }
}

fn prepare_llm_invocation(
    entrypoint: &str,
    mut payload: Value,
    meta: &PrepareMeta,
    staged: Option<&StagedInputs>,
) -> std::result::Result<EntrypointPrepareHints, ModelError> {
    let target = TargetQwenPackage::from_application(&meta.application);
    let target_pkg = target.package_id();
    let canonical_ep = match entrypoint.trim() {
        "" | "ask" => "ask",
        "caption" => "caption",
        "write" => "write",
        other => {
            return Err(ModelError::InvalidInput(format!(
                "unsupported entrypoint `{other}` for `{target_pkg}` (expected ask, caption, or write)"
            )));
        }
    };

    // Extract optional interactive multi-turn `messages` cleanly BEFORE strict
    // `ModelInputs::from_wire_value` validation (`draft_policy` is a declared schema field).
    let mut raw_messages = None;
    if let Some(obj) = payload.as_object_mut() {
        raw_messages = obj.remove("messages");
        if raw_messages.is_some()
            && !obj.contains_key("prompt")
            && obj.get("prompts").is_none()
        {
            obj.insert("prompt".into(), Value::String(String::new()));
        }
    }
    let (msg_sys, msg_history, msg_user) = extract_messages_history(raw_messages)?;

    let mut staged_images = Vec::new();
    let mut staged_videos = Vec::new();
    let mut image_max_edge: Option<u32> = None;

    let plan: LlmResolvedPlan = match (target, canonical_ep) {
        (TargetQwenPackage::Qwen35, "ask") => {
            let parsed = qwen3_5::AskInput::from_wire_value(payload.clone())?;
            let f = parsed.into_fields();
            let draft_policy = parse_draft_policy(f.draft_policy.as_deref())?;
            let vparams = VideoSamplingParams {
                fps: f.fps,
                min_frames: f.min_frames.map(|v| v as usize),
                max_frames: f.max_frames.map(|v| v as usize),
                max_edge: f.max_edge.map(|v| v as u32),
                video_end: f.video_end,
            };
            image_max_edge = vparams.max_edge;
            let turns = build_ask_turns(
                f.prompt,
                f.images,
                f.videos,
                f.prompts,
                msg_history,
                msg_user,
                false,
                staged,
                vparams,
                &mut staged_images,
                &mut staged_videos,
            )?;
            let system = if !f.system.trim().is_empty() {
                f.system
            } else {
                msg_sys.unwrap_or_default()
            };
            LlmResolvedPlan {
                system,
                turns,
                batch_output: true,
                thinking: f.thinking,
                reasoning_effort: None,
                max_tokens: f.max_tokens.clamp(0, 32768) as u32,
                temperature: f.temperature as f32,
                top_p: f.top_p as f32,
                top_k: f.top_k.unwrap_or(0).max(0) as u32,
                seed: f.seed,
                presence_penalty: f.presence_penalty as f32,
                stop: f.stop,
                schema: f.schema,
                draft_policy,
            }
        }
        (TargetQwenPackage::Qwen35, "caption") => {
            let parsed = qwen3_5::CaptionInput::from_wire_value(payload.clone())?;
            let f = parsed.into_fields();
            let draft_policy = parse_draft_policy(f.draft_policy.as_deref())?;
            let vparams = VideoSamplingParams {
                fps: f.fps,
                min_frames: f.min_frames.map(|v| v as usize),
                max_frames: f.max_frames.map(|v| v as usize),
                max_edge: f.max_edge.map(|v| v as u32),
                video_end: f.video_end,
            };
            image_max_edge = vparams.max_edge;
            let turns = build_ask_turns(
                f.prompt,
                f.images,
                f.videos,
                f.prompts,
                msg_history,
                msg_user,
                true,
                staged,
                vparams,
                &mut staged_images,
                &mut staged_videos,
            )?;
            let system = if !f.system.trim().is_empty() {
                f.system
            } else {
                msg_sys.unwrap_or_default()
            };
            LlmResolvedPlan {
                system,
                turns,
                batch_output: true,
                thinking: f.thinking,
                reasoning_effort: None,
                max_tokens: f.max_tokens.clamp(0, 32768) as u32,
                temperature: f.temperature as f32,
                top_p: f.top_p as f32,
                top_k: 0,
                seed: f.seed,
                presence_penalty: f.presence_penalty as f32,
                stop: f.stop,
                schema: None,
                draft_policy,
            }
        }
        (TargetQwenPackage::Qwen35, "write") => {
            let parsed = qwen3_5::WriteInput::from_wire_value(payload.clone())?;
            let f = parsed.into_fields();
            let draft_policy = parse_draft_policy(f.draft_policy.as_deref())?;
            let turn = build_prompt_input_turn(
                f.prompt,
                false,
                staged,
                &mut staged_images,
                &mut staged_videos,
            )?;
            LlmResolvedPlan {
                system: f.system,
                turns: vec![turn],
                batch_output: false,
                thinking: f.thinking,
                reasoning_effort: None,
                max_tokens: f.max_tokens.clamp(0, 32768) as u32,
                temperature: f.temperature as f32,
                top_p: f.top_p as f32,
                top_k: 0,
                seed: f.seed.unwrap_or(0),
                presence_penalty: f.presence_penalty as f32,
                stop: Vec::new(),
                schema: None,
                draft_policy,
            }
        }
        (TargetQwenPackage::Qwen4, "ask") => {
            let parsed = qwen4::AskInput::from_wire_value(payload.clone())?;
            let f = parsed.into_fields();
            let vparams = VideoSamplingParams {
                fps: f.fps,
                min_frames: f.min_frames.map(|v| v as usize),
                max_frames: f.max_frames.map(|v| v as usize),
                max_edge: f.max_edge.map(|v| v as u32),
                video_end: f.video_end,
            };
            image_max_edge = vparams.max_edge;
            let turns = build_ask_turns(
                f.prompt,
                f.images,
                f.videos,
                f.prompts,
                msg_history,
                msg_user,
                false,
                staged,
                vparams,
                &mut staged_images,
                &mut staged_videos,
            )?;
            let system = if !f.system.trim().is_empty() {
                f.system
            } else {
                msg_sys.unwrap_or_default()
            };
            LlmResolvedPlan {
                system,
                turns,
                batch_output: true,
                thinking: f.thinking,
                reasoning_effort: None,
                max_tokens: f.max_tokens.clamp(0, 32768) as u32,
                temperature: f.temperature as f32,
                top_p: f.top_p as f32,
                top_k: f.top_k.unwrap_or(0).max(0) as u32,
                seed: f.seed,
                presence_penalty: f.presence_penalty as f32,
                stop: f.stop,
                schema: f.schema,
                draft_policy: DraftPolicy::Auto,
            }
        }
        (TargetQwenPackage::Qwen4, "caption") => {
            let parsed = qwen4::CaptionInput::from_wire_value(payload.clone())?;
            let f = parsed.into_fields();
            let vparams = VideoSamplingParams {
                fps: f.fps,
                min_frames: f.min_frames.map(|v| v as usize),
                max_frames: f.max_frames.map(|v| v as usize),
                max_edge: f.max_edge.map(|v| v as u32),
                video_end: f.video_end,
            };
            image_max_edge = vparams.max_edge;
            let turns = build_ask_turns(
                f.prompt,
                f.images,
                f.videos,
                f.prompts,
                msg_history,
                msg_user,
                true,
                staged,
                vparams,
                &mut staged_images,
                &mut staged_videos,
            )?;
            let system = if !f.system.trim().is_empty() {
                f.system
            } else {
                msg_sys.unwrap_or_default()
            };
            LlmResolvedPlan {
                system,
                turns,
                batch_output: true,
                thinking: f.thinking,
                reasoning_effort: None,
                max_tokens: f.max_tokens.clamp(0, 32768) as u32,
                temperature: f.temperature as f32,
                top_p: f.top_p as f32,
                top_k: 0,
                seed: f.seed,
                presence_penalty: f.presence_penalty as f32,
                stop: f.stop,
                schema: None,
                draft_policy: DraftPolicy::Auto,
            }
        }
        (TargetQwenPackage::Qwen4, "write") => {
            let parsed = qwen4::WriteInput::from_wire_value(payload.clone())?;
            let f = parsed.into_fields();
            let turn = build_prompt_input_turn(
                f.prompt,
                false,
                staged,
                &mut staged_images,
                &mut staged_videos,
            )?;
            LlmResolvedPlan {
                system: f.system,
                turns: vec![turn],
                batch_output: false,
                thinking: f.thinking,
                reasoning_effort: None,
                max_tokens: f.max_tokens.clamp(0, 32768) as u32,
                temperature: f.temperature as f32,
                top_p: f.top_p as f32,
                top_k: 0,
                seed: f.seed.unwrap_or(0),
                presence_penalty: f.presence_penalty as f32,
                stop: Vec::new(),
                schema: None,
                draft_policy: DraftPolicy::Auto,
            }
        }
        (TargetQwenPackage::Qwen3, "ask") => {
            let parsed = qwen3::AskInput::from_wire_value(payload.clone())?;
            let f = parsed.into_fields();
            let draft_policy = parse_draft_policy(f.draft_policy.as_deref())?;
            let vparams = VideoSamplingParams {
                fps: f.fps,
                min_frames: f.min_frames.map(|v| v as usize),
                max_frames: f.max_frames.map(|v| v as usize),
                max_edge: f.max_edge.map(|v| v as u32),
                video_end: f.video_end,
            };
            image_max_edge = vparams.max_edge;
            let turns = build_ask_turns(
                f.prompt,
                f.images,
                f.videos,
                f.prompts,
                msg_history,
                msg_user,
                false,
                staged,
                vparams,
                &mut staged_images,
                &mut staged_videos,
            )?;
            let system = if !f.system.trim().is_empty() {
                f.system
            } else {
                msg_sys.unwrap_or_default()
            };
            LlmResolvedPlan {
                system,
                turns,
                batch_output: true,
                thinking: f.thinking,
                reasoning_effort: f.reasoning_effort,
                max_tokens: f.max_tokens.clamp(0, 32768) as u32,
                temperature: f.temperature.unwrap_or(0.0) as f32,
                top_p: f.top_p.unwrap_or(1.0) as f32,
                top_k: f.top_k.max(0) as u32,
                seed: f.seed.unwrap_or(0),
                presence_penalty: f.presence_penalty as f32,
                stop: f.stop,
                schema: f.schema,
                draft_policy,
            }
        }
        (TargetQwenPackage::Qwen3, "caption") => {
            let parsed = qwen3::CaptionInput::from_wire_value(payload.clone())?;
            let f = parsed.into_fields();
            let draft_policy = parse_draft_policy(f.draft_policy.as_deref())?;
            let turn = build_prompt_input_turn(
                f.prompt,
                true,
                staged,
                &mut staged_images,
                &mut staged_videos,
            )?;
            LlmResolvedPlan {
                system: f.system,
                turns: vec![turn],
                batch_output: false,
                thinking: f.thinking,
                reasoning_effort: f.reasoning_effort,
                max_tokens: f.max_tokens.clamp(0, 32768) as u32,
                temperature: f.temperature.unwrap_or(0.0) as f32,
                top_p: f.top_p.unwrap_or(1.0) as f32,
                top_k: f.top_k.max(0) as u32,
                seed: f.seed.unwrap_or(0),
                presence_penalty: f.presence_penalty as f32,
                stop: Vec::new(),
                schema: None,
                draft_policy,
            }
        }
        (TargetQwenPackage::Qwen3, "write") => {
            let parsed = qwen3::WriteInput::from_wire_value(payload.clone())?;
            let f = parsed.into_fields();
            let draft_policy = parse_draft_policy(f.draft_policy.as_deref())?;
            let turn = build_prompt_input_turn(
                f.prompt,
                false,
                staged,
                &mut staged_images,
                &mut staged_videos,
            )?;
            LlmResolvedPlan {
                system: f.system,
                turns: vec![turn],
                batch_output: false,
                thinking: f.thinking,
                reasoning_effort: f.reasoning_effort,
                max_tokens: f.max_tokens.clamp(0, 32768) as u32,
                temperature: f.temperature.unwrap_or(0.0) as f32,
                top_p: f.top_p.unwrap_or(1.0) as f32,
                top_k: f.top_k.max(0) as u32,
                seed: f.seed.unwrap_or(0),
                presence_penalty: f.presence_penalty as f32,
                stop: Vec::new(),
                schema: None,
                draft_policy,
            }
        }
        _ => unreachable!(),
    };

    let mut hints = EntrypointPrepareHints::new(canonical_ep, payload);
    hints.target_package = Some(target_pkg);
    hints.steps_hint = plan.max_tokens.max(1) as usize;
    hints.staged_media = staged_images;
    hints.staged_image_max_edge = image_max_edge;
    hints.staged_videos = staged_videos;
    hints.output_meta.text_output_field = Some(if plan.batch_output {
        "texts".to_owned()
    } else {
        "text".to_owned()
    });
    hints.features.insert("max_tokens".into(), json!(plan.max_tokens));
    hints.features.insert("thinking".into(), json!(plan.thinking));
    hints.features.insert("turns".into(), json!(plan.turns.len()));
    hints.resolved_slot_configs.insert(
        LLM_PLAN_SLOT.to_owned(),
        serde_json::to_value(&plan)
            .map_err(|e| ModelError::Execution(format!("serialize llm plan: {e}")))?,
    );
    Ok(hints)
}

fn validate_llm_before_load(
    _hints: &EntrypointPrepareHints,
    weights: &WeightSlots,
) -> std::result::Result<(), ModelError> {
    let (ckpt, comp) = weights
        .checkpoint_and_component_by_leaf("model")
        .or_else(|| weights.checkpoint_and_component_by_leaf("primary"))
        .or_else(|| weights.checkpoint_and_component_by_leaf("transformer"))
        .ok_or_else(|| ModelError::Weights("missing required LLM model checkpoint".into()))?;
    check_generative_llm_checkpoint_header(ckpt, comp).map_err(|e| match e {
        strassen::Error::Unsupported(_) => ModelError::LlmUnavailable(cozy_plugin_spec::LlmUnavailable),
        other => ModelError::Strassen(other),
    })?;
    Ok(())
}

fn build_llm_mount_plan(
    _weights: &WeightSlots,
    _hints: &EntrypointPrepareHints,
) -> std::result::Result<EntrypointMountPlan, ModelError> {
    Ok(EntrypointMountPlan {
        default_slot: MODEL_SLOT.to_owned(),
        slots: vec![EntrypointSlotMount {
            slot_name: MODEL_SLOT.to_owned(),
            weight_slot: "model".to_owned(),
            fallback_weight_slots: vec!["primary".to_owned(), "transformer".to_owned()],
            required: true,
            kind: SlotMountKind::NativeLlm,
        }],
        extra_slot_configs: BTreeMap::new(),
        extra_resources: BTreeMap::new(),
        declared_roles: vec![MODEL_SLOT.to_owned(), LLM_META_SLOT.to_owned()],
        warm_key: None,
        primary_quant_slot: None,
        text_encode_template: None,
        concurrent_llm_worker: true,
    })
}

/// Declarative [`EntrypointPackage`] registering the native Strassen LLM operations (`_/qwen3.5`,
/// `_/qwen3`, and `_/qwen4`: `ask`, `caption`, `write`) with ZERO `ModelPlugin` and ZERO
/// `ModelSession`.
pub fn package() -> EntrypointPackage {
    EntrypointPackage {
        spec: &qwen3_5::SPEC,
        companion_specs: &[&qwen3::SPEC, &qwen4::SPEC],
        companion_slots: &[],
        entrypoints: &[
            &qwen3_5_ops::ASK_REGISTRATION,
            &qwen3_5_ops::CAPTION_REGISTRATION,
            &qwen3_5_ops::WRITE_REGISTRATION,
            &qwen3_ops::ASK_REGISTRATION,
            &qwen3_ops::CAPTION_REGISTRATION,
            &qwen3_ops::WRITE_REGISTRATION,
            &qwen4_ops::ASK_REGISTRATION,
            &qwen4_ops::CAPTION_REGISTRATION,
            &qwen4_ops::WRITE_REGISTRATION,
        ],
        workload: None,
        resolve_alias: None,
        wire_fields: None,
        prepare: prepare_llm_invocation,
        mount_plan: Some(build_llm_mount_plan),
        validate_before_load: Some(validate_llm_before_load),
        is_excluded_adapter_slot: None,
        resolve_request_adapters: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_lm_package_registers_nine_pure_entrypoint_ops_and_targets_all_packages() {
        let pkg = package();
        assert_eq!(pkg.spec.id, "_/qwen3.5");
        assert_eq!(pkg.companion_specs.len(), 2);
        assert_eq!(pkg.companion_specs[0].id, "_/qwen3");
        assert_eq!(pkg.companion_specs[1].id, "_/qwen4");
        assert_eq!(pkg.entrypoints.len(), 9);
        assert!(select_lm_model("qwen4").is_ok());

        let meta_4 = PrepareMeta {
            application: "qwen4:app".into(),
            ..Default::default()
        };
        let hints_q4 = pkg
            .prepare_invocation(
                "ask",
                json!({
                    "system": "Be concise.",
                    "prompt": "Summarize Qwen4 MoE.",
                    "max_tokens": 64,
                    "temperature": 0.0
                }),
                &meta_4,
                None,
            )
            .expect("qwen4 ask prepare succeeds");
        assert_eq!(hints_q4.target_package, Some("_/qwen4"));
        assert_eq!(hints_q4.output_meta.text_output_field.as_deref(), Some("texts"));
        let cap_q4 = pkg
            .prepare_invocation("caption", json!({ "prompt": "Describe." }), &meta_4, None)
            .expect("qwen4 caption prepares");
        assert_eq!(cap_q4.target_package, Some("_/qwen4"));
        assert_eq!(cap_q4.output_meta.text_output_field.as_deref(), Some("texts"));
        let write_q4 = pkg
            .prepare_invocation("write", json!({ "prompt": "Draft a tagline." }), &meta_4, None)
            .expect("qwen4 write prepares");
        assert_eq!(write_q4.target_package, Some("_/qwen4"));
        assert_eq!(write_q4.output_meta.text_output_field.as_deref(), Some("text"));

        let meta_35 = PrepareMeta {
            application: "qwen3_5:app".into(),
            ..Default::default()
        };
        let hints = pkg
            .prepare_invocation(
                "ask",
                json!({
                    "system": "Be brief.",
                    "messages": [
                        { "role": "user", "content": "Hello" },
                        { "role": "assistant", "content": "Hi there!" },
                        { "role": "user", "content": "Count to 3." }
                    ],
                    "max_tokens": 32,
                    "temperature": 0.0
                }),
                &meta_35,
                None,
            )
            .expect("multi-turn ask prepare succeeds");
        assert_eq!(hints.target_package, Some("_/qwen3.5"));
        assert_eq!(hints.output_meta.text_output_field.as_deref(), Some("texts"));
        let plan: LlmResolvedPlan =
            serde_json::from_value(hints.resolved_slot_configs[LLM_PLAN_SLOT].clone()).unwrap();
        // Owner decision (2026-12-22): Default `draft_policy` is `DraftPolicy::Auto`.
        assert_eq!(plan.draft_policy, DraftPolicy::Auto);
        assert_eq!(plan.turns.len(), 1);
        assert_eq!(plan.turns[0].text, "Count to 3.");
        assert_eq!(plan.turns[0].history.len(), 2);

        let meta_3 = PrepareMeta {
            application: "qwen3:app".into(),
            ..Default::default()
        };
        let hints_q3 = pkg
            .prepare_invocation(
                "ask",
                json!({
                    "prompt": "Explain Rust.",
                    "reasoning_effort": "low",
                    "draft_policy": "force:3"
                }),
                &meta_3,
                None,
            )
            .expect("qwen3 ask with reasoning_effort + explicit opt-in draft_policy succeeds");
        assert_eq!(hints_q3.target_package, Some("_/qwen3"));
        let plan_q3: LlmResolvedPlan =
            serde_json::from_value(hints_q3.resolved_slot_configs[LLM_PLAN_SLOT].clone())
                .unwrap();
        assert_eq!(plan_q3.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(plan_q3.draft_policy, DraftPolicy::Force(3));

        // Caption & write target single-text output for qwen3 and batch/single for qwen3.5.
        let cap_35 = pkg
            .prepare_invocation("caption", json!({ "prompt": "Describe this." }), &meta_35, None)
            .expect("qwen3.5 caption prepares");
        assert_eq!(cap_35.output_meta.text_output_field.as_deref(), Some("texts"));
        let write_35 = pkg
            .prepare_invocation("write", json!({ "prompt": "Draft a haiku." }), &meta_35, None)
            .expect("qwen3.5 write prepares");
        assert_eq!(write_35.output_meta.text_output_field.as_deref(), Some("text"));

        // Retired `instructions` field is refused loudly.
        let retired_err = pkg
            .prepare_invocation(
                "ask",
                json!({ "prompt": "Hi", "instructions": "old knob" }),
                &meta_35,
                None,
            )
            .unwrap_err();
        assert!(
            retired_err.to_string().contains("instructions"),
            "expected retired field refusal, got: {retired_err}"
        );
    }

    #[test]
    fn mixed_batch_completion_preserves_per_item_finish_usage_and_json_alignment() {
        // Case 1: item 0 completes cleanly (`stop`), item 1 truncates (`length`) — both
        // individual finish reasons & usages are preserved and top-level summarizes `length`.
        let s1 = summarize_batch_completion(
            true,
            false,
            vec!["stop", "length"],
            vec![(24, 0, 2, 0, 0), (25, 10, 24, 0, 0)],
            vec![None, None],
        );
        assert_eq!(s1.finish_reason, "length");
        assert_eq!(s1.finish_reasons, vec!["stop", "length"]);
        assert_eq!(s1.items.len(), 2);
        assert_eq!(s1.items[0]["finish_reason"], json!("stop"));
        assert_eq!(s1.items[0]["usage"]["completion_tokens"], json!(2));
        assert_eq!(s1.items[1]["finish_reason"], json!("length"));
        assert_eq!(s1.items[1]["usage"]["completion_tokens"], json!(24));
        assert_eq!(s1.items[1]["usage"]["cached_tokens"], json!(10));
        assert_eq!(s1.usage["prompt_tokens"], json!(49));
        assert_eq!(s1.usage["completion_tokens"], json!(26));
        assert_eq!(s1.usage["total_tokens"], json!(75));

        // Case 2: reversed order (`[length, stop]`) must NEVER hide truncation behind later `stop`!
        // Also verifies schema JSON alignment when item 0 is truncated/invalid JSON and item 1 is valid.
        let s2 = summarize_batch_completion(
            true,
            true,
            vec!["length", "stop"],
            vec![(30, 0, 24, 0, 0), (20, 0, 5, 0, 0)],
            vec![None, Some(json!({"city": "Tokyo"}))],
        );
        assert_eq!(s2.finish_reason, "length");
        assert_eq!(s2.finish_reasons, vec!["length", "stop"]);
        assert_eq!(s2.single_json, None);
        assert_eq!(
            s2.aligned_jsons,
            Some(vec![Value::Null, json!({"city": "Tokyo"})]),
            "valid item 1 JSON must remain at index 1 instead of shifting into index 0"
        );
        assert_eq!(s2.items[0]["json"], Value::Null);
        assert_eq!(s2.items[1]["json"], json!({"city": "Tokyo"}));

        // Case 3: cancellation outranks length/capacity/stop.
        let s3 = summarize_batch_completion(
            true,
            false,
            vec!["stop", "cancelled"],
            vec![(20, 0, 3, 0, 0), (20, 0, 1, 0, 0)],
            vec![None, None],
        );
        assert_eq!(s3.finish_reason, "cancelled");
        assert_eq!(s3.finish_reasons, vec!["stop", "cancelled"]);
        assert_eq!(s3.items[1]["finish_reason"], json!("cancelled"));
    }

    #[derive(Debug, PartialEq, Eq)]
    enum TestPart<'a> {
        Text(&'a str),
        Media(&'a str),
    }

    fn resolved_parts<'a>(
        hints: &'a EntrypointPrepareHints,
        plan: &'a LlmResolvedPlan,
    ) -> Vec<TestPart<'a>> {
        let turn = &plan.turns[0];
        let paths: BTreeMap<&'a str, &'a str> = hints
            .staged_media
            .iter()
            .map(|m| (m.artifact_id.as_str(), m.path.to_str().unwrap()))
            .chain(
                hints
                    .staged_videos
                    .iter()
                    .map(|v| (v.artifact_id.as_str(), v.path.to_str().unwrap())),
            )
            .collect();
        interleave_media_parts(
            turn.text.as_str(),
            turn.media.as_slice(),
            TestPart::Text,
            |item| {
                let id = match item {
                    ResolvedMediaItem::Image { artifact_id }
                    | ResolvedMediaItem::Video { artifact_id, .. } => artifact_id.as_str(),
                };
                TestPart::Media(paths.get(id).copied().unwrap_or(id))
            },
        )
    }

    fn test_staged_images() -> StagedInputs {
        use std::path::PathBuf;
        use cozy_plugin_spec::ResolvedStagedMedia;

        StagedInputs::new()
            .with(ResolvedStagedMedia::from_path(
                "img_a",
                MediaKind::Image,
                PathBuf::from("a.png"),
            ))
            .with(ResolvedStagedMedia::from_path(
                "img_b",
                MediaKind::Image,
                PathBuf::from("b.png"),
            ))
            .with(ResolvedStagedMedia::from_path(
                "img_c",
                MediaKind::Image,
                PathBuf::from("c.png"),
            ))
    }

    #[test]
    fn write_aligns_reversed_and_forward_image_mentions_one_to_one() {
        let pkg = package();
        let staged = test_staged_images();
        let refs = json!([
            { "name": "a", "file": "img_a" },
            { "name": "b", "file": "img_b" },
        ]);

        // Reversed mention order: "Compare <b> with <a>" with [a, b] must attach [b, a].
        for app in ["qwen3_5:app", "qwen3:app"] {
            let meta = PrepareMeta {
                application: app.into(),
                ..Default::default()
            };
            let hints = pkg
                .prepare_invocation(
                    "write",
                    json!({ "prompt": { "text": "Compare <b> with <a>", "references": refs } }),
                    &meta,
                    Some(&staged),
                )
                .expect("reversed write prepare succeeds");
            assert_eq!(hints.staged_media.len(), 2);
            let plan: LlmResolvedPlan =
                serde_json::from_value(hints.resolved_slot_configs[LLM_PLAN_SLOT].clone()).unwrap();
            assert_eq!(plan.turns[0].text, "Compare <__media__> with <__media__>");
            assert_eq!(
                resolved_parts(&hints, &plan),
                vec![
                    TestPart::Text("Compare "),
                    TestPart::Media("b.png"),
                    TestPart::Text(" with "),
                    TestPart::Media("a.png"),
                ],
                "app={app}: reversed mentions must attach [b, a] matching marker order 1:1"
            );
        }

        // Forward mention order: "Compare <a> with <b>" with [a, b] attaches [a, b].
        let meta_35 = PrepareMeta {
            application: "qwen3_5:app".into(),
            ..Default::default()
        };
        let fwd_hints = pkg
            .prepare_invocation(
                "write",
                json!({ "prompt": { "text": "Compare <a> with <b>", "references": refs } }),
                &meta_35,
                Some(&staged),
            )
            .expect("forward write prepare succeeds");
        let fwd_plan: LlmResolvedPlan =
            serde_json::from_value(fwd_hints.resolved_slot_configs[LLM_PLAN_SLOT].clone()).unwrap();
        assert_eq!(fwd_plan.turns[0].text, "Compare <__media__> with <__media__>");
        assert_eq!(
            resolved_parts(&fwd_hints, &fwd_plan),
            vec![
                TestPart::Text("Compare "),
                TestPart::Media("a.png"),
                TestPart::Text(" with "),
                TestPart::Media("b.png"),
            ]
        );
    }

    #[test]
    fn write_handles_repeated_and_unmentioned_references_without_duplicating_or_dropping() {
        let pkg = package();
        let staged = test_staged_images();
        let meta_35 = PrepareMeta {
            application: "qwen3_5:app".into(),
            ..Default::default()
        };

        // Repeated mention attaches <b> once at its first appearance and keeps the later mention
        // literal so no image is duplicated or dropped.
        let rep_hints = pkg
            .prepare_invocation(
                "write",
                json!({
                    "prompt": {
                        "text": "Compare <b> with <a> and <b> again",
                        "references": [
                            { "name": "a", "file": "img_a" },
                            { "name": "b", "file": "img_b" },
                        ]
                    }
                }),
                &meta_35,
                Some(&staged),
            )
            .expect("repeated mention prepare succeeds");
        assert_eq!(rep_hints.staged_media.len(), 2);
        let rep_plan: LlmResolvedPlan =
            serde_json::from_value(rep_hints.resolved_slot_configs[LLM_PLAN_SLOT].clone()).unwrap();
        assert_eq!(
            rep_plan.turns[0].text,
            "Compare <__media__> with <__media__> and <b> again"
        );
        assert_eq!(rep_plan.turns[0].media.len(), 2);
        assert_eq!(
            resolved_parts(&rep_hints, &rep_plan),
            vec![
                TestPart::Text("Compare "),
                TestPart::Media("b.png"),
                TestPart::Text(" with "),
                TestPart::Media("a.png"),
                TestPart::Text(" and <b> again"),
            ]
        );

        // Trailing unmentioned reference `c` is prepended with its own marker in reference order,
        // keeping 1:1 alignment with reversed inline mentions `[b, a]`.
        let mix_hints = pkg
            .prepare_invocation(
                "write",
                json!({
                    "prompt": {
                        "text": "Compare <b> with <a>",
                        "references": [
                            { "name": "a", "file": "img_a" },
                            { "name": "b", "file": "img_b" },
                            { "name": "c", "file": "img_c" },
                        ]
                    }
                }),
                &meta_35,
                Some(&staged),
            )
            .expect("mixed unmentioned + reversed mentions prepare succeeds");
        assert_eq!(mix_hints.staged_media.len(), 3);
        let mix_plan: LlmResolvedPlan =
            serde_json::from_value(mix_hints.resolved_slot_configs[LLM_PLAN_SLOT].clone()).unwrap();
        assert_eq!(
            mix_plan.turns[0].text,
            "<__media__>\nCompare <__media__> with <__media__>"
        );
        assert_eq!(
            resolved_parts(&mix_hints, &mix_plan),
            vec![
                TestPart::Media("c.png"),
                TestPart::Text("\nCompare "),
                TestPart::Media("b.png"),
                TestPart::Text(" with "),
                TestPart::Media("a.png"),
            ]
        );

        // All unmentioned references keep reference order and fall back to DEFAULT_CAPTION_PROMPT
        // when prompt text is empty (e.g. `qwen3/caption`).
        let meta_3 = PrepareMeta {
            application: "qwen3:app".into(),
            ..Default::default()
        };
        let cap_hints = pkg
            .prepare_invocation(
                "caption",
                json!({
                    "prompt": {
                        "text": "",
                        "references": [
                            { "name": "a", "file": "img_a" },
                            { "name": "b", "file": "img_b" },
                        ]
                    }
                }),
                &meta_3,
                Some(&staged),
            )
            .expect("empty-text qwen3/caption prepare succeeds");
        let cap_plan: LlmResolvedPlan =
            serde_json::from_value(cap_hints.resolved_slot_configs[LLM_PLAN_SLOT].clone()).unwrap();
        let expected_tail = format!("\n{DEFAULT_CAPTION_PROMPT}");
        assert_eq!(
            resolved_parts(&cap_hints, &cap_plan),
            vec![
                TestPart::Media("a.png"),
                TestPart::Text("\n"),
                TestPart::Media("b.png"),
                TestPart::Text(expected_tail.as_str()),
            ]
        );
    }

    #[test]
    fn media_marker_interleaving_and_literal_marker_guard() {
        let pkg = package();
        let meta_35 = PrepareMeta {
            application: "qwen3_5:app".into(),
            ..Default::default()
        };
        let err = pkg
            .prepare_invocation(
                "write",
                json!({
                    "prompt": {
                        "text": "What is <__media__> in <a>?",
                        "references": [{ "name": "a", "file": "img_a" }]
                    }
                }),
                &meta_35,
                None,
            )
            .unwrap_err();
        assert!(
            err.to_string().contains(MEDIA_MARKER),
            "expected literal marker refusal with named refs, got: {err}"
        );

        // Direct `ask`/`caption` interleaving never drops trailing media or trailing text on count
        // mismatch.
        let two = ["a", "b"];
        assert_eq!(
            interleave_media_parts(
                "Look at <__media__> now",
                two.as_slice(),
                TestPart::Text,
                |m| TestPart::Media(*m),
            ),
            vec![
                TestPart::Text("Look at "),
                TestPart::Media("a"),
                TestPart::Text(" now"),
                TestPart::Media("b"),
            ]
        );
        let one = ["a"];
        assert_eq!(
            interleave_media_parts(
                "Compare <__media__> and <__media__> tail",
                one.as_slice(),
                TestPart::Text,
                |m| TestPart::Media(*m),
            ),
            vec![
                TestPart::Text("Compare "),
                TestPart::Media("a"),
                TestPart::Text(" and "),
                TestPart::Text(MEDIA_MARKER),
                TestPart::Text(" tail"),
            ]
        );
    }

    #[test]
    fn draft_policy_defaults_to_auto_and_passes_strict_wire_schema_across_entrypoints() {
        let pkg = package();
        let meta_35 = PrepareMeta {
            application: "qwen3_5:app".into(),
            ..Default::default()
        };
        let meta_3 = PrepareMeta {
            application: "qwen3:app".into(),
            ..Default::default()
        };
        let meta_4 = PrepareMeta {
            application: "qwen4:app".into(),
            ..Default::default()
        };

        // Omitted `draft_policy` defaults to `DraftPolicy::Auto` across all 9 entrypoints.
        for (meta, ep) in [
            (&meta_35, "ask"),
            (&meta_35, "caption"),
            (&meta_35, "write"),
            (&meta_3, "ask"),
            (&meta_3, "caption"),
            (&meta_3, "write"),
            (&meta_4, "ask"),
            (&meta_4, "caption"),
            (&meta_4, "write"),
        ] {
            let hints = pkg
                .prepare_invocation(ep, json!({ "prompt": "Hello" }), meta, None)
                .unwrap_or_else(|e| panic!("default prepare failed for {}/{ep}: {e}", meta.application));
            let plan: LlmResolvedPlan =
                serde_json::from_value(hints.resolved_slot_configs[LLM_PLAN_SLOT].clone()).unwrap();
            assert_eq!(
                plan.draft_policy,
                DraftPolicy::Auto,
                "{}/{ep} default draft_policy must be Auto",
                meta.application
            );
        }

        // Explicit `"off"`, `"auto"`, and `"force:1..16"` pass strict `ModelInputs::from_wire_value`
        // schema validation AND resolve to exact `DraftPolicy` variants.
        for (raw, expected) in [
            ("off", DraftPolicy::Off),
            ("auto", DraftPolicy::Auto),
            ("force:1", DraftPolicy::Force(1)),
            ("force:3", DraftPolicy::Force(3)),
            ("force:16", DraftPolicy::Force(16)),
        ] {
            let parsed = qwen3_5::AskInput::from_wire_value(json!({
                "prompt": "Hi",
                "draft_policy": raw,
            }))
            .expect("strict catalog schema must accept declared `draft_policy`");
            assert_eq!(parsed.draft_policy.as_deref(), Some(raw));

            let hints = pkg
                .prepare_invocation(
                    "ask",
                    json!({ "prompt": "Hi", "draft_policy": raw }),
                    &meta_35,
                    None,
                )
                .expect("prepare with explicit draft_policy succeeds");
            let plan: LlmResolvedPlan =
                serde_json::from_value(hints.resolved_slot_configs[LLM_PLAN_SLOT].clone()).unwrap();
            assert_eq!(plan.draft_policy, expected);
        }

        // Invalid values are refused loudly with `InvalidInput`.
        for bad in ["force:0", "force:17", "bogus"] {
            let err = pkg
                .prepare_invocation(
                    "ask",
                    json!({ "prompt": "Hi", "draft_policy": bad }),
                    &meta_35,
                    None,
                )
                .unwrap_err();
            assert!(
                err.to_string().contains("invalid `draft_policy`"),
                "expected invalid draft_policy refusal for {bad:?}, got: {err}"
            );
        }
    }

    #[test]
    fn official_upsamplers_format_system_task_prompts_and_interleave_media_cleanly() {
        use strassen_model::native_llm::H3_IMAGE_PE_XHIGH_PREAMBLE;

        let pkg = package();
        let meta_35 = PrepareMeta {
            application: "qwen3_5:app".into(),
            ..Default::default()
        };
        let staged = test_staged_images();

        // 1. MiniMax-H3-Image PE: T2I & Edit format verbatim checkpoint assets when system is empty.
        let h3_pe = H3ImagePeAssets {
            t2i_system: "MiniMax T2I system.".into(),
            t2i_task: "Schema {{\"expanded_caption\": \"...\"}}\nDraft: {}".into(),
            edit_task: "MiniMax Edit task.\n".into(),
        };
        let h3_t2i_hints = pkg
            .prepare_invocation(
                "ask",
                json!({
                    "prompt": "a red barn in winter",
                    "thinking": true,
                    "max_tokens": 4096,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 20,
                    "presence_penalty": 0.0,
                    "stop": ["<|im_end|>", "<|endoftext|>"]
                }),
                &meta_35,
                None,
            )
            .expect("MiniMax-H3-Image PE T2I payload must pass strict AskInput validation");
        let h3_t2i_plan: LlmResolvedPlan =
            serde_json::from_value(h3_t2i_hints.resolved_slot_configs[LLM_PLAN_SLOT].clone())
                .unwrap();
        let (t2i_sys, t2i_usr) = resolve_turn_system_and_text(
            &h3_t2i_plan.system,
            None,
            Some(&h3_pe),
            &h3_t2i_plan.turns[0],
            &[],
        );
        assert!(t2i_sys.contains(H3_IMAGE_PE_XHIGH_PREAMBLE));
        assert!(t2i_sys.contains("MiniMax T2I system."));
        assert_eq!(
            t2i_usr,
            "Schema {\"expanded_caption\": \"...\"}\nDraft: a red barn in winter"
        );

        let h3_edit_hints = pkg
            .prepare_invocation(
                "ask",
                json!({
                    "prompt": "User Aspect Ratio Selection: 16:9\n\nchange sky to sunset",
                    "images": ["img_a", "img_b"],
                    "thinking": true,
                    "max_tokens": 4096,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 20,
                    "presence_penalty": 0.0,
                    "stop": ["<|im_end|>", "<|endoftext|>"]
                }),
                &meta_35,
                Some(&staged),
            )
            .expect("MiniMax-H3-Image PE Edit payload must pass strict AskInput validation");
        let h3_edit_plan: LlmResolvedPlan =
            serde_json::from_value(h3_edit_hints.resolved_slot_configs[LLM_PLAN_SLOT].clone())
                .unwrap();
        let (edit_sys, edit_usr) = resolve_turn_system_and_text(
            &h3_edit_plan.system,
            None,
            Some(&h3_pe),
            &h3_edit_plan.turns[0],
            &[(1024, 576), (800, 800)],
        );
        assert!(edit_sys.contains(H3_IMAGE_PE_XHIGH_PREAMBLE));
        assert!(edit_usr.contains("- <Picture 1> [aspect_ratio 16:9]<__media__>"));
        assert!(edit_usr.contains("- <Picture 2> [aspect_ratio 1:1]<__media__>"));
        let media_pair = ["a.png", "b.png"];
        let edit_parts = interleave_media_parts(
            &edit_usr,
            media_pair.as_slice(),
            TestPart::Text,
            |m| TestPart::Media(*m),
        );
        assert_eq!(
            edit_parts.iter().filter(|p| matches!(p, TestPart::Media(_))).count(),
            2
        );

        // Explicit system prompt overrides H3ImagePeAssets cleanly.
        let (override_sys, override_usr) = resolve_turn_system_and_text(
            "Explicit system override.",
            Some("Default sys"),
            Some(&h3_pe),
            &h3_t2i_plan.turns[0],
            &[],
        );
        assert_eq!(override_sys, "Explicit system override.");
        assert_eq!(override_usr, "a red barn in winter");

        // 2. Qwen-Image 2.1 enhancer: empty caller system falls back to checkpoint `system_prompt.txt`.
        let qwen21_hints = pkg
            .prepare_invocation(
                "ask",
                json!({
                    "prompt": "a red barn in winter",
                    "thinking": true,
                    "max_tokens": 16256,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 20,
                    "presence_penalty": 1.5
                }),
                &meta_35,
                None,
            )
            .expect("Qwen-Image 2.1 enhancer payload passes strict AskInput validation");
        let qwen21_plan: LlmResolvedPlan =
            serde_json::from_value(qwen21_hints.resolved_slot_configs[LLM_PLAN_SLOT].clone())
                .unwrap();
        let (q21_sys, q21_usr) = resolve_turn_system_and_text(
            &qwen21_plan.system,
            Some("Verbatim Qwen-Image 2.1 system_prompt.txt"),
            None,
            &qwen21_plan.turns[0],
            &[],
        );
        assert_eq!(q21_sys, "Verbatim Qwen-Image 2.1 system_prompt.txt");
        assert_eq!(q21_usr, "a red barn in winter");

        // 3. P-H3-Image upsampler: empty system with inline `<Picture N>: <__media__>` markers.
        let ph3_hints = pkg
            .prepare_invocation(
                "ask",
                json!({
                    "prompt": "<Picture 1>: <__media__><Picture 2>: <__media__>Edit Image 1: swap mug",
                    "images": ["img_a", "img_b"],
                    "thinking": true,
                    "max_tokens": 1536,
                    "temperature": 0.0,
                    "top_p": 1.0
                }),
                &meta_35,
                Some(&staged),
            )
            .expect("P-H3-Image upsampler payload passes strict AskInput validation");
        let ph3_plan: LlmResolvedPlan =
            serde_json::from_value(ph3_hints.resolved_slot_configs[LLM_PLAN_SLOT].clone()).unwrap();
        let (ph3_sys, ph3_usr) =
            resolve_turn_system_and_text(&ph3_plan.system, None, None, &ph3_plan.turns[0], &[(512, 512), (512, 512)]);
        assert!(ph3_sys.is_empty());
        assert_eq!(
            interleave_media_parts(&ph3_usr, media_pair.as_slice(), TestPart::Text, |m| TestPart::Media(*m)),
            vec![
                TestPart::Text("<Picture 1>: "),
                TestPart::Media("a.png"),
                TestPart::Text("<Picture 2>: "),
                TestPart::Media("b.png"),
                TestPart::Text("Edit Image 1: swap mug"),
            ]
        );

        // 4. FLUX.3 Klein upsampler: explicit static system prompt + thinking=false.
        let flux3_hints = pkg
            .prepare_invocation(
                "ask",
                json!({
                    "system": "You are the prompt upsampler of a text-to-image model.",
                    "prompt": "TARGET CANVAS: 16:9\na sunlit conservatory",
                    "thinking": false,
                    "max_tokens": 3584,
                    "temperature": 0.0,
                    "top_p": 0.95,
                    "presence_penalty": 1.5
                }),
                &meta_35,
                None,
            )
            .expect("FLUX.3 Klein upsampler payload passes strict AskInput validation");
        let flux3_plan: LlmResolvedPlan =
            serde_json::from_value(flux3_hints.resolved_slot_configs[LLM_PLAN_SLOT].clone())
                .unwrap();
        let (f3_sys, f3_usr) = resolve_turn_system_and_text(
            &flux3_plan.system,
            Some("Ignored default"),
            None,
            &flux3_plan.turns[0],
            &[],
        );
        assert_eq!(f3_sys, "You are the prompt upsampler of a text-to-image model.");
        assert_eq!(f3_usr, "TARGET CANVAS: 16:9\na sunlit conservatory");
        assert!(!flux3_plan.thinking);
    }
}
