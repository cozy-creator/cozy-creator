//! Pure `#[entrypoint]` native LLM/VLM operations for `_/qwen3.5`, `_/qwen3`, and `_/qwen4`.
//!
//! Zero `ModelPlugin`, zero `ModelSession`, zero `unsafe`, zero direct hardware or scheduler
//! access: every operation executes through `strassen::prelude::*` (`Request::{template, session,
//! generate, staged_image, staged_video}`) and `strassen_llm::{qwen3, qwen3_vl, qwen3_5, qwen4}`.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::collections::BTreeMap;

use cozy_model_catalog::models::{qwen3, qwen3_5, qwen4};
use cozy_plugin_spec::{MediaKind, ModelInputs, PromptInput, StagedInputs, StagedMedia};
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
/// What Qwen recommends leaving room for ("Adequate Output Length", each model card).
const DEFAULT_MAX_TOKENS: u32 = 32_768;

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
enum PlanRole {
    User,
    Assistant,
}

/// One piece of a message, in the order the model reads it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum PlanPart {
    Text {
        text: String,
    },
    Image {
        artifact_id: String,
    },
    Video {
        artifact_id: String,
        fps: Option<f64>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct PlanMessage {
    role: PlanRole,
    #[serde(default)]
    thinking: String,
    parts: Vec<PlanPart>,
}

/// What a request asks for. Sampling it leaves unset is the loaded model's own ([`Published`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct LlmResolvedPlan {
    system: String,
    /// One per answer, each ending with the user's turn.
    conversations: Vec<Vec<PlanMessage>>,
    batch_output: bool,
    thinking: bool,
    reasoning_effort: Option<String>,
    max_tokens: u32,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    presence_penalty: Option<f32>,
    seed: u64,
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
        let plan = resolved_plan(req, input, plan_qwen35_ask)?;
        let texts = run_llm_plan(req, &plan).await?;
        Ok(TextBatchOutput { texts })
    }

    #[entrypoint(package = "_/qwen3.5")]
    async fn caption(
        req: &mut Request<'_>,
        input: qwen3_5::CaptionInput,
    ) -> Result<TextBatchOutput> {
        let plan = resolved_plan(req, input, plan_qwen35_caption)?;
        let texts = run_llm_plan(req, &plan).await?;
        Ok(TextBatchOutput { texts })
    }

    #[entrypoint(package = "_/qwen3.5")]
    async fn write(req: &mut Request<'_>, input: qwen3_5::WriteInput) -> Result<TextOutput> {
        let plan = resolved_plan(req, input, plan_qwen35_write)?;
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
        let plan = resolved_plan(req, input, plan_qwen3_ask)?;
        let texts = run_llm_plan(req, &plan).await?;
        Ok(TextBatchOutput { texts })
    }

    #[entrypoint(package = "_/qwen3")]
    async fn caption(req: &mut Request<'_>, input: qwen3::CaptionInput) -> Result<TextOutput> {
        let plan = resolved_plan(req, input, plan_qwen3_caption)?;
        let mut texts = run_llm_plan(req, &plan).await?;
        Ok(TextOutput {
            text: texts.pop().unwrap_or_default(),
        })
    }

    #[entrypoint(package = "_/qwen3")]
    async fn write(req: &mut Request<'_>, input: qwen3::WriteInput) -> Result<TextOutput> {
        let plan = resolved_plan(req, input, plan_qwen3_write)?;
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
        let plan = resolved_plan(req, input, plan_qwen4_ask)?;
        let texts = run_llm_plan(req, &plan).await?;
        Ok(TextBatchOutput { texts })
    }

    #[entrypoint(package = "_/qwen4")]
    async fn caption(req: &mut Request<'_>, input: qwen4::CaptionInput) -> Result<TextBatchOutput> {
        let plan = resolved_plan(req, input, plan_qwen4_caption)?;
        let texts = run_llm_plan(req, &plan).await?;
        Ok(TextBatchOutput { texts })
    }

    #[entrypoint(package = "_/qwen4")]
    async fn write(req: &mut Request<'_>, input: qwen4::WriteInput) -> Result<TextOutput> {
        let plan = resolved_plan(req, input, plan_qwen4_write)?;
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

fn resolve_reasoning(thinking: bool, effort: Option<&str>) -> Reasoning {
    match effort.map(|e| e.trim().to_ascii_lowercase()).as_deref() {
        Some("minimal") => Reasoning::Minimal,
        Some("low") => Reasoning::Low,
        Some("medium") => Reasoning::Medium,
        Some("high") => Reasoning::High,
        Some("xhigh") => Reasoning::XHigh,
        _ if thinking => Reasoning::On,
        _ => Reasoning::Off,
    }
}

/// The sampling Qwen publishes for a model in a mode: the settings its answers are best with.
struct Published {
    temperature: f32,
    top_p: f32,
    top_k: u32,
    presence: f32,
}

impl Published {
    /// From the "Best Practices" of the Qwen3, Qwen3-VL, Qwen3.5, Qwen3.6, Qwen3.8 and Qwen4 model cards.
    fn of(arch: &str, thinking: bool, chat_template: Option<&str>) -> Self {
        let qwen35_up = matches!(arch, "qwen3_5" | "qwen4");
        // Qwen3.6 was the first that could keep earlier thinking, and the first to drop the
        // presence penalty while it thinks.
        let qwen36_up =
            arch == "qwen4" || chat_template.is_some_and(|t| t.contains("preserve_thinking"));
        if !thinking {
            let presence = if qwen35_up { 1.5 } else { 0.0 };
            return Self {
                temperature: 0.7,
                top_p: 0.8,
                top_k: 20,
                presence,
            };
        }
        Self {
            temperature: if qwen35_up { 1.0 } else { 0.6 },
            top_p: 0.95,
            top_k: 20,
            presence: if qwen35_up && !qwen36_up { 1.5 } else { 0.0 },
        }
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

fn usage_wire_json(prompt: u32, cached: u32, generated: u32, drafted: u32, accepted: u32) -> Value {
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

/// A message as the template reads it.
enum Said<'a> {
    User(Vec<UserPart<'a>>),
    Assistant(Vec<Part>),
}

impl<'a> Said<'a> {
    fn of(message: &'a PlanMessage, files: &'a [Option<Media>]) -> Self {
        if message.role == PlanRole::Assistant {
            let mut parts = Vec::with_capacity(2);
            if !message.thinking.is_empty() {
                parts.push(Part::Thinking(message.thinking.clone()));
            }
            parts.extend(message.parts.iter().filter_map(|part| match part {
                PlanPart::Text { text } => Some(Part::Text(text.clone())),
                _ => None,
            }));
            return Self::Assistant(parts);
        }
        Self::User(
            message
                .parts
                .iter()
                .zip(files)
                .filter_map(|(part, file)| match (part, file) {
                    (_, Some(file)) => Some(UserPart::Media(file)),
                    (PlanPart::Text { text }, None) => Some(UserPart::Text(text)),
                    _ => None,
                })
                .collect(),
        )
    }
}

fn load_media(req: &Request<'_>, meta: &LlmSlotMeta, part: &PlanPart) -> Result<Option<Media>> {
    if !matches!(part, PlanPart::Text { .. }) && !meta.has_vision {
        return Err(AuthorError::Unsupported {
            op: "qwen_lm::media".into(),
            detail: format!(
                "this `{}` checkpoint reads words only, not pictures or videos",
                meta.arch
            ),
        });
    }
    Ok(match part {
        PlanPart::Text { .. } => None,
        PlanPart::Image { artifact_id } => Some(Media::Image(req.staged_image(artifact_id)?)),
        PlanPart::Video { artifact_id, fps } => {
            let video = req.staged_video(artifact_id)?;
            let frame_times = video.frame_times_secs();
            let fps = fps.unwrap_or(meta.vision_sample_fps) as f32;
            Some(Media::Video {
                video,
                fps,
                frame_times,
            })
        }
    })
}

/// The system turn and the messages the model reads. With no `system` they are the checkpoint's own:
/// a prompt writer's published wording around its one question, else its default system prompt.
fn opened<'a>(
    system: &'a str,
    default_system: Option<&'a str>,
    h3_pe: Option<&H3ImagePeAssets>,
    conversation: &'a [PlanMessage],
    size: impl Fn(&PlanPart) -> Result<(u32, u32)>,
) -> Result<(Cow<'a, str>, Cow<'a, [PlanMessage]>)> {
    if !system.trim().is_empty() {
        return Ok((system.into(), conversation.into()));
    }
    if let Some(h3_pe) = h3_pe
        && let [PlanMessage { parts, .. }] = conversation
        && let Some((PlanPart::Text { text }, files)) = parts.split_last()
        && !files.iter().any(|p| matches!(p, PlanPart::Text { .. }))
    {
        let sizes = files.iter().map(size).collect::<Result<Vec<_>>>()?;
        let (system, user) = h3_pe.format_turn(text, &sizes);
        let asked = user_message(placed(files.to_vec(), &user));
        return Ok((system.into(), asked.into()));
    }
    Ok((default_system.unwrap_or("").into(), conversation.into()))
}

async fn run_llm_plan(req: &mut Request<'_>, plan: &LlmResolvedPlan) -> Result<Vec<String>> {
    let meta: LlmSlotMeta = req.config(LLM_META_SLOT)?;
    let model = select_lm_model(&meta.arch)?;
    let slot = meta.slot.as_str();
    let reasoning = resolve_reasoning(plan.thinking, plan.reasoning_effort.as_deref());
    let published = Published::of(
        &meta.arch,
        !matches!(reasoning, Reasoning::Off),
        req.tokenizer(slot)?.chat_template(),
    );
    let temperature = plan.temperature.unwrap_or(published.temperature);
    let greedy = temperature <= 0.0;
    let sampling = if greedy {
        Sampling::Greedy
    } else {
        Sampling::Sample {
            temperature,
            top_k: plan.top_k.unwrap_or(published.top_k),
            top_p: plan.top_p.unwrap_or(published.top_p),
            min_p: 0.0,
            seed: plan.seed,
        }
    };
    // The published penalty is for sampled prose: it would bend a greedy answer, and a schema has
    // to repeat its own punctuation.
    let presence = if greedy || plan.schema.is_some() {
        0.0
    } else {
        published.presence
    };
    let penalties = Penalties {
        presence: plan.presence_penalty.unwrap_or(presence),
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

    let mut texts = Vec::with_capacity(plan.conversations.len());
    let mut item_finishes: Vec<&'static str> = Vec::with_capacity(plan.conversations.len());
    let mut item_usages: Vec<(u32, u32, u32, u32, u32)> =
        Vec::with_capacity(plan.conversations.len());
    let mut item_jsons: Vec<Option<Value>> = Vec::with_capacity(plan.conversations.len());

    req.stage("answering");
    for (idx, conversation) in plan.conversations.iter().enumerate() {
        req.set_stream_item(idx);

        let (system, conversation) = opened(
            &plan.system,
            meta.default_system_prompt.as_deref(),
            meta.h3_pe_assets.as_ref(),
            conversation,
            |file| {
                Ok(match load_media(req, &meta, file)? {
                    Some(Media::Image(image)) => (image.width(), image.height()),
                    Some(Media::Video { video, .. }) => (video.width(), video.height()),
                    _ => (0, 0),
                })
            },
        )?;
        let mut files: Vec<Vec<Option<Media>>> = Vec::with_capacity(conversation.len());
        for message in conversation.iter() {
            let loaded = message
                .parts
                .iter()
                .map(|part| load_media(req, &meta, part));
            files.push(loaded.collect::<Result<_>>()?);
        }
        let said: Vec<Said<'_>> = conversation
            .iter()
            .zip(&files)
            .map(|(m, files)| Said::of(m, files))
            .collect();
        let mut turns: Vec<Turn<'_>> = Vec::with_capacity(said.len() + 1);
        if !system.is_empty() {
            turns.push(Turn::System(&system));
        }
        turns.extend(said.iter().map(|said| match said {
            Said::User(parts) => Turn::User(parts),
            Said::Assistant(parts) => Turn::Assistant(parts),
        }));

        let chat = Chat {
            turns: &turns,
            generation_prompt: true,
            reasoning,
            tools: None,
        };
        let prompt_tokens = req.template(slot, model, &chat)?;
        let mut sess = req.session(slot).reusable();
        let generated = req
            .generate(&mut sess, &prompt_tokens, model, &opts)
            .await?;

        let final_text = generated.text.clone();
        let parsed_json =
            if plan.schema.is_some() && !matches!(generated.stop, StopReason::Cancelled) {
                serde_json::from_str::<Value>(final_text.trim()).ok()
            } else {
                None
            };
        let finish = stop_reason_wire(&generated.stop);
        if plan.conversations.len() == 1 && let StopReason::Capacity { resource, retryable } = &generated.stop {
            req.set_output_meta("capacity_resource", json!(resource));
            req.set_output_meta("capacity_retryable", json!(retryable));
        }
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

#[derive(Default, Clone, Copy)]
struct VideoSamplingParams {
    fps: Option<f64>,
    min_frames: Option<usize>,
    max_frames: Option<usize>,
    max_edge: Option<u32>,
    video_end: Option<f64>,
}

type Planned<T> = std::result::Result<T, ModelError>;

/// The files a request brings, registered for the worker as its messages name them.
struct Staging<'a> {
    staged: Option<&'a StagedInputs>,
    video: VideoSamplingParams,
    images: Vec<StagedMediaRegistration>,
    videos: Vec<StagedVideoRegistration>,
}

impl<'a> Staging<'a> {
    fn new(staged: Option<&'a StagedInputs>) -> Self {
        Self {
            staged,
            video: VideoSamplingParams::default(),
            images: Vec::new(),
            videos: Vec::new(),
        }
    }

    fn register(
        &mut self,
        media: &mut StagedMedia,
        field: &str,
        expected_kind: Option<MediaKind>,
    ) -> Planned<PlanPart> {
        let artifact_id = format!("llm:{field}");
        let video = self.video;
        let kind = if let Some(staged) = self.staged {
            match expected_kind {
                Some(k) => media.resolve(field, k, staged)?,
                None => {
                    media.resolve_any_of(field, &[MediaKind::Image, MediaKind::Video], staged)?
                }
            };
            let resolved = media.resolved().ok_or_else(|| {
                ModelError::InvalidInput(format!("staged media `{field}` did not resolve"))
            })?;
            let path = resolved
                .path()
                .ok_or_else(|| {
                    ModelError::InvalidInput(format!(
                        "staged media `{field}` has no local file path"
                    ))
                })?
                .to_path_buf();
            if resolved.kind == MediaKind::Video {
                self.videos.push(StagedVideoRegistration {
                    artifact_id: artifact_id.clone(),
                    path,
                    fps: video.fps,
                    min_frames: video.min_frames,
                    max_frames: video.max_frames,
                    max_edge: video.max_edge,
                    video_end: video.video_end,
                });
                MediaKind::Video
            } else {
                self.images.push(StagedMediaRegistration {
                    artifact_id: artifact_id.clone(),
                    path,
                    media_type: resolved.media_type.clone(),
                });
                MediaKind::Image
            }
        } else {
            media.validate_ref(field)?;
            expected_kind.or(media.kind()).unwrap_or(MediaKind::Image)
        };
        Ok(match kind {
            MediaKind::Video => PlanPart::Video {
                artifact_id,
                fps: video.fps,
            },
            _ => PlanPart::Image { artifact_id },
        })
    }

    /// `item`'s `images`, then its `videos`, each named by where it stands (`messages.2.images.0`).
    fn files_of(
        &mut self,
        item: &serde_json::Map<String, Value>,
        at: &str,
    ) -> Planned<Vec<PlanPart>> {
        let mut parts = Vec::new();
        for (name, kind) in [("images", MediaKind::Image), ("videos", MediaKind::Video)] {
            for (i, wire) in item
                .get(name)
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .enumerate()
            {
                let field = format!("{at}.{name}.{i}");
                let mut media = StagedMedia::from_wire_value(&field, wire.clone())?;
                parts.push(self.register(&mut media, &field, Some(kind))?);
            }
        }
        Ok(parts)
    }
}

fn user_message(parts: Vec<PlanPart>) -> Vec<PlanMessage> {
    vec![PlanMessage {
        role: PlanRole::User,
        thinking: String::new(),
        parts,
    }]
}

/// Where a prompt's words want a file, for prompt writers trained to read one there.
const MEDIA_MARKER: &str = "<__media__>";

/// Each file at its [`MEDIA_MARKER`] in the words, or all of them first when there is none. Files
/// left over come last; markers left over stay words.
fn placed(files: Vec<PlanPart>, text: &str) -> Vec<PlanPart> {
    let marked = !files.is_empty() && text.contains(MEDIA_MARKER);
    let (mut parts, mut files) = if marked {
        (Vec::new(), files.into_iter())
    } else {
        (files, Vec::new().into_iter())
    };
    let mut words = String::new();
    for (i, segment) in text.split(MEDIA_MARKER).enumerate() {
        if i > 0 {
            if let Some(file) = files.next() {
                if !words.is_empty() {
                    let text = std::mem::take(&mut words);
                    parts.push(PlanPart::Text { text });
                }
                parts.push(file);
            } else {
                words.push_str(MEDIA_MARKER);
            }
        }
        words.push_str(segment);
    }
    if !words.is_empty() {
        parts.push(PlanPart::Text { text: words });
    }
    parts.extend(files);
    parts
}

/// The words with their files, or the captioning question when only files were given.
fn question(mut parts: Vec<PlanPart>, text: String, field: &str) -> Planned<Vec<PlanPart>> {
    if !text.trim().is_empty() {
        parts = placed(parts, &text);
    } else if !parts.is_empty() {
        parts.push(PlanPart::Text {
            text: DEFAULT_CAPTION_PROMPT.to_owned(),
        });
    } else {
        return Err(ModelError::InvalidInput(format!(
            "`{field}` asks nothing: give it words or a file"
        )));
    }
    Ok(parts)
}

/// A prompt's words and the files it mentions (`<name>`), each where the prompt mentions it. A file
/// it never mentions comes first.
fn prompt_parts(mut prompt: PromptInput, staging: &mut Staging<'_>) -> Planned<Vec<PlanPart>> {
    let mut parts = Vec::new();
    let mut mentioned = Vec::new();
    for (i, reference) in prompt.references.iter_mut().enumerate() {
        let field = format!("prompt.references[{i}]");
        let file = staging.register(&mut reference.media, &field, None)?;
        let name = format!("<{}>", reference.name);
        match prompt.text.find(&name) {
            Some(at) => mentioned.push((at, name.len(), file)),
            None => parts.push(file),
        }
    }
    mentioned.sort_by_key(|&(at, ..)| at);
    let mut from = 0;
    let text = |parts: &mut Vec<PlanPart>, words: &str| {
        if !words.is_empty() {
            parts.push(PlanPart::Text {
                text: words.to_owned(),
            });
        }
    };
    for (at, len, file) in mentioned {
        text(&mut parts, prompt.text.get(from..at).unwrap_or(""));
        parts.push(file);
        from = from.max(at + len);
    }
    let rest = &prompt.text[from..];
    if parts
        .iter()
        .any(|p| matches!(p, PlanPart::Text { text } if !text.trim().is_empty()))
    {
        text(&mut parts, rest);
        return Ok(parts);
    }
    question(parts, rest.to_owned(), "prompt")
}

/// The system turns of `messages`, and the conversation they open.
fn conversation(
    messages: Vec<Value>,
    staging: &mut Staging<'_>,
) -> Planned<(Vec<String>, Vec<PlanMessage>)> {
    let invalid =
        |at: usize, why: &str| ModelError::InvalidInput(format!("`messages[{at}]` {why}"));
    let mut system = Vec::new();
    let mut said = Vec::with_capacity(messages.len());
    for (at, message) in messages.into_iter().enumerate() {
        let message = message
            .as_object()
            .ok_or_else(|| invalid(at, "must be an object"))?;
        let words = |name: &str| {
            message
                .get(name)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned()
        };
        let mut parts = staging.files_of(message, &format!("messages.{at}"))?;
        let has_files = !parts.is_empty();
        let text = words("text");
        let role = match message.get("role").and_then(Value::as_str).unwrap_or("") {
            "user" => PlanRole::User,
            role @ ("system" | "assistant") if has_files => {
                return Err(invalid(
                    at,
                    &format!("is a `{role}` turn: only a `user` turn takes files"),
                ));
            }
            "assistant" => PlanRole::Assistant,
            "system" => {
                system.push(text);
                continue;
            }
            other => {
                return Err(invalid(
                    at,
                    &format!("has role {other:?}: use `system`, `user` or `assistant`"),
                ));
            }
        };
        if role == PlanRole::User && !has_files && text.trim().is_empty() {
            return Err(invalid(at, "says nothing: give it `text` or a file"));
        }
        parts.push(PlanPart::Text { text });
        said.push(PlanMessage {
            role,
            thinking: words("thinking"),
            parts,
        });
    }
    if said.last().is_none_or(|last| last.role != PlanRole::User) {
        return Err(ModelError::InvalidInput(
            "`messages` must end with a `user` turn".into(),
        ));
    }
    Ok((system, said))
}

/// The conversations an `ask` or `caption` holds: `messages`, each of `prompts`, or the one `prompt`.
fn conversations(
    prompt: String,
    mut images: Vec<StagedMedia>,
    mut videos: Vec<StagedMedia>,
    prompts: Vec<Value>,
    messages: Vec<Value>,
    system: &mut String,
    staging: &mut Staging<'_>,
) -> Planned<Vec<Vec<PlanMessage>>> {
    let one = !prompt.trim().is_empty() || !images.is_empty() || !videos.is_empty();
    if usize::from(one) + usize::from(!prompts.is_empty()) + usize::from(!messages.is_empty()) > 1 {
        return Err(ModelError::InvalidInput(
            "give `messages`, `prompts`, or one `prompt` with its `images` and `videos`, not several of them".into(),
        ));
    }
    if !messages.is_empty() {
        let (said, conversation) = conversation(messages, staging)?;
        *system = std::iter::once(std::mem::take(system))
            .chain(said)
            .filter(|s| !s.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
        return Ok(vec![conversation]);
    }
    if !prompts.is_empty() {
        return prompts
            .into_iter()
            .enumerate()
            .map(|(i, item)| {
                let field = format!("prompts.{i}");
                let item = item.as_object().ok_or_else(|| {
                    ModelError::InvalidInput(format!("`{field}` must be an object"))
                })?;
                let text = item
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let files = staging.files_of(item, &field)?;
                Ok(user_message(question(files, text, &field)?))
            })
            .collect();
    }
    let mut files = Vec::with_capacity(images.len() + videos.len());
    for (name, kind, list) in [
        ("images", MediaKind::Image, &mut images),
        ("videos", MediaKind::Video, &mut videos),
    ] {
        for (i, media) in list.iter_mut().enumerate() {
            files.push(staging.register(media, &format!("{name}.{i}"), Some(kind))?);
        }
    }
    Ok(vec![user_message(question(files, prompt, "prompt")?)])
}

fn max_tokens(asked: Option<i64>) -> u32 {
    asked.map_or(DEFAULT_MAX_TOKENS, |n| {
        n.clamp(1, i64::from(DEFAULT_MAX_TOKENS)) as u32
    })
}

macro_rules! video_params {
    ($f:ident) => {
        VideoSamplingParams {
            fps: $f.fps,
            min_frames: $f.min_frames.map(|v| v as usize),
            max_frames: $f.max_frames.map(|v| v as usize),
            max_edge: $f.max_edge.map(|v| v as u32),
            video_end: $f.video_end,
        }
    };
}

macro_rules! ask_plan {
    ($f:ident, $staging:ident, $effort:expr) => {{
        $staging.video = video_params!($f);
        let mut system = $f.system;
        let conversations = conversations(
            $f.prompt,
            $f.images,
            $f.videos,
            $f.prompts,
            $f.messages,
            &mut system,
            $staging,
        )?;
        Ok(LlmResolvedPlan {
            system,
            conversations,
            batch_output: true,
            thinking: $f.thinking,
            reasoning_effort: $effort,
            max_tokens: max_tokens($f.max_tokens),
            temperature: $f.temperature.map(|v| v as f32),
            top_p: $f.top_p.map(|v| v as f32),
            top_k: $f.top_k.map(|v| v.max(0) as u32),
            presence_penalty: $f.presence_penalty.map(|v| v as f32),
            seed: $f.seed.unwrap_or(0),
            stop: $f.stop,
            schema: $f.schema,
            draft_policy: parse_draft_policy($f.draft_policy.as_deref())?,
        })
    }};
}

macro_rules! write_plan {
    ($f:ident, $staging:ident, $effort:expr, $top_k:expr) => {
        Ok(LlmResolvedPlan {
            system: $f.system,
            conversations: vec![user_message(prompt_parts($f.prompt, $staging)?)],
            batch_output: false,
            thinking: $f.thinking,
            reasoning_effort: $effort,
            max_tokens: max_tokens($f.max_tokens),
            temperature: $f.temperature.map(|v| v as f32),
            top_p: $f.top_p.map(|v| v as f32),
            top_k: $top_k,
            presence_penalty: $f.presence_penalty.map(|v| v as f32),
            seed: $f.seed.unwrap_or(0),
            stop: Vec::new(),
            schema: None,
            draft_policy: parse_draft_policy($f.draft_policy.as_deref())?,
        })
    };
}

fn plan_qwen35_ask(
    input: qwen3_5::AskInput,
    staging: &mut Staging<'_>,
) -> Planned<LlmResolvedPlan> {
    let f = input.into_fields();
    ask_plan!(f, staging, None)
}

fn plan_qwen3_ask(input: qwen3::AskInput, staging: &mut Staging<'_>) -> Planned<LlmResolvedPlan> {
    let f = input.into_fields();
    ask_plan!(f, staging, f.reasoning_effort)
}

macro_rules! caption_plan {
    ($f:ident, $staging:ident, $draft:expr) => {{
        $staging.video = video_params!($f);
        let mut system = $f.system;
        let conversations = conversations(
            $f.prompt,
            $f.images,
            $f.videos,
            $f.prompts,
            Vec::new(),
            &mut system,
            $staging,
        )?;
        Ok(LlmResolvedPlan {
            system,
            conversations,
            batch_output: true,
            thinking: $f.thinking,
            reasoning_effort: None,
            max_tokens: max_tokens(Some($f.max_tokens)),
            temperature: Some($f.temperature as f32),
            top_p: Some($f.top_p as f32),
            top_k: None,
            presence_penalty: Some($f.presence_penalty as f32),
            seed: $f.seed,
            stop: $f.stop,
            schema: None,
            draft_policy: $draft,
        })
    }};
}

fn plan_qwen35_caption(
    input: qwen3_5::CaptionInput,
    staging: &mut Staging<'_>,
) -> Planned<LlmResolvedPlan> {
    let f = input.into_fields();
    let draft = parse_draft_policy(f.draft_policy.as_deref())?;
    caption_plan!(f, staging, draft)
}

fn plan_qwen35_write(
    input: qwen3_5::WriteInput,
    staging: &mut Staging<'_>,
) -> Planned<LlmResolvedPlan> {
    let f = input.into_fields();
    write_plan!(f, staging, None, None)
}

fn plan_qwen4_ask(input: qwen4::AskInput, staging: &mut Staging<'_>) -> Planned<LlmResolvedPlan> {
    let f = input.into_fields();
    ask_plan!(f, staging, None)
}

fn plan_qwen4_caption(
    input: qwen4::CaptionInput,
    staging: &mut Staging<'_>,
) -> Planned<LlmResolvedPlan> {
    let f = input.into_fields();
    let draft = parse_draft_policy(f.draft_policy.as_deref())?;
    caption_plan!(f, staging, draft)
}

fn plan_qwen4_write(
    input: qwen4::WriteInput,
    staging: &mut Staging<'_>,
) -> Planned<LlmResolvedPlan> {
    let f = input.into_fields();
    write_plan!(f, staging, None, None)
}

fn plan_qwen3_caption(
    input: qwen3::CaptionInput,
    staging: &mut Staging<'_>,
) -> Planned<LlmResolvedPlan> {
    let f = input.into_fields();
    write_plan!(
        f,
        staging,
        f.reasoning_effort,
        f.top_k.map(|v| v.max(0) as u32)
    )
}

fn plan_qwen3_write(
    input: qwen3::WriteInput,
    staging: &mut Staging<'_>,
) -> Planned<LlmResolvedPlan> {
    let f = input.into_fields();
    write_plan!(
        f,
        staging,
        f.reasoning_effort,
        f.top_k.map(|v| v.max(0) as u32)
    )
}

/// The plan prepared for this request, or, when another operation calls this one, a plan of `input`.
fn resolved_plan<I>(
    req: &Request<'_>,
    input: I,
    plan: fn(I, &mut Staging<'_>) -> Planned<LlmResolvedPlan>,
) -> Result<LlmResolvedPlan> {
    if let Ok(prepared) = req.config::<LlmResolvedPlan>(LLM_PLAN_SLOT) {
        return Ok(prepared);
    }
    plan(input, &mut Staging::new(None)).map_err(|e| AuthorError::InvalidOp {
        op: "qwen_lm::plan".into(),
        detail: e.to_string(),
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
    payload: Value,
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

    let mut staging = Staging::new(staged);
    let wire = payload.clone();
    let plan = match (target, canonical_ep) {
        (TargetQwenPackage::Qwen35, "ask") => {
            plan_qwen35_ask(qwen3_5::AskInput::from_wire_value(wire)?, &mut staging)
        }
        (TargetQwenPackage::Qwen35, "caption") => {
            plan_qwen35_caption(qwen3_5::CaptionInput::from_wire_value(wire)?, &mut staging)
        }
        (TargetQwenPackage::Qwen35, _) => {
            plan_qwen35_write(qwen3_5::WriteInput::from_wire_value(wire)?, &mut staging)
        }
        (TargetQwenPackage::Qwen4, "ask") => {
            plan_qwen4_ask(qwen4::AskInput::from_wire_value(wire)?, &mut staging)
        }
        (TargetQwenPackage::Qwen4, "caption") => {
            plan_qwen4_caption(qwen4::CaptionInput::from_wire_value(wire)?, &mut staging)
        }
        (TargetQwenPackage::Qwen4, _) => {
            plan_qwen4_write(qwen4::WriteInput::from_wire_value(wire)?, &mut staging)
        }
        (TargetQwenPackage::Qwen3, "ask") => {
            plan_qwen3_ask(qwen3::AskInput::from_wire_value(wire)?, &mut staging)
        }
        (TargetQwenPackage::Qwen3, "caption") => {
            plan_qwen3_caption(qwen3::CaptionInput::from_wire_value(wire)?, &mut staging)
        }
        (TargetQwenPackage::Qwen3, _) => {
            plan_qwen3_write(qwen3::WriteInput::from_wire_value(wire)?, &mut staging)
        }
    }?;

    let mut hints = EntrypointPrepareHints::new(canonical_ep, payload);
    hints.target_package = Some(target_pkg);
    hints.steps_hint = plan.max_tokens.max(1) as usize;
    hints.staged_image_max_edge = staging.video.max_edge;
    hints.staged_media = staging.images;
    hints.staged_videos = staging.videos;
    hints.output_meta.text_output_field = Some(if plan.batch_output {
        "texts".to_owned()
    } else {
        "text".to_owned()
    });
    hints
        .features
        .insert("max_tokens".into(), json!(plan.max_tokens));
    hints
        .features
        .insert("thinking".into(), json!(plan.thinking));
    hints
        .features
        .insert("turns".into(), json!(plan.conversations.len()));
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
        strassen::Error::Unsupported(_) => {
            ModelError::LlmUnavailable(cozy_plugin_spec::LlmUnavailable)
        }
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
        assert_eq!(
            hints_q4.output_meta.text_output_field.as_deref(),
            Some("texts")
        );
        let cap_q4 = pkg
            .prepare_invocation("caption", json!({ "prompt": "Describe." }), &meta_4, None)
            .expect("qwen4 caption prepares");
        assert_eq!(cap_q4.target_package, Some("_/qwen4"));
        assert_eq!(
            cap_q4.output_meta.text_output_field.as_deref(),
            Some("texts")
        );
        let write_q4 = pkg
            .prepare_invocation(
                "write",
                json!({ "prompt": "Draft a tagline." }),
                &meta_4,
                None,
            )
            .expect("qwen4 write prepares");
        assert_eq!(write_q4.target_package, Some("_/qwen4"));
        assert_eq!(
            write_q4.output_meta.text_output_field.as_deref(),
            Some("text")
        );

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
                        { "role": "user", "text": "Hello" },
                        { "role": "assistant", "text": "Hi there!", "thinking": "A greeting." },
                        { "role": "user", "text": "Count to 3." }
                    ],
                    "max_tokens": 32,
                    "temperature": 0.0
                }),
                &meta_35,
                None,
            )
            .expect("multi-turn ask prepare succeeds");
        assert_eq!(hints.target_package, Some("_/qwen3.5"));
        assert_eq!(
            hints.output_meta.text_output_field.as_deref(),
            Some("texts")
        );
        let plan: LlmResolvedPlan =
            serde_json::from_value(hints.resolved_slot_configs[LLM_PLAN_SLOT].clone()).unwrap();
        assert_eq!(plan.draft_policy, DraftPolicy::Auto);
        assert_eq!(plan.conversations.len(), 1);
        let said = &plan.conversations[0];
        assert_eq!(said.len(), 3);
        assert_eq!(said[1].thinking, "A greeting.");
        assert_eq!(
            said[2],
            user_message(vec![PlanPart::Text {
                text: "Count to 3.".into()
            }])[0]
        );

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
            serde_json::from_value(hints_q3.resolved_slot_configs[LLM_PLAN_SLOT].clone()).unwrap();
        assert_eq!(plan_q3.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(plan_q3.draft_policy, DraftPolicy::Force(3));

        // Caption & write target single-text output for qwen3 and batch/single for qwen3.5.
        let cap_35 = pkg
            .prepare_invocation(
                "caption",
                json!({ "prompt": "Describe this." }),
                &meta_35,
                None,
            )
            .expect("qwen3.5 caption prepares");
        assert_eq!(
            cap_35.output_meta.text_output_field.as_deref(),
            Some("texts")
        );
        let write_35 = pkg
            .prepare_invocation(
                "write",
                json!({ "prompt": "Draft a haiku." }),
                &meta_35,
                None,
            )
            .expect("qwen3.5 write prepares");
        assert_eq!(
            write_35.output_meta.text_output_field.as_deref(),
            Some("text")
        );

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

    /// Each file goes where the prompt first mentions it, whatever the order of `references` (#5467).
    #[test]
    fn write_puts_each_file_where_the_prompt_mentions_it() {
        use cozy_plugin_spec::ResolvedStagedMedia;
        let pkg = package();
        let staged = ["a", "b", "c"]
            .iter()
            .fold(StagedInputs::new(), |staged, name| {
                let path = std::path::PathBuf::from(format!("{name}.png"));
                staged.with(ResolvedStagedMedia::from_path(
                    *name,
                    MediaKind::Image,
                    path,
                ))
            });
        let read = |app: &str, entrypoint: &str, text: &str, names: &[&str]| -> Vec<String> {
            let references: Vec<Value> = names
                .iter()
                .map(|n| json!({ "name": n, "file": n }))
                .collect();
            let meta = PrepareMeta {
                application: app.into(),
                ..Default::default()
            };
            let input = json!({ "prompt": { "text": text, "references": references } });
            let hints = pkg
                .prepare_invocation(entrypoint, input, &meta, Some(&staged))
                .unwrap();
            let plan: LlmResolvedPlan =
                serde_json::from_value(hints.resolved_slot_configs[LLM_PLAN_SLOT].clone()).unwrap();
            let part = |part: &PlanPart| match part {
                PlanPart::Text { text } => text.clone(),
                PlanPart::Image { artifact_id } | PlanPart::Video { artifact_id, .. } => {
                    let file = hints
                        .staged_media
                        .iter()
                        .find(|m| m.artifact_id == *artifact_id);
                    file.unwrap().path.display().to_string()
                }
            };
            plan.conversations[0][0].parts.iter().map(part).collect()
        };
        for app in ["qwen3_5:app", "qwen3:app"] {
            let compare = |text: &str, names: &[&str]| read(app, "write", text, names);
            assert_eq!(
                compare("Compare <b> with <a>", &["a", "b"]),
                ["Compare ", "b.png", " with ", "a.png"]
            );
            assert_eq!(
                compare("Compare <a> with <b>", &["a", "b"]),
                ["Compare ", "a.png", " with ", "b.png"]
            );
            assert_eq!(
                compare("Compare <b> with <a> and <b> again", &["a", "b"]),
                ["Compare ", "b.png", " with ", "a.png", " and <b> again"]
            );
            assert_eq!(
                compare("Compare <b> with <a>", &["a", "b", "c"]),
                ["c.png", "Compare ", "b.png", " with ", "a.png"]
            );
        }
        let words = read("qwen3:app", "caption", "", &["a", "b"]);
        assert_eq!(words, ["a.png", "b.png", DEFAULT_CAPTION_PROMPT]);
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
                .unwrap_or_else(|e| {
                    panic!("default prepare failed for {}/{ep}: {e}", meta.application)
                });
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
    fn official_prompt_writers_read_their_own_wording_and_each_picture_in_place() {
        use strassen_model::native_llm::H3_IMAGE_PE_XHIGH_PREAMBLE;

        let meta = PrepareMeta {
            application: "qwen3_5:app".into(),
            ..Default::default()
        };
        let plan = |input: Value| -> LlmResolvedPlan {
            let hints = package()
                .prepare_invocation("ask", input, &meta, None)
                .expect("the prompt writer's request is a valid `ask`");
            serde_json::from_value(hints.resolved_slot_configs[LLM_PLAN_SLOT].clone()).unwrap()
        };
        let picture = |n: usize| format!("sha256:{}", format!("{n:x}").repeat(64));
        // As `opened` leaves it: the system turn, then the question with [0], [1] for its pictures.
        let read = |plan: &LlmResolvedPlan, default: Option<&str>, pe: Option<&H3ImagePeAssets>| {
            let (system, asked) =
                opened(&plan.system, default, pe, &plan.conversations[0], |file| {
                    Ok(match file {
                        PlanPart::Image { artifact_id } if artifact_id.ends_with(".0") => {
                            (1024, 576)
                        }
                        _ => (800, 800),
                    })
                })
                .unwrap();
            let words: String = asked[0]
                .parts
                .iter()
                .map(|part| match part {
                    PlanPart::Text { text } => text.clone(),
                    PlanPart::Image { artifact_id } | PlanPart::Video { artifact_id, .. } => {
                        format!("[{}]", artifact_id.rsplit('.').next().unwrap())
                    }
                })
                .collect();
            (system.into_owned(), words)
        };

        // MiniMax-H3-Image: the checkpoint's own prompts around the draft, or around the edit.
        let h3_pe = H3ImagePeAssets {
            t2i_system: "MiniMax T2I system.".into(),
            t2i_task: "Schema {{\"expanded_caption\": \"...\"}}\nDraft: {}".into(),
            edit_task: "MiniMax Edit task.\n".into(),
        };
        let barn = plan(
            json!({"prompt": "a red barn in winter", "thinking": true, "max_tokens": 4096, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0, "stop": ["<|im_end|>", "<|endoftext|>"]}),
        );
        let (system, words) = read(&barn, None, Some(&h3_pe));
        assert!(
            system.contains(H3_IMAGE_PE_XHIGH_PREAMBLE) && system.contains("MiniMax T2I system.")
        );
        assert_eq!(
            words,
            "Schema {\"expanded_caption\": \"...\"}\nDraft: a red barn in winter"
        );
        let sky = plan(
            json!({"prompt": "User Aspect Ratio Selection: 16:9\n\nchange sky to sunset", "images": [picture(1), picture(2)], "thinking": true}),
        );
        let (system, words) = read(&sky, None, Some(&h3_pe));
        assert!(system.contains(H3_IMAGE_PE_XHIGH_PREAMBLE));
        assert!(
            words.contains("- <Picture 1> [aspect_ratio 16:9][0]"),
            "{words}"
        );
        assert!(
            words.contains("- <Picture 2> [aspect_ratio 1:1][1]"),
            "{words}"
        );

        // Qwen-Image 2.1: the checkpoint's `system_prompt.txt`, unless the request brings one.
        let own = Some("Verbatim system_prompt.txt");
        assert_eq!(
            read(&barn, own, None),
            (
                "Verbatim system_prompt.txt".into(),
                "a red barn in winter".into()
            )
        );
        let klein = plan(
            json!({"system": "You upsample prompts.", "prompt": "TARGET CANVAS: 16:9\na sunlit conservatory", "thinking": false}),
        );
        assert_eq!(
            read(&klein, own, Some(&h3_pe)),
            (
                "You upsample prompts.".into(),
                "TARGET CANVAS: 16:9\na sunlit conservatory".into()
            )
        );

        // P-H3-Image: each picture after its label. A marker with no picture is only words.
        let mug = "<Picture 1>: <__media__><Picture 2>: <__media__>Edit Image 1: swap mug";
        let swap = plan(json!({"prompt": mug, "images": [picture(1), picture(2)]}));
        assert_eq!(
            read(&swap, None, None).1,
            "<Picture 1>: [0]<Picture 2>: [1]Edit Image 1: swap mug"
        );
        let one = plan(json!({"prompt": mug, "images": [picture(1)]}));
        assert_eq!(
            read(&one, None, None).1,
            "<Picture 1>: [0]<Picture 2>: <__media__>Edit Image 1: swap mug"
        );
        let said =
            plan(json!({"messages": [{"role": "user", "text": mug, "images": [picture(1)]}]}));
        assert_eq!(read(&said, None, None).1, format!("[0]{mug}"));
    }
}
