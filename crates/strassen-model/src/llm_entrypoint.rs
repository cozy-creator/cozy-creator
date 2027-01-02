//! Model-agnostic native LLM entrypoint & orchestration kit (`cr-470`, `#5495`).
//!
//! Owns 100% of generic LLM runtime orchestration behind the Strassen Developer API so concrete
//! LLM model crates (`qwen-lm`, future `gemma-lm`, `llama-lm`, `deepseek-lm`) focus purely on
//! model architecture, config parsing, and thin declarative [`TypedEntrypointPackage`] wiring:
//! - Wire envelopes ([`TextOutput`], [`TextBatchOutput`]), stop reasons, usage aggregation, and
//!   per-item batch completion summaries.
//! - Whole-conversation message lists (`system`/`user`/`assistant`/`tool` with optional assistant
//!   `thinking` and `calls` replay and per-message images/videos), batched `prompts`, single `prompt` + media,
//!   `<__media__>` marker placement ([`placed`]), and `PromptInput` named-reference alignment.
//! - Model-published default sampling resolution via [`LlmArchSpec::default_sampling`] and MTP
//!   [`DraftPolicy`] parsing (`"auto"`, `"off"`, `"force:1..16"`).
//! - Unified streaming generation runner ([`run_llm_plan`], [`run_llm_batch_entrypoint`],
//!   [`run_llm_text_entrypoint`]) executing exclusively over `strassen::prelude::*` +
//!   `strassen::llm::prelude::*` (`Request`, `Chat`, `Turn`, `GenerateOptions`) with architecture
//!   resolution performed strictly once at checkpoint mount time via [`MountedLlmRuntime`]
//!   (`cr-470` zero-overhead hot-path invariant).
//! - Declarative [`llm_package`] builder configuring [`BoundaryWirePolicy::strict`],
//!   [`validate_llm_before_load`], and [`build_llm_mount_plan`].
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::collections::BTreeMap;

use cozy_plugin_spec::{MediaKind, ModelSpec, PromptInput, PromptReference, StagedInputs, StagedMedia};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strassen::llm::prelude::*;
use strassen::prelude::*;

use crate::boundary::{BoundaryWirePolicy, TypedPrepareCtx};
use crate::entrypoint_pkg::{
    EntrypointMountPlan, EntrypointPrepareHints, EntrypointSlotMount, SlotMountKind,
    StagedMediaRegistration, StagedVideoRegistration, TypedEntrypointPackage,
};
use crate::error::ModelError;
use crate::llm_arch::{CheckpointTurnFormatter, LLM_RUNTIME_RESOURCE_KEY, MountedLlmRuntime};
use crate::native_llm::check_generative_llm_checkpoint_header;
use crate::weights::WeightSlots;

/// Default captioning question shared by built-in VLM packages when media is supplied with an
/// empty text prompt.
pub const DEFAULT_CAPTION_PROMPT: &str = "Say what this shows, in one or two plain sentences, for someone who can't see it: who or what it is and how it looks. Say only what you can see.";

/// Canonical default weight slot name for generative native LLM checkpoints.
pub(crate) const DEFAULT_LLM_MODEL_SLOT: &str = "model";
/// Default output token ceiling ("Adequate Output Length" across modern reasoning models) when a
/// request leaves `max_tokens` unset.
pub const DEFAULT_MAX_TOKENS: u32 = strassen::author::llm::MAX_ANSWER_TOKENS;
/// Canonical inline media placeholder token interleaved 1:1 with attached [`Media`] handles.
pub(crate) const MEDIA_MARKER: &str = "<__media__>";

// The catalog classifies both envelopes as text. The child receives the complete JSON record, so
// selecting its inner field would break decoding.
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

/// Speaker role of one turn in a resolved [`LlmResolvedPlan`] conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanRole {
    User,
    Assistant,
    /// What a function the assistant called returned.
    Tool,
}

/// A model's call to one of [`LlmResolvedPlan::tools`]' functions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanCall {
    pub id: String,
    pub name: String,
    /// JSON, as the model wrote it.
    pub arguments: String,
}

/// One ordered piece of a [`PlanMessage`] in the exact sequence the model reads it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlanPart {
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

/// One message in a resolved conversation, with the reasoning trace and calls of an assistant's
/// replayed into the model's chat template.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanMessage {
    pub role: PlanRole,
    #[serde(default)]
    pub thinking: String,
    pub parts: Vec<PlanPart>,
    #[serde(default)]
    pub calls: Vec<PlanCall>,
    /// The id of the call a [`PlanRole::Tool`] turn answers.
    #[serde(default)]
    pub call: String,
}

/// Complete immutable execution plan prepared once at the runtime boundary and passed directly
/// into `#[entrypoint]` via `req.prepared::<LlmResolvedPlan>()` (zero JSON re-parsing).
///
/// Any sampling parameter left `None` inherits the mounted checkpoint architecture's published
/// defaults via [`crate::LlmArchSpec::default_sampling`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmResolvedPlan {
    pub system: String,
    /// One conversation per requested answer, each ending with a `user` turn, or what calls returned.
    pub conversations: Vec<Vec<PlanMessage>>,
    pub batch_output: bool,
    pub thinking: bool,
    pub reasoning_effort: Option<String>,
    pub max_tokens: u32,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub presence_penalty: Option<f32>,
    pub seed: u64,
    pub stop: Vec<String>,
    pub schema: Option<Value>,
    pub tools: Option<Tools>,
    pub draft_policy: DraftPolicy,
}

/// Wire string encoding of a [`StopReason`].
pub(crate) fn stop_reason_wire(stop: &StopReason) -> &'static str {
    match stop {
        StopReason::Eos | StopReason::StopString(_) | StopReason::StopToken(_) => "stop",
        StopReason::MaxTokens => "length",
        StopReason::Capacity { .. } => "capacity",
        StopReason::Cancelled => "cancelled",
    }
}

/// Aggregate per-item finish reasons into a single backward-compatible top-level summary without
/// letting a later `"stop"` mask an earlier `"length"`, `"capacity"`, or `"cancelled"` item.
pub(crate) fn aggregate_finish_reason(reasons: &[&'static str]) -> &'static str {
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

/// Standard OpenAI/Cozy token-usage wire envelope including speculative draft statistics.
pub(crate) fn usage_wire_json(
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

/// Aggregated completion metadata for single-item or batched LLM generations.
#[derive(Debug, Clone)]
pub(crate) struct BatchCompletionSummary {
    pub(crate) finish_reason: &'static str,
    pub(crate) finish_reasons: Vec<&'static str>,
    pub(crate) items: Vec<Value>,
    pub(crate) usage: Value,
    pub(crate) single_json: Option<Value>,
    pub(crate) aligned_jsons: Option<Vec<Value>>,
}

/// Summarize per-item finish reasons, usages, and optional JSON-schema parsed outputs while
/// keeping per-index alignment intact when some batch items truncate or fail JSON parsing.
pub(crate) fn summarize_batch_completion(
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

/// Build a single-turn user conversation from ordered [`PlanPart`]s.
pub fn user_message(parts: Vec<PlanPart>) -> Vec<PlanMessage> {
    vec![PlanMessage {
        role: PlanRole::User,
        thinking: String::new(),
        parts,
        calls: Vec::new(),
        call: String::new(),
    }]
}

/// Place each media file at its [`MEDIA_MARKER`] in `text`, or place all files before `text` when
/// no marker is present. Extra files are appended at the end; unmatched markers remain literal
/// text rather than being silently dropped.
pub fn placed(files: Vec<PlanPart>, text: &str) -> Vec<PlanPart> {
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

/// Resolve the effective `(system_prompt, conversation)` for one request item.
///
/// When `system` is empty, applies an optional checkpoint-bundled [`CheckpointTurnFormatter`] to the
/// first question, read again as it was as the conversation goes on, if it has no text before files (placing attached files at any
/// [`MEDIA_MARKER`] emitted by the formatter), or falls back to `default_system`.
pub fn opened<'a>(
    system: &'a str,
    default_system: Option<&'a str>,
    prompt_formatter: Option<&dyn CheckpointTurnFormatter>,
    conversation: &'a [PlanMessage],
    size: impl Fn(&PlanPart) -> strassen::prelude::Result<(u32, u32)>,
) -> strassen::prelude::Result<(Cow<'a, str>, Cow<'a, [PlanMessage]>)> {
    if !system.trim().is_empty() {
        return Ok((system.into(), conversation.into()));
    }
    if let Some(formatter) = prompt_formatter
        && let [
            PlanMessage {
                role: PlanRole::User,
                parts,
                ..
            },
            rest @ ..,
        ] = conversation
        && let Some((PlanPart::Text { text }, files)) = parts.split_last()
        && !files.iter().any(|p| matches!(p, PlanPart::Text { .. }))
    {
        let sizes = files
            .iter()
            .map(size)
            .collect::<strassen::prelude::Result<Vec<_>>>()?;
        let (sys, user) = formatter.format_turn(text, &sizes);
        let mut asked = user_message(placed(files.to_vec(), &user));
        asked.extend_from_slice(rest);
        return Ok((sys.into(), asked.into()));
    }
    Ok((default_system.unwrap_or("").into(), conversation.into()))
}

enum Said<'a> {
    User(Vec<UserPart<'a>>),
    Assistant(Vec<Part>),
    Tool(&'a str, Vec<UserPart<'a>>),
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
            parts.extend(message.calls.iter().cloned().map(|PlanCall { id, name, arguments }| {
                Part::ToolCall { id, name, arguments }
            }));
            return Self::Assistant(parts);
        }
        let parts = message
            .parts
            .iter()
            .zip(files)
            .filter_map(|(part, file)| match (part, file) {
                (_, Some(file)) => Some(UserPart::Media(file)),
                (PlanPart::Text { text }, None) => Some(UserPart::Text(text)),
                _ => None,
            })
            .collect();
        match message.role {
            PlanRole::Tool => Self::Tool(&message.call, parts),
            _ => Self::User(parts),
        }
    }
}

/// `form`, what an answer is held to, after the last question, and after each earlier one answered in
/// JSON (a stopped one's is cut), as that was asked with it: said again otherwise, the model would read
/// the conversation anew from there.
fn held_to<'a>(said: &mut [Said<'a>], form: &'a str) {
    for at in 0..said.len() {
        let answers = said[at + 1..].iter().take_while(|said| !matches!(said, Said::User(_)));
        let asked = match answers.last() {
            None => at + 1 == said.len(),
            Some(Said::Assistant(parts)) => parts.iter().any(|part| {
                matches!(part, Part::Text(text) if text.trim_start().starts_with(['{', '[']))
            }),
            // Its functions have returned, and its answer is to come.
            Some(_) => true,
        };
        if let Said::User(parts) = &mut said[at]
            && asked
        {
            parts.push(UserPart::Text(form));
        }
    }
}

fn load_media_part(
    req: &Request<'_>,
    arch_id: &str,
    has_vision: bool,
    vision_sample_fps: f64,
    part: &PlanPart,
) -> strassen::prelude::Result<Option<Media>> {
    if !matches!(part, PlanPart::Text { .. }) && !has_vision {
        return Err(AuthorError::Unsupported {
            op: "strassen_model::llm_entrypoint::media".into(),
            detail: format!("this `{arch_id}` checkpoint reads words only, not pictures or videos"),
        });
    }
    Ok(match part {
        PlanPart::Text { .. } => None,
        PlanPart::Image { artifact_id } => Some(Media::Image(req.staged_image(artifact_id)?)),
        PlanPart::Video { artifact_id, fps } => {
            let video = req.staged_video(artifact_id)?;
            let frame_times = video.frame_times_secs();
            let fps = fps.unwrap_or(vision_sample_fps) as f32;
            Some(Media::Video {
                video,
                fps,
                frame_times,
            })
        }
    })
}

/// Execute a prepared [`LlmResolvedPlan`] strictly through Strassen's `Request::{template,
/// session, generate, staged_image, staged_video}` API, emitting streaming deltas and complete
/// wire output metadata (`finish_reason`, `finish_reasons`, `items`, `arch`, `backend`, `usage`,
/// optional `json`/`jsons`, and single-item `capacity_resource`/`capacity_retryable`). A single
/// conversation also says its `context`: how many `tokens` it takes when its next question sends it
/// again, how many `fits` this machine's card, and the `target` to sum it up before
/// ([`Request::room`]).
///
/// Architecture lookup (`&'static Lm`, `resolve_reasoning`, `default_sampling`) happens strictly
/// ONCE before the conversation loop — NEVER per token (`cr-470` zero-overhead hot-path invariant).
pub(crate) async fn run_llm_plan(
    req: &mut Request<'_>,
    plan: &LlmResolvedPlan,
) -> strassen::prelude::Result<Vec<String>> {
    let rt = req
        .host_resource::<MountedLlmRuntime>(LLM_RUNTIME_RESOURCE_KEY)
        .ok_or_else(|| AuthorError::InvalidOp {
            op: "run_llm_plan".into(),
            detail: "LLM entrypoint requires a mounted architecture".into(),
        })?;
    let spec = rt.spec;
    let slot = rt.slot.clone();
    let has_vision = rt.has_vision;
    let default_system_prompt = rt.default_system_prompt.clone();
    let prompt_formatter = rt.prompt_formatter.clone();
    let vision_sample_fps = rt.vision_sample_fps;
    let arch_id = spec.id();
    let model = spec.model();
    let reasoning = spec.resolve_reasoning(plan.thinking, plan.reasoning_effort.as_deref());
    let published = spec.default_sampling(
        !matches!(reasoning, Reasoning::Off),
        req.tokenizer(&slot)?.chat_template(),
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
    // The published penalty is for sampled answers: it would bend a greedy one. An answer under a
    // schema needs it too, or a list can repeat one item to the token limit.
    let default_presence = if greedy {
        0.0
    } else {
        published.presence_penalty
    };
    let penalties = Penalties {
        presence: plan.presence_penalty.unwrap_or(default_presence),
        frequency: 0.0,
        repeat: 1.0,
        last_n: u32::MAX,
    };
    let stop_bounded = Bounded::<String, 32>::new(plan.stop.clone())?;
    let grammar = plan
        .schema
        .as_ref()
        .map(|s| Grammar::json_schema(s.to_string()));
    let opts = GenerateOptions {
        sampling,
        penalties,
        max_tokens: plan.max_tokens,
        thinking_limit: reasoning.thinking_limit(),
        stop: stop_bounded,
        stop_tokens: Bounded::empty(),
        grammar,
        draft: plan.draft_policy,
        stream: Stream::Parts,
    };

    // Generation keeps to the schema either way, but a model that hasn't read it can't know what its
    // fields are for.
    let form = plan
        .schema
        .as_ref()
        .map(|schema| format!("\n\nAnswer with JSON only, in this JSON schema:\n{schema}"));
    let mut texts = Vec::with_capacity(plan.conversations.len());
    let mut item_finishes: Vec<&'static str> = Vec::with_capacity(plan.conversations.len());
    let mut item_usages: Vec<(u32, u32, u32, u32, u32)> =
        Vec::with_capacity(plan.conversations.len());
    let mut item_jsons: Vec<Option<Value>> = Vec::with_capacity(plan.conversations.len());
    let mut item_calls: Vec<Option<(Vec<PlanCall>, String)>> = Vec::with_capacity(plan.conversations.len());

    req.stage("answering");
    for (idx, conversation) in plan.conversations.iter().enumerate() {
        req.set_stream_item(idx);
        // One question's videos at a time: they can be many.
        let parts = conversation.iter().flat_map(|message| &message.parts);
        let videos: Vec<&str> = parts.filter_map(|part| match part {
            PlanPart::Video { artifact_id, .. } => Some(artifact_id.as_str()),
            _ => None,
        }).collect();
        req.release_staged_videos(&videos)?;

        let (system, conversation) = opened(
            &plan.system,
            default_system_prompt.as_deref(),
            prompt_formatter.as_deref(),
            conversation,
            |file| {
                Ok(
                    match load_media_part(req, arch_id, has_vision, vision_sample_fps, file)? {
                        Some(Media::Image(image)) => (image.width(), image.height()),
                        Some(Media::Video { video, .. }) => (video.width(), video.height()),
                        _ => (0, 0),
                    },
                )
            },
        )?;

        let mut files: Vec<Vec<Option<Media>>> = Vec::with_capacity(conversation.len());
        for message in conversation.iter() {
            let loaded = message
                .parts
                .iter()
                .map(|part| load_media_part(req, arch_id, has_vision, vision_sample_fps, part));
            files.push(loaded.collect::<strassen::prelude::Result<_>>()?);
        }
        let mut said: Vec<Said<'_>> = conversation
            .iter()
            .zip(&files)
            .map(|(m, files)| Said::of(m, files))
            .collect();
        if let Some(form) = &form {
            held_to(&mut said, form);
        }
        let mut turns: Vec<Turn<'_>> = Vec::with_capacity(said.len() + 1);
        if !system.is_empty() {
            turns.push(Turn::System(&system));
        }
        turns.extend(said.iter().map(|said| match said {
            Said::User(parts) => Turn::User(parts),
            Said::Assistant(parts) => Turn::Assistant(parts),
            Said::Tool(id, content) => Turn::Tool { id, content },
        }));

        let chat = Chat {
            turns: &turns,
            generation_prompt: true,
            reasoning,
            tools: plan.tools.as_ref(),
        };
        let prompt_tokens = req.template(&slot, model, &chat)?;
        let mut sess = req.session(&slot).reusable();
        let generated = req
            .generate(&mut sess, &prompt_tokens, model, &opts)
            .await?;

        let final_text = generated.text.clone();
        let (mut calls, mut thought) = (Vec::new(), String::new());
        for part in generated.parts {
            match part {
                Part::ToolCall { id, name, arguments } => calls.push(PlanCall { id, name, arguments }),
                Part::Thinking(words) => thought.push_str(&words),
                Part::Text(_) | Part::Calling(_) => {}
            }
        }
        let parsed_json =
            if plan.schema.is_some() && calls.is_empty() && !matches!(generated.stop, StopReason::Cancelled) {
                serde_json::from_str::<Value>(final_text.trim()).ok()
            } else {
                None
            };
        let finish = stop_reason_wire(&generated.stop);
        if plan.conversations.len() == 1 && !matches!(generated.stop, StopReason::Cancelled) {
            // An answer's thought is sent again only beside the calls it made.
            let end = req.tokenizer(&slot)?.token_to_id("</think>");
            let thought = match generated.tokens.iter().position(|id| Some(*id) == end) {
                _ if !calls.is_empty() => 0,
                Some(at) => at + 1,
                None if final_text.is_empty() => generated.tokens.len(),
                None => 0,
            };
            let tokens = prompt_tokens.len() + generated.tokens.len() - thought;
            if let Some(room) = req.room(&mut sess, model)? {
                let mut context = json!({"tokens": tokens, "fits": room.fits, "target": room.target});
                if room.short_of_ram {
                    context["short_of_ram"] = json!(true);
                }
                req.set_output_meta("context", context);
            }
        }
        if plan.conversations.len() == 1
            && let StopReason::Capacity {
                resource,
                retryable,
            } = &generated.stop
        {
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
        item_calls.push((!calls.is_empty()).then_some((calls, thought)));
        texts.push(final_text);

        if matches!(generated.stop, StopReason::Cancelled) {
            break;
        }
    }

    let mut summary = summarize_batch_completion(
        plan.batch_output,
        plan.schema.is_some(),
        item_finishes,
        item_usages,
        item_jsons,
    );
    // A template writes what the model thought before its calls again beside what they return.
    for (item, called) in summary.items.iter_mut().zip(item_calls) {
        if let Some((calls, thought)) = called {
            item["calls"] = json!(calls);
            item["thinking"] = json!(thought.trim());
        }
    }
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
    req.set_output_meta("arch", json!(arch_id));
    req.set_output_meta("backend", json!("strassen-llm"));
    req.set_output_meta("usage", summary.usage);
    Ok(texts)
}

/// Resolve the active [`LlmResolvedPlan`] (preferring zero-JSON `req.prepared::<LlmResolvedPlan>()`
/// or constructing it on a direct call) and execute a batched [`TextBatchOutput`]
/// entrypoint (`ask`, batch `caption`).
pub async fn run_llm_batch_entrypoint(
    req: &mut Request<'_>,
    fallback: impl FnOnce() -> strassen::prelude::Result<LlmResolvedPlan>,
) -> strassen::prelude::Result<TextBatchOutput> {
    let texts = if let Some(plan) = req.prepared::<LlmResolvedPlan>() {
        run_llm_plan(req, &plan).await?
    } else {
        let plan = fallback()?;
        run_llm_plan(req, &plan).await?
    };
    Ok(TextBatchOutput { texts })
}

/// Resolve the active [`LlmResolvedPlan`] and execute a single-text [`TextOutput`] entrypoint
/// (`write`, single-turn `caption`).
pub async fn run_llm_text_entrypoint(
    req: &mut Request<'_>,
    fallback: impl FnOnce() -> strassen::prelude::Result<LlmResolvedPlan>,
) -> strassen::prelude::Result<TextOutput> {
    let mut texts = if let Some(plan) = req.prepared::<LlmResolvedPlan>() {
        run_llm_plan(req, &plan).await?
    } else {
        let plan = fallback()?;
        run_llm_plan(req, &plan).await?
    };
    Ok(TextOutput {
        text: texts.pop().unwrap_or_default(),
    })
}

// ============================================================================
// Pure Preparation, Media Staging & Declarative LLM Package Builder
// ============================================================================

/// Parse an optional wire `draft_policy` (`"auto"`, `"off"`, or `"force:1..16"`), defaulting to
/// [`DraftPolicy::Auto`].
pub(crate) fn parse_draft_policy(raw: Option<&str>) -> std::result::Result<DraftPolicy, ModelError> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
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

/// The longest edge at which a chat's model sees a clip.
const CHAT_CLIP_EDGE: u32 = 640;

/// Optional per-request video frame sampling constraints forwarded to video staging.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct VideoSamplingParams {
    pub fps: Option<f64>,
    pub min_frames: Option<usize>,
    pub max_frames: Option<usize>,
    pub max_edge: Option<u32>,
    pub video_end: Option<f64>,
}

type Planned<T> = std::result::Result<T, ModelError>;

/// Collects staged image/video registrations as a request's messages and prompts reference them.
struct LlmStaging<'a> {
    staged: Option<&'a StagedInputs>,
    is_staged: bool,
    video: VideoSamplingParams,
    images: Vec<StagedMediaRegistration>,
    videos: Vec<StagedVideoRegistration>,
}

impl<'a> LlmStaging<'a> {
    fn new(staged: Option<&'a StagedInputs>, is_staged: bool, video: VideoSamplingParams) -> Self {
        Self {
            staged,
            is_staged,
            video,
            images: Vec::new(),
            videos: Vec::new(),
        }
    }

    fn record_resolved(
        &mut self,
        media: &StagedMedia,
        field: &str,
        artifact_id: String,
    ) -> Planned<PlanPart> {
        let resolved = media.resolved().ok_or_else(|| {
            ModelError::InvalidInput(format!("staged media `{field}` did not resolve"))
        })?;
        let path = resolved
            .path()
            .ok_or_else(|| {
                ModelError::InvalidInput(format!("staged media `{field}` has no local file path"))
            })?
            .to_path_buf();
        if resolved.kind == MediaKind::Video {
            self.videos.push(StagedVideoRegistration {
                artifact_id: artifact_id.clone(),
                path,
                fps: self.video.fps,
                min_frames: self.video.min_frames,
                max_frames: self.video.max_frames,
                max_edge: self.video.max_edge,
                video_end: self.video.video_end,
            });
            Ok(PlanPart::Video {
                artifact_id,
                fps: self.video.fps,
            })
        } else {
            self.images.push(StagedMediaRegistration {
                artifact_id: artifact_id.clone(),
                path,
                media_type: resolved.media_type.clone(),
            });
            Ok(PlanPart::Image { artifact_id })
        }
    }

    /// Register a borrowed [`StagedMedia`]: a typed field's, which `TypedEntrypointPackage` resolved in
    /// place when `is_staged == true`, or one resolved here (a prompt inside `messages`).
    fn register_borrowed(
        &mut self,
        media: &StagedMedia,
        field: &str,
        expected_kind: Option<MediaKind>,
    ) -> Planned<PlanPart> {
        let artifact_id = format!("llm:{field}");
        if media.is_resolved() || (self.is_staged && self.staged.is_none()) {
            return self.record_resolved(media, field, artifact_id);
        }
        if let Some(staged) = self.staged {
            let mut owned = media.clone();
            match expected_kind {
                Some(k) => owned.resolve(field, k, staged)?,
                None => {
                    owned.resolve_any_of(field, &[MediaKind::Image, MediaKind::Video], staged)?
                }
            };
            return self.record_resolved(&owned, field, artifact_id);
        }
        media.validate_ref(field)?;
        let kind = expected_kind.or(media.kind()).unwrap_or(MediaKind::Image);
        Ok(match kind {
            MediaKind::Video => PlanPart::Video {
                artifact_id,
                fps: self.video.fps,
            },
            _ => PlanPart::Image { artifact_id },
        })
    }

    /// Resolve and register a freshly parsed wire [`StagedMedia`] (used inside dynamic `prompts`
    /// and `messages` JSON objects).
    fn register_wire(
        &mut self,
        media: &mut StagedMedia,
        field: &str,
        expected_kind: Option<MediaKind>,
    ) -> Planned<PlanPart> {
        let artifact_id = format!("llm:{field}");
        if let Some(staged) = self.staged {
            match expected_kind {
                Some(k) => media.resolve(field, k, staged)?,
                None => {
                    media.resolve_any_of(field, &[MediaKind::Image, MediaKind::Video], staged)?
                }
            };
            return self.record_resolved(media, field, artifact_id);
        }
        media.validate_ref(field)?;
        let kind = expected_kind.or(media.kind()).unwrap_or(MediaKind::Image);
        Ok(match kind {
            MediaKind::Video => PlanPart::Video {
                artifact_id,
                fps: self.video.fps,
            },
            _ => PlanPart::Image { artifact_id },
        })
    }

    /// Collect `item`'s `images` then `videos`, each named by its wire position (`messages.2.images.0`).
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
                parts.push(self.register_wire(&mut media, &field, Some(kind))?);
            }
        }
        Ok(parts)
    }
}

fn question(mut parts: Vec<PlanPart>, text: &str, field: &str) -> Planned<Vec<PlanPart>> {
    if !text.trim().is_empty() {
        parts = placed(parts, text);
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

/// `prompt` as its model reads it: every word as written, and each file right after the first mention of its name. One that isn't mentioned comes first.
fn prompt_input_parts(
    prompt: &PromptInput,
    name: &str,
    staging: &mut LlmStaging<'_>,
) -> Planned<Vec<PlanPart>> {
    let mut parts = Vec::new();
    let mut mentioned = Vec::new();
    // A file under two names is shown once, by the one that the words say first; the other says which it is.
    let at = |reference: &PromptReference| prompt.text.find(&format!("<{}>", reference.name)).unwrap_or(usize::MAX);
    let shown = |reference: &PromptReference| prompt.references.iter().filter(|other| other.media.id() == reference.media.id()).min_by_key(|other| at(other));
    for (i, reference) in prompt.references.iter().enumerate() {
        let field = format!("{name}.references[{i}]");
        if let Some(first) = shown(reference).filter(|first| !std::ptr::eq(*first, reference)) {
            let mention = format!("<{}>", reference.name);
            if let Some(at) = prompt.text.find(&mention).filter(|_| first.name != reference.name) {
                mentioned.push((at, at + mention.len(), PlanPart::Text { text: format!(" (the same as <{}>)", first.name) }));
            }
            continue;
        }
        let file = staging.register_borrowed(&reference.media, &field, None)?;
        let mention = format!("<{}>", reference.name);
        match prompt.text.find(&mention) {
            Some(at) => mentioned.push((at, at + mention.len(), file)),
            None => parts.push(file),
        }
    }
    if mentioned.is_empty() {
        return question(parts, &prompt.text, name);
    }
    mentioned.sort_by_key(|&(at, ..)| at);
    let mut asks = false;
    let mut from = 0;
    for (at, end, file) in mentioned {
        asks |= !prompt.text.get(from..at).unwrap_or("").trim().is_empty();
        if let Some(words) = prompt.text.get(from..end).filter(|words| !words.is_empty()) {
            parts.push(PlanPart::Text {
                text: words.to_owned(),
            });
        }
        parts.push(file);
        from = from.max(end);
    }
    let rest = &prompt.text[from..];
    if !rest.trim().is_empty() {
        parts.push(PlanPart::Text {
            text: rest.to_owned(),
        });
    } else if !asks {
        // Names alone ask nothing.
        return question(parts, "", name);
    }
    Ok(parts)
}

/// The system turns of `messages`, and the conversation they open. A `user` turn whose `text` is a
/// prompt reads as that prompt did, so what the model kept of it is still what it was asked.
fn parse_conversation_messages(
    messages: &[Value],
    staging: &mut LlmStaging<'_>,
) -> Planned<(Vec<String>, Vec<PlanMessage>)> {
    let invalid =
        |at: usize, why: &str| ModelError::InvalidInput(format!("`messages[{at}]` {why}"));
    let mut system = Vec::new();
    let mut said = Vec::with_capacity(messages.len());
    for (at, message) in messages.iter().enumerate() {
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
        let field = format!("messages.{at}.text");
        let said_text = message.get("text").filter(|text| !text.is_null());
        let prompt = said_text.map_or_else(
            || Ok(PromptInput::from_text("")),
            |text| PromptInput::from_wire_value(&field, text.clone()),
        )?;
        let has_files = !parts.is_empty() || !prompt.references.is_empty();
        let role = match message.get("role").and_then(Value::as_str).unwrap_or("") {
            "user" => PlanRole::User,
            role @ ("system" | "assistant") if has_files => {
                return Err(invalid(
                    at,
                    &format!("is a `{role}` turn: only a `user` or `tool` turn takes files"),
                ));
            }
            "assistant" => PlanRole::Assistant,
            "tool" => PlanRole::Tool,
            "system" => {
                system.push(prompt.text);
                continue;
            }
            other => {
                return Err(invalid(
                    at,
                    &format!("has role {other:?}: use `system`, `user`, `assistant` or `tool`"),
                ));
            }
        };
        if role == PlanRole::User && !has_files && prompt.text.trim().is_empty() {
            return Err(invalid(at, "says nothing: give it `text` or a file"));
        }
        let calls: Vec<PlanCall> = match message.get("calls") {
            None | Some(Value::Null) => Vec::new(),
            Some(calls) => serde_json::from_value(calls.clone())
                .map_err(|e| invalid(at, &format!("has `calls` that can't be read: {e}")))?,
        };
        if role != PlanRole::Assistant && !calls.is_empty() {
            return Err(invalid(at, "has `calls`: only an `assistant` turn makes them"));
        }
        let call = words("call");
        let called = || {
            let made = said.iter().rev().find(|before: &&PlanMessage| before.role != PlanRole::Tool);
            made.is_some_and(|made| made.calls.iter().any(|one| one.id == call))
        };
        if role == PlanRole::Tool && !called() {
            return Err(invalid(
                at,
                &format!("is what the call {call:?} returned, but the `assistant` turn before it made no such call"),
            ));
        }
        if prompt.references.is_empty() {
            parts.push(PlanPart::Text { text: prompt.text });
        } else {
            parts.extend(prompt_input_parts(&prompt, &field, staging)?);
        }
        said.push(PlanMessage {
            role,
            thinking: words("thinking"),
            parts,
            calls,
            call,
        });
    }
    Ok((system, said))
}

/// `system` and then the system turns of a conversation, as the one system turn a model reads.
fn whole_system(system: String, said: Vec<String>) -> String {
    std::iter::once(system)
        .chain(said)
        .filter(|s| !s.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

#[allow(clippy::too_many_arguments)]
fn build_conversations(
    prompt: &str,
    images: &[StagedMedia],
    videos: &[StagedMedia],
    prompts: &[Value],
    messages: &[Value],
    system: &mut String,
    staging: &mut LlmStaging<'_>,
) -> Planned<Vec<Vec<PlanMessage>>> {
    let one = !prompt.trim().is_empty() || !images.is_empty() || !videos.is_empty();
    if usize::from(one) + usize::from(!prompts.is_empty()) + usize::from(!messages.is_empty()) > 1 {
        return Err(ModelError::InvalidInput(
            "give `messages`, `prompts`, or one `prompt` with its `images` and `videos`, not several of them".into(),
        ));
    }
    if !messages.is_empty() {
        let (said, conversation) = parse_conversation_messages(messages, staging)?;
        if conversation
            .last()
            .is_none_or(|last| last.role == PlanRole::Assistant)
        {
            return Err(ModelError::InvalidInput(
                "`messages` must end with a `user` turn, or with what the calls before it returned".into(),
            ));
        }
        *system = whole_system(std::mem::take(system), said);
        return Ok(vec![conversation]);
    }
    if !prompts.is_empty() {
        return prompts
            .iter()
            .enumerate()
            .map(|(i, item)| {
                let field = format!("prompts.{i}");
                let item = item.as_object().ok_or_else(|| {
                    ModelError::InvalidInput(format!("`{field}` must be an object"))
                })?;
                let text = item.get("text").and_then(Value::as_str).unwrap_or("");
                let files = staging.files_of(item, &field)?;
                Ok(user_message(question(files, text, &field)?))
            })
            .collect();
    }
    let mut files = Vec::with_capacity(images.len() + videos.len());
    for (name, kind, list) in [
        ("images", MediaKind::Image, images),
        ("videos", MediaKind::Video, videos),
    ] {
        for (i, media) in list.iter().enumerate() {
            files.push(staging.register_borrowed(media, &format!("{name}.{i}"), Some(kind))?);
        }
    }
    Ok(vec![user_message(question(files, prompt, "prompt")?)])
}

fn parse_tools(tools: Option<&Value>) -> Planned<Option<Tools>> {
    let Some(tools) = tools.filter(|tools| !tools.is_null()) else {
        return Ok(None);
    };
    let tools: Tools = serde_json::from_value(tools.clone())
        .map_err(|e| ModelError::InvalidInput(format!("`tools` can't be read: {e}")))?;
    Ok((!tools.functions.is_empty()).then_some(tools))
}

fn clamp_max_tokens(asked: Option<i64>) -> u32 {
    asked.map_or(DEFAULT_MAX_TOKENS, |n| {
        n.clamp(1, i64::from(DEFAULT_MAX_TOKENS)) as u32
    })
}

/// Borrowed view of an `ask`-style or batched `caption`-style LLM input struct.
pub struct LlmAskRequest<'a> {
    pub prompt: &'a str,
    pub images: &'a [StagedMedia],
    pub videos: &'a [StagedMedia],
    pub prompts: &'a [Value],
    pub messages: &'a [Value],
    pub system: &'a str,
    pub thinking: bool,
    pub reasoning_effort: Option<&'a str>,
    pub max_tokens: Option<i64>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub seed: Option<u64>,
    pub presence_penalty: Option<f64>,
    pub stop: &'a [String],
    pub video: VideoSamplingParams,
    pub schema: Option<&'a Value>,
    /// The functions the model may call: a [`Tools`].
    pub tools: Option<&'a Value>,
    pub draft_policy: Option<&'a str>,
    pub batch_output: bool,
}

/// Borrowed view of a `PromptInput`-based LLM input struct (`write`, single-output `caption`): one
/// question, after the conversation in `messages`.
pub struct LlmPromptTurnRequest<'a> {
    pub prompt: &'a PromptInput,
    pub messages: &'a [Value],
    pub system: &'a str,
    pub thinking: bool,
    pub reasoning_effort: Option<&'a str>,
    pub max_tokens: Option<i64>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub seed: Option<u64>,
    pub presence_penalty: Option<f64>,
    pub schema: Option<&'a Value>,
    /// The functions the model may call: a [`Tools`].
    pub tools: Option<&'a Value>,
    pub draft_policy: Option<&'a str>,
}

/// Build an [`LlmResolvedPlan`] + staged media registrations from an [`LlmAskRequest`].
pub fn build_llm_ask_plan(
    req: &LlmAskRequest<'_>,
    staged: Option<&StagedInputs>,
    is_staged: bool,
) -> Planned<(
    LlmResolvedPlan,
    Vec<StagedMediaRegistration>,
    Vec<StagedVideoRegistration>,
)> {
    let mut staging = LlmStaging::new(staged, is_staged, req.video);
    let mut system = req.system.to_owned();
    let conversations = build_conversations(
        req.prompt,
        req.images,
        req.videos,
        req.prompts,
        req.messages,
        &mut system,
        &mut staging,
    )?;
    let plan = LlmResolvedPlan {
        system,
        conversations,
        batch_output: req.batch_output,
        thinking: req.thinking,
        reasoning_effort: req.reasoning_effort.map(str::to_owned),
        max_tokens: clamp_max_tokens(req.max_tokens),
        temperature: req.temperature.map(|v| v as f32),
        top_p: req.top_p.map(|v| v as f32),
        top_k: req.top_k.map(|v| v.max(0) as u32),
        presence_penalty: req.presence_penalty.map(|v| v as f32),
        seed: req.seed.unwrap_or(0),
        stop: req.stop.to_vec(),
        schema: req.schema.cloned(),
        tools: parse_tools(req.tools)?,
        draft_policy: parse_draft_policy(req.draft_policy)?,
    };
    Ok((plan, staging.images, staging.videos))
}

/// Build an [`LlmResolvedPlan`] + staged media registrations from an [`LlmPromptTurnRequest`].
pub fn build_llm_prompt_turn_plan(
    req: &LlmPromptTurnRequest<'_>,
    staged: Option<&StagedInputs>,
    is_staged: bool,
) -> Planned<(
    LlmResolvedPlan,
    Vec<StagedMediaRegistration>,
    Vec<StagedVideoRegistration>,
)> {
    // A chat may look at many clips: at 640 pixels 15 seconds are some 3,000 tokens, at 1344 some 15,000.
    let mut staging = LlmStaging::new(staged, is_staged, VideoSamplingParams { max_edge: Some(CHAT_CLIP_EDGE), ..Default::default() });
    let (said, mut turns) = parse_conversation_messages(req.messages, &mut staging)?;
    let returned = turns.last().is_some_and(|last| last.role == PlanRole::Tool);
    if !returned || !req.prompt.text.trim().is_empty() || !req.prompt.references.is_empty() {
        turns.extend(user_message(prompt_input_parts(
            req.prompt,
            "prompt",
            &mut staging,
        )?));
    }
    let plan = LlmResolvedPlan {
        system: whole_system(req.system.to_owned(), said),
        conversations: vec![turns],
        batch_output: false,
        thinking: req.thinking,
        reasoning_effort: req.reasoning_effort.map(str::to_owned),
        max_tokens: clamp_max_tokens(req.max_tokens),
        temperature: req.temperature.map(|v| v as f32),
        top_p: req.top_p.map(|v| v as f32),
        top_k: req.top_k.map(|v| v.max(0) as u32),
        presence_penalty: req.presence_penalty.map(|v| v as f32),
        seed: req.seed.unwrap_or(0),
        stop: Vec::new(),
        schema: req.schema.cloned(),
        tools: parse_tools(req.tools)?,
        draft_policy: parse_draft_policy(req.draft_policy)?,
    };
    Ok((plan, staging.images, staging.videos))
}

/// Build [`EntrypointPrepareHints`] from a resolved [`LlmResolvedPlan`] and staged media lists,
/// attaching the typed plan via `hints.set_prepared_state(plan)` (zero JSON round-trip).
pub(crate) fn finalize_llm_hints(
    ctx: &TypedPrepareCtx<'_>,
    plan: LlmResolvedPlan,
    staged_images: Vec<StagedMediaRegistration>,
    staged_videos: Vec<StagedVideoRegistration>,
    max_edge: Option<u32>,
) -> EntrypointPrepareHints {
    let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint);
    hints.target_package = Some(ctx.target_package);
    hints.steps_hint = plan.max_tokens.max(1) as usize;
    hints.staged_image_max_edge = max_edge;
    hints.staged_media = staged_images;
    hints.staged_videos = staged_videos;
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
    hints.set_prepared_state(plan);
    hints
}

/// Typed prepare helper for `ask` / batch-`caption` entrypoints registered on [`llm_package`].
pub fn prepare_llm_ask_hints(
    req: &LlmAskRequest<'_>,
    ctx: &TypedPrepareCtx<'_>,
) -> Planned<EntrypointPrepareHints> {
    let (plan, images, videos) = build_llm_ask_plan(req, ctx.staged, ctx.is_staged)?;
    Ok(finalize_llm_hints(
        ctx,
        plan,
        images,
        videos,
        req.video.max_edge,
    ))
}

/// Typed prepare helper for `PromptInput`-based `write` / single-`caption` entrypoints registered
/// on [`llm_package`].
pub fn prepare_llm_prompt_turn_hints(
    req: &LlmPromptTurnRequest<'_>,
    ctx: &TypedPrepareCtx<'_>,
) -> Planned<EntrypointPrepareHints> {
    let (plan, images, videos) = build_llm_prompt_turn_plan(req, ctx.staged, ctx.is_staged)?;
    Ok(finalize_llm_hints(ctx, plan, images, videos, None))
}

/// Validate a native LLM checkpoint header before weight loading (zero weight I/O), failing closed
/// with [`ModelError::LlmUnavailable`] for unsupported architectures and rejecting encode-only
/// checkpoints loudly.
pub(crate) fn validate_llm_before_load(
    _hints: &EntrypointPrepareHints,
    weights: &WeightSlots,
) -> Planned<()> {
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

/// Build the standard declarative [`EntrypointMountPlan`] for a concurrent native LLM package.
pub(crate) fn build_llm_mount_plan(
    _weights: &WeightSlots,
    _hints: &EntrypointPrepareHints,
) -> Planned<EntrypointMountPlan> {
    Ok(EntrypointMountPlan {
        default_slot: DEFAULT_LLM_MODEL_SLOT.to_owned(),
        slots: vec![EntrypointSlotMount {
            slot_name: DEFAULT_LLM_MODEL_SLOT.to_owned(),
            weight_slot: DEFAULT_LLM_MODEL_SLOT.to_owned(),
            fallback_weight_slots: vec!["primary".to_owned(), "transformer".to_owned()],
            required: true,
            kind: SlotMountKind::NativeLlm,
        }],
        extra_slot_configs: BTreeMap::new(),
        extra_resources: BTreeMap::new(),
        declared_roles: vec![DEFAULT_LLM_MODEL_SLOT.to_owned()],
        warm_key: None,
        primary_quant_slot: None,
        text_encode_template: None,
        concurrent_llm_worker: true,
    })
}

/// Declarative builder for a standalone native LLM [`TypedEntrypointPackage`]: wires strict
/// catalog wire decoding ([`BoundaryWirePolicy::strict`]), [`validate_llm_before_load`], and
/// [`build_llm_mount_plan`] so each model package only attaches its concrete `#[entrypoint]`
/// registrations (`ask`, `caption`, `write`).
pub fn llm_package(spec: &'static ModelSpec) -> TypedEntrypointPackage {
    TypedEntrypointPackage::new(spec)
        .with_wire_policy(BoundaryWirePolicy::strict())
        .with_mount_plan(build_llm_mount_plan)
        .with_validate_before_load(validate_llm_before_load)
}

#[cfg(test)]
#[allow(dead_code)]
mod tests {
    use std::path::PathBuf;

    use cozy_plugin_spec::{
        OutputKind, PromptingSpec, ResolvedStagedMedia, RuntimeKind, entrypoint_spec,
    };

    use super::*;
    use crate::entrypoint_pkg::PrepareMeta;

    #[derive(Debug, PartialEq, ModelInputs)]
    #[cozy(
        entrypoint = "ask",
        summary = "Test LLM ask",
        retired("instructions" => "The `instructions` field is retired; use `prompt` instead.")
    )]
    struct TestAskInput {
        #[cozy(default = "")]
        prompt: String,
        #[cozy(staged_media(image), default)]
        images: Vec<StagedMedia>,
        #[cozy(staged_media(video), default)]
        videos: Vec<StagedMedia>,
        #[cozy(default)]
        prompts: Vec<Value>,
        #[cozy(default)]
        messages: Vec<Value>,
        #[cozy(default = "")]
        system: String,
        #[cozy(default = false)]
        thinking: bool,
        reasoning_effort: Option<String>,
        max_tokens: Option<i64>,
        temperature: Option<f64>,
        top_p: Option<f64>,
        top_k: Option<i64>,
        seed: Option<u64>,
        presence_penalty: Option<f64>,
        #[cozy(default)]
        stop: Vec<String>,
        schema: Option<Value>,
        tools: Option<Value>,
        draft_policy: Option<String>,
    }

    #[derive(Debug, PartialEq, ModelInputs)]
    #[cozy(entrypoint = "write", summary = "Test LLM write")]
    struct TestWriteInput {
        #[cozy(staged_media(image, video), default)]
        prompt: PromptInput,
        #[cozy(default)]
        messages: Vec<Value>,
        #[cozy(default = false)]
        thinking: bool,
        #[cozy(default = "")]
        system: String,
        max_tokens: Option<i64>,
        temperature: Option<f64>,
        top_p: Option<f64>,
        presence_penalty: Option<f64>,
        seed: Option<u64>,
        draft_policy: Option<String>,
    }

    #[entrypoint(package = "_/test-llm")]
    async fn ask(req: &mut Request<'_>, input: TestAskInput) -> Result<TextBatchOutput> {
        run_llm_batch_entrypoint(req, || {
            build_llm_ask_plan(&test_ask_req(&input), None, false)
                .map(|(plan, _, _)| plan)
                .map_err(|e| AuthorError::InvalidOp {
                    op: "test_llm::ask".into(),
                    detail: e.to_string(),
                })
        })
        .await
    }

    #[entrypoint(package = "_/test-llm")]
    async fn write(req: &mut Request<'_>, input: TestWriteInput) -> Result<TextOutput> {
        run_llm_text_entrypoint(req, || {
            build_llm_prompt_turn_plan(&test_write_req(&input), None, false)
                .map(|(plan, _, _)| plan)
                .map_err(|e| AuthorError::InvalidOp {
                    op: "test_llm::write".into(),
                    detail: e.to_string(),
                })
        })
        .await
    }

    fn test_ask_req(i: &TestAskInput) -> LlmAskRequest<'_> {
        LlmAskRequest {
            prompt: &i.prompt,
            images: &i.images,
            videos: &i.videos,
            prompts: &i.prompts,
            messages: &i.messages,
            system: &i.system,
            thinking: i.thinking,
            reasoning_effort: i.reasoning_effort.as_deref(),
            max_tokens: i.max_tokens,
            temperature: i.temperature,
            top_p: i.top_p,
            top_k: i.top_k,
            seed: i.seed,
            presence_penalty: i.presence_penalty,
            stop: &i.stop,
            video: VideoSamplingParams::default(),
            schema: i.schema.as_ref(),
            tools: i.tools.as_ref(),
            draft_policy: i.draft_policy.as_deref(),
            batch_output: true,
        }
    }

    fn test_write_req(i: &TestWriteInput) -> LlmPromptTurnRequest<'_> {
        LlmPromptTurnRequest {
            prompt: &i.prompt,
            messages: &i.messages,
            schema: None,
            tools: None,
            system: &i.system,
            thinking: i.thinking,
            reasoning_effort: None,
            max_tokens: i.max_tokens,
            temperature: i.temperature,
            top_p: i.top_p,
            top_k: None,
            seed: i.seed,
            presence_penalty: i.presence_penalty,
            draft_policy: i.draft_policy.as_deref(),
        }
    }

    const TEST_EPS: &[cozy_plugin_spec::EntrypointSpec] = &[
        entrypoint_spec::<TestAskInput>(OutputKind::Text),
        entrypoint_spec::<TestWriteInput>(OutputKind::Text),
    ];

    const TEST_SPEC: ModelSpec = ModelSpec {
        id: "_/test-llm",
        aliases: &[],
        title: "Test LLM",
        summary: "Model-agnostic LLM entrypoint test fixture",
        runtime: RuntimeKind::NativeLlm,
        family: "llm",
        application: "test_llm:app",
        entrypoints: TEST_EPS,
        slots: &[],
        parallel_degrees: &[1],
        canvas: None,
        prompting: PromptingSpec::NONE,
        prompt_guide: None,
        recipes: &[],
        retired_fields: &[cozy_plugin_spec::RetiredFieldSpec {
            name: "instructions",
            reason: "The `instructions` field is retired; use `prompt` instead.",
        }],
        capabilities: cozy_plugin_spec::EntrypointCapabilities::MULTIPLEXED_LLM,
    };

    fn test_pkg() -> TypedEntrypointPackage {
        llm_package(&TEST_SPEC)
            .with_entrypoint(&ASK_REGISTRATION, |i: &TestAskInput, ctx| {
                prepare_llm_ask_hints(&test_ask_req(i), ctx)
            })
            .with_entrypoint(&WRITE_REGISTRATION, |i: &TestWriteInput, ctx| {
                prepare_llm_prompt_turn_hints(&test_write_req(i), ctx)
            })
    }

    #[test]
    fn mixed_batch_completion_preserves_per_item_finish_usage_and_json_alignment() {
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
            Some(vec![Value::Null, json!({"city": "Tokyo"})])
        );
        assert_eq!(s2.items[0]["json"], Value::Null);
        assert_eq!(s2.items[1]["json"], json!({"city": "Tokyo"}));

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

    #[test]
    fn write_puts_each_file_after_its_name_in_the_prompt() {
        let pkg = test_pkg();
        let staged = ["a", "b", "c"]
            .iter()
            .fold(StagedInputs::new(), |staged, name| {
                staged.with(ResolvedStagedMedia::from_path(
                    *name,
                    MediaKind::Image,
                    PathBuf::from(format!("{name}.png")),
                ))
            });
        let read = |text: &str, names: &[&str]| -> Vec<String> {
            let references: Vec<Value> = names
                .iter()
                .map(|n| json!({ "name": n, "file": n.split('=').next_back() }))
                .collect();
            let hints = pkg
                .prepare_invocation(
                    "write",
                    json!({ "prompt": { "text": text, "references": references } }),
                    &PrepareMeta::default(),
                    Some(&staged),
                )
                .unwrap();
            let plan = hints.prepared_state::<LlmResolvedPlan>().unwrap();
            plan.conversations[0][0]
                .parts
                .iter()
                .map(|part| match part {
                    PlanPart::Text { text } => text.clone(),
                    PlanPart::Image { artifact_id } | PlanPart::Video { artifact_id, .. } => hints
                        .staged_media
                        .iter()
                        .find(|m| m.artifact_id == *artifact_id)
                        .unwrap()
                        .path
                        .display()
                        .to_string(),
                })
                .collect()
        };
        assert_eq!(
            read("Compare <b> with <a>", &["a", "b"]),
            ["Compare <b>", "b.png", " with <a>", "a.png"]
        );
        assert_eq!(
            read("Compare <a> with <b>", &["a", "b"]),
            ["Compare <a>", "a.png", " with <b>", "b.png"]
        );
        assert_eq!(
            read("Compare <b> with <a> and <b> again", &["a", "b"]),
            ["Compare <b>", "b.png", " with <a>", "a.png", " and <b> again"]
        );
        assert_eq!(
            read("Compare <b> with <a>", &["a", "b", "c"]),
            ["c.png", "Compare <b>", "b.png", " with <a>", "a.png"]
        );
        assert_eq!(
            read("<a> <b>", &["a", "b"]),
            ["<a>", "a.png", " <b>", "b.png", DEFAULT_CAPTION_PROMPT]
        );
        assert_eq!(
            read("", &["a", "b"]),
            ["a.png", "b.png", DEFAULT_CAPTION_PROMPT]
        );
        // A file under two names is shown once.
        assert_eq!(
            read("Is <a> like <copy=a>?", &["copy=a", "a"]),
            ["Is <a>", "a.png", " like <copy=a>", " (the same as <a>)", "?"]
        );
        assert_eq!(read("Look at <a>.", &["copy=a", "a"]), ["Look at <a>", "a.png", "."]);
    }

    #[test]
    fn media_marker_placement_and_prompt_formatter_hook_handle_edge_cases() {
        let img = |id: &str| PlanPart::Image {
            artifact_id: id.into(),
        };
        let txt = |s: &str| PlanPart::Text { text: s.into() };

        assert_eq!(
            placed(
                vec![img("a"), img("b")],
                "<Picture 1>: <__media__><Picture 2>: <__media__>Edit"
            ),
            vec![
                txt("<Picture 1>: "),
                img("a"),
                txt("<Picture 2>: "),
                img("b"),
                txt("Edit")
            ]
        );
        assert_eq!(
            placed(
                vec![img("a")],
                "<Picture 1>: <__media__><Picture 2>: <__media__>Edit"
            ),
            vec![
                txt("<Picture 1>: "),
                img("a"),
                txt("<Picture 2>: <__media__>Edit")
            ]
        );
        assert_eq!(
            placed(vec![img("a"), img("b")], "Describe this"),
            vec![img("a"), img("b"), txt("Describe this")]
        );
        assert_eq!(
            placed(Vec::new(), "Literal <__media__> question"),
            vec![txt("Literal <__media__> question")]
        );

        struct MockFormatter;
        impl CheckpointTurnFormatter for MockFormatter {
            fn format_turn(&self, text: &str, media_sizes: &[(u32, u32)]) -> (String, String) {
                (
                    "Mock System".into(),
                    format!("Refs({}) <__media__> :: {text}", media_sizes.len()),
                )
            }
        }
        let conv = user_message(vec![img("img0"), txt("red barn")]);
        let (sys, asked) = opened("", Some("Fallback"), Some(&MockFormatter), &conv, |_| {
            Ok((1024, 576))
        })
        .unwrap();
        assert_eq!(sys, "Mock System");
        assert_eq!(
            asked[0].parts,
            vec![txt("Refs(1) "), img("img0"), txt(" :: red barn")]
        );

        // Going on, its first question is read as it was asked.
        let mut going_on = conv.clone();
        going_on.push(PlanMessage {
            role: PlanRole::Assistant,
            thinking: String::new(),
            parts: vec![txt("A barn.")],
            calls: Vec::new(),
            call: String::new(),
        });
        going_on.extend(user_message(vec![txt("make it night")]));
        let (sys, read) = opened("", None, Some(&MockFormatter), &going_on, |_| {
            Ok((1024, 576))
        })
        .unwrap();
        assert_eq!(sys, "Mock System");
        assert_eq!(read[0], asked[0]);
        assert_eq!(read[1..], going_on[1..]);

        // Explicit system overrides both checkpoint formatter and default_system_prompt.
        let (sys2, asked2) = opened(
            "Caller System",
            Some("Fallback"),
            Some(&MockFormatter),
            &conv,
            |_| Ok((1024, 576)),
        )
        .unwrap();
        assert_eq!(sys2, "Caller System");
        assert_eq!(asked2.as_ref(), conv.as_slice());

        // Without formatter, empty system inherits default_system_prompt.
        let (sys3, _) = opened("", Some("Fallback"), None, &conv, |_| Ok((0, 0))).unwrap();
        assert_eq!(sys3, "Fallback");
    }

    /// A question answered in JSON is said again as it was asked, its schema with it.
    #[test]
    fn a_schema_goes_with_each_question_asked_with_it() {
        let user = |text| Said::User(vec![UserPart::Text(text)]);
        let answer = |text: &str| Said::Assistant(vec![Part::Text(text.to_owned())]);
        let mut said = [
            user("Hi"),
            answer("Hello."),
            user("One fox"),
            answer("{\"foxes\": 1}"),
            user("Another"),
            answer("{\"fox"),
            user("Again"),
        ];
        held_to(&mut said, "FORM");
        let asked = |said: &[Said<'_>]| -> Vec<usize> {
            let parts = said.iter().filter_map(|said| match said {
                Said::User(parts) => Some(parts.len()),
                _ => None,
            });
            parts.collect()
        };
        assert_eq!(asked(&said), [1, 2, 2, 2]);
        let mut called = [user("Two foxes"), answer(""), Said::Tool("a", vec![UserPart::Text("2")])];
        held_to(&mut called, "FORM");
        assert_eq!(asked(&called), [2]);
    }

    #[test]
    fn a_conversation_goes_on_with_what_calls_returned() {
        let pkg = test_pkg();
        let prepare = |op: &str, input: Value| pkg.prepare_invocation(op, input, &PrepareMeta::default(), None);
        let calls = json!([{ "id": "a", "name": "now", "arguments": "{}" }]);
        let messages = json!([
            { "role": "user", "text": "What time is it?" },
            { "role": "assistant", "calls": calls },
            { "role": "tool", "call": "a", "text": "12:00" }
        ]);
        let tools = json!({ "functions": [{ "name": "now" }], "choice": "none" });
        let hints = prepare("ask", json!({ "messages": messages, "tools": tools })).unwrap();
        let plan = hints.prepared_state::<LlmResolvedPlan>().unwrap();
        let tools = plan.tools.as_ref().unwrap();
        assert_eq!((tools.functions[0].name.as_str(), tools.choice, tools.parallel), ("now", ToolChoice::None, true));
        let turns = &plan.conversations[0];
        assert_eq!((turns[1].calls[0].name.as_str(), turns[2].role, turns[2].call.as_str()), ("now", PlanRole::Tool, "a"));

        // A prompt may say nothing after them, but not after an answer.
        let hints = prepare("write", json!({ "messages": messages })).unwrap();
        assert_eq!(hints.prepared_state::<LlmResolvedPlan>().unwrap().conversations[0].len(), 3);
        assert!(prepare("write", json!({ "messages": messages.as_array().unwrap()[..2] })).is_err());

        for (refused, why) in [
            (json!([{ "role": "user", "text": "Hi" }, { "role": "tool", "call": "a", "text": "1" }]), "made no such call"),
            (json!([{ "role": "user", "text": "Hi", "calls": calls }]), "only an `assistant` turn"),
            (json!([{ "role": "user", "text": "Hi" }, { "role": "assistant", "calls": calls }]), "must end with"),
        ] {
            let refusal = prepare("ask", json!({ "messages": refused })).unwrap_err().to_string();
            assert!(refusal.contains(why), "{refusal}");
        }
        assert!(prepare("ask", json!({ "prompt": "Hi", "tools": { "functions": [], "chioce": "auto" } })).is_err());
    }

    #[test]
    fn whole_conversations_draft_policy_and_retired_fields_validate_strictly() {
        let pkg = test_pkg();
        let meta = PrepareMeta::default();

        let staged = StagedInputs::new().with(ResolvedStagedMedia::from_path(
            "img0",
            MediaKind::Image,
            PathBuf::from("cat.png"),
        ));
        let hints = pkg
            .prepare_invocation(
                "ask",
                json!({
                    "system": "Be brief.",
                    "messages": [
                        { "role": "system", "text": "Use bullet points." },
                        { "role": "user", "text": "Hello", "images": ["img0"] },
                        { "role": "assistant", "text": "Hi!", "thinking": "A greeting." },
                        { "role": "user", "text": "Count to 3." }
                    ]
                }),
                &meta,
                Some(&staged),
            )
            .expect("whole conversation prepares cleanly");
        assert_eq!(
            hints.output_meta.text_output_field.as_deref(),
            Some("texts")
        );
        assert_eq!(hints.staged_media.len(), 1);
        assert_eq!(hints.staged_media[0].artifact_id, "llm:messages.1.images.0");
        let plan = hints.prepared_state::<LlmResolvedPlan>().unwrap();
        assert_eq!(plan.system, "Be brief.\n\nUse bullet points.");
        assert_eq!(plan.max_tokens, DEFAULT_MAX_TOKENS);
        assert_eq!(plan.temperature, None);
        assert_eq!(plan.draft_policy, DraftPolicy::Auto);
        assert_eq!(plan.conversations.len(), 1);
        assert_eq!(plan.conversations[0].len(), 3);
        assert_eq!(plan.conversations[0][1].role, PlanRole::Assistant);
        assert_eq!(plan.conversations[0][1].thinking, "A greeting.");

        // Files on assistant/system turns are refused loudly.
        let bad_media_role = pkg
            .prepare_invocation(
                "ask",
                json!({
                    "messages": [
                        { "role": "assistant", "text": "oops", "images": ["img0"] },
                        { "role": "user", "text": "hi" }
                    ]
                }),
                &meta,
                Some(&staged),
            )
            .unwrap_err();
        assert!(
            bad_media_role
                .to_string()
                .contains("only a `user` or `tool` turn takes files")
        );

        // Retired field refused loudly.
        let retired = pkg
            .prepare_invocation(
                "ask",
                json!({ "prompt": "Hi", "instructions": "old" }),
                &meta,
                None,
            )
            .unwrap_err();
        assert!(retired.to_string().contains("instructions"));

        // Draft policy parsing.
        assert_eq!(parse_draft_policy(None).unwrap(), DraftPolicy::Auto);
        assert_eq!(parse_draft_policy(Some("off")).unwrap(), DraftPolicy::Off);
        assert_eq!(parse_draft_policy(Some("auto")).unwrap(), DraftPolicy::Auto);
        assert_eq!(
            parse_draft_policy(Some("force:4")).unwrap(),
            DraftPolicy::Force(4)
        );
        for bad in ["force:0", "force:17", "bogus"] {
            assert!(parse_draft_policy(Some(bad)).is_err());
        }
    }
}
