//! Weightless composable prompt-enhancer package (`_/prompt-enhancer/enhance`, `cl-1496`).
//!
//! Runs with **0 GPU lease** (`accelerator: false`, `slots: []`) on CPU:
//! 1. Caps attached reference images at `1024 px` long edge via `strassen-media`.
//! 2. Resolves the target model's `PROMPT_GUIDE.md` (or caller-supplied `guide` /
//!    [`DEFAULT_FALLBACK_GUIDE`]) or official native rewriter config (`mode == "official"`).
//! 3. Invokes `_/qwen4/ask` (or `_/qwen3.5/ask` for official native upsamplers) via a standard
//!    Engine child call (`req.spawn(...)`).
//! 4. Sanitizes and validates output invariants (strips benign markdown wrappers, rejects
//!    truncated completions, `<tool_call>` leaks, chatter, or dropped media labels) and returns
//!    `{ prompt, rewriter, checkpoint, rewriter_label }`.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(unused_variables)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod divide;
pub mod image_cap;
pub mod official;
pub mod validate;

use std::collections::BTreeMap;
use std::path::PathBuf;

use api::canonical_prompt::{CanonicalMedia, CanonicalPrompt};
use api::param_inference::{
    Chosen, InferableParamSpec, Written, answer_schema, sanitize_param_value,
};
use cozy_model_catalog::models::{prompt_enhancer, qwen3_5, qwen4};
use cozy_plugin_spec::StagedInputs;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use strassen::author::OperationOutputKind;
use strassen::prelude::*;
use strassen_model::{
    EntrypointPrepareHints, Result as ModelResult, SPOOL_DIR_RESOURCE_KEY,
    STAGED_INPUTS_RESOURCE_KEY, TextBatchOutput, TypedEntrypointPackage, TypedPrepareCtx,
};

pub use image_cap::{CappedImage, ENHANCE_IMAGE_MAX_EDGE, SavedChildFile, cap_image_file};
pub use official::{
    DEFAULT_FALLBACK_GUIDE, NativeUnwrapResult, OfficialPlan, default_qwen4_checkpoint,
    format_official_prompts, resolve_guide, resolve_official_plan, split_target_model,
    unwrap_native_output, unwrap_native_output_structured,
};
pub use validate::{ValidationError, holds_notes, keeps_quoted, validate_enhanced_output};

/// Typed output returned by `_/prompt-enhancer/enhance`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnhanceOutput {
    pub prompt: String,
    pub rewriter: String,
    pub checkpoint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rewriter_label: Option<String>,
    /// The settings it chose, each `{value, said}`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, Chosen>,
    /// No rewrite could be used: `prompt` is the person's own, for the settings that were read from it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub as_written: bool,
}

impl WireSchema for EnhanceOutput {
    fn wire_schema_json() -> Value {
        json!({
            "kind": "record",
            "fields": [
                { "name": "prompt", "schema": String::wire_schema_json() },
                { "name": "rewriter", "schema": String::wire_schema_json() },
                { "name": "checkpoint", "schema": String::wire_schema_json() },
                { "name": "rewriter_label", "schema": Option::<String>::wire_schema_json() },
                {
                    "name": "params",
                    "schema": {
                        "optional": {
                            "kind": "map",
                            "key": String::wire_schema_json(),
                            "value": Value::wire_schema_json(),
                        },
                    },
                },
                { "name": "as_written", "schema": Option::<bool>::wire_schema_json() },
            ],
        })
    }

    fn wire_output_kind() -> OperationOutputKind {
        OperationOutputKind::Structured
    }

    fn wire_output_selector() -> Option<&'static str> {
        None
    }
}

/// Child `_/qwen4/ask` / `_/qwen3.5/ask` serving-envelope request encoded for `Engine::calls`.
#[derive(Clone, Debug, Serialize)]
struct ChildAskEnvelope {
    #[serde(rename = "__cozy_serving_envelope__")]
    envelope: bool,
    payload: Value,
    models: Value,
    #[serde(rename = "__cozy_saved__", skip_serializing_if = "Vec::is_empty")]
    saved: Vec<SavedChildFile>,
}

/// Child `_/qwen4/ask` / `_/qwen3.5/ask` wire response document (`{ texts, finish_reason }`).
#[derive(Clone, Debug, Default, Deserialize)]
struct ChildAskResponse {
    #[serde(default)]
    texts: Vec<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    finish_reason: Option<String>,
}

impl ChildAskResponse {
    fn raw_text(&self) -> &str {
        self.texts
            .first()
            .map(String::as_str)
            .or(self.text.as_deref())
            .unwrap_or_default()
    }
}

fn encode_child_ask(env: &ChildAskEnvelope) -> std::result::Result<String, String> {
    serde_json::to_string(env).map_err(|e| e.to_string())
}

fn no_output_selector() -> Option<&'static str> {
    None
}

fn compute_llm_ask_schema_hash<I: cozy_plugin_spec::ModelInputs>(package: &'static str) -> u64 {
    let probe_in = strassen::__private::PayloadSchemaProbe::<I>(std::marker::PhantomData);
    let probe_out =
        strassen::__private::OutputSchemaProbe::<TextBatchOutput>(std::marker::PhantomData);
    use strassen::__private::{
        ModelInputsPayloadSchema as _, WireSchemaOutputProbe as _,
    };
    let input_schema = (&probe_in).input_schema();
    let media_roles = (&probe_in).media_roles();
    let defaults = (&probe_in).defaults();
    let output_kind = (&probe_out).output_kind();
    let output_schema = (&probe_out).output_schema();
    let output_selector = (&probe_out).output_selector();
    strassen::__private::compute_wire_schema_hash(
        package,
        "ask",
        &input_schema,
        output_kind,
        &output_schema,
        output_selector,
        &media_roles,
        &defaults,
        &[],
    )
}

/// Exact wire-schema compatibility hash matching `qwen_lm::qwen4_ops::ASK`.
pub fn qwen4_ask_schema_hash() -> u64 {
    compute_llm_ask_schema_hash::<qwen4::AskInput>("_/qwen4")
}

/// Exact wire-schema compatibility hash matching `qwen_lm::qwen3_5_ops::ASK`.
pub fn qwen3_5_ask_schema_hash() -> u64 {
    compute_llm_ask_schema_hash::<qwen3_5::AskInput>("_/qwen3.5")
}

const QWEN4_ASK_OP: Operation<ChildAskEnvelope, ChildAskResponse> = Operation::__from_macro(
    "_/qwen4",
    "ask",
    qwen4_ask_schema_hash,
    encode_child_ask,
    no_output_selector,
);

const QWEN3_5_ASK_OP: Operation<ChildAskEnvelope, ChildAskResponse> = Operation::__from_macro(
    "_/qwen3.5",
    "ask",
    qwen3_5_ask_schema_hash,
    encode_child_ask,
    no_output_selector,
);

/// Prepared staged image paths extracted once at prepare/resolve time.
#[derive(Clone, Debug, Default)]
struct PreparedEnhance {
    /// Ordered `(digest, local_path)` pairs from explicit `input.images` and `input.media`.
    staged_paths: Vec<(String, PathBuf)>,
}

fn parse_canonical_media(raw_media: &[Value]) -> Vec<CanonicalMedia> {
    let mut out = Vec::with_capacity(raw_media.len());
    for (idx, item) in raw_media.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let slot = obj
            .get("slot")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| v > 0)
            .unwrap_or(idx + 1);
        let role = obj
            .get("role")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("reference")
            .to_owned();
        let kind = obj
            .get("kind")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("image")
            .to_owned();
        let label = obj
            .get("label")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let asset = obj
            .get("asset")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or_default()
            .to_owned();
        let description = obj
            .get("description")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        out.push(CanonicalMedia {
            slot,
            role,
            kind,
            label,
            asset,
            description,
        });
    }
    out
}

fn collect_ordered_image_digests(input: &prompt_enhancer::EnhanceInput, media: &[CanonicalMedia]) -> Vec<String> {
    if !input.images.is_empty() {
        return input
            .images
            .iter()
            .map(|img| {
                if let Some(resolved) = img.resolved()
                    && let Some(sha) = resolved.sha256.as_deref()
                {
                    return format!("sha256:{sha}");
                }
                img.id().to_owned()
            })
            .collect();
    }
    media
        .iter()
        .filter(|m| m.kind.eq_ignore_ascii_case("image") && !m.asset.trim().is_empty())
        .map(|m| m.asset.trim().to_owned())
        .collect()
}

fn prepare_enhance(
    input: &prompt_enhancer::EnhanceInput,
    ctx: &TypedPrepareCtx<'_>,
) -> ModelResult<EntrypointPrepareHints> {
    let mut staged_paths = Vec::new();
    for img in &input.images {
        if let Some(resolved) = img.resolved()
            && let Some(path) = resolved.path()
        {
            let digest = resolved
                .sha256
                .as_deref()
                .map(|h| format!("sha256:{h}"))
                .unwrap_or_else(|| img.id().to_owned());
            staged_paths.push((digest, path.to_path_buf()));
        }
    }
    if let Some(staged) = ctx.staged {
        for media in parse_canonical_media(&input.media) {
            if !media.kind.eq_ignore_ascii_case("image") || media.asset.is_empty() {
                continue;
            }
            if staged_paths.iter().any(|(d, _)| d == &media.asset) {
                continue;
            }
            if let Some(resolved) = staged.get(&media.asset)
                && let Some(path) = resolved.path()
            {
                staged_paths.push((media.asset, path.to_path_buf()));
            }
        }
    }
    Ok(EntrypointPrepareHints::typed("enhance")
        .with_prepared_state(PreparedEnhance { staged_paths }))
}

fn lookup_staged_path(
    digest: &str,
    prepared: Option<&PreparedEnhance>,
    host_staged: Option<&StagedInputs>,
) -> Option<PathBuf> {
    if let Some(prep) = prepared
        && let Some((_, path)) = prep.staged_paths.iter().find(|(d, _)| d == digest)
    {
        return Some(path.clone());
    }
    host_staged
        .and_then(|s| s.get(digest))
        .and_then(|r| r.path())
        .map(PathBuf::from)
}

fn build_models_override(checkpoint: &str, loras: &[String]) -> Value {
    let mut entry = Map::new();
    if !checkpoint.trim().is_empty() {
        entry.insert("ref".into(), Value::String(checkpoint.trim().to_owned()));
    }
    if !loras.is_empty() {
        let lora_items: Vec<Value> = loras
            .iter()
            .filter_map(|raw| {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return None;
                }
                let stripped = trimmed.split_once('=').map_or(trimmed, |(_, rhs)| rhs.trim());
                let (model_ref, strength) = match stripped.rsplit_once(',') {
                    Some((r, s)) => match s.trim().parse::<f64>() {
                        Ok(val) => (r.trim(), Some(val)),
                        Err(_) => (stripped, None),
                    },
                    None => (stripped, None),
                };
                if model_ref.is_empty() {
                    return None;
                }
                let mut obj = Map::new();
                obj.insert("ref".into(), Value::String(model_ref.to_owned()));
                if let Some(val) = strength {
                    obj.insert("strength".into(), json!(val));
                }
                Some(Value::Object(obj))
            })
            .collect();
        if !lora_items.is_empty() {
            entry.insert("lora".into(), Value::Array(lora_items));
        }
    }
    if entry.is_empty() {
        json!({})
    } else {
        json!({ "model": Value::Object(entry) })
    }
}

fn check_finish_reason(finish_reason: Option<&str>) -> Result<()> {
    if let Some(reason) = finish_reason
        && (reason.eq_ignore_ascii_case("length") || reason.eq_ignore_ascii_case("capacity"))
    {
        return Err(AuthorError::InvalidOp {
            op: "enhance_truncated".into(),
            detail: format!("enhancer hit token limit (finish_reason={reason})"),
        });
    }
    Ok(())
}

fn parse_inferable_params(raw: &[Value]) -> Vec<InferableParamSpec> {
    raw.iter()
        .filter_map(|v| serde_json::from_value::<InferableParamSpec>(v.clone()).ok())
        .filter(|spec| !spec.name.trim().is_empty() && !spec.ty.trim().is_empty())
        .collect()
}

/// The heading of a guide's last section: its rules for the settings, which only the request for them holds.
const SETTINGS_HEADING: &str = "\n## Settings\n";

/// A guide's rules for the prompt, and those for the settings.
fn split_guide(guide: &str) -> (&str, &str) {
    guide.split_once(SETTINGS_HEADING).map_or((guide, ""), |(prompt, settings)| (prompt.trim_end(), settings.trim()))
}

/// What reads the settings nobody has set from a request, by the guide's `rules`. It's a request of its own, before the one for the
/// prompt: beside JSON, the rewriter put a prompt's sections in another order or left one out.
fn settings_system(rules: &str, specs: &[InferableParamSpec]) -> String {
    let settings: Vec<String> = specs.iter().map(InferableParamSpec::format_prompt_line).collect();
    format!(
        "You read settings from a request for a picture or a video. The request is JSON: `prompt` is what the user wrote, `media` what is attached to it.\n\
         Answer with one JSON object that names every setting below. Each is `null`, which keeps its default, or {{\"said\": \"…\", \"value\": …}}.\n\
         `said` is the user's own words that ask for the value, as few as say it, copied letter for letter in their language. Without such words it is \"\", and the value stays `null` unless the rules let you choose it by yourself.\n\n\
         ## Rules\n{rules}\n\n## Settings\n{}\n",
        settings.join("\n")
    )
}

/// `canonical` with what was `read` from it, as if it had been set by hand. Length and sound have no field in it: told of them too, the
/// rewriter left a silent shot's description out and changed the person's language.
fn with_read(mut canonical: CanonicalPrompt, read: &BTreeMap<String, Chosen>) -> CanonicalPrompt {
    let words = |name: &str| read.get(name).and_then(|chosen| chosen.value.as_str()).map(str::to_owned);
    canonical.aspect_ratio = words("aspect_ratio").or(canonical.aspect_ratio);
    canonical.edit_mode = words("edit").or(canonical.edit_mode);
    canonical
}

/// The settings of an answer to `settings_system`, for a request `written` so. An answer that can't be read leaves nobody's words unread in silence: it fails the
/// rewrite, which is then said and asked again.
fn read_settings(answer: &ChildAskResponse, specs: &[InferableParamSpec], written: &Written) -> Result<BTreeMap<String, Chosen>> {
    let unread = |detail: String| AuthorError::InvalidOp { op: "enhance_settings_invalid".into(), detail };
    check_finish_reason(answer.finish_reason.as_deref())?;
    let read: BTreeMap<String, Option<Chosen>> = serde_json::from_str(answer.raw_text()).map_err(|why| unread(format!("the settings can't be read: {why}")))?;
    let sane = |(name, chosen): (String, Option<Chosen>)| {
        let (spec, chosen) = (specs.iter().find(|spec| spec.name == name)?, chosen?);
        Some((name, spec.settle(&chosen.value, &chosen.said, written)?))
    };
    Ok(read.into_iter().filter_map(sane).collect())
}

/// What the second request for a rewrite says after the guide.
const ONCE_MORE: &str = "Your last answer could not be used. Answer with the finished prompt alone, in the format above. No notes, no analysis, nothing in bold, no negative prompt. Keep every media label, and word for word what the user put in quotation marks.";

/// The prompt of Qwen4's `answer` to `canonical`, if a render can go by it.
fn usable(canonical: &CanonicalPrompt, answer: &ChildAskResponse) -> Result<String> {
    let unusable = |detail: String| AuthorError::InvalidOp { op: "enhance_invalid".into(), detail };
    check_finish_reason(answer.finish_reason.as_deref())?;
    // What was read is told in fields of the request, and one came back as a last line: `aspect_ratio: 9:16`.
    let own = |line: &&str| !["aspect_ratio:", "edit_mode:"].iter().any(|field| line.trim_start().starts_with(field));
    let kept = |prompt: String| keeps_quoted(&canonical.prompt, &prompt).map(|()| prompt);
    let prompt = validate_enhanced_output(canonical, answer.raw_text()).and_then(kept).map_err(|why| unusable(why.to_string()))?;
    if holds_notes(&prompt) {
        return Err(unusable("enhancer returned its notes on the way to a prompt".into()));
    }
    Ok(prompt.lines().filter(own).collect::<Vec<_>>().join("\n").trim_end().to_owned())
}

/// Pure `#[entrypoint]` operation module for `_/prompt-enhancer`.
pub mod ops {
    use super::*;

    #[entrypoint(package = "_/prompt-enhancer")]
    async fn divide(req: &mut Request<'_>, input: prompt_enhancer::DivideInput) -> Result<divide::Divided> {
        let refused = |detail: &str| AuthorError::InvalidOp { op: "divide".into(), detail: detail.to_owned() };
        if input.prompt.trim().is_empty() {
            return Err(refused("prompt must be non-empty"));
        }
        let checkpoint = input.checkpoint.as_deref().map(str::trim).filter(|named| !named.is_empty())
            .unwrap_or_else(|| default_qwen4_checkpoint());
        let mut best: Option<(divide::Divided, Vec<&'static str>)> = None;
        let mut unread = String::new();
        // One with something wrong is asked for once more, and told what. The better one goes.
        for attempt in 0..2 {
            let wrong = best.as_ref().map(|(_, wrong)| wrong.clone()).unwrap_or_default();
            let mut payload = divide::asked(&input.prompt, &input.segments, &input.pictures, &wrong);
            payload.insert("seed".into(), attempt.into());
            let env = ChildAskEnvelope {
                envelope: true,
                payload: Value::Object(payload),
                models: build_models_override(checkpoint, &[]),
                saved: vec![],
            };
            let reply = req.spawn(QWEN4_ASK_OP, env).await?;
            let read = check_finish_reason(reply.finish_reason.as_deref()).map_err(|why| why.to_string())
                .and_then(|()| divide::answered(reply.raw_text(), &input.prompt, input.segments.len(), &input.pictures));
            match read {
                Ok(read) if best.as_ref().is_none_or(|(_, had)| read.1.len() < had.len()) => best = Some(read),
                Ok(_) => {}
                Err(why) => unread = why,
            }
            if best.as_ref().is_some_and(|(_, wrong)| wrong.is_empty()) {
                break;
            }
        }
        let Some((mut divided, wrong)) = best else { return Err(refused(&unread)) };
        divided.warnings = wrong.into_iter().map(|wrong| format!("In the description as it's divided, {wrong}.")).collect();
        for warning in &divided.warnings {
            req.warn("prompt", warning);
        }
        Ok(divided)
    }

    #[entrypoint(package = "_/prompt-enhancer")]
    async fn enhance(
        req: &mut Request<'_>,
        input: prompt_enhancer::EnhanceInput,
    ) -> Result<EnhanceOutput> {
        let prompt_trimmed = input.prompt.trim();
        if prompt_trimmed.is_empty() {
            return Err(AuthorError::InvalidOp {
                op: "enhance_empty_prompt".into(),
                detail: "prompt must be non-empty".into(),
            });
        }

        let media = parse_canonical_media(&input.media);
        let canonical = CanonicalPrompt {
            prompt: prompt_trimmed.to_owned(),
            media: media.clone(),
            edit_mode: input
                .edit_mode
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            negative_prompt: input
                .negative_prompt
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            aspect_ratio: input
                .aspect_ratio
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
        };

        // 1. Cap every attached reference image at 1024 px long edge on CPU (0 GPU lease!).
        let raw_image_digests = collect_ordered_image_digests(&input, &media);
        let prepared = req.prepared::<PreparedEnhance>();
        let host_staged = req.host_resource::<StagedInputs>(STAGED_INPUTS_RESOURCE_KEY);
        let spool_dir = req.host_resource::<PathBuf>(SPOOL_DIR_RESOURCE_KEY);

        let mut capped_images: Vec<String> = Vec::with_capacity(raw_image_digests.len());
        let mut saved_files: Vec<SavedChildFile> = Vec::new();
        for digest in raw_image_digests {
            if let (Some(path), Some(spool)) = (
                lookup_staged_path(&digest, prepared.as_deref(), host_staged.as_deref()),
                spool_dir.as_deref(),
            ) {
                match cap_image_file(&path, &digest, spool, ENHANCE_IMAGE_MAX_EDGE) {
                    Ok(capped) => {
                        capped_images.push(capped.digest);
                        if let Some(saved) = capped.saved {
                            saved_files.push(saved);
                        }
                    }
                    Err(_) => {
                        // `max_edge: 1024` goes with it, so `qwen4/ask` / `qwen3.5/ask` caps it at decode time. The error is
                        // left out: it can name the file's path.
                        let n = capped_images.len() + 1;
                        req.warn("images", format!("picture {n} couldn't be made smaller beforehand, so the language model's run does it"));
                        capped_images.push(digest);
                    }
                }
            } else {
                capped_images.push(digest);
            }
        }

        let has_images = !capped_images.is_empty();
        let inferable_specs = parse_inferable_params(&input.inferable_params);

        // Owner decision (2026-12-25 / cl-1629): `official` uses the pipeline's declared native
        // rewriter when present and falls back cleanly to `qwen4` otherwise.
        let official_plan = match input.mode {
            prompt_enhancer::EnhancerMode::Official => resolve_official_plan(
                input.target_model.as_deref(),
                &canonical,
                has_images,
                input.checkpoint.as_deref(),
                &input.loras,
            )
            .ok(),
            prompt_enhancer::EnhancerMode::Qwen4 => None,
        };

        if let Some(plan) = official_plan {
            let mut payload = Map::new();
            payload.insert("prompt".into(), Value::String(plan.user));
            if !plan.system.trim().is_empty() {
                payload.insert("system".into(), Value::String(plan.system));
            }
            if !capped_images.is_empty() {
                payload.insert(
                    "images".into(),
                    Value::Array(capped_images.into_iter().map(Value::String).collect()),
                );
            }
            payload.insert("max_edge".into(), json!(ENHANCE_IMAGE_MAX_EDGE));
            payload.insert("thinking".into(), Value::Bool(plan.thinking));
            payload.insert("max_tokens".into(), json!(plan.max_tokens));
            payload.insert("temperature".into(), json!(f64::from(plan.temperature)));
            if let Some(top_p) = plan.top_p {
                payload.insert("top_p".into(), json!(f64::from(top_p)));
            }
            if let Some(top_k) = plan.top_k {
                payload.insert("top_k".into(), json!(top_k));
            }
            if let Some(pp) = plan.presence_penalty {
                payload.insert("presence_penalty".into(), json!(f64::from(pp)));
            }
            if !plan.stop.is_empty() {
                payload.insert("stop".into(), json!(plan.stop));
            }
            api::builtins::plain_sampling(plan.target, &mut payload);

            let env = ChildAskEnvelope {
                envelope: true,
                payload: Value::Object(payload),
                models: build_models_override(&plan.checkpoint, &plan.loras),
                saved: saved_files,
            };
            let resp = match plan.target {
                "qwen3.5/ask" | "_/qwen3.5/ask" => req.spawn(QWEN3_5_ASK_OP, env).await?,
                "qwen4/ask" | "_/qwen4/ask" => req.spawn(QWEN4_ASK_OP, env).await?,
                other => {
                    return Err(AuthorError::InvalidOp {
                        op: "official_enhancer_unsupported_target".into(),
                        detail: format!("unsupported official rewriter target {other:?}"),
                    });
                }
            };
            check_finish_reason(resp.finish_reason.as_deref())?;
            let raw = resp.raw_text();
            if api::think::has_unclosed_think_block(raw) {
                return Err(AuthorError::InvalidOp {
                    op: "enhance_invalid".into(),
                    detail: "enhancer returned an unclosed <think> block".into(),
                });
            }
            let unwrapped = unwrap_native_output_structured(plan.unwrap, raw);
            let prompt = validate_enhanced_output(&canonical, &unwrapped.prompt).map_err(|why| {
                AuthorError::InvalidOp {
                    op: "enhance_invalid".into(),
                    detail: why.to_string(),
                }
            })?;
            let mut params = BTreeMap::new();
            if let Some(ar) = unwrapped.aspect_ratio
                && let Some(ar_spec) = inferable_specs.iter().find(|s| s.name == "aspect_ratio")
                && let Some(clean) = sanitize_param_value(&Value::String(ar), ar_spec)
            {
                params.insert("aspect_ratio".to_owned(), Chosen { value: clean, said: String::new() });
            }

            Ok(EnhanceOutput {
                prompt,
                rewriter: "official".to_owned(),
                checkpoint: plan.checkpoint,
                rewriter_label: Some(plan.label),
                params,
                as_written: false,
            })
        } else {
            // Default `"qwen4"` mode (and fallback when `mode == "official"` targets a model
            // without a declared native rewriter): resolve `PROMPT_GUIDE.md` -> invoke `_/qwen4/ask` -> validate.
            let guide = resolve_guide(input.guide.as_deref(), input.target_model.as_deref());
            let (guide, rules) = split_guide(&guide);
            let checkpoint = input
                .checkpoint
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| default_qwen4_checkpoint())
                .to_owned();

            let as_json = |canonical: &CanonicalPrompt| serde_json::to_string_pretty(canonical).unwrap_or_else(|_| canonical.prompt.clone());
            let mut params = BTreeMap::new();
            if !inferable_specs.is_empty() {
                let mut payload = Map::from_iter([
                    ("prompt".into(), Value::String(as_json(&canonical))),
                    ("system".into(), Value::String(settings_system(rules, &inferable_specs))),
                    ("schema".into(), answer_schema(&inferable_specs)),
                    ("thinking".into(), Value::Bool(false)),
                    ("max_tokens".into(), json!(512)),
                    ("temperature".into(), json!(0.0)),
                ]);
                api::builtins::plain_sampling("qwen4/ask", &mut payload);
                let models = build_models_override(&checkpoint, &input.loras);
                let answer = req.spawn(QWEN4_ASK_OP, ChildAskEnvelope { envelope: true, payload: Value::Object(payload), models, saved: vec![] }).await?;
                let written = Written { prompt: canonical.prompt.clone(), edits: canonical.is_edit() };
                params = read_settings(&answer, &inferable_specs, &written)?;
            }

            let mut payload = Map::new();
            payload.insert("prompt".into(), Value::String(as_json(&with_read(canonical.clone(), &params))));
            payload.insert("system".into(), Value::String(guide.to_owned()));
            if !capped_images.is_empty() {
                payload.insert(
                    "images".into(),
                    Value::Array(capped_images.into_iter().map(Value::String).collect()),
                );
            }
            payload.insert("max_edge".into(), json!(ENHANCE_IMAGE_MAX_EDGE));
            payload.insert("thinking".into(), Value::Bool(false));
            payload.insert("max_tokens".into(), json!(1024));
            payload.insert("temperature".into(), json!(0.35));
            payload.insert("top_p".into(), json!(0.9));
            payload.insert("top_k".into(), json!(40));
            api::builtins::plain_sampling("qwen4/ask", &mut payload);

            // A rewrite that can't be used is asked for once more, and told what counts. Another seed alone gave the same notes again.
            let mut unusable = None;
            for _ in 0..2 {
                if let Some(AuthorError::InvalidOp { detail, .. }) = &unusable {
                    payload.insert("system".into(), Value::String(format!("{guide}\n\n{ONCE_MORE} What was wrong: {detail}.")));
                }
                let env = ChildAskEnvelope {
                    envelope: true,
                    payload: Value::Object(payload.clone()),
                    models: build_models_override(&checkpoint, &input.loras),
                    saved: saved_files.clone(),
                };
                match usable(&canonical, &req.spawn(QWEN4_ASK_OP, env).await?) {
                    Ok(prompt) => {
                        return Ok(EnhanceOutput {
                            prompt,
                            rewriter: "qwen4".to_owned(),
                            checkpoint,
                            rewriter_label: Some("Qwen-4".to_owned()),
                            params,
                            as_written: false,
                        });
                    }
                    Err(why) => unusable = Some(why),
                }
            }
            // The settings were read by themselves, so they hold without a rewrite: they go out with the person's own prompt.
            if params.is_empty() {
                return Err(unusable.expect("asked twice"));
            }
            Ok(EnhanceOutput { prompt: canonical.prompt, rewriter: "qwen4".to_owned(), checkpoint, rewriter_label: Some("Qwen-4".to_owned()), params, as_written: true })
        }
    }
}

pub use ops::{DIVIDE, DIVIDE_REGISTRATION, ENHANCE, ENHANCE_REGISTRATION};

/// Declarative weightless [`TypedEntrypointPackage`] for `_/prompt-enhancer`.
///
/// Has NO `mount_plan` (`is_weightless() == true`) so it runs on CPU with 0 GPU lease while
/// dispatching `_/qwen4/ask` or `_/qwen3.5/ask` through `Engine::calls`.
pub fn package() -> TypedEntrypointPackage {
    TypedEntrypointPackage::new(&prompt_enhancer::SPEC)
        .with_entrypoint(&ENHANCE_REGISTRATION, prepare_enhance)
        .with_entrypoint(&DIVIDE_REGISTRATION, |_: &prompt_enhancer::DivideInput, _| Ok(EntrypointPrepareHints::typed("divide")))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia};
    use sha2::{Digest as _, Sha256};
    use strassen::author::{
        CancelToken, ChildDispatcher, OperationRegistry, PendingChild,
    };
    use strassen_model::{HostAuthorSession, LocalRunHarness, PrepareMeta};

    use super::*;

    struct CapturedChildCall {
        module: String,
        export: String,
        schema_hash: u64,
        payload: Value,
    }

    struct MockAskDispatcher {
        captured: Mutex<Vec<CapturedChildCall>>,
        response: Mutex<Value>,
    }

    impl MockAskDispatcher {
        fn new(response: Value) -> Arc<Self> {
            Arc::new(Self {
                captured: Mutex::new(Vec::new()),
                response: Mutex::new(response),
            })
        }
    }

    impl ChildDispatcher for MockAskDispatcher {
        fn submit(
            &self,
            call_index: u64,
            op_module: &str,
            op_export: &str,
            payload_json: String,
            child_cancel: CancelToken,
        ) -> AuthorResult<PendingChild> {
            self.submit_checked(call_index, op_module, op_export, 0, payload_json, child_cancel)
        }

        fn submit_checked(
            &self,
            call_index: u64,
            op_module: &str,
            op_export: &str,
            schema_hash: u64,
            payload_json: String,
            child_cancel: CancelToken,
        ) -> AuthorResult<PendingChild> {
            let parsed: Value = serde_json::from_str(&payload_json)
                .map_err(|e| AuthorError::ChildSerialization(e.to_string()))?;
            self.captured.lock().unwrap().push(CapturedChildCall {
                module: op_module.to_owned(),
                export: op_export.to_owned(),
                schema_hash,
                payload: parsed,
            });
            // An answer held to a schema is the one about the settings.
            let response = self.response.lock().unwrap();
            let settings = self.captured.lock().unwrap().last().is_some_and(|call| call.payload["payload"].get("schema").is_some());
            let again = self.captured.lock().unwrap().last().is_some_and(|call| call.payload["payload"]["system"].as_str().is_some_and(|system| system.contains(ONCE_MORE)));
            let body = if settings { &response["settings"] } else { response.get("again").filter(|_| again).unwrap_or(&response) }.to_string();
            Ok(PendingChild::ready(call_index, child_cancel, Ok(body)))
        }
    }

    fn run_enhance_with_mock(
        input_json: Value,
        staged: StagedInputs,
        spool_dir: PathBuf,
        child_response: Value,
    ) -> (
        std::result::Result<Value, strassen_model::ModelError>,
        Vec<CapturedChildCall>,
    ) {
        let pkg = package();
        assert!(pkg.is_weightless(), "prompt-enhancer must be weightless");

        let mut ops_reg = OperationRegistry::new();
        for &entry in &pkg.entrypoints {
            ops_reg.register(entry).expect("register enhance");
        }
        let hints = pkg
            .prepare_invocation("enhance", input_json, &PrepareMeta::default(), Some(&staged))
            .expect("prepare enhance");

        let dispatcher = MockAskDispatcher::new(child_response);
        let mut harness = LocalRunHarness::new()
            .with_child_dispatcher(Arc::clone(&dispatcher) as Arc<dyn ChildDispatcher>);
        let mut host = HostAuthorSession::open_cpu(
            Arc::clone(&harness.engine),
            Arc::new(strassen::author::CheckpointWeightStore::new()),
        )
        .expect("open cpu host");

        let mut extra: BTreeMap<String, Arc<dyn std::any::Any + Send + Sync>> = BTreeMap::new();
        extra.insert(SPOOL_DIR_RESOURCE_KEY.to_owned(), Arc::new(spool_dir));
        extra.insert(STAGED_INPUTS_RESOURCE_KEY.to_owned(), Arc::new(staged));

        let res = {
            let mut env = harness.env();
            host.run_entrypoint_with_resources(
                &mut env,
                &ops_reg,
                "_/prompt-enhancer",
                "enhance",
                Some(ENHANCE.schema_hash()),
                &hints,
                Default::default(),
                &extra,
            )
            .map(|out| out.value)
        };
        let captured = std::mem::take(&mut *dispatcher.captured.lock().unwrap());
        (res, captured)
    }

    #[test]
    fn enhance_strips_markdown_caps_images_to_1024_preserves_labels_and_rejects_tool_calls() {
        let dir = tempfile::tempdir().expect("tempdir");
        let spool = dir.path().join("spool");
        std::fs::create_dir(&spool).unwrap();

        // Create a 2048x1024 lossless WebP staged reference image (zero GPU / zero ffmpeg).
        let big_rgba = vec![200u8; 2048 * 1024 * 4];
        let big_webp = strassen_media::encode_webp_rgba(&big_rgba, 2048, 1024).unwrap();
        let img_path = dir.path().join("ref1.webp");
        std::fs::write(&img_path, &big_webp).unwrap();
        let orig_digest = format!("sha256:{}", hex::encode(Sha256::digest(&big_webp)));

        let mut staged = StagedInputs::new();
        staged.insert(ResolvedStagedMedia::from_path(
            orig_digest.clone(),
            MediaKind::Image,
            img_path,
        ));

        let req = json!({
            "prompt": "Edit <Picture 1> to add warm sunset lighting.",
            "media": [{
                "slot": 1,
                "role": "edit",
                "kind": "image",
                "label": "<Picture 1>",
                "asset": orig_digest
            }],
            "target_model": "minimax-h3-image/generate"
        });

        // 1. Happy path: markdown wrapper stripped, 1024px resized image saved for child call,
        //    PROMPT_GUIDE.md resolved, media label `<Picture 1>` preserved!
        let (ok, calls) = run_enhance_with_mock(
            req.clone(),
            staged.clone(),
            spool.clone(),
            json!({
                "texts": ["**Enhanced Prompt:**\n\nEdit <Picture 1> to bathe the entire scene in warm golden sunset light."],
                "finish_reason": "stop"
            }),
        );
        let out: EnhanceOutput =
            serde_json::from_value(ok.expect("enhance must succeed")).expect("decode output");
        assert_eq!(
            out.prompt,
            "Edit <Picture 1> to bathe the entire scene in warm golden sunset light."
        );
        assert_eq!(out.rewriter, "qwen4");
        assert_eq!(out.checkpoint, default_qwen4_checkpoint());

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].module, "_/qwen4");
        assert_eq!(calls[0].export, "ask");
        assert_eq!(calls[0].schema_hash, qwen4_ask_schema_hash());
        assert_eq!(calls[0].payload["__cozy_serving_envelope__"], json!(true));
        assert_eq!(calls[0].payload["payload"]["thinking"], json!(false));
        assert_eq!(calls[0].payload["payload"]["max_edge"], json!(1024));
        assert!(
            calls[0].payload["payload"]["system"]
                .as_str()
                .unwrap()
                .contains("<Picture 1>")
        );
        // Verify oversized 2048x1024 image was capped at 1024 px and attached via __cozy_saved__.
        let saved = calls[0].payload["__cozy_saved__"]
            .as_array()
            .expect("resized image must be passed via __cozy_saved__");
        assert_eq!(saved.len(), 1);
        let child_img = calls[0].payload["payload"]["images"][0]
            .as_str()
            .expect("child images[0]");
        assert_eq!(child_img, saved[0]["digest"].as_str().unwrap());
        assert_ne!(child_img, orig_digest);

        // 2. Rejects `<tool_call>` leaks loudly.
        let (tool_err, _) = run_enhance_with_mock(
            req.clone(),
            staged.clone(),
            spool.clone(),
            json!({
                "texts": ["<tool_call>leak</tool_call> Edit <Picture 1>."],
                "finish_reason": "stop"
            }),
        );
        assert!(
            tool_err.is_err(),
            "enhance must reject <tool_call> scratchpad leaks"
        );

        // 3. Rejects dropped media labels loudly.
        let (drop_err, _) = run_enhance_with_mock(
            req.clone(),
            staged.clone(),
            spool.clone(),
            json!({
                "texts": ["Bathe the scene in warm golden sunset light."],
                "finish_reason": "stop"
            }),
        );
        assert!(
            drop_err.is_err(),
            "enhance must reject output that drops <Picture 1>"
        );

        // 4. Rejects truncated `finish_reason == "length"` completions loudly.
        let (trunc_err, _) = run_enhance_with_mock(
            req,
            staged,
            spool,
            json!({
                "texts": ["Edit <Picture 1> to bathe the"],
                "finish_reason": "length"
            }),
        );
        assert!(
            trunc_err.is_err(),
            "enhance must reject finish_reason=length"
        );
    }

    #[test]
    fn enhance_official_mode_dispatches_to_qwen35_with_resolved_checkpoint_and_unwraps_json() {
        let dir = tempfile::tempdir().expect("tempdir");
        let req = json!({
            "prompt": "a neon street market at night",
            "mode": "official",
            "target_model": "qwen-image-2/image"
        });
        let (ok, calls) = run_enhance_with_mock(
            req,
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": ["{\"rewritten_prompt\":\"A bustling neon-lit night street market with glowing lanterns.\"}"],
                "finish_reason": "stop"
            }),
        );
        let out: EnhanceOutput =
            serde_json::from_value(ok.expect("official enhance succeeds")).expect("decode");
        assert_eq!(out.rewriter, "official");
        assert_eq!(
            out.prompt,
            "A bustling neon-lit night street market with glowing lanterns."
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].module, "_/qwen3.5");
        assert_eq!(calls[0].export, "ask");
        assert_eq!(calls[0].schema_hash, qwen3_5_ask_schema_hash());
    }

    #[test]
    fn enhance_official_mode_falls_back_to_qwen4_when_pipeline_has_no_native_rewriter() {
        let dir = tempfile::tempdir().expect("tempdir");
        let req = json!({
            "prompt": "a lone train crossing a misty bridge at dawn",
            "mode": "official",
            "target_model": "minimax-h3/generate"
        });
        let (ok, calls) = run_enhance_with_mock(
            req,
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": ["integrated_multimodal_description:\n[Shot 1] Wide tracking shot of a lone train crossing a misty bridge at dawn.\noverall_soundscape:\nRhythmic rail clatter.\nnon_diegetic_music:\nN/A"],
                "finish_reason": "stop"
            }),
        );
        let out: EnhanceOutput =
            serde_json::from_value(ok.expect("official fallback to qwen4 must succeed"))
                .expect("decode");
        assert_eq!(out.rewriter, "qwen4");
        assert_eq!(out.rewriter_label.as_deref(), Some("Qwen-4"));
        assert_eq!(out.checkpoint, default_qwen4_checkpoint());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].module, "_/qwen4");
        assert_eq!(calls[0].export, "ask");
        assert_eq!(calls[0].schema_hash, qwen4_ask_schema_hash());
    }

    #[test]
    fn build_models_override_preserves_component_qualified_loras() {
        let out = build_models_override(
            "org/base@0.1.0",
            &[
                "model=org/lora-weighted@0.1.0,0.75".into(),
                "org/lora-components@0.1.0:a,b".into(),
                "org/lora-both@0.1.0:a,b,0.5".into(),
                "org/lora-plain@0.1.0".into(),
            ],
        );
        assert_eq!(
            out,
            json!({
                "model": {
                    "ref": "org/base@0.1.0",
                    "lora": [
                        { "ref": "org/lora-weighted@0.1.0", "strength": 0.75 },
                        { "ref": "org/lora-components@0.1.0:a,b" },
                        { "ref": "org/lora-both@0.1.0:a,b", "strength": 0.5 },
                        { "ref": "org/lora-plain@0.1.0" },
                    ]
                }
            })
        );
    }

    #[test]
    fn settings_are_read_in_a_request_of_their_own_and_the_prompt_is_asked_for_as_ever() {
        let dir = tempfile::tempdir().expect("tempdir");
        let words = "integrated_multimodal_description: [Shot 1] A lighthouse. A terminal says {\"prompt\": \"login\"}.";
        let ask = |inferable: Value, settings: Value| {
            let request = json!({"prompt": "A silent 15 second shot of a lighthouse", "target_model": "minimax-h3/generate", "inferable_params": inferable,
                "media": [{"slot": 1, "role": "edit", "kind": "video", "label": "", "asset": format!("sha256:{}", "0".repeat(64))}]});
            let (answer, calls) = run_enhance_with_mock(request, StagedInputs::new(), dir.path().to_path_buf(), json!({"texts": [words], "finish_reason": "stop", "settings": settings}));
            (answer.map(|answer| serde_json::from_value::<EnhanceOutput>(answer).unwrap()), calls)
        };
        let inferable = json!([
            {"name": "aspect_ratio", "type": "aspect_ratio", "min_ratio": 0.25, "max_ratio": 4.0},
            {"name": "duration_s", "type": "float", "min": 5.0, "max": 15.0, "default": 5.0},
            {"name": "generate_audio", "type": "bool", "default": true}
        ]);
        let said = |text: &str| json!({"texts": [text], "finish_reason": "stop"});
        let read = r#"{"aspect_ratio": null, "duration_s": {"said": "15 second", "value": 15}, "generate_audio": {"said": "silent", "value": false}, "other": {"said": "", "value": 1}}"#;
        let (answer, calls) = ask(inferable.clone(), said(read));
        let answer = answer.expect("rewritten");
        assert_eq!((answer.prompt.as_str(), answer.as_written), (words, false));
        let of = |value: Value, said: &str| Chosen { value, said: said.into() };
        assert_eq!(answer.params, BTreeMap::from([("duration_s".into(), of(json!(15.0), "15 second")), ("generate_audio".into(), of(json!(false), "silent"))]));

        // The request for the prompt is the one a rewriter without settings gets, but for a ratio or a kind of edit; only the other has the rules for them.
        let (_, plain) = ask(json!([]), Value::Null);
        let asked = |settings: bool| &calls.iter().find(|call| call.payload["payload"].get("schema").is_some() == settings).unwrap().payload;
        assert_eq!((calls.len(), plain.len()), (2, 1));
        assert_eq!(asked(false), &plain[0].payload);
        let square = said(r#"{"aspect_ratio": {"said": "", "value": "1:1"}, "duration_s": null, "generate_audio": null}"#);
        let to_rewrite = |payload: &Value| serde_json::from_str::<Value>(payload["payload"]["prompt"].as_str().unwrap()).unwrap();
        let (chosen, calls_for_square) = ask(inferable.clone(), square);
        assert!(chosen.unwrap().params.is_empty(), "an edit keeps its format unless the words ask for another");
        assert_eq!(to_rewrite(&calls_for_square[1].payload), to_rewrite(&plain[0].payload));
        let found = BTreeMap::from([("aspect_ratio".into(), of(json!("1:1"), "square")), ("edit".into(), of(json!("vfx_edit"), "")), ("duration_s".into(), of(json!(8), "8s"))]);
        let canonical = CanonicalPrompt { prompt: "p".into(), media: vec![], edit_mode: None, negative_prompt: None, aspect_ratio: None };
        assert_eq!(json!(with_read(canonical, &found)), json!({"prompt": "p", "aspect_ratio": "1:1", "edit_mode": "vfx_edit"}));
        assert!(!plain[0].payload["payload"]["system"].as_str().unwrap().contains("duration_s"));
        let settings = &asked(true)["payload"];
        let system = settings["system"].as_str().unwrap();
        assert!(system.contains("Never choose a length by yourself") && system.contains("- duration_s (float, range 5..=15, default=5.0)"), "{system}");
        assert_eq!(settings["schema"]["required"], json!(["aspect_ratio", "duration_s", "generate_audio"]));
        assert_eq!(settings["schema"]["properties"]["duration_s"]["anyOf"][1]["properties"]["value"], json!({"type": "number", "minimum": 5.0, "maximum": 15.0}));

        // A rewrite that can't be used, twice, leaves the settings that were read, with the person's own prompt.
        let request = json!({"prompt": "A silent 15 second shot of a lighthouse", "target_model": "minimax-h3/generate", "inferable_params": inferable});
        let notes = json!({"texts": ["**Refining:** A lighthouse."], "finish_reason": "stop", "settings": said(read)});
        let (kept, calls) = run_enhance_with_mock(request, StagedInputs::new(), dir.path().to_path_buf(), notes);
        let kept: EnhanceOutput = serde_json::from_value(kept.unwrap()).unwrap();
        assert_eq!((kept.prompt.as_str(), kept.as_written, &kept.params, calls.len()), ("A silent 15 second shot of a lighthouse", true, &answer.params, 3));

        // Settings that can't be read, or were cut off, fail the rewrite.
        for unread in [said("{\"duration_s\": {\"said\": \"15"), said("fifteen seconds"), json!({"texts": [read], "finish_reason": "length"})] {
            assert!(ask(inferable.clone(), unread.clone()).0.is_err(), "{unread}");
        }
    }

    #[test]
    fn a_rewrite_that_cant_be_used_is_asked_for_once_more() {
        let dir = tempfile::tempdir().expect("tempdir");
        let notes = "1.  **Analyze the Request:**\n    *   **User Prompt:** \"a red moth\"\n\nA red moth on black velvet.";
        let ask = |again: &str| {
            let request = json!({"prompt": "a red moth", "target_model": "flux.3-klein/image"});
            let (answer, calls) = run_enhance_with_mock(request, StagedInputs::new(), dir.path().to_path_buf(), json!({"texts": [notes], "finish_reason": "stop", "again": {"texts": [again], "finish_reason": "stop"}}));
            (answer.map(|answer| serde_json::from_value::<EnhanceOutput>(answer).unwrap().prompt), calls)
        };
        let (prompt, calls) = ask("A red moth rests on black velvet.");
        assert_eq!(prompt.unwrap(), "A red moth rests on black velvet.");
        let mut second = calls[1].payload.clone();
        let (system, wrong) = second["payload"]["system"].as_str().unwrap().split_once(ONCE_MORE).expect("told what counts");
        assert_eq!(wrong, " What was wrong: enhancer returned its notes on the way to a prompt.");
        second["payload"]["system"] = json!(system.trim_end());
        assert_eq!((calls.len(), &second), (2, &calls[0].payload));
        assert_eq!(ask("A red moth.\nIt rests on velvet.\naspect_ratio: 9:16").0.unwrap(), "A red moth.\nIt rests on velvet.");
        let (prompt, calls) = ask(notes);
        assert!(prompt.is_err());
        assert_eq!(calls.len(), 2);
    }

    #[test]
    fn a_guide_keeps_its_rules_for_settings_apart() {
        for package in ["minimax-h3", "minimax-h3-image", "p-h3-image", "qwen-image-2", "flux.3-klein"] {
            let guide = resolve_guide(None, Some(&format!("{package}/generate")));
            let (prompt, settings) = split_guide(&guide);
            assert!(!prompt.contains("aspect_ratio`: what the user says") && settings.contains("`aspect_ratio`: what the user says"), "{package}");
        }
        assert_eq!(split_guide("# Custom"), ("# Custom", ""));
    }

    #[test]
    fn enhance_official_mode_extracts_wh_ratio_only_when_aspect_ratio_is_inferable() {
        let dir = tempfile::tempdir().expect("tempdir");
        let reply = json!({
            "texts": ["{\"rewritten_prompt\":\"A sweeping panoramic neon skyline.\",\"wh_ratio\":\"16:9\",\"ratio_follow\":\"1:1\"}"],
            "finish_reason": "stop"
        });

        // 1. When `aspect_ratio` is in `inferable_params`, `wh_ratio` is returned in `params`.
        let req_infer = json!({
            "prompt": "a wide panoramic neon skyline",
            "mode": "official",
            "target_model": "qwen-image-2/image",
            "inferable_params": [{
                "name": "aspect_ratio",
                "type": "aspect_ratio",
                "min_ratio": 0.0625,
                "max_ratio": 16.0
            }]
        });
        let (ok_infer, _) = run_enhance_with_mock(
            req_infer,
            StagedInputs::new(),
            dir.path().to_path_buf(),
            reply.clone(),
        );
        let out_infer: EnhanceOutput =
            serde_json::from_value(ok_infer.expect("official infer succeeds")).unwrap();
        assert_eq!(out_infer.prompt, "A sweeping panoramic neon skyline.");
        assert_eq!(out_infer.params["aspect_ratio"], Chosen { value: json!("16:9"), said: String::new() });

        // 2. When `inferable_params` omits `aspect_ratio` (user-locked), `params` stays empty.
        let req_locked = json!({
            "prompt": "a wide panoramic neon skyline",
            "mode": "official",
            "target_model": "qwen-image-2/image",
            "aspect_ratio": "1:1"
        });
        let (ok_locked, _) = run_enhance_with_mock(
            req_locked,
            StagedInputs::new(),
            dir.path().to_path_buf(),
            reply,
        );
        let out_locked: EnhanceOutput =
            serde_json::from_value(ok_locked.expect("official locked succeeds")).unwrap();
        assert_eq!(out_locked.prompt, "A sweeping panoramic neon skyline.");
        assert!(out_locked.params.is_empty());
    }
}
