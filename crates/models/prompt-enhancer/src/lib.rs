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
    InferableParamSpec, sanitize_param_value, strip_markdown_fence,
};
use cozy_model_catalog::models::{prompt_enhancer, qwen3_5, qwen4};
use cozy_plugin_spec::StagedInputs;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use strassen::prelude::*;
use strassen_model::child_call::{
    ChildCallEnvelope, ChildCallResponse, LlmAskChildOp, build_child_model_override,
    has_child_spool, llm_ask_child_op, llm_ask_schema_hash,
};
use strassen_model::{
    EntrypointPrepareHints, Result as ModelResult, STAGED_INPUTS_RESOURCE_KEY,
    TypedEntrypointPackage, TypedPrepareCtx,
};

pub use image_cap::{
    CappedImage, ENHANCE_IMAGE_MAX_EDGE, SavedChildFile, cap_image_file, cap_image_for_child,
};
pub use official::{
    DEFAULT_FALLBACK_GUIDE, NativeUnwrapResult, OfficialPlan, default_qwen4_checkpoint,
    format_official_prompts, resolve_guide, resolve_official_plan, split_target_model,
    unwrap_native_output, unwrap_native_output_structured,
};
pub use validate::{ValidationError, holds_notes, validate_enhanced_output};

/// Typed output returned by `_/prompt-enhancer/enhance`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnhanceOutput {
    pub prompt: String,
    pub rewriter: String,
    pub checkpoint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rewriter_label: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, Value>,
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
            ],
        })
    }
}

/// Exact wire-schema compatibility hash matching `qwen_lm::qwen4_ops::ASK`.
pub fn qwen4_ask_schema_hash() -> u64 {
    llm_ask_schema_hash::<qwen4::AskInput>("_/qwen4")
}

/// Exact wire-schema compatibility hash matching `qwen_lm::qwen3_5_ops::ASK`.
pub fn qwen3_5_ask_schema_hash() -> u64 {
    llm_ask_schema_hash::<qwen3_5::AskInput>("_/qwen3.5")
}

const QWEN4_ASK_OP: LlmAskChildOp = llm_ask_child_op("_/qwen4", qwen4_ask_schema_hash);
const QWEN3_5_ASK_OP: LlmAskChildOp = llm_ask_child_op("_/qwen3.5", qwen3_5_ask_schema_hash);

/// Prepared staged image paths extracted once at prepare/resolve time.
#[derive(Clone, Debug, Default)]
struct PreparedEnhance {
    /// Ordered `(digest, local_path)` pairs from explicit `input.images` and `input.media`.
    staged_paths: Vec<(String, PathBuf)>,
}

fn de_lenient<'de, D: serde::Deserializer<'de>, T: serde::de::DeserializeOwned>(
    d: D,
) -> std::result::Result<Option<T>, D::Error> {
    Ok(Option::<Value>::deserialize(d)?.and_then(|v| serde_json::from_value(v).ok()))
}

#[derive(Default, Deserialize)]
struct RawCanonicalMedia {
    #[serde(default, deserialize_with = "de_lenient")]
    slot: Option<usize>,
    #[serde(default, deserialize_with = "de_lenient")]
    role: Option<String>,
    #[serde(default, deserialize_with = "de_lenient")]
    kind: Option<String>,
    #[serde(default, deserialize_with = "de_lenient")]
    label: Option<String>,
    #[serde(default, deserialize_with = "de_lenient")]
    asset: Option<String>,
    #[serde(default, deserialize_with = "de_lenient")]
    description: Option<String>,
}

fn parse_canonical_media(raw_media: &[Value]) -> Vec<CanonicalMedia> {
    let trim_nonempty = |opt: Option<String>| {
        opt.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty())
    };
    raw_media
        .iter()
        .enumerate()
        .filter_map(|(idx, item)| {
            item.is_object()
                .then(|| serde_json::from_value::<RawCanonicalMedia>(item.clone()).ok())
                .flatten()
                .map(|raw| CanonicalMedia {
                    slot: raw.slot.filter(|&v| v > 0).unwrap_or(idx + 1),
                    role: trim_nonempty(raw.role).unwrap_or_else(|| "reference".to_owned()),
                    kind: trim_nonempty(raw.kind).unwrap_or_else(|| "image".to_owned()),
                    label: raw.label.unwrap_or_default(),
                    asset: raw.asset.map(|s| s.trim().to_owned()).unwrap_or_default(),
                    description: trim_nonempty(raw.description),
                })
        })
        .collect()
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

/// Append a compact JSON-envelope addendum to the system prompt when user-unset inferable
/// invocation parameters are present (`xs-291`).
fn append_inferable_params_addendum(
    guide: &str,
    specs: &[InferableParamSpec],
    json_dialect: bool,
) -> String {
    let mut out = String::from(guide.trim_end());
    if json_dialect {
        out.push_str(
            "\n\n## Structured Output & Parameter Inference\n\
             Because optional invocation parameters are unset, place the JSON prompt object matching the guide above under `\"prompt\"` alongside `\"params\"`, and respond with ONLY this single valid JSON object (no markdown fences, no commentary):\n\
             {\"prompt\": {<JSON prompt object matching the guide above>}, \"params\": {<optional key:value overrides>}}\n\n",
        );
    } else {
        out.push_str(
            "\n\n## Structured Output & Parameter Inference\n\
             Because optional invocation parameters are unset, override any plain-text-only output rule above and respond with ONLY a single valid JSON object (no markdown fences, no commentary):\n\
             {\"prompt\": \"<final enhanced prompt following the guide above>\", \"params\": {<optional key:value overrides>}}\n\n",
        );
    }
    out.push_str(
        "Rules for `params`:\n\
         - ONLY include a key from the list below when the user's prompt clearly implies a specific value; omit any parameter not clearly implied (or return `{}` if none apply).\n\
         - Use exact valid values matching each parameter's type, choices, or bounds.\n\
         - Never drop any media labels (`<Picture 1>`, `<image1>`, `image 1`) from `prompt`.\n\n\
         Inferable parameters:\n",
    );
    for spec in specs {
        out.push_str(&spec.format_prompt_line());
        out.push('\n');
    }
    out
}

/// Whether `text` holds the asked-for object or a part of it, however it's quoted.
fn holds_envelope(text: &str) -> bool {
    official::holds_json_envelope(text, &["prompt", "params"])
}

/// Whether `obj` matches an Ideogram 4.6 JSON prompt schema (`text_to_image_v1` or
/// `image_to_image_v1`).
fn is_ideogram_json_prompt(obj: &Map<String, Value>) -> bool {
    let is_t2i = obj
        .get("high_level_description")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty())
        && obj
            .get("compositional_deconstruction")
            .and_then(Value::as_object)
            .is_some_and(|m| !m.is_empty());
    let is_i2i = obj
        .get("instruction_caption")
        .and_then(Value::as_object)
        .is_some_and(|m| {
            m.get("high_level_instruction")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty())
        });
    is_t2i || is_i2i
}

/// Whether `obj` is a valid standalone or nested Ideogram JSON prompt object (never a
/// structured `{"prompt": ..., "params": ...}` wrapper or arbitrary non-schema object).
fn is_valid_json_prompt_object(obj: &Map<String, Value>) -> bool {
    !obj.contains_key("prompt") && !obj.contains_key("params") && is_ideogram_json_prompt(obj)
}

fn missing_prompt_err(allow_object_prompt: bool) -> &'static str {
    if allow_object_prompt {
        "enhancer returned a JSON object without a valid JSON prompt object under \"prompt\""
    } else {
        "enhancer returned a JSON object without a non-empty string \"prompt\""
    }
}

fn is_valid_structured_prompt_value(val: &Value, allow_object_prompt: bool) -> bool {
    match val {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return false;
            }
            if allow_object_prompt
                && let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed)
            {
                return is_valid_json_prompt_object(&obj);
            }
            true
        }
        Value::Object(obj) => allow_object_prompt && is_valid_json_prompt_object(obj),
        _ => false,
    }
}

fn extract_structured_reply_fields(
    reply: &Map<String, Value>,
    specs: &[InferableParamSpec],
    allow_object_prompt: bool,
) -> std::result::Result<(String, BTreeMap<String, Value>), &'static str> {
    let prompt = match reply.get("prompt") {
        Some(val) if is_valid_structured_prompt_value(val, allow_object_prompt) => match val {
            Value::String(s) => s.trim().to_owned(),
            Value::Object(obj) => serde_json::to_string(obj)
                .map_err(|_| "enhancer returned an unserializable JSON object \"prompt\"")?,
            _ => unreachable!("validated by is_valid_structured_prompt_value"),
        },
        _ => {
            return Err(missing_prompt_err(allow_object_prompt));
        }
    };
    let params = (reply
        .get("params")
        .and_then(Value::as_object)
        .into_iter()
        .flatten())
    .filter_map(|(key, value)| {
        let spec = specs.iter().find(|spec| spec.name == *key)?;
        Some((key.clone(), sanitize_param_value(value, spec)?))
    })
    .collect();
    Ok((prompt, params))
}

fn extract_last_structured_envelope(
    text: &str,
    allow_object_prompt: bool,
) -> Option<Map<String, Value>> {
    let mut best = None;
    let mut cursor = 0usize;
    while let Some(rel) = text[cursor..].find('{') {
        let idx = cursor + rel;
        let mut de = serde_json::Deserializer::from_str(&text[idx..]).into_iter::<Value>();
        if let Some(Ok(Value::Object(map))) = de.next() {
            let consumed = de.byte_offset();
            if map.get("params").is_some_and(Value::is_object)
                && map
                    .get("prompt")
                    .is_some_and(|v| is_valid_structured_prompt_value(v, allow_object_prompt))
            {
                best = Some(map);
            }
            // Skip past the entire parsed top-level JSON object so nested objects inside
            // malformed or double-wrapped envelopes can never be extracted as standalone replies.
            cursor = idx + consumed.max(1);
        } else {
            cursor = idx + 1;
        }
    }
    best
}

/// The prompt and the sanitized `params` of a structured reply. Tries strict full-string JSON
/// first (accepting bare Ideogram JSON prompt objects with empty `params` and object `"prompt"`
/// fields strictly when `allow_object_prompt` is enabled), then falls back to scanning for a
/// prose-wrapped valid structured envelope (`{"prompt": ..., "params": {...}}`). Plain text
/// without any JSON envelope is returned as-is; anything else is rejected as a failed rewrite so
/// raw malformed JSON never leaks into diffusion models and stray `{"prompt": "..."}` quotes
/// inside prose sentences are never fished out as prompts.
fn parse_qwen4_structured_reply(
    raw: &str,
    specs: &[InferableParamSpec],
    allow_object_prompt: bool,
) -> std::result::Result<(String, BTreeMap<String, Value>), &'static str> {
    let cleaned = api::think::strip_think_blocks(raw);
    let text = strip_markdown_fence(&cleaned);
    if let Ok(Value::Object(reply)) = serde_json::from_str::<Value>(text) {
        if allow_object_prompt && is_valid_json_prompt_object(&reply) {
            let compact = serde_json::to_string(&reply)
                .map_err(|_| "enhancer returned an unserializable JSON prompt object")?;
            return Ok((compact, BTreeMap::new()));
        }
        return extract_structured_reply_fields(&reply, specs, allow_object_prompt);
    }
    if let Some(reply) = extract_last_structured_envelope(text, allow_object_prompt) {
        return extract_structured_reply_fields(&reply, specs, allow_object_prompt);
    }
    if holds_envelope(text) {
        return Err("enhancer returned a malformed JSON envelope");
    }
    Ok((raw.to_owned(), BTreeMap::new()))
}

/// What the second request for a plain-text rewrite says after the guide.
const ONCE_MORE_PLAIN: &str = "Your last answer could not be used. Answer with the finished prompt alone, in the format above. No notes, no analysis, nothing in bold, no negative prompt. Keep every media label, and word for word what the user put in quotation marks.";

/// What the second request for a structured JSON rewrite says after the guide.
const ONCE_MORE_STRUCTURED: &str = "Your last answer could not be used. Respond with ONLY the single valid JSON object {\"prompt\": \"...\", \"params\": {...}} matching the schema above (no markdown fences, no commentary, no notes, no analysis, nothing in bold, no negative prompt). Inside `prompt`, keep every required media label and word for word what the user put in quotation marks.";

/// What the second request for a structured JSON-dialect rewrite says after the guide.
const ONCE_MORE_STRUCTURED_JSON: &str = "Your last answer could not be used. Respond with ONLY the single valid JSON object {\"prompt\": {...}, \"params\": {...}} where `prompt` is the JSON prompt object matching the guide above (no markdown fences, no commentary, no notes, no analysis, nothing in bold, no negative prompt). Inside `prompt`, keep every required media label and word for word what the user put in quotation marks.";

fn retry_reason(err: &AuthorError) -> &str {
    match err {
        AuthorError::InvalidOp { detail, .. } => detail.as_str(),
        _ => "invalid rewrite output",
    }
}

fn normalize_text_match(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for word in s.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        for ch in word.chars() {
            let mapped = match ch {
                '\u{2018}' | '\u{2019}' => '\'',
                '\u{201C}' | '\u{201D}' => '"',
                _ => ch,
            };
            out.extend(mapped.to_lowercase());
        }
    }
    out
}

/// Returns the first `"type": "text"` entry in an Ideogram `text_to_image_v1` JSON prompt whose
/// `"text"` payload is empty or contains a line not present in the user's draft prompt.
fn unsolicited_ideogram_text(draft: &str, prompt_json: &str) -> Option<String> {
    let Value::Object(root) = serde_json::from_str::<Value>(prompt_json).ok()? else {
        return None;
    };
    let elements = root
        .get("compositional_deconstruction")
        .and_then(Value::as_object)
        .and_then(|cd| cd.get("elements"))
        .and_then(Value::as_array)?;
    let norm_draft = normalize_text_match(draft);
    for elem in elements {
        let Some(obj) = elem.as_object() else {
            continue;
        };
        if !obj
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|t| t.eq_ignore_ascii_case("text"))
        {
            continue;
        }
        let Some(raw_text) = obj.get("text").and_then(Value::as_str) else {
            return Some(String::new());
        };
        let mut saw_line = false;
        for line in raw_text
            .lines()
            .map(normalize_text_match)
            .filter(|line| !line.is_empty())
        {
            saw_line = true;
            if !norm_draft.contains(line.as_str()) {
                return Some(raw_text.trim().to_owned());
            }
        }
        if !saw_line {
            return Some(String::new());
        }
    }
    None
}

/// The prompt of Qwen4's `answer` to `canonical`, if a render can go by it, and the settings that `specs` ask for.
fn usable(
    canonical: &CanonicalPrompt,
    answer: &ChildCallResponse,
    specs: &[InferableParamSpec],
    allow_object_prompt: bool,
) -> Result<(String, BTreeMap<String, Value>)> {
    let unusable = |detail: String| AuthorError::InvalidOp { op: "enhance_invalid".into(), detail };
    check_finish_reason(answer.finish_reason.as_deref())?;
    let raw = answer.raw_text();
    let (prompt, params) = match specs {
        [] => (raw.to_owned(), BTreeMap::new()),
        _ if api::think::has_unclosed_think_block(raw) => return Err(unusable("enhancer returned an unclosed <think> block".into())),
        _ => parse_qwen4_structured_reply(raw, specs, allow_object_prompt).map_err(|why| unusable(why.to_owned()))?,
    };
    let prompt = validate_enhanced_output(canonical, &prompt).map_err(|why| unusable(why.to_string()))?;
    if holds_notes(&prompt) {
        return Err(unusable("enhancer returned its notes on the way to a prompt".into()));
    }
    if allow_object_prompt
        && let Some(invented) = unsolicited_ideogram_text(&canonical.prompt, &prompt)
    {
        let detail = if invented.is_empty() {
            r#"enhancer emitted an empty "type":"text" entry"#.into()
        } else {
            format!(
                r#"enhancer invented unsolicited "type":"text" entry {invented:?} not present in the user's draft"#
            )
        };
        return Err(unusable(detail));
    }
    Ok((prompt, params))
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
        let mut best: Option<(divide::Divided, Vec<divide::Wrong>)> = None;
        let mut unread = String::new();
        // One with something wrong is asked for once more, and told what. The better one goes.
        for attempt in 0..2 {
            let wrong = best.as_ref().map(|(_, wrong)| wrong.clone()).unwrap_or_default();
            let mut payload = divide::asked(&input.prompt, &input.segments, &input.pictures, &wrong);
            payload.insert("seed".into(), attempt.into());
            let env = ChildCallEnvelope::new(Value::Object(payload))
                .with_models(build_child_model_override("model", checkpoint, &[]));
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
        divided.warnings = wrong.iter().map(divide::Wrong::said).collect();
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
            duration_s: input.duration_s.filter(|d| d.is_finite() && *d > 0.0),
            generate_audio: input.generate_audio,
            hear_source_audio: input.hear_source_audio,
        };

        // 1. Cap every attached reference image at 1024 px long edge on CPU (0 GPU lease!).
        let raw_image_digests = collect_ordered_image_digests(&input, &media);
        let prepared = req.prepared::<PreparedEnhance>();
        let host_staged = req.host_resource::<StagedInputs>(STAGED_INPUTS_RESOURCE_KEY);
        let has_spool = has_child_spool(req);

        let mut capped_images: Vec<String> = Vec::with_capacity(raw_image_digests.len());
        let mut saved_files: Vec<SavedChildFile> = Vec::new();
        for digest in raw_image_digests {
            if has_spool
                && let Some(path) =
                    lookup_staged_path(&digest, prepared.as_deref(), host_staged.as_deref())
            {
                match cap_image_for_child(req, &path, &digest, ENHANCE_IMAGE_MAX_EDGE) {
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

        // When callers pass raw `images` without a `media` list, synthesize unlabeled image slots
        // for official inline `<Picture {n}>: <__media__>` formatting without imposing fake label
        // requirements on `validate_enhanced_output`.
        let official_canonical = if has_images
            && !canonical
                .media
                .iter()
                .any(|m| m.kind.eq_ignore_ascii_case("image"))
        {
            let mut with_slots = canonical.clone();
            with_slots.media = capped_images
                .iter()
                .enumerate()
                .map(|(idx, asset)| CanonicalMedia {
                    slot: idx + 1,
                    role: if idx == 0 {
                        "edit".to_owned()
                    } else {
                        "reference".to_owned()
                    },
                    kind: "image".to_owned(),
                    label: String::new(),
                    asset: asset.clone(),
                    description: None,
                })
                .collect();
            Some(with_slots)
        } else {
            None
        };

        let asked = official_canonical.as_ref().unwrap_or(&canonical);

        // Owner decision (2026-12-25 / cl-1629): `official` uses the pipeline's declared native
        // rewriter when present and falls back cleanly to `qwen4` otherwise.
        let official_plan = match input.mode {
            prompt_enhancer::EnhancerMode::Official => resolve_official_plan(
                input.target_model.as_deref(),
                asked,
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
            // When a non-zero seed is supplied (e.g. Refresh) on a greedy (`temperature == 0`)
            // official upsampler, lift to modest sampling so distinct seeds vary the rewrite.
            let (temperature, top_p) =
                if input.seed.is_some_and(|s| s != 0) && plan.temperature <= 0.0 {
                    (0.35, Some(0.9))
                } else {
                    (f64::from(plan.temperature), plan.top_p.map(f64::from))
                };
            payload.insert("temperature".into(), json!(temperature));
            if let Some(top_p) = top_p {
                payload.insert("top_p".into(), json!(top_p));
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
            if let Some(seed) = input.seed {
                payload.insert("seed".into(), json!(seed));
            }
            api::builtins::plain_sampling(plan.target, &mut payload);

            let env = ChildCallEnvelope::new(Value::Object(payload))
                .with_models(build_child_model_override("model", &plan.checkpoint, &plan.loras))
                .with_saved(saved_files);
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
            let unwrapped = match plan.unwrap {
                cozy_plugin_spec::NativeOutputUnwrapSpec::Ph3Upsampler => {
                    let validated =
                        cozy_plugin_spec::ph3_upsampler::validate_ph3_upsampler_output(
                            raw,
                            cozy_plugin_spec::ph3_upsampler::edits_picture_1(asked.is_edit(), asked.media.len()),
                        )
                        .ok_or_else(|| AuthorError::InvalidOp {
                            op: "enhance_invalid".into(),
                            detail: "P-H3-Image upsampler output is not in the form P-H3-Image reads"
                                .into(),
                        })?;
                    NativeUnwrapResult {
                        prompt: validated,
                        aspect_ratio: None,
                    }
                }
                other => {
                    let res = unwrap_native_output_structured(other, raw);
                    let expects_json = matches!(
                        other,
                        cozy_plugin_spec::NativeOutputUnwrapSpec::JsonField(_)
                            | cozy_plugin_spec::NativeOutputUnwrapSpec::LastJsonObject { .. }
                    );
                    if expects_json
                        && res.prompt.is_empty()
                        && !api::think::strip_think_blocks(raw).trim().is_empty()
                    {
                        return Err(AuthorError::InvalidOp {
                            op: "enhance_invalid".into(),
                            detail: "official enhancer returned a malformed JSON envelope".into(),
                        });
                    }
                    res
                }
            };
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
                params.insert("aspect_ratio".to_owned(), clean);
            }

            Ok(EnhanceOutput {
                prompt,
                rewriter: "official".to_owned(),
                checkpoint: plan.checkpoint,
                rewriter_label: Some(plan.label),
                params,
            })
        } else {
            // Default `"qwen4"` mode (and fallback when `mode == "official"` targets a model
            // without a declared native rewriter): resolve `PROMPT_GUIDE.md` -> invoke `_/qwen4/ask` -> validate.
            let guide = resolve_guide(input.guide.as_deref(), input.target_model.as_deref());
            let json_dialect = official::target_uses_json_dialect(input.target_model.as_deref());
            let system = if inferable_specs.is_empty() {
                guide
            } else {
                append_inferable_params_addendum(&guide, &inferable_specs, json_dialect)
            };
            let user_json = serde_json::to_string_pretty(&canonical)
                .unwrap_or_else(|_| canonical.prompt.clone());
            let checkpoint = input
                .checkpoint
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| default_qwen4_checkpoint())
                .to_owned();

            let mut payload = Map::new();
            payload.insert("prompt".into(), Value::String(user_json));
            payload.insert("system".into(), Value::String(system.clone()));
            if !capped_images.is_empty() {
                payload.insert(
                    "images".into(),
                    Value::Array(capped_images.into_iter().map(Value::String).collect()),
                );
            }
            payload.insert("max_edge".into(), json!(ENHANCE_IMAGE_MAX_EDGE));
            payload.insert("thinking".into(), Value::Bool(false));
            payload.insert("max_tokens".into(), json!(2048));
            payload.insert("temperature".into(), json!(0.35));
            payload.insert("top_p".into(), json!(0.9));
            payload.insert("top_k".into(), json!(40));
            if let Some(seed) = input.seed {
                payload.insert("seed".into(), json!(seed));
            }
            api::builtins::plain_sampling("qwen4/ask", &mut payload);

            // A rewrite that can't be used is asked for once more, with the concise reason and a
            // perturbed seed, while preserving the active plain vs structured JSON contract.
            let base_seed = payload.get("seed").and_then(Value::as_u64).unwrap_or(0);
            let mut unusable: Option<AuthorError> = None;
            for attempt in 0..2u64 {
                if attempt == 0 {
                    payload.insert("system".into(), Value::String(system.clone()));
                    payload.insert("seed".into(), json!(base_seed));
                } else {
                    let retry_guidance = if inferable_specs.is_empty() {
                        ONCE_MORE_PLAIN
                    } else if json_dialect {
                        ONCE_MORE_STRUCTURED_JSON
                    } else {
                        ONCE_MORE_STRUCTURED
                    };
                    let why = unusable.as_ref().map_or("invalid rewrite", retry_reason);
                    payload.insert(
                        "system".into(),
                        Value::String(format!("{system}\n\n{retry_guidance} Reason: {why}.")),
                    );
                    payload.insert("seed".into(), json!(base_seed.wrapping_add(attempt)));
                }
                let env = ChildCallEnvelope::new(Value::Object(payload.clone()))
                    .with_models(build_child_model_override("model", &checkpoint, &input.loras))
                    .with_saved(saved_files.clone());
                match usable(
                    &canonical,
                    &req.spawn(QWEN4_ASK_OP, env).await?,
                    &inferable_specs,
                    json_dialect,
                ) {
                    Ok((prompt, params)) => {
                        return Ok(EnhanceOutput {
                            prompt,
                            rewriter: "qwen4".to_owned(),
                            checkpoint,
                            rewriter_label: Some("Qwen-4".to_owned()),
                            params,
                        });
                    }
                    Err(why) => unusable = Some(why),
                }
            }
            Err(unusable.expect("asked twice"))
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
    use strassen_model::{
        HostAuthorSession, LocalRunHarness, PrepareMeta, SPOOL_DIR_RESOURCE_KEY,
    };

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
            let again = self.captured.lock().unwrap().last().is_some_and(|call| {
                call.payload["payload"]["system"]
                    .as_str()
                    .is_some_and(|system| {
                        system.contains(ONCE_MORE_PLAIN)
                            || system.contains(ONCE_MORE_STRUCTURED)
                            || system.contains(ONCE_MORE_STRUCTURED_JSON)
                    })
            });
            let response = self.response.lock().unwrap();
            let body = response.get("again").filter(|_| again).unwrap_or(&response).to_string();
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
        assert_eq!(calls[0].payload[strassen_model::child_call::SERVING_ENVELOPE_MARKER], json!(true));
        assert_eq!(calls[0].payload["payload"]["thinking"], json!(false));
        assert_eq!(calls[0].payload["payload"]["max_edge"], json!(1024));
        assert!(
            calls[0].payload["payload"]["system"]
                .as_str()
                .unwrap()
                .contains("<Picture 1>")
        );
        // Verify oversized 2048x1024 image was capped at 1024 px and attached via __cozy_saved__.
        let saved = calls[0].payload[strassen_model::child_call::SERVING_SAVED_KEY]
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
        let out = build_child_model_override(
            "model",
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
    fn parse_canonical_media_preserves_lenient_defaults_and_trimming() {
        let parsed = parse_canonical_media(&[
            json!("not-an-object"),
            json!({
                "slot": 0,
                "role": "  ",
                "kind": 42,
                "label": " <Picture 2> ",
                "asset": "  sha256:abcd  ",
                "description": "   "
            }),
            json!({
                "slot": 7,
                "role": " edit ",
                "kind": " video ",
                "label": "<Video 1>",
                "asset": "sha256:ef01",
                "description": "  walking dog  "
            }),
        ]);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].slot, 2);
        assert_eq!(parsed[0].role, "reference");
        assert_eq!(parsed[0].kind, "image");
        assert_eq!(parsed[0].label, " <Picture 2> ");
        assert_eq!(parsed[0].asset, "sha256:abcd");
        assert_eq!(parsed[0].description, None);
        assert_eq!(parsed[1].slot, 7);
        assert_eq!(parsed[1].role, "edit");
        assert_eq!(parsed[1].kind, "video");
        assert_eq!(parsed[1].label, "<Video 1>");
        assert_eq!(parsed[1].asset, "sha256:ef01");
        assert_eq!(parsed[1].description.as_deref(), Some("walking dog"));
    }

    #[test]
    fn enhance_qwen4_structured_reply_is_the_object_or_plain_text_or_a_failed_rewrite() {
        let dir = tempfile::tempdir().expect("tempdir");
        let inferable = json!([
            {
                "name": "aspect_ratio",
                "type": "aspect_ratio",
                "min_ratio": 0.0625,
                "max_ratio": 16.0
            },
            {
                "name": "duration_s",
                "type": "float",
                "min": 5.0,
                "max": 15.0,
                "default": 5.0
            }
        ]);
        let req = json!({
            "prompt": "a wide panoramic sunset over alpine peaks",
            "target_model": "qwen-image-2/image",
            "inferable_params": inferable,
        });

        // 1. The object, thought about and fenced, and it drops unknown/out-of-range keys cleanly.
        let (ok, calls) = run_enhance_with_mock(
            req.clone(),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": [
                    "<think>user wants panoramic</think>\n```json\n{\"prompt\":\"A sweeping wide panoramic golden sunset over jagged snow-capped alpine peaks.\",\"params\":{\"aspect_ratio\":\"16:9\",\"duration_s\":999,\"undeclared\":\"evil\"}}\n```"
                ],
                "finish_reason": "stop"
            }),
        );
        let out: EnhanceOutput = serde_json::from_value(ok.expect("structured enhance succeeds")).unwrap();
        assert_eq!(
            out.prompt,
            "A sweeping wide panoramic golden sunset over jagged snow-capped alpine peaks."
        );
        assert_eq!(out.params.len(), 1);
        assert_eq!(out.params.get("aspect_ratio"), Some(&json!("16:9")));
        assert!(!out.params.contains_key("duration_s"));
        assert!(!out.params.contains_key("undeclared"));
        assert!(
            calls[0].payload["payload"]["system"]
                .as_str()
                .unwrap()
                .contains("Structured Output & Parameter Inference")
        );

        // 2. Falls back cleanly to plain text when Qwen-4 ignores JSON envelope (even with incidental `{x}`).
        let (plain_ok, _) = run_enhance_with_mock(
            req.clone(),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": ["A sweeping panoramic sunset over snow-dusted alpine ridges with a trail marker reading {x}."],
                "finish_reason": "stop"
            }),
        );
        let plain_out: EnhanceOutput =
            serde_json::from_value(plain_ok.expect("plain fallback succeeds")).unwrap();
        assert_eq!(
            plain_out.prompt,
            "A sweeping panoramic sunset over snow-dusted alpine ridges with a trail marker reading {x}."
        );
        assert!(plain_out.params.is_empty());

        // 2b. Multi-byte UTF-8 (CJK / leading emoji) plain-text fallback must never panic on prefix check.
        for utf8_plain in [
            "夕阳下的雪山全景，金色余晖洒满群峰。",
            "🌅✨ Golden sunset light over alpine ridges.",
        ] {
            let (utf8_ok, _) = run_enhance_with_mock(
                req.clone(),
                StagedInputs::new(),
                dir.path().to_path_buf(),
                json!({ "texts": [utf8_plain], "finish_reason": "stop" }),
            );
            let utf8_out: EnhanceOutput =
                serde_json::from_value(utf8_ok.expect("UTF-8 plain fallback succeeds")).unwrap();
            assert_eq!(utf8_out.prompt, utf8_plain);
            assert!(utf8_out.params.is_empty());
        }

        // 2c. Prose-wrapped valid structured JSON envelope (`{"prompt": ..., "params": {...}}`)
        //     extracts cleanly on Attempt 1 without falling into retry.
        for prose_wrapped in [
            r#"Here is the enhanced prompt: {"prompt":"A wide alpine sunset at dusk.","params":{"aspect_ratio":"16:9"}}"#,
            r#"{"prompt":"A wide alpine sunset at dusk.","params":{"aspect_ratio":"16:9"}} Note: {chose wide framing}"#,
        ] {
            let (wrapped_ok, wrapped_calls) = run_enhance_with_mock(
                req.clone(),
                StagedInputs::new(),
                dir.path().to_path_buf(),
                json!({ "texts": [prose_wrapped], "finish_reason": "stop" }),
            );
            let wrapped_out: EnhanceOutput =
                serde_json::from_value(wrapped_ok.expect("prose-wrapped JSON parses on Attempt 1"))
                    .unwrap();
            assert_eq!(wrapped_calls.len(), 1);
            assert_eq!(wrapped_out.prompt, "A wide alpine sunset at dusk.");
            assert_eq!(wrapped_out.params.get("aspect_ratio"), Some(&json!("16:9")));
        }

        // 3. Anything else that holds the object or a part of it is a failed rewrite, never a prompt.
        for bad in [
            r#"{"prompt":"A wide sunset.","params":{"aspect_ratio":"16:9""#,
            r#"{"params":{"aspect_ratio":"16:9"}}"#,
            "```json\n{\"prompt\": broken}\n```",
            r#"{"prompt":{"summary":"A wide sunset."},"params":{}}"#,
            r#"Enhanced result: {"prompt":"A wide sunset.","params":{"duration_s":10"#,
            r#"Enhanced result: {"pro"#,
            "{'prompt': 'A wide sunset.', 'params': {'duration_s': 10}}",
            r#""prompt": "A wide sunset.", "params": {"duration_s": 10}"#,
            "{\"prompt\":\"summary:\nA wide sunset.\",\"params\":{}}",
            r#"A terminal shows the line {"prompt": "login"} in green letters, rain on the window."#,
        ] {
            let (answer, _) = run_enhance_with_mock(
                req.clone(),
                StagedInputs::new(),
                dir.path().to_path_buf(),
                json!({ "texts": [bad], "finish_reason": "stop" }),
            );
            assert!(answer.is_err(), "{bad} became {answer:?}");
        }
    }

    #[test]
    fn a_rewrite_that_cant_be_used_is_asked_for_once_more() {
        let dir = tempfile::tempdir().expect("tempdir");
        let notes = "1.  **Analyze the Request:**\n    *   **User Prompt:** \"a red moth\"\n\nA red moth on black velvet.";
        let ask = |again: &str| {
            let request = json!({"prompt": "a red moth", "target_model": "flux.3-klein/image", "seed": 41});
            let (answer, calls) = run_enhance_with_mock(request, StagedInputs::new(), dir.path().to_path_buf(), json!({"texts": [notes], "finish_reason": "stop", "again": {"texts": [again], "finish_reason": "stop"}}));
            (answer.map(|answer| serde_json::from_value::<EnhanceOutput>(answer).unwrap().prompt), calls)
        };
        let (prompt, calls) = ask("A red moth rests on black velvet.");
        assert_eq!(prompt.unwrap(), "A red moth rests on black velvet.");
        assert_eq!(calls.len(), 2);
        let second_sys = calls[1].payload["payload"]["system"].as_str().unwrap();
        assert!(second_sys.contains(ONCE_MORE_PLAIN));
        assert!(
            second_sys.contains("Reason: enhancer returned its notes on the way to a prompt."),
            "retry prompt must include concise rejection reason: {second_sys}"
        );
        assert_eq!(calls[0].payload["payload"]["seed"], json!(41));
        assert_eq!(calls[1].payload["payload"]["seed"], json!(42));
        let (prompt, calls) = ask(notes);
        assert!(prompt.is_err());
        assert_eq!(calls.len(), 2);
    }

    #[test]
    fn structured_retry_preserves_json_schema_passes_reason_and_perturbs_seed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let req = json!({
            "prompt": "a wide panoramic alpine valley at sunrise",
            "target_model": "qwen-image-2/image",
            "seed": 7,
            "inferable_params": [{
                "name": "aspect_ratio",
                "type": "aspect_ratio",
                "min_ratio": 0.0625,
                "max_ratio": 16.0
            }]
        });
        let (ok, calls) = run_enhance_with_mock(
            req,
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": ["{\"prompt\": \"truncated"],
                "finish_reason": "stop",
                "again": {
                    "texts": ["{\"prompt\":\"A sweeping wide panoramic sunrise over an alpine valley.\",\"params\":{\"aspect_ratio\":\"16:9\"}}"],
                    "finish_reason": "stop"
                }
            }),
        );
        let out: EnhanceOutput =
            serde_json::from_value(ok.expect("structured retry must succeed")).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(out.prompt, "A sweeping wide panoramic sunrise over an alpine valley.");
        assert_eq!(out.params.get("aspect_ratio"), Some(&json!("16:9")));
        let retry_sys = calls[1].payload["payload"]["system"].as_str().unwrap();
        assert!(
            retry_sys.contains(ONCE_MORE_STRUCTURED),
            "structured retry must use structured JSON guidance: {retry_sys}"
        );
        assert!(
            !retry_sys.contains(ONCE_MORE_PLAIN),
            "structured retry must NOT contradict JSON schema with plain-text-only ONCE_MORE_PLAIN"
        );
        assert!(
            retry_sys.contains("Reason: enhancer returned a malformed JSON envelope."),
            "structured retry must include concise rejection reason: {retry_sys}"
        );
        assert_eq!(calls[0].payload["payload"]["seed"], json!(7));
        assert_eq!(calls[1].payload["payload"]["seed"], json!(8));
    }

    #[test]
    fn enhance_official_minimax_h3_image_extracts_aspect_ratio_recovers_quotes_and_rejects_broken_json() {
        let dir = tempfile::tempdir().expect("tempdir");
        let req = json!({
            "prompt": "a storefront sign saying OPEN at dusk",
            "mode": "official",
            "target_model": "minimax-h3-image/generate",
            "inferable_params": [{
                "name": "aspect_ratio",
                "type": "aspect_ratio",
                "min_ratio": 0.42857142857142855,
                "max_ratio": 2.3333333333333335
            }]
        });

        // 1. Loose quote recovery + target_aspect_ratio extraction in Official mode.
        let (ok, _) = run_enhance_with_mock(
            req.clone(),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": ["<think>plan</think>{\"expanded_caption\": \"A glowing storefront sign reading \"OPEN\" at dusk.\", \"target_aspect_ratio\": \"16:9\"}"],
                "finish_reason": "stop"
            }),
        );
        let out: EnhanceOutput =
            serde_json::from_value(ok.expect("loose typography quotes recover cleanly")).unwrap();
        assert_eq!(out.prompt, r#"A glowing storefront sign reading "OPEN" at dusk."#);
        assert_eq!(out.params.get("aspect_ratio"), Some(&json!("16:9")));

        // 2. Irrecoverably broken JSON envelope is rejected as malformed JSON (never leaked raw).
        let (err, _) = run_enhance_with_mock(
            req.clone(),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": ["{\"expanded_caption\": \"Truncated caption without closing"],
                "finish_reason": "stop"
            }),
        );
        let err_msg = err.expect_err("broken official JSON envelope must fail cleanly").to_string();
        assert!(
            err_msg.contains("malformed JSON envelope"),
            "expected malformed JSON diagnostic, got {err_msg}"
        );

        // 3. Think-only response still reports empty output (not malformed JSON).
        let (empty_err, _) = run_enhance_with_mock(
            req,
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": ["<think>only reasoning</think>   "],
                "finish_reason": "stop"
            }),
        );
        let empty_msg = empty_err.expect_err("think-only official response must fail").to_string();
        assert!(
            empty_msg.contains("empty output"),
            "think-only response must report empty output, got {empty_msg}"
        );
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
        assert_eq!(out_infer.params.get("aspect_ratio"), Some(&json!("16:9")));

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

    #[test]
    fn enhance_official_ph3_i2i_formats_inline_and_validates_with_parse_ph3_upsampler_answer() {
        let dir = tempfile::tempdir().expect("tempdir");
        let req = json!({
            "prompt": "change the coat in <Picture 1> to deep emerald velvet",
            "mode": "official",
            "target_model": "p-h3-image/generate",
            "media": [{
                "slot": 1,
                "role": "edit",
                "kind": "image",
                "label": "<Picture 1>",
                "asset": "sha256:1111"
            }]
        });

        // 1. Valid post-thinking edit paragraph (as emitted by qwen3.5/ask after splitting Part::Thinking).
        let (ok_single, calls) = run_enhance_with_mock(
            req.clone(),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": ["Edit <Picture 1>. Replace the coat with deep emerald velvet tailored cleanly to the torso. Keep the pose, facial expression, background, and soft lighting unchanged."],
                "finish_reason": "stop"
            }),
        );
        let out: EnhanceOutput =
            serde_json::from_value(ok_single.expect("valid ph3 edit must succeed")).unwrap();
        assert_eq!(out.rewriter, "official");
        assert!(out.prompt.starts_with("Edit <Picture 1>."));
        assert_eq!(
            calls[0].payload["payload"]["prompt"],
            json!("<Picture 1>: <__media__>Edit <Picture 1>. change the coat in <Picture 1> to deep emerald velvet")
        );

        // 2. Valid raw `<think>...</think>` + 6-section brief also succeeds.
        let six_section = "<think>Preserve subject identity and replace coat.</think>\n\
subject_definitions:\n\
<Picture 1> is the portrait subject.\n\
summary:\n\
[keyframe completion] Replace the coat on <Picture 1> with emerald velvet.\n\
retention_analysis:\n\
<Picture 1> (subject): fully_preserved - Keep face, pose, and lighting unchanged.\n\
detailed_description:\n\
The subject wears a deep emerald velvet coat while everything else stays identical.\n\
overall_soundscape:\n\
N/A\n\
non_diegetic_music:\n\
N/A";
        let (ok_brief, _) = run_enhance_with_mock(
            req.clone(),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({ "texts": [six_section], "finish_reason": "stop" }),
        );
        let out_brief: EnhanceOutput =
            serde_json::from_value(ok_brief.expect("valid 6-section ph3 brief must succeed")).unwrap();
        assert!(out_brief.prompt.starts_with("subject_definitions:"));

        // 3. Invalid edit forms (missing "Keep", wrong prefix, too short, multiline non-section)
        //    must fail with `enhance_invalid` so Calcifer falls back cleanly to the raw prompt.
        for bad in [
            "Edit <Picture 1>. Replace the coat with deep emerald velvet.",
            "Replace the coat on <Picture 1> with deep emerald velvet. Keep pose identical.",
            "Edit <Picture 1>. Change coat.\nKeep the rest unchanged.",
            "Edit <Picture 1>. Keep.",
            "<think>a</think>extra</think>Edit <Picture 1>. Keep everything else unchanged here.",
        ] {
            let (err, _) = run_enhance_with_mock(
                req.clone(),
                StagedInputs::new(),
                dir.path().to_path_buf(),
                json!({ "texts": [bad], "finish_reason": "stop" }),
            );
            assert!(
                err.is_err(),
                "malformed P-H3 upsampler edit output must be rejected for fallback: {bad:?}"
            );
        }

        // A picture that's only used asks for no edit, and its answer needn't be one.
        let mut plain = req.clone();
        plain["prompt"] = json!("<Picture 1> reads in a cafe");
        plain["media"][0]["role"] = json!("reference");
        let answer = "<Picture 1> sits by the window of a small cafe and reads a paperback in warm afternoon light.";
        let (ok_plain, calls) = run_enhance_with_mock(
            plain,
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({ "texts": [answer], "finish_reason": "stop" }),
        );
        let out: EnhanceOutput = serde_json::from_value(ok_plain.expect("no edit is asked for")).unwrap();
        assert_eq!(out.prompt, answer);
        assert_eq!(calls[0].payload["payload"]["prompt"], json!("<Picture 1>: <__media__><Picture 1> reads in a cafe"));

        // 4. Raw `images` without explicit `media` still emits inline `<Picture 1>: <__media__>Edit <Picture 1>. `.
        let raw_img_path = dir.path().join("raw.webp");
        let tiny_webp = strassen_media::encode_webp_rgba(&vec![180u8; 32 * 32 * 4], 32, 32).unwrap();
        std::fs::write(&raw_img_path, &tiny_webp).unwrap();
        let raw_digest = format!("sha256:{}", hex::encode(Sha256::digest(&tiny_webp)));
        let mut raw_staged = StagedInputs::new();
        raw_staged.insert(ResolvedStagedMedia::from_path(
            raw_digest.clone(),
            MediaKind::Image,
            raw_img_path,
        ));
        let raw_images_req = json!({
            "prompt": "make it snowy winter",
            "mode": "official",
            "target_model": "p-h3-image/generate",
            "images": [raw_digest]
        });
        let (ok_raw_imgs, raw_calls) = run_enhance_with_mock(
            raw_images_req,
            raw_staged,
            dir.path().to_path_buf(),
            json!({
                "texts": ["Edit <Picture 1>. Add gentle winter snow across the scene. Keep the subject and framing identical."],
                "finish_reason": "stop"
            }),
        );
        assert!(ok_raw_imgs.is_ok(), "{ok_raw_imgs:?}");
        assert_eq!(
            raw_calls[0].payload["payload"]["prompt"],
            json!("<Picture 1>: <__media__>Edit <Picture 1>. make it snowy winter")
        );
    }

    #[test]
    fn enhance_qwen4_uses_2048_max_tokens_and_forwards_duration_and_audio_flags() {
        let dir = tempfile::tempdir().expect("tempdir");
        let req = json!({
            "prompt": "A woman walks steadily down a rain-slicked alley.",
            "target_model": "minimax-h3/generate",
            "duration_s": 15.0,
            "generate_audio": true,
            "hear_source_audio": false
        });

        let (ok, calls) = run_enhance_with_mock(
            req,
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": [
                    "integrated_multimodal_description: [Shot 1] One continuous unbroken single take with zero camera cuts or scene transitions. The woman remains silent with lips closed as she walks down the rain-slicked alley.\n\noverall_soundscape: No dialogue, speech, or human vocalizations; only steady rain and soft footsteps.\n\nnon_diegetic_music: N/A"
                ],
                "finish_reason": "stop"
            }),
        );
        let out: EnhanceOutput =
            serde_json::from_value(ok.expect("valid silent 15s rewrite succeeds")).unwrap();
        assert!(out.prompt.contains("One continuous unbroken single take"));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].payload["payload"]["max_tokens"], json!(2048));
        let sent_user_json: Value = serde_json::from_str(
            calls[0].payload["payload"]["prompt"]
                .as_str()
                .expect("user JSON prompt"),
        )
        .expect("parse canonical JSON forwarded to Qwen-4");
        assert_eq!(sent_user_json["duration_s"], json!(15.0));
        assert_eq!(sent_user_json["generate_audio"], json!(true));
        assert_eq!(sent_user_json["hear_source_audio"], json!(false));
    }

    #[test]
    fn a_rewrite_keeps_its_spoken_lines_whatever_the_language() {
        for (prompt, line) in [
            ("Un homme crie « Au revoir, Paris ! » sur un toit, dix secondes, format carré", "[French] Au revoir, Paris !"),
            ("Мужчина говорит: «Привет, я дома!»", "[Russian] Привет, я дома!"),
        ] {
            let dir = tempfile::tempdir().expect("tempdir");
            let rewrite = format!(
                "integrated_multimodal_description: [Shot 1] A man (S1) calls out: <d>{line}</d> He lowers his arms.\n\noverall_soundscape: Wind.\n\nnon_diegetic_music: N/A"
            );
            let (answer, _) = run_enhance_with_mock(
                json!({ "prompt": prompt, "target_model": "minimax-h3/generate", "generate_audio": true }),
                StagedInputs::new(),
                dir.path().to_path_buf(),
                json!({ "texts": [rewrite], "finish_reason": "stop" }),
            );
            let out: EnhanceOutput = serde_json::from_value(answer.expect(prompt)).unwrap();
            assert_eq!(out.prompt, rewrite);
        }
    }

    #[test]
    fn enhance_seed_override_replaces_plain_sampling_zero_on_qwen4_and_official_branches() {
        let dir = tempfile::tempdir().expect("tempdir");

        // 1. Qwen-4 default (no seed) keeps plain_sampling's `seed: 0`.
        let (_, qwen_default_calls) = run_enhance_with_mock(
            json!({
                "prompt": "a red fox in snow",
                "target_model": "minimax-h3-image/generate"
            }),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({ "texts": ["A red fox standing alert in crisp winter snow."], "finish_reason": "stop" }),
        );
        assert_eq!(qwen_default_calls[0].payload["payload"]["seed"], json!(0));

        // 2. Qwen-4 with explicit `seed: 123` overrides `seed: 0` cleanly.
        let (_, qwen_seeded_calls) = run_enhance_with_mock(
            json!({
                "prompt": "a red fox in snow",
                "target_model": "minimax-h3-image/generate",
                "seed": 123
            }),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({ "texts": ["A red fox walking softly through fresh winter snow."], "finish_reason": "stop" }),
        );
        assert_eq!(qwen_seeded_calls[0].payload["payload"]["seed"], json!(123));
        assert_eq!(qwen_seeded_calls[0].payload["payload"]["temperature"], json!(0.35));

        // 3. Official branch (`qwen-image-2/image`, temperature 0.4): `seed: None` keeps `0`,
        //    `seed: 123` forwards `123` and keeps `temperature: 0.4`.
        let official_reply = json!({
            "texts": ["{\"rewritten_prompt\":\"A glowing neon market alley at night.\"}"],
            "finish_reason": "stop"
        });
        let (_, off_default_calls) = run_enhance_with_mock(
            json!({
                "prompt": "a neon market at night",
                "mode": "official",
                "target_model": "qwen-image-2/image"
            }),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            official_reply.clone(),
        );
        assert_eq!(off_default_calls[0].payload["payload"]["seed"], json!(0));

        let (_, off_seeded_calls) = run_enhance_with_mock(
            json!({
                "prompt": "a neon market at night",
                "mode": "official",
                "target_model": "qwen-image-2/image",
                "seed": 123
            }),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            official_reply,
        );
        assert_eq!(off_seeded_calls[0].payload["payload"]["seed"], json!(123));
        assert!((off_seeded_calls[0].payload["payload"]["temperature"].as_f64().unwrap() - 0.4).abs() < 1e-6);

        // 4. Greedy official branch (`p-h3-image/generate`, temperature 0.0): `seed: None` and
        //    explicit `seed: 0` both stay greedy (`0.0`, `seed: 0`); non-zero `seed: 123` lifts
        //    temperature to `0.35`, `top_p: 0.9` so Refresh produces distinct completions.
        let ph3_reply = json!({
            "texts": ["A candid photograph of a red fox in winter snow."],
            "finish_reason": "stop"
        });
        let (_, ph3_default_calls) = run_enhance_with_mock(
            json!({
                "prompt": "a red fox in snow",
                "mode": "official",
                "target_model": "p-h3-image/generate"
            }),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            ph3_reply.clone(),
        );
        assert_eq!(ph3_default_calls[0].payload["payload"]["seed"], json!(0));
        assert_eq!(ph3_default_calls[0].payload["payload"]["temperature"], json!(0.0));

        let (_, ph3_zero_seed_calls) = run_enhance_with_mock(
            json!({
                "prompt": "a red fox in snow",
                "mode": "official",
                "target_model": "p-h3-image/generate",
                "seed": 0
            }),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            ph3_reply.clone(),
        );
        assert_eq!(ph3_zero_seed_calls[0].payload["payload"]["seed"], json!(0));
        assert_eq!(ph3_zero_seed_calls[0].payload["payload"]["temperature"], json!(0.0));

        let (_, ph3_seeded_calls) = run_enhance_with_mock(
            json!({
                "prompt": "a red fox in snow",
                "mode": "official",
                "target_model": "p-h3-image/generate",
                "seed": 123
            }),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            ph3_reply,
        );
        assert_eq!(ph3_seeded_calls[0].payload["payload"]["seed"], json!(123));
        assert_eq!(ph3_seeded_calls[0].payload["payload"]["temperature"], json!(0.35));
        assert_eq!(ph3_seeded_calls[0].payload["payload"]["top_p"], json!(0.9));
    }

    #[test]
    fn enhance_ideogram_json_dialect_accepts_object_prompt_and_bare_ideogram_json() {
        let dir = tempfile::tempdir().expect("tempdir");
        let inferable = json!([{
            "name": "aspect_ratio",
            "type": "aspect_ratio",
            "min_ratio": 0.16666666666666666,
            "max_ratio": 6.0
        }]);
        let req_t2i = json!({
            "prompt": "a wide poster reading OPEN in red neon",
            "mode": "official",
            "target_model": "ideogram-4-6/image",
            "inferable_params": inferable,
        });

        // 1. JSON object under `"prompt"` + inferred `"params"` succeeds cleanly and system
        //    addendum instructs JSON-dialect wrapping (without affecting non-JSON guides).
        let t2i_obj = json!({
            "high_level_description": "A wide red neon poster reading OPEN at night.",
            "compositional_deconstruction": {
                "background": "Deep matte charcoal wall.",
                "elements": [{"type": "text", "text": "OPEN", "desc": "Glowing red neon letters centered."}]
            }
        });
        let envelope = json!({ "prompt": t2i_obj, "params": { "aspect_ratio": "16:9" } }).to_string();
        let (ok, calls) = run_enhance_with_mock(
            req_t2i.clone(),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({ "texts": [envelope], "finish_reason": "stop" }),
        );
        let out: EnhanceOutput =
            serde_json::from_value(ok.expect("object prompt must succeed for ideogram-4-6")).unwrap();
        assert_eq!(out.rewriter, "qwen4");
        assert_eq!(serde_json::from_str::<Value>(&out.prompt).unwrap(), t2i_obj);
        assert_eq!(out.params.get("aspect_ratio"), Some(&json!("16:9")));
        assert!(
            calls[0].payload["payload"]["system"]
                .as_str()
                .unwrap()
                .contains(r#"{"prompt": {<JSON prompt object matching the guide above>}"#)
        );

        // 2. Bare T2I Ideogram JSON object without `"prompt"`/`"params"` succeeds with empty params.
        let (bare_ok, _) = run_enhance_with_mock(
            req_t2i.clone(),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({ "texts": [t2i_obj.to_string()], "finish_reason": "stop" }),
        );
        let bare_out: EnhanceOutput =
            serde_json::from_value(bare_ok.expect("bare T2I Ideogram JSON must succeed")).unwrap();
        assert_eq!(serde_json::from_str::<Value>(&bare_out.prompt).unwrap(), t2i_obj);
        assert!(bare_out.params.is_empty());

        // 3. Bare I2I `instruction_caption` Ideogram JSON object preserves `image 1` label check.
        let req_i2i = json!({
            "prompt": "make image 1 snowy",
            "target_model": "ideogram-4-6/generate",
            "media": [{
                "slot": 1,
                "role": "edit",
                "kind": "image",
                "label": "image 1",
                "asset": "sha256:1111"
            }],
            "inferable_params": inferable,
        });
        let i2i_obj = json!({
            "instruction_caption": {
                "high_level_instruction": "Add falling winter snow across image 1.",
                "content_change_instructions": [{"type": "background_variation", "desc": "Cover the street in image 1 with fresh snow."}],
                "content_that_stay_the_same": [{"type": "object_reference:object_same", "desc": "Keep buildings in image 1 unchanged."}],
                "style_change_instructions": [],
                "style_that_stay_the_same": []
            }
        });
        let (i2i_ok, _) = run_enhance_with_mock(
            req_i2i,
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({ "texts": [i2i_obj.to_string()], "finish_reason": "stop" }),
        );
        let i2i_out: EnhanceOutput =
            serde_json::from_value(i2i_ok.expect("bare I2I Ideogram JSON must succeed")).unwrap();
        assert_eq!(serde_json::from_str::<Value>(&i2i_out.prompt).unwrap(), i2i_obj);
        assert!(i2i_out.params.is_empty());

        // 4. Ideogram rejects empty, wrong-schema, double-wrapped (bare and prose-wrapped), and
        //    incomplete I2I objects missing `high_level_instruction`.
        for bad_ideogram in [
            r#"{"prompt":{},"params":{"aspect_ratio":"16:9"}}"#,
            r#"{"prompt":{"high_level_description":""},"params":{"aspect_ratio":"16:9"}}"#,
            r#"{"prompt":{"summary":"A neon poster."},"params":{"aspect_ratio":"16:9"}}"#,
            r#"{"prompt":{"prompt":"A neon poster.","params":{}},"params":{"aspect_ratio":"16:9"}}"#,
            r#"Here it is: {"prompt":{"prompt":"A neon poster.","params":{}},"params":{"aspect_ratio":"16:9"}}"#,
            r#"{"prompt":{"instruction_caption":{"content_change_instructions":[]}},"params":{}}"#,
            r#"{"instruction_caption":{"high_level_instruction":"   ","content_change_instructions":[]}}"#,
        ] {
            let (err, _) = run_enhance_with_mock(
                req_t2i.clone(),
                StagedInputs::new(),
                dir.path().to_path_buf(),
                json!({ "texts": [bad_ideogram], "finish_reason": "stop" }),
            );
            assert!(err.is_err(), "malformed Ideogram JSON must be rejected: {bad_ideogram}");
        }

        // 5. Non-JSON models (`qwen-image-2/image`) strictly reject both bare and nested Ideogram JSON.
        let req_non_json = json!({
            "prompt": "a wide poster reading OPEN in red neon",
            "target_model": "qwen-image-2/image",
            "inferable_params": inferable,
        });
        for ideogram_reply in [t2i_obj.to_string(), envelope.clone()] {
            let (err, _) = run_enhance_with_mock(
                req_non_json.clone(),
                StagedInputs::new(),
                dir.path().to_path_buf(),
                json!({ "texts": [ideogram_reply], "finish_reason": "stop" }),
            );
            assert!(err.is_err(), "non-JSON target must reject Ideogram JSON object reply");
        }

        // 6. Retry on Ideogram JSON-dialect target sends `ONCE_MORE_STRUCTURED_JSON` with matching
        //    object-prompt reason (never contradicting with "non-empty string") and succeeds on Attempt 2.
        let (retry_ok, retry_calls) = run_enhance_with_mock(
            req_t2i,
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": [r#"{"prompt":{"summary":"wrong schema"},"params":{}}"#],
                "finish_reason": "stop",
                "again": { "texts": [envelope], "finish_reason": "stop" }
            }),
        );
        let retry_out: EnhanceOutput =
            serde_json::from_value(retry_ok.expect("Ideogram JSON retry must succeed on Attempt 2"))
                .unwrap();
        assert_eq!(retry_calls.len(), 2);
        assert!(retry_out.prompt.starts_with(r#"{"high_level_description":"#));
        assert_eq!(retry_out.params.get("aspect_ratio"), Some(&json!("16:9")));
        let retry_sys = retry_calls[1].payload["payload"]["system"].as_str().unwrap();
        assert!(
            retry_sys.contains(ONCE_MORE_STRUCTURED_JSON),
            "JSON-dialect retry must use ONCE_MORE_STRUCTURED_JSON: {retry_sys}"
        );
        assert!(
            retry_sys.contains(r#"Reason: enhancer returned a JSON object without a valid JSON prompt object under "prompt"."#),
            "JSON-dialect retry must carry object-prompt reason: {retry_sys}"
        );
        assert!(
            !retry_sys.contains("non-empty string"),
            "JSON-dialect retry must not contradict itself with 'non-empty string': {retry_sys}"
        );
    }

    #[test]
    fn enhance_ideogram_rejects_unsolicited_text_elements_and_allows_draft_text() {
        let dir = tempfile::tempdir().expect("tempdir");
        let inferable = json!([{
            "name": "aspect_ratio",
            "type": "aspect_ratio",
            "min_ratio": 0.16666666666666666,
            "max_ratio": 6.0
        }]);

        // 1. Unsolicited `"type":"text"` entry (`SOUNDWAVE RECORDS` not in user draft) is rejected
        //    on Attempt 1 with an explicit reason and succeeds on Attempt 2 once omitted.
        let req_no_text = json!({
            "prompt": "a cozy vinyl shop storefront at dusk",
            "target_model": "ideogram-4-6/image",
            "inferable_params": inferable,
        });
        let invented_reply = json!({
            "prompt": {
                "high_level_description": "A cozy vinyl shop storefront at dusk.",
                "compositional_deconstruction": {
                    "background": "Warm dusk street outside a brick storefront.",
                    "elements": [
                        {"type": "text", "text": "SOUNDWAVE RECORDS", "desc": "Neon awning sign."}
                    ]
                }
            },
            "params": {"aspect_ratio": "16:9"}
        })
        .to_string();
        let clean_reply = json!({
            "prompt": {
                "high_level_description": "A cozy vinyl shop storefront at dusk.",
                "compositional_deconstruction": {
                    "background": "Warm dusk street outside a brick storefront.",
                    "elements": [
                        {"type": "obj", "desc": "Glass storefront window displaying vinyl sleeves in warm interior light."}
                    ]
                }
            },
            "params": {"aspect_ratio": "16:9"}
        })
        .to_string();
        let (retry_ok, retry_calls) = run_enhance_with_mock(
            req_no_text,
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": [invented_reply],
                "finish_reason": "stop",
                "again": { "texts": [clean_reply], "finish_reason": "stop" }
            }),
        );
        let retry_out: EnhanceOutput =
            serde_json::from_value(retry_ok.expect("retry after dropping unsolicited text succeeds"))
                .unwrap();
        assert_eq!(retry_calls.len(), 2);
        assert!(!retry_out.prompt.contains("SOUNDWAVE RECORDS"));
        let retry_sys = retry_calls[1].payload["payload"]["system"].as_str().unwrap();
        assert!(retry_sys.contains(ONCE_MORE_STRUCTURED_JSON));
        assert!(
            retry_sys.contains("SOUNDWAVE RECORDS"),
            "retry reason must name the unsolicited text entry: {retry_sys}"
        );

        // 2. Also rejects unsolicited text when `inferable_params` is empty (aspect_ratio locked).
        let req_locked = json!({
            "prompt": "a cozy vinyl shop storefront at dusk",
            "target_model": "ideogram-4-6/image",
            "aspect_ratio": "1:1"
        });
        let bare_invented = json!({
            "high_level_description": "A cozy vinyl shop storefront at dusk.",
            "compositional_deconstruction": {
                "background": "Warm dusk street.",
                "elements": [
                    {"type": "text", "text": "OPEN 24 HOURS", "desc": "Window sign."}
                ]
            }
        })
        .to_string();
        let (locked_err, _) = run_enhance_with_mock(
            req_locked,
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({ "texts": [bare_invented], "finish_reason": "stop" }),
        );
        assert!(locked_err.is_err(), "unsolicited text must also fail when inferable_params is empty");

        // 3. Multi-line text requested in the user's draft (including curly apostrophe matching)
        //    passes cleanly on Attempt 1.
        let req_with_text = json!({
            "prompt": "a vintage poster for Joe's Diner titled 'Midnight Sun'",
            "target_model": "ideogram-4-6/image",
            "inferable_params": inferable,
        });
        let valid_multiline = json!({
            "prompt": {
                "high_level_description": "A vintage poster for Joe's Diner titled Midnight Sun.",
                "compositional_deconstruction": {
                    "background": "Cream paper poster ground.",
                    "elements": [
                        {"type": "text", "text": "MIDNIGHT\nSUN", "desc": "Large stacked serif title."},
                        {"type": "text", "text": "JOE\u{2019}S DINER", "desc": "Small subheading below."}
                    ]
                }
            },
            "params": {"aspect_ratio": "2:3"}
        })
        .to_string();
        let (valid_ok, valid_calls) = run_enhance_with_mock(
            req_with_text,
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({ "texts": [valid_multiline], "finish_reason": "stop" }),
        );
        let valid_out: EnhanceOutput =
            serde_json::from_value(valid_ok.expect("draft-grounded multiline text must pass")).unwrap();
        assert_eq!(valid_calls.len(), 1);
        assert!(valid_out.prompt.contains("MIDNIGHT\\nSUN"));
    }
}
