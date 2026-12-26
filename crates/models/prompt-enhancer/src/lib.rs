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

use api::canonical_prompt::{
    CanonicalMedia, CanonicalPrompt, apply_selected_slots_and_renumber, has_selectable_media,
    parse_raw_selected_slots,
};
use api::param_inference::{
    InferableParamSpec, sanitize_param_value, strip_markdown_fence,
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
pub use validate::{
    ValidationError, holds_notes, validate_enhanced_output, validate_enhanced_output_for_media,
};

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
    /// 1-indexed input `media[].slot` numbers selected by dynamic reference-image selection
    /// (`xs-294`), when active. `None` when dynamic selection was inactive or fell back to all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_slots: Option<Vec<usize>>,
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
                {
                    "name": "selected_slots",
                    "schema": Option::<Vec<usize>>::wire_schema_json(),
                },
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
        let character_group = obj
            .get("character_group")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let sheet_kind = obj
            .get("sheet_kind")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let pinned = obj
            .get("pinned")
            .and_then(Value::as_bool)
            .unwrap_or_else(|| role.eq_ignore_ascii_case("edit") || character_group.is_none());
        out.push(CanonicalMedia {
            slot,
            role,
            kind,
            label,
            asset,
            description,
            character_group,
            sheet_kind,
            pinned,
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

/// Append a compact JSON-envelope addendum to the system prompt when user-unset inferable
/// invocation parameters (`xs-291`) and/or selectable character reference pictures (`xs-294`) are
/// present.
fn append_structured_output_addendum(
    guide: &str,
    specs: &[InferableParamSpec],
    media: &[CanonicalMedia],
) -> String {
    let has_params = !specs.is_empty();
    let selectable = has_selectable_media(media);
    if !has_params && !selectable {
        return guide.to_owned();
    }

    let mut out = String::from(guide.trim_end());
    match (has_params, selectable) {
        (false, false) => return out,
        (true, false) => {
            out.push_str(
                "\n\n## Structured Output & Parameter Inference\n\
                 Because optional invocation parameters are unset, override any plain-text-only output rule above and respond with ONLY a single valid JSON object (no markdown fences, no commentary):\n\
                 {\"prompt\": \"<final enhanced prompt following the guide above>\", \"params\": {<optional key:value overrides>}}\n\n\
                 Rules for `params`:\n\
                 - ONLY include a key from the list below when the user's prompt clearly implies a specific value; omit any parameter not clearly implied (or return `{}` if none apply).\n\
                 - Use exact valid values matching each parameter's type, choices, or bounds.\n\
                 - Never drop any media labels (`<Picture 1>`, `<image1>`, `image 1`) from `prompt`.\n\n\
                 Inferable parameters:\n",
            );
            for spec in specs {
                out.push_str(&spec.format_prompt_line());
                out.push('\n');
            }
        }
        (false, true) => {
            out.push_str(
                "\n\n## Structured Output & Reference Selection\n\
                 Because expandable character references are attached, override any plain-text-only output rule above and respond with ONLY a single valid JSON object (no markdown fences, no commentary):\n\
                 {\"prompt\": \"<final enhanced prompt following the guide above>\", \"selected_slots\": [<1-indexed input slot numbers to keep>]}\n",
            );
            append_reference_selection_rules(&mut out, media);
        }
        (true, true) => {
            out.push_str(
                "\n\n## Structured Output & Parameter Inference\n\
                 Because optional invocation parameters are unset and expandable character references are attached, override any plain-text-only output rule above and respond with ONLY a single valid JSON object (no markdown fences, no commentary):\n\
                 {\"prompt\": \"<final enhanced prompt following the guide above>\", \"params\": {<optional key:value overrides>}, \"selected_slots\": [<1-indexed input slot numbers to keep>]}\n\n\
                 Rules for `params`:\n\
                 - ONLY include a key from the list below when the user's prompt clearly implies a specific value; omit any parameter not clearly implied (or return `{}` if none apply).\n\
                 - Use exact valid values matching each parameter's type, choices, or bounds.\n\n\
                 Inferable parameters:\n",
            );
            for spec in specs {
                out.push_str(&spec.format_prompt_line());
                out.push('\n');
            }
            append_reference_selection_rules(&mut out, media);
        }
    }
    out
}

fn append_reference_selection_rules(out: &mut String, media: &[CanonicalMedia]) {
    out.push_str(
        "\nRules for `selected_slots` (dynamic character reference selection):\n\
         - Each expandable character reference group provides `face` and `body` reference pictures. Choose ONLY the reference pictures that best serve the shot:\n\
           - `face` only: tight headshot, close-up portrait, or face-only swap where the character's wardrobe/body sheet is unneeded or would conflict with the scene's outfit.\n\
           - `body` only: wide/distant silhouette, rear view, or wardrobe-focused framing where a facial close-up is unneeded.\n\
           - `face` + `body`: medium shot, full-body shot, or full character swap needing both facial identity and body build/wardrobe.\n\
         - NEVER drop any slot with `role: \"edit\"` or `pinned: true` (base edited image/video, standalone reference pictures, audio/video references, or user-pinned face/body references).\n\
         - NEVER drop ALL reference pictures for a character reference group — keep at least one slot per `character_group`.\n\
         - CRITICAL LABELING RULE: In `prompt`, keep referencing every kept slot by its ORIGINAL input `media[].label` (do NOT manually renumber `<Picture N>`, `<imageN>`, or `image N` — the runtime renumbers kept slots atomically). Cite EVERY kept slot's original label and NEVER cite a dropped slot's label.\n\n\
         Attached media slots:\n",
    );
    for m in media {
        let label = if m.label.trim().is_empty() {
            "(unlabeled)".to_owned()
        } else {
            m.label.clone()
        };
        let mut details = vec![format!("role={}", m.role), format!("kind={}", m.kind)];
        if let Some(group) = m.character_group.as_deref() {
            details.push(format!("character_group={group}"));
        }
        if let Some(sheet) = m.sheet_kind.as_deref() {
            details.push(format!("sheet_kind={sheet}"));
        }
        if m.is_pinned() {
            details.push("pinned=true (mandatory)".to_owned());
        } else {
            details.push("selectable".to_owned());
        }
        out.push_str(&format!("- slot {} ({label}): {}\n", m.slot, details.join(", ")));
    }
}

/// Whether `text` holds the asked-for object or a part of it, however it's quoted.
fn holds_envelope(text: &str) -> bool {
    let after = |key: &str| {
        text.match_indices(key)
            .any(|(at, _)| text[at + key.len()..].trim_start().starts_with(':'))
    };
    text.contains("{\"")
        || text.contains("{'")
        || [
            r#""prompt""#,
            "'prompt'",
            r#""params""#,
            "'params'",
            r#""selected_slots""#,
            "'selected_slots'",
        ]
        .into_iter()
        .any(after)
}

/// The prompt, sanitized `params`, and optional raw `selected_slots` of a structured reply.
/// Plain text without any such object is the prompt as it stands. Anything else gives `""`, a
/// failed rewrite: no JSON in a prompt, and no word fished out of a sentence.
fn parse_qwen4_structured_reply(
    raw: &str,
    specs: &[InferableParamSpec],
) -> (String, BTreeMap<String, Value>, Option<Vec<usize>>) {
    let cleaned = api::think::strip_think_blocks(raw);
    let text = strip_markdown_fence(&cleaned);
    let Ok(Value::Object(reply)) = serde_json::from_str::<Value>(text) else {
        let prompt = if holds_envelope(text) {
            String::new()
        } else {
            raw.to_owned()
        };
        return (prompt, BTreeMap::new(), None);
    };
    let prompt = reply
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let params = (reply.get("params").and_then(Value::as_object).into_iter().flatten())
        .filter_map(|(key, value)| {
            let spec = specs.iter().find(|spec| spec.name == *key)?;
            Some((key.clone(), sanitize_param_value(value, spec)?))
        })
        .collect();
    let selected_slots = parse_raw_selected_slots(reply.get("selected_slots"));
    (prompt, params, selected_slots)
}

/// What the second request for a rewrite says after the guide.
const ONCE_MORE: &str = "Your last answer could not be used. Answer with the finished prompt alone, in the format above. No notes, no analysis, nothing in bold, no negative prompt. Keep every media label, and word for word what the user put in quotation marks.";

/// The prompt of Qwen4's `answer` to `canonical`, if a render can go by it, the settings that `specs` ask for,
/// and any validated `selected_slots` subset chosen from optional multi-image references (`xs-294`).
fn usable(
    canonical: &CanonicalPrompt,
    answer: &ChildAskResponse,
    specs: &[InferableParamSpec],
    structured_output: bool,
) -> Result<(String, BTreeMap<String, Value>, Option<Vec<String>>)> {
    let unusable = |detail: String| AuthorError::InvalidOp { op: "enhance_invalid".into(), detail };
    check_finish_reason(answer.finish_reason.as_deref())?;
    let raw = answer.raw_text();
    let (prompt_candidate, params, raw_selected) = if !structured_output {
        (raw.to_owned(), BTreeMap::new(), None)
    } else if api::think::has_unclosed_think_block(raw) {
        return Err(unusable("enhancer returned an unclosed <think> block".into()));
    } else {
        parse_qwen4_structured_reply(raw, specs)
    };
    let selection = apply_selected_slots_and_renumber(
        canonical,
        &prompt_candidate,
        raw_selected.as_deref(),
    );
    let prompt = validate_enhanced_output_for_media(
        canonical,
        &selection.kept_media,
        &selection.original_labels,
        &selection.cited_dropped_labels,
        selection.selected_slots.is_some(),
        &selection.prompt,
    )
    .map_err(|why| unusable(why.to_string()))?;
    if holds_notes(&prompt) {
        return Err(unusable("enhancer returned its notes on the way to a prompt".into()));
    }
    Ok((prompt, params, selection.selected_slots))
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
            canvas_expansion: input
                .canvas_expansion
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
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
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
                other => unwrap_native_output_structured(other, raw),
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
                selected_slots: None,
            })
        } else {
            // Default `"qwen4"` mode (and fallback when `mode == "official"` targets a model
            // without a declared native rewriter): resolve `PROMPT_GUIDE.md` -> invoke `_/qwen4/ask` -> validate.
            let guide = resolve_guide(input.guide.as_deref(), input.target_model.as_deref());
            let structured_output = !inferable_specs.is_empty() || has_selectable_media(&media);
            let system = if structured_output {
                append_structured_output_addendum(&guide, &inferable_specs, &media)
            } else {
                guide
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

            // A rewrite that can't be used is asked for once more, and told what counts. Another seed alone gave the same notes again.
            let mut unusable = None;
            for system in [system.clone(), format!("{system}\n\n{ONCE_MORE}")] {
                payload.insert("system".into(), Value::String(system));
                let env = ChildAskEnvelope {
                    envelope: true,
                    payload: Value::Object(payload.clone()),
                    models: build_models_override(&checkpoint, &input.loras),
                    saved: saved_files.clone(),
                };
                match usable(
                    &canonical,
                    &req.spawn(QWEN4_ASK_OP, env).await?,
                    &inferable_specs,
                    structured_output,
                ) {
                    Ok((prompt, params, selected_slots)) => {
                        return Ok(EnhanceOutput {
                            prompt,
                            rewriter: "qwen4".to_owned(),
                            checkpoint,
                            rewriter_label: Some("Qwen-4".to_owned()),
                            params,
                            selected_slots,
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
            let again = self.captured.lock().unwrap().last().is_some_and(|call| call.payload["payload"]["system"].as_str().is_some_and(|system| system.ends_with(ONCE_MORE)));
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

        // 3. Anything else that holds the object or a part of it is a failed rewrite, never a prompt.
        for bad in [
            r#"{"prompt":"A wide sunset.","params":{"aspect_ratio":"16:9""#,
            r#"{"params":{"aspect_ratio":"16:9"}}"#,
            "```json\n{\"prompt\": broken}\n```",
            r#"{"prompt":{"summary":"A wide sunset."},"params":{}}"#,
            r#"{"prompt":"A wide sunset.","params":{}} Note: {chose wide framing}"#,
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
            let request = json!({"prompt": "a red moth", "target_model": "flux.3-klein/image"});
            let (answer, calls) = run_enhance_with_mock(request, StagedInputs::new(), dir.path().to_path_buf(), json!({"texts": [notes], "finish_reason": "stop", "again": {"texts": [again], "finish_reason": "stop"}}));
            (answer.map(|answer| serde_json::from_value::<EnhanceOutput>(answer).unwrap().prompt), calls)
        };
        let (prompt, calls) = ask("A red moth rests on black velvet.");
        assert_eq!(prompt.unwrap(), "A red moth rests on black velvet.");
        let mut second = calls[1].payload.clone();
        let system = second["payload"]["system"].as_str().unwrap().strip_suffix(ONCE_MORE).expect("told what counts").trim_end().to_owned();
        second["payload"]["system"] = json!(system);
        assert_eq!((calls.len(), &second), (2, &calls[0].payload));
        let (prompt, calls) = ask(notes);
        assert!(prompt.is_err());
        assert_eq!(calls.len(), 2);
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
    fn enhance_forwards_canvas_expansion_into_canonical_prompt_sent_to_qwen4() {
        let dir = tempfile::tempdir().expect("tempdir");
        let expansion = "expanded outward (left +25%, right +25%; interior freely editable)";
        let (ok, calls) = run_enhance_with_mock(
            json!({
                "prompt": "Edit <image1> to place the subject in a moonlit forest.",
                "media": [{
                    "slot": 1,
                    "role": "edit",
                    "kind": "image",
                    "label": "<image1>",
                    "asset": "sha256:1111"
                }],
                "target_model": "qwen-image-2/image",
                "canvas_expansion": expansion
            }),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": ["Edit <image1> to place the subject in a moonlit forest, extending the woodland seamlessly into the added left and right borders."],
                "finish_reason": "stop"
            }),
        );
        ok.expect("enhance with canvas_expansion succeeds");
        let sent_user: Value = serde_json::from_str(
            calls[0].payload["payload"]["prompt"]
                .as_str()
                .expect("user prompt json"),
        )
        .expect("parse canonical prompt json");
        assert_eq!(sent_user["canvas_expansion"], json!(expansion));
    }

    fn expandable_character_request() -> Value {
        json!({
            "prompt": "Character 1 is one person. Use the facial features from <Picture 2> and the build and clothing from <Picture 3>. Edit <Picture 1> to put Character 1 in a tight headshot beside <Picture 4>.",
            "media": [
                {
                    "slot": 1,
                    "role": "edit",
                    "kind": "image",
                    "label": "<Picture 1>",
                    "asset": "sha256:edit",
                    "pinned": true
                },
                {
                    "slot": 2,
                    "role": "reference",
                    "kind": "image",
                    "label": "<Picture 2>",
                    "asset": "sha256:alice_face",
                    "character_group": "alice:default",
                    "sheet_kind": "face",
                    "pinned": false
                },
                {
                    "slot": 3,
                    "role": "reference",
                    "kind": "image",
                    "label": "<Picture 3>",
                    "asset": "sha256:alice_body",
                    "character_group": "alice:default",
                    "sheet_kind": "body",
                    "pinned": false
                },
                {
                    "slot": 4,
                    "role": "reference",
                    "kind": "image",
                    "label": "<Picture 4>",
                    "asset": "sha256:bob_face",
                    "character_group": "bob:default",
                    "sheet_kind": "face",
                    "pinned": true
                }
            ],
            "target_model": "minimax-h3-image/generate"
        })
    }

    #[test]
    fn enhance_dynamic_selection_headshot_renumbers_atomically_and_body_only_works() {
        let dir = tempfile::tempdir().expect("tempdir");
        let req = expandable_character_request();

        // 1. Headshot drops Alice body (slot 3), keeps [1, 2, 4], renumbers <Picture 4> -> <Picture 3>.
        let (ok, calls) = run_enhance_with_mock(
            req.clone(),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": [
                    "{\"prompt\":\"<Picture 1> shows two people. The woman in <Picture 2> is <Subject 1>. The person in <Picture 4> is <Subject 2>. The target image edits <Picture 1> into a tight headshot of <Subject 1> beside <Subject 2>.\",\"selected_slots\":[1,2,4]}"
                ],
                "finish_reason": "stop"
            }),
        );
        let out: EnhanceOutput =
            serde_json::from_value(ok.expect("headshot selection succeeds")).unwrap();
        assert_eq!(out.selected_slots, Some(vec![1, 2, 4]));
        assert!(out.prompt.contains("<Picture 1>"));
        assert!(out.prompt.contains("<Picture 2>"));
        assert!(out.prompt.contains("The person in <Picture 3> is <Subject 2>."));
        assert!(
            !out.prompt.contains("<Picture 4>"),
            "no dangling <Picture 4> allowed after renumbering: {}",
            out.prompt
        );
        // Verify system prompt & user JSON passed selection metadata cleanly.
        let system = calls[0].payload["payload"]["system"].as_str().unwrap();
        assert!(system.contains("Structured Output & Reference Selection"));
        assert!(system.contains("character_group=alice:default"));
        assert!(system.contains("sheet_kind=face"));
        assert!(system.contains("sheet_kind=body"));
        assert!(system.contains("pinned=true (mandatory)"));
        assert!(
            !system.to_ascii_lowercase().contains("character plate"),
            "system prompt must never use 'character plate' terminology"
        );
        let sent_user: Value =
            serde_json::from_str(calls[0].payload["payload"]["prompt"].as_str().unwrap()).unwrap();
        assert_eq!(sent_user["media"][0]["pinned"], json!(true));
        assert_eq!(sent_user["media"][1]["character_group"], json!("alice:default"));
        assert_eq!(sent_user["media"][1]["sheet_kind"], json!("face"));
        assert_eq!(sent_user["media"][3]["pinned"], json!(true));

        // 2. Body-only drops Alice face (slot 2), keeps [1, 3, 4], renumbers 3->2 and 4->3 atomically.
        let (body_ok, _) = run_enhance_with_mock(
            req,
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": [
                    "{\"prompt\":\"<Picture 1> is a wide street. The silhouette in <Picture 3> is <Subject 1>. The person in <Picture 4> is <Subject 2>. Edit <Picture 1> so <Subject 1> walks past <Subject 2>.\",\"selected_slots\":[1,3,4]}"
                ],
                "finish_reason": "stop"
            }),
        );
        let body_out: EnhanceOutput =
            serde_json::from_value(body_ok.expect("body-only selection succeeds")).unwrap();
        assert_eq!(body_out.selected_slots, Some(vec![1, 3, 4]));
        assert!(body_out.prompt.contains("The silhouette in <Picture 2> is <Subject 1>."));
        assert!(body_out.prompt.contains("The person in <Picture 3> is <Subject 2>."));
        assert!(!body_out.prompt.contains("<Picture 4>"));
    }

    #[test]
    fn enhance_dynamic_selection_full_body_multi_character_keeps_face_and_body() {
        let dir = tempfile::tempdir().expect("tempdir");
        let req = json!({
            "prompt": "Edit <Picture 1> full-body swap <Picture 2> <Picture 3> and <Picture 4> <Picture 5>",
            "media": [
                { "slot": 1, "role": "edit", "kind": "image", "label": "<Picture 1>", "asset": "sha256:e", "pinned": true },
                { "slot": 2, "role": "reference", "kind": "image", "label": "<Picture 2>", "asset": "sha256:af", "character_group": "alice:default", "sheet_kind": "face" },
                { "slot": 3, "role": "reference", "kind": "image", "label": "<Picture 3>", "asset": "sha256:ab", "character_group": "alice:default", "sheet_kind": "body" },
                { "slot": 4, "role": "reference", "kind": "image", "label": "<Picture 4>", "asset": "sha256:bf", "character_group": "bob:default", "sheet_kind": "face" },
                { "slot": 5, "role": "reference", "kind": "image", "label": "<Picture 5>", "asset": "sha256:bb", "character_group": "bob:default", "sheet_kind": "body" }
            ],
            "target_model": "minimax-h3-image/generate"
        });
        let full_prompt = "<Picture 1> shows a plaza. The person shown in <Picture 2> and <Picture 3> is <Subject 1>. The person shown in <Picture 4> and <Picture 5> is <Subject 2>. The target image edits <Picture 1> for a full-body swap of <Subject 1> and <Subject 2>.";
        let (ok, _) = run_enhance_with_mock(
            req,
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": [json!({"prompt": full_prompt, "selected_slots": [1, 2, 3, 4, 5]}).to_string()],
                "finish_reason": "stop"
            }),
        );
        let out: EnhanceOutput =
            serde_json::from_value(ok.expect("full-body swap succeeds")).unwrap();
        assert_eq!(out.selected_slots, Some(vec![1, 2, 3, 4, 5]));
        assert_eq!(out.prompt, full_prompt);
    }

    #[test]
    fn enhance_dynamic_selection_fail_closed_guards_and_combined_params() {
        let dir = tempfile::tempdir().expect("tempdir");
        let req = expandable_character_request();
        let all_four_prompt = "<Picture 1> edited with <Picture 2>, <Picture 3>, and <Picture 4>.";

        // 1. Refuses to drop `role: "edit"` (slot 1): if prompt still cites <Picture 1>, slot 1 is restored.
        let (edit_repaired, _) = run_enhance_with_mock(
            req.clone(),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": [json!({
                    "prompt": "<Picture 1> edited with <Picture 2> and <Picture 4>.",
                    "selected_slots": [2, 4]
                }).to_string()],
                "finish_reason": "stop"
            }),
        );
        let edit_out: EnhanceOutput =
            serde_json::from_value(edit_repaired.expect("repaired edit succeeds")).unwrap();
        assert_eq!(edit_out.selected_slots, Some(vec![1, 2, 4]));
        assert_eq!(edit_out.prompt, "<Picture 1> edited with <Picture 2> and <Picture 3>.");

        // 1b. If Qwen-4 ALSO dropped <Picture 1> from the prompt, validation rejects loudly.
        let (edit_missing, _) = run_enhance_with_mock(
            req.clone(),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": [json!({
                    "prompt": "Portrait of <Picture 2> beside <Picture 4>.",
                    "selected_slots": [2, 4]
                }).to_string()],
                "finish_reason": "stop"
            }),
        );
        assert!(edit_missing.is_err(), "dropping <Picture 1> from prompt must be rejected");

        // 2. Refuses to drop pinned <Face:Bob> (slot 4).
        let (pinned_missing, _) = run_enhance_with_mock(
            req.clone(),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": [json!({
                    "prompt": "Edit <Picture 1> with <Picture 2>.",
                    "selected_slots": [1, 2]
                }).to_string()],
                "finish_reason": "stop"
            }),
        );
        assert!(pinned_missing.is_err(), "dropping pinned slot 4 from prompt must be rejected");

        // 3. Refuses to drop ALL sheets of Alice (slots 2 & 3).
        let (char_missing, _) = run_enhance_with_mock(
            req.clone(),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": [json!({
                    "prompt": "Edit <Picture 1> with <Picture 4>.",
                    "selected_slots": [1, 4]
                }).to_string()],
                "finish_reason": "stop"
            }),
        );
        assert!(char_missing.is_err(), "dropping all sheets of Alice must be rejected");

        // 4. Safe fallback when `selected_slots` is omitted OR contains out-of-range indices.
        for reply in [
            json!({"prompt": all_four_prompt}).to_string(),
            json!({"prompt": all_four_prompt, "selected_slots": [1, 2, 99]}).to_string(),
            json!({"prompt": all_four_prompt, "selected_slots": []}).to_string(),
        ] {
            let (ok, _) = run_enhance_with_mock(
                req.clone(),
                StagedInputs::new(),
                dir.path().to_path_buf(),
                json!({ "texts": [reply], "finish_reason": "stop" }),
            );
            let out: EnhanceOutput =
                serde_json::from_value(ok.expect("fallback to all slots succeeds")).unwrap();
            assert_eq!(out.selected_slots, None);
            assert_eq!(out.prompt, all_four_prompt);
        }

        // 5. Rejects prose that still cites a dropped slot (dangling label / premature manual renumbering).
        let (dangling_err, _) = run_enhance_with_mock(
            req.clone(),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": [json!({
                    "prompt": "<Picture 1> edited with <Picture 2>, <Picture 3>, and <Picture 4>.",
                    "selected_slots": [1, 2, 4]
                }).to_string()],
                "finish_reason": "stop"
            }),
        );
        assert!(
            dangling_err.is_err(),
            "citing dropped slot <Picture 3> must be rejected as a dangling media label"
        );
        let (manual_renum_err, _) = run_enhance_with_mock(
            req.clone(),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": [json!({
                    "prompt": "<Picture 1> edited with <Picture 2> and <Picture 3>.",
                    "selected_slots": [1, 2, 4]
                }).to_string()],
                "finish_reason": "stop"
            }),
        );
        assert!(
            manual_renum_err.is_err(),
            "premature manual renumbering (<Picture 4> -> <Picture 3>) must fail closed"
        );

        // 6. Combined `params` + `selected_slots` works cleanly in a single JSON response.
        let mut combined_req = req;
        combined_req["inferable_params"] = json!([{
            "name": "aspect_ratio",
            "type": "aspect_ratio",
            "min_ratio": 0.25,
            "max_ratio": 4.0
        }]);
        let (comb_ok, _) = run_enhance_with_mock(
            combined_req,
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": [json!({
                    "prompt": "<Picture 1> edited with <Picture 2> and <Picture 4> in wide frame.",
                    "params": { "aspect_ratio": "16:9" },
                    "selected_slots": [1, 2, 4]
                }).to_string()],
                "finish_reason": "stop"
            }),
        );
        let comb_out: EnhanceOutput =
            serde_json::from_value(comb_ok.expect("combined params + selection succeeds")).unwrap();
        assert_eq!(comb_out.params.get("aspect_ratio"), Some(&json!("16:9")));
        assert_eq!(comb_out.selected_slots, Some(vec![1, 2, 4]));
        assert_eq!(
            comb_out.prompt,
            "<Picture 1> edited with <Picture 2> and <Picture 3> in wide frame."
        );
    }
}
